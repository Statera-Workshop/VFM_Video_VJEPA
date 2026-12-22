"""
Phase 2 world-model items on Moving-FL36 (derived data: FL36 GT object crops moving on a 64x64 canvas).

Data (generated on the fly, seed 777; train glyphs from FL36 trainval boxes, test glyphs from FL36 test boxes):
  each sequence 10 frames, 2 objects (16x16 grey crops): object 0 is the agent, moved by the action a_t in [-3, 3]^2
  (clamped to the canvas); object 1 moves with a constant velocity and bounces at the walls. Frames are max-composites.

Models (one --model per Phase 2 item, all from scratch, Adam 1e-3, batch 64, time-boxed training):
  acwm       Action_Conditioned_World_Model: frames t-1, t + action (FiLM) -> frame t+1 (BCE)
             + Counterfactual_Prediction check: the same rollout with shuffled actions must be worse (cf_ratio > 1)
  latent     Latent_Dynamics_Model: frame VAE (z 64) + GRU latent transition with actions; observe 2 frames,
             open-loop 8 steps in latent space, decode (recon + prediction BCE + 1e-3 KL)
  multisens  Multi_Sensor_World_Model: camera frame + coarse occupancy grid (16x16, second sensor), fused encoder,
             two decoders, action-conditioned
  viddiff    Video_Prediction_Diffusion: conditional DDPM (T=200, linear betas 1e-4..0.1, small U-Net) for frame t+1 given
             frames t-1, t (both objects passive); evaluated with 50-step DDIM sampling
Metric: rollout skill = 1 - MSE(model) / MSE(copy-last-frame) on 256 test sequences (8 open-loop steps; diffusion:
1 step). Pass: loss decrease (last10 <= 0.8 x first10) and skill > 0 (better than repeating the last frame).
"""

import argparse
import math
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import p2common as P

S, G, T = 64, 16, 10


def glyph_bank(split, limit, seed=777):
    root = P.FL36
    ids = [x for x in (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if x]
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    out = []
    for i in ids:
        g = cv2.imread(str(root / "JPEGImages" / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
        for obj in ET.parse(root / "Annotations" / f"{i}.xml").getroot().iter("object"):
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = [int(float(bb.find(k).text)) - 1 for k in ("xmin", "ymin", "xmax", "ymax")]
            c = g[max(y1, 0):y2 + 1, max(x1, 0):x2 + 1]
            if c.size == 0:
                continue
            out.append(cv2.resize(c, (G, G), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
            if len(out) >= limit:
                return np.stack(out)
    return np.stack(out)


class MovingFL36(Dataset):
    def __init__(self, bank, n, train, passive=False):
        self.bank, self.n, self.train, self.passive = bank, n, train, passive

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.RandomState(None if self.train else 777 + i)
        k = rng.randint(0, len(self.bank), 2)
        p = rng.uniform(0, S - G, (2, 2))
        v = rng.uniform(-3, 3, (2, 2))
        acts = np.zeros((T, 2), np.float32)
        frames = np.zeros((T, S, S), np.float32)
        for t in range(T):
            for o in range(2):
                x, y = int(round(p[o, 0])), int(round(p[o, 1]))
                frames[t, y:y + G, x:x + G] = np.maximum(frames[t, y:y + G, x:x + G], self.bank[k[o]])
            a = rng.uniform(-3, 3, 2) if not self.passive else v[0]
            acts[t] = a / 3.0
            p[0] = np.clip(p[0] + a, 0, S - G)
            for d in range(2):
                p[1, d] += v[1, d]
                if p[1, d] < 0 or p[1, d] > S - G:
                    v[1, d] = -v[1, d]
                    p[1, d] = np.clip(p[1, d], 0, S - G)
            if self.passive:
                for d in range(2):
                    if p[0, d] <= 0 or p[0, d] >= S - G:
                        v[0, d] = -v[0, d]
        return torch.from_numpy(frames).unsqueeze(1), torch.from_numpy(acts)


# ----------------------------------------------------------------------------- networks
def enc(cin, c=128):
    return nn.Sequential(nn.Conv2d(cin, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
                         nn.Conv2d(64, c, 4, 2, 1), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1), nn.GELU())


def dec(c, cout):
    return nn.Sequential(nn.ConvTranspose2d(c, 64, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GELU(),
                         nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.GELU(), nn.Conv2d(16, cout, 3, 1, 1))


class ACWM(nn.Module):
    def __init__(self):
        super().__init__()
        self.e, self.d = enc(2), dec(128, 1)
        self.film = nn.Linear(2, 256)
        self.mid = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 1, 1), nn.GELU())

    def forward(self, prev, cur, a):
        h = self.e(torch.cat([prev, cur], 1))
        g, b = self.film(a).chunk(2, 1)
        h = self.mid(h * (1 + g[..., None, None]) + b[..., None, None])
        return self.d(h)                                  # logits


class MultiSensor(nn.Module):
    def __init__(self):
        super().__init__()
        self.ei = enc(2)
        self.eo = nn.Sequential(nn.Conv2d(2, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GELU())   # 16 -> 8
        self.fuse = nn.Sequential(nn.Conv2d(192, 128, 1), nn.GELU())
        self.film = nn.Linear(2, 256)
        self.mid = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.GELU())
        self.di = dec(128, 1)
        self.do = nn.Sequential(nn.ConvTranspose2d(128, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 1, 3, 1, 1))

    def forward(self, prev, cur, oprev, ocur, a):
        h = self.fuse(torch.cat([self.ei(torch.cat([prev, cur], 1)), self.eo(torch.cat([oprev, ocur], 1))], 1))
        g, b = self.film(a).chunk(2, 1)
        h = self.mid(h * (1 + g[..., None, None]) + b[..., None, None])
        return self.di(h), self.do(h)


class Latent(nn.Module):
    def __init__(self, z=64, hdim=256):
        super().__init__()
        self.e = nn.Sequential(enc(1, 64), nn.Flatten(), nn.Linear(64 * 64, 2 * z))
        self.d0 = nn.Linear(z, 128 * 64)
        self.d = dec(128, 1)
        self.gru = nn.GRUCell(z + 2, hdim)
        self.out = nn.Linear(hdim, z)
        self.z = z

    def encode(self, x):
        mu, lv = self.e(x).chunk(2, 1)
        return mu, lv.clamp(-8, 8)

    def decode(self, z):
        return self.d(self.d0(z).view(-1, 128, 8, 8))


def occ(x):
    return (F.max_pool2d(x, 4) > 0.3).float()


# ----------------------------------------------------------------------------- diffusion
class TinyUNet(nn.Module):
    def __init__(self, cin=3, c=64):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(c, c * 4), nn.GELU(), nn.Linear(c * 4, c * 4))
        self.c = c
        self.d1 = nn.Sequential(nn.Conv2d(cin, c, 3, 1, 1), nn.GroupNorm(8, c), nn.GELU())
        self.d2 = nn.Sequential(nn.Conv2d(c, 2 * c, 4, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU())
        self.d3 = nn.Sequential(nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.GroupNorm(8, 4 * c), nn.GELU())
        self.mid = nn.Sequential(nn.Conv2d(4 * c, 4 * c, 3, 1, 1), nn.GroupNorm(8, 4 * c), nn.GELU())
        self.tp = nn.Linear(c * 4, 4 * c)
        self.u2 = nn.Sequential(nn.ConvTranspose2d(8 * c, 2 * c, 4, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU())
        self.u1 = nn.Sequential(nn.ConvTranspose2d(4 * c, c, 4, 2, 1), nn.GroupNorm(8, c), nn.GELU())
        self.out = nn.Conv2d(2 * c, 1, 3, 1, 1)

    def forward(self, x, t):
        half = self.c // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
        e = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1)
        e = self.temb(e)
        h1 = self.d1(x)
        h2 = self.d2(h1)
        h3 = self.d3(h2)
        m = self.mid(h3 + self.tp(e)[..., None, None])
        u2 = self.u2(torch.cat([m, h3], 1))
        u1 = self.u1(torch.cat([u2, h2], 1))
        return self.out(torch.cat([u1, h1], 1))


# ----------------------------------------------------------------------------- train / eval
def rollout_eval(kind, model, loader, dev, sched=None, shuffle_actions=False):
    model.eval()
    se_m = se_c = 0.0
    iou_m = iou_c = 0.0
    n = 0
    g = torch.Generator(device="cpu").manual_seed(777)
    with torch.no_grad():
        for x, a in loader:
            x, a = x.to(dev), a.to(dev)
            if shuffle_actions:
                a = a[torch.randperm(a.shape[0], generator=g).to(dev)]
            B = x.shape[0]
            if kind == "viddiff":
                pred = ddim_sample(model, x[:, 0], x[:, 1], sched, dev)
                tgt, last = x[:, 2], x[:, 1]
                se_m += F.mse_loss(pred, tgt, reduction="sum").item()
                se_c += F.mse_loss(last, tgt, reduction="sum").item()
                n += B
                continue
            if kind == "latent":
                mu0, _ = model.encode(x[:, 0])
                mu1, _ = model.encode(x[:, 1])
                h = model.gru(torch.cat([mu0, a[:, 0]], 1), torch.zeros(B, model.gru.hidden_size, device=dev))
                h = model.gru(torch.cat([mu1, a[:, 1]], 1), h)
                z = model.out(h)
                preds = []
                for t in range(2, T):
                    preds.append(torch.sigmoid(model.decode(z)))
                    h = model.gru(torch.cat([z, a[:, t]], 1), h)
                    z = model.out(h)
                preds = torch.stack(preds, 1)
            else:
                prev, cur = x[:, 0], x[:, 1]
                op, oc = occ(prev), occ(cur)
                preds = []
                for t in range(1, T - 1):
                    if kind == "acwm":
                        nx = torch.sigmoid(model(prev, cur, a[:, t]))
                    else:
                        li, lo = model(prev, cur, op, oc, a[:, t])
                        nx, no = torch.sigmoid(li), torch.sigmoid(lo)
                        gt_o, cp_o = occ(x[:, t + 1]), oc
                        pb = (no > 0.5).float()
                        iou_m += ((pb * gt_o).sum() / ((pb + gt_o) > 0).float().sum().clamp(min=1)).item()
                        iou_c += ((cp_o * gt_o).sum() / ((cp_o + gt_o) > 0).float().sum().clamp(min=1)).item()
                        op, oc = oc, pb
                    preds.append(nx)
                    prev, cur = cur, nx
                preds = torch.stack(preds, 1)
            tgt = x[:, 2:]
            last = x[:, 1:2].expand_as(tgt)
            se_m += F.mse_loss(preds, tgt, reduction="sum").item()
            se_c += F.mse_loss(last, tgt, reduction="sum").item()
            n += B
    model.train()
    out = {"mse_model": se_m / n, "mse_copy_last": se_c / n, "skill": 1 - se_m / max(se_c, 1e-12)}
    if kind == "multisens":
        out.update(occ_iou_model=iou_m / (len(loader) * (T - 2)), occ_iou_copy_last=iou_c / (len(loader) * (T - 2)))
    return out


def make_sched(steps=200, dev="cpu"):
    b = torch.linspace(1e-4, 0.02 * 1000 / steps, steps, device=dev)   # DDPM betas rescaled to T steps
    ab = torch.cumprod(1 - b, 0)
    return {"T": steps, "ab": ab}


def ddim_sample(model, prev, cur, sched, dev, n_steps=50):
    ab = sched["ab"]
    ts = torch.linspace(sched["T"] - 1, 0, n_steps, device=dev).long()
    x = torch.randn_like(cur) * 1.0
    for i, t in enumerate(ts):
        a_t = ab[t]
        a_prev = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        eps = model(torch.cat([x, prev * 2 - 1, cur * 2 - 1], 1), t.float().expand(x.shape[0]))
        x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return (x.clamp(-1, 1) + 1) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["acwm", "latent", "multisens", "viddiff"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--glyphs", type=int, default=3000)
    ap.add_argument("--test-seqs", type=int, default=256)
    a = ap.parse_args()
    torch.manual_seed(P.SEED)
    item = {"acwm": "Action_Conditioned_World_Model", "latent": "Latent_Dynamics_Model",
            "multisens": "Multi_Sensor_World_Model", "viddiff": "Video_Prediction_Diffusion"}[a.model]

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        passive = a.model == "viddiff"
        tr = MovingFL36(glyph_bank("trainval", a.glyphs), 10 ** 7, True, passive)
        te = MovingFL36(glyph_bank("test", max(200, a.glyphs // 3)), a.test_seqs, False, passive)
        dl = DataLoader(tr, a.bs, num_workers=a.workers, worker_init_fn=lambda w: np.random.seed(P.SEED + w),
                        persistent_workers=a.workers > 0)
        dt = DataLoader(te, a.bs, shuffle=False, num_workers=a.workers)
        model = {"acwm": ACWM, "latent": Latent, "multisens": MultiSensor, "viddiff": TinyUNet}[a.model]().to(dev)
        sched = make_sched(200, dev) if passive else None
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        job.extra(item=item, params=sum(p.numel() for p in model.parameters()), data="Moving-FL36 64x64, 10 frames")
        t0, step = time.time(), 0
        for x, act in dl:
            x, act = x.to(dev, non_blocking=True), act.to(dev, non_blocking=True)
            B = x.shape[0]
            parts = {}
            if a.model == "acwm":
                t = torch.randint(1, T - 1, (1,)).item()
                loss = F.binary_cross_entropy_with_logits(model(x[:, t - 1], x[:, t], act[:, t]), x[:, t + 1])
            elif a.model == "multisens":
                t = torch.randint(1, T - 1, (1,)).item()
                li, lo = model(x[:, t - 1], x[:, t], occ(x[:, t - 1]), occ(x[:, t]), act[:, t])
                l1 = F.binary_cross_entropy_with_logits(li, x[:, t + 1])
                l2 = F.binary_cross_entropy_with_logits(lo, occ(x[:, t + 1]))
                loss, parts = l1 + l2, {"img": float(l1), "occ": float(l2)}
            elif a.model == "latent":
                flat = x.flatten(0, 1)
                mu, lv = model.encode(flat)
                zs = mu + torch.randn_like(mu) * (0.5 * lv).exp()
                rec = F.binary_cross_entropy_with_logits(model.decode(zs), flat, reduction="sum") / flat.shape[0]
                kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
                mu = mu.view(B, T, -1)
                h = model.gru(torch.cat([mu[:, 0], act[:, 0]], 1), torch.zeros(B, model.gru.hidden_size, device=dev))
                h = model.gru(torch.cat([mu[:, 1], act[:, 1]], 1), h)
                z = model.out(h)
                pl, lat = 0.0, 0.0
                for t in range(2, T):
                    pl = pl + F.binary_cross_entropy_with_logits(model.decode(z), x[:, t], reduction="sum") / B
                    lat = lat + F.mse_loss(z, mu[:, t].detach())
                    h = model.gru(torch.cat([z, act[:, t]], 1), h)
                    z = model.out(h)
                loss = (rec + pl / (T - 2) + 1e-3 * kl + lat) / (S * S) * 100
                parts = {"rec": float(rec), "pred": float(pl) / (T - 2), "kl": float(kl)}
            else:
                t = torch.randint(0, 200, (B,), device=dev)
                x0 = x[:, 2] * 2 - 1
                eps = torch.randn_like(x0)
                abt = sched["ab"][t][:, None, None, None]
                xt = abt.sqrt() * x0 + (1 - abt).sqrt() * eps
                pred = model(torch.cat([xt, x[:, 0] * 2 - 1, x[:, 1] * 2 - 1], 1), t.float())
                loss = F.mse_loss(pred, eps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            job.log_step(step, 0, float(loss), **parts)
            step += 1
            if step % 500 == 0:
                print(f"step {step} loss {float(loss):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if step >= a.max_steps or time.time() - t0 > a.minutes * 60:
                break
        ev = rollout_eval(a.model, model, dt, dev, sched)
        extra = {f"eval_{k}": round(v, 5) for k, v in ev.items()}
        if a.model == "acwm":
            cf = rollout_eval(a.model, model, dt, dev, shuffle_actions=True)
            extra.update(counterfactual_mse=round(cf["mse_model"], 5),
                         cf_ratio=round(cf["mse_model"] / max(ev["mse_model"], 1e-12), 3))
        torch.save(model.state_dict(), job.dir / "model.pth")
        job.extra(steps=step, train_min=round((time.time() - t0) / 60, 1), **extra)
        job.finish(ev["skill"])

    P.run_guarded(lambda: P.Job(a.name, "WM", "S-train", "rollout_skill_vs_copy", baseline=0.0,
                                criteria={"loss_drop": 0.8, "metric_min": 0.0}), body)


if __name__ == "__main__":
    main()

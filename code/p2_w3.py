"""
Phase 2 W3 items (4070, lightweight S-verification). One --method per Phase 2 item.

PushT policies (policy_pusht.py data: lerobot/pusht_keypoints, observation = last 2 steps, target = next 16 actions):
  hier       HierarchicalPolicy: high level = MLP predicting the observation 16 steps ahead (sub-goal);
             low level = flow-matching chunk policy conditioned on observation + sub-goal (trained with the true
             future observation, evaluated with the predicted one). Metric: chunk skill vs mean chunk.
  multitask  MultiTaskPolicy: one flow-matching network for two LeRobot low-dimensional datasets (PushT and a second
             task, lerobot/xarm_lift_medium, else lerobot/aloha_sim_insertion_human), zero-padded observation /
             action and a learned task embedding. Metric: the lower of the two per-task skills.
  uncert     UncertaintyAwarePolicy: ensemble of 5 flow-matching policies (bootstrap batches); uncertainty =
             variance of the members' 10-step samples. Metric: AUROC of uncertainty for in-distribution test
             observations vs the same observations with N(0, 0.5) noise; skill of the ensemble mean also reported.

Sensor fusion (Moving-FL36 frames, wm_moving.py; target = 16 x 16 object occupancy of the clean frame):
  sensors: camera = 64 x 64 frame, occupancy sensor = 16 x 16 grid; per sample each sensor is corrupted with p 0.4
  (camera: noise s 0.6 + random erase of half the frame; occupancy: 30 % cell flips + 1-cell shift).
  sensconf   Learned_Sensor_Confidence: per-sensor encoder + occupancy head + confidence head (trained to predict
             the sensor's own per-sample BCE). Metric: AUROC of (low confidence) for detecting the corrupted sensor.
  adafuse    Adaptive_Sensor_Fusion: same encoders, fusion weights from a learned gate over both features
             (softmax), trained end to end. Metric: occupancy IoU of the fused output; reference: fixed equal-weight
             fusion trained the same way in the same run (metric_min = reference IoU).

Fleet / system:
  fleet      Fleet_Continual_Learning: FL36 object crops (64 px), ResNet-18 (random init) trained on clean crops;
             4 robots, each sees a stream of one corruption (blur, low contrast, noise, JPEG); 3 rounds of local
             fine-tuning (300 steps each) + FedAvg on the server. Metric: mean accuracy of the fleet model over the
             four corrupted domains; metric_min = base model + 0.05. Clean accuracy (forgetting) reported.
  resopt     Robot_AI_Resource_Optimizer: per-model configurations (detector 416 / 512 / 608 px x fp32 / fp16,
             segmenter same, flow policy 5 / 10 steps) are timed alone; a search picks the configuration with the
             highest utility under a budget (sequential frame time <= 60 ms, peak VRAM <= 6 GB); the chosen set is
             then run together for 300 frames. Pass (S-run): measured p95 within the budget.

Video representation:
  vjepa1     V_JEPA (v1, ViT-L/16, public checkpoint from the facebookresearch/jepa release, target encoder) on
             Moving-FL36 clips: 16 frames at 224 px, clip retrieval recall@1 as in video_infer.py (chance 0.005).
"""

import argparse
import functools
import math
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import p2common as P


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort().astype(float) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ============================================================================ PushT policies
class FlowNet(nn.Module):
    def __init__(self, cond_dim, act_dim, H=16, width=512):
        super().__init__()
        self.H, self.ad = H, act_dim
        self.emb = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.body = nn.Sequential(nn.Linear(cond_dim + H * act_dim + 128, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, H * act_dim))

    def forward(self, x, c, t):
        f = torch.exp(-math.log(1000) * torch.arange(32, device=x.device) / 32)
        e = self.emb(torch.cat([torch.sin(t[:, None] * f * 100), torch.cos(t[:, None] * f * 100)], 1))
        return self.body(torch.cat([c, x.flatten(1), e], 1)).view(-1, self.H, self.ad)

    def sample(self, c, steps=10, gen=None):
        x = torch.randn(c.shape[0], self.H, self.ad, device=c.device, generator=gen)
        for i in range(steps):
            x = x + self(x, c, torch.full((c.shape[0],), i / steps, device=c.device)) / steps
        return x


def flow_loss(net, c, y):
    x0 = torch.randn_like(y)
    t = torch.rand(y.shape[0], device=y.device)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * y
    return F.mse_loss(net(xt, c, t), y - x0)


def batched(fn, X, bs=4096):
    return torch.cat([fn(X[i:i + bs]) for i in range(0, len(X), bs)])


def pusht_future(seed=777):
    """PushT chunks plus the observation 16 steps ahead (sub-goal target), normalised like policy_pusht."""
    import policy_pusht as PT
    obs, act, ep, info = PT.load_pusht()
    eps = np.unique(ep)
    rng = np.random.RandomState(seed)
    rng.shuffle(eps)
    n_te = max(1, len(eps) // 10)

    def mk(es):
        X, Y, G = [], [], []
        for e in es:
            idx = np.where(ep == e)[0]
            o, a = obs[idx], act[idx]
            for t in range(len(idx)):
                X.append(np.concatenate([o[max(t - 1, 0)], o[t]]))
                Y.append(np.stack([a[min(t + k, len(idx) - 1)] for k in range(PT.H)]))
                G.append(o[min(t + PT.H, len(idx) - 1)])
        return np.stack(X), np.stack(Y), np.stack(G)
    Xtr, Ytr, Gtr = mk(eps[n_te:])
    Xte, Yte, Gte = mk(eps[:n_te])
    nrm = lambda v, lo, hi: 2 * (v - lo) / np.maximum(hi - lo, 1e-6) - 1      # noqa: E731
    lo_o, hi_o = Xtr.min(0), Xtr.max(0)
    lo_g, hi_g = Gtr.min(0), Gtr.max(0)
    lo_a, hi_a = Ytr.reshape(-1, Ytr.shape[-1]).min(0), Ytr.reshape(-1, Ytr.shape[-1]).max(0)
    info.update(train_chunks=len(Xtr), test_chunks=len(Xte), test_episodes=int(n_te))
    return (nrm(Xtr, lo_o, hi_o), nrm(Ytr, lo_a, hi_a), nrm(Gtr, lo_g, hi_g),
            nrm(Xte, lo_o, hi_o), nrm(Yte, lo_a, hi_a), nrm(Gte, lo_g, hi_g), info)


def m_hier(a, job, dev):
    Xtr, Ytr, Gtr, Xte, Yte, Gte, info = [v if isinstance(v, dict) else torch.from_numpy(v).float().to(dev)
                                          for v in pusht_future()]
    job.extra(**info)
    ad, od, gd = Ytr.shape[-1], Xtr.shape[1], Gtr.shape[1]
    high = nn.Sequential(nn.Linear(od, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, gd)).to(dev)
    low = FlowNet(od + gd, ad).to(dev)
    opt = torch.optim.AdamW(list(high.parameters()) + list(low.parameters()), lr=3e-4, weight_decay=1e-6)
    g = torch.Generator().manual_seed(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        idx = torch.randint(0, len(Xtr), (256,), generator=g).to(dev)
        o, y, gl = Xtr[idx], Ytr[idx], Gtr[idx]
        lh = F.mse_loss(high(o), gl)
        ll = flow_loss(low, torch.cat([o, gl], 1), y)
        loss = lh + ll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        job.log_step(step, 0, float(loss), high=float(lh), low=float(ll))
        step += 1
    high.eval(), low.eval()
    gen = torch.Generator(device=dev).manual_seed(P.SEED)
    with torch.no_grad():
        base = F.mse_loss(Ytr.mean(0, keepdim=True).expand_as(Yte), Yte).item()
        g_pred = batched(high, Xte)
        pr = batched(lambda c: low.sample(c, 10, gen), torch.cat([Xte, g_pred], 1))
        pr_oracle = batched(lambda c: low.sample(c, 10, gen), torch.cat([Xte, Gte], 1))
        mse, mse_or = F.mse_loss(pr.clamp(-1.5, 1.5), Yte).item(), F.mse_loss(pr_oracle.clamp(-1.5, 1.5), Yte).item()
        g_skill = 1 - F.mse_loss(g_pred, Gte).item() / F.mse_loss(Gtr.mean(0, keepdim=True).expand_as(Gte), Gte).item()
    torch.save({"high": high.state_dict(), "low": low.state_dict()}, job.dir / "model.pth")
    job.extra(item="HierarchicalPolicy", steps=step, mse_mean_baseline=round(base, 5), mse_predicted_subgoal=round(mse, 5),
              mse_true_subgoal=round(mse_or, 5), subgoal_skill=round(g_skill, 4),
              skill_true_subgoal=round(1 - mse_or / base, 4))
    job.finish(1 - mse / base)


def load_lowdim(repo):
    import pandas as pd
    import policy_pusht as PT
    fs, src = PT.find_parquets(repo)
    if not fs:
        raise FileNotFoundError(repo)
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    obs = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    act = np.stack(df["action"].to_numpy()).astype(np.float32)
    return obs, act, df["episode_index"].to_numpy(), {"repo": repo, "source": src, "frames": len(df)}


def m_multitask(a, job, dev):
    import policy_pusht as PT
    tasks, errs = [], []
    o, ac, ep, inf = PT.load_pusht()
    tasks.append((o, ac, ep, inf))
    for repo in ([a.task2] if a.task2 else ["lerobot/xarm_lift_medium", "lerobot/aloha_sim_insertion_human"]):
        try:
            tasks.append(load_lowdim(repo))
            break
        except Exception as e:      # noqa: BLE001
            errs.append(f"{repo}: {type(e).__name__} {str(e)[:100]}")
    if len(tasks) < 2:
        job.extra(item="MultiTaskPolicy", error=" | ".join(errs))
        job.finish(None, "blocked", "data")
        return
    od = max(t[0].shape[1] for t in tasks) * 2
    adim = max(t[1].shape[1] for t in tasks)
    data = []
    for k, (obs, act, ep, inf) in enumerate(tasks):
        eps = np.unique(ep)
        rng = np.random.RandomState(P.SEED)
        rng.shuffle(eps)
        n_te = max(1, len(eps) // 10)
        split = []
        for es in (eps[n_te:], eps[:n_te]):
            X, Y = PT.make_chunks(obs, act, ep, es)
            split.append((X, Y))
        (Xtr, Ytr), (Xte, Yte) = split
        lo_o, hi_o = Xtr.min(0), Xtr.max(0)
        lo_a, hi_a = Ytr.reshape(-1, Ytr.shape[-1]).min(0), Ytr.reshape(-1, Ytr.shape[-1]).max(0)
        nrm = lambda v, lo, hi: 2 * (v - lo) / np.maximum(hi - lo, 1e-6) - 1      # noqa: E731
        pad_o = lambda X: np.pad(X, ((0, 0), (0, od - X.shape[1])))                # noqa: E731
        pad_a = lambda Y: np.pad(Y, ((0, 0), (0, 0), (0, adim - Y.shape[2])))      # noqa: E731
        t = lambda v: torch.from_numpy(v).float().to(dev)                          # noqa: E731
        data.append(dict(Xtr=t(pad_o(nrm(Xtr, lo_o, hi_o))), Ytr=t(pad_a(nrm(Ytr, lo_a, hi_a))),
                         Xte=t(pad_o(nrm(Xte, lo_o, hi_o))), Yte=t(pad_a(nrm(Yte, lo_a, hi_a))),
                         ad=act.shape[1], name=inf["repo"], train_chunks=len(Xtr), test_chunks=len(Xte)))
    temb = nn.Embedding(len(data), 32).to(dev)
    net = FlowNet(od + 32, adim).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(temb.parameters()), lr=3e-4, weight_decay=1e-6)
    g = torch.Generator().manual_seed(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        loss = 0
        for k, d in enumerate(data):             # equal batches per task
            idx = torch.randint(0, len(d["Xtr"]), (128,), generator=g).to(dev)
            c = torch.cat([d["Xtr"][idx], temb(torch.full((128,), k, device=dev))], 1)
            y = d["Ytr"][idx]
            m = torch.zeros_like(y)
            m[..., :d["ad"]] = 1
            x0 = torch.randn_like(y)
            tt = torch.rand(128, device=dev)
            xt = (1 - tt[:, None, None]) * x0 + tt[:, None, None] * y
            loss = loss + (((net(xt, c, tt) - (y - x0)) ** 2) * m).sum() / m.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        job.log_step(step, 0, float(loss))
        step += 1
    net.eval()
    gen = torch.Generator(device=dev).manual_seed(P.SEED)
    skills, skills1 = {}, {}
    with torch.no_grad():
        for k, d in enumerate(data):
            ad = d["ad"]
            c = torch.cat([d["Xte"], temb(torch.full((len(d["Xte"]),), k, device=dev))], 1)
            yt = d["Yte"][..., :ad]
            base = F.mse_loss(d["Ytr"][..., :ad].mean(0, keepdim=True).expand_as(yt), yt).item()
            samp = [batched(lambda cc: net.sample(cc, 10, gen), c)[..., :ad].clamp(-1.5, 1.5) for _ in range(a.samples)]
            # v2: a single stochastic sample has about twice the conditional variance as error, so on noisy
            # demonstrations (xarm_lift_medium) it scores below the mean chunk even when the policy is right;
            # the point prediction is the mean of `samples` draws (v1 = 1 sample, kept as skill_1sample)
            skills[d["name"]] = round(1 - F.mse_loss(torch.stack(samp).mean(0), yt).item() / base, 4)
            skills1[d["name"]] = round(1 - F.mse_loss(samp[0], yt).item() / base, 4)
    torch.save({"net": net.state_dict(), "task_emb": temb.state_dict()}, job.dir / "model.pth")
    job.extra(item="MultiTaskPolicy", steps=step, per_task_skill=skills, skill_1sample=skills1, eval_samples=a.samples, tasks=[d["name"] for d in data],
              chunks={d["name"]: [d["train_chunks"], d["test_chunks"]] for d in data}, data_notes=" | ".join(errs))
    job.finish(min(skills.values()))


def m_uncert(a, job, dev):
    import policy_pusht as PT
    Xtr, Ytr, Xte, Yte, info = PT.split_data()
    Xtr, Ytr, Xte, Yte = [torch.from_numpy(v).float().to(dev) for v in (Xtr, Ytr, Xte, Yte)]
    job.extra(**info)
    K, ad = 5, Ytr.shape[-1]
    nets = nn.ModuleList([FlowNet(Xtr.shape[1], ad, width=256) for _ in range(K)]).to(dev)
    opt = torch.optim.AdamW(nets.parameters(), lr=3e-4, weight_decay=1e-6)
    g = torch.Generator().manual_seed(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        loss = 0
        for net in nets:                          # independent bootstrap batch per member
            idx = torch.randint(0, len(Xtr), (256,), generator=g).to(dev)
            loss = loss + flow_loss(net, Xtr[idx], Ytr[idx])
        loss = loss / K
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        job.log_step(step, 0, float(loss))
        step += 1
    nets.eval()
    gen = torch.Generator(device=dev).manual_seed(P.SEED)
    n = min(2000, len(Xte))
    sel = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(P.SEED))[:n].to(dev)
    xin, yin = Xte[sel], Yte[sel]
    xood = xin + 0.5 * torch.randn(xin.shape, generator=gen, device=dev)

    def ens(x):
        s = torch.stack([batched(lambda c: m.sample(c, 10, gen), x) for m in nets])     # [K, n, H, ad]
        return s.mean(0), s.var(0).mean((1, 2))
    with torch.no_grad():
        mu_in, u_in = ens(xin)
        _, u_ood = ens(xood)
        base = F.mse_loss(Ytr.mean(0, keepdim=True).expand_as(yin), yin).item()
        err = ((mu_in.clamp(-1.5, 1.5) - yin) ** 2).mean((1, 2))
        skill = 1 - err.mean().item() / base
        rk = lambda v: v.argsort().argsort().float()                                    # noqa: E731
        ru, re = rk(u_in), rk(err)
        spear = float(((ru - ru.mean()) * (re - re.mean())).mean() / (ru.std() * re.std() + 1e-12))
    au = auroc(u_ood.cpu().numpy(), u_in.cpu().numpy())
    torch.save(nets.state_dict(), job.dir / "model.pth")
    job.extra(item="UncertaintyAwarePolicy", steps=step, members=K, skill_ensemble_mean=round(skill, 4),
              spearman_uncertainty_error=round(spear, 4), unc_in_mean=float(u_in.mean()), unc_ood_mean=float(u_ood.mean()),
              ood="test observations + N(0, 0.5) noise (normalised units)", eval_chunks=n)
    job.res["criteria"]["metric_min"] = 0.6
    if skill <= 0:
        job.finish(au, "fail", f"skill {skill:.3f} <= 0")
        return
    job.finish(au)


# ============================================================================ sensor fusion on Moving-FL36
def fusion_batch(frames, rng, dev, p=0.4):
    """frames [B,1,64,64] in 0..1 -> camera, occupancy sensor, target occupancy, corruption flags."""
    import wm_moving as W
    B = frames.shape[0]
    tgt = W.occ(frames)                                            # [B,1,16,16] in {0,1}
    cam = frames.clone()
    oc = tgt.clone()
    c_cam = torch.from_numpy(rng.rand(B) < p)
    c_occ = torch.from_numpy(rng.rand(B) < p)
    for i in torch.where(c_cam)[0].tolist():
        cam[i] = (cam[i] + 0.6 * torch.from_numpy(rng.randn(1, 64, 64)).float()).clamp(0, 1)
        if rng.rand() < 0.5:
            cam[i, :, :32] = 0
        else:
            cam[i, :, :, :32] = 0
    for i in torch.where(c_occ)[0].tolist():
        flip = torch.from_numpy(rng.rand(1, 16, 16) < 0.3)
        oc[i] = torch.where(flip, 1 - oc[i], oc[i])
        oc[i] = torch.roll(oc[i], shifts=(int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))), dims=(1, 2))
    return cam.to(dev), oc.to(dev), tgt.to(dev), c_cam.to(dev), c_occ.to(dev)


class SensorNet(nn.Module):
    """Per-sensor encoders -> 16x16 features; per-sensor occupancy logits + confidence; fusion head."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.cam = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        self.occ = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU())
        self.head_c, self.head_o = nn.Conv2d(64, 1, 1), nn.Conv2d(64, 1, 1)
        self.conf_c = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.conf_o = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
        self.fuse = nn.Conv2d(64, 1, 1)

    def forward(self, cam, oc):
        fc, fo = self.cam(cam), self.occ(oc)
        out = {"lc": self.head_c(fc), "lo": self.head_o(fo), "qc": self.conf_c(fc)[:, 0], "qo": self.conf_o(fo)[:, 0]}
        if self.mode == "adaptive":
            w = self.gate(torch.cat([fc, fo], 1)).softmax(1)
            out["w"] = w
            out["lf"] = self.fuse(w[:, 0, None, None, None] * fc + w[:, 1, None, None, None] * fo)
        else:                                       # fixed equal-weight fusion
            out["lf"] = self.fuse(0.5 * fc + 0.5 * fo)
        return out


def iou(logit, tgt):
    p = logit > 0
    t = tgt > 0.5
    inter = (p & t).flatten(1).sum(1).float()
    union = (p | t).flatten(1).sum(1).float().clamp(min=1)
    return (inter / union).mean().item()


def train_sensor(mode, a, job, dev, bank_tr, log=True):
    import wm_moving as W
    ds = W.MovingFL36(bank_tr, 4000, True, passive=True)
    net = SensorNet(mode).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    rng = np.random.RandomState(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60 / 2:
        idx = rng.randint(0, len(ds), 64)
        frames = torch.stack([ds[i][0][rng.randint(W.T)] for i in idx])
        cam, oc, tgt, _, _ = fusion_batch(frames, rng, dev)
        o = net(cam, oc)
        bce = lambda l: F.binary_cross_entropy_with_logits(l, tgt, reduction="none").mean((1, 2, 3))   # noqa: E731
        ec, eo = bce(o["lc"]), bce(o["lo"])
        main = ec.mean() + eo.mean() + bce(o["lf"]).mean()
        # v2: the confidence head regresses log(BCE + 0.01) (bounded target) and is logged separately; in v1 the target
        # log(BCE) ran to large negative values as the occupancy heads improved, so the summed loss rose (adafuse s777)
        aux = F.mse_loss(o["qc"], (ec.detach() + 0.01).log()) + F.mse_loss(o["qo"], (eo.detach() + 0.01).log())
        loss = main + 0.1 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log:
            job.log_step(step, 0, float(main), confidence_aux=float(aux))
        step += 1
    return net.eval(), step


def eval_sensor(net, bank_te, dev):
    import wm_moving as W
    ds = W.MovingFL36(bank_te, 500, False, passive=True)
    rng = np.random.RandomState(P.SEED + 1)
    qc, qo, fc, fo, ious, iou_c, iou_o, ws = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for b in range(0, 500, 50):
            frames = torch.stack([ds[i][0][5] for i in range(b, b + 50)])
            cam, oc, tgt, c_cam, c_occ = fusion_batch(frames, rng, dev)
            o = net(cam, oc)
            qc += o["qc"].tolist()
            qo += o["qo"].tolist()
            fc += c_cam.tolist()
            fo += c_occ.tolist()
            ious.append(iou(o["lf"], tgt))
            iou_c.append(iou(o["lc"], tgt))
            iou_o.append(iou(o["lo"], tgt))
            if "w" in o:
                ws.append(o["w"][:, 1][c_cam & ~c_occ].mean().item() if (c_cam & ~c_occ).any() else np.nan)
    qc, qo, fc, fo = map(np.asarray, (qc, qo, fc, fo))
    # confidence head predicts log BCE: high value = low confidence
    au_c = auroc(qc[fc], qc[~fc])
    au_o = auroc(qo[fo], qo[~fo])
    return dict(auroc_cam=round(au_c, 4), auroc_occ=round(au_o, 4), iou_fused=round(float(np.mean(ious)), 4),
                iou_camera_only=round(float(np.mean(iou_c)), 4), iou_occ_only=round(float(np.mean(iou_o)), 4),
                occ_weight_when_camera_corrupt=None if not ws else round(float(np.nanmean(ws)), 4))


def m_sensconf(a, job, dev):
    import wm_moving as W
    net, step = train_sensor("fixed", a, job, dev, W.glyph_bank("trainval", 2000))
    r = eval_sensor(net, W.glyph_bank("test", 600), dev)
    torch.save(net.state_dict(), job.dir / "model.pth")
    job.extra(item="Learned_Sensor_Confidence", steps=step, **r,
              corruption="per sensor p 0.4: camera noise s0.6 + half erase; occupancy 30 % flips + 1-cell shift")
    job.res["criteria"]["metric_min"] = 0.7
    job.finish(min(r["auroc_cam"], r["auroc_occ"]))


def m_adafuse(a, job, dev):
    import wm_moving as W
    tr, te = W.glyph_bank("trainval", 2000), W.glyph_bank("test", 600)
    ref, _ = train_sensor("fixed", a, job, dev, tr, log=False)
    r_ref = eval_sensor(ref, te, dev)
    net, step = train_sensor("adaptive", a, job, dev, tr)
    r = eval_sensor(net, te, dev)
    torch.save(net.state_dict(), job.dir / "model.pth")
    job.extra(item="Adaptive_Sensor_Fusion", steps=step, iou_fixed_fusion=r_ref["iou_fused"], **r)
    job.res["criteria"]["metric_min"] = r_ref["iou_fused"]
    job.finish(r["iou_fused"])


# ============================================================================ fleet continual learning
DOMAINS = ("blur", "contrast", "noise", "jpeg")


def corrupt(x, dom, rng):
    """x uint8 [N,64,64,3] -> corrupted copy (one corruption type, as in FL36-C but separate)."""
    out = []
    for im in x:
        f = im.astype(np.float32)
        if dom == "blur":
            f = cv2.GaussianBlur(f, (7, 7), 2.0)
        elif dom == "contrast":
            f = f * 0.35 + 90
        elif dom == "noise":
            f = f + rng.normal(0, 30, f.shape)
        else:
            ok, enc = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 8])
            f = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32)
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return np.stack(out)


def m_fleet(a, job, dev):
    import copy
    import torchvision
    import vfm_knn as V
    Xtr, ytr = V.crops("trainval", 16000)
    Xte, yte = V.crops("test", 3000)
    rs = lambda X: np.stack([cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA) for i in X])     # noqa: E731
    Xtr, Xte = rs(Xtr), rs(Xte)
    tt = lambda X: torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.25)        # noqa: E731
    ytr_t, yte_t = torch.from_numpy(ytr).long(), torch.from_numpy(yte).long()
    rng = np.random.RandomState(P.SEED)
    test_dom = {d: tt(corrupt(Xte, d, rng)) for d in DOMAINS}
    test_clean = tt(Xte)

    def acc(model, X):
        model.eval()
        with torch.no_grad():
            pr = torch.cat([model(X[i:i + 512].to(dev)).argmax(1).cpu() for i in range(0, len(X), 512)])
        model.train()
        return float((pr == yte_t).float().mean())

    def train(model, X, y, steps, lr, log):
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        for s in range(steps):
            idx = torch.from_numpy(rng.randint(0, len(X), 128))
            loss = F.cross_entropy(model(X[idx].to(dev)), y[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if log is not None:
                job.log_step(log[0], log[1], float(loss))
                log[0] += 1

    torch.manual_seed(P.SEED)
    base = torchvision.models.resnet18(num_classes=36)
    base.maxpool = nn.Identity()
    base = base.to(dev)
    half = len(Xtr) // 2                                   # first half: base training; second half: robot streams
    train(base, tt(Xtr[:half]), ytr_t[:half], a.base_steps, 0.05, None)
    acc_base = {d: acc(base, test_dom[d]) for d in DOMAINS}
    acc_base_clean = acc(base, test_clean)
    stream_idx = np.array_split(np.arange(half, len(Xtr)), len(DOMAINS))
    streams = {d: (tt(corrupt(Xtr[ix], d, rng)), ytr_t[ix]) for d, ix in zip(DOMAINS, stream_idx)}
    fleet = copy.deepcopy(base)
    robot_bn = {}
    bn_names = {n for n, m in fleet.named_modules() if isinstance(m, nn.BatchNorm2d)}

    def is_bn(model, key):
        return key.rsplit(".", 1)[0] in bn_names

    def with_bn(d):
        m = copy.deepcopy(fleet)
        if d in robot_bn:
            sd = m.state_dict()
            sd.update(robot_bn[d])
            m.load_state_dict(sd)
        return m
    log = [0, 0]
    local_only = {}
    for rnd in range(a.rounds):
        states = []
        for d in DOMAINS:
            m = with_bn(d) if a.fedbn else copy.deepcopy(fleet)
            X, y = streams[d]
            part = slice(rnd * len(X) // a.rounds, (rnd + 1) * len(X) // a.rounds)   # new data every round
            log[1] = rnd
            train(m, X[part], y[part], a.local_steps, 0.01, log)
            if rnd == 0:
                local_only[d] = {e: round(acc(m, test_dom[e]), 4) for e in DOMAINS}
            states.append(m.state_dict())
        avg = {k: (sum(s[k].float() for s in states) / len(states)).to(states[0][k].dtype) for k in states[0]}
        if a.fedbn:
            # v2 FedBN (Li et al. 2021): BatchNorm weights / statistics stay on each robot; the rest is averaged
            bn_keys = [k for k in avg if is_bn(fleet, k)]
            for d, st in zip(DOMAINS, states):
                robot_bn[d] = {k: st[k].clone() for k in bn_keys}
        fleet.load_state_dict(avg)
        print(f"round {rnd}: " + " ".join(f"{d} {acc(with_bn(d), test_dom[d]):.3f}" for d in DOMAINS), flush=True)
    acc_fleet = {d: round(acc(with_bn(d), test_dom[d]), 4) for d in DOMAINS}
    acc_fleet_shared_bn = {d: round(acc(fleet, test_dom[d]), 4) for d in DOMAINS}
    mean_fleet = float(np.mean(list(acc_fleet.values())))
    mean_base = float(np.mean(list(acc_base.values())))
    torch.save(fleet.state_dict(), job.dir / "model.pth")
    job.extra(item="Fleet_Continual_Learning", robots=len(DOMAINS), rounds=a.rounds, local_steps=a.local_steps,
              acc_base={k: round(v, 4) for k, v in acc_base.items()}, acc_base_mean=round(mean_base, 4),
              acc_fleet=acc_fleet, acc_fleet_shared_bn=acc_fleet_shared_bn, fedbn=bool(a.fedbn), acc_clean_base=round(acc_base_clean, 4), acc_clean_fleet=round(acc(fleet, test_clean), 4),
              acc_local_round0=local_only, crops_train=len(Xtr), crops_test=len(Xte))
    job.res["criteria"]["metric_min"] = round(mean_base + 0.05, 4)
    job.finish(mean_fleet)


# ============================================================================ resource optimizer
def m_resopt(a, job, dev):
    import hetero_bench as HB
    models, info = HB.load_models(dev)
    det, seg, pol = models["det"], models["seg"], models["pol"]
    BUDGET_MS, VRAM_GB = a.budget_ms, a.vram_gb

    def time_fn(fn, n=60):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            s = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - s) * 1000)
        return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))

    def vision_fn(m, res, half):
        x = torch.rand(1, 3, res, res, device=dev)
        mm = m.half() if half else m.float()
        xx = x.half() if half else x

        def f():
            with torch.no_grad():
                mm(xx)
        return f

    def pol_fn(steps):
        obs = torch.zeros(1, 36, device=dev)

        def f():
            with torch.no_grad():
                x = torch.randn(1, 16, 2, device=dev)
                for i in range(steps):
                    x = x + pol(x, obs, torch.full((1,), i / steps, device=dev)) / steps
        return f

    util_det = {416: 0.80, 512: 0.90, 608: 1.00}           # relative to 608 px; replaced by measured mAP if present
    try:
        import json
        e = json.loads((P.RESULTS / "dynscale_ms" / "result.json").read_text())["extra"]
        m608 = e.get("map50_608")
        if m608:
            util_det = {r: round(e.get(f"map50_{r}", util_det[r] * m608) / m608, 4) for r in util_det}
    except Exception:      # noqa: BLE001
        pass
    table = {"det": {}, "seg": {}, "pol": {}}
    for name, m in (("det", det), ("seg", seg)):
        for res in (416, 512, 608):
            for half in (False, True):
                torch.cuda.reset_peak_memory_stats()
                try:
                    p50, p95 = time_fn(vision_fn(m, res, half))
                except Exception as e:      # noqa: BLE001  (e.g. an op without fp16 kernel)
                    table[name][(res, half)] = dict(error=f"{type(e).__name__}: {str(e)[:80]}")
                    m.float()
                    continue
                table[name][(res, half)] = dict(p50=round(p50, 2), p95=round(p95, 2),
                                                vram=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                                                util=util_det[res] - (0.002 if half else 0))
        m.float()
    for steps in (5, 10):
        p50, p95 = time_fn(pol_fn(steps))
        table["pol"][steps] = dict(p50=round(p50, 2), p95=round(p95, 2), vram=0.05, util=0.97 if steps == 5 else 1.0)
    best = None
    ok_cfg = lambda d: {k: v for k, v in d.items() if "error" not in v}      # noqa: E731
    for kd, vd in ok_cfg(table["det"]).items():
        for ks, vs in ok_cfg(table["seg"]).items():
            for kp, vp in table["pol"].items():
                t = vd["p95"] + vs["p95"] + vp["p95"]
                mem = vd["vram"] + vs["vram"] + vp["vram"]
                u = vd["util"] + vs["util"] + vp["util"]
                if t <= BUDGET_MS and mem <= VRAM_GB and (best is None or u > best[0] or (u == best[0] and t < best[1])):
                    best = (u, t, kd, ks, kp)
    tab = {n: {str(k): v for k, v in d.items()} for n, d in table.items()}
    if best is None:
        job.extra(item="Robot_AI_Resource_Optimizer", table=tab, budget_ms=BUDGET_MS)
        job.finish(0.0, "fail", "no_config_in_budget")
        return
    u, t_pred, kd, ks, kp = best
    fd, fs, fp = vision_fn(det, *kd), vision_fn(seg, *ks), pol_fn(kp)
    p50, p95 = time_fn(lambda: (fd(), fs(), fp()), n=300)
    ok = p95 <= BUDGET_MS
    job.extra(item="Robot_AI_Resource_Optimizer", models=info, table=tab, budget_ms=BUDGET_MS, vram_budget_gb=VRAM_GB,
              chosen={"det": f"{kd[0]} px {'fp16' if kd[1] else 'fp32'}", "seg": f"{ks[0]} px {'fp16' if ks[1] else 'fp32'}",
                      "policy_steps": kp}, predicted_p95_sum_ms=round(t_pred, 2), measured_p50_ms=round(p50, 2),
              measured_p95_ms=round(p95, 2), utility=round(u, 4))
    job.finish(1.0 if ok else 0.0, "ok" if ok else "fail", "" if ok else f"p95 {p95:.1f} > {BUDGET_MS} ms")


# ============================================================================ V-JEPA (v1)
VJEPA_URL = "https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar"


class VJEPA1(nn.Module):
    """ViT-L/16 video encoder in the layout of facebookresearch/jepa (patch_embed.proj Conv3d tubelet 2, stored
    pos_embed, timm-style blocks, final norm), so the released state dict loads key for key."""

    def __init__(self, dim=1024, depth=24, heads=16, frames=16, img=224):
        super().__init__()
        from timm.models.vision_transformer import Block
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(3, dim, (2, 16, 16), (2, 16, 16))
        self.pos_embed = nn.Parameter(torch.zeros(1, (frames // 2) * (img // 16) ** 2, dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(dim, heads, 4.0, qkv_bias=True, norm_layer=functools.partial(nn.LayerNorm, eps=1e-6))
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):                                  # x [B, 3, T, H, W]
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


def m_vjepa1(a, job, dev):
    import wm_moving as W
    try:
        ck = torch.hub.load_state_dict_from_url(VJEPA_URL, map_location="cpu", progress=False)
        sd = ck.get("target_encoder") or ck.get("encoder")
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        model = VJEPA1()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"missing keys {missing[:5]} (+{len(missing)})")
        model = model.half().to(dev).eval()
        job.extra(checkpoint=VJEPA_URL, unexpected_keys=len(unexpected))
    except Exception as e:      # noqa: BLE001
        job.extra(item="V_JEPA", error=f"{type(e).__name__}: {str(e)[:300]}")
        job.finish(None, "blocked", "download_or_load")
        return
    W.T = 32
    ds = W.MovingFL36(W.glyph_bank("test", 600), a.seqs, False, passive=True)
    clips = torch.stack([ds[i][0] for i in range(len(ds))])          # [N, 32, 1, 64, 64]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    def embed(x):                                                     # [n, 16, 1, 64, 64]
        out = []
        for i in range(0, len(x), 4):
            v = x[i:i + 4].repeat(1, 1, 3, 1, 1)
            n, t = v.shape[:2]
            v = F.interpolate(v.flatten(0, 1), size=(224, 224), mode="bilinear", align_corners=False)
            v = v.view(n, t, 3, 224, 224).permute(0, 2, 1, 3, 4)
            v = ((v - mean) / std).to(dev, torch.float16)
            with torch.no_grad():
                out.append(model(v).float().mean(1).cpu())
        return F.normalize(torch.cat(out), dim=1)
    q, gal = embed(clips[:, :16]), embed(clips[:, 16:])
    r1 = float(((q @ gal.T).argmax(1) == torch.arange(len(q))).float().mean())
    pq = F.normalize(clips[:, :16].mean(1).flatten(1), dim=1)
    pg = F.normalize(clips[:, 16:].mean(1).flatten(1), dim=1)
    pix = float(((pq @ pg.T).argmax(1) == torch.arange(len(q))).float().mean())
    job.extra(item="V_JEPA", feat_dim=int(q.shape[1]), pixel_recall1=round(pix, 4), clips=len(q),
              clip_frames="16 query + 16 gallery at 224 px (Moving-FL36, both objects passive)",
              params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
    job.res["criteria"]["metric_min"] = 0.10
    job.finish(r1)


# ============================================================================ main
SPEC = {   # method: (group, stage, metric, criteria)
    "hier": ("POLICY", "S-train", "chunk_skill_vs_mean", {"loss_drop": 0.8, "metric_min": 0.0}),
    "multitask": ("POLICY", "S-train", "min_task_skill", {"loss_drop": 0.8, "metric_min": 0.0}),
    "uncert": ("POLICY", "S-train", "auroc_ood_by_uncertainty", {"loss_drop": 0.8}),
    "sensconf": ("FUSION", "S-train", "auroc_corrupt_sensor_min", {"loss_drop": 0.8}),
    "adafuse": ("FUSION", "S-train", "occ_iou_fused", {"loss_drop": 0.8}),
    "fleet": ("CL", "S-train", "acc_mean_4_domains", {"loss_drop": 0.95}),
    "resopt": ("HET", "S-run", "within_budget", {"metric_min": 1.0}),
    "vjepa1": ("VFM", "S-infer", "clip_recall1", {}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(SPEC))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--base-steps", type=int, default=3000)
    ap.add_argument("--local-steps", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-ms", type=float, default=60)
    ap.add_argument("--vram-gb", type=float, default=6)
    ap.add_argument("--seqs", type=int, default=200)
    ap.add_argument("--samples", type=int, default=8, help="multitask: draws averaged for the point prediction")
    ap.add_argument("--fedbn", type=int, default=0, help="fleet: 1 = keep BatchNorm per robot (FedBN)")
    ap.add_argument("--task2", default="", help="multitask: second LeRobot dataset (default: xarm_lift_medium, else aloha)")
    a = ap.parse_args()
    torch.manual_seed(P.SEED)
    np.random.seed(P.SEED)
    grp, stage, metric, crit = SPEC[a.method]
    fn = globals()["m_" + a.method]

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        job.extra(seed=P.SEED)
        fn(a, job, dev)

    P.run_guarded(lambda: P.Job(a.name, grp, stage, metric, criteria=dict(crit)), body)


if __name__ == "__main__":
    main()

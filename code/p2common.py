"""
Phase 2 (4070) common helpers: paths, OD repository import, step-loss logging, result files.

Layout (all under P2_ROOT, default ~/Phase2):
    od/repo/                 clean clone of Statera-Workshop/OD_Image_1-Stage_CenterNet (not modified)
    datasets/FashionLetters36        symlink to the existing FL36 (read only)
    datasets/FL36C                   FL36 with a fixed corruption (derived, data_prep.py fl36c)
    datasets/FL36_SemSeg             semantic masks derived from FL36 boxes (data_prep.py semseg)
    results/<name>/result.json, loss.jsonl, *.pth
    queue/, logs/

result.json (one per job) is read by s_table.py:
    model, group, stage (S-train | S-infer | S-run), status (ok | fail | blocked), reason,
    metric, value, baseline, criteria {loss_drop, metric_min}, first10_loss, last10_loss, gpu_h, extra {...}
"""

import datetime
import json
import os
import sys
import time
import traceback
from pathlib import Path

P2_ROOT = Path(os.environ.get("P2_ROOT", "~/Phase2")).expanduser()
OD_REPO = Path(os.environ.get("P2_OD_REPO", P2_ROOT / "od" / "repo")).expanduser()
DATA = P2_ROOT / "datasets"
FL36 = Path(os.environ.get("P2_FL36", DATA / "FashionLetters36")).expanduser()
FL36C = DATA / "FL36C"
FL36_SEMSEG = DATA / "FL36_SemSeg"
RESULTS = Path(os.environ.get("P2_RESULTS", P2_ROOT / "results")).expanduser()
SEED = int(os.environ.get("P2_SEED", "777"))

# the OD repository reads its data root from PHYSICAL_AI_ROOT (datasets/FashionLetters36)
os.environ.setdefault("PHYSICAL_AI_ROOT", str(P2_ROOT))
os.environ.setdefault("UNIFIED_IMAGE_DATASET", "fl36")
if str(OD_REPO) not in sys.path:
    sys.path.insert(0, str(OD_REPO))


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Job:
    """One queue job: result folder, step-loss log, timing, result.json (also on failure)."""

    def __init__(self, name, group, stage, metric, baseline=None, criteria=None):
        self.name, self.group, self.stage, self.metric = name, group, stage, metric
        self.dir = RESULTS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.loss_path = self.dir / "loss.jsonl"
        if self.loss_path.exists():
            self.loss_path.unlink()
        self.losses = []
        self.t0 = time.time()
        self.res = {"model": name, "group": group, "stage": stage, "metric": metric, "value": None,
                    "baseline": baseline, "criteria": criteria or {}, "status": "running", "reason": "",
                    "start": now(), "extra": {}}
        self._write()

    def log_step(self, step, epoch, loss, **parts):
        self.losses.append(float(loss))
        with open(self.loss_path, "a") as f:
            f.write(json.dumps({"step": step, "epoch": epoch, "loss": round(float(loss), 6),
                                **{k: round(float(v), 6) for k, v in parts.items()}}) + "\n")

    def extra(self, **kw):
        self.res["extra"].update(kw)
        self._write()

    def _loss_window(self):
        n = len(self.losses)
        if n < 10:
            return None, None
        k = max(1, n // 10)
        f = sum(self.losses[:k]) / k
        l = sum(self.losses[-k:]) / k
        return f, l

    def finish(self, value, status="ok", reason=""):
        f, l = self._loss_window()
        self.res.update(value=None if value is None else float(value), status=status, reason=reason,
                        first10_loss=f, last10_loss=l, steps=len(self.losses),
                        gpu_h=round((time.time() - self.t0) / 3600, 3), end=now())
        try:
            import torch
            if torch.cuda.is_available():
                self.res["extra"]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
                self.res["extra"]["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        self._write()
        print(f"RESULT {self.name}: {self.metric}={value} status={status} {reason}")

    def _write(self):
        with open(self.dir / "result.json", "w") as f:
            json.dump(self.res, f, indent=2, ensure_ascii=False)


def run_guarded(job_factory, body):
    """Run body(job); any exception -> status fail(<ExceptionType>) with the traceback saved. Exit code 0 so the
    queue goes on (the verdict lives in result.json)."""
    job = job_factory()
    try:
        body(job)
    except FileNotFoundError as e:
        traceback.print_exc()
        job.finish(None, "blocked", f"missing:{Path(str(e).split(':')[-1].strip()).name}")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        (job.dir / "traceback.txt").write_text(traceback.format_exc())
        msg = type(e).__name__
        if "out of memory" in str(e).lower():
            msg = "oom"
        job.finish(None, "fail", msg)
    return job

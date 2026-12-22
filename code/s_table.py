"""
Judge every Phase 2 job and write results/s_table.csv (common format of all devices):
    model, group, stage, verdict, reason, first10_loss, last10_loss, metric, value, gpu_h, date

Verdict (per job, criteria stored in result.json by the job itself):
  status fail / blocked             -> fail(<reason>) / blocked(<reason>)
  S-train  pass if: completed, last10 <= loss_drop x first10 (0.8 from scratch: clear decrease; 1.05 for a
           fine-tune that starts converged: no divergence; 0.95-1.0 for adaptation), value >= metric_min
           otherwise fail(not_converging) or fail(below_min)
  S-run / S-infer  pass if completed and value >= metric_min
Usage: python s_table.py            full table (one line per job + key extras)
       python s_table.py --brief    counts + non-pass jobs + the last 8 finished
"""

import csv
import json
import sys
from pathlib import Path

import p2common as P

KEYS = ["map50_fl36c", "map50_by_size", "map50_base", "map50_pruned_no_ft", "params_after", "map50_fp32",
        "map50_int8_start", "drop", "map50_fl36c_zero_shot", "map50_fl36c_4bit_base", "trainable_pct",
        "map50_old_after_A", "map50_old", "map50_new", "forgetting", "map50_fl36c_no_adapt", "map50_fl36c_bn_adapt",
        "miou36_objects", "miou37", "random_success", "success_random", "success_identity_model", "r2_universal", "r2_fitted", "tokens_per_chunk_fitted", "pixel_recall1", "frac_rerun_608", "rel_compute", "map50_416", "map50_608", "map50_fl36_clean", "mse_mean_baseline", "sample_mse_last10", "count_acc", "count_majority_baseline", "parse_rate", "params_trainable", "eval_skill", "eval_mse_model", "eval_mse_copy_last", "cf_ratio", "eval_occ_iou_model", "eval_occ_iou_copy_last", "pixel_knn", "feat_dim", "params_m", "steps", "sec_per_epoch", "peak_vram_gb", "params"]


def judge(r):
    st = r.get("status")
    if st == "running":
        return "running", ""
    if st in ("fail", "blocked"):
        return f"{st}({r.get('reason') or 'error'})", r.get("reason", "")
    c = r.get("criteria", {})
    v = r.get("value")
    f, l = r.get("first10_loss"), r.get("last10_loss")
    drop = c.get("loss_drop")
    if r.get("stage") == "S-train" and drop is not None:
        if f is None or l is None:
            return "fail(no_loss_log)", "no_loss_log"
        if not l <= drop * f:
            return "fail(not_converging)", f"last10/first10={l / max(f, 1e-12):.3f} > {drop}"
    mn = c.get("metric_min")
    if mn is not None and (v is None or v < mn):
        return "fail(below_min)", f"{v} < {mn}"
    return "pass", ""


def rows():
    out = []
    for p in sorted(P.RESULTS.glob("*/result.json"), key=lambda q: q.stat().st_mtime):
        try:
            r = json.loads(p.read_text())
        except Exception:      # noqa: BLE001
            continue
        verdict, reason = judge(r)
        f, l = r.get("first10_loss"), r.get("last10_loss")
        out.append({"model": r["model"], "group": r.get("group", ""), "stage": r.get("stage", ""), "verdict": verdict,
                    "reason": reason, "first10_loss": None if f is None else round(f, 4),
                    "last10_loss": None if l is None else round(l, 4), "metric": r.get("metric", ""),
                    "value": None if r.get("value") is None else round(r["value"], 4), "gpu_h": r.get("gpu_h"),
                    "date": (r.get("end") or r.get("start", ""))[:10], "_extra": r.get("extra", {})})
    return out


def fmt_extra(e):
    parts = []
    for k in KEYS:
        if k in e and e[k] not in (None, ""):
            v = e[k]
            if isinstance(v, float):
                v = round(v, 3)
            if isinstance(v, dict):
                v = "/".join(f"{x}:{round(y, 3)}" for x, y in v.items())
            parts.append(f"{k}={v}")
    return " ".join(parts)


def main():
    rs = rows()
    P.RESULTS.mkdir(parents=True, exist_ok=True)
    cols = ["model", "group", "stage", "verdict", "reason", "first10_loss", "last10_loss", "metric", "value", "gpu_h",
            "date"]
    with open(P.RESULTS / "s_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rs)
    brief = "--brief" in sys.argv
    n = {k: sum(1 for r in rs if r["verdict"].startswith(k)) for k in ("pass", "fail", "blocked", "running")}
    print(f"S_TABLE {len(rs)} jobs | pass {n['pass']} fail {n['fail']} blocked {n['blocked']} running {n['running']} "
          f"| GPU-h {sum(r['gpu_h'] or 0 for r in rs):.1f} | {P.RESULTS / 's_table.csv'}")
    show = rs
    if brief:
        bad = [r for r in rs if not r["verdict"].startswith("pass")]
        show = bad + [r for r in rs if r["verdict"].startswith("pass")][-8:]
    for r in show:
        print(f"{r['model']:<16}{r['group']:<5}{r['verdict']:<22}{r['metric']:<18}{str(r['value']):<8}"
              f"loss {r['first10_loss']}->{r['last10_loss']}  {r['gpu_h']}h  {fmt_extra(r['_extra'])} {r['reason']}")


if __name__ == "__main__":
    main()

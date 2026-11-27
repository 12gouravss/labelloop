"""Paired comparison of two simulate_clicks runs on the same instances, with 95% bootstrap confidence intervals.

    python -m eval.compare_runs results/dev3/tiny_box results/dev3/large_box

Both runs must cover the same instances (same --split / --min-area / --seed); they are matched by annotation id.
For each metric we report mean(B) - mean(A) and a 95% CI from resampling *instances* (paired bootstrap), plus how
many instances got better / worse. A CI that excludes 0 means the difference is unlikely to be noise on this set.
Lower is better for NoC; higher is better for IoU.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_METRICS = ["noc@85", "noc@90", "iou@1", "iou@10"]


def load(run_dir: str) -> dict[str, dict]:
    with open(Path(run_dir) / "per_instance.csv") as f:
        return {r["ann_id"]: r for r in csv.DictReader(f)}


def paired_ci(diff: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of mean(diff), resampling paired differences."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a: dict[str, dict], b: dict[str, dict], metrics: list[str], group: str | None = None) -> dict:
    ids = sorted(set(a) & set(b))
    if len(ids) != len(a) or len(ids) != len(b):
        raise SystemExit(f"Runs cover different instances ({len(a)} vs {len(b)}, {len(ids)} shared): "
                         "use the same --split, --min-area, --categories and --seed for both.")
    groups = {"all": ids}
    if group:
        for i in ids:
            groups.setdefault(a[i][group], []).append(i)
    out: dict = {}
    for g, gid in groups.items():
        out[g] = {"n": len(gid)}
        for m in metrics:
            va = np.array([float(a[i][m]) for i in gid])
            vb = np.array([float(b[i][m]) for i in gid])
            d = vb - va
            lo, hi = paired_ci(d)
            better = int((d < 0).sum() if m.startswith("noc") else (d > 0).sum())
            worse = int((d > 0).sum() if m.startswith("noc") else (d < 0).sum())
            out[g][m] = {"A": round(float(va.mean()), 4), "B": round(float(vb.mean()), 4),
                         "diff": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
                         "significant": bool(lo > 0 or hi < 0), "better": better, "worse": worse}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--by", default="size", help="per_instance.csv column to break down by ('' for none)")
    ap.add_argument("--json", help="also write the result to this file")
    args = ap.parse_args()
    res = compare(load(args.run_a), load(args.run_b), args.metrics, args.by or None)
    print(f"A = {args.run_a}\nB = {args.run_b}\n")
    print(f"{'group':8} {'n':>4}  {'metric':7} {'A':>7} {'B':>7} {'B-A':>8}  {'95% CI':>18}  sig  better/worse")
    for g, r in res.items():
        for m in args.metrics:
            x = r[m]
            print(f"{g:8} {r['n']:4}  {m:7} {x['A']:7.3f} {x['B']:7.3f} {x['diff']:+8.3f}  "
                  f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]  {'yes' if x['significant'] else ' no'}  "
                  f"{x['better']}/{x['worse']}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

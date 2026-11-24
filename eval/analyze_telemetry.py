"""Effort analysis from the telemetry events: manual vs. assisted annotation.

    curl localhost:8080/api/projects/1/events > events.json
    python -m eval.analyze_telemetry events.json

Unit of analysis = one (session, image). Active time sums the gaps between consecutive events, with each gap
capped (default 30 s) so that coffee breaks do not count as annotation time.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

CLICK_TYPES = {"click_pos", "click_neg", "polygon_vertex", "box_drawn"}
COMMIT_TYPES = {"annotation_commit"}


def per_image_stats(events: list[dict], idle_cap_s: float = 30.0) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in events:
        if e.get("image_id") is not None:
            groups[(e["session_id"], e["image_id"], e["mode"])].append(e)
    rows = []
    for (session, image, mode), evs in groups.items():
        evs.sort(key=lambda e: e["client_ts"])
        ts = np.array([e["client_ts"] for e in evs]) / 1000.0
        active = float(np.minimum(np.diff(ts), idle_cap_s).sum()) if len(ts) > 1 else 0.0
        commits = [e for e in evs if e["type"] in COMMIT_TYPES]
        if not commits:
            continue  # nothing was annotated on this image in this session
        rows.append({
            "session": session, "image": image, "mode": mode,
            "active_s": active,
            "interactions": sum(e["type"] in CLICK_TYPES for e in evs),
            "annotations": len(commits),
            "ai_accepted": sum(e.get("payload", {}).get("source") not in (None, "manual") for e in commits),
        })
    return rows


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for mode in ("manual", "assisted"):
        r = [x for x in rows if x["mode"] == mode]
        if not r:
            continue
        per_ann_time = np.array([x["active_s"] / x["annotations"] for x in r])
        per_ann_clicks = np.array([x["interactions"] / x["annotations"] for x in r])
        out[mode] = {
            "n_images": len(r),
            "sec_per_annotation": {"mean": float(per_ann_time.mean()), "median": float(np.median(per_ann_time))},
            "interactions_per_annotation": {"mean": float(per_ann_clicks.mean())},
            "ai_accept_rate": float(sum(x["ai_accepted"] for x in r) / sum(x["annotations"] for x in r)),
        }
    if "manual" in out and "assisted" in out:
        t = {m: np.array([x["active_s"] / x["annotations"] for x in rows if x["mode"] == m]) for m in out}
        lo, hi = bootstrap_ci(t["manual"], t["assisted"])
        out["time_saved"] = {
            "mean_sec_per_annotation_manual_minus_assisted": float(t["manual"].mean() - t["assisted"].mean()),
            "ci95": [lo, hi],
            "relative_reduction": float(1 - t["assisted"].mean() / t["manual"].mean()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events_json")
    ap.add_argument("--idle-cap", type=float, default=30.0)
    args = ap.parse_args()
    events = json.load(open(args.events_json))
    print(json.dumps(summarize(per_image_stats(events, args.idle_cap)), indent=2))


if __name__ == "__main__":
    main()

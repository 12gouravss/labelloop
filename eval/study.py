"""Manual vs. AI-assisted annotation study (works with a single annotator).

Design (within-subject, no image is ever labelled twice):
  * 3 warm-up images (not scored), then 40 study images from the benchmark's *test* split (never used for tuning),
    each with 1-4 objects of the project classes, so a block takes ~10-20 minutes.
  * The 40 images are split into two balanced sets (object count, object size, class). Each set is cut into two
    halves and labelled in four blocks: manual -> assisted -> assisted -> manual (ABBA), so getting faster over the
    session (practice) affects both modes equally. Which set is manual is decided by --seed.
  * Effort comes from the app's telemetry (active time with 30 s idle cap, actions); quality is the IoU of every
    exported label against the hidden COCO ground truth (Hungarian matching per image and class).

    python -m eval.study prepare --coco data_eval/coco_subset/instances_subset.json \
        --images data_eval/coco_subset/images --out data_eval/study
    ... label the images in the app (docs/USER_STUDY.md) ...
    python -m eval.study analyze --study data_eval/study --events events.json --images-json images.json \
        --export annotations.json
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval.analyze_telemetry import bootstrap_ci, per_image_stats
from eval.simulate_clicks import dev_images, load_instances, size_bucket

BLOCKS = [("B1", "manual"), ("B2", "assisted"), ("B3", "assisted"), ("B4", "manual")]
SEEN_IN_CHAT = {"000000343218.jpg", "000000569917.jpg", "000000246454.jpg"}  # shown during development: excluded


# ------------------------------------------------------------------------------------------------------- prepare
def candidate_images(coco_path: Path, min_area: float, dev_frac: float, seed: int, max_objects: int) -> list[dict]:
    """Test-split images whose objects are all >= min_area (no tiny ambiguous ones), with 1..max_objects objects.
    The dev split is computed exactly as in simulate_clicks (same filtering), so no tuning image leaks in."""
    coco = json.loads(Path(coco_path).read_text())
    items = list(load_instances(Path(coco_path), min_area, None))
    dev = dev_images([im["id"] for im, _, _ in items], dev_frac, seed)
    per_image: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        per_image[a["image_id"]].append(a)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    out = []
    for im in coco["images"]:
        anns = per_image.get(im["id"], [])
        if im["id"] in dev or im["file_name"] in SEEN_IN_CHAT or not anns:
            continue
        if any(a.get("iscrowd") or a["area"] < min_area for a in anns) or len(anns) > max_objects:
            continue
        out.append({"image": im, "anns": anns, "n": len(anns), "area": sum(a["area"] for a in anns),
                    "classes": Counter(cats[a["category_id"]] for a in anns),
                    "small": sum(size_bucket(a["area"]) == "small" for a in anns)})
    return out


def balanced_split(cands: list[dict], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Pick n images and split them into two sets with similar object count, size and class mix (serpentine deal)."""
    rng = random.Random(seed)
    pool = sorted(cands, key=lambda c: (c["n"], c["small"], c["area"], c["image"]["id"]))
    if len(pool) < n:
        raise SystemExit(f"Only {len(pool)} suitable test images; lower --n or raise --max-objects.")
    # take n spread evenly over the sorted pool, so easy and hard images are both represented
    step = len(pool) / n
    chosen = [pool[int(i * step)] for i in range(n)]
    a, b = [], []
    for i in range(0, n, 2):  # pairs of similar images: one to each set, order randomized
        pair = chosen[i:i + 2]
        rng.shuffle(pair)
        a.append(pair[0])
        if len(pair) > 1:
            b.append(pair[1])
    return a, b


def prepare(args) -> None:
    coco = json.loads(Path(args.coco).read_text())
    cands = candidate_images(Path(args.coco), args.min_area, args.dev_frac, args.seed, args.max_objects)
    rng = random.Random(args.seed + 7)
    rng.shuffle(cands)
    warm, rest = cands[: args.warmup], cands[args.warmup:]
    set_x, set_y = balanced_split(rest, args.n, args.seed)
    manual_set, assisted_set = (set_x, set_y) if rng.random() < 0.5 else (set_y, set_x)
    for s in (manual_set, assisted_set):
        rng.shuffle(s)
    h = len(manual_set) // 2
    blocks = {"B0": [("warmup", c) for c in warm],
              "B1": [("manual", c) for c in manual_set[:h]], "B2": [("assisted", c) for c in assisted_set[:h]],
              "B3": [("assisted", c) for c in assisted_set[h:]], "B4": [("manual", c) for c in manual_set[h:]]}

    out = Path(args.out)
    up = out / "upload"
    if up.exists():
        raise SystemExit(f"{up} exists already; delete it (or pick another --out) to prepare a new study.")
    up.mkdir(parents=True)
    rows, gold_images, gold_anns = [], [], []
    for block, entries in blocks.items():
        for i, (mode, c) in enumerate(entries, 1):
            im = c["image"]
            name = f"{block}-{mode.upper()}_{i:02d}_{im['file_name']}"
            shutil.copy(Path(args.images) / im["file_name"], up / name)
            rows.append({"file": name, "block": block, "planned_mode": mode, "coco_file": im["file_name"],
                         "objects": c["n"], "small_objects": c["small"],
                         "classes": " ".join(sorted(c["classes"]))})
            gold_images.append({**im, "file_name": name})
            gold_anns += c["anns"]
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gold = {"images": gold_images, "annotations": gold_anns, "categories": coco["categories"],
            "licenses": coco.get("licenses", []), "info": {"description": "user-study gold (hidden while labelling)"}}
    (out / "gold.json").write_text(json.dumps(gold))
    print(f"Prepared {len(rows)} images in {up}  (manifest.csv, gold.json in {out})")
    for b, entries in blocks.items():
        objs = sum(c["n"] for _, c in entries)
        small = sum(c["small"] for _, c in entries)
        mode = entries[0][0] if entries else "-"
        print(f"  {b} {mode:9} {len(entries):2} images, {objs:3} objects ({small} small)")
    print("Classes used:", " ".join(sorted({cl for r in rows for cl in r["classes"].split()})))


# ------------------------------------------------------------------------------------------------------- analyze
def poly_iou_matrix(preds: list[dict], golds: list[dict], h: int, w: int) -> np.ndarray:
    from pycocotools import mask as mu

    def rle(seg):
        return mu.merge(mu.frPyObjects(seg, h, w)) if isinstance(seg, list) else seg

    if not preds or not golds:
        return np.zeros((len(preds), len(golds)))
    p = [rle(x["segmentation"]) for x in preds]
    g = [rle(x["segmentation"]) for x in golds]
    return np.asarray(mu.iou(p, g, [0] * len(g)))


def match_image(preds: list[dict], golds: list[dict], h: int, w: int, thr: float = 0.5) -> dict:
    """Hungarian matching on mask IoU, same class only. Missed gold objects count as IoU 0."""
    from scipy.optimize import linear_sum_assignment

    m = poly_iou_matrix(preds, golds, h, w)
    same = np.array([[p["category_name"] == g["category_name"] for g in golds] for p in preds], bool).reshape(m.shape)
    score = np.where(same, m, 0.0)
    per_gold = np.zeros(len(golds))
    matched_pred: set[int] = set()
    if score.size:
        r, c = linear_sum_assignment(-score)
        for i, j in zip(r, c, strict=True):
            if score[i, j] >= thr:
                per_gold[j] = score[i, j]
                matched_pred.add(i)
    wrong_class = 0
    if m.size:  # an unmatched prediction that overlaps an unmatched gold object of another class
        for i in set(range(len(preds))) - matched_pred:
            j = int(m[i].argmax())
            if m[i, j] >= thr and per_gold[j] == 0 and not same[i, j]:
                wrong_class += 1
    return {"iou_per_gold": per_gold.tolist(), "missed": int((per_gold == 0).sum()),
            "extra": len(preds) - len(matched_pred) - wrong_class, "wrong_class": wrong_class}


def analyze(args) -> dict:
    study = Path(args.study)
    manifest = {r["file"]: r for r in csv.DictReader(open(study / "manifest.csv"))}
    excluded = sorted(f for f in manifest if any(f.startswith(x) for x in (getattr(args, "exclude", None) or [])))
    for f in excluded:  # sensitivity analysis: leave these images out entirely (reported in the summary)
        del manifest[f]
    gold = json.loads((study / "gold.json").read_text())
    export = json.loads(Path(args.export).read_text())
    app_images = {im["id"]: im["filename"] for im in json.loads(Path(args.images_json).read_text())}
    events = json.loads(Path(args.events).read_text())

    # ---- effort (telemetry), recorded mode is the truth; warn when it differs from the plan
    rows = per_image_stats([e for e in events if app_images.get(e.get("image_id")) in manifest], args.idle_cap)
    per_file: dict[str, dict] = {}
    for r in rows:
        f = app_images[r["image"]]
        acc = per_file.setdefault(f, {"active_s": 0.0, "interactions": 0, "modes": set()})
        acc["active_s"] += r["active_s"]
        acc["interactions"] += r["interactions"]
        acc["modes"].add(r["mode"])
    warnings = []
    for f, acc in per_file.items():
        planned = manifest[f]["planned_mode"]
        if planned != "warmup" and acc["modes"] != {planned}:
            warnings.append(f"{f}: planned {planned}, recorded {sorted(acc['modes'])}")
    missing = [f for f, r in manifest.items() if r["planned_mode"] != "warmup" and f not in per_file]

    # ---- quality vs gold
    cats = {c["id"]: c["name"] for c in gold["categories"]}
    exp_cats = {c["id"]: c["name"] for c in export["categories"]}
    gold_by_file: dict[str, list] = defaultdict(list)
    gim = {im["id"]: im for im in gold["images"]}
    for a in gold["annotations"]:
        gold_by_file[gim[a["image_id"]]["file_name"]].append({**a, "category_name": cats[a["category_id"]]})
    eim = {im["id"]: im for im in export["images"]}
    pred_by_file: dict[str, list] = defaultdict(list)
    for a in export["annotations"]:
        pred_by_file[eim[a["image_id"]]["file_name"]].append({**a, "category_name": exp_cats[a["category_id"]]})

    per_image = []
    for f, r in manifest.items():
        if r["planned_mode"] == "warmup" or f not in per_file:
            continue
        im = next(x for x in gold["images"] if x["file_name"] == f)
        q = match_image(pred_by_file.get(f, []), gold_by_file[f], im["height"], im["width"])
        n = int(r["objects"])
        per_image.append({"file": f, "block": r["block"], "mode": r["planned_mode"], "objects": n,
                          "small_objects": int(r["small_objects"]),
                          "sec_per_object": per_file[f]["active_s"] / n,
                          "actions_per_object": per_file[f]["interactions"] / n,
                          "mean_iou": float(np.mean(q["iou_per_gold"])), **q})

    def summary(rs: list[dict]) -> dict:
        if not rs:
            return {}
        return {"images": len(rs), "objects": sum(x["objects"] for x in rs),
                "sec_per_object": round(float(np.mean([x["sec_per_object"] for x in rs])), 2),
                "sec_per_object_median": round(float(np.median([x["sec_per_object"] for x in rs])), 2),
                "actions_per_object": round(float(np.mean([x["actions_per_object"] for x in rs])), 2),
                "mean_iou_vs_gold": round(float(np.mean([v for x in rs for v in x["iou_per_gold"]])), 4),
                "missed": sum(x["missed"] for x in rs), "extra": sum(x["extra"] for x in rs),
                "wrong_class": sum(x["wrong_class"] for x in rs)}

    res: dict = {"by_mode": {m: summary([x for x in per_image if x["mode"] == m]) for m in ("manual", "assisted")},
                 "by_block": {b: summary([x for x in per_image if x["block"] == b]) for b, _ in BLOCKS}}
    man = [x for x in per_image if x["mode"] == "manual"]
    ass = [x for x in per_image if x["mode"] == "assisted"]
    if man and ass:
        for key in ("sec_per_object", "actions_per_object", "mean_iou"):
            a = np.array([x[key] for x in man])
            b = np.array([x[key] for x in ass])
            lo, hi = bootstrap_ci(a, b)
            res.setdefault("manual_minus_assisted", {})[key] = {
                "diff": round(float(a.mean() - b.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
                "relative": round(float(1 - b.mean() / a.mean()), 4) if a.mean() else None}
    # failure cases: assisted images that were slow or inaccurate relative to the manual median
    if man and ass:
        med_t = float(np.median([x["sec_per_object"] for x in man]))
        res["failure_cases"] = sorted(
            [{"file": x["file"], "sec_per_object": round(x["sec_per_object"], 1), "mean_iou": round(x["mean_iou"], 3),
              "missed": x["missed"], "extra": x["extra"],
              "why": ", ".join(w for w, c in (("slower than manual median", x["sec_per_object"] > med_t),
                                               ("IoU < 0.8", x["mean_iou"] < 0.8), ("missed object", x["missed"] > 0))
                               if c)}
             for x in ass if x["sec_per_object"] > med_t or x["mean_iou"] < 0.8 or x["missed"] > 0],
            key=lambda d: d["mean_iou"])
    res["warnings"] = warnings + [f"not labelled: {f}" for f in missing]
    res["excluded"] = excluded
    out = Path(args.out) if args.out else study / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "study_summary.json").write_text(json.dumps(res, indent=2))
    with open(out / "study_per_image.csv", "w", newline="") as f:
        keys = [k for k in per_image[0] if k != "iou_per_gold"] if per_image else []
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_image)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--coco", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", default="data_eval/study")
    p.add_argument("--n", type=int, default=40, help="scored images (even number)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--max-objects", type=int, default=4)
    p.add_argument("--min-area", type=float, default=100.0, help="must match the benchmark's dev/test split")
    p.add_argument("--dev-frac", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("--study", default="data_eval/study")
    a.add_argument("--events", required=True, help="curl localhost:8080/api/projects/<id>/events")
    a.add_argument("--images-json", required=True, help="curl localhost:8080/api/projects/<id>/images")
    a.add_argument("--export", required=True, help="annotations.json from the app's COCO export")
    a.add_argument("--idle-cap", type=float, default=30.0)
    a.add_argument("--exclude", nargs="*", help="file-name prefixes to leave out (sensitivity analysis)")
    a.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    else:
        print(json.dumps(analyze(args), indent=2))


if __name__ == "__main__":
    main()

"""Reproducible interactive-segmentation benchmark with simulated (oracle) clicks.

    python -m eval.simulate_clicks --coco path/to/instances.json --images path/to/images \
        --backend sam2 --split dev --out results/sam2

For each ground-truth instance, the first interaction is a click (or, with --first-prompt box, a drag box), then
clicks are placed by the standard oracle policy (see metrics.next_click); the backend predicts a mask after every
interaction. We record IoU per interaction, NoC@85/90 and failure rate.

Dev/test split is by *image* (no image contributes to both): image ids are shuffled with --seed and the first
--dev-frac of them form the *dev* set (tune on it); the rest form the *test* set (report on it once, at the end).
The split does not depend on --min-area or --categories. Results are also broken down by COCO object size
(small < 32^2 px, medium < 96^2, large), since small objects are where interactive segmentation struggles most.

This is a *model* benchmark (no human noise): it complements, and does not replace, the user study.
"""
import argparse
import csv
import heapq
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eval.metrics import first_click, iou, next_click, noc
from model_service.app.backends import Click, create_backend, mask_to_polygons


def load_instances(coco_path: Path, min_area: float, categories: set[str] | None):
    coco = json.loads(coco_path.read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    for a in coco["annotations"]:
        if a.get("iscrowd") or a["area"] < min_area or not a.get("segmentation"):
            continue
        if categories and cats[a["category_id"]] not in categories:
            continue
        yield imgs[a["image_id"]], cats[a["category_id"]], a


def polygons_to_mask(segmentation, h: int, w: int) -> np.ndarray:
    """Rasterize COCO polygons exactly as the official COCO API does (pycocotools); OpenCV's fillPoly treats edge
    pixels differently, which costs several IoU points on small objects. Falls back to OpenCV if not installed."""
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return _polygons_to_mask_cv2(segmentation, h, w)
    rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, h, w))
    return mask_utils.decode(rle).astype(bool)


def saved_mask(pred: np.ndarray, mode: str) -> np.ndarray:
    """What the app would actually store: 'raw' = the model mask; 'polygon' = largest piece only (the app before
    multi-polygon support); 'polygons' = all pieces. Rasterized back with the same COCO rasterizer as the GT."""
    if mode == "raw":
        return pred
    h, w = pred.shape
    polys = mask_to_polygons(pred)
    if mode == "polygon":
        polys = polys[:1]
    flat = [[c for x, y in p for c in (x, y)] for p in polys]
    return polygons_to_mask(flat, h, w) if flat else np.zeros_like(pred)


def gt_rasterizer() -> str:
    try:
        import pycocotools  # noqa: F401
        return "pycocotools"
    except ImportError:
        return "opencv"


def _polygons_to_mask_cv2(segmentation, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for poly in segmentation:
        pts = np.array(poly, np.float32).reshape(-1, 2)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def oracle_box(gt: np.ndarray, jitter: float, rng: random.Random) -> list[float]:
    """Tight box around the GT mask (x1, y1, x2, y2); each side moved by up to `jitter` x box size, like a human."""
    ys, xs = np.nonzero(gt)
    x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
    bw, bh = x2 - x1, y2 - y1
    if jitter:
        x1 += rng.uniform(-jitter, jitter) * bw
        x2 += rng.uniform(-jitter, jitter) * bw
        y1 += rng.uniform(-jitter, jitter) * bh
        y2 += rng.uniform(-jitter, jitter) * bh
    h, w = gt.shape
    return [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)]


def dev_images(image_ids, dev_frac: float, seed: int) -> set:
    ids = sorted(set(image_ids))
    random.Random(seed).shuffle(ids)
    return set(ids[: round(len(ids) * dev_frac)])


def select_items(items: list, split: str, dev_frac: float, n: int, seed: int) -> list:
    dev = dev_images([im["id"] for im, _, _ in items], dev_frac, seed)
    if split == "dev":
        items = [it for it in items if it[0]["id"] in dev]
    elif split == "test":
        items = [it for it in items if it[0]["id"] not in dev]
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def size_bucket(area: float) -> str:
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def save_overlay(path: Path, image: np.ndarray, gt: np.ndarray, first: np.ndarray, last: np.ndarray,
                 clicks: list[Click], box, title: str) -> None:
    n_first = 0 if box is not None else 1  # clicks that existed when the first prediction was made
    """Three panels: ground truth | prediction after the 1st interaction | after the last. Green = GT outline,
    red fill = prediction, white/black dots = positive/negative clicks."""
    panels = []
    for k, (pred, cl) in enumerate(((None, []), (first, clicks[:n_first]), (last, clicks))):
        im = image.copy()
        if pred is not None:
            im[pred] = (0.5 * im[pred] + 0.5 * np.array([230, 30, 30])).astype(np.uint8)
        cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnts, -1, (0, 230, 0), 2)
        if box is not None and k > 0:
            cv2.rectangle(im, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 200, 0), 2)
        for c in cl:
            color = (255, 255, 255) if c.label == 1 else (0, 0, 0)
            cv2.circle(im, (int(c.x), int(c.y)), 6, color, -1)
            cv2.circle(im, (int(c.x), int(c.y)), 6, (255, 0, 255), 2)
        panels.append(im)
    out = np.concatenate(panels, axis=1)
    out = np.concatenate([np.full((28, out.shape[1], 3), 255, np.uint8), out], axis=0)
    cv2.putText(out, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    Image.fromarray(out).save(path)


def run(args) -> dict:
    g = lambda name, default=None: getattr(args, name, default)  # noqa: E731 (older callers pass fewer args)
    first_mask = g("first_mask", "largest")
    zoom = g("zoom", False)
    opts = {"multimask_first": first_mask != "single",
            "first_select": "score" if first_mask == "single" else first_mask,
            "mask_feedback": not g("no_mask_feedback", False), "model_id": g("model_id"), "zoom": zoom}
    backend = create_backend(args.backend, **(opts if args.backend == "sam2" else {}))
    score_mode = g("score", "raw")
    first_prompt, jitter, save_worst = g("first_prompt", "click"), g("box_jitter", 0.0), g("save_worst", 0)
    items = list(load_instances(Path(args.coco), args.min_area, set(args.categories) if args.categories else None))
    items = select_items(items, g("split", "all"), g("dev_frac", 0.3), args.n, args.seed)
    rng = random.Random(args.seed + 1)

    t_prepare, t_predict = [], []
    rows, per_click, worst = [], [], []  # worst: heap of (-final_iou, k, payload) keeping the lowest final IoUs
    for k, (im, cat, ann) in enumerate(items):
        image = np.asarray(Image.open(Path(args.images) / im["file_name"]).convert("RGB"))
        h, w = image.shape[:2]
        gt = polygons_to_mask(ann["segmentation"], h, w)
        if not gt.any():
            continue
        t0 = time.perf_counter()
        if not backend.prepare(f"{im['id']}", image):
            t_prepare.append(time.perf_counter() - t0)
        clicks: list[Click] = []
        box = oracle_box(gt, jitter, rng) if first_prompt == "box" else None
        pred = np.zeros_like(gt)
        ious: list[float] = []
        first_pred = None
        for i in range(args.max_clicks):
            if i > 0 or box is None:
                x, y, lab = first_click(gt) if (i == 0 and box is None) else next_click(gt, pred)
                clicks.append(Click(x, y, lab))
            t0 = time.perf_counter()
            pred = backend.predict(f"{im['id']}", clicks, box).mask
            t_predict.append(time.perf_counter() - t0)
            pred = saved_mask(pred, score_mode)
            first_pred = pred if first_pred is None else first_pred
            ious.append(iou(pred, gt))
            if ious[-1] >= max(args.thresholds):
                ious += [ious[-1]] * (args.max_clicks - len(ious))  # converged; hold the value (standard)
                break
        rows.append({"image": im["file_name"], "category": cat, "ann_id": ann["id"], "area": ann["area"],
                     "size": size_bucket(ann["area"]),
                     **{f"iou@{j + 1}": round(v, 4) for j, v in enumerate(ious)},
                     **{f"noc@{int(t * 100)}": noc(ious, t, args.max_clicks) for t in args.thresholds}})
        per_click.append(ious)
        if save_worst:
            item = (-ious[-1], k, (im["file_name"], cat, ann["id"], image, gt, first_pred, pred, list(clicks), box,
                                   ious[0], ious[-1]))
            if len(worst) < save_worst:
                heapq.heappush(worst, item)
            elif item > worst[0]:
                heapq.heapreplace(worst, item)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(items)} instances")

    arr = np.array(per_click)
    summary = {"backend": backend.name, "device": backend.device, "n_instances": len(rows),
               "split": g("split", "all"), "first_prompt": first_prompt, "max_clicks": args.max_clicks,
               "gt_rasterizer": gt_rasterizer(), "score": score_mode,
               "seed": args.seed,
               **({"sam2_options": {**opts, "model_id": backend.model_id}} if args.backend == "sam2" else {}),
               "mIoU_by_click": {str(j + 1): round(float(arr[:, j].mean()), 4) for j in range(arr.shape[1])}}
    if first_prompt == "box":
        summary["box_jitter"] = jitter
    summary["latency_ms"] = {"encode_image_mean": round(1000 * float(np.mean(t_prepare)), 1) if t_prepare else None,
                             "per_interaction_mean": round(1000 * float(np.mean(t_predict)), 1) if t_predict else None}
    t85 = 0.85 if 0.85 in args.thresholds else args.thresholds[0]
    summary["by_size"] = {}
    for b in ("small", "medium", "large"):
        idx = [i for i, r in enumerate(rows) if r["size"] == b]
        if idx:
            sub = arr[idx]
            nocs = np.array([rows[i][f"noc@{int(t85 * 100)}"] for i in idx])
            summary["by_size"][b] = {"n": len(idx), "iou@1": round(float(sub[:, 0].mean()), 4),
                                     f"iou@{arr.shape[1]}": round(float(sub[:, -1].mean()), 4),
                                     f"NoC@{int(t85 * 100)}": round(float(nocs.mean()), 2),
                                     "failure_rate": round(float((nocs >= args.max_clicks).mean()), 3)}
    for t in args.thresholds:
        n = np.array([r[f"noc@{int(t * 100)}"] for r in rows])
        summary[f"NoC@{int(t * 100)}"] = {"mean": round(float(n.mean()), 3),
                                          "failure_rate": round(float((n >= args.max_clicks).mean()), 4)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_instance.csv", "w", newline="") as f:
        cols = sorted({c for r in rows for c in r}, key=lambda c: (c.startswith(("iou", "noc")), c))
        wr = csv.DictWriter(f, fieldnames=cols, restval="")
        wr.writeheader()
        wr.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if worst:
        (out / "worst").mkdir(exist_ok=True)
        ranked = sorted(worst, reverse=True)  # lowest final IoU first
        for rank, (_, _, (fname, cat, aid, image, gt, p1, pl, cl, bx, i1, il)) in enumerate(ranked):
            save_overlay(out / "worst" / f"{rank + 1:02d}_{cat}_{aid}.png", image, gt, p1, pl, cl, bx,
                         f"{cat} ann {aid} ({fname})  IoU first {i1:.2f} -> last {il:.2f}  | GT / first / last")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--backend", default="grabcut", choices=["grabcut", "sam2"])
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--dev-frac", type=float, default=0.3, help="fraction of images in the dev split")
    ap.add_argument("--n", type=int, default=0, help="cap on instances (0 = whole split)")
    ap.add_argument("--max-clicks", type=int, default=10)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.85, 0.90])
    ap.add_argument("--min-area", type=float, default=1000.0, help="skip tiny instances (pixels^2)")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first-prompt", choices=["click", "box"], default="click")
    ap.add_argument("--box-jitter", type=float, default=0.0, help="box sides moved by up to this x box size")
    ap.add_argument("--model-id", help="sam2: HF model id, e.g. facebook/sam2.1-hiera-small")
    ap.add_argument("--first-mask", choices=["largest", "score", "single"], default="largest",
                    help="sam2, 1st click: largest of 3 candidates, best-scored of 3, or a single mask")
    ap.add_argument("--no-mask-feedback", action="store_true", help="sam2 ablation: don't feed back previous mask")
    ap.add_argument("--zoom", action="store_true", help="sam2: zoom-in refinement for small objects")
    ap.add_argument("--score", choices=["raw", "polygon", "polygons"], default="raw",
                    help="score the raw mask, or what the app saves: largest polygon only / all polygons")
    ap.add_argument("--save-worst", type=int, default=0, help="save overlays of the K lowest-final-IoU instances")
    ap.add_argument("--out", default="results/run")
    print(json.dumps(run(ap.parse_args()), indent=2))


if __name__ == "__main__":
    main()

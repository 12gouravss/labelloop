"""Learning curve: how the label suggestion improves as the user labels more objects per label.

For every image, the simulated project holds K labelled objects per label from *other* images, and the app's own
method (learning from the user's labels with the self-check, eval_assist.calibrated_eval) names the image's objects.
K = 0 is the label names alone. Object features are computed once per dataset and no detector is run, so this takes
minutes, not hours.

  PYTHONPATH=. python -m eval.learning_curve --out results/learning_curve

Writes <out>/learning_curve.json (all numbers) and <out>/learning_curve.csv (one row per dataset and K).
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from eval import eval_assist

DOMAINS = ["brain-tumor-m2pbp", "stomata-cells", "document-parts", "flir-camera-objects", "cloud-types",
           "circuit-elements"]


def embed_dataset(embedder, coco: Path, images: Path, split: str, min_area: float, seed: int):
    imgs, per_image, labels = eval_assist.load(coco, min_area)
    ids = [i for i in eval_assist.split_images(per_image.keys(), split, 0.3, seed) if per_image[i]]
    emb, y, groups = [], [], []
    for iid in ids:
        ev = [g for g in per_image[iid] if g["eval"]]
        if not ev:
            continue
        image = np.asarray(Image.open(images / imgs[iid]["file_name"]).convert("RGB"))
        for i in range(0, len(ev), 32):
            emb.append(embedder.image(image, [g["box"] for g in ev[i:i + 32]]))
        y += [g["label"] for g in ev]
        groups += [iid] * len(ev)
    labels = sorted(set(y))
    return np.concatenate(emb), y, groups, labels


def curve(embedder, emb, y, groups, labels, shots: list[int], seed: int) -> dict:
    text = embedder.text(labels)
    names, _ = eval_assist.suggestion_eval(emb, y, groups, text, labels, embedder.scale, [0], seed)
    learned = eval_assist.calibrated_eval(emb, y, groups, text, labels, embedder.scale, [k for k in shots if k], seed)
    per_label = Counter(y)
    out = {"objects": len(y), "images": len(set(groups)), "labels": labels,
           "fewest_objects_per_label": min(per_label.values()),
           "k": {"0": {"top1": names["shots_0"]["top1"], "auto_used": 0.0, "auto_right": None}}}
    for k in shots:
        if k:
            r = learned[f"shots_{k}"]
            out["k"][str(k)] = {"top1": r["top1"], "auto_used": r["auto_used"], "auto_right": r["auto_right"],
                                "method": max(r["methods"], key=r["methods"].get) if r["methods"] else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default="data_eval/coco_subset/instances_subset.json")
    ap.add_argument("--coco-images", default="data_eval/coco_subset/images")
    ap.add_argument("--rf100", default="data_eval/rf100")
    ap.add_argument("--datasets", nargs="*", default=DOMAINS)
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20, 40])
    ap.add_argument("--min-area", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/learning_curve")
    args = ap.parse_args()

    from model_service.app.assist.models import Embedder
    embedder = Embedder()
    sets = [("COCO (dev)", Path(args.coco), Path(args.coco_images), "dev")]
    root = Path(args.rf100)
    sets += [(d, root / d / "instances.json", root / d / "images", "all") for d in args.datasets]

    results = {}
    for name, coco, images, split in sets:
        if not coco.exists():
            print(f"skip {name}: {coco} not found")
            continue
        t0 = time.perf_counter()
        emb, y, groups, labels = embed_dataset(embedder, coco, images, split, args.min_area, args.seed)
        results[name] = curve(embedder, emb, y, groups, labels, args.shots, args.seed)
        ks = "  ".join(f"K={k}: {v['top1']:.2f}" for k, v in results[name]["k"].items())
        print(f"{name:22s} {len(y):5d} objects  {ks}  ({time.perf_counter() - t0:.0f} s)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "learning_curve.json").write_text(json.dumps({"shots": args.shots, "seed": args.seed, "datasets": results},
                                                        indent=2) + "\n")
    with (out / "learning_curve.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "k_per_label", "top1", "auto_used", "auto_right", "method"])
        for name, r in results.items():
            for k, v in r["k"].items():
                w.writerow([name, k, v["top1"], v["auto_used"], v["auto_right"], v.get("method")])
    print(f"wrote {out / 'learning_curve.json'}")


if __name__ == "__main__":
    main()

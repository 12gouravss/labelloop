"""Download Roboflow 100 datasets (CC BY 4.0; Ciaglia et al., 2022, arXiv:2211.13523) from their Hugging Face
mirrors and convert a sample to COCO format, so eval/eval_assist.py can measure the label-assist features on image
domains far from COCO (medical, microscopy, documents, thermal, aerial, ...).

Only the chosen split is downloaded. Thresholds in the app were set on COCO; these datasets are used for testing only.

  python -m eval.prepare_rf100 --datasets brain-tumor-m2pbp stomata-cells document-parts flir-camera-objects \\
      cloud-types circuit-elements --max-images 60 --out data_eval/rf100
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image

DEFAULT = ["brain-tumor-m2pbp", "stomata-cells", "document-parts", "flir-camera-objects", "cloud-types",
           "circuit-elements"]
MIRROR = "LibreYOLO"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def class_names(data_yaml: Path) -> list[str]:
    import yaml

    names = yaml.safe_load(data_yaml.read_text())["names"]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    return [str(n) for n in names]


def yolo_to_coco_anns(label_file: Path, width: int, height: int) -> list[dict]:
    """YOLO lines 'cls cx cy w h' (normalized) -> COCO bbox; 'cls x1 y1 x2 y2 ...' (YOLO-seg) -> polygon + bbox."""
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        cls, nums = int(float(v[0])), [float(x) for x in v[1:]]
        if len(nums) == 4:
            cx, cy, w, h = nums
            x, y, bw, bh = (cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height
            seg = []
        else:
            xs, ys = [p * width for p in nums[0::2]], [p * height for p in nums[1::2]]
            x, y, bw, bh = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
            seg = [[round(c, 2) for xy in zip(xs, ys, strict=False) for c in xy]]
        x, y = max(0.0, x), max(0.0, y)
        bw, bh = min(bw, width - x), min(bh, height - y)
        if bw <= 1 or bh <= 1:
            continue
        out.append({"category_id": cls + 1, "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2), "iscrowd": 0, "segmentation": seg})
    return out


def convert(src: Path, name: str, split: str, max_images: int, seed: int, out: Path) -> dict:
    """src: a downloaded mirror (data.yaml + <split>/images + <split>/labels) -> out/<name>/{instances.json,images}."""
    names = class_names(src / "data.yaml")
    img_dir = src / split / "images"
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    with_objects = [p for p in files if (src / split / "labels" / f"{p.stem}.txt").exists()
                    and (src / split / "labels" / f"{p.stem}.txt").read_text().strip()]
    random.Random(seed).shuffle(with_objects)
    chosen = sorted(with_objects[:max_images])
    dst = out / name
    (dst / "images").mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "info": {"source": f"Roboflow 100 / {name}", "license": "CC BY 4.0",
                                                     "split": split, "sampled": len(chosen), "seed": seed},
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
    ann_id = 1
    for img_id, p in enumerate(chosen, 1):
        with Image.open(p) as im:
            w, h = im.size
        shutil.copy2(p, dst / "images" / p.name)
        coco["images"].append({"id": img_id, "file_name": p.name, "width": w, "height": h})
        for a in yolo_to_coco_anns(src / split / "labels" / f"{p.stem}.txt", w, h):
            coco["annotations"].append({"id": ann_id, "image_id": img_id, **a})
            ann_id += 1
    used = {a["category_id"] for a in coco["annotations"]}
    coco["categories"] = [c for c in coco["categories"] if c["id"] in used]
    (dst / "instances.json").write_text(json.dumps(coco))
    (dst / "ATTRIBUTION.md").write_text(
        f"# {name}\n\nFrom Roboflow 100 (Ciaglia et al., 2022, arXiv:2211.13523), licence CC BY 4.0, via the Hugging "
        f"Face mirror {MIRROR}/{name}. Split '{split}', {len(chosen)} images sampled with seed {seed}. "
        "Converted from YOLO to COCO format by LabelLoop's eval/prepare_rf100.py; images unchanged.\n")
    return {"name": name, "images": len(chosen), "objects": len(coco["annotations"]),
            "labels": [c["name"] for c in coco["categories"]]}


def download(name: str, split: str, cache: Path) -> Path:
    from huggingface_hub import snapshot_download

    last = None
    for org in (MIRROR, "Libre-YOLO"):  # the mirror appears under both spellings
        try:
            return Path(snapshot_download(repo_id=f"{org}/{name}", repo_type="dataset", local_dir=cache / name,
                                          allow_patterns=["data.yaml", "README.md", f"{split}/*", f"{split}/**"]))
        except Exception as exc:  # noqa: BLE001 - try the other spelling, then report
            last = exc
    raise SystemExit(f"Could not download {name} from Hugging Face: {last}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT)
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--max-images", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data_eval/rf100")
    ap.add_argument("--cache", default="data_eval/_rf100_download")
    ap.add_argument("--local-src", help="use an already downloaded mirror folder (one dataset) instead of downloading")
    args = ap.parse_args()
    out = Path(args.out)
    for name in args.datasets:
        src = Path(args.local_src) if args.local_src else download(name, args.split, Path(args.cache))
        info = convert(src, name, args.split, args.max_images, args.seed, out)
        labels = ", ".join(info["labels"])
        print(f"{info['name']}: {info['images']} images, {info['objects']} objects, labels: {labels}")


if __name__ == "__main__":
    main()

"""Build a small, license-filtered COCO 2017 subset for evaluation and for the exported dataset.

    python -m eval.prepare_coco_subset --classes dog cat car bus bicycle bottle --n 150 --out data_eval/coco_subset

Outputs (in --out):
    images/                 the selected images
    instances_subset.json   COCO ground truth for those images (hidden "gold" for the label-quality check)
    ATTRIBUTION.csv         file name, Flickr URL and license of every image (keep it with any redistribution)

Selection rules (all deterministic given --seed):
  * only images whose license is NOT NonCommercial / NoDerivs (CC BY, CC BY-SA, no-known-restrictions, US Gov)
  * images containing a crowd annotation of a chosen class are skipped (their ground truth is ambiguous)
  * classes are sampled round-robin so rare classes are represented
COCO annotations are CC BY 4.0; always verify licenses yourself before redistributing images.
"""
import argparse
import csv
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANN_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
VAL_MEMBER = "annotations/instances_val2017.json"
HF_BASE = "https://huggingface.co/datasets/merve/coco/resolve/main"  # mirror of the official val2017 files
DEFAULT_CLASSES = ["dog", "cat", "car", "bus", "bicycle", "bottle"]


def license_ok(name: str) -> bool:
    n = name.lower()
    return "noncommercial" not in n and "noderiv" not in n


def select_subset(
    coco: dict,
    classes: list[str],
    n: int,
    seed: int = 0,
    min_area: float = 0.0,
    allowed_license: Callable[[str], bool] = license_ok,
) -> dict:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    missing = set(classes) - set(cats.values())
    if missing:
        raise ValueError(f"Unknown COCO classes: {sorted(missing)}")
    licenses = {lic["id"]: lic["name"] for lic in coco.get("licenses", [])}
    images = {
        im["id"]: im
        for im in coco["images"]
        if (name := licenses.get(im.get("license"))) is not None and allowed_license(name)
    }

    by_image: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        if cats[a["category_id"]] in classes and a["image_id"] in images:
            by_image[a["image_id"]].append(a)

    candidates: dict[str, list[int]] = defaultdict(list)
    for image_id, anns in by_image.items():
        if any(a.get("iscrowd") for a in anns):
            continue
        usable = [a for a in anns if a["area"] >= min_area and a.get("segmentation")]
        for cname in {cats[a["category_id"]] for a in usable}:
            candidates[cname].append(image_id)

    rng = random.Random(seed)
    queues = {}
    for cname in classes:
        q = sorted(candidates[cname])
        rng.shuffle(q)
        queues[cname] = q

    chosen: list[int] = []
    seen: set[int] = set()
    while len(chosen) < n and any(queues.values()):
        for cname in classes:
            while queues[cname] and len(chosen) < n:
                image_id = queues[cname].pop()
                if image_id not in seen:
                    seen.add(image_id)
                    chosen.append(image_id)
                    break

    chosen_set = set(chosen)
    return {
        "info": {"description": f"COCO 2017 val subset: {', '.join(classes)}", "seed": seed, "min_area": min_area},
        "licenses": coco.get("licenses", []),
        "images": sorted((images[i] for i in chosen), key=lambda im: im["id"]),
        "annotations": [a for i in chosen for a in by_image[i] if a["image_id"] in chosen_set],
        "categories": [c for c in coco["categories"] if c["name"] in classes],
    }


def _https(url: str) -> str:
    return "https://" + url[len("http://"):] if url.startswith("http://") else url


def _download(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(_https(url), headers={"User-Agent": "Mozilla/5.0 (labelloop-eval)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return
        except OSError as e:
            if attempt == retries - 1:
                raise SystemExit(
                    f"Download failed: {url}\n  {e}\n"
                    "If this is a network filter, download the file in your browser and re-run with "
                    "--annotations /path/to/instances_val2017.json (see docs/DATASETS.md)."
                ) from e


def load_val_annotations(out: Path, local: str | None, source: str = "coco") -> dict:
    if local:
        return json.loads(Path(local).read_text())
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    member = cache / "instances_val2017.json"
    if not member.exists():
        if source == "hf":
            print("Downloading COCO val annotations from the Hugging Face mirror (~20 MB)...")
            _download(f"{HF_BASE}/annotations/instances_val2017.json", member)
        else:
            zip_path = cache / "annotations_trainval2017.zip"
            print("Downloading COCO annotations (~240 MB, once)...")
            _download(ANN_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                member.write_bytes(zf.read(VAL_MEMBER))
    return json.loads(member.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-area", type=float, default=1000.0, help="ignore instances smaller than this (pixels^2)")
    ap.add_argument("--source", choices=["coco", "hf"], default="coco",
                    help="where to download from: official COCO server, or the merve/coco Hugging Face mirror")
    ap.add_argument("--annotations", help="path to a local instances_val2017.json (skips the 240 MB download)")
    ap.add_argument("--out", default="data_eval/coco_subset")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    annotations = load_val_annotations(out, args.annotations, args.source)
    subset = select_subset(annotations, args.classes, args.n, args.seed, args.min_area)

    print(f"Downloading {len(subset['images'])} images...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        def url_of(im: dict) -> str:
            return f"{HF_BASE}/val2017/{im['file_name']}" if args.source == "hf" else im["coco_url"]

        list(pool.map(lambda im: _download(url_of(im), out / "images" / im["file_name"]), subset["images"]))

    licenses = {lic["id"]: lic["name"] for lic in subset["licenses"]}
    with open(out / "ATTRIBUTION.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "flickr_url", "license"])
        for im in subset["images"]:
            w.writerow([im["file_name"], im.get("flickr_url", ""), licenses.get(im.get("license"), "")])
    (out / "instances_subset.json").write_text(json.dumps(subset))

    per_class: dict[str, int] = defaultdict(int)
    names = {c["id"]: c["name"] for c in subset["categories"]}
    for a in subset["annotations"]:
        per_class[names[a["category_id"]]] += 1
    print(f"Done: {len(subset['images'])} images, {len(subset['annotations'])} instances -> {out}")
    print("Instances per class:", dict(per_class))


if __name__ == "__main__":
    main()

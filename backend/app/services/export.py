"""Dataset export: COCO (instances), YOLO detection and YOLO segmentation. All zips include the images."""
import json
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from ..config import DATA_DIR
from ..models import Image, Project


def polygon_area(poly: list[list[float]]) -> float:
    """Shoelace formula."""
    s = 0.0
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def pieces(a) -> list[list[list[float]]]:
    """All polygons of an annotation, main piece first."""
    return [a.polygon, *(a.extra_polygons or [])]


def merge_pieces(polys: list[list[list[float]]]) -> list[list[float]]:
    """YOLO-seg allows one polygon per line, so several pieces are joined by zero-width 'bridges' between their
    nearest vertices (the same idea as Ultralytics' COCO converter). The enclosed area is unchanged."""
    merged = list(polys[0])
    for poly in polys[1:]:
        i, j = min(((i, j) for i in range(len(merged)) for j in range(len(poly))),
                   key=lambda ij: (merged[ij[0]][0] - poly[ij[1]][0]) ** 2 + (merged[ij[0]][1] - poly[ij[1]][1]) ** 2)
        ring = poly[j:] + poly[:j] + [poly[j]]
        merged = merged[: i + 1] + ring + merged[i:]
    return merged


def _class_index(project: Project) -> dict[str, int]:
    return {name: i for i, name in enumerate(project.classes)}


def _annotated_images(images: list[Image], only_done: bool) -> list[Image]:
    """Images that have at least one annotation; with only_done, also only the ones marked as done."""
    return [im for im in images if im.annotations and (im.status == "done" or not only_done)]


def _write_images(zf: zipfile.ZipFile, images: list[Image]) -> None:
    """images/ holds what was annotated (8-bit, readable by every training tool); originals/ holds the untouched
    uploads that had to be converted for display (16-bit TIFF, DICOM...). Both have identical width/height."""
    for im in images:
        zf.write(DATA_DIR / im.stored_path, f"images/{im.filename}")
        if im.original_path:
            zf.write(DATA_DIR / im.original_path, f"originals/{Path(im.original_path).name}")


def build_coco(project: Project, images: list[Image], only_done: bool = False) -> dict:
    classes = _class_index(project)
    images = _annotated_images(images, only_done)
    coco_images, coco_anns = [], []
    ann_id = 1
    for im in images:
        entry = {"id": im.id, "file_name": im.filename, "width": im.width, "height": im.height}
        if im.original_path:
            entry["original_file_name"] = f"originals/{Path(im.original_path).name}"
        coco_images.append(entry)
        for a in im.annotations:
            if a.class_name not in classes:
                continue
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": im.id,
                    "category_id": classes[a.class_name] + 1,  # COCO ids are 1-based
                    "bbox": [round(v, 2) for v in a.bbox],
                    "area": round(sum(polygon_area(p) for p in pieces(a)), 2),
                    "segmentation": [[round(c, 2) for p in poly for c in p] for poly in pieces(a)],
                    "iscrowd": 0,
                    "attributes": {"source": a.source, "score": a.score},
                }
            )
            ann_id += 1
    return {
        "info": {
            "description": project.name,
            "version": "1.0",
            "contributor": "labelloop",
            "date_created": datetime.now(UTC).isoformat(),
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_anns,
        "categories": [{"id": i + 1, "name": n, "supercategory": "object"} for n, i in classes.items()],
    }


def _yolo_lines(im: Image, classes: dict[str, int], segmentation: bool) -> str:
    lines = []
    for a in im.annotations:
        if a.class_name not in classes:
            continue
        cid = classes[a.class_name]
        if segmentation:
            poly = merge_pieces(pieces(a))
            pts = " ".join(f"{p[0] / im.width:.6f} {p[1] / im.height:.6f}" for p in poly)
            lines.append(f"{cid} {pts}")
        else:
            x, y, w, h = a.bbox
            lines.append(
                f"{cid} {(x + w / 2) / im.width:.6f} {(y + h / 2) / im.height:.6f} "
                f"{w / im.width:.6f} {h / im.height:.6f}"
            )
    return "\n".join(lines) + ("\n" if lines else "")


def export_zip(project: Project, images: list[Image], fmt: str, only_done: bool = False) -> Path:
    """Write the export to a temp file and return its path (caller deletes it)."""
    images = _annotated_images(images, only_done)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
        _write_images(zf, images)
        if fmt == "coco":
            zf.writestr("annotations.json", json.dumps(build_coco(project, images), indent=2))
        elif fmt in ("yolo", "yolo-seg"):
            classes = _class_index(project)
            for im in images:
                zf.writestr(f"labels/{Path(im.filename).stem}.txt", _yolo_lines(im, classes, fmt == "yolo-seg"))
            names = "\n".join(f"  {i}: {n}" for n, i in classes.items())
            zf.writestr("data.yaml", f"path: .\ntrain: images\nval: images\nnames:\n{names}\n")
        else:
            raise ValueError(f"Unknown export format: {fmt}")
    return Path(tmp.name)

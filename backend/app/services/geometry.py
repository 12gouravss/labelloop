"""Box rules shared by the app and the evaluation (eval/eval_assist.py loads this file directly, so keep it free of
app imports). Boxes are [x1, y1, x2, y2] in pixels."""
from typing import Any


def iou(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def coverage(a: list[float], b: list[float]) -> float:
    """Fraction of box a inside box b."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return iw * ih / area if area > 0 else 0.0


def new_proposals(proposals: list[dict[str, Any]], existing: list[list[float]], iou_max: float = 0.5) -> list[dict]:
    """Drop detections that duplicate an existing annotation (any label): the user already has that object."""
    return [p for p in proposals if all(iou(p["box"], b) < iou_max for b in existing)]


def uncovered(objects: list[dict[str, Any]], existing: list[list[float]], width: int, height: int,
              iou_max: float = 0.3, cover_max: float = 0.6, max_area_frac: float = 0.6) -> list[dict]:
    """Objects no annotation accounts for: low overlap with every annotation, not mostly inside one (a part of an
    annotated object), and not a whole-scene box (background)."""
    out = []
    for o in objects:
        b = o["box"]
        if (b[2] - b[0]) * (b[3] - b[1]) > max_area_frac * width * height:
            continue
        if any(iou(b, e) >= iou_max or coverage(b, e) >= cover_max for e in existing):
            continue
        out.append(o)
    return out

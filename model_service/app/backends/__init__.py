import os

from .base import POLYGON_SETTINGS, Click, Prediction, Segmenter, bbox_of, mask_to_polygon, mask_to_polygons

__all__ = [
    "POLYGON_SETTINGS",
    "Click",
    "Prediction",
    "Segmenter",
    "bbox_of",
    "mask_to_polygon",
    "mask_to_polygons",
    "create_backend",
]


def _flag(name: str, default: bool = True) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() not in {"0", "false", "no", "off"}


def create_backend(name: str | None = None, **options) -> Segmenter:
    """Factory. Select with MODEL_BACKEND=grabcut|sam2 (default sam2); options override env settings."""
    name = (name or os.environ.get("MODEL_BACKEND", "sam2")).lower()
    if name == "grabcut":
        from .grabcut import GrabCutSegmenter

        return GrabCutSegmenter()
    if name == "sam2":
        from .sam2 import Sam2Segmenter

        return Sam2Segmenter(
            model_id=options.get("model_id") or os.environ.get("SAM2_MODEL_ID", "facebook/sam2.1-hiera-tiny"),
            device=os.environ.get("MODEL_DEVICE") or None,
            multimask_first=options.get("multimask_first", _flag("SAM2_MULTIMASK_FIRST")),
            mask_feedback=options.get("mask_feedback", _flag("SAM2_MASK_FEEDBACK")),
            first_select=options.get("first_select") or os.environ.get("SAM2_FIRST_SELECT", "largest"),
            zoom=options.get("zoom", _flag("SAM2_ZOOM", default=False)),
        )
    raise ValueError(f"Unknown MODEL_BACKEND '{name}' (expected grabcut or sam2)")

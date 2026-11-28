"""Model service: a thin HTTP wrapper around a Segmenter backend.

Images are read from the shared data directory (DATA_DIR), so no pixels travel over HTTP.
"""
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from .backends import POLYGON_SETTINGS, Click, bbox_of, create_backend, mask_to_polygons

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
state: dict = {"backend": None, "error": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["backend"] = create_backend()
    except Exception as exc:  # surfaced via /health instead of crashing the container
        state["error"] = f"{type(exc).__name__}: {exc}"
        logging.getLogger("uvicorn.error").exception("Model backend failed to load")
    yield


app = FastAPI(title="LabelLoop model service", version="0.1.0", lifespan=lifespan)


class Point(BaseModel):
    x: float
    y: float
    label: int = Field(ge=0, le=1)


class SegmentRequest(BaseModel):
    image_id: int
    image_path: str  # relative to DATA_DIR
    points: list[Point] = []
    box: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None


def _backend():
    if state["backend"] is None:
        raise HTTPException(503, f"Model backend not available: {state['error']}")
    return state["backend"]


@app.get("/health")
def health() -> dict:
    b = state["backend"]
    return {
        "status": "ok" if b else "unavailable",
        "backend": b.name if b else None,
        "device": b.device if b else None,
        "model_id": getattr(b, "model_id", None),
        "error": state["error"],
        "polygons": POLYGON_SETTINGS,
    }


def _load(path: Path) -> np.ndarray:
    if not path.is_file() or DATA_DIR not in path.resolve().parents:
        raise HTTPException(404, f"Image not found under DATA_DIR: {path.name}")
    return np.asarray(Image.open(path).convert("RGB"))


@app.post("/v1/segment")
def segment(req: SegmentRequest) -> dict:
    backend = _backend()
    path = (DATA_DIR / req.image_path).resolve()
    image = _load(path)
    h, w = image.shape[:2]
    # Key includes mtime so a replaced file never serves a stale embedding.
    key = hashlib.sha1(f"{req.image_id}:{path.stat().st_mtime_ns}".encode()).hexdigest()

    t0 = time.perf_counter()
    cached = backend.prepare(key, image)
    t1 = time.perf_counter()
    clicks = [Click(p.x, p.y, p.label) for p in req.points]
    box = tuple(req.box) if req.box else None
    pred = backend.predict(key, clicks, box)
    t2 = time.perf_counter()

    polygons = mask_to_polygons(pred.mask)  # largest piece first; occluded objects can have several
    if not polygons:
        return {"polygon": [], "polygons": [], "bbox": [0, 0, 0, 0], "score": pred.score, "empty": True,
                "backend": backend.name}
    return {
        "polygon": polygons[0],
        "polygons": polygons,
        "bbox": bbox_of(pred.mask),
        "score": pred.score,
        "empty": False,
        "backend": backend.name,
        "image_size": [w, h],
        "embedding_cached": cached,
        "latency_ms": {"encode": round((t1 - t0) * 1000, 1), "decode": round((t2 - t1) * 1000, 1)},
    }


# ------------------------------------------------------------------------------------------------- label assist
# Auto-annotate, class suggestion and missed-object check (app/assist). Models load lazily on first use.
from .assist.api import ImageRef  # noqa: E402
from .assist.api import create_router as _create_assist_router  # noqa: E402


def _load_ref(ref: ImageRef) -> tuple[np.ndarray, str]:
    path = (DATA_DIR / ref.image_path).resolve()
    image = _load(path)
    return image, hashlib.sha1(f"{ref.image_id}:{path.stat().st_mtime_ns}".encode()).hexdigest()


app.include_router(_create_assist_router(_load_ref, _backend))

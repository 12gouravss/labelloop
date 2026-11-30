"""HTTP endpoints for label assistance. Every request carries the project's own label names; nothing is hard-coded.

POST /v1/embed     crop embeddings for boxes (stored by the backend as few-shot exemplars)
POST /v1/classify  ranked label suggestions for one object (zero-shot + the project's exemplars)
POST /v1/detect    auto-annotate: find every instance of the project's labels, each outlined by SAM 2
POST /v1/objects   class-agnostic "things that look like objects" (missed-object check)
"""
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..backends import bbox_of, mask_to_polygons
from . import models
from .calibration import Calibration, calibrate, predict
from .scoring import zero_shot_probs

Box = Annotated[list[float], Field(min_length=4, max_length=4)]


class ImageRef(BaseModel):
    image_id: int
    image_path: str


class EmbedRequest(ImageRef):
    boxes: list[Box] = Field(min_length=1, max_length=64)


class Exemplar(BaseModel):
    label: str
    embedding: list[float]
    id: int | None = None  # annotation id (cache key for the per-project calibration)
    image_id: int | None = None  # for cross-validation grouped by image


class ClassifyRequest(ImageRef):
    box: Box
    labels: list[str] = Field(min_length=1)
    exemplars: list[Exemplar] = []
    min_examples: int = Field(6, ge=2)
    target_precision: float = Field(0.9, gt=0.5, le=1.0)  # lower confidence bound of the auto-label precision


class DetectRequest(ImageRef):
    labels: list[str] = Field(min_length=1)
    threshold: float = Field(0.2, ge=0.0, le=1.0)
    max_detections: int = Field(30, ge=1, le=200)
    with_masks: bool = True


class ObjectsRequest(ImageRef):
    threshold: float = Field(0.1, ge=0.0, le=1.0)
    max_objects: int = Field(20, ge=1, le=100)
    labels: list[str] = []  # given: look for the project's labels only; empty: any object-like thing


def _model(name: str):
    try:
        return models.get(name)
    except Exception as exc:  # missing torch/transformers, no network for the first download, ...
        raise HTTPException(503, f"{name} model not available: {type(exc).__name__}: {exc}") from exc


_cal_cache: OrderedDict = OrderedDict()


def _calibration(req: "ClassifyRequest", known: list, text: np.ndarray, scale: float) -> Calibration:
    """Calibration on the user's labels, cached until the project's examples or labels change."""
    ids = [(e.id, e.label, e.image_id) for e in known]
    if any(i is None for i, _, _ in ids):  # no ids: key on the content
        ids = [(hashlib.sha1(np.asarray(e.embedding, np.float32).tobytes()).hexdigest(), e.label, e.image_id)
               for e in known]
    key = hashlib.sha1(json.dumps([req.labels, sorted(map(str, ids)), req.min_examples, req.target_precision,
                                   models.SIGLIP_ID]).encode()).hexdigest()
    if key in _cal_cache:
        _cal_cache.move_to_end(key)
        return _cal_cache[key]
    ex = (np.array([e.embedding for e in known], np.float32) if known
          else np.zeros((0, text.shape[1]), np.float32))
    groups = [e.image_id if e.image_id is not None else i for i, e in enumerate(known)]
    cal = calibrate(ex, [e.label for e in known], groups, text, req.labels, scale, min_examples=req.min_examples,
                    target_precision=req.target_precision)
    _cal_cache[key] = cal
    while len(_cal_cache) > 32:
        _cal_cache.popitem(last=False)
    return cal


def create_router(load_image: Callable[[ImageRef], tuple[np.ndarray, str]], get_segmenter: Callable) -> APIRouter:
    """load_image(ref) -> (RGB array, cache key); get_segmenter() -> the SAM 2 backend (for outlines)."""
    router = APIRouter(prefix="/v1", tags=["assist"])

    @router.post("/embed")
    def embed(req: EmbedRequest) -> dict:
        image, _ = load_image(req)
        emb = _model("embedder").image(image, req.boxes)
        return {"embeddings": [[round(float(v), 5) for v in e] for e in emb], "model": models.SIGLIP_ID}

    @router.post("/classify")
    def classify(req: ClassifyRequest) -> dict:
        t0 = time.perf_counter()
        image, _ = load_image(req)
        emb = _model("embedder")
        img = emb.image(image, [req.box])[0]
        text = emb.text(req.labels)
        zs = zero_shot_probs(img, text, scale=emb.scale)
        known = [e for e in req.exemplars if e.label in req.labels and len(e.embedding) == len(img)]
        cal = _calibration(req, known, text, emb.scale)
        probs = predict(cal, img, text, emb.scale)
        order = np.argsort(-probs)
        top = req.labels[int(order[0])]
        # open-set signals for the top label: does its *name* fit at all (SigLIP sigmoid, independent of the other
        # labels), and how close is the object to the user's own examples of it. Low on both = maybe a new label.
        cos_top = float(emb.text([top])[0] @ img)
        bias = getattr(emb, "bias", None)
        label_match = float(1 / (1 + np.exp(-(emb.scale * cos_top + bias)))) if bias is not None else None
        own = [e.embedding for e in known if e.label == top]
        exemplar_sim = float(np.max(np.asarray(own, np.float32) @ img)) if own else None
        return {
            "label_match": None if label_match is None else round(label_match, 4),
            "exemplar_sim": None if exemplar_sim is None else round(exemplar_sim, 4),
            "suggestions": [{"label": req.labels[i], "p": round(float(probs[i]), 4)} for i in order],
            "zero_shot": {lab: round(float(p), 4) for lab, p in zip(req.labels, zs, strict=True)},
            "calibration": cal.summary(),
            "n_exemplars": len(known),
            "embedding": [round(float(v), 5) for v in img],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @router.post("/detect")
    def detect(req: DetectRequest) -> dict:
        t0 = time.perf_counter()
        image, key = load_image(req)
        det = _model("detector")
        dets = det.detections(det.run(key, image, req.labels), req.labels, req.threshold, req.max_detections)
        t1 = time.perf_counter()
        if req.with_masks and dets:
            seg = get_segmenter()
            seg.prepare(key, image)
            for d in dets:
                mask = seg.predict(key, [], tuple(d["box"])).mask
                polys = mask_to_polygons(mask)
                d["polygons"] = polys
                d["polygon"] = polys[0] if polys else []
                if polys:
                    d["bbox"] = bbox_of(mask)
            dets = [d for d in dets if d.get("polygon")]
        ms = {"detect": round((t1 - t0) * 1000, 1), "masks": round((time.perf_counter() - t1) * 1000, 1)}
        return {"detections": dets, "detector": models.OWL_ID, "latency_ms": ms}

    @router.post("/objects")
    def objects(req: ObjectsRequest) -> dict:
        image, key = load_image(req)
        det = _model("detector")
        res = det.run(key, image, req.labels)  # same pass as auto-annotate when the labels match (cached)
        return {"objects": det.objects(res, req.threshold, req.max_objects, labels=req.labels or None)}

    @router.get("/assist/status")
    def status() -> dict:
        return {"loaded": models.loaded(), "embedder": models.SIGLIP_ID, "detector": models.OWL_ID}

    return router

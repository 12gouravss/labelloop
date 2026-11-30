from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import (
    MISSED_MODE,
    MISSED_THRESHOLD,
    SUGGEST_MIN_EXAMPLES,
    SUGGEST_MIN_EXEMPLAR_SIM,
    SUGGEST_MIN_MATCH,
    SUGGEST_TARGET_PRECISION,
)
from ..db import get_db
from ..models import Annotation, Image
from ..schemas import AutoAnnotateRequest, MissedRequest, SegmentRequest, SuggestRequest
from ..services import ai_client, assist

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/health")
def ai_health() -> dict[str, Any]:
    try:
        return ai_client.health()
    except ai_client.ModelServiceError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.post("/segment")
def segment(req: SegmentRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Interactive segmentation: clicks and/or a box in image pixel coordinates -> polygon proposal."""
    image = db.get(Image, req.image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    if not req.points and req.box is None:
        raise HTTPException(422, "Provide at least one click or a box")
    try:
        return ai_client.segment(
            image_id=image.id,
            image_path=image.stored_path,
            points=[p.model_dump() for p in req.points],
            box=req.box,
        )
    except ai_client.ModelServiceError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


def _image(db: Session, image_id: int) -> Image:
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    return image


def _labels(image: Image) -> list[str]:
    if not image.project.classes:
        raise HTTPException(422, "This project has no labels yet - add some in the label editor first")
    return list(image.project.classes)


@router.post("/suggest")
def suggest(req: SuggestRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Rank the project's labels for one object: label-name similarity (zero-shot) blended with similarity to the
    objects the user already labelled in this project (few-shot). `confident` = safe to pre-select."""
    image = _image(db, req.image_id)
    labels = _labels(image)
    try:
        ex = assist.exemplars(db, image, labels, ai_client.embedder_id())
        res = ai_client.classify(image.id, image.stored_path, req.box, labels, ex,
                                 min_examples=SUGGEST_MIN_EXAMPLES, target_precision=SUGGEST_TARGET_PRECISION)
    except ai_client.ModelServiceError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    res.pop("embedding", None)
    res["maybe_new_label"] = assist.maybe_new_label(res, SUGGEST_MIN_MATCH, SUGGEST_MIN_EXEMPLAR_SIM)
    auto = (res.get("calibration") or {}).get("auto_threshold")
    res["confident"] = not res["maybe_new_label"] and assist.is_confident(res["suggestions"], auto)
    return res


@router.post("/auto-annotate")
def auto_annotate(req: AutoAnnotateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Find instances of the project's labels (open-vocabulary detector, prompted with the label names), outline
    each with SAM 2. Returned as proposals; nothing is saved until the user accepts one."""
    image = _image(db, req.image_id)
    labels = _labels(image)
    if req.labels:
        unknown = [lab for lab in req.labels if lab not in labels]
        if unknown:
            raise HTTPException(422, f"Unknown labels for this project: {unknown}")
        labels = req.labels
    try:
        res = ai_client.detect(image.id, image.stored_path, labels, req.threshold)
    except ai_client.ModelServiceError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    existing = list(db.scalars(select(Annotation).where(Annotation.image_id == image.id)))
    found = res.get("detections", [])
    proposals = assist.new_proposals(found, assist.boxes_of(existing))
    return {"proposals": proposals, "n_detected": len(found), "n_already_annotated": len(found) - len(proposals),
            "detector": res.get("detector"), "latency_ms": res.get("latency_ms")}


@router.post("/missed")
def missed(req: MissedRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Class-agnostic check before 'Mark done': things that look like objects but no annotation covers them."""
    image = _image(db, req.image_id)
    labels = list(image.project.classes) if MISSED_MODE == "labels" else []
    if MISSED_MODE == "labels" and not labels:
        return {"objects": []}
    try:
        res = ai_client.objects(image.id, image.stored_path, req.threshold or MISSED_THRESHOLD, labels)
    except ai_client.ModelServiceError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    existing = list(db.scalars(select(Annotation).where(Annotation.image_id == image.id)))
    return {"objects": assist.uncovered(res.get("objects", []), assist.boxes_of(existing), image.width, image.height)}

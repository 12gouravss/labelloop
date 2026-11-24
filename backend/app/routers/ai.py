from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Image
from ..schemas import SegmentRequest
from ..services import ai_client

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

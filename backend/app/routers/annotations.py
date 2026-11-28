from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Annotation, Image
from ..schemas import AnnotationIn, AnnotationOut, AnnotationUpdate

router = APIRouter(tags=["annotations"])


def _check_inside(image: Image, bbox: list[float], polygon: list[list[float]], extra=()) -> None:
    """Reject geometry that is wildly outside the image (small overshoot from mouse edges is clamped by the UI)."""
    tol = 2.0
    pts = [p for poly in (polygon, *extra) for p in poly]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if min(xs) < -tol or min(ys) < -tol or max(xs) > image.width + tol or max(ys) > image.height + tol:
        raise HTTPException(422, "Polygon lies outside the image")


@router.get("/images/{image_id}/annotations", response_model=list[AnnotationOut])
def list_annotations(image_id: int, db: Session = Depends(get_db)) -> list[Annotation]:
    if not db.get(Image, image_id):
        raise HTTPException(404, "Image not found")
    return list(db.scalars(select(Annotation).where(Annotation.image_id == image_id).order_by(Annotation.id)))


@router.post("/images/{image_id}/annotations", response_model=AnnotationOut, status_code=201)
def create_annotation(image_id: int, body: AnnotationIn, db: Session = Depends(get_db)) -> Annotation:
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    if body.class_name not in image.project.classes:
        raise HTTPException(422, f"Unknown class '{body.class_name}' for this project")
    _check_inside(image, body.bbox, body.polygon, body.extra_polygons)
    ann = Annotation(image_id=image_id, **body.model_dump())
    db.add(ann)
    db.commit()
    return ann


@router.patch("/annotations/{annotation_id}", response_model=AnnotationOut)
def update_annotation(annotation_id: int, body: AnnotationUpdate, db: Session = Depends(get_db)) -> Annotation:
    ann = db.get(Annotation, annotation_id)
    if not ann:
        raise HTTPException(404, "Annotation not found")
    data = body.model_dump(exclude_unset=True)
    if "class_name" in data and data["class_name"] not in ann.image.project.classes:
        raise HTTPException(422, f"Unknown class '{data['class_name']}' for this project")
    if "polygon" in data or "extra_polygons" in data:
        _check_inside(ann.image, data.get("bbox") or ann.bbox, data.get("polygon") or ann.polygon,
                      data.get("extra_polygons") or ann.extra_polygons or [])
    for k, v in data.items():
        setattr(ann, k, v)
    if "bbox" in data or "polygon" in data:
        ann.embedding, ann.embedding_model = None, None  # the crop changed; recomputed when next needed
    db.commit()
    return ann


@router.delete("/annotations/{annotation_id}", status_code=204)
def delete_annotation(annotation_id: int, db: Session = Depends(get_db)) -> None:
    ann = db.get(Annotation, annotation_id)
    if not ann:
        raise HTTPException(404, "Annotation not found")
    db.delete(ann)
    db.commit()

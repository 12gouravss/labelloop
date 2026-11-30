"""Backend side of label assistance: few-shot exemplars from the project's own annotations, and filtering of
model proposals against what is already annotated. Model calls go through ai_client."""
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import EMBED_BACKFILL_PER_REQUEST, EXEMPLARS_PER_LABEL
from ..models import Annotation, Image
from . import ai_client
from .geometry import new_proposals, uncovered  # noqa: F401  (re-exported for the routes)


def xywh_to_xyxy(b: list[float]) -> list[float]:
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def _candidates(db: Session, project_id: int, labels: list[str], exclude_image: int | None) -> list[Annotation]:
    """Most recent annotations per label (the user's confirmed examples), interleaved across labels so that a capped
    embedding backfill gives every label examples, not just the first labels in the list."""
    per_label: list[list[Annotation]] = []
    for label in labels:
        q = (select(Annotation).join(Image).where(Image.project_id == project_id, Annotation.class_name == label)
             .order_by(Annotation.id.desc()).limit(EXEMPLARS_PER_LABEL))
        if exclude_image is not None:
            q = q.where(Annotation.image_id != exclude_image)
        per_label.append(list(db.scalars(q)))
    return [lst[i] for i in range(max(map(len, per_label), default=0)) for lst in per_label if i < len(lst)]


def backfill_embeddings(db: Session, anns: list[Annotation], model_id: str | None) -> None:
    """Compute missing (or other-model) embeddings, grouped per image, capped per request so one call stays fast.
    Existing labels - including ones made before this feature existed - become examples automatically."""
    todo = [a for a in anns if a.embedding is None or (model_id and a.embedding_model != model_id)]
    todo = todo[:EMBED_BACKFILL_PER_REQUEST]
    by_image: dict[int, list[Annotation]] = {}
    for a in todo:
        by_image.setdefault(a.image_id, []).append(a)
    for image_id, group in by_image.items():
        image = db.get(Image, image_id)
        res = ai_client.embed(image_id, image.stored_path, [xywh_to_xyxy(a.bbox) for a in group])
        for a, e in zip(group, res["embeddings"], strict=True):
            a.embedding, a.embedding_model = e, res.get("model")
    if todo:
        db.commit()


def exemplars(db: Session, image: Image, labels: list[str], model_id: str | None) -> list[dict[str, Any]]:
    """Examples from *other* images of the project (an object is never its own example)."""
    anns = _candidates(db, image.project_id, labels, exclude_image=image.id)
    backfill_embeddings(db, anns, model_id)
    return [{"label": a.class_name, "embedding": a.embedding, "id": a.id, "image_id": a.image_id} for a in anns
            if a.embedding is not None and (model_id is None or a.embedding_model == model_id)]


def is_confident(suggestions: list[dict[str, Any]], auto_threshold: float | None) -> bool:
    """Set the label automatically only where the AI has proven itself on this project's own labels."""
    return bool(suggestions) and auto_threshold is not None and suggestions[0]["p"] >= auto_threshold


def boxes_of(anns: list[Annotation]) -> list[list[float]]:
    return [xywh_to_xyxy(a.bbox) for a in anns]


def maybe_new_label(res: dict[str, Any], min_match: float, min_exemplar_sim: float) -> bool:
    """True when neither the label name nor the user's examples support the top suggestion: probably an object
    whose label is not in the project yet (the ranking always picks one of the existing labels)."""
    match, ex = res.get("label_match"), res.get("exemplar_sim")
    name_weak = match is not None and match < min_match
    examples_weak = ex is None or ex < min_exemplar_sim
    return name_weak and examples_weak

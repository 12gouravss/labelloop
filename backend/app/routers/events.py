from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Annotation, Event, Image, Project
from ..schemas import EventIn, EventOut
from ..services import insights

router = APIRouter(tags=["telemetry"])


@router.post("/events", status_code=201)
def post_events(events: list[EventIn], db: Session = Depends(get_db)) -> dict[str, int]:
    db.add_all(Event(**e.model_dump()) for e in events)
    db.commit()
    return {"stored": len(events)}


@router.get("/projects/{project_id}/events", response_model=list[EventOut])
def list_events(project_id: int, db: Session = Depends(get_db)) -> list[Event]:
    if not db.get(Project, project_id):
        raise HTTPException(404, "Project not found")
    return list(db.scalars(select(Event).where(Event.project_id == project_id).order_by(Event.client_ts, Event.id)))


@router.get("/projects/{project_id}/insights")
def project_insights(project_id: int, db: Session = Depends(get_db)) -> dict:
    """How much the AI helped in this project: effort per object by mode, label-suggestion accuracy as the AI learns,
    where outlines came from, auto-annotate and missed-object check usage."""
    if not db.get(Project, project_id):
        raise HTTPException(404, "Project not found")
    events = [{"session_id": e.session_id, "image_id": e.image_id, "mode": e.mode, "type": e.type,
               "payload": e.payload or {}, "client_ts": e.client_ts}
              for e in db.scalars(select(Event).where(Event.project_id == project_id))]
    anns = db.execute(select(Annotation.class_name, Annotation.source).join(Image)
                      .where(Image.project_id == project_id))
    statuses = list(db.scalars(select(Image.status).where(Image.project_id == project_id)))
    return insights.compute(events, [(a, s) for a, s in anns], statuses)

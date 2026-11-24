from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Event, Project
from ..schemas import EventIn, EventOut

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

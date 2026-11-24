import os
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from ..db import get_db
from ..models import Image, Project
from ..services.export import export_zip

router = APIRouter(tags=["export"])


@router.get("/projects/{project_id}/export")
def export_project(
    project_id: int,
    format: Literal["coco", "yolo", "yolo-seg"] = "coco",
    only_done: bool = Query(False, description="Only export images marked as done"),
    db: Session = Depends(get_db),
) -> FileResponse:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    images = list(db.scalars(select(Image).where(Image.project_id == project_id).order_by(Image.id)))
    if not images:
        raise HTTPException(400, "Project has no images")
    path = export_zip(project, images, format, only_done=only_done)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in project.name)
    return FileResponse(
        path,
        media_type="application/zip",
        filename=f"{safe}-{format}.zip",
        background=BackgroundTask(os.unlink, path),
    )

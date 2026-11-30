"""Projects and their user-defined label sets.

Labels are data, never code: each project owns its list (order = hotkeys 1-9) and optional colours. Renaming a
label renames it on every existing annotation; deleting a label that is in use requires an explicit choice
(reassign the annotations to another label, or delete them), so no annotation is ever left with an unknown label.
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from ..config import DATA_DIR
from ..db import get_db
from ..models import Annotation, Event, Image, Project
from ..schemas import LabelCreate, LabelOrder, LabelUpdate, ProjectCreate, ProjectOut, ProjectUpdate

router = APIRouter(prefix="/projects", tags=["projects"])


def _clean_classes(classes: list[str]) -> list[str]:
    seen: list[str] = []
    for c in (c.strip() for c in classes):
        if c and c not in seen:
            seen.append(c[:100])
    return seen


def _get(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return project


def _label_usage(db: Session, project_id: int, label: str) -> int:
    return db.scalar(
        select(func.count(Annotation.id)).join(Image, Image.id == Annotation.image_id)
        .where(Image.project_id == project_id, Annotation.class_name == label)
    ) or 0


def _project_annotations(project_id: int):
    return select(Image.id).where(Image.project_id == project_id).scalar_subquery()


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)) -> Project:
    project = Project(name=body.name.strip(), classes=_clean_classes(body.classes))
    db.add(project)
    db.commit()
    return project


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)) -> list[Project]:
    return list(db.scalars(select(Project).order_by(Project.id)))


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, db: Session = Depends(get_db)) -> Project:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return project


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(project_id: int, body: ProjectUpdate, db: Session = Depends(get_db)) -> Project:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if body.name is not None:
        project.name = body.name.strip()
    if body.classes is not None:
        new = _clean_classes(body.classes)
        in_use = [c for c in project.classes if c not in new and _label_usage(db, project_id, c)]
        if in_use:
            raise HTTPException(409, f"Labels still used by annotations: {', '.join(in_use)}. "
                                     "Rename, reassign or delete them via /labels instead.")
        project.classes = new
        project.class_colors = {k: v for k, v in (project.class_colors or {}).items() if k in new}
    db.commit()
    return project


# ---------------------------------------------------------------------------------------------- label management
@router.get("/{project_id}/labels")
def label_stats(project_id: int, db: Session = Depends(get_db)) -> list[dict]:
    """Each label with its colour and how many annotations use it (shown in the label editor)."""
    project = _get(db, project_id)
    counts = dict(db.execute(
        select(Annotation.class_name, func.count(Annotation.id)).join(Image, Image.id == Annotation.image_id)
        .where(Image.project_id == project_id).group_by(Annotation.class_name)
    ).all())
    return [{"name": c, "color": (project.class_colors or {}).get(c), "count": counts.get(c, 0)}
            for c in project.classes]


@router.post("/{project_id}/labels", response_model=ProjectOut, status_code=201)
def add_label(project_id: int, body: LabelCreate, db: Session = Depends(get_db)) -> Project:
    project = _get(db, project_id)
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Label name is empty")
    if name in project.classes:
        raise HTTPException(409, f"Label '{name}' already exists")
    project.classes = [*project.classes, name]
    if body.color:
        project.class_colors = {**(project.class_colors or {}), name: body.color}
    db.commit()
    return project


@router.patch("/{project_id}/labels/{label}", response_model=ProjectOut)
def update_label(project_id: int, label: str, body: LabelUpdate, db: Session = Depends(get_db)) -> Project:
    project = _get(db, project_id)
    if label not in project.classes:
        raise HTTPException(404, f"Label '{label}' not found")
    colors = dict(project.class_colors or {})
    name = label
    if body.new_name is not None and body.new_name.strip() != label:
        name = body.new_name.strip()
        if not name:
            raise HTTPException(422, "Label name is empty")
        if name in project.classes:
            raise HTTPException(409, f"Label '{name}' already exists")
        db.execute(update(Annotation).where(Annotation.image_id.in_(_project_annotations(project_id)),
                                            Annotation.class_name == label).values(class_name=name))
        project.classes = [name if c == label else c for c in project.classes]
        if label in colors:
            colors[name] = colors.pop(label)
    if body.color is not None:
        colors[name] = body.color
    project.class_colors = colors
    db.commit()
    return project


@router.delete("/{project_id}/labels/{label}", response_model=ProjectOut)
def delete_label(
    project_id: int,
    label: str,
    reassign_to: str | None = Query(None, description="move this label's annotations to another label"),
    delete_annotations: bool = Query(False, description="delete this label's annotations"),
    db: Session = Depends(get_db),
) -> Project:
    project = _get(db, project_id)
    if label not in project.classes:
        raise HTTPException(404, f"Label '{label}' not found")
    used = _label_usage(db, project_id, label)
    scope = (Annotation.image_id.in_(_project_annotations(project_id)), Annotation.class_name == label)
    if used:
        if reassign_to:
            if reassign_to == label or reassign_to not in project.classes:
                raise HTTPException(422, f"Cannot reassign to '{reassign_to}'")
            db.execute(update(Annotation).where(*scope).values(class_name=reassign_to))
        elif delete_annotations:
            for a in db.scalars(select(Annotation).where(*scope)):
                db.delete(a)
        else:
            raise HTTPException(409, f"Label '{label}' is used by {used} annotation(s): "
                                     "pass reassign_to=<label> or delete_annotations=true")
    project.classes = [c for c in project.classes if c != label]
    project.class_colors = {k: v for k, v in (project.class_colors or {}).items() if k != label}
    db.commit()
    return project


@router.put("/{project_id}/labels/order", response_model=ProjectOut)
def reorder_labels(project_id: int, body: LabelOrder, db: Session = Depends(get_db)) -> Project:
    project = _get(db, project_id)
    if sorted(body.classes) != sorted(project.classes):
        raise HTTPException(422, "The new order must contain exactly the project's labels")
    project.classes = list(body.classes)
    db.commit()
    return project


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: int, db: Session = Depends(get_db)) -> None:
    """Delete a project completely: its images (and their files on disk), annotations and telemetry."""
    p = db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "Project not found")
    for im in p.images:
        (DATA_DIR / im.stored_path).unlink(missing_ok=True)
        if im.original_path:
            (DATA_DIR / im.original_path).unlink(missing_ok=True)
    db.execute(delete(Event).where(Event.project_id == project_id))
    db.delete(p)  # images and annotations are deleted with it (cascade)
    db.commit()

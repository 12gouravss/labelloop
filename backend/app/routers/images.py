import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import DATA_DIR, IMAGES_DIR
from ..db import get_db
from ..models import Annotation, Image, Project
from ..schemas import ImageOut, ImageStatus
from ..services.ingest import IngestError, ingest

router = APIRouter(tags=["images"])

def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "image"
    return stem[:120]


def _unique_name(directory: Path, name: str) -> str:
    candidate, i = name, 1
    while (directory / candidate).exists():
        p = Path(name)
        candidate = f"{p.stem}_{i}{p.suffix}"
        i += 1
    return candidate


def _to_out(im: Image, n_annotations: int) -> ImageOut:
    return ImageOut(
        id=im.id,
        project_id=im.project_id,
        filename=im.filename,
        width=im.width,
        height=im.height,
        status=im.status,
        n_annotations=n_annotations,
        source_info=im.source_info,
        has_original=im.original_path is not None,
    )


@router.post("/projects/{project_id}/images", response_model=list[ImageOut], status_code=201)
async def upload_images(project_id: int, files: list[UploadFile], db: Session = Depends(get_db)) -> list[ImageOut]:
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    target = IMAGES_DIR / str(project_id)
    target.mkdir(parents=True, exist_ok=True)

    out: list[ImageOut] = []
    for f in files:
        raw = await f.read()
        try:
            res = ingest(raw, f.filename or "image")
        except IngestError as exc:
            raise HTTPException(400, f"{f.filename}: {exc}") from exc

        base = _safe_name(f.filename or "image")
        display_name = Path(base).stem + res.display_ext if res.display_ext else base
        name = _unique_name(target, display_name)
        (target / name).write_bytes(res.display)
        original_rel = None
        if res.original is not None:  # keep the untouched upload for exports
            odir = target / "originals"
            odir.mkdir(exist_ok=True)
            oname = _unique_name(odir, base)
            (odir / oname).write_bytes(res.original)
            original_rel = str(Path("images") / str(project_id) / "originals" / oname)
        info = res.source_info + (f"; {'; '.join(res.notes)}" if res.notes else "")
        im = Image(
            project_id=project_id,
            filename=name,
            stored_path=str(Path("images") / str(project_id) / name),
            original_path=original_rel,
            source_info=info[:300],
            width=res.width,
            height=res.height,
        )
        db.add(im)
        db.flush()
        out.append(_to_out(im, 0))
    db.commit()
    return out


@router.get("/projects/{project_id}/images", response_model=list[ImageOut])
def list_images(project_id: int, db: Session = Depends(get_db)) -> list[ImageOut]:
    if not db.get(Project, project_id):
        raise HTTPException(404, "Project not found")
    counts = dict(
        db.execute(
            select(Annotation.image_id, func.count(Annotation.id))
            .join(Image, Image.id == Annotation.image_id)
            .where(Image.project_id == project_id)
            .group_by(Annotation.image_id)
        ).all()
    )
    images = db.scalars(select(Image).where(Image.project_id == project_id).order_by(Image.id))
    return [_to_out(im, counts.get(im.id, 0)) for im in images]


@router.get("/images/{image_id}/file")
def image_file(image_id: int, db: Session = Depends(get_db)) -> FileResponse:
    im = db.get(Image, image_id)
    if not im:
        raise HTTPException(404, "Image not found")
    return FileResponse(DATA_DIR / im.stored_path)


@router.put("/images/{image_id}/status", response_model=ImageOut)
def set_status(image_id: int, body: ImageStatus, db: Session = Depends(get_db)) -> ImageOut:
    im = db.get(Image, image_id)
    if not im:
        raise HTTPException(404, "Image not found")
    im.status = body.status
    db.commit()
    return _to_out(im, len(im.annotations))


@router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: Session = Depends(get_db)) -> None:
    im = db.get(Image, image_id)
    if not im:
        raise HTTPException(404, "Image not found")
    (DATA_DIR / im.stored_path).unlink(missing_ok=True)
    if im.original_path:
        (DATA_DIR / im.original_path).unlink(missing_ok=True)
    db.delete(im)
    db.commit()

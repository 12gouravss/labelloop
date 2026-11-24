import io
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import DATA_DIR, IMAGES_DIR
from ..db import get_db
from ..models import Annotation, Image, Project
from ..schemas import ImageOut, ImageStatus

router = APIRouter(tags=["images"])

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}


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
            pil = PILImage.open(io.BytesIO(raw))
            fmt = pil.format
            pil.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(400, f"{f.filename}: not a readable image") from exc
        if fmt not in ALLOWED_FORMATS:
            raise HTTPException(400, f"{f.filename}: unsupported format {fmt}")

        # Browsers apply EXIF orientation when displaying; model decoders do not. Bake it in so that
        # pixel coordinates are identical everywhere (otherwise masks would be rotated vs. the display).
        data = raw
        if pil.getexif().get(0x0112, 1) != 1:
            pil = ImageOps.exif_transpose(pil)
            buf = io.BytesIO()
            pil.save(buf, format=fmt, quality=95)
            data = buf.getvalue()

        name = _unique_name(target, _safe_name(f.filename or "image"))
        (target / name).write_bytes(data)
        im = Image(
            project_id=project_id,
            filename=name,
            stored_path=str(Path("images") / str(project_id) / name),
            width=pil.width,
            height=pil.height,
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
    db.delete(im)
    db.commit()

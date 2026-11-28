from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _now() -> datetime:
    return datetime.now(UTC)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    classes: Mapped[list] = mapped_column(JSON, default=list)  # user-defined label names, in hotkey order
    class_colors: Mapped[dict] = mapped_column(JSON, default=dict)  # label name -> "#rrggbb" (optional)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    images: Mapped[list["Image"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(300))
    stored_path: Mapped[str] = mapped_column(String(500))  # display copy, relative to DATA_DIR
    # untouched upload when the display copy had to be converted (TIFF, 16-bit, DICOM...), relative to DATA_DIR
    original_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    source_info: Mapped[str | None] = mapped_column(String(300), nullable=True)  # e.g. "DICOM CT MONOCHROME2"
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="todo")  # todo | done
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    class_name: Mapped[str] = mapped_column(String(100))
    bbox: Mapped[list] = mapped_column(JSON)  # [x, y, w, h] in pixels
    polygon: Mapped[list] = mapped_column(JSON)  # [[x, y], ...] main (largest) piece, in pixels
    # further pieces of the same object, e.g. a car split by a pole: [[[x, y], ...], ...]
    extra_polygons: Mapped[list] = mapped_column(JSON, default=list)
    source: Mapped[str] = mapped_column(String(20), default="manual")  # manual | sam2 | grabcut | ...
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # appearance embedding of the object crop (SigLIP), filled lazily; the project's few-shot examples for
    # class suggestion. Cleared when the geometry changes; tagged with the model so models are never mixed.
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    image: Mapped[Image] = relationship(back_populates="annotations")


class Event(Base):
    """Interaction telemetry used to measure annotation effort (manual vs. assisted)."""

    __tablename__ = "events"
    __table_args__ = (Index("ix_events_session_image", "session_id", "image_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64))
    project_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    image_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mode: Mapped[str] = mapped_column(String(20))  # manual | assisted
    type: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    client_ts: Mapped[float] = mapped_column(Float)  # ms since epoch, from the browser
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

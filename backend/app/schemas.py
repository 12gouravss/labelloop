from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BBox = Annotated[list[float], Field(min_length=4, max_length=4)]


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    classes: list[str] = Field(default_factory=list)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    classes: list[str] | None = None


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    classes: list[str]
    class_colors: dict[str, str] = Field(default_factory=dict)
    created_at: datetime

    @field_validator("class_colors", mode="before")
    @classmethod
    def _none_to_dict(cls, v):
        return v or {}


HexColor = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
LabelName = Annotated[str, Field(min_length=1, max_length=100)]


class LabelCreate(BaseModel):
    name: LabelName
    color: HexColor | None = None


class LabelUpdate(BaseModel):
    new_name: LabelName | None = None
    color: HexColor | None = None


class LabelOrder(BaseModel):
    classes: list[str]


class ImageOut(BaseModel):
    id: int
    project_id: int
    filename: str
    width: int
    height: int
    status: str
    n_annotations: int = 0
    source_info: str | None = None  # how the upload was read / converted, e.g. "TIFF uint16, 1 band(s)"
    has_original: bool = False  # True when the display copy was converted and the original is kept


class ImageStatus(BaseModel):
    status: Literal["todo", "done"]


def _check_points(v: list[list[float]]) -> list[list[float]]:
    if len(v) < 3 or any(len(p) != 2 for p in v):
        raise ValueError("a polygon needs at least 3 points, each [x, y]")
    return v


class AnnotationIn(BaseModel):
    class_name: str = Field(min_length=1, max_length=100)
    bbox: BBox
    polygon: list[list[float]] = Field(min_length=3)
    extra_polygons: list[list[list[float]]] = Field(default_factory=list)
    source: str = "manual"
    score: float | None = None

    @field_validator("polygon")
    @classmethod
    def _points(cls, v: list[list[float]]) -> list[list[float]]:
        return _check_points(v)

    @field_validator("extra_polygons")
    @classmethod
    def _extra(cls, v: list[list[list[float]]]) -> list[list[list[float]]]:
        return [_check_points(p) for p in v]


class AnnotationUpdate(BaseModel):
    class_name: str | None = Field(default=None, min_length=1, max_length=100)
    bbox: BBox | None = None
    polygon: list[list[float]] | None = Field(default=None, min_length=3)
    extra_polygons: list[list[list[float]]] | None = None


class AnnotationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    image_id: int
    class_name: str
    bbox: list[float]
    polygon: list[list[float]]
    extra_polygons: list[list[list[float]]] = Field(default_factory=list)
    source: str
    score: float | None

    @field_validator("extra_polygons", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return v or []


class ClickPoint(BaseModel):
    x: float
    y: float
    label: Literal[0, 1]  # 1 = foreground (positive), 0 = background (negative)


class SegmentRequest(BaseModel):
    image_id: int
    points: list[ClickPoint] = Field(default_factory=list)
    box: BBox | None = None  # [x1, y1, x2, y2]

    @field_validator("box")
    @classmethod
    def _box(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and (v[2] <= v[0] or v[3] <= v[1]):
            raise ValueError("box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        return v


class EventIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    project_id: int | None = None
    image_id: int | None = None
    mode: Literal["manual", "assisted"]
    type: str = Field(min_length=1, max_length=40)
    payload: dict[str, Any] = Field(default_factory=dict)
    client_ts: float


class EventOut(EventIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


def _check_box(v: list[float]) -> list[float]:
    if v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError("box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
    return v


class SuggestRequest(BaseModel):
    image_id: int
    box: BBox  # [x1, y1, x2, y2] of the object to name

    @field_validator("box")
    @classmethod
    def _box(cls, v: list[float]) -> list[float]:
        return _check_box(v)


class AutoAnnotateRequest(BaseModel):
    image_id: int
    labels: list[str] | None = None  # subset of the project's labels; default all
    threshold: float = Field(0.2, ge=0.01, le=0.99)


class MissedRequest(BaseModel):
    image_id: int
    threshold: float | None = Field(None, ge=0.01, le=0.99)  # default: MISSED_THRESHOLD

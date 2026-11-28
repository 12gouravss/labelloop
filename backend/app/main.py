from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import models  # noqa: F401  (register tables)
from .config import CORS_ORIGINS
from .db import Base, engine
from .routers import ai, annotations, events, export, images, projects

# columns added after the first release: (table, column, SQL type, value for existing rows)
NEW_COLUMNS = [
    ("annotations", "extra_polygons", "JSON", "'[]'"),
    ("images", "original_path", "VARCHAR(500)", None),
    ("images", "source_info", "VARCHAR(300)", None),
    ("projects", "class_colors", "JSON", "'{}'"),
    ("annotations", "embedding", "JSON", None),
    ("annotations", "embedding_model", "VARCHAR(120)", None),
]


def _add_missing_columns() -> None:
    """Minimal forward migration so existing databases keep working (Alembic is on the roadmap)."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    for table, column, sql_type, fill in NEW_COLUMNS:
        if column in {c["name"] for c in insp.get_columns(table)}:
            continue
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
            if fill is not None:
                conn.execute(text(f"UPDATE {table} SET {column} = {fill}"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    _add_missing_columns()  # minimal forward migration for existing databases (Alembic is on the roadmap)
    yield


app = FastAPI(title="LabelLoop API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for r in (projects.router, images.router, annotations.router, ai.router, events.router, export.router):
    app.include_router(r, prefix="/api")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

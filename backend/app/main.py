from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import models  # noqa: F401  (register tables)
from .config import CORS_ORIGINS
from .db import Base, engine
from .routers import ai, annotations, events, export, images, projects


def _add_missing_columns() -> None:
    from sqlalchemy import inspect, text

    cols = {c["name"] for c in inspect(engine).get_columns("annotations")}
    if "extra_polygons" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE annotations ADD COLUMN extra_polygons JSON"))
            conn.execute(text("UPDATE annotations SET extra_polygons = '[]'"))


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

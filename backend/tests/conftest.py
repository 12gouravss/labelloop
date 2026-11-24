import os
import tempfile

# Must be set before the app is imported.
_tmp = tempfile.mkdtemp(prefix="labelloop-test-")
os.environ["DATA_DIR"] = _tmp
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import io  # noqa: E402
import shutil  # noqa: E402

import pytest  # noqa: E402
from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402


@pytest.fixture()
def client():
    from app.config import IMAGES_DIR

    shutil.rmtree(IMAGES_DIR, ignore_errors=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.drop_all(engine)
    with TestClient(app) as c:  # lifespan creates tables
        yield c


def make_png(width=200, height=100, color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def project_with_image(client):
    p = client.post("/api/projects", json={"name": "Demo Set", "classes": ["cat", "dog", "cat"]}).json()
    r = client.post(
        f"/api/projects/{p['id']}/images",
        files=[("files", ("a b.png", make_png(), "image/png"))],
    )
    assert r.status_code == 201, r.text
    return p, r.json()[0]

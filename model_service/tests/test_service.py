import os
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="labelloop-model-")
os.environ["DATA_DIR"] = _tmp
os.environ["MODEL_BACKEND"] = "grabcut"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from model_service.app.main import app  # noqa: E402
from model_service.tests.test_grabcut import synthetic_disk  # noqa: E402


def test_health_and_segment_endpoint():
    img, gt = synthetic_disk()
    (Path(_tmp) / "images").mkdir()
    Image.fromarray(img).save(Path(_tmp) / "images" / "disk.png")
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["backend"] == "grabcut"
        body = {"image_id": 1, "image_path": "images/disk.png", "points": [{"x": 160, "y": 120, "label": 1}]}
        r1 = c.post("/v1/segment", json=body).json()
        assert not r1["empty"] and len(r1["polygon"]) >= 8 and r1["embedding_cached"] is False
        assert r1["polygons"][0] == r1["polygon"]
        r2 = c.post("/v1/segment", json=body).json()
        assert r2["embedding_cached"] is True
        assert c.post("/v1/segment", json={**body, "image_path": "../../etc/passwd"}).status_code == 404
        assert c.post("/v1/segment", json={**body, "image_path": "images/missing.png"}).status_code == 404

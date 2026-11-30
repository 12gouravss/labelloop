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


class FakeEmbedder:
    """Deterministic stand-in for SigLIP: an image crop's embedding is its mean colour; a label's is a fixed colour."""
    scale = 50.0
    colours = {"red thing": (1, 0, 0), "green thing": (0, 1, 0), "blue thing": (0, 0, 1)}

    def image(self, image, boxes):
        import numpy as np
        out = []
        for x1, y1, x2, y2 in boxes:
            c = image[int(y1):int(y2), int(x1):int(x2)].reshape(-1, 3).mean(0) + 1e-3
            out.append(c / np.linalg.norm(c))
        return np.array(out)

    def text(self, labels):
        import numpy as np
        t = np.array([self.colours.get(lab, (1, 1, 1)) for lab in labels], float) + 1e-3
        return t / np.linalg.norm(t, axis=1, keepdims=True)


class FakeDetector:
    def run(self, key, image, labels):
        import numpy as np
        boxes = np.array([[100, 60, 220, 180], [102, 62, 218, 178], [5, 5, 15, 15]], float)
        scores = np.array([[0.9], [0.6], [0.05]]) if labels else np.zeros((3, 0))
        return {"boxes": boxes, "scores": scores, "objectness": np.array([0.8, 0.7, 0.3])}

    from model_service.app.assist.models import Detector as _D
    detections = staticmethod(_D.detections)
    objects = staticmethod(_D.objects)


def test_assist_endpoints_with_stand_in_models(monkeypatch):
    import numpy as np

    from model_service.app.assist import models

    img, _ = synthetic_disk()
    (Path(_tmp) / "images").mkdir(exist_ok=True)
    Image.fromarray(img).save(Path(_tmp) / "images" / "disk2.png")
    fakes = {"embedder": FakeEmbedder(), "detector": FakeDetector()}
    monkeypatch.setattr(models, "get", lambda name: fakes[name])
    ref = {"image_id": 7, "image_path": "images/disk2.png"}
    colour = img[120, 160].astype(float)  # the disk's colour decides which label is closest
    with TestClient(app) as c:
        labels = ["red thing", "green thing", "blue thing"]
        r = c.post("/v1/classify", json={**ref, "box": [110, 70, 210, 170], "labels": labels}).json()
        expected = labels[int(np.argmax(colour))]
        assert r["suggestions"][0]["label"] == expected and r["calibration"]["reason"].startswith("learning")
        assert abs(sum(s["p"] for s in r["suggestions"]) - 1) < 1e-3 and len(r["embedding"]) == 3
        # the user's own examples can overrule the label names: say this colour is called "blue thing"
        emb = c.post("/v1/embed", json={**ref, "boxes": [[110, 70, 210, 170]]}).json()["embeddings"][0]
        other = [round(v, 3) for v in np.roll(emb, 1)]
        ex = [{"label": "blue thing", "embedding": emb}] * 30 + [{"label": "red thing", "embedding": other}] * 30
        r2 = c.post("/v1/classify", json={**ref, "box": [110, 70, 210, 170], "labels": labels, "exemplars": ex}).json()
        assert r2["calibration"]["method"] in ("examples", "blend") and r2["suggestions"][0]["label"] == "blue thing"
        assert r2["calibration"]["accuracy"]["names"] < r2["calibration"]["accuracy"][r2["calibration"]["method"]]
        # auto-annotate: duplicates suppressed, low scores dropped, each detection outlined (GrabCut here)
        d = c.post("/v1/detect", json={**ref, "labels": ["red thing"], "threshold": 0.2}).json()["detections"]
        assert len(d) == 1 and d[0]["label"] == "red thing" and len(d[0]["polygon"]) >= 3
        o = c.post("/v1/objects", json={**ref, "threshold": 0.5}).json()["objects"]
        assert len(o) == 1 and o[0]["score"] == 0.8
        assert c.post("/v1/classify", json={**ref, "box": [0, 0, 5, 5], "labels": []}).status_code == 422

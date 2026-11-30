from app.services import ai_client, assist

from .conftest import make_png

POLY = [[10, 10], [60, 10], [60, 50], [10, 50]]


def _ann(client, image_id, label, x=10, y=10, w=50, h=40):
    poly = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    r = client.post(f"/api/images/{image_id}/annotations",
                    json={"class_name": label, "bbox": [x, y, w, h], "polygon": poly, "source": "manual"})
    assert r.status_code == 201, r.text
    return r.json()


def _second_image(client, project_id):
    r = client.post(f"/api/projects/{project_id}/images", files=[("files", ("b.png", make_png(), "image/png"))])
    return r.json()[0]


def test_suggest_uses_other_images_as_examples_and_backfills_once(client, project_with_image, monkeypatch):
    p, im = project_with_image
    other = _second_image(client, p["id"])
    _ann(client, other["id"], "cat")
    _ann(client, other["id"], "dog", x=100)
    _ann(client, im["id"], "dog")  # same image as the query: must not be its own example
    calls = {"embed": 0}

    def fake_embed(image_id, image_path, boxes):
        calls["embed"] += 1
        return {"embeddings": [[1.0, 0.0] for _ in boxes], "model": "m1"}

    seen = {}

    def fake_classify(image_id, image_path, box, labels, exemplars, **kw):
        seen["exemplars"], seen["kw"] = exemplars, kw
        return {"suggestions": [{"label": "cat", "p": 0.8}, {"label": "dog", "p": 0.2}], "embedding": [1, 0],
                "calibration": {"auto_threshold": 0.7}}

    monkeypatch.setattr(ai_client, "embed", fake_embed)
    monkeypatch.setattr(ai_client, "classify", fake_classify)
    monkeypatch.setattr(ai_client, "embedder_id", lambda: "m1")
    body = {"image_id": im["id"], "box": [10, 10, 60, 50]}
    r = client.post("/api/ai/suggest", json=body).json()
    assert r["confident"] is True and "embedding" not in r
    assert sorted(e["label"] for e in seen["exemplars"]) == ["cat", "dog"] and calls["embed"] == 1
    assert all(e["id"] and e["image_id"] == other["id"] for e in seen["exemplars"])  # for grouped self-checks
    assert seen["kw"] == {"min_examples": 6, "target_precision": 0.9}
    client.post("/api/ai/suggest", json=body)
    assert calls["embed"] == 1  # stored, not recomputed
    # editing the geometry invalidates the stored embedding
    ann = client.get(f"/api/images/{other['id']}/annotations").json()[0]
    client.patch(f"/api/annotations/{ann['id']}", json={"bbox": [12, 10, 50, 40], "polygon": POLY})
    client.post("/api/ai/suggest", json=body)
    assert calls["embed"] == 2
    # a different embedding model never mixes with stored ones
    monkeypatch.setattr(ai_client, "embedder_id", lambda: "m2")
    client.post("/api/ai/suggest", json=body)
    assert calls["embed"] == 3


def test_confidence_rule():
    assert assist.is_confident([{"p": 0.7}, {"p": 0.2}], 0.6)
    assert not assist.is_confident([{"p": 0.55}, {"p": 0.1}], 0.6)  # below what the project's own check allows
    assert not assist.is_confident([{"p": 0.99}], None)  # not yet proven on this project's labels


def test_auto_annotate_skips_objects_already_annotated(client, project_with_image, monkeypatch):
    p, im = project_with_image
    _ann(client, im["id"], "cat")  # box 10,10,60,50

    def fake_detect(image_id, image_path, labels, threshold):
        assert labels == ["cat", "dog"]
        return {"detections": [{"label": "cat", "score": 0.9, "box": [11, 11, 59, 49], "polygon": POLY},
                               {"label": "dog", "score": 0.5, "box": [100, 20, 150, 80], "polygon": POLY}]}

    monkeypatch.setattr(ai_client, "detect", fake_detect)
    r = client.post("/api/ai/auto-annotate", json={"image_id": im["id"]}).json()
    assert [d["label"] for d in r["proposals"]] == ["dog"] and r["n_already_annotated"] == 1
    bad = client.post("/api/ai/auto-annotate", json={"image_id": im["id"], "labels": ["horse"]})
    assert bad.status_code == 422


def test_missed_check_ignores_covered_parts_and_background(client, project_with_image, monkeypatch):
    p, im = project_with_image  # 200 x 100
    _ann(client, im["id"], "cat")

    def fake_objects(image_id, image_path, threshold, labels=None):
        assert labels == ["cat", "dog"]  # looks for the project's labels only
        return {"objects": [
            {"score": 0.9, "box": [12, 12, 58, 48]},   # the annotated cat
            {"score": 0.8, "box": [20, 20, 40, 40]},   # a part of the cat (ear, eye...)
            {"score": 0.7, "box": [0, 0, 200, 100]},   # whole scene
            {"score": 0.6, "box": [120, 30, 170, 90]},  # genuinely missed
        ]}

    monkeypatch.setattr(ai_client, "objects", fake_objects)
    r = client.post("/api/ai/missed", json={"image_id": im["id"]}).json()
    assert [o["box"] for o in r["objects"]] == [[120, 30, 170, 90]]


def test_assist_reports_model_service_down(client, project_with_image, monkeypatch):
    p, im = project_with_image

    def boom(*a, **k):
        raise ai_client.ModelServiceError("down", 503)

    monkeypatch.setattr(ai_client, "detect", boom)
    assert client.post("/api/ai/auto-annotate", json={"image_id": im["id"]}).status_code == 503


def test_open_set_guard():
    assert assist.maybe_new_label({"label_match": 0.01, "exemplar_sim": None}, 0.05, 0.8)
    assert assist.maybe_new_label({"label_match": 0.01, "exemplar_sim": 0.5}, 0.05, 0.8)
    assert not assist.maybe_new_label({"label_match": 0.01, "exemplar_sim": 0.9}, 0.05, 0.8)  # looks like your examples
    assert not assist.maybe_new_label({"label_match": 0.3, "exemplar_sim": None}, 0.05, 0.8)  # the name fits
    assert not assist.maybe_new_label({"label_match": None, "exemplar_sim": None}, 0.05, 0.8)  # no signal: no claim


def test_backfill_reaches_every_label(client, project_with_image, monkeypatch):
    p, im = project_with_image
    other = _second_image(client, p["id"])
    for i in range(6):
        _ann(client, other["id"], "cat", x=i * 5)
    _ann(client, other["id"], "dog", x=150)
    monkeypatch.setattr(assist, "EMBED_BACKFILL_PER_REQUEST", 2)
    embedded = []

    def fake_embed(image_id, image_path, boxes):
        embedded.extend(boxes)
        return {"embeddings": [[1.0, 0.0] for _ in boxes], "model": "m1"}

    monkeypatch.setattr(ai_client, "embed", fake_embed)
    monkeypatch.setattr(ai_client, "classify", lambda *a, **k: {"suggestions": [{"label": "cat", "p": 1.0}]})
    monkeypatch.setattr(ai_client, "embedder_id", lambda: "m1")
    client.post("/api/ai/suggest", json={"image_id": im["id"], "box": [10, 10, 60, 50]})
    assert [150, 10, 200, 50] in embedded  # the dog got an example although cats come first and outnumber it

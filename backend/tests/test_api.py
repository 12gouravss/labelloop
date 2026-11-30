import io
import json
import zipfile

import pytest
from app.services import ai_client
from PIL import Image

from tests.conftest import make_png

SQUARE = [[10, 10], [60, 10], [60, 60], [10, 60]]
BBOX = [10, 10, 50, 50]


def test_classes_are_deduplicated(project_with_image):
    p, _ = project_with_image
    assert p["classes"] == ["cat", "dog"]


def test_upload_sanitizes_name_and_reads_size(project_with_image):
    _, im = project_with_image
    assert im["filename"] == "a_b.png"
    assert (im["width"], im["height"]) == (200, 100)


def test_upload_rejects_non_image(client):
    p = client.post("/api/projects", json={"name": "x", "classes": ["a"]}).json()
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("x.png", b"not an image", "image/png"))])
    assert r.status_code == 400


def test_exif_orientation_is_baked_in(client):
    p = client.post("/api/projects", json={"name": "x", "classes": ["a"]}).json()
    img = Image.new("RGB", (40, 20), (0, 255, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW when displayed -> 20 x 40
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("r.jpg", buf.getvalue(), "image/jpeg"))])
    assert (r.json()[0]["width"], r.json()[0]["height"]) == (20, 40)


def test_annotation_crud_and_validation(client, project_with_image):
    _, im = project_with_image
    url = f"/api/images/{im['id']}/annotations"
    ok = client.post(url, json={"class_name": "cat", "bbox": BBOX, "polygon": SQUARE})
    assert ok.status_code == 201
    ann = ok.json()
    assert client.post(url, json={"class_name": "bird", "bbox": BBOX, "polygon": SQUARE}).status_code == 422
    far = [[0, 0], [5000, 0], [5000, 5000]]
    assert client.post(url, json={"class_name": "cat", "bbox": BBOX, "polygon": far}).status_code == 422
    assert client.patch(f"/api/annotations/{ann['id']}", json={"class_name": "dog"}).json()["class_name"] == "dog"
    assert client.delete(f"/api/annotations/{ann['id']}").status_code == 204
    assert client.get(url).json() == []


def test_export_coco_contains_images_and_correct_geometry(client, project_with_image):
    p, im = project_with_image
    client.post(
        f"/api/images/{im['id']}/annotations",
        json={"class_name": "dog", "bbox": BBOX, "polygon": SQUARE, "source": "sam2", "score": 0.9},
    )
    r = client.get(f"/api/projects/{p['id']}/export?format=coco")
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    assert "images/a_b.png" in zf.namelist()
    coco = json.loads(zf.read("annotations.json"))
    assert [c["name"] for c in coco["categories"]] == ["cat", "dog"]
    a = coco["annotations"][0]
    assert a["category_id"] == 2 and a["area"] == 2500.0 and a["iscrowd"] == 0
    assert a["segmentation"] == [[10, 10, 60, 10, 60, 60, 10, 60]]
    assert a["attributes"]["source"] == "sam2"


def test_export_yolo_is_normalised(client, project_with_image):
    p, im = project_with_image
    client.post(f"/api/images/{im['id']}/annotations", json={"class_name": "cat", "bbox": BBOX, "polygon": SQUARE})
    det = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=yolo").content))
    cx, cy, w, h = map(float, det.read("labels/a_b.txt").decode().split()[1:])
    assert (cx, cy, w, h) == pytest.approx((35 / 200, 35 / 100, 50 / 200, 50 / 100))
    assert "0: cat" in det.read("data.yaml").decode()
    seg = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=yolo-seg").content))
    assert len(seg.read("labels/a_b.txt").decode().split()) == 1 + 8


def test_export_leaves_out_images_without_annotations(client, project_with_image):
    p, im = project_with_image
    r = client.get(f"/api/projects/{p['id']}/export?format=coco")
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    assert json.loads(zf.read("annotations.json"))["images"] == []
    assert not [n for n in zf.namelist() if n.startswith("images/")]


def test_export_only_done(client, project_with_image):
    p, im = project_with_image
    client.post(f"/api/images/{im['id']}/annotations", json={"class_name": "cat", "bbox": BBOX, "polygon": SQUARE})
    r = client.get(f"/api/projects/{p['id']}/export?format=coco&only_done=true")
    assert json.loads(zipfile.ZipFile(io.BytesIO(r.content)).read("annotations.json"))["images"] == []
    client.put(f"/api/images/{im['id']}/status", json={"status": "done"})
    r = client.get(f"/api/projects/{p['id']}/export?format=coco&only_done=true")
    assert len(json.loads(zipfile.ZipFile(io.BytesIO(r.content)).read("annotations.json"))["images"]) == 1


def test_events_roundtrip(client, project_with_image):
    p, im = project_with_image
    ev = {
        "session_id": "s1",
        "project_id": p["id"],
        "image_id": im["id"],
        "mode": "assisted",
        "type": "click_pos",
        "payload": {"x": 1, "y": 2},
        "client_ts": 1000.0,
    }
    assert client.post("/api/events", json=[ev, {**ev, "client_ts": 900.0}]).json() == {"stored": 2}
    got = client.get(f"/api/projects/{p['id']}/events").json()
    assert [e["client_ts"] for e in got] == [900.0, 1000.0]  # ordered by client timestamp
    bad = client.post("/api/events", json=[{**ev, "mode": "robot"}])
    assert bad.status_code == 422


def test_ai_segment_proxies_to_model_service(client, project_with_image, monkeypatch):
    _, im = project_with_image
    seen = {}

    def fake(image_id, image_path, points, box):
        seen.update(image_id=image_id, image_path=image_path, points=points, box=box)
        return {"polygon": SQUARE, "bbox": BBOX, "score": 0.9, "backend": "fake"}

    monkeypatch.setattr(ai_client, "segment", fake)
    r = client.post("/api/ai/segment", json={"image_id": im["id"], "points": [{"x": 5, "y": 5, "label": 1}]})
    assert r.status_code == 200 and r.json()["backend"] == "fake"
    assert seen["image_path"].endswith("a_b.png") and seen["points"] == [{"x": 5.0, "y": 5.0, "label": 1}]
    assert client.post("/api/ai/segment", json={"image_id": im["id"]}).status_code == 422


def test_ai_segment_reports_unreachable_model_service(client, project_with_image, monkeypatch):
    _, im = project_with_image

    def boom(**_):
        raise ai_client.ModelServiceError("down", 503)

    monkeypatch.setattr(ai_client, "segment", boom)
    r = client.post("/api/ai/segment", json={"image_id": im["id"], "points": [{"x": 5, "y": 5, "label": 1}]})
    assert r.status_code == 503


def test_png_helper_is_valid():
    assert Image.open(io.BytesIO(make_png())).size == (200, 100)


SQUARE2 = [[120, 20], [160, 20], [160, 60], [120, 60]]


def test_multi_piece_annotation_roundtrip_and_export(client, project_with_image):
    p, im = project_with_image
    r = client.post(f"/api/images/{im['id']}/annotations",
                    json={"class_name": "dog", "bbox": [10, 10, 150, 50], "polygon": SQUARE,
                          "extra_polygons": [SQUARE2], "source": "sam2"})
    assert r.status_code == 201, r.text
    assert r.json()["extra_polygons"] == [SQUARE2]
    bad = client.post(f"/api/images/{im['id']}/annotations",
                      json={"class_name": "dog", "bbox": BBOX, "polygon": SQUARE, "extra_polygons": [[[1, 1], [2, 2]]]})
    assert bad.status_code == 422  # a piece needs >= 3 points

    coco = json.loads(zipfile.ZipFile(io.BytesIO(
        client.get(f"/api/projects/{p['id']}/export?format=coco").content)).read("annotations.json"))
    a = coco["annotations"][0]
    assert len(a["segmentation"]) == 2 and a["area"] == 2500.0 + 1600.0

    seg = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=yolo-seg").content))
    vals = seg.read("labels/a_b.txt").decode().split()
    assert vals[0] == "1" and (len(vals) - 1) % 2 == 0 and (len(vals) - 1) // 2 == 4 + 5 + 1  # bridged ring


def test_merge_pieces_keeps_area():
    from app.services.export import merge_pieces, polygon_area

    merged = merge_pieces([SQUARE, SQUARE2])
    assert polygon_area(merged) == pytest.approx(polygon_area(SQUARE) + polygon_area(SQUARE2))


def test_old_database_gets_extra_polygons_column(client, project_with_image):
    from app.db import engine
    from app.main import _add_missing_columns
    from sqlalchemy import inspect, text

    p, im = project_with_image
    client.post(f"/api/images/{im['id']}/annotations", json={"class_name": "cat", "bbox": BBOX, "polygon": SQUARE})
    with engine.begin() as conn:  # simulate a database created before the column existed
        conn.execute(text("ALTER TABLE annotations DROP COLUMN extra_polygons"))
    assert "extra_polygons" not in {c["name"] for c in inspect(engine).get_columns("annotations")}
    _add_missing_columns()
    r = client.get(f"/api/images/{im['id']}/annotations")
    assert r.status_code == 200 and r.json()[0]["extra_polygons"] == []

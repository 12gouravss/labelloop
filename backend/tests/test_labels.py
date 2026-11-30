"""User-defined labels: add, rename (propagates), recolour, reorder, safe delete."""
SQ = [[10, 10], [60, 10], [60, 60], [10, 60]]


def ann(client, image_id, label):
    r = client.post(f"/api/images/{image_id}/annotations", json={"class_name": label, "bbox": [10, 10, 50, 50],
                                                                  "polygon": SQ})
    assert r.status_code == 201, r.text
    return r.json()


def test_add_rename_recolour_reorder(client, project_with_image):
    p, im = project_with_image
    pid = p["id"]
    r = client.post(f"/api/projects/{pid}/labels", json={"name": "polyp", "color": "#ff00aa"})
    assert r.status_code == 201 and r.json()["classes"][-1] == "polyp"
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "polyp"}).status_code == 409
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "x", "color": "red"}).status_code == 422
    a = ann(client, im["id"], "polyp")
    r = client.patch(f"/api/projects/{pid}/labels/polyp", json={"new_name": "adenoma", "color": "#00ff00"})
    assert r.status_code == 200
    body = r.json()
    assert "adenoma" in body["classes"] and "polyp" not in body["classes"]
    assert body["class_colors"]["adenoma"] == "#00ff00" and "polyp" not in body["class_colors"]
    got = client.get(f"/api/images/{im['id']}/annotations").json()
    assert next(x for x in got if x["id"] == a["id"])["class_name"] == "adenoma"  # rename propagated
    stats = {s["name"]: s for s in client.get(f"/api/projects/{pid}/labels").json()}
    assert stats["adenoma"]["count"] == 1 and stats["adenoma"]["color"] == "#00ff00"
    order = list(reversed(body["classes"]))
    assert client.put(f"/api/projects/{pid}/labels/order", json={"classes": order}).json()["classes"] == order
    assert client.put(f"/api/projects/{pid}/labels/order", json={"classes": order[:-1]}).status_code == 422


def test_rename_to_existing_is_refused(client, project_with_image):
    p, _ = project_with_image
    first, second = p["classes"][0], p["classes"][1]
    assert client.patch(f"/api/projects/{p['id']}/labels/{first}", json={"new_name": second}).status_code == 409


def test_delete_needs_explicit_choice_when_used(client, project_with_image):
    p, im = project_with_image
    pid = p["id"]
    first, second = p["classes"][0], p["classes"][1]
    ann(client, im["id"], first)
    ann(client, im["id"], first)
    r = client.delete(f"/api/projects/{pid}/labels/{first}")
    assert r.status_code == 409 and "2 annotation" in r.json()["detail"]
    r = client.delete(f"/api/projects/{pid}/labels/{first}", params={"reassign_to": second})
    assert r.status_code == 200 and first not in r.json()["classes"]
    labels = {x["class_name"] for x in client.get(f"/api/images/{im['id']}/annotations").json()}
    assert labels == {second}
    r = client.delete(f"/api/projects/{pid}/labels/{second}", params={"delete_annotations": True})
    assert r.status_code == 200 and client.get(f"/api/images/{im['id']}/annotations").json() == []


def test_project_patch_cannot_orphan_annotations(client, project_with_image):
    p, im = project_with_image
    first = p["classes"][0]
    ann(client, im["id"], first)
    r = client.patch(f"/api/projects/{p['id']}", json={"classes": [c for c in p["classes"] if c != first]})
    assert r.status_code == 409


def test_labels_are_per_project(client):
    a = client.post("/api/projects", json={"name": "med", "classes": ["lesion"]}).json()
    b = client.post("/api/projects", json={"name": "roads", "classes": ["crack", "pothole"]}).json()
    client.post(f"/api/projects/{a['id']}/labels", json={"name": "vessel"})
    assert client.get(f"/api/projects/{b['id']}").json()["classes"] == ["crack", "pothole"]


def test_delete_project_removes_everything(client, project_with_image):
    from app.config import DATA_DIR
    from app.db import SessionLocal
    from app.models import Event, Image

    p, im = project_with_image
    client.post(f"/api/images/{im['id']}/annotations",
                json={"class_name": "cat", "bbox": [1, 1, 5, 5], "polygon": [[1, 1], [6, 1], [6, 6]]})
    client.post("/api/events", json=[{"session_id": "s", "project_id": p["id"], "image_id": im["id"],
                                      "mode": "manual", "type": "image_open", "payload": {}, "client_ts": 1}])
    with SessionLocal() as db:
        path = DATA_DIR / db.get(Image, im["id"]).stored_path
    assert path.exists()
    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert client.get(f"/api/projects/{p['id']}").status_code == 404
    assert client.get(f"/api/images/{im['id']}/annotations").status_code == 404
    assert not path.exists()
    with SessionLocal() as db:
        assert db.query(Event).filter(Event.project_id == p["id"]).count() == 0
    assert client.delete(f"/api/projects/{p['id']}").status_code == 404

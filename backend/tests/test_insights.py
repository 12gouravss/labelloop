from app.services.insights import compute


def ev(t, typ, mode="assisted", image=1, session="s", **payload):
    return {"session_id": session, "image_id": image, "mode": mode, "type": typ, "payload": payload, "client_ts": t}


def test_effort_saving_learning_and_sources():
    events = [
        # manual image: 40 s, 10 vertices, 1 object
        ev(0, "image_open", "manual", 1), *[ev(4000 * (i + 1), "polygon_vertex", "manual", 1) for i in range(10)],
        ev(40000, "annotation_commit", "manual", 1, class_name="cat", source="manual"),
        # assisted image: 10 s, 1 box, 2 objects, with suggestions; a 5-minute break is capped at 30 s
        ev(100000, "image_open", "assisted", 2), ev(102000, "box_drawn", "assisted", 2),
        ev(105000, "annotation_commit", "assisted", 2, class_name="cat", suggested="dog", class_by="default"),
        ev(405000, "annotation_commit", "assisted", 2, class_name="dog", suggested="dog", class_by="ai"),
        ev(406000, "proposal_accept", "assisted", 2), ev(407000, "proposal_reject", "assisted", 2),
        ev(408000, "missed_shown", "assisted", 2, n=3), ev(409000, "missed_box_used", "assisted", 2),
    ]
    out = compute(events, [("cat", "manual"), ("cat", "sam2"), ("dog", "auto")], ["done", "todo"])
    m, a = out["effort"]["manual"], out["effort"]["assisted"]
    assert m["seconds_per_object"] == 40.0 and m["actions_per_object"] == 10.0
    assert a["objects"] == 2 and a["seconds_per_object"] == 19.5  # (2+3+30+1+1+1+1) s / 2: the break counts as 30 s
    assert out["saving"]["actions"] == 0.95
    assert out["label_suggestion"]["n"] == 2 and out["label_suggestion"]["correct"] == 0.5
    assert out["label_suggestion"]["set_by_ai"] == 1 and out["label_suggestion"]["set_by_ai_correct"] == 1
    assert out["outline_source"] == {"ai_outline": 1, "auto_annotate": 1, "drawn_by_hand": 1}
    assert out["auto_annotate"] == {"runs": 0, "accepted": 1, "rejected": 1}
    assert out["missed_check"]["flags"] == 3 and out["missed_check"]["outlined_from_flag"] == 1
    assert out["images"] == {"total": 2, "done": 1} and out["objects"]["per_label"] == {"cat": 2, "dog": 1}


def test_insights_endpoint(client, project_with_image):
    p, im = project_with_image
    client.post(f"/api/images/{im['id']}/annotations",
                json={"class_name": "cat", "bbox": [1, 1, 5, 5], "polygon": [[1, 1], [6, 1], [6, 6]], "source": "sam2"})
    client.post("/api/events", json=[
        {"session_id": "s", "project_id": p["id"], "image_id": im["id"], "mode": "assisted", "type": t,
         "payload": {"class_name": "cat", "suggested": "cat"} if t == "annotation_commit" else {}, "client_ts": ts}
        for t, ts in (("image_open", 0), ("box_drawn", 1000), ("annotation_commit", 3000))])
    r = client.get(f"/api/projects/{p['id']}/insights").json()
    assert r["objects"]["total"] == 1 and r["outline_source"]["ai_outline"] == 1
    assert r["effort"]["assisted"]["seconds_per_object"] == 3.0 and r["saving"] is None
    assert client.get("/api/projects/999/insights").status_code == 404

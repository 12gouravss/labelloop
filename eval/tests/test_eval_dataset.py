from eval.eval_dataset import box_iou, compare, match, telemetry


def coco(boxes, labels, w=100, h=100):
    names = sorted(set(labels))
    return {"images": [{"id": 1, "file_name": "a.jpg", "width": w, "height": h}],
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)],
            "annotations": [{"id": k, "image_id": 1, "bbox": b, "category_id": names.index(lab) + 1}
                            for k, (b, lab) in enumerate(zip(boxes, labels, strict=True))]}


def test_box_iou_and_one_to_one_match():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == 50 / 150
    # two predictions on one reference: only the better one is matched
    m = match([{"bbox": [10, 10, 10, 10]}, {"bbox": [12, 10, 10, 10]}], [{"bbox": [10, 10, 10, 10]}])
    assert [(i, j) for i, j, _ in m] == [(0, 0)]


def test_compare_counts_border_and_label_map():
    ref = coco([[30, 30, 10, 10], [0, 40, 10, 10], [60, 60, 10, 10]], ["close", "open", "open"])
    ann = coco([[30, 30, 10, 10], [61, 60, 10, 10]], ["closed", "closed"])
    r = compare(ann, ref, {"close": "closed"}, border_px=2)
    assert r["reference_objects"] == 3 and r["reference_found"] == 2
    assert r["reference_cut_off_at_border"] == 1 and r["fully_visible_found"] == 2
    assert r["label_agreement_on_matches"] == 0.5


def test_telemetry_effort_and_suggestions():
    ev = [{"session_id": "s", "image_id": 1, "mode": "assisted", "type": t, "client_ts": ts, "payload": p}
          for t, ts, p in [("image_open", 0, {}), ("box_drawn", 1000, {}),
                           ("suggest_shown", 1500, {"n_exemplars": 6, "own_accuracy": 0.5}),
                           ("annotation_commit", 4000, {"suggested": "a", "class_name": "a", "source": "sam2"})]]
    t = telemetry(ev)
    assert t["seconds_per_object"] == 4.0 and t["actions_per_object"] == 1.0
    assert t["suggestion_kept"]["share"] == 1.0 and t["self_check_accuracy"]["min"] == 0.5

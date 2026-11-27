import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from eval.analyze_telemetry import per_image_stats, summarize
from eval.metrics import dice, iou, next_click, noc
from eval.simulate_clicks import run
from model_service.tests.test_grabcut import synthetic_disk


def test_iou_dice_noc():
    a = np.zeros((10, 10), bool)
    a[:5] = True
    b = np.zeros((10, 10), bool)
    b[:, :5] = True
    assert iou(a, b) == pytest.approx(25 / 75) and dice(a, b) == pytest.approx(0.5)
    assert noc([0.2, 0.7, 0.9], 0.85, 10) == 3 and noc([0.2, 0.3], 0.85, 10) == 10


def test_next_click_targets_the_largest_error():
    gt = np.zeros((100, 100), bool)
    gt[10:60, 10:60] = True
    pred = gt.copy()
    pred[10:60, 40:60] = False  # missed a 50x20 strip -> positive click inside it
    x, y, lab = next_click(gt, pred)
    assert lab == 1 and 40 <= x < 60 and 10 <= y < 60
    pred2 = gt.copy()
    pred2[70:90, 70:90] = True  # spurious blob -> negative click inside it
    x, y, lab = next_click(gt, pred2)
    assert lab == 0 and 70 <= x < 90 and 70 <= y < 90


def test_simulate_clicks_end_to_end(tmp_path):
    img, gt = synthetic_disk()
    Image.fromarray(img).save(tmp_path / "disk.png")
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = [round(float(c), 1) for t in angles for c in (160 + 50 * np.cos(t), 120 + 50 * np.sin(t))]
    coco = {
        "images": [{"id": 1, "file_name": "disk.png", "width": 320, "height": 240}],
        "categories": [{"id": 1, "name": "disk"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "area": float(gt.sum()), "iscrowd": 0, "segmentation": [ring]}
        ],
    }
    (tmp_path / "coco.json").write_text(json.dumps(coco))
    args = SimpleNamespace(
        coco=str(tmp_path / "coco.json"),
        images=str(tmp_path),
        backend="grabcut",
        n=5,
        max_clicks=5,
        thresholds=[0.85, 0.9],
        min_area=100.0,
        categories=None,
        seed=0,
        out=str(tmp_path / "out"),
    )
    s = run(args)
    assert s["n_instances"] == 1 and s["NoC@85"]["mean"] <= 2
    assert (tmp_path / "out" / "per_instance.csv").exists()


def _session(mode, per_ann_seconds, n_ann=2, ai=False):
    ev, t = [], 0.0
    for _ in range(n_ann):
        for _ in range(3):
            t += per_ann_seconds / 3
            ev.append({"session_id": mode, "image_id": 1, "mode": mode, "type": "click_pos", "client_ts": t * 1000})
        ev.append({"session_id": mode, "image_id": 1, "mode": mode, "type": "annotation_commit",
                   "client_ts": t * 1000, "payload": {"source": "sam2" if ai else "manual"}})
    return ev


def test_telemetry_summary_and_idle_cap():
    events = _session("manual", 30.0) + _session("assisted", 6.0, ai=True)
    rows = per_image_stats(events)
    assert {r["mode"] for r in rows} == {"manual", "assisted"}
    s = summarize(rows)
    assert s["assisted"]["ai_accept_rate"] == 1.0 and s["manual"]["ai_accept_rate"] == 0.0
    assert s["time_saved"]["relative_reduction"] > 0.5
    # a 10-minute pause must be capped to idle_cap
    pause = [{"session_id": "x", "image_id": 2, "mode": "manual", "type": "click_pos", "client_ts": 0},
             {"session_id": "x", "image_id": 2, "mode": "manual", "type": "click_pos", "client_ts": 600_000},
             {"session_id": "x", "image_id": 2, "mode": "manual", "type": "annotation_commit", "client_ts": 600_000}]
    assert per_image_stats(pause, idle_cap_s=30)[0]["active_s"] == 30.0


def test_simulate_box_first_split_and_gallery(tmp_path):
    from eval.simulate_clicks import oracle_box, run, select_items, size_bucket

    h, w = 240, 320
    yy, xx = np.mgrid[:h, :w]
    gt = (xx - 160) ** 2 + (yy - 120) ** 2 <= 50**2
    img = np.full((h, w, 3), 30, np.uint8)
    img[gt] = (220, 200, 40)
    Image.fromarray(img).save(tmp_path / "disk.png")
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = [round(float(c), 1) for t in angles for c in (160 + 50 * np.cos(t), 120 + 50 * np.sin(t))]
    coco = {"images": [{"id": 1, "file_name": "disk.png", "width": w, "height": h}],
            "categories": [{"id": 1, "name": "disk"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "area": float(gt.sum()), "iscrowd": 0,
                             "segmentation": [ring]}]}
    (tmp_path / "coco.json").write_text(json.dumps(coco))

    import random

    assert oracle_box(gt, 0.0, random.Random(0)) == [110.0, 70.0, 211.0, 171.0]
    items = [({"id": i // 2}, "c", {"id": i}) for i in range(20)]  # 10 images, 2 instances each
    dev, test = select_items(list(items), "dev", 0.3, 0, 0), select_items(list(items), "test", 0.3, 0, 0)
    dev_imgs, test_imgs = {it[0]["id"] for it in dev}, {it[0]["id"] for it in test}
    assert len(dev_imgs) == 3 and len(test_imgs) == 7 and not dev_imgs & test_imgs and len(dev) + len(test) == 20
    assert size_bucket(500) == "small" and size_bucket(5000) == "medium" and size_bucket(10000) == "large"

    args = SimpleNamespace(coco=str(tmp_path / "coco.json"), images=str(tmp_path), backend="grabcut", n=0,
                           max_clicks=5, thresholds=[0.85, 0.9], min_area=100.0, categories=None, seed=0,
                           out=str(tmp_path / "out"), first_prompt="box", box_jitter=0.05, save_worst=1)
    s = run(args)
    assert s["first_prompt"] == "box" and s["n_instances"] == 1 and s["by_size"]["medium"]["n"] == 1
    assert len(list((tmp_path / "out" / "worst").glob("*.png"))) == 1


def test_compare_runs_paired_ci(tmp_path):
    import csv as _csv

    from eval.compare_runs import compare, load, paired_ci

    def write(d, rows):
        d.mkdir()
        with open(d / "per_instance.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=["ann_id", "size", "noc@85", "iou@1"])
            w.writeheader()
            w.writerows(rows)

    a = [{"ann_id": str(i), "size": "small" if i < 10 else "large", "noc@85": 5, "iou@1": 0.6} for i in range(40)]
    b = [{**r, "noc@85": 3, "iou@1": 0.6} for r in a]  # B always needs 2 fewer clicks, same first IoU
    write(tmp_path / "a", a)
    write(tmp_path / "b", b)
    res = compare(load(str(tmp_path / "a")), load(str(tmp_path / "b")), ["noc@85", "iou@1"], "size")
    assert res["all"]["noc@85"]["diff"] == -2 and res["all"]["noc@85"]["significant"]
    assert res["all"]["noc@85"]["better"] == 40 and not res["all"]["iou@1"]["significant"]
    assert res["small"]["n"] == 10 and res["large"]["n"] == 30
    lo, hi = paired_ci(np.array([1.0, -1.0] * 50))
    assert lo < 0 < hi

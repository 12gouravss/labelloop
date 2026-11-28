import json
import random

import numpy as np
from PIL import Image

from eval import eval_assist as ea


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_match_dets_separates_finding_from_naming():
    gts = [{"label": "cat", "box": [0, 0, 10, 10], "eval": True},
           {"label": "dog", "box": [20, 0, 30, 10], "eval": True},
           {"label": "dog", "box": [50, 50, 52, 52], "eval": False}]  # tiny, not scored
    dets = [{"label": "cat", "score": 0.9, "box": [0, 0, 10, 10]},    # right
            {"label": "cat", "score": 0.8, "box": [20, 0, 30, 10]},   # found the dog, wrong label
            {"label": "cat", "score": 0.7, "box": [80, 80, 90, 90]},  # nothing there
            {"label": "dog", "score": 0.6, "box": [50, 50, 52, 52]}]  # tiny object: ignored
    m = ea.match_dets(dets, gts)
    assert m == {"tp": 1, "fp": 2, "located": 2, "n_gt": 2}


def test_missed_eval_uses_the_app_filter():
    gts = [{"label": "a", "box": [0, 0, 10, 10], "eval": True}, {"label": "b", "box": [50, 50, 60, 60], "eval": True}]
    objects = [{"score": 0.9, "box": [0, 0, 10, 10]}, {"score": 0.9, "box": [50, 50, 60, 60]},
               {"score": 0.5, "box": [80, 0, 95, 15]}]
    m = ea.missed_eval(objects, gts, 0.5, random.Random(0), 100, 100)
    assert m["hidden"] == 1 and m["found"] == 1 and m["flags"] == 2 and m["false_flags"] == 1


def test_suggestion_and_confidence_and_open_set():
    labels = ["a", "b"]
    text = np.stack([unit([1, 0.2]), unit([0.2, 1])])
    emb = np.stack([unit([1, 0.1]), unit([0.9, 0.3]), unit([0.1, 1]), unit([0.3, 0.9])])
    y, groups = ["a", "a", "b", "b"], [1, 2, 3, 4]
    summ, raw = ea.suggestion_eval(emb, y, groups, text, labels, 30.0, [0, 1], 0)
    assert summ["shots_0"]["top1"] == 1.0 and summ["shots_1"]["top1"] == 1.0
    table = ea.confidence_table(raw[0], p_levels=(0.5, 1.01), margins=(0.0,))
    assert table[0]["coverage"] == 1.0 and table[0]["precision"] == 1.0
    assert table[1]["coverage"] == 0 and table[1]["precision"] is None  # nobody reaches p >= 1.01
    os_ = ea.open_set_eval(emb, y, text, labels, 30.0, -20.0)
    assert os_["label_name"]["auroc"] == 1.0  # the true label always fits better than the best remaining one
    assert ea.open_set_eval(emb, y, text, labels, 30.0, None)["note"]
    assert ea.auroc([3, 4], [1, 2]) == 1.0 and ea.auroc([1], [1]) == 0.5


def test_run_end_to_end_with_stand_in_models(tmp_path, monkeypatch):
    from model_service.app.assist import models

    img = np.full((60, 100, 3), 255, np.uint8)
    img[5:25, 5:35] = (220, 30, 30)
    img[30:55, 60:95] = (30, 30, 220)
    (tmp_path / "im").mkdir()
    Image.fromarray(img).save(tmp_path / "im" / "a.png")
    Image.fromarray(img[:, ::-1].copy()).save(tmp_path / "im" / "b.png")
    coco = {"images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 60},
                       {"id": 2, "file_name": "b.png", "width": 100, "height": 60}],
            "categories": [{"id": 1, "name": "red"}, {"id": 2, "name": "blue"}],
            "annotations": [
                {"id": i, "image_id": im, "category_id": c, "bbox": b, "area": b[2] * b[3], "segmentation": [[0]]}
                for i, im, c, b in [(1, 1, 1, [5, 5, 30, 20]), (2, 1, 2, [60, 30, 35, 25]),
                                    (3, 2, 1, [65, 5, 30, 20]), (4, 2, 2, [5, 30, 35, 25])]]}
    (tmp_path / "ann.json").write_text(json.dumps(coco))

    class Emb:
        model_id, device, scale, bias = "fake", "cpu", 30.0, -20.0

        def __init__(self, *a):
            pass

        def image(self, image, boxes):
            out = []
            for x1, y1, x2, y2 in boxes:
                c = image[int(y1):int(y2), int(x1):int(x2)].reshape(-1, 3).mean(0)[[0, 2]] + 1
                out.append(c / np.linalg.norm(c))
            return np.array(out)

        def text(self, labels):
            return np.array([unit([1, 0.05]) if lab == "red" else unit([0.05, 1]) for lab in labels])

    class Det:
        model_id = "fake-det"

        def __init__(self, *a):
            pass

        def run(self, key, image, labels):
            boxes = np.array([[5, 5, 35, 25], [60, 30, 95, 55], [65, 5, 95, 25], [5, 30, 40, 55]], float)
            red = image[15, 20, 2] < 100  # image a has red (low blue channel) at the top left; b is white there
            s = np.array([[0.9, 0.0], [0.0, 0.9], [0.0, 0.0], [0.0, 0.0]] if red else
                         [[0.0, 0.0], [0.0, 0.0], [0.9, 0.0], [0.0, 0.9]])
            col = {"red": 0, "blue": 1}  # s is written as [red, blue]; return it in the order of `labels`
            return {"boxes": boxes, "scores": s[:, [col[lab] for lab in labels]],
                    "objectness": np.full(4, 0.5)}

        detections = staticmethod(models.Detector.detections)
        objects = staticmethod(models.Detector.objects)

    monkeypatch.setattr(models, "Embedder", Emb)
    monkeypatch.setattr(models, "Detector", Det)
    args = ea.argparse.Namespace(
        coco=str(tmp_path / "ann.json"), images=str(tmp_path / "im"), split="all", dev_frac=0.3, seed=0, n_images=0,
        min_area=100.0, shots=[0, 1], det_thresholds=[0.2], obj_thresholds=[0.15], missed_label_thresholds=[0.2],
        hide_frac=0.5, embedder=None, app_min_match=0.0008, app_min_exemplar_sim=0.78,
        detector=None, out=str(tmp_path / "out"))
    s = ea.run(args)
    assert s["suggestion"]["shots_0"]["top1"] == 1.0
    assert s["auto_annotate"]["0.2"]["precision"] == 1.0 and s["auto_annotate"]["0.2"]["recall"] == 1.0
    assert s["open_set"]["label_name"]["auroc"] == 1.0, s["open_set"]
    assert s["missed_check_objectness"]["0.15"]["recall"] == 1.0
    lab = s["missed_check_labels"]["0.2"]
    assert lab["recall"] == 1.0 and lab["false_flags"] == 0  # only things that look like the labels are flagged
    assert (tmp_path / "out" / "summary.json").exists()

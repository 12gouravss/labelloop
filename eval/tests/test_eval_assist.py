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
    assert "shots_1" in s["suggestion_calibrated"] and "shots_0" not in s["suggestion_calibrated"]
    assert s["auto_annotate"]["0.2"]["precision"] == 1.0 and s["auto_annotate"]["0.2"]["recall"] == 1.0
    assert s["open_set"]["label_name"]["auroc"] == 1.0, s["open_set"]
    assert s["missed_check_objectness"]["0.15"]["recall"] == 1.0
    lab = s["missed_check_labels"]["0.2"]
    assert lab["recall"] == 1.0 and lab["false_flags"] == 0  # only things that look like the labels are flagged
    assert (tmp_path / "out" / "summary.json").exists()


def test_calibrated_eval_learns_meaningless_names():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 16))
    emb, y, groups = [], [], []
    for img in range(12):
        for lab in range(3):
            emb.append(centres[lab] + 0.05 * rng.normal(size=16) * np.linalg.norm(centres[lab]))
            y.append(f"label{lab}")
            groups.append(img)
    emb = np.array(emb)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    text = rng.normal(size=(3, 16))  # names carry no information
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    out = ea.calibrated_eval(emb, y, groups, text, ["label0", "label1", "label2"], 50.0, [1, 10], 0)
    assert out["shots_1"]["auto_used"] == 0  # 3 examples: still learning, never sets labels by itself
    s10 = out["shots_10"]  # enough evidence on the user's labels: sets labels by itself, correctly
    assert s10["top1"] == 1.0 and s10["auto_used"] > 0.5 and s10["auto_right"] == 1.0
    assert s10["methods"].get("examples", 0) + s10["methods"].get("blend", 0) == 1.0


def test_visual_examples_find_objects_whose_names_mean_nothing(tmp_path):
    """Labels 'label0'/'label1' mean nothing to a text query; one example per label from another image is enough.
    The background margin rejects regions that look like the user's unlabelled background."""
    import argparse

    from model_service.app.assist import models

    regions = np.array([[5, 5, 35, 25], [60, 30, 95, 55], [65, 5, 95, 25], [5, 30, 40, 55]], float)

    class Det:
        def visual_pass(self, image):
            emb = []
            for x1, y1, x2, y2 in regions.astype(int):
                c = image[y1:y2, x1:x2].reshape(-1, 3).mean(0) + 1
                emb.append(c / np.linalg.norm(c))
            return {"boxes": regions, "class_embeds": np.array(emb), "objectness": np.ones(4)}

        example_embedding = staticmethod(models.Detector.example_embedding)
        background_embeddings = staticmethod(models.Detector.background_embeddings)
        visual_scores = staticmethod(models.Detector.visual_scores)

    img_a = np.full((60, 100, 3), 255, np.uint8)
    img_a[5:25, 5:35] = (220, 30, 30)
    img_a[30:55, 60:95] = (30, 30, 220)
    img_b = img_a[:, ::-1].copy()
    (tmp_path / "im").mkdir()
    Image.fromarray(img_a).save(tmp_path / "im" / "a.png")
    Image.fromarray(img_b).save(tmp_path / "im" / "b.png")
    imgs = {1: {"file_name": "a.png"}, 2: {"file_name": "b.png"}}
    per_image = {1: [{"label": "label0", "box": [5, 5, 35, 25], "eval": True},
                     {"label": "label1", "box": [60, 30, 95, 55], "eval": True}],
                 2: [{"label": "label0", "box": [65, 5, 95, 25], "eval": True},
                     {"label": "label1", "box": [5, 30, 40, 55], "eval": True}]}
    det = Det()
    owl, bg = [], {}
    for iid in (1, 2):
        vp = det.visual_pass(np.asarray(Image.open(tmp_path / "im" / imgs[iid]["file_name"]).convert("RGB")))
        owl += [(iid, g["label"], models.Detector.example_embedding(vp, g["box"])) for g in per_image[iid]]
        bg[iid] = models.Detector.background_embeddings(vp, [g["box"] for g in per_image[iid]])
    args = argparse.Namespace(images=str(tmp_path / "im"), seed=0, hide_frac=0.5, visual_cos_thresholds=[0.99],
                              visual_margin_thresholds=[0.05])
    out = ea.visual_eval(args, [1, 2], imgs, per_image, ["label0", "label1"], det, owl, bg, {1: 0.1, 2: 0.2}, [1])
    for mode, t in (("cos", "0.99"), ("margin", "0.05")):
        v = out[f"auto_annotate_visual_{mode}_1shot"][t]
        assert v["precision"] == 1.0 and v["recall"] == 1.0, (mode, v)
        assert out[f"missed_check_visual_{mode}_1shot"][t]["recall"] == 1.0


def test_background_margin_rejects_background_lookalikes():
    from model_service.app.assist.models import Detector

    e = np.eye(3, dtype=np.float32)
    vp = {"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], float),
          "class_embeds": np.stack([e[0], 0.8 * e[0] + 0.6 * e[1], e[1]]), "objectness": np.ones(3)}
    plain = Detector.visual_scores(vp, e[[0]], ["a"], ["a", "b"])
    assert plain[1, 0] == np.float32(0.8) and (plain[:, 1] == -1).all()  # no examples for "b"
    margin = Detector.visual_scores(vp, e[[0]], ["a"], ["a", "b"], background=e[[1]])
    assert margin[0, 0] > 0.9 and margin[1, 0] < 0.25 and margin[2, 0] < 0  # region 3 is background
    bg = Detector.background_embeddings(vp, [[0, 0, 10, 10]], n=4)
    assert len(bg) == 2  # the annotated region is never background

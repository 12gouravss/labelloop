import csv
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from eval.study import analyze, match_image, prepare


def square(x, y, s):
    return [[x, y, x + s, y, x + s, y + s, x, y + s]]


def make_coco(tmp_path, n_images=80):
    imgs, anns, aid = [], [], 1
    (tmp_path / "imgs").mkdir()
    for i in range(1, n_images + 1):
        name = f"{i:012d}.jpg"
        Image.fromarray(np.zeros((100, 120, 3), np.uint8)).save(tmp_path / "imgs" / name)
        imgs.append({"id": i, "file_name": name, "width": 120, "height": 100, "license": 4})
        for k in range(1 + i % 3):  # 1-3 objects per image
            anns.append({"id": aid, "image_id": i, "category_id": 1 + (i + k) % 2, "iscrowd": 0, "area": 400.0,
                         "bbox": [10 + 30 * k, 10, 20, 20], "segmentation": square(10 + 30 * k, 10, 20)})
            aid += 1
    coco = {"images": imgs, "annotations": anns, "licenses": [{"id": 4, "name": "Attribution License"}],
            "categories": [{"id": 1, "name": "dog"}, {"id": 2, "name": "car"}]}
    (tmp_path / "coco.json").write_text(json.dumps(coco))
    return coco


def test_prepare_design(tmp_path):
    make_coco(tmp_path)
    prepare(SimpleNamespace(coco=str(tmp_path / "coco.json"), images=str(tmp_path / "imgs"), out=str(tmp_path / "s"),
                            n=20, warmup=3, max_objects=4, min_area=100.0, dev_frac=0.3, seed=0))
    rows = list(csv.DictReader(open(tmp_path / "s" / "manifest.csv")))
    by_block = {b: [r for r in rows if r["block"] == b] for b in ("B0", "B1", "B2", "B3", "B4")}
    assert [len(by_block[b]) for b in by_block] == [3, 5, 5, 5, 5]
    assert {r["planned_mode"] for r in by_block["B1"] + by_block["B4"]} == {"manual"}
    assert {r["planned_mode"] for r in by_block["B2"] + by_block["B3"]} == {"assisted"}
    assert len({r["coco_file"] for r in rows}) == len(rows)  # no image twice
    files = sorted(p.name for p in (tmp_path / "s" / "upload").iterdir())
    assert files == sorted(r["file"] for r in rows) and files[0].startswith("B0-WARMUP_01_")
    man = sum(int(r["objects"]) for r in by_block["B1"] + by_block["B4"])
    ass = sum(int(r["objects"]) for r in by_block["B2"] + by_block["B3"])
    assert abs(man - ass) <= 4  # balanced workload
    gold = json.loads((tmp_path / "s" / "gold.json").read_text())
    assert {im["file_name"] for im in gold["images"]} == set(files)


def test_match_image_counts():
    g = [{"segmentation": square(10, 10, 20), "category_name": "dog"},
         {"segmentation": square(60, 10, 20), "category_name": "car"}]
    p = [{"segmentation": square(10, 10, 20), "category_name": "dog"},     # perfect
         {"segmentation": square(60, 10, 20), "category_name": "dog"},     # right place, wrong class
         {"segmentation": square(10, 60, 10), "category_name": "car"}]     # nothing there
    q = match_image(p, g, 100, 120)
    assert q["iou_per_gold"][0] > 0.99 and q["missed"] == 1 and q["wrong_class"] == 1 and q["extra"] == 1


def test_analyze_end_to_end(tmp_path):
    make_coco(tmp_path)
    prepare(SimpleNamespace(coco=str(tmp_path / "coco.json"), images=str(tmp_path / "imgs"), out=str(tmp_path / "s"),
                            n=8, warmup=1, max_objects=4, min_area=100.0, dev_frac=0.3, seed=0))
    rows = list(csv.DictReader(open(tmp_path / "s" / "manifest.csv")))
    gold = json.loads((tmp_path / "s" / "gold.json").read_text())
    app_images, events, exp_imgs, exp_anns, t = [], [], [], [], 0
    for i, r in enumerate(rows, 1):
        app_images.append({"id": i, "filename": r["file"]})
        mode = "assisted" if r["planned_mode"] == "warmup" else r["planned_mode"]
        per = 2000 if mode == "assisted" else 6000  # ms per action
        im = next(x for x in gold["images"] if x["file_name"] == r["file"])
        exp_imgs.append({"id": i, "file_name": r["file"], "width": 120, "height": 100})
        for a in (x for x in gold["annotations"] if x["image_id"] == im["id"]):
            for typ in ("box_drawn", "annotation_commit"):
                t += per
                events.append({"session_id": "s", "image_id": i, "mode": mode, "client_ts": t, "type": typ,
                               "payload": {"source": "sam2" if mode == "assisted" else "manual"}})
            exp_anns.append({"id": len(exp_anns) + 1, "image_id": i, "category_id": a["category_id"],
                             "segmentation": a["segmentation"]})
    for name, obj in (("events", events), ("images", app_images),
                      ("export", {"images": exp_imgs, "annotations": exp_anns, "categories": gold["categories"]})):
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    res = analyze(SimpleNamespace(study=str(tmp_path / "s"), events=str(tmp_path / "events.json"),
                                  images_json=str(tmp_path / "images.json"), export=str(tmp_path / "export.json"),
                                  idle_cap=30.0, out=None))
    assert res["by_mode"]["manual"]["sec_per_object"] > res["by_mode"]["assisted"]["sec_per_object"]
    assert res["by_mode"]["assisted"]["mean_iou_vs_gold"] > 0.99 and not res["warnings"]
    assert res["manual_minus_assisted"]["sec_per_object"]["diff"] > 0
    assert (tmp_path / "s" / "results" / "study_summary.json").exists()
    first_assisted = next(r["file"] for r in rows if r["planned_mode"] == "assisted")
    res2 = analyze(SimpleNamespace(study=str(tmp_path / "s"), events=str(tmp_path / "events.json"),
                                   images_json=str(tmp_path / "images.json"), export=str(tmp_path / "export.json"),
                                   idle_cap=30.0, out=str(tmp_path / "r2"), exclude=[first_assisted[:14]]))
    assert res2["excluded"] == [first_assisted]
    assert res2["by_mode"]["assisted"]["images"] == res["by_mode"]["assisted"]["images"] - 1

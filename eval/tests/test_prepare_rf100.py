import json

from PIL import Image

from eval import eval_domains
from eval.prepare_rf100 import convert, yolo_to_coco_anns


def test_yolo_boxes_and_polygons_to_coco(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.3 0.1 0.3 0.3\n2 0.5 0.5 0.0001 0.0001\n")
    a = yolo_to_coco_anns(f, 200, 100)
    assert a[0]["category_id"] == 1 and a[0]["bbox"] == [80.0, 30.0, 40.0, 40.0] and a[0]["segmentation"] == []
    assert a[1]["category_id"] == 2 and a[1]["bbox"] == [20.0, 10.0, 40.0, 20.0] and len(a[1]["segmentation"][0]) == 6
    assert len(a) == 2  # degenerate box dropped


def test_convert_samples_only_images_with_objects(tmp_path):
    src = tmp_path / "src"
    for d in ("test/images", "test/labels"):
        (src / d).mkdir(parents=True)
    (src / "data.yaml").write_text("names:\n  0: label0\n  1: label1\n  2: unused\n")
    for i in range(5):
        Image.new("RGB", (64, 32)).save(src / "test/images" / f"im{i}.jpg")
        if i < 4:
            (src / "test/labels" / f"im{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.5 0.5\n")
    info = convert(src, "demo", "test", 3, 0, tmp_path / "out")
    coco = json.loads((tmp_path / "out/demo/instances.json").read_text())
    assert info["images"] == 3 and len(coco["images"]) == 3 and len(list((tmp_path / "out/demo/images").iterdir())) == 3
    assert {c["name"] for c in coco["categories"]} <= {"label0", "label1"}  # unused label dropped
    assert all(im["file_name"] != "im4.jpg" for im in coco["images"])  # image without objects never sampled


def test_domain_table_reads_app_settings():
    s = {"dataset": {"images": 2, "objects": 5, "labels": 2},
         "suggestion": {"shots_0": {"top1": 0.5}, "shots_10": {"top1": 0.9}},
         "confidence_rule_zero_shot": [{"min_p": 0.7, "min_margin": 0.25, "coverage": 0.4, "precision": 0.8}],
         "confidence_rule_1_shot": [{"min_p": 0.7, "min_margin": 0.25, "coverage": 0.6, "precision": 0.95}],
         "open_set": {"label_name": {"auroc": 0.7},
                      "app_rule": {"out_of_set_caught": 0.3, "in_set_wrongly_flagged": 0.1}},
         "auto_annotate": {"0.2": {"precision": 0.5, "recall": 0.6, "located_recall": 0.8}},
         "missed_check_labels": {"0.15": {"recall": 0.7, "false_flags_per_image": 1.2}}}
    r = eval_domains.row("x", s)
    assert r["suggest_top1_10shot"] == 0.9 and r["auto_label_right_examples"] == 0.95 and r["missed_found"] == 0.7
    md = eval_domains.to_markdown([r])
    assert md.startswith("| domain |") and "0.95" in md


def test_visual_threshold_is_chosen_on_the_reference():
    ref = {"auto_annotate_visual_margin_10shot": {"0.0": {"precision": 0.1, "recall": 0.9},
                                                  "0.05": {"precision": 0.6, "recall": 0.7},
                                                  "0.1": {"precision": 0.9, "recall": 0.1}}}
    assert eval_domains.pick_visual_threshold(ref, "margin") == "0.05"

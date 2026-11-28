"""Run eval/eval_assist.py on several COCO-format datasets (e.g. the Roboflow 100 domains from
eval/prepare_rf100.py) with the models loaded once, and write one comparison table across domains.

The app's thresholds were set on COCO dev and are evaluated here unchanged (out-of-sample).

  python -m eval.eval_domains --root data_eval/rf100 --out results/assist_domains --reference results/assist_coco_dev
"""
import argparse
import csv
import json
from pathlib import Path

from eval import eval_assist

APP_P, APP_MARGIN, APP_DET, APP_MISSED = 0.7, 0.25, "0.2", "0.15"  # backend/app/config.py and the app's "normal"


def _conf(rows: list[dict] | None, p: float = APP_P, m: float = APP_MARGIN) -> dict:
    for r in rows or []:
        if abs(r["min_p"] - p) < 1e-9 and abs(r["min_margin"] - m) < 1e-9:
            return r
    return {}


def row(name: str, s: dict) -> dict:
    sug = s["suggestion"]
    many = max((k for k in sug if k != "shots_0"), key=lambda k: int(k.split("_")[1]), default="shots_0")
    zs_conf = _conf(s.get("confidence_rule_zero_shot"))
    fs_key = next((k for k in s if k.startswith("confidence_rule_") and k != "confidence_rule_zero_shot"), None)
    fs_conf = _conf(s.get(fs_key)) if fs_key else {}
    os_ = s.get("open_set", {})
    det = s.get("auto_annotate", {}).get(APP_DET, {})
    mis = s.get("missed_check_labels", {}).get(APP_MISSED, {})
    return {
        "domain": name, "images": s["dataset"]["images"], "objects": s["dataset"]["objects"],
        "labels": s["dataset"]["labels"],
        "suggest_top1_names": sug["shots_0"]["top1"], f"suggest_top1_{many.split('_')[1]}shot": sug[many]["top1"],
        "auto_label_used_names": zs_conf.get("coverage"), "auto_label_right_names": zs_conf.get("precision"),
        "auto_label_used_examples": fs_conf.get("coverage"), "auto_label_right_examples": fs_conf.get("precision"),
        "new_label_auroc": os_.get("label_name", {}).get("auroc"),
        "new_label_caught_app": os_.get("app_rule", {}).get("out_of_set_caught"),
        "new_label_false_app": os_.get("app_rule", {}).get("in_set_wrongly_flagged"),
        "auto_annotate_precision": det.get("precision"), "auto_annotate_recall": det.get("recall"),
        "auto_annotate_found_any_label": det.get("located_recall"),
        "missed_found": mis.get("recall"), "missed_false_per_image": mis.get("false_flags_per_image"),
    }


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    fmt = lambda v: "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data_eval/rf100", help="folder with <dataset>/instances.json + images/")
    ap.add_argument("--datasets", nargs="*", help="subset of the folders under --root (default: all)")
    ap.add_argument("--out", default="results/assist_domains")
    ap.add_argument("--reference", help="a summary folder to include as reference row (e.g. results/assist_coco_dev)")
    ap.add_argument("--n-images", type=int, default=0)
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 5, 10])
    eval_assist.add_app_args(ap)
    args = ap.parse_args()

    from model_service.app.assist.models import Detector, Embedder

    root = Path(args.root)
    names = args.datasets or sorted(p.name for p in root.iterdir() if (p / "instances.json").exists())
    models = (Embedder(), Detector())
    rows = []
    if args.reference and (Path(args.reference) / "summary.json").exists():
        ref = json.loads((Path(args.reference) / "summary.json").read_text())
        rows.append(row("COCO dev (thresholds set here)", ref))
    for name in names:
        print(f"== {name}")
        ns = argparse.Namespace(
            coco=str(root / name / "instances.json"), images=str(root / name / "images"), split="all", dev_frac=0.3,
            seed=0, n_images=args.n_images, min_area=100.0, shots=args.shots, det_thresholds=[0.1, 0.2, 0.35],
            obj_thresholds=[0.25], missed_label_thresholds=[0.1, 0.15, 0.2], hide_frac=0.3, embedder=None,
            detector=None, out=str(Path(args.out) / name), app_min_match=args.app_min_match,
            app_min_exemplar_sim=args.app_min_exemplar_sim)
        rows.append(row(name, eval_assist.run(ns, models)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "domains.md").write_text(to_markdown(rows))
    with open(out / "domains.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)
    print(to_markdown(rows))


if __name__ == "__main__":
    main()

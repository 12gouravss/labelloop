"""Check a dataset annotated with LabelLoop against reference boxes, and summarise how it was made.

    python -m eval.eval_dataset \
        --annotations dataset_stomata/STOMATA-coco/annotations.json \
        --reference data_eval/rf100/stomata-cells/instances.json \
        --events dataset_stomata/telemetry_events.json \
        --label-map close=closed \
        --out results/dataset_stomata.json

Images are matched by file name. Objects are matched one-to-one by box IoU (greedy, highest IoU first, IoU >= 0.5),
regardless of label; label agreement is then measured on the matched pairs. A reference object is "cut off" when its
box touches the image border (within --border-px pixels).

--events is the project's telemetry (GET /api/projects/{id}/events). Effort uses the same rule as the user study
(eval/analyze_telemetry.py: active time per image, gaps capped at 30 s).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.analyze_telemetry import per_image_stats


def box_iou(a: list[float], b: list[float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(preds: list[dict], refs: list[dict], thr: float = 0.5) -> list[tuple[int, int, float]]:
    pairs = sorted(((box_iou(p["bbox"], r["bbox"]), i, j) for i, p in enumerate(preds) for j, r in enumerate(refs)),
                   reverse=True)
    used_p, used_r, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j, v))
    return out


def by_file(coco: dict) -> dict[str, tuple[dict, list[dict]]]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append({**a, "label": cats[a["category_id"]]})
    return {im["file_name"]: (im, anns[im["id"]]) for im in coco["images"]}


def compare(annotated: dict, reference: dict, label_map: dict[str, str], border_px: float = 1.0) -> dict:
    ann, ref = by_file(annotated), by_file(reference)
    missing = [f for f in ann if f not in ref]
    if missing:
        raise SystemExit(f"{len(missing)} annotated images not in the reference, e.g. {missing[0]}")
    n_pred = n_ref = n_matched = n_cut = n_cut_found = 0
    agree = 0
    confusion: Counter = Counter()
    ious = []
    for f, (im, preds) in ann.items():
        _, refs = ref[f]
        w, h = im["width"], im["height"]
        m = match(preds, refs)
        found = {j for _, j, _ in m}
        for j, r in enumerate(refs):
            x, y, bw, bh = r["bbox"]
            if x <= border_px or y <= border_px or x + bw >= w - border_px or y + bh >= h - border_px:
                n_cut += 1
                n_cut_found += j in found
        for i, j, v in m:
            ref_label = label_map.get(refs[j]["label"], refs[j]["label"])
            agree += preds[i]["label"] == ref_label
            confusion[f"reference {ref_label} -> annotated {preds[i]['label']}"] += 1
            ious.append(v)
        n_pred += len(preds)
        n_ref += len(refs)
        n_matched += len(m)
    visible = n_ref - n_cut
    visible_found = n_matched - n_cut_found
    return {
        "images": len(ann), "annotated_objects": n_pred, "reference_objects": n_ref,
        "reference_found": n_matched, "reference_found_share": round(n_matched / n_ref, 3),
        "reference_fully_visible": visible, "fully_visible_found": visible_found,
        "fully_visible_found_share": round(visible_found / visible, 3) if visible else None,
        "reference_cut_off_at_border": n_cut, "cut_off_found": n_cut_found,
        "annotations_matching_a_reference": n_matched,
        "annotations_matching_share": round(n_matched / n_pred, 3),
        "mean_box_iou_of_matches": round(sum(ious) / len(ious), 3) if ious else None,
        "label_agreement_on_matches": round(agree / n_matched, 3) if n_matched else None,
        "label_pairs": dict(sorted(confusion.items())),
    }


def telemetry(events: list[dict]) -> dict:
    rows = per_image_stats(events)
    secs = sum(r["active_s"] for r in rows)
    commits = sorted((e for e in events if e["type"] == "annotation_commit"), key=lambda e: e["client_ts"])
    sugg = [e["payload"] for e in commits if (e.get("payload") or {}).get("suggested")]
    kept = [p["suggested"] == p.get("class_name") for p in sugg]
    blocks = [round(sum(kept[i:i + 10]) / len(kept[i:i + 10]), 2) for i in range(0, len(kept), 10)]
    shown = sorted((e for e in events if e["type"] == "suggest_shown"), key=lambda e: e["client_ts"])
    own = [(e["payload"].get("n_exemplars"), e["payload"]["own_accuracy"]) for e in shown
           if e["payload"].get("own_accuracy") is not None]
    later = [a for n, a in own if n is not None and n >= 30]
    n_obj = sum(r["annotations"] for r in rows)
    return {
        "saved_outlines": len(commits), "images": len(rows),
        "active_minutes": round(secs / 60, 1),
        "seconds_per_object": round(secs / n_obj, 1) if n_obj else None,
        "actions_per_object": round(sum(r["interactions"] for r in rows) / n_obj, 2) if n_obj else None,
        "outline_sources": dict(Counter((e.get("payload") or {}).get("source") for e in commits)),
        "suggestion_kept": {"n": len(kept), "share": round(sum(kept) / len(kept), 3) if kept else None,
                            "per_block_of_10": blocks},
        "labels_set_by_ai": sum((e.get("payload") or {}).get("class_by") == "ai" for e in commits),
        "self_check_accuracy": {"min": min(a for _, a in own), "max": max(a for _, a in own),
                                "from_30_labelled_objects": [min(later), max(later)] if later else None}
        if own else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--events", type=Path)
    ap.add_argument("--label-map", nargs="*", default=[], help="reference=annotated label names, e.g. close=closed")
    ap.add_argument("--border-px", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    label_map = dict(x.split("=", 1) for x in args.label_map)
    out = {"against_reference": compare(json.loads(args.annotations.read_text()),
                                        json.loads(args.reference.read_text()), label_map, args.border_px)}
    if args.events:
        out["effort_and_ai"] = telemetry(json.loads(args.events.read_text()))
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

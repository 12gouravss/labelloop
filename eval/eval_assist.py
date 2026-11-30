"""Evaluate the three label-assist features with the real pretrained models, on any COCO-format dataset.

  1. Class suggestion (SigLIP): top-1 / top-3 accuracy from the label names alone (zero-shot) and with K of the
     user's own examples per label (few-shot, examples always from *other* images). Also calibrates the
     "confident" rule: how often a suggestion is used automatically, and how often it is then right.
  2. Open-set guard: leave-one-label-out. Objects whose label is missing from the project should look "unmatched".
     Reports AUROC and the threshold that keeps 95% of in-set objects (-> SUGGEST_MIN_MATCH).
  3. Auto-annotate (OWLv2, prompted with the label names): precision / recall at the app's sensitivity levels,
     and class-agnostic recall (found the object but named it wrongly vs. not found at all).
  4. Missed-object check (OWLv2 objectness + the app's own filter in backend/app/services/geometry.py): hide a
     share of each image's objects as "forgotten" and measure how many get flagged, and how many false flags.

Example (Mac, conda env labelloop-model, from the repo root):
  python -m eval.eval_assist --coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images \\
      --split dev --out results/assist_coco_dev
"""
import argparse
import csv
import importlib.util
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from model_service.app.assist.scoring import blend, few_shot_probs, zero_shot_probs

ROOT = Path(__file__).resolve().parents[1]


def _geometry():
    """The app's own box rules (single source of truth), loaded without importing the backend app."""
    spec = importlib.util.spec_from_file_location("geometry", ROOT / "backend/app/services/geometry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


geometry = _geometry()


# ------------------------------------------------------------------------------------------- data
def load(coco_path: Path, min_area: float):
    coco = json.loads(coco_path.read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    per_image: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd"):
            continue
        x, y, w, h = a["bbox"]
        per_image[a["image_id"]].append({"label": cats[a["category_id"]], "box": [x, y, x + w, y + h],
                                         "area": a["area"], "eval": a["area"] >= min_area})
    labels = sorted({o["label"] for objs in per_image.values() for o in objs if o["eval"]})
    return imgs, per_image, labels


def split_images(image_ids, split: str, dev_frac: float, seed: int) -> list[int]:
    """Same image-level split as simulate_clicks.py (same seed -> same dev images)."""
    ids = sorted(set(image_ids))
    random.Random(seed).shuffle(ids)
    dev = set(ids[: round(len(ids) * dev_frac)])
    if split == "dev":
        return [i for i in sorted(set(image_ids)) if i in dev]
    if split == "test":
        return [i for i in sorted(set(image_ids)) if i not in dev]
    return sorted(set(image_ids))


# ------------------------------------------------------------------------------------------- metrics (model-free)
def suggestion_eval(emb: np.ndarray, y: list[str], groups: list[int], text: np.ndarray, labels: list[str],
                    scale: float, shots: list[int], seed: int) -> tuple[dict, dict]:
    """Top-1/top-3 per number of examples per label. Returns (summary, per-shot list of (probs, correct-index))."""
    rng = random.Random(seed)
    yi = np.array([labels.index(v) for v in y])
    g = np.array(groups)
    by_label = defaultdict(list)
    for i, v in enumerate(y):
        by_label[v].append(i)
    out, raw = {}, {}
    for k in shots:
        top1 = top3 = 0
        rows = []
        for i in range(len(y)):
            zs = zero_shot_probs(emb[i], text, scale)
            if k:
                ex_idx = []
                for lab in labels:
                    pool = [j for j in by_label[lab] if g[j] != g[i]]
                    ex_idx += rng.sample(pool, min(k, len(pool)))
                fs, have = few_shot_probs(emb[i], emb[ex_idx].reshape(len(ex_idx), -1), [y[j] for j in ex_idx], labels)
                p, _ = blend(zs, fs, have, len(ex_idx))
            else:
                p = zs
            order = np.argsort(-p)
            top1 += order[0] == yi[i]
            top3 += yi[i] in order[:3]
            rows.append((p, yi[i]))
        n = max(len(y), 1)
        out[f"shots_{k}"] = {"top1": round(float(top1) / n, 4), "top3": round(float(top3) / n, 4), "n": len(y)}
        raw[k] = rows
    return out, raw


def calibrated_eval(emb: np.ndarray, y: list[str], groups: list[int], text: np.ndarray, labels: list[str],
                    scale: float, shots: list[int], seed: int, target_precision: float = 0.9,
                    min_examples: int = 6, emb_examples: np.ndarray | None = None) -> dict:
    """The app's label suggestion as it works now: per project, the AI checks itself on the user's labelled objects
    (grouped cross-validation) and picks names / examples / both. Here, for every image, the 'project' holds K
    labelled objects per label from *other* images; the image's objects are then named. Also reports how often a
    label would be set automatically and how often that automatic label is right.
    emb: SigLIP features (label names); emb_examples: features for learning from examples (default: emb)."""
    from model_service.app.assist.calibration import calibrate, predict

    ex_feat = emb if emb_examples is None else emb_examples
    rng = random.Random(seed)
    yi = np.array([labels.index(v) for v in y])
    g = np.array(groups)
    by_label = defaultdict(list)
    for i, v in enumerate(y):
        by_label[v].append(i)
    out = {}
    for k in shots:
        if k == 0:
            continue
        right = auto = auto_right = 0
        methods: dict[str, int] = defaultdict(int)
        est, real = [], []
        for img in sorted(set(groups)):
            q = np.where(g == img)[0]
            ex_idx = []
            for lab in labels:
                pool = [j for j in by_label[lab] if g[j] != img]
                ex_idx += rng.sample(pool, min(k, len(pool)))
            cal = calibrate(ex_feat[ex_idx], [y[j] for j in ex_idx], [groups[j] for j in ex_idx], text, labels, scale,
                            min_examples=min_examples, target_precision=target_precision, ex_name_emb=emb[ex_idx])
            methods[cal.method if cal.accuracy else "learning"] += len(q)
            for i in q:
                p = predict(cal, ex_feat[i], text, scale, img_name_emb=emb[i])
                ok = int(p.argmax() == yi[i])
                right += ok
                if cal.auto_threshold is not None and p.max() >= cal.auto_threshold:
                    auto += 1
                    auto_right += ok
                if cal.accuracy:
                    est.append(cal.accuracy[cal.method])
                    real.append(ok)
        n = max(len(y), 1)
        out[f"shots_{k}"] = {
            "top1": round(right / n, 4), "auto_used": round(auto / n, 4),
            "auto_right": round(auto_right / auto, 4) if auto else None,
            "methods": {m: round(c / n, 3) for m, c in methods.items()},
            "own_check_estimate": round(float(np.mean(est)), 4) if est else None,
            "own_check_actual": round(float(np.mean(real)), 4) if real else None}
    return out


def confidence_table(rows: list, p_levels=(0.4, 0.5, 0.6, 0.7, 0.8), margins=(0.0, 0.15, 0.25)) -> list[dict]:
    """For the app's rule (top p >= P and lead over #2 >= M): how often a label is used automatically (coverage) and
    how often that automatic label is right (precision)."""
    table = []
    for P in p_levels:
        for M in margins:
            used = right = 0
            for p, y in rows:
                o = np.argsort(-p)
                second = p[o[1]] if len(p) > 1 else 0.0
                if p[o[0]] >= P and p[o[0]] - second >= M:
                    used += 1
                    right += o[0] == y
            table.append({"min_p": P, "min_margin": M, "coverage": round(used / max(len(rows), 1), 4),
                          "precision": round(right / used, 4) if used else None})
    return table


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random in-set object > score of a random out-of-set object)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _separation(in_set: np.ndarray, out_set: np.ndarray, name: str) -> dict:
    res = {"auroc": round(auroc(in_set, out_set), 4), "in_set_median": round(float(np.median(in_set)), 4),
           "out_of_set_median": round(float(np.median(out_set)), 4)}
    for keep in (0.95, 0.9):
        t = float(np.quantile(in_set, 1 - keep))
        res[f"threshold_keep_{int(keep * 100)}"] = {name: round(t, 4),
                                                   "out_of_set_caught": round(float((out_set < t).mean()), 4)}
    return res


def open_set_eval(emb: np.ndarray, y: list[str], text: np.ndarray, labels: list[str], scale: float,
                  bias: float | None, groups: list[int] | None = None,
                  app_thresholds: tuple[float, float] | None = None) -> dict:
    """Leave-one-label-out: is an object whose label is missing scored lower than one whose label is present?
    Two signals, as in the app: the label *name* (SigLIP sigmoid) and similarity to the user's own examples of the
    top label (from other images). The app flags 'new label?' only when both are low."""
    if bias is None:
        return {"note": "the embedder has no sigmoid bias (not SigLIP): open-set signal unavailable"}
    sig = 1 / (1 + np.exp(-(scale * (emb @ text.T) + bias)))  # (N, L) per-pair match
    yi = np.array([labels.index(v) for v in y])
    top_in = sig.argmax(1)
    top_out = np.array([max((j for j in range(len(labels)) if j != yi[i]), key=lambda j: sig[i, j])
                        for i in range(len(y))])
    in_set, out_set = sig[np.arange(len(y)), top_in], sig[np.arange(len(y)), top_out]
    res = {"label_name": _separation(in_set, out_set, "min_match")}
    if groups is None:
        return res
    g, sims = np.array(groups), emb @ emb.T

    def ex_sim(i: int, lab: int) -> float:
        m = (yi == lab) & (g != g[i])
        return float(sims[i, m].max()) if m.any() else float("nan")

    ex_in = np.array([ex_sim(i, top_in[i]) for i in range(len(y))])
    ex_out = np.array([ex_sim(i, top_out[i]) for i in range(len(y))])
    ok = ~np.isnan(ex_in) & ~np.isnan(ex_out)
    if ok.sum() < 5:
        return res
    res["own_examples"] = _separation(ex_in[ok], ex_out[ok], "min_exemplar_sim")
    t_m = float(np.quantile(in_set, 0.05))  # keep 95% of in-set objects on the name signal
    t_e = float(np.median(ex_in[ok]))  # the user's examples overrule only when clearly similar
    flag_in = (in_set[ok] < t_m) & (ex_in[ok] < t_e)
    flag_out = (out_set[ok] < t_m) & (ex_out[ok] < t_e)
    res["combined_rule"] = {"min_match": round(t_m, 4), "min_exemplar_sim": round(t_e, 4),
                            "in_set_wrongly_flagged": round(float(flag_in.mean()), 4),
                            "out_of_set_caught": round(float(flag_out.mean()), 4)}
    if app_thresholds:  # the app's frozen thresholds (set on COCO dev): out-of-sample on any other dataset
        a_m, a_e = app_thresholds
        fi = (in_set[ok] < a_m) & (ex_in[ok] < a_e)
        fo = (out_set[ok] < a_m) & (ex_out[ok] < a_e)
        res["app_rule"] = {"min_match": a_m, "min_exemplar_sim": a_e,
                           "in_set_wrongly_flagged": round(float(fi.mean()), 4),
                           "out_of_set_caught": round(float(fo.mean()), 4)}
    return res


def match_dets(dets: list[dict], gts: list[dict], iou_thr: float = 0.5) -> dict:
    """Greedy, best score first. Each detection is one of:
    right     - hits a not-yet-matched object of the same label (counts if that object is scored);
    wrong     - hits an object but with the wrong label, or duplicates one already matched;
    nothing   - hits no object at all.
    'located' counts objects hit by any detection whatever its label (finding vs. naming).
    Hits on objects excluded from scoring (tiny) are ignored either way."""
    used_c, used_a = set(), set()
    tp = fp = located = 0
    for d in sorted(dets, key=lambda d: -d["score"]):
        ious = [geometry.iou(d["box"], g["box"]) for g in gts]
        hits = [i for i in range(len(gts)) if ious[i] >= iou_thr]
        free_any = [i for i in hits if i not in used_a]
        if free_any:
            j = max(free_any, key=lambda i: ious[i])
            used_a.add(j)
            located += gts[j]["eval"]
        same = [i for i in hits if gts[i]["label"] == d["label"] and i not in used_c]
        if same:
            j = max(same, key=lambda i: ious[i])
            used_c.add(j)
            tp += gts[j]["eval"]
        elif not hits or any(gts[i]["eval"] for i in hits):
            fp += 1
    return {"tp": tp, "fp": fp, "located": located, "n_gt": sum(g["eval"] for g in gts)}


def missed_eval(objects: list[dict], gts: list[dict], hide_frac: float, rng: random.Random, width: int, height: int,
                iou_thr: float = 0.5) -> dict:
    """Hide some objects as 'forgotten', annotate the rest, run the app's filter, count what gets flagged."""
    scored = [i for i, g in enumerate(gts) if g["eval"]]
    n_hide = max(1, round(len(scored) * hide_frac)) if scored else 0
    hidden = set(rng.sample(scored, n_hide))
    existing = [g["box"] for i, g in enumerate(gts) if i not in hidden]
    flagged = geometry.uncovered(objects, existing, width, height)
    found = sum(any(geometry.iou(f["box"], gts[i]["box"]) >= iou_thr for f in flagged) for i in hidden)
    false = sum(all(geometry.iou(f["box"], g["box"]) < iou_thr for g in gts) for f in flagged)
    return {"hidden": len(hidden), "found": found, "flags": len(flagged), "false_flags": false}


# ------------------------------------------------------------------------------------------- run
def _det_summary(stats: dict) -> dict:
    return {str(t): {**dict(s), "precision": round(s["tp"] / max(s["tp"] + s["fp"], 1), 4),
                     "recall": round(s["tp"] / max(s["n_gt"], 1), 4),
                     "located_recall": round(s["located"] / max(s["n_gt"], 1), 4)} for t, s in stats.items()}


def visual_eval(args, ids, imgs, per_image, labels, detector, owl_examples, owl_background, hide_seeds,
                visual_shots) -> dict:
    """Auto-annotate and missed-object check when the detector is given *visual examples*: K labelled objects per
    label from other images (as a project would have after labelling a few images), instead of the label names.
    Two scorings: cosine similarity to the closest example ("cos"), and the margin over the closest region of the
    user's background, i.e. unlabelled parts of the labelled images ("margin"). Same images and forgotten objects as
    the text version."""
    from model_service.app.assist.models import Detector

    rng = random.Random(args.seed + 1)
    by_label = defaultdict(list)
    for j, (_img, lab, _) in enumerate(owl_examples):
        by_label[lab].append(j)
    modes = {"cos": args.visual_cos_thresholds, "margin": args.visual_margin_thresholds}
    out = {}
    for k in visual_shots:
        det = {m: {t: defaultdict(int) for t in ts} for m, ts in modes.items()}
        miss = {m: {t: defaultdict(int) for t in ts} for m, ts in modes.items()}
        for iid in ids:
            image = np.asarray(Image.open(Path(args.images) / imgs[iid]["file_name"]).convert("RGB"))
            h, w = image.shape[:2]
            gts = per_image[iid]
            chosen = []
            for lab in labels:
                pool = [j for j in by_label[lab] if owl_examples[j][0] != iid]
                chosen += rng.sample(pool, min(k, len(pool)))
            ex = np.array([owl_examples[j][2] for j in chosen]).reshape(len(chosen), -1)
            ex_lab = [owl_examples[j][1] for j in chosen]
            bg_imgs = sorted({owl_examples[j][0] for j in chosen})
            bg = np.concatenate([owl_background[i] for i in bg_imgs]) if bg_imgs else None
            vp = detector.visual_pass(image)
            scores = {"cos": detector.visual_scores(vp, ex, ex_lab, labels),
                      "margin": detector.visual_scores(vp, ex, ex_lab, labels, background=bg)}
            for mode, ts in modes.items():
                res = {"boxes": vp["boxes"], "scores": scores[mode]}
                for t in ts:
                    m = match_dets(Detector.detections(res, labels, t, 100), gts)
                    for key, v in m.items():
                        det[mode][t][key] += v
                    m = missed_eval(Detector.objects(res, t, 20, labels=labels), gts, args.hide_frac,
                                    random.Random(hide_seeds[iid]), w, h)
                    for key, v in m.items():
                        miss[mode][t][key] += v
        for mode in modes:
            out[f"auto_annotate_visual_{mode}_{k}shot"] = _det_summary(det[mode])
            out[f"missed_check_visual_{mode}_{k}shot"] = _missed_summary(miss[mode], len(ids))
    return out


def _missed_summary(stats: dict, n_images: int) -> dict:
    return {str(t): {**dict(s), "recall": round(s["found"] / max(s["hidden"], 1), 4),
                     "false_flags_per_image": round(s["false_flags"] / max(n_images, 1), 3)}
            for t, s in stats.items()}


def run(args, loaded_models: tuple | None = None) -> dict:
    """loaded_models: (embedder, detector) to reuse across datasets (eval/eval_domains.py)."""
    from model_service.app.assist.models import Detector, Embedder, ImageBackbone

    imgs, per_image, labels = load(Path(args.coco), args.min_area)
    ids = [i for i in split_images(per_image.keys(), args.split, args.dev_frac, args.seed) if per_image[i]]
    if args.n_images:
        ids = ids[: args.n_images]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} images, {len(labels)} labels: {', '.join(labels)}")

    t0 = time.perf_counter()
    if loaded_models:
        embedder, detector = loaded_models[0], loaded_models[1]
    else:
        embedder = Embedder(args.embedder) if args.embedder else Embedder()
        detector = Detector(args.detector) if args.detector else Detector()
    load_s = time.perf_counter() - t0
    text = embedder.text(labels)
    backbone = None
    if getattr(args, "example_backbone", None):
        backbone = loaded_models[2] if loaded_models and len(loaded_models) > 2 else None
        backbone = backbone or ImageBackbone(args.example_backbone)
    emb_bb = []

    emb, y, groups, sizes = [], [], [], []
    det_stats = {t: defaultdict(int) for t in args.det_thresholds}
    miss_stats = {t: defaultdict(int) for t in args.obj_thresholds}
    miss_lab_stats = {t: defaultdict(int) for t in args.missed_label_thresholds}
    t_embed = t_detect = 0.0
    rng = random.Random(args.seed)
    visual_shots = list(getattr(args, "visual_shots", None) or [])
    owl_examples: list[tuple[int, str, np.ndarray]] = []  # (image, label, detector embedding) per scored object
    owl_background, hide_seeds = {}, {}
    for n, iid in enumerate(ids, 1):
        info = imgs[iid]
        image = np.asarray(Image.open(Path(args.images) / info["file_name"]).convert("RGB"))
        h, w = image.shape[:2]
        gts = per_image[iid]
        ev = [g for g in gts if g["eval"]]
        if ev:
            t = time.perf_counter()
            for i in range(0, len(ev), 32):
                emb.append(embedder.image(image, [g["box"] for g in ev[i:i + 32]]))
                if backbone is not None:
                    emb_bb.append(backbone.image(image, [g["box"] for g in ev[i:i + 32]]))
            t_embed += time.perf_counter() - t
            y += [g["label"] for g in ev]
            groups += [iid] * len(ev)
            sizes += [g["area"] for g in ev]
        t = time.perf_counter()
        res = detector.run(str(iid), image, labels)
        t_detect += time.perf_counter() - t
        for thr in args.det_thresholds:
            m = match_dets(Detector.detections(res, labels, thr, 100), gts)
            for k, v in m.items():
                det_stats[thr][k] += v
        hide_seed = rng.random()  # same forgotten objects for every version of the check
        if visual_shots:
            vp = detector.visual_pass(image)
            owl_examples += [(iid, g["label"], Detector.example_embedding(vp, g["box"])) for g in ev]
            owl_background[iid] = Detector.background_embeddings(vp, [g["box"] for g in gts])
            hide_seeds[iid] = hide_seed
        for thr in args.obj_thresholds:
            m = missed_eval(Detector.objects(res, thr, 20), gts, args.hide_frac, random.Random(hide_seed), w, h)
            for k, v in m.items():
                miss_stats[thr][k] += v
        for thr in args.missed_label_thresholds:
            m = missed_eval(Detector.objects(res, thr, 20, labels=labels), gts, args.hide_frac,
                            random.Random(hide_seed), w, h)
            for k, v in m.items():
                miss_lab_stats[thr][k] += v
        if n % 10 == 0:
            print(f"  {n}/{len(ids)} images")
    emb = np.concatenate(emb) if emb else np.zeros((0, text.shape[1]))
    emb_examples = np.concatenate(emb_bb) if emb_bb else None
    visual = visual_eval(args, ids, imgs, per_image, labels, detector, owl_examples, owl_background, hide_seeds,
                         visual_shots) if visual_shots else {}

    sugg, raw = suggestion_eval(emb, y, groups, text, labels, embedder.scale, args.shots, args.seed)
    small = np.array(sizes) < 32 ** 2
    by_size = {}
    for name, mask in (("small", small), ("medium_large", ~small)):
        if mask.any():
            rows0 = [raw[0][i] for i in np.where(mask)[0]]
            acc = float(np.mean([np.argmax(p) == t for p, t in rows0]))
            by_size[name] = {"n": int(mask.sum()), "zero_shot_top1": round(acc, 4)}
    k_conf = args.shots[min(1, len(args.shots) - 1)]
    summary = {
        "dataset": {"coco": args.coco, "split": args.split, "images": len(ids), "objects": len(y),
                    "labels": len(labels)},
        "models": {"embedder": embedder.model_id, "detector": detector.model_id, "device": embedder.device,
                   "load_s": round(load_s, 1)},
        "suggestion": sugg,
        "suggestion_calibrated": calibrated_eval(emb, y, groups, text, labels, embedder.scale, args.shots, args.seed,
                                                 emb_examples=emb_examples),
        "example_backbone": backbone.model_id if backbone is not None else embedder.model_id,
        "suggestion_by_size": by_size,
        "confidence_rule_zero_shot": confidence_table(raw[0]) if 0 in raw else None,
        f"confidence_rule_{k_conf}_shot": confidence_table(raw[k_conf]),
        "open_set": open_set_eval(emb, y, text, labels, embedder.scale, getattr(embedder, "bias", None), groups,
                                  (args.app_min_match, args.app_min_exemplar_sim)),
        "auto_annotate": {
            str(t): {**dict(s), "precision": round(s["tp"] / max(s["tp"] + s["fp"], 1), 4),
                     "recall": round(s["tp"] / max(s["n_gt"], 1), 4),
                     "located_recall": round(s["located"] / max(s["n_gt"], 1), 4)}
            for t, s in det_stats.items()},
        "missed_check_objectness": _missed_summary(miss_stats, len(ids)),
        "missed_check_labels": _missed_summary(miss_lab_stats, len(ids)),
        **visual,
        "latency_ms": {"embed_per_object": round(1000 * t_embed / max(len(y), 1), 1),
                       "detect_per_image": round(1000 * t_detect / max(len(ids), 1), 1)},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "suggestions.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "label", "area", "zero_shot_top", "zero_shot_p"])
        for (p, _t), g, lab, a in zip(raw[0], groups, y, sizes, strict=True):
            o = int(np.argmax(p))
            wr.writerow([g, lab, a, labels[o], round(float(p[o]), 4)])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", choices=["all", "dev", "test"], default="dev")
    ap.add_argument("--dev-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-images", type=int, default=0, help="cap (0 = whole split)")
    ap.add_argument("--min-area", type=float, default=100.0, help="objects smaller than this are not scored")
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 5, 10])
    ap.add_argument("--det-thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.35], help="app: high/normal/strict")
    ap.add_argument("--obj-thresholds", type=float, nargs="+", default=[0.15, 0.25, 0.4], help="objectness version")
    ap.add_argument("--missed-label-thresholds", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2],
                    help="label version of the missed-object check (the app default)")
    ap.add_argument("--hide-frac", type=float, default=0.3, help="share of objects treated as forgotten")
    ap.add_argument("--embedder", help="HF id (default google/siglip-base-patch16-224)")
    ap.add_argument("--detector", help="HF id (default google/owlv2-base-patch16-ensemble)")
    ap.add_argument("--out", default="results/assist")
    ap.add_argument("--example-backbone", help="image model for learning from examples, e.g. facebook/dinov2-base")
    add_visual_args(ap)
    add_app_args(ap)
    print(json.dumps(run(ap.parse_args()), indent=2))


def add_visual_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--visual-shots", type=int, nargs="*", default=[],
                    help="evaluate the detector with K visual examples per label, e.g. 1 5 10")
    ap.add_argument("--visual-cos-thresholds", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--visual-margin-thresholds", type=float, nargs="+", default=[0.0, 0.03, 0.06, 0.1, 0.15])


def add_app_args(ap: argparse.ArgumentParser) -> None:
    """The app's frozen open-set thresholds (backend/app/config.py), evaluated as they are."""
    ap.add_argument("--app-min-match", type=float, default=0.0008)
    ap.add_argument("--app-min-exemplar-sim", type=float, default=0.78)


if __name__ == "__main__":
    main()

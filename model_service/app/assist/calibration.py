"""Per-project label suggestion that checks itself against the user's own labels.

Three ways to name an object are compared on the objects the user already labelled in this project, with
cross-validation grouped by image (an object is never tested with examples from its own image):

  names     similarity between the object and the label *names* (SigLIP zero-shot)
  examples  a logistic-regression classifier trained on the user's labelled objects (image embeddings)
  blend     the average of the two

The most accurate one on the user's own labels is used. Its out-of-fold predictions also decide when a label may be
set automatically: only from the lowest probability at which the method was right at least `target_precision` of the
time on the user's labels, judged by the lower confidence bound (Wilson, one-sided 90 %) so that a few lucky checks
are not enough. With too few labelled objects, nothing is set automatically.

Label names are scored with the text-image model (SigLIP); the examples classifier may use a different image backbone
(e.g. DINOv2), passed as `ex_emb` while `ex_name_emb` holds the SigLIP embeddings.
Nothing is tied to a fixed class list: labels and examples come from the project.
"""
from dataclasses import dataclass, field

import numpy as np

from .scoring import l2norm, zero_shot_probs

METHODS = ("names", "examples", "blend")


@dataclass
class Calibration:
    labels: list[str]
    method: str = "names"
    accuracy: dict[str, float] = field(default_factory=dict)  # cross-validated, on the user's own labels
    auto_threshold: float | None = None  # None: never set a label automatically
    n_examples: int = 0
    reason: str = ""
    probe: object | None = None  # fitted on all examples
    probe_labels: list[int] = field(default_factory=list)  # label indices the probe knows

    def summary(self) -> dict:
        return {"method": self.method, "accuracy": {k: round(v, 4) for k, v in self.accuracy.items()},
                "auto_threshold": self.auto_threshold, "n_examples": self.n_examples, "reason": self.reason}


def wilson_lower(right: int, n: int, z: float = 1.2816) -> float:
    """Lower confidence bound of a success rate (Wilson score interval; z=1.28: one-sided 90 %)."""
    if n == 0:
        return 0.0
    p = right / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - margin) / (1 + z * z / n))


def _fit_probe(x: np.ndarray, y: np.ndarray, c: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(x, y)


def _probe_probs(probe, known: list[int], x: np.ndarray, n_labels: int) -> np.ndarray:
    out = np.zeros((len(x), n_labels))
    out[:, known] = probe.predict_proba(x)
    return out


def _mix(names: np.ndarray, examples: np.ndarray, known: list[int]) -> np.ndarray:
    """Average of both opinions. Labels without examples keep only the names' opinion (halved), so they stay
    reachable but need the names to be clearly in favour."""
    out = 0.5 * names
    out[:, known] += 0.5 * examples[:, known]
    return out / out.sum(1, keepdims=True)


def _folds(groups: np.ndarray, y: np.ndarray, k: int):
    """Grouped folds by image; falls back to fewer folds when there are few images."""
    uniq = np.unique(groups)
    k = min(k, len(uniq))
    rng = np.random.default_rng(0)
    order = rng.permutation(uniq)
    for f in range(k):
        test_groups = set(order[f::k])
        test = np.array([g in test_groups for g in groups])
        yield np.where(~test)[0], np.where(test)[0]


def calibrate(ex_emb: np.ndarray, ex_labels: list[str], ex_groups: list, text_emb: np.ndarray, labels: list[str],
              scale: float, min_examples: int = 6, min_per_label: int = 2, folds: int = 5,
              target_precision: float = 0.9, min_support: int = 8, c: float = 2.0,
              ex_name_emb: np.ndarray | None = None) -> Calibration:
    cal = Calibration(labels=list(labels), n_examples=len(ex_labels))
    if len(labels) == 1:
        cal.auto_threshold, cal.reason = 0.0, "only one label in the project"
        return cal
    idx = {lab: i for i, lab in enumerate(labels)}
    keep = [i for i, lab in enumerate(ex_labels) if lab in idx]
    x = l2norm(np.asarray(ex_emb, np.float32)[keep]) if keep else np.zeros((0, 1))
    xn_all = ex_emb if ex_name_emb is None else ex_name_emb
    xn = l2norm(np.asarray(xn_all, np.float32)[keep]) if keep else np.zeros((0, text_emb.shape[1]))
    y = np.array([idx[ex_labels[i]] for i in keep], int)
    g = np.array([ex_groups[i] for i in keep])
    counts = np.bincount(y, minlength=len(labels)) if len(y) else np.zeros(len(labels), int)
    known = [i for i in range(len(labels)) if counts[i] >= min_per_label]
    if len(y) < min_examples or len(known) < 2 or len(np.unique(g)) < 2:
        cal.reason = f"learning: {len(y)} labelled objects so far, needs {min_examples} across 2+ labels"
        return cal
    mask = np.isin(y, known)
    x, xn, y, g = x[mask], xn[mask], y[mask], g[mask]

    names = np.stack([zero_shot_probs(v, text_emb, scale) for v in xn])
    oof = {m: np.zeros((len(y), len(labels))) for m in METHODS}
    oof["names"] = names
    tested = np.zeros(len(y), bool)
    for tr, te in _folds(g, y, folds):
        tr_known = sorted(set(y[tr]))
        if len(tr_known) < 2 or not len(te):
            continue
        probe = _fit_probe(x[tr], y[tr], c)
        ex = _probe_probs(probe, tr_known, x[te], len(labels))
        oof["examples"][te] = ex
        oof["blend"][te] = _mix(names[te], ex, tr_known)
        tested[te] = True
    if tested.sum() < min_examples:
        cal.reason = "learning: not enough labelled images to check the AI yet"
        return cal

    yt = y[tested]
    cal.accuracy = {m: float((oof[m][tested].argmax(1) == yt).mean()) for m in METHODS}
    # most accurate on the user's own labels; ties prefer the method that uses the user's examples
    cal.method = max(METHODS, key=lambda m: (round(cal.accuracy[m], 6), m != "names", m == "blend"))
    p = oof[cal.method][tested]
    top, right = p.max(1), p.argmax(1) == yt
    # candidate thresholds come from the method's own out-of-fold probabilities (each method has its own scale);
    # the lowest one whose precision is proven (lower bound) with enough support wins
    for t in np.unique(np.round(top, 3)):
        sel = top >= t
        if sel.sum() < min_support:
            break
        if wilson_lower(int(right[sel].sum()), int(sel.sum())) >= target_precision:
            cal.auto_threshold = float(t)
            break
    acc = cal.accuracy[cal.method]
    cal.reason = ("checked on your labels" if cal.auto_threshold is not None
                  else f"unsure: {acc:.0%} right on your labels, below the bar for automatic labels")
    cal.probe, cal.probe_labels = _fit_probe(x, y, c), known
    return cal


def predict(cal: Calibration, img_emb: np.ndarray, text_emb: np.ndarray, scale: float,
            img_name_emb: np.ndarray | None = None) -> np.ndarray:
    """Probabilities over cal.labels for one object, with the method chosen by calibrate().
    img_emb: features for the examples classifier; img_name_emb: SigLIP features for the names (default: img_emb)."""
    names = zero_shot_probs(img_emb if img_name_emb is None else img_name_emb, text_emb, scale)
    if cal.probe is None or cal.method == "names":
        return names
    ex = _probe_probs(cal.probe, cal.probe_labels, l2norm(np.asarray(img_emb, np.float32))[None], len(cal.labels))
    if cal.method == "examples":
        return ex[0]
    return _mix(names[None], ex, cal.probe_labels)[0]

"""Model-free maths for the label-assist features (pure NumPy, unit-tested without any model).

Class suggestion = zero-shot (similarity between the object crop and the project's *label names*) blended with
few-shot (similarity to objects the user already labelled in this project). Nothing is tied to a fixed class
list: labels arrive with every request, exemplars come from the user's own annotations.
"""
import numpy as np


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def zero_shot_probs(img_emb: np.ndarray, text_embs: np.ndarray, scale: float = 100.0) -> np.ndarray:
    """Softmax over label names of scaled cosine similarity (CLIP/SigLIP-style zero-shot classification)."""
    return softmax(scale * (l2norm(text_embs) @ l2norm(img_emb)))


def few_shot_probs(img_emb: np.ndarray, exemplar_embs: np.ndarray, exemplar_labels: list[str], labels: list[str],
                   k: int = 5, temperature: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """kNN-style scores from the user's own labelled objects.

    Per label: mean cosine similarity of the k most similar exemplars of that label. Returns (probs over the labels
    that have exemplars, boolean mask of those labels). Labels without exemplars get no few-shot opinion.
    """
    have = np.array([lab in set(exemplar_labels) for lab in labels])
    probs = np.zeros(len(labels))
    if have.sum() == 0:
        return probs, have
    sims = l2norm(exemplar_embs) @ l2norm(img_emb)
    ex_lab = np.array(exemplar_labels)
    per_label = np.full(len(labels), -np.inf)
    for i, lab in enumerate(labels):
        if have[i]:
            s = np.sort(sims[ex_lab == lab])[::-1][:k]
            per_label[i] = s.mean()
    probs[have] = softmax(per_label[have] / temperature)
    return probs, have


def blend(zero_shot: np.ndarray, few_shot: np.ndarray, have: np.ndarray, n_exemplars: int,
          half_weight_at: int = 10) -> tuple[np.ndarray, float]:
    """Mix the two opinions. The few-shot weight grows with the number of exemplars (n / (n + half_weight_at)) and
    only redistributes the probability mass of labels that have exemplars, so a label the user never labelled is
    not pushed to zero just because others have examples. Needs exemplars of at least two labels."""
    if have.sum() < 2 or n_exemplars == 0:
        return zero_shot, 0.0
    alpha = n_exemplars / (n_exemplars + half_weight_at)
    out = zero_shot.copy()
    mass = zero_shot[have].sum()
    out[have] = (1 - alpha) * zero_shot[have] + alpha * few_shot[have] * mass
    return out / out.sum(), float(alpha)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def box_coverage(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of each box in a (N,4) covered by each box in b (M,4)."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area_a[:, None], 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices, best first."""
    order = list(np.argsort(-np.asarray(scores)))
    keep: list[int] = []
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if order:
            ious = box_iou(boxes[[i]], boxes[order])[0]
            order = [j for j, v in zip(order, ious, strict=True) if v < iou_threshold]
    return keep


def crop_box(box, width: int, height: int, margin: float = 0.15, min_side: int = 16) -> tuple[int, int, int, int]:
    """Square-ish crop around an object box with some context (classifiers need a little surrounding)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1, min_side) * (1 + 2 * margin)
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(width, cx + side / 2 + 1)), int(min(height, cy + side / 2 + 1)))


def owl_boxes_to_pixels(pred_boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """OWLv2 predicts normalized (cx, cy, w, h) relative to the image *padded to a square* (bottom/right padding).
    Convert to pixel x1,y1,x2,y2 of the original image and clip to it."""
    s = float(max(width, height))
    b = np.asarray(pred_boxes, np.float64).reshape(-1, 4) * s
    out = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out

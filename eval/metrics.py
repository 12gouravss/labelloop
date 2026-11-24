"""Segmentation metrics and the oracle click policy used to simulate an annotator."""
import numpy as np
from scipy import ndimage


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / denom) if denom else 1.0


def _interior_point(region: np.ndarray) -> tuple[float, float]:
    """Pixel of `region` farthest from its border (the 'centre' a careful annotator would click)."""
    padded = np.pad(region, 1)  # so that touching the image border counts as a border
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y)


def first_click(gt: np.ndarray) -> tuple[float, float, int]:
    x, y = _interior_point(gt)
    return x, y, 1


def next_click(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, int]:
    """Standard interactive-segmentation protocol (as in RITM/SimpleClick evaluation): click the centre of the
    largest error region. Missed foreground -> positive click; spurious foreground -> negative click."""
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(pred, ~gt)
    # label connected components so that we click the *largest single* error blob, not scattered noise
    best, label = None, 1
    for err, lab in ((fn, 1), (fp, 0)):
        comp, n = ndimage.label(err)
        if n == 0:
            continue
        sizes = ndimage.sum(err, comp, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if best is None or sizes[k - 1] > best[0]:
            best, label = (float(sizes[k - 1]), comp == k), lab
    if best is None:
        return first_click(gt)  # perfect prediction: nothing to correct
    x, y = _interior_point(best[1])
    return x, y, label


def noc(ious: list[float], thr: float, max_clicks: int) -> int:
    """Number of Clicks to reach IoU >= thr; max_clicks if never reached (the usual capped convention)."""
    for i, v in enumerate(ious, start=1):
        if v >= thr:
            return i
    return max_clicks

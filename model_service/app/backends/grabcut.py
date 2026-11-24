"""Classical baseline: GrabCut (Rother et al., 2004) via OpenCV.

Kept for two reasons: (1) it runs anywhere with no weights, so CI and first-run demos work, and
(2) it is the "classical" reference point (lecture: region/graph-based segmentation) against which
the learned model's benefit is measured in the evaluation.
"""
from collections import OrderedDict

import cv2
import numpy as np

from .base import Prediction, Segmenter


class GrabCutSegmenter(Segmenter):
    name = "grabcut"
    device = "cpu"

    def __init__(self, max_side: int = 512, iters: int = 5, seed_radius_frac: float = 0.012,
                 window_frac: float = 0.5, cache_size: int = 16):
        self.max_side, self.iters = max_side, iters
        self.seed_radius_frac, self.window_frac = seed_radius_frac, window_frac
        self._cache: OrderedDict[str, tuple[np.ndarray, float, tuple[int, int]]] = OrderedDict()
        self._cache_size = cache_size

    def prepare(self, key: str, image_rgb: np.ndarray) -> bool:
        if key in self._cache:
            self._cache.move_to_end(key)
            return True
        h, w = image_rgb.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        small = image_rgb
        if s < 1.0:
            small = cv2.resize(image_rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        self._cache[key] = (cv2.cvtColor(small, cv2.COLOR_RGB2BGR), s, (h, w))
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return False

    def predict(self, key, clicks, box) -> Prediction:
        small, s, (h, w) = self._cache[key]
        sh, sw = small.shape[:2]
        mask = np.full((sh, sw), cv2.GC_BGD, np.uint8)  # everything outside the search window is background
        r = max(2, int(self.seed_radius_frac * max(sh, sw)))
        pos = [c for c in clicks if c.label == 1]

        if box is not None:
            x1, y1, x2, y2 = (int(round(v * s)) for v in box)
        elif pos:
            half = int(self.window_frac * max(sh, sw) / 2)
            xs, ys = [c.x * s for c in pos], [c.y * s for c in pos]
            x1, y1 = int(min(xs)) - half, int(min(ys)) - half
            x2, y2 = int(max(xs)) + half, int(max(ys)) + half
        else:
            return Prediction(np.zeros((h, w), bool), None)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(sw, x2), min(sh, y2)
        mask[y1:y2, x1:x2] = cv2.GC_PR_FGD
        for c in clicks:
            cv2.circle(mask, (int(round(c.x * s)), int(round(c.y * s))), r,
                       cv2.GC_FGD if c.label == 1 else cv2.GC_BGD, -1)
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = cv2.GC_BGD  # guarantees background samples exist

        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, mask, None, bgd, fgd, self.iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return Prediction(np.zeros((h, w), bool), None)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        if s < 1.0:
            fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
        return Prediction(fg.astype(bool), None)

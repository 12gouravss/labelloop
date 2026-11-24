"""Backend interface: every interactive segmenter implements prepare() + predict().

prepare() is the expensive per-image step (e.g. the SAM image encoder) and is cached by key.
predict() must be cheap, because it runs on every click.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Click:
    x: float
    y: float
    label: int  # 1 = foreground, 0 = background


@dataclass
class Prediction:
    mask: np.ndarray  # bool, H x W, original image resolution
    score: float | None = None  # model-predicted quality (None if the backend has no such notion)


class Segmenter(ABC):
    name: str
    device: str = "cpu"

    @abstractmethod
    def prepare(self, key: str, image_rgb: np.ndarray) -> bool:
        """Compute and cache per-image state. Returns True if it was already cached."""

    @abstractmethod
    def predict(self, key: str, clicks: list[Click], box: tuple[float, float, float, float] | None) -> Prediction:
        """box is (x1, y1, x2, y2) in original-image pixels."""


def mask_to_polygons(mask: np.ndarray, epsilon_frac: float = 0.002, epsilon_floor_px: float = 0.4,
                     upscale: int = 4, min_area_frac: float = 0.03,
                     min_area_px: float = 4.0) -> list[list[list[float]]]:
    """Mask -> list of simplified polygons [[[x, y], ...], ...], one per connected piece, largest first.

    Details that matter for accuracy (measured with pycocotools; a perfect 113 px disk came back at IoU 0.79 with
    the original largest-contour-through-pixel-centres conversion):
      * contours are traced on an `upscale`x nearest-neighbour copy and mapped back, so the polygon follows pixel
        *edges* (the COCO convention), not pixel centres, which would shave half a pixel off every side;
      * every piece of an occluded object is kept (COCO allows several polygons per instance); pieces smaller than
        max(min_area_px, min_area_frac x the object's total outlined area) are dropped as specks (bits of ground
        and fence). Outlined area, not pixel count: an object seen through a mesh fence has a mask full of holes;
      * simplification never removes detail coarser than epsilon_floor_px: 0.4 px keeps IoU at 1.000 on small disks
        while cutting the pixel 'staircase' vertices by up to ~45% (fewer handles to drag when correcting).
    Holes are not representable as polygons.
    """
    m = mask.astype(np.uint8)
    if not m.any():
        return []
    big = cv2.resize(m, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_NEAREST) if upscale > 1 else m
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    areas = [cv2.contourArea(c) / upscale**2 for c in contours]
    keep = max(min_area_px, min_area_frac * sum(areas))
    polys = []
    for c, a in sorted(zip(contours, areas, strict=True), key=lambda ca: -ca[1]):
        if a < keep and polys:  # never drop the largest piece
            continue
        eps = max(epsilon_frac * cv2.arcLength(c, True), epsilon_floor_px * upscale)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        if len(approx) < 3:
            continue
        approx = (approx + 0.5) / upscale  # centre of an upscaled boundary pixel -> sub-pixel edge position
        polys.append([[round(float(x), 2), round(float(y), 2)] for x, y in approx])
    return polys


POLYGON_SETTINGS = {"version": 3, "upscale": 4, "epsilon_frac": 0.002, "epsilon_floor_px": 0.4,
                    "min_area_frac_of_outline": 0.03}


def mask_to_polygon(mask: np.ndarray, epsilon_frac: float = 0.002) -> list[list[float]]:
    """Largest piece only (kept for API compatibility); prefer mask_to_polygons."""
    polys = mask_to_polygons(mask, epsilon_frac)
    return polys[0] if polys else []


def bbox_of(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]

"""Pretrained open-vocabulary models used for label assistance (both Apache-2.0, loaded lazily on first use).

* SigLIP (Zhai et al., 2023; google/siglip-base-patch16-224): image and text embeddings in one space. Used for
  class *suggestion*: compare an object crop with the project's label names (zero-shot) and with the user's own
  labelled objects (few-shot). Works for any label words, no training.
* OWLv2 (Minderer et al., 2023; google/owlv2-base-patch16-ensemble): open-vocabulary detector. Given the
  project's label names as text it finds instances of each (auto-annotate); its class-agnostic objectness score
  finds "things that look like objects" (missed-object check).
"""
import os
import threading
from collections import OrderedDict

import numpy as np
from PIL import Image

from .scoring import crop_box, nms, owl_boxes_to_pixels

SIGLIP_ID = os.environ.get("ASSIST_SIGLIP_ID", "google/siglip-base-patch16-224")
OWL_ID = os.environ.get("ASSIST_OWL_ID", "google/owlv2-base-patch16-ensemble")
PROMPTS = ("a photo of a {}.", "a close-up image of a {}.", "{}")  # averaged; generic, not domain-specific


def _device(torch) -> str:
    want = os.environ.get("MODEL_DEVICE")
    if want:
        return want
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _features(out):
    """transformers >= 5 returns an output object (embedding in pooler_output); older versions a tensor."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


class Embedder:
    def __init__(self, model_id: str = SIGLIP_ID):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = _device(torch)
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.scale = float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0
        # SigLIP scores every (image, text) pair on its own with a sigmoid: an absolute "does this label fit at all"
        self.bias = float(self.model.logit_bias.item()) if hasattr(self.model, "logit_bias") else None
        self._text_cache: dict[tuple[str, ...], np.ndarray] = {}

    def image(self, image_rgb: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
        """L2-normalized embeddings (N, D) of square crops around each box (with a little context)."""
        h, w = image_rgb.shape[:2]
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = crop_box(b, w, h)
            crop = Image.fromarray(image_rgb[y1:y2, x1:x2])
            side = max(crop.size)
            canvas = Image.new("RGB", (side, side), tuple(int(v) for v in image_rgb.reshape(-1, 3).mean(0)))
            canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
            crops.append(canvas)
        inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            f = _features(self.model.get_image_features(**inputs))
        f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()

    def text(self, labels: list[str]) -> np.ndarray:
        """L2-normalized label embeddings (L, D), averaged over a few generic prompts; cached per label set."""
        key = tuple(labels)
        if key not in self._text_cache:
            prompts = [t.format(lab) for lab in labels for t in PROMPTS]
            inputs = self.processor(text=prompts, padding="max_length", return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                f = _features(self.model.get_text_features(**inputs))
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.float().cpu().numpy().reshape(len(labels), len(PROMPTS), -1).mean(1)
            self._text_cache[key] = f / np.linalg.norm(f, axis=-1, keepdims=True)
        return self._text_cache[key]


class Detector:
    def __init__(self, model_id: str = OWL_ID, cache_size: int = 4):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = _device(torch)
        self.model_id = model_id
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    def run(self, key: str, image_rgb: np.ndarray, labels: list[str]) -> dict:
        """One forward pass -> pixel boxes (P,4), per-label scores (P,L) and class-agnostic objectness (P,)."""
        ck = (key, tuple(labels))
        if ck in self._cache:
            self._cache.move_to_end(ck)
            return self._cache[ck]
        if not labels:  # objectness does not depend on the text queries: reuse any pass over this image
            for (k, _), res in reversed(self._cache.items()):
                if k == key:
                    return res
        h, w = image_rgb.shape[:2]
        queries = [f"a photo of a {lab}" for lab in labels] or ["an object"]
        inputs = self.processor(text=[queries], images=Image.fromarray(image_rgb), return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs)
        boxes = owl_boxes_to_pixels(out.pred_boxes[0].float().cpu().numpy(), w, h)
        scores = self.torch.sigmoid(out.logits[0]).float().cpu().numpy()  # (P, Q)
        obj = out.objectness_logits[0]
        objectness = self.torch.sigmoid(obj.reshape(obj.shape[0], -1)[:, 0]).float().cpu().numpy()
        res = {"boxes": boxes, "scores": scores[:, : len(labels)], "objectness": objectness}
        self._cache[ck] = res
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return res

    @staticmethod
    def detections(res: dict, labels: list[str], threshold: float, max_dets: int, min_side: float = 4.0) -> list[dict]:
        """Per-label NMS over the patches whose best label score passes the threshold."""
        if not labels:
            return []
        scores, boxes = res["scores"], res["boxes"]
        best = scores.argmax(1)
        best_score = scores.max(1)
        sizes_ok = ((boxes[:, 2] - boxes[:, 0]) >= min_side) & ((boxes[:, 3] - boxes[:, 1]) >= min_side)
        out = []
        for li, lab in enumerate(labels):
            idx = np.where((best == li) & (best_score >= threshold) & sizes_ok)[0]
            for k in nms(boxes[idx], best_score[idx], 0.5):
                i = idx[k]
                out.append({"label": lab, "score": float(best_score[i]), "box": [round(float(v), 1) for v in boxes[i]]})
        out.sort(key=lambda d: -d["score"])
        return out[:max_dets]

    @staticmethod
    def objects(res: dict, threshold: float, max_objects: int, min_side: float = 6.0,
                labels: list[str] | None = None) -> list[dict]:
        """Candidate objects for the missed-object check.
        With labels: score = best match to any of the project's labels (only things the user cares about).
        Without: class-agnostic objectness (anything object-like; measured to flag ~9 non-targets per COCO image)."""
        boxes = res["boxes"]
        if labels:
            obj, best = res["scores"].max(1), res["scores"].argmax(1)
        else:
            obj, best = res["objectness"], None
        sizes_ok = ((boxes[:, 2] - boxes[:, 0]) >= min_side) & ((boxes[:, 3] - boxes[:, 1]) >= min_side)
        idx = np.where((obj >= threshold) & sizes_ok)[0]
        keep = [idx[k] for k in nms(boxes[idx], obj[idx], 0.4)][:max_objects]
        out = []
        for i in keep:
            o = {"score": float(obj[i]), "box": [round(float(v), 1) for v in boxes[i]]}
            if labels:
                o["label"] = labels[int(best[i])]
            out.append(o)
        return out


_lock = threading.Lock()
_models: dict[str, object] = {}


def get(name: str):
    """Lazily create the shared Embedder / Detector (first call downloads the weights, ~0.6-0.8 GB each)."""
    with _lock:
        if name not in _models:
            _models[name] = Embedder() if name == "embedder" else Detector()
        return _models[name]


def loaded() -> dict:
    return {k: getattr(v, "model_id", None) for k, v in _models.items()}

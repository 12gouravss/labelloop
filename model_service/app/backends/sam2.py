"""SAM 2.1 (Ravi et al., 2024; Apache-2.0) through Hugging Face transformers.

The image encoder runs once per image (prepare); every click then only runs the light prompt encoder +
mask decoder, which is what makes interactive use feasible on CPU/MPS.

Click protocol (follows the interactive evaluation in the SAM paper, Kirillov et al., 2023):
  * multimask_first + first_select (default: on, "largest"): a single click is ambiguous (part vs. whole), so the
    decoder returns 3 roughly nested candidates. Keeping the one with SAM's highest predicted IoU ("score") had no
    measurable effect on our COCO dev set, because SAM's score tends to prefer the part (e.g. a bus window); keeping
    the largest candidate raised first-click mIoU from 0.62 to 0.68, since annotation targets are whole objects.
  * mask_feedback: from the second interaction on, the previous low-resolution mask logits are fed back as a dense
    prompt, so a correction refines the current mask instead of re-segmenting from scratch.
  * zoom (zoom-in refinement, cf. FocalClick, Chen et al., 2022): SAM predicts a 256x256 mask for the whole image,
    so a 20x20 px object gets ~8x8 mask cells. For objects much smaller than the image we crop a region around the
    object (box, or the first full-image mask), encode the crop at full encoder resolution and segment there.
    The region is fixed per object, so the crop is encoded once per object, not per click.
Toggle with SAM2_MULTIMASK_FIRST / SAM2_FIRST_SELECT / SAM2_MASK_FEEDBACK / SAM2_ZOOM to reproduce the ablations.
"""
from collections import OrderedDict

import numpy as np
from PIL import Image

from .base import Click, Prediction, Segmenter

StateKey = tuple  # (box or None, ((x, y, label), ...))


class Sam2Segmenter(Segmenter):
    name = "sam2"

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-tiny",
        device: str | None = None,
        cache_size: int = 16,
        multimask_first: bool = True,
        mask_feedback: bool = True,
        first_select: str = "largest",
        zoom: bool = False,
        zoom_context: float = 0.4,
        zoom_max_frac: float = 0.5,
        zoom_min_side: int = 48,
    ):
        import torch  # imported lazily so the GrabCut-only image stays small
        from transformers import Sam2Model, Sam2Processor

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.model_id = model_id
        self.multimask_first = multimask_first
        self.mask_feedback = mask_feedback
        if first_select not in {"score", "largest"}:
            raise ValueError("first_select must be 'score' or 'largest'")
        self.first_select = first_select
        self.zoom, self.zoom_context = zoom, zoom_context
        self.zoom_max_frac, self.zoom_min_side = zoom_max_frac, zoom_min_side
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(device).eval()
        self._cache: OrderedDict[str, tuple] = OrderedDict()  # key -> (embeddings, original_sizes, image)
        self._cache_size = cache_size
        # per encoded image/crop: click sequence -> low-res logits (1, 1, 256, 256) of the mask returned for it
        self._logits: dict[str, OrderedDict[StateKey, object]] = {}
        # per image: object (its first prompt) -> zoom region (x0, y0, x1, y1), or None = object too big to zoom
        self._rois: dict[str, dict[StateKey, tuple | None]] = {}

    # ---------------------------------------------------------------- encoding
    def _encode(self, key: str, image_rgb: np.ndarray) -> None:
        inputs = self.processor(images=Image.fromarray(image_rgb), return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            embeddings = self.model.get_image_embeddings(inputs["pixel_values"])
        self._sync()  # GPU work is asynchronous; without this, encode time would show up in the first click
        self._cache[key] = (embeddings, inputs["original_sizes"], image_rgb)
        self._logits[key] = OrderedDict()
        while len(self._cache) > self._cache_size:
            old, _ = self._cache.popitem(last=False)
            self._logits.pop(old, None)
            self._rois.pop(old, None)

    def _sync(self) -> None:
        if self.device == "mps":
            self._torch.mps.synchronize()
        elif self.device.startswith("cuda"):
            self._torch.cuda.synchronize()

    def prepare(self, key: str, image_rgb: np.ndarray) -> bool:
        if key in self._cache:
            self._cache.move_to_end(key)
            return True
        self._encode(key, image_rgb)
        self._rois[key] = {}
        return False

    @staticmethod
    def _state_key(clicks: list[Click], box) -> StateKey:
        b = tuple(float(v) for v in box) if box is not None else None
        return b, tuple((float(c.x), float(c.y), int(c.label)) for c in clicks)

    # ---------------------------------------------------------------- decoding
    def _decode(self, key: str, clicks: list[Click], box) -> tuple[np.ndarray, float]:
        embeddings, original_sizes, _ = self._cache[key]
        kwargs: dict = {}
        if clicks:
            kwargs["input_points"] = [[[[c.x, c.y] for c in clicks]]]
            kwargs["input_labels"] = [[[c.label for c in clicks]]]
        if box is not None:
            kwargs["input_boxes"] = [[list(box)]]
        inputs = self.processor(images=None, original_sizes=original_sizes, return_tensors="pt", **kwargs)
        inputs = inputs.to(self.device)
        inputs.pop("original_sizes", None)

        history = self._logits.setdefault(key, OrderedDict())
        prev = history.get(self._state_key(clicks[:-1], box)) if self.mask_feedback and clicks else None
        multimask = self.multimask_first and len(clicks) == 1 and box is None and prev is None

        with self._torch.inference_mode():
            out = self.model(image_embeddings=embeddings, multimask_output=multimask, input_masks=prev, **inputs)
        scores = out.iou_scores[0, 0]  # (num_masks,)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), original_sizes)[0]  # (1, num_masks, H, W)
        best = 0
        if multimask:
            # "score": SAM's own predicted IoU; "largest": prefer the whole object over its parts (SAM's 3
            # candidates are roughly nested sub-part / part / whole)
            best = int(scores.argmax()) if self.first_select == "score" else int(masks[0].flatten(1).sum(1).argmax())
        mask = masks[0, best].numpy().astype(bool)

        if clicks or box is not None:  # remember this mask's logits so the next click can refine it
            history[self._state_key(clicks, box)] = out.pred_masks[:, 0, best : best + 1].detach()
            while len(history) > 64:
                history.popitem(last=False)
        return mask, float(scores[best].cpu())

    # ---------------------------------------------------------------- zoom-in
    def _region(self, pts: np.ndarray, h: int, w: int) -> tuple | None:
        """Square-ish crop around the points' bounding box, with context; None if the object is too large."""
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0) + 1
        side = max(x1 - x0, y1 - y0) * (1 + 2 * self.zoom_context)
        side = max(side, self.zoom_min_side)
        if side > self.zoom_max_frac * max(h, w):
            return None
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx0, ry0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        rx1, ry1 = int(min(w, cx + side / 2 + 1)), int(min(h, cy + side / 2 + 1))
        return rx0, ry0, rx1, ry1

    def _zoom_roi(self, key: str, clicks: list[Click], box, mask: np.ndarray) -> tuple | None:
        h, w = self._cache[key][2].shape[:2]
        obj = self._state_key(clicks[:1] if box is None else [], box)
        rois = self._rois.setdefault(key, {})
        pos = np.array([[c.x, c.y] for c in clicks if c.label == 1], float).reshape(-1, 2)
        if obj not in rois:
            if box is not None:
                pts = np.array([[box[0], box[1]], [box[2] - 1, box[3] - 1]], float)
            else:
                ys, xs = np.nonzero(mask)
                pts = np.concatenate([np.stack([xs, ys], 1).astype(float), pos]) if len(xs) else pos
            rois[obj] = self._region(pts, h, w) if len(pts) else None
            return rois[obj]
        roi = rois[obj]
        if roi is not None and len(pos):
            x0, y0, x1, y1 = roi
            inside = (pos[:, 0] >= x0) & (pos[:, 0] < x1) & (pos[:, 1] >= y0) & (pos[:, 1] < y1)
            if not inside.all():  # a positive click outside the crop: the object is bigger than we thought
                pts = np.concatenate([np.array([[x0, y0], [x1 - 1, y1 - 1]], float), pos])
                rois[obj] = roi = self._region(pts, h, w)
        return roi

    def predict(self, key, clicks: list[Click], box) -> Prediction:
        mask, score = self._decode(key, clicks, box)
        if not self.zoom or (not clicks and box is None):
            return Prediction(mask, score)
        roi = self._zoom_roi(key, clicks, box, mask)
        if roi is None:
            return Prediction(mask, score)
        x0, y0, x1, y1 = roi
        ckey = f"{key}@{x0},{y0},{x1},{y1}"
        if ckey in self._cache:
            self._cache.move_to_end(ckey)
        else:
            self._encode(ckey, np.ascontiguousarray(self._cache[key][2][y0:y1, x0:x1]))
        cclicks = [Click(c.x - x0, c.y - y0, c.label) for c in clicks]
        cbox = [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0] if box is not None else None
        cmask, cscore = self._decode(ckey, cclicks, cbox)
        full = np.zeros_like(mask)
        full[y0:y1, x0:x1] = cmask
        return Prediction(full, cscore)

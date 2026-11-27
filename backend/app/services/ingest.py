"""Turn any uploaded image into (a) a browser-viewable 8-bit display copy and (b) the untouched original.

Why: the annotation canvas runs in a browser and SAM 2 expects 8-bit RGB, but real-world domains use other formats:
16-bit grayscale (X-ray, microscopy), float or multi-band TIFF (satellite / SAR, multispectral), CMYK (print),
DICOM (medical). Browsers cannot show TIFF or DICOM at all, and naively converting 16-bit data to 8-bit clips it
to black or white. We therefore:
  * keep web-native 8-bit JPEG / PNG / WebP as they are (only EXIF orientation is baked in);
  * convert everything else to an 8-bit PNG with a robust contrast stretch (0.5-99.5 percentile per channel), or
    DICOM's own display window when the file defines one;
  * keep the original bytes so exports can include the data exactly as uploaded.
The display copy always has the original's width and height, so annotation coordinates are valid for both.
"""
import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError

WEB_FORMATS = {"JPEG", "PNG", "WEBP"}
WEB_MODES = {"1", "L", "LA", "P", "RGB", "RGBA"}
PIL_FORMATS = WEB_FORMATS | {"BMP", "TIFF", "GIF", "MPO", "JPEG2000", "PPM", "TGA", "ICO"}
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


class IngestError(ValueError):
    pass


@dataclass
class Ingested:
    display: bytes  # what the canvas and the model see
    display_ext: str  # ".png" when converted, else the original extension
    width: int
    height: int
    original: bytes | None  # None when the display copy *is* the original
    source_info: str  # human-readable, e.g. "TIFF 16-bit, 1 band (contrast-stretched)"
    notes: list[str] = field(default_factory=list)


def stretch_to_uint8(arr: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Per-channel percentile stretch to 0..255. Ignores NaN/inf (common in SAR / float rasters)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        a = a[..., None]
    out = np.zeros(a.shape, np.uint8)
    for c in range(a.shape[-1]):
        ch = a[..., c]
        finite = ch[np.isfinite(ch)]
        if finite.size == 0:
            continue
        lo, hi = np.percentile(finite, [lo_pct, hi_pct])
        if hi <= lo:  # constant image: keep it mid-grey instead of dividing by zero
            out[..., c] = np.where(np.isfinite(ch), 128, 0)
            continue
        scaled = (np.nan_to_num(ch, nan=lo, posinf=hi, neginf=lo) - lo) / (hi - lo)
        out[..., c] = np.clip(scaled * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out[..., 0] if out.shape[-1] == 1 else out


def to_display_rgb(arr: np.ndarray, notes: list[str]) -> np.ndarray:
    """Any HxW / HxWxC array -> HxWx3 uint8 (or HxW grayscale)."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[0] <= 16 and a.shape[-1] > 16:  # channels-first raster (C, H, W)
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim == 3:
        c = a.shape[-1]
        if c == 2:  # e.g. SAR VV/VH: false colour (b1, b2, b1/b2 contrast)
            b1, b2 = a[..., 0].astype(np.float64), a[..., 1].astype(np.float64)
            a = np.stack([b1, b2, b1 - b2], -1)
            notes.append("2 bands shown as false colour (band 1, band 2, band1-band2)")
        elif c == 4 and a.dtype == np.uint8:
            a = a[..., :3]  # RGBA: drop alpha
        elif c > 3:
            a = a[..., :3]
            notes.append(f"{c} bands: showing bands 1-3 as RGB")
    if a.dtype == np.uint8:
        return a
    if a.dtype == bool:
        return a.astype(np.uint8) * 255
    return stretch_to_uint8(a)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _is_dicom(raw: bytes, filename: str) -> bool:
    return raw[128:132] == b"DICM" or filename.lower().endswith((".dcm", ".dicom"))


def _ingest_dicom(raw: bytes) -> Ingested:
    try:
        import pydicom
        from pydicom.pixels import apply_modality_lut
    except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
        raise IngestError("DICOM support needs the 'pydicom' package") from exc
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        arr = ds.pixel_array
    except Exception as exc:  # compressed transfer syntaxes need extra decoders
        raise IngestError(f"cannot decode DICOM pixel data ({exc.__class__.__name__}: {exc})") from exc
    notes: list[str] = []
    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    if n_frames > 1:
        arr = arr[n_frames // 2]
        notes.append(f"multi-frame DICOM ({n_frames} frames): annotating the middle frame")
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if arr.ndim == 2:
        hu = np.asarray(apply_modality_lut(arr, ds), np.float64)  # stored values -> e.g. Hounsfield units
        if "WindowCenter" in ds and "WindowWidth" in ds:
            # the file's own display window, DICOM PS3.3 C.11.2.1.2 linear function (first window if several)
            c = float(np.ravel(ds.WindowCenter)[0])
            w = max(float(np.ravel(ds.WindowWidth)[0]), 1.0)
            v = np.clip((hu - (c - 0.5)) / max(w - 1, 1.0) + 0.5, 0.0, 1.0)
            img = (v * 255 + 0.5).astype(np.uint8)
            notes.append(f"display window from the DICOM header (centre {c:g}, width {w:g})")
        else:
            img = stretch_to_uint8(hu)
        if photometric == "MONOCHROME1":  # 0 = white in this convention
            img = 255 - img
    else:
        img = to_display_rgb(arr, notes)
    modality = str(getattr(ds, "Modality", "")).strip()
    return Ingested(_png(img), ".png", int(img.shape[1]), int(img.shape[0]), raw,
                    f"DICOM {modality or ''} {photometric}".replace("  ", " ").strip(), notes)


def _ingest_tiff_array(raw: bytes) -> np.ndarray | None:
    """Multi-band / float TIFFs that Pillow cannot open (e.g. GeoTIFF with 13 bands)."""
    try:
        import tifffile
    except ImportError:  # pragma: no cover
        return None
    try:
        with tifffile.TiffFile(io.BytesIO(raw)) as tf:
            arr = tf.series[0].asarray()  # all pages of the first series: bands are often stored as pages
    except Exception:
        return None
    while arr.ndim > 3:  # time series / volumes: take the first frame of every extra dimension
        arr = arr[0]
    if arr.ndim == 3 and min(arr.shape[0], arr.shape[-1]) > 16:  # a z-stack of slices, not bands: middle slice
        arr = arr[arr.shape[0] // 2]
    return arr


def ingest(raw: bytes, filename: str) -> Ingested:
    if not raw:
        raise IngestError("empty file")
    if _is_dicom(raw, filename):
        return _ingest_dicom(raw)
    if raw[:4] in TIFF_MAGIC:
        arr = _ingest_tiff_array(raw)
        # high bit depth, float or unusual band counts: Pillow would truncate or fail, so convert ourselves
        odd_bands = arr is not None and arr.ndim == 3 and min(arr.shape[0], arr.shape[-1]) not in (3, 4)
        if arr is not None and (arr.dtype != np.uint8 or odd_bands):
            notes: list[str] = []
            img = to_display_rgb(arr, notes)
            bands = 1 if arr.ndim == 2 else min(arr.shape[0], arr.shape[-1])
            return Ingested(_png(img), ".png", int(img.shape[1]), int(img.shape[0]), raw,
                            f"TIFF {arr.dtype}, {bands} band(s) (contrast-stretched)", notes)

    try:
        pil = PILImage.open(io.BytesIO(raw))
        fmt = pil.format
        pil.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise IngestError("not a readable image") from exc
    if fmt not in PIL_FORMATS:
        raise IngestError(f"unsupported format {fmt}")

    notes = []
    if getattr(pil, "n_frames", 1) > 1:
        notes.append(f"{pil.n_frames} frames/pages: annotating the first")
        pil.seek(0)
    oriented = ImageOps.exif_transpose(pil) if pil.getexif().get(0x0112, 1) != 1 else pil

    if fmt in WEB_FORMATS and oriented.mode in WEB_MODES and fmt != "MPO":
        if oriented is pil:  # untouched: store the original bytes as they are
            return Ingested(raw, "", pil.width, pil.height, None, f"{fmt} {pil.mode}", notes)
        buf = io.BytesIO()
        oriented.save(buf, format=fmt, quality=95)
        return Ingested(buf.getvalue(), "", oriented.width, oriented.height, None,
                        f"{fmt} {pil.mode} (EXIF rotation applied)", notes)

    # everything else -> 8-bit PNG, original kept
    if oriented.mode in WEB_MODES or oriented.mode == "CMYK" or oriented.mode.startswith(("YCbCr", "LAB", "HSV")):
        img = np.asarray(oriented.convert("RGBA" if "A" in oriented.mode else "RGB"))
        if img.shape[-1] == 4:
            img = img[..., :3]
        info = f"{fmt} {pil.mode} (converted to RGB)"
    else:  # I;16*, I, F and friends: high bit depth -> stretch, do not clip
        arr = np.asarray(oriented)
        img = to_display_rgb(arr, notes)
        info = f"{fmt} {pil.mode} {arr.dtype} (contrast-stretched)"
    return Ingested(_png(img), ".png", int(img.shape[1]), int(img.shape[0]), raw, info, notes)

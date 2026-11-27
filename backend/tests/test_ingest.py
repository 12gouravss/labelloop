"""Any-domain uploads: 16-bit, float, multi-band, CMYK, DICOM, EXIF rotation."""
import io
import json
import zipfile

import numpy as np
import pytest
import tifffile
from app.services.ingest import IngestError, ingest, stretch_to_uint8
from PIL import Image


def tiff_bytes(arr, **kw):
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, **kw)
    return buf.getvalue()


def png_of(res):
    return np.asarray(Image.open(io.BytesIO(res.display)))


def test_stretch_keeps_contrast_of_16bit_data():
    # an X-ray-like image using only 1000..1400 of the 16-bit range would be almost black if cast naively
    a = np.full((50, 60), 1000, np.uint16)
    a[10:40, 10:50] = 1400
    out = stretch_to_uint8(a)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255


def test_16bit_grayscale_tiff_and_png():
    a = np.full((40, 70), 1000, np.uint16)
    a[5:20, 5:30] = 3000
    for raw in (tiff_bytes(a), _png16(a)):
        res = ingest(raw, "xray")
        img = png_of(res)
        assert (res.width, res.height) == (70, 40) and img.shape[:2] == (40, 70)
        assert img.max() == 255 and img.min() == 0  # stretched, not clipped
        assert res.original == raw and res.display_ext == ".png"


def _png16(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def test_float_sar_two_bands_with_nan():
    vv = np.random.default_rng(0).normal(-12, 3, (32, 48)).astype(np.float32)
    vh = vv - 7
    vv[0, 0] = np.nan
    res = ingest(tiff_bytes(np.stack([vv, vh])), "s1.tif")  # channels-first like a GeoTIFF
    img = png_of(res)
    assert img.shape == (32, 48, 3) and "false colour" in "; ".join(res.notes)


def test_multispectral_13_bands():
    a = np.random.default_rng(1).integers(0, 10000, (20, 30, 13), dtype=np.uint16)
    res = ingest(tiff_bytes(a, photometric="minisblack", planarconfig="contig"), "s2.tif")
    assert png_of(res).shape == (20, 30, 3) and "13 bands" in "; ".join(res.notes)


def test_web_jpeg_untouched_and_cmyk_converted():
    buf = io.BytesIO()
    Image.new("RGB", (30, 20), (200, 10, 10)).save(buf, format="JPEG")
    res = ingest(buf.getvalue(), "a.jpg")
    assert res.original is None and res.display == buf.getvalue()
    buf = io.BytesIO()
    Image.new("CMYK", (30, 20), (0, 255, 255, 0)).save(buf, format="JPEG")
    res = ingest(buf.getvalue(), "print.jpg")
    assert res.original is not None and png_of(res).shape == (20, 30, 3)


def test_dicom_ct_with_window_and_monochrome1():
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    def make(photometric, window):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset("x.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Modality, ds.PhotometricInterpretation = "CT", photometric
        ds.Rows, ds.Columns, ds.SamplesPerPixel = 24, 32, 1
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        if window:
            ds.WindowCenter, ds.WindowWidth = 40, 400
        px = np.full((24, 32), 1024, np.uint16)  # 0 HU (water)
        px[4:12, 4:20] = 1024 + 300  # +300 HU (bone-ish)
        ds.PixelData = px.tobytes()
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        return buf.getvalue()

    res = ingest(make("MONOCHROME2", True), "scan.dcm")
    img = png_of(res)
    assert res.source_info.startswith("DICOM CT") and img.shape == (24, 32)
    # window C40/W400 shows -160..240 HU: water (0 HU) is mid-grey, +300 HU is above the window -> white
    assert 90 < img[20, 25] < 140 and img[6, 6] == 255
    res1 = ingest(make("MONOCHROME1", False), "scan1.dcm")
    img1 = png_of(res1)
    assert img1[6, 6] < img1[20, 25]  # MONOCHROME1 is inverted


def test_garbage_is_rejected():
    with pytest.raises(IngestError):
        ingest(b"not an image at all", "x.png")


def test_upload_tiff_keeps_original_and_exports_both(client, project_with_image):
    p, _ = project_with_image
    a = np.full((40, 70), 1000, np.uint16)
    a[5:20, 5:30] = 3000
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("scan.tif", tiff_bytes(a), "image/tiff"))])
    assert r.status_code == 201, r.text
    im = r.json()[0]
    assert im["filename"] == "scan.png" and im["has_original"] and "uint16" in im["source_info"]
    shown = client.get(f"/api/images/{im['id']}/file")
    assert Image.open(io.BytesIO(shown.content)).format == "PNG"
    client.post(f"/api/images/{im['id']}/annotations",
                json={"class_name": "dog", "bbox": [5, 5, 25, 15], "polygon": [[5, 5], [30, 5], [30, 20], [5, 20]]})
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=coco").content))
    names = z.namelist()
    assert "images/scan.png" in names and "originals/scan.tif" in names
    coco = json.loads(z.read("annotations.json"))
    entry = next(i for i in coco["images"] if i["file_name"] == "scan.png")
    assert entry["original_file_name"] == "originals/scan.tif"
    assert tifffile.imread(io.BytesIO(z.read("originals/scan.tif"))).dtype == np.uint16  # untouched

import numpy as np
import pytest

from model_service.app.backends import Click, bbox_of, create_backend, mask_to_polygon


def synthetic_disk(h=240, w=320, cx=160, cy=120, r=50):
    yy, xx = np.mgrid[:h, :w]
    gt = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    img = np.full((h, w, 3), 235, np.uint8)
    img[gt] = (190, 40, 40)
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img, gt


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def test_one_click_segments_a_clean_object():
    img, gt = synthetic_disk()
    seg = create_backend("grabcut")
    assert seg.prepare("k", img) is False
    assert seg.prepare("k", img) is True  # second call hits the cache
    pred = seg.predict("k", [Click(160, 120, 1)], None)
    assert iou(pred.mask, gt) > 0.85
    assert pred.mask.shape == gt.shape


def test_negative_click_removes_region():
    img, gt = synthetic_disk()
    seg = create_backend("grabcut")
    seg.prepare("k", img)
    with_neg = seg.predict("k", [Click(160, 120, 1), Click(200, 120, 0)], None).mask
    assert not with_neg[120, 200]  # a negative click is a hard constraint: the clicked pixel is background
    assert with_neg[120, 160]  # ...and the positive click stays foreground


def test_box_prompt():
    img, gt = synthetic_disk()
    seg = create_backend("grabcut")
    seg.prepare("k", img)
    pred = seg.predict("k", [], (100, 60, 220, 180))
    assert iou(pred.mask, gt) > 0.85


def test_no_prompt_gives_empty_mask():
    img, _ = synthetic_disk()
    seg = create_backend("grabcut")
    seg.prepare("k", img)
    assert not seg.predict("k", [], None).mask.any()


def test_polygon_roundtrip_and_bbox():
    _, gt = synthetic_disk()
    poly = mask_to_polygon(gt)
    assert len(poly) >= 8
    xs = [p[0] for p in poly]
    assert min(xs) == pytest.approx(110, abs=2) and max(xs) == pytest.approx(210, abs=2)
    assert bbox_of(gt) == [110.0, 70.0, 101.0, 101.0]


def test_unknown_backend():
    with pytest.raises(ValueError):
        create_backend("nope")


def test_mask_to_polygons_is_exact_on_small_and_split_objects():
    from pycocotools import mask as mu

    from model_service.app.backends import mask_to_polygons

    h, w = 60, 60
    yy, xx = np.mgrid[:h, :w]
    small_disk = (yy - 30) ** 2 + (xx - 30) ** 2 <= 36  # 113 px
    two_pieces = np.zeros((h, w), bool)
    two_pieces[5:15, 5:15] = True
    two_pieces[30:50, 30:50] = True
    speck = two_pieces.copy()
    speck[55, 2] = True  # 1 px of noise must be dropped
    for m, n_polys in ((small_disk, 1), (two_pieces, 2), (speck, 2)):
        polys = mask_to_polygons(m)
        assert len(polys) == n_polys
        flat = [[c for x, y in p for c in (x, y)] for p in polys]
        back = mu.decode(mu.merge(mu.frPyObjects(flat, h, w))).astype(bool)
        ref = two_pieces if m is speck else m
        assert (back & ref).sum() / (back | ref).sum() > 0.99

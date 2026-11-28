import numpy as np

from model_service.app.assist.scoring import (
    blend,
    box_coverage,
    box_iou,
    crop_box,
    few_shot_probs,
    nms,
    owl_boxes_to_pixels,
    zero_shot_probs,
)


def unit(*v):
    v = np.array(v, np.float32)
    return v / np.linalg.norm(v)


def test_zero_shot_prefers_closest_label():
    text = np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])
    p = zero_shot_probs(unit(0.1, 0.9, 0.1), text)
    assert p.argmax() == 1 and abs(p.sum() - 1) < 1e-9


def test_few_shot_only_scores_labels_with_examples():
    ex = np.stack([unit(1, 0, 0), unit(0.9, 0.1, 0), unit(0, 1, 0)])
    probs, have = few_shot_probs(unit(0.95, 0.05, 0), ex, ["a", "a", "b"], ["a", "b", "c"])
    assert list(have) == [True, True, False] and probs[0] > probs[1] and probs[2] == 0


def test_blend_weight_grows_with_examples_and_keeps_unlabelled_classes():
    zs = np.array([0.2, 0.3, 0.5])  # zero-shot likes "c", which has no exemplars
    fs = np.array([0.9, 0.1, 0.0])
    have = np.array([True, True, False])
    few, a_few = blend(zs, fs, have, n_exemplars=2)
    many, a_many = blend(zs, fs, have, n_exemplars=100)
    assert a_many > a_few > 0
    assert many[0] > few[0] > zs[0]  # more examples -> trust the user's examples more
    assert abs(many[2] - zs[2] / zs.sum()) < 1e-9  # "c" keeps its zero-shot share
    same, a = blend(zs, fs, np.array([True, False, False]), 50)  # one labelled class is not enough evidence
    assert a == 0 and np.allclose(same, zs)


def test_box_helpers():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 5, 15, 15], [0, 0, 10, 10], [20, 20, 30, 30]])
    iou = box_iou(a, b)[0]
    assert np.isclose(iou[0], 25 / 175) and iou[1] == 1 and iou[2] == 0
    assert np.isclose(box_coverage(np.array([[0, 0, 4, 4]]), a)[0, 0], 1.0)
    keep = nms(np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]]), np.array([0.9, 0.8, 0.7]))
    assert keep == [0, 2]


def test_owl_boxes_use_the_square_padding():
    # 200 x 100 image is padded to 200 x 200; a box centred at (0.5, 0.25) of the square is centred at (100, 50) px
    px = owl_boxes_to_pixels(np.array([[0.5, 0.25, 0.1, 0.1]]), width=200, height=100)[0]
    assert np.allclose(px, [90, 40, 110, 60])


def test_crop_box_has_context_and_stays_inside():
    x1, y1, x2, y2 = crop_box([10, 10, 30, 20], width=40, height=40)
    assert x1 <= 10 and y1 <= 10 and x2 >= 30 and y2 >= 20 and x2 <= 40 and y2 <= 40

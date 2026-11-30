import numpy as np

from model_service.app.assist.calibration import calibrate, predict


def make(n_per=12, d=16, noise=0.05, seed=0, n_labels=3):
    """Clustered 'image embeddings': one cluster per label, objects spread over images."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_labels, d))
    x, y, g = [], [], []
    for lab in range(n_labels):
        for i in range(n_per):
            x.append(centres[lab] + noise * rng.normal(size=d) * np.linalg.norm(centres[lab]))
            y.append(f"L{lab}")
            g.append(i)  # object i of every label lives in image i
    return np.array(x), y, g, centres


def norm(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def test_good_names_are_trusted():
    x, y, g, c = make()
    cal = calibrate(x, y, g, norm(c), ["L0", "L1", "L2"], scale=50)
    assert cal.accuracy["names"] == 1.0 and cal.auto_threshold is not None


def test_meaningless_names_switch_to_the_users_examples():
    x, y, g, c = make()
    text = norm(np.random.default_rng(9).normal(size=c.shape))  # names say nothing about the look
    cal = calibrate(x, y, g, text, ["L0", "L1", "L2"], scale=50)
    assert cal.accuracy["names"] < 0.7 and cal.method == "examples" and cal.accuracy["examples"] == 1.0
    assert cal.auto_threshold is not None
    assert predict(cal, x[5], text, 50).argmax() == 0  # learned from the examples, not the names


def test_misleading_names_are_detected():
    x, y, g, c = make()
    swapped = norm(c[[1, 2, 0]])  # every name describes another label
    cal = calibrate(x, y, g, swapped, ["L0", "L1", "L2"], scale=50)
    assert cal.accuracy["names"] == 0.0 and cal.method in ("examples", "blend") and cal.accuracy[cal.method] > 0.9


def test_hard_labels_are_never_set_automatically():
    x, y, g, c = make(noise=3.0)  # labels overlap heavily: even the user's examples cannot separate them
    cal = calibrate(x, y, g, norm(np.random.default_rng(1).normal(size=c.shape)), ["L0", "L1", "L2"], scale=50)
    assert cal.auto_threshold is None and "unsure" in cal.reason


def test_too_few_labels_means_learning_first():
    x, y, g, c = make(n_per=2)
    cal = calibrate(x[:4], y[:4], g[:4], norm(c), ["L0", "L1", "L2"], scale=50)
    assert cal.auto_threshold is None and cal.reason.startswith("learning") and cal.probe is None
    one = calibrate(x, y, g, norm(c), ["L0"], scale=50)
    assert one.auto_threshold == 0.0


def test_few_lucky_checks_are_not_enough():
    from model_service.app.assist.calibration import wilson_lower

    assert wilson_lower(8, 8) < 0.9 < wilson_lower(30, 30)  # 8 of 8 right is weak evidence; 30 of 30 is not
    assert abs(wilson_lower(50, 100) - 0.436) < 0.01


def test_separate_backbone_for_examples():
    x, y, g, c = make()
    names_emb = np.random.default_rng(3).normal(size=x.shape)  # the names model sees nothing useful...
    cal = calibrate(x, y, g, norm(c), ["L0", "L1", "L2"], scale=50, ex_name_emb=names_emb)
    assert cal.accuracy["examples"] == 1.0 and cal.accuracy["names"] < 0.7  # ...the examples backbone does
    p = predict(cal, x[0], norm(c), 50, img_name_emb=names_emb[0])
    assert p.argmax() == 0

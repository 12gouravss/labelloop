import numpy as np

from eval.learning_curve import curve


class FakeEmbedder:
    scale = 10.0

    def text(self, labels):
        return np.eye(len(labels), 8)


def test_curve_reports_names_and_learning_from_examples():
    rng = np.random.default_rng(0)
    labels = ["a", "b"]
    # objects of label a point along axis 2, b along axis 3: the label names (axes 0, 1) do not help,
    # but the user's examples do - the curve should rise with K
    emb, y, groups = [], [], []
    for img in range(12):
        for lab, axis in (("a", 2), ("b", 3)):
            v = rng.normal(0, 0.05, 8)
            v[axis] += 1
            emb.append(v / np.linalg.norm(v))
            y.append(lab)
            groups.append(img)
    out = curve(FakeEmbedder(), np.array(emb), y, groups, labels, [0, 1, 5], seed=0)
    assert out["objects"] == 24 and out["images"] == 12 and out["fewest_objects_per_label"] == 12
    assert set(out["k"]) == {"0", "1", "5"}
    assert out["k"]["5"]["top1"] > out["k"]["0"]["top1"]

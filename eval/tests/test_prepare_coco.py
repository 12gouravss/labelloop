from eval.prepare_coco_subset import license_ok, select_subset


def make_coco():
    cats = [{"id": 1, "name": "dog"}, {"id": 2, "name": "cat"}, {"id": 3, "name": "person"}]
    lic = [
        {"id": 1, "name": "Attribution-NonCommercial-ShareAlike License"},
        {"id": 4, "name": "Attribution License"},
        {"id": 6, "name": "Attribution-NoDerivs License"},
        {"id": 7, "name": "No known copyright restrictions"},
    ]
    images, anns, aid = [], [], 1

    def add(image_id, license_id, cat, area=5000.0, crowd=0):
        nonlocal aid
        if not any(i["id"] == image_id for i in images):
            images.append({"id": image_id, "file_name": f"{image_id}.jpg", "license": license_id,
                           "coco_url": f"http://x/{image_id}.jpg"})
        anns.append({"id": aid, "image_id": image_id, "category_id": cat, "area": area, "iscrowd": crowd,
                     "segmentation": [[0, 0, 10, 0, 10, 10]]})
        aid += 1

    add(1, 4, 1)  # ok dog
    add(2, 1, 1)  # NonCommercial -> excluded
    add(3, 6, 2)  # NoDerivs -> excluded
    add(4, 7, 2)  # ok cat
    add(5, 4, 1, crowd=1)  # crowd of a chosen class -> excluded
    add(6, 4, 1, area=10.0)  # too small -> no usable instance
    add(7, 4, 3)  # only a class we did not ask for
    add(8, 4, 1)
    add(8, 4, 3)  # extra class in the same image must not leak into the subset
    return {"licenses": lic, "categories": cats, "images": images, "annotations": anns}


def test_license_rule():
    assert license_ok("Attribution License") and license_ok("No known copyright restrictions")
    assert not license_ok("Attribution-NonCommercial License") and not license_ok("Attribution-NoDerivs License")


def test_selection_filters_and_is_deterministic():
    coco = make_coco()
    s = select_subset(coco, ["dog", "cat"], n=10, seed=0, min_area=1000)
    assert sorted(im["id"] for im in s["images"]) == [1, 4, 8]
    assert {a["category_id"] for a in s["annotations"]} <= {1, 2}  # person annotation of image 8 is dropped
    assert [c["name"] for c in s["categories"]] == ["dog", "cat"]
    assert select_subset(coco, ["dog", "cat"], 10, seed=0, min_area=1000) == s


def test_n_limit_and_class_balance():
    s = select_subset(make_coco(), ["dog", "cat"], n=2, seed=0, min_area=1000)
    cats = {a["category_id"] for a in s["annotations"]}
    assert len(s["images"]) == 2 and cats == {1, 2}  # round-robin picked one dog image and one cat image


def test_unknown_class():
    import pytest

    with pytest.raises(ValueError):
        select_subset(make_coco(), ["unicorn"], 5)

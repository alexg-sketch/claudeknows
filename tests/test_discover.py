import json

import numpy as np
from PIL import Image

from claudeknows import discover as d


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_vocabulary_has_household_names_without_duplicates():
    names = d.vocabulary(extra=["Mug", "Accordion", "mug"])
    assert "mug" in names and "water bottle" in names and "accordion" in names
    assert len(names) == len(set(names))
    assert not any(n.startswith("#") for n in names)


def test_open_images_names_failure_returns_empty():
    assert d.open_images_names(url="http://127.0.0.1:9/none.csv", timeout=1, log=lambda *_: None) == []


def test_filter_boxes_drops_too_big_small_stretched_and_merges_overlaps():
    found = [
        (0.9, (0.1, 0.1, 0.3, 0.3)),     # good
        (0.8, (0.11, 0.1, 0.31, 0.3)),   # overlaps the first: merged away
        (0.7, (0.0, 0.0, 1.0, 0.9)),     # wall-sized
        (0.7, (0.5, 0.5, 0.51, 0.51)),   # tiny
        (0.7, (0.0, 0.5, 0.9, 0.55)),    # stretched 18:1
        (0.05, (0.6, 0.6, 0.8, 0.8)),    # not object-like
        (0.6, (0.6, 0.6, 0.8, 0.8)),     # good
    ]
    kept = d.filter_boxes(found)
    assert [k[1] for k in kept] == [(0.1, 0.1, 0.3, 0.3), (0.6, 0.6, 0.8, 0.8)]


def test_grouping_joins_similar_across_photos_but_never_within_one_photo():
    s = [{"photo": "a", "score": 0.9}, {"photo": "b", "score": 0.8},
         {"photo": "a", "score": 0.7}, {"photo": "c", "score": 0.6}]
    mug, also_mug, lamp = unit([1, 0, 0]), unit([0.99, 0.05, 0]), unit([0, 1, 0])
    vecs = [mug, also_mug, mug, lamp]  # #2 looks like a mug but is in the same photo as #0
    groups = sorted(sorted(g) for g in d.group_sightings(s, vecs, same=0.9))
    assert groups == [[0, 1], [2], [3]]


def test_guess_names_ranks_closest_name_first():
    names = ["mug", "lamp", "shoe"]
    name_vecs = np.stack([unit([1, 0, 0]), unit([0, 1, 0]), unit([0, 0, 1])])
    g = d.guess_names(np.stack([unit([0.2, 1, 0])]), name_vecs, names, k=2)
    assert g[0][0][0] == "lamp" and g[0][1][0] == "mug"
    assert 50 < g[0][0][1] <= 100


def _walk(tmp_path):
    photos = []
    for i in range(3):
        im = Image.new("RGB", (120, 80), "white")
        im.paste((200, 0, 0), (10, 10, 40, 40))     # "mug" in every photo
        if i == 0:
            im.paste((0, 0, 200), (70, 40, 100, 70))  # "shoe" in one photo
        p = tmp_path / f"walk__f{i:04d}.jpg"
        im.save(p)
        photos.append(p)
    return photos


def _fakes():
    def find(image):
        boxes = [(0.9, (10 / 120, 10 / 80, 40 / 120, 40 / 80)),
                 (0.95, (0.0, 0.0, 1.0, 1.0))]  # whole photo: filtered out
        if image.getpixel((85, 55))[0] < 100:
            boxes.append((0.8, (70 / 120, 40 / 80, 100 / 120, 70 / 80)))
        return boxes

    def embed_images(crops):  # red crop -> "mug" direction, blue -> "shoe"
        return np.stack([unit([1, 0, 0]) if np.asarray(c)[..., 0].mean() > np.asarray(c)[..., 2].mean()
                         else unit([0, 0, 1]) for c in crops])

    names = ["mug", "wall", "shoe"]
    vecs = {d.PROMPT.format("mug"): unit([1, 0, 0]), d.PROMPT.format("wall"): unit([0, 1, 0]),
            d.PROMPT.format("shoe"): unit([0, 0, 1])}

    def embed_texts(texts):
        return np.stack([vecs[t] for t in texts])

    return find, embed_images, embed_texts, names


def test_discover_and_report_end_to_end(tmp_path):
    photos = _walk(tmp_path)
    find, embed_images, embed_texts, names = _fakes()
    objects = d.discover(photos, find, embed_images, embed_texts, names, log=lambda *_: None)
    assert [o["guesses"][0][0] for o in objects] == ["mug", "shoe"]  # most seen first
    assert objects[0]["seen_in"] == 3 and objects[1]["seen_in"] == 1
    assert objects[1]["known_as"] == "shoes" and objects[0]["known_as"] is None
    html_path = d.save_report(objects, tmp_path / "out", walk="test walk")
    page = html_path.read_text()
    assert page.count("class='card") == 2 and "data:image/jpeg;base64," in page
    saved = json.loads((tmp_path / "out" / "objects.json").read_text())
    assert saved[0]["seen_in"] == 3 and "_crop" not in saved[0]
    assert "mug" in d.summary_lines(objects)[0]


def test_background_guesses_go_last(tmp_path):
    photos = _walk(tmp_path)
    find, _, embed_texts, names = _fakes()
    objects = d.discover(photos, find, lambda crops: np.stack([unit([0, 1, 0])] * len(crops)),
                         embed_texts, names, log=lambda *_: None)
    assert all(o["background"] for o in objects)
    assert d.summary_lines(objects) == []


def test_photo_list_thins_long_walks(tmp_path):
    for i in range(10):
        Image.new("RGB", (8, 8)).save(tmp_path / f"f{i:02d}.jpg")
    assert len(d.photo_list(tmp_path, max_photos=4)) == 4
    assert len(d.photo_list(tmp_path)) == 10

import io
import json

import numpy as np
from PIL import Image

from claudeknows import daily, discover, library
from claudeknows.memory import IGNORE, ObjectMemory


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------ library (phase 2)
NAMES_CSV = "LabelName,DisplayName\n/m/mug,Mug\n/m/lamp,Lamp\n/m/face,Human face\n"
BOXES_CSV = ("ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
             "img1,x,/m/mug,1,0.1,0.6,0.1,0.6,0,0,0,0,0\n"
             "img1,x,/m/mug,1,0.6,0.9,0.6,0.9,0,0,0,0,0\n"   # same photo: only one kept
             "img2,x,/m/mug,1,0.1,0.6,0.1,0.6,0,0,0,0,0\n"
             "img3,x,/m/mug,1,0.1,0.11,0.1,0.11,0,0,0,0,0\n"  # tiny
             "img4,x,/m/mug,1,0.1,0.6,0.1,0.6,0,0,1,0,0\n"    # group of mugs
             "img5,x,/m/lamp,1,0.2,0.8,0.0,1.0,0,0,0,0,0\n"
             "img6,x,/m/face,1,0.2,0.8,0.0,1.0,0,0,0,0,0\n")  # skipped name


def test_pick_boxes_keeps_one_clear_box_per_photo():
    names = library.class_names(io.StringIO(NAMES_CSV))
    assert names["/m/mug"] == "mug"
    picks = library.pick_boxes(io.StringIO(BOXES_CSV), names)
    assert sorted(i for i, _ in picks["mug"]) == ["img1", "img2"]
    assert list(picks) == ["lamp", "mug"]


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_opener(url):
    if url == library.NAMES_URL:
        return FakeResp(NAMES_CSV.encode())
    if url == library.BOXES_URL:
        return FakeResp(BOXES_CSV.encode())
    if "img2" in url:
        raise OSError("404")
    colour = (200, 0, 0) if "img1" in url else (0, 0, 200)
    buf = io.BytesIO()
    Image.new("RGB", (100, 80), colour).save(buf, "JPEG")
    return FakeResp(buf.getvalue())


def fake_embed(crops):
    return np.stack([unit([1, 0, 0]) if np.asarray(c)[..., 0].mean() > 100 else unit([0, 0, 1]) for c in crops])


def test_build_save_load_and_match(tmp_path):
    lib = library.build_library(tmp_path / "lib.npz", fake_embed, opener=fake_opener, workers=2,
                                log=lambda *_: None)
    assert sorted(lib["labels"]) == ["lamp", "mug"]  # img2 failed to download
    back = library.load_library(tmp_path / "lib.npz")
    assert back["labels"] == lib["labels"] and back["thumbs"] == lib["thumbs"]
    Image.open(io.BytesIO(back["thumbs"][0])).verify()
    (guess, near), = library.photo_match(np.stack([unit([0.9, 0, 0.1])]), back, k=2)
    assert guess[0][0] == "mug" and back["labels"][near[0]] == "mug"
    assert "Open Images" in library.credits(back)


def test_combine_merges_both_opinions():
    merged, agree = library.combine([("mug", 60), ("cup", 30)], [("mug", 80), ("vase", 20)])
    assert merged[0] == ("mug", 70.0) and agree
    merged, agree = library.combine([("cup", 60)], [("mug", 80)])
    assert merged[0][0] == "mug" and not agree


# ------------------------------------------------------------------ memory (phase 3)
def test_memory_recognises_named_and_ignored_things_and_survives_reload(tmp_path):
    mem = ObjectMemory(tmp_path)
    assert mem.recognise(unit([1, 0, 0])) == (None, 0.0)
    mem.add("Blue_Lamp", unit([1, 0, 0]), [{"frame": "f.jpg", "box": [0, 0, 1, 1], "walk": "w"}], day="2026-12-01")
    mem.ignore(unit([0, 1, 0]))
    mem.save()
    mem = ObjectMemory(tmp_path)
    assert mem.recognise(unit([0.99, 0.05, 0]))[0] == "blue lamp"
    assert mem.recognise(unit([0, 1, 0.01]))[0] == IGNORE
    assert mem.recognise(unit([0, 0, 1]))[0] is None
    assert mem.counts() == {"blue lamp": (1, 1)}


# ------------------------------------------------------------------ daily cycle (phase 3)
def _objects(tmp_path, vecs):
    photo = tmp_path / "walk__f0001.jpg"
    Image.new("RGB", (64, 48), "white").save(photo)
    out = []
    for i, v in enumerate(vecs):
        s = {"photo": str(photo), "box": [0.1, 0.1, 0.5, 0.5], "score": 0.9}
        out.append({"id": i + 1, "seen_in": 5 - i, "guesses": [("mug", 50.0), ("cup", 30.0), ("vase", 5.0)],
                    "known_as": None, "background": False, "best": s, "sightings": [s],
                    "_crop": Image.new("RGB", (20, 20)), "_vec": unit(v)})
    return out


def test_process_answer_and_next_day_recognition(tmp_path):
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    objs = _objects(tmp_path, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    stats = daily.process_objects(objs, mem, store, "walk1", day="2026-12-12", per_day=2, log=lambda *_: None)
    assert stats["asked"] == 2 and stats["dropped"] == 1
    qs = daily.load_questions(store)
    assert [q["seen_in"] for q in qs] == [5, 4]  # most-seen first
    assert (store / qs[0]["sightings"][0]["frame"]).exists()
    assert daily.question_text(qs[0]) == "Is this a mug?"
    assert daily.answer(store, qs[0]["id"], "yes", "mug") == "saved as mug"
    assert daily.answer(store, qs[1]["id"], "not_a_thing") == "won't ask about this again"
    assert daily.load_questions(store) == []
    assert daily.guess_accuracy(store) == (1, 1)
    # next day: the (already checked, task 39) mug is counted without a question, the ignored thing is skipped
    mem = ObjectMemory(store)
    mem.data["things"]["mug"]["checks"] = {"right": 2, "wrong": 0}
    stats = daily.process_objects(_objects(tmp_path, [[1, 0, 0], [0, 1, 0]]), mem, store, "walk2",
                                  day="2026-12-13", log=lambda *_: None)
    assert stats == {"recognised": 1, "ignored": 1, "asked": 0, "checks": 0, "dropped": 0, "already_asked": 0,
                     "filled_in": 0}
    assert ObjectMemory(store).counts()["mug"] == (2, 2)


def test_close_but_not_sure_asks_is_this_your(tmp_path):
    store = tmp_path / "s"
    mem = ObjectMemory(store)
    mem.add("lamp", unit([1, 0, 0]), day="2026-12-01")
    daily.process_objects(_objects(tmp_path, [[1, 0.5, 0]]), mem, store, "w", log=lambda *_: None)
    q, = daily.load_questions(store)
    assert daily.question_text(q) == "Is this your lamp?" and q["guesses"][0] == "lamp"


def test_skip_three_times_drops_question(tmp_path):
    store = tmp_path / "s"
    daily.process_objects(_objects(tmp_path, [[1, 0, 0]]), ObjectMemory(store), store, "w", log=lambda *_: None)
    qid = daily.load_questions(store)[0]["id"]
    for _ in range(3):
        daily.answer(store, qid, "skip")
    assert daily.load_questions(store) == []


def test_new_footage_lists_walks_and_robot_folders_once(tmp_path):
    walks, robot, store = tmp_path / "walks", tmp_path / "robot", tmp_path / "store"
    walks.mkdir()
    (walks / "IMG_1.MOV").write_bytes(b"x")
    (walks / "notes.txt").write_text("x")
    (robot / "2026-12-12").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(robot / "2026-12-12" / "a.jpg")
    store.mkdir()
    found = daily.new_footage(walks, robot, store)
    assert sorted(f["kind"] for f in found) == ["photos", "video"]
    daily.mark_processed(store, found[0]["key"])
    assert len(daily.new_footage(walks, robot, store)) == 1


def test_discover_with_library_merges_guesses(tmp_path):
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (60, 60), (200, 0, 0)).save(photo)
    lib = {"vecs": np.stack([unit([1, 0, 0]), unit([0, 0, 1])]), "labels": ["mug", "shoe"],
           "image_ids": ["a", "b"], "thumbs": [b"", b""]}
    objs = discover.discover([photo], lambda im: [(0.9, (0.1, 0.1, 0.6, 0.6))], fake_embed,
                             lambda t: np.stack([unit([0.6, 0.8, 0]), unit([0, 1, 0])]), ["cup", "wall"],
                             library=lib, log=lambda *_: None)
    o, = objs
    assert o["photo_guesses"][0][0] == "mug" and o["name_guesses"][0][0] == "cup"
    assert {n for n, _ in o["guesses"]} >= {"mug", "cup"}
    json.dumps([{k: v for k, v in o.items() if not k.startswith("_")}])  # report-safe


def test_numpy_numbers_from_the_finder_save_fine(tmp_path):
    """Real OWLv2 boxes arrive as numpy float32: report, questions and memory must still save."""
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (60, 60), (200, 0, 0)).save(photo)
    box = tuple(np.float32(v) for v in (0.1, 0.1, 0.6, 0.6))
    objs = discover.discover([photo], lambda im: [(np.float32(0.9), box)], fake_embed,
                             lambda t: np.stack([unit([1, 0, 0])] * len(t)), ["mug"], log=lambda *_: None)
    discover.save_report(objs, tmp_path / "out")
    assert json.loads((tmp_path / "out" / "objects.json").read_text())[0]["best"]["box"]
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    daily.process_objects(objs, mem, store, "w", log=lambda *_: None)
    q, = daily.load_questions(store)
    daily.answer(store, q["id"], "yes", "mug")
    mem.add("cup", unit([0, 1, 0]), [{"frame": "f.jpg", "box": list(box), "walk": "w"}])
    mem.save()
    assert ObjectMemory(store).counts()["cup"] == (1, 1)


def test_phone_quiz_file_and_phone_answers(tmp_path):
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    objs = _objects(tmp_path, [[1, 0, 0], [0, 1, 0]])
    objs[0]["matches"] = [0]
    daily.process_objects(objs, mem, store, "walk1", log=lambda *_: None)
    lib = {"thumbs": [b"\xff\xd8fakejpeg"], "labels": ["mug"], "vecs": None, "image_ids": ["x"]}
    path = daily.write_phone_quiz(store, lib)
    quiz = json.loads(path.read_text())
    q1, q2 = quiz["questions"]
    assert q1["text"] == "Is this a mug?" and q1["web"] == [f"{q1['id']}_web0.jpg"]
    for name in [q1["object"], q1["where"], *q1["web"]]:
        assert (store / "questions" / name).exists()
    # the page saves one small file per answer; the next run applies them all, once
    (store / f"{daily.ANSWERS_PREFIX}x_{q1['id']}.json").write_text(json.dumps([{"id": q1["id"], "kind": "name", "name": "Tea Cup"}]))
    (store / f"{daily.ANSWERS_PREFIX}x_{q2['id']}.json").write_text(json.dumps({"answers": [{"id": q2["id"], "kind": "dont_care"}]}))
    assert daily.apply_phone_answers(store, log=lambda *_: None) == 2
    assert daily.load_questions(store) == []
    assert ObjectMemory(store).counts() == {"tea cup": (1, 1)}
    assert daily.apply_phone_answers(store, log=lambda *_: None) == 0
    assert len(list(store.glob("*.applied"))) == 2


def test_question_ids_are_never_reused(tmp_path):
    store = tmp_path / "s"
    daily.process_objects(_objects(tmp_path, [[1, 0, 0]]), ObjectMemory(store), store, "w1", log=lambda *_: None)
    first = daily.load_questions(store)[0]["id"]
    daily.answer(store, first, "dont_care")
    daily.process_objects(_objects(tmp_path, [[0, 1, 0]]), ObjectMemory(store), store, "w2", log=lambda *_: None)
    assert daily.load_questions(store)[0]["id"] == first + 1


def test_close_up_keeps_surroundings_and_is_phone_sized():
    im = Image.new("RGB", (960, 540), "white")
    box = [0.50, 0.50, 0.53, 0.55]  # a small thing: ~29 x 27 pixels
    close = discover.close_view(im, box, side=720)
    assert max(close.size) == 720
    # the red box is drawn, and the region is much wider than the thing itself
    px = np.asarray(close)
    red = (px[..., 0] > 200) & (px[..., 1] < 100)
    ys, xs = np.nonzero(red)
    assert red.any() and (xs.max() - xs.min()) < close.size[0] / 2


def test_looking_again_at_a_walk_asks_only_new_things(tmp_path):
    store = tmp_path / "s"
    store.mkdir()
    daily.mark_processed(store, "walk:IMG_5361.MOV:123")
    daily.mark_processed(store, "walk:IMG_9999.MOV:5")
    assert daily.look_again(store, ["IMG_5361"]) == 1
    assert json.loads((store / "processed.json").read_text())["done"] == ["walk:IMG_9999.MOV:5"]
    objs = _objects(tmp_path, [[1, 0, 0], [0, 1, 0]])
    daily.process_objects(objs, ObjectMemory(store), store, "IMG_5361", log=lambda *_: None)
    again = _objects(tmp_path, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    stats = daily.process_objects(again, ObjectMemory(store), store, "IMG_5361", log=lambda *_: None)
    assert stats["already_asked"] == 2 and stats["asked"] == 1
    assert len(daily.load_questions(store)) == 3


def test_old_small_question_pictures_are_remade_for_the_phone(tmp_path):
    store = tmp_path / "store"
    daily.process_objects(_objects(tmp_path, [[1, 0, 0]]), ObjectMemory(store), store, "w", log=lambda *_: None)
    q = daily.load_questions(store)[0]
    obj = store / "questions" / f"{q['id']}_object.jpg"
    Image.new("RGB", (160, 160)).save(obj)  # what an older run saved
    daily.write_phone_quiz(store)
    with Image.open(obj) as im:
        assert max(im.size) == daily.PHONE_SIDE

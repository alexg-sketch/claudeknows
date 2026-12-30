"""Task 49: box every named thing in the photos grow.py trains on, and count each photo once."""
import json

import numpy as np
import pytest
from PIL import Image

from claudeknows import daily, grow
from claudeknows.memory import ObjectMemory, unique_sightings

QUIET = {"log": lambda *_: None}
DIM = 16
BOXES = [[0.05, 0.05, 0.25, 0.25], [0.4, 0.4, 0.6, 0.6], [0.7, 0.1, 0.9, 0.3]]


def axis(i):
    return np.eye(DIM, dtype=np.float32)[i]


def photos(tmp_path, n=20, name="walk"):
    out = []
    for k in range(n):
        p = tmp_path / f"{name}__f{k:04d}.jpg"
        if not p.exists():
            Image.new("RGB", (64, 48), "white").save(p)
        out.append(str(p))
    return out


def thing_obj(i, paths, offset):
    """Object i seen in `paths`, best photos first starting at `offset` (so each has its own best 8)."""
    order = paths[offset:] + paths[:offset]
    sights = [{"photo": p, "box": BOXES[i], "score": 0.9 - 0.01 * r} for r, p in enumerate(order)]
    return {"id": i + 1, "seen_in": len(order), "guesses": [("cup", 50.0)], "background": False,
            "best": sights[0], "sightings": sights, "_vec": axis(i)}


def walk(tmp_path, name="walk", visible=None):
    paths = photos(tmp_path, name=name)
    visible = visible or {}
    return [thing_obj(i, visible.get(i, paths), 6 * i) for i in range(3)]


def named_memory(tmp_path, names=("mug", "lamp", "book"), monkeypatch=None):
    mem = ObjectMemory(tmp_path / "store")
    for i, n in enumerate(names):
        mem.add(n, axis(i), day="2026-11-01")
        mem.data["things"][n]["checks"] = {"right": 2, "wrong": 0}  # counted without asking
    return mem


@pytest.fixture(autouse=True)
def no_random_checks(monkeypatch):
    monkeypatch.setattr(daily, "CHECK_SHARE", 0.0)


def run(mem, objects, unit, day):
    return daily.process_objects(objects, mem, mem.folder, unit, day=day, **QUIET)


def boxes_per_frame(mem):
    frames = grow.build_frames(mem.data["things"], mem.folder, ["mug", "lamp", "book"])
    return {p: sorted(c for c, _ in f["boxes"]) for p, f in frames.items()}


def test_every_kept_photo_has_every_named_thing(tmp_path):
    mem = named_memory(tmp_path)
    stats = run(mem, walk(tmp_path), "walk", "2026-12-02")
    assert stats["recognised"] == 3 and stats["filled_in"] > 0
    per_frame = boxes_per_frame(mem)
    assert len(per_frame) > 8  # the three best-8 lists differ
    assert all(names == ["book", "lamp", "mug"] for names in per_frame.values())
    assert mem.counts() == {"book": (8, 1), "lamp": (8, 1), "mug": (8, 1)}
    # nothing extra copied: only the photos of the normal sightings are in Drive
    kept = {s["frame"] for t in mem.data["things"].values() for s in t["sightings"] if not s.get("also")}
    assert {str(p.relative_to(mem.folder)) for p in (mem.folder / "frames" / "walk").iterdir()} == kept
    # the normal sightings come first, so the quiz picture is one of the object's own best
    for t in mem.data["things"].values():
        rows = [s for s in t["sightings"] if s.get("frame")]
        flags = [bool(s.get("also")) for s in rows]
        assert flags == sorted(flags)


def test_looking_again_counts_each_photo_once(tmp_path):
    mem = named_memory(tmp_path)
    run(mem, walk(tmp_path), "walk", "2026-12-02")
    before = boxes_per_frame(mem)
    run(mem, walk(tmp_path), "walk", "2026-12-05")  # the same walk, looked at again
    assert mem.counts() == {"book": (8, 1), "lamp": (8, 1), "mug": (8, 1)}
    assert boxes_per_frame(mem) == before  # no box twice
    stats = {}
    grow.build_frames(mem.data["things"], mem.folder, ["mug", "lamp", "book"], stats)
    assert stats["repeats"] > 0 and stats["boxes"] == sum(map(len, before.values()))


def test_two_walks_count_twice(tmp_path):
    mem = named_memory(tmp_path)
    run(mem, walk(tmp_path, "walk1"), "walk1", "2026-12-02")
    run(mem, walk(tmp_path, "walk2"), "walk2", "2026-12-03")
    assert mem.counts() == {"book": (16, 2), "lamp": (16, 2), "mug": (16, 2)}


def test_no_box_where_the_thing_is_not_seen(tmp_path):
    mem = named_memory(tmp_path)
    paths = photos(tmp_path)
    run(mem, walk(tmp_path, visible={2: paths[10:]}), "walk", "2026-12-02")  # the book only in the second half
    for p, names in boxes_per_frame(mem).items():
        k = int(p.rsplit("f", 1)[1][:4])
        assert ("book" in names) == (k >= 10)


def test_two_of_a_kind_in_one_photo_are_both_kept():
    thing = {"sightings": [
        {"frame": "a.jpg", "box": [0.0, 0.0, 0.2, 0.2], "day": "d1"},
        {"frame": "a.jpg", "box": [0.5, 0.5, 0.7, 0.7], "day": "d1"},                    # a second mug
        {"frame": "a.jpg", "box": [0.0, 0.0, 0.2, 0.201], "day": "d2"},                   # the first one again
        {"frame": "b.jpg", "box": [0.5, 0.5, 0.7, 0.7], "day": "d2", "also": True},
        {"frame": "b.jpg", "box": [0.5, 0.5, 0.7, 0.7], "day": "d3"},                    # normal wins over also
    ]}
    rows = unique_sightings(thing)
    assert [(r["frame"], r["day"], bool(r.get("also"))) for r in rows] == [
        ("a.jpg", "d1", False), ("a.jpg", "d1", False), ("b.jpg", "d3", False)]


@pytest.mark.parametrize("kind, stored", [("yes", True), ("not_a_thing", False)])
def test_open_questions_carry_their_filled_in_boxes(tmp_path, kind, stored):
    mem = ObjectMemory(tmp_path / "store")
    run(mem, walk(tmp_path), "walk", "2026-12-02")  # three new things: three questions
    qs = daily.load_questions(mem.folder)
    assert len(qs) == 3
    for q in qs:
        assert not q["sightings"][0].get("also") and sum(not s.get("also") for s in q["sightings"]) == 8
        assert any(s.get("also") for s in q["sightings"])
    q = qs[0]
    daily.answer(mem.folder, q["id"], kind, "mug" if stored else None, mem=mem)
    if stored:
        t = mem.data["things"]["mug"]
        assert len(t["sightings"]) == len(q["sightings"]) and any(s.get("also") for s in t["sightings"])
        assert mem.counts()["mug"] == (8, 1)
    else:
        assert mem.names() == []


def test_old_memory_without_also_loads(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    rows = [{"frame": f"f{k}.jpg", "box": [0, 0, 1, 1], "walk": "w", "day": "2026-11-01"} for k in range(3)]
    (store / "memory.json").write_text(json.dumps(
        {"things": {"mug": {"sightings": rows + rows[:2], "days": ["2026-11-01", "2026-11-02"],
                            "added": "2026-11-01"}}, "ignored": 0}))
    mem = ObjectMemory(store)
    assert mem.counts() == {"mug": (3, 1)}  # the two repeats stored before task 49 are ignored
    stats = {}
    assert len(grow.build_frames(mem.data["things"], store, ["mug"], stats)) == 3
    assert stats == {"boxes": 3, "filled_in": 0, "repeats": 2}

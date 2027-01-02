"""Task 39: count a sighting without asking only when the best match is clear, and check enough of them."""
import json

import numpy as np
import pytest
from PIL import Image

from claudeknows import daily, grow
from claudeknows.memory import IGNORE, MAX_VIEWS, ObjectMemory

QUIET = {"log": lambda *_: None}
DIM = 80


def axis(i):
    return np.eye(DIM, dtype=np.float32)[i]


def view(*sims):
    """A unit vector with these similarities to axis(0), axis(1), ... (the rest goes to the last axis)."""
    v = np.zeros(DIM, dtype=np.float32)
    v[:len(sims)] = sims
    v[-1] = np.sqrt(max(0.0, 1 - float(v @ v)))
    return v


def objs(tmp_path, vecs, photos=1, name="walk__f"):
    out = []
    for i, v in enumerate(vecs):
        sights = []
        for k in range(photos):
            p = tmp_path / f"{name}{k:04d}.jpg"
            if not p.exists():
                Image.new("RGB", (64, 48), "white").save(p)
            sights.append({"photo": str(p), "box": [0.1, 0.1, 0.5, 0.5], "score": 0.9})
        out.append({"id": i + 1, "seen_in": 50 - i, "guesses": [("cup", 50.0), ("vase", 5.0)], "background": False,
                    "best": sights[0], "sightings": sights, "_vec": v})
    return out


def checked(mem, name, right=2, wrong=0):
    mem.data["things"][name]["checks"] = {"right": right, "wrong": wrong}


def quiet_share(monkeypatch, share=0.0):
    monkeypatch.setattr(daily, "CHECK_SHARE", share)


def memory_with(tmp_path, *names):
    mem = ObjectMemory(tmp_path / "store")
    for i, n in enumerate(names):
        mem.ignore(axis(i)) if n == IGNORE else mem.add(n, axis(i), day="2026-12-01")
    return mem


def run(mem, objects, unit="w1", **kw):
    return daily.process_objects(objects, mem, mem.folder, unit, day="2026-12-02", **QUIET, **kw)


# ------------------------------------------------------------------ clear winner
def two_close(tmp_path, first, second, a, b):
    """Memory with one view of `first` and one of `second`, and a new view at similarity a and b to them."""
    # x = new view; u and w have exactly the wanted similarity to it
    x = axis(0)
    u = a * axis(0) + np.sqrt(1 - a * a) * axis(1)
    w = b * axis(0) + np.sqrt(1 - b * b) * axis(2)
    mem = ObjectMemory(tmp_path / "store")
    for n, v in ((first, u), (second, w)):
        if n == IGNORE:
            mem.ignore(v)
        else:
            mem.add(n, v, day="2026-12-01")
            checked(mem, n)
    return mem, x


@pytest.mark.parametrize("a, b, what", [(0.93, 0.92, "ask"), (0.95, 0.80, "count"), (0.90, 0.50, "ask"),
                                        (0.80, 0.50, "new")])
def test_two_named_things(tmp_path, a, b, what):
    mem, x = two_close(tmp_path, "mug", "bowl", a, b)
    got = daily.match(mem, x)
    assert got[0] == what and got[2] == pytest.approx(a, abs=1e-3) and got[3] == pytest.approx(a - b, abs=1e-3)


@pytest.mark.parametrize("ignored, mug, what", [(0.95, 0.93, "ask"), (0.95, 0.86, "ignore"), (0.86, 0.84, "ignore"),
                                                (0.94, 0.96, "ask")])
def test_ignored_thing_must_win_clearly_too(tmp_path, ignored, mug, what):
    mem, x = two_close(tmp_path, IGNORE, "mug", ignored, mug)
    got = daily.match(mem, x)
    assert got[0] == what and got[1] == ("mug" if what == "ask" else None)
    assert mem.look_alikes(times=1) == []  # the ignore list is not a second name


def test_empty_memory_and_ranked(tmp_path):
    mem = ObjectMemory(tmp_path / "store")
    assert mem.ranked(axis(0)) == [] and daily.match(mem, axis(0)) == ("new", None, 0.0, 1.0)
    mem.add("mug", np.stack([axis(0), view(0.9)]))
    mem.ignore(axis(1))
    assert mem.ranked(axis(0)) == [("mug", 1.0), (IGNORE, 0.0)]


# ------------------------------------------------------------------ checks
def test_first_two_are_asked_then_about_one_in_ten(tmp_path):
    mem = memory_with(tmp_path, "mug")
    for i in (1, 2):
        assert run(mem, objs(tmp_path, [axis(0)]), f"walk{i}")["checks"] == 1
        q, = daily.load_questions(mem.folder)
        assert q["audit"] and daily.question_text(q) == "Is this your mug?" and q["guesses"][0] == "mug"
        daily.answer(mem.folder, q["id"], "yes", "mug", mem=mem)
    assert mem.checks("mug") == (2, 0)
    due = [daily.check_due(mem, "mug", f"walk{i}") for i in range(1000)]
    assert 60 <= sum(due) <= 140
    assert due == [daily.check_due(mem, "mug", f"walk{i}") for i in range(1000)]
    checked(mem, "mug", 3, 1)
    assert all(daily.check_due(mem, "mug", f"walk{i}") for i in range(50))  # 25% wrong: keep asking


def test_waiting_checks_count_and_the_same_walk_is_not_stored_twice(tmp_path, monkeypatch):
    quiet_share(monkeypatch)
    mem = memory_with(tmp_path, "mug")
    assert [run(mem, objs(tmp_path, [axis(0)]), f"walk{i}")["checks"] for i in range(4)] == [1, 1, 0, 0]
    before = mem.counts()
    again = run(mem, objs(tmp_path, [axis(0)]), "walk0")  # looked at again while its check is open
    assert again["already_asked"] == 1 and again["recognised"] == 0 and mem.counts() == before


def test_yes_stores_the_photos_once_and_nothing_is_stored_before(tmp_path):
    mem = memory_with(tmp_path, "mug")
    run(mem, objs(tmp_path, [axis(0)], photos=8))
    q, = daily.load_questions(mem.folder)
    assert mem.counts()["mug"][0] == 0
    assert daily.answer(mem.folder, q["id"], "skip", mem=mem) == "skipped"
    assert mem.counts()["mug"][0] == 0 and mem.checks() == (0, 0)
    daily.answer(mem.folder, q["id"], "yes", "mug", mem=mem)
    back = ObjectMemory(mem.folder)
    assert back.counts()["mug"][0] == 8 and back.checks("mug") == (1, 0)
    assert not any(s.get("auto") for s in back.data["things"]["mug"]["sightings"])


@pytest.mark.parametrize("kind, name", [("yes", "cup"), ("name", "cup"), ("not_a_thing", None), ("dont_care", None)])
def test_any_other_answer_is_a_wrong_check_for_the_asked_thing(tmp_path, kind, name):
    mem = memory_with(tmp_path, "mug")
    run(mem, objs(tmp_path, [axis(0)], photos=3))
    q, = daily.load_questions(mem.folder)
    daily.answer(mem.folder, q["id"], kind, name, mem=mem)
    assert mem.checks("mug") == (0, 1) and mem.counts()["mug"][0] == 0
    if name:
        assert mem.counts()["cup"][0] == 3 and mem.checks("cup") == (0, 0)


def test_limits_order_and_no_room(tmp_path):
    names = [f"thing{i}" for i in range(8)]
    mem = memory_with(tmp_path, *names)
    for i, n in enumerate(names):  # thing7 has the most photos
        mem.data["things"][n]["sightings"] = [{"frame": f"f{k}.jpg", "box": [0, 0, 1, 1], "day": "2026-12-01"}
                                              for k in range(i)]  # different photos: repeats count once (task 49)
    vecs = [axis(i) for i in range(8)] + [axis(20 + i) for i in range(45)]
    stats = run(mem, objs(tmp_path, vecs), in_detector=["thing7"])
    qs = daily.load_questions(mem.folder)
    assert stats["checks"] == daily.CHECKS_PER_RUN and stats["asked"] == len(qs) == 40
    assert stats["recognised"] == 3 and stats["dropped"] == 45 - 35
    assert [q["maybe_known"] for q in qs[:5]] == ["thing6", "thing5", "thing4", "thing3", "thing2"]
    assert not any(q.get("audit") for q in qs[5:])
    # a full question list: counted as before, marked, and the check stays due
    stats = run(mem, objs(tmp_path, [axis(0)]), "w2")
    assert stats["checks"] == 0 and stats["recognised"] == 1
    s = mem.data["things"]["thing0"]["sightings"][-1]
    assert s["auto"] and s["sim"] == 1.0 and s["margin"] == 1.0
    assert daily.check_due(mem, "thing0", "w3")


def test_checks_do_not_go_to_qwen(tmp_path):
    mem = memory_with(tmp_path, "mug")
    seen = []
    run(mem, objs(tmp_path, [axis(0), axis(5)]), qwen=lambda items: seen.extend(items) or [None] * len(items))
    assert len(seen) == 1 and len(daily.load_questions(mem.folder)) == 2


# ------------------------------------------------------------------ the grow gate
@pytest.mark.parametrize("right, wrong, ok", [(0, 0, False), (1, 0, False), (2, 0, True), (1, 1, False), (4, 1, True)])
def test_grow_waits_for_checks(tmp_path, right, wrong, ok):
    mem = memory_with(tmp_path, "mug", "lamp", "keys")
    for n in ("mug", "keys"):
        mem.data["things"][n]["sightings"] = [{"frame": "f.jpg", "box": [0, 0, 1, 1], "day": "d", "auto": True}] * 24
    mem.data["things"]["lamp"]["sightings"] = [{"frame": "f.jpg", "box": [0, 0, 1, 1], "day": "d"}] * 30
    if right + wrong:
        checked(mem, "mug", right, wrong)
    assert list(grow.held_back(mem)) == ([] if ok else ["mug"])  # answered-only and original objects never wait
    assert grow.held_back(mem, have=["mug"]) == {}


def test_grow_does_not_train_on_an_unchecked_thing(tmp_path, monkeypatch):
    from claudeknows.detector import build_detector
    monkeypatch.setattr(grow, "READY_SIGHTINGS", 2)
    models = tmp_path / "models"
    models.mkdir()
    grow.save_checkpoint(build_detector(3, pretrained=False, min_size=64, max_size=96), models / "detector.pt",
                         ["water_bottle", "keys", "shoes"])
    mem = memory_with(tmp_path, "mug")
    for day in ("2026-12-02", "2026-12-03"):
        mem.add("mug", axis(0), [{"frame": f"{day}.jpg", "box": [0, 0, 1, 1], "walk": "w", "auto": True}], day=day)
    lines = []
    assert grow.grow(mem, mem.folder, models, device="cpu", log=lines.append) == {"trained": False, "ready": []}
    assert "mug: waiting" in lines[0] and "0 of the 2 checks" in lines[0]


def test_detector_names_reads_the_last_promoted_version(tmp_path):
    assert daily.detector_names(tmp_path) == []
    (tmp_path / "my_things").mkdir()
    (tmp_path / "my_things" / "versions.json").write_text(json.dumps(
        [{"promoted": True, "classes": ["keys", "mug"]}, {"promoted": False, "classes": ["keys", "mug", "lamp"]}]))
    assert daily.detector_names(tmp_path) == ["keys", "mug"]


# ------------------------------------------------------------------ two names for one thing
def test_look_alikes_are_reported_and_merging_stops_the_questions(tmp_path, monkeypatch):
    quiet_share(monkeypatch)
    mem, x = two_close(tmp_path, "coffee mug", "mug", 0.95, 0.94)
    for i in range(3):
        assert mem.look_alikes() == []
        assert run(mem, objs(tmp_path, [x]), f"w{i}")["recognised"] == 0
    assert mem.look_alikes() == [("coffee mug", "mug")]
    q = daily.load_questions(mem.folder)[0]
    assert mem.set_same({"Coffee_Mug": "mug"}) == ["coffee mug"]
    mem.save()
    mem = ObjectMemory(mem.folder)
    assert mem.names() == ["mug"] and set(mem.owners) == {"mug"} and mem.look_alikes(1) == []
    assert mem.checks("mug") == (4, 0)
    assert run(mem, objs(tmp_path, [x]), "w9")["recognised"] == 1
    # the old name keeps working, in open questions and when typed
    assert daily.answer(mem.folder, q["id"], "yes", "coffee mug", mem=mem) == "saved as mug"
    assert mem.names() == ["mug"]


def test_merge_keeps_everything_and_the_view_limit(tmp_path):
    mem = ObjectMemory(tmp_path / "store")
    s = [{"frame": f"f{k}.jpg", "box": [0, 0, 1, 1], "walk": "w"} for k in range(3)]
    mem.add("a", np.stack([axis(0)] * 40), s[:1], day="2026-12-03")
    mem.add("b", np.stack([axis(1)] * 40), s[1:], day="2026-12-01")
    assert mem.merge("a", "b") and not mem.merge("a", "b") and not mem.merge("b", "b")
    assert mem.counts() == {"b": (3, 2)} and mem.data["things"]["b"]["days"] == ["2026-12-01", "2026-12-03"]
    assert len(mem.owners) == len(mem.vecs) == MAX_VIEWS
    assert mem.merge("b", "new name") and mem.names() == ["new name"]


def test_same_thing_chains_and_circles(tmp_path):
    mem = memory_with(tmp_path, "a", "b", "c")
    mem.set_same({"a": "b", "b": "c"})
    assert mem.names() == ["c"] and mem.resolve("a") == "c"
    mem = ObjectMemory(tmp_path / "other")
    mem.set_same({"a": "b", "b": "a"})
    assert mem.resolve("a") == "b" and mem.resolve("b") == "b"
    mem.set_same({})  # the next run, with SAME_THING back to {}
    assert mem.resolve("a") == "b" and mem.resolve("b") == "b"


def test_same_thing_lasts_after_the_setting_is_empty_again(tmp_path):
    mem = memory_with(tmp_path, "coffee mug", "mug")
    assert mem.set_same({"coffee mug": "mug"}) == ["coffee mug"]
    mem.save()
    mem = ObjectMemory(mem.folder)
    assert mem.set_same({}) == [] and mem.resolve("coffee mug") == "mug"
    mem.set_same({"coffee mug": "cup"})  # already joined: keeps its first join
    assert mem.resolve("coffee mug") == "mug"
    mem.set_same({"mug": "cup"})  # later joins follow on
    assert mem.resolve("coffee mug") == "cup" and mem.names() == ["cup"]


# ------------------------------------------------------------------ log and old files
def test_first_guess_score_leaves_out_memory_questions(tmp_path):
    mem = memory_with(tmp_path, "mug")
    run(mem, objs(tmp_path, [axis(0), axis(5)]))
    for q in daily.load_questions(mem.folder):
        daily.answer(mem.folder, q["id"], "yes", q["guesses"][0], mem=mem)
    rows = [json.loads(l) for l in (mem.folder / "answers.jsonl").read_text().splitlines()]
    assert rows[0]["maybe_known"] == "mug" and rows[0]["audit"] and rows[0]["sim"] == 1.0 and "margin" in rows[0]
    assert "maybe_known" not in rows[1] and "audit" not in rows[1]
    assert daily.guess_accuracy(mem.folder) == (1, 1)


def test_files_from_before_this_task_still_work(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    s = {"frame": "f.jpg", "box": [0, 0, 1, 1], "walk": "w", "day": "2026-12-01"}
    (store / "memory.json").write_text(json.dumps(
        {"things": {"mug": {"sightings": [s] * 30, "days": ["2026-12-01"], "added": "2026-12-01"}}, "ignored": 0}))
    np.savez_compressed(store / "vecs.npz", vecs=axis(0)[None].astype(np.float16), owners=np.array(["mug"]))
    (store / "questions.json").write_text(json.dumps(
        [{"id": 7, "day": "2026-12-01", "walk": "w", "seen_in": 1, "guesses": ["mug"], "maybe_known": "mug",
          "sightings": [s], "vec": axis(0).tolist(), "skips": 0}]))
    mem = ObjectMemory(store)
    assert mem.checks() == (0, 0) and mem.look_alikes() == [] and grow.held_back(mem) == {}
    assert daily.answer(store, 7, "yes", "mug", mem=mem) == "saved as mug"
    assert mem.checks() == (0, 0)  # not a check: it was asked because it was unsure
    assert run(mem, objs(tmp_path, [axis(0)]))["checks"] == 1

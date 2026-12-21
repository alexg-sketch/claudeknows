import json

import numpy as np
from PIL import Image

from claudeknows import daily, language
from claudeknows.memory import ObjectMemory

CANDS = [("thermos", 40.0), ("water bottle", 30.0), ("vase", 10.0), ("lamp", 5.0), ("mug", 4.0)]


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_parse_reply_keeps_only_listed_names():
    r = language.parse_reply('Sure! {"best": "Water Bottle", "why": "on the desk", '
                             '"question": "Is this your water bottle on the desk?"}', CANDS)
    assert r == {"best": "water bottle", "why": "on the desk", "question": "Is this your water bottle on the desk?"}
    assert language.parse_reply('{"best": "spaceship", "question": "Is this a spaceship?"}', CANDS) is None
    assert language.parse_reply("no json here", CANDS) is None
    assert language.parse_reply('{"best": "vase", "question": broken', CANDS) is None


def test_bad_question_falls_back_to_plain_wording():
    # question about a different thing than "best", or no question mark
    assert language.parse_reply('{"best": "vase", "question": "Is this a mug?"}', CANDS)["question"] == "Is this a vase?"
    assert language.parse_reply('{"best": "vase", "question": "A vase"}', CANDS)["question"] == "Is this a vase?"


def test_describe_and_messages():
    best = {"photo": "p.jpg", "box": [0.0, 0.0, 0.2, 0.2], "score": 0.9}
    a = {"guesses": CANDS, "seen_in": 4, "best": best, "background": False}
    b = {"guesses": [("laptop", 60.0)], "background": False}
    wall = {"guesses": [("wall", 90.0)], "background": True}
    item = language.describe(a, [a, b, wall], known=["keys"])
    assert item["nearby"] == ["laptop"] and item["known"] == ["keys"]
    assert item["where"] == "left, near the top, medium-sized in the photo"
    text = language.messages(item)[1]["content"]
    assert "- thermos (40%)" in text and "laptop" in text and "keys" in text


def test_ask_compares_models_and_survives_failures():
    def good(convs):
        return ['{"best": "water bottle", "why": "x", "question": "Is this a water bottle?"}'] * len(convs)

    def broken(convs):
        raise RuntimeError("out of memory")

    items = [{"candidates": CANDS, "seen_in": 1, "where": "", "nearby": [], "known": []}] * 3
    out = language.ask({"mine": good, "orig": broken}, items, log=lambda *_: None, choose=True)
    assert [o["best"] for o in out] == ["water bottle"] * 3
    assert out[0]["picks"] == {"mine": "water bottle"}
    # main model gives nothing usable, the other one still records its pick
    out = language.ask({"mine": broken, "orig": good}, items, main="mine", log=lambda *_: None, choose=True)
    assert out[0] == {"picks": {"orig": "water bottle"}}


def test_wording_only_keeps_guessers_name_and_records_qwen_pick():
    calls = []

    def model(convs):
        calls.append(convs)
        if "Possible names" in convs[0][1]["content"]:  # the pick prompt
            return ['{"best": "water bottle", "why": "x", "question": "Is this a water bottle?"}'] * len(convs)
        return ['{"question": "Is this the thermos on your desk?"}'] * len(convs)  # the wording prompt

    items = [{"candidates": CANDS, "seen_in": 1, "where": "", "nearby": ["desk"], "known": []}] * 2
    out = language.ask({"mine": model}, items, log=lambda *_: None)
    assert [o["best"] for o in out] == ["thermos", "thermos"]
    assert out[0]["question"] == "Is this the thermos on your desk?" and out[0]["why"] == ""
    assert out[0]["picks"] == {"mine": "water bottle"} and len(calls) == 2
    # a wording reply about the wrong thing falls back to the usual wording
    assert language.parse_wording('{"question": "Is this a vase?"}', "thermos") == "Is this a thermos?"
    # when Qwen already picked the guesser's name, its question is used with no second call
    calls.clear()
    agree = lambda convs: ['{"best": "thermos", "why": "y", "question": "Your thermos?"}'] * len(convs)
    out = language.ask({"mine": agree}, items, log=lambda *_: None)
    assert out[0]["best"] == "thermos" and out[0]["question"] == "Your thermos?" and out[0]["why"] == "y"


def _objects(tmp_path):
    photo = tmp_path / "walk__f0001.jpg"
    Image.new("RGB", (64, 48), "white").save(photo)
    s = {"photo": str(photo), "box": [0.1, 0.1, 0.5, 0.5], "score": 0.9}
    return [{"id": 1, "seen_in": 3, "guesses": CANDS, "known_as": None, "background": False,
             "best": s, "sightings": [s], "_crop": None, "_vec": unit([1, 0, 0])}]


def test_daily_uses_qwen_pick_and_logs_both_for_comparison(tmp_path):
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    seen = []

    def qwen(items):
        seen.extend(items)
        return [{"best": "water bottle", "why": "on a desk", "question": "Is this your water bottle?",
                 "picks": {"mine": "water bottle", "orig": "vase"}} for _ in items]

    daily.process_objects(_objects(tmp_path), mem, store, "w", log=lambda *_: None, qwen=qwen)
    q, = daily.load_questions(store)
    assert len(seen) == 1 and len(seen[0]["candidates"]) == 5
    assert q["guesses"] == ["water bottle", "thermos", "vase"] and q["percent"] == [30.0, 40.0, 10.0]
    assert daily.question_text(q) == "Is this your water bottle?"
    assert q["picks"] == {"plain": "thermos", "mine": "water bottle", "orig": "vase"}
    quiz = json.loads(daily.write_phone_quiz(store).read_text())
    assert quiz["questions"][0]["why"] == "on a desk"
    daily.answer(store, q["id"], "yes", "water bottle")
    assert daily.pick_accuracy(store) == {"plain": (0, 1), "mine": (1, 1), "orig": (0, 1)}
    assert daily.guess_accuracy(store) == (1, 1)


def test_daily_without_usable_qwen_reply_keeps_plain_guess(tmp_path):
    store = tmp_path / "store"
    daily.process_objects(_objects(tmp_path), ObjectMemory(store), store, "w", log=lambda *_: None,
                          qwen=lambda items: [None for _ in items])
    q, = daily.load_questions(store)
    assert q["guesses"][0] == "thermos" and daily.question_text(q) == "Is this a thermos?"
    assert "picks" not in q


def test_quiz_marks_qwen_pick_and_memory_questions(tmp_path):
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    daily.process_objects(_objects(tmp_path), mem, store, "w", log=lambda *_: None,
                          qwen=lambda items: [{"best": "vase", "why": "on a shelf", "question": "Is this a vase?",
                                               "picks": {"mine": "vase"}} for _ in items])
    q, = daily.load_questions(store)
    assert q["picked_by"] == "qwen" and daily.picked_by(q) == "qwen"
    assert q["guesses"] == ["vase", "thermos", "water bottle"] and daily.shown_percent(q) == [10.0, 40.0, 30.0]
    shown, = json.loads(daily.write_phone_quiz(store).read_text())["questions"]
    assert shown["picked_by"] == "qwen" and shown["why"] == "on a shelf"


def test_is_this_your_question_percents_line_up_with_names(tmp_path):
    store = tmp_path / "store"
    mem = ObjectMemory(store)
    mem.add("lamp", unit([1, 0, 0]), day="2026-12-01")
    objs = _objects(tmp_path)
    objs[0]["_vec"] = unit([1, 0.5, 0])  # close to the lamp, not sure enough to count without asking
    daily.process_objects(objs, mem, store, "w", log=lambda *_: None)
    q, = daily.load_questions(store)
    assert q["guesses"] == ["lamp", "thermos", "water bottle"]
    assert daily.shown_percent(q) == [5.0, 40.0, 30.0] and daily.picked_by(q) == "memory"  # lamp was 4th at 5%
    # a question saved before the fix: its percents were not lined up, so none are shown
    old = {k: v for k, v in q.items() if k != "pct_aligned"}
    assert daily.shown_percent(old) == []


def test_plain_question_is_the_guessers(tmp_path):
    store = tmp_path / "store"
    daily.process_objects(_objects(tmp_path), ObjectMemory(store), store, "w", log=lambda *_: None)
    q, = daily.load_questions(store)
    assert daily.picked_by(q) == "guesser" and daily.shown_percent(q) == [40.0, 30.0, 10.0]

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
    out = language.ask({"mine": good, "orig": broken}, items, log=lambda *_: None)
    assert [o["best"] for o in out] == ["water bottle"] * 3
    assert out[0]["picks"] == {"mine": "water bottle"}
    # main model gives nothing usable, the other one still records its pick
    out = language.ask({"mine": broken, "orig": good}, items, main="mine", log=lambda *_: None)
    assert out[0] == {"picks": {"orig": "water bottle"}}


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

"""Task 40: comparing SigLIP with DINOv2 on the named things (report only)."""
import json

import numpy as np
import pytest
from PIL import Image

from claudeknows import daily, fingerprints as fp
from claudeknows.memory import ObjectMemory

BOX = (0.25, 0.25, 0.75, 0.75)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def photo(store, walk, name, colour=(200, 30, 30)):
    f = store / "frames" / walk / f"{name}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), colour).save(f)
    return str(f.relative_to(store))


def see(mem, name, walk, frames, day="2026-12-01", **extra):
    mem.add(name, unit([1, 0, 0]), [{"frame": f, "box": list(BOX), "walk": walk, **extra} for f in frames], day=day)


def item(name, walk, siglip, dino=None):
    return {"name": name, "walk": walk, "vecs": {"siglip": unit(siglip), "dino": unit(siglip if dino is None else dino)}}


class Embed:
    """Colour of the cut-out as its fingerprint; counts what it was asked to do."""
    def __init__(self, mix=False):
        self.mix, self.loads, self.crops, self.sizes = mix, 0, 0, set()

    def load(self):
        self.loads += 1
        return self

    def __call__(self, crops):
        self.crops += len(crops)
        self.sizes |= {c.size for c in crops}
        rows = [np.asarray(c, dtype=np.float32).mean(axis=(0, 1)) + 1 for c in crops]
        return np.stack([unit([1, 1, 1] if self.mix else r) for r in rows])


def test_views_one_item_per_thing_per_walk(tmp_path):
    mem = ObjectMemory(tmp_path)
    frames = [photo(tmp_path, "w1", f"f{i}") for i in range(12)]
    see(mem, "mug", "w1", frames)
    before = fp.views(mem, tmp_path)
    assert [(i["name"], i["walk"], len(i["views"])) for i in before] == [("mug", "w1", fp.MAX_VIEWS)]
    see(mem, "mug", "w1", frames, day="2026-12-09")  # the walk looked at again
    assert fp.views(mem, tmp_path) == before
    see(mem, "mug", "w2", [photo(tmp_path, "w2", "a")], also=True)  # filled-in boxes only
    see(mem, "mug", "w3", ["frames/w3/gone.png"])
    assert fp.views(mem, tmp_path) == before
    see(mem, "mug", "w4", [photo(tmp_path, "w4", "a"), "frames/w4/gone.png"])
    assert [(i["walk"], len(i["views"])) for i in fp.views(mem, tmp_path)] == [("w1", 8), ("w4", 1)]


def test_only_other_walks_count():
    r = fp.compare([item("mug", "w1", [1, 0, 0]), item("lamp", "w1", [0, 1, 0]), item("lamp", "w2", [0, 1, 0])])
    assert (r["total"], r["names"]) == (2, 1)  # the mug was seen in one walk only
    assert r["right"] == {"siglip": 2, "dino": 2, "both": 2}
    # the nearest item overall is in the same walk: it is not looked at, for better or worse
    r = fp.compare([item("mug", "w1", [1, 0, 0]), item("cup", "w1", [1, 0, 0]),
                    item("mug", "w2", [1, 0.5, 0]), item("box", "w2", [0, 0, 1])])
    assert r["right"]["siglip"] == 2
    assert fp.compare([])["total"] == fp.compare([item("a", "w", [1, 0])])["total"] == 0


def test_dino_separating_two_names_gives_the_expected_counts():
    # SigLIP: each mug is closest to the other walk's cup, and the other way round
    items = [item("mug", "w1", [1, 0.0, 0], [1, 0, 0]), item("cup", "w1", [0, 1, 0], [0, 1, 0]),
             item("mug", "w2", [0, 1, 0.1], [1, 0, 0]), item("cup", "w2", [1, 0, 0.1], [0, 1, 0])]
    r = fp.compare(items)
    assert r["right"]["siglip"] == 0 and r["right"]["dino"] == 4
    assert r["dino"] == {"only_siglip": 0, "only_it": 4, "p": 0.125}


def test_sign_test():
    assert fp.sign_test(0, 6) == fp.sign_test(6, 0) == pytest.approx(0.03125)
    assert fp.sign_test(0, 5) == pytest.approx(0.0625)
    assert fp.sign_test(0, 0) == fp.sign_test(3, 3) == 1.0


def result(total=60, names=12, dino=(0, 0), both=(0, 0)):
    def part(x):
        return {"only_siglip": x[0], "only_it": x[1], "p": fp.sign_test(*x)}
    return {"total": total, "names": names, "right": {"siglip": 40, "dino": 41, "both": 42},
            "dino": part(dino), "both": part(both)}


def test_the_line_only_claims_a_difference_when_it_is_clear():
    assert "not enough yet (49 of 50" in fp.summary_line(result(total=49, dino=(0, 20)))
    assert "not enough yet" in fp.summary_line(result(names=9, dino=(0, 20)))
    line = fp.summary_line(result(dino=(0, 5)))
    assert "SigLIP 40 of 60, DINOv2 41 of 60, both 42 of 60: too close to call" in line
    assert fp.summary_line(result(dino=(0, 6))).endswith(": DINOv2 looks better than SigLIP")
    assert fp.summary_line(result(dino=(6, 0))).endswith(": DINOv2 looks worse than SigLIP")
    assert fp.summary_line(result(both=(0, 6))).endswith(": both together look better than SigLIP")


def named_things(store, n=3, walks=("w1", "w2")):
    mem = ObjectMemory(store)
    for i in range(n):
        for w in walks:
            see(mem, f"thing {i}", w, [photo(store, w, f"t{i}_{k}", (250 if i == 0 else 20, 20 + 80 * i, 90)) for k in range(2)])
    return mem


def test_vectors_are_cached_and_a_broken_cache_is_rebuilt(tmp_path):
    items = fp.views(named_things(tmp_path), tmp_path)
    a, b = Embed(), Embed()
    got, n = fp.add_vectors(items, tmp_path, {"siglip": a.load, "dino": b.load})
    assert n == 24 and a.crops == b.crops == 12 and len(got) == 6
    assert a.sizes == {(48, 36)} and b.sizes == {(40, 30)}  # SigLIP sees 10% around the box, DINOv2 none
    again, n = fp.add_vectors(items, tmp_path, {"siglip": a.load, "dino": b.load})
    assert n == 0 and a.loads == b.loads == 1  # not even loaded
    for x, y in zip(got, again):
        assert np.allclose(x["vecs"]["dino"], y["vecs"]["dino"], atol=1e-3)
    assert not list(tmp_path.glob("*.tmp*"))
    whole = (tmp_path / fp.CACHE).read_bytes()
    for broken in (b"not a zip", whole[:len(whole) // 2]):
        (tmp_path / fp.CACHE).write_bytes(broken)
        assert fp.add_vectors(items, tmp_path, {"siglip": a.load, "dino": b.load})[1] == 24


def test_cache_keeps_models_with_different_vector_lengths(tmp_path):
    cache = {"a|f|1": np.ones(3), "b|f|1": np.zeros(5), "a|g|1": np.arange(3.0)}
    fp.save_cache(tmp_path / "c.npz", cache)
    back = fp.load_cache(tmp_path / "c.npz")
    assert back.keys() == cache.keys() and all(np.allclose(back[k], cache[k]) for k in cache)


def test_unreadable_photo_is_left_out(tmp_path):
    mem = named_things(tmp_path, n=1)
    (tmp_path / "frames/w1/t0_0.png").write_bytes(b"broken")
    (tmp_path / "frames/w2/t0_0.png").write_bytes(b"broken")
    (tmp_path / "frames/w2/t0_1.png").write_bytes(b"broken")
    got, n = fp.add_vectors(fp.views(mem, tmp_path), tmp_path, {"siglip": Embed().load, "dino": Embed().load})
    assert n == 2 and [i["walk"] for i in got] == ["w1"]


def test_report_logs_one_line_and_never_stops_the_run(tmp_path, monkeypatch):
    mem, lines, dino = named_things(tmp_path), [], Embed()
    memory_before = (tmp_path / "memory.json").exists()
    assert fp.report(mem, tmp_path, Embed(mix=True), dino.load, log=lines.append) is None
    assert "not enough yet (6 of 50" in lines[0] and dino.loads == 0  # DINOv2 is not even downloaded
    monkeypatch.setattr(fp, "MIN_ITEMS", 6)
    monkeypatch.setattr(fp, "MIN_NAMES", 3)
    r = fp.report(mem, tmp_path, Embed(mix=True), dino.load, log=lines.append)
    assert r["right"]["dino"] == 6 and r["right"]["siglip"] == 2  # all alike to "SigLIP": always the first one
    assert lines[1].startswith("Recognising your things in another walk: SigLIP 2 of 6, DINOv2 6 of 6")
    assert (tmp_path / "memory.json").exists() == memory_before
    (tmp_path / fp.CACHE).unlink()

    def no_internet():
        raise OSError("no internet")
    assert fp.report(mem, tmp_path, Embed(), no_internet, log=lines.append) is None
    assert "Could not compare" in lines[2] and "no internet" in lines[2] and len(lines) == 3


def test_answers_keep_their_photos_even_for_ignored_things(tmp_path):
    frame = photo(tmp_path, "w1", "a")
    s = [{"frame": frame, "box": list(BOX), "walk": "w1"}, {"frame": frame, "box": [0, 0, 0.1, 0.1], "walk": "w1", "also": True}]
    q = {"id": 1, "day": "2026-12-01", "walk": "w1", "seen_in": 2, "guesses": ["mug"], "sightings": s,
         "vec": [1.0, 0.0], "skips": 0}
    old = {"id": 0, "kind": "yes", "name": "mug", "guesses": ["mug"], "time": "2026-11-30 08:00"}
    (tmp_path / "answers.jsonl").write_text(json.dumps(old) + "\n")
    daily.save_questions(tmp_path, [q])
    daily.answer(tmp_path, 1, "dont_care")
    row = json.loads((tmp_path / "answers.jsonl").read_text().splitlines()[1])
    assert row["walk"] == "w1" and "vec" not in row
    assert row["sightings"] == [{"frame": frame, "box": list(BOX)},
                                {"frame": frame, "box": [0, 0, 0.1, 0.1], "also": True}]
    assert daily.guess_accuracy(tmp_path) == (1, 1)  # old rows still load


def test_notebook_runs_the_comparison_after_the_questions_are_saved():
    from pathlib import Path
    nb = json.loads((Path(__file__).parents[1] / "notebooks/daily_discovery.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "COMPARE_FINGERPRINTS = True" in code
    assert code.index("daily.write_phone_quiz(") < code.index("fingerprints.report(mem, STORE, embed_images, discover.dino_model)")

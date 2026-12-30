"""Task 37: grow runs practise on the original photos again, and unsure originals are painted, not background."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from claudeknows import grow, loop
from claudeknows.detection_data import DetectionDataset, scan_detection
from claudeknows.detector import build_detector
from claudeknows.memory import ObjectMemory

BOX = (0.25, 0.25, 0.5, 0.75)
FOLDERS = {"water_bottle": 12, "keys": 5, "shoes": 12}


def _noise(path, seed, size=(80, 60)):
    path.parent.mkdir(parents=True, exist_ok=True)
    px = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(px).save(path, quality=95)


@pytest.fixture
def models(tmp_path):
    """A models folder with a saved training set (task 29d) of tiny generated photos."""
    root, seed = tmp_path / "built", 0
    for folder, n in FOLDERS.items():
        entries = {}
        for i in range(n):
            seed += 1
            _noise(root / "web" / folder / f"{folder}{i}.jpg", seed)
            entries[f"{folder}{i}.jpg"] = {"boxes": [{"label": folder, "box": list(BOX)}], "by": "openimages"}
        (root / "web" / folder / "boxes.json").write_text(json.dumps(entries))
    loop.write_snapshot(root, tmp_path / "models" / loop.SNAPSHOT_SUBDIR, {}, [])
    return tmp_path / "models"


def _has(samples, name):
    return sum(any(c == name for c, _ in b) for _, b in samples)


def test_pick_replay_keys_first_real_boxes_same_for_same_seed(models, tmp_path):
    photos = grow.original_photos(models, root=tmp_path / "r", log=lambda *_: None)
    keys = sum(s.folder == "keys" for s in photos)
    a = grow.pick_replay(photos, 6)
    assert len(a) == 6 and a == grow.pick_replay(photos[::-1], 6) and a != grow.pick_replay(photos, 6, seed=1)
    assert a[0][1] == [("keys", BOX)]
    assert [_has(a, o) for o in grow.REPLAY_ORDER] == [2, 2, 2]  # a small run still gets every object
    more = grow.pick_replay(photos, 3 * keys + 4)
    assert _has(more, "keys") == keys and len(more) == 3 * keys + 4  # keys used up, others fill the rest
    assert len(grow.pick_replay(photos, 10_000)) == len(photos)


def test_original_photos_leave_out_test_split_and_gold_and_keep_the_snapshot(models, tmp_path):
    snap = models / loop.SNAPSHOT_SUBDIR
    before = {f.name: f.read_bytes() for f in snap.iterdir()}
    photos = grow.original_photos(models, root=tmp_path / "r", log=lambda *_: None)
    everything, _ = scan_detection(tmp_path / "r")
    assert 0 < len(photos) < len(everything)
    from claudeknows.gold import file_hash
    victim = photos[0]
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "gold.json").write_text(json.dumps({"images": [
        {"path": "x.jpg", "sha256": file_hash(victim.path), "group": victim.group, "source": victim.source,
         "folder": victim.folder, "boxes": []}]}))
    left = grow.original_photos(models, gold, root=tmp_path / "r", log=lambda *_: None)
    assert left and victim.path not in [s.path for s in left]
    assert {f.name: f.read_bytes() for f in snap.iterdir()} == before


def test_missing_or_damaged_snapshot_is_said_and_gives_nothing(models, tmp_path):
    said = []
    assert grow.original_photos(tmp_path / "none", root=tmp_path / "r", log=said.append) == []
    (models / loop.SNAPSHOT_SUBDIR / loop.SNAPSHOT_TAR).write_bytes(b"broken")
    assert grow.original_photos(models, root=tmp_path / "r", log=said.append) == []
    assert len(said) == 2 and all(s.startswith("no original photos to replay (as before)") for s in said)


def _fake_detect(found):
    def detect(model, image, classes, min_score=None):
        return [f for f in found if f["score"] >= min_score]
    return detect


def test_per_object_cutoff_labels_and_unsure(tmp_path, monkeypatch):
    p = str(tmp_path / "a.jpg")
    _noise(tmp_path / "a.jpg", 0)
    lamp = ("lamp", (0.0, 0.0, 0.2, 0.2))
    keys_hi, keys_lo, shoe = (0.3, 0.3, 0.4, 0.4), (0.6, 0.6, 0.7, 0.7), (0.8, 0.1, 0.9, 0.2)
    monkeypatch.setattr(grow, "detect", _fake_detect([
        {"label": "keys", "score": 0.6, "box": keys_hi}, {"label": "keys", "score": 0.4, "box": keys_lo},
        {"label": "keys", "score": 0.2, "box": (0.5, 0.0, 0.6, 0.1)},
        {"label": "shoes", "score": 0.6, "box": shoe}, {"label": "lamp", "score": 0.5, "box": lamp[1]}]))
    out, unsure = grow.add_replay([(p, [lamp])], None, ["keys", "shoes", "lamp"], cuts={"keys": 0.55})
    assert out == [(p, [lamp, ("keys", keys_hi)])]
    assert unsure == {p: [keys_lo, shoe]}  # shoes have no saved cut-off: 0.7 as before


def test_unsure_box_mostly_under_a_label_is_not_painted():
    samples = [("a", [("lamp", (0.0, 0.0, 0.5, 0.5))])]
    free, under = (0.6, 0.6, 0.8, 0.8), (0.3, 0.3, 0.6, 0.6)  # 44% of `under` is lamp
    assert grow.paint_boxes(samples, {"a": [free, under]}) == {"a": [free]}
    assert grow.paint_boxes(samples, {"a": [under]}) == {}


def test_painting_changes_only_the_grown_box(tmp_path):
    p = str(tmp_path / "a.png")
    _noise(tmp_path / "a.png", 3, (100, 100))
    label, box = [("lamp", (0.0, 0.0, 0.2, 0.2))], (0.5, 0.4, 0.8, 0.6)

    def load(unsure):
        return DetectionDataset(grow.det_samples([(p, label)], unsure), ["lamp"], paint_ignored=True)[0]
    plain, tg = load({})
    painted, tg2 = load({p: [box]})
    assert torch.equal(tg["boxes"], tg2["boxes"]) and tg2["labels"].tolist() == [1]
    changed = (plain != painted).any(0)
    allowed = torch.zeros(100, 100, dtype=torch.bool)
    allowed[37:63, 46:84] = True  # 10% of 30 px and 20 px per side, rounded outwards
    assert not changed[~allowed].any() and changed[40:60, 50:80].float().mean() > 0.95
    assert torch.allclose(painted[:, 50, 60], plain.mean((1, 2)))


def _grow(tmp_path, models, monkeypatch, thresholds=None, **kw):
    """Run grow.grow with a fake `train`; returns (summary, training samples, unsure, log lines)."""
    monkeypatch.setattr(grow, "READY_SIGHTINGS", 3)
    models.mkdir(exist_ok=True)
    grow.save_checkpoint(build_detector(3, pretrained=False, min_size=64, max_size=96), models / "detector.pt",
                         ["water_bottle", "keys", "shoes"], thresholds=thresholds)
    mem = ObjectMemory(tmp_path / "mem")
    for day in ("2026-12-01", "2026-12-02"):
        sights = []
        for i in range(2):
            _noise(tmp_path / "mem" / "frames" / f"{day}_{i}.jpg", i)
            sights.append({"frame": f"frames/{day}_{i}.jpg", "box": [0.0, 0.0, 0.3, 0.3], "walk": day})
        mem.add("desk lamp", torch.ones(4).numpy() / 2, sights, day=day)
    seen, said = {}, []

    def train(model, samples, classes, unsure=None, **kw):
        seen.update(samples=samples, unsure=unsure)
        return model.eval(), []
    monkeypatch.setattr(grow, "train", train)
    out = grow.grow(mem, tmp_path / "mem", models, pretrained=False, device="cpu", log=said.append,
                    replay_root=tmp_path / "r", **kw)
    return out, seen.get("samples"), seen.get("unsure"), said


def test_grow_adds_original_photos(models, tmp_path, monkeypatch):
    monkeypatch.setattr(grow, "REPLAY_MIN", 9)
    monkeypatch.setattr(grow, "detect", _fake_detect([
        {"label": "keys", "score": 0.6, "box": (0.5, 0.5, 0.6, 0.6)},
        {"label": "keys", "score": 0.4, "box": (0.8, 0.8, 0.9, 0.9)}]))
    out, samples, unsure, said = _grow(tmp_path, models, monkeypatch, {"keys": 0.55})
    new, old = samples[:2], samples[2:]
    assert all([c for c, _ in b] == ["desk lamp", "keys"] for _, b in new)
    assert len(old) == 9 and all(b[0][1] == BOX for _, b in old)
    assert set(unsure) == {p for p, _ in new}  # the original photos' real labels are never painted
    assert out["replay"] == {"photos": 9, "boxes": 2, "unsure_painted": 2,
                             "with": {"keys": 3, "water_bottle": 3, "shoes": 3}}
    assert "replay: 9 original photos (keys 3, water_bottle 3, shoes 3), 2 replay boxes, 2 unsure boxes painted" in said


def test_grow_without_saved_photos_trains_on_todays_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(grow, "detect", _fake_detect([]))
    out, samples, unsure, said = _grow(tmp_path, tmp_path / "models", monkeypatch)
    assert samples == [(str(tmp_path / "mem" / f"frames/2026-12-01_{i}.jpg"),
                        [("desk lamp", (0.0, 0.0, 0.3, 0.3))]) for i in range(2)]
    assert unsure == {} and out["replay"]["photos"] == 0
    assert "no original photos to replay (as before)" in said and not (tmp_path / "r").exists()


def test_real_training_step_with_painted_boxes(models, tmp_path):
    photos = grow.original_photos(models, root=tmp_path / "r", log=lambda *_: None)
    samples = grow.pick_replay(photos, 4)
    model = build_detector(3, pretrained=False, min_size=64, max_size=96)
    _, hist = grow.train(model, samples, ["water_bottle", "keys", "shoes"], epochs=1, device="cpu", max_batches=1,
                         log=lambda *_: None, unsure={samples[0][0]: [(0.7, 0.7, 0.9, 0.9)]})
    assert len(hist) == 1 and np.isfinite(hist[0])


# ------------------------------------------------------------------ task 52: build a missing set

def _fake_build(source):
    """A `build` step that copies a prepared photo folder into `root` and saves it like the loop does."""
    import shutil

    def build(root, photos_dir, snap):
        shutil.copytree(source, root, dirs_exist_ok=True)
        loop.write_snapshot(root, snap, {}, [])
    return build


def test_missing_set_is_built_once_saved_and_then_reused(models, tmp_path):
    built = tmp_path / "built"  # the fixture's photos
    fresh = tmp_path / "fresh_models"
    calls, said = [], []
    build = _fake_build(built)

    def counted(*a):
        calls.append(a)
        build(*a)
    photos = grow.original_photos(fresh, root=tmp_path / "r", log=said.append, photos_dir=tmp_path / "p",
                                  build=counted)
    assert photos and len(calls) == 1 and (fresh / loop.SNAPSHOT_SUBDIR / loop.SNAPSHOT_MANIFEST).is_file()
    assert any("building them now" in s for s in said)
    again = grow.original_photos(fresh, root=tmp_path / "r2", log=said.append, photos_dir=tmp_path / "p",
                                 build=counted)
    assert len(calls) == 1 and [s.path.name for s in again] == [s.path.name for s in photos]


def test_built_set_still_leaves_out_gold(models, tmp_path):
    first = grow.original_photos(tmp_path / "a", root=tmp_path / "r", log=lambda *_: None,
                                 photos_dir=tmp_path / "p", build=_fake_build(tmp_path / "built"))
    from claudeknows.gold import file_hash
    victim = first[0]
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "gold.json").write_text(json.dumps({"images": [
        {"path": "x.jpg", "sha256": file_hash(victim.path), "group": victim.group, "source": victim.source,
         "folder": victim.folder, "boxes": []}]}))
    left = grow.original_photos(tmp_path / "b", gold, root=tmp_path / "r2", log=lambda *_: None,
                                photos_dir=tmp_path / "p", build=_fake_build(tmp_path / "built"))
    assert left and victim.path.name not in [s.path.name for s in left]


def test_build_that_fails_to_save_still_uses_the_photos_but_one_that_makes_nothing_gives_none(models, tmp_path):
    import shutil
    said = []

    def no_save(root, photos_dir, snap):
        shutil.copytree(tmp_path / "built", root, dirs_exist_ok=True)
        raise OSError("Drive full")
    assert grow.original_photos(tmp_path / "a", root=tmp_path / "r", log=said.append, photos_dir="p", build=no_save)
    assert "Drive full" in said[-1] and "this time only" in said[-1]

    def nothing(root, photos_dir, snap):
        raise RuntimeError("download failed")
    assert grow.original_photos(tmp_path / "b", root=tmp_path / "r2", log=said.append, photos_dir="p",
                                build=nothing) == []
    assert said[-1].startswith("COULD NOT build the original photos") and "download failed" in said[-1]


def test_grow_stops_before_training_when_replay_is_required_but_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(grow, "detect", _fake_detect([]))

    def nothing(root, photos_dir, snap):
        raise RuntimeError("no network")
    out, samples, _, said = _grow(tmp_path, tmp_path / "models", monkeypatch, photos_dir=tmp_path / "p",
                                  build=nothing, need_replay=True)
    assert samples is None  # never trained
    assert out["trained"] is False and "STOPPED before training" in out["reason"] and out["reason"] in said
    assert any("no network" in s for s in said)
    assert not list((tmp_path / "models" / "my_things").glob("*.pt"))


def test_real_prepare_step_is_used_and_saves_the_loops_kind_of_snapshot(models, tmp_path, monkeypatch):
    import shutil
    got = []

    def fake_build(root, photos_dir, cap, negatives, fps, run):
        got.append((photos_dir, cap, negatives, fps))
        shutil.copytree(tmp_path / "built", root, dirs_exist_ok=True)
    monkeypatch.setattr(loop, "build_training_photos", fake_build)
    fresh = tmp_path / "fresh"
    photos = grow.original_photos(fresh, root=tmp_path / "r", log=lambda *_: None, photos_dir=tmp_path / "p")
    assert photos and got == [(tmp_path / "p", 300, 120, 2.0)]
    manifest = json.loads((fresh / loop.SNAPSHOT_SUBDIR / loop.SNAPSHOT_MANIFEST).read_text())
    assert manifest["settings"] == loop.photo_settings()  # the learning loop will reuse it, not rebuild

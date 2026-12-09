"""The gold-set notebook's helpers: which videos are offered, answers, freezing."""
import json
from pathlib import Path

from PIL import Image

from claudeknows import detection_data as dd
from claudeknows import gold

NB = Path(__file__).resolve().parents[1] / "notebooks" / "gold_set.ipynb"
QUIET = dict(log=lambda *_: None)


def _videos(root, spec, frames=10):
    """spec: {folder: [video names]}; each video gets its own colour (= its own scene)."""
    data_by_folder, colour = {}, 0
    for folder, vids in spec.items():
        d = root / "own" / folder
        d.mkdir(parents=True, exist_ok=True)
        data = {}
        for v in vids:
            colour += 40
            for i in range(frames):
                name = f"vid_{v}__f{i:04d}.jpg"
                Image.new("RGB", (64, 48), (colour % 256, (colour * 3) % 256, 90)).save(d / name)
                label = "keys" if folder == "together" else folder
                data[name] = {"by": "owlv2", "boxes": [{"label": label, "box": [0.2, 0.2, 0.6, 0.7]}]}
        dd.save_boxes(d, data)
        data_by_folder[folder] = data
    return dd.scan_detection(root)[0]


def test_never_takes_the_only_video_of_a_folder_and_prefers_together(tmp_path):
    root = tmp_path / "det"
    samples = _videos(root, {"keys": ["k1", "k2"], "shoes": ["s1"], "together": ["t1", "t2", "t3"]})
    logs = []
    cands = gold.pick_gold_scenes(samples, per_scene=4, log=logs.append)
    groups = {s.group for s in cands}
    assert "vid_s1" not in groups  # the only shoes video stays for training
    assert sum(g.startswith("vid_t") for g in groups) == 2  # together first, one kept back
    assert sum(g.startswith("vid_k") for g in groups) == 1
    assert all(len([s for s in cands if s.group == g]) == 4 for g in groups)  # spread frames
    assert any("shoes: only one scene" in l for l in logs)
    assert any("needs 5 gold scenes" in l for l in logs)  # only 3 places to offer
    assert gold.pick_gold_scenes(samples, per_scene=4, **QUIET) == cands  # same pick every time


def test_look_alike_videos_are_offered_together(tmp_path):
    root = tmp_path / "det"
    samples = _videos(root, {"keys": ["k1", "k2", "k3"]})
    scenes = {s.group: s.group for s in samples}
    scenes["vid_k1"] = scenes["vid_k2"] = "scene_vid_k1"  # same room
    cands = gold.pick_gold_scenes(samples, scenes, per_scene=30, **QUIET)
    groups = {s.group for s in cands}
    assert groups in ({"vid_k1", "vid_k2"}, {"vid_k3"})  # a scene is never split


def test_answers_freeze_only_yes_and_refuse_small_or_existing(tmp_path):
    root, drive = tmp_path / "det", tmp_path / "drive_gold"
    samples = _videos(root, {"keys": [f"k{i}" for i in range(7)]}, frames=2)
    cands = gold.pick_gold_scenes(samples, target=6, per_scene=2, **QUIET)
    path = tmp_path / "answers.json"
    assert gold.freeze_from_answers(cands, {}, root, drive, **QUIET) is None  # nothing answered
    for s in cands[:4]:  # 2 scenes only
        gold.save_answer(path, s.path.name, True)
    gold.save_answer(path, cands[4].path.name, False)
    answers = gold.load_answers(path)
    assert answers[cands[4].path.name] is False and len(answers) == 5
    assert gold.freeze_from_answers(cands, answers, root, drive, **QUIET) is None  # < 5 scenes
    for s in cands[5:]:
        gold.save_answer(path, s.path.name, True)
    m = gold.freeze_from_answers(cands, gold.load_answers(path), root, drive, **QUIET)
    assert len(m["images"]) == len(cands) - 1 and all(e["by"] == "checked" for e in m["images"])
    assert cands[4].path.name not in {Path(e["path"]).name for e in m["images"]}
    assert gold.load_gold(drive)["images"] == m["images"]
    assert gold.freeze_from_answers(cands, answers, root, drive, **QUIET) is None  # frozen for good


def test_training_finds_the_drive_gold_set_by_itself(tmp_path):
    root, drive = tmp_path / "det", tmp_path / "drive_gold"
    root.mkdir()
    assert gold.default_gold_dir(root, drive) == root  # no gold anywhere
    drive.mkdir()
    (drive / gold.GOLD_FILE).write_text("{}")
    assert gold.default_gold_dir(root, drive) == drive
    (root / gold.GOLD_FILE).write_text("{}")
    assert gold.default_gold_dir(root, drive) == root  # a local one wins


def test_gold_notebook_uses_real_helpers_and_no_personal_data():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for name in ("claudeknows.detection_data import", "claudeknows.autobox run", "pick_gold_scenes",
                 "save_answer", "freeze_from_answers", "claudeknows_models/gold", "drive.mount"):
        assert name in code
    for name in ("pick_gold_scenes", "save_answer", "load_answers", "freeze_from_answers", "gold_view"):
        assert hasattr(gold, name)
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")
    assert "git add" not in code and "git push" not in code


# --- task 29k: why a photo got No, and frames OWLv2 found nothing in ---
def test_no_reasons_saved_and_old_format_still_loads(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"old_yes.jpg": True, "old_no.jpg": False}))
    gold.save_answer(path, "a.jpg", False, why="wrong", folder="keys", scene="s1")
    gold.save_answer(path, "b.jpg", False, why="missing", folder="keys", scene="s1")
    a = gold.save_answer(path, "c.jpg", True, why="missing", folder="keys", scene="s2")
    assert a["a.jpg"] == {"ok": False, "why": "wrong", "folder": "keys", "scene": "s1"}
    assert a["c.jpg"]["why"] is None  # a Yes has no reason
    a = gold.load_answers(path)
    assert a["old_yes.jpg"] is True and a["old_no.jpg"] is False
    assert [gold.answer_ok(a[k]) for k in ("old_yes.jpg", "old_no.jpg", "a.jpg", "c.jpg")] == \
        [True, False, False, True]
    import pytest
    with pytest.raises(ValueError):
        gold.save_answer(path, "d.jpg", False, why="blurry")
    with pytest.raises(ValueError):
        gold.save_answer(path, "_rejected", False)


def test_counts_per_folder_and_reason(tmp_path):
    path = tmp_path / "answers.json"
    for i in range(6):
        gold.save_answer(path, f"k{i}.jpg", True, folder="keys")
    gold.save_answer(path, "k6.jpg", False, why="wrong", folder="keys")
    for i in (7, 8, 9):
        gold.save_answer(path, f"k{i}.jpg", False, why="missing", folder="keys")
    gold.save_answer(path, "s0.jpg", False, why="wrong", folder="shoes")
    gold.save_rejected(path, {"keys": 4})
    gold.save_answer(path, "s1.jpg", True, folder="shoes")  # a later click keeps "_rejected"
    a = gold.load_answers(path)
    assert a["_rejected"] == {"keys": 4}
    assert "_rejected" not in gold.photo_answers(a) and len(gold.photo_answers(a)) == 12
    lines = gold.answer_summary(a)
    assert lines[0] == ("keys: OWLv2 got 6 of 10 photos fully right; 3 had an object with no box; "
                        "1 had a wrong box; 4 footage frames where it found nothing")
    assert lines[1].startswith("shoes: OWLv2 got 1 of 2 photos fully right; 0 had an object with no box")


def test_rejected_counts_from_footage(tmp_path):
    root = tmp_path / "det"
    _videos(root, {"keys": ["k1"]}, frames=3)
    d = root / "own" / "keys"
    data = dd.load_boxes(d)
    data["vid_k1__f0001.jpg"] = {"by": "rejected", "boxes": []}
    dd.save_boxes(d, data)
    assert gold.rejected_counts(root) == {"keys": 1}
    assert gold.rejected_counts(tmp_path / "nothing") == {}


def test_freeze_with_reasons_takes_only_yes_photos(tmp_path):
    root, drive = tmp_path / "det", tmp_path / "drive_gold"
    samples = _videos(root, {"keys": [f"k{i}" for i in range(7)]}, frames=2)
    cands = gold.pick_gold_scenes(samples, target=6, per_scene=2, **QUIET)
    path = tmp_path / "answers.json"
    gold.save_rejected(path, {"keys": 2})
    for i, s in enumerate(cands):
        if i in (1, 4):
            gold.save_answer(path, s.path.name, False, why=("wrong", "missing")[i == 4],
                             folder=s.folder, scene=s.group)
        else:
            gold.save_answer(path, s.path.name, True, folder=s.folder, scene=s.group)
    logs = []
    m = gold.freeze_from_answers(cands, gold.load_answers(path), root, drive, log=logs.append)
    names = {Path(e["path"]).name for e in m["images"]}
    assert names == {s.path.name for i, s in enumerate(cands) if i not in (1, 4)}
    assert any(l.startswith(f"keys: OWLv2 got {len(cands) - 2} of {len(cands)} photos fully right; "
                            "1 had an object with no box; 1 had a wrong box; 2 footage frames")
               for l in logs)


def test_gold_notebook_offers_two_no_reasons():
    code = "\n".join("".join(c["source"]) for c in json.loads(NB.read_text())["cells"]
                     if c["cell_type"] == "code")
    for name in ("No: a box is wrong", "No: something has no box", 'click(False, "wrong")', 'click(False, "missing")',
                 "save_rejected", "rejected_counts", "answer_ok", "folder=s.folder"):
        assert name in code

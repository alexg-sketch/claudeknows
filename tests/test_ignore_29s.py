"""Task 29s: Open Images' small/grouped boxes are neither objects nor background."""
import json
import random
import subprocess

import pytest
import torch
from PIL import Image

from claudeknows import detection_data as dd
from claudeknows import detector, loop, openimages, retrain
from tests.test_detection_data import HEAD

QUIET = lambda *_: None  # noqa: E731
CLASSES = ("water_bottle", "keys", "shoes")
SHOE = (0.1, 0.1, 0.4, 0.4)
TINY = (0.70, 0.70, 0.72, 0.80)  # 2% wide
GROUP = (0.5, 0.0, 0.9, 0.3)
KW = dict(batch_size=2, pretrained=False, max_batches=1, device="cpu", warmup=1)


@pytest.fixture
def box_csv(tmp_path):
    f = tmp_path / "boxes.csv"
    f.write_text(HEAD
                 + "s1,x,/m/09j5n,1,0.1,0.4,0.1,0.4,0,0,0,0,0\n"    # normal
                 + "s1,x,/m/09j5n,1,0.70,0.72,0.70,0.80,0,0,0,0,0\n"  # 2% wide
                 + "s1,x,/m/09j5n,1,0.5,0.9,0.0,0.3,0,0,1,0,0\n"    # group-of
                 + "s1,x,/m/04dr76w,1,0.0,0.01,0.0,0.01,0,0,0,0,0\n"  # a bottle: not this photo's object
                 + "s2,x,/m/09j5n,1,0.0,1.0,0.0,1.0,0,0,1,0,0\n")   # only a group: not a candidate
    return f.as_uri()


def _photos(root, names=("s1",), size=(200, 100)):
    d = root / "web" / "shoes"
    d.mkdir(parents=True)
    for i, n in enumerate(names):
        rng = random.Random(i)
        im = Image.new("RGB", size)
        im.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(size[0] * size[1])])
        im.save(d / f"{n}.jpg", quality=95)
    dd.save_boxes(d, {f"{n}.jpg": {"by": "openimages", "boxes": [{"label": "shoes", "box": SHOE}]}
                      for n in names})
    return root


def _sample(ignore=(), boxes=(("shoes", SHOE),), folder="shoes", path="x.jpg"):
    return dd.DetSample(path, 2, "web", "x", folder, tuple(boxes), "openimages", tuple(ignore))


def test_skipped_boxes_are_returned_and_written(tmp_path, box_csv):
    skipped = {}
    objects = {"shoes": openimages.OBJECTS["shoes"]}
    args = dict(boxes_url=box_csv, log=QUIET, all_boxes=True, min_box_side=0.03)
    c = openimages.find_candidates(10, objects, ignored=skipped, **args)
    assert c == openimages.find_candidates(10, objects, **args)  # candidates are unchanged
    assert c["shoes"] == {"s1": [(0.1, 0.4, 0.1, 0.4)]}
    assert skipped == {"shoes": {"s1": [(0.70, 0.72, 0.70, 0.80), (0.5, 0.9, 0.0, 0.3)]}}
    root = _photos(tmp_path / "det")
    want = {"shoes/s1.jpg": [list(TINY), list(GROUP)]}
    assert dd.write_ignore_boxes(root / "web", skipped, log=QUIET) == want
    (root / "web" / dd.IGNORE_FILE).unlink()
    # the one-off command for older downloads makes the same file
    assert dd.make_ignore_boxes(root, boxes_url=box_csv, log=QUIET) == want
    (s,), _ = dd.scan_detection(root)
    assert s.ignore == (TINY, GROUP) and s.boxes == (("shoes", SHOE),)


def test_download_all_writes_the_file(tmp_path, monkeypatch):
    def fake_find(cap, objects, ignored=None, **kw):
        ignored.update({"shoes": {"s1": [(0.70, 0.72, 0.70, 0.80)], "gone": [(0, 1, 0, 1)]}})
        return {o: {"s1": [(0.1, 0.4, 0.1, 0.4)]} for o in objects}
    root = _photos(tmp_path / "det")
    monkeypatch.setattr(openimages, "find_candidates", fake_find)
    monkeypatch.setattr(dd, "download_object", lambda *a, **k: ["s1"])
    for _ in range(2):  # the second time from the saved candidates
        dd.download_all(root, cap=1, objects=["shoes"], credits=False, log=QUIET)
        f = root / "web" / dd.IGNORE_FILE
        assert json.loads(f.read_text()) == {"shoes/s1.jpg": [list(TINY)]}
        f.unlink()
    (root / "web" / dd.IGNORE_CACHE).unlink()  # downloaded before 29s: the file stays missing
    dd.download_all(root, cap=1, objects=["shoes"], credits=False, log=QUIET)
    assert not f.exists()


def test_missing_file_is_said_once_and_changes_nothing(tmp_path, capsys):
    root = _photos(tmp_path / "det")
    (s,), _ = dd.scan_detection(root)
    dd.scan_detection(root)
    assert s.ignore == () and capsys.readouterr().out.count(dd.NO_IGNORE_LIST) == 1


def test_detection_on_an_ignore_box_is_neither_hit_nor_false_alarm():
    s = _sample([GROUP])
    gt, found = list(s.boxes), ("shoes", 0.6, SHOE)
    inside, half_out = ("shoes", 0.9, (0.55, 0.05, 0.65, 0.2)), ("shoes", 0.9, (0.8, 0.0, 1.0, 0.3))
    mostly_out = ("shoes", 0.9, (0.85, 0.0, 1.0, 0.3))
    ap = lambda preds, smp=s: detector.average_precision([(smp, gt, preds)], "shoes")  # noqa: E731
    assert ap([found, inside]) == ap([found]) == 1.0
    assert ap([found, half_out]) == 1.0  # exactly half inside counts as inside
    assert ap([found, mostly_out]) == 0.5
    assert ap([found, inside], _sample()) == 0.5  # no ignore list: a false alarm as before
    # the boxes are Footwear only: another object there is still a false alarm
    assert not detector.on_ignored(inside[2], s, "keys") and not detector.on_ignored(inside[2], None, "shoes")
    images = [(s, gt, [found, inside, mostly_out])]
    t = detector.cutoff_table(images, CLASSES, cuts={"shoes": 0.5})["shoes"]
    assert t["precision"] == 0.5 and t["recall"] == 1.0
    e = detector.error_breakdown(images, CLASSES)["shoes"]
    assert e["extra"][detector.IGNORED] == 1 and e["extra"]["on the background"] == 1
    # ignored detections are never "the biggest problem"
    many = [(s, gt, [found, inside])] * 25
    table = detector.error_breakdown(many, CLASSES)
    assert detector.biggest_problem(table["shoes"]) is None
    assert "25 on an unlabelled small object (ignored)" in detector.format_errors(table)


def test_scoring_version_makes_old_results_out_of_date(tmp_path):
    flags = "--hide-p 0.3"
    detector.write_verdict(str(tmp_path / "hide_verdict.json"), "hide", flags, ["x"], detector.noise_meta(15))
    exps = [("hide", flags, "hide")]
    assert detector.pending_experiments(exps, str(tmp_path), 15) == []
    f = tmp_path / "hide_verdict.json"
    old = json.loads(f.read_text())
    del old["eval_version"]
    f.write_text(json.dumps(old))
    assert detector.pending_experiments(exps, str(tmp_path), 15) == ["hide"]


def test_painting_stays_inside_ignore_boxes_and_off_labelled_ones(tmp_path):
    root = _photos(tmp_path / "det")
    path = root / "web" / "shoes" / "s1.jpg"
    beside = (0.4, 0.2, 0.5, 0.3)  # touches the labelled shoe: grown, it would reach into it
    covered = (0.3, 0.3, 0.45, 0.45)  # 44% under the labelled shoe: left alone
    s = _sample([TINY, beside, covered], path=path)
    plain, t0 = dd.DetectionDataset([s])[0]
    painted, t1 = dd.DetectionDataset([s], paint_ignored=True)[0]
    assert torch.equal(t0["boxes"], t1["boxes"]) and torch.equal(t0["labels"], t1["labels"])
    changed = (plain != painted).any(0)
    allowed = torch.zeros(100, 200, dtype=torch.bool)
    allowed[68:82, 138:146] = True  # TINY 140-144 x 70-80, grown by 2 px and by 10% (1 -> 2 px)
    allowed[18:32, 78:102] = True  # `beside`, grown by 2 px
    allowed[10:40, 20:80] = False  # the labelled shoe
    assert changed.any() and not (changed & ~allowed).any()
    assert changed[70:80, 140:144].all()
    assert torch.allclose(painted[:, 75, 142], plain.mean((1, 2)))
    # nothing to paint, or painting off: identical pixels
    assert torch.equal(dd.DetectionDataset([_sample(path=path)], paint_ignored=True)[0][0], plain)
    assert torch.equal(dd.DetectionDataset([s], paint_ignored=False)[0][0], plain)


def test_photos_painted_over_30_percent_are_left_out(tmp_path):
    root = _photos(tmp_path / "det", ("s1", "s2", "s3"))
    ps = sorted((root / "web" / "shoes").glob("*.jpg"))
    samples = [_sample([(0.4, 0.4, 1.0, 1.0)], path=ps[0]), _sample([TINY], path=ps[1]), _sample(path=ps[2])]
    logs = []
    assert dd.paintable_samples(samples, logs.append) == samples[1:]
    assert logs == ["painted 1 small/grouped boxes in 1 training photos, skipped 1 photos"]


def test_training_with_painting_and_recipe(tmp_path):
    root = _photos(tmp_path / "det", ("s1", "s2", "s3"))
    (root / "web" / dd.IGNORE_FILE).write_text(json.dumps({"shoes/s1.jpg": [list(TINY)]}))
    samples, _ = dd.scan_detection(root)
    logs, stats = [], {}
    detector.train_detector(samples, epochs=1, paint_ignored=True, log=logs.append, stats=stats, **KW)
    assert any(x.startswith("painted 1 small/grouped boxes") for x in logs)
    assert stats["eval_version"] == dd.EVAL_VERSION
    logs.clear()
    detector.train_detector(samples, epochs=1, log=logs.append, **KW)
    assert not any("painted" in x for x in logs)
    assert "paint_ignored" not in retrain.recipe_of(dict(epochs=3))  # saved noise floors stay valid
    assert retrain.recipe_of(dict(epochs=3, paint_ignored=True))["paint_ignored"] is True


def test_report_lines(tmp_path, capsys):
    root = _photos(tmp_path / "det", [f"s{i}" for i in range(6)])
    ck = str(tmp_path / "m.pt")
    detector.save_detector(detector.build_detector(pretrained=False), ck)

    def report():
        detector.main(["report", "--root", str(root), "--checkpoint", ck])
        return capsys.readouterr().out
    report()  # the "no photographer list" / "no ignore list" lines are said once
    before = report()
    assert "scoring version 2" in before and "ignored in scoring" not in before
    (root / "web" / dd.IGNORE_FILE).write_text("{}")
    assert report() == before  # an empty list changes nothing
    (root / "web" / dd.IGNORE_FILE).write_text(json.dumps({f"shoes/s{i}.jpg": [list(TINY)] for i in range(6)}))
    assert "shoes: 1 small/grouped boxes from Open Images are ignored in scoring" in report()


def test_paint_decision_rule():
    same, drop = (0.0, (-0.005, 0.01), "no clear difference"), (-0.03, (-0.05, 0.0), "no clear difference")
    helped = (0.04, (0.01, 0.07), "helped")
    flat, up, down = {"shoes": (0.0, -0.02, 0.02)}, {"shoes": (0.04, 0.01, 0.07)}, {"shoes": (-0.01, -0.04, 0.02)}
    rule = lambda val, far, per: detector.paint_decision(val, None, None, None, far, per)[0]  # noqa: E731
    assert rule(same, helped, flat) is True and rule(same, same, up) is True
    assert rule(same, same, flat) is False  # no gain
    assert rule(same, helped, down) is False  # shoes dropped
    assert rule(drop, helped, up) is False and rule(None, helped, up) is False
    assert rule(same, helped, {"shoes": None}) is False
    assert detector.CHANGES["paint"] is detector.paint_decision


def test_compare_paint_has_far_and_per_object_rows(monkeypatch):
    far = (0.8, 0.8, 0.9, 0.9)
    samples = [_sample(boxes=(("shoes", SHOE), ("shoes", far)), path=f"{i}.jpg") for i in range(30)]
    near = ("shoes", 0.9, SHOE)
    fake = {"a": [(s, list(s.boxes), [near]) for s in samples],
            "b": [(s, list(s.boxes), [near, ("shoes", 0.8, far)]) for s in samples]}
    monkeypatch.setattr(detector, "load_detector", lambda p, device="cpu": (p, None))
    monkeypatch.setattr(detector, "predict_samples", lambda m, s, **kw: fake[m][:len(s)])
    lines = detector.compare_checkpoints("a", "b", samples, samples, change="paint", n_tests=6)
    row = next(x for x in lines if x.strip().startswith("far (small) objects (test)"))
    assert "+100.0" in row and "helped" in row
    assert lines[1] == "  (99.2% range, 6 experiments)"
    assert any("per object (all test photos)" in x for x in lines)
    assert "turn it on (--paint-ignored)" in lines[-1]


def test_old_snapshot_gets_the_list_once(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    ran = []

    def run(cmd):
        ran.append(cmd[3])
        (tmp_path / "a" / "web" / dd.IGNORE_FILE).write_text('{"shoes/s1.jpg": []}')
    for name in ("a", "b", "c"):
        (tmp_path / name / "web").mkdir(parents=True)
    loop.ensure_ignore_boxes(tmp_path / "a", snap, run, QUIET)
    loop.ensure_ignore_boxes(tmp_path / "b", snap, run, QUIET)  # copied from next to the snapshot
    assert ran == ["ignore-boxes"]
    assert (tmp_path / "b" / "web" / dd.IGNORE_FILE).read_text() == '{"shoes/s1.jpg": []}'

    def broken(cmd):
        raise subprocess.CalledProcessError(1, cmd)
    (snap / dd.IGNORE_FILE).unlink()
    logs = []
    loop.ensure_ignore_boxes(tmp_path / "c", snap, broken, logs.append)
    assert "going on without it" in logs[0]

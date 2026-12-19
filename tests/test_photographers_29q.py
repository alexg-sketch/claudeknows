"""Task 29q: one photographer's internet photos stay on one side of the split."""
import json

from claudeknows import detection_data as dd
from claudeknows import detector, openimages
from claudeknows.detection_data import FOLDERS, DetSample


def _web(root, folder, n, prefix):
    label = FOLDERS.index(folder)
    return [DetSample(root / "web" / folder / f"{prefix}{i:02d}.jpg", label, "web", f"{prefix}{i:02d}",
                      folder, (("keys", (0.1, 0.1, 0.5, 0.5)),), "openimages") for i in range(n)]


def _setup(tmp_path, who=None):
    root = tmp_path / "det"
    (root / "web").mkdir(parents=True)
    samples = _web(root, "keys", 20, "k") + _web(root, "shoes", 10, "s")
    if who is not None:
        (root / "web" / openimages.PHOTOGRAPHERS_FILE).write_text(json.dumps(who))
    return root, samples


SAME = {"k03": "https://flickr/p/jane", "k07": "https://flickr/p/jane", "k11": "https://flickr/p/jane",
        "k12": "https://flickr/p/solo", "s02": "https://flickr/p/jane", "s05": "https://flickr/p/bob"}


def _side(train, test, ids):
    tr = {s.group for s in train}
    te = {s.group for s in test}
    return {("train" if i in tr else "test" if i in te else None) for i in ids}


def test_same_photographer_stays_together_for_every_seed(tmp_path):
    _, samples = _setup(tmp_path, SAME)
    scenes = dd.scene_groups(samples, log=lambda *_: None)
    assert scenes["k03"] == scenes["k07"] == scenes["k11"]
    assert scenes["k12"] == "k12"  # only one photo by this photographer: own unit as before
    assert scenes["s02"] == "s02"  # jane's single shoe photo: other folder, not merged with keys
    assert scenes["s02"] != scenes["k03"]
    for seed in range(10):
        train, test = dd.split_detection(samples, seed=seed, scenes=scenes, log=lambda *_: None)
        assert len(_side(train, test, ["k03", "k07", "k11"])) == 1
        assert {s.path for s in train} | {s.path for s in test} == {s.path for s in samples}
        assert all(s.group == s.path.stem for s in train + test)  # callers see the real group
        # validation split out of training keeps them together too
        fit, val = dd.split_detection(train, 0.15, seed, scenes=scenes, log=lambda *_: None)
        if _side(train, test, ["k03"]) == {"train"}:
            assert len(_side(fit, val, ["k03", "k07", "k11"])) == 1


def test_without_file_split_is_unchanged(tmp_path):
    _, samples = _setup(tmp_path)
    logs = []
    scenes = dd.scene_groups(samples, log=logs.append)
    assert all(scenes[s.group] == s.group for s in samples)
    assert logs.count(dd.NO_PHOTOGRAPHERS) == 1
    dd.scene_groups(samples, log=logs.append)
    assert logs.count(dd.NO_PHOTOGRAPHERS) == 1  # said once only
    from claudeknows.objects import split_by_group
    for seed in range(3):
        got = dd.split_detection(samples, seed=seed, scenes=scenes, log=lambda *_: None)
        want = split_by_group(samples, 0.2, seed)
        assert [s.path for s in got[0]] == [s.path for s in want[0]]
        assert [s.path for s in got[1]] == [s.path for s in want[1]]
    assert dd.photographer_summary(samples) is None


def test_photographer_shared_across_folders_does_not_merge_folders(tmp_path):
    who = {"k01": "https://flickr/p/x", "k02": "https://flickr/p/x",
           "s01": "https://flickr/p/x", "s02": "https://flickr/p/x"}
    _, samples = _setup(tmp_path, who)
    scenes = dd.scene_groups(samples, log=lambda *_: None)
    assert scenes["k01"] == scenes["k02"] and scenes["s01"] == scenes["s02"]
    assert scenes["k01"] != scenes["s01"]
    assert scenes["k01"].startswith("photographer:keys:") and scenes["s01"].startswith("photographer:shoes:")
    line = dd.photographer_summary(samples)
    assert line == "internet photos: 2 photographers with 2+ photos kept together (largest: 2 photos)"


def test_group_key_same_for_one_photographer(tmp_path):
    _, samples = _setup(tmp_path, SAME)
    by = {s.group: s for s in samples}
    keys = {detector._group_key(by[i]) for i in ("k03", "k07", "k11")}
    assert len(keys) == 1
    assert detector._group_key(by["k01"]) == ("web", str(by["k01"].path))
    assert detector._group_key(by["s02"]) != detector._group_key(by["k03"])


def test_write_credits_writes_photographers_json(tmp_path):
    meta = tmp_path / "meta.csv"
    meta.write_text(
        "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title\n"
        "a1,train,u,l,https://cc/by/2.0/,https://flickr/p/jane/,Jane,k\n"
        "a2,train,u,l,https://cc/by/2.0/,https://flickr/p/jane/,Jane,k\n"
        "a3,train,u,l,https://cc/by/2.0/,https://flickr/p/bob/,Bob,k\n")
    logs = []
    openimages.write_credits(tmp_path, {"keys": ["a1", "a2", "a3", "zz"]}, meta_url=meta.as_uri(),
                             log=logs.append)
    who = json.loads((tmp_path / openimages.PHOTOGRAPHERS_FILE).read_text())
    assert who == {"a1": "https://flickr/p/jane/", "a2": "https://flickr/p/jane/",
                   "a3": "https://flickr/p/bob/"}
    assert logs == ["keys: 1 photographers with 2+ photos (largest: 2 photos)"]


def test_split_version_in_meta_and_old_verdicts_rerun(tmp_path):
    assert dd.SPLIT_VERSION == 2
    meta = detector.noise_meta(15, None, "")
    assert meta["split_version"] == 2
    exps = [("seed", "--seed 1")]
    d = str(tmp_path)
    old = dict(detector.noise_meta(15, None, ""))
    old.pop("split_version")  # a verdict saved before task 29q
    detector.write_verdict(detector._verdict_path(d, "seed"), "seed", "--seed 1", ["x"], old)
    assert detector.pending_experiments(exps, d, 15) == ["seed"]
    detector.write_verdict(detector._verdict_path(d, "seed"), "seed", "--seed 1", ["x"], meta)
    assert detector.pending_experiments(exps, d, 15) == []
    # an old seed-noise file is not reused either
    path = str(tmp_path / "noise.json")
    detector.save_seed_noise(path, {"overall": 0.01}, old)
    noise, note = detector.load_seed_noise(path, meta)
    assert noise is None and "other settings" in note


def test_train_stats_record_split_version(tmp_path):
    from PIL import Image
    root = tmp_path / "det"
    d = root / "web" / "keys"
    d.mkdir(parents=True)
    data = {}
    for i in range(2):
        Image.new("RGB", (96, 64), (30 * i, 90, 40)).save(d / f"k{i}.jpg")
        data[f"k{i}.jpg"] = {"by": "openimages", "boxes": [{"label": "keys", "box": [0.2, 0.2, 0.6, 0.7]}]}
    dd.save_boxes(d, data)
    samples, _ = dd.scan_detection(root)
    stats = {}
    detector.train_detector(samples, epochs=1, batch_size=2, pretrained=False, max_batches=1,
                            device="cpu", log=lambda *_: None, stats=stats)
    assert stats["split_version"] == 2

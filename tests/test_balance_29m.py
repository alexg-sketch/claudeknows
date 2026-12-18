"""Task 29m: let the detector practise the rare object (keys) more, off by default."""
import json
import math
import random
from collections import Counter

import pytest
from PIL import Image

from claudeknows import composite, detection_data as dd, detector, retrain
from tests.test_resume_workers import _Stop, _gap, _stop_before
from tests.test_zoom_ema import _samples

KW = dict(batch_size=2, pretrained=False, max_batches=2, device="cpu", warmup=1)
QUIET = lambda *_: None  # noqa: E731


def _fake(n_keys, n_shoes):
    """Lightweight sample stand-ins (only `.boxes` is used by `repeat_factors`)."""
    out = []
    for i in range(n_keys + n_shoes):
        name = "keys" if i < n_keys else "shoes"
        out.append(dd.DetSample(path=f"p{i}.jpg", label=0, source="web", group=f"g{i}",
                                folder=name, boxes=((name, (0.1, 0.1, 0.5, 0.5)),), by="x"))
    return out


def _mixed_samples(tmp_path):
    """4 shoe photos and 1 keys photo on disk, for real (tiny) training runs."""
    root = tmp_path / "m"
    for folder, n, colour in (("shoes", 4, (200, 50, 50)), ("keys", 1, (50, 200, 50))):
        d = root / "web" / folder
        d.mkdir(parents=True)
        boxes = {}
        for i in range(n):
            Image.new("RGB", (160, 120), colour).save(d / f"img{i}.jpg")
            boxes[f"img{i}.jpg"] = {"by": "openimages", "boxes": [
                {"label": folder, "box": [0.2, 0.2, 0.7, 0.8]}]}
        dd.save_boxes(d, boxes)
    return dd.scan_detection(root)[0]


def test_rare_photo_factor_and_fixed_epoch_length():
    samples = _fake(1, 9)
    factors, info = detector.repeat_factors(samples, 0.5)
    assert factors[0] == pytest.approx(min(3, math.sqrt(5)))  # 2.24
    assert factors[1:] == [1.0] * 9  # shoes in 90% of photos: never below 1
    n = round(sum(factors))
    assert info["per_epoch"] == n == 11
    rng = random.Random(0)
    lengths = {len(detector.repeat_epoch(samples, factors, rng)) for _ in range(50)}
    assert lengths == {n}
    counts = Counter()
    for _ in range(400):
        counts.update(s.group for s in detector.repeat_epoch(samples, factors, rng))
    assert counts["g0"] / 400 == pytest.approx(2.24, abs=0.25)
    line = detector.format_repeat_factors(info)
    assert line.startswith("repeat factors: keys in 10% of photos x2.24") and "epoch 10 -> 11 photos" in line


def test_factor_is_capped_at_3_and_photos_without_boxes_get_1():
    samples = _fake(1, 99)
    samples.append(dd.DetSample(path="e.jpg", label=0, source="web", group="e", folder="shoes",
                                boxes=(), by="x"))
    factors, _ = detector.repeat_factors(samples, 0.5)
    assert factors[0] == 3.0 and factors[-1] == 1.0


def test_off_is_todays_training(tmp_path):
    samples = _samples(tmp_path)
    s0, s1 = {}, {}
    a, ha = detector.train_detector(samples, epochs=2, stats=s0, log=QUIET, composite=0.5, **KW)
    b, hb = detector.train_detector(samples, epochs=2, stats=s1, log=QUIET, composite=0.5,
                                    rfs_thresh=0.0, paste_balance=False, **KW)
    assert _gap(a, b) == 0 and ha == hb and s0 == s1 and "repeat_factors" not in s1


def test_training_with_repeat_factors_runs_and_logs(tmp_path):
    samples = _mixed_samples(tmp_path)
    msgs, stats = [], {}
    _, hist = detector.train_detector(samples, epochs=1, stats=stats, log=msgs.append,
                                      rfs_thresh=0.5, composite=0.5, paste_balance=True, **KW)
    assert len(hist) == 1
    rf = stats["repeat_factors"]
    assert rf["objects"]["keys"]["factor"] == pytest.approx(math.sqrt(0.5 / 0.2))
    assert any(m.startswith("repeat factors: keys in 20% of photos") for m in msgs)
    assert "paste pool: keys 1, shoes 4 crops (each object picked equally often)" in msgs


def test_paste_balance_without_composite_says_so(tmp_path):
    msgs = []
    detector.train_detector(_samples(tmp_path), epochs=1, log=msgs.append, paste_balance=True, **KW)
    assert any("does nothing without --composite" in m for m in msgs)


def test_balanced_paste_picks_keys_about_half_the_time():
    pool = [(f"s{i}.jpg", 3, (0, 0, 1, 1)) for i in range(9)] + [("k.jpg", 2, (0, 0, 1, 1))]
    on = composite.CompositePaste(pool, seed=0, balance=True)
    picks = Counter(on.pick()[1] for _ in range(2000))
    assert picks[2] / 2000 == pytest.approx(0.5, abs=0.05)
    off = composite.CompositePaste(pool, seed=0)
    picks = Counter(off.pick()[1] for _ in range(2000))
    assert picks[2] / 2000 == pytest.approx(0.1, abs=0.03)
    # off draws exactly what the old code drew (rng.choice over the whole pool)
    ref = random.Random(0)
    off = composite.CompositePaste(pool, seed=0)
    assert [off.pick() for _ in range(20)] == [ref.choice(pool) for _ in range(20)]
    assert on.pool_sizes() == {"keys": 1, "shoes": 9}


def test_resume_mid_run_gives_same_weights(tmp_path):
    samples = _mixed_samples(tmp_path)
    kw = dict(KW, rfs_thresh=0.5, composite=0.5, paste_balance=True)
    straight, _ = detector.train_detector(samples, epochs=3, log=QUIET, **kw)
    path = str(tmp_path / "resume.pt")
    with pytest.raises(_Stop):
        detector.train_detector(samples, epochs=3, resume_path=path, log=_stop_before("epoch 2/3"), **kw)
    msgs = []
    resumed, hist = detector.train_detector(samples, epochs=3, resume_path=path, log=msgs.append, **kw)
    assert any("resuming" in m and "1 of 3" in m for m in msgs) and len(hist) == 3
    assert _gap(straight, resumed) < 1e-5


def test_old_resume_file_still_matches_when_off(tmp_path):
    """Settings gain the new keys only when on, so resume files written before 29m still load."""
    samples = _samples(tmp_path)
    path = str(tmp_path / "resume.pt")
    with pytest.raises(_Stop):
        detector.train_detector(samples, epochs=2, resume_path=path, log=_stop_before("epoch 2/2"), **KW)
    import torch
    ck = torch.load(path, weights_only=True)
    assert "rfs_thresh" not in ck["settings"] and "paste_balance" not in ck["settings"]
    msgs = []
    detector.train_detector(samples, epochs=2, resume_path=path, log=msgs.append, **KW)
    assert any("resuming" in m for m in msgs)
    with pytest.raises(_Stop):
        detector.train_detector(samples, epochs=2, resume_path=path, log=_stop_before("epoch 2/2"), **KW)
    msgs = []
    detector.train_detector(samples, epochs=2, resume_path=path, log=msgs.append, rfs_thresh=0.5, **KW)
    assert any("different settings" in m for m in msgs)


def test_recipe_includes_29m_only_when_on():
    base = dict(epochs=15, batch_size=4)
    r = retrain.recipe_of(base)
    assert "rfs_thresh" not in r and "paste_balance" not in r
    assert "rfs_thresh" not in retrain.recipe_of({**base, "rfs_thresh": 0.0, "paste_balance": False})
    r = retrain.recipe_of({**base, "rfs_thresh": 0.5, "paste_balance": True})
    assert r["rfs_thresh"] == 0.5 and r["paste_balance"] is True


def test_retrain_args_pass_29m_through(tmp_path):
    import argparse
    p = argparse.ArgumentParser()
    retrain._train_args(p)
    a = p.parse_args(["--models-dir", str(tmp_path), "--root", str(tmp_path), "--rfs-thresh", "0.5",
                      "--paste-balance"])
    kwargs = retrain._data(a, QUIET)[3]
    assert kwargs["rfs_thresh"] == 0.5 and kwargs["paste_balance"] is True
    a = p.parse_args(["--models-dir", str(tmp_path), "--root", str(tmp_path)])
    kwargs = retrain._data(a, QUIET)[3]
    assert "rfs_thresh" not in kwargs and "paste_balance" not in kwargs


def test_balance_decision_rule():
    same = (0.0, (-0.005, 0.01), "no clear difference")
    drop = (-0.02, (-0.04, -0.001), "hurt")
    keys_up = {"overall": (0.01, -0.01, 0.03), "water_bottle": (0.0, -0.02, 0.02),
               "keys": (0.06, 0.02, 0.10), "shoes": (-0.01, -0.03, 0.01)}
    assert detector.balance_decision(same, per_object=keys_up)[0] is True
    assert "--rfs-thresh 0.5 --paste-balance" in detector.balance_decision(same, per_object=keys_up)[1]
    assert detector.balance_decision(drop, per_object=keys_up)[0] is False
    assert detector.balance_decision(None, per_object=keys_up)[0] is False
    shoes_down = {**keys_up, "shoes": (-0.03, -0.06, 0.0)}
    ok, msg = detector.balance_decision(same, per_object=shoes_down)
    assert ok is False and "shoes -3.0" in msg
    unclear = {**keys_up, "keys": (0.03, -0.01, 0.07)}
    assert detector.balance_decision(same, per_object=unclear)[0] is False
    assert detector.balance_decision(same, per_object={"keys": None})[0] is False
    assert "balance" in detector.CHANGES


def test_notebook_has_step_6e_behind_run_experiments():
    # task 29o: the flags live once in the EXPERIMENTS list; the 6e cell runs that entry
    nb = json.load(open("notebooks/spatial_colab.ipynb"))
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    plan = next(k for k, s in enumerate(srcs) if s.lstrip().startswith("import shutil") and "EXPERIMENTS = [" in s)
    assert '("balance", "--rfs-thresh 0.5 --paste-balance", "balance")' in srcs[plan]
    i = next(k for k, s in enumerate(srcs) if s.startswith('run_experiment("balance")'))
    assert srcs[i - 1].startswith("## 6e.")
    assert srcs[plan].index('("balance"') > srcs[plan].index("--cooldown-epochs 2")
    save = next(k for k, s in enumerate(srcs) if s.startswith("## 8. Save"))
    assert plan < i < save

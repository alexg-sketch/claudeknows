"""Task 29n: teach the detector partly hidden objects (object-aware random erasing), off by default."""
import json
import random

import pytest
import torch
from PIL import Image

from claudeknows import detector, retrain
from tests.test_balance_29m import KW, QUIET, _mixed_samples
from tests.test_resume_workers import _Stop, _gap, _stop_before

PLAIN = dict(rot_degrees=0, rot90_p=0, vflip_p=0)  # no geometric changes: boxes stay where they are


def _target():
    # one big box (80x60 px), one 20 px box that must never be touched
    return {"boxes": torch.tensor([[10.0, 10.0, 90.0, 70.0], [100.0, 20.0, 120.0, 40.0]]),
            "labels": torch.tensor([1, 2])}


def test_hide_p_zero_reproduces_todays_output_exactly():
    img = torch.rand(3, 96, 128)
    old = detector.train_transform(seed=5)
    new = detector.train_transform(seed=5, hide_p=0.0)
    torch.manual_seed(1)
    a_img, a = old(img, _target())
    torch.manual_seed(1)
    b_img, b = new(img, _target())
    assert torch.equal(a_img, b_img) and torch.equal(a["boxes"], b["boxes"])


def test_changed_pixels_lie_inside_big_boxes_only_and_cover_at_most_40_percent():
    hit = 0
    for k in range(40):
        img = torch.rand(3, 96, 128)
        boxes = _target()["boxes"]
        out = detector.hide_parts(img, boxes, random.Random(k))
        assert torch.equal(boxes, _target()["boxes"])
        changed = (out != img).any(dim=0)
        ys, xs = changed.nonzero(as_tuple=True)
        if len(ys):
            hit += 1
            assert int(xs.min()) >= 10 and int(xs.max()) < 90 and int(ys.min()) >= 10 and int(ys.max()) < 70
            assert int(changed.sum()) <= 0.40 * 80 * 60
        assert not changed[20:40, 100:120].any()  # the 20 px box is never touched
    assert 5 < hit < 40  # each big box is painted with chance 0.5


def test_transform_keeps_boxes_and_labels_and_paints_only_inside_boxes():
    t = detector.train_transform(**PLAIN, seed=0, hide_p=1.0, log=QUIET)
    plain = detector.train_transform(**PLAIN, seed=0)
    hit = 0
    for k in range(20):
        img = torch.rand(3, 96, 128)
        torch.manual_seed(k)
        ref, ref_t = plain(img, _target())
        torch.manual_seed(k)
        out, tgt = t(img, _target())
        assert torch.equal(tgt["boxes"], ref_t["boxes"]) and torch.equal(tgt["labels"], ref_t["labels"])
        changed = (out != ref).any(dim=0)
        inside = torch.zeros_like(changed)
        for x0, y0, x1, y1 in ref_t["boxes"].tolist():
            inside[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
        assert not (changed & ~inside).any()
        hit += bool(changed.any())
    assert hit > 0


def test_hide_parts_area_and_aspect_bounds():
    rng = random.Random(3)
    for _ in range(200):
        img = torch.zeros(3, 100, 100)
        out = detector.hide_parts(img, torch.tensor([[0.0, 0.0, 100.0, 100.0]]), rng)
        n = int((out != img).any(dim=0).sum())
        assert n <= 0.40 * 100 * 100


def test_background_only_photo_passes_through():
    t = detector.train_transform(**PLAIN, seed=0, hide_p=1.0, log=QUIET)
    img = torch.rand(3, 48, 64)
    out, tgt = t(img, {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)})
    assert out.shape[0] == 3 and len(tgt["boxes"]) == 0


def test_state_and_reseed_include_the_hide_generator():
    t = detector.train_transform(**PLAIN, seed=2, hide_p=0.8, log=QUIET)
    photos = [torch.rand(3, 96, 128) for _ in range(6)]
    state = t.get_state()
    assert len(state) == 4

    def run():
        torch.manual_seed(4)
        return [t(p, _target())[0] for p in photos]
    first = run()
    t.set_state(state)
    assert all(torch.equal(x, y) for x, y in zip(first, run()))
    t.set_state(state[:3])  # resume files saved before task 29n still load
    t.set_state(state[:2])


def test_hidden_image_is_fixed_and_grey_inside_big_boxes():
    pil = Image.new("RGB", (200, 100), (255, 0, 0))
    boxes = (("shoes", (0.1, 0.1, 0.6, 0.9)), ("keys", (0.8, 0.1, 0.88, 0.3)))  # 100x80 px and 16x20 px
    a, b = detector.hidden_image(pil, boxes, 7), detector.hidden_image(pil, boxes, 7)
    assert a.size == pil.size and a.tobytes() == b.tobytes()
    grey = [(x, y) for x in range(200) for y in range(100) if a.getpixel((x, y)) == (128, 128, 128)]
    assert len(grey) == 50 * 40  # 25% of the big box
    assert all(20 <= x < 120 and 10 <= y < 90 for x, y in grey)
    assert pil.getpixel((0, 0)) == (255, 0, 0)  # the original is not changed


def test_training_with_hide_runs_logs_and_report_line(tmp_path):
    samples = _mixed_samples(tmp_path)
    lines = []
    model, hist = detector.train_detector(samples, epochs=1, log=lines.append, hide_p=1.0, **KW)
    assert len(hist) == 1 and any("partly hiding objects" in m for m in lines)
    plain = detector.predict_samples(model, samples)
    hidden = detector.predict_samples(model, samples, hidden=True)
    text = detector.format_hidden(plain, hidden)
    assert "partly hidden" in text and "keys" in text and "shoes" in text


def test_resume_mid_run_gives_same_weights(tmp_path):
    samples = _mixed_samples(tmp_path)
    kw = dict(KW, hide_p=0.5)
    straight, _ = detector.train_detector(samples, epochs=3, log=QUIET, **kw)
    path = str(tmp_path / "resume.pt")
    with pytest.raises(_Stop):
        detector.train_detector(samples, epochs=3, resume_path=path, log=_stop_before("epoch 2/3"), **kw)
    msgs = []
    resumed, _ = detector.train_detector(samples, epochs=3, resume_path=path, log=msgs.append, **kw)
    assert any("resum" in m for m in msgs)
    assert _gap(straight, resumed) < 1e-5


def test_recipe_and_retrain_args_include_hide_only_when_on():
    assert "hide_p" not in retrain.recipe_of(dict(epochs=3))  # saved noise floors stay valid
    assert retrain.recipe_of(dict(epochs=3, hide_p=0.3))["hide_p"] == 0.3


def test_hide_decision_rule():
    helped = (0.03, (0.01, 0.05), "helped")
    same = (0.0, (-0.005, 0.01), "no clear difference")
    drop = (-0.02, (-0.04, -0.011), "hurt")
    ok_keys = {"keys": (-0.01, -0.03, 0.01)}
    bad_keys = {"keys": (-0.03, -0.06, 0.0)}
    assert detector.hide_decision(same, None, None, None, helped, ok_keys)[0] is True
    assert detector.hide_decision(drop, None, None, None, helped, ok_keys)[0] is False  # validation
    assert detector.hide_decision(same, None, None, None, same, ok_keys)[0] is False  # no hidden gain
    assert detector.hide_decision(same, None, None, None, helped, bad_keys)[0] is False  # keys dropped
    assert detector.hide_decision(None, None, None, None, helped, ok_keys)[0] is False
    assert "hide" in detector.CHANGES


def test_compare_checkpoints_hide_rows(tmp_path):
    samples = _mixed_samples(tmp_path)
    for name, p in (("a.pt", 0.0), ("b.pt", 1.0)):
        model, hist = detector.train_detector(samples, epochs=1, log=QUIET, hide_p=p, **KW)
        detector.save_detector(model, str(tmp_path / name), hist)
    lines = detector.compare_checkpoints(str(tmp_path / "a.pt"), str(tmp_path / "b.pt"),
                                         samples[:2], samples[2:], change="hide")
    text = "\n".join(lines)
    assert "partly hidden (test)" in text and "per object (partly hidden)" in text
    assert "--hide-p" in lines[-1]


def test_notebook_has_step_6f_behind_run_experiments():
    # task 29o: the flags live once in the EXPERIMENTS list; the 6f cell runs that entry
    nb = json.load(open("notebooks/spatial_colab.ipynb"))
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    plan = next(k for k, s in enumerate(srcs) if s.lstrip().startswith("import shutil") and "EXPERIMENTS = [" in s)
    assert '("hide", "--hide-p 0.3", "hide")' in srcs[plan]
    i = next(k for k, s in enumerate(srcs) if s.startswith('run_experiment("hide")'))
    assert srcs[i - 1].startswith("## 6f.")
    assert srcs[plan].index('("hide"') > srcs[plan].index("--rfs-thresh 0.5 --paste-balance")
    save = next(k for k, s in enumerate(srcs) if s.startswith("## 8. Save"))
    assert plan < i < save


def test_retrain_args_pass_hide_through(tmp_path):
    import argparse
    p = argparse.ArgumentParser()
    retrain._train_args(p)
    a = p.parse_args(["--models-dir", str(tmp_path), "--root", str(tmp_path), "--hide-p", "0.3"])
    assert retrain._data(a, QUIET)[3]["hide_p"] == 0.3
    a = p.parse_args(["--models-dir", str(tmp_path), "--root", str(tmp_path)])
    assert "hide_p" not in retrain._data(a, QUIET)[3]

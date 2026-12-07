"""Task 29l: optional cool-down of the kept weights at a linearly falling learning rate."""
import pytest
import torch

from claudeknows import detector, retrain
from tests.test_resume_workers import _Stop, _gap, _stop_before
from tests.test_zoom_ema import _samples

# 2 photos per batch, 2 batches per epoch, warm-up 1 step; EMA on so its reset is exercised too
KW = dict(batch_size=2, pretrained=False, max_batches=2, device="cpu", warmup=1, ema_decay=0.9,
          patience=2)
QUIET = lambda *_: None  # noqa: E731


def _fake_val(monkeypatch, values):
    """Validation mAP returns `values` in order (one per validation call)."""
    seq = list(values)
    monkeypatch.setattr(detector, "mean_ap", lambda *a, **k: seq.pop(0))
    return seq


def _record_lrs(monkeypatch):
    lrs = []
    orig = torch.optim.SGD.step

    def step(self, *a, **k):
        lrs.append(self.param_groups[0]["lr"])
        return orig(self, *a, **k)
    monkeypatch.setattr(torch.optim.SGD, "step", step)
    return lrs


def test_zero_is_todays_training(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    _fake_val(monkeypatch, [0.5, 0.3, 0.2])
    s0 = {}
    a, ha = detector.train_detector(samples, epochs=4, val_samples=samples, stats=s0, log=QUIET, **KW)
    _fake_val(monkeypatch, [0.5, 0.3, 0.2])
    s1 = {}
    b, hb = detector.train_detector(samples, epochs=4, val_samples=samples, stats=s1, log=QUIET,
                                    cooldown_epochs=0, **KW)
    assert _gap(a, b) == 0 and ha == hb and "cooldown" not in s1 and s0 == s1


def test_early_best_triggers_a_linear_cooldown_to_zero(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    left = _fake_val(monkeypatch, [0.5, 0.3, 0.2, 0.6, 0.7])  # best at epoch 1 of 4, stop after 3
    lrs = _record_lrs(monkeypatch)
    msgs, stats = [], {}
    _, hist = detector.train_detector(samples, epochs=4, val_samples=samples, stats=stats,
                                      log=msgs.append, cooldown_epochs=2, **KW)
    assert not left and len(hist) == 3  # 3 main epochs, then 2 cool-down epochs validated
    lr0 = 0.005 * 2 / 8
    f0 = detector.lr_factor(2, 4 * 2, 1)  # rate right after the best epoch's 2 steps
    cool = lrs[6:]  # 3 epochs x 2 steps, then 4 cool-down steps
    assert len(cool) == 4
    assert cool == pytest.approx([lr0 * f0 * (1 - i / 4) for i in range(4)])
    c = stats["cooldown"]
    assert c["epochs"] == 2 and c["start_factor"] == pytest.approx(f0) and c["kept"] is True
    assert c["before"] == 0.5 and c["after"] == 0.7 and c["val_map"] == [0.6, 0.7]
    assert stats["best_epoch"] == 1  # the main-training record is unchanged
    assert any("best epoch 1 was at" in m and "50.0% -> 70.0% (kept)" in m for m in msgs)


def test_best_at_the_last_epoch_skips_it(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    _fake_val(monkeypatch, [0.1, 0.2, 0.3, 0.4])
    lrs = _record_lrs(monkeypatch)
    msgs, stats = [], {}
    detector.train_detector(samples, epochs=4, val_samples=samples, stats=stats, log=msgs.append,
                            cooldown_epochs=2, **KW)
    assert len(lrs) == 8  # no extra training steps
    assert stats["cooldown"]["skipped"] and stats["cooldown"]["kept"] is False
    assert any("cool-down skipped" in m and "best epoch 4" in m for m in msgs)


def test_no_validation_skips_it(tmp_path):
    samples = _samples(tmp_path)
    msgs, stats = [], {}
    detector.train_detector(samples, epochs=1, stats=stats, log=msgs.append, cooldown_epochs=2, **KW)
    assert stats["cooldown"]["skipped"] == "no validation photos"


def test_worse_cooldown_keeps_the_best_epoch(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    _fake_val(monkeypatch, [0.5, 0.3, 0.2])
    plain, _ = detector.train_detector(samples, epochs=4, val_samples=samples, log=QUIET, **KW)
    _fake_val(monkeypatch, [0.5, 0.3, 0.2, 0.4, 0.45])
    msgs, stats = [], {}
    cooled, _ = detector.train_detector(samples, epochs=4, val_samples=samples, stats=stats,
                                        log=msgs.append, cooldown_epochs=2, **KW)
    assert _gap(plain, cooled) < 1e-6  # still epoch 1's weights
    assert stats["cooldown"]["kept"] is False and stats["cooldown"]["after"] == 0.45
    assert any("(not kept)" in m for m in msgs)


def test_resume_in_the_middle_of_the_cooldown(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    vals = [0.5, 0.3, 0.2, 0.6, 0.55]
    _fake_val(monkeypatch, vals)
    straight, _ = detector.train_detector(samples, epochs=4, val_samples=samples, log=QUIET,
                                          cooldown_epochs=2, **KW)
    path = str(tmp_path / "resume.pt")
    _fake_val(monkeypatch, vals)
    with pytest.raises(_Stop):  # cut off after cool-down epoch 1 was saved
        detector.train_detector(samples, epochs=4, val_samples=samples, resume_path=path,
                                log=_stop_before("cool-down epoch 2/2"), cooldown_epochs=2, **KW)
    assert torch.load(path, weights_only=True)["phase"] == "cooldown"
    _fake_val(monkeypatch, vals[4:])
    msgs, stats = [], {}
    resumed, hist = detector.train_detector(samples, epochs=4, val_samples=samples, resume_path=path,
                                            stats=stats, log=msgs.append, cooldown_epochs=2, **KW)
    assert any("1 of 2 cool-down epochs already done" in m for m in msgs)
    assert len(hist) == 3 and stats["cooldown"]["val_map"] == [0.6, 0.55]
    assert _gap(straight, resumed) < 1e-5


def test_old_resume_file_without_cooldown_keys_still_loads(tmp_path):
    samples = _samples(tmp_path)
    path = str(tmp_path / "resume.pt")
    with pytest.raises(_Stop):
        detector.train_detector(samples, epochs=2, resume_path=path, log=_stop_before("epoch 2/2"), **KW)
    ck = torch.load(path, weights_only=True)
    for k in ("best_step", "phase", "cool_epoch", "cool", "cool_sched"):
        ck.pop(k)
    torch.save(ck, path)
    msgs = []
    _, hist = detector.train_detector(samples, epochs=2, resume_path=path, log=msgs.append, **KW)
    assert any("1 of 2 epochs already done" in m for m in msgs) and len(hist) == 2


def test_recipe_includes_cooldown_only_when_on():
    base = dict(epochs=15, batch_size=4)
    assert "cooldown_epochs" not in retrain.recipe_of(base)
    assert "cooldown_epochs" not in retrain.recipe_of({**base, "cooldown_epochs": 0})
    assert retrain.recipe_of({**base, "cooldown_epochs": 2})["cooldown_epochs"] == 2


def test_cooldown_decision_rule():
    same, helped, drop = (0.0, (-0.005, 0.01), "no clear difference"), (0.03, (0.01, 0.05), "helped"), \
        (-0.02, (-0.04, 0.0), "no clear difference")
    assert detector.cooldown_decision(same, helped)[0] is True
    assert detector.cooldown_decision(same, None, None, helped)[0] is True
    assert detector.cooldown_decision(same, None, helped, None)[0] is False  # stress alone is not enough
    assert detector.cooldown_decision(drop, helped, None, helped)[0] is False
    assert detector.cooldown_decision(None, helped)[0] is False
    assert "--cooldown-epochs 2" in detector.cooldown_decision(same, helped)[1]

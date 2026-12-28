"""Task 38: grow runs use the main training recipe, resume safely, and never see the held-back day."""
import inspect

import numpy as np
import pytest
import torch
from PIL import Image

from claudeknows import detector, grow
from claudeknows.detection_data import DetectionDataset
from claudeknows.memory import ObjectMemory
from claudeknows.objects import OBJECT_NAMES

FOUR = list(OBJECT_NAMES) + ["mug"]
QUIET = dict(log=lambda *_: None)


def _photos(folder, names, box=("mug", (0.2, 0.2, 0.7, 0.7))):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, n in enumerate(names):
        px = np.random.default_rng(i).integers(0, 255, (48, 64, 3), dtype=np.uint8)
        Image.fromarray(px).save(folder / n)
        out.append((str(folder / n), [box]))
    return out


def _model(n=4):
    torch.manual_seed(5)
    return detector.build_detector(n, pretrained=False, min_size=64, max_size=96)


def _spy(monkeypatch):
    seen = {}
    real = detector.train_detector

    def spy(samples, **kw):
        seen.update(kw, samples=list(samples))
        return real(samples, **kw)
    monkeypatch.setattr(grow, "train_detector", spy)
    return seen


def _train(model, samples, resume=None, epochs=1, classes=FOUR, log=lambda *_: None, **kw):
    return grow.train(model, samples, classes, epochs=epochs, batch_size=2, device="cpu", max_batches=1,
                      log=log, resume_path=resume, **kw)


def test_grow_train_uses_the_main_recipe_from_the_given_weights(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    samples = _photos(tmp_path / "p", ["a.png", "b.png"])
    model = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    unsure = {samples[0][0]: [(0.8, 0.0, 0.95, 0.15)]}
    trained, hist = _train(model, samples, unsure=unsure)
    assert len(hist) == 1 and np.isfinite(hist[0]) and not trained.training
    assert trained.roi_heads.box_predictor.cls_score.out_features == 5
    assert (trained.transform.min_size[0], trained.transform.max_size) == (64, 96)  # the base model's size
    assert all(torch.equal(seen["init_state"][k], v) for k, v in before.items())
    assert seen["val_samples"] is None and seen["paint_ignored"] and seen["lr"] is None
    assert [s.ignore for s in seen["samples"]] == [tuple(unsure[samples[0][0]]), ()]
    # the main recipe's augmentation: nothing about it is overridden
    known = set(inspect.signature(detector.train_detector).parameters)
    assert set(seen) - {"samples"} <= known and not {"rot_degrees", "rot90_p", "degrade_p"} & set(seen)


def test_unsure_boxes_reach_the_training_photos_painted(tmp_path, monkeypatch):
    samples = _photos(tmp_path / "p", ["a.png", "b.png"])
    box, made = (0.75, 0.0, 0.95, 0.2), []

    class Spy(DetectionDataset):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(detector, "DetectionDataset", Spy)
    _train(_model(), samples, unsure={samples[0][0]: [box]})
    ds = made[0]
    ds.transform = None
    img, target = ds[0]
    assert target["labels"].tolist() == [4]
    spot = img[:, 1:8, 50:59].flatten(1)
    assert torch.allclose(spot, spot[:, :1].expand_as(spot))  # noise replaced by one flat colour


@pytest.mark.parametrize("n,epochs,expected", [(130, 12, 39), (4000, 12, 200), (2, 1, 0)])
def test_warmup_is_at_most_a_tenth_of_a_small_run(tmp_path, monkeypatch, n, epochs, expected):
    seen = {}

    def fake(samples, **kw):
        seen.update(kw)
        return _model(), []
    monkeypatch.setattr(grow, "train_detector", fake)
    grow.train(_model(), [(f"{i}.jpg", []) for i in range(n)], FOUR, epochs=epochs, device="cpu")
    assert seen["warmup"] == expected


def test_interrupted_run_continues_and_other_photos_or_objects_start_fresh(tmp_path, monkeypatch):
    samples = _photos(tmp_path / "p", ["a.png", "b.png"])
    other = _photos(tmp_path / "q", ["a.png", "b.png"])
    resume = tmp_path / "resume.pt"

    class Stop(Exception):
        pass

    def stop_in_epoch_two(msg):
        if msg.startswith("epoch 2/"):
            raise Stop
    with pytest.raises(Stop):
        _train(_model(), samples, resume, epochs=3, log=stop_in_epoch_two)
    said = []
    _, hist = _train(_model(), samples[::-1], resume, epochs=3, log=said.append)  # order doesn't matter
    assert any("1 of 3 epochs already done" in m for m in said) and len(hist) == 3
    assert not any(m.startswith("epoch 1/") for m in said)
    assert resume.exists()  # the caller deletes it after saving
    for kw in (dict(samples=other), dict(samples=samples, classes=list(OBJECT_NAMES) + ["lamp"])):
        kept = resume.read_bytes()
        said = []
        s = [(p, [(kw.get("classes", FOUR)[-1], b) for _, b in bx]) for p, bx in kw["samples"]]
        _train(_model(), s, resume, epochs=3, classes=kw.get("classes", FOUR), log=said.append)
        assert any("different settings: starting fresh" in m for m in said)
        assert any(m.startswith("epoch 1/3") for m in said)
        resume.write_bytes(kept)


def test_default_run_keeps_its_old_resume_settings(tmp_path):
    samples = grow.det_samples(_photos(tmp_path / "p", ["a.png", "b.png"], ("keys", (0.2, 0.2, 0.7, 0.7))))
    path = tmp_path / "r.pt"
    model, _ = detector.train_detector(samples, epochs=1, batch_size=2, pretrained=False, max_batches=1,
                                       device="cpu", resume_path=str(path), keep_resume=True, **QUIET)
    assert set(torch.load(path)["settings"]) == {
        "epochs", "batch_size", "lr", "seed", "composite", "rot_degrees", "rot90_p", "neg_frac", "zoom",
        "ema", "max_batches", "n_train", "n_neg", "warmup"}
    assert model.roi_heads.box_predictor.cls_score.out_features == 4
    assert (model.transform.min_size[0], model.transform.max_size) == detector.IMAGE_SIZE


def test_scores_work_for_a_fourth_object(tmp_path, monkeypatch):
    box = (0.2, 0.2, 0.7, 0.7)
    samples = grow.det_samples(_photos(tmp_path / "p", ["a.png"]))

    class Finder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, images):
            h, w = images[0].shape[-2:]
            b = torch.tensor([[box[0] * w, box[1] * h, box[2] * w, box[3] * h]])
            return [{"boxes": b, "labels": torch.tensor([4]), "scores": torch.tensor([0.9])}]
    model = Finder()
    for tta in (None, "flip"):
        preds = detector.predict_samples(model, samples, classes=FOUR, tta=tta)[0][2]
        assert "mug" in {p[0] for p in preds}
    assert detector.mean_ap(model, samples, classes=FOUR) == pytest.approx(1.0)
    assert detector.best_thresholds(model, samples, classes=FOUR)["mug"] == detector.DEFAULT_CUTOFF
    detector.save_detector(_model(), tmp_path / "m.pt", classes=FOUR)
    assert detector.load_detector(tmp_path / "m.pt")[1] == FOUR


def test_whole_grow_run_no_leak_and_resume_file_removed_after_saving(tmp_path, monkeypatch):
    monkeypatch.setattr(grow, "READY_SIGHTINGS", 3)
    monkeypatch.setattr(grow, "detect", lambda *a, **k: [])
    seen = _spy(monkeypatch)
    models, store = tmp_path / "models", tmp_path / "mem"
    models.mkdir()
    base = _model(3)
    grow.save_checkpoint(base, models / "detector.pt", OBJECT_NAMES)
    mem = ObjectMemory(store)
    for day in ("2026-12-01", "2026-12-02"):
        names = [f"{day}_{i}.png" for i in range(2)]
        _photos(store / "frames", names)
        mem.add("mug", np.ones(4, dtype=np.float32) / 2,
                [{"frame": f"frames/{n}", "box": [0.2, 0.2, 0.7, 0.7], "walk": day} for n in names], day=day)
    resume, real_save = models / "my_things" / "resume.pt", grow.save_checkpoint
    run = lambda: grow.grow(mem, store, models, epochs=1, pretrained=False, device="cpu", max_batches=1,
                            replay_root=tmp_path / "r", **QUIET)

    def crash(*a, **k):
        raise OSError("Drive is full")
    monkeypatch.setattr(grow, "save_checkpoint", crash)
    with pytest.raises(OSError):
        run()
    assert resume.exists()  # saving failed: the finished training is not lost
    monkeypatch.setattr(grow, "save_checkpoint", real_save)
    out = run()
    assert not resume.exists() and out["classes"] == FOUR
    assert {s.path.name[:10] for s in seen["samples"]} == {"2026-12-01"}  # the latest day is held back
    head = "roi_heads.box_predictor.cls_score.weight"
    assert torch.equal(seen["init_state"][head][:4], base.state_dict()[head])  # starts from expand_head's rows
    assert torch.load(models / "my_things" / out["version"])["classes"] == FOUR

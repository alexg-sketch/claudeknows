import json
import pytest

import torch
from PIL import Image

from claudeknows import autobox, detector
from claudeknows import detection_data as dd

_real_build = detector.build_detector


def _folder(tmp_path, name="keys", n=3):
    d = tmp_path / "own" / name
    d.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (160, 120), (i * 40, 90, 30)).save(d / f"v{i}_0001.jpg")
    dd.register_pending(d)
    return d


def fake_detect(image, labels):
    # confident keys box on the first image size, a weak one, and a shoe
    return [("keys", 0.9, (0.1, 0.1, 0.5, 0.5)), ("keys", 0.85, (0.12, 0.1, 0.5, 0.52)),
            ("keys", 0.1, (0.6, 0.6, 0.9, 0.9)), ("shoes", 0.8, (0.5, 0.5, 0.9, 0.9))]


def test_autobox_keeps_confident_boxes_of_expected_object(tmp_path):
    d = _folder(tmp_path)
    stats = autobox.autobox_folder(d, fake_detect, expect="keys", log=lambda *_: None)
    assert stats == {"boxed": 3, "rejected": 0, "boxes": 3}  # NMS merged the near-duplicate
    entry = dd.load_boxes(d)["v0_0001.jpg"]
    assert entry["by"] == "owlv2" and entry["boxes"][0]["label"] == "keys"


def test_together_keeps_all_objects_and_rejects_empty(tmp_path):
    d = _folder(tmp_path, "together", 2)
    autobox.autobox_folder(d, lambda im, l: fake_detect(im, l) if im.getpixel((0, 0))[0] else [],
                           log=lambda *_: None)
    data = dd.load_boxes(d)
    assert data["v0_0001.jpg"]["by"] == "rejected"
    assert {b["label"] for b in data["v1_0001.jpg"]["boxes"]} == {"keys", "shoes"}


def test_rejected_not_used_and_not_pending(tmp_path):
    root = tmp_path
    d = _folder(root, "keys", 2)
    autobox.autobox_folder(d, lambda im, l: [], log=lambda *_: None)
    samples, pending = dd.scan_detection(root)
    assert samples == [] and pending == 0


def test_contact_sheet(tmp_path):
    d = _folder(tmp_path)
    autobox.autobox_folder(d, fake_detect, expect="keys", log=lambda *_: None)
    sheet = autobox.contact_sheet(d, tmp_path / "s.jpg", thumb=100)
    assert (tmp_path / "s.jpg").exists() and sheet.size[0] == 600


def test_average_precision_perfect_and_wrong():
    s = type("S", (), {})()
    gt = [("keys", (0.1, 0.1, 0.5, 0.5))]
    assert detector.average_precision([(s, gt, [("keys", 0.9, (0.1, 0.1, 0.5, 0.5))])], "keys") == 1.0
    assert detector.average_precision([(s, gt, [("keys", 0.9, (0.6, 0.6, 0.9, 0.9))])], "keys") == 0.0
    assert detector.average_precision([(s, gt, [])], "shoes") is None


def test_size_subset_ignores_other_objects():
    s = type("S", (), {})()
    big, small = (0.0, 0.0, 0.6, 0.6), (0.7, 0.7, 0.75, 0.75)
    gt = [("keys", big), ("keys", small)]
    preds = [("keys", 0.9, big)]  # finds the big one, misses the small one
    near = lambda b, _: detector.size_bin(b) == "near (big)"
    far = lambda b, _: detector.size_bin(b) == "far (small)"
    assert detector.average_precision([(s, gt, preds)], "keys", near) == 1.0
    assert detector.average_precision([(s, gt, preds)], "keys", far) == 0.0


def test_augmentation_keeps_boxes_inside_image():
    img = torch.rand(3, 120, 160)
    target = {"boxes": torch.tensor([[40.0, 30.0, 100.0, 90.0]]), "labels": torch.tensor([2])}
    tf = detector.train_transform()
    for _ in range(20):
        out_img, out = tf(img, target)
        assert out_img.shape in {img.shape, (3, 160, 120)}  # a quarter turn swaps width and height
        assert len(out["boxes"]) == len(out["labels"])
        if len(out["boxes"]):
            b = out["boxes"]
            h, w = out_img.shape[-2:]
            assert (b[:, 0] >= 0).all() and (b[:, 2] <= w).all() and (b[:, 3] <= h).all()


def test_train_and_report_end_to_end(tmp_path):
    root = tmp_path / "det"
    folder = root / "web" / "shoes"
    folder.mkdir(parents=True)
    boxes = {}
    for i in range(4):
        Image.new("RGB", (160, 120), (200, 50, 50)).save(folder / f"img{i}.jpg")
        boxes[f"img{i}.jpg"] = {"by": "openimages", "boxes": [
            {"label": "shoes", "box": [0.2, 0.2, 0.7, 0.8]}]}
    dd.save_boxes(folder, boxes)
    samples, _ = dd.scan_detection(root)
    model, hist = detector.train_detector(samples, epochs=1, batch_size=2, pretrained=False,
                                          max_batches=2, device="cpu", log=lambda *_: None)
    assert len(hist) == 1
    ck = tmp_path / "d.pt"
    detector.save_detector(model, ck, hist)
    loaded, classes = detector.load_detector(ck)
    assert classes == ["water_bottle", "keys", "shoes"]
    results = detector.predict_samples(loaded, samples[:2])
    report = detector.build_report(results)
    text = detector.format_report(report)
    assert "by size in photo" in text and "by position" in text and "overall" in text
    found = detector.detect(loaded, Image.open(samples[0].path), min_score=0.0)
    assert all(set(f) == {"label", "score", "box"} for f in found)


def test_lr_factor_warms_up_then_decays():
    f = [detector.lr_factor(i, 1000, 200) for i in range(1000)]
    assert f[0] == pytest.approx(0.005) and f[199] == pytest.approx(1.0)
    assert f[200] == pytest.approx(1.0, abs=0.01)
    assert all(a >= b for a, b in zip(f[200:], f[201:]))  # only goes down after warm-up
    assert f[-1] == pytest.approx(0.02, abs=0.01)
    assert detector.lr_factor(5, 10, 200) > 0  # tiny runs (smoke tests) still work


def _tiny_samples(tmp_path, n=4):
    root = tmp_path / "data"
    folder = root / "own" / "shoes"
    folder.mkdir(parents=True)
    boxes = {}
    for i in range(n):
        Image.new("RGB", (160, 120), (200, 50, 50)).save(folder / f"v{i}_1.jpg")
        boxes[f"v{i}_1.jpg"] = {"by": "openimages", "boxes": [
            {"label": "shoes", "box": [0.2, 0.2, 0.7, 0.8]}]}
    dd.save_boxes(folder, boxes)
    return dd.scan_detection(root)[0]


def test_validation_keeps_best_epoch_and_stops_early(tmp_path, monkeypatch):
    samples = _tiny_samples(tmp_path)
    scores = iter([0.2, 0.5, 0.4, 0.3, 0.1, 0.9])  # best is epoch 2; stop 2 epochs later
    monkeypatch.setattr(detector, "mean_ap", lambda model, s, min_score=0.05, classes=None: next(scores))
    stats = {}
    model, hist = detector.train_detector(
        samples[:2], epochs=6, batch_size=2, pretrained=False, max_batches=1, device="cpu",
        log=lambda *_: None, val_samples=samples[2:], patience=2, stats=stats)
    assert stats["best_epoch"] == 2 and stats["epochs_run"] == 4
    assert stats["val_map"] == [0.2, 0.5, 0.4, 0.3] and len(hist) == 4


def test_cli_train_with_validation(tmp_path, monkeypatch):
    _tiny_samples(tmp_path, n=8)
    monkeypatch.setattr(detector, "build_detector",
                        lambda **kw: _real_build(pretrained=False, min_size=128, max_size=160))
    detector.main(["train", "--root", str(tmp_path / "data"), "--epochs", "1", "--max-batches", "1",
                   "--batch-size", "2", "--no-pretrained", "--out", str(tmp_path / "d.pt")])
    ck = torch.load(tmp_path / "d.pt")
    assert ck["train_stats"]["epochs_run"] == 1 and len(ck["train_stats"]["val_map"]) == 1


def test_ninety_degree_turn_gives_exact_box(monkeypatch):
    for name in ("RandomHorizontalFlip", "RandomAffine", "RandomPerspective"):
        monkeypatch.setattr(detector.v2, name, lambda *a, **k: detector.v2.Identity())
    img = torch.rand(3, 120, 160)
    target = {"boxes": torch.tensor([[40.0, 30.0, 100.0, 90.0]]), "labels": torch.tensor([2])}
    tf = detector.train_transform(rot_degrees=0, rot90_p=1.0, vflip_p=0.0)
    seen = set()
    for _ in range(30):
        out_img, out = tf(img, target)
        assert out_img.shape == (3, 160, 120)  # turned a quarter: width and height swap
        box = tuple(round(float(x)) for x in out["boxes"][0])
        # clockwise or anticlockwise quarter turn of (40,30,100,90) in a 160x120 photo
        assert box in {(30, 60, 90, 120), (30, 40, 90, 100)}
        seen.add(box)
    assert len(seen) == 2


def _fake_results(n_groups, hit_rate):
    from types import SimpleNamespace
    rng = __import__("random").Random(1)
    out = []
    for g in range(n_groups):
        s = SimpleNamespace(source="own", group=f"v{g}", path=f"v{g}.jpg")
        gt = [("keys", (0.0, 0.0, 0.5, 0.5))]
        pred = [("keys", 0.9, (0.0, 0.0, 0.5, 0.5) if rng.random() < hit_rate else (0.6, 0.6, 1.0, 1.0))]
        out.append((s, gt, pred))
    return out


def test_bootstrap_range_wider_with_few_videos():
    few = detector.bootstrap_ci(_fake_results(3, 0.5), ["keys"], n=200)
    many = detector.bootstrap_ci(_fake_results(30, 0.5), ["keys"], n=200)
    assert many["overall"][1] - many["overall"][0] < few["overall"][1] - few["overall"][0]
    assert detector.bootstrap_ci(_fake_results(3, 0.5), ["keys"], n=50) == \
        detector.bootstrap_ci(_fake_results(3, 0.5), ["keys"], n=50)  # seeded


def test_compare_runs_verdicts():
    good, bad = _fake_results(30, 1.0), _fake_results(30, 0.0)
    assert detector.compare_runs(bad, good, ["keys"], n=200)[2] == "helped"
    assert detector.compare_runs(good, bad, ["keys"], n=200)[2] == "hurt"
    assert detector.compare_runs(good, good, ["keys"], n=200)[2] == "no clear difference"
    text = detector.format_report(detector.build_report(good, ["keys"]),
                                  detector.bootstrap_ci(good, ["keys"], n=50))
    assert "range" in text


def test_post_process_works_with_old_and_new_transformers():
    class New:  # transformers 5: only the grounded name exists
        def post_process_grounded_object_detection(self, outputs, threshold, target_sizes):
            return ["new", threshold]

    class Old:
        def post_process_object_detection(self, outputs, threshold, target_sizes):
            return ["old", threshold]
    assert autobox.post_process(New(), None, 0.1, None) == ["new", 0.1]
    assert autobox.post_process(Old(), None, 0.2, None) == ["old", 0.2]


def test_readiness_flags_missing_objects_and_pending(tmp_path):
    d = _folder(tmp_path, "keys", 2)
    samples, pending = dd.scan_detection(tmp_path)
    problems = dd.readiness_problems(samples, pending)
    assert len(problems) == 4  # no bottle, keys or shoe boxes yet, and 2 pending
    assert "2 photos are still waiting" in problems[-1]
    autobox.autobox_folder(d, fake_detect, expect="keys", log=lambda *_: None)
    samples, pending = dd.scan_detection(tmp_path)
    assert [p for p in dd.readiness_problems(samples, pending) if "keys" in p] == []
    assert dd.readiness_problems(samples, pending, objects=("keys",)) == []


def test_checkpoint_remembers_image_size_and_old_ones_still_load(tmp_path):
    model = detector.build_detector(pretrained=False, min_size=320, max_size=400)
    detector.save_detector(model, tmp_path / "new.pt")
    loaded, _ = detector.load_detector(tmp_path / "new.pt")
    assert (loaded.transform.min_size[0], loaded.transform.max_size) == (320, 400)
    ck = torch.load(tmp_path / "new.pt")
    del ck["image_size"]  # saved before sizes were stored
    torch.save(ck, tmp_path / "old.pt")
    loaded, _ = detector.load_detector(tmp_path / "old.pt")
    assert (loaded.transform.min_size[0], loaded.transform.max_size) == detector.OLD_IMAGE_SIZE


def test_fill_missing_adds_only_new_classes_and_never_touches_existing(tmp_path):
    d = _folder(tmp_path, "water_bottle", 2)
    data = dd.load_boxes(d)
    human = {"label": "water_bottle", "box": [0.1, 0.1, 0.5, 0.5]}
    for v in data.values():
        v.update(by="openimages", boxes=[human])
    dd.save_boxes(d, data)

    def detect(image, labels):
        return [("water_bottle", 0.95, (0.1, 0.1, 0.5, 0.5)),   # class already boxed
                ("shoes", 0.9, (0.6, 0.6, 0.9, 0.9)),           # new class: added
                ("keys", 0.9, (0.12, 0.12, 0.45, 0.45)),        # overlaps the human box: skipped
                ("keys", 0.3, (0.7, 0.1, 0.9, 0.3))]            # below 0.4: skipped
    stats = autobox.fill_missing(d, detect, log=lambda *_: None)
    assert stats == {"photos": 2, "added": 2}
    entry = dd.load_boxes(d)["v0_0001.jpg"]
    assert entry["by"] == "openimages" and entry["boxes"][0] == human
    extra = entry["boxes"][1:]
    assert [b["label"] for b in extra] == ["shoes"] and extra[0]["by"] == autobox.EXTRA
    assert autobox.fill_missing(d, detect, log=lambda *_: None)["added"] == 0  # checked once
    assert autobox.contact_sheet(d).size[0] > 0


def test_fill_missing_skips_pending_and_rejected(tmp_path):
    d = _folder(tmp_path, "keys", 2)
    data = dd.load_boxes(d)
    data["v1_0001.jpg"]["by"] = autobox.REJECTED
    dd.save_boxes(d, data)
    calls = []
    autobox.fill_missing(d, lambda im, l: calls.append(1) or [], log=lambda *_: None)
    assert calls == []


class _SeesBigOnly(torch.nn.Module):
    """Fake detector: finds the white square only if it covers >10% of its input."""
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        out = []
        for im in images:
            mask = im.min(0).values > 0.9
            h, w = mask.shape
            if mask.float().mean() > 0.1:
                ys, xs = torch.where(mask)
                out.append({"boxes": torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]).float(),
                            "labels": torch.tensor([1]), "scores": torch.tensor([0.9])})
            else:
                out.append({"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
                            "scores": torch.zeros(0)})
        return out


def test_tiles_find_small_object_and_map_it_back():
    pytest.importorskip("ensemble_boxes")
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((255, 255, 255), (130, 10, 170, 40))  # 6% of the photo, 17% of a tile
    model = _SeesBigOnly()
    assert detector.detect(model, img) == []
    assert detector.detect_tta(model, img) == []
    found = detector.detect_tta(model, img, tiles=True)
    assert len(found) == 1 and found[0]["label"] == "water_bottle"
    got = found[0]["box"]
    for g, want in zip(got, (0.65, 0.1, 0.85, 0.4)):
        assert abs(g - want) < 0.02


def test_unmirror_is_exact_and_tta_restores_model_size():
    pytest.importorskip("ensemble_boxes")
    assert detector._unmirror((0.1, 0.2, 0.3, 0.4)) == pytest.approx((0.7, 0.2, 0.9, 0.4))
    model = _SeesBigOnly()
    model.transform = type("T", (), {"min_size": (640,), "max_size": 960})()
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    found = detector.detect_tta(model, img)
    assert found and model.transform.min_size == (640,) and model.transform.max_size == 960

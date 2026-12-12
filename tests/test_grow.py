import torch
from PIL import Image

from claudeknows import grow
from claudeknows.detector import build_detector, load_detector
from claudeknows.memory import ObjectMemory


def test_ready_objects_needs_photos_on_two_days_and_skips_originals():
    counts = {"lamp": (30, 2), "mug": (40, 1), "shoe": (99, 9), "plant": (3, 1)}
    assert grow.ready_objects(counts) == ["lamp"]
    assert grow.ready_objects(counts, have=["plant"]) == ["lamp", "plant"]


def test_class_list_keeps_previous_order():
    assert grow.class_list(["water_bottle", "keys", "shoes", "lamp"], ["mug", "lamp"]) == \
        ["water_bottle", "keys", "shoes", "lamp", "mug"]


def test_split_holds_back_latest_day_of_new_objects():
    frames = {"a.jpg": {"boxes": [("lamp", (0, 0, 1, 1))], "days": {"lamp": "2026-12-01"}},
              "b.jpg": {"boxes": [("lamp", (0, 0, 1, 1))], "days": {"lamp": "2026-12-02"}},
              "c.jpg": {"boxes": [("mug", (0, 0, 1, 1))], "days": {"mug": "2026-12-02"}}}
    train, test = grow.split_frames(frames, ["lamp", "mug"])
    assert [p for p, _ in test] == ["b.jpg"] and [p for p, _ in train] == ["a.jpg", "c.jpg"]


def test_should_promote_rules():
    base = {"water_bottle": 0.6, "keys": 0.3, "shoes": 0.7}
    assert grow.should_promote({"water_bottle": 0.6, "keys": 0.31, "shoes": 0.69}, base)[0]
    assert not grow.should_promote({"water_bottle": 0.6, "keys": 0.2, "shoes": 0.7}, base)[0]
    assert not grow.should_promote(base, {})[0]


def test_expand_head_copies_shared_class_rows():
    torch.manual_seed(0)
    base = build_detector(3, pretrained=False)
    new = build_detector(4, pretrained=False)
    grow.expand_head(new, base.state_dict(), ["water_bottle", "keys", "shoes"],
                     ["water_bottle", "keys", "shoes", "lamp"])
    b, n = base.state_dict(), new.state_dict()
    w = "roi_heads.box_predictor.cls_score.weight"
    assert torch.equal(n[w][:4], b[w][:4])
    bb = "roi_heads.box_predictor.bbox_pred.weight"
    assert torch.equal(n[bb][:16], b[bb][:16])
    k = "backbone.body.0.0.weight"
    assert torch.equal(n[k], b[k])


def test_grow_end_to_end_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(grow, "READY_SIGHTINGS", 3)
    models = tmp_path / "models"
    models.mkdir()
    base = build_detector(3, pretrained=False, min_size=64, max_size=96)
    grow.save_checkpoint(base, models / "detector.pt", ["water_bottle", "keys", "shoes"])
    store = tmp_path / "mem"
    mem = ObjectMemory(store)
    (store / "frames").mkdir()
    for day in ("2026-12-01", "2026-12-02"):
        sights = []
        for i in range(2):
            name = f"frames/{day}_{i}.jpg"
            im = Image.new("RGB", (64, 48), "white")
            im.paste((30, 30, 30), (10, 10, 30, 30))
            im.save(store / name)
            sights.append({"frame": name, "box": [10 / 64, 10 / 48, 30 / 64, 30 / 48], "walk": day})
        mem.add("desk lamp", torch.ones(4).numpy() / 2, sights, day=day)
    out = grow.grow(mem, store, models, epochs=1, pretrained=False, device="cpu", log=lambda *_: None)
    assert out["trained"] and out["classes"] == ["water_bottle", "keys", "shoes", "desk lamp"]
    assert not out["promoted"]  # no gold set: never replaces anything
    assert not (models / "my_things" / "my_things.pt").exists()
    model, classes = load_detector(models / "my_things" / out["version"])
    assert classes[-1] == "desk lamp" and model.thresholds["desk lamp"] == grow.STRICT_CUT

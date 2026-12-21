"""Task 29r: what kind of mistakes the detector makes (TIDE-style breakdown, report only)."""
from claudeknows import detector
from claudeknows.detector import biggest_problem, error_breakdown, format_errors, format_errors_side

BOX = (0.1, 0.1, 0.5, 0.5)  # 16% of the photo: "near (big)"
SMALL = (0.8, 0.8, 0.9, 0.9)  # 1%: "far (small)"
CLASSES = ("water_bottle", "keys", "shoes")


def run(gt, preds, cuts=None):
    return error_breakdown([(None, gt, preds)], CLASSES, cuts)


def gt_side(t):
    return t["found"], t["loose box"], t["called another object"], t["missed"]


def test_found_and_missed():
    t = run([("keys", BOX), ("keys", SMALL)], [("keys", 0.9, BOX)])["keys"]
    assert gt_side(t) == (1, 0, 0, 1)
    assert t["missed by size"]["far (small)"] == 1
    assert sum(t["extra"].values()) == 0


def test_loose_box_both_sides():
    loose = (0.1, 0.1, 0.3, 0.6)  # IoU with BOX about 0.39
    t = run([("keys", BOX)], [("keys", 0.9, loose)])["keys"]
    assert gt_side(t) == (0, 1, 0, 0) and t["extra"]["loose box"] == 1


def test_called_another_object():
    out = run([("keys", BOX)], [("shoes", 0.9, BOX)])
    assert gt_side(out["keys"]) == (0, 0, 1, 0)
    assert out["shoes"]["extra"]["called another object"] == 1 and out["shoes"]["boxes"] == 0


def test_duplicate_background_and_other():
    near_dup = (0.1, 0.1, 0.5, 0.45)
    far_away = (0.6, 0.0, 0.7, 0.1)
    other = (0.3, 0.3, 0.7, 0.7)  # IoU < 0.1 with nothing? overlaps BOX a little, but < 0.1 IoU is false
    t = run([("keys", BOX)], [("keys", 0.9, BOX), ("keys", 0.8, near_dup), ("keys", 0.7, far_away)])["keys"]
    assert gt_side(t) == (1, 0, 0, 0)
    assert t["extra"]["duplicate"] == 1 and t["extra"]["on the background"] == 1
    # a box overlapping a found box by IoU 0.1-0.5 is not loose (that gt is already found): "other"
    t = run([("keys", BOX)], [("keys", 0.9, BOX), ("keys", 0.5, other)])["keys"]
    assert detector.iou(other, BOX) >= 0.1 and t["extra"]["other"] == 1


def test_loose_counted_once_per_gt():
    a, b = (0.1, 0.1, 0.3, 0.6), (0.1, 0.1, 0.6, 0.3)
    t = run([("keys", BOX)], [("keys", 0.9, a), ("keys", 0.8, b)])["keys"]
    assert t["extra"]["loose box"] == 1 and t["extra"]["other"] == 1 and t["loose box"] == 1


def test_perfect_set_and_cutoff():
    gt = [("keys", BOX), ("shoes", SMALL)]
    out = run(gt, [("keys", 0.9, BOX), ("shoes", 0.6, SMALL)])
    for c in ("keys", "shoes"):
        assert out[c]["found"] == out[c]["boxes"] == 1 and sum(out[c]["extra"].values()) == 0
    out = run(gt, [("keys", 0.9, BOX), ("shoes", 0.6, SMALL)], cuts={"shoes": 0.7})
    assert out["shoes"]["missed"] == 1 and sum(out["shoes"]["extra"].values()) == 0
    # below the default 0.5 cut-off: ignored, not a false alarm
    assert sum(run([], [("keys", 0.3, BOX)])["keys"]["extra"].values()) == 0


def test_gt_box_in_exactly_one_bucket():
    images = []
    for i in range(30):
        gt = [("keys", BOX), ("keys", SMALL), ("shoes", (0.5, 0.0, 0.9, 0.4))]
        preds = [("keys", 0.9, BOX)] if i % 3 == 0 else [("keys", 0.6, (0.1, 0.1, 0.3, 0.6))]
        if i % 2:
            preds.append(("water_bottle", 0.8, SMALL))
        images.append((None, gt, preds))
    out = error_breakdown(images, CLASSES)
    for t in out.values():
        assert sum(gt_side(t)) == t["boxes"]
        assert sum(t["missed by size"].values()) == t["missed"]


def table(found, missed, small, loose=0, bg=0, boxes=None):
    t = detector._empty_errors()
    t.update({"found": found, "missed": missed, "loose box": loose})
    t["boxes"] = boxes if boxes is not None else found + missed + loose
    t["missed by size"]["far (small)"] = small
    t["extra"]["on the background"] = bg
    return t


def test_format_names_biggest_problem_and_too_few():
    tab = {"keys": table(22, 11, 8, loose=6, bg=3, boxes=40), "shoes": table(5, 3, 0)}
    text = format_errors(tab, "title")
    assert "keys (40 boxes): found 22, loose box 6, called another object 0, missed 11 (8 small/far)" in text
    assert "extra: 3 on background" in text
    assert "biggest problem: missed (mostly small/far) -> 29m practise keys / --zoom-crop-p" in text
    assert "shoes (8 boxes)" in text and "(too few boxes to say)" in text
    assert biggest_problem(tab["shoes"]) is None
    assert biggest_problem(table(30, 2, 0, bg=9))[0] == "on the background"
    assert biggest_problem(table(30, 0, 0)) is None
    assert "biggest problem" not in format_errors(tab, hints=False)
    side = format_errors_side(tab, tab, "A", "B")
    assert len(side) == 6 and side[1].startswith("    A: found 22")

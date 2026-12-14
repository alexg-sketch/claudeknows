import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PI = Path(__file__).resolve().parents[1] / "pi"


def _load(name):
    sys.path.insert(0, str(PI))
    try:
        spec = importlib.util.spec_from_file_location(name, PI / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(PI))


def test_record_keeps_sharp_new_views_only(tmp_path):
    rec = _load("record")
    grab, _ = rec.fake_camera()
    a = grab()
    ok, h = rec.keep(a, None)
    assert ok
    assert rec.keep(a, h)[0] is False  # same view again
    assert rec.keep(np.full((100, 100, 3), 128, np.uint8), None)[0] is False  # flat = blurry
    assert rec.run(0.02, tmp_path, every=0.0, test=True, log=lambda *_: None) >= 1
    assert list(tmp_path.glob("*/*.jpg"))


def test_recognise_cutoffs_and_description():
    r = _load("recognise")
    meta = {"classes": ["water_bottle", "keys", "shoes", "lamp"], "thresholds": {"lamp": 0.9}}
    res = r.found([[0, 0, 40, 40], [80, 0, 100, 20]], [4, 2], [0.8, 0.6], meta, 100, 100)
    assert [f[0] for f in res] == ["keys"]  # lamp below its strict cut-off
    assert r.describe(res[0]) == "keys (0.60) right, middle"


def test_export_runs_with_onnxruntime(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from claudeknows import export_pi, grow
    from claudeknows.detector import build_detector
    model = build_detector(4, pretrained=False, min_size=64, max_size=96)
    grow.save_checkpoint(model, tmp_path / "m.pt", ["water_bottle", "keys", "shoes", "lamp"],
                         thresholds={"lamp": 0.9})
    onnx_path, json_path = export_pi.export(tmp_path / "m.pt", tmp_path / "pi" / "my_things", size=(64, 96))
    r = _load("recognise")
    sess, meta = r.load(str(tmp_path / "pi" / "my_things"))
    assert meta["classes"][-1] == "lamp"
    out = r.run_once(sess, meta, np.random.default_rng(0).integers(0, 255, (120, 160, 3)).astype(np.uint8))
    assert isinstance(out, list)

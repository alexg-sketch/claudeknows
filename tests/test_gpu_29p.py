"""Task 29p: stop training notebooks when Colab gave no GPU; record which device trained a model."""
import json
from pathlib import Path

import torch

from claudeknows import detector
from tests.test_zoom_ema import _samples

NB = Path(__file__).resolve().parent.parent / "notebooks"
TRAINING = ("spatial_colab.ipynb", "learning_loop.ipynb", "grow_detector.ipynb")
INFERENCE = ("try_spatial.ipynb", "gold_set.ipynb", "discover_room.ipynb", "daily_discovery.ipynb")


def _cells(name):
    nb = json.loads((NB / name).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _run_guard(first_cell, cuda):
    """Run the GPU check part of a first cell with a fake torch."""
    start = first_cell.index("import torch")
    code = first_cell[start:].replace("import torch\n", "", 1)
    code = code.split("\nREPO = ")[0]  # try_spatial clones in its first cell, after the check

    class Props:
        total_memory = 15e9

    class Cuda:
        is_available = staticmethod(lambda: cuda)
        get_device_name = staticmethod(lambda i: "Tesla T4")
        get_device_properties = staticmethod(lambda i: Props())

    out = []
    exec(code, {"torch": type("T", (), {"cuda": Cuda}), "print": lambda *a: out.append(" ".join(map(str, a)))})
    return out


def test_training_notebooks_stop_without_gpu_before_cloning():
    import pytest
    for name in TRAINING:
        cells = _cells(name)
        assert "ALLOW_CPU = False" in cells[0] and "raise SystemExit(" in cells[0], name
        assert "git clone" not in cells[0], name
        assert any("git clone" in c for c in cells[1:]), name
        with pytest.raises(SystemExit) as stop:
            _run_guard(cells[0], cuda=False)
        assert "No GPU in this session" in str(stop.value) and "ALLOW_CPU = True" in str(stop.value)
        assert _run_guard(cells[0], cuda=True) == ["GPU: Tesla T4, 15.0 GB"]
        ok = _run_guard(cells[0].replace("ALLOW_CPU = False", "ALLOW_CPU = True"), cuda=False)
        assert "ALLOW_CPU = True" in ok[0]


def test_inference_notebooks_only_warn():
    for name in INFERENCE:
        first = _cells(name)[0]
        assert "ALLOW_CPU" not in first and "SystemExit(\"No GPU" not in first, name
        assert _run_guard(first, cuda=False) == ["No GPU: this still works, just slower"], name


def test_cpu_training_records_device_and_amp(tmp_path):
    samples = _samples(tmp_path)
    stats = {}
    model, hist = detector.train_detector(samples, epochs=1, batch_size=2, pretrained=False,
                                          max_batches=1, device="cpu", warmup=1, stats=stats,
                                          log=lambda *_: None)
    assert stats["device"] == "cpu" and stats["amp"] is False
    ck = tmp_path / "m.pt"
    detector.save_detector(model, ck, hist, extra={"train_stats": stats})
    assert torch.load(ck)["train_stats"]["device"] == "cpu"
    old = torch.load(ck)
    del old["train_stats"]  # a checkpoint from before 29p
    torch.save(old, tmp_path / "old.pt")
    detector.load_detector(tmp_path / "old.pt")


def test_device_name_without_cuda():
    assert detector.device_name("cpu") == "cpu"
    if not torch.cuda.is_available():
        assert detector.device_name("cuda") == "cpu"


def test_device_not_in_recipe():
    from claudeknows import retrain
    assert "device" not in retrain.recipe_of({"epochs": 2}, False, None)

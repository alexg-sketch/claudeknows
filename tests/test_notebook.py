import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "train_colab.ipynb"


def test_colab_notebook_is_valid_and_uses_real_commands():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cmd in ("claudeknows.train", "claudeknows.evaluate", "claudeknows.predict"):
        assert cmd in code


def test_objects_notebook_uses_real_commands_and_no_personal_data():
    nb = json.loads((NB.parent / "objects_colab.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cmd in ("claudeknows.openimages", "claudeknows.objects", "claudeknows.train_objects",
                "claudeknows.predict", "evaluate_objects"):
        assert cmd in code
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")  # the Python cells at least parse
    assert "git add" not in code and "git push" not in code  # footage never leaves Colab


def test_spatial_notebook_uses_real_commands_and_no_personal_data():
    nb = json.loads((NB.parent / "spatial_colab.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cmd in ("claudeknows.detection_data download", "claudeknows.detection_data import",
                "claudeknows.autobox run", "claudeknows.detector train",
                "claudeknows.detector report", "claudeknows.distance check", "draw_results"):
        assert cmd in code
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")
    assert "git add" not in code and "git push" not in code


def test_spatial_notebook_saves_model_to_drive():
    nb = json.loads((NB.parent / "spatial_colab.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "claudeknows_models" in code and "detector.pt" in code


def test_try_notebook_loads_saved_model_without_training():
    nb = json.loads((NB.parent / "try_spatial.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for name in ("load_detector", "detect", "depth_models", "estimate_distances", "draw_results",
                 "claudeknows_models/detector.pt"):
        assert name in code
    assert "detector train" not in code  # quick: no training here
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")
    assert "git add" not in code and "git push" not in code


def test_notebooks_open_iphone_photos_and_save_before_trying():
    for name in ("spatial_colab.ipynb", "try_spatial.ipynb"):
        nb = json.loads((NB.parent / name).read_text())
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "open_photo(" in code and "Image.open(name)" not in code
    nb = json.loads((NB.parent / "spatial_colab.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    save = next(i for i, s in enumerate(code) if "claudeknows_models" in s)
    upload = next(i for i, s in enumerate(code) if "open_photo(" in s)
    assert save < upload  # a bad photo can't stop the model being saved


def test_learning_loop_notebook_runs_loop_and_asks_questions_last():
    nb = json.loads((NB.parent / "learning_loop.ipynb").read_text())
    assert nb["nbformat"] == 4
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    code = "\n".join(cells)
    for name in ("loop.run_loop", "colab_label_fn", "colab_retrain_fn", "claudeknows_models",
                 "claudeknows_photos", "open_questions", "loop.answer", "on_click"):
        assert name in code
    ask = cells[-1]  # the questions come last: nothing after them depends on clicks
    assert "question_widget" in ask and "run_loop" not in ask
    assert "score" not in ask and "why" not in ask  # the view does not nudge the answer
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")
    assert "git add" not in code and "git push" not in code


# --- task 29h: a failing notebook step stops "Run all" ---------------------------------------

ALL_NOTEBOOKS = sorted(NB.parent.glob("*.ipynb"))


def _code_cells(path):
    nb = json.loads(path.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_no_notebook_runs_commands_that_cannot_stop_run_all():
    assert len(ALL_NOTEBOOKS) >= 6
    for path in ALL_NOTEBOOKS:
        cells = _code_cells(path)
        assert "def step(" in cells[0], path.name  # helper defined before anything runs
        for line in "\n".join(cells).splitlines():
            s = line.lstrip()
            assert not s.startswith(("!python", "!pip", "!git clone", "!git fetch")), (path.name, s)
            if s.startswith("step(f"):
                assert "shlex.quote(" in s or "{EPOCHS}" in s, (path.name, s)


def _helper_source():
    first = _code_cells(NB.parent / "spatial_colab.ipynb")[0]
    start = first.index("# --- step helper")
    end = first.index("# --- end step helper ---")
    return first[start:end]


class _FakeShell:
    def __init__(self, exit_code):
        self.exit_code, self.user_ns, self.ran = exit_code, {}, []

    def system(self, cmd):
        self.ran.append(cmd)
        self.user_ns["_exit_code"] = self.exit_code


def _helper_with(shell):
    ns = {"get_ipython": lambda: shell}
    exec(_helper_source(), ns)
    return ns["step"]


def test_step_helper_passes_on_success_and_stops_on_failure():
    import pytest
    ok = _FakeShell(0)
    _helper_with(ok)("python -m claudeknows.detector report", "test report")
    assert ok.ran == ["python -m claudeknows.detector report"]
    with pytest.raises(SystemExit) as stop:
        _helper_with(_FakeShell(2))("python -m claudeknows.detector train", "train the detector")
    msg = str(stop.value)
    assert "train the detector" in msg and "exit code 2" in msg and "Run all" in msg


def test_every_notebook_has_the_same_step_helper():
    helper = _helper_source()
    for path in ALL_NOTEBOOKS:
        assert helper in _code_cells(path)[0], path.name


def test_discover_notebook_uses_real_functions_and_no_personal_data():
    nb = json.loads((NB.parent / "discover_room.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    from claudeknows import discover
    for name in ("owl_objects", "siglip_model", "vocabulary", "open_images_names", "photo_list",
                 "discover", "save_report", "summary_lines"):
        assert f"discover.{name}(" in code and hasattr(discover, name)
    assert "claudeknows_models/discovery" in code.replace('{MODELS}', 'claudeknows_models')
    assert "detector train" not in code and "retrain" not in code  # a report only
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), "notebook", "exec")
    assert "git add" not in code and "git push" not in code


def _code(name):
    nb = json.loads((NB.parent / name).read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    lines = [l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l
             for l in code.splitlines()]
    compile("\n".join(lines), name, "exec")
    assert "git add" not in code and "git push" not in code
    return code


def test_daily_discovery_notebook_uses_real_functions():
    code = _code("daily_discovery.ipynb")
    from claudeknows import daily, discover, library
    for mod, names in ((daily, ("new_footage", "process_objects", "mark_processed", "guess_accuracy",
                                "load_questions", "answer", "question_text", "apply_phone_answers",
                                "write_phone_quiz")),
                       (library, ("build_library", "load_library", "credits")),
                       (discover, ("owl_objects", "siglip_model", "discover", "save_report"))):
        for n in names:
            assert hasattr(mod, n) and f"{mod.__name__.split('.')[-1]}.{n}(" in code
    assert "object_memory" in code and "robot_footage" in code
    from claudeknows import language
    for n in ("qwen_chat", "ask", "hf_token", "short_label"):
        assert hasattr(language, n) and f"language.{n}(" in code
    assert "qwen=qwen" in code and "daily.pick_accuracy(" in code


def test_grow_notebook_uses_real_functions_and_never_overwrites_detector():
    code = _code("grow_detector.ipynb")
    from claudeknows import export_pi, grow
    assert "grow.grow(" in code and hasattr(grow, "grow")
    assert "export_pi.export(" in code and hasattr(export_pi, "export")
    assert "detector.pt" not in code  # only my_things/ is written

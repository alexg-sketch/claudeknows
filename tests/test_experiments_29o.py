"""Task 29o: one experiment per Colab session (resumable), a seed twin, and wider ranges for
several experiments judged at once."""
import json
import os

import pytest
from PIL import Image

from claudeknows import detection_data as dd
from claudeknows import detector

QUIET = lambda *_: None  # noqa: E731
NB = os.path.join(os.path.dirname(__file__), "..", "notebooks", "spatial_colab.ipynb")
EXPS = [("seed", "--seed 1", "seed"), ("composite", "--composite 0.3", "composite"),
        ("degrade", "--degrade-p 0.3", "degrade")]


def _results(n=40, a_hits=10, b_hits=35):
    """Fake (sample, gt, preds) lists for A and B over the same photos: B finds more shoes."""
    out_a, out_b = [], []
    box = (0.2, 0.2, 0.6, 0.6)
    for i in range(n):
        s = dd.DetSample(f"web/shoes/{i}.jpg", 0, "web", str(i), "shoes", (("shoes", box),), "openimages")
        gt = [("shoes", box)]
        out_a.append((s, gt, [("shoes", 0.9, box)] if i < a_hits else [("shoes", 0.8, (0.7, 0.7, 0.9, 0.9))]))
        out_b.append((s, gt, [("shoes", 0.9, box)] if i < b_hits else [("shoes", 0.8, (0.7, 0.7, 0.9, 0.9))]))
    return out_a, out_b


def test_range_level_and_percentiles():
    assert detector.range_percentiles(1) == (2.5, 97.5)
    assert detector.range_percentiles(5) == (0.5, 99.5)
    assert detector.range_level(5) == "99% range, 5 experiments"
    assert detector.range_level(1) == "95% range, 1 experiment"


def test_more_tests_give_a_range_at_least_as_wide():
    a, b = _results()
    one = detector.paired_differences(a, b, ("shoes",), n=300)
    assert one == detector.paired_differences(a, b, ("shoes",), n=300, n_tests=1)
    five = detector.paired_differences(a, b, ("shoes",), n=300, n_tests=5)
    for name in ("overall", "shoes"):
        assert five[name][0] == one[name][0]  # same difference
        assert five[name][1] <= one[name][1] and five[name][2] >= one[name][2]
    assert detector.compare_runs(a, b, ("shoes",), n=300) == detector.compare_runs(a, b, ("shoes",), n=300, n_tests=1)


def test_gain_within_seed_noise_is_no_clear_difference():
    assert detector.verdict(0.01, 0.05) == "helped"
    assert detector.verdict(0.01, 0.05, 0.03, None) == "helped"
    v = detector.verdict(0.01, 0.05, 0.03, 0.04)
    assert v.startswith("no clear difference") and "4.0-point gap between two seeds" in v
    assert detector.verdict(0.01, 0.05, 0.05, 0.04) == "helped"
    assert detector.verdict(-0.05, -0.01, -0.03, 0.04) == "hurt"  # only "helped" needs to beat it


def test_seed_noise_file_round_trip_and_mismatch(tmp_path):
    path = str(tmp_path / "exp" / "seed_noise.json")
    meta = detector.noise_meta(15, None, "")
    detector.save_seed_noise(path, {"validation": -0.02, "your footage (test)": 0.03, "x": None}, meta)
    noise, note = detector.load_seed_noise(path, meta)
    assert note is None and noise == {"validation": 0.02, "your footage (test)": 0.03}
    noise, note = detector.load_seed_noise(path, detector.noise_meta(10, None, ""))
    assert noise is None and note.startswith("seed noise not measured yet") and "other settings" in note
    assert detector.load_seed_noise(str(tmp_path / "none.json"), meta) == (None, detector.NOISE_MISSING)
    with open(path, "w") as f:
        f.write("{broken")
    assert detector.load_seed_noise(path, meta)[0] is None


def test_pending_experiments_skip_matching_verdicts(tmp_path):
    d = str(tmp_path)
    assert detector.pending_experiments(EXPS, d, 15) == ["seed"]
    assert detector.pending_experiments(EXPS, d, 15, limit=None) == ["seed", "composite", "degrade"]
    assert detector.pending_experiments(EXPS, "", 15) == ["seed", "composite", "degrade"]  # no Drive: all
    meta = detector.noise_meta(15, None, "")
    detector.write_verdict(os.path.join(d, "seed_verdict.json"), "seed", "--seed 1", ["a", "advice"], meta)
    assert detector.pending_experiments(EXPS, d, 15, limit=2) == ["composite", "degrade"]
    assert detector.pending_experiments(EXPS, d, 20) == ["seed"]  # other epochs: run again
    assert detector.pending_experiments(EXPS, d, 15, snapshot="abc") == ["seed"]  # other photos
    detector.write_verdict(os.path.join(d, "composite_verdict.json"), "composite", "--composite 0.5",
                           ["advice"], meta)
    assert detector.pending_experiments(EXPS, d, 15, limit=None) == ["composite", "degrade"]  # other flags
    lines = detector.format_saved_verdicts(EXPS, d, 15)
    assert lines[0].startswith("seed (") and lines[0].endswith("advice")
    assert "out of date" in lines[1] and lines[2] == "degrade: not run yet" and lines[-1] == "2 experiments left"
    v = detector.read_verdict(d, "seed")
    assert v["verdict"] == "advice" and v["epochs"] == 15 and v["turn_on"] is False


def _tiny_root(tmp_path, n=6):
    root = tmp_path / "d"
    folder = root / "web" / "shoes"
    folder.mkdir(parents=True)
    boxes = {}
    for i in range(n):
        Image.new("RGB", (160, 120), (200, 50 + 20 * i, 50)).save(folder / f"img{i}.jpg")
        boxes[f"img{i}.jpg"] = {"by": "openimages", "boxes": [{"label": "shoes", "box": [0.2, 0.2, 0.7, 0.8]}]}
    dd.save_boxes(folder, boxes)
    return root


def test_seed_flag_keeps_the_validation_split(tmp_path, monkeypatch):
    root = _tiny_root(tmp_path, 10)
    seen = []

    def fake_train(fit, *args, val_samples=None, stats=None, seed=0, **kw):
        seen.append((seed, sorted(str(s.path) for s in fit), sorted(str(s.path) for s in val_samples or [])))
        stats.update(best_epoch=1, epochs_run=1, device="cpu")
        return detector.build_detector(pretrained=False), [1.0]
    monkeypatch.setattr(detector, "train_detector", fake_train)
    monkeypatch.setattr(detector, "best_thresholds", lambda *a, **k: {})
    for seed in (0, 1):
        detector.main(["train", "--root", str(root), "--seed", str(seed), "--val-frac", "0.3",
                       "--out", str(tmp_path / f"m{seed}.pt")])
    assert [s[0] for s in seen] == [0, 1]
    assert seen[0][1:] == seen[1][1:] and seen[0][2]  # same training and validation photos


def test_compare_defaults_print_no_extra_lines_and_seed_noise_downgrades(tmp_path, monkeypatch):
    a, b = _results()
    samples = [r[0] for r in a]
    for name in ("a.pt", "b.pt"):
        detector.save_detector(detector.build_detector(pretrained=False), str(tmp_path / name))
    fake = {"a.pt": a, "b.pt": b}
    monkeypatch.setattr(detector, "load_detector", lambda p, device="cpu": (os.path.basename(p), None))
    monkeypatch.setattr(detector, "predict_samples", lambda m, s, **kw: fake[m][:len(s)])
    args = (str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), samples, samples)
    plain = detector.compare_checkpoints(*args, change="cooldown")
    assert plain == detector.compare_checkpoints(*args, change="cooldown", n_tests=1, seed_noise=None)
    assert not any("range," in x or "seed noise" in x for x in plain)
    assert "helped" in plain[1]  # validation: B finds 25 more shoes of 40
    wide = detector.compare_checkpoints(*args, change="cooldown", n_tests=5,
                                        noise_note=detector.NOISE_MISSING)
    assert wide[1] == "  (99% range, 5 experiments)" and wide[2] == f"  ({detector.NOISE_MISSING})"
    diffs, decision = {}, []
    noisy = detector.compare_checkpoints(*args, change="cooldown", diffs_out=diffs, decision_out=decision,
                                         seed_noise={"validation": 0.7, "all test photos": 0.7})
    assert "no clear difference (within the 70.0-point gap" in noisy[1]
    assert diffs["validation"] == pytest.approx(0.625) and decision == [False]
    # the seed twin shows every row, including per object, so later experiments can use them all
    diffs = {}
    seed = detector.compare_checkpoints(*args, change="seed", diffs_out=diffs)
    assert "seed twin" in seed[-1]
    for key in ("validation", "stress test (motion blur)", "all test photos", "partly hidden (test)",
                "per object (all test photos): shoes", "per object (partly hidden): shoes"):
        assert key in diffs, key
    assert "composite" in detector.CHANGES and "--composite 0.3" in detector.composite_decision(
        (0.0, (0.0, 0.01), "no clear difference"), None, None, (0.02, (0.01, 0.03), "helped"))[1]


def test_compare_cli_saves_noise_and_verdicts(tmp_path, capsys):
    root = _tiny_root(tmp_path)
    samples = dd.scan_detection(root)[0]
    kw = dict(epochs=1, batch_size=2, pretrained=False, max_batches=1, device="cpu", log=QUIET, warmup=1)
    for name, seed in (("a.pt", 0), ("b.pt", 1)):
        model, hist = detector.train_detector(samples, seed=seed, **kw)
        detector.save_detector(model, str(tmp_path / name), hist)
    exp = tmp_path / "experiments"
    base = ["compare", "--root", str(root), "--a", str(tmp_path / "a.pt"), "--b", str(tmp_path / "b.pt"),
            "--val-frac", "0.3", "--epochs", "15"]
    detector.main(base + ["--change", "seed", "--flags", "--seed 1", "--save-noise", str(exp / "seed_noise.json"),
                          "--experiment", "seed", "--verdict-out", str(exp / "seed_verdict.json")])
    out = capsys.readouterr().out
    assert "saved the seed noise" in out and (exp / "seed_noise.json").exists()
    assert json.loads((exp / "seed_noise.json").read_text())["epochs"] == 15
    assert detector.pending_experiments(EXPS, str(exp), 15) == ["composite"]
    detector.main(base + ["--change", "composite", "--flags", "--composite 0.3", "--n-tests", "5",
                          "--seed-noise", str(exp / "seed_noise.json"), "--experiment", "composite",
                          "--verdict-out", str(exp / "composite_verdict.json")])
    out = capsys.readouterr().out
    assert "99% range, 5 experiments" in out and "seed noise not measured yet" not in out
    assert detector.pending_experiments(EXPS, str(exp), 15) == ["degrade"]
    # measured with other epochs: ignored, with the message
    detector.main(base[:-1] + ["10", "--change", "degrade", "--seed-noise", str(exp / "seed_noise.json")])
    assert "seed noise not measured yet" in capsys.readouterr().out


# --- notebook -------------------------------------------------------------------------------

def _cells():
    nb = json.load(open(NB))
    return ["".join(c["source"]) for c in nb["cells"]]


def test_notebook_defines_experiments_once_seed_first():
    srcs = _cells()
    assert "MAX_EXPERIMENTS_PER_RUN = 1" in next(s for s in srcs if s.startswith("EPOCHS ="))
    plan = next(k for k, s in enumerate(srcs) if "EXPERIMENTS = [" in s)
    assert srcs[plan - 1].startswith("## 6a.")
    names = [n for n in ("seed", "composite", "degrade", "cooldown", "balance", "hide", "paint")]
    pos = [srcs[plan].index(f'("{n}", ') for n in names]
    assert pos == sorted(pos)
    code = "\n".join(srcs)
    assert code.count("--composite 0.3") == 1 and code.count("--degrade-p 0.3") == 1  # defined once
    for n in names[1:]:
        assert sum(s.startswith(f'run_experiment("{n}")') for s in srcs) == 1


class _Shell:
    def __init__(self):
        self.user_ns, self.ran = {"_exit_code": 0}, []

    def system(self, cmd):
        self.ran.append(cmd)


def _run_notebook_experiments(tmp_path, monkeypatch, use_drive=True):
    """Run the 6a-6g cells with a fake shell; Drive is a temp folder. Returns the commands run."""
    srcs = _cells()
    first = next(s for s in srcs if "# --- step helper" in s)
    helper = first[first.index("# --- step helper"):first.index("# --- end step helper ---")]
    plan = next(k for k, s in enumerate(srcs) if "EXPERIMENTS = [" in s)
    end = next(k for k, s in enumerate(srcs) if s.startswith("## 7."))
    drive = tmp_path / "MyDrive"
    drive.mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    shell = _Shell()
    ns = {"get_ipython": lambda: shell, "USE_DRIVE": use_drive, "RUN_EXPERIMENTS": True, "EPOCHS": 15,
          "MAX_EXPERIMENTS_PER_RUN": 1}
    exec("import shlex, os\n" + helper, ns)
    real_step = ns["step"]

    def step(cmd, what):  # pretend each command worked: write what it would have written
        real_step(cmd, what)
        parts = __import__("shlex").split(cmd)
        if "--out" in parts:
            open(parts[parts.index("--out") + 1], "w").close()
        if "--verdict-out" in parts:
            flags = parts[parts.index("--flags") + 1]
            detector.write_verdict(parts[parts.index("--verdict-out") + 1], parts[parts.index("--experiment") + 1],
                                   flags, ["advice"], detector.noise_meta(15, None, ""))
    ns["step"] = step
    for s in srcs[plan:end]:
        if not s.startswith("#"):
            exec(s.replace("/content/drive/MyDrive", str(drive)), ns)
    return shell.ran, drive / "claudeknows_models" / "experiments"


def test_notebook_runs_one_experiment_per_run_all(tmp_path, monkeypatch, capsys):
    ran, exp = _run_notebook_experiments(tmp_path, monkeypatch)
    assert len(ran) == 2  # the seed twin: train + compare
    assert "--seed 1" in ran[0] and "--resume" in ran[0] and "resume_seed.pt" in ran[0]
    assert "--save-noise" in ran[1] and "--verdict-out" in ran[1] and "--n-tests" not in ran[1]
    assert (exp / "detector_seed.pt").exists() and (exp / "seed_verdict.json").exists()
    out = capsys.readouterr().out
    assert "This Run all runs: seed" in out and "6 experiments left" in out
    ran, _ = _run_notebook_experiments(tmp_path, monkeypatch)
    assert len(ran) == 2 and "--composite 0.3" in ran[0]
    assert "--n-tests 6" in ran[1] and "--seed-noise" in ran[1] and "--change composite" in ran[1]
    out = capsys.readouterr().out
    assert "seed (" in out and "5 experiments left" in out


def test_notebook_without_drive_runs_everything_and_saves_nothing(tmp_path, monkeypatch):
    ran, exp = _run_notebook_experiments(tmp_path, monkeypatch, use_drive=False)
    assert len(ran) == 14 and not any("--resume" in c or "--verdict-out" in c for c in ran)
    assert not exp.exists()

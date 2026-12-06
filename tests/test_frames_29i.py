"""Task 29i: walk frames at detection size, a size-independent blur check, and the
sharpest of `best_of` neighbouring frames."""
import json
from datetime import date

import cv2
import numpy as np

from claudeknows import frames, loop
from claudeknows.walks import import_walks, load_manifest, small_frame_walks

QUIET = lambda *_: None  # noqa: E731


def _noise(h, w, seed):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _video(path, pick, n=40, fps=10, size=(96, 64), codec="mp4v"):
    """pick(i) -> BGR frame i (h, w = size[1], size[0])."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    for i in range(n):
        w.write(pick(i))
    w.release()
    return path


def _scene(side):
    """A simple 'room': shapes with sharp edges, drawn at any size."""
    img = np.full((side * 3 // 4, side, 3), 90, np.uint8)
    for k in range(12):
        x, y = (k * 37 % 17) / 17 * side, (k * 53 % 13) / 13 * side * 0.7
        cv2.rectangle(img, (int(x), int(y)), (int(x + side * 0.12), int(y + side * 0.08)),
                      (40 + k * 15, 200 - k * 10, 120), -1)
        cv2.circle(img, (int(side - x), int(y + side * 0.05)), max(2, side // 40), (250, 250, 250), -1)
    return img


def test_walk_frames_kept_at_detection_size_and_never_enlarged(tmp_path):
    assert frames.DETECT_SIDE == 960
    from claudeknows import detection_data
    assert detection_data.DETECT_SIDE is frames.DETECT_SIDE  # one place for the size
    walks, out = tmp_path / "walks", tmp_path / "out"
    walks.mkdir()
    _video(walks / "big.mp4", lambda i: _noise(720, 1280, i), n=10, size=(1280, 720))
    _video(walks / "small.mp4", lambda i: _noise(64, 96, i), n=10)
    res = import_walks(walks, out, backend="opencv")
    assert sorted(r["name"] for r in res) == ["big.mp4", "small.mp4"]
    big = [cv2.imread(str(f)) for f in sorted((out / "big").glob("*.jpg"))]
    small = [cv2.imread(str(f)) for f in sorted((out / "small").glob("*.jpg"))]
    assert big and all(im.shape[:2] == (540, 960) for im in big)
    assert small and all(im.shape[:2] == (64, 96) for im in small)  # not upscaled
    entries = load_manifest(out)["videos"].values()
    assert {e["max_side"] for e in entries} == {960} and {e["best_of"] for e in entries} == {3}
    assert import_walks(walks, out, backend="opencv") == []  # still imported once


def test_blur_score_means_the_same_at_any_saved_size():
    big = _scene(1024)
    a, b = frames.blur_score(big), frames.blur_score(frames.shrink(big, 256))
    assert abs(a - b) <= 0.1 * b
    # without the fixed-size copy, the 1024 px photo would score far lower (look blurrier)
    raw = cv2.Laplacian(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert raw < 0.75 * b


def _every_third_sharp(path, n=90):
    flat = np.full((64, 96, 3), 120, np.uint8)
    # sharp only at frames 1, 4, 7, ...: the old sampling (frame 0 of each 1/2 s) only sees flat ones
    return _video(path, lambda i: _noise(64, 96, i) if i % 3 == 1 else flat, n=n, fps=30, codec="MJPG")


def test_best_of_three_keeps_only_sharp_frames_and_the_same_count(tmp_path):
    v = _every_third_sharp(tmp_path / "walk.avi")
    k1, s1 = frames.extract_frames(v, tmp_path / "one", fps=2, backend="opencv", best_of=1)
    k3, s3 = frames.extract_frames(v, tmp_path / "three", fps=2, backend="opencv", best_of=3)
    assert k1 + s1 == 6 and k1 == 1  # every sampled frame blurry: only the "keep one" fallback
    assert k3 == k1 + s1 and s3 == 0  # one sharp frame per half second, none lost
    kept = [cv2.imread(str(f)) for f in sorted((tmp_path / "three").glob("*.jpg"))]
    assert len(kept) == k3 and all(frames.blur_score(im) >= frames.BLUR_THRESHOLD for im in kept)


def _old_extract(video, fps=2.0, max_side=frames.MAX_SIDE):
    """The sampling before task 29i (OpenCV path), written out again for comparison."""
    cap = cv2.VideoCapture(str(video))
    step, i, out = max(1, round(cap.get(cv2.CAP_PROP_FPS) / fps)), 0, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = frames.shrink(img, max_side)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_64F).var() >= frames.BLUR_THRESHOLD:
                out.append(img)
        i += 1
    cap.release()
    return out


def test_best_of_one_reproduces_the_old_frames(tmp_path):
    flat = np.full((64, 96, 3), 120, np.uint8)
    v = _video(tmp_path / "v.avi", lambda i: _noise(64, 96, i) if i < 25 else flat, n=40, codec="MJPG")
    old = _old_extract(v)
    kept, _ = frames.extract_frames(v, tmp_path / "out", fps=2, backend="opencv", best_of=1)
    assert kept == len(old) == 5  # samples 0, 5, 10, 15, 20 are sharp
    new = sorted((tmp_path / "out").glob("*.jpg"))
    ref = tmp_path / "ref.jpg"
    for f, img in zip(new, old):
        cv2.imwrite(str(ref), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert f.read_bytes() == ref.read_bytes()


def test_ffmpeg_path_decodes_best_of_times_faster_and_groups(tmp_path, monkeypatch):
    asked = []

    def fake_files(video, fps, workdir):
        asked.append(fps)
        for n in range(7):
            cv2.imwrite(f"{workdir}/f{n:05d}.jpg", _noise(8, 8, n))
        return sorted(__import__("pathlib").Path(workdir).glob("f*.jpg"))

    monkeypatch.setattr(frames, "_ffmpeg_files", fake_files)
    groups = list(frames.iter_video_groups("x.mov", fps=2, backend="ffmpeg", best_of=3))
    assert asked == [6] and [len(g) for g in groups] == [3, 3, 1]
    assert len(list(frames.iter_video_frames("x.mov", fps=2, backend="ffmpeg"))) == 7
    assert asked == [6, 2]


def test_loop_summary_names_walks_with_old_small_frames(tmp_path):
    models = tmp_path / "models"
    frames_dir = models / "walk_frames"
    for name, side in (("oldwalk", 256), ("newwalk", 960)):
        (frames_dir / name).mkdir(parents=True)
        cv2.imwrite(str(frames_dir / name / f"{name}__f0001.jpg"), _noise(side * 9 // 16, side, 0))
    man = {"videos": {"a": {"name": "oldwalk.MOV", "frames_dir": "oldwalk"},
                      "b": {"name": "newwalk.MOV", "frames_dir": "newwalk", "max_side": 960}}}
    (frames_dir / "manifest.json").write_text(json.dumps(man))
    assert small_frame_walks(frames_dir) == ["oldwalk"]
    out = loop.run_loop(tmp_path / "walks", models, frames_dir=frames_dir, import_fn=lambda *_: [],
                        log=QUIET, today=date(2026, 12, 2))
    lines = [line for line in out["summary"] if "256 px" in line]
    assert lines == ["walk oldwalk: frames stored at 256 px (imported before 2026-11-22)"]


def test_photo_pipeline_version_bumped_and_old_snapshot_rebuilds(tmp_path):
    from tests.test_loop import FakeBuild, _footage
    assert loop.PHOTO_PIPELINE_VERSION == 2
    s = loop.photo_settings()
    assert s["BLUR_SIDE"] == frames.BLUR_SIDE and s["best_of"] == frames.BEST_OF
    photos, snap = _footage(tmp_path), tmp_path / "training_set"
    loop.prepare_training_photos(tmp_path / "a", photos, snap, run=FakeBuild(), log=QUIET)
    man = json.loads((snap / loop.SNAPSHOT_MANIFEST).read_text())
    for k in ("BLUR_SIDE", "best_of"):  # a snapshot made before task 29i
        del man["settings"][k]
    man["settings"]["PHOTO_PIPELINE_VERSION"] = 1
    (snap / loop.SNAPSHOT_MANIFEST).write_text(json.dumps(man))
    out = loop.prepare_training_photos(tmp_path / "b", photos, snap, run=FakeBuild(), log=QUIET)
    assert not out["reused"] and "(BLUR_SIDE, PHOTO_PIPELINE_VERSION, best_of)" in out["message"]

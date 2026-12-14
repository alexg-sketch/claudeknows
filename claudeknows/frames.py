"""Turn short phone videos into photos (frames).

~2 frames per second, blurry frames skipped (low variance of the Laplacian).
Each kept frame is the sharpest of `best_of` frames decoded around it (task 29i).
Uses ffmpeg when it is installed (handles iPhone .MOV / HEVC, and applies the
phone's rotation); otherwise falls back to OpenCV (`opencv-python-headless`).
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".hevc")
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic")
BLUR_THRESHOLD = 60.0  # variance of the Laplacian below this = blurry
MAX_SIDE = 256  # classifier frames are saved small; the classifier only needs ~224 px
DETECT_SIDE = 960  # detection photos/frames are kept bigger: far objects are small
BLUR_SIDE = 256  # the blur check always looks at a copy this size, whatever size is saved
BEST_OF = 3  # keep the sharpest of 3 decoded frames per kept frame (moving phone = blur)


def blur_score(bgr):
    """Variance of the Laplacian on a copy shrunk to `BLUR_SIDE`: higher = sharper.

    Scoring at one fixed size makes `BLUR_THRESHOLD` mean the same for a 256 px
    classifier frame and a 960 px detection frame (a bigger copy of the same scene
    has much smaller pixel-to-pixel differences, so it would look "blurrier")."""
    gray = cv2.cvtColor(shrink(bgr, BLUR_SIDE), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def shrink(bgr, max_side=MAX_SIDE):
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _ffmpeg_files(video, fps, workdir):
    """Decode `fps` frames per second to JPEG files via ffmpeg (auto-rotates, decodes HEVC)."""
    pattern = str(Path(workdir) / "f%05d.jpg")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
           "-vf", f"fps={fps}", "-q:v", "2", pattern]
    subprocess.run(cmd, check=True, capture_output=True)
    return sorted(Path(workdir).glob("f*.jpg"))


def _groups_opencv(video, fps, best_of=1):
    """Yield lists of BGR frames via OpenCV: one list per 1/fps seconds, holding up to
    `best_of` frames spread evenly over that time (best_of=1 = one frame every 1/fps s)."""
    cap = cv2.VideoCapture(str(video))
    try:
        native = cap.get(cv2.CAP_PROP_FPS)
        if not native or native != native or native <= 0:
            native = 30.0
        step = max(1, round(native / fps))
        sub = max(1, step // max(1, best_of))
        picks = {j * sub for j in range(max(1, best_of)) if j * sub < step}
        i, group = 0, []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % step == 0 and group:
                yield group
                group = []
            if i % step in picks:
                group.append(img)
            i += 1
        if group:
            yield group
    finally:
        cap.release()


def iter_video_groups(video, fps=2.0, backend="auto", best_of=1):
    """Yield lists of up to `best_of` neighbouring BGR frames, one list per 1/fps seconds.
    backend: auto | ffmpeg | opencv.

    `auto` tries ffmpeg (if installed), then falls back to OpenCV if ffmpeg is
    missing or fails on the file. Frames are read one at a time (a long 4K walk
    does not have to fit in memory).
    """
    best_of = max(1, int(best_of))
    use_ffmpeg = backend == "ffmpeg" or (backend == "auto" and shutil.which("ffmpeg"))
    if use_ffmpeg:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                files = _ffmpeg_files(video, fps * best_of, tmp)
            except (subprocess.CalledProcessError, OSError):
                if backend == "ffmpeg":
                    raise
                files = []
            if files or backend == "ffmpeg":
                group = []
                for f in files:
                    img = cv2.imread(str(f))
                    if img is not None:
                        group.append(img)
                    if len(group) == best_of:
                        yield group
                        group = []
                if group:
                    yield group
                return
    yield from _groups_opencv(video, fps, best_of)


def iter_video_frames(video, fps=2.0, backend="auto"):
    """Yield BGR frames from `video`, about `fps` per second (see `iter_video_groups`)."""
    for group in iter_video_groups(video, fps, backend, best_of=1):
        yield from group


def extract_frames(video, out_dir, fps=2.0, blur_threshold=BLUR_THRESHOLD,
                   backend="auto", prefix=None, max_side=MAX_SIDE, best_of=BEST_OF):
    """Save the sharp frames of one video into `out_dir`, about `fps` per second.

    For each kept frame, `best_of` neighbouring frames are decoded (at `best_of * fps`)
    and only the sharpest is kept, then the blur threshold is applied; `best_of=1` is
    the old one-frame-every-1/fps sampling. Frames are shrunk to `max_side` (never
    enlarged). Files are named `<prefix>__f0001.jpg` (prefix defaults to the video's
    file name, so every frame can be traced back to its video). Returns
    (kept, skipped_blurry). If every frame is blurry, the sharpest one is kept
    so a video never silently contributes nothing.
    """
    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or video.stem
    kept, best, skipped = 0, None, 0
    for group in iter_video_groups(video, fps, backend, best_of):
        score, n = max((blur_score(im), n) for n, im in enumerate(group))
        img = shrink(group[n], max_side)
        if score >= blur_threshold:
            kept += 1
            cv2.imwrite(str(out_dir / f"{prefix}__f{kept:04d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            skipped += 1
            if best is None or score > best[0]:
                best = (score, img)
    if not kept and best is not None:
        kept, skipped = 1, skipped - 1
        cv2.imwrite(str(out_dir / f"{prefix}__f0001.jpg"), best[1],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    return kept, skipped

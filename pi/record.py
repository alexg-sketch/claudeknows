"""Robot filming on the Raspberry Pi 5 (open-world phase 5).

Takes about one photo per second with the Pi camera while it runs, drops blurry
photos and photos that look the same as the last one kept, and saves the rest
small (960 px) in ~/claudeknows/footage/<date>/. upload.sh sends finished days
to Google Drive, where the daily notebook picks them up.

    python3 record.py --minutes 10          # film for 10 minutes
    python3 record.py --minutes 10 --test   # no camera: makes fake photos (to check the setup)

Driving is not in here yet: the robot body and motors come later. Until then,
carry the Pi (or put it on a shelf) while this runs, or run it on a timer.
Needs: sudo apt install -y python3-picamera2 python3-opencv
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

MAX_SIDE = 960
BLUR_MIN = 60.0     # sharpness (variance of the Laplacian) below this = blurry
SAME_MAX = 4        # difference-hash bits: this few changed = same view as last photo


def sharpness(gray):
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dhash(gray, size=8):
    import cv2
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def keep(rgb, last_hash):
    """(keep?, hash) for one RGB photo given the hash of the last kept photo."""
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if sharpness(gray) < BLUR_MIN:
        return False, last_hash
    h = dhash(gray)
    if last_hash is not None and bin(h ^ last_hash).count("1") <= SAME_MAX:
        return False, last_hash
    return True, h


def save(rgb, folder):
    import cv2
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now().strftime("%H%M%S_%f") + ".jpg")
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def camera():
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_still_configuration(main={"size": (1920, 1080), "format": "RGB888"}))
    cam.start()
    time.sleep(2)  # let exposure settle
    # Picamera2's "RGB888" arrays are BGR in memory; flip to RGB
    return lambda: cam.capture_array()[..., ::-1].copy(), cam.stop


def fake_camera():
    rng = np.random.default_rng(0)
    def grab():
        img = np.full((720, 1280, 3), 200, np.uint8)
        x, y = rng.integers(0, 1000), rng.integers(0, 500)
        img[y:y + 200, x:x + 250] = rng.integers(0, 255, 3)
        img[::7, :, :] = 0  # some texture so it isn't "blurry"
        return img
    return grab, lambda: None


def run(minutes, out_root, every=1.0, test=False, log=print):
    grab, stop = fake_camera() if test else camera()
    folder = Path(out_root).expanduser() / datetime.now().strftime("%Y-%m-%d")
    end = time.time() + minutes * 60
    last, kept, seen = None, 0, 0
    try:
        while time.time() < end:
            t0 = time.time()
            rgb = grab()
            seen += 1
            ok, last = keep(rgb, last)
            if ok:
                save(rgb, folder)
                kept += 1
            time.sleep(max(0.0, every - (time.time() - t0)))
    finally:
        stop()
    log(f"{seen} photos taken, {kept} kept in {folder}")
    return kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Film the room: ~1 photo per second")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--out", default="~/claudeknows/footage")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between photos")
    ap.add_argument("--test", action="store_true", help="no camera: fake photos")
    a = ap.parse_args()
    run(a.minutes, a.out, a.every, a.test)

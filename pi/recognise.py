"""Live recognition on the Raspberry Pi 5 (open-world phase 6).

Runs the exported detector (claudeknows.export_pi: my_things.onnx + my_things.json)
on the Pi camera and prints what it sees, e.g. "keys (0.82) left, near".
No PyTorch needed: only onnxruntime, numpy and the camera.

    python3 recognise.py my_things                 # live, prints what it sees
    python3 recognise.py my_things --image a.jpg   # one photo, saves a.seen.jpg with boxes
Needs: pip install onnxruntime   (and python3-picamera2 / python3-opencv from apt)
"""
import argparse
import json
import time

import numpy as np


def load(stem):
    import onnxruntime as ort
    meta = json.load(open(stem + ".json"))
    sess = ort.InferenceSession(stem + ".onnx", providers=["CPUExecutionProvider"])
    return sess, meta


def resize_for(rgb, size):
    """Shrink so the short side is size[0] and the long side at most size[1]."""
    import cv2
    h, w = rgb.shape[:2]
    s = min(size[0] / min(h, w), size[1] / max(h, w), 1.0)
    return cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb


def found(boxes, labels, scores, meta, width, height, default_cut=0.5):
    """[(name, score, (x0, y0, x1, y1) fractions)] above each object's cut-off."""
    out = []
    for b, l, s in zip(boxes, labels, scores):
        name = meta["classes"][int(l) - 1]
        if float(s) >= meta.get("thresholds", {}).get(name, default_cut):
            out.append((name, float(s), (b[0] / width, b[1] / height, b[2] / width, b[3] / height)))
    return out


def describe(f):
    name, score, (x0, y0, x1, y1) = f
    cx, area = (x0 + x1) / 2, (x1 - x0) * (y1 - y0)
    side = "left" if cx < 0.33 else "right" if cx > 0.67 else "ahead"
    dist = "near" if area > 0.15 else "far" if area < 0.02 else "middle"
    return f"{name} ({score:.2f}) {side}, {dist}"


def run_once(sess, meta, rgb):
    small = resize_for(rgb, meta["size"])
    x = (small.astype(np.float32) / 255.0).transpose(2, 0, 1)
    boxes, labels, scores = sess.run(None, {"image": x})
    return found(boxes, labels, scores, meta, small.shape[1], small.shape[0])


def main():
    ap = argparse.ArgumentParser(description="Say what the camera sees")
    ap.add_argument("model", help="path without extension, e.g. my_things")
    ap.add_argument("--image")
    a = ap.parse_args()
    sess, meta = load(a.model)
    if a.image:
        import cv2
        bgr = cv2.imread(a.image)
        res = run_once(sess, meta, bgr[..., ::-1])
        h, w = bgr.shape[:2]
        for name, s, (x0, y0, x1, y1) in res:
            cv2.rectangle(bgr, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 0, 255), 2)
            cv2.putText(bgr, name, (int(x0 * w), max(12, int(y0 * h) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(a.image.rsplit(".", 1)[0] + ".seen.jpg", bgr)
        print("\n".join(describe(f) for f in res) or "nothing I know")
        return
    from record import camera
    grab, stop = camera()
    try:
        while True:
            t0 = time.time()
            res = run_once(sess, meta, grab())
            print(f"[{time.time() - t0:.2f}s] " + ("; ".join(describe(f) for f in res) or "nothing I know"))
    except KeyboardInterrupt:
        pass
    finally:
        stop()


if __name__ == "__main__":
    main()

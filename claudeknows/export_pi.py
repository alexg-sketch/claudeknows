"""Open-world phase 6: export a trained detector so the Raspberry Pi 5 can run it live.

Writes `<name>.onnx` (the model, fixed input size) and `<name>.json` (object
names and per-object score cut-offs). `pi/recognise.py` runs it on the Pi with
onnxruntime (no PyTorch needed there). A smaller input than training (default
320 x 480) keeps it to a few frames per second on a Pi 5; far-away small
objects are then harder to see.

    python -m claudeknows.export_pi claudeknows_models/my_things/my_things.pt --out my_things
"""
import argparse
import json
from pathlib import Path

import torch

from .detector import load_detector

PI_SIZE = (320, 480)  # (short side, long side) the Pi version resizes photos to


class _Wrapped(torch.nn.Module):
    """One CHW float image in 0..1 -> (boxes in pixels, labels 1..N, scores)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model([image])[0]
        return out["boxes"], out["labels"], out["scores"]


def export(checkpoint, out_stem, size=PI_SIZE, opset=17):
    model, classes = load_detector(checkpoint, "cpu")
    model.transform.min_size = (size[0],)
    model.transform.max_size = size[1]
    model.eval()
    h, w = size[0], size[1]
    dummy = torch.rand(3, h, w)
    onnx_path = Path(str(out_stem) + ".onnx")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(_Wrapped(model), (dummy,), str(onnx_path), opset_version=opset,
                      input_names=["image"], output_names=["boxes", "labels", "scores"],
                      dynamic_axes={"image": {1: "height", 2: "width"}, "boxes": {0: "n"},
                                    "labels": {0: "n"}, "scores": {0: "n"}},
                      dynamo=False)
    meta = {"classes": list(classes), "thresholds": dict(getattr(model, "thresholds", {})),
            "input": "one RGB image, CHW float32 0..1; boxes come back in its pixels",
            "size": list(size)}
    json_path = Path(str(out_stem) + ".json")
    json_path.write_text(json.dumps(meta, indent=1))
    return onnx_path, json_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export a detector for the Raspberry Pi (ONNX)")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="my_things")
    ap.add_argument("--short", type=int, default=PI_SIZE[0])
    ap.add_argument("--long", type=int, default=PI_SIZE[1])
    a = ap.parse_args(argv)
    paths = export(a.checkpoint, a.out, (a.short, a.long))
    print("Saved", *paths)


if __name__ == "__main__":
    main()

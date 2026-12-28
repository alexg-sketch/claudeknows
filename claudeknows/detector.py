"""Object detector for water_bottle / keys / shoes (task 20).

A small pretrained torchvision detector (Faster R-CNN with a MobileNetV3
backbone) gets a new 3-object head. Training photos are WHOLE photos with
boxes, with box-aware augmentation so the model copes with any angle, size and
position. Pretrained weights download in Colab (blocked in the Claude sandbox:
tests use `pretrained=False`).

    python -m claudeknows.detector train --root data/detection --epochs 15 --out detector.pt
    python -m claudeknows.detector report --root data/detection --checkpoint detector.pt
"""
import argparse
import hashlib
import math
import os
import random
from collections import defaultdict

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import models, tv_tensors
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import v2

from .autobox import iou
from .composite import CompositePaste, crop_pool
from .detection_data import (DetectionDataset, collate, load_distance_photos, scan_detection,
                             scan_negatives, scene_groups,
                             split_detection, EVAL_VERSION, SPLIT_VERSION,
                             paintable_samples, photographer_of,
                             photographer_summary)
from .objects import OBJECT_NAMES

SIZE_BINS = (("far (small)", 0.0, 0.03), ("middle", 0.03, 0.15), ("near (big)", 0.15, 1.01))
MIN_BOX_PIXELS = 8
# (shortest, longest) side the model resizes photos to. Was (480, 640); bigger keeps far,
# small objects visible (run 3: 28% found far vs 87% near).
IMAGE_SIZE = (640, 960)
OLD_IMAGE_SIZE = (480, 640)  # checkpoints saved before the size was stored


# ------------------------------------------------------------------ model

def build_detector(num_objects=len(OBJECT_NAMES), pretrained=True, min_size=IMAGE_SIZE[0],
                   max_size=IMAGE_SIZE[1]):
    """Faster R-CNN MobileNetV3-Large FPN; class 0 is background, 1..N the objects."""
    kwargs = dict(min_size=min_size, max_size=max_size)
    if pretrained:
        model = models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, **kwargs)
    else:
        model = models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=None, weights_backbone=None, **kwargs)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_objects + 1)
    return model


# ----------------------------------------------------- box-aware augmentation

def zoom_crop(img, target, rng, tries=10, keep=0.6):
    """Crop a random window (50-70% of each side, same aspect ratio) that fully holds one box.

    Boxes that stay at least `keep` (60%) inside are kept and clipped, shifted to the
    window's corner. Returns the photo and target unchanged if no window fits in `tries` draws.
    """
    h, w = img.shape[-2:]
    boxes = target["boxes"]
    if len(boxes) == 0:
        return img, target
    for _ in range(tries):
        f = rng.uniform(0.5, 0.7)
        cw, ch = max(1, int(w * f)), max(1, int(h * f))
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        win = torch.tensor([x0, y0, x0 + cw, y0 + ch], dtype=boxes.dtype)
        inter = (torch.minimum(boxes[:, 2:], win[2:]) - torch.maximum(boxes[:, :2], win[:2])).clamp(min=0)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        frac = inter[:, 0] * inter[:, 1] / area.clamp(min=1e-6)
        if not bool((frac >= 0.999).any()):
            continue
        kept = frac >= keep
        shift = torch.tensor([x0, y0, x0, y0], dtype=boxes.dtype)
        nb = (boxes[kept] - shift)
        nb[:, 0::2] = nb[:, 0::2].clamp(0, cw)
        nb[:, 1::2] = nb[:, 1::2].clamp(0, ch)
        return img[..., y0:y0 + ch, x0:x0 + cw], {**target, "boxes": nb, "labels": target["labels"][kept]}
    return img, target


# ------------------------------------------- "phone camera" effects (task 29e)

# Chance of each effect when a photo is degraded (one effect per photo).
DEGRADE_EFFECTS = (("motion blur", 0.4), ("focus blur", 0.2), ("noise", 0.2), ("compression", 0.2))
STRESS_BLUR = 0.01  # the report's "stress" line: motion blur 1% of the photo's short side


def motion_blur(img, length, angle):
    """Blur a float CxHxW image along a straight line through the centre.

    `length` in pixels, `angle` in degrees (0 = left-right, 90 = up-down). The kernel is a
    1-px line summing to 1; edges are reflect-padded, so the image keeps its size."""
    length = max(1, int(round(length)))
    if length < 2:
        return img
    k = length if length % 2 else length + 1
    c = k // 2
    kernel = torch.zeros(k, k)
    a = math.radians(angle)
    for t in torch.linspace(-(length - 1) / 2, (length - 1) / 2, 4 * length).tolist():
        kernel[int(round(c - t * math.sin(a))), int(round(c + t * math.cos(a)))] = 1.0
    kernel /= kernel.sum()
    ch = img.shape[0]
    x = torch.nn.functional.pad(img[None], (c, c, c, c), mode="reflect")
    w = kernel.to(img.dtype).expand(ch, 1, k, k)
    return torch.nn.functional.conv2d(x, w, groups=ch)[0].clamp(0, 1)


def jpeg_roundtrip(img, quality):
    """Save as JPEG at `quality` and load again (OpenCV; float 0-1 RGB in, float32 0-1 RGB out)."""
    import cv2
    import numpy as np
    rgb = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    back = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(back.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()


def available_effects():
    """Names of the effects the installed libraries support (an effect without one is skipped)."""
    from torchvision.transforms.v2 import functional as F
    have = {"motion blur": True, "focus blur": hasattr(F, "gaussian_blur"), "noise": True}
    try:
        import cv2  # noqa: F401
        have["compression"] = True
    except ImportError:
        have["compression"] = False
    return [name for name, _ in DEGRADE_EFFECTS if have[name]]


def degrade(img, rng, effects=None):
    """Apply ONE randomly chosen phone-camera effect to a float CxHxW image in 0-1.

    Every random choice comes from `rng` (a `random.Random`), so a seeded or restored
    generator gives the same result. Returns (image, effect name). Boxes are never touched."""
    from torchvision.transforms.v2 import functional as F
    effects = available_effects() if effects is None else effects
    weights = dict(DEGRADE_EFFECTS)
    if not effects:
        return img, None
    name = rng.choices(effects, weights=[weights[e] for e in effects])[0]
    short = min(img.shape[-2:])
    if name == "motion blur":
        out = motion_blur(img, rng.uniform(0.005, 0.015) * short, rng.uniform(0, 180))
    elif name == "focus blur":
        s = rng.uniform(0.3, 1.2)
        out = F.gaussian_blur(img, kernel_size=[5, 5], sigma=[s, s])
    elif name == "noise":
        s = rng.uniform(0.01, 0.03)
        g = torch.Generator().manual_seed(rng.getrandbits(63))
        out = (img + s * torch.randn(img.shape, generator=g, dtype=img.dtype)).clamp(0, 1)
    else:
        out = jpeg_roundtrip(img, rng.randint(30, 75))
    return out.to(img.dtype), name


def stress_image(pil, index):
    """The report's fixed "stress" version of a test photo: motion blur of 1% of the short
    side at an angle seeded by the photo's position in the test list (same every run)."""
    import numpy as np
    x = torch.from_numpy(np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    angle = random.Random(index).uniform(0, 180)
    y = motion_blur(x, STRESS_BLUR * min(x.shape[-2:]), angle)
    return Image.fromarray((y.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8))


# ------------------------------------------------ partly hidden objects (task 29n)

HIDE_MIN_SIDE = 32  # boxes smaller than this (px) are never partly hidden: a far key must stay visible
HIDE_AREA = (0.10, 0.35)  # share of the box one hiding rectangle covers
HIDE_CAP = 0.40  # never more than this share of a box
HIDE_ASPECT = (0.3, 3.3)


def hide_parts(img, boxes, rng):
    """Object-aware random erasing (task 29n): for each box whose sides are both at least
    `HIDE_MIN_SIDE` px, with chance 0.5 paint ONE rectangle fully inside it covering 10-35% of the
    box (never more than 40%), aspect ratio 0.3-3.3, filled with random noise or (half the time)
    one random flat colour. Pixels only: boxes and labels are not changed. Every random choice
    comes from `rng`, so a seeded or restored generator repeats it. Returns a new image."""
    out = img.clone()
    for b in boxes.tolist() if torch.is_tensor(boxes) else boxes:
        x0, y0 = math.ceil(b[0]), math.ceil(b[1])
        x1, y1 = min(math.floor(b[2]), out.shape[-1]), min(math.floor(b[3]), out.shape[-2])
        bw, bh = x1 - x0, y1 - y0
        if bw < HIDE_MIN_SIDE or bh < HIDE_MIN_SIDE:
            continue
        if rng.random() >= 0.5:
            continue
        area = rng.uniform(*HIDE_AREA) * bw * bh
        aspect = math.exp(rng.uniform(math.log(HIDE_ASPECT[0]), math.log(HIDE_ASPECT[1])))
        w = max(1, min(bw, int(round(math.sqrt(area * aspect)))))
        h = max(1, min(bh, int(round(math.sqrt(area / aspect)))))
        while w * h > HIDE_CAP * bw * bh:  # rounding must never push it over the cap
            if w >= h:
                w -= 1
            else:
                h -= 1
        left, top = rng.randint(x0, x1 - w), rng.randint(y0, y1 - h)
        if rng.random() < 0.5:
            fill = torch.tensor([rng.random() for _ in range(out.shape[0])], dtype=out.dtype)[:, None, None]
            out[:, top:top + h, left:left + w] = fill
        else:
            g = torch.Generator().manual_seed(rng.getrandbits(63))
            out[:, top:top + h, left:left + w] = torch.rand((out.shape[0], h, w), generator=g, dtype=out.dtype)
    return out


def hidden_image(pil, boxes, index):
    """The report's fixed "partly hidden" view of a test photo: one mid-grey rectangle (half the
    box's width x half its height = 25% of its area) inside every box whose sides are both at
    least `HIDE_MIN_SIDE` px, at a position seeded by the photo's index (same every run).
    `boxes` are (label, (x0, y0, x1, y1) fractions) as in `DetSample.boxes`."""
    out = pil.convert("RGB").copy()
    W, H = out.size
    rng = random.Random(index)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(out)
    for _, (fx0, fy0, fx1, fy1) in boxes:
        x0, y0 = math.ceil(fx0 * W), math.ceil(fy0 * H)
        x1, y1 = min(math.floor(fx1 * W), W), min(math.floor(fy1 * H), H)
        bw, bh = x1 - x0, y1 - y0
        if bw < HIDE_MIN_SIDE or bh < HIDE_MIN_SIDE:
            continue
        w, h = bw // 2, bh // 2
        left, top = rng.randint(x0, x1 - w), rng.randint(y0, y1 - h)
        draw.rectangle([left, top, left + w - 1, top + h - 1], fill=(128, 128, 128))
    return out


def train_transform(composite=None, rot_degrees=8, rot90_p=0.15, vflip_p=0.1, zoom_p=0.0, seed=0,
                    degrade_p=0.0, hide_p=0.0, log=print):
    """Random flip, small rotation, exact 90-degree turns, zoom in/out, shift, perspective, colour.

    Small tilts only (`rot_degrees`, default 8): boxes get looser as the tilt grows, which
    hurts above ~3 degrees (RESEARCH.md). Phone photos are often turned a full 90 degrees,
    and those turns keep boxes exact, so they are done separately (`rot90_p` chance,
    either direction) plus a rare upside-down flip (`vflip_p`).

    Boxes follow the image. A rotated box becomes the box around the rotated
    corners (a little loose, never cut). Boxes mostly pushed out of the frame
    are dropped. `composite` (a `CompositePaste`) runs first and adds pasted objects.
    With chance `zoom_p` (default 0 = off) a zoomed window around at least one box is cut out
    first (`zoom_crop`), so objects look like they do inside a test-time tile.
    With chance `degrade_p` (default 0 = off) ONE "phone camera" effect is applied last
    (motion blur, focus blur, noise or JPEG compression; `degrade`), pixels only.
    With chance `hide_p` (default 0 = off; task 29n) part of some objects is covered after the
    geometric changes and before the camera effect (`hide_parts`), pixels only.
    """
    zoom_rng = random.Random(seed)
    degrade_rng = random.Random(seed + 2)
    hide_rng = random.Random(seed + 3)
    if hide_p > 0:
        log(f"partly hiding objects in {hide_p:.0%} of training photos (boxes of {HIDE_MIN_SIDE}+ px only)")
    effects = available_effects() if degrade_p > 0 else []
    if degrade_p > 0:
        log(f"phone-camera effects on {degrade_p:.0%} of training photos: {', '.join(effects) or 'none available'}")
    t = v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(p=vflip_p),
        v2.RandomApply([v2.RandomChoice([v2.RandomRotation((90, 90), expand=True),
                                         v2.RandomRotation((270, 270), expand=True)])], p=rot90_p),
        v2.RandomAffine(degrees=rot_degrees, translate=(0.2, 0.2), scale=(0.5, 1.5)),
        v2.RandomPerspective(distortion_scale=0.3, p=0.3),
        v2.ColorJitter(0.3, 0.3, 0.3, 0.05),
        v2.ClampBoundingBoxes(),
        v2.SanitizeBoundingBoxes(min_size=MIN_BOX_PIXELS, labels_getter=lambda x: x[1]["labels"]),
    ])

    def apply(img, target):
        if composite is not None:
            img, target = composite(img, target)
        if zoom_p > 0 and zoom_rng.random() < zoom_p:
            img, target = zoom_crop(img, target, zoom_rng)
        h, w = img.shape[-2:]
        empty = len(target["boxes"]) == 0
        # background-only photo: torchvision skips empty box lists when a turn changes the
        # image size, so give it a stand-in box and throw the result away afterwards
        tb = torch.tensor([[0.0, 0.0, 1.0, 1.0]]) if empty else target["boxes"]
        tl = torch.zeros(1, dtype=torch.int64) if empty else target["labels"]
        boxes = tv_tensors.BoundingBoxes(tb, format="XYXY", canvas_size=(h, w))
        img, out = t(tv_tensors.Image(img), {"boxes": boxes, "labels": tl})
        if empty:
            out = {"boxes": out["boxes"][:0], "labels": out["labels"][:0]}
        img = img.as_subclass(torch.Tensor)
        if hide_p > 0 and hide_rng.random() < hide_p and len(out["boxes"]):
            img = hide_parts(img, out["boxes"].as_subclass(torch.Tensor), hide_rng)
        if degrade_p > 0 and degrade_rng.random() < degrade_p:
            img = degrade(img, degrade_rng, effects)[0]
        return img, {"boxes": out["boxes"].as_subclass(torch.Tensor),
                                               "labels": out["labels"]}

    def reseed(value):
        """Restart the transform's own random generators (data-loader workers call this)."""
        zoom_rng.seed(value)
        degrade_rng.seed(value + 2)
        hide_rng.seed(value + 3)
        if composite is not None and hasattr(composite, "rng"):
            composite.rng.seed(value + 1)

    def get_state():
        return (zoom_rng.getstate(), composite.rng.getstate() if hasattr(composite, "rng") else None,
                degrade_rng.getstate(), hide_rng.getstate())

    def set_state(state):
        zoom_rng.setstate(state[0])
        if state[1] is not None:
            composite.rng.setstate(state[1])
        if len(state) > 2:  # resume files saved before task 29e have no degrade entry
            degrade_rng.setstate(state[2])
        if len(state) > 3:  # resume files saved before task 29n have no hide entry
            hide_rng.setstate(state[3])
    apply.reseed, apply.get_state, apply.set_state = reseed, get_state, set_state
    return apply


def _seed_worker(worker_id):
    """DataLoader workers inherit copies of the transform's Python random generators, so
    without this every worker (and every epoch) would repeat the same "random" draws."""
    info = torch.utils.data.get_worker_info()
    transform = getattr(info.dataset, "transform", None)
    if transform is not None and hasattr(transform, "reseed"):
        transform.reseed(torch.initial_seed() % 2 ** 31)  # differs per worker and per epoch


# ---------------------------------------------------------------- training

def mean_ap(model, samples, min_score=0.05, classes=OBJECT_NAMES):
    """Mean over `classes` of AP@0.5 on `samples` (objects with no boxes are skipped); None if no boxes."""
    results = predict_samples(model, samples, min_score, classes=classes)
    return _mean([average_precision(results, c) for c in classes])


def lr_factor(it, total, warmup):
    """Linear warm-up for `warmup` steps, then cosine decay to 2% of the starting rate."""
    if it < warmup:
        return (it + 1) / warmup
    progress = (it - warmup) / max(1, total - warmup)
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


RFS_MAX = 3.0  # task 29m: a photo is shown at most 3 times per epoch


def repeat_factors(samples, thresh, classes=OBJECT_NAMES):
    """Task 29m, repeat factor sampling (as in detectron2's RepeatFactorTrainingSampler).

    f(c) = share of `samples` containing object c, r(c) = min(3, max(1, sqrt(thresh / f(c))));
    a photo's factor is the largest r of its objects (1 for a photo without boxes).
    Returns (factors, info) with info = {"thresh", "objects": {name: {"share", "factor"}},
    "photos", "per_epoch"}."""
    samples = list(samples)
    present = [{name for name, _ in s.boxes} for s in samples]
    n = max(1, len(samples))
    objects = {}
    for c in classes:
        k = sum(c in p for p in present)
        if k:
            f = k / n
            objects[c] = {"share": f, "factor": min(RFS_MAX, max(1.0, math.sqrt(thresh / f)))}
    factors = [max((objects[c]["factor"] for c in p if c in objects), default=1.0) for p in present]
    return factors, {"thresh": thresh, "objects": objects, "photos": len(samples),
                     "per_epoch": round(sum(factors))}


def format_repeat_factors(info):
    parts = [f"{c} in {100 * o['share']:.0f}% of photos x{o['factor']:.2f}"
             for c, o in sorted(info["objects"].items(), key=lambda kv: kv[1]["share"])]
    return (f"repeat factors: {', '.join(parts) or 'no boxes'}; "
            f"epoch {info['photos']} -> {info['per_epoch']} photos")


def repeat_epoch(samples, factors, rng):
    """One epoch's photo list: each photo floor(r) times plus once more with chance r - floor(r)
    (seeded `rng`), then trimmed or topped up with random picks to round(sum of r) photos, so
    every epoch has the same length."""
    samples = list(samples)
    picked = []
    for s, r in zip(samples, factors):
        k = math.floor(r)
        picked += [s] * (k + (1 if rng.random() < r - k else 0))
    n = round(sum(factors))
    if len(picked) > n:
        keep = sorted(rng.sample(range(len(picked)), n))
        picked = [picked[i] for i in keep]
    base = list(picked) or samples
    while len(picked) < n and base:
        picked.append(rng.choice(base))
    return picked


def train_detector(train_samples, epochs=10, batch_size=4, lr=None, pretrained=True,
                   max_batches=None, device=None, log=print, seed=0, val_samples=None,
                   patience=4, warmup=200, grad_clip=10.0, stats=None, composite=0.0,
                   rot_degrees=8, rot90_p=0.15, negatives=None, neg_frac=0.15,
                   zoom_crop_p=0.0, ema_decay=0.0, resume_path=None, workers=0,
                   gold=None, init_state=None, keep_resume=False, degrade_p=0.0,
                   cooldown_epochs=0, rfs_thresh=0.0, paste_balance=False, hide_p=0.0,
                   paint_ignored=False, classes=OBJECT_NAMES, image_size=IMAGE_SIZE):
    """Train on samples from `scan_detection`. Returns (model, history of train loss).

    Recipe (RESEARCH.md): SGD with lr 0.005 x batch/8 unless `lr` is given, linear
    warm-up then cosine decay, gradient clipping, and mixed precision on CUDA only.
    With `val_samples` (split off the train set, by video/photo) it scores mAP@0.5
    after every epoch, keeps the best epoch's weights and stops after `patience`
    epochs without improvement. `composite` is the chance (0-1) of pasting
    objects from other training photos into a photo (composite.py). `stats`, if given,
    `zoom_crop_p` is the chance of training on a zoomed window around a box (0 = off).
    `ema_decay` > 0 (e.g. 0.995) keeps a moving average of the weights, which is what gets
    validated, kept and saved (0 = off).
    `negatives` are background-only photos (no boxes); each epoch mixes in a fresh random
    pick of them, at most `neg_frac` (15%) of that epoch's photos. `stats`, if given,
    is filled with the per-epoch validation mAP ("val_map"), the best epoch, the number of epochs run,
    the device that trained ("device": GPU name or "cpu") and whether mixed precision was on ("amp").
    `resume_path`: after every epoch the whole training state is saved there (temp file, then
    rename); if the file exists and was made with the same settings, training continues from
    the next epoch (random draws are restored too, but with `workers` > 0 the photo order may
    differ from an unbroken run). The file is removed when training ends normally.
    `workers` loads photos in that many extra processes (0 = in the training process).
    `gold`: a manifest from `gold.load_gold`; training refuses (GoldLeak) if any gold image is in
    the training, validation or background photos.
    `keep_resume`: leave the resume file in place after a normal finish, for a caller that
    deletes it only once the model is safely saved (so a crash after training loses nothing).
    `degrade_p`: chance of one "phone camera" effect (blur, noise, JPEG) per training photo
    (task 29e; 0 = off). Training photos only, never validation, test or gold.
    `init_state`: start from these weights (a state dict, e.g. the current model's) instead of
    the freshly built model; None = fresh start (COCO weights when `pretrained`).
    `cooldown_epochs` (task 29l; 0 = off): when the best epoch ended at more than 10% of the
    starting rate, reload its weights and train this many more epochs with the rate falling in a
    straight line from that epoch's rate to 0; the cooled weights are kept only if validation mAP
    is at least as good. Needs `val_samples`. Result in `stats["cooldown"]`.
    `rfs_thresh` (task 29m; 0 = off, try 0.5): repeat factor sampling, so photos of a rare object
    (keys) are shown more often per epoch (`repeat_factors`); factors in `stats["repeat_factors"]`.
    `paste_balance` (task 29m): with `composite` > 0, pick the object to paste uniformly first,
    then one of its crops (otherwise the object with the most boxes is pasted most).
    `hide_p` (task 29n; 0 = off, try 0.3): chance per training photo of covering part of some
    objects (`hide_parts`); training photos only, never validation, test or gold.
    `paint_ignored` (task 29s): paint Open Images' small/grouped unlabelled objects over with the
    photo's mean colour before any other change, so they are not taught as background; photos
    that would be painted over 30% are left out. Training photos only.
    `classes`, `image_size` (task 38): the objects to learn, in label order, and the (shortest,
    longest) photo side; the defaults are the three original objects and `IMAGE_SIZE`. With other
    classes the resume file also remembers which objects and photos it was made with.
    """
    classes = tuple(classes)
    if gold:
        from .gold import assert_no_gold
        assert_no_gold(list(train_samples) + list(val_samples or []) + list(negatives or []), gold)
    if paint_ignored:
        train_samples = paintable_samples(train_samples, log)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lr = 0.005 * batch_size / 8 if lr is None else lr
    model = build_detector(num_objects=len(classes), pretrained=pretrained, min_size=image_size[0],
                           max_size=image_size[1])
    if init_state is not None:
        model.load_state_dict(init_state)
    model = model.to(device)
    paste = (CompositePaste(crop_pool(train_samples, classes), composite, seed=seed, balance=paste_balance)
             if composite > 0 else None)
    if paste_balance:
        if paste is None:
            log("--paste-balance does nothing without --composite: no objects are pasted")
        else:
            sizes = ", ".join(f"{k} {v}" for k, v in paste.pool_sizes(classes).items())
            log(f"paste pool: {sizes or 'empty'} crops (each object picked equally often)")
    rfs = None
    if rfs_thresh > 0:
        factors, rfs = repeat_factors(train_samples, rfs_thresh, classes)
        log(format_repeat_factors(rfs))
    transform = train_transform(paste, rot_degrees, rot90_p, zoom_p=zoom_crop_p, seed=seed,
                                degrade_p=degrade_p, hide_p=hide_p, log=log)
    negatives = list(negatives or [])
    n_neg = min(len(negatives), round(len(train_samples) * neg_frac / (1 - neg_frac)))
    rng = random.Random(seed)
    pin = str(device).startswith("cuda") and workers > 0

    def epoch_loader():
        extra = rng.sample(negatives, n_neg) if n_neg else []
        photos = repeat_epoch(train_samples, factors, rng) if rfs is not None else list(train_samples)
        ds = DetectionDataset(photos + extra, classes=classes, transform=transform,
                              paint_ignored=paint_ignored)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                          num_workers=workers, worker_init_fn=_seed_worker if workers else None,
                          pin_memory=pin)

    loader = epoch_loader()
    per_epoch = min(len(loader), max_batches) if max_batches else len(loader)
    total = max(1, per_epoch * epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: lr_factor(it, total, warmup))
    amp = device == "cuda" or str(device).startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=amp)
    ema = None
    if ema_decay > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
    step = 0
    history, val_history = [], []
    best, best_epoch, best_state = -1.0, 0, None
    settings = dict(epochs=epochs, batch_size=batch_size, lr=lr, seed=seed, composite=composite,
                    rot_degrees=rot_degrees, rot90_p=rot90_p, neg_frac=neg_frac, zoom=zoom_crop_p,
                    ema=ema_decay, max_batches=max_batches, n_train=len(train_samples),
                    n_neg=len(negatives), warmup=warmup)
    if degrade_p:  # only added when used, so older resume files still match
        settings["degrade_p"] = degrade_p
    if init_state is not None:  # only added when used, so older resume files still match
        settings["init"] = "given"
    if cooldown_epochs:  # task 29l; only added when used, so older resume files still match
        settings["cooldown_epochs"] = cooldown_epochs
    if rfs_thresh:  # task 29m; only added when used, so older resume files still match
        settings["rfs_thresh"] = rfs_thresh
    if paste_balance:
        settings["paste_balance"] = True
    if hide_p:  # task 29n; only added when used, so older resume files still match
        settings["hide_p"] = hide_p
    if paint_ignored:  # task 29s; only added when used, so older resume files still match
        settings["paint_ignored"] = True
    if classes != tuple(OBJECT_NAMES):  # task 38; only added when used, so older resume files still match
        settings["classes"] = list(classes)
        # paths only: replay boxes can differ a little between GPU types
        settings["photos"] = hashlib.sha256(
            "\n".join(sorted(str(s.path) for s in train_samples)).encode()).hexdigest()
    if tuple(image_size) != IMAGE_SIZE:
        settings["image_size"] = [int(x) for x in image_size]
    best_step = 0  # optimiser steps done at the end of the best epoch (its learning rate)
    phase, cool_done, cool = "main", 0, None
    cool_sched_state = None
    start = 0
    ck = None
    if resume_path and os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device, weights_only=True)
        except Exception as e:  # empty or cut-off file (e.g. a Drive write that never finished)
            broken = resume_path + ".broken"
            os.replace(resume_path, broken)
            log(f"resume file {resume_path} could not be read ({type(e).__name__}): "
                f"moved it to {broken} and starting fresh")
    if ck is not None:
        if not isinstance(ck, dict) or ck.get("settings") != settings:
            log(f"resume file {resume_path} was made with different settings: starting fresh")
        else:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            if ema is not None:
                ema.load_state_dict(ck["ema"])
            start, step = ck["epoch"], ck["step"]
            history, val_history = ck["history"], ck["val_history"]
            best, best_epoch, best_state = ck["best"], ck["best_epoch"], ck["best_state"]
            best_step = ck.get("best_step", best_epoch * per_epoch)  # older files: estimate
            rng.setstate(ck["rng"])
            transform.set_state(ck["transform_rng"])
            torch.set_rng_state(ck["torch_rng"].cpu())
            phase = ck.get("phase", "main")
            if phase == "cooldown":
                cool_done, cool, cool_sched_state = ck["cool_epoch"], ck["cool"], ck["cool_sched"]
                log(f"resuming from {resume_path}: training done, {cool_done} of "
                    f"{cooldown_epochs} cool-down epochs already done")
            else:
                log(f"resuming from {resume_path}: {start} of {epochs} epochs already done")

    def save_resume(epoch):
        tmp = resume_path + ".tmp"
        torch.save(dict(settings=settings, model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), scaler=scaler.state_dict(),
                        ema=ema.state_dict() if ema is not None else None,
                        epoch=epoch, step=step, history=history, val_history=val_history,
                        best=best, best_epoch=best_epoch, best_state=best_state, best_step=best_step,
                        rng=rng.getstate(), transform_rng=transform.get_state(),
                        torch_rng=torch.get_rng_state(), phase=phase, cool_epoch=cool_done,
                        cool=cool, cool_sched=cool_sched.state_dict() if phase == "cooldown" else None),
                   tmp)
        os.replace(tmp, resume_path)

    def run_epoch(loader, scheduler):
        nonlocal step
        model.train()
        loss_sum, n = 0.0, 0
        for i, (images, targets) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = sum(model(images, targets).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            step += 1
            if ema is not None:
                if step <= warmup:  # copy the raw weights until warm-up ends, then average
                    ema.module.load_state_dict(model.state_dict())
                else:
                    ema.update_parameters(model)
            loss_sum += float(loss.detach())
            n += 1
        return loss_sum / max(n, 1)

    def kept_weights():
        return {k: t.detach().clone()
                for k, t in (ema.module if ema is not None else model).state_dict().items()}

    def validate():
        v = mean_ap(ema.module if ema is not None else model, val_samples, classes=classes)
        return 0.0 if v is None else v

    stopped = False
    for epoch in range(start if phase == "main" else epochs, epochs):
        if epoch:
            loader = epoch_loader()
        history.append(run_epoch(loader, sched))
        msg = f"epoch {epoch + 1}/{epochs}: loss {history[-1]:.3f}"
        if val_samples:
            v = validate()
            val_history.append(v)
            msg += f", validation mAP {100 * v:.1f}%"
            if v > best:
                best, best_epoch, best_step = v, epoch + 1, step
                best_state = kept_weights()
            log(msg)
            if epoch + 1 - best_epoch >= patience:
                log(f"no improvement for {patience} epochs: stopping, keeping epoch {best_epoch}")
                stopped = True
        else:
            log(msg)
        if resume_path and not stopped:
            save_resume(epoch + 1)
        if stopped:
            break
    if cooldown_epochs > 0:
        if phase == "main":
            cool = _cooldown_plan(cooldown_epochs, best_state, best_epoch, lr_factor(best_step, total, warmup),
                                  best, bool(val_samples), log)
        if cool.get("run"):
            n_cool = max(1, per_epoch * cooldown_epochs)
            f0 = cool["start_factor"]
            if phase == "main":  # start the cool-down from the kept (best) weights
                model.load_state_dict(best_state)
                if ema is not None:
                    ema.module.load_state_dict(best_state)
            cool_sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda it: f0 * max(0.0, 1.0 - it / n_cool))
            if cool_sched_state is not None:  # resumed mid cool-down: same rate as before the break
                cool_sched.load_state_dict(cool_sched_state)
                for g, r in zip(opt.param_groups, cool_sched.get_last_lr()):
                    g["lr"] = r
            phase = "cooldown"
            for c in range(cool_done, cooldown_epochs):
                loss = run_epoch(epoch_loader(), cool_sched)
                v = validate()
                cool["val_map"].append(v)
                cool_done = c + 1
                log(f"cool-down epoch {cool_done}/{cooldown_epochs}: loss {loss:.3f}, "
                    f"validation mAP {100 * v:.1f}%")
                if v >= best:
                    best, best_state, cool["kept"] = v, kept_weights(), True
                cool["after"] = best if cool["kept"] else max(cool["val_map"])
                if resume_path:
                    save_resume(len(history))
            log(f"best epoch {best_epoch} was at {100 * f0:.0f}% of the starting rate; cooled down "
                f"{cooldown_epochs} epochs: validation mAP {100 * cool['before']:.1f}% -> "
                f"{100 * cool['after']:.1f}% ({'kept' if cool['kept'] else 'not kept'})")
    if resume_path and not keep_resume and os.path.exists(resume_path):
        os.remove(resume_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    elif ema is not None:
        model.load_state_dict(ema.module.state_dict())
    if stats is not None:
        stats.update(val_map=val_history, best_epoch=best_epoch or len(history),
                     epochs_run=len(history), device=device_name(device), amp=bool(amp),
                     split_version=SPLIT_VERSION, eval_version=EVAL_VERSION)
        if cooldown_epochs > 0:
            stats["cooldown"] = {k: v for k, v in cool.items() if k != "run"}
        if rfs is not None:
            stats["repeat_factors"] = rfs
    return model, history


COOLDOWN_MIN_FACTOR = 0.1  # best epoch already at or below 10% of the starting rate: no cool-down


def _cooldown_plan(epochs, best_state, best_epoch, factor, best, has_val, log):
    """Task 29l: decide whether to cool down. Returns the `stats["cooldown"]` dict (+ "run")."""
    plan = dict(epochs=epochs, start_factor=float(factor), before=float(max(best, 0.0)),
                after=float(max(best, 0.0)), kept=False, val_map=[], run=False)
    if not has_val or best_state is None:
        plan["skipped"] = "no validation photos"
        log("cool-down skipped: it needs validation photos to judge it")
    elif factor <= COOLDOWN_MIN_FACTOR:
        plan["skipped"] = "best epoch already at a low rate"
        log(f"cool-down skipped: best epoch {best_epoch} was already at {100 * factor:.0f}% "
            f"of the starting rate")
    else:
        plan["run"] = True
    return plan


def save_detector(model, path, history=(), extra=None, classes=OBJECT_NAMES):
    t = model.transform
    torch.save({"state_dict": model.state_dict(), "classes": list(classes),
                "history": list(history), "image_size": [int(t.min_size[0]), int(t.max_size)],
                **(extra or {})}, path)


def device_name(device):
    """Task 29p: the GPU's name (e.g. "Tesla T4") for a CUDA device, else "cpu"."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.device(device))
    return "cpu"


def load_detector(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    min_size, max_size = ck.get("image_size", OLD_IMAGE_SIZE)
    model = build_detector(len(ck["classes"]), pretrained=False, min_size=min_size, max_size=max_size)
    model.load_state_dict(ck["state_dict"])
    model.thresholds = dict(ck.get("thresholds", {}))  # old checkpoints: none, so 0.5 everywhere
    return model.to(device).eval(), ck["classes"]


DEFAULT_CUTOFF = 0.5
MIN_VAL_BOXES = 20  # fewer validation boxes than this for an object: keep DEFAULT_CUTOFF


def _cut(model, label, min_score):
    """min_score if given, else the cut-off saved for this object in the checkpoint, else 0.5."""
    if min_score is not None:
        return min_score
    return getattr(model, "thresholds", {}).get(label, DEFAULT_CUTOFF)


@torch.no_grad()
def detect(model, image, classes=OBJECT_NAMES, min_score=None):
    """Find objects in a PIL image. Returns [{"label", "score", "box": (x0,y0,x1,y1) fractions}].

    min_score=None uses each object's own saved cut-off (see `best_thresholds`), else 0.5."""
    import numpy as np
    device = next(model.parameters()).device
    model.eval()
    img = image.convert("RGB")
    w, h = img.size
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).to(device)
    out = model([t])[0]
    return [{"label": classes[int(l) - 1], "score": float(s),
             "box": (float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h)}
            for b, l, s in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu())
            if float(s) >= _cut(model, classes[int(l) - 1], min_score)]


TTA_SCALE = 1.3
TILE_FRAC = 0.6  # a tile is 60% of the photo side: 2x2 tiles overlap by 20%


def _unmirror(box):
    return (1.0 - box[2], box[1], 1.0 - box[0], box[3])


def _tile_boxes():
    """The four tile windows as fractions (x0, y0, x1, y1) of the photo."""
    o = 1.0 - TILE_FRAC
    return [(x, y, x + TILE_FRAC, y + TILE_FRAC) for y in (0.0, o) for x in (0.0, o)]


def detect_tta(model, image, classes=OBJECT_NAMES, min_score=None, tiles=False):
    """`detect` with test-time augmentation (task 23g). Off by default everywhere.

    Runs the detector on the photo, its mirror image and a 1.3x larger version
    (the model's resize is raised for that pass, so objects really look bigger).
    With `tiles=True` it also runs on four overlapping tiles, each upscaled by
    the model's own resize, which helps small, far-away objects. All boxes are
    mapped back to the full photo and merged with weighted boxes fusion
    (`ensemble-boxes`). Plain TTA averages scores; with tiles a box seen by one
    tile alone would be averaged down below any threshold, so scores use the
    maximum instead.
    """
    from ensemble_boxes import weighted_boxes_fusion

    img = image.convert("RGB")
    w, h = img.size
    passes = [detect(model, img, classes, 0.05),
              [dict(f, box=_unmirror(f["box"]))
               for f in detect(model, img.transpose(Image.FLIP_LEFT_RIGHT), classes, 0.05)]]
    transform = getattr(model, "transform", None)
    if transform is not None:  # scale pass: make the model look at the photo larger
        old = (transform.min_size, transform.max_size)
        transform.min_size = tuple(int(m * TTA_SCALE) for m in old[0])
        transform.max_size = int(old[1] * TTA_SCALE)
        try:
            passes.append(detect(model, img, classes, 0.05))
        finally:
            transform.min_size, transform.max_size = old
    if tiles:
        for x0, y0, x1, y1 in _tile_boxes():
            tile = img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
            tw, th = (x1 - x0), (y1 - y0)
            passes.append([dict(f, box=(x0 + f["box"][0] * tw, y0 + f["box"][1] * th,
                                        x0 + f["box"][2] * tw, y0 + f["box"][3] * th))
                           for f in detect(model, tile, classes, 0.05)])
    clip = lambda b: [min(1.0, max(0.0, v)) for v in b]
    boxes = [[clip(f["box"]) for f in p] or [[0, 0, 0, 0]] for p in passes]
    scores = [[f["score"] for f in p] or [0.0] for p in passes]
    labels = [[classes.index(f["label"]) for f in p] or [0] for p in passes]
    b, sc, lb = weighted_boxes_fusion(boxes, scores, labels, iou_thr=0.55, skip_box_thr=0.05,
                                      conf_type="max" if tiles else "avg")
    found = [{"label": classes[int(l)], "score": float(s), "box": tuple(float(v) for v in bx)}
             for bx, s, l in zip(b, sc, lb) if float(s) >= _cut(model, classes[int(l)], min_score) and bx[2] > bx[0] and bx[3] > bx[1]]
    return sorted(found, key=lambda f: -f["score"])


# -------------------------------------------------------------- evaluation

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def size_bin(box):
    """Near/far from how much of the photo the box fills."""
    a = box_area(box)
    return next(name for name, lo, hi in SIZE_BINS if lo <= a < hi)


def position_bin(box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return "centre" if 0.25 <= cx <= 0.75 and 0.25 <= cy <= 0.75 else "edge"


IGNORE_OVERLAP = 0.5  # share of a detection inside an ignore box (Open Images' group-of rule)


def on_ignored(box, sample, label):
    """Task 29s: does this detection of `label` lie at least half inside one of the photo's ignore
    boxes (small/grouped objects Open Images marked but we don't label)? Then an unmatched
    detection is neither a hit nor a false alarm. Ignore boxes only cover the photo's own object."""
    ignore = getattr(sample, "ignore", ())
    if not ignore or sample.folder != label:
        return False
    area = box_area(box)
    return any(box_area((max(box[0], g[0]), max(box[1], g[1]), min(box[2], g[2]), min(box[3], g[3])))
               >= IGNORE_OVERLAP * area > 0 for g in ignore)


def average_precision(images, label, keep=lambda box, sample: True, iou_thresh=0.5):
    """AP@0.5 (area under the precision/recall curve) for one object.

    images: [(sample, gt, preds)] with gt [(label, box)] and preds [(label, score, box)]
    in fractions. `keep(box, sample)` restricts the score to a subset (e.g. far
    objects): ground truths outside it are ignored, as are predictions that
    match them, and unmatched predictions on an ignore box (`on_ignored`). Returns None when
    the subset has no ground-truth boxes.
    """
    scored, n_gt = [], 0
    for sample, gt, preds in images:
        g = [b for l, b in gt if l == label]
        n_gt += sum(1 for b in g if keep(b, sample))
        used = set()
        for l, s, b in sorted((p for p in preds if p[0] == label), key=lambda p: -p[1]):
            best, best_iou = None, iou_thresh
            for j, gb in enumerate(g):
                if j not in used and iou(b, gb) >= best_iou:
                    best, best_iou = j, iou(b, gb)
            if best is not None:
                used.add(best)
                if keep(g[best], sample):
                    scored.append((s, 1))
            elif keep(b, sample) and not on_ignored(b, sample, label):
                scored.append((s, 0))
    if n_gt == 0:
        return None
    scored.sort(key=lambda x: -x[0])
    tp = fp = 0
    points = []
    for _, hit in scored:
        tp, fp = tp + hit, fp + (1 - hit)
        points.append((tp / n_gt, tp / (tp + fp)))
    ap, prev_recall = 0.0, 0.0
    for i, (recall, _) in enumerate(points):
        precision = max(p for _, p in points[i:])  # monotone precision envelope
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def predict_samples(model, samples, min_score=0.05, tta=None, stress=False, hidden=False,
                    classes=OBJECT_NAMES):
    """Run the detector on test samples. Returns [(sample, gt, preds)] for `average_precision`.

    `tta` is None (plain), "flip" (original + mirror + 1.3x) or "tiles" (also 4 tiles).
    `stress`: score a fixed motion-blurred copy of each photo instead (`stress_image`).
    `hidden`: score a fixed "partly hidden" copy instead (`hidden_image`, task 29n).
    `classes`: the model's own object list, in label order (a grown model has more than three)."""
    out = []
    for i, s in enumerate(samples):
        with Image.open(s.path) as raw:
            im = stress_image(raw, i) if stress else hidden_image(raw, s.boxes, i) if hidden else raw
            found = (detect_tta(model, im, classes, min_score=min_score, tiles=(tta == "tiles"))
                     if tta else detect(model, im, classes, min_score=min_score))
        out.append((s, list(s.boxes), [(f["label"], f["score"], f["box"]) for f in found]))
    return out


def _greedy(preds, g, label, cut, iou_thresh=0.5):
    """Greedy-by-score matching of one object's detections (score >= cut) to its gt boxes `g`.
    Returns (matched gt indices, unmatched detection boxes)."""
    used, extra = set(), []
    for _, s, b in sorted((p for p in preds if p[0] == label and p[1] >= cut), key=lambda p: -p[1]):
        best, best_iou = None, iou_thresh
        for j, gb in enumerate(g):
            if j not in used and iou(b, gb) >= best_iou:
                best, best_iou = j, iou(b, gb)
        if best is None:
            extra.append(b)
        else:
            used.add(best)
    return used, extra


def _match(preds, gt, label, cut, iou_thresh=0.5, sample=None):
    """(true positives, false positives) for one object in one photo at score cut-off `cut`.
    With `sample`, unmatched detections on its ignore boxes don't count (task 29s)."""
    used, extra = _greedy(preds, [b for l, b in gt if l == label], label, cut, iou_thresh)
    return len(used), sum(not on_ignored(b, sample, label) for b in extra)


def cutoff_table(images, classes=OBJECT_NAMES, cuts=None):
    """Per object: {"cutoff", "precision", "recall", "n"} at `cuts` (default: F1 sweep 0.05-0.95).

    images: [(sample, gt, preds)] as from `predict_samples` (low min_score, e.g. 0.05).
    An object with fewer than MIN_VAL_BOXES ground-truth boxes keeps 0.5 (too noisy to pick)."""
    sweep = [round(0.05 * i, 2) for i in range(1, 20)]
    out = {}
    for label in classes:
        n = sum(1 for _, gt, _ in images for l, _ in gt if l == label)

        def pr(cut):
            tp = fp = 0
            for sample, gt, preds in images:
                a, b = _match(preds, gt, label, cut, sample=sample)
                tp, fp = tp + a, fp + b
            return (tp / (tp + fp) if tp + fp else 0.0), (tp / n if n else 0.0)

        if cuts is not None:
            cut = cuts.get(label, DEFAULT_CUTOFF)
        elif n < MIN_VAL_BOXES:
            cut = DEFAULT_CUTOFF
        else:
            def f1(c):
                p, r = pr(c)
                return 2 * p * r / (p + r) if p + r else 0.0
            cut = max(sweep, key=lambda c: (f1(c), -abs(c - DEFAULT_CUTOFF)))
        p, r = pr(cut)
        out[label] = {"cutoff": cut, "precision": p, "recall": r, "n": n}
    return out


# ------------------------------------------- task 29r: what kind of mistakes (TIDE-style)

ERROR_MIN_BOXES = 20  # fewer gt boxes than this for an object: "(too few boxes to say)"
IGNORED = "on an unlabelled small object (ignored)"  # task 29s: counted, but not a mistake
EXTRA_TYPES = ("loose box", "called another object", "duplicate", "on the background", "other", IGNORED)
ERROR_HINTS = {
    "missed (mostly small/far)": "29m practise keys / --zoom-crop-p",
    "missed": "more photos of this object from new places and angles",
    "loose box": "box quality: look at the contact sheet (OWLv2 labels)",
    "on the background": "more background-only photos (--neg-frac)",
    "called another object": "the objects get confused: tell Alex",
    "duplicate": "two boxes on one object: tell Alex",
    "other": "mixed mistakes: look at the photos",
}


def _empty_errors():
    return {"boxes": 0, "found": 0, "loose box": 0, "called another object": 0, "missed": 0,
            "missed by size": {name: 0 for name, _, _ in SIZE_BINS},
            "extra": {t: 0 for t in EXTRA_TYPES}}


def error_breakdown(images, classes=OBJECT_NAMES, cuts=None, fg=0.5, bg=0.1):
    """Sort every mistake into one plain type, per object (task 29r, TIDE-style; report only).

    images: [(sample, gt, preds)] from `predict_samples` (reused, no new predictions). Each
    object is judged at its cut-off (`cuts` = the model's saved thresholds, else 0.5).
    Ground-truth boxes are matched greedily by score as in `_match` (same name, IoU >= fg =
    found). An unmatched gt box is a "loose box" if a same-name detection overlaps it with IoU in
    [bg, fg), else "called another object" if another object's detection has IoU >= fg, else
    "missed" (also counted per size bin). An unmatched detection is, in this order: ignored (at
    least half inside one of the photo's ignore boxes, as in the scores; task 29s), "loose box"
    (same-name gt with IoU in [bg, fg), each gt counted once), "called another object" (IoU >= fg
    with another object's gt), "duplicate" (IoU >= fg with an already-found same-name gt), "on the
    background" (IoU < bg with every gt box), else "other".
    Returns {object: {"boxes", "found", "loose box", "called another object", "missed",
    "missed by size": {bin: n}, "extra": {type: n}}}; found + loose + another + missed = boxes."""
    cuts = cuts or {}
    out = {c: _empty_errors() for c in classes}
    for sample, gt, preds in images:
        dets = {c: [p for p in preds if p[0] == c and p[1] >= cuts.get(c, DEFAULT_CUTOFF)]
                for c in classes}
        for c in classes:
            t, g = out[c], [b for l, b in gt if l == c]
            others_gt = [b for l, b in gt if l != c]
            others_det = [b for o in classes if o != c for _, _, b in dets[o]]
            found, extra = _greedy(dets[c], g, c, -math.inf, fg)
            t["boxes"] += len(g)
            t["found"] += len(found)
            for j, gb in enumerate(g):
                if j in found:
                    continue
                if any(bg <= iou(b, gb) < fg for _, _, b in dets[c]):
                    t["loose box"] += 1
                elif any(iou(b, gb) >= fg for b in others_det):
                    t["called another object"] += 1
                else:
                    t["missed"] += 1
                    t["missed by size"][size_bin(gb)] += 1
            loose_used = set()
            for b in extra:
                if on_ignored(b, sample, c):
                    t["extra"][IGNORED] += 1
                    continue
                loose = [j for j, gb in enumerate(g)
                         if j not in found and j not in loose_used and bg <= iou(b, gb) < fg]
                if loose:
                    loose_used.add(loose[0])
                    kind = "loose box"
                elif any(iou(b, gb) >= fg for gb in others_gt):
                    kind = "called another object"
                elif any(iou(b, g[j]) >= fg for j in found):
                    kind = "duplicate"
                elif all(iou(b, gb) < bg for _, gb in gt):
                    kind = "on the background"
                else:
                    kind = "other"
                t["extra"][kind] += 1
    return out


def biggest_problem(t):
    """(type, hint) of the most common mistake for one object's `error_breakdown` row, or None
    when there are too few boxes or no mistakes. Loose boxes and wrong names are counted once per
    event (the larger of the missed-box side and the extra-box side)."""
    if t["boxes"] < ERROR_MIN_BOXES:
        return None
    ex = t["extra"]
    counts = [("missed", t["missed"]),
              ("loose box", max(t["loose box"], ex["loose box"])),
              ("on the background", ex["on the background"]),
              ("called another object", max(t["called another object"], ex["called another object"])),
              ("duplicate", ex["duplicate"]), ("other", ex["other"])]
    kind, n = max(counts, key=lambda kn: kn[1])  # first in this order wins a tie
    if n == 0:
        return None
    if kind == "missed" and 2 * t["missed by size"][SIZE_BINS[0][0]] >= t["missed"]:
        kind = "missed (mostly small/far)"
    return kind, ERROR_HINTS[kind]


def _error_counts(t):
    small = t["missed by size"][SIZE_BINS[0][0]]
    text = (f"found {t['found']}, loose box {t['loose box']}, called another object "
            f"{t['called another object']}, missed {t['missed']}"
            + (f" ({small} small/far)" if small else ""))
    extras = [f"{n} {k if k != 'on the background' else 'on background'}"
              for k, n in t["extra"].items() if n]
    return text + " | extra: " + (", ".join(extras) if extras else "none")


def format_errors(table, title=None, hints=True):
    """Plain lines for `error_breakdown`: one per object, then (with `hints`) its biggest problem."""
    lines = [title] if title else []
    for label, t in table.items():
        lines.append(f"  {label} ({t['boxes']} boxes): {_error_counts(t)}")
        if hints:
            if t["boxes"] < ERROR_MIN_BOXES:
                lines.append("    biggest problem: (too few boxes to say)")
            else:
                bp = biggest_problem(t)
                lines.append("    biggest problem: " + ("none" if bp is None else f"{bp[0]} -> {bp[1]}"))
    return "\n".join(lines)


def format_errors_side(table_a, table_b, a="A", b="B", title=None):
    """`compare`: the two models' mistake counts per object, one line each (same photos)."""
    lines = [title] if title else []
    for label in table_a:
        lines.append(f"  {label} ({table_a[label]['boxes']} boxes):")
        for name, t in ((a, table_a), (b, table_b)):
            bp = biggest_problem(t[label]) if t[label]["boxes"] >= ERROR_MIN_BOXES else ("too few boxes to say",)
            lines.append(f"    {name}: {_error_counts(t[label])}"
                         + (f"  [biggest: {bp[0]}]" if bp else ""))
    return lines


def ignored_summary(samples, classes=OBJECT_NAMES):
    """Task 29s: one report line per object that has ignore boxes in these photos."""
    counts = {c: sum(len(s.ignore) for s in samples if s.folder == c) for c in classes}
    return [f"{c}: {n} small/grouped boxes from Open Images are ignored in scoring"
            for c, n in counts.items() if n]


def best_thresholds(model, val_samples, classes=OBJECT_NAMES):
    """Score cut-off per object with the best F1 on VALIDATION photos only (never test/gold).
    Returns {object: cut-off}; objects with fewer than 20 validation boxes keep 0.5."""
    images = predict_samples(model, val_samples, 0.05, classes=classes)
    return {k: v["cutoff"] for k, v in cutoff_table(images, classes).items()}


def format_cutoffs(table):
    lines = ["\nscore cut-off per object (chosen on validation photos)"]
    for label, t in table.items():
        note = "" if t["n"] >= MIN_VAL_BOXES else "  (too few validation boxes: kept 0.5)"
        lines.append(f"  {label:<28}cut-off {t['cutoff']:.2f}   precision {100 * t['precision']:.0f}%"
                     f"   recall {100 * t['recall']:.0f}%   ({t['n']} boxes){note}")
    return "\n".join(lines)


def false_alarms_per_photo(model, negatives, min_score=0.5):
    """Average number of objects the detector claims in background-only photos (lower is better).

    None if there are no negative photos."""
    if not negatives:
        return None
    total = 0
    for s in negatives:
        with Image.open(s.path) as im:
            total += len(detect(model, im, min_score=min_score))
    return total / len(negatives)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def build_report(results, classes=OBJECT_NAMES):
    """mAP@0.5 overall and broken down by source, object size, position and video.

    Returns {section: {row name: (mAP or None, number of ground-truth boxes)}}.
    """
    def n_boxes(keep):
        return sum(1 for s, gt, _ in results for _, b in gt if keep(b, s))

    def section(keep):
        return _mean([average_precision(results, c, keep) for c in classes]), n_boxes(keep)

    report = {"overall": {"all": section(lambda b, s: True)},
              "per object": {c: (average_precision(results, c),
                                 sum(1 for _, gt, _ in results for l, _ in gt if l == c))
                             for c in classes},
              "by source": {}, "by size in photo": {}, "by position": {}, "by video/photo": {}}
    for src in sorted({s.source for s, _, _ in results}):
        report["by source"][src] = section(lambda b, s, src=src: s.source == src)
    for name, _, _ in SIZE_BINS:
        report["by size in photo"][name] = section(lambda b, s, name=name: size_bin(b) == name)
    for pos in ("centre", "edge"):
        report["by position"][pos] = section(lambda b, s, pos=pos: position_bin(b) == pos)
    groups = defaultdict(int)
    for s, _, _ in results:
        if s.source == "own":
            groups[s.group] += 1
    for g in sorted(groups):
        report["by video/photo"][g] = section(lambda b, s, g=g: s.group == g)
    return report


def _group_key(sample):
    """Photos from one video count as one unit; an internet photo is its own unit, except that
    one photographer's photos in the same folder are one unit (task 29q, photographers.json)."""
    if sample.source == "own":
        return ("own", sample.group)
    return ("web", photographer_of(sample) or str(sample.path))


def _any_box(box, sample):
    return True


def far_box(box, sample):
    """`keep` for the "far (small)" row."""
    return size_bin(box) == SIZE_BINS[0][0]


def _boot_scores(results, classes, n, seed, paired_with=None, keep=_any_box):
    """n resampled scores (mean AP over objects, and per object); whole videos/photos are resampled.
    `keep` restricts the score to a subset of boxes, as in `average_precision`."""
    import numpy as np
    rng = np.random.default_rng(seed)
    keys = sorted({_group_key(s) for s, _, _ in results})
    by_key = defaultdict(list)
    for i, (s, _, _) in enumerate(results):
        by_key[_group_key(s)].append(i)
    out = []
    for _ in range(n):
        picked = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        idx = [i for k in picked for i in by_key[k]]
        sets = [[results[i] for i in idx]]
        if paired_with is not None:
            sets.append([paired_with[i] for i in idx])
        out.append([{c: average_precision(r, c, keep) for c in classes} for r in sets])
    return out


def bootstrap_ci(results, classes=OBJECT_NAMES, n=1000, seed=0):
    """95% range (2.5-97.5%) of mAP@0.5, overall and per object, by resampling whole videos/photos.

    Returns {"overall" or object name: (low, high)}; None where an object has no boxes in a draw.
    Few videos means a wide range: that is the honest answer about how much to trust a score.
    """
    import numpy as np
    draws = [d[0] for d in _boot_scores(results, classes, n, seed)]
    ci = {}
    for name in ("overall", *classes):
        vals = [_mean(list(d.values())) if name == "overall" else d[name] for d in draws]
        vals = [v for v in vals if v is not None]
        ci[name] = tuple(float(x) for x in np.percentile(vals, [2.5, 97.5])) if vals else None
    return ci


def range_percentiles(n_tests=1):
    """Task 29o: (low, high) percentiles of the paired range when `n_tests` experiments are judged
    at once (Bonferroni): 2.5/97.5 for one, 0.5/99.5 for five."""
    n_tests = max(1, int(n_tests))
    return 2.5 / n_tests, 100 - 2.5 / n_tests


def range_level(n_tests=1):
    """Plain words for the range used, e.g. "99% range, 5 experiments" (task 29o)."""
    n_tests = max(1, int(n_tests))
    lo, hi = range_percentiles(n_tests)
    word = "experiment" if n_tests == 1 else "experiments"
    return f"{hi - lo:.3g}% range, {n_tests} {word}"


def paired_differences(results_a, results_b, classes=OBJECT_NAMES, n=1000, seed=0, n_tests=1,
                       keep=_any_box):
    """Paired b - a differences in mAP@0.5 over the SAME samples (same order), overall and per object.

    Every object uses the same resampled videos/photos, so the object ranges are comparable.
    Returns {"overall" or object name: (difference, low, high)} with a 95% range, or None
    for an object with no boxes in these samples. `n_tests` > 1 (task 29o: several experiments
    judged at once) widens the range to 100 - 5/n_tests % (Bonferroni). `keep` (e.g. `far_box`)
    restricts the score to a subset of boxes.
    """
    import numpy as np
    assert [s.path for s, _, _ in results_a] == [s.path for s, _, _ in results_b], \
        "runs must cover the same samples"
    draws = defaultdict(list)
    for a, b in _boot_scores(results_a, classes, n, seed, paired_with=results_b, keep=keep):
        for name in ("overall", *classes):
            va = _mean(list(a.values())) if name == "overall" else a[name]
            vb = _mean(list(b.values())) if name == "overall" else b[name]
            if va is not None and vb is not None:
                draws[name].append(vb - va)
    out = {}
    for name in ("overall", *classes):
        if name == "overall":
            fa = _mean([average_precision(results_a, c, keep) for c in classes]) or 0.0
            fb = _mean([average_precision(results_b, c, keep) for c in classes]) or 0.0
        else:
            fa, fb = average_precision(results_a, name, keep), average_precision(results_b, name, keep)
        if fa is None or fb is None or not draws[name]:
            out[name] = None
            continue
        lo, hi = (float(x) for x in np.percentile(draws[name], list(range_percentiles(n_tests))))
        out[name] = (fb - fa, lo, hi)
    return out


def verdict(lo, hi, diff=None, noise=None):
    """"helped" / "hurt" / "no clear difference" from the paired range. Task 29o: with `noise`
    (the same row's difference between two seeds of the same recipe), "helped" also needs the
    difference itself to be bigger than that."""
    v = "helped" if lo > 0 else "hurt" if hi < 0 else "no clear difference"
    if v == "helped" and noise is not None and diff is not None and diff <= noise:
        v = (f"no clear difference (within the {100 * noise:.1f}-point gap between two seeds "
             "of the same recipe)")
    return v


def compare_runs(results_a, results_b, classes=OBJECT_NAMES, n=1000, seed=0, n_tests=1,
                 keep=_any_box):
    """Paired A/B verdict on overall mAP@0.5 for two runs over the SAME test samples (same order).

    Returns (difference b - a, (low, high), verdict) where verdict is "helped",
    "hurt" or "no clear difference" (the range of the difference excludes 0 or not).
    Per-object differences: `paired_differences`. `n_tests`, `keep`: see `paired_differences`.
    """
    diff, lo, hi = paired_differences(results_a, results_b, classes, n, seed, n_tests, keep)["overall"]
    return diff, (lo, hi), verdict(lo, hi)


def format_report(report, ci=None, false_alarms=None, test_scenes=None):
    """`ci` (from `bootstrap_ci`) adds the 95% range next to the overall and per-object scores.

    `false_alarms` (from `false_alarms_per_photo`) and `test_scenes` (number of different
    places in Alex's test footage) are added as extra lines when given."""
    lines = []
    for sec, rows in report.items():
        lines.append(f"\n{sec}")
        for name, (ap, n) in rows.items():
            score = "  n/a " if ap is None else f"{100 * ap:5.1f}%"
            key = "overall" if sec == "overall" else name if sec == "per object" else None
            rng = ci.get(key) if ci and key else None
            extra = f"  (range {100 * rng[0]:.0f}-{100 * rng[1]:.0f}%)" if rng else ""
            lines.append(f"  {name:<28}{score}{extra}   ({n} boxes)")
    if test_scenes is not None:
        lines.append(f"\nown footage in the test set comes from {test_scenes} different scene(s)")
    if false_alarms is not None:
        lines.append(f"false alarms per background-only photo (score 0.5): {false_alarms:.2f}")
    return "\n".join(lines).lstrip()


def format_stress(sharp, stressed, classes=OBJECT_NAMES):
    """The report's "stress" line (task 29e): mAP on fixed motion-blurred copies of the test
    photos, and, when `sharp` (plain results on the same photos) is given, the paired difference."""
    ap = build_report(stressed, classes)["overall"]["all"][0]
    if ap is None:
        return "\nstress (motion-blurred test photos): no boxes to score"
    line = (f"\nstress (test photos with a fixed motion blur, {STRESS_BLUR:.0%} of the short side): "
            f"mAP {100 * ap:.1f}%")
    if sharp is not None:
        diff, (lo, hi), word = compare_runs(sharp, stressed, classes)
        line += f", {100 * diff:+.1f} points vs sharp (range {100 * lo:+.1f} to {100 * hi:+.1f}: {word})"
    return line


def format_hidden(plain, hidden, classes=OBJECT_NAMES):
    """The report's "partly hidden" lines (task 29n): mAP overall and per object on fixed copies of
    the test photos with a grey rectangle over 25% of every box of 32+ px (`hidden_image`), and,
    when `plain` (normal results on the same photos) is given, the paired difference."""
    rep = build_report(hidden, classes)
    ap = rep["overall"]["all"][0]
    head = f"\npartly hidden (grey patch over 25% of every test box of {HIDE_MIN_SIDE}+ px):"
    if ap is None:
        return head + " no boxes to score"
    lines = [head + f" mAP {100 * ap:.1f}%"]
    per = None
    if plain is not None:
        per = paired_differences(plain, hidden, classes)
        d = per["overall"]
    if per and d is not None:
        lines[0] += (f", {100 * d[0]:+.1f} points vs normal (range {100 * d[1]:+.1f} to "
                     f"{100 * d[2]:+.1f}: {verdict(d[1], d[2])})")
    for name in classes:
        a, n = rep["per object"][name]
        row = f"  {name:<28}" + ("  n/a " if a is None else f"{100 * a:5.1f}%") + f"   ({n} boxes)"
        if per and per.get(name) is not None:
            row += f"  {100 * per[name][0]:+.1f} vs normal"
        lines.append(row)
    return "\n".join(lines)


def degrade_decision(val_ab, own_ab=None, stress_ab=None):
    """Task 29e: keep the phone-camera effects on only if validation mAP does not drop (lower end
    of the paired range above -0.01) AND own footage or the stress test clearly improves.
    Each argument is (difference, (low, high), verdict) from `compare_runs`, or None."""
    if val_ab is None:
        return False, "no validation boxes to compare on: keep --degrade-p 0"
    if val_ab[1][0] <= -0.01:
        return False, "validation mAP may drop: keep --degrade-p 0"
    gains = [n for n, ab in (("your footage", own_ab), ("stress test", stress_ab))
             if ab is not None and ab[2] == "helped"]
    if not gains:
        return False, "no clear gain on your footage or the stress test: keep --degrade-p 0"
    return True, f"validation holds and {' and '.join(gains)} improved: turn it on (--degrade-p 0.3)"


def cooldown_decision(val_ab, own_ab=None, stress_ab=None, all_ab=None):
    """Task 29l: turn the cool-down on only if validation mAP does not drop (lower end of the
    paired range above -0.01) AND your footage or the whole test set clearly improves."""
    if val_ab is None:
        return False, "no validation boxes to compare on: keep --cooldown-epochs 0"
    if val_ab[1][0] <= -0.01:
        return False, "validation mAP may drop: keep --cooldown-epochs 0"
    gains = [n for n, ab in (("your footage", own_ab), ("all test photos", all_ab))
             if ab is not None and ab[2] == "helped"]
    if not gains:
        return False, "no clear gain on your footage or the whole test set: keep --cooldown-epochs 0"
    return True, f"validation holds and {' and '.join(gains)} improved: turn it on (--cooldown-epochs 2)"


def balance_decision(val_ab, own_ab=None, stress_ab=None, all_ab=None, per_object=None):
    """Task 29m: turn on repeat factor sampling + balanced pasting only if validation mAP does
    not drop (lower end of the paired range above -0.01), keys clearly improve on the test
    photos, and no object drops by more than 2 points. `per_object` is the
    `paired_differences` dict for all test photos."""
    off = "keep --rfs-thresh 0 (and no --paste-balance)"
    if val_ab is None:
        return False, f"no validation boxes to compare on: {off}"
    if val_ab[1][0] <= -0.01:
        return False, f"validation mAP may drop: {off}"
    per_object = per_object or {}
    keys = per_object.get("keys")
    if keys is None:
        return False, f"no keys boxes in the test photos to judge by: {off}"
    if keys[1] <= 0:
        return False, f"keys did not clearly improve ({100 * keys[0]:+.1f} points): {off}"
    drops = [f"{n} {100 * d[0]:+.1f}" for n, d in per_object.items()
             if n != "overall" and d is not None and d[0] < -0.02]
    if drops:
        return False, f"keys improved but {', '.join(drops)} points (more than 2): {off}"
    return True, (f"validation holds, keys improved {100 * keys[0]:+.1f} points and no object dropped "
                  "more than 2: turn it on (--rfs-thresh 0.5 --paste-balance)")


def hide_decision(val_ab, own_ab=None, stress_ab=None, all_ab=None, hidden_ab=None,
                  per_object=None, per_object_hidden=None):
    """Task 29n: turn on --hide-p only if the "partly hidden" view clearly improves, validation
    mAP does not drop (lower end of the paired range above -0.01) and keys do not drop by more
    than 2 points on the normal test photos. `per_object` / `per_object_hidden` are
    `paired_differences` dicts for all test photos, normal and partly hidden."""
    off = "keep --hide-p 0"
    if val_ab is None:
        return False, f"no validation boxes to compare on: {off}"
    if val_ab[1][0] <= -0.01:
        return False, f"validation mAP may drop: {off}"
    if hidden_ab is None or hidden_ab[2] != "helped":
        return False, f"no clear gain on the partly hidden test photos: {off}"
    keys = (per_object or {}).get("keys")
    if keys is not None and keys[0] < -0.02:
        return False, f"partly hidden improved but keys dropped {100 * keys[0]:+.1f} points (more than 2): {off}"
    return True, (f"validation holds, the partly hidden photos improved {100 * hidden_ab[0]:+.1f} points "
                  "and keys did not drop more than 2: turn it on (--hide-p 0.3)")


def composite_decision(val_ab, own_ab=None, stress_ab=None, all_ab=None):
    """Step 6b (pasted objects): turn it on only if validation mAP does not drop (lower end of the
    paired range above -0.01) AND your footage or the whole test set clearly improves."""
    if val_ab is None:
        return False, "no validation boxes to compare on: keep --composite 0"
    if val_ab[1][0] <= -0.01:
        return False, "validation mAP may drop: keep --composite 0"
    gains = [n for n, ab in (("your footage", own_ab), ("all test photos", all_ab))
             if ab is not None and ab[2] == "helped"]
    if not gains:
        return False, "no clear gain on your footage or the whole test set: keep --composite 0"
    return True, f"validation holds and {' and '.join(gains)} improved: turn it on (--composite 0.3)"


def paint_decision(val_ab, own_ab=None, stress_ab=None, all_ab=None, far_ab=None, per_object=None):
    """Task 29s: turn on --paint-ignored only if validation mAP does not drop (lower end of the
    paired range above -0.01), shoes do not drop on the test photos, and shoes or the far (small)
    objects clearly improve. `per_object` is the `paired_differences` dict for all test photos."""
    off = "keep --paint-ignored off"
    if val_ab is None:
        return False, f"no validation boxes to compare on: {off}"
    if val_ab[1][0] <= -0.01:
        return False, f"validation mAP may drop: {off}"
    shoes = (per_object or {}).get("shoes")
    if shoes is None:
        return False, f"no shoes boxes in the test photos to judge by: {off}"
    if shoes[0] < 0:
        return False, f"shoes dropped {100 * shoes[0]:+.1f} points: {off}"
    gains = [n for n, ok in (("shoes", shoes[1] > 0),
                             ("far (small) objects", far_ab is not None and far_ab[2] == "helped")) if ok]
    if not gains:
        return False, f"no clear gain on shoes or far (small) objects: {off}"
    return True, f"validation holds and {' and '.join(gains)} improved: turn it on (--paint-ignored)"


def seed_decision(*_):
    """Task 29o: the seed twin changes nothing; its differences are the noise later experiments
    must beat."""
    return False, ("seed twin (same recipe, other random draws): these differences are the noise "
                   "between two trainings; later experiments only count as helped if they beat them")


CHANGES = {"degrade": degrade_decision, "cooldown": cooldown_decision, "balance": balance_decision,
           "hide": hide_decision, "composite": composite_decision, "paint": paint_decision,
           "seed": seed_decision}

NOISE_MISSING = "seed noise not measured yet: judged on the range alone"


def noise_meta(epochs=None, snapshot=None, baseline_flags=""):
    """What a seed-noise file / verdict was measured with (task 29o); a different value = re-run.
    `split_version` (task 29q) / `eval_version` (task 29s): another train/test split or way of
    scoring gives incomparable scores."""
    return {"epochs": epochs, "snapshot": snapshot, "baseline_flags": baseline_flags or "",
            "split_version": SPLIT_VERSION, "eval_version": EVAL_VERSION}


def save_seed_noise(path, diffs, meta):
    """Save the absolute B - A difference per row (`diffs`: row name -> difference or None)."""
    import json
    data = dict(meta, date=str(__import__("datetime").date.today()),
                noise={k: abs(float(v)) for k, v in diffs.items() if v is not None})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return data


def load_seed_noise(path, meta):
    """{row name: seed difference} if `path` exists and was measured with the same `meta`
    (epochs, snapshot, baseline flags); otherwise (None, why) with a plain message."""
    import json
    if not path or not os.path.exists(path):
        return None, NOISE_MISSING
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None, NOISE_MISSING + " (the file could not be read)"
    if {k: data.get(k) for k in meta} != meta:
        return None, NOISE_MISSING + " (the saved one was measured with other settings or photos)"
    return {k: float(v) for k, v in data.get("noise", {}).items()}, None


def _verdict_path(drive_dir, name):
    return os.path.join(drive_dir, f"{name}_verdict.json")


def write_verdict(path, name, flags, lines, meta, turn_on=False):
    """Save one experiment's compare lines and advice as JSON (task 29o)."""
    import json
    data = dict(meta, name=name, flags=flags, date=str(__import__("datetime").date.today()),
                lines=list(lines), verdict=lines[-1] if lines else "", turn_on=bool(turn_on))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return data


def read_verdict(drive_dir, name):
    import json
    path = _verdict_path(drive_dir, name)
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _verdict_matches(v, flags, epochs, snapshot):
    return (v is not None and v.get("flags") == flags and v.get("epochs") == epochs
            and v.get("snapshot") == snapshot and v.get("split_version") == SPLIT_VERSION
            and v.get("eval_version") == EVAL_VERSION)


def pending_experiments(experiments, drive_dir, epochs, snapshot=None, limit=1):
    """Task 29o: names of the experiments (an ordered list of (name, flags, ...)) that have no saved
    verdict in `drive_dir` for the same flags, epochs and snapshot, at most `limit` (None = all).
    Without `drive_dir` every experiment is pending and there is no limit (all in one go, as before)."""
    if not drive_dir:
        return [e[0] for e in experiments]
    todo = [e[0] for e in experiments
            if not _verdict_matches(read_verdict(drive_dir, e[0]), e[1], epochs, snapshot)]
    return todo if limit is None else todo[:max(0, int(limit))]


def format_saved_verdicts(experiments, drive_dir, epochs, snapshot=None):
    """Printable lines: every saved verdict (current or out of date) and how many are left."""
    if not drive_dir:
        return ["experiments are not saved without Google Drive: they all run in this session"]
    lines, left = [], 0
    for e in experiments:
        v = read_verdict(drive_dir, e[0])
        if _verdict_matches(v, e[1], epochs, snapshot):
            lines.append(f"{e[0]} ({v.get('date')}): {v.get('verdict')}")
        else:
            left += 1
            lines.append(f"{e[0]}: not run yet" if v is None else
                         f"{e[0]}: saved result from {v.get('date')} is out of date (other settings, photo split or scoring), runs again")
    lines.append(f"{left} experiment{'s' if left != 1 else ''} left" if left else "all experiments done")
    return lines


def compare_checkpoints(a_path, b_path, val, test, classes=OBJECT_NAMES, change="degrade",
                        n_tests=1, seed_noise=None, noise_note=None, diffs_out=None,
                        decision_out=None):
    """Paired A/B of two saved detectors (A = without the change, B = with it): validation
    mAP, your footage in the test set, and the stress (motion-blur) test; with
    change="cooldown"/"balance"/"hide"/"composite"/"paint" also all test photos, with "paint" (task
    29s) the far (small) objects and per-object rows, and with "hide" (task 29n)
    the partly hidden view and per-object rows for both views ("seed", task 29o, shows every row).
    The last line is the keep/turn-on advice for that change (`CHANGES`). Returns the printable lines.

    Task 29o: `n_tests` widens every range for several experiments judged at once; `seed_noise`
    ({row name: difference between two seeds}) turns "helped" into "no clear difference" when
    the gain is not bigger than that row's seed difference; `noise_note` is printed as given
    (e.g. "seed noise not measured yet"); `diffs_out` (a dict) is filled with every row's
    difference, for saving as the seed noise; `decision_out` (a list) gets the advice's
    turn-on True/False appended."""
    a, _ = load_detector(a_path)
    b, _ = load_detector(b_path)
    noise = seed_noise or {}
    record = diffs_out if diffs_out is not None else {}

    def judged(name, r):
        if r is None:
            return None
        record[name] = r[0]
        return r[0], r[1], verdict(r[1][0], r[1][1], r[0], noise.get(name))

    cache = {}

    def pred(which, samples, **kw):  # each (model, photos, view) is predicted once
        key = (which, id(samples), tuple(sorted(kw.items())))
        if key not in cache:
            cache[key] = predict_samples(a if which == "a" else b, samples, classes=classes, **kw)
        return cache[key]

    def ab(samples, keep=_any_box, **kw):
        if not samples:
            return None
        ra, rb = pred("a", samples, **kw), pred("b", samples, **kw)
        try:
            return compare_runs(ra, rb, classes, n_tests=n_tests, keep=keep)
        except (TypeError, ValueError):  # no boxes to score
            return None
    own = [x for x in test if x.source == "own"]
    rows = (("validation", ab(val)), ("your footage (test)", ab(own)),
            ("stress test (motion blur)", ab(test, stress=True)))
    if change in ("cooldown", "balance", "hide", "composite", "paint", "seed"):
        rows += (("all test photos", ab(test)),)
    if change in ("paint", "seed"):  # task 29s
        rows += (("far (small) objects (test)", ab(test, keep=far_box)),)
    if change in ("hide", "seed"):  # task 29n
        rows += (("partly hidden (test)", ab(test, hidden=True)),)
    rows = tuple((name, judged(name, r)) for name, r in rows)
    lines = [f"B ({b_path}) minus A ({a_path}), mAP@0.5 points:"]
    if n_tests > 1:
        lines.append(f"  ({range_level(n_tests)})")
    if noise_note:
        lines.append(f"  ({noise_note})")
    for name, r in rows:
        lines.append(f"  {name:<28}" + ("no boxes" if r is None else
                     f"{100 * r[0]:+.1f}  (range {100 * r[1][0]:+.1f} to {100 * r[1][1]:+.1f}: {r[2]})"))
    args = [r for _, r in rows]

    def per_object(title, table):
        lines.append(f"  {title}:")
        for name in classes:
            d = table.get(name)
            key = f"{title}: {name}"
            if d is not None:
                record[key] = d[0]
            lines.append(f"    {name:<26}" + ("no boxes" if d is None else
                         f"{100 * d[0]:+.1f}  (range {100 * d[1]:+.1f} to {100 * d[2]:+.1f}: "
                         f"{verdict(d[1], d[2], d[0], noise.get(key))})"))

    def table(**kw):
        return (paired_differences(pred("a", test, **kw), pred("b", test, **kw),
                                   classes, n_tests=n_tests) if test else {})
    if change in ("balance", "paint"):  # tasks 29m/29s: judged per object on all test photos
        per = table()
        per_object("per object (all test photos)", per)
        args.append(per)
    if change in ("hide", "seed"):  # task 29n: keys on the normal photos, and every object partly hidden
        per, per_h = table(), table(hidden=True)
        per_object("per object (all test photos)", per)
        per_object("per object (partly hidden)", per_h)
        args += [per, per_h]
    if test:  # task 29r: what kind of mistakes each model makes (report only)
        lines += format_errors_side(
            error_breakdown(pred("a", test), classes, getattr(a, "thresholds", {})),
            error_breakdown(pred("b", test), classes, getattr(b, "thresholds", {})),
            title="  what kind of mistakes (all test photos, each model at its own cut-offs):")
    turn_on, advice = CHANGES[change](*args)
    if decision_out is not None:
        decision_out.append(turn_on)
    lines.append(advice)
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--root", default="data/detection")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=None,
                   help="default 0.005 x batch/8")
    t.add_argument("--val-frac", type=float, default=0.15,
                   help="share of the training photos/videos held back to pick the best epoch")
    t.add_argument("--patience", type=int, default=4)
    t.add_argument("--composite", type=float, default=0.0,
                   help="chance (0-1) of pasting 1-3 objects from other training photos into a photo")
    t.add_argument("--rot-degrees", type=float, default=8,
                   help="largest random tilt in degrees (was 20; small tilts keep boxes tight)")
    t.add_argument("--rot90-p", type=float, default=0.15,
                   help="chance of an exact 90-degree turn")
    t.add_argument("--neg-frac", type=float, default=0.15,
                   help="largest share of each epoch that is background-only photos (0 = none)")
    t.add_argument("--zoom-crop-p", type=float, default=0.0,
                   help="chance of training on a zoomed window around a box (pairs with --tta tiles)")
    t.add_argument("--degrade-p", type=float, default=0.0,
                   help="chance of one phone-camera effect (blur, noise, JPEG) per training photo, e.g. 0.3 (0 = off)")
    t.add_argument("--cooldown-epochs", type=int, default=0,
                   help="after training, settle the kept weights at a falling rate for this many "
                        "epochs, e.g. 2 (task 29l; 0 = off; kept only if validation holds)")
    t.add_argument("--rfs-thresh", type=float, default=0.0,
                   help="show photos of rare objects (keys) more often per epoch, e.g. 0.5 "
                        "(task 29m, repeat factor sampling; 0 = off)")
    t.add_argument("--paste-balance", action="store_true",
                   help="with --composite: paste each object equally often (task 29m)")
    t.add_argument("--hide-p", type=float, default=0.0,
                   help="chance per training photo of covering part of some objects, e.g. 0.3 "
                        "(task 29n, teaches partly hidden objects; 0 = off)")
    t.add_argument("--paint-ignored", action="store_true",
                   help="paint over the small/grouped objects Open Images marked but we don't label, "
                        "so they are not taught as background (task 29s; needs web/ignore_boxes.json)")
    t.add_argument("--ema-decay", type=float, default=0.0,
                   help="moving average of the weights, e.g. 0.995 (0 = off)")
    t.add_argument("--resume", default=None, metavar="PATH",
                   help="save progress here after every epoch and continue from it if it exists")
    t.add_argument("--workers", type=int, default=2,
                   help="extra processes that load photos (0 = none)")
    t.add_argument("--gold-dir", default=None,
                   help="where the frozen gold set lives (Drive copy); default: --root")
    t.add_argument("--seed", type=int, default=0,
                   help="random draws during training only; the train/validation split never "
                        "changes (task 29o seed twin: --seed 1)")
    t.add_argument("--max-batches", type=int, default=None)
    t.add_argument("--no-pretrained", action="store_true")
    t.add_argument("--out", default="detector.pt")
    r = sub.add_parser("report")
    r.add_argument("--root", default="data/detection")
    r.add_argument("--gold-dir", default=None,
                   help="where the frozen gold set lives (Drive copy); default: --root")
    r.add_argument("--checkpoint", default="detector.pt")
    r.add_argument("--tta", choices=["flip", "tiles"], default=None,
                   help="test-time augmentation: flip = mirror + 1.3x, tiles = also 4 zoomed tiles")
    c = sub.add_parser("compare", help="paired A/B of two checkpoints (task 29e: --degrade-p 0 vs 0.3)")
    c.add_argument("--root", default="data/detection")
    c.add_argument("--gold-dir", default=None)
    c.add_argument("--a", required=True, help="checkpoint trained WITHOUT the change")
    c.add_argument("--b", required=True, help="checkpoint trained WITH the change")
    c.add_argument("--val-frac", type=float, default=0.15, help="same as used in train")
    c.add_argument("--change", choices=sorted(CHANGES), default="degrade",
                   help="which change B has, for the keep/turn-on advice in the last line "
                        "(balance = task 29m --rfs-thresh/--paste-balance, hide = task 29n --hide-p, "
                        "composite = --composite, paint = task 29s --paint-ignored, seed = task 29o seed twin)")
    c.add_argument("--n-tests", type=int, default=1,
                   help="how many experiments are judged at once; widens every range (Bonferroni, task 29o)")
    c.add_argument("--save-noise", default=None, metavar="FILE",
                   help="seed twin: save each row's difference here as the seed noise (task 29o)")
    c.add_argument("--seed-noise", default=None, metavar="FILE",
                   help="only call a row 'helped' if it also beats that row's saved seed difference")
    c.add_argument("--verdict-out", default=None, metavar="FILE",
                   help="save the lines and advice as JSON (task 29o, Drive experiments folder)")
    c.add_argument("--experiment", default=None, help="experiment name for --verdict-out")
    c.add_argument("--flags", default="", help="the experiment's extra train flags, for --verdict-out")
    c.add_argument("--epochs", type=int, default=None, help="EPOCHS both models used")
    c.add_argument("--snapshot", default=None, help="training-photo snapshot id (task 29d), if any")
    c.add_argument("--baseline-flags", default="", help="train flags of model A (normally none)")
    a = p.parse_args(argv)
    samples, pending = scan_detection(a.root)
    from .gold import default_gold_dir, gold_samples, load_gold, remove_gold, verify_gold
    gold_dir = a.gold_dir or default_gold_dir(a.root)
    gold = load_gold(gold_dir)
    if gold:  # frozen yardstick: out of train AND test pools
        samples = remove_gold(samples, gold)
    scenes = scene_groups(samples)
    train, test = split_detection(samples, scenes=scenes, min_own_test=1)
    negs_train, negs_test = split_detection(scan_negatives(a.root))
    if a.cmd == "compare":
        val = split_detection(train, a.val_frac, scenes=scenes)[1] if a.val_frac > 0 else []
        meta = noise_meta(a.epochs, a.snapshot, a.baseline_flags)
        noise, note = (load_seed_noise(a.seed_noise, meta) if a.seed_noise and a.change != "seed"
                       else (None, None))
        diffs, decision = {}, []
        lines = compare_checkpoints(a.a, a.b, val, test, change=a.change, n_tests=a.n_tests,
                                    seed_noise=noise, noise_note=note, diffs_out=diffs,
                                    decision_out=decision)
        print("\n".join(lines))
        if a.save_noise:
            save_seed_noise(a.save_noise, diffs, meta)
            print(f"saved the seed noise ({len(diffs)} rows) to {a.save_noise}")
        if a.verdict_out:
            write_verdict(a.verdict_out, a.experiment or a.change, a.flags, lines, meta,
                          decision[0] if decision else False)
            print(f"saved the result to {a.verdict_out}")
        return
    if a.cmd == "train":
        fit, val = (split_detection(train, a.val_frac, scenes=scenes) if a.val_frac > 0
                    else (train, []))
        stats = {}
        model, hist = train_detector(fit, a.epochs, a.batch_size, a.lr, not a.no_pretrained,
                                     a.max_batches, val_samples=val or None, patience=a.patience,
                                     stats=stats, composite=a.composite,
                                     rot_degrees=a.rot_degrees, rot90_p=a.rot90_p,
                                     negatives=negs_train if a.neg_frac > 0 else None,
                                     neg_frac=a.neg_frac, zoom_crop_p=a.zoom_crop_p,
                                     ema_decay=a.ema_decay, resume_path=a.resume,
                                     workers=a.workers, gold=gold, keep_resume=True,
                                     degrade_p=a.degrade_p, cooldown_epochs=a.cooldown_epochs,
                                     rfs_thresh=a.rfs_thresh, paste_balance=a.paste_balance,
                                     hide_p=a.hide_p, seed=a.seed,
                                     paint_ignored=a.paint_ignored)
        cuts = best_thresholds(model, val) if val else {}
        if cuts:
            print(format_cutoffs(cutoff_table(predict_samples(model, val, 0.05), cuts=cuts)))
        save_detector(model, a.out, hist, extra={"train_stats": stats, "thresholds": cuts})
        if a.resume and os.path.exists(a.resume):  # only now: a crash before this keeps progress
            os.remove(a.resume)
        print(f"saved {a.out} (best epoch {stats['best_epoch']} of {stats['epochs_run']} run, "
              f"trained on: {stats['device']})")
    else:
        model, classes = load_detector(a.checkpoint)
        results = predict_samples(model, test, tta=a.tta)
        saved = getattr(model, "thresholds", {})
        alarms = false_alarms_per_photo(model, negs_test)
        n_scenes = len({scenes[x.group] for x in test if x.source == "own"}) or None
        print(f"split version {SPLIT_VERSION} (scores from another split version are not comparable)")
        print(f"scoring version {EVAL_VERSION} (scores from another scoring version are not comparable)")
        for line in ignored_summary(test, classes):
            print(line)
        together = photographer_summary(samples)
        if together:
            print(together)
        print(format_report(build_report(results, classes), bootstrap_ci(results, classes),
                            alarms, n_scenes))
        print(format_stress(results if not a.tta else None, predict_samples(model, test, stress=True),
                            classes))
        print(format_hidden(results if not a.tta else None, predict_samples(model, test, hidden=True),
                            classes))
        if saved:
            print(format_cutoffs(cutoff_table(results, classes, cuts=saved)) +
                  "\n(precision/recall on the test set at those cut-offs)")
        print(format_errors(error_breakdown(results, classes, cuts=saved),
                            "\nwhat kind of mistakes (test set, at each object's cut-off):"))
        if a.tta:
            plain = predict_samples(model, test)
            print(f"\nwithout --tta {a.tta}:")
            print(format_report(build_report(plain, classes), bootstrap_ci(plain, classes)))
        if gold:
            for prob in verify_gold(gold, gold_dir):
                print("WARNING gold set", prob)
            gres = predict_samples(model, gold_samples(gold, gold_dir), tta=a.tta)
            print(f"\nGOLD SET (frozen {gold['created']}, {len(gres)} images, never trained on):")
            print(format_report(build_report(gres, classes), bootstrap_ci(gres, classes)))
            print(format_errors(error_breakdown(gres, classes, cuts=saved),
                                "what kind of mistakes (gold set):"))
        print(f"\n(distance photos, used in task 21: {len(load_distance_photos(a.root))})")


if __name__ == "__main__":
    main()

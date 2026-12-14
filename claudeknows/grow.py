"""Open-world phase 4: grow the detector with the things Alex has named.

The object memory (phase 3) recognises named things straight away, but only by
comparing cut-outs; it can't find them in a photo on its own, and it is far too
slow for the Pi. Once a named thing has been confirmed often enough
(READY_SIGHTINGS photos on READY_DAYS different days), it earns a slot in a
trained detector: the same Faster R-CNN MobileNetV3 as `detector.py`.

Safety rules (same spirit as the learning loop):
- This trains a SEPARATE model, `claudeknows_models/my_things/my_things.pt`.
  `detector.pt` (bottle / keys / shoes, used by the learning loop) is never touched.
- It starts from the current model's weights, and the original objects found
  confidently by the current model in the same photos are kept as labels
  ("replay"), so it does not forget bottles, keys and shoes.
- Each new object's photos from its most recent day are held back as a test.
- A new version replaces my_things.pt only if it scores no worse than the
  current model on the gold set (the original objects) by more than a small
  margin. Every version is kept, dated.
"""
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .detector import average_precision, build_detector, detect, load_detector
from .discover import KNOWN, plain
from .memory import clean_name
from .objects import OBJECT_NAMES

READY_SIGHTINGS = 30
READY_DAYS = 2
REPLAY_SCORE = 0.7     # original objects the current model finds this confidently are kept as labels
GOLD_MARGIN = 0.03     # overall gold mAP may drop at most this much
GOLD_OBJECT_MARGIN = 0.05
MIN_AP = 0.3           # a new object scoring below this on its held-back day gets a strict cut-off
STRICT_CUT = 0.9


def class_of(name):
    """Memory name -> detector class (the three original objects keep their old names)."""
    name = clean_name(name)
    return KNOWN.get(name, name)


def ready_objects(counts, have=(), min_sightings=None, min_days=None):
    """Names from ObjectMemory.counts() that are ready for (or already in) the detector."""
    min_sightings = READY_SIGHTINGS if min_sightings is None else min_sightings
    min_days = READY_DAYS if min_days is None else min_days
    out = []
    for name, (n, days) in counts.items():
        c = class_of(name)
        if c in OBJECT_NAMES:
            continue
        if c in have or (n >= min_sightings and days >= min_days):
            out.append(c)
    return sorted(set(out))


def class_list(previous, new):
    """Stable order: the previous model's classes first, new ones appended."""
    out = list(previous)
    for c in new:
        if c not in out:
            out.append(c)
    return out


def build_frames(things, store, classes):
    """Per-frame boxes from the memory: {frame path: {"boxes": [(class, box)], "days": {class: day}}}."""
    frames = {}
    for name, t in things.items():
        c = class_of(name)
        if c not in classes:
            continue
        for s in t["sightings"]:
            p = str(Path(store) / s["frame"])
            f = frames.setdefault(p, {"boxes": [], "days": {}})
            f["boxes"].append((c, tuple(s["box"])))
            f["days"].setdefault(c, s["day"])
    return frames


def split_frames(frames, new_classes):
    """Hold back, for each new class seen on 2+ days, every frame from its latest day."""
    days = {}
    for f in frames.values():
        for c, d in f["days"].items():
            days.setdefault(c, set()).add(d)
    test_day = {c: max(d) for c, d in days.items() if c in new_classes and len(d) >= 2}
    train, test = [], []
    for p, f in sorted(frames.items()):
        (test if any(f["days"].get(c) == d for c, d in test_day.items()) else train).append((p, f["boxes"]))
    return train, test


def add_replay(samples, base_model, base_classes, score=REPLAY_SCORE, iou_max=0.3):
    """Add the current model's confident original-object boxes to each sample (no overlap with labels)."""
    from .discover import iou
    out = []
    for path, boxes in samples:
        with Image.open(path) as im:
            found = detect(base_model, im.convert("RGB"), base_classes, min_score=score)
        extra = [(f["label"], tuple(f["box"])) for f in found
                 if f["label"] in OBJECT_NAMES and all(iou(f["box"], b) < iou_max for _, b in boxes)]
        out.append((path, list(boxes) + extra))
    return out


def expand_head(model, base_state, base_classes, classes):
    """Load `base_state` into `model` (built for `classes`); box-predictor rows of shared classes are copied."""
    own = model.state_dict()
    for k, v in base_state.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v
    rows = {c: i + 1 for i, c in enumerate(base_classes)}
    for k in ("roi_heads.box_predictor.cls_score.weight", "roi_heads.box_predictor.cls_score.bias"):
        own[k][0] = base_state[k][0]
        for i, c in enumerate(classes, 1):
            if c in rows:
                own[k][i] = base_state[k][rows[c]]
    for k in ("roi_heads.box_predictor.bbox_pred.weight", "roi_heads.box_predictor.bbox_pred.bias"):
        own[k][0:4] = base_state[k][0:4]
        for i, c in enumerate(classes, 1):
            if c in rows:
                j = rows[c]
                own[k][4 * i:4 * i + 4] = base_state[k][4 * j:4 * j + 4]
    model.load_state_dict(own)
    return model


def _tensor(path, boxes, classes, flip):
    with Image.open(path) as im:
        im = im.convert("RGB")
    w, h = im.size
    t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    b = torch.tensor([[x0 * w, y0 * h, x1 * w, y1 * h] for _, (x0, y0, x1, y1) in boxes],
                     dtype=torch.float32).reshape(-1, 4)
    if flip:
        t = t.flip(-1)
        b = torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b
    labels = torch.tensor([classes.index(c) + 1 for c, _ in boxes], dtype=torch.int64)
    return t, {"boxes": b, "labels": labels}


def train(model, samples, classes, epochs=12, batch_size=4, lr=0.005, device=None, seed=0,
          max_batches=None, log=print):
    """Plain fine-tuning: SGD + cosine decay, random mirror. Returns per-epoch mean loss."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    steps = max(1, epochs * -(-len(samples) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = random.Random(seed)
    history = []
    for ep in range(epochs):
        order = list(samples)
        rng.shuffle(order)
        losses = []
        for b, i in enumerate(range(0, len(order), batch_size)):
            if max_batches is not None and b >= max_batches:
                break
            batch = [_tensor(p, bx, classes, rng.random() < 0.5) for p, bx in order[i:i + batch_size]]
            imgs = [t.to(device) for t, _ in batch]
            tgts = [{k: v.to(device) for k, v in tg.items()} for _, tg in batch]
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)) if losses else 0.0)
        log(f"  epoch {ep + 1}/{epochs}: loss {history[-1]:.3f}")
    return model.eval(), history


def score(model, samples, classes, names):
    """AP@0.5 per name on [(path, boxes)] samples. None = no boxes of that name."""
    results = []
    for p, boxes in samples:
        with Image.open(p) as im:
            found = detect(model, im.convert("RGB"), classes, min_score=0.05)
        results.append((p, list(boxes), [(f["label"], f["score"], f["box"]) for f in found]))
    return {n: average_precision(results, n) for n in names}


def gold_as_samples(gold_dir):
    """The frozen gold set as [(path, boxes)], or [] if there is none."""
    from .gold import gold_samples, load_gold
    manifest = load_gold(gold_dir)
    if not manifest:
        return []
    return [(str(s.path), list(s.boxes)) for s in gold_samples(manifest, gold_dir)]


def _mean(d):
    vals = [v for v in d.values() if v is not None]
    return sum(vals) / len(vals) if vals else None


def should_promote(new_gold, base_gold, margin=GOLD_MARGIN, object_margin=GOLD_OBJECT_MARGIN):
    """(ok, reason). Both are {object: AP or None} on the gold set's original objects."""
    if not base_gold or _mean(base_gold) is None:
        return False, "no gold set to check against, so nothing is replaced"
    nb, bb = _mean(new_gold), _mean(base_gold)
    if nb is None or nb < bb - margin:
        return False, f"gold score dropped: {nb or 0:.1%} vs {bb:.1%} now"
    for o, b in base_gold.items():
        n = new_gold.get(o)
        if b is not None and (n is None or n < b - object_margin):
            return False, f"{o} got worse on the gold set: {n or 0:.1%} vs {b:.1%}"
    return True, f"gold score {nb:.1%} (current {bb:.1%})"


def save_checkpoint(model, path, classes, history=(), thresholds=None, extra=None):
    t = model.transform
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "history": list(history),
                "image_size": [int(t.min_size[0]), int(t.max_size)], "thresholds": thresholds or {},
                **(extra or {})}, path)


def grow(memory, store, models_dir, gold_dir=None, epochs=12, pretrained=True, device=None,
         max_batches=None, log=print):
    """Train a new my_things version if any named object is ready. Returns a summary dict."""
    models_dir = Path(models_dir)
    out_dir = models_dir / "my_things"
    out_dir.mkdir(parents=True, exist_ok=True)
    current = out_dir / "my_things.pt"
    base_path = current if current.exists() else models_dir / "detector.pt"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    base, base_classes = load_detector(base_path, device)
    have = [c for c in base_classes if c not in OBJECT_NAMES]
    new = ready_objects(memory.counts(), have)
    if not new:
        log("No named object is ready yet "
            f"(each needs {READY_SIGHTINGS} photos on {READY_DAYS}+ days).")
        return {"trained": False, "ready": []}
    classes = class_list(base_classes, new)
    frames = build_frames(memory.data["things"], store, classes)
    train_s, test_s = split_frames(frames, [c for c in classes if c not in OBJECT_NAMES])
    log(f"Training with {len(classes)} objects ({', '.join(classes)}): "
        f"{len(train_s)} training photos, {len(test_s)} held back")
    train_s = add_replay(train_s, base, base_classes)
    model = build_detector(len(classes), pretrained=pretrained, min_size=base.transform.min_size[0],
                           max_size=base.transform.max_size)
    expand_head(model, base.state_dict(), base_classes, classes)
    model, history = train(model, train_s, classes, epochs=epochs, device=device,
                           max_batches=max_batches, log=log)
    held = score(model, test_s, classes, [c for c in classes if c not in OBJECT_NAMES]) if test_s else {}
    gold = gold_as_samples(gold_dir) if gold_dir else []
    new_gold = score(model, gold, classes, OBJECT_NAMES) if gold else {}
    base_gold = score(base, gold, base_classes, OBJECT_NAMES) if gold else {}
    ok, reason = should_promote(new_gold, base_gold)
    thresholds = dict(getattr(base, "thresholds", {}))
    for c, ap in held.items():
        thresholds[c] = STRICT_CUT if ap is None or ap < MIN_AP else thresholds.get(c, 0.5)
    stamp = time.strftime("%Y-%m-%d_%H%M")
    version = out_dir / f"my_things_{stamp}.pt"
    save_checkpoint(model, version, classes, history, thresholds,
                    {"held_back_ap": held, "gold": new_gold, "promoted": ok})
    if ok:
        shutil.copy2(version, current)
    summary = {"trained": True, "version": version.name, "classes": classes, "new": new,
               "held_back_ap": held, "gold_new": new_gold, "gold_current": base_gold,
               "promoted": ok, "reason": reason, "time": stamp}
    log_path = out_dir / "versions.json"
    rows = json.loads(log_path.read_text()) if log_path.exists() else []
    log_path.write_text(json.dumps(rows + [summary], indent=1, default=plain))
    log(("PROMOTED: " if ok else "Kept the current model: ") + reason)
    for c, ap in held.items():
        log(f"  {c}: {'no held-back photos' if ap is None else f'{ap:.0%} on its held-back day'}"
            + (" (strict cut-off: not reliable yet)" if thresholds.get(c) == STRICT_CUT else ""))
    return summary

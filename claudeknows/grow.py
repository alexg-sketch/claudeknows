"""Open-world phase 4: grow the detector with the things Alex has named.

The object memory (phase 3) recognises named things straight away, but only by
comparing cut-outs; it can't find them in a photo on its own, and it is far too
slow for the Pi. Once a named thing has been confirmed often enough
(READY_SIGHTINGS photos on READY_DAYS different days), it earns a slot in a
trained detector: the same Faster R-CNN MobileNetV3 as `detector.py`.

Safety rules (same spirit as the learning loop):
- This trains a SEPARATE model, `claudeknows_models/my_things/my_things.pt`.
  `detector.pt` (bottle / keys / shoes, used by the learning loop) is never touched.
- It starts from the current model's weights, and is shown the original objects
  again ("replay", task 37), so it does not forget bottles, keys and shoes:
  real labelled photos from the frozen training set in Drive (task 29d; built here
  once if it is missing, task 52), plus the
  original objects the current model finds confidently in the new photos. Ones it
  is unsure about are painted over, so they are not learned as "nothing here".
- It trains with the main recipe (`detector.train_detector`, task 38) and continues after a
  disconnect (`my_things/resume.pt`).
- Each new object's photos from its most recent day are held back as a test; training never
  sees them, not even to choose the best epoch.
- A new version replaces my_things.pt only if it scores no worse than the
  current model on the gold set (the original objects) by more than a small
  margin. Every version is kept, dated.
- A thing with sightings the quiz counted by itself waits until Alex has checked
  a few of them (`held_back`, task 39).
"""
import json
import random
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import FrozenBatchNorm2d

from .detection_data import FOLDERS, TOGETHER, DetSample
from .detector import average_precision, build_detector, detect, load_detector, train_detector
from .daily import MAX_WRONG, MIN_CHECKS
from .discover import KNOWN, plain
from .memory import clean_name, unique_sightings
from .objects import OBJECT_NAMES

READY_SIGHTINGS = 30
READY_DAYS = 2
REPLAY_SCORE = 0.7     # original objects found this confidently are kept as labels (if the model has no own cut-off)
UNSURE_SCORE = 0.3     # from here up to the cut-off: "unsure", painted over instead of learned as background
REPLAY_MIN, REPLAY_MAX = 100, 600  # original photos shown again: as many as there are new photos, within these
REPLAY_ORDER = ("keys", "water_bottle", "shoes")  # rarest first
REPLAY_ROOT = "data/grow_replay"  # own folder: unpacking replaces whatever is in it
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


def held_back(memory, have=()):
    """{class: why} for things not in the detector yet whose automatic counts are not checked enough,
    or were wrong too often. Things confirmed only by answers are never held back."""
    out = {}
    for name, t in memory.data["things"].items():
        c = class_of(name)
        auto = sum(1 for s in unique_sightings(t) if s.get("auto") and not s.get("also"))
        if c in OBJECT_NAMES or c in have or not auto:
            continue
        right, wrong = memory.checks(name)
        if right + wrong < MIN_CHECKS:
            out[c] = (f"{auto} of its photos were counted without asking, and you have answered {right + wrong} of the "
                      f"{MIN_CHECKS} checks it needs (\"Is this your {name}?\" in the quiz)")
        elif wrong > MAX_WRONG * (right + wrong):
            out[c] = f"{wrong} of {right + wrong} checks of its automatic counts were wrong"
    return out


def class_list(previous, new):
    """Stable order: the previous model's classes first, new ones appended."""
    out = list(previous)
    for c in new:
        if c not in out:
            out.append(c)
    return out


def build_frames(things, store, classes, stats=None):
    """Per-frame boxes from the memory: {frame path: {"boxes": [(class, box)], "days": {class: day}}}.

    Uses every unique sighting, the `also` boxes filled in from other objects' photos included (task 49),
    so a named thing visible in a photo is not learned as background there, and a photo from a thing's
    held-back day is held back too. `stats` (a dict) gets "boxes", "filled_in" and "repeats"."""
    frames = {}
    n = {"boxes": 0, "filled_in": 0, "repeats": 0}
    for name, t in things.items():
        c = class_of(name)
        if c not in classes:
            continue
        rows = unique_sightings(t)
        n["repeats"] += len(t["sightings"]) - len(rows)
        for s in rows:
            p = str(Path(store) / s["frame"])
            f = frames.setdefault(p, {"boxes": [], "days": {}})
            f["boxes"].append((c, tuple(s["box"])))
            f["days"].setdefault(c, s["day"])
            n["boxes"] += 1
            n["filled_in"] += bool(s.get("also"))
    if stats is not None:
        stats.update(n)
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


def add_replay(samples, base_model, base_classes, cuts=None, iou_max=0.3):
    """Find the original objects in the new photos with the current model.

    Scores from each object's cut-off (`cuts`, default the model's saved ones, else REPLAY_SCORE)
    up become labels, unless they overlap one already there. Scores from UNSURE_SCORE to the
    cut-off are "unsure". Returns (samples with the extra labels, {path: [unsure boxes]})."""
    from .discover import iou
    cuts = getattr(base_model, "thresholds", {}) if cuts is None else cuts
    cut = {c: cuts.get(c, REPLAY_SCORE) for c in OBJECT_NAMES}
    out, unsure = [], {}
    for path, boxes in samples:
        with Image.open(path) as im:
            found = detect(base_model, im.convert("RGB"), base_classes,
                           min_score=min(UNSURE_SCORE, *cut.values()))
        found = [f for f in found if f["label"] in OBJECT_NAMES]
        extra = [(f["label"], tuple(f["box"])) for f in found if f["score"] >= cut[f["label"]]
                 and all(iou(f["box"], b) < iou_max for _, b in boxes)]
        out.append((path, list(boxes) + extra))
        maybe = [tuple(f["box"]) for f in found if UNSURE_SCORE <= f["score"] < cut[f["label"]]]
        if maybe:
            unsure[path] = maybe
    return out, unsure


def paint_boxes(samples, unsure):
    """Keep only the unsure boxes that will really be painted (not mostly under a label, same
    rule as `detection_data.paint_mask`), so the count in the log is the true one."""
    from .detection_data import PAINT_KEEP_OVERLAP
    out = {}
    for path, boxes in samples:
        keep = []
        for u in unsure.get(path, ()):
            area = (u[2] - u[0]) * (u[3] - u[1])
            over = [max(0.0, min(u[2], b[2]) - max(u[0], b[0])) * max(0.0, min(u[3], b[3]) - max(u[1], b[1]))
                    for _, b in boxes]
            if area > 0 and all(o <= PAINT_KEEP_OVERLAP * area for o in over):
                keep.append(u)
        if keep:
            out[path] = keep
    return out


def pick_replay(samples, n, seed=0):
    """`n` original photos (DetSamples) as [(path, boxes)]: one with keys, one with a bottle, one
    with shoes, and so on, keys first; when an object runs out the others fill up the rest.
    (Taking every keys photo first would leave a small run with no bottles or shoes at all.)"""
    piles = {o: [] for o in REPLAY_ORDER}
    for s in sorted(samples, key=lambda s: str(s.path)):
        has = {c for c, _ in s.boxes}
        rarest = next((o for o in REPLAY_ORDER if o in has), None)
        if rarest:
            piles[rarest].append((str(s.path), list(s.boxes)))
    rng = random.Random(seed)
    for pile in piles.values():
        rng.shuffle(pile)
    out = []
    while len(out) < n and any(piles.values()):
        for o in REPLAY_ORDER:
            if piles[o] and len(out) < n:
                out.append(piles[o].pop())
    return out


def original_photos(models_dir, gold_dir=None, root=REPLAY_ROOT, log=print, photos_dir=None, build=None):
    """The frozen original training photos (task 29d) as DetSamples; [] if there are none.

    A saved set is only read, never replaced. Task 52: if there is none (or it is damaged) and
    `photos_dir` (Drive `claudeknows_photos/`) is given, it is built here once, the same way the
    learning loop does (`loop.prepare_training_photos`: internet photos + Alex's footage + OWLv2
    boxes), and saved to Drive so later runs reuse it. If saving to Drive fails, the photos are
    still used this time. `build` replaces that step in tests. Gold photos and the normal test
    photos are left out, as in the learning loop."""
    from .detection_data import scan_detection, scene_groups, split_detection
    from .gold import load_gold, remove_gold
    from .loop import SNAPSHOT_MANIFEST, SNAPSHOT_SUBDIR, restore_snapshot
    snap = Path(models_dir) / SNAPSHOT_SUBDIR
    if (snap / SNAPSHOT_MANIFEST).is_file():
        why = restore_snapshot(snap, root, json.loads((snap / SNAPSHOT_MANIFEST).read_text()))
    else:
        why = f"no saved set in {SNAPSHOT_SUBDIR}/ yet"
    if why and photos_dir is None and build is None:
        log("no original photos to replay (as before)" + (f": {why}" if (snap / SNAPSHOT_MANIFEST).is_file() else ""))
        return []
    if why:
        log(f"original photos: {why}, so building them now from the internet photos and your own "
            "footage (about 20-40 minutes, once; later runs reuse the copy saved in Drive)")
        try:
            if build is not None:
                build(root, photos_dir, snap)
            else:
                from .loop import prepare_training_photos
                prepare_training_photos(root, photos_dir, snap, log=log)
        except Exception as e:  # noqa: BLE001 - a failed build must not lose the run; say it plainly
            if not any(Path(root).rglob("boxes.json")):
                log(f"COULD NOT build the original photos ({type(e).__name__}: {e}), so there are "
                    "none to replay")
                return []
            log(f"building or saving the original photos stopped with an error ({type(e).__name__}: {e}); "
                "using the photos made before that, this time only")
    samples, _ = scan_detection(root)
    gold = load_gold(gold_dir) if gold_dir else None
    if gold:
        samples = remove_gold(samples, gold, log)
    quiet = lambda *_: None
    return split_detection(samples, scenes=scene_groups(samples, log=quiet), min_own_test=1, log=quiet)[0]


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


def det_samples(samples, unsure=None):
    """[(path, boxes)] as DetSamples for `train_detector`; `unsure` boxes become `ignore` (painted)."""
    unsure = unsure or {}
    return [DetSample(path=Path(p), label=FOLDERS.index(TOGETHER), source="own", group=str(p), folder=TOGETHER,
                      boxes=tuple(boxes), by="grow", ignore=tuple(unsure.get(p, ()))) for p, boxes in samples]


def train(model, samples, classes, epochs=12, batch_size=4, lr=None, device=None, seed=0,
          max_batches=None, log=print, unsure=None, resume_path=None):
    """Task 38: train with the main recipe (`detector.train_detector`), starting from `model`'s weights.

    Returns (trained model, per-epoch mean loss); `model` itself is not changed. `unsure`:
    {path: [boxes]} to paint over (see `add_replay`). `lr` None = the main recipe's rate.
    `resume_path`: progress is saved there after every epoch and kept after a normal finish; the
    caller deletes it once the model is saved.
    There are no validation photos on purpose: choosing the best epoch on the held-back day would
    make its score too good, so the last epoch is kept. Warm-up is at most 10% of the steps,
    because a small run has only a few hundred."""
    data = det_samples(samples, unsure)
    per_epoch = -(-len(data) // batch_size)
    if max_batches is not None:
        per_epoch = min(per_epoch, max_batches)
    # COCO-pretrained detectors have frozen batch norm: rebuild the same kind as `model`
    frozen = any(isinstance(m, FrozenBatchNorm2d) for m in model.modules())
    t = model.transform
    trained, history = train_detector(
        data, epochs=epochs, batch_size=batch_size, lr=lr, pretrained=frozen, max_batches=max_batches,
        device=device, log=log, seed=seed, val_samples=None, warmup=min(200, epochs * per_epoch // 10),
        init_state=model.state_dict(), resume_path=str(resume_path) if resume_path else None,
        keep_resume=True, paint_ignored=True, classes=classes, image_size=(t.min_size[0], t.max_size))
    return trained.eval(), history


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
         max_batches=None, log=print, replay_root=REPLAY_ROOT, photos_dir=None, need_replay=False,
         build=None):
    """Train a new my_things version if any named object is ready. Returns a summary dict.

    `photos_dir`: Drive `claudeknows_photos/`, so a missing original-photo set is built (task 52).
    `need_replay`: stop before training if there are still no original photos to replay, since
    without them the new model forgets keys, bottles and shoes and fails the gold check anyway."""
    models_dir = Path(models_dir)
    out_dir = models_dir / "my_things"
    out_dir.mkdir(parents=True, exist_ok=True)
    current = out_dir / "my_things.pt"
    base_path = current if current.exists() else models_dir / "detector.pt"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    base, base_classes = load_detector(base_path, device)
    have = [c for c in base_classes if c not in OBJECT_NAMES]
    new = ready_objects(memory.counts(), have)
    unchecked = {c: why for c, why in held_back(memory, have).items() if c in new}
    for c, why in unchecked.items():
        log(f"{c}: waiting, {why}")
    new = [c for c in new if c not in unchecked]
    if not new:
        log("No named object is ready yet "
            f"(each needs {READY_SIGHTINGS} photos on {READY_DAYS}+ days).")
        return {"trained": False, "ready": []}
    classes = class_list(base_classes, new)
    boxes = {}
    frames = build_frames(memory.data["things"], store, classes, boxes)
    log(f"boxes in the training photos: {boxes['boxes']}, of which {boxes['filled_in']} were filled in from "
        f"other photos' objects; {boxes['repeats']} repeated ones ignored")
    train_s, test_s = split_frames(frames, [c for c in classes if c not in OBJECT_NAMES])
    log(f"Training with {len(classes)} objects ({', '.join(classes)}): "
        f"{len(train_s)} training photos, {len(test_s)} held back")
    n_new, n_labels = len(train_s), sum(len(b) for _, b in train_s)
    train_s, unsure = add_replay(train_s, base, base_classes)
    unsure = paint_boxes(train_s, unsure)
    replay = {"boxes": sum(len(b) for _, b in train_s) - n_labels,
              "unsure_painted": sum(map(len, unsure.values()))}
    originals = pick_replay(original_photos(models_dir, gold_dir, replay_root, log, photos_dir, build),
                            min(REPLAY_MAX, max(REPLAY_MIN, n_new)))
    if not originals and need_replay:
        msg = ("STOPPED before training: there are no original keys / bottle / shoes photos to practise on, "
               "so the new model would forget them and fail the gold check. Nothing was changed. "
               "The lines above say why.")
        log(msg)
        return {"trained": False, "ready": new, "reason": msg}
    train_s = train_s + originals
    replay["photos"] = len(originals)
    replay["with"] = {o: sum(any(c == o for c, _ in b) for _, b in originals) for o in REPLAY_ORDER}
    log(f"replay: {len(originals)} original photos ("
        + ", ".join(f"{o} {k}" for o, k in replay["with"].items())
        + f"), {replay['boxes']} replay boxes, {replay['unsure_painted']} unsure boxes painted")
    model = build_detector(len(classes), pretrained=pretrained, min_size=base.transform.min_size[0],
                           max_size=base.transform.max_size)
    expand_head(model, base.state_dict(), base_classes, classes)
    resume = out_dir / "resume.pt"
    model, history = train(model, train_s, classes, epochs=epochs, device=device,
                           max_batches=max_batches, log=log, unsure=unsure, resume_path=resume)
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
    resume.unlink(missing_ok=True)  # only now: a crash before this keeps the training
    if ok:
        shutil.copy2(version, current)
    summary = {"trained": True, "version": version.name, "classes": classes, "new": new,
               "held_back_ap": held, "gold_new": new_gold, "gold_current": base_gold,
               "promoted": ok, "reason": reason, "time": stamp, "replay": replay, "boxes": boxes}
    log_path = out_dir / "versions.json"
    rows = json.loads(log_path.read_text()) if log_path.exists() else []
    log_path.write_text(json.dumps(rows + [summary], indent=1, default=plain))
    log(("PROMOTED: " if ok else "Kept the current model: ") + reason)
    for c, ap in held.items():
        log(f"  {c}: {'no held-back photos' if ap is None else f'{ap:.0%} on its held-back day'}"
            + (" (strict cut-off: not reliable yet)" if thresholds.get(c) == STRICT_CUT else ""))
    return summary

"""Training data for finding objects in photos (water bottle / keys / shoes), with boxes.

Unlike `claudeknows.objects` (one cropped object per photo) this keeps WHOLE
photos plus every box in them. Layout (under `data/`, which git ignores; the
repo is public, so personal photos/videos must never be committed):

    data/detection/web/<object>/<ImageID>.jpg   from Open Images, with boxes.json
    data/detection/own/<object>/...              Alex's footage of one object
    data/detection/own/together/...              Alex's videos with 2-3 objects in one shot
    data/detection/own/distance/...              tape-measured photos, TEST ONLY (distances.json)

Every folder with training images has a `boxes.json`:

    {"<file>.jpg": {"boxes": [{"label": "keys", "box": [x0, y0, x1, y1]}, ...],
                    "by": "openimages" | "pending" | "owlv2"}}

Boxes are fractions of the image (0..1), so they survive resizing. `"by":
"pending"` means nobody has boxed the photo yet (Alex's footage, and Open Images
keys, which have no boxes): task 19 fills those in, and until then they are
skipped for training and counted in the report.

    python -m claudeknows.detection_data download --out data/detection --cap 300
    python -m claudeknows.detection_data import /content/drive/MyDrive/claudeknows_photos
"""
import argparse
import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from . import openimages
from .frames import DETECT_SIDE, PHOTO_EXTS  # DETECT_SIDE lives in frames.py (re-exported here)
from .objects import OBJECT_NAMES, _group_of, import_own, split_by_group

MIN_BOX_SIDE = 0.03  # ignore Open Images boxes thinner than 3% of the photo
TOGETHER = "together"
DISTANCE = "distance"
FOLDERS = OBJECT_NAMES + (TOGETHER,)  # folders that can hold training images
NEGATIVE = "empty"  # background-only photos: no boxes, taught as "nothing here"
SOURCES = ("web", "own")
BOXES_FILE = "boxes.json"
DISTANCES_FILE = "distances.json"
SPLIT_VERSION = 2  # 2 = one photographer's internet photos stay on one side (task 29q)
EVAL_VERSION = 2  # 2 = detections on Open Images' small/grouped boxes are ignored (task 29s)
IGNORE_FILE = "ignore_boxes.json"  # in web/: same-object boxes left out of boxes.json (task 29s)
IGNORE_CACHE = "_ignored.json"
DIST_NAME = re.compile(
    r"^(?P<obj>water_bottle|keys|shoes)[ _-]+(?P<m>\d+(?:[.,]\d+)?)\s*m(?![a-z])", re.I)


# ---------------------------------------------------------------- boxes.json

def load_boxes(folder):
    f = Path(folder) / BOXES_FILE
    return json.loads(f.read_text()) if f.exists() else {}


def save_boxes(folder, data):
    (Path(folder) / BOXES_FILE).write_text(json.dumps(data, indent=0, sort_keys=True))


def register_pending(folder, by="pending"):
    """Add every image in `folder` that has no entry yet as "pending" (to be auto-boxed).

    `by="negative"` instead registers background-only photos (no boxes, nothing to find).

    Returns the number of newly registered images.
    """
    folder = Path(folder)
    data = load_boxes(folder)
    new = 0
    for f in sorted(folder.glob("*.jpg")):
        if f.name not in data:
            data[f.name] = {"boxes": [], "by": by}
            new += 1
    if new or (folder.is_dir() and not (folder / BOXES_FILE).exists()):
        save_boxes(folder, data)
    return new


# ------------------------------------------------------------ Open Images

def _save_whole(image_id, boxes, dest, image_url, opener):
    """Download one whole photo (no crop), shrink it, keep its boxes. Returns the id or None."""
    import io
    import urllib.error
    from PIL import ImageOps
    try:
        with opener(image_url.format(image_id)) as resp:
            data = resp.read()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (urllib.error.URLError, OSError, ValueError):
        return None  # 404 / bad file
    if min(img.size) < openimages.MIN_CROP:
        return None
    img.thumbnail((DETECT_SIDE, DETECT_SIDE), Image.LANCZOS)
    img.save(dest, quality=90)
    return image_id


def download_object(name, candidates, out_dir, cap, image_url=openimages.IMAGE_URL,
                    opener=openimages.urllib.request.urlopen, workers=8, log=print):
    """Download up to `cap` whole photos for one object and write its boxes.json.

    `candidates` is {image_id: [(x0, x1, y0, y1), ...]} (Open Images order);
    photos with no boxes (keys) are saved as "pending". Returns the saved ids.
    """
    from concurrent.futures import ThreadPoolExecutor
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_boxes(out_dir)
    saved = [p.stem for p in out_dir.glob("*.jpg")]  # resume
    todo = [(i, b) for i, b in sorted(candidates.items()) if i not in set(saved)]
    new = {}
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), workers * 4):
            if len(saved) >= cap:
                break
            batch = todo[start:start + workers * 4]
            futures = [(i, b, pool.submit(_save_whole, i, b, out_dir / f"{i}.jpg",
                                          image_url, opener)) for i, b in batch]
            for i, b, fut in futures:
                if fut.result():
                    saved.append(i)
                    new[i] = b
    for extra in saved[cap:]:  # an overshoot within one batch is trimmed
        (out_dir / f"{extra}.jpg").unlink(missing_ok=True)
        new.pop(extra, None)
    saved = saved[:cap]
    for i, boxes in new.items():
        if name == NEGATIVE:
            data[f"{i}.jpg"] = {"by": "negative", "boxes": []}
        elif boxes:
            data[f"{i}.jpg"] = {"by": "openimages", "boxes": [
                {"label": name, "box": [x0, y0, x1, y1]} for x0, x1, y0, y1 in boxes]}
        else:
            data[f"{i}.jpg"] = {"by": "pending", "boxes": []}
    save_boxes(out_dir, data)
    n_boxed = sum(1 for v in data.values() if v["by"] == "openimages")
    if name == NEGATIVE:
        log(f"{name}: {len(saved)} background-only photos")
        return saved
    log(f"{name}: {len(saved)} whole photos, {n_boxed} with Open Images boxes "
        f"({len(saved) - n_boxed} waiting for auto-boxing)")
    return saved


def download_all(out="data/detection", cap=300, objects=None, credits=True, log=print,
                 negatives=0):
    objects = {k: openimages.OBJECTS[k] for k in (objects or openimages.OBJECTS)}
    web = Path(out) / "web"
    web.mkdir(parents=True, exist_ok=True)
    cache = web / "_candidates.json"
    cands = json.loads(cache.read_text()) if cache.exists() else None
    if cands is not None and not all(o in cands for o in objects):
        cands = None
    skipped_cache = web / IGNORE_CACHE
    if cands is None:
        skipped = {}
        # keys have no boxes in Open Images: whole-photo labels, boxed later (task 19)
        cands = openimages.find_candidates(cap, objects, log=log, all_boxes=True,
                                           min_box_side=MIN_BOX_SIDE, ignored=skipped)
        cands = {o: {i: (b or []) for i, b in v.items()} for o, v in cands.items()}
        skipped_cache.write_text(json.dumps(skipped))
        cache.write_text(json.dumps(cands))
    saved = {o: download_object(o, cands[o], web / o, cap, log=log) for o in objects}
    if skipped_cache.exists():  # else: an older download; `ignore-boxes` makes the file
        write_ignore_boxes(web, json.loads(skipped_cache.read_text()), log=log)
    if negatives:
        saved[NEGATIVE] = download_negatives(out, negatives, log=log)
    if credits:
        openimages.write_credits(web, saved, log=log)
    return saved


def write_ignore_boxes(web, skipped, log=print):
    """Task 29s: `web/ignore_boxes.json` = {"<folder>/<file>.jpg": [[x0, y0, x1, y1], ...]} for the
    photos present. `skipped` is `openimages.find_candidates`' `ignored`. Returns the dict."""
    web, table = Path(web), {}
    for folder, by_id in skipped.items():
        for i, boxes in sorted(by_id.items()):
            if boxes and (web / folder / f"{i}.jpg").exists():
                table[f"{folder}/{i}.jpg"] = [[x0, y0, x1, y1] for x0, x1, y0, y1 in boxes]
    tmp = web / (IGNORE_FILE + ".tmp")
    tmp.write_text(json.dumps(table, indent=0, sort_keys=True))
    tmp.replace(web / IGNORE_FILE)
    log(f"small/grouped boxes from Open Images to ignore: {sum(map(len, table.values()))} "
        f"in {len(table)} photos")
    return table


def make_ignore_boxes(root="data/detection", boxes_url=openimages.BOXES_URL,
                      opener=openimages.urllib.request.urlopen, log=print):
    """Task 29s, for photos downloaded before `ignore_boxes.json` existed: stream the Open Images
    box file once and write it."""
    web = Path(root) / "web"
    ids = {o: {f.stem for f in (web / o).glob("*.jpg")}
           for o, c in openimages.OBJECTS.items() if c["box"]}
    if not any(ids.values()):
        log("no internet photos with Open Images boxes here: nothing to do")
        return {}
    return write_ignore_boxes(web, openimages.find_ignored(
        ids, boxes_url=boxes_url, opener=opener, min_box_side=MIN_BOX_SIDE, log=log), log=log)


_WARNED_NO_IGNORE = set()
NO_IGNORE_LIST = ("no ignore list: small unlabelled objects in internet photos count as background "
                  "(as before)")


def load_ignore_boxes(web_dir, log=print):
    """{"<folder>/<file>.jpg": [box, ...]} from `web/ignore_boxes.json`; {} (said once) if missing."""
    f = Path(web_dir) / IGNORE_FILE
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        if str(web_dir) not in _WARNED_NO_IGNORE:
            _WARNED_NO_IGNORE.add(str(web_dir))
            log(NO_IGNORE_LIST)
        return {}


def download_negatives(out="data/detection", cap=120, log=print):
    """~100-150 background-only Open Images photos into web/empty/ (task 23d)."""
    web = Path(out) / "web"
    cache = web / "_negatives.json"
    web.mkdir(parents=True, exist_ok=True)
    ids = json.loads(cache.read_text()) if cache.exists() else None
    if ids is None:
        ids = openimages.find_negatives(cap, log=log)
        cache.write_text(json.dumps(ids))
    return download_object(NEGATIVE, {i: [] for i in ids}, web / NEGATIVE, cap, log=log)


# ---------------------------------------------------------- Alex's footage

def parse_distance(filename):
    """'keys_1.0m.jpg' -> ('keys', 1.0); None if the name does not follow the pattern."""
    m = DIST_NAME.match(Path(filename).stem)
    if not m:
        return None
    return m.group("obj").lower(), float(m.group("m").replace(",", "."))


def import_distance(drive_dir, root="data/detection", log=print):
    """Copy the tape-measured photos into own/distance/ with distances.json (TEST ONLY).

    Returns {"photos": n, "skipped": [names that did not match `keys_1.0m.jpg`]}.
    """
    from .objects import _open_photo, _safe
    src = Path(drive_dir) / DISTANCE
    info = {"photos": 0, "skipped": []}
    if not src.is_dir():
        log(f"{DISTANCE}: no folder at {src} (distance can't be checked yet)")
        return info
    out = Path(root) / "own" / DISTANCE
    out.mkdir(parents=True, exist_ok=True)
    table = json.loads((out / DISTANCES_FILE).read_text()) if (out / DISTANCES_FILE).exists() else {}
    for f in sorted(src.iterdir()):
        if f.name.startswith(".") or not f.is_file() or f.suffix.lower() not in PHOTO_EXTS:
            continue
        parsed = parse_distance(f.name)
        img = _open_photo(f, DETECT_SIDE) if parsed else None
        if parsed is None or img is None:
            info["skipped"].append(f.name)
            continue
        dest = f"{_safe(f.stem)}.jpg"
        if not (out / dest).exists():
            img.save(out / dest, quality=92)
        table[dest] = {"object": parsed[0], "metres": parsed[1]}
        info["photos"] += 1
    (out / DISTANCES_FILE).write_text(json.dumps(table, indent=0, sort_keys=True))
    log(f"{DISTANCE}: {info['photos']} measured photos"
        + (f"; skipped (name not like keys_1.0m.jpg): {info['skipped']}" if info["skipped"] else ""))
    return info


def import_own_detection(drive_dir, root="data/detection", fps=2.0, backend="auto", log=print):
    """Bring in Alex's footage: per-object folders, `together/` and `distance/`.

    Missing or empty folders are fine. Frames are kept at DETECT_SIDE (960 px). Everything
    new is "pending" until auto-boxed. Returns a summary dict per folder.
    """
    summary = import_own(drive_dir, root, FOLDERS + (NEGATIVE,), fps=fps, backend=backend,
                         log=log, max_side=DETECT_SIDE)
    for name in FOLDERS + (NEGATIVE,):
        folder = Path(root) / "own" / name
        if folder.is_dir():
            register_pending(folder, "negative" if name == NEGATIVE else "pending")
    summary[DISTANCE] = import_distance(drive_dir, root, log=log)
    return summary


# ------------------------------------------------------- dataset + split

@dataclass(frozen=True)
class DetSample:
    path: Path
    label: int  # index of the folder in `FOLDERS` (used only to split fairly)
    source: str  # "web" or "own"
    group: str  # image id, photo name, or video name
    folder: str  # object name or "together"
    boxes: tuple  # ((class_name, (x0, y0, x1, y1)), ...) as fractions
    by: str  # who drew the boxes
    ignore: tuple = ()  # boxes of the folder's object that are neither labelled nor background (29s)


def scan_detection(root="data/detection", boxed_only=True):
    """List images that have boxes. Returns (samples, n_pending).

    `distance/` is never included (test only). Images still "pending" (not yet
    boxed) are skipped unless `boxed_only=False`, and counted.
    """
    root = Path(root)
    samples, pending = [], 0
    ignore = None  # read only when there are internet photos with Open Images boxes
    for source in SOURCES:
        for label, folder in enumerate(FOLDERS):
            d = root / source / folder
            for name, entry in sorted(load_boxes(d).items()):
                if not (d / name).exists():
                    continue
                if entry["by"] == "rejected":  # auto-boxer found nothing confident
                    continue
                if entry["by"] == "pending":
                    pending += 1
                    if boxed_only:
                        continue
                boxes = tuple((b["label"], tuple(b["box"])) for b in entry["boxes"])
                skip = ()
                if source == "web" and entry["by"] == "openimages":
                    if ignore is None:
                        ignore = load_ignore_boxes(root / "web")
                    skip = tuple(tuple(b) for b in ignore.get(f"{folder}/{name}", ()))
                samples.append(DetSample(d / name, label, source, _group_of(d / name),
                                         folder, boxes, entry["by"], skip))
    return samples, pending


def scan_negatives(root="data/detection"):
    """Background-only photos (web/empty and own/empty) as box-less samples.

    Kept apart from `scan_detection` so they can never count as test positives.
    """
    root = Path(root)
    out = []
    for source in SOURCES:
        d = root / source / NEGATIVE
        for name, entry in sorted(load_boxes(d).items()):
            if entry["by"] == "negative" and (d / name).exists():
                out.append(DetSample(d / name, len(FOLDERS), source, _group_of(d / name),
                                     NEGATIVE, (), "negative"))
    return out


def _descriptor(paths, n=5):
    """Mean 16x16 RGB thumbnail (values 0..1) over up to `n` evenly spaced frames."""
    import numpy as np
    paths = sorted(paths)
    picks = [paths[int(i * len(paths) / min(n, len(paths)))] for i in range(min(n, len(paths)))]
    thumbs = []
    for p in picks:
        with Image.open(p) as im:
            thumbs.append(np.asarray(im.convert("RGB").resize((16, 16), Image.BILINEAR),
                                     dtype=np.float32) / 255.0)
    return np.mean(thumbs, axis=0)


_PHOTOGRAPHERS = {}  # web dir -> (mtime, {image_id: profile URL}) cache
_WARNED_NO_PHOTOGRAPHERS = set()
NO_PHOTOGRAPHERS = "no photographer list: internet photos split one by one (as before)"


def load_photographers(web_dir):
    """{image_id: photographer profile URL} from `web/photographers.json`, or None if missing."""
    f = Path(web_dir) / openimages.PHOTOGRAPHERS_FILE
    try:
        mtime = f.stat().st_mtime
    except OSError:
        return None
    hit = _PHOTOGRAPHERS.get(str(f))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    _PHOTOGRAPHERS[str(f)] = (mtime, data)
    return data


def _photographer_unit(folder, url):
    return f"photographer:{folder}:" + hashlib.sha1(url.encode()).hexdigest()[:8]


def photographer_of(sample):
    """Split unit of an internet photo by a known photographer (`photographer:<folder>:<hash>`),
    else None. Negatives and Alex's footage always None."""
    if sample.source != "web" or sample.folder not in FOLDERS:
        return None
    who = load_photographers(Path(sample.path).parent.parent)
    url = who.get(Path(sample.path).stem) if who else None
    return _photographer_unit(sample.folder, url) if url else None


def photographer_units(samples, log=print):
    """Task 29q: {group: unit} for internet photos whose photographer has 2+ photos in the SAME
    object folder (others keep their own group). Missing photographers.json: {} and one log line."""
    members = {}
    for s in samples:
        if s.source != "web" or s.folder not in FOLDERS:
            continue
        web_dir = Path(s.path).parent.parent
        if load_photographers(web_dir) is None:
            if log and str(web_dir) not in _WARNED_NO_PHOTOGRAPHERS:
                _WARNED_NO_PHOTOGRAPHERS.add(str(web_dir))
                log(NO_PHOTOGRAPHERS)
            continue
        unit = photographer_of(s)
        if unit:
            members.setdefault(unit, set()).add(s.group)
    return {g: u for u, gs in members.items() if len(gs) > 1 for g in gs}


def photographer_summary(samples):
    """Plain line for the report: how many photographers' photos are kept together."""
    units = photographer_units(samples, log=None)
    if not units:
        return None
    sizes = {}
    for u in units.values():
        sizes[u] = sizes.get(u, 0) + 1
    return (f"internet photos: {len(sizes)} photographers with 2+ photos kept together "
            f"(largest: {max(sizes.values())} photos)")


def scene_groups(samples, threshold=0.08, log=print):
    """Map each of Alex's videos/photos to a scene id; same-looking backgrounds share one.

    Two videos filmed in the same room look alike, so splitting them across train and
    test would flatter the scores. A video's descriptor is its mean 16x16 thumbnail;
    videos whose descriptors differ by less than `threshold` (mean absolute difference,
    0..1) are merged (single linkage). Open Images photos stay one group each, except
    that one photographer's photos in the same object folder share one unit when
    `web/photographers.json` exists (task 29q, `photographer_units`).
    Returns {group: scene id}.
    """
    import numpy as np
    files = {}
    for s in samples:
        if s.source == "own":
            files.setdefault(s.group, []).append(s.path)
    names = sorted(files)
    desc = {g: _descriptor(files[g]) for g in names}
    parent = {g: g for g in names}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if float(np.abs(desc[a] - desc[b]).mean()) < threshold:
                parent[find(b)] = find(a)
    scenes = {g: f"scene_{find(g)}" for g in names}
    units = photographer_units(samples, log=log)
    for s in samples:
        if s.source != "own":
            scenes[s.group] = units.get(s.group, s.group)
    return scenes


def split_detection(samples, test_frac=0.2, seed=0, scenes=None, log=print, min_own_test=0):
    """Train/test split by video/photo, never by frame (same rule as the classifier).

    With `scenes` (from `scene_groups`) every scene sits wholly on one side, so two
    videos of the same room are never one in train and one in test. If all of Alex's
    videos merge into a single scene that cannot be done, so it falls back to the
    plain by-video split and says so.

    `min_own_test=1` makes sure at least one of Alex's own scenes is tested. The split
    above works per object folder, and a folder with only one of Alex's scenes keeps it
    in train, so with one video per folder the test can end up all internet photos.
    Then one own scene is moved to test: a "together" scene first (it shows several
    objects), else one from the folder with the most own scenes. Needs 2+ own scenes.
    """
    train, test = _split_detection(samples, test_frac, seed, scenes, log)
    if min_own_test:
        train, test = _ensure_own_test(train, test, seed, scenes, log)
    return train, test


def _ensure_own_test(train, test, seed, scenes, log):
    unit = (lambda s: scenes.get(s.group, s.group)) if scenes else (lambda s: s.group)
    if any(s.source == "own" for s in test):
        return train, test
    own = {}
    for s in train:
        if s.source == "own":
            own.setdefault(unit(s), set()).add(s.folder)
    if len(own) < 2:
        return train, test
    per_folder = {}
    for folders in own.values():
        for f in folders:
            per_folder[f] = per_folder.get(f, 0) + 1

    def rank(u):
        return ("together" not in own[u], -max(per_folder[f] for f in own[u]),
                hashlib.md5(f"{seed}:{u}".encode()).hexdigest())

    pick = min(own, key=rank)
    log(f"none of your own videos were in the test set: testing on {pick} so the report has an 'own' row")
    return [s for s in train if unit(s) != pick], test + [s for s in train if unit(s) == pick]


def _split_detection(samples, test_frac, seed, scenes, log):
    if scenes:
        own = {scenes[s.group] for s in samples if s.source == "own"}
        n_videos = len({s.group for s in samples if s.source == "own"})
        use_own = not (len(own) < 2 and n_videos > 1)
        if not use_own:
            log("all of your videos look like ONE scene: splitting by video instead")
        else:
            for scene in sorted(own):
                members = sorted(g for g, sc in scenes.items() if sc == scene and g != scene)
                if len(members) > 1:
                    log(f"{scene}: {', '.join(members)}")
        # internet photos by one photographer (task 29q) are one unit too
        web_units = {s.group: scenes[s.group] for s in samples
                     if s.source == "web" and scenes.get(s.group, s.group) != s.group}
        if use_own or web_units:
            def unit(s):
                if s.source == "own":
                    return scenes[s.group] if use_own else s.group
                return web_units.get(s.group, s.group)
            # a scene is one unit (labelled by its first sample's folder) so it can't straddle the split
            first = {}
            for s in samples:
                first.setdefault((s.source, unit(s)), s.label)
            moved = [replace(s, group=unit(s), label=first[(s.source, unit(s))])
                     if (s.source == "own" and use_own) or (s.source == "web" and s.group in web_units)
                     else s
                     for s in samples]
            by_path = {s.path: s for s in samples}
            train, test = split_by_group(moved, test_frac, seed)
            return [by_path[s.path] for s in train], [by_path[s.path] for s in test]
    return split_by_group(samples, test_frac, seed)


def load_distance_photos(root="data/detection"):
    """The test-only measured photos: [(path, object, metres)]."""
    d = Path(root) / "own" / DISTANCE
    f = d / DISTANCES_FILE
    if not f.exists():
        return []
    return [(d / n, v["object"], v["metres"]) for n, v in sorted(json.loads(f.read_text()).items())
            if (d / n).exists()]


PAINT_GROW = 0.10  # an ignore box is painted 10% bigger on every side (at least PAINT_MIN_PX)
PAINT_MIN_PX = 2
PAINT_KEEP_OVERLAP = 0.20  # not painted if a labelled box covers more than this share of it
PAINT_MAX_AREA = 0.30  # photos that would be painted more than this are left out of training


def paint_mask(sample, w, h):
    """Task 29s: boolean h x w array of the pixels to paint over: every ignore box, grown, except
    ignore boxes mostly under a labelled box; labelled boxes themselves are never painted.
    Returns (mask, number of ignore boxes painted), or (None, 0) if there is nothing to paint."""
    import math
    import numpy as np
    mask, n = np.zeros((h, w), dtype=bool), 0
    for x0, y0, x1, y1 in sample.ignore:
        area = (x1 - x0) * (y1 - y0)
        if any(max(0.0, min(x1, b[2]) - max(x0, b[0])) * max(0.0, min(y1, b[3]) - max(y0, b[1]))
               > PAINT_KEEP_OVERLAP * area for _, b in sample.boxes):
            continue
        gx = max(PAINT_MIN_PX, PAINT_GROW * (x1 - x0) * w)
        gy = max(PAINT_MIN_PX, PAINT_GROW * (y1 - y0) * h)
        mask[max(0, math.floor(y0 * h - gy)):max(0, math.ceil(y1 * h + gy)),
             max(0, math.floor(x0 * w - gx)):max(0, math.ceil(x1 * w + gx))] = True
        n += 1
    if not n:
        return None, 0
    for _, (x0, y0, x1, y1) in sample.boxes:
        mask[max(0, math.floor(y0 * h)):math.ceil(y1 * h),
             max(0, math.floor(x0 * w)):math.ceil(x1 * w)] = False
    return mask, n


def paintable_samples(samples, log=print):
    """Task 29s: the training photos without those where painting would cover more than 30%."""
    kept, boxes, photos, skipped = [], 0, 0, 0
    for s in samples:
        if s.ignore:
            with Image.open(s.path) as im:
                mask, n = paint_mask(s, *im.size)
            if n and mask.mean() > PAINT_MAX_AREA:
                skipped += 1
                continue
            boxes, photos = boxes + n, photos + (n > 0)
        kept.append(s)
    log(f"painted {boxes} small/grouped boxes in {photos} training photos, skipped {skipped} photos")
    return kept


class DetectionDataset(Dataset):
    """(image tensor 3xHxW in 0..1, target) pairs in torchvision detection format.

    target = {"boxes": float[N, 4] pixels (x0, y0, x1, y1), "labels": int64[N]},
    labels 1..3 for water_bottle / keys / shoes (0 is torchvision's background).
    `paint_ignored` (task 29s, training only) fills each photo's ignore boxes with its mean colour.
    """

    def __init__(self, samples, classes=OBJECT_NAMES, transform=None, paint_ignored=False):
        self.samples = list(samples)
        self.classes = tuple(classes)
        self.transform = transform
        self.paint_ignored = paint_ignored

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import numpy as np
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        w, h = img.size
        boxes = [[x0 * w, y0 * h, x1 * w, y1 * h] for _, (x0, y0, x1, y1) in s.boxes]
        labels = [self.classes.index(name) + 1 for name, _ in s.boxes]
        tensor = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.paint_ignored and s.ignore:
            mask, n = paint_mask(s, w, h)
            if n:
                tensor = torch.where(torch.from_numpy(mask), tensor.mean((1, 2), keepdim=True), tensor)
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(labels, dtype=torch.int64)}
        if self.transform:
            tensor, target = self.transform(tensor, target)
        return tensor, target


def collate(batch):
    return tuple(zip(*batch))


def describe(samples_train, samples_test, pending=0):
    """Plain-text table: photos and boxes per folder/source, train vs test."""
    lines = [f"{'folder':<14}{'source':<6}{'train':>7}{'test':>6}{'boxes':>7}"]
    for folder in FOLDERS:
        for source in SOURCES:
            tr = [s for s in samples_train if s.folder == folder and s.source == source]
            te = [s for s in samples_test if s.folder == folder and s.source == source]
            if tr or te:
                n_boxes = sum(len(s.boxes) for s in tr + te)
                lines.append(f"{folder:<14}{source:<6}{len(tr):>7}{len(te):>6}{n_boxes:>7}")
    if pending:
        lines.append(f"({pending} images are waiting for auto-boxing and not used yet)")
    return "\n".join(lines)


def readiness_problems(samples, pending=0, objects=OBJECT_NAMES):
    """Plain-language reasons the dataset is not ready to train on ([] = ready)."""
    problems = []
    for name in objects:
        if not any(label == name for s in samples for label, _ in s.boxes):
            problems.append(f"No training photos with a {name} box. Auto-boxing (step 4) "
                            "probably failed: look for a red error above.")
    if pending:
        problems.append(f"{pending} photos are still waiting for auto-boxing, so they would be "
                        "left out. Auto-boxing (step 4) probably failed: look for a red error above.")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="whole photos + boxes from Open Images")
    d.add_argument("--out", default="data/detection")
    d.add_argument("--cap", type=int, default=300, help="max photos per object")
    d.add_argument("--objects", nargs="+", choices=list(openimages.OBJECTS), default=None)
    d.add_argument("--no-credits", action="store_true")
    d.add_argument("--negatives", type=int, default=120,
                   help="background-only photos with none of the objects (0 = skip)")
    i = sub.add_parser("import", help="Alex's footage: objects/, together/, distance/")
    i.add_argument("drive_dir", help="folder such as claudeknows_photos/")
    i.add_argument("--root", default="data/detection")
    i.add_argument("--fps", type=float, default=2.0)
    g = sub.add_parser("ignore-boxes", help="photos downloaded before task 29s: list the small/grouped "
                                            "Open Images boxes so they stop counting as background")
    g.add_argument("--root", default="data/detection")
    s = sub.add_parser("summary", help="show what is in the dataset")
    s.add_argument("--root", default="data/detection")
    a = p.parse_args(argv)
    if a.cmd == "download":
        download_all(a.out, a.cap, a.objects, credits=not a.no_credits, negatives=a.negatives)
    elif a.cmd == "import":
        import_own_detection(a.drive_dir, a.root, a.fps)
    elif a.cmd == "ignore-boxes":
        make_ignore_boxes(a.root)
    else:
        samples, pending = scan_detection(a.root)
        train, test = split_detection(samples, scenes=scene_groups(samples), min_own_test=1)
        print(describe(train, test, pending))
        print(f"measured distance photos: {len(load_distance_photos(a.root))}")


if __name__ == "__main__":
    main()

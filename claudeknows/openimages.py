"""Download training photos for water bottles, keys and shoes from Google's Open Images.

    python -m claudeknows.openimages --out data/objects --cap 300

Photos land in `<out>/web/<object>/<ImageID>.jpg` (small JPEGs, cropped to the
object's bounding box where Open Images has one). A `CREDITS.md` (photographer
+ licence, CC BY) is written next to them. Alex's own photos/videos go in
`<out>/own/<object>/` (see `claudeknows.objects`).
"""
import argparse
import csv
import io
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

BASE = "https://storage.googleapis.com/openimages"
LABELS_URL = f"{BASE}/v7/oidv7-train-annotations-human-imagelabels.csv"
BOXES_URL = f"{BASE}/v6/oidv6-train-annotations-bbox.csv"  # v7's box file is not public
META_URL = f"{BASE}/v6/oidv6-train-images-with-labels-with-rotation.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"

# label = whole-photo label(s); box = bounding-box label to crop to (None = whole photo).
#   label + box : photo must carry the label AND have a box (most photos have the
#                 object tiny, so we crop to the box)
#   box only    : any photo with a box of that kind
#   label only  : whole photo
OBJECTS = {
    "water_bottle": {"labels": ["/m/0118n_9r"], "box": "/m/04dr76w"},  # Bottle
    "keys": {"labels": ["/m/03v3yw", "/m/03lnq3"], "box": None},  # Key, Keychain
    "shoes": {"labels": [], "box": "/m/09j5n"},  # Footwear
}
OVERSAMPLE = 4  # candidates per wanted photo (many ids 404 or are too small)
MIN_CROP = 64  # skip crops smaller than this many pixels on the short side
MAX_SIDE = 256
MARGIN = 0.10  # extra context around a box


def _lines(url, opener=urllib.request.urlopen):
    """Stream a (possibly huge) CSV as text lines without loading it all."""
    with opener(url) as resp:
        yield from io.TextIOWrapper(resp, encoding="utf-8", newline="")


def find_candidates(cap, objects=OBJECTS, labels_url=LABELS_URL, boxes_url=BOXES_URL,
                    opener=urllib.request.urlopen, log=print, all_boxes=False,
                    min_box_side=0.0, ignored=None):
    """Return {object: {image_id: box or None}} (box = (x0, x1, y0, y1) in 0..1).

    With `all_boxes=True` (object detection) the value is instead the LIST of
    every box in the photo whose sides are at least `min_box_side` (0..1).
    `ignored` (a dict, only with `all_boxes`; task 29s) is filled with the same-object boxes
    that were skipped (too thin, group-of, drawing) in the photos that are returned:
    {object: {image_id: [(x0, x1, y0, y1), ...]}}.
    """
    skipped = {}
    want = cap * OVERSAMPLE
    label_to_obj = {l: o for o, c in objects.items() for l in c["labels"]}
    labelled = {o: set() for o in objects}
    label_only = [o for o, c in objects.items() if c["labels"] and not c["box"]]
    needs_all_labels = any(c["labels"] and c["box"] for c in objects.values())
    # Pass 1: whole-photo labels. File is sorted by ImageID, so objects that
    # only need "enough" photos can stop early; ones needing every id cannot.
    if label_to_obj:
        log("scanning the Open Images label file (large; takes a minute)...")
        for line in _lines(labels_url, opener):
            if not line.rstrip().endswith(",1.0"):
                continue
            image_id, _, label, _ = line.rstrip().split(",")
            obj = label_to_obj.get(label)
            if obj:
                labelled[obj].add(image_id)
            if label_only and not needs_all_labels and all(
                    len(labelled[o]) >= want for o in label_only):
                break
    # Pass 2: bounding boxes.
    boxes = {o: {} for o, c in objects.items() if c["box"]}
    if boxes:
        log("scanning the Open Images box file (large; takes a minute)...")
        box_to_obj = {objects[o]["box"]: o for o in boxes}
        needs_full = any(objects[o]["labels"] for o in boxes)
        last_id = None
        for row in csv.reader(_lines(boxes_url, opener)):
            obj = box_to_obj.get(row[2]) if len(row) > 11 else None
            if obj is None or row[0] == "ImageID":
                continue
            if row[10] == "1" or row[11] == "1":  # group of objects / drawing
                if all_boxes and ignored is not None:
                    skipped.setdefault(obj, {}).setdefault(row[0], []).append(_row_box(row))
                continue
            if objects[obj]["labels"] and row[0] not in labelled[obj]:
                continue
            x0, x1, y0, y1 = _row_box(row)
            if all_boxes:
                if x1 - x0 < min_box_side or y1 - y0 < min_box_side:
                    if ignored is not None:
                        skipped.setdefault(obj, {}).setdefault(row[0], []).append((x0, x1, y0, y1))
                    continue
                # the file is sorted by photo, so stop only once a photo is complete
                if (not needs_full and row[0] != last_id
                        and all(len(b) >= want for b in boxes.values())):
                    break
                last_id = row[0]
                boxes[obj].setdefault(row[0], []).append((x0, x1, y0, y1))
                continue
            area = (x1 - x0) * (y1 - y0)
            old = boxes[obj].get(row[0])
            if old is None or area > (old[1] - old[0]) * (old[3] - old[2]):
                boxes[obj][row[0]] = (x0, x1, y0, y1)
            if not needs_full and all(len(b) >= want for b in boxes.values()):
                break
    out = {}
    for o, c in objects.items():
        if c["box"]:
            out[o] = dict(boxes[o])
        else:
            out[o] = {i: None for i in sorted(labelled[o])}
    if ignored is not None:  # only for photos that also have a kept box
        ignored.update({o: {i: b for i, b in skipped.get(o, {}).items() if i in boxes[o]}
                        for o in boxes})
    return out


def _row_box(row):
    """(x0, x1, y0, y1) of one row of the box file."""
    return tuple(float(row[i]) for i in (4, 5, 6, 7))


def find_ignored(ids, objects=OBJECTS, boxes_url=BOXES_URL, opener=urllib.request.urlopen,
                 min_box_side=0.0, log=print):
    """Task 29s, for photos that are already downloaded: `ids` = {object: set of image ids}.
    Streams the box file once; returns the boxes `find_candidates` would have skipped, in the
    same form as its `ignored`."""
    log("scanning the Open Images box file for small/grouped boxes (about 4 minutes)...")
    box_to_obj = {c["box"]: o for o, c in objects.items() if c["box"] and ids.get(o)}
    out = {o: {} for o in box_to_obj.values()}
    if not out:
        return out
    for row in csv.reader(_lines(boxes_url, opener)):
        obj = box_to_obj.get(row[2]) if len(row) > 11 else None
        if obj is None or row[0] not in ids[obj]:
            continue
        x0, x1, y0, y1 = _row_box(row)
        if (row[10] == "1" or row[11] == "1"
                or x1 - x0 < min_box_side or y1 - y0 < min_box_side):
            out[obj].setdefault(row[0], []).append((x0, x1, y0, y1))
    return out


NEGATIVE_LABELS = ("/m/0118n_9r", "/m/03v3yw", "/m/03lnq3", "/m/06rrc", "/m/09j5n")
# water bottle, key, keychain, shoe, footwear


def find_negatives(cap, labels_url=LABELS_URL, opener=urllib.request.urlopen, log=print):
    """Image ids that people checked and found to contain none of the target objects.

    A photo qualifies when the label file has at least one "not present" row (`,0.0`)
    for a label in NEGATIVE_LABELS and no "present" row for any of them. No photo in
    Open Images has all five labels checked (at most four), so instead the best-checked
    photos come first: most labels checked absent, then those with shoe/footwear checked
    absent (shoes are the target most likely to be in a scene unlabelled), then by id.
    Returns up to `cap * OVERSAMPLE` ids. Reads the whole label file (about 2 minutes).
    """
    want = cap * OVERSAMPLE
    log("scanning the Open Images label file for background-only photos...")
    absent, present = {}, set()
    for line in _lines(labels_url, opener):
        parts = line.rstrip().split(",")
        if len(parts) != 4 or parts[2] not in NEGATIVE_LABELS:
            continue
        if parts[3] == "1.0":
            present.add(parts[0])
        elif parts[3] == "0.0":
            absent.setdefault(parts[0], set()).add(parts[2])
    shoe_labels = {"/m/06rrc", "/m/09j5n"}  # shoe, footwear
    ranked = sorted((i for i in absent if i not in present),
                    key=lambda i: (-len(absent[i]), not (absent[i] & shoe_labels), i))
    log(f"{len(ranked)} candidate photos; using the best-checked {min(want, len(ranked))}")
    return ranked[:want]


def crop_and_shrink(img, box):
    """Crop to the box (+margin) and shrink; returns None if the crop is too small."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if box:
        x0, x1, y0, y1 = box
        mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
        px = (max(0, (x0 - mx) * w), max(0, (y0 - my) * h),
              min(w, (x1 + mx) * w), min(h, (y1 + my) * h))
        img = img.crop(tuple(round(v) for v in px))
    if min(img.size) < MIN_CROP:
        return None
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def _fetch(image_id, box, dest, image_url, opener):
    try:
        with opener(image_url.format(image_id)) as resp:
            data = resp.read()
        img = crop_and_shrink(Image.open(io.BytesIO(data)), box)
    except (urllib.error.URLError, OSError, ValueError):
        return None  # 404 / bad file
    if img is None:
        return None
    img.save(dest, quality=90)
    return image_id


def download_object(name, candidates, out_dir, cap, image_url=IMAGE_URL,
                    opener=urllib.request.urlopen, workers=8, log=print):
    """Download up to `cap` photos for one object. Returns the saved image ids."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [p.stem for p in out_dir.glob("*.jpg")]  # resume
    todo = [(i, b) for i, b in sorted(candidates.items()) if i not in set(saved)]
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), workers * 4):
            if len(saved) >= cap:
                break
            batch = todo[start:start + workers * 4]
            futures = [pool.submit(_fetch, i, b, out_dir / f"{i}.jpg", image_url, opener)
                       for i, b in batch]
            saved += [r for r in (f.result() for f in futures) if r]
    # an overshoot within one batch is trimmed so the cap holds exactly
    for extra in saved[cap:]:
        (out_dir / f"{extra}.jpg").unlink(missing_ok=True)
    saved = saved[:cap]
    log(f"{name}: {len(saved)} photos (from {len(todo)} untried candidates)")
    return saved


PHOTOGRAPHERS_FILE = "photographers.json"


def write_credits(web_dir, saved, meta_url=META_URL, opener=urllib.request.urlopen, log=None):
    """Write CREDITS.md with photographer + licence for every saved photo.

    Also writes `photographers.json` ({image_id: photographer profile URL}) from the same rows
    (task 29q), so one photographer's photos can be kept on one side of the train/test split,
    and logs per folder how many photographers have 2+ photos there.
    """
    ids = {i for v in saved.values() for i in v}
    found = {}
    for row in csv.reader(_lines(meta_url, opener)):
        if row and row[0] in ids and len(row) > 7:
            found[row[0]] = row
            if len(found) == len(ids):
                break
    lines = ["# Photo credits", "",
             "Photos from Google's Open Images dataset, used under Creative "
             "Commons licences (CC BY). Each photo is named by its Open Images ID.", ""]
    for obj, ids_ in saved.items():
        lines += [f"## {obj}", ""]
        for i in sorted(ids_):
            r = found.get(i)
            if r:
                lines.append(f"- `{i}.jpg`: \"{r[7]}\" by [{r[6]}]({r[5]}), "
                             f"[licence]({r[4]}), [source]({r[3]})")
            else:
                lines.append(f"- `{i}.jpg`: Open Images ID {i} (credit not found)")
        lines.append("")
    path = Path(web_dir) / "CREDITS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    who = {i: r[5] for i, r in found.items() if r[5]}
    (Path(web_dir) / PHOTOGRAPHERS_FILE).write_text(json.dumps(who, indent=0, sort_keys=True))
    for obj, ids_ in saved.items():
        counts = {}
        for i in ids_:
            if i in who:
                counts[who[i]] = counts.get(who[i], 0) + 1
        shared = [n for n in counts.values() if n > 1]
        if log and shared:
            log(f"{obj}: {len(shared)} photographers with 2+ photos (largest: {max(shared)} photos)")
    return path


def download_all(out="data/objects", cap=300, objects=None, credits=True, log=print):
    objects = {k: OBJECTS[k] for k in (objects or OBJECTS)}
    web = Path(out) / "web"
    web.mkdir(parents=True, exist_ok=True)
    cache = web / "_candidates.json"
    if cache.exists():
        cands = json.loads(cache.read_text())
        if not all(o in cands for o in objects):
            cands = None
    else:
        cands = None
    if cands is None:
        cands = find_candidates(cap, objects, log=log)
        cache.write_text(json.dumps(cands))
    saved = {o: download_object(o, cands[o], web / o, cap, log=log) for o in objects}
    if credits:
        write_credits(web, saved, log=log)
    return saved


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/objects")
    p.add_argument("--cap", type=int, default=300, help="max photos per object")
    p.add_argument("--objects", nargs="+", choices=list(OBJECTS), default=None)
    p.add_argument("--no-credits", action="store_true")
    a = p.parse_args(argv)
    download_all(a.out, a.cap, a.objects, credits=not a.no_credits)


if __name__ == "__main__":
    main()

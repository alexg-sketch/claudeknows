"""Open-world phase 2: a library of labelled internet photos for the "photo match" guesser.

Instead of searching the web live every night, we download a few cut-out photos
of each of Open Images' ~600 kinds of everyday object ONCE, take each one's
fingerprint (SigLIP image embedding, see `discover.siglip_model`) and keep only
the fingerprints plus small thumbnails in Drive (a few tens of MB). A new object
is then compared with every photo in the library: the names of its closest
matches are its "photo match" guess, and their thumbnails are shown in the
morning questions so Alex can see why it guessed what it guessed.

Source: Open Images V7 validation set (boxes drawn by people; photos CC BY 2.0;
the image ids are kept in the library so credits can always be produced).
Downloads are Colab-only in practice; tests pass a fake `opener`.
"""
import csv
import io
import random
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

BOXES_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
NAMES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
PER_CLASS = 12       # photos per kind of object
MIN_AREA = 0.02      # the object must fill at least 2% of the photo
THUMB = 96           # thumbnail side in pixels
K_NEIGHBOURS = 10
# Open Images names that are not useful guesses for a thing in a room
SKIP_NAMES = {"human face", "human head", "human eye", "human nose", "human mouth", "human ear",
              "human hair", "human arm", "human leg", "human body", "human beard", "human foot",
              "human hand", "clothing", "man", "woman", "boy", "girl", "tree", "building", "house",
              "skyscraper", "tower", "land vehicle", "vehicle", "car", "wheel", "tire"}


def _lines(url, opener=urllib.request.urlopen):
    with opener(url) as resp:
        yield from io.TextIOWrapper(resp, encoding="utf-8", newline="")


def class_names(lines):
    """{label id: lower-case display name} from the class descriptions CSV."""
    out = {}
    for row in csv.reader(lines):
        if len(row) >= 2 and row[0].startswith("/m/"):
            out[row[0]] = row[1].strip().lower()
    return out


def pick_boxes(lines, names, per_class=PER_CLASS, min_area=MIN_AREA, seed=0, skip=SKIP_NAMES):
    """Choose up to `per_class` boxes per object name, each from a different photo.

    Only single, unhidden, real (not drawn) objects that fill `min_area` of the photo.
    Returns {name: [(image_id, (x0, y0, x1, y1)), ...]}.
    """
    found = {}
    for row in csv.reader(lines):
        if not row or row[0] == "ImageID" or len(row) < 13:
            continue
        image_id, _, label, _, x0, x1, y0, y1, occluded, _, group, depiction, _ = row[:13]
        name = names.get(label)
        if not name or name in skip or group == "1" or depiction == "1" or occluded == "1":
            continue
        x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)
        if (x1 - x0) * (y1 - y0) < min_area:
            continue
        found.setdefault(name, {}).setdefault(image_id, (x0, y0, x1, y1))
    rng = random.Random(seed)
    out = {}
    for name in sorted(found):
        items = sorted(found[name].items())
        rng.shuffle(items)
        out[name] = items[:per_class]
    return out


def _fetch(image_id, box, opener, image_url=IMAGE_URL, pad=0.05):
    try:
        with opener(image_url.format(image_id)) as r:
            data = r.read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    w, h = im.size
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    crop = im.crop((int(max(0, x0 - px) * w), int(max(0, y0 - py) * h),
                    max(1, int(min(1, x1 + px) * w)), max(1, int(min(1, y1 + py) * h))))
    crop.thumbnail((224, 224))
    return crop


def _jpeg(im, side=THUMB):
    t = im.copy()
    t.thumbnail((side, side))
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=75)
    return buf.getvalue()


def build_library(out_path, embed_images, per_class=PER_CLASS, workers=16,
                  opener=urllib.request.urlopen, boxes_url=BOXES_URL, names_url=NAMES_URL,
                  log=print):
    """Download, fingerprint and save the library to `out_path` (.npz). Returns the library dict."""
    names = class_names(_lines(names_url, opener))
    picks = pick_boxes(_lines(boxes_url, opener), names, per_class)
    jobs = [(name, iid, box) for name, items in picks.items() for iid, box in items]
    log(f"Library: downloading {len(jobs)} photos of {len(picks)} kinds of object...")
    with ThreadPoolExecutor(workers) as pool:
        crops = list(pool.map(lambda j: _fetch(j[1], j[2], opener), jobs))
    kept = [(j, c) for j, c in zip(jobs, crops) if c is not None]
    log(f"Library: {len(kept)} photos downloaded ({len(jobs) - len(kept)} missing); fingerprinting...")
    vecs = embed_images([c for _, c in kept]) if kept else np.zeros((0, 1), np.float32)
    lib = {"vecs": np.asarray(vecs, dtype=np.float32),
           "labels": [j[0] for j, _ in kept],
           "image_ids": [j[1] for j, _ in kept],
           "thumbs": [_jpeg(c) for _, c in kept]}
    save_library(lib, out_path)
    log(f"Library saved: {out_path} ({len(set(lib['labels']))} kinds of object)")
    return lib


def save_library(lib, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = np.array([len(t) for t in lib["thumbs"]], dtype=np.int64)
    blob = np.frombuffer(b"".join(lib["thumbs"]), dtype=np.uint8) if lib["thumbs"] else np.zeros(0, np.uint8)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, vecs=np.asarray(lib["vecs"], dtype=np.float16),
                        labels=np.array(lib["labels"], dtype=str),
                        image_ids=np.array(lib["image_ids"], dtype=str),
                        thumb_sizes=sizes, thumb_blob=blob)
    tmp.replace(path)


def load_library(path):
    d = np.load(path)
    sizes, blob = d["thumb_sizes"], d["thumb_blob"].tobytes()
    ends = np.cumsum(sizes)
    thumbs = [blob[e - s:e] for s, e in zip(sizes, ends)]
    return {"vecs": d["vecs"].astype(np.float32), "labels": [str(x) for x in d["labels"]],
            "image_ids": [str(x) for x in d["image_ids"]], "thumbs": thumbs}


def photo_match(vecs, lib, k=K_NEIGHBOURS, top=3):
    """For each fingerprint row: the names its k closest library photos carry, as
    [(name, share %)] (similarity-weighted vote), plus the indices of the 3 closest photos."""
    vecs = np.asarray(vecs, dtype=np.float32)
    if len(vecs) == 0 or len(lib["labels"]) == 0:
        return [([], []) for _ in range(len(vecs))]
    sims = vecs @ lib["vecs"].T
    out = []
    for row in sims:
        near = np.argsort(-row)[:k]
        votes = {}
        for j in near:
            votes[lib["labels"][j]] = votes.get(lib["labels"][j], 0.0) + max(0.0, float(row[j]))
        total = sum(votes.values()) or 1.0
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])[:top]
        out.append(([(n, round(v / total * 100, 1)) for n, v in ranked], [int(j) for j in near[:3]]))
    return out


def combine(name_guess, photo_guess, top=3):
    """Merge the name-match and photo-match guesses (each [(name, %)]) half and half.
    Returns ([(name, %)], agree) where agree means both opinions put the same name first."""
    score = {}
    for n, p in name_guess:
        score[n] = score.get(n, 0.0) + p / 2
    for n, p in photo_guess:
        score[n] = score.get(n, 0.0) + p / 2
    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:top]
    agree = bool(name_guess and photo_guess and name_guess[0][0] == photo_guess[0][0])
    return [(n, round(p, 1)) for n, p in ranked], agree


def credits(lib):
    """Plain-text credits for the photos in the library (CC BY 2.0, Open Images)."""
    lines = ["Library photos come from the Open Images Dataset V7 (validation set), CC BY 2.0.",
             "https://storage.googleapis.com/openimages/web/index.html", ""]
    lines += [f"{n}: https://www.flickr.com/ (Open Images id {i})" for n, i in zip(lib["labels"], lib["image_ids"])]
    return "\n".join(lines)

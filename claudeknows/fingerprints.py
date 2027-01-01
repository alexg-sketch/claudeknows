"""Task 40: which fingerprint recognises Alex's own things best? (Report only, nothing is decided here.)

A fingerprint is the list of numbers a model gives for a cut-out picture; two pictures of one thing
should give similar lists. Today's is SigLIP, made for matching pictures with words. DINOv2 is made
for comparing pictures with each other. This compares them on the things Alex has already named:

- one item = one named thing in one walk (up to MAX_VIEWS of its kept photos, averaged);
- an item is scored if the same name was also seen in ANOTHER walk: of everything in the other walks,
  is the most similar item the same name?
- "both" = the average of the two similarities.

Everything is computed from the photos and boxes the object memory already keeps, so things named
before this was added count too, and things the quiz never had to ask about count as well (scoring only
the quiz's answers would judge SigLIP on its hardest cases). Recognising, the quiz and `memory.json`
do not change. The fingerprints are cached in Drive (`object_memory/compare_vecs.npz`).
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .discover import DINO_MODEL, SIGLIP_MODEL, crop
from .memory import unique_sightings

MAX_VIEWS = 8     # photos per thing per walk
MIN_ITEMS = 50    # fewer scored items than this: no verdict yet
MIN_NAMES = 10    # ... or fewer different things
P_CLEAR = 0.05    # a difference this unlikely to be luck is called a difference
CACHE = "compare_vecs.npz"
CHUNK = 128       # cut-outs held in memory at a time
MODELS = {"siglip": (SIGLIP_MODEL, 0.1), "dino": (DINO_MODEL, 0.0)}  # label: (model, padding around the box)
TITLES = {"siglip": "SigLIP", "dino": "DINOv2", "both": "both"}


# ---------------------------------------------------------------- what to compare
def views(mem, store, max_views=MAX_VIEWS):
    """[{"name", "walk", "views": [(frame, box)]}]: one item per named thing per walk. Boxes filled in from
    other things' photos (`also`) and photos that are gone are left out. A walk looked at again is
    still one walk."""
    store, out = Path(store), []
    for name, thing in sorted(mem.data["things"].items()):
        walks = {}
        for s in unique_sightings(thing):
            if not s.get("also"):
                walks.setdefault(s.get("walk") or Path(s["frame"]).parent.name, []).append(s)
        for walk, rows in sorted(walks.items()):
            found = [(s["frame"], tuple(s["box"])) for s in rows if (store / s["frame"]).is_file()]
            if found:
                out.append({"name": name, "walk": walk, "views": found[:max_views]})
    return out


def scorable(items):
    """Positions of the items whose name also occurs in another walk."""
    walks = {}
    for it in items:
        walks.setdefault(it["name"], set()).add(it["walk"])
    return [i for i, it in enumerate(items) if len(walks[it["name"]]) > 1]


def enough(items):
    """(enough for a verdict?, scored items, different names among them)"""
    idx = scorable(items)
    names = len({items[i]["name"] for i in idx})
    return len(idx) >= MIN_ITEMS and names >= MIN_NAMES, len(idx), names


# ---------------------------------------------------------------- fingerprints, cached
def _key(model, frame, box):
    return f"{model}|{frame}|{','.join(f'{float(v):.4f}' for v in box)}"


def load_cache(path):
    """{key: vector}. A missing or unreadable cache is just empty: it is made again."""
    try:
        with np.load(path) as d:
            return {str(k): v for n in d.files if n.startswith("keys_")
                    for k, v in zip(d[n], d["vecs_" + n[5:]], strict=True)}
    except Exception:  # noqa: BLE001 - missing, cut off or damaged
        return {}


def save_cache(path, cache):
    path = Path(path)
    sizes = {}  # the models' vectors differ in length: one table per length
    for k, v in cache.items():
        sizes.setdefault(len(v), []).append(k)
    tables = {}
    for n, keys in sizes.items():
        tables[f"keys_{n}"] = np.array(keys, dtype=str)
        tables[f"vecs_{n}"] = np.stack([cache[k] for k in keys]).astype(np.float16)
    tmp = path.with_name("compare_vecs.tmp.npz")
    np.savez_compressed(tmp, **tables)
    tmp.replace(path)


def add_vectors(items, store, embedders, path=None):
    """Give every item `vecs` {label: unit vector}, the average over its cut-outs. Only cut-outs that are
    not in the cache are computed. `embedders`: {label: function giving embed(list of pictures) -> rows},
    called only if that model has something to compute. A cut-out counts only if every model has it, so
    all are judged on the same pictures; items without any are left out. Returns (items, number computed)."""
    store = Path(store)
    path = Path(path or store / CACHE)
    cache, computed = load_cache(path), 0
    for label, load in embedders.items():
        model, pad = MODELS[label]
        todo = {}  # photo -> boxes, so each photo is opened once
        for frame, box in dict.fromkeys(v for it in items for v in it["views"]):
            if _key(model, frame, box) not in cache:
                todo.setdefault(frame, []).append(box)
        if not todo:
            continue
        embed, keys, crops, new = load(), [], [], 0

        def flush():
            nonlocal new
            if crops:
                cache.update(zip(keys, np.asarray(embed(crops), dtype=np.float32), strict=True))
                new += len(crops)
                keys.clear(), crops.clear()
        for frame, boxes in todo.items():
            try:
                with Image.open(store / frame) as im:
                    im = im.convert("RGB")
                    cut = [crop(im, b, pad=pad) for b in boxes]
            except OSError:
                continue  # unreadable photo: left out for every model
            keys += [_key(model, frame, b) for b in boxes]
            crops += cut
            if len(crops) >= CHUNK:
                flush()
        flush()
        if new:
            save_cache(path, cache)
        computed += new

    def unit(v):
        return v / max(float(np.linalg.norm(v)), 1e-9)
    out = []
    for it in items:
        rows = [[cache.get(_key(MODELS[label][0], f, b)) for label in embedders] for f, b in it["views"]]
        rows = [r for r in rows if all(v is not None for v in r)]
        if rows:
            out.append({**it, "vecs": {label: unit(np.mean([unit(r[j].astype(np.float32)) for r in rows], axis=0))
                                       for j, label in enumerate(embedders)}})
    return out, computed


# ---------------------------------------------------------------- the comparison
def sign_test(a, b):
    """Two-sided exact sign test: how likely a split at least as uneven as a against b is by pure luck."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def compare(items):
    """Score each fingerprint on items with `vecs` {"siglip", "dino"}. Returns {"total", "names",
    "right": {label: count}, "dino": {"only_siglip", "only_it", "p"}, "both": {...}}."""
    idx = scorable(items)
    out = {"total": len(idx), "names": len({items[i]["name"] for i in idx}),
           "right": {k: 0 for k in TITLES}}
    hits = {k: np.zeros(0, dtype=bool) for k in TITLES}
    if idx:
        names = np.array([it["name"] for it in items])
        walks = np.array([it["walk"] for it in items])
        sims = {}
        for k in MODELS:
            v = np.stack([it["vecs"][k] for it in items])
            sims[k] = v[idx] @ v.T
        sims["both"] = (sims["siglip"] + sims["dino"]) / 2
        same_walk = walks[idx][:, None] == walks[None, :]
        for k, s in sims.items():
            hits[k] = names[np.where(same_walk, -np.inf, s).argmax(axis=1)] == names[idx]
            out["right"][k] = int(hits[k].sum())
    for k in ("dino", "both"):
        only_s, only_it = int((hits["siglip"] & ~hits[k]).sum()), int((hits[k] & ~hits["siglip"]).sum())
        out[k] = {"only_siglip": only_s, "only_it": only_it, "p": sign_test(only_s, only_it)}
    return out


def _not_enough(n, names):
    return (f"Comparing fingerprints on your things: not enough yet ({n} of {MIN_ITEMS} sightings in another "
            f"walk, {names} of {MIN_NAMES} different things)")


def summary_line(r):
    """The comparison as one plain line."""
    if r["total"] < MIN_ITEMS or r["names"] < MIN_NAMES:
        return _not_enough(r["total"], r["names"])

    def verdict(k):
        if r[k]["p"] >= P_CLEAR:
            return None
        return "better" if r[k]["only_it"] > r[k]["only_siglip"] else "worse"
    said = [f"{title} {verdict(k)} than SigLIP" for k, title in (("dino", "DINOv2 looks"), ("both", "both together look"))
            if verdict(k)]
    return ("Recognising your things in another walk: "
            + ", ".join(f"{t} {r['right'][k]} of {r['total']}" for k, t in TITLES.items())
            + ": " + ("; ".join(said) or "too close to call"))


def report(mem, store, embed_siglip, load_dino, log=print):
    """The whole comparison for the daily notebook; logs one line and returns the result (or None).
    DINOv2 is only loaded once there is enough to compare and something new to compute. Any failure is
    logged and never stops the notebook."""
    try:
        items = views(mem, store)
        ok, n, names = enough(items)
        if not ok:
            log(_not_enough(n, names))
            return None
        items, _ = add_vectors(items, store, {"siglip": lambda: embed_siglip, "dino": load_dino})
        result = compare(items)
        log(summary_line(result))
        return result
    except Exception as e:  # noqa: BLE001 - a report must never cost Alex the questions
        log(f"Could not compare the fingerprints today ({type(e).__name__}: {e}); everything else is fine.")
        return None

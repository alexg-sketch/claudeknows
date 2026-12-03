"""OWLv2 "text + examples" queries (task 29g, RESEARCH.md 2026-11-20 and 2026-11-28).

Today OWLv2 is asked with one short sentence per object (`autobox.PROMPTS`). It can
also be asked with example pictures: each boxed example becomes the same kind of
"what this object looks like" vector the sentence produces. Per object:

    q = normalise((1 - a) * normalise(t) + a * normalise(mean of normalised examples))

`t` = the sentence's embedding; `a` = 0 ("text", today), 0.5 ("mix") or 1 ("examples").

Examples (never gold photos, never test photos):
  - boxes Alex said "yes" to in review questions (`by="alex"` in walk labels): the only
    checked key boxes from his own rooms;
  - Open Images human boxes (`by="openimages"`) of the TRAIN split, for bottles and shoes.
Up to 20 per object, seeded. Fewer than 3 -> that object stays text-only.

Picking an example's embedding follows Google's reference code (scenic `owl_vit`,
`embed_image_query`): only ONE patch per object carries the object's embedding, its
neighbours with near-identical boxes are "background". Among the patches whose
predicted box overlaps the example box by >= 0.8 x the best overlap, take the one LEAST
like the average patch. Examples whose best overlap is < 0.5 are skipped.
`model.image_guided_detection` is NOT used: it ignores the given box.

Everything is saved once in Drive `claudeknows_models/owl_queries.pt` and reused; it is
rebuilt only while an object has < 20 examples and new examples exist. Off by default
(mode "text"); switching it on is Alex's decision (see `compare` below, report only).

    python -m claudeknows.owlquery show claudeknows_models/owl_queries.pt
    python -m claudeknows.owlquery compare claudeknows_models/owl_queries.pt --root data/owl_val
"""
import argparse
import random
from pathlib import Path

from .objects import OBJECT_NAMES

MODES = {"text": 0.0, "mix": 0.5, "examples": 1.0}
QUERY_FILE = "owl_queries.pt"
MAX_EXAMPLES = 20
MIN_EXAMPLES = 3
MIN_IOU = 0.5  # skip an example whose best patch overlaps its box less than this
PAPER_IOU = 0.65  # the OWL-ViT paper's fallback point: count examples between MIN_IOU and this
CAND_FRAC = 0.8  # candidates = patches with IoU >= CAND_FRAC x the best IoU
CUTOFFS = (0.15, 0.2, 0.3, 0.4, 0.5, 0.6)
EXAMPLE_BY = ("alex", "openimages")
WEB_EXAMPLE_OBJECTS = ("water_bottle", "shoes")  # Open Images has no key boxes
VAL_DIR = "data/owl_val"


# ------------------------------------------------------------------ vectors

def normalise(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def combine(t, v, a):
    """Query vector for one object. `t` text embedding, `v` normalised mean example
    embedding (None = no examples), `a` weight of the examples."""
    if v is None or a == 0:
        return normalise(t)
    return normalise((1 - a) * normalise(t) + a * normalise(v))


def mean_example(embeds):
    """Normalised mean of the normalised example embeddings (list of 1-D tensors)."""
    import torch
    return normalise(normalise(torch.stack(list(embeds))).mean(0))


def to_square(box, w, h):
    """Box (x0, y0, x1, y1 as fractions of the photo) -> fractions of OWLv2's padded square
    (the photo sits top-left in a `max(w, h)` square)."""
    side = max(w, h)
    x0, y0, x1, y1 = box
    return (x0 * w / side, y0 * h / side, x1 * w / side, y1 * h / side)


def pick_patch(pred_boxes, raw, box_sq, min_iou=MIN_IOU, frac=CAND_FRAC):
    """Which patch holds the example's embedding.

    pred_boxes: (N, 4) predicted boxes (centre-x, centre-y, w, h; fractions of the square);
    raw: (N, D) raw class embeddings (`model.class_predictor(feats)` with no query);
    box_sq: the example box (x0, y0, x1, y1) in the square. Returns (index or None, best IoU):
    among the patches with IoU >= frac x best IoU, the one with the lowest dot product with
    the mean raw embedding; None when the best IoU is below `min_iou`."""
    import torch
    from torchvision.ops import box_convert, box_iou
    boxes = box_convert(pred_boxes.float(), "cxcywh", "xyxy")
    ious = box_iou(boxes, torch.tensor([box_sq], dtype=boxes.dtype))[:, 0]
    best = float(ious.max())
    if best < min_iou:
        return None, best
    cand = ious >= frac * best
    sims = raw.float() @ raw.float().mean(0)
    sims = torch.where(cand, sims, torch.full_like(sims, float("inf")))
    return int(sims.argmin()), best


# ------------------------------------------------------------------ OWLv2 calls

def owl_forward(model, processor, device, image, labels):
    """One normal OWLv2 forward pass with today's prompts. Returns the raw output."""
    import torch
    from .autobox import PROMPTS
    inputs = processor(text=[[PROMPTS[l] for l in labels]], images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        return model(**inputs)


def query_logits(model, out, Q):
    """Logits (1, patches, len(Q)) of the photo in `out` against query vectors Q (q, D)."""
    import torch
    feats = out.image_embeds.reshape(1, -1, out.image_embeds.shape[-1])
    with torch.no_grad():
        logits, _ = model.class_predictor(feats, query_embeds=Q[None].to(feats.dtype))
    return logits


def query_matrix(text_embeds, labels, saved, a):
    """(len(labels), D) query vectors, or None when every object stays text-only (then the
    caller uses today's exact code path). text_embeds: (len(labels), D) from the forward pass."""
    import torch
    if saved is None or a == 0:
        return None
    rows, any_ex = [], False
    for i, label in enumerate(labels):
        v = (saved["objects"].get(label) or {}).get("v")
        any_ex |= v is not None
        rows.append(combine(text_embeds[i], None if v is None else v.to(text_embeds), a))
    return torch.stack(rows) if any_ex else None


def embed_example(model, processor, device, image, label, box):
    """Normalised embedding of one boxed example, or (None, best IoU) when skipped."""
    import torch
    out = owl_forward(model, processor, device, image, [label])
    feats = out.image_embeds.reshape(1, -1, out.image_embeds.shape[-1])
    with torch.no_grad():
        _, raw = model.class_predictor(feats)
    w, h = image.size
    idx, best = pick_patch(out.pred_boxes[0].cpu(), raw[0].cpu(), to_square(box, w, h))
    return (None if idx is None else normalise(raw[0, idx].cpu().float())), best


def text_embedding(model, processor, device, label):
    """The text embedding OWLv2 uses for `label`'s prompt (needs any photo; a blank one)."""
    from PIL import Image
    out = owl_forward(model, processor, device, Image.new("RGB", (64, 64)), [label])
    return out.text_embeds[0, 0].cpu().float()


# ------------------------------------------------------------------ examples

def _key(path, label, box):
    return f"{Path(path).as_posix()}|{label}|" + ",".join(f"{v:.4f}" for v in box)


def walk_examples(walks_root, manifest=None):
    """Boxes Alex said "yes" to (`by="alex"`) in walk frames, gold walks/frames left out.
    Returns [{"path", "label", "box", "by"}]."""
    from .detection_data import FOLDERS, TOGETHER, DetSample
    from .selflabel import load_labels, walk_dirs
    out = []
    for d in walk_dirs(walks_root):
        for name, e in sorted(load_labels(d).items()):
            mine = [b for b in e.get("boxes", []) if b.get("by") == "alex"]
            if not mine or not (d / name).exists():
                continue
            if manifest is not None:
                from .gold import is_gold
                s = DetSample(d / name, FOLDERS.index(TOGETHER), "walk", d.name, TOGETHER,
                              tuple((b["label"], tuple(b["box"])) for b in mine), "alex")
                if is_gold(s, manifest):
                    continue
            out += [{"path": str(d / name), "label": b["label"], "box": [float(v) for v in b["box"]],
                     "by": "alex"} for b in mine]
    return out


def web_examples(train_samples, manifest=None, objects=WEB_EXAMPLE_OBJECTS):
    """Open Images human boxes of bottles and shoes, from TRAIN samples only (never test,
    never gold). Returns [{"path", "label", "box", "by"}]."""
    out = []
    for s in train_samples:
        if s.by != "openimages" or s.source != "web":
            continue
        if manifest is not None:
            from .gold import is_gold
            if is_gold(s, manifest):
                continue
        out += [{"path": str(s.path), "label": l, "box": [float(v) for v in b], "by": "openimages"}
                for l, b in s.boxes if l in objects]
    return out


def train_split(root="data/detection", log=print):
    """The TRAIN part of the usual by-video split of the original photos (as `retrain`)."""
    from .detection_data import scan_detection, scene_groups, split_detection
    samples, _ = scan_detection(root)
    if not samples:
        return []
    train, _ = split_detection(samples, scenes=scene_groups(samples), min_own_test=1, log=log)
    return train


# ------------------------------------------------------------------ build / save / load

def load_queries(path):
    import torch
    path = Path(path)
    # weights_only=True: the file only holds tensors, numbers, text, lists and dicts, so it never
    # needs to run code when loaded (same rule as the training resume file)
    return torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None


def save_queries(path, saved):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(saved, tmp)
    tmp.replace(path)


def needs_rebuild(saved, candidates, model_name, classes=OBJECT_NAMES, max_examples=MAX_EXAMPLES):
    """Rebuild when there is no saved file, the OWLv2 model changed, or an object still has
    fewer than `max_examples` examples and a candidate exists that was never tried."""
    if saved is None or saved.get("model") != model_name:
        return True
    for c in classes:
        o = saved["objects"].get(c) or {}
        if len(o.get("examples", [])) >= max_examples:
            continue
        tried = set(o.get("tried", []))
        if any(_key(e["path"], c, e["box"]) not in tried for e in candidates if e["label"] == c):
            return True
    return False


def build_queries(candidates, embed_fn, text_fn, mode="text", model_name=None, seed=0,
                  classes=OBJECT_NAMES, max_examples=MAX_EXAMPLES, min_examples=MIN_EXAMPLES,
                  version=1, log=print):
    """Embed up to `max_examples` examples per object (seeded order) and return the dict
    that is saved. embed_fn(image, label, box) -> (embedding or None, best IoU);
    text_fn(label) -> text embedding."""
    from PIL import Image
    from .gold import file_hash
    objects = {}
    for c in classes:
        cands = sorted((e for e in candidates if e["label"] == c),
                       key=lambda e: _key(e["path"], c, e["box"]))
        random.Random(f"{seed}:{c}").shuffle(cands)
        used, embeds, tried, skipped, weak = [], [], [], 0, 0
        for e in cands:
            if len(used) >= max_examples:
                break
            tried.append(_key(e["path"], c, e["box"]))
            with Image.open(e["path"]) as im:
                emb, best = embed_fn(im.convert("RGB"), c, tuple(e["box"]))
            if emb is None:
                skipped += 1
                continue
            weak += best < PAPER_IOU
            embeds.append(emb)
            used.append({**e, "sha256": file_hash(e["path"]), "iou": round(best, 3)})
        v = mean_example(embeds) if len(embeds) >= min_examples else None
        objects[c] = {"t": text_fn(c), "v": v, "examples": used, "tried": tried,
                      "skipped": skipped, "weak": weak}
        if v is None:
            log(f"OWLv2 queries: {c} has {len(used)} example(s) ({min_examples} needed), so it stays text-only")
        else:
            log(f"OWLv2 queries: {c} uses {len(used)} examples ({skipped} skipped: best overlap < "
                f"{MIN_IOU}; {weak} with overlap {MIN_IOU}-{PAPER_IOU})")
    return {"version": version, "model": model_name, "mode": mode, "a": MODES[mode],
            "seed": seed, "objects": objects}


def prepare_queries(path, candidates, embed_fn, text_fn, mode="text", model_name=None, seed=0,
                    log=print):
    """Load the saved queries, rebuilding (version + 1) only when `needs_rebuild`."""
    saved = load_queries(path)
    if not needs_rebuild(saved, candidates, model_name):
        if saved.get("mode") != mode:  # vectors do not depend on the mode; just record it
            saved = {**saved, "mode": mode, "a": MODES[mode]}
            save_queries(path, saved)
        log(f"OWLv2 queries: reusing version {saved['version']}")
        return saved
    version = (saved["version"] + 1) if saved else 1
    saved = build_queries(candidates, embed_fn, text_fn, mode, model_name, seed, version=version, log=log)
    save_queries(path, saved)
    return saved


def summary_line(saved, mode):
    """E.g. "OWLv2 queries version 2, mode mix (keys: 7 examples, water_bottle: 20, shoes: 20)"."""
    if saved is None or mode == "text":
        return "OWLv2 mode: text (sentences only)"
    parts = []
    for c in OBJECT_NAMES:
        o = saved["objects"].get(c) or {}
        n = len(o.get("examples", []))
        parts.append(f"{c}: {n} examples" + ("" if o.get("v") is not None else ", text-only"))
    return f"OWLv2 queries version {saved['version']}, mode {mode} ({'; '.join(parts)})"


def query_id(saved, mode):
    """Short id for caches (29f): changes when the queries or the mode change; None when no
    queries file exists (so the cache from before task 29g stays valid)."""
    return None if saved is None else f"{mode}-v{saved['version']}"


# ------------------------------------------------------------------ comparison (report only)

def compare_modes(samples, detect_modes, cutoffs=CUTOFFS, classes=OBJECT_NAMES):
    """Precision/recall of each mode at each cut-off. detect_modes(image) ->
    {mode: [(label, score, box)]} (one forward pass, see `autobox.owl_modes_detector`).
    samples need `.path` and `.boxes` ((label, box), ...). Returns
    {mode: {cutoff: {object: [hits, proposed, true]}}}."""
    from PIL import Image
    from .autobox import cutoff as cut_of, nms
    from .drift import _add, match_gold
    res = {}
    for s in samples:
        with Image.open(s.path) as im:
            found = detect_modes(im.convert("RGB"))
        truth = [(l, tuple(b)) for l, b in s.boxes]
        for mode, f in found.items():
            for k in cutoffs:
                part = match_gold(nms([x for x in f if x[1] >= cut_of(k, x[0])]), truth, classes)
                _add(res.setdefault(mode, {}).setdefault(k, {}), part)
    return res


def compare_lines(res, where, classes=OBJECT_NAMES, min_true=5):
    """Plain table lines + one suggestion line per object (never switches anything)."""
    from .drift import _pct
    lines = [f"OWLv2 modes on {where} (precision / recall at each cut-off):"]
    sugg = []
    for c in classes:
        rows = []
        for mode in res:
            cells = []
            for k, d in res[mode].items():
                hits, prop, true = d.get(c, [0, 0, 0])
                cells.append(f"{k}: {_pct(hits / prop) if prop else '-'}/{_pct(hits / true) if true else '-'}")
            rows.append((mode, cells))
        n_true = next(iter(next(iter(res.values())).values())).get(c, [0, 0, 0])[2] if res else 0
        if n_true < min_true:
            lines.append(f"  {c}: too few boxes to compare ({n_true}; {min_true} needed)")
            continue
        for mode, cells in rows:
            lines.append(f"  {c}, {mode}: " + "  ".join(cells))
        best = _best_mode(res, c)
        if best and best != "text":
            sugg.append(f"  suggestion: for {c}, mode '{best}' found more boxes than 'text' at similar "
                        "precision. Switching is your decision (OWL_MODE in the notebook).")
    return lines + sugg


def _best_mode(res, c, max_prec_drop=0.05):
    """The mode with the best recall at some cut-off whose precision is within
    `max_prec_drop` of text's best precision; "text" when nothing beats it."""
    if "text" not in res:
        return None

    def pr(d):
        hits, prop, true = d.get(c, [0, 0, 0])
        return (hits / prop if prop else 0.0), (hits / true if true else 0.0)

    t_prec = max(pr(d)[0] for d in res["text"].values())
    t_rec = max(pr(d)[1] for d in res["text"].values() if pr(d)[0] >= t_prec - max_prec_drop)
    best, best_rec = "text", t_rec
    for mode, by_k in res.items():
        for d in by_k.values():
            p, r = pr(d)
            if p >= t_prec - max_prec_drop and r > best_rec + 0.05:
                best, best_rec = mode, r
    return best


# ------------------------------------------------------------------ Open Images validation photos

VAL_LABELS_URL = "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv"
VAL_BOXES_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
VAL_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"


def download_validation(out=VAL_DIR, cap=60, opener=None, log=print):
    """Held-out Open Images VALIDATION photos with human boxes (bottles, shoes), never used
    for training. Returns DetSamples."""
    import urllib.request
    from . import openimages
    from .detection_data import FOLDERS, DetSample, download_object, load_boxes
    opener = opener or urllib.request.urlopen
    # The validation set has only 2 photos labelled "water bottle", so any "Bottle" box counts here
    # (most bottles in Open Images are drinks bottles); shoes = "Footwear" boxes as in training.
    objects = {k: {"labels": [], "box": openimages.OBJECTS[k]["box"]} for k in WEB_EXAMPLE_OBJECTS}
    cands = openimages.find_candidates(cap, objects, labels_url=VAL_LABELS_URL, boxes_url=VAL_BOXES_URL,
                                       opener=opener, log=log, all_boxes=True)
    samples = []
    for name in WEB_EXAMPLE_OBJECTS:
        d = Path(out) / name
        download_object(name, cands[name], d, cap, image_url=VAL_IMAGE_URL, opener=opener, log=log)
        for f, e in sorted(load_boxes(d).items()):
            if e["by"] == "openimages" and (d / f).exists():
                samples.append(DetSample(d / f, FOLDERS.index(name), "web", f, name,
                                         tuple((b["label"], tuple(b["box"])) for b in e["boxes"]),
                                         "openimages"))
    return samples


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="what a saved queries file holds")
    s.add_argument("path")
    c = sub.add_parser("compare", help="compare text / mix / examples on Open Images validation photos (Colab)")
    c.add_argument("path", help="owl_queries.pt")
    c.add_argument("--root", default=VAL_DIR)
    c.add_argument("--cap", type=int, default=60)
    a = p.parse_args(argv)
    saved = load_queries(a.path)
    if saved is None:
        raise SystemExit(f"no queries file at {a.path} (the learning loop builds it when OWL_MODE is not 'text')")
    if a.cmd == "show":
        print(summary_line(saved, saved.get("mode") if saved.get("mode") != "text" else "mix"))
        return
    from .autobox import owl_modes_detector
    samples = download_validation(a.root, a.cap)
    print("\n".join(compare_lines(compare_modes(samples, owl_modes_detector(saved)),
                                  f"{len(samples)} held-out Open Images validation photos")))


if __name__ == "__main__":
    main()

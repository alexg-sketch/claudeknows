"""Open-world discovery, phase 1: "What's in my room?" report.

Looks at the photos of one walk and finds EVERY object in them, not just the
three the detector knows. Each object gets a best guess at its name. Nothing
here trains or changes a model: the output is a report (one HTML page, one
JSON file) so we can see how well finding and guessing work in Alex's room.

Steps:
1. Finder: OWLv2 (already used for auto-boxing) gives every box an
   "objectness" score: how much it looks like a thing, with no names given.
   Boxes that are too big (walls, floor), too small, or too stretched are
   dropped, and overlapping boxes are merged.
2. Grouping: the same object seen in many photos becomes ONE object. Each
   cut-out photo gets a fingerprint (SigLIP image embedding); cut-outs from
   different photos with very similar fingerprints are grouped. Two boxes in
   the SAME photo are never grouped (they are two different things).
3. Guess: SigLIP compares each object's fingerprint with the names in
   `vocab/household.txt` (plus Open Images' 600 object names when they can be
   downloaded) and gives the top 3 names with a share in percent.

Models download from Hugging Face, which is blocked in the Claude sandbox, so
tests pass fake `find`, `embed_images` and `embed_texts` functions. Colab runs
the real ones. Walk photos and the report stay in Drive: never commit them.
"""
import base64
import html
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OWL_MODEL = "google/owlv2-base-patch16-ensemble"  # same as autobox.OWL_MODEL
SIGLIP_MODEL = "google/siglip-base-patch16-224"  # Apache-2.0
DINO_MODEL = "facebook/dinov2-small"  # Apache-2.0; only compared with SigLIP (fingerprints.py)
VOCAB_FILE = Path(__file__).resolve().parent / "vocab" / "household.txt"
OPEN_IMAGES_NAMES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
PROMPT = "a photo of a {}."

# Finder filters (fractions of the photo)
MIN_OBJECTNESS = 0.10   # OWLv2 objectness (0-1) below this is ignored
TOP_PER_PHOTO = 25      # at most this many boxes per photo, best first
MIN_AREA = 0.003        # smaller than ~5% x 5% of the photo: too small to judge
MAX_AREA = 0.40         # bigger than this is usually wall, floor, bed or the whole desk
MAX_ASPECT = 6.0        # longer than 6:1 is usually an edge or a cable run
NMS_IOU = 0.5
# Grouping
SAME_OBJECT = 0.88      # fingerprint similarity (cosine) to count as the same object
MAX_PHOTOS = 200        # a long walk is thinned to this many photos, evenly spread

# Guesses that map onto what the detector already knows
KNOWN = {"water bottle": "water_bottle", "bottle": "water_bottle", "keys": "keys", "key": "keys",
         "keychain": "keys", "shoe": "shoes", "sneaker": "shoes", "boot": "shoes"}
BACKGROUND = {"wall", "floor", "ceiling", "door", "window", "carpet", "shadow", "reflection",
              "light", "curtain", "blinds", "rug"}


# ---------------------------------------------------------------- vocabulary
def read_names(path=VOCAB_FILE):
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line.lower())
    return names


def open_images_names(url=OPEN_IMAGES_NAMES, timeout=30, log=print):
    """Open Images' 600 boxable object names, lower case. [] if the download fails."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            text = r.read().decode("utf-8")
    except Exception as e:  # no network: the household list alone still works
        log(f"Could not download the Open Images names ({e}); using the household list only.")
        return []
    names = []
    for line in text.splitlines()[1:]:
        if "," in line:
            names.append(line.split(",", 1)[1].strip().strip('"').lower())
    return names


def vocabulary(extra=(), path=VOCAB_FILE):
    """Household list first, then any extra names; duplicates removed, order kept."""
    seen, out = set(), []
    for n in list(read_names(path)) + [e.lower().strip() for e in extra]:
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


# ---------------------------------------------------------------- finder
def iou(a, b):
    """Overlap of two (x0,y0,x1,y1) boxes (same as autobox.iou; kept here so this
    module needs no torch to import)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def keep_box(box, min_area=MIN_AREA, max_area=MAX_AREA, max_aspect=MAX_ASPECT):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return False
    area = w * h
    return min_area <= area <= max_area and max(w / h, h / w) <= max_aspect


def filter_boxes(found, min_score=MIN_OBJECTNESS, top=TOP_PER_PHOTO, nms_iou=NMS_IOU, **kw):
    """found: [(score, (x0,y0,x1,y1) fractions)]. Keep plausible boxes, best first,
    overlapping ones merged into the best (class-agnostic NMS)."""
    keep = []
    for score, box in sorted(found, key=lambda f: -f[0]):
        if score < min_score or not keep_box(box, **kw):
            continue
        if all(iou(box, k[1]) < nms_iou for k in keep):
            keep.append((score, box))
        if len(keep) >= top:
            break
    return keep


def owl_objects(model_name=OWL_MODEL, device=None):
    """Load OWLv2 (Colab only). Returns find(image) -> [(objectness, (x0,y0,x1,y1) fractions)]."""
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = Owlv2Processor.from_pretrained(model_name)
    model = Owlv2ForObjectDetection.from_pretrained(model_name).to(device).eval()

    def find(image):
        w, h = image.size
        side = max(w, h)  # OWLv2 pads to a square (bottom/right): boxes are relative to it
        inputs = processor(text=[["an object"]], images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        if getattr(out, "objectness_logits", None) is None:
            raise RuntimeError("This transformers version gives no OWLv2 objectness scores.")
        obj = out.objectness_logits[0].reshape(-1).sigmoid().float().cpu().numpy()
        boxes = out.pred_boxes[0].reshape(-1, 4).float().cpu().numpy()  # cx, cy, w, h of the square
        order = np.argsort(-obj)[: TOP_PER_PHOTO * 8]
        found = []
        for i in order:
            cx, cy, bw, bh = boxes[i] * side
            x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            found.append((float(obj[i]), (max(0.0, float(x0) / w), max(0.0, float(y0) / h),
                                          min(1.0, float(x1) / w), min(1.0, float(y1) / h))))
        return found

    return find


# ---------------------------------------------------------------- fingerprints and names
def siglip_model(model_name=SIGLIP_MODEL, device=None):
    """Load SigLIP (Colab only). Returns (embed_images, embed_texts, scale, bias):
    embed_images(list of PIL) and embed_texts(list of str) give unit-length rows."""
    import torch
    from transformers import AutoModel, AutoProcessor
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    def _rows(x):
        x = getattr(x, "pooler_output", x)  # transformers 5 returns an output object
        x = x.float()
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy()

    def embed_images(images, batch=32):
        out = []
        for i in range(0, len(images), batch):
            inputs = processor(images=images[i:i + batch], return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(_rows(model.get_image_features(**inputs)))
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def embed_texts(texts, batch=128):
        out = []
        for i in range(0, len(texts), batch):
            inputs = processor(text=texts[i:i + batch], padding="max_length",
                               return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(_rows(model.get_text_features(**inputs)))
        return np.concatenate(out)

    scale = float(model.logit_scale.exp()) if hasattr(model, "logit_scale") else 100.0
    bias = float(model.logit_bias) if hasattr(model, "logit_bias") else 0.0
    return embed_images, embed_texts, scale, bias


def dino_model(model_name=DINO_MODEL, device=None):
    """Load DINOv2 (Colab only). Returns embed_images(list of PIL) -> unit-length rows.

    Pictures are squeezed to a square, as SigLIP's own preparation does. DINOv2's standard preparation
    keeps only the middle square, which would cut the ends off a bottle or a shoe."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if str(device).startswith("cuda"):
        model = model.half()

    def embed_images(images, batch=32):
        out = []
        for i in range(0, len(images), batch):
            square = [im.convert("RGB").resize((224, 224), Image.BICUBIC) for im in images[i:i + batch]]
            pixels = processor(images=square, do_resize=False, do_center_crop=False,
                               return_tensors="pt")["pixel_values"].to(device, model.dtype)
            with torch.no_grad():
                x = model(pixel_values=pixels).last_hidden_state[:, 0].float()
            out.append((x / x.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    return embed_images


def guess_names(image_vecs, name_vecs, names, k=3, scale=100.0):
    """Top-k names per row with a share in percent (softmax over all names)."""
    if len(image_vecs) == 0:
        return []
    logits = scale * (np.asarray(image_vecs) @ np.asarray(name_vecs).T)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    out = []
    for row in p:
        top = np.argsort(-row)[:k]
        out.append([(names[j], round(float(row[j]) * 100, 1)) for j in top])
    return out


# ---------------------------------------------------------------- grouping
def group_sightings(sightings, vecs, same=SAME_OBJECT):
    """Group sightings (dicts with "photo") of the same object across photos.

    Greedy, best objectness first: a sighting joins the group whose average
    fingerprint is most similar (cosine >= `same`), unless that group already
    has a sighting from the same photo. Returns a list of index lists.
    """
    vecs = np.asarray(vecs, dtype=np.float64)
    order = sorted(range(len(sightings)), key=lambda i: -sightings[i]["score"])
    groups, sums, photos = [], [], []
    for i in order:
        best, best_sim = None, same
        for g in range(len(groups)):
            if sightings[i]["photo"] in photos[g]:
                continue
            mean = sums[g] / (np.linalg.norm(sums[g]) or 1.0)
            sim = float(vecs[i] @ mean)
            if sim >= best_sim:
                best, best_sim = g, sim
        if best is None:
            groups.append([i])
            sums.append(vecs[i].copy())
            photos.append({sightings[i]["photo"]})
        else:
            groups[best].append(i)
            sums[best] += vecs[i]
            photos[best].add(sightings[i]["photo"])
    return groups


# ---------------------------------------------------------------- pictures
def crop(image, box, pad=0.1):
    w, h = image.size
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return image.crop((int(max(0, x0 - px) * w), int(max(0, y0 - py) * h),
                       int(min(1, x1 + px) * w) or 1, int(min(1, y1 + py) * h) or 1))


def thumb(image, side=160):
    im = image.copy()
    im.thumbnail((side, side))
    return im


def context_view(image, box, side=240):
    im = image.copy()
    w, h = im.size
    d = ImageDraw.Draw(im)
    lw = max(2, int(max(w, h) / 150))
    d.rectangle([box[0] * w, box[1] * h, box[2] * w, box[3] * h], outline="#ff2d55", width=lw)
    im.thumbnail((side, side))
    return im


def close_view(image, box, side=720, zoom=3.0, min_frac=0.4):
    """A close-up that still shows the surroundings: the box with `zoom` times its size around it
    (at least `min_frac` of the photo each way), the box drawn in red, resized to `side`."""
    w, h = image.size
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw = min(1.0, max((x1 - x0) * zoom, min_frac))
    bh = min(1.0, max((y1 - y0) * zoom, min_frac))
    bw = bh = max(bw * w, bh * h)  # square-ish region in pixels
    bw, bh = min(bw, w), min(bh, h)
    left = min(max(0, cx * w - bw / 2), w - bw)
    top = min(max(0, cy * h - bh / 2), h - bh)
    im = image.crop((int(left), int(top), int(left + bw), int(top + bh)))
    d = ImageDraw.Draw(im)
    lw = max(3, int(max(im.size) / 120))
    d.rectangle([x0 * w - left, y0 * h - top, x1 * w - left, y1 * h - top], outline="#ff2d55", width=lw)
    if max(im.size) < side:  # small regions are enlarged so they fill a phone screen
        f = side / max(im.size)
        im = im.resize((max(1, int(im.size[0] * f)), max(1, int(im.size[1] * f))), Image.LANCZOS)
    im.thumbnail((side, side))
    return im


def plain(o):
    """json.dumps `default=`: numpy numbers and arrays become plain Python values."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def data_url(image, quality=80):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- the whole run
def photo_list(folder, max_photos=MAX_PHOTOS):
    exts = (".jpg", ".jpeg", ".png", ".webp")
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)
    if len(paths) > max_photos:
        step = len(paths) / max_photos
        paths = [paths[int(i * step)] for i in range(max_photos)]
    return paths


def discover(photos, find, embed_images, embed_texts, names, scale=100.0, same=SAME_OBJECT,
             library=None, log=print, guess_k=3, **filter_kw):
    """Find, group and name the objects in `photos` (paths). Returns a list of
    object dicts, most-seen first; background-looking ones last.

    With a `library` (library.load_library, phase 2) each object's name guesses
    are merged half and half with the names of its closest internet photos.
    `guess_k` names are kept per object (5 when the Qwen helper chooses among them)."""
    sightings, crops = [], []
    for n, p in enumerate(photos):
        with Image.open(p) as im:
            im = im.convert("RGB")
        for score, box in filter_boxes(find(im), **filter_kw):
            sightings.append({"photo": str(p), "box": [round(float(v), 4) for v in box],
                              "score": round(float(score), 3)})
            crops.append(crop(im, box))
        if (n + 1) % 25 == 0:
            log(f"  looked at {n + 1}/{len(photos)} photos, {len(sightings)} boxes so far")
    log(f"Finder: {len(sightings)} boxes in {len(photos)} photos")
    if not sightings:
        return []
    vecs = embed_images(crops)
    groups = group_sightings(sightings, vecs, same)
    log(f"Grouping: {len(groups)} distinct objects")
    means = np.stack([vecs[g].mean(axis=0) for g in groups])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    name_vecs = embed_texts([PROMPT.format(n) for n in names])
    guesses = guess_names(means, name_vecs, names, k=guess_k, scale=scale)
    photo = None
    if library is not None:
        from .library import combine, photo_match
        photo = photo_match(means, library)
    objects = []
    for n, (g, guess) in enumerate(zip(groups, guesses)):
        best = max(g, key=lambda i: sightings[i]["score"])
        extra = {}
        if photo is not None:
            merged, agree = combine(guess, photo[n][0], top=guess_k)
            extra = {"name_guesses": guess, "photo_guesses": photo[n][0], "matches": photo[n][1],
                     "agree": agree}
            guess = merged
        top = guess[0][0]
        objects.append({
            "seen_in": len({sightings[i]["photo"] for i in g}),
            "guesses": guess,
            "known_as": KNOWN.get(top),
            "background": top in BACKGROUND,
            "best": sightings[best],
            "sightings": [sightings[i] for i in sorted(g, key=lambda i: -sightings[i]["score"])],
            "_crop": crops[best],
            "_vec": means[n],
            **extra,
        })
    objects.sort(key=lambda o: (o["background"], -o["seen_in"], -o["best"]["score"]))
    for i, o in enumerate(objects, 1):
        o["id"] = i
    return objects


def save_report(objects, out_dir, title="What's in my room?", walk="", library=None):
    """Write report.html (pictures inside the page) and objects.json. Returns the html path.
    With the `library` used in `discover`, each card also shows its 3 closest internet photos."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    things = [o for o in objects if not o["background"]]
    known = [o for o in things if o["known_as"]]
    cards = []
    for o in objects:
        with Image.open(o["best"]["photo"]) as im:
            ctx = context_view(im.convert("RGB"), o["best"]["box"])
        guesses = "".join(f"<li>{html.escape(n)} <span>{p:.0f}%</span></li>" for n, p in o["guesses"])
        tag = (f"<b class='known'>already known: {html.escape(o['known_as'])}</b>" if o["known_as"]
               else "<b class='bg'>looks like background</b>" if o["background"] else "")
        web = ""
        if library is not None and o.get("matches"):
            web = "<div class='web'>" + "".join(
                f"<img title='{html.escape(library['labels'][j])}' src='data:image/jpeg;base64,"
                f"{base64.b64encode(library['thumbs'][j]).decode()}'>" for j in o["matches"]) + \
                "<br><small>closest internet photos</small></div>"
        cards.append(
            f"<div class='card{' dim' if o['background'] else ''}'><div class='pics'>"
            f"<img src='{data_url(thumb(o['_crop']))}' alt='object {o['id']}'>"
            f"<img src='{data_url(ctx)}' alt='where it was'>{web}</div>"
            f"<p class='n'>#{o['id']} · seen in {o['seen_in']} photo{'s' if o['seen_in'] != 1 else ''}</p>"
            f"{tag}<ol>{guesses}</ol></div>")
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}}
.card{{border:1px solid #ddd;border-radius:8px;padding:12px}}.dim{{opacity:.55}}
.pics{{display:flex;gap:8px;align-items:flex-start}}.pics img{{max-height:160px;border-radius:4px}}
.n{{margin:8px 0 4px;color:#555}}ol{{margin:4px 0;padding-left:20px}}li span{{color:#777}}
.web img{{max-height:56px;margin:1px}}.web small{{color:#777}}
.known{{color:#0a7d27}}.bg{{color:#888}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>{html.escape(walk)}: {len(things)} distinct things found ({len(known)} the detector already knows),
plus {len(objects) - len(things)} that look like background. Left: the object. Right: where it was.
The list shows the 3 best name guesses; the percent is how the guesser split its vote.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    path = out_dir / "report.html"
    path.write_text(page)
    (out_dir / "objects.json").write_text(json.dumps(
        [{k: v for k, v in o.items() if not k.startswith("_")} for o in objects], indent=1, default=plain))
    return path


def summary_lines(objects, n=15):
    """Plain-text lines for the notebook: the most-seen things with their top guess."""
    lines = []
    for o in [o for o in objects if not o["background"]][:n]:
        name, pct = o["guesses"][0]
        extra = f" (already known: {o['known_as']})" if o["known_as"] else ""
        lines.append(f"#{o['id']:>3}  seen in {o['seen_in']:>3} photos  ->  {name} ({pct:.0f}%){extra}")
    return lines

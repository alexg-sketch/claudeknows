"""Frozen "gold" test set (roadmap task 25, Phase 2).

The gold set is a fixed list of images Alex has checked. It is written once
(`python -m claudeknows.gold build`), stored with a SHA-256 of every file, and then
 - never trained on (`assert_no_gold` refuses; `detector train` also drops gold images
   from the pool before splitting), and
 - always scored (`detector report` prints the gold scores after the normal test report).

The manifest lives next to the data (default `data/detection/gold.json`), which is
git-ignored: it names Alex's footage, so it must never be committed.
"""
import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path

from .detection_data import DetSample, FOLDERS, load_distance_photos

GOLD_FILE = "gold.json"
DRIVE_GOLD = "/content/drive/MyDrive/claudeknows_models/gold"  # where the gold-set notebook saves it


class GoldLeak(RuntimeError):
    """Raised when a gold image is about to be used for training."""


def file_hash(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gold_path(root="data/detection"):
    return Path(root) / GOLD_FILE


def _rel(path, root):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


CHECKED = "checked"


def candidates(samples, max_per_folder=60):
    """Alex's own footage that could become gold (still needs his yes: see `mark_checked`)."""
    picked, counts = [], {}
    for s in samples:
        if s.source == "own" and s.by != "pending" and counts.get(s.folder, 0) < max_per_folder:
            picked.append(s)
            counts[s.folder] = counts.get(s.folder, 0) + 1
    return picked


def mark_checked(samples, confirmed):
    """Samples Alex confirmed (`confirmed` = file names or paths) with their boxes
    stamped by="checked". Anything not confirmed is not returned, so never gold."""
    keep = {str(c) for c in confirmed}
    return [replace(s, by=CHECKED) for s in samples if s.path.name in keep or str(s.path) in keep]


def review_sheet(samples, out="gold_review.jpg", cols=5, thumb=240):
    """One picture of the candidate photos with their boxes drawn and their file names
    printed, so Alex can say which ones are right."""
    from PIL import Image, ImageDraw
    rows = max(1, -(-len(samples) // cols))
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), "white")
    for i, s in enumerate(samples):
        with Image.open(s.path) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb, thumb - 14))
        d = ImageDraw.Draw(im)
        w, h = im.size
        for name, (x0, y0, x1, y1) in s.boxes:
            d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline="red", width=2)
            d.text((x0 * w + 2, y0 * h + 2), name, fill="red")
        cell = Image.new("RGB", (thumb, thumb), "white")
        cell.paste(im, (0, 0))
        ImageDraw.Draw(cell).text((2, thumb - 12), s.path.name[:36], fill="black")
        sheet.paste(cell, ((i % cols) * thumb, (i // cols) * thumb))
    sheet.save(out)
    return out


MIN_SCENES = 5  # the loop's promotion gate needs this many gold scenes (retrain.MIN_GOLD_SCENES)


def pick_gold_scenes(samples, scenes=None, target=6, per_scene=8, seed=0, log=print):
    """Choose WHOLE scenes of Alex's footage to offer as gold, for the gold-set notebook.

    A gold video is left out of all training (see `is_gold`), so a folder must keep at
    least one other scene for training: a folder with a single scene is never picked
    from (it says so). `together` scenes go first (several objects per photo), then a
    fixed shuffle. From each picked scene, up to `per_scene` boxed frames, spread out.
    `scenes` comes from `detection_data.scene_groups` (videos of the same room are one scene,
    and all of them are offered together, so no look-alike video is left in training).
    Returns the candidate samples.
    """
    own = [s for s in samples if s.source == "own" and s.by != "pending" and s.boxes]
    unit = (lambda s: scenes.get(s.group, s.group)) if scenes else (lambda s: s.group)
    by_scene = {}
    for s in own:
        by_scene.setdefault(unit(s), []).append(s)
    folders = {u: {s.folder for s in ss} for u, ss in by_scene.items()}
    left = {}
    for fs in folders.values():
        for f in fs:
            left[f] = left.get(f, 0) + 1
    for f in sorted(f for f, n in left.items() if n < 2):
        log(f"{f}: only one scene of your footage, so it stays for training "
            f"(film another {f} video in a different place to include it)")
    order = sorted(by_scene, key=lambda u: ("together" not in folders[u],
                                            hashlib.md5(f"{seed}:{u}".encode()).hexdigest()))
    picked = []
    for u in order:
        if len(picked) >= target:
            break
        if all(left[f] >= 2 for f in folders[u]):
            picked.append(u)
            for f in folders[u]:
                left[f] -= 1
    cands = []
    for u in picked:
        frames = sorted(by_scene[u], key=lambda s: s.path.name)
        step = max(1, len(frames) / per_scene)
        cands += [frames[int(i * step)] for i in range(min(per_scene, len(frames)))]
    log(f"{len(cands)} photos from {len(picked)} scene(s) offered for the gold set")
    if len(picked) < MIN_SCENES:
        log(f"note: the learning loop needs {MIN_SCENES} gold scenes before it may upgrade your model; "
            f"you have {len(picked)} to offer. Film more videos, each in a different place.")
    return cands


def gold_view(sample, size=480):
    """One candidate photo with its boxes and labels drawn, for a yes/no question."""
    from PIL import Image, ImageDraw
    with Image.open(sample.path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
    d = ImageDraw.Draw(im)
    w, h = im.size
    for name, (x0, y0, x1, y1) in sample.boxes:
        d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline="red", width=3)
        d.text((x0 * w + 4, y0 * h + 4), name, fill="red")
    return im


REASONS = ("wrong", "missing")  # why a photo got No (task 29k): a box is wrong / something has no box
REJECTED_KEY = "_rejected"  # per folder: footage frames OWLv2 found nothing in (not a photo)


def load_answers(path):
    """Alex's gold-set answers: photo name -> True/False (older format) or
    {"ok", "why", "folder", "scene"} (task 29k). Keys starting with "_" are not photos."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def answer_ok(v):
    """True if an answer (old true/false or new dict) is a Yes."""
    return bool(v.get("ok")) if isinstance(v, dict) else bool(v)


def photo_answers(answers):
    """Only the photo answers (drops "_rejected" and any other "_" key)."""
    return {k: v for k, v in answers.items() if not k.startswith("_")}


def _write(p, answers):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(answers, indent=1))
    tmp.replace(p)


def save_answer(path, name, ok, why=None, folder=None, scene=None):
    """Remember one answer about a candidate photo (file name) right away, e.g. in Drive.
    why: for a No, "wrong" (a box is wrong) or "missing" (something has no box); a Yes
    has no reason. Without why/folder/scene the old true/false entry is written."""
    if why is not None and why not in REASONS:
        raise ValueError(f"why must be one of {REASONS} or None, not {why!r}")
    if name.startswith("_"):
        raise ValueError(f"{name!r} is not a photo name")
    p = Path(path)
    answers = load_answers(p)
    ok = bool(ok)
    if why is None and folder is None and scene is None:
        answers[name] = ok
    else:
        answers[name] = {"ok": ok, "why": None if ok else why, "folder": folder, "scene": scene}
    _write(p, answers)
    return answers


def rejected_counts(root="data/detection"):
    """Per folder of Alex's footage: frames the auto-boxer (OWLv2) found nothing in."""
    from .detection_data import load_boxes
    out = {}
    for f in FOLDERS:
        entries = load_boxes(Path(root) / "own" / f)
        if entries:
            out[f] = sum(e.get("by") == "rejected" for e in entries.values())
    return out


def save_rejected(path, counts):
    """Store `rejected_counts` under "_rejected" in the answers file (kept by later clicks)."""
    p = Path(path)
    answers = load_answers(p)
    answers[REJECTED_KEY] = {k: int(v) for k, v in counts.items()}
    _write(p, answers)
    return answers


def answer_summary(answers, manifest=None, own_root=None):
    """Plain lines per object: "OWLv2 got N of M photos fully right; K had an object with
    no box" (from Alex's answers; counts per folder as `drift.owl_footage`)."""
    from .drift import owl_footage
    rows = owl_footage(answers, manifest, own_root)
    lines = []
    for folder, r in sorted(rows.items()):
        line = f"{folder}: OWLv2 got {r['yes']} of {r['yes'] + r['no']} photos fully right"
        line += f"; {r['missing']} had an object with no box; {r['wrong']} had a wrong box"
        if r["rejected"] is not None:
            line += f"; {r['rejected']} footage frames where it found nothing"
        lines.append(line)
    return lines


def freeze_from_answers(cands, answers, root, dest, scenes=None, min_scenes=MIN_SCENES,
                        allow_small=False, log=print):
    """Freeze the candidates Alex said yes to as the gold set and copy it to `dest` (Drive).

    Refuses when `dest` already holds a gold set (it is frozen for good), and when the
    yes-photos cover fewer than `min_scenes` scenes unless `allow_small`. Returns the
    manifest, or None when it refused."""
    if load_gold(dest) is not None:
        log(f"a gold set already exists in {dest}; it is frozen, nothing changed")
        return None
    yes = [s for s in cands if answer_ok(answers.get(s.path.name, False))]
    unit = (lambda s: scenes.get(s.group, s.group)) if scenes else (lambda s: s.group)
    n_scenes = len({unit(s) for s in yes})
    if not yes:
        log("no photos marked Yes yet: answer the questions above, then run this cell again")
        return None
    if n_scenes < min_scenes and not allow_small:
        log(f"only {n_scenes} scene(s) have a Yes photo; {min_scenes} are needed. Answer more, or "
            f"set ALLOW_SMALL = True to freeze it anyway (it can't be changed later)")
        return None
    manifest = build_gold(mark_checked(yes, [s.path.name for s in yes]), root, force=True, log=log)
    copy_gold(manifest, root, dest, log=log)
    for line in answer_summary(answers, manifest):  # task 29k
        log(line)
    return manifest


def copy_gold(manifest, root, dest, log=print):
    """Keep the gold set outside Colab's temporary disk: copy every gold image and
    `gold.json` into `dest` (e.g. Drive `claudeknows_models/gold/`). Never overwrites
    files already there, so the saved copy stays the one fixed yardstick."""
    dest = Path(dest)
    n = 0
    for e in manifest["images"] + manifest.get("distance", []):
        t = dest / e["path"]
        if t.exists():
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(root) / e["path"], t)
        n += 1
    g = gold_path(dest)
    if not g.exists():
        g.write_text(json.dumps(manifest, indent=1))
    log(f"gold set saved to {dest} ({n} new files)")
    return dest


def build_gold(samples, root="data/detection", distance=True, force=False, log=print,
               require_checked=True):
    """Freeze `samples` (DetSamples under `root`, boxes confirmed by a person, by="checked")
    plus the `distance/` photos.

    Refuses to overwrite an existing gold set unless `force` (a gold set that changes
    is not a fixed yardstick), and refuses machine-drawn boxes unless `require_checked=False`.
    Returns the manifest dict.
    """
    unchecked = [s for s in samples if s.by != CHECKED]
    if unchecked and require_checked:
        raise ValueError(f"{len(unchecked)} image(s) were not checked by a person "
                         f"(first: {unchecked[0].path.name}); confirm them first")
    out = gold_path(root)
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists: the gold set is frozen "
                              "(pass force=True / --force only if you really mean to replace it)")
    items = []
    for s in samples:
        items.append({"path": _rel(s.path, root), "sha256": file_hash(s.path),
                      "label": s.label, "source": s.source, "group": s.group,
                      "folder": s.folder, "by": s.by,
                      "boxes": [[name, list(box)] for name, box in s.boxes]})
    dist = []
    if distance:
        for path, obj, metres in load_distance_photos(root):
            dist.append({"path": _rel(path, root), "sha256": file_hash(path),
                         "object": obj, "metres": metres})
    manifest = {"created": date.today().isoformat(), "images": items, "distance": dist}
    out.write_text(json.dumps(manifest, indent=1))
    log(f"gold set frozen: {len(items)} images, {len(dist)} distance photos -> {out}")
    return manifest


def default_gold_dir(root="data/detection", drive_gold=DRIVE_GOLD):
    """Where to read the gold set when none is named: next to the data if one is there,
    else the Drive copy the gold-set notebook saved (so the spatial notebook never trains
    on gold videos), else `root` (no gold set yet)."""
    if gold_path(root).exists() or not gold_path(drive_gold).exists():
        return root
    return drive_gold


def load_gold(root="data/detection"):
    """The manifest, or None when no gold set exists yet."""
    p = gold_path(root)
    return json.loads(p.read_text()) if p.exists() else None


def gold_hashes(manifest):
    return {e["sha256"] for e in manifest["images"]} | {e["sha256"] for e in manifest.get("distance", [])}


def verify_gold(manifest, root="data/detection"):
    """Plain-language problems: files that went missing or changed since freezing."""
    problems = []
    for e in manifest["images"] + manifest.get("distance", []):
        p = Path(root) / e["path"]
        if not p.exists():
            problems.append(f"missing: {e['path']}")
        elif file_hash(p) != e["sha256"]:
            problems.append(f"changed since freezing: {e['path']}")
    return problems


def gold_samples(manifest, root="data/detection"):
    """The frozen images as DetSamples (for `predict_samples` / `build_report`)."""
    out = []
    for e in manifest["images"]:
        out.append(DetSample(Path(root) / e["path"], e["label"], e["source"], e["group"],
                             e["folder"], tuple((n, tuple(b)) for n, b in e["boxes"]), e["by"]))
    return out


def gold_groups(manifest):
    """(source, group) of every gold image. For Alex's footage a group is one video or
    photo: frames of the same video are near-copies, so a whole gold video stays out
    of training, not just the frames that were frozen."""
    return {(e["source"], e["group"]) for e in manifest["images"]}


def is_gold(sample, manifest):
    """True if the sample is a gold image (same bytes, whatever it is called) or comes
    from the same video/photo as one (frames are re-extracted each Colab session, so
    their bytes may differ, and neighbouring frames of a gold video are near-copies)."""
    if (sample.source, sample.group) in gold_groups(manifest):
        return True
    return file_hash(sample.path) in gold_hashes(manifest)


def remove_gold(samples, manifest, log=print):
    """Samples without gold images (keeps the gold set out of both train and test pools)."""
    kept = [s for s in samples if not is_gold(s, manifest)]
    if len(kept) != len(samples):
        log(f"left out {len(samples) - len(kept)} gold images")
    return kept


def assert_no_gold(samples, manifest):
    """Refuse to train on any gold image."""
    bad = [str(s.path) for s in samples if is_gold(s, manifest)]
    if bad:
        raise GoldLeak(f"{len(bad)} gold image(s) in the training data, e.g. {bad[0]}")


def main(argv=None):
    from .detection_data import scan_detection
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="make a picture of candidate gold photos for Alex to check")
    r.add_argument("--root", default="data/detection")
    r.add_argument("--max-per-folder", type=int, default=60)
    r.add_argument("--out", default="gold_review.jpg")
    b = sub.add_parser("build", help="freeze the photos Alex confirmed as the gold set")
    b.add_argument("--root", default="data/detection")
    b.add_argument("--max-per-folder", type=int, default=60)
    b.add_argument("--confirm", nargs="+", metavar="FILE", help="file names Alex confirmed")
    b.add_argument("--confirm-file", help="text file with one confirmed file name per line")
    b.add_argument("--save-to", help="also copy the gold set here (Drive)")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("check", help="verify the frozen files are unchanged")
    c.add_argument("--root", default="data/detection")
    a = p.parse_args(argv)
    if a.cmd == "review":
        samples, _ = scan_detection(a.root)
        cands = candidates(samples, a.max_per_folder)
        print(f"{len(cands)} candidates -> {review_sheet(cands, a.out)}")
    elif a.cmd == "build":
        samples, _ = scan_detection(a.root)
        names = list(a.confirm or [])
        if a.confirm_file:
            names += [l.strip() for l in Path(a.confirm_file).read_text().splitlines() if l.strip()]
        if not names:
            raise SystemExit("nothing confirmed: run `review`, look at the picture, then pass --confirm")
        checked = mark_checked(candidates(samples, 10 ** 9), names)
        m = build_gold(checked, a.root, force=a.force)
        if a.save_to:
            copy_gold(m, a.root, a.save_to)
    else:
        m = load_gold(a.root)
        if m is None:
            print("no gold set yet")
            return
        probs = verify_gold(m, a.root)
        print("gold set OK" if not probs else "\n".join(probs))


if __name__ == "__main__":
    main()

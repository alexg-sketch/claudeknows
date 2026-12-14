"""Open-world phase 3: the daily cycle (process new footage, then the morning quiz).

One "Run all" of notebooks/daily_discovery.ipynb:
1. finds footage it has not looked at yet: phone walks (videos in
   `claudeknows_photos/walks/`) and robot footage (folders of photos the Pi
   uploads to `claudeknows_models/robot_footage/<date>/`);
2. runs the phase 1/2 finder + guesser on it (`discover.discover`);
3. checks every object against the object memory (`memory.py`):
   - looks like something Alex already named, very closely -> counted as a new
     sighting of it, no question;
   - looks like it, less closely -> "Is this your <name>?";
   - looks like something Alex said to ignore -> skipped;
   - new -> a question with the guesser's best names;
4. keeps at most QUESTIONS_PER_DAY open questions, most-seen objects first.

Answers are applied straight away (memory + Drive), so a notebook disconnect
never loses one. Only the photos that questions or sightings point at are kept
in Drive (`object_memory/frames/`), to save space.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .discover import context_view, crop, plain, thumb
from .memory import IGNORE, ObjectMemory, clean_name

QUESTIONS_PER_DAY = 40
SURE = 0.92            # this close to a named object: counted without asking
MAX_SIGHTINGS = 8      # photos kept per object per day (for training later)
MAX_SKIPS = 3          # a question skipped this often is dropped
ANSWERS = ("yes", "name", "not_a_thing", "dont_care", "skip")


def _read(path, default):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def _write(path, data):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=plain))
    tmp.replace(p)


# ---------------------------------------------------------------- footage
def new_footage(walks_dir, robot_dir, store, video_exts=(".mp4", ".mov", ".m4v", ".avi", ".mkv")):
    """Footage not processed yet: [{"key", "kind": "video"|"photos", "path", "name"}], oldest first."""
    done = set(_read(Path(store) / "processed.json", {"done": []})["done"])
    found = []
    w = Path(walks_dir) if walks_dir else None
    if w and w.is_dir():
        for v in w.iterdir():
            if v.is_file() and v.suffix.lower() in video_exts:
                key = f"walk:{v.name}:{v.stat().st_size}"
                found.append({"key": key, "kind": "video", "path": str(v), "name": v.stem,
                              "time": v.stat().st_mtime})
    r = Path(robot_dir) if robot_dir else None
    if r and r.is_dir():
        for d in r.iterdir():
            if d.is_dir() and any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in d.iterdir()):
                n = sum(1 for _ in d.iterdir())
                found.append({"key": f"robot:{d.name}:{n}", "kind": "photos", "path": str(d),
                              "name": f"robot_{d.name}", "time": d.stat().st_mtime})
    return sorted((f for f in found if f["key"] not in done), key=lambda f: f["time"])


def mark_processed(store, key):
    p = Path(store) / "processed.json"
    data = _read(p, {"done": []})
    if key not in data["done"]:
        data["done"].append(key)
    _write(p, data)


# ---------------------------------------------------------------- questions
def load_questions(store):
    return _read(Path(store) / "questions.json", [])


def save_questions(store, qs):
    _write(Path(store) / "questions.json", qs)


def _keep_frames(store, unit, sightings, n=MAX_SIGHTINGS):
    """Copy up to n frames into Drive; return sightings pointing at the copies (paths relative to store)."""
    out = []
    dest = Path(store) / "frames" / unit
    dest.mkdir(parents=True, exist_ok=True)
    for s in sightings[:n]:
        src = Path(s["photo"])
        target = dest / src.name
        if not target.exists():
            shutil.copy2(src, target)
        out.append({"frame": str(target.relative_to(store)), "box": s["box"], "walk": unit})
    return out


def process_objects(objects, mem, store, unit, day=None, per_day=QUESTIONS_PER_DAY, sure=SURE, log=print):
    """Sort one walk's objects into sightings (no question), ignored, and new questions."""
    store = Path(store)
    day = day or time.strftime("%Y-%m-%d")
    qs = load_questions(store)
    counter = _read(store / "counter.json", {"next_id": 1})  # ids are never reused
    next_id = max([q["id"] for q in qs] + [counter["next_id"] - 1], default=0) + 1
    stats = {"recognised": 0, "ignored": 0, "asked": 0, "dropped": 0}
    candidates = []
    for o in objects:
        if o["background"]:
            continue
        owner, sim = mem.recognise(o["_vec"])
        if owner == IGNORE:
            stats["ignored"] += 1
        elif owner and sim >= sure:
            mem.add(owner, o["_vec"], _keep_frames(store, unit, o["sightings"]), day=day)
            stats["recognised"] += 1
        else:
            candidates.append((o, owner))
    room = max(0, per_day - len(qs))
    qdir = store / "questions"
    qdir.mkdir(parents=True, exist_ok=True)
    for o, owner in candidates[:room]:  # objects come most-seen first
        qid = next_id
        next_id += 1
        with Image.open(o["best"]["photo"]) as im:
            ctx = context_view(im.convert("RGB"), o["best"]["box"], side=720)
        thumb(o["_crop"], 480).save(qdir / f"{qid}_object.jpg", quality=85)  # big enough for a phone
        ctx.save(qdir / f"{qid}_where.jpg", quality=85)
        guesses = [g[0] for g in o["guesses"]]
        if owner and owner not in guesses:
            guesses = [owner] + guesses[:2]
        qs.append({"id": qid, "day": day, "walk": unit, "seen_in": o["seen_in"],
                   "guesses": guesses[:3], "percent": [g[1] for g in o["guesses"]][:3],
                   "maybe_known": owner, "agree": o.get("agree"), "matches": o.get("matches", []),
                   "sightings": _keep_frames(store, unit, o["sightings"]),
                   "vec": [round(float(v), 5) for v in o["_vec"]], "skips": 0})
        stats["asked"] += 1
    stats["dropped"] = max(0, len(candidates) - room)
    _write(store / "counter.json", {"next_id": next_id})
    save_questions(store, qs)
    mem.save()
    log(f"{unit}: {stats['recognised']} recognised, {stats['asked']} new questions, "
        f"{stats['ignored']} ignored, {stats['dropped']} less-seen ones not asked")
    return stats


def question_text(q):
    if q.get("maybe_known"):
        return f"Is this your {q['maybe_known']}?"
    return f"Is this a {q['guesses'][0]}?" if q["guesses"] else "What is this?"


def answer(store, qid, kind, name=None, mem=None):
    """Apply one answer at once. kind: yes (with the chosen `name`), name (typed name),
    not_a_thing, dont_care, skip. Returns a short confirmation."""
    if kind not in ANSWERS:
        raise ValueError(f"unknown answer {kind!r}")
    store = Path(store)
    qs = load_questions(store)
    q = next((q for q in qs if q["id"] == qid), None)
    if q is None:
        return "already answered"
    mem = mem or ObjectMemory(store)
    vec = np.asarray(q["vec"], dtype=np.float32)
    if kind == "skip":
        q["skips"] += 1
        if q["skips"] >= MAX_SKIPS:
            qs.remove(q)
        save_questions(store, qs)
        return "skipped"
    if kind in ("yes", "name"):
        name = clean_name(name or (q["guesses"][0] if q["guesses"] else ""))
        if not name:
            return "type a name first"
        mem.add(name, vec, q["sightings"], day=q["day"])
        msg = f"saved as {name}"
    else:
        mem.ignore(vec)
        msg = "won't ask about this again"
    qs.remove(q)
    mem.save()
    save_questions(store, qs)
    log_path = store / "answers.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps({"id": qid, "kind": kind, "name": name, "guesses": q["guesses"],
                            "time": time.strftime("%Y-%m-%d %H:%M")}, default=plain) + "\n")
    return msg


def guess_accuracy(store):
    """How often the first guess was right, from the answers log: (right, answered)."""
    p = Path(store) / "answers.jsonl"
    if not p.exists():
        return 0, 0
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    named = [r for r in rows if r["kind"] in ("yes", "name") and r["guesses"]]
    return sum(1 for r in named if clean_name(r["guesses"][0]) == r["name"]), len(named)


# ---------------------------------------------------------------- phone quiz
QUIZ_FILE = "claudeknows_quiz.json"       # the quiz page searches Drive for this name
ANSWERS_PREFIX = "claudeknows_answers_"   # the quiz page saves claudeknows_answers_<quiz time>_<question id>.json
APPLIED = ".applied"


def write_phone_quiz(store, lib=None):
    """Save the open questions as one small file the phone quiz page reads (no pictures inside:
    the page loads each question's pictures from the `questions/` folder as it shows it).
    The closest internet photos are saved there too, as <id>_web<k>.jpg. Returns the path."""
    store = Path(store)
    qdir = store / "questions"
    qdir.mkdir(parents=True, exist_ok=True)
    out = []
    for q in load_questions(store):
        web = []
        for k, j in enumerate(q.get("matches", []) if lib else []):
            name = f"{q['id']}_web{k}.jpg"
            if not (qdir / name).exists():
                (qdir / name).write_bytes(lib["thumbs"][j])
            web.append(name)
        out.append({"id": q["id"], "text": question_text(q), "guesses": q["guesses"],
                    "percent": q.get("percent", []), "seen_in": q["seen_in"], "walk": q["walk"],
                    "object": f"{q['id']}_object.jpg", "where": f"{q['id']}_where.jpg", "web": web})
    quiz = {"made": time.strftime("%Y-%m-%d %H:%M"), "answers_prefix": ANSWERS_PREFIX,
            "questions": out}
    path = store / QUIZ_FILE
    _write(path, quiz)
    return path


def apply_phone_answers(store, mem=None, log=print):
    """Apply every answers file the quiz page saved, then mark it applied. Returns how many answers."""
    store = Path(store)
    mem = mem or ObjectMemory(store)
    n = 0
    for f in sorted(store.glob(f"{ANSWERS_PREFIX}*.json")):
        try:
            rows = json.loads(f.read_text())
        except json.JSONDecodeError:
            log(f"Could not read {f.name}; left as it is.")
            continue
        for r in rows.get("answers", rows) if isinstance(rows, dict) else rows:
            try:
                answer(store, int(r["id"]), r["kind"], r.get("name"), mem=mem)
                n += 1
            except (KeyError, ValueError, TypeError):
                log(f"Skipped an answer I could not read in {f.name}: {r}")
        f.rename(f.with_name(f.name + APPLIED))
    if n:
        log(f"Applied {n} answer(s) from your phone.")
    return n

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

from .discover import close_view, context_view, plain
from .memory import IGNORE, ObjectMemory, clean_name

QUESTIONS_PER_DAY = 40
SURE = 0.92            # this close to a named object: counted without asking
MAX_SIGHTINGS = 8      # photos kept per object per day (for training later)
SAME_QUESTION = 0.88   # this close to an open question: the same thing, not asked twice
PHONE_SIDE = 720       # close-up picture size (phone quiz)
WHOLE_SIDE = 1080      # whole-photo picture size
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


def look_again(store, names):
    """Forget that these walks/robot folders were processed, so the next run looks at them again.
    Things already named or ignored are recognised, not asked again. Returns how many were reset."""
    names = {str(n).strip() for n in names if str(n).strip()}
    p = Path(store) / "processed.json"
    data = _read(p, {"done": []})
    def name_of(key):  # "walk:IMG_5361.MOV:123" -> {"IMG_5361.MOV", "IMG_5361"}; robot -> "robot_<date>"
        kind, n = key.split(":")[:2]
        return {f"robot_{n}", n} if kind == "robot" else {n, n.rsplit(".", 1)[0]}
    keep = [k for k in data["done"] if not (name_of(k) & names)]
    reset = len(data["done"]) - len(keep)
    data["done"] = keep
    _write(p, data)
    return reset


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


def question_pictures(store, qid, photo, box):
    """Save the two phone-sized pictures of a question: a close-up with its surroundings and the whole photo,
    both with the object in a red box."""
    qdir = Path(store) / "questions"
    qdir.mkdir(parents=True, exist_ok=True)
    with Image.open(photo) as im:
        im = im.convert("RGB")
        close_view(im, box, side=PHONE_SIDE).save(qdir / f"{qid}_object.jpg", quality=88)
        context_view(im, box, side=WHOLE_SIDE).save(qdir / f"{qid}_where.jpg", quality=85)


def _same_as_open(vec, open_vecs, same=SAME_QUESTION):
    if len(open_vecs) == 0:
        return False
    v = np.asarray(vec, dtype=np.float32)
    v = v / (np.linalg.norm(v) or 1)
    return float((open_vecs @ v).max()) >= same


def process_objects(objects, mem, store, unit, day=None, per_day=QUESTIONS_PER_DAY, sure=SURE, log=print,
                    qwen=None):
    """Sort one walk's objects into sightings (no question), ignored, and new questions.

    qwen: optional language.ask-style function (items -> results). It picks the best of the guesser's
    names for each new question and writes its wording; the guesser's own first guess is kept as
    picks["plain"] so the two can be compared once answered."""
    store = Path(store)
    day = day or time.strftime("%Y-%m-%d")
    qs = load_questions(store)
    counter = _read(store / "counter.json", {"next_id": 1})  # ids are never reused
    next_id = max([q["id"] for q in qs] + [counter["next_id"] - 1], default=0) + 1
    stats = {"recognised": 0, "ignored": 0, "asked": 0, "dropped": 0, "already_asked": 0}
    open_vecs = [q["vec"] for q in qs if q.get("vec")]
    if open_vecs:
        open_vecs = np.asarray(open_vecs, dtype=np.float32)
        open_vecs /= np.maximum(np.linalg.norm(open_vecs, axis=1, keepdims=True), 1e-9)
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
        elif _same_as_open(o["_vec"], open_vecs):
            stats["already_asked"] += 1  # e.g. the same walk looked at again
        else:
            candidates.append((o, owner))
    room = max(0, per_day - len(qs))
    qdir = store / "questions"
    qdir.mkdir(parents=True, exist_ok=True)
    chosen = candidates[:room]
    helped = [None] * len(chosen)
    if qwen is not None:
        from .language import describe
        ask_idx = [i for i, (o, owner) in enumerate(chosen) if not owner and o["guesses"]]
        known = mem.names()
        results = qwen([describe(chosen[i][0], objects, known) for i in ask_idx]) if ask_idx else []
        for i, r in zip(ask_idx, results):
            helped[i] = r
    for (o, owner), help_ in zip(chosen, helped):  # objects come most-seen first
        qid = next_id
        next_id += 1
        question_pictures(store, qid, o["best"]["photo"], o["best"]["box"])
        pairs = [(g[0], g[1]) for g in o["guesses"]]
        plain = pairs[0][0] if pairs else None
        extra = {}
        if help_ is not None:
            extra["picks"] = {"plain": plain, **help_.get("picks", {})}
            if help_.get("best"):
                pairs = [p for p in pairs if p[0] == help_["best"]] + [p for p in pairs if p[0] != help_["best"]]
                extra.update(question=help_["question"], why=help_["why"])
        guesses = [p[0] for p in pairs]
        if owner:  # "Is this your <owner>?": the owner's name is the first button, even if the guesser ranked it lower
            guesses = [owner] + [g for g in guesses if g != owner]
        guesses = guesses[:3]
        pct = dict(pairs)  # each name keeps its own percent (None: not one of the guesser's names)
        if extra.get("question") and guesses and guesses[0] != plain:
            extra["picked_by"] = "qwen"  # Qwen moved a lower-percent name to the top
        qs.append({"id": qid, "day": day, "walk": unit, "seen_in": o["seen_in"],
                   "guesses": guesses, "percent": [pct.get(g) for g in guesses], "pct_aligned": True,
                   "maybe_known": owner, "agree": o.get("agree"), "matches": o.get("matches", []),
                   "sightings": _keep_frames(store, unit, o["sightings"]),
                   "vec": [round(float(v), 5) for v in o["_vec"]], "skips": 0, **extra})
        stats["asked"] += 1
    stats["dropped"] = max(0, len(candidates) - room)
    _write(store / "counter.json", {"next_id": next_id})
    save_questions(store, qs)
    mem.save()
    log(f"{unit}: {stats['recognised']} recognised, {stats['asked']} new questions, "
        f"{stats['ignored']} ignored, {stats['already_asked']} already asked, "
        f"{stats['dropped']} less-seen ones not asked")
    return stats


def question_text(q):
    if q.get("maybe_known"):
        return f"Is this your {q['maybe_known']}?"
    if q.get("question"):
        return q["question"]  # written by the Qwen helper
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
        row = {"id": qid, "kind": kind, "name": name, "guesses": q["guesses"],
               "time": time.strftime("%Y-%m-%d %H:%M")}
        if q.get("picks"):
            row["picks"] = q["picks"]
        f.write(json.dumps(row, default=plain) + "\n")
    return msg


def guess_accuracy(store):
    """How often the first guess was right, from the answers log: (right, answered)."""
    p = Path(store) / "answers.jsonl"
    if not p.exists():
        return 0, 0
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    named = [r for r in rows if r["kind"] in ("yes", "name") and r["guesses"]]
    return sum(1 for r in named if clean_name(r["guesses"][0]) == r["name"]), len(named)


def pick_accuracy(store):
    """Compare the guesser alone ("plain") with each Qwen model, on the answers where they all had a say:
    {label: (right, answered)}. Only questions the Qwen helper saw count."""
    p = Path(store) / "answers.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    out = {}
    for r in rows:
        if r["kind"] not in ("yes", "name") or not r.get("picks"):
            continue
        for label, pick in r["picks"].items():
            right, total = out.get(label, (0, 0))
            out[label] = (right + int(bool(pick) and clean_name(pick) == r["name"]), total + 1)
    return out


# ---------------------------------------------------------------- phone quiz
QUIZ_FILE = "claudeknows_quiz.json"       # the quiz page searches Drive for this name
ANSWERS_PREFIX = "claudeknows_answers_"   # the quiz page saves claudeknows_answers_<quiz time>_<question id>.json
APPLIED = ".applied"


def _refresh_pictures(store, q):
    """Questions made before the phone-sized pictures get them remade from their kept photo."""
    obj = Path(store) / "questions" / f"{q['id']}_object.jpg"
    try:
        if obj.exists():
            with Image.open(obj) as im:
                if max(im.size) >= PHONE_SIDE:
                    return
        s = (q.get("sightings") or [None])[0]
        if s and (Path(store) / s["frame"]).exists():
            question_pictures(store, q["id"], Path(store) / s["frame"], s["box"])
    except OSError:
        pass


def shown_percent(q):
    """Percents lined up with the names shown. "Is this your ...?" questions made before this was fixed put
    the owner's name first but kept the guesser's percents in order, so their numbers can't be trusted:
    those show none."""
    if q.get("maybe_known") and not q.get("pct_aligned"):
        return []
    return q.get("percent", [])


def picked_by(q):
    """"qwen" when Qwen put a lower-percent name first, "memory" for "Is this your ...?", else "guesser"."""
    if q.get("maybe_known"):
        return "memory"
    if q.get("picked_by"):
        return q["picked_by"]
    picks = q.get("picks") or {}
    if q.get("question") and picks.get("plain") and q["guesses"] and q["guesses"][0] != picks["plain"]:
        return "qwen"  # questions made before "picked_by" was stored
    return "guesser"


def write_phone_quiz(store, lib=None):
    """Save the open questions as one small file the phone quiz page reads (no pictures inside:
    the page loads each question's pictures from the `questions/` folder as it shows it).
    The closest internet photos are saved there too, as <id>_web<k>.jpg. Returns the path."""
    store = Path(store)
    qdir = store / "questions"
    qdir.mkdir(parents=True, exist_ok=True)
    out = []
    for q in load_questions(store):
        _refresh_pictures(store, q)
        web = []
        for k, j in enumerate(q.get("matches", []) if lib else []):
            name = f"{q['id']}_web{k}.jpg"
            if not (qdir / name).exists():
                (qdir / name).write_bytes(lib["thumbs"][j])
            web.append(name)
        out.append({"id": q["id"], "text": question_text(q), "why": q.get("why", ""), "guesses": q["guesses"],
                    "percent": shown_percent(q), "picked_by": picked_by(q), "seen_in": q["seen_in"], "walk": q["walk"],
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

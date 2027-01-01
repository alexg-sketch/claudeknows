"""Open-world phase 3: the object memory.

Every answer Alex gives in the morning quiz is stored here, in Drive
(`claudeknows_models/object_memory/`), so it is useful the very next day
without any retraining:

- "yes / it's a ___"  -> the object's fingerprints and where it was seen are
  stored under that name. Next time something looks the same, it is
  recognised by name and not asked about again.
- "not a thing" / "don't care" -> its fingerprints go on an ignore list, so the
  same shadow or power socket is not asked about again.

Files: `memory.json` (names, sightings, counts) and `vecs.npz` (fingerprints,
one row per stored view, with its owner: a name or "#ignore").
Recognising = finding the closest stored fingerprint (cosine similarity).

Sightings counted without asking carry `"auto": true`, and `thing["checks"]`
keeps how often Alex agreed when such a sighting was asked about after all (task 39).

Sightings with `"also": true` are boxes filled in from photos kept for another object of the
same walk (task 49): they give `grow.py` a box wherever a named thing is visible, but they never
count towards readiness. The same photo and box stored twice (a walk looked at again) counts once:
see `unique_sightings`.
"""
import json
import time
from pathlib import Path

import numpy as np

RECOGNISE = 0.85     # fingerprint similarity to count as "the same kind of thing as before"
IGNORE = "#ignore"
MAX_VIEWS = 60       # fingerprints kept per name (oldest dropped first)
SAME_BOX = 0.9       # same photo and boxes overlapping this much: one sighting, not two


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def unique_sightings(thing, same=SAME_BOX):
    """The thing's sightings with repeats left out, in stored order. A repeat = the same frame and a box
    overlapping one already kept by IoU >= `same`; the first one is kept, and a normal sighting wins over
    an `also` one. Memory files written before task 49 need no conversion: their repeats are left out here."""
    rows = thing.get("sightings", [])
    order = sorted(range(len(rows)), key=lambda i: bool(rows[i].get("also")))  # stable: normal ones first
    kept, by_frame = set(), {}
    for i in order:
        s = rows[i]
        boxes = by_frame.setdefault(s["frame"], [])
        if any(_iou(s["box"], b) >= same for b in boxes):
            continue
        boxes.append(s["box"])
        kept.add(i)
    return [rows[i] for i in sorted(kept)]


def clean_name(name):
    return " ".join(str(name).lower().replace("_", " ").split())


class ObjectMemory:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        p = self.folder / "memory.json"
        self.data = json.loads(p.read_text()) if p.exists() else {"things": {}, "ignored": 0}
        v = self.folder / "vecs.npz"
        if v.exists():
            d = np.load(v)
            self.vecs, self.owners = d["vecs"].astype(np.float32), [str(o) for o in d["owners"]]
        else:
            self.vecs, self.owners = None, []

    # ------------------------------------------------------------- storage
    def save(self):
        tmp = self.folder / "memory.json.tmp"
        tmp.write_text(json.dumps(self.data, indent=1, default=_plain))
        tmp.replace(self.folder / "memory.json")
        if self.vecs is not None:
            tmpv = self.folder / "vecs.tmp.npz"
            np.savez_compressed(tmpv, vecs=self.vecs.astype(np.float16),
                                owners=np.array(self.owners, dtype=str))
            tmpv.replace(self.folder / "vecs.npz")

    def _add_vecs(self, vecs, owner):
        vecs = np.atleast_2d(np.asarray(vecs, dtype=np.float32))
        self.vecs = vecs if self.vecs is None else np.concatenate([self.vecs, vecs])
        self.owners += [owner] * len(vecs)
        self._trim(owner)

    def _trim(self, owner):
        idx = [i for i, o in enumerate(self.owners) if o == owner]
        if len(idx) > MAX_VIEWS:  # keep the newest views of this owner
            drop = set(idx[:len(idx) - MAX_VIEWS])
            keep = [i for i in range(len(self.owners)) if i not in drop]
            self.vecs, self.owners = self.vecs[keep], [self.owners[i] for i in keep]

    # ------------------------------------------------------------- questions
    def recognise(self, vec, threshold=RECOGNISE):
        """(owner, similarity) of the closest stored view if >= threshold, else (None, similarity)."""
        if self.vecs is None or not len(self.vecs):
            return None, 0.0
        sims = self.vecs @ np.asarray(vec, dtype=np.float32)
        j = int(np.argmax(sims))
        return (self.owners[j] if sims[j] >= threshold else None), float(sims[j])

    def ranked(self, vec):
        """[(owner, similarity of its closest view)], one entry per owner (IGNORE included), best first."""
        if self.vecs is None or not len(self.vecs):
            return []
        best = {}
        for o, s in zip(self.owners, self.vecs @ np.asarray(vec, dtype=np.float32)):
            best[o] = max(float(s), best.get(o, -1.0))
        return sorted(best.items(), key=lambda b: -b[1])

    def resolve(self, name):
        """The name a thing is stored under: follows "these two names are one thing" (`set_same`)."""
        name = clean_name(name)
        return self.data.get("same", {}).get(name, name)

    def add(self, name, vecs, sightings=(), day=None):
        """Store a confirmed object. sightings: [{"frame", "box", "walk"}] (frame = a path in Drive)."""
        name = self.resolve(name)
        thing = self.data["things"].setdefault(name, {"sightings": [], "days": [], "added": time.strftime("%Y-%m-%d")})
        day = day or time.strftime("%Y-%m-%d")
        for s in sightings:
            thing["sightings"].append({**s, "day": day})
        if day not in thing["days"]:
            thing["days"].append(day)
        self._add_vecs(vecs, name)
        return name

    def ignore(self, vecs):
        self.data["ignored"] = self.data.get("ignored", 0) + 1
        self._add_vecs(vecs, IGNORE)

    def record_check(self, owner, right):
        """Alex answered a question about a sighting that would have been counted without asking."""
        thing = self.data["things"].get(self.resolve(owner))
        if thing is not None:
            checks = thing.setdefault("checks", {"right": 0, "wrong": 0})
            checks["right" if right else "wrong"] += 1

    def checks(self, name=None):
        """(right, wrong) checks of one thing, or of all of them together."""
        things = self.data["things"]
        rows = things.values() if name is None else [things.get(self.resolve(name), {})]
        found = [t.get("checks", {}) for t in rows]
        return sum(c.get("right", 0) for c in found), sum(c.get("wrong", 0) for c in found)

    def merge(self, old, new):
        """Move everything stored under `old` to `new`. Returns True if there was something to move."""
        old, new = clean_name(old), clean_name(new)
        things = self.data["things"]
        if old == new or old not in things:
            return False
        a = things.pop(old)
        b = things.setdefault(new, {"sightings": [], "days": [], "added": a["added"]})
        b["sightings"] = sorted(b["sightings"] + a["sightings"], key=lambda s: s["day"])
        b["days"] = sorted(set(b["days"]) | set(a["days"]))
        b["added"] = min(a["added"], b["added"])
        if a.get("checks") or b.get("checks"):
            b["checks"] = {k: a.get("checks", {}).get(k, 0) + b.get("checks", {}).get(k, 0)
                           for k in ("right", "wrong")}
        self.owners = [new if o == old else o for o in self.owners]
        self._trim(new)
        self.data["blocked"] = {k: n for k, n in self.data.get("blocked", {}).items()
                                if old not in k.split("\n")}
        return True

    def set_same(self, pairs):
        """`pairs` {old name: name to keep}: merge them now, and use the kept name from now on.
        Adds to the earlier list: a join is never undone, because the notebook starts each run with
        an empty `SAME_THING`. A name that is already joined keeps its first join.
        Returns the names that were merged."""
        same = dict(self.data.get("same", {}))
        for old, new in pairs.items():
            old, new = clean_name(old), clean_name(new)
            new = same.get(new, new)
            if old and new and old != new and old not in same:  # equal: a circle (a -> b -> a)
                same = {k: (new if v == old else v) for k, v in same.items()}
                same[old] = new
        self.data["same"] = same
        return [old for old, new in same.items() if self.merge(old, new)]

    def record_blocked(self, a, b):
        """Two names were too close to each other to count a sighting without asking."""
        blocked = self.data.setdefault("blocked", {})
        key = "\n".join(sorted((a, b)))  # names never contain a line break
        blocked[key] = blocked.get(key, 0) + 1

    def look_alikes(self, times=3):
        """[(name, name)] that blocked each other at least `times` times: maybe one thing."""
        return [tuple(k.split("\n")) for k, n in sorted(self.data.get("blocked", {}).items()) if n >= times]

    def names(self):
        return sorted(self.data["things"])

    def counts(self):
        """{name: (photos, days)}: unique sightings that are not `also` boxes, and their different days.
        So a walk looked at again, or boxes filled in from other objects' photos, never make a thing
        look readier than it is. A thing stored without any sightings keeps its answer days."""
        out = {}
        for n, t in sorted(self.data["things"].items()):
            own = [s for s in unique_sightings(t) if not s.get("also")]
            days = {s["day"] for s in own} if t.get("sightings") else set(t["days"])
            out[n] = (len(own), len(days))
        return out

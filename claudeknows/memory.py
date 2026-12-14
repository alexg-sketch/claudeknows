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
"""
import json
import time
from pathlib import Path

import numpy as np

RECOGNISE = 0.85     # fingerprint similarity to count as "the same kind of thing as before"
IGNORE = "#ignore"
MAX_VIEWS = 60       # fingerprints kept per name (oldest dropped first)


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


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

    def add(self, name, vecs, sightings=(), day=None):
        """Store a confirmed object. sightings: [{"frame", "box", "walk"}] (frame = a path in Drive)."""
        name = clean_name(name)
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

    def names(self):
        return sorted(self.data["things"])

    def counts(self):
        """{name: (sightings, days)}."""
        return {n: (len(t["sightings"]), len(t["days"])) for n, t in sorted(self.data["things"].items())}

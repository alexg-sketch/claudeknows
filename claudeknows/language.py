"""Qwen helper for the morning quiz (Qwen plan, step 1).

Qwen is a language model: it reads and writes text and never sees a photo. The
finder and guesser (discover.py) still decide WHAT the names could be. Qwen gets
those names as text, with a little context (how often the thing was seen, where
in the photo, what else was in the same walk, what Alex has already named), and:

1. picks the most likely name, ONLY from the guesser's list (so it cannot
   invent a thing that is not on the list), with one line of why. By default
   (CHOOSE = False, Alex's choice after Qwen was right less often than the
   guesser) this pick is only recorded, and the guesser's first name stays first;
2. writes a short, friendly yes/no question for the quiz.

If Qwen's reply cannot be read, or names something not on the list, the
question falls back to the guesser's own first guess and the usual wording.
Nothing is saved to the object memory without Alex's answer.

Several models can be compared on the same questions (e.g. Alex's abliterated
model and the original Qwen). Each question keeps every model's pick under
"picks" (plus "plain", the guesser alone), and the answers log keeps them too, so
`daily.pick_accuracy` can say which one is right more often.

Models download from Hugging Face, which is blocked in the Claude sandbox, so
tests pass a fake `chat` function. Colab runs the real one.
"""
import json
import re

MAIN_MODEL = "clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated"  # Alex's model (private)
ORIGINAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"                         # Apache 2.0
CANDIDATES = 5          # how many of the guesser's names Qwen chooses from
NEARBY = 10             # at most this many other things from the same walk are mentioned
MAX_QUESTION = 160      # characters; a longer question falls back to the usual wording
BATCH = 8
CHOOSE = False          # False (Alex, 2026-12-21): the guesser's first name stays first; Qwen only words the
                        # question. Its own pick is still recorded under "picks" for the comparison.

SYSTEM = (
    "You help a home robot learn the names of things in its owner's home. "
    "The robot cannot be sure what it saw, so a picture-matching tool gives you a list of possible names. "
    "You cannot see the photo. Use common sense about homes and the other things seen nearby "
    "to choose the most likely name. You must choose a name exactly as written in the list. "
    "Then write one short, friendly yes/no question for the owner, under 20 words, asking whether it is that thing. "
    'Reply with JSON only, like {"best": "mug", "why": "a mug fits on a desk next to a laptop", '
    '"question": "Is this a mug on your desk?"}'
)


def where_words(box):
    """(x0, y0, x1, y1) fractions -> "left, near the top, small"."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return ""
    cx, cy, area = (x0 + x1) / 2, (y0 + y1) / 2, max(0.0, (x1 - x0) * (y1 - y0))
    side = "left" if cx < 0.33 else "right" if cx > 0.67 else "middle"
    height = "near the top" if cy < 0.33 else "near the bottom" if cy > 0.67 else "halfway up"
    size = "small" if area < 0.02 else "large" if area > 0.15 else "medium-sized"
    return f"{side}, {height}, {size} in the photo"


def describe(obj, objects=(), known=()):
    """What Qwen is told about one object (plain data, easy to test)."""
    nearby = []
    for o in objects:
        if o is obj or o.get("background") or not o.get("guesses"):
            continue
        name = o["guesses"][0][0]
        if name not in nearby:
            nearby.append(name)
        if len(nearby) >= NEARBY:
            break
    return {"candidates": [(n, round(float(p), 1)) for n, p in obj["guesses"][:CANDIDATES]],
            "seen_in": obj.get("seen_in", 1),
            "where": where_words((obj.get("best") or {}).get("box")),
            "nearby": nearby,
            "known": list(known)[:20]}


def messages(item):
    """Chat messages for one object."""
    names = "\n".join(f"- {n} ({p:.0f}%)" for n, p in item["candidates"])
    lines = [f"Possible names, with how much the picture-matching tool liked each:\n{names}",
             f"Seen in {item['seen_in']} photo(s) of one walk around the home."]
    if item["where"]:
        lines.append(f"Where it was: {item['where']}.")
    if item["nearby"]:
        lines.append("Other things seen on the same walk: " + ", ".join(item["nearby"]) + ".")
    if item["known"]:
        lines.append("Things the owner has already named: " + ", ".join(item["known"]) + ".")
    lines.append("Reply with JSON only.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


WORDING = (
    "You help a home robot learn the names of things in its owner's home. You cannot see the photo. "
    "Write one short, friendly yes/no question for the owner, under 20 words, asking whether the thing is "
    "the name you are given. You may mention a helpful detail from the context. "
    'Reply with JSON only, like {"question": "Is this a mug on your desk?"}'
)


def wording_messages(item, name):
    """Chat messages asking only for the question's wording, about `name`."""
    lines = [f"The thing is probably: {name}.", f"Seen in {item['seen_in']} photo(s) of one walk around the home."]
    if item["where"]:
        lines.append(f"Where it was: {item['where']}.")
    if item["nearby"]:
        lines.append("Other things seen on the same walk: " + ", ".join(item["nearby"]) + ".")
    lines.append("Reply with JSON only.")
    return [{"role": "system", "content": WORDING}, {"role": "user", "content": "\n".join(lines)}]


def parse_wording(text, name):
    """A usable question about `name` from a wording reply, else the usual wording."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    question = " ".join(str(data.get("question", "")).split()) if isinstance(data, dict) else ""
    if not question.endswith("?") or len(question) > MAX_QUESTION or name.lower() not in question.lower():
        return f"Is this a {name}?"
    return question


def parse_reply(text, candidates):
    """Qwen's reply -> {"best", "why", "question"}, or None if it cannot be used.
    `best` must be one of the candidate names; a bad question falls back to the usual wording."""
    names = [n for n, _ in candidates]
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    best = str(data.get("best", "")).strip().strip(".").lower()
    match = next((n for n in names if n.lower() == best), None)
    if match is None:
        return None
    why = " ".join(str(data.get("why", "")).split())[:200]
    question = " ".join(str(data.get("question", "")).split())
    if (not question.endswith("?") or len(question) > MAX_QUESTION
            or match.lower() not in question.lower()):
        question = f"Is this a {match}?"
    return {"best": match, "why": why, "question": question}


def ask(chats, items, main=None, log=print, choose=None):
    """Run every model in `chats` ({label: chat}) on every item. `chat(list of message lists)` returns
    one reply text per list. Returns one dict per item: {"best", "why", "question", "picks": {label: name}}
    from the `main` model (first label if None), or None where the main model gave nothing usable.

    choose=False (the default, CHOOSE): every model's pick is only recorded; "best" is always the guesser's
    first name, and where the main model picked something else it is asked once more, only to word the
    question about the guesser's name."""
    choose = CHOOSE if choose is None else choose
    if not items or not chats:
        return [None] * len(items)
    main = main or next(iter(chats))
    picks = [{} for _ in items]
    out = [None] * len(items)
    for label, chat in chats.items():
        bad = 0
        for start in range(0, len(items), BATCH):
            part = items[start:start + BATCH]
            try:
                replies = chat([messages(it) for it in part])
            except Exception as e:  # a model failing must never stop the morning run
                log(f"Qwen ({label}) failed: {e}")
                replies = [""] * len(part)
            for k, (it, reply) in enumerate(zip(part, replies)):
                got = parse_reply(reply, it["candidates"])
                if got is None:
                    bad += 1
                    continue
                picks[start + k][label] = got["best"]
                if label == main:
                    out[start + k] = got
        if bad:
            log(f"Qwen ({label}): {bad} of {len(items)} replies could not be used; those keep the plain guess.")
    if not choose:
        out = _word_plain(chats[main], items, out, log)
    for o, p in zip(out, picks):
        if o is not None:
            o["picks"] = p
    return [o if o is not None else ({"picks": p} if p else None) for o, p in zip(out, picks)]


def _word_plain(chat, items, out, log):
    """Keep the guesser's first name: reuse the main model's question where it picked that name, else ask
    the main model only for the wording."""
    redo = []
    for i, (it, o) in enumerate(zip(items, out)):
        plain = it["candidates"][0][0]
        if o is not None and o["best"] == plain:
            continue
        out[i] = {"best": plain, "why": "", "question": f"Is this a {plain}?"}
        redo.append(i)
    for start in range(0, len(redo), BATCH):
        part = redo[start:start + BATCH]
        try:
            replies = chat([wording_messages(items[i], out[i]["best"]) for i in part])
        except Exception as e:
            log(f"Qwen wording failed: {e}")
            continue
        for i, reply in zip(part, replies):
            out[i]["question"] = parse_wording(reply, out[i]["best"])
    return out


def short_label(model_name):
    """"clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated" -> "Qwen2.5-1.5B-Instruct-abliterated"."""
    return model_name.rsplit("/", 1)[-1]


def hf_token():
    """The Hugging Face token from the Colab secret HF_TOKEN (needed for a private model), or None."""
    import os
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    return os.environ.get("HF_TOKEN") or None


def qwen_chat(model_name=MAIN_MODEL, token=None, device=None, max_new_tokens=120):
    """Load a Qwen chat model (Colab only). Returns chat(list of message lists) -> list of reply texts.
    Greedy decoding, so the same input gives the same reply."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name, token=token)
    tok.padding_side = "left"  # batched generation needs the padding on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, token=token, torch_dtype=dtype).to(device).eval()

    def chat(conversations):
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        return tok.batch_decode(new, skip_special_tokens=True)

    return chat

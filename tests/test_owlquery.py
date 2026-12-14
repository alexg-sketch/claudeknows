"""Task 29g: OWLv2 "text + examples" queries. A tiny randomly initialised OWLv2 (no
download) and a fake processor stand in for the real model."""
import json

import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")
from transformers import BatchFeature, Owlv2Config, Owlv2ForObjectDetection, Owlv2ImageProcessor  # noqa: E402

from claudeknows import autobox, owlquery  # noqa: E402
from claudeknows.detection_data import DetSample  # noqa: E402


class FakeProcessor:
    """Turns prompts into fixed token ids and images into 64x64 pixel tensors."""

    def __init__(self):
        self.image_processor = Owlv2ImageProcessor()

    def __call__(self, text, images, return_tensors="pt"):
        ids = torch.tensor([[1 + (sum(map(ord, t)) + k * 7) % 97 for k in range(5)] for t in text[0]])
        img = images.convert("RGB").resize((64, 64))
        pv = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64, 3).permute(2, 0, 1)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                             "pixel_values": (pv / 255.0)[None]})

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        return self.image_processor.post_process_object_detection(
            outputs=outputs, threshold=threshold, target_sizes=target_sizes)


@pytest.fixture(scope="module")
def owl():
    torch.manual_seed(0)
    small = dict(hidden_size=32, intermediate_size=37, num_hidden_layers=1, num_attention_heads=4)
    cfg = Owlv2Config(text_config=dict(**small, vocab_size=99, max_position_embeddings=16),
                      vision_config=dict(**small, image_size=64, patch_size=16), projection_dim=32)
    return Owlv2ForObjectDetection(cfg).eval(), FakeProcessor(), "cpu"


def _img(seed, size=(80, 60)):
    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(size[1], size[0], 3, generator=g) * 255).byte().numpy()
    return Image.fromarray(arr)


def _today_detect(model, processor, device):
    """The sentence-only code from before task 29g (copied), to prove 'text' is unchanged."""
    def detect(image, labels, threshold=0.1):
        w, h = image.size
        side = max(w, h)
        texts = [[autobox.PROMPTS[l] for l in labels]]
        inputs = processor(text=texts, images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        res = autobox.post_process(processor, out, threshold, torch.tensor([[side, side]]))[0]
        return [(labels[int(i)], float(s), (max(0, float(b[0]) / w), max(0, float(b[1]) / h),
                                            min(1, float(b[2]) / w), min(1, float(b[3]) / h)))
                for s, i, b in zip(res["scores"], res["labels"], res["boxes"])]
    return detect


def _saved(owl, examples_for=("keys",)):
    model, proc, dev = owl
    g = torch.Generator().manual_seed(3)
    objs = {}
    for c in autobox.OBJECT_NAMES:
        objs[c] = {"t": owlquery.text_embedding(model, proc, dev, c),
                   "v": owlquery.normalise(torch.randn(32, generator=g)) if c in examples_for else None,
                   "examples": [], "tried": []}
    return {"version": 1, "model": "tiny", "mode": "mix", "a": 0.5, "objects": objs}


def test_text_mode_and_a0_reproduce_today(owl):
    labels = list(autobox.OBJECT_NAMES)
    today = _today_detect(*owl)
    for seed in range(3):
        im = _img(seed)
        want = today(im, labels, threshold=0.0)
        assert want  # threshold 0 keeps every patch
        for detect in (autobox.make_detect(*owl), autobox.make_detect(*owl, queries=_saved(owl), mode="text")):
            assert detect(im, labels, threshold=0.0) == want


def test_query_path_with_text_vectors_matches_forward(owl):
    """The class_predictor path (used for mix/examples) gives the forward pass's own logits
    when the query vectors are the text vectors."""
    model, proc, dev = owl
    labels = list(autobox.OBJECT_NAMES)
    out = owlquery.owl_forward(model, proc, dev, _img(1), labels)
    got = owlquery.query_logits(model, out, out.text_embeds[0])
    assert torch.allclose(got, out.logits, atol=1e-5)


def test_mix_changes_only_objects_with_examples(owl):
    model, proc, dev = owl
    labels = list(autobox.OBJECT_NAMES)
    out = owlquery.owl_forward(model, proc, dev, _img(2), labels)
    t = out.text_embeds[0]
    saved = _saved(owl)
    Q = owlquery.query_matrix(t, labels, saved, 0.5)
    k = labels.index("keys")
    for i in range(3):
        if i == k:
            assert not torch.allclose(Q[i], owlquery.normalise(t[i]))
        else:
            assert torch.allclose(Q[i], owlquery.normalise(t[i]), atol=1e-6)
    assert owlquery.query_matrix(t, labels, _saved(owl, ()), 0.5) is None  # nobody has examples
    assert owlquery.query_matrix(t, labels, saved, 0.0) is None
    mixed = autobox.make_detect(*owl, queries=saved, mode="examples")(_img(2), labels, threshold=0.0)
    assert mixed != autobox.make_detect(*owl)(_img(2), labels, threshold=0.0)


def test_combine_formula():
    t, v = torch.tensor([3.0, 4.0]), torch.tensor([0.0, 1.0])
    assert torch.allclose(owlquery.combine(t, v, 0.0), torch.tensor([0.6, 0.8]))
    assert torch.allclose(owlquery.combine(t, v, 1.0), v)
    want = torch.tensor([0.3, 0.9]) / torch.tensor([0.3, 0.9]).norm()
    assert torch.allclose(owlquery.combine(t, v, 0.5), want)


def _cxcywh(x0, y0, x1, y1):
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def test_picker_takes_the_outlier_among_good_overlaps():
    target = (0.2, 0.2, 0.6, 0.6)
    boxes = torch.tensor([
        _cxcywh(0.2, 0.2, 0.6, 0.6),        # IoU 1.0, embedding = the mean -> "background"
        _cxcywh(0.2, 0.2, 0.6, 0.54),       # IoU 0.85: the outlier -> picked
        _cxcywh(0.2, 0.2, 0.6, 0.45),       # IoU 0.625 < 0.8 x best: never picked
        _cxcywh(0.7, 0.7, 0.9, 0.9),        # no overlap (highest "score" if one looked at it)
    ])
    # mean of all rows == row 0 (the IoU-1.0 patch); row 2 is least like the mean overall but
    # its overlap is below 0.8 x best, row 3 does not overlap at all
    raw = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [-5.0, 0.0], [9.0, 0.0]])
    assert torch.allclose(raw.mean(0), raw[0])
    idx, best = owlquery.pick_patch(boxes, raw, target)
    assert idx == 1 and best == pytest.approx(1.0)


def test_picker_skips_weak_overlap():
    boxes = torch.tensor([_cxcywh(0.0, 0.0, 0.3, 0.3)])
    idx, best = owlquery.pick_patch(boxes, torch.randn(1, 4), (0.0, 0.0, 0.6, 0.6))
    assert idx is None and best == pytest.approx(0.25)


def test_to_square():
    assert owlquery.to_square((0.5, 0.5, 1.0, 1.0), 200, 100) == (0.5, 0.25, 1.0, 0.5)


def _walk(tmp_path, n=4, label="keys"):
    from claudeknows.selflabel import LABELS_FILE
    d = tmp_path / "walks" / "walk1"
    d.mkdir(parents=True)
    labels = {}
    for i in range(n):
        name = f"f{i}.jpg"
        _img(10 + i).save(d / name)
        labels[name] = {"status": "train", "open": [], "answered": [], "boxes": [
            {"label": label, "box": [0.1, 0.1, 0.9, 0.9], "score": 0.4, "by": "alex"},
            {"label": "shoes", "box": [0.0, 0.0, 0.2, 0.2], "score": 0.9, "by": "agreed"}]}
    (d / LABELS_FILE).write_text(json.dumps(labels))
    return tmp_path / "walks"


def _fake_embed(image, label, box):
    """Deterministic 'embedding' from the photo; boxes starting at 0.5 count as weak overlaps."""
    if box[0] >= 0.5:
        return None, 0.3
    v = torch.tensor([float(sum(image.resize((2, 2)).convert("L").getdata())), 1.0, float(len(label))])
    return owlquery.normalise(v), 0.9


def _text(label):
    return owlquery.normalise(torch.tensor([1.0, float(len(label)), 0.0]))


def test_walk_examples_only_alex_boxes_and_never_gold(tmp_path):
    from claudeknows.gold import file_hash
    root = _walk(tmp_path)
    ex = owlquery.walk_examples(root)
    assert len(ex) == 4 and {e["label"] for e in ex} == {"keys"} and {e["by"] for e in ex} == {"alex"}
    gold_one = {"images": [{"sha256": file_hash(root / "walk1" / "f0.jpg"), "source": "x", "group": "y"}]}
    assert len(owlquery.walk_examples(root, gold_one)) == 3
    gold_walk = {"images": [{"sha256": "0", "source": "walk", "group": "walk1"}]}
    assert owlquery.walk_examples(root, gold_walk) == []


def test_web_examples_train_only_bottles_and_shoes(tmp_path):
    from claudeknows.gold import file_hash
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        _img(i).save(p)
        paths.append(p)
    samples = [DetSample(paths[0], 0, "web", "a", "water_bottle", (("water_bottle", (0, 0, 1, 1)),), "openimages"),
               DetSample(paths[1], 2, "web", "b", "shoes", (("shoes", (0, 0, 1, 1)), ("keys", (0, 0, .5, .5))), "openimages"),
               DetSample(paths[2], 1, "web", "c", "keys", (("keys", (0, 0, 1, 1)),), "owlv2")]
    ex = owlquery.web_examples(samples)
    assert [(e["label"], e["path"]) for e in ex] == [("water_bottle", str(paths[0])), ("shoes", str(paths[1]))]
    gold = {"images": [{"sha256": file_hash(paths[0]), "source": "x", "group": "y"}]}
    assert [e["label"] for e in owlquery.web_examples(samples, gold)] == ["shoes"]


def test_build_seeded_min_examples_skips_and_reload(tmp_path):
    root = _walk(tmp_path, n=6)
    cands = owlquery.walk_examples(root)
    # two weak examples for water_bottle: skipped, so it stays text-only
    cands += [{**cands[0], "label": "water_bottle", "box": [0.5, 0.5, 0.9, 0.9]},
              {**cands[1], "label": "water_bottle", "box": [0.6, 0.5, 0.9, 0.9]}]
    logs = []
    a = owlquery.build_queries(cands, _fake_embed, _text, "mix", "m", seed=1, max_examples=4, log=logs.append)
    b = owlquery.build_queries(cands, _fake_embed, _text, "mix", "m", seed=1, max_examples=4, log=lambda *_: None)
    assert torch.equal(a["objects"]["keys"]["v"], b["objects"]["keys"]["v"])
    assert [e["path"] for e in a["objects"]["keys"]["examples"]] == [e["path"] for e in b["objects"]["keys"]["examples"]]
    assert len(a["objects"]["keys"]["examples"]) == 4 and a["objects"]["keys"]["v"] is not None
    wb = a["objects"]["water_bottle"]
    assert wb["v"] is None and wb["skipped"] == 2 and wb["examples"] == []
    assert a["objects"]["shoes"]["v"] is None
    assert any("water_bottle" in l and "text-only" in l for l in logs)
    two = owlquery.build_queries(cands[:2], _fake_embed, _text, "mix", "m", log=lambda *_: None)
    assert two["objects"]["keys"]["v"] is None  # fewer than 3 -> text-only

    path = tmp_path / "models" / owlquery.QUERY_FILE
    calls = []

    def counting(im, label, box):
        calls.append(label)
        return _fake_embed(im, label, box)

    s1 = owlquery.prepare_queries(path, cands, counting, _text, "mix", "m", log=lambda *_: None)
    n = len(calls)
    s2 = owlquery.prepare_queries(path, cands, counting, _text, "mix", "m", log=lambda *_: None)
    assert len(calls) == n and s2["version"] == 1  # nothing new: not rebuilt
    assert torch.equal(s1["objects"]["keys"]["v"], s2["objects"]["keys"]["v"])
    # a new "yes" box while keys has < 20 examples -> rebuilt as version 2
    extra = _walk(tmp_path / "more", n=1)
    s3 = owlquery.prepare_queries(path, cands + owlquery.walk_examples(extra), counting, _text, "mix", "m",
                                  log=lambda *_: None)
    assert s3["version"] == 2 and len(s3["objects"]["keys"]["examples"]) == 7
    assert "keys: 7 examples" in owlquery.summary_line(s3, "mix")
    assert owlquery.summary_line(s3, "text").startswith("OWLv2 mode: text")
    assert owlquery.query_id(None, "text") is None and owlquery.query_id(s3, "mix") == "mix-v2"


def test_embed_example_on_tiny_model(owl):
    model, proc, dev = owl
    emb, best = owlquery.embed_example(model, proc, dev, _img(5), "keys", (0.0, 0.0, 1.0, 1.0))
    assert best >= 0.0
    if emb is not None:
        assert emb.shape == (32,) and float(emb.norm()) == pytest.approx(1.0, abs=1e-5)


def test_compare_modes_and_lines(tmp_path):
    p = tmp_path / "a.jpg"
    _img(0).save(p)
    samples = [DetSample(p, 0, "web", "a", "keys", (("keys", (0.1, 0.1, 0.5, 0.5)),), "openimages")] * 6

    def detect_modes(image):
        return {"text": [("keys", 0.35, (0.6, 0.6, 0.9, 0.9))],
                "mix": [("keys", 0.35, (0.1, 0.1, 0.5, 0.5))],
                "examples": []}

    res = owlquery.compare_modes(samples, detect_modes, cutoffs=(0.2, 0.4))
    assert res["mix"][0.2]["keys"] == [6, 6, 6] and res["text"][0.2]["keys"] == [0, 6, 6]
    assert res["mix"][0.4]["keys"] == [0, 0, 6]
    lines = owlquery.compare_lines(res, "test photos")
    assert any("keys, mix" in l for l in lines)
    assert any("suggestion" in l and "'mix'" in l for l in lines)
    assert any("water_bottle: too few" in l for l in lines)


def test_loop_summary_shows_owl_line(tmp_path):
    from claudeknows import loop

    def label_fn(d):
        return {}
    label_fn.owl_line = "OWLv2 queries version 3, mode mix (keys: 7 examples)"
    out = loop.run_loop(tmp_path / "none", tmp_path / "models", label_fn=label_fn,
                        import_fn=lambda *a: [], log=lambda *_: None)
    assert label_fn.owl_line in out["summary"]


def test_labeller_cache_key_includes_queries(tmp_path):
    from claudeknows import drift
    manifest = {"images": [{"sha256": "abc", "path": "own/keys/a.jpg"}]}
    runs = []

    def make():
        runs.append(1)
        return (lambda im: [], lambda im, labels: [], lambda l: 0.5)

    for extra in (None, None, "mix-v1", "mix-v1", "mix-v2"):
        drift.run_labeller_check(tmp_path, manifest, [], "det1", make, extra_id=extra, log=lambda *_: None)
    assert len(runs) == 3


def test_autobox_cli_needs_queries_for_mix(tmp_path):
    with pytest.raises(SystemExit, match="needs --queries"):
        autobox.main(["run", str(tmp_path), "--owl-mode", "mix"])


def test_validation_downloader_uses_validation_urls(tmp_path, monkeypatch):
    seen = {}

    def fake_find(cap, objects, labels_url, boxes_url, **kw):
        seen["urls"] = (labels_url, boxes_url)
        return {"water_bottle": {"v1": [(0.1, 0.5, 0.1, 0.5)]}, "shoes": {}}

    def fake_download(name, cands, d, cap, image_url, opener, log):
        seen.setdefault("img", image_url)
        d.mkdir(parents=True, exist_ok=True)
        if cands:
            _img(0).save(d / "v1.jpg")
            (d / "boxes.json").write_text(json.dumps({"v1.jpg": {"by": "openimages", "boxes": [
                {"label": name, "box": [0.1, 0.1, 0.5, 0.5]}]}}))
        return list(cands)

    from claudeknows import detection_data, openimages
    monkeypatch.setattr(openimages, "find_candidates", fake_find)
    monkeypatch.setattr(detection_data, "download_object", fake_download)
    samples = owlquery.download_validation(tmp_path / "val", cap=2, log=lambda *_: None)
    assert all("val" in u for u in seen["urls"]) and "/validation/" in seen["img"]
    assert len(samples) == 1 and samples[0].boxes == (("water_bottle", (0.1, 0.1, 0.5, 0.5)),)



def test_gold_table_gets_mode_rows_and_cache_keeps_them(tmp_path):
    from claudeknows import drift
    manifest = {"images": [{"sha256": "abc", "path": "own/keys/a.jpg"}]}
    make = lambda: (lambda im: [], lambda im, labels: [], lambda l: 0.5)  # noqa: E731
    res = {m: {0.3: {"keys": [5, 6, 8]}} for m in ("text", "mix", "examples")}
    calls = []

    def modes_fn(samps):
        calls.append(1)
        return res

    first = drift.run_labeller_check(tmp_path, manifest, [], "d", make, extra_id="mix-v1",
                                     modes_fn=modes_fn, log=lambda *_: None)
    again = drift.run_labeller_check(tmp_path, manifest, [], "d", make, extra_id="mix-v1",
                                     modes_fn=modes_fn, log=lambda *_: None)
    assert len(calls) == 1 and first == again
    assert any(l.startswith("  keys, mix: 0.3:") for l in first)
    assert any("drawn by OWLv2 in 'text' mode" in l for l in first)


def test_modes_detect_one_pass_all_modes(owl):
    det = autobox.modes_detect(*owl, _saved(owl), threshold=0.0)
    out = det(_img(4))
    assert set(out) == set(owlquery.MODES)
    assert out["text"] == autobox.make_detect(*owl)(_img(4), list(autobox.OBJECT_NAMES), threshold=0.0)

"""rcdl.llm.wevisone: task prompts and the structured reply parser (numpy only)."""
import importlib.util
import os
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "rcdl_llm_wevisone", ROOT / "python" / "rcdl" / "llm" / "wevisone.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


wv = _load()


def test_prompts_follow_the_checkpoint_family():
    assert wv.build_prompt("detection", ["person", "car"]) == (
        "Locate all the instances that match the following description: person. car."
    )
    assert wv.build_prompt("referring", "the man in red, left") == (
        "Locate the instances that match the following description: the man in red, left."
    )
    assert wv.build_prompt("point", "person") == "point to: person"
    assert wv.build_prompt("count_box", "cars") == "How many cars in the image? Please count them with boxes."
    assert wv.build_prompt("count_point", "cars") == "How many cars in the image?"
    assert wv.build_prompt("ocr") == "detect all the word in the box format"
    assert wv.build_prompt("ocr_grounding", "EXIT") == "Locate the following text in the image: EXIT"
    assert wv.build_prompt("matting", "person").startswith(
        "Locate the instances that match the following description and provide the alpha mattes: person."
    )
    assert wv.build_prompt("visual_prompt", reference_boxes=[[10, 20, 210, 420]], image_size=(1000, 1000)) == (
        "Locate all similar objects in the image based on the reference boxes: "
        "<ref>object 1</ref><box><10><20><210><420></box>"
    )
    assert wv.build_prompt("detection", "cat\ndog") == (
        "Locate all the instances that match the following description: cat. dog."
    )
    assert wv.build_prompt("freeform", "What is in the picture?") == "What is in the picture?"


def test_image_prefix_end_covers_the_image_rows():
    assert wv._image_prefix_end([1, 2, 3]) == 0
    assert wv._image_prefix_end([1, -5, -5, -5, 4, 5]) == 4
    assert wv._image_prefix_end([1, -5, -5, 4, -6, -6, -6, 7]) == 7
    assert wv._image_prefix_end([-7, -7]) == 2


def test_explicit_none_body_is_an_empty_answer_without_a_warning():
    r = wv.parse_result("<ref>person</ref><box>none</box>", "detection", width=640, height=425)
    assert not r.rejected and r.objects == [] and r.obj_boxes == []
    assert r.warnings == []
    r2 = wv.parse_result("<ref>person</ref><point>none</point>", "count_point")
    assert r2.warnings == []
    r3 = wv.parse_result("<ref>person</ref><box>garbage</box>", "detection")
    assert r3.warnings == ["reply produced no parseable box / point"]


def test_unknown_task_is_rejected():
    try:
        wv.build_prompt("nonsense", "x")
    except ValueError as exc:
        assert "unknown task" in str(exc)
    else:
        raise AssertionError("unknown task should raise")


def test_detection_parses_boxes_and_points():
    result = wv.parse_result(
        "<ref>person</ref><box><100><200><300><400></box>,"
        "<ref>car</ref><box><500><10><700><90></box><|im_end|>",
        "detection", width=1000, height=500,
    )
    assert not result.rejected and not result.empty
    assert [o.label for o in result.objects] == ["person", "car"]
    assert result.objects[0].normalized == [0.1, 0.2, 0.3, 0.4]
    assert result.objects[0].coords == [100.0, 100.0, 300.0, 200.0]
    assert result.objects[1].coords == [500.0, 5.0, 700.0, 45.0]
    assert [o.kind for o in result.objects] == ["box", "box"]

    pr = wv.parse_result("<ref>person</ref><point><120><300></point>", "point", width=1000, height=500)
    assert pr.objects[0].kind == "point" and pr.objects[0].coords == [120.0, 150.0]


def test_polygons_stay_flat_pixel_lists():
    r = wv.parse_result(
        "<ref>roof</ref><polygon><100><100><500><100><500><400><100><400></polygon>",
        "referring", width=1000, height=500,
    )
    assert len(r.objects) == 1
    o = r.objects[0]
    assert o.kind == "polygon" and o.label == "roof"
    assert o.normalized == [0.1, 0.1, 0.5, 0.1, 0.5, 0.4, 0.1, 0.4]
    assert o.coords == [100.0, 50.0, 500.0, 50.0, 500.0, 200.0, 100.0, 200.0]

    # two polygons in one tag, comma separated
    r2 = wv.parse_result(
        "<ref>sign</ref><polygon><0><0><100><0><100><100>,<200><200><300><200><300><300></polygon>",
        "referring", width=100, height=100,
    )
    assert [len(o.normalized) for o in r2.objects] == [6, 6]
    # fewer than three vertices is not a polygon
    r3 = wv.parse_result("<ref>sign</ref><polygon><0><0><100><100></polygon>", "referring")
    assert r3.objects == []


def test_point_tasks_accept_bare_shapes():
    r = wv.parse_result("<point><250><500></point><point><750><500></point>", "count_point",
                        width=1000, height=1000)
    assert [o.coords for o in r.objects] == [[250.0, 500.0], [750.0, 500.0]]
    assert all(o.label == "object" for o in r.objects)
    assert r.count() == 2
    # other tasks still require the <ref> block
    r2 = wv.parse_result("<box><100><100><500><500></box>", "detection", width=1000, height=1000)
    assert r2.objects == [] and r2.warnings


def test_none_is_a_rejection_and_an_empty_reply_is_too():
    for text in ("None", " none ", "", "<|im_end|>"):
        r = wv.parse_result(text, "detection")
        assert r.rejected and not r.objects


def test_obj_boxes_for_the_pixel_branch():
    text = "<ref>person</ref><box><100><200><300><400><OBJ></box>,<ref>car</ref><box><500><10><700><90><OBJ></box>"
    boxes, raw = wv.parse_obj_boxes(text)
    assert len(boxes) == 2
    assert boxes[0] == [0.1, 0.2, 0.3, 0.4]
    assert boxes[1] == [0.5, 0.01, 0.7, 0.09]
    assert raw[1] == [500, 10, 700, 90]

    # the box before each <OBJ> is the last four coordinate tokens, even with stray tokens
    boxes2, raw2 = wv.parse_obj_boxes("<box><1><2><300><400><500><600><OBJ></box>")
    assert boxes2 == [[0.3, 0.4, 0.5, 0.6]] and raw2 == [[300, 400, 500, 600]]
    assert wv.parse_obj_boxes("<box><100><200><300><400></box>") == ([], [])


def test_malformed_or_truncated_output_never_raises():
    r = wv.parse_result("<ref>person</ref><box><100><200><300>", "detection", width=1000, height=1000)
    assert not r.rejected and r.objects == []
    assert any("box" in w for w in r.warnings)
    r2 = wv.parse_result("no parseable annotations", "detection")
    assert not r2.rejected and r2.objects == [] and r2.warnings
    r3 = wv.parse_result("<box><2000><10><300><400></box>", "detection")
    assert r3.objects == []
    r4 = wv.parse_result("<ref>person</ref><box><300><400><100><200></box>", "detection")
    assert r4.objects == []   # x2 < x1 and y2 < y1
    r5 = wv.parse_result("<ref>person</ref><box><10><10><20><20><OBJ></box>", "detection")
    assert r5.obj_boxes == [[0.01, 0.01, 0.02, 0.02]] and r5.objects[0].has_obj


def test_run_sends_a_chat_part_and_parses_the_reply():
    seen = {}

    class FakeModel:
        def __init__(self):
            self.width = 640
            self.height = 480

        def chat(self, messages, **kwargs):
            seen["messages"] = messages
            seen["kwargs"] = kwargs
            return "<ref>person</ref><box><50><60><250><300></box>"

    from PIL import Image
    img = Image.new("RGB", (640, 480))
    result = wv.run(FakeModel(), img, task="detection", query="person", max_new_tokens=99)
    assert result.objects[0].coords == pytest.approx([32.0, 28.8, 160.0, 144.0])
    assert seen["messages"][0] == {"role": "system", "content": "You are a helpful assistant."}
    assert seen["messages"][1]["role"] == "user"
    assert seen["messages"][1]["content"][0]["type"] == "image"
    assert seen["messages"][1]["content"][1]["text"] == (
        "Locate all the instances that match the following description: person."
    )
    assert seen["kwargs"]["max_new_tokens"] == 99
    assert seen["kwargs"]["repetition_penalty"] == 1.05
    assert seen["kwargs"]["top_k"] == 50 and seen["kwargs"]["top_p"] == 0.95


def test_image_size_reads_a_path_like(tmp_path):
    from PIL import Image
    p = tmp_path / "scene.png"
    Image.new("RGB", (40, 30)).save(p)
    assert wv._image_size(p, 0, 0) == (40, 30)
    assert wv._image_size(str(p), 0, 0) == (40, 30)
    assert wv._image_size(None, 12, 34) == (12, 34)


def test_result_dict_and_cli_emit_json(monkeypatch, capsys):
    result = wv.parse_result("<ref>person</ref><box><0><0><500><1000></box>", "detection", width=1000, height=1000)
    d = wv._result_to_dict(result)
    assert d["objects"][0]["kind"] == "box" and d["count"] == 1

    calls = {}

    def fake_run(model, image, **kw):
        calls["model"] = model
        calls["image"] = image
        calls.update(kw)
        return wv.parse_result("None", kw["task"])

    monkeypatch.setattr(wv, "run", fake_run)
    rc = wv.main(["--model", "m", "--image", "x.jpg", "--task", "detection", "--query", "person"])
    assert rc == 0
    assert calls["model"] == "m" and calls["image"] == "x.jpg" and calls["task"] == "detection"
    out = capsys.readouterr().out
    assert '"rejected": true' in out and '"response": "None"' in out


def test_cli_forwards_npu_load_options(monkeypatch, capsys):
    calls = {}

    def fake_run(model, image, **kw):
        calls.update(kw)
        return wv.parse_result("None", kw["task"])

    monkeypatch.setattr(wv, "run", fake_run)
    rc = wv.main(["--model", "m", "--image", "x.jpg", "--task", "detection",
                  "--address-space-split", "4", "--npu-core", "2", "--vision-core", "1"])
    assert rc == 0
    assert calls["address_space_split"] == 4
    assert calls["npu_core"] == 2
    assert calls["vision_core"] == 1


def test_cli_max_new_tokens_defaults_to_the_reference_engines_4096(monkeypatch, capsys):
    import inspect
    default = inspect.signature(wv.run).parameters["max_new_tokens"].default
    calls = {}
    def fake_run(model, image, **kw):
        calls.update(kw)
        return wv.parse_result("None", kw["task"])

    monkeypatch.setattr(wv, "run", fake_run)
    assert wv.main(["--model", "m", "--image", "x.jpg", "--task", "detection"]) == 0
    assert calls["max_new_tokens"] == 4096
    assert default == 4096


def test_wevisone_tokenizer_keeps_the_task_tokens_whole():
    """The structured syntax must survive the checkpoint tokenizer as single tokens.

    The released WeVisOne tokenizer adds ``<ref>``, ``<box>``, ``<OBJ>`` and the ``<0>``..``<1000>``
    coordinate tokens, which is what lets a raw prompt and a generated reply carry boxes in one
    token each.  This only runs where the checkpoint is present, so it skips cleanly elsewhere.
    """
    path = os.environ.get("RCDL_WEVISONE_TOKENIZER")
    if not path or not os.path.isfile(path):
        pytest.skip("no WeVisOne tokenizer: set RCDL_WEVISONE_TOKENIZER")
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer.from_file(path)
    if not hasattr(tok, "encode"):
        tok = tok.compile()

    def enc(text):
        out = tok.encode(text, add_special_tokens=False)
        return list(out.ids if hasattr(out, "ids") else out)

    for token in ("<ref>", "</ref>", "<box>", "</box>", "<point>", "</point>", "<polygon>",
                  "</polygon>", "<OBJ>", "<0>", "<100>", "<1000>"):
        assert len(enc(token)) == 1, f"{token} split into {enc(token)}"

    prompt = wv.build_prompt("visual_prompt", reference_boxes=[[10, 20, 100, 200]], image_size=(1000, 1000))
    ids = enc(prompt)
    assert tok.decode(ids).count("<ref>") == 1 and tok.decode(ids).count("<box>") == 1

    reply = ("<ref>person</ref><box><100><200><300><400><OBJ></box>,"
             "<ref>car</ref><box><500><10><700><90></box>")
    assert tok.decode(enc(reply)) == reply


def test_mask_helpers_sigmoid_and_bilinear_resize():
    import numpy as np
    z = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0], np.float32)
    s = wv._sigmoid(z)
    assert np.all(np.isfinite(s)) and s[0] == 0.0 and s[-1] == 1.0
    assert abs(float(s[2]) - 0.5) < 1e-6
    assert abs(float(s[1]) - 1 / (1 + np.e)) < 1e-5
    # identity and constant maps come back unchanged; a checkerboard's mean is preserved
    a = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    assert np.array_equal(wv._resize_bilinear(a, 2, 3), a)
    c = np.full((1, 4, 4), 0.25, np.float32)
    out = wv._resize_bilinear(c, 9, 7)
    assert out.shape == (1,9,7) and np.allclose(out, 0.25)
    # matches torch's bilinear align_corners=False where torch is available
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    src = rng.random((2, 8, 10), dtype=np.float32)
    ref = torch.nn.functional.interpolate(torch.from_numpy(src)[None], size=(13, 17), mode="bilinear",
                                          align_corners=False)[0].numpy()
    assert np.allclose(wv._resize_bilinear(src, 13, 17), ref, atol=1e-6)


def _fake_mask_model(*, with_premerge=True, reply=None, hidden=None, logits=None):
    import types
    import numpy as np
    calls = {}
    reply_id = 152678 if reply is None else reply
    hidden = np.arange(2048, dtype=np.float32) if hidden is None else hidden
    logits = np.zeros((8, 5, 6), np.float32) if logits is None else logits
    seen_inputs = {}

    class FakeEngine:
        def infer(self, inputs):
            seen_inputs["inputs"] = [np.asarray(a) for a in inputs]
            seen_inputs.setdefault("calls", []).append(seen_inputs["inputs"])
            return [logits]

    dec = wv.MaskDecoder("m", {"file": "mask_coarse.rnpu", "image_size": 1024, "grid": 2, "queries": 8,
                               "layers": 4, "patch": 16, "obj_token": 152678,
                               "premerge_layers": [5, 11, 17, 23]})
    dec._engine = FakeEngine()

    class FakeModel:
        path = "m"
        manifest = {"mask": {"file": "mask_coarse.rnpu", "image_size": 1024, "grid": 2, "queries": 8,
                             "layers": 4, "patch": 16, "obj_token": 152678,
                             "premerge_layers": [5, 11, 17, 23]}}
        _wv_mask = dec
        _wv_mask_path = "m"

        def __init__(self):
            self._premerge = {}

        def chat_ids(self, messages):
            calls["messages"] = messages
            return [-7, -7, 1, 2]

        def system_length(self, messages, ids):
            return 0

        def turn_length(self, messages, ids):
            return 0

        def generate_ids(self, ids, *, max_new_tokens=1, capture_hidden=None, **kw):
            calls["capture"] = list(capture_hidden or [])
            calls["kw"] = kw
            if with_premerge:
                self._premerge[-7] = np.zeros((4, 8, 2, 2), np.float32)
            self.last_hidden_captures = [(reply_id, hidden)]
            for t in ([3, reply_id, 4] if reply_id in (capture_hidden or []) else [3, 4]):
                yield t

        def chat(self, messages, **kw):
            raise AssertionError('the mask path generates ids, not chat')

        def decode(self, out):
            return ("<ref>person</ref><box><100><200><500><600><OBJ></box>" if reply is None
                    else "<ref>person</ref><box><100><200><500><600></box>")

        chat_format = types.SimpleNamespace(parse_reply=lambda text, **kw: {"content": text})

    return FakeModel(), seen_inputs, calls



def test_capture_hidden_takes_the_last_layer_output_before_the_final_norm():
    """A mask decoder reads the last decoder layer's residual stream (pre final norm), not
    last_hidden() (the final norm's output): generate_ids(capture_hidden=...) keeps the former."""
    try:
        from rcdl.llm import Model
    except Exception as exc:  # the compiled extension is absent on a plain host checkout
        pytest.skip(f"rcdl.llm extension not available: {exc}")

    class Inner:
        speculative = False

        def __init__(self):
            self.on = False
            self.calls = []

        def capture_layers(self, on):
            self.calls.append(bool(on))
            self.on = bool(on)

        def layer_outputs(self):
            # [layers, tokens fed, hidden]: after layer 0 and after layer 1 (the last layer)
            return np.arange(2 * 1 * 3, dtype=np.float32).reshape(2, 1, 3) + 10.0

        def feed_sample(self, ids, sampler):
            return 9

    m = object.__new__(Model)
    m._m = Inner()
    m._ctx = []
    m.last_hidden_captures = []
    out = list(Model._decode(m, 5, None, set(), 2, None, -1, capture={5}))
    assert out == [5, 9]
    assert m._m.calls == [True, False] and not m._m.on
    assert len(m.last_hidden_captures) == 1
    token, hidden = m.last_hidden_captures[0]
    assert token == 5 and hidden.dtype == np.float32
    assert np.array_equal(hidden, np.array([13.0, 14.0, 15.0], np.float32))  # layers[-1, 0]

def test_unrotate_hidden_undoes_the_converter_hadamard_signs():
    fwht = wv.fwht
    n = 2048
    manifest = {"config": {"quant": {"rotation": True, "residual_blocks": [1, n], "seed": 0}}}
    rng = np.random.default_rng(0)
    s0 = rng.integers(0, 2, n) * 2 - 1
    x = np.random.default_rng(7).standard_normal(n).astype(np.float32)
    rotated = (fwht(x.astype(np.float64) * s0) / np.sqrt(n)).astype(np.float32)
    assert np.allclose(wv._unrotate_hidden(rotated, manifest), x, atol=2e-5)
    assert np.array_equal(wv._unrotate_hidden(x, {}), x)
    with pytest.raises(ValueError):
        wv._unrotate_hidden(x, {"config": {"quant": {"rotation": True, "residual_blocks": [2, n]}}})


def test_mask_decoder_decode_pads_queries_and_returns_probabilities():
    import numpy as np
    m, seen, calls = _fake_mask_model()
    from PIL import Image
    img = Image.new("RGB", (64, 32), (10, 20, 30))
    boxes = [[0.1, 0.2, 0.5, 0.6], [0.0, 0.0, 1.0, 1.0]]
    t_seg = [np.ones(2048, np.float32), np.zeros(2048, np.float32)]
    dec = wv.MaskDecoder("m", {"file": "m.rnpu", "grid": 2, "image_size": 1024, "queries": 8,
                               "layers": 4, "obj_token": 152678})
    dec._engine = m._wv_mask._engine
    pre = np.zeros((4, 8, 2, 2), np.float32)
    masks = dec.decode(img, boxes, t_seg, pre)
    assert len(masks) == 2 and masks[0].shape == (32, 64) and masks[0].dtype == np.float32
    inp = seen["inputs"]
    assert len(inp) == 7
    assert inp[0].shape == (1, 3, 1024, 1024) and inp[0][0, 0].max() <= 1.0  # NCHW, /255
    assert inp[1].shape == (1, 8, 2, 2) and inp[4].shape == (1, 8, 2, 2)
    assert inp[5].shape == (8, 2048) and np.all(inp[5][2:] == 0) and inp[5][0].min() == 1.0
    assert inp[6].shape == (8, 4) and np.allclose(inp[6][0], boxes[0]) and np.all(inp[6][2:] == 0)
    # zeros -> sigmoid 0.5 everywhere
    assert np.allclose(masks[0], 0.5)
    # more boxes than the decoder's 8 queries are decoded in chunked calls, in order
    assert len(seen.get("calls", [])) == 1
    boxes10 = boxes * 5
    t10 = (t_seg * 5)
    masks10 = dec.decode(img, boxes10, t10, pre)
    assert len(masks10) == 10 and all(m.shape == (32, 64) for m in masks10)
    assert len(seen["calls"]) == 3   # the 2-box call, then 8 + 2
    assert np.allclose(seen["calls"][2][5][0], t10[8]) and np.allclose(seen["calls"][2][6][0], boxes10[8])


def test_run_segmentation_decodes_masks_when_attached():
    import numpy as np
    m, seen, calls = _fake_mask_model()
    from PIL import Image
    img = Image.new("RGB", (640, 480))
    r = wv.run(m, img, task="segmentation", query="person", max_new_tokens=32)
    assert r.obj_boxes == [[0.1, 0.2, 0.5, 0.6]]
    assert len(r.masks) == 1 and r.masks[0].shape == (480, 640)
    assert calls["capture"] == [152678]
    part = calls["messages"][1]["content"][0]["image"]
    assert part.shape == (wv._mask_decoder(m).side,) * 2 + (3,)  # VLM sees the decoder's square grid
    assert seen["inputs"][0].shape == (1, 3, 1024, 1024)


def test_run_segmentation_without_decoder_or_premerge():
    import numpy as np
    m, seen, calls = _fake_mask_model(with_premerge=False)
    from PIL import Image
    img = Image.new("RGB", (40, 30))
    r = wv.run(m, img, task="matting", query="person")
    assert r.masks == [] and r.obj_boxes == [[0.1, 0.2, 0.5, 0.6]]
    assert any("pre-merge" in w for w in r.warnings)
    # a model without a mask decoder keeps the plain chat path
    class Plain:
        width, height = 30, 40

        def chat(self, messages, **kw):
            return "<ref>person</ref><box><100><200><500><600><OBJ></box>"

    r2 = wv.run(Plain(), img, task="segmentation", query="person")
    assert r2.masks == [] and r2.obj_boxes == [[0.1, 0.2, 0.5, 0.6]]


def test_attach_mask_records_manifest_and_needs_premerge(tmp_path):
    import hashlib
    import json
    import shutil
    rnpu = tmp_path / "mask_coarse.rnpu"
    rnpu.write_bytes(b"fake-rnpu-bytes")
    model = tmp_path / "model"
    model.mkdir()
    manifest = {"tokenizer": {"special": {"<OBJ>": 152678}},
                "vision": {"kind": "qwen3_vl", "deepstack": 3}}
    (model / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="pre-merge"):
        wv.attach_mask(str(model), str(rnpu))
    manifest["vision"].update({"premerge": 4, "premerge_layers": [5, 11, 17, 23]})
    (model / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    spec = wv.attach_mask(str(model), str(rnpu))
    assert spec["file"] == "mask_coarse.rnpu" and spec["grid"] == 28 and spec["obj_token"] == 152678
    assert spec["premerge_layers"] == [5, 11, 17, 23]
    saved = json.loads((model / "model.json").read_text(encoding="utf-8"))
    assert saved["mask"] == spec
    assert saved["files"]["mask_coarse.rnpu"] == hashlib.sha256(b"fake-rnpu-bytes").hexdigest()
    assert (model / "mask_coarse.rnpu").read_bytes() == b"fake-rnpu-bytes"
    # no <OBJ> token: not a WeVisOne-VL model
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "model.json").write_text(json.dumps({"tokenizer": {"special": {}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="OBJ"):
        wv.attach_mask(str(bad), str(rnpu))


def test_cli_batch_reuses_one_model_and_writes_jsonl(tmp_path, monkeypatch, capsys):
    import json

    for name in ("b.jpg", "a.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    loads, calls, model = [], [], object()

    def fake_load(path, **kw):
        loads.append((path, kw))
        return model

    def fake_run(m, image, **kw):
        calls.append((m, image))
        return wv.parse_result("None", kw["task"])

    monkeypatch.setattr(wv, "_load_model", fake_load)
    monkeypatch.setattr(wv, "run", fake_run)
    rc = wv.main(["--model", "m", "--batch", str(tmp_path), "--task", "detection",
                  "--address-space-split", "2", "--npu-core", "1", "--vision-core", "0"])
    assert rc == 0
    assert len(loads) == 1 and loads[0][0] == "m"      # one load for the whole directory
    assert loads[0][1]["address_space_split"] == 2 and loads[0][1]["npu_core"] == 1
    assert loads[0][1]["vision_core"] == 0
    assert [os.path.basename(p) for _, p in calls] == ["a.png", "b.jpg"]
    assert all(m is model for m, _ in calls)            # the loaded model is reused
    lines = [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]
    assert [r["image"] for r in lines] == ["a.png", "b.jpg"]
    with pytest.raises(SystemExit):
        wv.main(["--model", "m", "--image", "x.jpg", "--batch", str(tmp_path)])


def test_model_forwards_vision_core_to_open_vision(tmp_path, monkeypatch):
    """vision_core chooses the NPU core for the vision encoder independently of the LLM."""
    import json
    import sys
    import types

    pkg = types.ModuleType("rcdl")
    pkg.__path__ = [str(ROOT / "python" / "rcdl")]
    monkeypatch.setitem(sys.modules, "rcdl", pkg)
    sys.modules.pop("rcdl.llm", None)
    try:
        import rcdl.llm as llm
        from rcdl.llm import vision as vision_mod

        (tmp_path / "model.json").write_text(json.dumps({"vision": {"kind": "qwen3_vl"}}),
                                             encoding="utf-8")

        _native = types.SimpleNamespace(
            LlmModel=types.SimpleNamespace(load=lambda *a, **kw: types.SimpleNamespace(stop_ids=[]))
        )
        monkeypatch.setattr(llm, "_native", lambda: _native)
        seen = {}

        def fake_open_vision(model_dir, spec, core=None):
            seen["core"] = core
            return object()

        monkeypatch.setattr(vision_mod, "open_vision", fake_open_vision)
        pinned = llm.Model(str(tmp_path), vision_core=1)
        assert pinned.vision is not None and seen["core"] == 1
        default = llm.Model(str(tmp_path))
        assert default.vision is not None and seen["core"] is None
    finally:
        sys.modules.pop("rcdl.llm", None)


def test_result_dict_lists_mask_shapes():
    import numpy as np
    r = wv.parse_result("<ref>person</ref><box><0><0><500><1000><OBJ></box>", "segmentation",
                        width=100, height=50)
    r.masks = [np.zeros((50, 100), np.float32)]
    d = wv._result_to_dict(r)
    assert d["masks"] == [[50, 100]] and d["obj_boxes"] == [[0.0, 0.0, 0.5, 1.0]]

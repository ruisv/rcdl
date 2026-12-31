"""rcdl.llm.wevisone: task prompts and the structured reply parser (numpy only)."""
import importlib.util
import os
import pathlib
import sys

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
                  "--address-space-split", "4", "--npu-core", "2"])
    assert rc == 0
    assert calls["address_space_split"] == 4
    assert calls["npu_core"] == 2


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

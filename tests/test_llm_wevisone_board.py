"""rcdl.llm on the board with WeVisOne-VL: a converted Qwen3-VL checkpoint (w8/fp16) whose
vision tower was attached with ``python -m rcdl.llm.vision attach``, driven through
``rcdl.llm.wevisone``.

Needs the model directory in RCDL_LLM_WEVISONE; skips without it.
"""
import gc
import json
import os
import pathlib

import pytest

MODEL = os.environ.get("RCDL_LLM_WEVISONE", "")
IMAGES = pathlib.Path(__file__).resolve().parent.parent / "data" / "images"


def _manifest():
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def wv():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted WeVisOne-VL model: set RCDL_LLM_WEVISONE to its directory")
    m = _manifest()
    if (m.get("arch") != "qwen3_dense" or m.get("vision", {}).get("kind") != "qwen3_vl"
            or m.get("tokenizer", {}).get("chat_dialect") != "qwen3-instruct"):
        pytest.skip("RCDL_LLM_WEVISONE is not a WeVisOne-VL / Qwen3-VL model with its encoder attached")
    pytest.importorskip("PIL")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    model = mod.load(MODEL, max_context=2048)
    yield model
    del model
    gc.collect()


def test_the_manifest_carries_wevisone_s_vocabulary_and_vision_tower(wv):
    m = _manifest()
    special = m["tokenizer"]["special"]
    assert m["version"] == 3
    assert m["config"]["tie_embeddings"] is False     # WeVisOne has its own lm_head
    assert {"<OBJ>", "<ref>", "<box>", "<point>", "<polygon>", "<0>", "<1000>"} <= set(special)
    v = m["vision"]
    assert v["deepstack"] == len(v["deepstack_visual_indexes"]) == 3
    assert v["deepstack_visual_indexes"] == [5, 11, 17]
    assert m["tokenizer"]["stop_ids"]


def test_an_image_stands_between_its_markers(wv):
    from rcdl.llm import wevisone
    m = _manifest()
    special = m["tokenizer"]["special"]
    prompt = wevisone.build_prompt("detection", ["person", "bus"])
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "image", "image": str(IMAGES / "bus.jpg")},
                                         {"type": "text", "text": prompt}]}]
    ids = list(wv.chat_ids(msgs))
    rows = [i for i, t in enumerate(ids) if t < 0]
    assert rows and rows[-1] - rows[0] + 1 == len(rows)
    assert ids[rows[0] - 1] == special["<|vision_start|>"]
    assert ids[rows[-1] + 1] == special["<|vision_end|>"]
    tail = wv.encode("<|im_start|>assistant\n")
    assert ids[-len(tail):] == tail


def test_detection_reply_is_parsed_into_pixel_boxes(wv):
    from rcdl.llm import wevisone
    result = wevisone.run(wv, str(IMAGES / "bus.jpg"), task="detection", query=["person", "bus"],
                          max_new_tokens=256)
    assert result.task == "detection" and not result.rejected
    assert result.prompt == wevisone.build_prompt("detection", ["person", "bus"])
    assert result.response
    assert result.objects, f"no target parsed from reply: {result.response!r}"
    assert all(o.kind == "box" and o.label for o in result.objects)
    for o in result.objects:
        x1, y1, x2, y2 = o.coords
        assert 0 <= x1 < x2 <= 810 and 0 <= y1 < y2 <= 1080, o.coords
        assert o.normalized == pytest.approx([x1 / 810, y1 / 1080, x2 / 810, y2 / 1080], abs=1e-3)

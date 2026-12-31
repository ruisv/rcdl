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
    split = int(os.environ.get("RCDL_LLM_ADDRESS_SPACE_SPLIT", "0") or 0)
    model = mod.load(MODEL, max_context=2048, address_space_split=split)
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


def test_the_manifest_advertises_the_mask_decoder_when_attached(wv):
    m = _manifest()
    vis = m["vision"]
    if "mask" not in m:
        pytest.skip("this model directory has no mask decoder attached (wevisone.attach_mask)")
    assert vis["premerge"] == len(vis["premerge_layers"]) == 4
    assert vis["premerge_layers"] == [5, 11, 17, 23]
    mask = m["mask"]
    assert mask["grid"] * mask["patch"] == 448 and mask["obj_token"] == m["tokenizer"]["special"]["<OBJ>"]
    assert mask["premerge_layers"] == vis["premerge_layers"]
    assert os.path.isfile(os.path.join(MODEL, mask["file"]))


def test_segmentation_decodes_pixel_masks_when_a_mask_decoder_is_attached(wv):
    from PIL import Image
    from rcdl.llm import wevisone
    m = _manifest()
    if "mask" not in m or int(m.get("vision", {}).get("premerge", 0)) < 4:
        pytest.skip("this model directory has no mask decoder / pre-merge vision encoder")
    image = str(IMAGES / "bus.jpg")
    result = wevisone.run(wv, image, task="segmentation", query="bus", max_new_tokens=256)
    assert result.obj_boxes and not result.rejected
    assert len(result.masks) == len(result.obj_boxes)
    w, h = Image.open(image).size
    for mask in result.masks:
        assert mask.shape == (h, w) and mask.dtype.name == "float32"
        assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0
        assert (mask > 0.5).any(), "a decoded mask is empty at 0.5"

"""rcdl.llm on the board with Qwen3-VL: a converted Qwen3-VL checkpoint (w4/w8/fp16) with its
DeepStack vision encoder attached (python -m rcdl.llm.vision export / attach).

Needs the model directory in RCDL_LLM_QWEN3_VL; skips without it. Optional RCDL_LLM_QWEN3_VL_REF
points to a JSON file containing Hugging Face reference lengths and replies.
"""
import gc
import json
import os
import pathlib

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_QWEN3_VL", "")
REF = os.environ.get("RCDL_LLM_QWEN3_VL_REF", "")
IMAGES = pathlib.Path(__file__).resolve().parent.parent / "data" / "images"


def _manifest():
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def vl():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted Qwen3-VL model: set RCDL_LLM_QWEN3_VL to its directory")
    m = _manifest()
    if m.get("arch") != "qwen3_dense" or m.get("vision", {}).get("kind") != "qwen3_vl":
        pytest.skip("RCDL_LLM_QWEN3_VL is not a Qwen3-VL model with a DeepStack encoder attached")
    pytest.importorskip("PIL")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    model = mod.load(MODEL, max_context=2048)
    yield model
    del model
    gc.collect()


def _ask(image, text="Describe this image."):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def test_chat_template_and_image_markers(vl):
    m = _manifest()
    special = m["tokenizer"]["special"]
    assert m["tokenizer"]["chat_dialect"] == "qwen3-instruct"
    assert vl.chat_prompt([{"role": "user", "content": "Hi"}]).endswith("<|im_start|>assistant\n")
    ids = list(vl.chat_ids(_ask(str(IMAGES / "bird.jpg"))))
    img = [i for i, t in enumerate(ids) if t < 0]
    assert len(img) == 130 == img[-1] - img[0] + 1
    assert ids[img[0] - 1] == special["<|vision_start|>"] and ids[img[-1] + 1] == special["<|vision_end|>"]


def test_vision_outputs_embeds_and_deepstack(vl):
    v = vl.vision
    assert v.deepstack == 3
    rgb = v.prepare(str(IMAGES / "bird.jpg"))
    e1, ds1 = v.embed_with_deepstack(rgb)
    e2, ds2 = v.embed_with_deepstack(rgb)
    h = _manifest()["config"]["hidden"]
    assert e1.shape == (130, h) and ds1.shape == (3, 130, h)
    assert np.isfinite(e1).all() and np.isfinite(ds1).all()
    np.testing.assert_array_equal(e1, e2)
    np.testing.assert_array_equal(ds1, ds2)


def test_deepstack_changes_logits_and_matches_chunked_paths(vl):
    """DeepStack changes the output logits, and feed_mixed matches feed_embeddings run-by-run
    (with overlap on across multiple prefill chunks)."""
    v = vl.vision
    rgb = v.prepare(str(IMAGES / "bird.jpg"))
    emb, ds = v.embed_with_deepstack(rgb)
    msgs = _ask(str(IMAGES / "bird.jpg"))
    ids = list(vl.chat_ids(msgs))
    img_idx = [i for i, t in enumerate(ids) if t < 0]
    pre, post = ids[:img_idx[0]], ids[img_idx[-1] + 1:]
    pos3 = np.empty((len(ids), 3), np.int32)
    for i in range(len(pre)):
        pos3[i] = (i, i, i)
    img_pos = v.positions(rgb.shape, len(pre))
    pos3[img_idx[0]:img_idx[-1] + 1] = img_pos
    nxt = int(img_pos.max()) + 1
    for j in range(len(post)):
        pos3[img_idx[-1] + 1 + j] = (nxt + j, nxt + j, nxt + j)

    m = vl.native
    ids_arr = np.asarray(ids, np.int32)
    m.reset()
    no_ds = m.feed_mixed(ids_arr, emb, pos3, v.image_token)
    m.reset()
    with_ds = m.feed_mixed(ids_arr, emb, pos3, v.image_token, deepstack=ds)
    assert np.abs(with_ds - no_ds).max() > 0.1

    # Compare against separate feed / feed_embeddings / feed calls across the same positions.
    m.reset()
    m.feed(pre)
    m.feed_embeddings(emb, img_pos, v.image_token, deepstack=ds)
    sep = m.feed(post)
    np.testing.assert_allclose(with_ds, sep, atol=1e-2, rtol=1e-3)
    m.reset()


def test_multimodal_and_text_replies(vl):
    text_reply = vl.chat([{"role": "user", "content": "Write a concise Python function for factorial."}],
                         max_new_tokens=64)
    assert "def factorial" in text_reply
    vl.reset()
    bird = vl.chat(_ask(str(IMAGES / "bird.jpg")), max_new_tokens=48)
    assert "bird" in bird.lower(), bird
    vl.reset()
    bus = vl.chat(_ask(str(IMAGES / "bus.jpg")), max_new_tokens=48)
    assert "bus" in bus.lower(), bus
    vl.reset()
    if REF and os.path.isfile(REF):
        ref = json.load(open(REF, encoding="utf-8"))
        assert len(list(vl.chat_ids(_ask(str(IMAGES / "bird.jpg"))))) == ref["bird"]["prompt_len"]

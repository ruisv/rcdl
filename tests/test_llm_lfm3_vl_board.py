"""rcdl.llm on the board with an LFM3-VL model: python -m rcdl.llm.convert of LiquidAI's LFM3-VL-2B,
its vision tower attached (python -m rcdl.llm.vision export-lfm3, the NPU compiler, attach).

Needs the model directory in RCDL_LLM_LFM3_VL; skips without it. The model's own files and anything
generated from it stay out of this repository (they are under the model's license): the test that
compares with Hugging Face's float32 model reads its outputs from RCDL_LLM_LFM3_REF (vl.json: per
image the prompt's length, its image rows and 32 greedy tokens), and skips without it.
"""
import json
import os
import pathlib

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_LFM3_VL", "")
REF = os.environ.get("RCDL_LLM_LFM3_REF", "")
IMAGES = pathlib.Path(__file__).resolve().parent.parent / "data" / "images"


def _manifest():
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def vl():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted LFM3-VL model: set RCDL_LLM_LFM3_VL to its directory")
    m = _manifest()
    if m.get("arch") != "lfm3_hybrid" or m.get("vision", {}).get("kind") != "lfm3":
        pytest.skip("RCDL_LLM_LFM3_VL is not an LFM3 model with an LFM3-VL encoder attached")
    pytest.importorskip("PIL")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    split = 12 if m.get("precision") == "fp16" else 0
    model = mod.load(MODEL, max_context=2048, address_space_split=split)
    yield model
    del model  # (its NPU memory back before the next module's model)
    import gc
    gc.collect()


def _ask(image):
    return [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": "Describe this image."}]}]


def test_an_image_stands_between_its_markers_with_one_row_per_four_patches(vl):
    """bus.jpg (810 x 1080) at the encoder's pixel budget: Hugging Face's smart_resize size, a row
    for each 2 x 2 patches, <|vision_start|> before them and <|vision_end|> after."""
    from rcdl.llm import vision
    v = vl.vision
    h, w = vision.smart_resize(1080, 810, v.min_pixels, v.max_pixels)
    ids = list(vl.chat_ids(_ask(str(IMAGES / "bus.jpg"))))
    img = [i for i, t in enumerate(ids) if t < 0]
    assert len(img) == (h // 16) * (w // 16) // 4 == img[-1] - img[0] + 1
    special = _manifest()["tokenizer"]["special"]
    assert ids[img[0] - 1] == special["<|vision_start|>"] and ids[img[-1] + 1] == special["<|vision_end|>"]


def test_the_encoder_gives_the_same_rows_every_time(vl):
    v = vl.vision
    rgb = v.prepare(str(IMAGES / "zidane.jpg"))
    a, b = v.embed(rgb), v.embed(rgb)
    assert a.shape == (v.tokens(rgb.shape), _manifest()["config"]["hidden"]) and np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)


def test_a_very_wide_image_fits_the_encoder(vl):
    """A 9000 x 50 strip (180:1): smart_resize trims it to the encoder's patches."""
    from PIL import Image
    strip = np.asarray(Image.open(IMAGES / "bus.jpg").convert("RGB").resize((9000, 50)))
    ids = vl.chat_ids(_ask(strip))
    assert 0 < sum(t < 0 for t in ids) <= vl.vision.capacity // 4
    vl.reset()
    assert len(list(vl.generate_ids(ids, max_new_tokens=8, stop_ids=[]))) == 8
    vl.reset()


def test_a_bus_is_seen(vl):
    """Any precision: the reply names what the photo shows."""
    reply = vl.chat(_ask(str(IMAGES / "bus.jpg")), max_new_tokens=48)
    vl.reset()
    assert "bus" in reply.lower()


def test_an_image_is_described_as_the_float32_model_does(vl):
    """fp16: the prompt's length and image rows, then 32 greedy tokens (thinking off) the same as
    Hugging Face's float32 model on the same image (its own processor; RCDL_LLM_LFM3_REF/vl.json),
    <|im_end|> held off as its min_new_tokens did."""
    if _manifest().get("precision") != "fp16":
        pytest.skip("float32's tokens are the fp16 model's")
    path = os.path.join(REF, "vl.json") if REF else ""
    if not path or not os.path.isfile(path):
        pytest.skip("no reference outputs: set RCDL_LLM_LFM3_REF to a directory with vl.json")
    with open(path, encoding="utf-8") as f:
        ref = json.load(f)
    budget = str(vl.vision.max_pixels)
    cases = {k: r for k, r in ref.items() if str(r["max_pixels"]) == budget}
    if not cases:
        pytest.skip(f"no reference at this encoder's {budget} pixels")
    for name, r in sorted(cases.items()):
        ids = vl.chat_ids(_ask(str(IMAGES / r["image"])))
        assert (len(ids), sum(t < 0 for t in ids)) == (r["prompt"], r["image_rows"]), name
        vl.reset()
        end = _manifest()["tokenizer"]["special"]["<|im_end|>"]
        out = list(vl.generate_ids(ids, max_new_tokens=32, stop_ids=[], logit_bias={end: -100}))
        vl.reset()
        assert out == r["greedy"][:32], name

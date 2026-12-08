"""rcdl.llm on the board: long prompts -- attention on the NPU (LoadOptions::npu_attention) against
the CPU's, and two blocks in flight (LoadOptions::overlap) against one at a time.

A prompt block over a context of 1024 tokens or more computes its attention's products in float16
on the NPU. Needs the model directory in RCDL_LLM_MODEL, or models/qwen3.5-0.8b-w8; skips without
it. A module of its own: two models of the fp16 directory and another module's do not fit in the
NPU's address space together.
"""
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")

LONG_TEXT = ("The Yangtze is the longest river in Asia. It flows for about 6,300 kilometres from the "
             "glaciers of the Tibetan Plateau to the East China Sea, through deep gorges and wide plains, "
             "past some of the largest cities of China. ")


@pytest.fixture(scope="module")
def npu_runs():
    """The logits after a 1500-token prompt with and without NPU attention, and a block fed twice
    on the NPU around a restore; one model loaded at a time (two fp16 models do not fit in the NPU's
    address space together)."""
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    pytest.importorskip("tokenizers")
    import gc
    out = {}
    a = mod.load(MODEL, max_context=2048)
    ids = (a.encode(LONG_TEXT) * 64)[:1500]
    m = a.native
    out["npu"] = np.array(m.feed(ids), dtype=np.float64)
    m.reset()
    m.feed(ids[:1400])
    st = m.save()
    out["first"] = np.array(m.feed(ids[1400:1464]))  # a block on the NPU
    m.restore(st)
    out["again"] = np.array(m.feed(ids[1400:1464]))  # the copies rebuilt from the cache
    m.reset()
    out["overlap_tokens"] = list(a.generate_ids(ids, max_new_tokens=8, stop_ids=[]))
    a.reset()
    del m, st, a
    gc.collect()
    c = mod.load(MODEL, max_context=2048, overlap=False)
    out["one_block"] = np.array(c.native.feed(ids), dtype=np.float64)
    c.native.reset()
    out["one_block_tokens"] = list(c.generate_ids(ids, max_new_tokens=8, stop_ids=[]))
    del c
    gc.collect()
    b = mod.load(MODEL, max_context=2048, npu_attention=False)
    out["cpu"] = np.array(b.native.feed(ids), dtype=np.float64)
    del b
    gc.collect()
    return out


def test_a_long_prompt_on_the_npu_agrees_with_the_cpu(npu_runs):
    la, lb = npu_runs["npu"], npu_runs["cpu"]
    assert int(la.argmax()) == int(lb.argmax())
    # float16 scores and numerators: the logits move by hundredths (w8 amplifies it through its
    # activations' rounding)
    assert np.abs(la - lb).max() < 0.5, np.abs(la - lb).max()
    assert np.corrcoef(la, lb)[0, 1] > 0.999


def test_a_restored_context_feeds_the_npu_the_same(npu_runs):
    np.testing.assert_array_equal(npu_runs["first"], npu_runs["again"])


def test_two_blocks_in_flight_give_the_same_bits(npu_runs):
    np.testing.assert_array_equal(npu_runs["npu"], npu_runs["one_block"])
    assert npu_runs["overlap_tokens"] == npu_runs["one_block_tokens"]

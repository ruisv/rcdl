"""rcdl.llm on the board: a prompt whose last block is short (one or two rows) gives the same bits with two
blocks in flight (LoadOptions::overlap, the default) as one block at a time, with speculative decoding on and
off. Without the two-row pass, which speculative decoding builds, a two-row last block on the second lane once
took the first lane's NPU buffers while that lane's block was still running: prompts of 66, 194, 322 ... tokens
came out wrong.

Needs the model directory in RCDL_LLM_MODEL, or models/qwen3.5-0.8b-w8; skips without it. One model is loaded
at a time.
"""
import gc
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")

TEXT = ("The lighthouse stood at the end of a long breakwater, and every evening its keeper climbed the "
        "spiral stairs to light the lamp. Ships passing in the night relied on its beam to find the harbour. ")
LENGTHS = (65, 66, 129, 130, 194)  # a last block of one or two rows, on either lane


@pytest.mark.parametrize("speculative", [False, True])
def test_a_short_last_block_gives_one_block_s_bits(speculative):
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    pytest.importorskip("tokenizers")
    out = {}
    for overlap in (True, False):
        m = llm.load(MODEL, max_context=1024, overlap=overlap, speculative=speculative)
        ids = m.encode(TEXT) * 8
        assert len(ids) >= max(LENGTHS)
        n = m.native
        res = []
        for k in LENGTHS:
            n.reset()
            res.append(np.array(n.feed(ids[:k]), copy=True))
        out[overlap] = res
        del n, m
        gc.collect()
    for k, a, b in zip(LENGTHS, out[True], out[False]):
        np.testing.assert_array_equal(a, b, err_msg=f"a prompt of {k} tokens")

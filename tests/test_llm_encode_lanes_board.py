"""Model::encode over two lanes of blocks (LoadOptions::overlap, the default: the CPU works on one block while
the NPU runs the other) gives the bits of one block after another, under d1's set mask and without it.

Needs an LFM3 model in RCDL_LLM_LFM3 (python -m rcdl.llm.convert of LiquidAI's LFM3-1.7B); skips without it.
The model loads twice, one after the other (two at once may not fit the NPU's address space).
"""
import gc
import json
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_LFM3", "")
TEXT = ("The lighthouse stood at the end of a long breakwater, and every evening its keeper climbed the "
        "spiral stairs to light the lamp. Ships passing in the night relied on its beam to find the harbour "
        "entrance, and the keeper took pride in never letting it go dark. ") * 6
QUESTIONS = [" Who climbed the stairs?", " What did ships rely on at night, and why?", " 灯塔在哪里？"]


def test_encode_over_two_lanes_gives_one_lane_s_bits():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted LFM3 model: set RCDL_LLM_LFM3 to its directory")
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        man = json.load(f)
    if man.get("arch") != "lfm3_hybrid":
        pytest.skip("RCDL_LLM_LFM3 is not an LFM3 model")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    split = 12 if man.get("precision") == "fp16" else 0

    def run(overlap):
        m = llm.load(MODEL, max_context=1024, address_space_split=split, overlap=overlap)
        ids = m.encode(TEXT)  # about 300 tokens: five blocks
        qs = [m.encode(q) for q in QUESTIONS]
        seq = np.array(ids + [t for q in qs for t in q], np.int32)
        group = np.array([-1] * len(ids) + [k for k, q in enumerate(qs) for _ in q], np.int32)
        want = np.arange(len(seq), dtype=np.int32)
        n = m.native
        out = (np.array(n.encode(seq, state=len(ids), group=group, want=want), copy=True),
               np.array(n.encode(seq, want=want), copy=True))
        # a short last block on either lane (66 and 194: the second lane's; 130: the first's)
        out += tuple(np.array(n.encode(seq[:k], want=want[:k]), copy=True) for k in (66, 130, 194))
        del n, m
        gc.collect()
        return out

    one, two = run(False), run(True)
    assert len(one[0]) > 300  # every position's row
    assert np.array_equal(one[0], two[0])  # under d1's set mask
    assert np.array_equal(one[1], two[1])  # causal
    for a, b in zip(one[2:], two[2:]):
        assert np.array_equal(a, b)

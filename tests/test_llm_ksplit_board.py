"""Board tests for the mlp.down split along K (src/llm/qwen35.cc, src/llm/ksplit.h).

Verifies on real RK3588 NPU hardware:
  1. d1-2b-w8 (K=7680 -> 4 x 1920):
     - overlap=False vs overlap=True bit-for-bit exact parity (set-masked & causal)
     - M=1 (step-by-step feed) vs M=64 (chunked feed) logit agreement
     - NPU per-block time stays well below the 16x CBUF-thrashing regime (< 120 ms/blk vs 253 ms/blk)
  2. qwen3.5-0.8b-w8 (K=3584 -> 2 x 1792, including MTP speculative decoding):
     - M=1 vs M=64 chunked prefill logit agreement
     - Clean greedy + speculative generation parity

Model directories resolve from RCDL_LLM_D1 / RCDL_LLM_MODEL, falling back to
models/d1-2b-w8 and models/qwen3.5-0.8b-w8; each test skips cleanly if its model
is not staged.
"""
from __future__ import annotations

import gc
import json
import math
import os

import numpy as np
import pytest

_MODELS = os.environ.get(
    "RCDL_MODELS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
)
D1_MODEL = os.environ.get("RCDL_LLM_D1") or os.path.join(_MODELS, "d1-2b-w8")
QWEN_MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(_MODELS, "qwen3.5-0.8b-w8")

D1_STATE = (
    "The coastal observatory logged wind gusts of 48 knots at 03:15 UTC while the harbor "
    "beacon maintained steady visibility across the outer channel. All vessels cleared the "
    "breakwater before dawn without incident. "
) * 6
D1_QS = [" Was there a storm?", " Did all vessels clear safely?", " What speed were the gusts?"]


def _require_model(path: str, arch: str):
    if not path or not os.path.isfile(os.path.join(path, "model.json")):
        pytest.skip(f"model not staged: {path}")
    with open(os.path.join(path, "model.json"), encoding="utf-8") as f:
        man = json.load(f)
    if man.get("arch") != arch:
        pytest.skip(f"{path} has arch={man.get('arch')!r}, expected {arch!r}")
    return man


def test_d1_ksplit_parity_and_npu_throughput():
    """d1-2b-w8 (K=7680 -> 4x1920): overlap parity, M=1 vs M=64 logit agreement, and NPU speed."""
    man = _require_model(D1_MODEL, "lfm3_hybrid")
    if man.get("precision") != "w8":
        pytest.skip("the split is for int8 layers: set RCDL_LLM_D1 to a w8 model")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")

    # 1) overlap=False: measure true un-overlapped NPU time per 64-token block + M=1 vs M=64 logits.
    m0 = llm.load(D1_MODEL, max_context=1024, prefill_chunk=64, overlap=False)
    ids = m0.encode(D1_STATE)
    qs = [m0.encode(q) for q in D1_QS]
    seq = np.array(ids + [t for q in qs for t in q], np.int32)
    group = np.array([-1] * len(ids) + [k for k, q in enumerate(qs) for _ in q], np.int32)
    want = np.arange(len(seq), dtype=np.int32)
    nb = math.ceil(len(seq) / 64)
    assert nb >= 4, f"expected >= 4 blocks, got {len(seq)} tokens ({nb} blocks)"

    # Warmup encode, then timed encode (overlap=False gives exact hardware NPU time).
    n0 = m0.native
    _ = n0.encode(seq, state=len(ids), group=group, want=want)
    # A single scheduling delay can dominate a short run. Check every result
    # for parity and use the best of three runs for the throughput bound.
    times = []
    set_one = None
    for _ in range(3):
        n0.reset_timing()
        rows = np.array(n0.encode(seq, state=len(ids), group=group, want=want), copy=True)
        times.append(n0.timing().npu_ms / nb)
        if set_one is None:
            set_one = rows
        else:
            assert np.array_equal(set_one, rows)
    assert all(math.isfinite(t) and t > 0 for t in times), times
    npu_per_block_ms = min(times)
    causal_one = np.array(n0.encode(seq, want=want), copy=True)

    # M=64 chunked feed vs M=1 token-by-token feed on 72 tokens (1 full block + 8-token tail).
    short_ids = seq[:72].tolist()
    n0.reset()
    chunked_logits = np.array(n0.feed(short_ids), copy=True)
    n0.reset()
    step_logits = None
    for tok in short_ids:
        step_logits = n0.feed([tok])
    step_logits = np.array(step_logits, copy=True)
    n0.reset()

    del n0, m0
    gc.collect()

    assert int(np.argmax(chunked_logits)) == int(np.argmax(step_logits))
    assert float(np.abs(chunked_logits - step_logits).max()) <= 0.05
    # Unsplit, CBUF thrashing took ~253 ms/blk; split, ~62.5 ms/blk.
    assert npu_per_block_ms < 120.0, f"NPU per-block time too high (ms/blk: {times}): K-split regression?"

    # 2) overlap=True: bit-for-bit identical hidden states vs overlap=False.
    m1 = llm.load(D1_MODEL, max_context=1024, prefill_chunk=64, overlap=True)
    n1 = m1.native
    set_two = np.array(n1.encode(seq, state=len(ids), group=group, want=want), copy=True)
    causal_two = np.array(n1.encode(seq, want=want), copy=True)
    del n1, m1
    gc.collect()

    assert np.array_equal(set_one, set_two)
    assert np.array_equal(causal_one, causal_two)


def test_qwen35_ksplit_chunk_vs_step_and_speculative():
    """qwen3.5-0.8b-w8 (K=3584 -> 2x1792): M=1 vs M=64 logits and MTP speculative parity."""
    _require_model(QWEN_MODEL, "qwen35_hybrid")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    rcdl_py = pytest.importorskip("rcdl_py")

    m = llm.load(QWEN_MODEL, max_context=1024, prefill_chunk=64)
    try:
        prompt = m.chat_prompt([{"role": "user", "content": "What is 17 + 25? Reply with the number only."}])
        prompt_ids = m.encode(prompt)
        # Repeat prompt past 64 tokens to exercise both M=64 kBlock and M=1 kOne K-split paths.
        long_ids = (prompt_ids * 3)[:80]
        n = m.native

        n.reset()
        block_logits = np.array(n.feed(long_ids), copy=True)
        n.reset()
        step_logits = None
        for tok in long_ids:
            step_logits = n.feed([tok])
        step_logits = np.array(step_logits, copy=True)
        n.reset()

        assert int(np.argmax(block_logits)) == int(np.argmax(step_logits))
        assert float(np.abs(block_logits - step_logits).max()) <= 0.05

        # Greedy generation + MTP speculative decoding parity.
        def greedy_sampler():
            return rcdl_py.LlmSampler(rcdl_py.LlmSamplingParams())

        n.reset()
        s = greedy_sampler()
        plain = [n.feed_sample(prompt_ids, s)]
        while len(plain) < 12:
            plain.append(n.feed_sample([plain[-1]], s))

        if n.speculative:
            n.reset()
            s = greedy_sampler()
            spec = [n.feed_sample(prompt_ids, s)]
            steps = 0
            while len(spec) < 12:
                spec += n.spec_step(spec[-1], s)
                steps += 1
            assert spec[:12] == plain
            assert steps < 11

        reply = m.chat([{"role": "user", "content": "What is 17 + 25? Reply with the number only."}],
                       max_new_tokens=16)
        assert "42" in reply
    finally:
        del m
        gc.collect()

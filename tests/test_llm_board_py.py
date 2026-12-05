"""rcdl.llm on the board: a converted Qwen3.5-0.8B (fp16) against Hugging Face's float32 model.

Needs the model directory (python -m rcdl.llm.convert) in RCDL_LLM_MODEL; skips without it.
The expected tokens below come from transformers' Qwen3_5ForCausalLM in float32 on the same
prompt (chat template, thinking off, greedy); the smallest top-2 logit margin over these 32
steps is 0.077, several times the engine's logit error against that model (about 0.01).
"""
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL", "")

PROMPT = ("Write a Python function that returns the n-th Fibonacci number iteratively, with a "
          "docstring and two doctests.")
PROMPT_IDS = [248045, 846, 198, 7734, 264, 12654, 709, 421, 4523, 279, 307, 7324, 76938, 1324, 5199, 7638, 11,
              440, 264, 4479, 889, 321, 1330, 635, 301, 17430, 13, 248046, 198, 248045, 74455, 198, 248068, 271,
              248069, 271]
HF_GREEDY_32 = [71093, 12305, 198, 12237, 198, 8275, 1340, 76938, 5447, 27435, 271, 1919, 709, 4523, 279, 307, 7324,
                76938, 1324, 1608, 449, 83876, 5313, 13, 198, 760, 76938, 8240, 369, 4364, 430, 25]


@pytest.fixture(scope="module")
def llm():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    return mod.load(MODEL, max_context=1024, all_logits=True)


def test_the_chat_prompt_tokenizes_as_the_reference(llm):
    pytest.importorskip("tokenizers")
    text = llm.chat_prompt([{"role": "user", "content": PROMPT}])
    assert llm.encode(text) == PROMPT_IDS


def test_greedy_tokens_match_the_float32_reference(llm):
    out = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=32, stop_ids=[]))
    assert out == HF_GREEDY_32


def test_a_prompt_fed_as_a_block_or_token_by_token_gives_the_same_logits(llm):
    m = llm.native
    ids = PROMPT_IDS * 3  # 108 tokens: one block of 64 and a tail
    m.reset()
    block = m.feed(ids)
    m.reset()
    for t in ids:
        step = m.feed([t])
    assert np.abs(block - step).max() <= 0.05
    m.reset()


def test_every_position_logits_end_with_the_last(llm):
    m = llm.native
    m.reset()
    allv = m.feed_all(PROMPT_IDS)
    m.reset()
    last = m.feed(PROMPT_IDS)
    assert allv.shape == (len(PROMPT_IDS), m.vocab)
    np.testing.assert_allclose(allv[-1], last, atol=1e-3)
    m.reset()


def test_the_context_continues_across_calls(llm):
    llm.reset()
    first = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=8, stop_ids=[]))
    assert first == HF_GREEDY_32[:8]
    # The next call extends the context: only the new tokens are fed.
    pos = llm.position
    more = list(llm.generate_ids(PROMPT_IDS + first, max_new_tokens=8, stop_ids=[]))
    assert llm.position >= pos + 8
    assert more == HF_GREEDY_32[8:16]

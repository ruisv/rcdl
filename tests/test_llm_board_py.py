"""rcdl.llm on the board: a converted Qwen3.5-0.8B (fp16) against Hugging Face's float32 model.

Needs the model directory (python -m rcdl.llm.convert) in RCDL_LLM_MODEL; skips without it.
With another precision (w8) the tests against float32's tokens skip, and the others compare
with the model's own token-by-token greedy instead.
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


def _fp16(llm):
    return llm.native.precision == "fp16"


_OWN = {}


def _expected(llm):
    """float32's 32 greedy tokens for fp16; else the model's own, a token at a time."""
    if _fp16(llm):
        return HF_GREEDY_32
    if "greedy" not in _OWN:
        m = llm.native
        m.reset()
        out = [int(np.argmax(m.feed(PROMPT_IDS)))]
        while len(out) < 32:
            out.append(int(np.argmax(m.feed([out[-1]]))))
        m.reset()
        _OWN["greedy"] = out
    return _OWN["greedy"]


def test_the_chat_prompt_tokenizes_as_the_reference(llm):
    pytest.importorskip("tokenizers")
    text = llm.chat_prompt([{"role": "user", "content": PROMPT}])
    assert llm.encode(text) == PROMPT_IDS


def test_greedy_tokens_match_the_float32_reference(llm):
    if not _fp16(llm):
        pytest.skip("float32's tokens are the fp16 model's")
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
    exp = _expected(llm)
    llm.reset()
    first = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=8, stop_ids=[]))
    assert first == exp[:8]
    # The next call extends the context: at most the last token is fed (no prompt again).
    llm.native.reset_timing()
    more = list(llm.generate_ids(PROMPT_IDS + first, max_new_tokens=8, stop_ids=[]))
    assert llm.native.timing().prefill_tokens == 0
    assert llm.position >= len(PROMPT_IDS) + 8 + 7
    assert more == exp[8:16]


def test_speculative_decoding_gives_the_same_tokens(llm):
    """The MTP draft only decides how many tokens a step yields: greedy, the tokens are the
    model's own, token by token."""
    if not llm.native.speculative:
        pytest.skip("the model has no multi-token-prediction layer (convert it again)")
    rcdl_py = pytest.importorskip("rcdl_py")
    m = llm.native

    def sampler():
        return rcdl_py.LlmSampler(rcdl_py.LlmSamplingParams())  # greedy

    m.reset()
    s = sampler()
    plain = [m.feed_sample(PROMPT_IDS, s)]
    while len(plain) < 32:
        plain.append(m.feed_sample([plain[-1]], s))
    m.reset()
    s = sampler()
    spec = [m.feed_sample(PROMPT_IDS, s)]
    steps = 0
    while len(spec) < 32:
        spec += m.spec_step(spec[-1], s)
        steps += 1
    spec = spec[:32]
    assert plain == spec == _expected(llm)
    assert steps < 31  # some drafts were taken
    m.reset()


def test_a_saved_context_restores_exactly(llm):
    """save() / restore(): the logits, and the tokens after, as if the prefix had just been fed."""
    m = llm.native
    m.reset()
    m.feed(PROMPT_IDS[:20])
    st = m.save()
    assert st.position == 20 and st.bytes > 0
    after = np.array(m.feed(PROMPT_IDS[20:]))
    m.reset()
    m.feed(PROMPT_IDS[:5])  # something else in between
    m.restore(st)
    assert m.position == 20
    np.testing.assert_array_equal(np.array(m.feed(PROMPT_IDS[20:])), after)
    m.reset()


def test_a_prompt_that_starts_with_a_saved_context_continues_from_it(llm):
    exp = _expected(llm)
    llm.reset()
    llm._saved.clear()
    first = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=8, stop_ids=[], save_at=20))
    assert first == exp[:8]
    # another conversation in between
    list(llm.generate_ids(PROMPT_IDS[:3] + [11, 12, 13], max_new_tokens=2, stop_ids=[]))
    llm.native.reset_timing()
    again = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=8, stop_ids=[]))
    assert again == first
    assert llm.native.timing().prefill_tokens == len(PROMPT_IDS) - 20  # from the system-prompt save
    llm.native.reset_timing()
    more = list(llm.generate_ids(PROMPT_IDS + first, max_new_tokens=8, stop_ids=[]))
    assert more == exp[8:16]
    assert llm.native.timing().prefill_tokens <= 1  # from the save after the first reply


BUS_GREEDY_32 = [1919, 369, 264, 5507, 8329, 9994, 4284, 303, 449, 15203, 6047, 11, 4222, 303, 264, 7277, 3177, 2574,
                 279, 17120, 321, 76371, 13, 561, 5918, 38823, 264, 12655, 4299, 383, 264, 60466]


def test_an_image_is_described_as_the_float32_model_does(llm):
    """The vision encoder on the NPU (rcdl.llm.vision attach) and the image's rows in the model:
    bus.jpg resized to 384 x 384 (PIL bicubic), "Describe this image.", greedy. Hugging Face's
    Qwen3_5ForConditionalGeneration in float32 on the same pixels gives these 32 tokens (smallest
    top-2 logit margin 0.039)."""
    if llm.vision is None:
        pytest.skip("the model has no vision encoder (python -m rcdl.llm.vision attach)")
    if not _fp16(llm):
        pytest.skip("float32's tokens are the fp16 model's")
    pytest.importorskip("PIL")
    import pathlib
    img = pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / "bus.jpg"
    msgs = [{"role": "user", "content": [{"type": "image", "image": str(img)},
                                         {"type": "text", "text": "Describe this image."}]}]
    ids = llm.chat_ids(msgs)
    assert len(ids) == 162 and sum(t < 0 for t in ids) == 144
    llm.reset()
    out = list(llm.generate_ids(ids, max_new_tokens=32, stop_ids=[]))
    assert out == BUS_GREEDY_32
    llm.reset()

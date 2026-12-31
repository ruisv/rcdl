"""rcdl.llm on the board: a converted Qwen3.5-0.8B (fp16) against Hugging Face's float32 model.

Needs the model directory in RCDL_LLM_MODEL (python -m rcdl.llm.convert), or the published one in
models/qwen3.5-0.8b-w8 (scripts/fetch_models.sh); skips without it.
With another precision (w8) the tests against float32's tokens skip, and the others compare
with the model's own token-by-token greedy instead.
The expected tokens below come from transformers' Qwen3_5ForCausalLM in float32 on the same
prompt (chat template, thinking off, greedy); the smallest top-2 logit margin over these 32
steps is 0.077, several times the engine's logit error against that model (about 0.01).
"""
import json
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")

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

WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}},
                   "required": ["city"]}}}]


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


def test_cli_and_python_describe_the_same_pixels(tmp_path):
    """The same Qwen3.5 prompt and image through both vision encoders and 96 greedy tokens."""
    import pathlib
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    cli = pathlib.Path(os.environ.get("RCDL_CLI", root / "build" / "rcdl-cli"))
    meta = pathlib.Path(MODEL) / "model.json"
    if not cli.is_file() or not meta.is_file():
        pytest.skip("requires rcdl-cli and a converted model")
    model = json.loads(meta.read_text())
    if model.get("arch") != "qwen35_hybrid" or not model.get("vision"):
        pytest.skip("requires Qwen3.5 with a vision encoder")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("tokenizers")
    llm = pytest.importorskip("rcdl.llm")
    # Decode the JPEG once. PPM gives both paths the same RGB without requiring zlib.
    pic = tmp_path / "bus.ppm"
    with Image.open(root / "data" / "images" / "bus.jpg") as image:
        image.convert("RGB").save(pic)
    text = "Describe this image."
    r = subprocess.run([str(cli), "-m", MODEL, "-p", text, "--image", str(pic), "-n", "96", "-c", "4096",
                        "--no-spec", "--no-stats"], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    m = llm.load(MODEL, max_context=4096, speculative=False)
    parts = [{"type": "image", "image": str(pic)}, {"type": "text", "text": text}]
    ids = m.chat_ids([{"role": "user", "content": parts}])
    reply = m.decode(list(m.generate_ids(ids, max_new_tokens=96)), skip_special_tokens=True)
    assert reply.strip() and r.stdout.strip() == reply.strip()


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


def test_penalties_are_applied_as_openai_defines_them(llm):
    """Greedy with presence and frequency penalties: the argmax of the logits less the presence
    penalty once and the frequency penalty per occurrence, for every token the reply already has
    (speculative steps included)."""
    pres, freq = 10.0, 5.0  # (large enough to change this reply for sure; exact in float32)
    m = llm.native
    m.reset()
    logits = m.feed(PROMPT_IDS)
    counts, ref = {}, []
    while len(ref) < 24:
        adj = np.asarray(logits, dtype=np.float64).copy()
        for t, c in counts.items():
            adj[t] -= c * freq + pres
        ref.append(int(np.argmax(adj)))
        counts[ref[-1]] = counts.get(ref[-1], 0) + 1
        logits = m.feed([ref[-1]])
    m.reset()
    llm.reset()
    got = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=24, presence_penalty=pres, frequency_penalty=freq,
                                stop_ids=[]))
    llm.reset()
    assert got == ref
    assert got != _expected(llm)[:24]  # (the penalties changed the reply)


def test_logit_bias_bans_or_forces_a_token(llm):
    exp = _expected(llm)
    llm.reset()
    banned = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=1, logit_bias={exp[0]: -100}, stop_ids=[]))
    llm.reset()
    forced = list(llm.generate_ids(PROMPT_IDS, max_new_tokens=3, logit_bias={"13": 100}, stop_ids=[]))
    llm.reset()
    assert banned != [exp[0]]
    assert forced == [13, 13, 13]
    with pytest.raises(ValueError):
        list(llm.generate_ids(PROMPT_IDS, max_new_tokens=1, logit_bias={llm.native.vocab: 1.0}))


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
    llm._system.clear()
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


def test_a_long_conversation_keeps_one_earlier_save_not_every_one(llm):
    """Each save holds the key / value cache of all its positions: a conversation's earlier saves
    are dropped but the closest, which a reply generated again resumes from."""
    llm.reset()
    llm._saved.clear()
    llm._system.clear()
    list(llm.generate_ids(PROMPT_IDS, max_new_tokens=4, stop_ids=[], save_at=20))
    for _ in range(4):
        before = tuple(llm._ctx)
        ids = list(before) + [11, 12, 13]  # the next turn continues the context
        list(llm.generate_ids(ids, max_new_tokens=4, stop_ids=[]))
    assert sorted(len(k) for k in llm._saved) == [20, len(before), len(llm._ctx)]
    llm.native.reset_timing()
    list(llm.generate_ids(ids, max_new_tokens=4, stop_ids=[]))  # the last reply again
    assert llm.native.timing().prefill_tokens == 3


def test_a_chat_next_turn_reads_only_the_last_reply_and_the_new_message(llm):
    """The template writes a reply into the next prompt without its (empty) thinking block, so
    the context after the reply is not a start of the next prompt: the one saved before the
    reply's opening is."""
    llm.reset()
    llm._saved.clear()
    llm._system.clear()
    msgs = [{"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "Here is a note to remember. " + "The river is long. " * 40 + "What is it about?"}]
    for turn in range(3):
        ids = llm.chat_ids(msgs)
        keep = llm.turn_length(msgs, ids)
        assert 0 < keep < len(ids) and len(ids) - keep <= 8  # all but the reply's opening
        llm.native.reset_timing()
        reply = llm.chat(msgs, max_new_tokens=12)
        fed = llm.native.timing().prefill_tokens
        if turn:
            assert fed <= len(ids) - before_keep, (turn, fed)  # from the last turn's save on
            assert fed < 80
        before_keep = keep
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"And once more, number {turn}?"}]
    # the same conversation again from its start: every turn's save is not kept, the system prompt's is
    llm.native.reset_timing()
    llm.chat(msgs[:2], max_new_tokens=4)
    assert llm.native.timing().prefill_tokens < len(llm.chat_ids(msgs[:2]))


# Hugging Face's Qwen3_5ForConditionalGeneration in float32, greedy, on the same pixels (the
# image resized as its processor's smart_resize sizes it, at most 576 patches): "Describe this
# image." about bird.jpg (500 x 400 -> 416 x 320: 26 x 20 patches, padded to 576 in the encoder,
# 130 rows; smallest top-2 logit margin over these tokens 0.196) and zidane.jpg (1280 x 720 ->
# 512 x 288, 144 rows; 0.076).
IMAGE_GREEDY_32 = {
    "bird.jpg": (148, 130, [1919, 2099, 38823, 264, 91491, 11, 5629, 5918, 15963, 264, 3349, 1024, 263, 791, 2320, 383,
                            279, 22371, 314, 264, 4757, 2272, 264, 2708, 11, 26646, 6105, 12515, 13, 271, 332, 1536]),
    "zidane.jpg": (162, 144, [1919, 2099, 38823, 264, 8476, 321, 18324, 4299, 2261, 264, 8693, 2353, 11, 4222, 303, 264,
                              23142, 9896, 440, 66956, 13, 271, 332, 25151, 64700, 198, 12, 1848, 279, 2047, 11, 264]),
}


@pytest.mark.parametrize("name", sorted(IMAGE_GREEDY_32))
def test_an_image_is_described_as_the_float32_model_does(llm, name):
    """The vision encoder on the NPU (rcdl.llm.vision attach) and the image's rows in the model,
    the image at its own aspect ratio: the prompt's length and image rows, then 32 greedy tokens
    the same as float32's."""
    if llm.vision is None:
        pytest.skip("the model has no vision encoder (python -m rcdl.llm.vision attach)")
    if not _fp16(llm):
        pytest.skip("float32's tokens are the fp16 model's")
    pytest.importorskip("PIL")
    import pathlib
    img = pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / name
    msgs = [{"role": "user", "content": [{"type": "image", "image": str(img)},
                                         {"type": "text", "text": "Describe this image."}]}]
    n, rows, want = IMAGE_GREEDY_32[name]
    ids = llm.chat_ids(msgs)
    assert len(ids) == n and sum(t < 0 for t in ids) == rows
    llm.reset()
    out = list(llm.generate_ids(ids, max_new_tokens=32, stop_ids=[]))
    assert out == want
    llm.reset()


def test_a_very_wide_image_fits_the_encoder(llm):
    """A 9000 x 50 strip (180:1): the shorter side, clamped up to 32, would take it past the
    encoder's 576 patches (32 x 5120); the longer side is trimmed instead (32 x 4608: 144 rows)."""
    if llm.vision is None:
        pytest.skip("the model has no vision encoder (python -m rcdl.llm.vision attach)")
    Image = pytest.importorskip("PIL.Image")
    import pathlib
    photo = Image.open(pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / "bus.jpg")
    strip = np.asarray(photo.convert("RGB").resize((9000, 50)))
    ids = llm.chat_ids([{"role": "user", "content": [{"type": "image", "image": strip},
                                                     {"type": "text", "text": "Describe this image."}]}])
    assert sum(t < 0 for t in ids) == 144
    llm.reset()
    assert len(list(llm.generate_ids(ids, max_new_tokens=8, stop_ids=[]))) == 8
    llm.reset()


def test_a_tool_call_comes_back_parsed_and_its_result_is_answered(llm):
    pytest.importorskip("tokenizers")
    if not llm.chat_format.tool_format:
        pytest.skip("this model has no tool-calling format")
    msgs = [{"role": "user", "content": "What's the weather like in Beijing right now?"}]
    reply = llm.chat_message(msgs, tools=WEATHER, max_new_tokens=64)
    assert reply["content"] is None and len(reply["tool_calls"]) == 1
    fn = reply["tool_calls"][0]["function"]
    assert fn["name"] == "get_weather" and json.loads(fn["arguments"]) == {"city": "Beijing"}
    msgs += [reply, {"role": "tool", "content": json.dumps({"weather": "sunny", "temperature_c": 23})}]
    final = llm.chat_message(msgs, tools=WEATHER, max_new_tokens=64)
    assert "tool_calls" not in final and "23" in final["content"]


def test_cancel_long_prompt_and_retry(llm, monkeypatch):
    """The native callback, Python prefix cache and next generation with a real model."""
    import collections
    llm.reset()
    monkeypatch.setattr(llm, "_saved", collections.OrderedDict())
    monkeypatch.setattr(llm, "_system", set())
    ids = [7, 9, 13, 11] * 65
    opts = dict(max_new_tokens=12, stop_ids=[])
    polls = []

    def stop():
        polls.append(1)
        return len(polls) == 3  # before prefill, after 64 tokens, after 128

    m = llm.native
    assert m.feed(ids, cancelled=stop) is None
    assert len(polls) == 3 and m.position == m.rope_position == 0
    want = m.feed(ids)
    m.reset()
    assert m.feed(ids, cancelled=lambda: False).tobytes() == want.tobytes()
    llm.reset()
    monkeypatch.setattr(llm, "prefix_cache", 0)
    tokens = list(llm.generate_ids(ids, **opts))
    assert len(tokens) == opts["max_new_tokens"]
    llm.reset()
    llm.prefix_cache = 4

    def after_prefix():
        return bool(llm._saved) and stop()

    polls.clear()
    assert list(llm.generate_ids(ids, cancelled=after_prefix, save_at=7, **opts)) == []
    assert llm.position == 0 and llm._ctx == []
    assert list(llm._saved) == [tuple(ids[:7])]
    assert list(llm.generate_ids(ids, **opts)) == tokens
    assert llm.last_cached == 7
    llm.reset()

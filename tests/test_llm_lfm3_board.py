"""rcdl.llm on the board with an LFM3 model (python -m rcdl.llm.convert of LiquidAI's LFM3-1.7B).

Needs the model directory in RCDL_LLM_LFM3; skips without it. The model's own files (weights,
tokenizer, chat template) and anything generated from it stay out of this repository (they are under
the model's license): the tests that compare with Hugging Face's float32 model read its outputs from
RCDL_LLM_LFM3_REF (a prompts.json of chat prompts, their ids and greedy tokens), and skip without it.
An fp16 model's weights do not fit one NPU address space: its layers from 12 on load into a second one.
The model is loaded for four sequences (one of them for the single-sequence tests).
"""
import json
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_LFM3", "")
REF = os.environ.get("RCDL_LLM_LFM3_REF", "")

WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}},
                   "required": ["city"]}}}]
TEXT = ("The lighthouse stood at the end of a long breakwater, and every evening its keeper climbed the "
        "spiral stairs to light the lamp. Ships passing in the night relied on its beam to find the harbour "
        "entrance, and the keeper took pride in never letting it go dark. ") * 6
QUESTIONS = [" Who climbed the stairs?", " What did ships rely on at night, and why?", " Summarise it.",
             " 灯塔在哪里？"]


def _manifest():
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def llm():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted LFM3 model: set RCDL_LLM_LFM3 to its directory")
    if _manifest().get("arch") != "lfm3_hybrid":
        pytest.skip("RCDL_LLM_LFM3 is not an LFM3 model")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    split = 12 if _manifest().get("precision") == "fp16" else 0
    m = mod.load(MODEL, max_context=1024, all_logits=True, address_space_split=split, sequences=4)
    yield m
    del m  # (its NPU memory back before the next module's model: one address space serves every process)
    import gc
    gc.collect()


def _ref():
    path = os.path.join(REF, "prompts.json") if REF else ""
    if not path or not os.path.isfile(path):
        pytest.skip("no reference outputs: set RCDL_LLM_LFM3_REF to a directory with prompts.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_a_prompt_fed_as_blocks_or_token_by_token_gives_the_same_logits(llm):
    """Past the sliding window (256) and its ring (336 positions with 64-token blocks), over several
    blocks: the convolution states, the windowed and the global attention give the same bits however
    the tokens come."""
    ids = llm.encode(TEXT * 2)
    assert len(ids) > 600
    m = llm.native
    m.reset()
    block = np.array(m.feed(ids), copy=True)
    m.reset()
    for i in ids[:-1]:
        m.feed([i])
    one = np.array(m.feed(ids[-1:]), copy=True)
    m.reset()
    assert np.array_equal(block, one)


def test_a_whole_sequence_at_once_gives_feed_s_numbers(llm):
    """encode() takes each layer over the whole sequence before the next (d1's one pass); with causal
    attention its final norm's output at any position is what feeding the tokens as blocks gives, bit
    for bit (past the window and its ring, over several blocks); the context is empty after it."""
    ids = llm.encode(TEXT * 2)
    m = llm.native
    m.reset()
    m.feed(ids[:400])
    at_400 = np.array(m.last_hidden(), copy=True)
    m.feed(ids[400:])
    at_end = np.array(m.last_hidden(), copy=True)
    got = m.encode(np.array(ids, np.int32), want=np.array([399, len(ids) - 1], np.int32))
    assert m.position == 0
    assert np.array_equal(got[0], at_400) and np.array_equal(got[1], at_end)


def test_d1_s_set_mask_keeps_questions_apart(llm):
    """Under d1's set mask a question sees the state and itself on the global layers, and the earlier
    questions only through the causal layers: a question's rows change when another question is put
    before it, the state's rows change when any question changes (the state sees them all), and the
    mask is refused when a question is split."""
    ids = llm.encode(TEXT)
    q1, q2 = llm.encode(QUESTIONS[0]), llm.encode(QUESTIONS[1])
    m = llm.native
    s = len(ids)

    def run(qs):
        seq = ids + [t for q in qs for t in q]
        group = [-1] * s + [k for k, q in enumerate(qs) for _ in q]
        want = [s - 1, len(seq) - 1]
        return m.encode(np.array(seq, np.int32), state=s, group=np.array(group, np.int32), want=np.array(want, np.int32))
    alone, after = run([q2]), run([q1, q2])
    assert not np.array_equal(alone[0], after[0])  # the state sees the questions
    assert not np.array_equal(alone[1], after[1])  # through the causal layers
    assert np.array_equal(run([q1, q2]), after)  # the same bits every time
    with pytest.raises(Exception):
        seq = ids + q1 + q2 + q1
        group = [-1] * s + [0] * len(q1) + [1] * len(q2) + [0] * len(q1)
        m.encode(np.array(seq, np.int32), state=s, group=np.array(group, np.int32), want=np.array([0], np.int32))


def test_a_saved_context_restores_exactly(llm):
    """Saved past the ring's first turn, restored after the ring moved on."""
    ids = llm.encode(TEXT * 2)
    m = llm.native
    m.reset()
    m.feed(ids[:400])
    state = m.save()
    want = np.array(m.feed(ids[400:500]), copy=True)
    m.feed(ids[500:600])
    m.restore(state)
    assert m.position == 400
    got = np.array(m.feed(ids[400:500]), copy=True)
    m.reset()
    assert np.array_equal(want, got)


def test_the_chat_prompts_tokenize_as_the_reference(llm):
    """Our lfm3 dialect and tokenizer.json give Hugging Face's own prompt ids."""
    for p in _ref():
        ids = llm.chat_ids(p["messages"], enable_thinking=p["thinking"], tools=p.get("tools"))
        assert list(ids) == p["prompt_ids"], p["name"]


def test_greedy_tokens_follow_the_float32_reference(llm):
    """Thinking off: the tokens match float32's up to its first step whose top-2 margin is below 0.1
    (the engine's logits are within about 0.03 of float32's), at least 16 of them each."""
    if llm.native.precision != "fp16":
        pytest.skip("the float32 comparison is for fp16 weights")
    m = llm.native
    for p in _ref():
        if p["thinking"]:
            continue
        safe = next((i for i, g in enumerate(p["margin"]) if g < 0.1), len(p["margin"]))
        n = min(max(safe, 16), 32)
        m.reset()
        lg = m.feed(p["prompt_ids"])
        out = []
        for _ in range(n):
            x = np.array(lg, copy=True)
            x[124900] = -np.inf  # (the reference masked the end of turn, as min_new_tokens does)
            out.append(int(np.argmax(x)))
            lg = m.feed(out[-1:])
        assert out[:safe] == p["greedy"][:min(n, safe)], p["name"]
    m.reset()


def test_a_tool_call_comes_back_parsed(llm):
    msg = llm.chat_message([{"role": "user", "content": "What is the weather in Paris right now?"}], tools=WEATHER,
                           max_new_tokens=48)
    calls = msg.get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "get_weather"
    assert "paris" in json.loads(calls[0]["function"]["arguments"])["city"].lower()


def test_thinking_on_opens_the_think_block(llm):
    msg = llm.chat_message([{"role": "user", "content": "What is 17 + 25?"}], enable_thinking=True,
                           max_new_tokens=24)
    assert msg.get("reasoning_content")


def test_decode_batch_gives_each_sequence_its_own_logits(llm):
    """decode_batch over four sequences of different lengths, their sliding windows' rings turning
    during it: every row's logits are, to the bit, the ones feeding that sequence alone gives."""
    nat = llm.native
    ids = [llm.encode(TEXT + q) for q in QUESTIONS]
    alone = []
    for x in ids:
        nat.use(0)
        nat.reset()
        lg, rows = np.array(nat.feed(x), copy=True), []
        for _ in range(16):
            t = int(np.argmax(lg))
            rows.append((t, lg))
            lg = np.array(nat.feed([t]), copy=True)
        alone.append(rows)
    cur = []
    for i, x in enumerate(ids):
        nat.use(i)
        nat.reset()
        cur.append(int(np.argmax(nat.feed(x))))
    for step in range(15):
        assert cur == [alone[r][step][0] for r in range(4)], step
        out = nat.decode_batch(cur, [0, 1, 2, 3])
        for r in range(4):
            assert np.array_equal(out[r], alone[r][step + 1][1]), (step, r)
        cur = [int(np.argmax(o)) for o in out]
    assert [nat.position_of(i) for i in range(4)] == [len(x) + 15 for x in ids]
    for i in range(4):
        nat.use(i)
        nat.reset()
    nat.use(0)


def test_two_boards_are_refused_for_now():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")) or _manifest().get("arch") != "lfm3_hybrid":
        pytest.skip("no converted LFM3 model")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    with pytest.raises(Exception, match="one board"):
        mod.load(MODEL, max_context=256, front_layers=12)

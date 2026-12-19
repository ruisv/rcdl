"""A language model over two boards (LoadOptions::front / front_layers), on one: the front
board's part runs in a second process on this board, the rest here, and the results must be
those of the whole model in one process, bit for bit.

Needs the model directory in RCDL_LLM_MODEL (python -m rcdl.llm.convert), or the published one in
models/qwen3.5-0.8b-w8 (scripts/fetch_models.sh); skips without it, and with a model too large for
one board to hold its two parts and the whole model at once (the 2B).
"""
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(os.environ.get("RCDL_MODELS", os.path.join(ROOT, "models")),
                                                         "qwen3.5-0.8b-w8")
CTX = 1024
# The two parts and the whole model at once hold about twice the model's weights in NPU memory (the
# 0.8B: 1.6 GB), and an allocation fails once one board's NPU holds about 2.8 GB (each buffer's
# addresses are aligned to its size rounded up to a power of two): the 2B's 4 GB do not fit.
NPU_ROOM = 2 << 30  # (for twice the weights: the caches and the rest take a little more)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _start_front(port, layers=12):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.Popen([sys.executable, "-m", "rcdl.llm.front", MODEL, "--layers", str(layers), "--host",
                             "127.0.0.1", "--port", str(port), "--max-context", str(CTX)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        line = proc.stdout.readline()  # printed once the layers are loaded; listening follows at once
        if "for the board that connects" not in line:
            proc.kill()
            raise AssertionError(line + proc.stdout.read())
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return proc
            except OSError:
                time.sleep(0.05)
        raise AssertionError("the front process does not listen")
    except BaseException:  # (a front process left running keeps its share of the NPU's memory)
        proc.kill()
        proc.wait()
        raise


@pytest.fixture(scope="module")
def pair():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    weights = os.path.getsize(os.path.join(MODEL, "weights.safetensors"))
    if 2 * weights > NPU_ROOM:
        pytest.skip(f"the two parts and the whole model at once: twice the model's {weights / 2**30:.1f} GB of "
                    "weights in NPU memory, more than one board holds")
    pytest.importorskip("tokenizers")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    port = _free_port()
    state = {"proc": _start_front(port), "port": port}
    whole = split = None
    try:  # (stopped however the module ends: a load that fails must not leave it holding the NPU's memory)
        whole = mod.load(MODEL, max_context=CTX)
        split = mod.load(MODEL, max_context=CTX, front=f"127.0.0.1:{port}")
        yield whole, split, state, mod
    finally:
        # A load that fails leaves its traceback with pytest, and this frame in it: the model loaded
        # already must not stay there, holding its NPU memory while the modules after this one run.
        whole = split = None
        state["proc"].kill()
        state["proc"].wait()


def test_each_board_holds_its_own_layers(pair):
    whole, split, _, _ = pair
    n = whole.native.layers
    assert (whole.native.first_layer, whole.native.last_layer) == (0, n)
    assert (split.native.first_layer, split.native.last_layer) == (12, n)
    assert split.native.decode_weight_bytes < whole.native.decode_weight_bytes


def test_a_prompt_and_single_tokens_give_the_same_logits(pair):
    whole, split, _, _ = pair
    ids = [1000 + (i * 7919) % 50000 for i in range(300)]  # several blocks: two in flight on each side
    out = []
    for m in (whole, split):
        m.reset()
        rows = [m.native.feed(ids)]
        for t in (11, 12, 13):
            rows.append(m.native.feed([t]))
        rows.append(m.native.feed(ids[:70]))  # a second prompt on top
        out.append(np.stack(rows))
        m.reset()
    assert np.array_equal(out[0], out[1])


MSGS = [{"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Explain in a few sentences why the sky is blue, then why sunsets are red."}]


def test_chat_with_speculative_steps_gives_the_same_tokens(pair):
    whole, split, _, _ = pair
    replies = []
    for m in (whole, split):
        m.reset()
        m.native.reset_timing()
        ids = m.chat_ids(MSGS)
        replies.append(list(m.generate_ids(ids, max_new_tokens=96)))
        t = m.native.timing()
        if m.native.speculative:
            assert 0 < t.spec_accepted < t.spec_steps  # drafts taken and drafts rejected, both ways
    assert replies[0] == replies[1]


def test_conversations_taking_turns_resume_from_saved_contexts(pair):
    whole, split, _, _ = pair
    texts = []
    for m in (whole, split):
        m.reset()
        m._saved.clear()
        m._system.clear()
        a = list(MSGS)
        b = [MSGS[0], {"role": "user", "content": "Name three rivers of Europe."}]
        got = []
        for turn in range(2):
            for conv in (a, b):  # each resumes from its own save, on both boards
                m.native.reset_timing()
                reply = m.chat(conv, max_new_tokens=24)
                if turn:
                    assert m.native.timing().prefill_tokens < 80
                got.append(reply)
                conv += [{"role": "assistant", "content": reply}, {"role": "user", "content": "Say that more briefly."}]
        texts.append(got)
    assert texts[0] == texts[1]


def test_sampled_text_is_the_same_with_the_same_seed(pair):
    whole, split, _, _ = pair
    out = [m.chat(MSGS, max_new_tokens=40, temperature=0.8, top_p=0.9, seed=7) for m in (whole, split)]
    assert out[0] == out[1]


def test_a_front_board_that_goes_away_and_comes_back(pair):
    whole, split, state, _ = pair
    want = whole.chat(MSGS, max_new_tokens=16)
    state["proc"].kill()
    state["proc"].wait()
    with pytest.raises(RuntimeError, match="front board"):
        split.chat([{"role": "user", "content": "Are you there?"}], max_new_tokens=8)
    for _ in range(2):  # every later step fails too, rather than computing on this board's layers alone
        with pytest.raises(RuntimeError, match="front board"):
            split.native.feed([11])
    with pytest.raises(RuntimeError):  # still away: connecting fails, with a message
        split.chat(MSGS, max_new_tokens=8)
    state["proc"] = _start_front(state["port"])
    assert split.chat(MSGS, max_new_tokens=16) == want


def test_a_front_board_serves_one_board_and_checks_its_setup(pair):
    _, _, state, mod = pair
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="serving another board"):  # (the pair's is connected)
        mod.load(MODEL, max_context=CTX, front=f"127.0.0.1:{state['port']}")
    assert time.monotonic() - t0 < 30
    port = _free_port()
    other = _start_front(port, layers=6)
    try:
        with pytest.raises(RuntimeError, match="max_context"):
            mod.load(MODEL, max_context=2 * CTX, front=f"127.0.0.1:{port}")
        m = mod.load(MODEL, max_context=CTX, front=f"127.0.0.1:{port}", speculative=False)
        assert m.native.first_layer == 6  # the split is the front board's choice
    finally:
        other.kill()
        other.wait()

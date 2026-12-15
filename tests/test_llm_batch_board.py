"""Several generations at once (rcdl.llm.batch, load(sequences=4)) on the board.

Needs the model directory in RCDL_LLM_MODEL, or models/qwen3.5-0.8b-w8; skips without it. Greedy
generations together must give each one's tokens alone; the server with a batcher must give each
concurrent request the reply it gives the same request alone.
"""
import json
import os
import threading
import time
import urllib.request

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")
PROMPTS = ["Write a short poem about the sea.", "Explain what a CPU cache is.", "List five fruits and their colours.",
           "用三句话介绍长城。"]


@pytest.fixture(scope="module")
def model():
    if not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    pytest.importorskip("tokenizers")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    m = llm.load(MODEL, max_context=2048, sequences=4)
    yield m
    del m
    import gc
    gc.collect()


def test_decode_batch_gives_each_sequence_its_own_logits(model):
    """decode_batch over four sequences: every row's logits are, to the bit, the ones feeding that
    sequence alone gives, token after token."""
    nat = model.native
    ids = [model.chat_ids([{"role": "user", "content": p}]) for p in PROMPTS]
    alone = []
    for x in ids:
        nat.use(0)
        nat.reset()
        lg, rows = nat.feed(x).copy(), []
        for _ in range(16):
            t = int(np.argmax(lg))
            rows.append((t, lg))
            lg = nat.feed([t]).copy()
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
    nat.use(0)


def test_generations_together_give_each_one_s_tokens_alone(model):
    from rcdl.llm.batch import Batcher
    ids = [model.chat_ids([{"role": "user", "content": p}]) for p in PROMPTS]
    alone = [list(model.generate_ids(x, max_new_tokens=40)) for x in ids]
    b = Batcher(model)
    t0 = time.perf_counter()
    jobs = [b.submit(x, max_new_tokens=40) for x in ids]
    got = [list(j.tokens()) for j in jobs]
    dt = time.perf_counter() - t0
    print(f"\n  four together: {sum(map(len, got)) / dt:.1f} tokens/s (prompts included)")
    assert got == alone
    # one alone through the batcher: the speculative steps, the same tokens
    assert list(b.submit(ids[0], max_new_tokens=40).tokens()) == alone[0]
    b.close()


SERVER = None


@pytest.fixture(scope="module")
def server(model):
    serve = pytest.importorskip("rcdl.llm.serve")
    from http.server import ThreadingHTTPServer
    from rcdl.llm.batch import Batcher
    serve.MODEL = model
    serve.BATCHER = Batcher(model)
    serve.NAME = "test-model"
    serve.API_KEY = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
    serve.BATCHER.close()
    serve.BATCHER = None
    serve.MODEL = None


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def test_concurrent_requests_get_the_replies_they_get_alone(server):
    """Four chat requests at once (one with logprobs, one with a JSON schema), against the same
    requests one at a time."""
    schema = {"type": "object", "properties": {"fruits": {"type": "array", "items": {"type": "string"}}},
              "required": ["fruits"]}
    bodies = [{"messages": [{"role": "user", "content": p}], "max_tokens": 48} for p in PROMPTS]
    bodies[1]["logprobs"], bodies[1]["top_logprobs"] = True, 2
    bodies[2]["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
    alone = []
    t0 = time.perf_counter()
    for b in bodies:
        alone.append(_post(server + "/v1/chat/completions", b))
    t_alone = time.perf_counter() - t0
    got = [None] * 4

    def ask(i):
        got[i] = _post(server + "/v1/chat/completions", bodies[i])

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_together = time.perf_counter() - t0
    n = sum(a["usage"]["completion_tokens"] for a in alone)
    print(f"\n  {n} tokens: one at a time {n / t_alone:.1f} tokens/s, together {n / t_together:.1f}")
    for a, g in zip(alone, got):
        assert g["choices"][0]["message"] == a["choices"][0]["message"]
        assert g["usage"] == a["usage"]
    lp_a, lp_g = alone[1]["choices"][0]["logprobs"]["content"], got[1]["choices"][0]["logprobs"]["content"]
    assert [e["token"] for e in lp_g] == [e["token"] for e in lp_a]
    assert max(abs(x["logprob"] - y["logprob"]) for x, y in zip(lp_g, lp_a)) < 1e-5
    json.loads(got[2]["choices"][0]["message"]["content"])


def _photo_crops(n, seed):
    """n distinct 200 x 200 crops of the test photos, as data: URLs (each 64 rows of the prompt)."""
    import base64
    import io
    import pathlib
    from PIL import Image
    rng = np.random.default_rng(seed)
    root = pathlib.Path(__file__).resolve().parent.parent / "data" / "images"
    photos = [np.asarray(Image.open(root / f).convert("RGB")) for f in ("bird.jpg", "bus.jpg", "zidane.jpg")]
    out = []
    for i in range(n):
        a = photos[i % len(photos)]
        y, x = int(rng.integers(0, a.shape[0] - 200)), int(rng.integers(0, a.shape[1] - 200))
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(a[y:y + 200, x:x + 200])).save(buf, format="PNG")
        out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return out


def test_concurrent_requests_with_images_get_the_replies_they_get_alone(server):
    """Four requests of five images each at once: more images in flight than the model's cache of
    recent ones keeps (each request's images go with its prompt), against the same requests one
    at a time."""
    from rcdl.llm import serve
    if serve.MODEL.vision is None:
        pytest.skip("the model has no vision encoder (python -m rcdl.llm.vision attach)")
    pytest.importorskip("PIL")
    ask = {"type": "text", "text": "What do these pictures show? One sentence."}
    bodies = [{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}
                                                         for u in _photo_crops(5, seed=r)] + [ask]}],
               "max_tokens": 24} for r in range(4)]
    got = [None] * 4

    def send(i):
        got[i] = _post(server + "/v1/chat/completions", bodies[i])

    threads = [threading.Thread(target=send, args=(i,)) for i in range(4)]  # (first: no saved contexts)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    alone = [_post(server + "/v1/chat/completions", b) for b in bodies]
    for a, g in zip(alone, got):
        assert g is not None and g["choices"][0]["message"] == a["choices"][0]["message"]
        assert g["usage"] == a["usage"]

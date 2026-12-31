"""rcdl.llm.vision's image side, numpy only: the size an image is resized to (Hugging Face's
smart_resize), the patches the vision tower reads (in the order of Hugging Face's Qwen2-VL image
processor), the position table and rotary tables for any grid, the padding of the encoder's
inputs, the rotary positions of an image's rows (those of transformers' get_rope_index for one
image), and the chat template rendering of an image part (the checkpoint's Jinja template). With
a stub model (no NPU): a prompt's images on their way to the model, alone, through the batcher
and through the server. Runs anywhere numpy is installed.
"""
import importlib.util
import json
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest
from _cxx import build

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


vision = _load("rcdl_llm_vision", ROOT / "python" / "rcdl" / "llm" / "vision.py")


def test_patches_follow_the_merge_block_order():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    x = vision.patches(img)
    assert x.shape == (16, 1536) and x.dtype == np.float32
    norm = (img.astype(np.float32) / 255 - 0.5) / 0.5
    i = 0
    for bh in range(2):  # 2 x 2 merge blocks, row by row; in a block, row by row
        for bw in range(2):
            for ih in range(2):
                for iw in range(2):
                    r, c = bh * 2 + ih, bw * 2 + iw
                    p = norm[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16].transpose(2, 0, 1)  # [C, 16, 16]
                    want = np.stack([p, p], 1).reshape(-1)  # channel, frame (twice), row, column
                    np.testing.assert_allclose(x[i], want, atol=1e-6)
                    i += 1


def test_a_wide_image_s_patches_go_block_row_by_block_row():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)  # 4 x 6 patches, 2 x 3 merge blocks
    x = vision.patches(img)
    assert x.shape == (24, 1536)
    norm = (img.astype(np.float32) / 255 - 0.5) / 0.5
    rows, cols = vision.patch_rows_cols(4, 6)
    for i, (r, c) in enumerate(zip(rows, cols)):
        p = norm[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16].transpose(2, 0, 1)
        np.testing.assert_allclose(x[i], np.stack([p, p], 1).reshape(-1), atol=1e-6)
    assert list(zip(rows[:6], cols[:6])) == [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]


def test_smart_resize_is_the_processor_s():
    lo, hi = 65536, 576 * 256  # the processor's shortest_edge; the encoder's 576 patches
    assert vision.smart_resize(384, 384, lo, hi) == (384, 384)
    assert vision.smart_resize(1080, 1920, lo, hi) == (288, 512)   # 16:9 -> 18 x 32 patches
    assert vision.smart_resize(480, 640, lo, hi) == (320, 416)     # 4:3, scaled down (floor)
    assert vision.smart_resize(1080, 810, lo, hi) == (416, 320)    # 3:4
    assert vision.smart_resize(100, 100, lo, hi) == (256, 256)     # small: scaled up (ceil)
    assert vision.smart_resize(400, 300, lo, hi) == (384, 288)     # rounded (12.5 -> 12: half to even, as the processor)
    for h, w in ((1080, 1920), (480, 640), (3000, 200), (200, 3000), (37, 1111)):
        H, W = vision.smart_resize(h, w, lo, hi)
        assert H % 32 == 0 and W % 32 == 0 and H * W <= hi


def test_the_position_table_is_resampled_with_aligned_corners():
    table = np.arange(48 * 48 * 2, dtype=np.float32).reshape(48 * 48, 2)
    rows, cols = vision.patch_rows_cols(48, 48)
    np.testing.assert_array_equal(vision.pos_embed(table, 48, 48), table[rows * 48 + cols])  # same grid
    p = vision.pos_embed(table, 18, 32)
    rows, cols = vision.patch_rows_cols(18, 32)
    corner = {(0, 0): 0, (0, 31): 47, (17, 0): 47 * 48, (17, 31): 48 * 48 - 1}
    for (r, c), k in corner.items():
        i = int(np.flatnonzero((rows == r) & (cols == c))[0])
        np.testing.assert_allclose(p[i], table[k], rtol=1e-6)
    # in between: bilinear in the row and the column (table value 2 * (48 * row + col))
    i = int(np.flatnonzero((rows == 1) & (cols == 1))[0])
    np.testing.assert_allclose(p[i, 0], 2 * (48 * 47 / 17 + 47 / 31), rtol=1e-5)


def test_the_rotary_tables_turn_by_row_then_column():
    inv = np.asarray([1.0, 0.1, 0.01], np.float32)
    cos, sin = vision.rotary(inv, 4, 6)
    rows, cols = vision.patch_rows_cols(4, 6)
    assert cos.shape == (24, 12)
    for i in (0, 5, 23):
        a = np.concatenate([rows[i] * inv, cols[i] * inv])
        np.testing.assert_allclose(cos[i], np.cos(np.concatenate([a, a])), rtol=1e-6)
        np.testing.assert_allclose(sin[i], np.sin(np.concatenate([a, a])), atol=1e-7)


def test_an_image_is_padded_to_the_encoder_s_patches_and_masked(tmp_path):
    np.savez(tmp_path / "v.npz", pos_embed=np.ones((48 * 48, 8), np.float32),
             inv_freq=np.asarray([1.0, 0.5], np.float32), patches=np.int64(32))
    spec = {"file": "v.rnpu", "tables": "v.npz", "patches": 32, "min_pixels": 1024, "max_pixels": 32 * 256,
            "image_token": 7}
    v = vision.Vision(str(tmp_path), spec)
    rgb = v.prepare(np.zeros((100, 150, 3), np.uint8))
    assert rgb.shape == (64, 96, 3) and v.tokens(rgb.shape) == 6  # 4 x 6 = 24 of the 32 patches
    x, pos, cos, sin, mask = v.inputs(rgb)
    assert x.shape == (32, 1536) and pos.shape == (32, 8) and cos.shape == (32, 1, 8) and mask.shape == (1, 1, 32)
    assert not x[24:].any() and not pos[24:].any() and (cos[24:] == 1).all() and not sin[24:].any()
    assert (mask[..., :24] == 0).all() and (mask[..., 24:] == vision.MASKED).all()
    np.testing.assert_array_equal(x[:24], vision.patches(rgb))


def test_the_cpp_encoder_is_fed_what_python_feeds_it(tmp_path):
    """rcdl::llm::VisionEncoder against Vision: sizes, positions and the five inputs of the encoder."""
    exe = build(tmp_path / "vision_driver", ["src/llm/vision_encoder.cc", "src/core/status.cc",
                                             "tests/native/vision_driver.cc"],
                "-O3", "-ffp-contract=off")  # (as CMakeLists.txt builds the library's)
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "v.npz", pos_embed=rng.standard_normal((48 * 48, 24), np.float32),
             inv_freq=(1 / 10000 ** (np.arange(0, 16, 2) / 16)).astype(np.float32), patches=np.int64(576))
    spec = {"file": "v.rnpu", "tables": "v.npz", "patches": 576, "min_pixels": 65536, "max_pixels": 576 * 256,
            "image_token": 7, "mean": [0.5, 0.4, 0.45], "std": [0.5, 0.25, 0.3]}
    (tmp_path / "model.json").write_text(json.dumps({"vision": spec}))
    v = vision.Vision(str(tmp_path), spec)
    for h, w in ((480, 640), (1080, 810), (720, 1280), (100, 150), (50, 9000), (9000, 50), (33, 31), (384, 384)):
        H, W = v.prepare(np.zeros((h, w, 3), np.uint8)).shape[:2]
        rgb = rng.integers(0, 256, (H, W, 3), np.uint8)
        (tmp_path / "rgb").write_bytes(rgb.tobytes())
        r = subprocess.run([str(exe), str(tmp_path), str(h), str(w), str(tmp_path / "rgb"), str(tmp_path / "out")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert r.stdout.split() == [str(H), str(W), str(v.tokens(rgb.shape))]
        got = np.fromfile(tmp_path / "out", np.float32)
        want = [a.ravel() for a in v.inputs(rgb)] + [vision.positions(rgb.shape, 5).ravel().astype(np.float32)]
        assert got.size == sum(a.size for a in want)
        for name, a in zip(("patches", "pos", "cos", "sin", "mask", "positions"), want):
            x, got = got[:a.size], got[a.size:]
            if name in ("cos", "sin"):
                # The first frequency is 1. Check its first four rows against vector float32
                # NumPy on AArch64: even one bit matters before q and k are rounded to fp16.
                # Other NumPy builds may use a different math library.
                if (h, w) == (1080, 810):
                    ref = {"cos": [0x3F800000, 0x3F0A5140, 0xBED51132, 0xBF7D7026],
                           "sin": [0, 0x3F576AA5, 0x3F68C7B7, 0x3E1081C3]}
                    stride = 2 * (W // vision.PATCH)
                    first = x.reshape(v.capacity, -1)[[0, 2, stride, stride + 2], 0]
                    np.testing.assert_array_equal(first.view(np.uint32), ref[name])
                np.testing.assert_allclose(x, a, rtol=0, atol=1.2e-7, err_msg=f"{h} x {w} {name}")
            else:
                np.testing.assert_array_equal(x, a, err_msg=f"{h} x {w} {name}")


def test_an_image_s_rows_turn_by_row_and_column():
    p = vision.positions((128, 128, 3), 10)  # 4 x 4 merged rows
    assert p.shape == (16, 3) and p.dtype == np.int32
    assert p[0].tolist() == [10, 10, 10] and p[1].tolist() == [10, 10, 11] and p[4].tolist() == [10, 11, 10]
    assert p[-1].tolist() == [10, 13, 13]  # text after it continues at 10 + 4
    p = vision.positions((64, 128, 3), 10)  # 2 x 4 merged rows
    assert p.shape == (8, 3) and p[3].tolist() == [10, 10, 13] and p[-1].tolist() == [10, 11, 13]


def test_an_image_part_renders_as_the_template_does():
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    tpl = (ROOT / "tests" / "fixtures" / "chat_templates" / "qwen3.5.jinja").read_text()
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, ensure_ascii=False, **kw: json.dumps(x, ensure_ascii=ensure_ascii, **kw)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
    hf = env.from_string(tpl).render(messages=msgs, add_generation_prompt=True, enable_thinking=False)
    chatfmt = _load("rcdl_llm_chatfmt_v", ROOT / "python" / "rcdl" / "llm" / "_chatfmt.py")
    mark = {"type": "text", "text": "<|vision_start|><|image_pad|><|vision_end|>"}  # what Model.chat_ids puts
    ours = chatfmt.ChatFormat(dialect="qwen3.5").render(
        [{"role": "user", "content": [mark, {"type": "text", "text": "Describe this image."}]}],
        enable_thinking=False)
    assert "".join(ours) == hf


def test_smart_resize_extreme_aspect_ratio_and_small_capacity(tmp_path, monkeypatch):
    lo, hi = 65536, 576 * 256
    for h, w in ((50, 9000), (9000, 50), (100, 15000), (15000, 100), (50, 9999), (10, 1990)):
        H, W = vision.smart_resize(h, w, lo, hi)
        assert H >= 32 and W >= 32 and H % 32 == 0 and W % 32 == 0
        assert H * W <= hi

    # Vision.prepare + Vision.inputs must never exceed encoder capacity on valid aspect ratios
    np.savez(tmp_path / "v576.npz", pos_embed=np.ones((48 * 48, 8), np.float32),
             inv_freq=np.asarray([1.0, 0.5], np.float32), patches=np.int64(576))
    v576 = vision.Vision(str(tmp_path), {
        "file": "v576.rnpu", "tables": "v576.npz", "patches": 576,
        "min_pixels": lo, "max_pixels": hi, "image_token": 7})
    for shape in ((50, 9000, 3), (9000, 50, 3), (100, 15000, 3)):
        rgb = v576.prepare(np.zeros(shape, np.uint8))
        x, *_ = v576.inputs(rgb)
        assert x.shape[0] == 576

    # Small capacity (32 patches -> 8192 pixels) and min_pixels > max_pixels
    H, W = vision.smart_resize(64, 64, 65536, 32 * 256)
    assert H % 32 == 0 and W % 32 == 0 and H * W <= 32 * 256
    H, W = vision.smart_resize(100, 1500, 1024, 32 * 256)
    assert H % 32 == 0 and W % 32 == 0 and H * W <= 32 * 256

    # attach() clamps default min_pixels when capacity < 256 patches
    _import_llm_with_stub(monkeypatch)
    from rcdl.llm import vision as pkg_vision
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "model.json").write_text(json.dumps({
        "config": {"attention": {"mrope_section": [11, 11, 10]}},
        "tokenizer": {"special": {"<|image_pad|>": 7}},
    }))
    rnpu = tmp_path / "vision_128.rnpu"
    rnpu.write_bytes(b"rnpu")
    np.savez(tmp_path / "vision_128.npz", pos_embed=np.ones((4, 4), np.float32),
             inv_freq=np.asarray([1.0], np.float32), patches=np.int64(128))
    attached = pkg_vision.attach(str(model_dir), str(rnpu))
    assert attached["min_pixels"] <= attached["max_pixels"] == 128 * 256




def test_smart_resize_trims_both_sides_under_twice_factor_squared():
    # max_pixels under 2 * 32 * 32 (not a multiple of 1024: never one attach writes)
    assert vision.smart_resize(40, 40, 65536, 1061) == (32, 32)
    for hi in range(1024, 2048, 7):
        H, W = vision.smart_resize(45, 90, 65536, hi)
        assert H % 32 == 0 and W % 32 == 0 and min(H, W) >= 32 and H * W <= hi


# ── a stub model: how a prompt's images reach it, alone, through the batcher and the server ───
def _import_llm_with_stub(monkeypatch):
    """Import rcdl.llm, rcdl.llm.batch and rcdl.llm.serve without the compiled rcdl_py extension."""
    import types
    if "rcdl" not in sys.modules:
        pkg = types.ModuleType("rcdl")
        pkg.__path__ = [str(ROOT / "python" / "rcdl")]
        monkeypatch.setitem(sys.modules, "rcdl", pkg)
    import rcdl.llm as llm
    from rcdl.llm import batch, serve
    return llm, batch, serve


def _make_stub_model(llm, tmp_path, sequences=2, steps=1, step_s=0.0):
    """A Model wired to a real Vision instance and a tiny in-memory fake native backend. A
    generation gives steps - 1 tokens, then the stop id; a batched step takes step_s seconds."""
    import collections
    import threading
    import time

    np.savez(tmp_path / "v.npz", pos_embed=np.ones((48 * 48, 8), np.float32),
             inv_freq=np.asarray([1.0, 0.5], np.float32), patches=np.int64(32))
    v = vision.Vision(str(tmp_path), {
        "file": "v.rnpu", "tables": "v.npz", "patches": 32,
        "min_pixels": 1024, "max_pixels": 32 * 256, "image_token": 999})
    v.embed = lambda rgb: np.ones((v.tokens(rgb.shape), 4), np.float32)

    class FakeSampler:
        def __init__(self):
            self.n = 0

        def pick(self, row):
            self.n += 1
            return 2 if self.n >= steps else 5  # 2: the stop id

    class FakeNative:
        def __init__(self):
            self.sequences = sequences
            self.max_context = 4096
            self.vocab = 1024
            self.speculative = False
            self.rope_position = 0
            self.fed_images = 0

        def use(self, i):
            pass

        def reset(self):
            self.rope_position = 0

        def feed(self, ids, cancelled=None):
            self.rope_position += len(ids)
            return np.zeros(4, np.float32)

        def feed_sample(self, ids, sampler, cancelled=None):
            self.rope_position += len(ids)
            return sampler.pick(None)

        def sample(self, sampler):
            return sampler.pick(None)

        def feed_embeddings(self, rows, pos, image_token):
            self.fed_images += 1
            self.rope_position += int(rows.shape[0])

        def feed_mixed(self, ids, rows, pos3, image_token, cancelled=None):
            ids = [int(t) for t in ids]
            assert sum(t < 0 for t in ids) == rows.shape[0] and len(pos3) == len(ids)
            self.fed_images += sum(t < 0 and (i == 0 or ids[i - 1] != t) for i, t in enumerate(ids))
            self.rope_position = int(np.max(pos3)) + 1
            return np.zeros(4, np.float32)

        def save(self):
            return object()

        def restore(self, state):
            pass

        def decode_batch(self, toks, seqs):
            time.sleep(step_s)  # (as the native step, it lets the other threads run)
            return [np.zeros(4, np.float32) for _ in toks]

    m = object.__new__(llm.Model)
    m._m = FakeNative()
    m._vision = v
    m._lock = threading.RLock()
    m._images = collections.OrderedDict()
    m._rows = collections.OrderedDict()
    m._ctx = []
    m._seq = 0
    m._ctxs = [[] for _ in range(sequences)]
    m._saved = collections.OrderedDict()
    m._system = set()
    m.prefix_cache = 0
    m.front = ""
    m._front = False
    m.stop_ids = [2]
    m.last_logprobs = []
    m.chat_format = llm._chatfmt.ChatFormat(dialect="qwen3.5")
    m._sampler = lambda *a, **kw: FakeSampler()

    def fake_encode(text):
        parts = text.split("<|image_pad|>")
        ids = []
        for i, p in enumerate(parts):
            if p:
                ids.append(1)
            if i < len(parts) - 1:
                ids.append(999)
        return ids

    m.encode = fake_encode
    m.decode = lambda ids, skip_special_tokens=False: "ok"
    return m


def _pictures(base, n):
    """n distinct 32 x 32 images (one row each in the stub's encoder)."""
    out = []
    for i in range(base, base + n):
        a = np.zeros((32, 32, 3), np.uint8)
        a[..., 0], a[..., 1] = i % 256, i // 256
        out.append(a)
    return out


def _asking(images):
    return [{"role": "user", "content": [{"type": "image", "image": a} for a in images]
             + [{"type": "text", "text": "hi"}]}]


def test_a_prompt_carries_its_images(tmp_path, monkeypatch):
    """chat_ids' ids carry their images: 20 of them in one prompt are fed, though the model's
    cache of recent images keeps 16."""
    llm, _, _ = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    ids = m.chat_ids(_asking(_pictures(0, 20)))
    assert len(ids.images) == 20 and len(m._images) == 16
    assert list(m.generate_ids(ids, max_new_tokens=4)) == []
    assert m._m.fed_images == 20


def test_a_prompt_keeps_its_images_however_the_cache_moves_on(tmp_path, monkeypatch):
    llm, _, _ = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    ids = m.chat_ids(_asking(_pictures(0, 10)))
    m.chat_ids(_asking(_pictures(100, 20)))  # (another prompt, made before this one runs)
    assert not any(t in m._images for t in ids if t < 0)
    list(m.generate_ids(ids, max_new_tokens=4))
    assert m._m.fed_images == 10
    # Ids as a plain list find their images in the cache, while it holds them.
    plain = list(m.chat_ids(_asking(_pictures(200, 2))))
    list(m.generate_ids(plain, max_new_tokens=4))
    assert m._m.fed_images == 12
    m.chat_ids(_asking(_pictures(300, 16)))
    with pytest.raises(ValueError, match="negative ids stand for images"):
        list(m.generate_ids(plain, max_new_tokens=4))


def test_queued_prompts_keep_their_images(tmp_path, monkeypatch):
    """Prompts made first and submitted after, more images than the cache keeps among them, and
    a plain list whose images leave the cache while it waits its turn."""
    import threading
    llm, batch, _ = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=2)
    gate = threading.Event()
    prefill = m._prefill

    def held_prefill(*a, **kw):
        gate.wait(timeout=10)
        return prefill(*a, **kw)

    m._prefill = held_prefill
    prompts = [m.chat_ids(_asking(_pictures(20 * r, 10))) for r in range(3)]
    plain = list(m.chat_ids(_asking(_pictures(100, 3))))
    with batch.Batcher(m) as b:
        jobs = [b.submit(x, max_new_tokens=4) for x in prompts + [plain]]
        m.chat_ids(_asking(_pictures(200, 16)))  # (the cache moves on before any prefill)
        assert not any(t in m._images for t in plain if t < 0)
        gate.set()
        for j in jobs:
            assert list(j.tokens()) == []
    assert m._m.fed_images == 33 and len(m._images) == 16


# ── the server ──────────────────────────────────────────────────────────────────────────
def _serve(monkeypatch, serve, m, batcher=None):
    import threading
    from http.server import ThreadingHTTPServer
    monkeypatch.setattr(serve, "MODEL", m)
    monkeypatch.setattr(serve, "BATCHER", batcher)
    monkeypatch.setattr(serve, "NAME", "test-vlm")
    monkeypatch.setattr(serve, "API_KEY", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _request(srv, body):
    """(status, the raw reply body) of a POST to /v1/chat/completions."""
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def _data_url(a):
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _image_urls(images, text="describe"):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _data_url(a)}} for a in images]
             + [{"type": "text", "text": text}]}]


def test_the_server_with_a_batcher_takes_many_images_at_once(tmp_path, monkeypatch):
    """--sequences 2: six clients send requests of 6 to 10 images each, the generations take a
    few steps, so more images than the cache keeps are in flight at once; every one is fed."""
    import threading
    pytest.importorskip("PIL")
    llm, batch, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=2, steps=6, step_s=0.002)
    errors = []
    with batch.Batcher(m) as b:
        srv = _serve(monkeypatch, serve, m, b)

        def client(c):
            for r in range(5):
                status, raw = _request(srv, {"messages": _image_urls(_pictures((c * 10 + r) * 16, 6 + (c + r) % 5)),
                                             "max_tokens": 8})
                if status != 200:
                    errors.append(raw.decode())

        threads = [threading.Thread(target=client, args=(c,)) for c in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        srv.shutdown()
        srv.server_close()
    assert not errors, errors[:3]
    assert m._m.fed_images == sum(6 + (c + r) % 5 for c in range(6) for r in range(5))
    assert len(m._images) == 16


def test_the_server_takes_images_only_as_data_urls(tmp_path, monkeypatch):
    """A path, in an image part or an image_url, would be a file of the server's machine."""
    PIL_Image = pytest.importorskip("PIL.Image")
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    path = tmp_path / "local.png"
    PIL_Image.fromarray(_pictures(0, 1)[0]).save(path)
    srv = _serve(monkeypatch, serve, m)
    good = _image_urls(_pictures(0, 1))[0]["content"][0]
    try:
        for part in ({"type": "image", "image": str(path)},
                     {"type": "image_url", "image_url": {"url": str(path)}},
                     {"type": "image_url", "image_url": {"url": "file://" + str(path)}},
                     {"type": "image_url", "image_url": str(path)},
                     dict(good, image=str(path))):
            status, raw = _request(srv, {"messages": [{"role": "user", "content": [part]}], "max_tokens": 4})
            assert status == 400 and b"as a data: URL" in raw, (part, raw)
        assert m._m.fed_images == 0
        assert _request(srv, {"messages": [{"role": "user", "content": [good]}], "max_tokens": 4})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_data_url_without_an_image_is_the_request_s_error(tmp_path, monkeypatch):
    import base64
    pytest.importorskip("PIL")
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    srv = _serve(monkeypatch, serve, m)
    try:
        for url in ("data:image/png;base64," + base64.b64encode(b"not an image").decode(),
                    "data:image/png;base64,iVBORw0KGgo", "data:image/png;base64"):
            status, raw = _request(srv, {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}}]}], "max_tokens": 4})
            assert status == 400 and b"no image that can be read" in raw, (url, raw)
    finally:
        srv.shutdown()
        srv.server_close()


def test_an_error_after_a_stream_started_ends_the_stream(tmp_path, monkeypatch):
    """A request's error that comes once the reply's stream has started (from the batcher's
    thread) is an event of that stream, as the engine's are, not a second HTTP response."""
    llm, batch, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=2)

    def fails(ids, sampler=None, images=None, cancelled=None):
        raise ValueError("negative ids stand for images given in chat messages")

    m._feed = fails
    with batch.Batcher(m) as b:
        srv = _serve(monkeypatch, serve, m, b)
        try:
            msgs = [{"role": "user", "content": "hi"}]
            status, raw = _request(srv, {"messages": msgs, "max_tokens": 4, "stream": True})
            assert status == 200 and b"HTTP/1.1" not in raw
            events = [json.loads(x[6:]) for x in raw.decode().split("\n\n") if x.startswith("data: {")]
            assert events[-1] == {"error": {"message": "negative ids stand for images given in chat messages",
                                            "type": "invalid_request_error"}}
            assert raw.rstrip().endswith(b"data: [DONE]")
            status, raw = _request(srv, {"messages": msgs, "max_tokens": 4})
            assert status == 400 and json.loads(raw)["error"]["type"] == "invalid_request_error"
        finally:
            srv.shutdown()
            srv.server_close()


# ── LFM3-VL: a tower in pieces, its convolutions on the CPU between them ────────────────────
def _raster_conv(x, taps):
    """A 3 x 3 depthwise convolution (zero padding) over a raster grid [gh, gw, C]."""
    gh, gw, _ = x.shape
    p = np.zeros((gh + 2, gw + 2, x.shape[2]), np.float64)
    p[1:-1, 1:-1] = x
    return sum(taps[t] * p[t // 3:t // 3 + gh, t % 3:t % 3 + gw] for t in range(9))


@pytest.mark.parametrize("gh,gw", [(2, 2), (4, 6), (6, 4), (18, 32), (26, 20)])
def test_the_gated_convolution_runs_on_the_grid_of_merge_ordered_rows(gh, gw):
    rng = np.random.default_rng(gh * 100 + gw)
    C, n = 8, gh * gw
    bx = rng.standard_normal((n + 12, C)).astype(np.float32)  # (12 rows of padding)
    c = rng.standard_normal((n + 12, C)).astype(np.float32)
    taps = rng.standard_normal((9, C)).astype(np.float32)
    rows, cols = vision.patch_rows_cols(gh, gw)
    raster = np.zeros((gh, gw, C))
    raster[rows, cols] = bx[:n]
    want = c[:n] * _raster_conv(raster, taps)[rows, cols]
    z = vision.gated_conv_reference(bx, c, taps, gh, gw)
    np.testing.assert_allclose(z[:n], want, rtol=1e-5, atol=1e-5)
    assert (z[n:] == 0).all()
    nb = vision.conv_grid(gh, gw)
    assert (nb[:, 4] == np.arange(n)).all()  # the centre tap is the patch itself
    assert ((nb >= 0).sum(1) == 9).sum() == (gh - 2) * (gw - 2)  # inner patches see all nine


def test_the_native_gated_convolution_matches_numpy():
    rcdl_py = pytest.importorskip("rcdl_py")
    rng = np.random.default_rng(1)
    for gh, gw, C in ((2, 2, 8), (18, 32, 1024), (26, 20, 1024), (48, 48, 64)):
        n = gh * gw
        bx, c = (rng.standard_normal((n + 4, C)).astype(np.float32) for _ in range(2))
        taps = rng.standard_normal((9, C)).astype(np.float32)
        z = rcdl_py.llm_vision_conv(bx, c, taps, gh, gw)
        np.testing.assert_allclose(z, vision.gated_conv_reference(bx, c, taps, gh, gw), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        rcdl_py.llm_vision_conv(bx, c, taps, 3, 2)  # odd side
    with pytest.raises(ValueError):
        rcdl_py.llm_vision_conv(bx[:10], c[:10], taps, 48, 48)  # fewer rows than patches


LFM3_TYPES = ["conv", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
              "full_attention", "conv", "full_attention", "conv", "full_attention", "conv"]


def test_the_lfm3_tower_splits_at_each_convolution():
    plan = vision.lfm3_plan(LFM3_TYPES)
    assert len(plan) == 9  # 8 convolutions
    assert plan[0] == (None, [], 0) and plan[1] == (0, [], 1) and plan[2] == (1, [2], 3)
    assert plan[-1] == (13, [], None)
    assert [bool(p[1]) for p in plan] == [False, False] + [True] * 6 + [False]
    assert sorted(j for p in plan for j in p[1]) == [i for i, t in enumerate(LFM3_TYPES) if t != "conv"]
    with pytest.raises(ValueError):
        vision.lfm3_plan(["conv", "sliding_attention"])


def _lfm3_model(tmp_path, capacity=64):
    model = tmp_path / "m"
    model.mkdir()
    (model / "model.json").write_text(json.dumps({
        "arch": "lfm3_hybrid", "config": {}, "tokenizer": {"special": {"<|image|>": 125030}}}))
    plan = vision.lfm3_plan(LFM3_TYPES)
    for k in range(len(plan)):
        (tmp_path / f"vision_{capacity}_p{k}.rnpu").write_bytes(b"rnpu%d" % k)
    np.savez(tmp_path / f"vision_{capacity}.npz", kind="lfm3", conv_taps=np.ones((8, 9, 4), np.float32),
             inv_freq=np.asarray([1.0, 0.1], np.float32), patches=np.int64(capacity), pieces=np.int64(len(plan)),
             attention=np.array([bool(p[1]) for p in plan]), head_dim=np.int64(8))
    return model


def test_an_lfm3_encoder_attaches_with_its_pieces(tmp_path, monkeypatch):
    _import_llm_with_stub(monkeypatch)
    from rcdl.llm import vision as pkg_vision
    model = _lfm3_model(tmp_path)
    spec = pkg_vision.attach(str(model), str(tmp_path / "vision_64_p0.rnpu"))
    assert spec["kind"] == "lfm3" and spec["image_token"] == 125030 and spec["patches"] == 64
    assert spec["pieces"] == [f"vision_64_p{k}.rnpu" for k in range(9)]
    assert spec["placeholder"] == "<|vision_start|><|image|><|vision_end|>"
    assert spec["max_pixels"] == 64 * 256 and spec["attention"][2] and not spec["attention"][1]
    m = json.loads((model / "model.json").read_text())
    assert set(m["files"]) == set(spec["pieces"]) | {"vision_64.npz"}
    notice = " ".join((model / "NOTICE.md").read_text().split())  # (Liquid AI's license: the changed files named)
    assert "LFM Open License v1.0" in notice and "`vision_64_p0.rnpu` to `vision_64_p8.rnpu`" in notice
    assert "9 pieces" in notice and "an LFM3-VL checkpoint" in notice
    (tmp_path / "vision_64_p5.rnpu").unlink()
    with pytest.raises(ValueError, match="p5"):
        pkg_vision.attach(str(model), str(tmp_path / "vision_64_p0.rnpu"))


def test_an_lfm3_image_takes_one_position_per_row_and_padded_inputs(tmp_path, monkeypatch):
    _import_llm_with_stub(monkeypatch)
    from rcdl.llm import vision as pkg_vision
    model = _lfm3_model(tmp_path)
    spec = pkg_vision.attach(str(model), str(tmp_path / "vision_64_p0.rnpu"))
    v = pkg_vision.open_vision(str(model), spec)
    assert isinstance(v, pkg_vision.Lfm3Vision)
    p = v.positions((128, 64, 3), 10)  # 8 x 4 patches -> 8 rows
    np.testing.assert_array_equal(p, np.repeat(np.arange(10, 18, dtype=np.int32)[:, None], 3, 1))
    rgb = np.random.default_rng(0).integers(0, 256, (128, 64, 3), dtype=np.uint8)
    x, cos, sin, mask = v.inputs(rgb)
    assert x.shape == (64, 1536) and cos.shape == sin.shape == (64, 1, 8) and mask.shape == (1, 1, 64)
    np.testing.assert_array_equal(x[:32], vision.patches(rgb))
    assert (x[32:] == 0).all() and (mask[..., :32] == 0).all() and (mask[..., 32:] == vision.MASKED).all()
    c, s = vision.rotary(np.asarray([1.0, 0.1], np.float32), 8, 4)
    np.testing.assert_array_equal(cos[:32, 0], c)
    assert (cos[32:] == 1).all() and (sin[32:] == 0).all()
    with pytest.raises(ValueError, match="kind"):
        pkg_vision.open_vision(str(model), dict(spec, kind="other"))


@pytest.mark.parametrize("noticed", [True, False])
def test_attaching_an_encoder_states_it_in_the_notice(tmp_path, noticed):
    """A folder that says what was changed (NOTICE.md) names the encoder made here; others get no notice."""
    pkg = types.ModuleType("rcdl_llm_t")  # (vision.attach takes its notice from .convert)
    pkg.__path__ = [str(ROOT / "python" / "rcdl" / "llm")]
    sys.modules["rcdl_llm_t"] = pkg
    vis = _load("rcdl_llm_t.vision", ROOT / "python" / "rcdl" / "llm" / "vision.py")
    d, src = tmp_path / "model", tmp_path / "enc"
    d.mkdir()
    src.mkdir()
    (d / "model.json").write_text(json.dumps({
        "precision": "w8", "source": {"name": "a/b"}, "config": {"attention": {"mrope_section": [1, 1, 1]}},
        "tokenizer": {"special": {"<|image_pad|>": 7}}, "files": {"weights.safetensors": "0", "tokenizer.json": "0"}}))
    if noticed:
        (d / "NOTICE.md").write_text("old")
    (src / "vision_2048.rnpu").write_bytes(b"x")
    np.savez(src / "vision_2048.npz", patches=2048)
    for _ in range(2):  # (attached again: still not "copied from the checkpoint")
        vis.attach(str(d), str(src / "vision_2048.rnpu"))
    assert (d / "NOTICE.md").exists() == noticed
    if noticed:
        text = " ".join((d / "NOTICE.md").read_text().split())
        changed, copied = text.split("Copied unchanged from the checkpoint: ")
        assert "`vision_2048.rnpu`" in changed and "`vision_2048.npz`" in changed and copied == "`tokenizer.json`."


def test_qwen3_vl_deepstack_attaches_and_feeds_multi_image(tmp_path, monkeypatch):
    import collections
    llm, _, _ = _import_llm_with_stub(monkeypatch)
    from rcdl.llm import vision as pkg_vision

    model_dir = tmp_path / "qwen3_vl"
    model_dir.mkdir()
    (model_dir / "model.json").write_text(json.dumps({
        "arch": "qwen3_dense",
        "config": {"attention": {"mrope_section": [4, 2, 2], "mrope_interleaved": True}},
        "tokenizer": {"chat_dialect": "qwen3-instruct", "special": {"<|image_pad|>": 999}},
    }))
    rnpu = tmp_path / "vision_32.rnpu"
    rnpu.write_bytes(b"rnpu")
    np.savez(tmp_path / "vision_32.npz", pos_embed=np.ones((48 * 48, 8), np.float32),
             inv_freq=np.asarray([1.0, 0.5], np.float32), patches=np.int64(32),
             deepstack_visual_indexes=np.asarray([5, 11, 17], np.int64))
    spec = pkg_vision.attach(str(model_dir), str(rnpu), min_pixels=1024)
    assert spec["kind"] == "qwen3_vl" and spec["deepstack"] == 3
    assert spec["deepstack_visual_indexes"] == [5, 11, 17]
    v = pkg_vision.open_vision(str(model_dir), spec)
    assert isinstance(v, pkg_vision.Vision) and v.deepstack == 3
    assert json.loads((model_dir / "model.json").read_text())["version"] == 3
    for change in ({"deepstack": 2}, {"kind": "qwen3.5"}, {"deepstack_visual_indexes": [5, 17, 11]},
                   {"deepstack_visual_indexes": [5, 11, 18]}, {"deepstack_visual_indexes": None}):
        with pytest.raises(ValueError, match="DeepStack"):
            pkg_vision.open_vision(str(model_dir), {**spec, **change})

    calls = {"infer": 0, "ds": None, "rows": None}

    class FakeEngine:
        def infer(self, ins):
            calls["infer"] += 1
            base = np.full((8, 4), float(calls["infer"]), np.float32)
            return [base, base + 10.0, base + 20.0, base + 30.0]

    v._engine = FakeEngine()
    rgb = np.zeros((32, 32, 3), np.uint8)
    emb, ds = v.embed_with_deepstack(rgb)
    assert emb.shape == (1, 4) and ds.shape == (3, 1, 4)
    np.testing.assert_array_equal(ds[0], emb + 10.0)
    np.testing.assert_array_equal(ds[2], emb + 30.0)
    assert calls["infer"] == 1
    np.testing.assert_array_equal(v.embed(rgb), emb + 1.0)
    assert calls["infer"] == 2

    # Multi-image prompt through Model._feed passes deepstack concatenated on token axis.
    m = _make_stub_model(llm, tmp_path, sequences=1)
    m._vision = v
    m._deepstack = collections.OrderedDict()
    m.chat_format = llm._chatfmt.ChatFormat(dialect="qwen3-instruct")
    orig_mixed = m._m.feed_mixed

    def check_mixed(ids, rows, pos3, image_token, deepstack=None):
        calls["rows"] = rows.copy()
        calls["ds"] = deepstack.copy() if deepstack is not None else None
        return orig_mixed(ids, rows, pos3, image_token)

    m._m.feed_mixed = check_mixed
    calls["infer"] = 0
    ids = m.chat_ids(_asking(_pictures(0, 2)))
    list(m.generate_ids(ids, max_new_tokens=2))
    assert calls["rows"].shape == (2, 4) and calls["ds"].shape == (3, 2, 4)
    np.testing.assert_array_equal(calls["ds"][0, 0], np.full(4, 11.0, np.float32))
    np.testing.assert_array_equal(calls["ds"][2, 1], np.full(4, 32.0, np.float32))
    # Re-feeding hits cache (no extra ViT inference).
    assert calls["infer"] == 2
    list(m.generate_ids(ids, max_new_tokens=2))
    assert calls["infer"] == 2

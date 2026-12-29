"""CPU-only Unlimited-SVG regressions. No downloaded checkpoint or NPU required."""
import json
import platform
import struct
import subprocess

import numpy as np
import pytest
from _cxx import build


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    if platform.system() != "Linux":
        pytest.skip("uses the Linux CPU kernels")
    return build(tmp_path_factory.mktemp("svg")/"driver", [
        "tests/native/unlimited_svg_driver.cc", "src/llm/tokenizer.cc", "src/llm/weights.cc",
        "src/llm/image.cc", "src/npu/cpu_ops.cc", "src/core/status.cc",
    ], "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", "-pthread")


def invoke(driver, *args, error=None):
    p = subprocess.run([driver, *map(str, args)], capture_output=True, timeout=40)
    assert p.returncode == int(error is not None), p.stderr
    if error:
        assert error in p.stderr.decode()
    return p.stdout


def test_config(driver, tmp_path):
    u = {"image_size": 1024, "text": {"hidden": 1280, "layers": 12, "top_k": 6}}
    m = {"arch": "unlimited_svg", "precision": "w8", "unlimited_svg": u}
    path = tmp_path/"model.json"
    path.write_text(json.dumps(m))
    invoke(driver, "config", tmp_path)
    for key, value, message in [
        ("text", [], "object"), ("image_token_id", 129280, "token id"), ("eos_id", 0, "token id"),
        ("text", {"hidden": 1280.5}, "hidden"), ("text", {"heads": "10"}, "heads"),
        ("text", {"layers": 1e30}, "layers"), ("text", {"norm_topk_prob": True}, "norm_topk_prob"),
        ("sam", {"global_attn_indexes": [2, 5, 8, 10]}, "global_attn_indexes"),
        ("clip", {"heads": 12}, "heads"), ("projector", {"type": "mlp"}, "type"),
    ]:
        path.write_text(json.dumps(dict(m, unlimited_svg={**u, key: value})))
        invoke(driver, "config", tmp_path, error=message)


def test_context_budget(driver):
    assert invoke(driver, "limit", 276, -1, 8192) == b"7916\n"
    assert invoke(driver, "limit", 276, 24, 300) == b"24\n"
    for t, n, cap, msg in [(276, 2147483647, 8192, "exceeds"), (277, 1, 276, "no room"),
                           (276, -1, 276, "no room"), (276, -2, 300, "positive"),
                           (276, 0, 300, "positive"), (276, 1, 32769, "32768")]:
        invoke(driver, "limit", t, n, cap, error=msg)


@pytest.mark.parametrize("experts", [1, 2])
def test_weight_axes(driver, tmp_path, experts):
    path = tmp_path/"text.safetensors"
    count = experts * 3
    prefix = [] if experts == 1 else [experts]
    q = np.arange(count * 4, dtype=np.int8)
    scales = np.arange(1, count + 1, dtype="<f4")
    def put(shape, scale_shape):
        header = {"q": {"dtype": "I8", "shape": shape, "data_offsets": [0, q.nbytes]},
                  "q.scale": {"dtype": "F32", "shape": scale_shape, "data_offsets": [q.nbytes, q.nbytes+scales.nbytes]}}
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        path.write_bytes(struct.pack("<Q", len(data)) + data + q.tobytes() + scales.tobytes())
    put([*prefix, 3, 4], [*prefix, 3])
    invoke(driver, "weights", path, experts)
    put([*prefix, 4, 3], [*prefix, 3])
    invoke(driver, "weights", path, experts, error="shape")
    put([*prefix, 3, 4], [*prefix, 1, 3])
    invoke(driver, "weights", path, experts, error="shape")
    for bad in [0, np.nan, -1]:
        scales[0] = bad
        put([*prefix, 3, 4], [*prefix, 3])
        invoke(driver, "weights", path, experts, error="positive finite")


def test_prompt_positions(driver, tmp_path):
    path = tmp_path/"tokenizer.json"
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": {" ": 1, "S": 2, "V": 3, "G": 4, ":": 5}}}))
    expected = [1, 0] + [128815] * 273 + [1, 2, 3, 4, 5]
    for prompt in ["SVG:", "<image> SVG:"]:
        assert list(map(int, invoke(driver, "prompt", path, prompt).split())) == expected
    actual = list(map(int, invoke(driver, "prompt", path, "S<image>:").split()))
    assert actual == [2, 0, 2] + [128815] * 273 + [5]
    invoke(driver, "prompt", path, "<image> <image>", error="one <image>")


def test_split_codepoints_stream_exactly_once(driver, tmp_path):
    path = tmp_path/"tokenizer.json"
    # The GPT-2 ByteLevel table maps non-printable bytes above U+00ff.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    vocab = {chr(b): b for b in visible}
    vocab.update({chr(256+i): b for i, b in enumerate(b for b in range(256) if b not in visible)})
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab}, "decoder": {"type": "ByteLevel"}}))
    payload = "<text>湖🌄é</text>".encode()
    assert invoke(driver, "stream", path, *payload) == payload
    assert invoke(driver, "stream", path, 0xE4, 0xB8) == "�".encode()


def test_patch_order_and_padding(driver, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    ImageOps = pytest.importorskip("PIL.ImageOps")
    pixels = np.random.default_rng(4).integers(0, 256, (57, 89, 3), dtype=np.uint8)
    im = Image.fromarray(pixels)
    path = tmp_path/"input.ppm"
    im.save(path)
    reference = np.asarray(ImageOps.pad(im, (1024,1024), method=Image.Resampling.BICUBIC,
                                        color=(127,127,127)), np.float32)
    expected = reference.reshape(64,16,64,16,3).transpose(0,2,4,1,3).reshape(-1)/127.5 - 1
    got = np.frombuffer(invoke(driver, "patches", path), np.float32)
    np.testing.assert_allclose(got, expected, atol=1e-7, rtol=0)


def test_projector_rows_and_quantizer(driver):
    invoke(driver, "rows")
    invoke(driver, "rows", "short", error="separator")
    invoke(driver, "quant")
    invoke(driver, "quant", "nan", error="non-finite")


def test_causal_attention_across_query_blocks(driver):
    n,d = 515,8
    i = np.arange(n*d)
    q = ((i % 7 - 3) / 4).reshape(n,d)
    kt = ((i % 13 - 6) / 8).reshape(d,n)
    v = ((i % 17 - 8) / 4).reshape(n,d)
    scores = q @ kt / np.sqrt(d)
    scores[np.triu_indices(n,1)] = -np.inf
    prob = np.exp(scores - scores.max(axis=1,keepdims=True))
    want = (prob / prob.sum(axis=1,keepdims=True)) @ v
    got = np.frombuffer(invoke(driver,"attention"),np.float32).reshape(n,d)
    np.testing.assert_allclose(got,want,atol=2e-6,rtol=0)


def test_sam_padded_windows_and_clip_class_token(driver):
    invoke(driver, "towers")

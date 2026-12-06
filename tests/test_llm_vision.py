"""rcdl.llm.vision's image side, numpy only: the size an image is resized to (Hugging Face's
smart_resize), the patches the vision tower reads (in the order of Hugging Face's Qwen2-VL image
processor), the position table and rotary tables for any grid, the padding of the encoder's
inputs, the rotary positions of an image's rows (those of transformers' get_rope_index for one
image), and the chat template rendering of an image part (the checkpoint's Jinja template). Runs
anywhere numpy is installed.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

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

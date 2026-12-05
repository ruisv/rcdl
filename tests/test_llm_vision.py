"""rcdl.llm.vision's image side, numpy only: the patches the vision tower reads (in the order of
Hugging Face's Qwen2-VL image processor) and the rotary positions of an image's rows (those of
transformers' get_rope_index for one image), and the chat template rendering of an image part
(the checkpoint's Jinja template). Runs anywhere numpy is installed.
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


def test_an_image_s_rows_turn_by_row_and_column():
    p = vision.positions(128, 10)  # 4 x 4 merged rows
    assert p.shape == (16, 3) and p.dtype == np.int32
    assert p[0].tolist() == [10, 10, 10] and p[1].tolist() == [10, 10, 11] and p[4].tolist() == [10, 11, 10]
    assert p[-1].tolist() == [10, 13, 13]  # text after it continues at 10 + 4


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

"""rcdl.llm.convert: the rotations are exact changes of basis, and a small synthetic Qwen3.5
checkpoint converts to the layout the engine reads (fp16 and w8). numpy only."""
import importlib.util
import json
import pathlib
import struct
import sys

import pytest

np = pytest.importorskip("numpy")

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("rcdl_llm_convert", ROOT / "python" / "rcdl" / "llm" / "convert.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cv = _load()


def _hadamard(n):
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def test_fwht_is_the_sylvester_hadamard_product():
    x = np.random.default_rng(1).standard_normal((3, 64))
    np.testing.assert_allclose(cv.fwht(x, 1), x @ _hadamard(64), atol=1e-12)
    np.testing.assert_allclose(cv.fwht(x.T, 0), (x @ _hadamard(64)).T, atol=1e-12)


def test_rotations_leave_every_product_unchanged():
    rng = np.random.default_rng(2)
    r = cv.Rotation(64, 32, 32, 7 * 16, seed=1)
    assert (r.m, r.block) == (7, 16)
    Q = np.diag(r.s0) @ _hadamard(64) / 8
    W, g, h = rng.standard_normal((10, 64)), rng.random(64) + 0.5, rng.standard_normal((5, 64))
    np.testing.assert_allclose((h * g) @ W.T, (h @ Q) @ r.reader(W, g).T, atol=1e-10)  # readers
    Wo, y = rng.standard_normal((64, 32)), rng.standard_normal((5, 32))
    np.testing.assert_allclose((y @ Wo.T) @ Q, y @ r.writer(Wo).T, atol=1e-10)  # writers
    R = np.diag(r.s_out) @ _hadamard(32) / np.sqrt(32)  # online, as the engine applies it
    np.testing.assert_allclose(y @ R, cv.fwht(y * r.s_out, 1) / np.sqrt(32), atol=1e-12)
    np.testing.assert_allclose(y @ Wo.T, (y @ R) @ r.online(Wo, r.s_out).T, atol=1e-10)
    Rd = np.kron(r.o_down, np.diag(r.s_down) @ _hadamard(16) / 4)
    Wd, z = rng.standard_normal((64, 112)), rng.standard_normal((4, 112))
    np.testing.assert_allclose(z @ Wd.T, (z @ Rd) @ r.online_down(Wd).T, atol=1e-10)
    gf = rng.random(64) + 0.5  # the final norm's factor in the rotated basis
    np.testing.assert_allclose(h @ (Q.T @ np.diag(gf) @ Q), cv.fwht(cv.fwht(h, 1) * gf, 1) / 64, atol=1e-10)


def test_w8_rounds_each_row_to_its_own_scale():
    W = np.random.default_rng(3).standard_normal((6, 40))
    q, s = cv.to_w8(W)
    assert q.dtype == np.int8 and np.abs(q).max() == 127
    assert np.abs(q * s[:, None].astype(np.float64) - W).max() <= s.max() / 2 + 1e-7


def _tiny_checkpoint(d):
    rng = np.random.default_rng(4)
    H, I, V, L = 64, 112, 96, 4
    text = {"hidden_size": H, "intermediate_size": I, "vocab_size": V, "num_hidden_layers": L,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "attn_output_gate": True,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25}, "max_position_embeddings": 4096}
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": text}))
    t = {}
    p = "model.language_model."
    t[p + "embed_tokens.weight"] = rng.standard_normal((V, H))
    t[p + "norm.weight"] = rng.standard_normal(H) * 0.1
    kd, vd = 2 * 16, 2 * 16
    for i in range(L):
        q = f"{p}layers.{i}."
        t[q + "input_layernorm.weight"] = rng.standard_normal(H) * 0.1
        t[q + "post_attention_layernorm.weight"] = rng.standard_normal(H) * 0.1
        t[q + "mlp.gate_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.up_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.down_proj.weight"] = rng.standard_normal((H, I))
        if i < 3:
            a = q + "linear_attn."
            t[a + "in_proj_qkv.weight"] = rng.standard_normal((2 * kd + vd, H))
            t[a + "in_proj_z.weight"] = rng.standard_normal((vd, H))
            t[a + "in_proj_a.weight"] = rng.standard_normal((2, H))
            t[a + "in_proj_b.weight"] = rng.standard_normal((2, H))
            t[a + "conv1d.weight"] = rng.standard_normal((2 * kd + vd, 1, 4))
            t[a + "A_log"] = rng.standard_normal(2)
            t[a + "dt_bias"] = rng.standard_normal(2)
            t[a + "norm.weight"] = rng.random(16) + 0.5
            t[a + "out_proj.weight"] = rng.standard_normal((H, vd))
        else:
            a = q + "self_attn."
            t[a + "q_proj.weight"] = rng.standard_normal((2 * 2 * 16, H))
            t[a + "k_proj.weight"] = rng.standard_normal((16, H))
            t[a + "v_proj.weight"] = rng.standard_normal((16, H))
            t[a + "o_proj.weight"] = rng.standard_normal((H, 2 * 16))
            t[a + "q_norm.weight"] = rng.standard_normal(16) * 0.1
            t[a + "k_norm.weight"] = rng.standard_normal(16) * 0.1
    # the multi-token-prediction layer: fc over [embedding | hidden], one attention layer, norms
    t["mtp.fc.weight"] = rng.standard_normal((H, 2 * H))
    for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        t[f"mtp.{n}.weight"] = rng.standard_normal(H) * 0.1
    q = "mtp.layers.0."
    t[q + "input_layernorm.weight"] = rng.standard_normal(H) * 0.1
    t[q + "post_attention_layernorm.weight"] = rng.standard_normal(H) * 0.1
    t[q + "mlp.gate_proj.weight"] = rng.standard_normal((I, H))
    t[q + "mlp.up_proj.weight"] = rng.standard_normal((I, H))
    t[q + "mlp.down_proj.weight"] = rng.standard_normal((H, I))
    a = q + "self_attn."
    t[a + "q_proj.weight"] = rng.standard_normal((2 * 2 * 16, H))
    t[a + "k_proj.weight"] = rng.standard_normal((16, H))
    t[a + "v_proj.weight"] = rng.standard_normal((16, H))
    t[a + "o_proj.weight"] = rng.standard_normal((H, 2 * 16))
    t[a + "q_norm.weight"] = rng.standard_normal(16) * 0.1
    t[a + "k_norm.weight"] = rng.standard_normal(16) * 0.1
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    tok = {"added_tokens": [{"id": 90, "content": "<|endoftext|>"}, {"id": 91, "content": "<|im_end|>"}]}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    return t


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


@pytest.mark.parametrize("precision,rotate", [("fp16", True), ("w8", True), ("w8", False)])
def test_a_small_checkpoint_converts_to_the_engine_layout(tmp_path, precision, rotate):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_checkpoint(src)
    m = cv.convert(str(src), str(dst), precision, rotate)
    head = _header(dst / "weights.safetensors")
    lin = "I8" if precision == "w8" else "F16"
    assert head["embed"]["dtype"] == lin and head["embed"]["shape"] == [96, 64]
    assert head["l0.in_proj"]["shape"] == [(2 * 32 + 32) + 32 + 2 + 2, 64]  # qkv | z | a | b
    assert head["l3.qkv"]["shape"] == [2 * 16 + 2 * 16 + 16 + 16, 64]  # q | gate | k | v
    assert head["l0.gate_up"]["shape"] == [224, 64] and head["l0.down"]["shape"] == [64, 112]
    assert m["tokenizer"]["stop_ids"] == [91, 90]
    assert m["config"]["mtp"]["layers"] == 1
    assert head["mtp.fc"]["shape"] == [64, 128] and head["mtp.qkv"]["shape"] == [96, 64]
    assert head["mtp.norm_e"]["dtype"] == "F32" and "mtp.final_norm" in head
    if precision == "w8":
        assert head["l0.in_proj.scale"]["dtype"] == "F32"
        assert ("rot.s0" in head) == rotate
        assert m["config"]["quant"]["norms_folded"] == rotate
        assert m["config"]["quant"]["down_blocks"] == ([7, 16] if rotate else None)

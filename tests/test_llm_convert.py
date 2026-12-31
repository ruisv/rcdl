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


def test_a_residual_width_that_is_not_a_power_of_2_rotates_in_blocks():
    """4B: hidden 2560 = 5 x 512, Q = kron(O_5, diag(s) H_512 / sqrt(512)); here 96 = 3 x 32."""
    rng = np.random.default_rng(3)
    r = cv.Rotation(96, 32, 32, 3 * 32, seed=2)
    assert (r.r0, r.s0.size) == (3, 32)
    Q = np.kron(r.o0, np.diag(r.s0) @ _hadamard(32) / np.sqrt(32))
    np.testing.assert_allclose(Q @ Q.T, np.eye(96), atol=1e-12)
    W, g, h = rng.standard_normal((10, 96)), rng.random(96) + 0.5, rng.standard_normal((5, 96))
    np.testing.assert_allclose((h * g) @ W.T, (h @ Q) @ r.reader(W, g).T, atol=1e-10)
    Wo, y = rng.standard_normal((96, 32)), rng.standard_normal((5, 32))
    np.testing.assert_allclose((y @ Wo.T) @ Q, y @ r.writer(Wo).T, atol=1e-10)
    # The engine's final norm in the rotated basis, x Q^T diag(g) Q: the signs cancel; per block a
    # transform, O mixes the blocks, the factor, O^T mixes them back, a transform again.
    gf = rng.random(96) + 0.5
    u = cv.fwht(h.reshape(5, 3, 32), -1) / np.sqrt(32)
    v = np.einsum("ik,nkb->nib", r.o0, u) * gf.reshape(3, 32)
    z = np.einsum("ij,nib->njb", r.o0, v)
    np.testing.assert_allclose(h @ (Q.T @ np.diag(gf) @ Q), (cv.fwht(z, -1) / np.sqrt(32)).reshape(5, 96), atol=1e-10)
    # a power-of-2 width keeps the plain form (and the models converted before)
    assert cv.Rotation(64, 32, 32, 112).o0 is None


def test_w8_rounds_each_row_to_its_own_scale():
    W = np.random.default_rng(3).standard_normal((6, 40))
    q, s = cv.to_w8(W)
    assert q.dtype == np.int8 and np.abs(q).max() == 127
    assert np.abs(q * s[:, None].astype(np.float64) - W).max() <= s.max() / 2 + 1e-7


def _tiny_checkpoint(d, H=64, kh=2, vh=2, I=112):
    rng = np.random.default_rng(4)
    V, L = 96, 4
    text = {"hidden_size": H, "intermediate_size": I, "vocab_size": V, "num_hidden_layers": L,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True, "linear_num_key_heads": kh, "linear_num_value_heads": vh,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "attn_output_gate": True,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0],
                                "mrope_interleaved": True}, "max_position_embeddings": 4096}
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": text}))
    t = {}
    p = "model.language_model."
    t[p + "embed_tokens.weight"] = rng.standard_normal((V, H))
    t[p + "norm.weight"] = rng.standard_normal(H) * 0.1
    kd, vd = kh * 16, vh * 16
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
            t[a + "in_proj_a.weight"] = rng.standard_normal((vh, H))
            t[a + "in_proj_b.weight"] = rng.standard_normal((vh, H))
            t[a + "conv1d.weight"] = rng.standard_normal((2 * kd + vd, 1, 4))
            t[a + "A_log"] = rng.standard_normal(vh)
            t[a + "dt_bias"] = rng.standard_normal(vh)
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
    assert m["config"]["attention"]["mrope_section"] == [1, 1, 0] and m["config"]["attention"]["mrope_interleaved"]
    assert head["mtp.fc"]["shape"] == [64, 128] and head["mtp.qkv"]["shape"] == [96, 64]
    assert head["mtp.norm_e"]["dtype"] == "F32" and "mtp.final_norm" in head
    if precision == "w8":
        assert head["l0.in_proj.scale"]["dtype"] == "F32"
        assert ("rot.s0" in head) == rotate
        assert m["config"]["quant"]["norms_folded"] == rotate
        assert m["config"]["quant"]["down_blocks"] == ([7, 16] if rotate else None)


def test_w4_takes_the_body_from_the_quantized_export(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_checkpoint(src, I=128)
    rng = np.random.default_rng(5)
    exp = []
    shapes = {"in_proj_qkv": 96, "in_proj_z": 32, "in_proj_a": 2, "in_proj_b": 2, "out_proj": 64, "q_proj": 64,
              "k_proj": 16, "v_proj": 16, "o_proj": 64, "gate_proj": 128, "up_proj": 128, "down_proj": 64}
    for i in range(4):
        kinds = (["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] if i < 3 else
                 ["q_proj", "k_proj", "v_proj", "o_proj"]) + ["gate_proj", "up_proj", "down_proj"]
        for k in kinds:
            K = {"out_proj": 32, "o_proj": 32, "down_proj": 128}.get(k, 64)
            lim = 127 if k in ("in_proj_a", "in_proj_b") else 7
            q = rng.integers(-lim, lim + 1, (shapes[k], K)).astype(np.int8)
            exp.append((f"L{i}.{k}", q))
            exp.append((f"L{i}.{k}.scale", rng.random(shapes[k]).astype(np.float32) + 0.01))
    cv.write_safetensors(str(tmp_path / "w4.safetensors"), exp)
    cv.convert(str(src), str(dst), "w4", True, 0, str(tmp_path / "w4.safetensors"))
    head = _header(dst / "weights.safetensors")
    e = dict(exp)
    assert head["l0.in_proj"]["shape"] == [128, 64] and head["l0.in_proj_ab"]["shape"] == [4, 64]
    w = cv.SafeTensors([str(dst / "weights.safetensors")])
    mm, base, meta = w.index["l3.qkv"]
    a, b = meta["data_offsets"]
    qkv = np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"])
    # q_proj's rows per head [query | gate] -> all queries, then all gates, then k and v
    q = e["L3.q_proj"].reshape(2, 2, 16, 64)
    np.testing.assert_array_equal(qkv[:32], q[:, 0].reshape(32, 64))
    np.testing.assert_array_equal(qkv[32:64], q[:, 1].reshape(32, 64))
    np.testing.assert_array_equal(qkv[64:80], e["L3.k_proj"])
    assert head["embed"]["dtype"] == "I8" and "mtp.fc" in head  # (w8, computed here)


@pytest.mark.parametrize("width", [16, 48, 80, 112])
def test_w4_rejects_partial_channel_blocks_before_export(tmp_path, width):
    src = tmp_path / "src"
    src.mkdir()
    _tiny_checkpoint(src, I=width)
    with pytest.raises(ValueError, match="multiples of 32"):
        cv.convert(str(src), str(tmp_path / "dst"), "w4", w4="not-opened")


def _tiny_dense(d):
    """A dense Qwen3 checkpoint (attention only, no output gate, norms scaled by w)."""
    rng = np.random.default_rng(6)
    H, I, V, L = 64, 96, 80, 2
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": H, "intermediate_size": I, "vocab_size": V,
        "num_hidden_layers": L, "rms_norm_eps": 1e-6, "tie_word_embeddings": True, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "rope_theta": 1e6, "rope_scaling": None,
        "max_position_embeddings": 4096}))
    t = {"model.embed_tokens.weight": rng.standard_normal((V, H)), "model.norm.weight": rng.random(H) + 0.5}
    for i in range(L):
        q = f"model.layers.{i}."
        t[q + "input_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "post_attention_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "mlp.gate_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.up_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.down_proj.weight"] = rng.standard_normal((H, I))
        a = q + "self_attn."
        t[a + "q_proj.weight"] = rng.standard_normal((4 * 16, H))
        t[a + "k_proj.weight"] = rng.standard_normal((2 * 16, H))
        t[a + "v_proj.weight"] = rng.standard_normal((2 * 16, H))
        t[a + "o_proj.weight"] = rng.standard_normal((H, 4 * 16))
        t[a + "q_norm.weight"] = rng.random(16) + 0.5
        t[a + "k_norm.weight"] = rng.random(16) + 0.5
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    tok = {"added_tokens": [{"id": 77, "content": "<|endoftext|>"}, {"id": 79, "content": "<|im_end|>"}]}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    return t


@pytest.mark.parametrize("precision", ["fp16", "w8"])
def test_a_dense_qwen3_converts(tmp_path, precision):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_dense(src)
    m = cv.convert(str(src), str(dst), precision)
    head = _header(dst / "weights.safetensors")
    assert m["arch"] == "qwen3_dense" and m["tokenizer"]["chat_dialect"] == "qwen3"
    c = m["config"]
    assert "gdn" not in c and "mtp" not in c and c["layer_types"] == ["attention"] * 2
    assert c["attention"]["output_gate"] is False and c["attention"]["rotary_dim"] == 16
    assert c["attention"]["rope_theta"] == 1e6
    assert head["l0.qkv"]["shape"] == [64 + 32 + 32, 64]  # q | k | v
    assert "rot.s_out" not in head
    if precision == "fp16":  # norms scaled by w, not 1 + w
        w = cv.SafeTensors([str(dst / "weights.safetensors")])
        np.testing.assert_allclose(w.get("l1.in_norm"), t["model.layers.1.input_layernorm.weight"], rtol=1e-6)
        np.testing.assert_allclose(w.get("final_norm"), t["model.norm.weight"], rtol=1e-6)
        np.testing.assert_allclose(w.get("l0.k_norm"), t["model.layers.0.self_attn.k_norm.weight"], rtol=1e-6)
    else:
        assert c["quant"]["online"] == ["attention.o_proj", "mlp.down"]
        assert c["quant"]["down_blocks"] == [3, 32]


def test_fewer_key_heads_and_a_wide_residual_convert(tmp_path):
    """The 4B's shapes: Gated DeltaNet value heads sharing key heads, a hidden size of 3 x 32."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_checkpoint(src, H=96, kh=1)
    m = cv.convert(str(src), str(dst), "w8")
    head = _header(dst / "weights.safetensors")
    assert m["config"]["gdn"]["k_heads"] == 1 and m["config"]["gdn"]["v_heads"] == 2
    assert head["l0.in_proj"]["shape"] == [(2 * 16 + 32) + 32 + 2 + 2, 96]  # q k (one head) v | z | a | b
    assert head["l0.conv"]["shape"] == [64, 4]
    assert m["config"]["quant"]["residual_blocks"] == [3, 32] and head["rot.o0"]["shape"] == [3, 3]


def _tiny_lfm3(d, types=("conv", "full_attention", "conv", "sliding_attention")):
    """An LFM3-shaped checkpoint: convolution, global and sliding attention layers, sandwich norms."""
    rng = np.random.default_rng(7)
    H, I, V = 64, 96, 80
    text = {"hidden_size": H, "intermediate_size": I, "vocab_size": V, "num_hidden_layers": len(types),
            "layer_types": list(types), "norm_eps": 1e-5, "tie_word_embeddings": True, "conv_L_cache": 7,
            "conv_bias": False, "use_sandwich_norm": True, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "sliding_window": 8, "max_position_embeddings": 4096,
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1e6,
                                                   "partial_rotary_factor": 0.5},
                                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}
    (d / "config.json").write_text(json.dumps({"architectures": ["Lfm3ForCausalLM"], **text}))
    t = {"model.embed_tokens.weight": rng.standard_normal((V, H)),
         "model.embedding_norm.weight": rng.random(H) + 0.5}
    for i, ty in enumerate(types):
        p = f"model.layers.{i}."
        for n in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
            t[p + n + ".weight"] = rng.random(H) + 0.5
        t[p + "feed_forward.w1.weight"] = rng.standard_normal((I, H))
        t[p + "feed_forward.w3.weight"] = rng.standard_normal((I, H))
        t[p + "feed_forward.w2.weight"] = rng.standard_normal((H, I))
        if ty == "conv":
            t[p + "conv.in_proj.weight"] = rng.standard_normal((3 * H, H))
            t[p + "conv.conv.weight"] = rng.standard_normal((H, 1, 7))
            t[p + "conv.out_proj.weight"] = rng.standard_normal((H, H))
        else:
            a = p + "self_attn."
            t[a + "q_proj.weight"] = rng.standard_normal((4 * 16, H))
            t[a + "k_proj.weight"] = rng.standard_normal((2 * 16, H))
            t[a + "v_proj.weight"] = rng.standard_normal((2 * 16, H))
            t[a + "gate_proj.weight"] = rng.standard_normal((4, H))
            t[a + "o_proj.weight"] = rng.standard_normal((H, 4 * 16))
            t[a + "q_norm.weight"] = rng.random(16) + 0.5
            t[a + "k_norm.weight"] = rng.random(16) + 0.5
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    tok = {"added_tokens": [{"id": 70, "content": "<|startoftext|>"}, {"id": 71, "content": "<|endoftext|>"},
                            {"id": 72, "content": "<|im_end|>"}]}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "bos_token": "<|startoftext|>"}))
    (d / "chat_template.jinja").write_text("{{- bos_token -}}")
    (d / "LICENSE").write_text("a license")
    (d / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 0.1, "top_k": 50,
                                                          "repetition_penalty": 1.1}))
    return t


def test_an_lfm3_checkpoint_converts_to_the_engine_layout(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_lfm3(src)
    m = cv.convert(str(src), str(dst), "fp16")
    head = _header(dst / "weights.safetensors")
    assert m["arch"] == "lfm3_hybrid" and m["tokenizer"]["chat_dialect"] == "lfm3"
    assert m["tokenizer"]["stop_ids"] == [72, 71] and m["tokenizer"]["bos"] == "<|startoftext|>"
    c = m["config"]
    assert c["layer_types"] == ["conv", "attention", "conv", "sliding_attention"]
    assert c["sandwich_norm"] and c["conv"] == {"kernel": 7} and c["rms_eps"] == 1e-5
    a = c["attention"]
    assert a["head_gate"] and not a["output_gate"] and a["sliding_window"] == 8
    # the global layers' partial RoPE keeps the whole head's progression and zeroes the tail
    assert a["rope"]["attention"] == {"theta": 1e6, "rotary_dim": 16, "freqs": 4}
    assert a["rope"]["sliding_attention"] == {"theta": 1e4, "rotary_dim": 16, "freqs": 8}
    assert head["l0.in_proj"]["shape"] == [3 * 64, 64] and head["l0.conv"]["shape"] == [64, 7]
    assert head["l1.qkv"]["shape"] == [64 + 32 + 32 + 32, 64]  # q | k | v | per-head gate, padded to 32 rows
    assert head["l1.gate_up"]["shape"] == [2 * 96, 64] and head["l1.down"]["shape"] == [64, 96]
    for n in ("in_norm", "sand_op", "post_norm", "sand_ffn"):
        assert head[f"l2.{n}"]["dtype"] == "F32"
    w = cv.SafeTensors([str(dst / "weights.safetensors")])
    qkv = w.get("l3.qkv")
    np.testing.assert_allclose(qkv[128:132], t["model.layers.3.self_attn.gate_proj.weight"], rtol=1e-3, atol=1e-3)
    assert not qkv[132:].any()
    np.testing.assert_allclose(w.get("l0.conv"), t["model.layers.0.conv.conv.weight"][:, 0, :], rtol=1e-6)
    np.testing.assert_allclose(w.get("l2.sand_op"), t["model.layers.2.post_operator_norm.weight"], rtol=1e-6)
    np.testing.assert_allclose(w.get("l2.post_norm"), t["model.layers.2.ffn_norm.weight"], rtol=1e-6)
    np.testing.assert_allclose(w.get("final_norm"), t["model.embedding_norm.weight"], rtol=1e-6)
    assert (dst / "chat_template.jinja").exists() and "chat_template.jinja" in m["files"] and "LICENSE" in m["files"]
    assert m["generation"] == {"do_sample": True, "temperature": 0.1, "top_k": 50, "repetition_penalty": 1.1}
    # Liquid AI's license: the changed files carry a notice (NOTICE.md, not one of the hashed files)
    notice = " ".join((dst / "NOTICE.md").read_text().split())  # (the text is wrapped)
    assert "an LFM3 checkpoint, a model by Liquid AI" in notice and "LFM Open License v1.0" in notice
    assert "`weights.safetensors`: the language model's weights in float16" in notice
    assert "`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `LICENSE`" in notice
    assert "NOTICE.md" not in m["files"] and "revision" not in m["source"]


def test_an_lfm3_conversion_names_its_source_and_revision(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_lfm3(src)
    meta = src / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text("f382538cba9c99c6706a608e91c567c7b530b751\netag\n1797391037.8\n")
    m = cv.convert(str(src), str(dst), "w8", source="LiquidAI/LFM3-1.7B")
    assert m["source"]["name"] == "LiquidAI/LFM3-1.7B"
    assert m["source"]["revision"] == "f382538cba9c99c6706a608e91c567c7b530b751"
    notice = " ".join((dst / "NOTICE.md").read_text().split())
    assert "a conversion of LiquidAI/LFM3-1.7B (revision f382538cba9c99c6706a608e91c567c7b530b751)" in notice
    assert "in int8 with a scale per output channel, after Hadamard rotations" in notice


def test_lfm3_notice_is_not_lfm3_vl_just_because_its_tokenizer_has_the_image_token(tmp_path):
    # LFM3-1.7B's tokenizer carries <|image|> (and the image row tokens) like LFM3-VL's; the
    # checkpoint's architecture decides the notice, not the vocabulary.
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_lfm3(src)
    tok = json.loads((src / "tokenizer.json").read_text())
    tok["added_tokens"].append({"id": 73, "content": "<|image|>"})
    (src / "tokenizer.json").write_text(json.dumps(tok))
    m = cv.convert(str(src), str(dst), "fp16")
    assert m["tokenizer"]["special"]["<|image|>"] == 73
    notice = " ".join((dst / "NOTICE.md").read_text().split())
    assert "an LFM3 checkpoint, a model by Liquid AI" in notice
    assert "LFM3-VL" not in notice


def test_an_lfm3_vl_checkpoint_is_named_in_the_notice(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_lfm3(src)
    cfg = json.loads((src / "config.json").read_text())
    cfg["architectures"] = ["Lfm3VlForConditionalGeneration"]
    (src / "config.json").write_text(json.dumps(cfg))
    cv.convert(str(src), str(dst), "fp16")
    notice = " ".join((dst / "NOTICE.md").read_text().split())
    assert "an LFM3-VL checkpoint, a model by Liquid AI" in notice


@pytest.mark.parametrize("rotate", [True, False])
def test_an_lfm3_checkpoint_converts_to_w8(tmp_path, rotate):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_lfm3(src)
    m = cv.convert(str(src), str(dst), "w8", rotate)
    head = _header(dst / "weights.safetensors")
    q = m["config"]["quant"]
    assert m["precision"] == "w8" and q["rotation"] == rotate and q["norms_folded"] == rotate
    for n in ("embed", "l0.in_proj", "l0.out_proj", "l1.qkv", "l1.o_proj", "l3.gate_up", "l3.down"):
        assert head[n]["dtype"] == "I8" and head[n + ".scale"]["dtype"] == "F32"
    assert head["l1.qkv"]["shape"] == [64 + 32 + 32 + 32, 64]
    w = cv.SafeTensors([str(dst / "weights.safetensors")])
    if rotate:
        assert q["online"] == ["conv.out_proj", "attention.o_proj", "mlp.down"]
        assert q["down_blocks"] == [3, 32] and q["residual_blocks"] == [1, 64]
        for n, size in (("rot.s0", 64), ("rot.s_out", 64), ("rot.s_o", 64), ("rot.s_down", 32)):
            assert head[n]["shape"] == [size]
        assert head["rot.o_down"]["shape"] == [3, 3] and "rot.o0" not in head
        np.testing.assert_array_equal(w.get("l1.in_norm"), np.ones(64, np.float32))  # (folded)
        np.testing.assert_array_equal(w.get("l1.post_norm"), np.ones(64, np.float32))
    else:
        assert "rot.s0" not in head and q["online"] == []
        np.testing.assert_allclose(w.get("l1.in_norm"), t["model.layers.1.operator_norm.weight"], rtol=1e-6)
    # the sandwich norms stay as published: they run in the original basis
    np.testing.assert_allclose(w.get("l2.sand_ffn"), t["model.layers.2.post_ffn_norm.weight"], rtol=1e-6)
    mm, base, meta = w.index["l3.qkv"]  # (int8: the reader converts floats only)
    a, b = meta["data_offsets"]
    assert not np.frombuffer(mm[base + a:base + b], dtype=np.int8).reshape(meta["shape"])[132:].any()  # padding


def _lfm3_forward(w, ids, rotated):
    """A numpy LFM3 over the converter's layout (float64): the real short convolution, attention without
    the rotary turn or the window (both act inside the mixer, the same in either basis), the sandwich
    norms; rotated, the online transforms and the stream's basis as the engine applies them."""
    H, eps = w["final_norm"].size, 1e-5
    rms = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)  # noqa: E731
    to_stream = lambda y: cv.fwht(y * w["rot.s0"], -1) / np.sqrt(H) if rotated else y  # noqa: E731
    h = w["embed"][ids].astype(np.float64)
    T, li = len(ids), 0
    while f"l{li}.in_norm" in w:
        p = f"l{li}."
        proj = (rms(h) * w[p + "in_norm"]) @ w[p + "in_proj" if p + "in_proj" in w else p + "qkv"].T
        if p + "conv" in w:
            taps = w[p + "conv"]
            bx = np.vstack([np.zeros((taps.shape[1] - 1, H)), proj[:, :H] * proj[:, 2 * H:]])
            mix = proj[:, H:2 * H] * sum(bx[j:j + T] * taps[:, j] for j in range(taps.shape[1]))
            s_on, out = "rot.s_out", w[p + "out_proj"]
        else:
            nh, kv, hd = 4, 2, 16
            qn, kn = w[p + "q_norm"], w[p + "k_norm"]
            qq = rms(proj[:, :nh * hd].reshape(T, nh, hd)) * qn
            kk = rms(proj[:, nh * hd:(nh + kv) * hd].reshape(T, kv, hd)) * kn
            vv = proj[:, (nh + kv) * hd:(nh + 2 * kv) * hd].reshape(T, kv, hd)
            gate = 1 / (1 + np.exp(-proj[:, (nh + 2 * kv) * hd:(nh + 2 * kv) * hd + nh]))
            mix = np.zeros((T, nh, hd))
            for hh in range(nh):
                s = qq[:, hh] @ kk[:, hh // (nh // kv)].T / np.sqrt(hd)
                s = np.where(np.tril(np.ones((T, T))) > 0, s, -np.inf)
                a = np.exp(s - s.max(1, keepdims=True))
                mix[:, hh] = (a / a.sum(1, keepdims=True)) @ vv[:, hh // (nh // kv)] * gate[:, hh:hh + 1]
            mix = mix.reshape(T, nh * hd)
            s_on, out = "rot.s_o", w[p + "o_proj"]
        if rotated:
            mix = cv.fwht(mix * w[s_on], -1) / np.sqrt(mix.shape[1])
        h = h + to_stream(rms(mix @ out.T) * w[p + "sand_op"])
        gu = (rms(h) * w[p + "post_norm"]) @ w[p + "gate_up"].T
        I = gu.shape[1] // 2
        mid = gu[:, :I] / (1 + np.exp(-gu[:, :I])) * gu[:, I:]
        if rotated:
            mid = cv.kron_rotate(mid, 1, w["rot.o_down"], w["rot.s_down"])
        h = h + to_stream(rms(mid @ w[p + "down"].T) * w[p + "sand_ffn"])
        li += 1
    g = w["final_norm"]
    x = cv.fwht(cv.fwht(rms(h), -1) * g, -1) / H if rotated else rms(h) * g  # x Q^T diag(g) Q
    return x @ w["embed"].T


def test_the_lfm3_rotated_layout_is_an_exact_change_of_basis(tmp_path):
    """Unquantized, the w8 layout with the rotations gives the logits of the one without (relative
    difference <= 1e-6): the sandwich norms in the original basis, then turned into the stream's."""
    src = tmp_path / "src"
    src.mkdir()
    _tiny_lfm3(src)
    cfg = {"text_config": json.loads((src / "config.json").read_text())}
    st = cv.SafeTensors([str(src / "model.safetensors")])
    plain, rot = ({k: v.astype(np.float64) for k, v in cv.lfm3(st, cfg, "w8", r, quantize=False)[0]}
                  for r in (False, True))
    ids = np.random.default_rng(8).integers(0, 80, 12)
    a, b = _lfm3_forward(plain, ids, False), _lfm3_forward(rot, ids, True)
    assert np.abs(b - a).max() / np.abs(a).max() <= 1e-6
    # and the change is not a no-op: the rotated weights differ from the plain ones
    assert np.abs(rot["l0.in_proj"] - plain["l0.in_proj"]).max() > 0.1


def test_lfm3_w4_takes_the_body_from_the_quantized_export(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_lfm3(src)
    rng = np.random.default_rng(9)
    rows = {"in_proj": 192, "out_proj": 64, "q_proj": 64, "k_proj": 32, "v_proj": 32, "gate_proj": 4, "o_proj": 64,
            "w1": 96, "w3": 96, "w2": 64}
    exp = []
    for i, ty in enumerate(["conv", "full_attention", "conv", "sliding_attention"]):
        kinds = (["in_proj", "out_proj"] if ty == "conv" else ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"])
        for k in kinds + ["w1", "w3", "w2"]:
            K = 96 if k == "w2" else 64
            lim = 127 if k == "gate_proj" else 7
            exp.append((f"L{i}.{k}", rng.integers(-lim, lim + 1, (rows[k], K)).astype(np.int8)))
            exp.append((f"L{i}.{k}.scale", rng.random(rows[k]).astype(np.float32) + 0.01))
    cv.write_safetensors(str(tmp_path / "w4.safetensors"), exp)
    m = cv.convert(str(src), str(dst), "w4", True, 0, str(tmp_path / "w4.safetensors"))
    assert m["precision"] == "w4" and m["config"]["quant"]["weights"].startswith("int4")
    head = _header(dst / "weights.safetensors")
    e = dict(exp)
    w = cv.SafeTensors([str(dst / "weights.safetensors")])

    def i8(name):
        mm, base, meta = w.index[name]
        a, b = meta["data_offsets"]
        return np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"])
    # q | k | v in int4, the head gates (int8) a layer of their own, padded to 32 rows
    np.testing.assert_array_equal(i8("l1.qkv"), np.concatenate([e["L1.q_proj"], e["L1.k_proj"], e["L1.v_proj"]]))
    np.testing.assert_array_equal(i8("l1.qkv_gate")[:4], e["L1.gate_proj"])
    assert head["l1.qkv_gate"]["shape"] == [32, 64] and not i8("l1.qkv_gate")[4:].any()
    np.testing.assert_array_equal(w.get("l1.qkv_gate.scale")[4:], np.ones(28, np.float32))
    np.testing.assert_array_equal(i8("l0.gate_up"), np.concatenate([e["L0.w1"], e["L0.w3"]]))
    np.testing.assert_array_equal(i8("l2.down"), e["L2.w2"])
    assert head["embed"]["dtype"] == "I8" and head["rot.s_out"]["shape"] == [64]  # (w8, computed here)
    with pytest.raises(ValueError, match="default seed"):
        cv.convert(str(src), str(tmp_path / "d2"), "w4", True, 1, str(tmp_path / "w4.safetensors"))


def _tiny_ernie(d):
    """PaddleOCR-VL's decoder (ERNIE-4.5): dense, no query / key norms, its own vocabulary head,
    contiguous multimodal RoPE sections; the vision tower beside it (not converted here)."""
    rng = np.random.default_rng(9)
    H, I, V, L = 64, 96, 80, 2
    (d / "config.json").write_text(json.dumps({
        "architectures": ["PaddleOCRVLForConditionalGeneration"], "hidden_size": H, "intermediate_size": I,
        "vocab_size": V, "num_hidden_layers": L, "rms_norm_eps": 1e-5, "tie_word_embeddings": False,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32, "rope_theta": 500000,
        "rope_scaling": {"mrope_section": [4, 6, 6], "rope_type": "default", "type": "default"},
        "use_3d_rope": True, "use_bias": False, "max_position_embeddings": 4096,
        "vision_config": {"hidden_size": 32, "patch_size": 14}}))
    t = {"model.embed_tokens.weight": rng.standard_normal((V, H)), "model.norm.weight": rng.random(H) + 0.5,
         "lm_head.weight": rng.standard_normal((V, H)), "visual.vision_model.post_layernorm.weight": np.ones(32),
         "mlp_AR.linear_2.weight": rng.standard_normal((H, 128))}
    for i in range(L):
        q = f"model.layers.{i}."
        t[q + "input_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "post_attention_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "mlp.gate_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.up_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.down_proj.weight"] = rng.standard_normal((H, I))
        a = q + "self_attn."
        t[a + "q_proj.weight"] = rng.standard_normal((4 * 32, H))
        t[a + "k_proj.weight"] = rng.standard_normal((32, H))
        t[a + "v_proj.weight"] = rng.standard_normal((32, H))
        t[a + "o_proj.weight"] = rng.standard_normal((H, 4 * 32))
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    tok = {"added_tokens": [{"id": 0, "content": "<unk>"}, {"id": 1, "content": "<s>"}, {"id": 2, "content": "</s>"},
                            {"id": 70, "content": "<|begin_of_sentence|>"}, {"id": 71, "content": "<|IMAGE_PLACEHOLDER|>"}]}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>", "bos_token": "<s>"}))
    return t


@pytest.mark.parametrize("precision", ["fp16", "w8"])
def test_a_paddleocr_vl_decoder_converts(tmp_path, precision):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_ernie(src)
    m = cv.convert(str(src), str(dst), precision)
    head = _header(dst / "weights.safetensors")
    assert m["arch"] == "qwen3_dense" and m["tokenizer"]["chat_dialect"] == "paddleocr_vl"
    assert m["tokenizer"]["stop_ids"] == [2] and "bos" not in m["tokenizer"]  # replies close with </s>
    c = m["config"]
    a = c["attention"]
    assert c["tie_embeddings"] is False and a["qk_norm"] is False and a["output_gate"] is False
    assert a["mrope_section"] == [4, 6, 6] and a["mrope_interleaved"] is False
    assert a["rotary_dim"] == 32 and a["rope_theta"] == 500000 and c["rms_eps"] == 1e-5
    assert head["head"]["shape"] == [80, 64] and head["l0.qkv"]["shape"] == [4 * 32 + 32 + 32, 64]
    assert not [k for k in head if "q_norm" in k or "k_norm" in k or "visual" in k or "mlp_AR" in k]
    w = cv.SafeTensors([str(dst / "weights.safetensors")])
    if precision == "fp16":
        np.testing.assert_allclose(w.get("head"), t["lm_head.weight"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(w.get("final_norm"), t["model.norm.weight"], rtol=1e-6)
        return
    # w8, rotated: the head's rows turned as the embedding's (W Q), the final norm left apart
    assert c["quant"]["rotation"] and head["head"]["dtype"] == "I8" and head["head.scale"]["dtype"] == "F32"
    mm, base, meta = w.index["head"]
    lo, hi = meta["data_offsets"]
    q8 = np.frombuffer(mm[base + lo:base + hi], dtype=np.int8).reshape(meta["shape"]).astype(np.float64)
    deq = q8 * w.get("head.scale")[:, None]
    s0 = w.get("rot.s0").astype(np.float64)
    back = cv.fwht(deq, 1) / np.sqrt(64) * s0  # (W Q) Q^T, Q = diag(s0) H / sqrt(n)
    step = np.abs(t["lm_head.weight"]).max(1, keepdims=True) / 127
    assert np.abs(back - t["lm_head.weight"]).max() <= 8 * step.max()
    np.testing.assert_allclose(w.get("final_norm"), t["model.norm.weight"], rtol=1e-6)


def test_the_converter_writes_no_new_keys_for_models_it_already_converted(tmp_path):
    """(qk_norm and the head only for a model without norms or with a head of its own: the other
    manifests stay byte for byte as they were.)"""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_dense(src)
    m = cv.convert(str(src), str(dst), "fp16")
    assert "qk_norm" not in m["config"]["attention"] and m["config"]["tie_embeddings"] is True
    assert "head" not in _header(dst / "weights.safetensors")


def _tiny_minicpm(d, tools=True):
    """A Llama checkpoint: a dense model without query / key norms; with MiniCPM5's tool tokens or without."""
    t = _tiny_dense(d)
    cv.write_safetensors(str(d / "model.safetensors"),
                         [(k, v.astype(np.float32)) for k, v in t.items() if "_norm" not in k.split("self_attn.")[-1]])
    cfg = json.loads((d / "config.json").read_text())
    cfg["architectures"] = ["LlamaForCausalLM"]
    (d / "config.json").write_text(json.dumps(cfg))
    names = ["</s>", "<|im_end|>"] + (["<function", "</function>", "<param", "</param>"] if tools else [])
    (d / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 60 + i, "content": n}
                                                                   for i, n in enumerate(names)]}))


def test_a_new_family_carries_its_license_and_a_notice_of_the_changes(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_minicpm(src)
    meta = src / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text("d51d4c66ed6602a87bb6db31e61f0517e04cac22\netag\n1.0\n")
    (src / "chat_template.jinja").write_text("{{ messages }}")
    with pytest.raises(ValueError, match="--license"):  # the checkpoint has no LICENSE file
        cv.convert(str(src), str(dst), "w8")
    assert not dst.exists()
    lic = tmp_path / "apache.txt"
    lic.write_text("Apache License")
    m = cv.convert(str(src), str(dst), "w8", source="openbmb/MiniCPM5-2B", license_file=str(lic))
    assert (dst / "LICENSE").read_text() == "Apache License"
    assert {"LICENSE", "chat_template.jinja"} <= set(m["files"])
    assert m["source"]["revision"] == "d51d4c66ed6602a87bb6db31e61f0517e04cac22"
    notice = " ".join((dst / "NOTICE.md").read_text().split())
    assert "openbmb/MiniCPM5-2B (revision d51d4c66" in notice and "after Hadamard rotations" in notice
    assert "`LICENSE`, `chat" not in notice and "`chat_template.jinja`" in notice


def test_another_llama_is_refused(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _tiny_minicpm(src, tools=False)
    (src / "LICENSE").write_text("x")
    with pytest.raises(ValueError, match="only MiniCPM5"):
        cv.convert(str(src), str(tmp_path / "dst"), "fp16")


def test_a_model_converted_before_gets_no_license_or_notice_of_its_own(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_dense(src)
    (src / "LICENSE").write_text("x")
    m = cv.convert(str(src), str(dst), "w8")
    assert set(m["files"]) == {"weights.safetensors", "tokenizer.json", "tokenizer_config.json"}
    assert sorted(p.name for p in dst.iterdir()) == ["model.json", "tokenizer.json", "tokenizer_config.json",
                                                     "weights.safetensors"]


def test_only_new_layer_kinds_raise_the_format_version(tmp_path):
    """Engines that read version 1 ignore "loops" and "mlp_act": such folders say 2, all others stay 1."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_dense(src)
    with pytest.raises(ValueError, match="--license"):
        cv.convert(str(src), str(dst), "w8", license_file=str(src / "config.json"))
    assert cv.convert(str(src), str(dst), "w8")["version"] == 1
    cfg = json.loads((src / "config.json").read_text())
    for key, value in (("num_loops", 2), ("hidden_act", "gelu")):
        (src / "config.json").write_text(json.dumps({**cfg, key: value}))
        assert cv.convert(str(src), str(dst), "w8")["version"] == 2


def test_a_decision_folder_s_two_files_must_agree_on_the_prompt_s_attention(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_checkpoint(src)
    (src / "LICENSE").write_text("x")
    cfg = json.loads((src / "config.json").read_text())
    both = {"prompt_attention": "bidirectional"}
    for said, dec, want in (("bidirectional", both, "bidirectional"), ("bidirectional", {}, "bidirectional"),
                            (None, {}, "causal"), (None, {"auto_think": {}}, "causal"),
                            (None, both, "in config.json"), ("bidirectional", {"prompt_attention": "causal"}, "in config.json"),
                            ("bidirectional", {**both, "auto_think": {}}, "does not think"), ("both", {}, "unknown")):
        (src / "config.json").write_text(json.dumps({**cfg, **({"jev_prompt_attention": said} if said else {})}))
        (src / "decision_config.json").write_text(json.dumps(dec))
        if want in ("causal", "bidirectional"):
            m = cv.convert(str(src), str(dst), "w8")
            assert m["decision"]["prompt_attention"] == want and m["version"] == 1
        else:
            with pytest.raises(ValueError, match=want):
                cv.convert(str(src), str(dst), "w8")
    # a config with no "text_config" level
    (src / "config.json").write_text(json.dumps({**cfg["text_config"], "architectures": cfg["architectures"],
                                                 "jev_prompt_attention": "bidirectional"}))
    (src / "decision_config.json").write_text("{}")
    assert cv.convert(str(src), str(dst), "w8")["decision"]["prompt_attention"] == "bidirectional"


def _tiny_qwen3_vl(d, tied=True, vocab=80, added=None):
    """A Qwen3-VL-shaped checkpoint: dense Qwen3 decoder (no output gate, q/k norms, interleaved
    mrope in text_config.rope_scaling) plus dummy vision tensors (ignored by convert.py)."""
    rng = np.random.default_rng(11)
    H, I, V, L = 64, 96, vocab, 2
    cfg = {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "tie_word_embeddings": tied,
        "image_token_id": 78,
        "vision_start_token_id": 76,
        "vision_end_token_id": 77,
        "text_config": {
            "hidden_size": H, "intermediate_size": I, "vocab_size": V, "num_hidden_layers": L,
            "rms_norm_eps": 1e-6, "tie_word_embeddings": tied,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rope_theta": 5000000,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True},
            "max_position_embeddings": 4096,
        },
        "vision_config": {"hidden_size": 32, "deepstack_visual_indexes": [0, 1]},
    }
    (d / "config.json").write_text(json.dumps(cfg))
    p = "model.language_model."
    t = {p + "embed_tokens.weight": rng.standard_normal((V, H)), p + "norm.weight": rng.random(H) + 0.5,
         "model.visual.pos_embed.weight": np.ones((4, 32))}
    if not tied:
        t["lm_head.weight"] = rng.standard_normal((V, H))
    for i in range(L):
        q = f"{p}layers.{i}."
        t[q + "input_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "post_attention_layernorm.weight"] = rng.random(H) + 0.5
        t[q + "mlp.gate_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.up_proj.weight"] = rng.standard_normal((I, H))
        t[q + "mlp.down_proj.weight"] = rng.standard_normal((H, I))
        a = q + "self_attn."
        t[a + "q_proj.weight"] = rng.standard_normal((4 * 16, H))
        t[a + "k_proj.weight"] = rng.standard_normal((2 * 16, H))
        t[a + "v_proj.weight"] = rng.standard_normal((2 * 16, H))
        t[a + "o_proj.weight"] = rng.standard_normal((H, 4 * 16))
        t[a + "q_norm.weight"] = rng.random(16) + 0.5
        t[a + "k_norm.weight"] = rng.random(16) + 0.5
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    tok = {"added_tokens": added if added is not None else [
        {"id": 75, "content": "<|endoftext|>"}, {"id": 76, "content": "<|vision_start|>"},
        {"id": 77, "content": "<|vision_end|>"}, {"id": 78, "content": "<|image_pad|>"},
        {"id": 79, "content": "<|im_end|>"},
    ]}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    return t


@pytest.mark.parametrize("precision,tied", [("fp16", True), ("w8", True), ("w8", False)])
def test_qwen3_vl_converts_as_qwen3_dense(tmp_path, precision, tied):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_qwen3_vl(src, tied=tied)
    m = cv.convert(str(src), str(dst), precision)
    head = _header(dst / "weights.safetensors")
    assert m["arch"] == "qwen3_dense"
    assert m["tokenizer"]["chat_dialect"] == "qwen3-instruct"
    assert m["tokenizer"]["stop_ids"] == [79, 75]
    c = m["config"]
    assert c["tie_embeddings"] is tied and "gdn" not in c and "mtp" not in c
    assert c["attention"]["output_gate"] is False
    assert c["attention"]["mrope_section"] == [4, 2, 2]
    assert c["attention"]["mrope_interleaved"] is True
    assert c["attention"]["rope_theta"] == 5000000.0
    assert c["attention"]["rotary_dim"] == 16
    assert ("head" in head) == (not tied)
    assert not [k for k in head if "visual" in k]


def test_wevisone_qwen3_vl_checkpoint_keeps_shape_and_coordinate_tokens(tmp_path):
    """WeVisOne-VL is a Qwen3-VL checkpoint with its own lm_head and the shape / coordinate
    tokens (<ref>, <box>, <point>, <polygon>, <OBJ>, <0>..<1000>) added to the vocabulary."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    added = [{"id": 75, "content": "<|endoftext|>"}, {"id": 76, "content": "<|vision_start|>"},
             {"id": 77, "content": "<|vision_end|>"}, {"id": 78, "content": "<|image_pad|>"},
             {"id": 79, "content": "<|im_end|>"}]
    added += [{"id": 80 + i, "content": t} for i, t in enumerate([
        "<0>", "<1000>", "<ref>", "</ref>", "<box>", "</box>", "<point>", "</point>",
        "<polygon>", "</polygon>", "<OBJ>"])]
    _tiny_qwen3_vl(src, tied=False, vocab=128, added=added)
    m = cv.convert(str(src), str(dst), "fp16")
    assert m["arch"] == "qwen3_dense" and m["version"] == 3
    assert m["config"]["tie_embeddings"] is False and m["config"]["vocab"] == 128
    assert "head" in _header(dst / "weights.safetensors")
    special = m["tokenizer"]["special"]
    assert special["<0>"] == 80 and special["<1000>"] == 81 and special["<ref>"] == 82
    assert special["<OBJ>"] == 90
    assert m["tokenizer"]["stop_ids"] == [79, 75]
    assert m["tokenizer"]["chat_dialect"] == "qwen3-instruct"


@pytest.mark.parametrize("tied", [True, False])
def test_qwen3_vl_w4_keeps_ungated_qkv_order(tmp_path, tied):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_qwen3_vl(src, tied=tied)
    rng = np.random.default_rng(12)
    rows = {"q_proj": 64, "k_proj": 32, "v_proj": 32, "o_proj": 64, "gate_proj": 96, "up_proj": 96, "down_proj": 64}
    exp = []
    for i in range(2):
        for k, r in rows.items():
            K = 96 if k == "down_proj" else 64
            exp.append((f"L{i}.{k}", rng.integers(-7, 8, (r, K)).astype(np.int8)))
            exp.append((f"L{i}.{k}.scale", rng.random(r).astype(np.float32) + 0.01))
    w4_path = tmp_path / "w4.safetensors"
    cv.write_safetensors(str(w4_path), exp)
    m = cv.convert(str(src), str(dst), "w4", True, 0, str(w4_path))
    assert m["version"] == 3
    assert m["precision"] == "w4" and "GDN" not in m["config"]["quant"]["weights"]
    e = dict(exp)
    w = cv.SafeTensors([str(dst / "weights.safetensors")])
    mm, base, meta = w.index["l0.qkv"]
    a, b = meta["data_offsets"]
    qkv = np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"])
    np.testing.assert_array_equal(qkv, np.concatenate([e["L0.q_proj"], e["L0.k_proj"], e["L0.v_proj"]]))
    head = _header(dst / "weights.safetensors")
    assert head["embed"]["dtype"] == "I8" and ("head" in head) == (not tied)
    if not tied:
        assert head["head"]["dtype"] == "I8"
    with pytest.raises(ValueError, match="w4_export"):
        cv.convert(str(src), str(tmp_path / "d_bad"), "w4", True, 0, "")
    with pytest.raises(ValueError, match="w4_export"):
        cv.convert(str(src), str(tmp_path / "d_seed"), "w4", True, 1, str(w4_path))


def _tiny_jev(d, variant="tiny", adaptor_layers=0, mel=True):
    """A Qwen-Audio-Jev-Tiny checkpoint: hybrid Qwen3.5 text (language_model.*, no AR head),
    a small audio encoder/adaptor/decision heads, and the mel filter bank."""
    rng = np.random.default_rng(61)
    H, I, V, L = 64, 112, 96, 4
    text = {"model_type": "qwen3_5_text", "hidden_size": H, "intermediate_size": I, "vocab_size": V,
            "num_hidden_layers": L, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "linear_num_key_heads": 2,
            "linear_num_value_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "attn_output_gate": True, "max_position_embeddings": 4096,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                "mrope_section": [1, 1, 0], "mrope_interleaved": True}}
    audio = {"input_size": 128, "encoder_dim": 32, "conv_dim": 16, "attention_heads": 2,
             "kv_heads": 1, "head_dim": 8, "num_blocks": 1, "intermediate_size": 48,
             "block_causal_size": 4, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
             "adaptor_downsample_rate": 4, "adaptor_num_layers": adaptor_layers,
             "adaptor_ffn_dim": 24, "window_size": 6000, "bin_threshold": 200,
             "max_windows_per_batch": 48}
    cfg = {"architectures": ["JevForAudioDecision"], "model_type": "qwen_audio_jev", "variant": variant,
           "text_config": text, "audio_config": audio, "hidden_size": H, "max_choice_options": 4,
           "max_score_levels": 3, "tie_word_embeddings": False}
    (d / "config.json").write_text(json.dumps(cfg))
    t = {}
    p = "language_model."
    t[p + "embed_tokens.weight"] = rng.standard_normal((V, H))
    t[p + "norm.weight"] = rng.standard_normal(H) * 0.1
    kd = vd = 2 * 16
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
    E, C, qd, kv, D, rows = 32, 16, 16, 8, 8, 48
    t["audio_encoder.conv1.conv.weight"] = rng.standard_normal((C, 128, 3))
    t["audio_encoder.conv1.conv.bias"] = rng.standard_normal(C)
    t["audio_encoder.conv2.conv.weight"] = rng.standard_normal((E, C, 3))
    t["audio_encoder.conv2.conv.bias"] = rng.standard_normal(E)
    a = "audio_encoder.layers.0."
    t[a + "input_layernorm.weight"] = rng.random(E) + 0.5
    t[a + "post_attention_layernorm.weight"] = rng.random(E) + 0.5
    t[a + "self_attn.q_proj.weight"] = rng.standard_normal((qd, E))
    t[a + "self_attn.k_proj.weight"] = rng.standard_normal((kv, E))
    t[a + "self_attn.v_proj.weight"] = rng.standard_normal((kv, E))
    t[a + "self_attn.o_proj.weight"] = rng.standard_normal((E, qd))
    t[a + "self_attn.q_norm.weight"] = rng.standard_normal(D) * 0.1
    t[a + "self_attn.k_norm.weight"] = rng.standard_normal(D) * 0.1
    t[a + "mlp.gate_proj.weight"] = rng.standard_normal((rows, E))
    t[a + "mlp.up_proj.weight"] = rng.standard_normal((rows, E))
    t[a + "mlp.down_proj.weight"] = rng.standard_normal((E, rows))
    t["audio_encoder.norm.weight"] = rng.random(E) + 0.5
    t["audio_adaptor.linear1.weight"] = rng.standard_normal((24, E * 4))
    t["audio_adaptor.linear1.bias"] = rng.standard_normal(24)
    t["audio_adaptor.linear2.weight"] = rng.standard_normal((H, 24))
    t["audio_adaptor.linear2.bias"] = rng.standard_normal(H)
    for name, r in (("choice", 4), ("noul", 1), ("score", 3)):
        t[f"jev_decision_head.{name}.weight"] = rng.standard_normal((r, H))
        t[f"jev_decision_head.{name}.bias"] = rng.standard_normal(r)
    cv.write_safetensors(str(d / "model.safetensors"), [(k, v.astype(np.float32)) for k, v in t.items()])
    if mel:
        np.savez(str(d / "mel_filters.npz"), mel_128=rng.random((128, 201)).astype(np.float32))
    (d / "LICENSE").write_text("license text")
    (d / "THIRD_PARTY_NOTICES.md").write_text("third-party notices")
    (d / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [{"id": 90, "content": "<|endoftext|>"}, {"id": 100, "content": "<decide>"}]}))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|endoftext|>",
        "added_tokens_decoder": {"101": {"content": "<|audio_start|>", "special": True},
                                 "102": {"content": "<|audio_end|>", "special": True}}}))
    return t


def test_a_jev_tiny_checkpoint_converts_with_its_audio_weights(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_jev(src)
    m = cv.convert(str(src), str(dst), "fp16")
    a = m["audio"]
    assert m["arch"] == "qwen35_hybrid" and m["config"]["tie_embeddings"] is True
    assert a["format"] == "qwen-audio-jev-tiny" and a["head_basis"] == "native"
    assert a["decision_token_id"] == 100 and a["audio_start_id"] == 101 and a["audio_end_id"] == 102
    assert {"audio.safetensors", "LICENSE", "THIRD_PARTY_NOTICES.md"} <= set(m["files"])
    head = _header(dst / "audio.safetensors")
    assert head["mel_filters"]["shape"] == [128, 201] and head["mel_filters"]["dtype"] == "F32"
    assert head["conv1.wt"]["shape"] == [128 * 3, 16] and head["conv2.wt"]["shape"] == [16 * 3, 32]
    assert head["l0.q.wt"]["shape"] == [32, 16] and head["l0.o.wt"]["shape"] == [16, 32]
    assert head["adaptor.l1.wt"]["shape"] == [32 * 4, 24] and head["adaptor.l2.wt"]["shape"] == [24, 64]
    assert head["head.choice.wt"]["shape"] == [64, 4] and head["head.score.wt"]["shape"] == [64, 3]
    w = cv.SafeTensors([str(dst / "audio.safetensors")])
    np.testing.assert_allclose(w.get("conv1.wt"), t["audio_encoder.conv1.conv.weight"].reshape(16, 384).T,
                               rtol=1e-6)
    np.testing.assert_allclose(w.get("head.choice.wt"),
                               t["jev_decision_head.choice.weight"].T, rtol=1e-6)
    np.testing.assert_allclose(w.get("conv1.bias"), t["audio_encoder.conv1.conv.bias"], rtol=1e-6)
    # the text model has no AR head: the embedding is used as the head (and no "head" tensor is written)
    assert "head" not in _header(dst / "weights.safetensors")
    notice = " ".join((dst / "NOTICE.md").read_text().split())
    assert "audio.safetensors" in notice and "float32" in notice


def test_jev_w8_heads_are_turned_into_the_rotated_residual_basis(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    t = _tiny_jev(src)
    m = cv.convert(str(src), str(dst), "w8")
    assert m["audio"]["head_basis"] == "rotated" and m["config"]["tie_embeddings"] is True
    rot = cv.Rotation(64, 2 * 16, 2 * 16, 112, 0)
    w = cv.SafeTensors([str(dst / "audio.safetensors")])
    for name, rows in (("choice", 4), ("noul", 1), ("score", 3)):
        original = t[f"jev_decision_head.{name}.weight"].astype(np.float64)
        want = rot.residual(original, 1).T
        np.testing.assert_allclose(w.get(f"head.{name}.wt"), want, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(w.get(f"head.{name}.bias"), t[f"jev_decision_head.{name}.bias"], rtol=1e-6)
        # the engine's hidden state comes out in the stream's basis (h @ Q): the rotated head gives
        # the same logits as the checkpoint's head on the original hidden state
        h = np.random.default_rng(7).standard_normal((3, 64))
        h_engine = rot.residual(h, 1)
        np.testing.assert_allclose(h_engine @ w.get(f"head.{name}.wt"), h @ original.T, rtol=1e-4, atol=1e-5)


def test_jev_refuses_the_base_variant_an_adaptor_with_layers_and_missing_mel_filters(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_jev(src)
    cfg = json.loads((src / "config.json").read_text())
    (src / "config.json").write_text(json.dumps({**cfg, "variant": "base"}))
    with pytest.raises(ValueError, match="only tiny"):
        cv.convert(str(src), str(dst), "w8")
    (src / "config.json").write_text(json.dumps({**cfg, "audio_config": {**cfg["audio_config"],
                                                                        "adaptor_num_layers": 1}}))
    with pytest.raises(ValueError, match="adaptor"):
        cv.convert(str(src), str(dst), "w8")
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "mel_filters.npz").unlink()
    with pytest.raises(ValueError, match="mel_filters.npz"):
        cv.convert(str(src), str(dst), "w8")


def _tiny_sage(src):
    _tiny_checkpoint(src)
    cfg = json.loads((src / "config.json").read_text())
    cfg["sage_decision_attention"] = {"version": 1, "mode": "noncausal_full_attention",
                                      "full_attention_layers": 1, "gated_delta_net_layers": 3}
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "LICENSE").write_text("decision license")
    (src / "LICENSE-QWEN").write_text("backbone license")
    (src / "inference.py").write_text(
        'MODEL_NAME = "tiny"\nDEFAULT_TEMPERATURE = 1.5\nCODEBOOK_CAPACITY = 12\n'
        'SYSTEM_PROMPT = "score"\nDECISION_TOKEN = "<decision>"\nOPTION_TOKEN = "<option>"\n'
        'raise AssertionError("checkpoint code must never run")\n')
    tok = json.loads((src / "tokenizer.json").read_text())
    tok["added_tokens"].extend([{"id": 92, "content": "<decision>"}, {"id": 93, "content": "<option>"}])
    (src / "tokenizer.json").write_text(json.dumps(tok))
    return cfg


def test_sage_preserves_both_licenses_and_reads_only_literal_settings(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_sage(src)
    m = cv.convert(str(src), str(dst), "w8")
    assert m["decision"] == {"format": "sage-decision-1.5", "model": "tiny", "version": 1,
                              "prompt_attention": "noncausal_full_attention", "temperature": 1.5,
                              "codebook_capacity": 12, "system_prompt": "score", "marker_token": "<decision>",
                              "marker_token_id": 92, "option_token": "<option>"}
    for name in ("LICENSE", "LICENSE-QWEN"):
        assert (dst / name).read_bytes() == (src / name).read_bytes()
        assert m["files"][name] == cv.sha256(str(src / name))


@pytest.mark.parametrize("bad", [None, {"version": True}, {"full_attention_layers": 1.5}])
def test_bad_sage_policy_does_not_replace_existing_weights(tmp_path, bad):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    out = dst / "weights.safetensors"
    out.write_bytes(b"original")
    cfg = _tiny_sage(src)
    cfg["sage_decision_attention"] = None if bad is None else {**cfg["sage_decision_attention"], **bad}
    (src / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="sage_decision_attention"):
        cv.convert(str(src), str(dst), "w8")
    assert out.read_bytes() == b"original"


def test_jev_rejects_fractional_dimensions_before_writing(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _tiny_jev(src)
    cfg = json.loads((src / "config.json").read_text())
    cfg["audio_config"]["attention_heads"] = 2.5
    (src / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="attention_heads"):
        cv.convert(str(src), str(dst), "w8")
    assert not (dst / "weights.safetensors").exists()


def test_svg_rejects_incompatible_config_and_tokenizer_before_reading_weights(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    cfg = dict(architectures=["UnlimitedSVGForCausalLM"], hidden_size=1280, num_hidden_layers=12,
               num_attention_heads=10, num_key_value_heads=10, vocab_size=129280, intermediate_size=6848,
               moe_intermediate_size=896, n_routed_experts=64, num_experts_per_tok=6, n_shared_experts=2,
               first_k_dense_replace=1, use_mla=False,
               vision_config={"image_size": 1024, "width": {
                   "sam_vit_b": dict(layers=12, width=768, heads=12, global_attn_indexes=[2, 5, 8, 11]),
                   "clip-l-14-224": dict(layers=24, width=1024, heads=16)}},
               projector_config=dict(projector_type="linear", input_dim=2048, n_embed=1280))
    (src / "tokenizer.json").write_text("{}")
    (src / "tokenizer_config.json").write_text("{}")
    (src / "LICENSE").write_text("model license")
    for changes, message in (({"hidden_size": 1280.5}, "hidden_size"), ({"eos_token_id": 9}, "eos_token_id"),
                             ({}, "<image>")):
        (src / "config.json").write_text(json.dumps({**cfg, **changes}))
        with pytest.raises(ValueError, match=message):
            cv.convert(str(src), str(dst), "w8")
    assert not dst.exists()

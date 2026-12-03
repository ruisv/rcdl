#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export Moonshine v2 streaming (small, English, MIT) as the two fixed-shape
ONNX models MoonshineAsr runs, and its tokens as a JSON array.

    python scripts/moonshine_export.py OUT_DIR [--seconds 10] [--max-tokens 128]

Needs torch and transformers (with MoonshineStreaming); downloads
moonshine-ai/moonshine-streaming-small. Writes:

  moonshine_s_enc_<S>s.onnx       audio [1, S*16000] -> cross_k, cross_v
                                  [layers, heads, S*50, 64]: the encoder (its
                                  sliding-window masks as constants), the
                                  decoder's position embedding and projection,
                                  and every layer's cross-attention K and V.
  moonshine_s_step_l<L>.onnx      one decoder step: token, pos, self_mask
                                  [1,1,1,L], self_k, self_v [layers, heads, L,
                                  64], cross_mask [1,1,1,T], cross_k, cross_v
                                  -> logits [1, V], new_k, new_v [layers,
                                  heads, 1, 64]. The rotary embedding is a
                                  table looked up by pos and a signed
                                  permutation, as the library computes it.
  moonshine_s_tokens.json         the pieces in id order.

Compile both fp16 with the open compiler: the encoder with --shape 1,<N>
--plain-inputs --input-type f32, the step with --plain-inputs --input-type
f32 (each with --sample of its own inputs)."""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoTokenizer, MoonshineStreamingForConditionalGeneration
from transformers.models.moonshine_streaming import modeling_moonshine_streaming as mm

NAME = "moonshine-ai/moonshine-streaming-small"


def _asinh(self, x):  # (the exporter has no asinh: the same, written out)
    u = torch.exp(self.log_k) * x
    return torch.sign(u) * torch.log(torch.abs(u) + torch.sqrt(u * u + 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mm.MoonshineStreamingAsinhCompression.forward = _asinh
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(NAME, attn_implementation="eager").eval()
    model.requires_grad_(False)  # (the wrappers close over its modules: their weights become constants)
    enc, dec = model.model.encoder, model.model.decoder
    N, L = a.seconds * 16000, a.max_tokens
    T = N // 320
    H, D, NL = dec.layers[0].self_attn.config.num_attention_heads, dec.layers[0].self_attn.head_dim, len(dec.layers)

    def window_mask(left, right):
        d = torch.arange(T)[:, None] - torch.arange(T)[None, :]
        ok = ((d >= 0) & (d < left)) | ((d < 0) & (-d < right))
        return torch.where(ok, 0.0, -1e9)[None, None]

    masks = [window_mask(*w) for w in enc.config.sliding_windows]

    class Encoder(torch.nn.Module):
        def forward(self, audio):
            h, _ = enc.embedder(audio)
            for i, layer in enumerate(enc.layers):
                h = layer(h, attention_mask=masks[i])
                h = h[0] if isinstance(h, tuple) else h
            h = dec.proj(enc.final_norm(h) + dec.pos_emb.weight[:T][None])
            k = [layer.encoder_attn.k_proj(h).view(1, -1, H, D).transpose(1, 2)[0] for layer in dec.layers]
            v = [layer.encoder_attn.v_proj(h).view(1, -1, H, D).transpose(1, 2)[0] for layer in dec.layers]
            return torch.stack(k), torch.stack(v)

    rd = int(D * dec.config.rope_parameters.get("partial_rotary_factor", 1.0))
    with torch.no_grad():
        c, s = dec.rotary_emb(torch.zeros(1, L, dec.config.hidden_size), torch.arange(L)[None])
        cos = c[0, :, :rd // 2].repeat_interleave(2, -1).contiguous()  # [L, rd], as apply_rotary_pos_emb builds it
        sin = s[0, :, :rd // 2].repeat_interleave(2, -1).contiguous()
        rot = mm.rotate_half(torch.eye(rd))  # x @ rot == rotate_half(x) for row vectors

    def rope(x, pos):
        xr, xp = x[..., :rd], x[..., rd:]
        return torch.cat([xr * cos[pos].view(1, 1, 1, rd) + (xr @ rot) * sin[pos].view(1, 1, 1, rd), xp], -1)

    class Step(torch.nn.Module):
        def forward(self, token, pos, self_mask, self_k, self_v, cross_mask, cross_k, cross_v):
            h = dec.embed_tokens(token)
            nk, nv = [], []
            for i, layer in enumerate(dec.layers):
                r, x, at = h, layer.input_layernorm(h), layer.self_attn
                q = at.q_proj(x).view(1, 1, H, D).transpose(1, 2)
                k = at.k_proj(x).view(1, 1, H, D).transpose(1, 2)
                v = at.v_proj(x).view(1, 1, H, D).transpose(1, 2)
                q, k = rope(q, pos), rope(k, pos)
                nk.append(k[0])
                nv.append(v[0])
                kk, vv = torch.cat([self_k[i][None], k], 2), torch.cat([self_v[i][None], v], 2)
                m = torch.cat([self_mask, torch.zeros(1, 1, 1, 1)], -1)
                w = torch.softmax(q @ kk.transpose(-1, -2) * at.scaling + m, -1)
                h = r + at.o_proj((w @ vv).transpose(1, 2).reshape(1, 1, H * D))
                r, x, ca = h, layer.post_attention_layernorm(h), layer.encoder_attn
                q = ca.q_proj(x).view(1, 1, H, D).transpose(1, 2)
                w = torch.softmax(q @ cross_k[i][None].transpose(-1, -2) * ca.scaling + cross_mask, -1)
                h = r + ca.o_proj((w @ cross_v[i][None]).transpose(1, 2).reshape(1, 1, H * D))
                h = h + layer.mlp(layer.final_layernorm(h))
            return model.proj_out(dec.norm(h))[0], torch.stack(nk), torch.stack(nv)

    rng = np.random.default_rng(0)
    audio = torch.from_numpy((0.1 * rng.standard_normal((1, N))).astype(np.float32))
    step_in = (torch.tensor([[1]]), torch.tensor([3]), torch.where(torch.arange(L) < 3, 0.0, -1e9).view(1, 1, 1, L),
               torch.from_numpy(rng.standard_normal((NL, H, L, D)).astype(np.float32)),
               torch.from_numpy(rng.standard_normal((NL, H, L, D)).astype(np.float32)),
               torch.where(torch.arange(T) < T * 4 // 5, 0.0, -1e9).view(1, 1, 1, T),
               torch.from_numpy(rng.standard_normal((NL, H, T, D)).astype(np.float32)),
               torch.from_numpy(rng.standard_normal((NL, H, T, D)).astype(np.float32)))
    with torch.no_grad():
        torch.onnx.export(Encoder(), audio, os.path.join(a.out, f"moonshine_s_enc_{a.seconds}s.onnx"), opset_version=17,
                          input_names=["audio"], output_names=["cross_k", "cross_v"], dynamo=False)
        torch.onnx.export(Step(), step_in, os.path.join(a.out, f"moonshine_s_step_l{L}.onnx"), opset_version=17,
                          input_names=["token", "pos", "self_mask", "self_k", "self_v", "cross_mask", "cross_k", "cross_v"],
                          output_names=["logits", "new_k", "new_v"], dynamo=False)
    np.savez(os.path.join(a.out, "enc_sample.npz"), in0=audio.numpy())
    np.savez(os.path.join(a.out, "step_sample.npz"), **{f"in{k}": t.numpy().astype(np.float32) for k, t in enumerate(step_in)})
    tok = AutoTokenizer.from_pretrained(NAME)
    vocab = tok.convert_ids_to_tokens(list(range(model.config.vocab_size)))
    with open(os.path.join(a.out, "moonshine_s_tokens.json"), "w", encoding="utf-8") as f:
        json.dump([p if p is not None else "<unused>" for p in vocab], f, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

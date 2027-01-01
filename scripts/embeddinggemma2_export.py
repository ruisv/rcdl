#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export the EmbeddingGemma 2 text tower (google/embeddinggemma-2, Apache-2.0).

    python scripts/embeddinggemma2_export.py WEIGHTS_DIR OUT_DIR [--seq 128]

WEIGHTS_DIR is the Hugging Face download of google/embeddinggemma-2
(config.json, tokenizer*, model.safetensors). Needs transformers >= 5.20
(the `embedding_gemma2` implementation) and torch; onnxruntime only for the
sanity check.

The model is a 740M-parameter omni embedder (270M text: a 24-layer Gemma 4-style
backbone + a 262144x512 word-embedding table; 170M vision; 300M audio; 768-d
output, Matryoshka 128..768). This script exports the TEXT tower only:

  eg2_text_<seq>.onnx   inputs `inputs_embeds [1,seq,512]` float32 (the word
                        embedding ALREADY looked up and scaled by sqrt(512):
                        `embed_tokens.weight[ids] * sqrt(512)`) and
                        `attention_mask [1,seq]` float32 (1 valid / 0 pad);
                        output `embedding [1,768]` = mean pool over the valid
                        tokens of the final hidden state (the model projects
                        per token, so pooling is linear). NOT normalised —
                        L2-normalise in numpy, exactly as sentence-transformers'
                        Pooling(mean)+Normalize modules do.
  eg2_text_sample.npz   compiler sample (in0 = inputs_embeds, in1 = mask) for a
                        typical query with the SearchQuery prefix.
  eg2_emb_table_f32.npy [262144,512] float32 word embeddings * sqrt(512).
  eg2_emb_table_bf16.npy [262144,512] uint16 of the bf16 storage bits (half the
                        bytes, exact): on the board decode with
                        `(u16.astype(uint32) << 16).view(float32) * sqrt(512)`.

Notes that matter for a port:

* The text tower alone is a text embedding model. Embeddings of IMAGES need the
  Gemma 4 vision tower (170M, 16 layers, 16x16 patches, 2D position ids, 3x3
  spatial pooling) AND this same text tower run again over the image's soft
  tokens: `input_ids = [<bos>, <|image>?, 258880 x N, <eoi>, <eos>]` where the
  N placeholders are replaced by the projected soft tokens (N = 266 for
  bus.jpg). That is not a drop-in dual tower like Chinese-CLIP's (see
  docs/MODELS.md).
* The query instruction prefix is part of the text: "task: search result |
  query: " for queries; documents use "title: none | text: ". Tokeniser is
  GemmaTokenizer (SentencePiece, 262144 vocab); adding bos/eos is part of the
  tokenizer's post-processing. Pure-python board tokenizer: not written here.
* seq must be <= sliding_window (512): full-attention layers have head_dim 512
  and 1 KV head, sliding-window layers head_dim 256 and 2 KV heads (GQA),
  RoPE theta 1e6 / 1e4; for <= 512 tokens the sliding mask is full attention.
* The model card says "run in bfloat16 or float32, never float16: activation
  range exceeds float16's". Measured: rnpu fp16 (RK3588, RCDL 0.13.0 bindings)
  gave cosine 0.999999 vs the fp32 reference on ten short queries and
  0.999997-0.999998 on six queries filling the 128-token window, with no NaN;
  the compiler does warn that 17/48 activation tables have < 6x fp16 headroom
  on the sample, so a longer export must be re-validated.

Compile (from the repository root):

  PYTHONPATH=scripts python -m rnpu OUT/eg2_text_128.onnx eg2_text_128_fp16.rnpu \\
      --precision fp16 --plain-inputs --sample OUT/eg2_text_sample.npz
  PYTHONPATH=scripts python -m rnpu OUT/eg2_text_128.onnx eg2_text_128_int8.rnpu \\
      --precision int8 --int8-linear --plain-inputs --sample OUT/eg2_text_sample.npz \\
      --calib calib.txt --calib-count 64

A `calib.txt` line for the int8 build lists the two raw inputs in order:
`q00_emb.npy q00_mask.npy` (f32 [1,seq,512], f32 [1,seq]). On the RK3588 the
fp16 build is 264 MB and the int8 build 135 MB (+ the 268 MB bf16 table); both
take ~133-137 ms per 128-token query; int8 cosine against fp32 is 0.96-0.99."""
import argparse
import os
import sys

import numpy as np

SEQ = 128
QUERY_PREFIX = "task: search result | query: "


def load_model(weights):
    import torch
    from transformers import EmbeddingGemma2Model
    m = EmbeddingGemma2Model.from_pretrained(weights, attn_implementation="eager",
                                            dtype=torch.float32, local_files_only=True)
    return m.eval()


def build_encoder(model):
    import torch
    import torch.nn as nn

    class TextEncoder(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.lm = lm

        def forward(self, inputs_embeds, attention_mask):
            out = self.lm(inputs_embeds=inputs_embeds,
                          attention_mask=attention_mask.to(torch.int64), return_dict=True)
            h = out.last_hidden_state
            m = attention_mask.unsqueeze(-1)
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    return TextEncoder(model.language_model).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="HF download dir of google/embeddinggemma-2")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--seq", type=int, default=SEQ)
    args = ap.parse_args()
    if not 8 <= args.seq <= 512:
        raise SystemExit("seq must be within 8..512 (fixed export; window layers become full attention)")
    os.makedirs(args.out, exist_ok=True)

    import time

    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    t0 = time.time()
    model = load_model(args.weights)
    print("loaded %s in %.1fs" % (args.weights, time.time() - t0), flush=True)

    raw = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    table = (raw * np.float32(512 ** 0.5)).astype(np.float32)
    np.save(os.path.join(args.out, "eg2_emb_table_f32.npy"), table)
    bits = model.get_input_embeddings().weight.detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    np.save(os.path.join(args.out, "eg2_emb_table_bf16.npy"), bits)
    print("word-embedding table", table.shape, "maxabs", float(np.abs(table).max()))

    sample_q = "没有戴安全帽的人"
    enc = tok([QUERY_PREFIX + sample_q], padding="max_length", truncation=True,
              max_length=args.seq, return_tensors="np")
    ids = enc["input_ids"].astype(np.int64)
    mask = enc["attention_mask"].astype(np.float32)
    embeds = table[ids]
    enc_model = build_encoder(model)

    with torch.no_grad():
        ref = enc_model(torch.from_numpy(embeds), torch.from_numpy(mask)).numpy()
    print("torch pooled", ref.shape, "norm", float(np.linalg.norm(ref)))

    onnx_path = os.path.join(args.out, "eg2_text_%d.onnx" % args.seq)
    torch.onnx.export(enc_model, (torch.from_numpy(embeds), torch.from_numpy(mask)), onnx_path,
                      opset_version=17, input_names=["inputs_embeds", "attention_mask"],
                      output_names=["embedding"], do_constant_folding=True, dynamo=False)
    print("exported %s (%.1f MB)" % (onnx_path, os.path.getsize(onnx_path) / 1e6))
    np.savez(os.path.join(args.out, "eg2_text_sample.npz"),
             in0=embeds.astype(np.float32).copy(), in1=mask.astype(np.float32).copy())

    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"inputs_embeds": embeds, "attention_mask": mask})[0]
    rn = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    gn = got / np.linalg.norm(got, axis=1, keepdims=True)
    print("ORT vs torch: max|d|=%.2e cosine=%.8f" % (
        float(np.abs(got - ref).max()), float((rn * gn).sum())))
    if not abs(float((rn * gn).sum()) - 1.0) < 1e-4:
        raise SystemExit("export verification failed")


if __name__ == "__main__":
    sys.exit(main())

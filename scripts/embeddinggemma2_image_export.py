#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export the image side of EmbeddingGemma 2 (google/embeddinggemma-2).

    python scripts/embeddinggemma2_image_export.py WEIGHTS_DIR OUT_DIR [--seq 284]

Unlike Chinese-CLIP's two independent towers, an EmbeddingGemma 2 image vector
is the SAME text tower run over an image's soft tokens: the Gemma 4 vision
tower (16 layers, 16x16 patches, axial 2-D RoPE, 3x3 spatial pooling, ~170M)
turns the image into 280 tokens in the text tower's 512-d space (266 for a
3:4 frame after the processor's aspect-preserving resize and its patch budget),
the processor's `<image>` / `<image|>` boundary tokens and the 280 soft tokens go
into the text tower, and its mean pool is the image embedding.

Two graphs, because the text tower over image tokens is longer than the short
text window:

  eg2_vision_280.onnx   pixel_values [1,2520,768] f32 (the processor's output:
                        2520 = 280*3*3 patches; pads are zero) and
                        image_position_ids [1,2520,2] f32 (the processor's
                        integer patch positions; -1 = padding patch) ->
                        soft [1,280,512] f32 (one vector per 3x3 patch group,
                        scaled by sqrt(768) and projected 768->512 through the
                        multimodal embedder) and soft_mask [1,280] f32 (1 for a
                        group the reference pooler keeps: 266 for bus.jpg).
  eg2_text_284.onnx     inputs_embeds [1,284,512] f32 and attention_mask
                        [1,284] f32 -> embedding [1,768] f32, mean-pooled over
                        the valid rows (NOT L2-normalised). Positions are
                        cumsum(mask)-1 inside the graph, so the 14 padding soft
                        slots of a 266-token image can sit between the real soft
                        tokens and `<image|>`, masked out, and the boundary
                        tokens still take the positions the reference gives them
                        (268, 269) instead of 282, 283. The text-only export
                        (`embeddinggemma2_export.py`, seq 128) keeps the
                        default arange positions, which are the same for every
                        valid row.

Run the script's built-in check (it needs transformers >= 5.20 with the
`embedding_gemma2` implementation) to compare the two graphs against the full
model on a sample image, then compile with scripts/rnpu:

  PYTHONPATH=scripts python -m rnpu OUT/eg2_vision_280.onnx eg2_vision_280_fp16.rnpu \\
      --precision fp16 --plain-inputs --sample OUT/eg2_vision_sample.npz
  PYTHONPATH=scripts python -m rnpu OUT/eg2_text_284.onnx eg2_text_284_fp16.rnpu \\
      --precision fp16 --plain-inputs --sample OUT/eg2_text_284_sample.npz

`scripts/embeddinggemma2_image.py` runs the pair (host: onnxruntime; board:
rcdl.Engine) — preprocessing is the processor's, with its pixel_values and
position_ids shipped as .npz for the sample images."""
import argparse
import os
import sys
import time

import numpy as np

VISION_PATCHES = 2520  # 280 soft tokens * 3x3 patches
VISION_SOFT = 280
TEXT_SEQ_IMAGE = 284  # <bos> <image> 280 soft <image|> <eos>
POOL = 3


class VisionTower:
    """PyTorch wrapper for the two-graph export (built inside main() from the model)."""


def build(model_cls):  # pragma: no cover - replaced in main(); kept for readers
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="HF download dir of google/embeddinggemma-2")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--seq", type=int, default=TEXT_SEQ_IMAGE)
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--image", default="", help="sample image for the check (default: a generated one)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    import torch.nn as nn
    from transformers import AutoProcessor, EmbeddingGemma2Model

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    t0 = time.time()
    model = EmbeddingGemma2Model.from_pretrained(args.weights, attn_implementation="eager",
                                                dtype=torch.float32, local_files_only=True).eval()
    print("loaded f32 in %.1fs" % (time.time() - t0), flush=True)

    class VisionGraph(nn.Module):
        """pixel_values [1,P,768] f32 + position_ids [1,P,2] f32 -> soft [1,280,512], mask [1,280]."""

        def __init__(self, vision_tower, embed_vision, pooling_kernel):
            super().__init__()
            self.vt = vision_tower
            self.embed = embed_vision
            self.k = pooling_kernel

        def forward(self, pixel_values, position_ids):
            vt = self.vt
            pos = position_ids.to(torch.int64)
            padding = (pos == -1).all(dim=-1)  # [1, P]
            hs = vt.patch_embedder(pixel_values, pos, padding)
            enc = vt.encoder(inputs_embeds=hs, attention_mask=~padding, pixel_position_ids=pos)
            h = enc.last_hidden_state  # [1, P, 768]
            h = h.masked_fill(padding.unsqueeze(-1), 0.0)
            p = h.shape[1]
            n = p // (self.k * self.k)
            clamped = pos.clamp(min=0)
            max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
            kernel = torch.div(clamped, self.k, rounding_mode="floor")
            grid_w = torch.div(max_x, self.k, rounding_mode="floor")
            kidx = kernel[..., 0] + grid_w * kernel[..., 1]
            weights = torch.nn.functional.one_hot(kidx.long(), n).float() / float(self.k * self.k)
            pooled = weights.transpose(1, 2) @ h.float()
            mask = (weights.sum(dim=1) > 0).float()
            pooled = pooled * (vt.config.hidden_size ** 0.5)
            if vt.config.standardize:
                pooled = (pooled - vt.std_bias.float()) * vt.std_scale.float()
            pooled = pooled.to(h.dtype)
            soft = self.embed(inputs_embeds=pooled)
            return soft.contiguous(), mask

    class TextImageGraph(nn.Module):
        """inputs_embeds [1,seq,512] + attention_mask [1,seq] -> embedding [1,768] (mean pool)."""

        def __init__(self, lm):
            super().__init__()
            self.lm = lm

        def forward(self, inputs_embeds, attention_mask):
            mask = attention_mask.to(torch.int64)
            pos = attention_mask.cumsum(dim=-1) - 1.0  # float positions; the rotary casts to float
            out = self.lm(inputs_embeds=inputs_embeds, attention_mask=mask, position_ids=pos,
                          return_dict=True)
            h = out.last_hidden_state
            m = attention_mask.unsqueeze(-1)
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    vision = VisionGraph(model.vision_tower, model.embed_vision,
                         model.config.vision_config.pooling_kernel_size).eval()
    text = TextImageGraph(model.language_model).eval()

    # ---- processor sample ---------------------------------------------------
    proc = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    image = None
    if args.image:
        from PIL import Image
        image = Image.open(args.image).convert("RGB")
    else:
        from PIL import Image
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8))
    inp = proc(images=image, return_tensors="pt")
    pv = inp["pixel_values"].float()
    pi = inp["image_position_ids"].float()
    print("sample: pixel_values", tuple(pv.shape), "positions", tuple(pi.shape),
          "soft tokens", int((pi != -1).all(-1).sum()) // 9, flush=True)

    with torch.no_grad():
        soft, soft_mask = vision(pv, pi)
        n_valid = int(soft_mask.sum())
        # reference: the full model over the processor's own placeholder ids
        ref_out = model(**inp)
        ref_mask = inp["attention_mask"].float()
        ref = (ref_out.last_hidden_state * ref_mask.unsqueeze(-1)).sum(1) / ref_mask.sum(1, keepdim=True)
        ref = ref.to(torch.float32).numpy()

        # our two-graph pipeline: bos, boi, valid soft tokens, eoi, eos, padded to seq
        emb_table = model.get_input_embeddings()
        bos, boi, eoi, eos = 2, 255999, 258882, 1
        seq = args.seq
        if seq < n_valid + 4:
            raise SystemExit("--seq too small for %d soft tokens" % n_valid)
        keep = soft_mask[0] > 0
        soft_valid = soft[0][keep]  # [n_valid, 512] in ascending group order
        with torch.no_grad():
            e_bos = emb_table(torch.tensor([bos]))
            e_boi = emb_table(torch.tensor([boi]))
            e_eoi = emb_table(torch.tensor([eoi]))
            e_eos = emb_table(torch.tensor([eos]))
        te = torch.zeros(1, seq, soft.shape[-1], dtype=torch.float32)
        m = torch.zeros(1, seq, dtype=torch.float32)
        at = 0
        te[0, at] = e_bos[0]; m[0, at] = 1; at += 1
        te[0, at] = e_boi[0]; m[0, at] = 1; at += 1
        k = n_valid
        te[0, at:at + k] = soft_valid; m[0, at:at + k] = 1; at += k
        pad = seq - 4 - k
        te[0, at:at + pad] = 0; m[0, at:at + pad] = 0; at += pad
        te[0, at] = e_eoi[0]; m[0, at] = 1; at += 1
        te[0, at] = e_eos[0]; m[0, at] = 1; at += 1
        assert at == seq
        ours = text(te, m).numpy()

    def cos(a, b):
        a = a.astype(np.float64) / np.linalg.norm(a, axis=1, keepdims=True)
        b = b.astype(np.float64) / np.linalg.norm(b, axis=1, keepdims=True)
        return float((a * b).sum())

    print("check: two-graph vs full model cosine %.8f (max|d| %.2e)" % (
        cos(ours, ref), float(np.abs(ours - ref).max())), flush=True)
    if not cos(ours, ref) > 0.9999:
        raise SystemExit("two-graph check failed")

    # ---- export -------------------------------------------------------------
    t0 = time.time()
    vision_onnx = os.path.join(args.out, "eg2_vision_280.onnx")
    torch.onnx.export(vision, (pv, pi), vision_onnx, opset_version=17,
                      input_names=["pixel_values", "position_ids"],
                      output_names=["soft", "soft_mask"], do_constant_folding=True, dynamo=False)
    print("exported %s (%.1f MB) in %.1fs" % (vision_onnx, os.path.getsize(vision_onnx) / 1e6,
                                             time.time() - t0), flush=True)
    np.savez(os.path.join(args.out, "eg2_vision_sample.npz"),
             in0=pv.numpy().astype(np.float32), in1=pi.numpy().astype(np.float32))

    t0 = time.time()
    text_onnx = os.path.join(args.out, "eg2_text_%d.onnx" % args.seq)
    torch.onnx.export(text, (te, m), text_onnx, opset_version=17,
                      input_names=["inputs_embeds", "attention_mask"],
                      output_names=["embedding"], do_constant_folding=True, dynamo=False)
    print("exported %s (%.1f MB) in %.1fs" % (text_onnx, os.path.getsize(text_onnx) / 1e6,
                                             time.time() - t0), flush=True)
    np.savez(os.path.join(args.out, "eg2_text_%d_sample.npz" % args.seq),
             in0=te.numpy().astype(np.float32), in1=m.numpy().astype(np.float32))

    # ---- onnxruntime check of the exported graphs ---------------------------
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: skipping the ORT check")
        return
    sv = ort.InferenceSession(vision_onnx, providers=["CPUExecutionProvider"])
    st = ort.InferenceSession(text_onnx, providers=["CPUExecutionProvider"])
    s_soft, s_mask = sv.run(None, {"pixel_values": pv.numpy(), "position_ids": pi.numpy()})
    print("ORT vision: soft", s_soft.shape, "mask sum", float(s_mask.sum()),
          "finite", bool(np.isfinite(s_soft).all()))
    keep_np = s_mask[0] > 0
    te_np = np.zeros_like(te.numpy()); m_np = np.zeros_like(m.numpy())
    te_np[0, 0] = e_bos.numpy()[0]; m_np[0, 0] = 1
    te_np[0, 1] = e_boi.numpy()[0]; m_np[0, 1] = 1
    kv = int(keep_np.sum())
    te_np[0, 2:2 + kv] = s_soft[0][keep_np]; m_np[0, 2:2 + kv] = 1
    te_np[0, seq - 2] = e_eoi.numpy()[0]; m_np[0, seq - 2] = 1
    te_np[0, seq - 1] = e_eos.numpy()[0]; m_np[0, seq - 1] = 1
    got = st.run(None, {"inputs_embeds": te_np, "attention_mask": m_np})[0]
    print("ORT two-graph vs torch full model cosine %.8f" % cos(got, ref), flush=True)


if __name__ == "__main__":
    sys.exit(main())

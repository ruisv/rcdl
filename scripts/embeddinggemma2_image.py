#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Embed images with EmbeddingGemma 2's two image-side graphs (unit length, 768-d).

    # host (onnxruntime) or board (rcdl.Engine), same inputs:
    python3 scripts/embeddinggemma2_image.py OUT.npy \
        --vision-graph eg2_vision_280_fp16.rnpu --text-graph eg2_text_284_fp16.rnpu \
        --rnpu-lib <site-packages> \
        --inputs bus.npz bird.npz ...            # or --images a.jpg b.jpg ... (PIL preprocessing)

Each `.npz` holds the processor's outputs for one image:
`pixel_values` [2520,768] (or [1,2520,768]) float32 and `image_position_ids`
[2520,2] (or [1,2520,2]) — the Gemma 4 image processor's patch pixels (0..1,
channel-last inside each 16x16 patch) and integer patch positions (-1 = padding
patch), padded to the 280-soft-token budget. `--images` instead runs a built-in
PIL/numpy preprocessing that reproduces the processor's aspect-preserving size,
patchify and position grid; it differs from the reference only in the resize
filter (PIL bicubic rather than torchvision's antialiased bicubic), so pass the
processor's tensors when exactness matters.

Pipeline: vision graph -> soft [1,280,512] + soft_mask [1,280] (266 valid for a
3:4 frame) -> inputs_embeds [1,284,512] = <bos>, <image>, valid soft tokens,
padding slots (mask 0), <image|>, <eos> -> text graph (positions cumsum(mask)-1)
-> [1,768] mean-pooled -> L2-normalise. Writes OUT.npy [N,768] float32 and a
labels sidecar; `--save-lm-inputs DIR` stores the assembled [1,284,512] input
per image for debugging.

The vision and text graphs come from scripts/embeddinggemma2_image_export.py;
the token ids of the boundary tokens are the model's (bos 2, <|image> 255999,
<image|> 258882, eos 1) and their word embeddings come from the bf16 table of
the text export (emb_table_bf16.npy)."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from embeddinggemma2_text import load_table  # noqa: E402

SEQ = 284
BOS, BOI, EOI, EOS = 2, 255999, 258882, 1
PATCH = 16
POOL = 3
MAX_SOFT = 280
MAX_PATCHES = MAX_SOFT * POOL * POOL  # 2520
HIDDEN = 512


def table_rows(table, ids):
    """Rows of the bf16 table for `ids`, scaled by sqrt(512) (embed_tokens)."""
    kind, t = table
    if kind == "bf16":
        rows = (t[np.asarray(ids, np.int64)].astype(np.uint32) << 16).view(np.float32)
        return rows * np.float32(HIDDEN ** 0.5)
    return t[np.asarray(ids, np.int64)].astype(np.float32)


def aspect_size(height, width, patch=PATCH, max_patches=MAX_PATCHES, pool=POOL):
    """get_aspect_ratio_preserving_size() of the Gemma 4 image processor."""
    import math
    target_px = max_patches * (patch ** 2)
    factor = math.sqrt(target_px / (height * width))
    side = pool * patch
    th = int(math.floor(factor * height / side)) * side
    tw = int(math.floor(factor * width / side)) * side
    max_side = (max_patches // (pool ** 2)) * side
    if th == 0:
        th = side
        tw = min(int(math.floor(width / height)) * side, max_side)
    elif tw == 0:
        tw = side
        th = min(int(math.floor(height / width)) * side, max_side)
    if th * tw > target_px:
        raise ValueError("resize %dx%d exceeds the patch budget" % (th, tw))
    return th, tw


def preprocess_pil(path):
    """Approximate the Gemma 4 processor for one image with PIL: pixel_values [2520,768], positions [2520,2]."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    th, tw = aspect_size(h, w)
    im = im.resize((tw, th), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0  # H,W,C
    ph, pw = th // PATCH, tw // PATCH
    # patches (ph, pw, 16, 16, 3) -> (num_patches, 16*16*3), positions (ph, pw, 2)->(num_patches,2)
    x = arr.reshape(ph, PATCH, pw, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, -1)
    ys, xs = np.meshgrid(np.arange(ph), np.arange(pw), indexing="ij")
    pos = np.stack([xs, ys], axis=-1).reshape(ph * pw, 2)
    n = x.shape[0]
    pixels = np.zeros((MAX_PATCHES, x.shape[1]), np.float32)
    positions = np.full((MAX_PATCHES, 2), -1, np.int64)
    pixels[:n] = x
    positions[:n] = pos
    return pixels, positions


def load_inputs(path):
    z = np.load(path)
    pv = np.asarray(z["pixel_values"], np.float32)
    pi = np.asarray(z["image_position_ids"])
    if pv.ndim == 3:
        pv = pv[0]
    if pi.ndim == 3:
        pi = pi[0]
    return pv, pi


def embed_image(run_vision, run_text, table, pv, pi, seq=SEQ):
    soft, soft_mask = run_vision(pv[None].astype(np.float32), pi[None].astype(np.float32))
    keep = soft_mask[0] > 0
    n = int(keep.sum())
    e = table_rows(table, [BOS, BOI, EOI, EOS])
    te = np.zeros((1, seq, soft.shape[-1]), np.float32)
    m = np.zeros((1, seq), np.float32)
    te[0, 0] = e[0]; te[0, 1] = e[1]; m[0, :2] = 1
    te[0, 2:2 + n] = soft[0][keep]
    m[0, 2:2 + n] = 1
    te[0, seq - 2] = e[2]; te[0, seq - 1] = e[3]
    m[0, seq - 2:] = 1
    emb = run_text(te, m)[0]
    emb = np.asarray(emb, np.float32)
    emb = emb / np.linalg.norm(emb)
    return emb, te, m


def main():
    ap = argparse.ArgumentParser(description="EmbeddingGemma 2 image embeddings (two graphs)")
    ap.add_argument("out", help="output .npy [N,768]")
    ap.add_argument("--vision-graph", required=True,
                    help="eg2_vision_280.onnx (host) or eg2_vision_280_fp16.rnpu (board)")
    ap.add_argument("--text-graph", required=True,
                    help="eg2_text_284.onnx (host) or eg2_text_284_fp16.rnpu (board)")
    ap.add_argument("--emb-table", required=True, help="eg2_emb_table_bf16.npy or f32")
    ap.add_argument("--inputs", nargs="*", default=[], help=".npz processor outputs")
    ap.add_argument("--images", nargs="*", default=[], help="image files (PIL preprocessing)")
    ap.add_argument("--rnpu-lib", default="", help="directory to add for `import rcdl` (board)")
    ap.add_argument("--save-lm-inputs", default="")
    ap.add_argument("--no-labels", action="store_true")
    args = ap.parse_args()
    items = list(args.inputs) + list(args.images)
    if not items:
        ap.error("give --inputs or --images")

    table = load_table(args.emb_table)
    if args.vision_graph.endswith(".onnx"):
        import onnxruntime as ort
        sv = ort.InferenceSession(args.vision_graph, providers=["CPUExecutionProvider"])
        st = ort.InferenceSession(args.text_graph, providers=["CPUExecutionProvider"])
        run_vision = lambda pv, pi: sv.run(None, {"pixel_values": pv, "position_ids": pi})
        run_text = lambda te, m: st.run(None, {"inputs_embeds": te, "attention_mask": m})[0]
        device = "onnxruntime"
    else:
        if args.rnpu_lib:
            sys.path.insert(0, args.rnpu_lib)
        import rcdl
        ev = rcdl.Engine(args.vision_graph)
        et = rcdl.Engine(args.text_graph)
        def run_vision(pv, pi):
            ev.set_input(0, pv); ev.set_input(1, pi); ev.run()
            return ev.output(0), ev.output(1)
        def run_text(te, m):
            et.set_input(0, te); et.set_input(1, m); et.run()
            return et.output(0)
        device = "rcdl.Engine"

    import time
    embs, labels = [], []
    for i, item in enumerate(items):
        t0 = time.time()
        if item in args.inputs:
            pv, pi = load_inputs(item)
        else:
            pv, pi = preprocess_pil(item)
        emb, te, m = embed_image(run_vision, run_text, table, pv, pi)
        if args.save_lm_inputs:
            os.makedirs(args.save_lm_inputs, exist_ok=True)
            np.savez(os.path.join(args.save_lm_inputs, "img%02d_lm.npz" % i),
                     inputs_embeds=te, attention_mask=m)
        embs.append(emb)
        labels.append(os.path.basename(item))
        print("%s  %.2fs  finite=%s norm=%.6f" % (labels[-1], time.time() - t0,
                                                  bool(np.isfinite(emb).all()), float(np.linalg.norm(emb))),
              flush=True)
    out = np.stack(embs).astype(np.float32)
    np.save(args.out, out)
    print("%d images (%s) -> %s %s" % (len(items), device, args.out, list(out.shape)))
    if not args.no_labels:
        with open(os.path.splitext(args.out)[0] + ".txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(labels) + "\n")


if __name__ == "__main__":
    sys.exit(main())

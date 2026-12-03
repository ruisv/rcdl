#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export EdgeTAM (Apache-2.0) as the five fixed-shape ONNX models
VideoObjectTracker runs on the open NPU backend.

    python scripts/edgetam_export.py REPO OUT_DIR

REPO is a checkout of github.com/facebookresearch/EdgeTAM with its
checkpoints/edgetam.pt (torch, timm, hydra-core, iopath). EdgeTAM tracks one
object through a video from a click or a box on its first frame; its
predictor keeps a memory of earlier frames whose size grows with the video,
so here it is five fixed-shape models and a memory the caller keeps:

  edgetam_enc_1024.onnx      image [1,3,1024,1024] (ImageNet-normalised RGB)
                             -> vision [1,256,64,64] and the decoder's two
                             high-resolution features [1,32,256,256],
                             [1,64,128,128]
  edgetam_memattn_1024.onnx  vision, memory [1,3648,64], mem_mask [1,1,3648]
                             -> the frame's features conditioned on memory.
                             Memory: 7 slots of 512 tokens (slot 0 the
                             prompted frame, slot k the frame 7 - k back),
                             then 16 object pointers of 4 tokens; mem_mask
                             0 where present, -30000 where not. The slots'
                             position and time encodings are constants here,
                             and the rotary encodings tables and a signed
                             permutation.
  edgetam_dec_p2.onnx,       features, the two high-resolution features,
  edgetam_dec_p3.onnx        prompt points [1,P,2] (1024 canvas) and their
                             labels one-hot [1,P,5] (padding, negative,
                             positive, box corner 1, box corner 2), no_mem
                             [1,1] (1: the prompted frame, its features
                             plus the no-memory embedding) -> 4 mask logits
                             [1,4,256,256], their IoU estimates [1,4], 4
                             object pointers [1,4,256], the object score
                             [1,1]. Masks and pointers are already the "no
                             object" ones where the score is not positive.
                             P = 2: a click and its padding point, or a
                             tracked frame's two padding points; P = 3: a
                             box's two corners and the padding point.
  edgetam_memenc_1024.onnx   vision, the mask for memory [1,1,1024,1024]
                             (sigmoid or binarised, times 20 minus 10) ->
                             the frame's memory [1,512,64].

Also writes samples for the compiler (*_sample.npz, float32) from the
repository's bedroom example."""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SLOTS, SLOT_TOKENS, PTRS, PTR_TOKENS = 7, 512, 16, 4
K = SLOTS * SLOT_TOKENS + PTRS * PTR_TOKENS  # 3648


def rope_tables(freqs_cis):
    """cos, sin [N, 2F] of a complex [N, F] table, each value twice (pairs)."""
    c = torch.view_as_real(freqs_cis)  # [N, F, 2]
    cos = c[..., 0].repeat_interleave(2, -1).float()
    sin = c[..., 1].repeat_interleave(2, -1).float()
    return cos.contiguous(), sin.contiguous()


def pair_swap(d):
    """S with (x @ S)[2i] = -x[2i+1], (x @ S)[2i+1] = x[2i]: the imaginary
    part of the complex product, written as a matrix."""
    s = torch.zeros(d, d)
    for i in range(d // 2):
        s[2 * i + 1, 2 * i] = -1.0
        s[2 * i, 2 * i + 1] = 1.0
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.repo))
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.modeling.position_encoding import compute_axial_cis

    m = build_sam2_video_predictor("configs/edgetam.yaml", os.path.join(a.repo, "checkpoints", "edgetam.pt"),
                                   device="cpu").eval()
    m.requires_grad_(False)
    dec, pe, ma = m.sam_mask_decoder, m.sam_prompt_encoder, m.memory_attention

    # ---------------------------------------------------------------- encoder
    class Encoder(torch.nn.Module):
        def forward(self, image):
            out = m.forward_image(image)
            fpn = out["backbone_fpn"]
            return fpn[-1], fpn[0], fpn[1]

    # ------------------------------------------------------- memory attention
    with torch.no_grad():
        curr_pos = m.image_encoder(torch.zeros(1, 3, 1024, 1024))["vision_pos_enc"][-1]  # [1,256,64,64] constant
        curr_pos = curr_pos.flatten(2).transpose(1, 2)  # [1,4096,256]
        cq, sq = rope_tables(compute_axial_cis(dim=256, end_x=64, end_y=64, theta=10000.0))
        ck2, sk2 = rope_tables(compute_axial_cis(dim=256, end_x=16, end_y=16, theta=10000.0))  # [256, 256]
        ck, sk = torch.ones(K, 256), torch.zeros(K, 256)
        for s in range(SLOTS):  # (a slot: 256 1-D latents unrotated, 256 2-D latents rotated)
            ck[s * SLOT_TOKENS + 256:(s + 1) * SLOT_TOKENS] = ck2
            sk[s * SLOT_TOKENS + 256:(s + 1) * SLOT_TOKENS] = sk2
        swap = pair_swap(256)
        # memory position: per slot, the perceiver's (0 for the 1-D latents, a sine of the 16 x 16 grid for the
        # 2-D ones) plus the slot's time encoding; the pointers' 0
        lat = torch.zeros(1, 64, 16, 16)
        pos2d = m.spatial_perceiver.position_encoding(lat).permute(0, 2, 3, 1).flatten(1, 2)[0]  # [256, 64]
        mem_pos = torch.zeros(K, 64)
        for s in range(SLOTS):
            t = m.maskmem_tpos_enc[m.num_maskmem - s - 1].reshape(64)
            mem_pos[s * SLOT_TOKENS:s * SLOT_TOKENS + 256] = t
            mem_pos[s * SLOT_TOKENS + 256:(s + 1) * SLOT_TOKENS] = pos2d + t

    def rope(x, c, s):
        return x * c + (x @ swap) * s

    def attend(q, k, v, mask=None):
        w = q @ k.transpose(-1, -2) * (1.0 / math.sqrt(q.shape[-1]))
        if mask is not None:
            w = w + mask
        return torch.softmax(w, -1) @ v

    class MemAttn(torch.nn.Module):
        def forward(self, vision, memory, mem_mask):
            x = vision.flatten(2).transpose(1, 2) + 0.1 * curr_pos  # [1,4096,256]
            for layer in ma.layers:
                t = layer.norm1(x)
                sa = layer.self_attn
                q, k, v = sa.q_proj(t), sa.k_proj(t), sa.v_proj(t)
                x = x + sa.out_proj(attend(rope(q, cq, sq), rope(k, cq, sq), v))
                t = layer.norm2(x)
                ca = layer.cross_attn_image
                q, k, v = ca.q_proj(t), ca.k_proj(memory + mem_pos), ca.v_proj(memory)
                x = x + ca.out_proj(attend(rope(q, cq, sq), rope(k, ck, sk), v, mem_mask))
                t = layer.norm3(x)
                x = x + layer.linear2(layer.activation(layer.linear1(t)))
            x = ma.norm(x)
            return x.transpose(1, 2).reshape(1, 256, 64, 64)

    # ---------------------------------------------------------------- decoder
    with torch.no_grad():
        emb = torch.stack([pe.not_a_point_embed.weight[0]] + [e.weight[0] for e in pe.point_embeddings])  # [5,256]
        gauss = pe.pe_layer.positional_encoding_gaussian_matrix  # [2,128]
        dense_pe = pe.get_dense_pe()  # [1,256,64,64]
        no_mask = pe.no_mask_embed.weight.reshape(1, 256, 1, 1)

    class Decoder(torch.nn.Module):
        def forward(self, image_embed, hr0, hr1, coords, labels, no_mem):
            c = 2.0 * (coords + 0.5) / 1024.0 - 1.0
            c = 2.0 * math.pi * (c @ gauss)
            pt = torch.cat([torch.sin(c), torch.cos(c)], -1) * (1.0 - labels[..., :1]) + labels @ emb  # [1,P,256]
            src = image_embed + no_mem.reshape(1, 1, 1, 1) * m.no_mem_embed.reshape(1, 256, 1, 1)
            masks, iou, tokens, score = dec.predict_masks(src, dense_pe, pt, no_mask.expand(1, 256, 64, 64),
                                                         repeat_image=False, high_res_features=[hr0, hr1])
            ptr = m.obj_ptr_proj(tokens)  # [1,4,256]
            lam = (score > 0).float()  # [1,1]
            masks = masks * lam.reshape(1, 1, 1, 1) + (1.0 - lam.reshape(1, 1, 1, 1)) * -1024.0
            ptr = ptr * lam.reshape(1, 1, 1) + (1.0 - lam.reshape(1, 1, 1)) * m.no_obj_ptr.reshape(1, 1, 256)
            return masks, iou, ptr, score

    # ---------------------------------------------------------- memory encoder
    class MemEnc(torch.nn.Module):
        def forward(self, vision, mask):
            out = m.memory_encoder(vision, mask, skip_mask_sigmoid=True)
            lat, _ = m.spatial_perceiver(out["vision_features"], out["vision_pos_enc"][0])
            return lat

    # ------------------------------------------------------------- samples
    from PIL import Image
    vdir = os.path.join(a.repo, "notebooks", "videos", "bedroom")
    img = np.asarray(Image.open(os.path.join(vdir, sorted(os.listdir(vdir))[0])).convert("RGB")
                     .resize((1024, 1024)), np.float32)
    mean, std = np.array([0.485, 0.456, 0.406]) * 255, np.array([0.229, 0.224, 0.225]) * 255
    x = torch.from_numpy(((img - mean) / std).astype(np.float32).transpose(2, 0, 1)[None])
    with torch.no_grad():
        vision, hr0, hr1 = Encoder()(x)
        rng = np.random.default_rng(0)
        memory = torch.from_numpy(rng.standard_normal((1, K, 64)).astype(np.float32))
        mem_mask = torch.zeros(1, 1, K)
        mem_mask[..., 3 * SLOT_TOKENS:6 * SLOT_TOKENS] = -30000.0
        mem_mask[..., SLOTS * SLOT_TOKENS + 8 * PTR_TOKENS:] = -30000.0
        mask = torch.from_numpy((rng.random((1, 1, 1024, 1024)) > 0.7).astype(np.float32) * 20 - 10)
    samples = {
        "enc": (Encoder(), (x,), ["image"], ["vision", "hr0", "hr1"]),
        "memattn": (MemAttn(), (vision, memory, mem_mask), ["vision", "memory", "mem_mask"], ["features"]),
        "memenc": (MemEnc(), (vision, mask), ["vision", "mask"], ["memory"]),
    }
    for P in (2, 3):
        coords = torch.tensor([[[210.0, 350.0], [480.0, 520.0], [0.0, 0.0]][3 - P:]])
        lab = torch.zeros(1, P, 5)
        for i, l in enumerate(([1, -1] if P == 2 else [2, 3, -1])):
            lab[0, i, l + 1] = 1.0
        samples[f"dec_p{P}"] = (Decoder(), (vision, hr0, hr1, coords, lab, torch.ones(1, 1)),
                                ["image_embed", "hr0", "hr1", "coords", "labels", "no_mem"],
                                ["masks", "iou", "obj_ptr", "score"])
    names = {"enc": "edgetam_enc_1024", "memattn": "edgetam_memattn_1024", "memenc": "edgetam_memenc_1024",
             "dec_p2": "edgetam_dec_p2", "dec_p3": "edgetam_dec_p3"}
    for key, (mod, args, ins, outs) in samples.items():
        path = os.path.join(a.out, names[key] + ".onnx")
        with torch.no_grad():
            torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, opset_version=17,
                              do_constant_folding=True, dynamo=False)
        feeds = {f"in{k}": t.numpy().astype(np.float32) for k, t in enumerate(args)}
        if key == "enc":
            feeds = {"in0": img[None].astype(np.uint8)}  # (the image as bytes, NHWC: the compiler normalises it)
        np.savez(os.path.join(a.out, names[key] + "_sample.npz"), **feeds)
        print("wrote", path)


if __name__ == "__main__":
    main()

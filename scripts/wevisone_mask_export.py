#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export WeVisOne-VL's mask decoder coarse branch as the ONNX model the NPU mask
decoder runs.

    python scripts/wevisone_mask_export.py REPO SIDECAR OUT.onnx [--queries 8] [--grid 28]

REPO is the checkpoint's upstream source tree (the directory that holds the
``wevisone_vl`` package), SIDECAR the checkpoint's ``mask_decoder.pt`` (a dict with
``state_dict``, ``cfg``, ``seg_token_id`` and ``spatial_merge_size``).

The full decoder has a coarse pass (visual_encoder, query_builder, transformer,
pixel_fusion, mask_predictor) and a high-resolution refinement pass.  Only the coarse
pass is exported: the ONNX takes the photo resized to image_size x image_size (RGB
0..1, NCHW), the vision tower's pre-merge features f0..f3 ([1, 1024, grid, grid]),
``queries`` [2048] hidden states (the language model's final norm output at each
<OBJ>) and ``queries`` normalised xyxy boxes, and returns the coarse logits
[queries, image_size/2, image_size/2] (sigmoid + bilinear resize to the photo
happen outside).  The mask_predictor's linear layer is written out as the kernel and
bias matmul it is.

Compile with rnpu --plain-inputs: f0..f3 are NCHW and would otherwise be read as
NHWC.  --sample takes an npz with keys in0..in6 in the input order and shapes above
(for example an image and its real pre-merge features plus zero t_seg/boxes); the
fp16 compile uses it to keep large-magnitude activations on the CPU."""
import argparse
import os
import sys

import torch
import torch.nn as nn


class Coarse(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, image, f0, f1, f2, f3, t_seg, boxes):
        dec = self.dec
        encoded, memory, shapes, starts = dec.visual_encoder([f0, f1, f2, f3])
        content, query_position = dec.query_builder(t_seg, boxes)
        queries = dec.transformer(
            content.unsqueeze(0), query_position.unsqueeze(0), boxes, memory, shapes, starts
        ).squeeze(0)
        pixel_feature = dec.pixel_fusion(image, encoded)
        params = dec.mask_predictor.kernel(queries)
        kernels, bias = params[:, :-1], params[:, -1]
        flat = pixel_feature[0].reshape(kernels.shape[1], -1)
        logits = torch.matmul(kernels, flat) + bias[:, None]
        return logits.reshape(kernels.shape[0], pixel_feature.shape[-2], pixel_feature.shape[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo", help="checkpoint upstream source tree (holds the wevisone_vl package)")
    ap.add_argument("sidecar", help="the checkpoint's mask_decoder.pt")
    ap.add_argument("out", help="output ONNX path")
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--grid", type=int, default=28, help="pre-merge feature grid (448 / 16)")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    if os.path.abspath(args.repo) not in [os.path.abspath(p) for p in sys.path]:
        sys.path.insert(0, args.repo)
    from wevisone_vl.config import Qwen3VLSegConfig
    from wevisone_vl.mask_decoder import WeVisOneMaskDecoder

    sd = torch.load(args.sidecar, map_location="cpu", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(sd["cfg"])
    dec = WeVisOneMaskDecoder(visual_in_dims=[1024] * 4, llm_dim=2048, cfg=cfg).float().eval()
    dec.load_state_dict(sd["state_dict"], strict=True)
    m = Coarse(dec).eval()

    n, g = args.queries, args.grid
    image = torch.zeros(1, 3, cfg.cnn_image_size, cfg.cnn_image_size)
    fs = [torch.zeros(1, 1024, g, g) for _ in range(4)]
    t_seg = torch.zeros(n, 2048)
    boxes = torch.zeros(n, 4)
    with torch.no_grad():
        out = m(image, *fs, t_seg, boxes)
    print("out", tuple(out.shape), flush=True)
    torch.onnx.export(
        m, (image, *fs, t_seg, boxes), args.out,
        input_names=["image", "f0", "f1", "f2", "f3", "t_seg", "boxes"],
        output_names=["mask_logits_coarse"],
        opset_version=args.opset, dynamo=False, do_constant_folding=True,
    )
    import onnx
    gr = onnx.load(args.out)
    onnx.checker.check_model(gr)
    ops = {}
    for node in gr.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    print("nodes", len(gr.graph.node), "ops", sorted(ops.items(), key=lambda kv: -kv[1])[:25])
    print("inputs", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in gr.graph.input])


if __name__ == "__main__":
    main()

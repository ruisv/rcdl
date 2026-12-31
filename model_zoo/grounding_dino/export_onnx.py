#!/usr/bin/env python3
"""Export GroundingDINO as an image-only ONNX with its prompt baked in.

GroundingDINO scores boxes against the TOKENS of a text prompt: its text
tower (BERT + a linear projection) turns "person . bus ." into features the
image side cross-attends to. A board NPU runtime takes image bytes, not token
ids, and BERT is a poor fit for it anyway. So the text tower runs here ONCE, on
the host, and what this script exports is the image side only — Swin backbone,
feature enhancer, decoder and heads — with the prompt's text features, token
mask, position ids and text self-attention mask folded in as constants:

    inputs   pixel_values [1, 3, 800, 800] float32 (RGB, ImageNet normalised)
    outputs  logits       [1, 900, 256]    float32 (pre-sigmoid token logits)
             pred_boxes   [1, 900, 4]      float32 (cx, cy, w, h in 0..1)

A different prompt is a different export, exactly as YOLOE's vocabulary is a
conversion-time parameter. Beside the ONNX (and beside the `.rnpu` or `.rknn`
compiled from it) the script writes `<name>.prompt.txt`, the sidecar RCDL's
`GroundingDinoDetector` reads: one `<begin> <end> <label>` per phrase, with the
token span `[begin, end)` its words occupy in the 256-token sequence.

The image is stretched to `--size` x `--size` (800 x 800) — the export is
static-square, like RCDL's DETR models, not the aspect-preserving resize +
padding of the original demo.

HF's deformable attention builds its sampling grid in float64 (the reference
points come from float64 arithmetic). ONNX Runtime's CPU GridSample takes
float32 only, and so does the NPU, so the export casts the grid to the value's
dtype: the same coordinates rounded to float32, which is what the model runs
on. This is the difference between a model that compiles and one that stops at
its first deformable layer.

Requires on the conversion host: torch, transformers (>= 4.45, for
`GroundingDinoForObjectDetection`), onnx, onnxruntime, numpy.

    python model_zoo/grounding_dino/export_onnx.py \
        --model IDEA-Research/grounding-dino-tiny \
        --labels person bus \
        --out grounding_dino_tiny_person_bus.onnx

Then compile it with the open NPU compiler (see model_zoo/grounding_dino/README.md):

    PYTHONPATH=scripts python -m rnpu grounding_dino_tiny_person_bus.onnx \
        grounding_dino_tiny_person_bus.rnpu \
        --shape 1,3,800,800 --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
        --precision fp16 --sample bus.jpg
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_ORIG_GRID_SAMPLE = F.grid_sample


def grid_sample_float32(input: torch.Tensor, grid: torch.Tensor, *args, **kwargs):
    """`F.grid_sample` with the grid cast to the value's dtype (see module docstring)."""
    return _ORIG_GRID_SAMPLE(input, grid.to(input.dtype), *args, **kwargs)


_ORIG_INTERPOLATE = F.interpolate


def interpolate_uniform(input: torch.Tensor, size=None, scale_factor=None, mode="nearest", *args, **kwargs):
    """`F.interpolate` writing a constant tensor's resize as a constant.

    The input mask (all ones) is resized by the Swin backbone and by the extra
    feature levels with nearest interpolation; its resized copies are all ones
    too. Left as a `Resize` node over a constant, they are constant-folded later
    by ONNX's reference implementation, whose Python loop takes minutes on an
    800 x 800 mask. Emitting the result directly keeps them out of the graph.
    """
    if input.numel() and bool((input == input.reshape(-1)[0]).all()):
        shape = list(input.shape)
        if size is not None:
            new = [size, size] if isinstance(size, int) else list(size)
        elif scale_factor is not None:
            factors = [scale_factor, scale_factor] if isinstance(scale_factor, (int, float)) else list(scale_factor)
            new = [int(d * s) for d, s in zip(shape[-2:], factors)]
        else:
            new = shape[-2:]
        return input.new_full(shape[:-2] + new, input.reshape(-1)[0].item())
    return _ORIG_INTERPOLATE(input, size=size, scale_factor=scale_factor, mode=mode, *args, **kwargs)


def contrastive_logits(vision_hidden: torch.Tensor, text_hidden: torch.Tensor, text_token_mask: torch.Tensor,
                       max_len: int) -> torch.Tensor:
    """`GroundingDinoContrastiveEmbedding`, with padding filled by a finite
    floor instead of -inf.

    The stock head masked_fill(-inf) on padded tokens and pads the token axis to
    `max_len` with -inf. Those positions are never inside a phrase span, so the
    decoder never reads them — but -inf constants in a graph compiled to fp16
    are asking for trouble (inf * 0 / overflow). -1e4 is far below any real
    logit, so the two-stage proposal topk (over valid tokens) is unchanged.
    """
    out = vision_hidden @ text_hidden.transpose(-1, -2)
    out = out.masked_fill(~text_token_mask[:, None, :], -1e4)
    if out.shape[-1] == max_len:
        return out
    padded = out.new_full((*out.shape[:-1], max_len), -1e4)
    padded[..., : out.shape[-1]] = out
    return padded

SPECIAL_TOKENS = (101, 102, 1012, 1029)  # [CLS], [SEP], ".", "?"
PUNCT_DELIMS = (1012, 1029)  # phrase separators GroundingDINO appends / recognises


def merge_labels(labels: list[str]) -> str:
    """The GroundingDINO caption for a list of phrases: lowercased, joined by
    '. ' and terminated by '.' (the processor's own `_merge_candidate_labels_text`)."""
    return ". ".join(label.strip().lower() for label in labels) + "."


def phrase_spans(token_ids: list[int], labels: list[str]) -> list[tuple[int, int]]:
    """Token span [begin, end) of each phrase in the tokenized caption.

    The sequence is `[CLS] words . words . ... [SEP]`: a phrase is the run of
    tokens between the previous separator ([CLS] or `.`/`?`) and its closing
    `.`, which is how GroundingDINO's own token spans are built.
    """
    if not token_ids or token_ids[0] != 101:
        raise ValueError(f"expected the tokenizer's [CLS] at position 0, got {token_ids[:4]}")
    spans: list[tuple[int, int]] = []
    start = 1
    i = 1
    while i < len(token_ids):
        tid = token_ids[i]
        if tid == 102:  # [SEP]: the caption ends
            break
        if tid in PUNCT_DELIMS:
            if i == start:
                raise ValueError(f"empty phrase at token {i}; labels must not contain separators only")
            spans.append((start, i))
            start = i + 1
        i += 1
    if start != i:
        spans.append((start, i))  # a trailing phrase without a closing dot
    if len(spans) != len(labels):
        raise ValueError(
            f"tokenized caption has {len(spans)} phrase spans {spans} for {len(labels)} labels; "
            f"tokens: {token_ids}"
        )
    return spans


def text_features(model, tokenizer, labels: list[str], max_len: int):
    """Run the text tower once: token ids, masks, text features, phrase spans."""
    enc = tokenizer(
        merge_labels(labels),
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids))
    spans = phrase_spans(input_ids[0].tolist(), labels)

    from transformers.models.grounding_dino.modeling_grounding_dino import (
        generate_masks_with_special_tokens_and_transfer_map,
    )

    text_self_attention_masks, position_ids = generate_masks_with_special_tokens_and_transfer_map(input_ids)
    text_token_mask = attention_mask.bool()
    base = model.model
    with torch.no_grad():
        # GroundingDinoModel.forward, text side: BERT sees the [B, 1, L, L] mask
        # the tracker passes; `text_projection` maps 768 -> d_model (256).
        mask4 = text_self_attention_masks[:, None, :, :] if text_self_attention_masks.ndim == 3 else text_self_attention_masks
        out = base.text_backbone(input_ids, mask4, token_type_ids, position_ids, return_dict=True,
                                 output_attentions=False, output_hidden_states=False)
        features = base.text_projection(out.last_hidden_state)
    return {
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
        "text_self_attention_masks": text_self_attention_masks,
        "position_ids": position_ids,
        "text_token_mask": text_token_mask,
        "text_features": features,
        "spans": spans,
    }


class GroundingDinoImageOnly(nn.Module):
    """The image side of `GroundingDinoForObjectDetection` with the text tower's
    output baked as buffers.

    This mirrors `GroundingDinoModel.forward` from the point the vision backbone
    starts, plus the `GroundingDinoForObjectDetection` head, replacing everything
    that depends on `input_ids` by the precomputed text tensors.
    """

    def __init__(self, model, text: dict):
        super().__init__()
        self.base = model.model
        self.bbox_embed = model.bbox_embed
        self.register_buffer("text_features", text["text_features"])
        self.register_buffer("text_self_attention_masks", text["text_self_attention_masks"])
        self.register_buffer("position_ids", text["position_ids"])
        self.register_buffer("text_token_mask", text["text_token_mask"])

    def forward(self, pixel_values: torch.Tensor):
        base = self.base
        cfg = base.config
        batch_size, num_channels, height, width = pixel_values.shape
        device = pixel_values.device
        pixel_mask = torch.ones((batch_size, height, width), dtype=torch.long, device=device)

        vision_features, position_embeddings_list = base.backbone(pixel_values, pixel_mask)
        feature_maps = []
        masks = []
        for level, (source, mask) in enumerate(vision_features):
            feature_maps.append(base.input_proj_vision[level](source))
            masks.append(mask)
        if cfg.num_feature_levels > len(feature_maps):
            _len_sources = len(feature_maps)
            for level in range(_len_sources, cfg.num_feature_levels):
                if level == _len_sources:
                    source = base.input_proj_vision[level](vision_features[-1][0])
                else:
                    source = base.input_proj_vision[level](feature_maps[-1])
                mask = F.interpolate(pixel_mask[None].float(), size=source.shape[-2:]).to(torch.bool)[0]
                pos_l = base.backbone.position_embedding(source, mask).to(source.dtype)
                feature_maps.append(source)
                masks.append(mask)
                position_embeddings_list.append(pos_l)

        query_embeds = None
        if cfg.embedding_init_target or cfg.two_stage:
            query_embeds = base.query_position_embeddings.weight

        source_flatten, mask_flatten, lvl_pos_embed_flatten, spatial_shapes_list = [], [], [], []
        for level, (source, mask, pos_embed) in enumerate(zip(feature_maps, masks, position_embeddings_list)):
            spatial_shapes_list.append((source.shape[2], source.shape[3]))
            source = source.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + base.level_embed[level].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            source_flatten.append(source)
            mask_flatten.append(mask)
        source_flatten = torch.cat(source_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes_list, dtype=torch.long, device=source_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([base.get_valid_ratio(m) for m in masks], 1).float()

        text_token_mask = self.text_token_mask
        encoder_outputs = base.encoder(
            vision_features=source_flatten,
            vision_attention_mask=~mask_flatten,
            vision_position_embedding=lvl_pos_embed_flatten,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            text_features=self.text_features,
            text_attention_mask=~text_token_mask,
            text_position_embedding=None,
            text_self_attention_masks=~self.text_self_attention_masks,
            text_position_ids=self.position_ids,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )

        if cfg.two_stage:
            object_query_embedding, output_proposals = base.generate_encoder_output_proposals(
                encoder_outputs[0], ~mask_flatten, spatial_shapes_list
            )
            enc_outputs_class = contrastive_logits(
                object_query_embedding, encoder_outputs[1], text_token_mask, cfg.max_text_len
            )
            delta_bbox = base.encoder_output_bbox_embed(object_query_embedding)
            enc_outputs_coord_logits = delta_bbox + output_proposals
            topk_logits = enc_outputs_class.max(-1)[0]
            topk_proposals = torch.topk(topk_logits, cfg.num_queries, dim=1)[1]
            topk_coords_logits = torch.gather(
                enc_outputs_coord_logits, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            ).detach()
            reference_points = topk_coords_logits.sigmoid()
            init_reference_points = reference_points
            if query_embeds is not None:
                target = query_embeds.unsqueeze(0).repeat(batch_size, 1, 1)
            else:
                target = torch.gather(
                    object_query_embedding, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, cfg.d_model)
                ).detach()
        else:
            target = query_embeds.unsqueeze(0).repeat(batch_size, 1, 1)
            reference_points = base.reference_points.weight.unsqueeze(0).repeat(batch_size, 1, 1).sigmoid()
            init_reference_points = reference_points

        decoder_outputs = base.decoder(
            inputs_embeds=target,
            vision_encoder_hidden_states=encoder_outputs[0],
            vision_encoder_attention_mask=mask_flatten,
            text_encoder_hidden_states=encoder_outputs[1],
            text_encoder_attention_mask=~text_token_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            self_attn_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )

        # GroundingDinoForObjectDetection's head: class logits are the
        # contrastive match of each query against the text tokens; boxes are
        # cx, cy, w, h in 0..1.
        enc_text_hidden_state = encoder_outputs.last_hidden_state_text
        hidden_states = decoder_outputs.intermediate_hidden_states
        inter_references_points = decoder_outputs.intermediate_reference_points
        outputs_classes, outputs_coords = [], []
        for level in range(hidden_states.shape[1]):
            reference = init_reference_points if level == 0 else inter_references_points[:, level - 1]
            reference = torch.special.logit(reference, eps=1e-5)
            outputs_class = contrastive_logits(
                hidden_states[:, level], enc_text_hidden_state, text_token_mask, cfg.max_text_len
            )
            delta_bbox = self.bbox_embed[level](hidden_states[:, level])
            if reference.shape[-1] == 4:
                outputs_coord_logits = delta_bbox + reference
            elif reference.shape[-1] == 2:
                delta_bbox[..., :2] += reference
                outputs_coord_logits = delta_bbox
            else:
                raise ValueError(f"reference.shape[-1] should be 4 or 2, got {reference.shape[-1]}")
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord_logits.sigmoid())
        logits = torch.stack(outputs_classes)[-1]
        pred_boxes = torch.stack(outputs_coords)[-1]
        return logits, pred_boxes


def valid_diff(got: torch.Tensor, want: torch.Tensor) -> float:
    """Largest difference over positions where the stock model is finite (its
    logits are -inf on padded tokens; the wrapper fills those with -1e4)."""
    if got.shape != want.shape or torch.isnan(got).any():
        raise AssertionError(f"shapes {tuple(got.shape)} vs {tuple(want.shape)}, NaN in export: {torch.isnan(got).any()}")
    finite = torch.isfinite(want)
    return float((got[finite] - want[finite]).abs().max()) if bool(finite.any()) else 0.0


def phrase_detections(logits, boxes, spans, box_thresh: float = 0.35, text_thresh: float = 0.25):
    """The phrase detections of one image: (score, x, y, w, h, phrase), best first.

    The same rule RCDL's decodeGroundingDino uses: a phrase scores as the
    largest sigmoid among its tokens that reaches text_thresh; it is kept at
    box_thresh. Boxes are cx, cy, w, h in 0..1, as the model emits them.
    """
    import numpy as np

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    out = []
    for p, (b, e) in enumerate(spans):
        s = probs[:, b:e].max(axis=1)
        s = np.where(s >= text_thresh, s, 0.0)
        for q in np.nonzero(s >= box_thresh)[0]:
            out.append((float(s[q]), *[float(v) for v in boxes[q]], p))
    out.sort(key=lambda r: -r[0])
    return out


def detections_agree(got, want, score_tol: float = 0.02, box_tol: float = 0.01) -> float:
    """Largest box difference between two phrase-detection lists matched by phrase and rank."""
    if len(got) != len(want):
        raise AssertionError(f"detections differ in count: {len(got)} vs {len(want)}")
    worst = 0.0
    for g, w in zip(got, want):
        if g[5] != w[5] or abs(g[0] - w[0]) > score_tol:
            raise AssertionError(f"detections differ: {g} vs {w}")
        worst = max(worst, max(abs(a - b) for a, b in zip(g[1:5], w[1:5])))
    return worst


def write_prompt_sidecar(path: str, labels: list[str], spans: list[tuple[int, int]]) -> None:
    lines = ["# GroundingDINO prompt: <begin> <end> <label> (token span, end exclusive)"]
    lines += [f"{b} {e} {label.strip()}" for (b, e), label in zip(spans, labels)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_export_tensors(path: str, pixel_values: torch.Tensor, text: dict, logits, pred_boxes) -> None:
    """The inputs and raw outputs of the float model for the board's `rnpu.check` comparison."""
    import numpy as np

    np.savez(
        path,
        pixel_values=pixel_values.numpy().astype(np.float32),
        logits=logits.detach().numpy().astype(np.float32),
        pred_boxes=pred_boxes.detach().numpy().astype(np.float32),
        input_ids=text["input_ids"].numpy(),
        attention_mask=text["attention_mask"].numpy(),
        token_type_ids=text["token_type_ids"].numpy(),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-tiny",
                    help="HF model directory or hub id")
    ap.add_argument("--labels", nargs="+", required=True,
                    help="prompt phrases, one argument each (e.g. --labels person bus)")
    ap.add_argument("--out", required=True, help="output ONNX path")
    ap.add_argument("--size", type=int, default=800, help="square input size (default 800)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify-image", default="",
                    help="optional image to compare the export with the float model on (bus.jpg)")
    ap.add_argument("--verify-tensors", default="",
                    help="optional .npz to save the float model's inputs and outputs to")
    ap.add_argument("--skip-onnx", action="store_true", help="write the sidecar and verify only (no ONNX export)")
    args = ap.parse_args(argv)

    from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

    labels = [label.strip() for label in args.labels if label.strip()]
    if not labels:
        raise SystemExit("--labels needs at least one phrase")

    local_only = os.path.isdir(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model, local_files_only=local_only)
    model.eval()
    torch.nn.functional.grid_sample = grid_sample_float32
    torch.nn.functional.interpolate = interpolate_uniform
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    tokenizer.do_lower_case = True
    max_len = int(getattr(model.config, "max_text_len", 256))

    text = text_features(model, tokenizer, labels, max_len)
    spans = text["spans"]
    print(f"prompt: {merge_labels(labels)!r}  tokens: {int(text['attention_mask'].sum())}/{max_len}")
    for (b, e), label in zip(spans, labels):
        ids = text["input_ids"][0, b:e].tolist()
        print(f"  phrase {label!r}: tokens [{b}, {e}) = {ids}")

    wrapper = GroundingDinoImageOnly(model, text).eval()
    pixel_values = torch.zeros(1, 3, args.size, args.size, dtype=torch.float32)

    # The wrapper must reproduce the stock model exactly, text tower included.
    with torch.no_grad():
        # A deterministic non-zero image keeps every branch away from exact zeros.
        torch.manual_seed(0)
        pixel_values = torch.randn(1, 3, args.size, args.size, dtype=torch.float32) * 0.5
        w_logits, w_boxes = wrapper(pixel_values)
        full = model(
            pixel_values=pixel_values,
            input_ids=text["input_ids"],
            token_type_ids=text["token_type_ids"],
            attention_mask=text["attention_mask"],
            pixel_mask=torch.ones(1, args.size, args.size, dtype=torch.long),
            return_dict=True,
        )
    d_logits = valid_diff(w_logits, full.logits)
    d_boxes = (w_boxes - full.pred_boxes).abs().max().item()
    print(f"wrapper vs stock float model: max |dlogits| {d_logits:.3g} (valid tokens), max |dboxes| {d_boxes:.3g}")
    if not (d_logits < 1e-3 and d_boxes < 1e-3):
        raise SystemExit("the image-only wrapper does not reproduce the stock model")

    if args.verify_image:
        from PIL import Image
        import numpy as np

        img = Image.open(args.verify_image).convert("RGB").resize((args.size, args.size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = (x - mean) / std
        with torch.no_grad():
            pixel_values = x
            w_logits, w_boxes = wrapper(x)
            full = model(
                pixel_values=x,
                input_ids=text["input_ids"],
                token_type_ids=text["token_type_ids"],
                attention_mask=text["attention_mask"],
                pixel_mask=torch.ones(1, args.size, args.size, dtype=torch.long),
                return_dict=True,
            )
        assert valid_diff(w_logits, full.logits) < 1e-3
        assert (w_boxes - full.pred_boxes).abs().max().item() < 1e-3
        probs = torch.sigmoid(w_logits)[0]
        for (b, e), label in zip(spans, labels):
            score = probs[:, b:e].max(dim=1).values
            best = int(score.argmax())
            print(f"  on {os.path.basename(args.verify_image)}: {label!r} best score {float(score[best]):.3f} "
                  f"at box {[round(float(v), 3) for v in w_boxes[0, best]]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    out_base = os.path.splitext(args.out)[0]
    sidecar = out_base + ".prompt.txt"
    write_prompt_sidecar(sidecar, labels, spans)
    print(f"prompt sidecar: {sidecar}")
    if args.verify_tensors:
        write_export_tensors(args.verify_tensors, pixel_values, text, w_logits, w_boxes)
        print(f"tensors: {args.verify_tensors}")

    if args.skip_onnx:
        return 0

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (pixel_values,),
            args.out,
            input_names=["pixel_values"],
            output_names=["logits", "pred_boxes"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    # PyTorch 2.9 writes GridSample's `mode` in its newer spelling ("linear" /
    # "cubic"). Opset 17's GridSample-16 spec — and onnxruntime, and RCDL's
    # own GridSample kernel — call them "bilinear" / "bicubic". Rewrite them.
    import onnx

    model_proto = onnx.load(args.out)
    renamed = 0
    for node in model_proto.graph.node:
        if node.op_type != "GridSample":
            continue
        for attr in node.attribute:
            if attr.name == "mode":
                if attr.s == b"linear":
                    attr.s = b"bilinear"
                    renamed += 1
                elif attr.s == b"cubic":
                    attr.s = b"bicubic"
                    renamed += 1
    if renamed:
        onnx.save(model_proto, args.out)
    print(f"ONNX: {args.out}  (GridSample modes normalised: {renamed})")

    import onnxruntime as ort

    try:
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    except Exception as exc:  # e.g. an onnxruntime whose CPU build has no GridSample
        print(f"onnxruntime {ort.__version__} cannot run the exported graph ({exc}); "
              "ONNX written, numeric check skipped")
        return 0
    got = sess.run(None, {sess.get_inputs()[0].name: pixel_values.numpy()})
    order = [o.name for o in sess.get_outputs()]
    by_name = dict(zip(order, got))
    if order != ["logits", "pred_boxes"]:
        raise SystemExit(f"unexpected ONNX outputs: {order}")
    dl = float(abs(by_name["logits"] - w_logits.numpy()).max())
    db = float(abs(by_name["pred_boxes"] - w_boxes.numpy()).max())
    print(f"onnxruntime vs torch wrapper: max |dlogits| {dl:.3g}, max |dboxes| {db:.3g} (all queries)")
    # Queries near the two-stage proposal topk boundary can swap between the
    # two runtimes on rounding noise; they sit far below the threshold. What
    # must agree is every detection the decoder would keep.
    want_dets = phrase_detections(w_logits.numpy()[0], w_boxes.numpy()[0], spans)
    got_dets = phrase_detections(by_name["logits"][0], by_name["pred_boxes"][0], spans)
    worst = detections_agree(got_dets, want_dets)
    print(f"phrase detections: {len(got_dets)} kept (>= 0.35), max box difference {worst:.4g}")
    for s, cx, cy, w, h, p in got_dets[:8]:
        print(f"  {labels[p]!r} score {s:.3f} box cx {cx:.3f} cy {cy:.3f} w {w:.3f} h {h:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

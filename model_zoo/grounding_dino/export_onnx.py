#!/usr/bin/env python3
"""Export GroundingDINO / MM-Grounding-DINO as an image-only ONNX with its prompt baked in.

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

Both families share the architecture (Swin backbone, BERT text tower, 900
queries, 256-token captions) and differ in the contrastive head only —
`MMGroundingDinoContrastiveEmbedding` scales the match by `1/sqrt(d_model)`
and adds a learned bias. Pass `--model openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det`
(or another `openmmlab-community/mm_grounding_dino_*`) for the MM family;
the wrapper check and the sidecar format are the same.

The image is stretched to `--size` x `--size` (800 x 800) — the export is
static-square, like RCDL's DETR models, not the aspect-preserving resize +
padding of the original demo.

HF's deformable attention builds its sampling grid in float64 (the reference
points come from float64 arithmetic). ONNX Runtime's CPU GridSample takes
float32 only, and so does the NPU, so the export casts the grid to the value's
dtype: the same coordinates rounded to float32, which is what the model runs
on. This is the difference between a model that compiles and one that stops at
its first deformable layer.

Requires on the conversion host: torch, onnx, onnxruntime, numpy, and
transformers. GroundingDINO needs transformers >= 4.45
(`GroundingDinoForObjectDetection`); the MM family needs >= 4.55, when
`transformers.models.mm_grounding_dino` was added. The exporter mirrors private
image-side modules and masks, so pin the tested torch/transformers versions in a
conversion environment instead of relying on an unbounded latest release.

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
                       max_len: int, scale: float = 1.0, bias: float | torch.Tensor = 0.0) -> torch.Tensor:
    """The families' contrastive heads, with padding filled by a finite floor
    instead of -inf.

    GroundingDINO's head is a plain match; MM-Grounding-DINO's scales it by
    `1/sqrt(d_model)` and adds its learned `bias` — same math, either way. The
    stock heads masked_fill(-inf) on padded tokens and pad the token axis to
    `max_len` with -inf. Those positions are never inside a phrase span, so the
    decoder never reads them — but -inf constants in a graph compiled to fp16
    are asking for trouble (inf * 0 / overflow). -1e4 is far below any real
    logit, so the two-stage proposal topk (over valid tokens) is unchanged.
    """
    out = (vision_hidden @ text_hidden.transpose(-1, -2)) * scale + bias
    out = out.masked_fill(~text_token_mask[:, None, :], -1e4)
    if out.shape[-1] == max_len:
        return out
    padded = out.new_full((*out.shape[:-1], max_len), -1e4)
    padded[..., : out.shape[-1]] = out
    return padded

from contextlib import contextmanager

def hf_modeling_module(model_type: str):
    """The `transformers.models.*.modeling_*` module of the family being exported.

    Both families share the export design — image side only, text features baked
    as buffers, one math for the contrastive head — and differ in the contrastive
    head only: `MMGroundingDinoContrastiveEmbedding` scales the match by
    `1/sqrt(d_model)` and adds a learned bias, `GroundingDinoContrastiveEmbedding`
    does neither.
    """
    if model_type == "mm-grounding-dino":
        from transformers.models.mm_grounding_dino import modeling_mm_grounding_dino as hf
    elif model_type == "grounding-dino":
        from transformers.models.grounding_dino import modeling_grounding_dino as hf
    else:
        raise ValueError(f"unsupported model_type {model_type!r} (expected grounding-dino or mm-grounding-dino)")
    return hf


# Two rewrites of HuggingFace's attention forwards, mathematically identical,
# that cut the elementwise traffic the stock code adds:
#
# - `fast_ms_deform_attn`: `torch.stack(sampling_value_list, -2).flatten(-2)`
#   materialises every level's sampled values a second time as one
#   [heads, head_dim, queries, levels*points] tensor (4 levels: hundreds of MB
#   at 800x800), only to multiply and sum it down to [heads, head_dim,
#   queries]. Summing level by level produces the same number with a quarter
#   of the copies.
# - `fast_bi_attn`: the stock fusion attention subtracts the global maximum
#   and clamps to +-50000 before each softmax (pre-shifts for an fp16 kernel
#   that is not here: softmax is shift-invariant and subtracts its own row
#   maximum), and masks the vision keys for the text->vision direction even
#   when the image side has no padding tokens. The rewrite keeps one mask
#   (text keys for vision->text, here a constant) and lets both softmaxes do
#   their own shifting.
#
# The wrapper runs them only while it computes, so the stock model call used
# to check the export still takes its own code paths.


def fast_ms_deform_attn(self, value, value_spatial_shapes, value_spatial_shapes_list, level_start_index,
                        sampling_locations, attention_weights, im2col_step):
    batch_size, _, num_heads, hidden_dim = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([height * width for height, width in value_spatial_shapes_list], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    # The points of a query go before it: GridSample then writes
    # [batch*heads, head_dim, num_points, num_queries], a contiguous row of
    # queries per point, and the sum over points is a reduction over a kept
    # inner axis (the 0.15 CPU runtime reduces a trailing axis one scalar at a
    # time). The values are the same as the trailing-axis form, bit for bit.
    weights = attention_weights.permute(0, 2, 3, 4, 1).reshape(
        batch_size * num_heads, num_levels * num_points, num_queries
    )
    output = None
    for level_id, (height, width) in enumerate(value_spatial_shapes_list):
        value_l_ = (
            value_list[level_id]
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch_size * num_heads, hidden_dim, height, width)
        )
        sampling_grid_l_ = sampling_grids[:, :, :, level_id].permute(0, 2, 3, 1, 4).flatten(0, 1)
        sampled = nn.functional.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        w_l = weights[:, level_id * num_points:(level_id + 1) * num_points]
        part = (sampled * w_l.unsqueeze(1)).sum(2)  # [batch*heads, hidden_dim, queries]
        output = part if output is None else output + part
    output = output.reshape(batch_size, num_heads * hidden_dim, num_queries)
    return output.transpose(1, 2).contiguous()


def fast_bi_attn(self, vision_features, text_features, vision_attention_mask=None, text_attention_mask=None):
    """`GroundingDinoBiMultiHeadAttention.forward` without the pre-softmax
    shifts and the vision-key mask.

    `vision_attention_mask` is ignored on purpose: the exported model has no
    padding on the image side (the wrapper's pixel_mask is all ones, so every
    key mask is False and the stock `masked_fill_` there is a no-op). The
    export checks the result against the stock model.
    """
    batch_size, tgt_len, _ = vision_features.size()
    vision_query_states = self._reshape(self.vision_proj(vision_features) * self.scale, tgt_len, batch_size)
    text_key_states = self._reshape(self.text_proj(text_features), -1, batch_size)
    vision_value_states = self._reshape(self.values_vision_proj(vision_features), -1, batch_size)
    text_value_states = self._reshape(self.values_text_proj(text_features), -1, batch_size)
    proj_shape = (batch_size * self.num_heads, -1, self.head_dim)
    vision_query_states = vision_query_states.view(*proj_shape)
    text_key_states = text_key_states.view(*proj_shape)
    vision_value_states = vision_value_states.view(*proj_shape)
    text_value_states = text_value_states.view(*proj_shape)

    attn_weights = torch.bmm(vision_query_states, text_key_states.transpose(1, 2))  # [B*H, V, T]
    vision_attn_weights = attn_weights
    if text_attention_mask is not None:
        # Padded text tokens get a finite floor, not -inf (see contrastive_logits).
        key_mask = text_attention_mask[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
        vision_attn_weights = attn_weights.masked_fill(key_mask, -1e4)
    vision_attn_weights = vision_attn_weights.softmax(dim=-1)
    text_attn_weights = attn_weights.transpose(1, 2).softmax(dim=-1)
    vision_attn_probs = F.dropout(vision_attn_weights, p=self.dropout, training=self.training)
    text_attn_probs = F.dropout(text_attn_weights, p=self.dropout, training=self.training)

    vision_attn_output = torch.bmm(vision_attn_probs, text_value_states)
    text_attn_output = torch.bmm(text_attn_probs, vision_value_states)
    vision_attn_output = vision_attn_output.view(batch_size, self.num_heads, tgt_len, self.head_dim)
    vision_attn_output = vision_attn_output.transpose(1, 2).reshape(batch_size, tgt_len, self.embed_dim)
    text_attn_output = text_attn_output.view(batch_size, self.num_heads, -1, self.head_dim)
    text_attn_output = text_attn_output.transpose(1, 2).reshape(batch_size, -1, self.embed_dim)
    vision_attn_output = self.out_vision_proj(vision_attn_output)
    text_attn_output = self.out_text_proj(text_attn_output)
    return (vision_attn_output, vision_attn_weights), (text_attn_output, text_attn_weights)


@contextmanager
def fast_attention_paths(hf):
    """Route the HF attention modules through the two rewrites above."""
    bi_cls = getattr(hf, "GroundingDinoBiMultiHeadAttention", None) or hf.MMGroundingDinoBiMultiHeadAttention
    orig_ms = hf.MultiScaleDeformableAttention.forward
    orig_bi = bi_cls.forward
    hf.MultiScaleDeformableAttention.forward = fast_ms_deform_attn
    bi_cls.forward = fast_bi_attn
    try:
        yield
    finally:
        hf.MultiScaleDeformableAttention.forward = orig_ms
        bi_cls.forward = orig_bi


SPECIAL_TOKENS = (101, 102, 1012, 1029)  # [CLS], [SEP], ".", "?"
PUNCT_DELIMS = (1012, 1029)  # phrase separators GroundingDINO appends / recognises


def merge_labels(labels: list[str]) -> str:
    """The GroundingDINO caption for a list of phrases: lowercased, joined by
    '. ' and terminated by '.' (the processor's own `_merge_candidate_labels_text`)."""
    return ". ".join(label.strip().lower() for label in labels) + "."


def validate_labels(labels: list[str]) -> list[str]:
    """Clean and check the prompt phrases. Raises SystemExit (the CLI's error
    path) on a phrase GroundingDINO's caption syntax cannot represent: a '.' or
    '?' (it uses them to split phrases) or a line break (the sidecar is one
    line per phrase). Returns the trimmed, non-empty phrases.
    """
    labels = [label.strip() for label in labels if label.strip()]
    if not labels:
        raise SystemExit("--labels needs at least one phrase")
    for label in labels:
        if "." in label or "?" in label:
            raise SystemExit(f"label {label!r} contains '.' or '?': GroundingDINO uses them to separate phrases")
        if "\n" in label or "\r" in label:
            raise SystemExit(f"label {label!r} contains a line break, which the prompt sidecar cannot represent")
    return labels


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


def text_features(model, tokenizer, labels: list[str], max_len: int, hf_mod) -> dict:
    """Run the text tower once: token ids, masks, text features, phrase spans."""
    caption = merge_labels(labels)
    full_ids = tokenizer(caption, add_special_tokens=True)["input_ids"]
    if len(full_ids) > max_len:
        raise ValueError(
            f"the prompt is {len(full_ids)} tokens, past the model's max_text_len {max_len} "
            f"({caption!r}); a truncated caption would drop phrases — shorten the labels"
        )
    enc = tokenizer(
        caption,
        add_special_tokens=True,
        padding="max_length",
        truncation=False,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids))
    spans = phrase_spans(input_ids[0].tolist(), labels)

    text_self_attention_masks, position_ids = hf_mod.generate_masks_with_special_tokens_and_transfer_map(input_ids)
    text_token_mask = attention_mask.bool()
    base = model.model
    with torch.no_grad():
        # GroundingDinoModel.forward, text side: BERT sees the self-attention
        # mask exactly as the stock model passes it ([B, L, L]; wrap a [B, L]
        # mask only if the family returns one), and `text_projection` maps
        # 768 -> d_model (256).
        text_mask = text_self_attention_masks
        if text_mask.ndim == 2:
            text_mask = text_mask[:, None, :, :]
        out = base.text_backbone(input_ids, text_mask, token_type_ids, position_ids, return_dict=True,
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
    """The image side of `GroundingDinoForObjectDetection` / `MMGroundingDinoForObjectDetection`
    with the text tower's output baked as buffers.

    This mirrors `<family>Model.forward` from the point the vision backbone
    starts, plus the `*ForObjectDetection` head, replacing everything that
    depends on `input_ids` by the precomputed text tensors.
    """

    def __init__(self, model, text: dict, hf_mod):
        super().__init__()
        self.base = model.model
        self.bbox_embed = model.bbox_embed
        self.hf_mod = hf_mod
        cfg = self.base.config
        self.is_mm = cfg.model_type == "mm-grounding-dino"
        # MM's head divides the match by sqrt(d_model) and adds a learned bias
        # (one `MMGroundingDinoContrastiveEmbedding.bias` per decoder layer, plus
        # one on the two-stage encoder head); GroundingDINO's head does neither.
        self.contrastive_scale = cfg.d_model ** -0.5 if self.is_mm else 1.0
        if isinstance(model.class_embed, nn.ModuleList):
            # GroundingDINO's contrastive embedding has no bias at all; MM's
            # has one learned scalar per decoder layer.
            self.class_biases = [getattr(ce, "bias", None) for ce in model.class_embed]
        else:
            self.class_biases = None
        enc_head = getattr(self.base, "encoder_output_class_embed", None)
        self.enc_class_bias = getattr(enc_head, "bias", None)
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
        with fast_attention_paths(self.hf_mod):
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
                object_query_embedding, encoder_outputs[1], text_token_mask, cfg.max_text_len,
                self.contrastive_scale, self.enc_class_bias if self.enc_class_bias is not None else 0.0,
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

        with fast_attention_paths(self.hf_mod):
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

        # The family head: class logits are the contrastive match of each query
        # against the text tokens (scaled and biased per layer on MM-Grounding-DINO);
        # boxes are cx, cy, w, h in 0..1.
        enc_text_hidden_state = encoder_outputs.last_hidden_state_text
        hidden_states = decoder_outputs.intermediate_hidden_states
        inter_references_points = decoder_outputs.intermediate_reference_points
        outputs_classes, outputs_coords = [], []
        for level in range(hidden_states.shape[1]):
            reference = init_reference_points if level == 0 else inter_references_points[:, level - 1]
            reference = torch.special.logit(reference, eps=1e-5)
            bias = self.class_biases[level] if self.class_biases is not None and self.class_biases[level] is not None else 0.0
            outputs_class = contrastive_logits(
                hidden_states[:, level], enc_text_hidden_state, text_token_mask, cfg.max_text_len,
                self.contrastive_scale, bias,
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


def detections_agree(got, want, score_tol: float = 0.02, box_tol: float = 0.01):
    """Compare two phrase-detection lists by phrase and rank; (worst box, worst score).

    Query indices are not comparable between two runs of the model: the
    two-stage head picks its 900 queries by a topk over every proposal, and
    two runtimes (or two summation orders) can order proposals that sit on
    that cut differently. What must agree is the detections the decoder
    keeps, so the comparison is on those.
    """
    if len(got) != len(want):
        raise AssertionError(f"detections differ in count: {len(got)} vs {len(want)}")
    worst_box = worst_score = 0.0
    for g, w in zip(got, want):
        if g[5] != w[5]:
            raise AssertionError(f"detections differ in phrase order: {g} vs {w}")
        worst_score = max(worst_score, abs(g[0] - w[0]))
        worst_box = max(worst_box, max(abs(a - b) for a, b in zip(g[1:5], w[1:5])))
        if worst_score > score_tol or worst_box > box_tol:
            raise AssertionError(f"detections differ: {g} vs {w}")
    return worst_box, worst_score


def phrase_detections_of(logits, boxes, spans, box_thresh: float = 0.35, text_thresh: float = 0.25):
    """`phrase_detections` for a batch-1 `(logits, boxes)` pair, numpy or torch."""
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    if hasattr(boxes, "detach"):
        boxes = boxes.detach().cpu().numpy()
    if logits.ndim == 3:
        logits = logits[0]
    if boxes.ndim == 3:
        boxes = boxes[0]
    return phrase_detections(logits, boxes, spans, box_thresh, text_thresh)


def prompt_digest(labels: list[str], spans: list[tuple[int, int]]) -> int:
    """FNV-1a of the canonical phrase lines, matching the C++ sidecar reader.

    This is an integrity check for an edited or truncated sidecar, not a
    signature binding the file to one particular exported model.
    """
    h = 1469598103934665603
    for (begin, end), label in zip(spans, labels):
        for byte in f"{begin} {end} {label.strip()}\n".encode("utf-8"):
            h ^= byte
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def write_prompt_sidecar(path: str, labels: list[str], spans: list[tuple[int, int]], tokens: int = 0) -> None:
    """Write the prompt sidecar RCDL reads beside the model.

    ``tokens`` is the caption's non-padding token count (attention_mask sum),
    which the detector checks against the model's valid-token pattern. The
    digest covers the phrase lines. Older readers ignore the two headers.
    """
    lines = ["# GroundingDINO prompt: <begin> <end> <label> (token span, end exclusive)"]
    if tokens:
        lines.append(f"# tokens: {int(tokens)}")
    lines.append(f"# digest: 0x{prompt_digest(labels, spans):016x}")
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

    labels = validate_labels(args.labels)

    local_only = os.path.isdir(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model, local_files_only=local_only)
    model.eval()
    torch.nn.functional.grid_sample = grid_sample_float32
    torch.nn.functional.interpolate = interpolate_uniform
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    tokenizer.do_lower_case = True
    max_len = int(getattr(model.config, "max_text_len", 256))
    hf_mod = hf_modeling_module(model.config.model_type)
    print(f"model family: {model.config.model_type} ({type(model).__name__})")

    text = text_features(model, tokenizer, labels, max_len, hf_mod)
    spans = text["spans"]
    ids_in_spans = [int(i) for b, e in spans for i in text["input_ids"][0, b:e].tolist()]
    if 100 in ids_in_spans:  # BERT's [UNK]: the text tower cannot represent that prompt token.
        unknown = [label for (b, e), label in zip(spans, labels)
                   if 100 in text["input_ids"][0, b:e].tolist()]
        print(f"warning: tokenizer maps part of {unknown!r} to [UNK]; both families use an English BERT "
              "tokenizer and the text tower cannot ground terms it cannot tokenize — use English prompt terms")
    print(f"prompt: {merge_labels(labels)!r}  tokens: {int(text['attention_mask'].sum())}/{max_len}")
    for (b, e), label in zip(spans, labels):
        ids = text["input_ids"][0, b:e].tolist()
        print(f"  phrase {label!r}: tokens [{b}, {e}) = {ids}")

    wrapper = GroundingDinoImageOnly(model, text, hf_mod).eval()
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
    # Query indices are not comparable between two runs (the two-stage topk
    # can order proposals on its cut differently on rounding noise), so the
    # check is on the detections the decoder keeps. Random noise rarely
    # reaches the default 0.35; if nothing does, compare at 0.05 instead.
    want_dets = phrase_detections_of(full.logits, full.pred_boxes, spans)
    got_dets = phrase_detections_of(w_logits, w_boxes, spans)
    probe = "default thresholds"
    if not want_dets:
        want_dets = phrase_detections_of(full.logits, full.pred_boxes, spans, 0.05, 0.05)
        got_dets = phrase_detections_of(w_logits, w_boxes, spans, 0.05, 0.05)
        probe = "thresholds 0.05"
    if not want_dets:
        raise SystemExit("the random probe image yields no detection to compare; pass --verify-image")
    worst_box, worst_score = detections_agree(got_dets, want_dets, score_tol=0.01, box_tol=0.01)
    print(f"wrapper vs stock float model ({probe}): {len(got_dets)} phrase detections, box difference "
          f"{worst_box:.4g}, score difference {worst_score:.4g}")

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
        want_dets = phrase_detections_of(full.logits, full.pred_boxes, spans)
        got_dets = phrase_detections_of(w_logits, w_boxes, spans)
        worst_box, worst_score = detections_agree(got_dets, want_dets, score_tol=0.01, box_tol=0.002)
        print(f"  on {os.path.basename(args.verify_image)}: wrapper vs stock float model, {len(got_dets)} detections, "
              f"box difference {worst_box:.4g}, score difference {worst_score:.4g}")
        probs = torch.sigmoid(w_logits)[0]
        for (b, e), label in zip(spans, labels):
            score = probs[:, b:e].max(dim=1).values
            best = int(score.argmax())
            print(f"  on {os.path.basename(args.verify_image)}: {label!r} best score {float(score[best]):.3f} "
                  f"at box {[round(float(v), 3) for v in w_boxes[0, best]]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    out_base = os.path.splitext(args.out)[0]
    sidecar = out_base + ".prompt.txt"
    write_prompt_sidecar(sidecar, labels, spans, int(text["attention_mask"].sum()))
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
    worst, worst_score = detections_agree(got_dets, want_dets, score_tol=0.01, box_tol=0.01)
    print(f"phrase detections: {len(got_dets)} kept (>= 0.35), max box difference {worst:.4g}, "
          f"max score difference {worst_score:.4g}")
    for s, cx, cy, w, h, p in got_dets[:8]:
        print(f"  {labels[p]!r} score {s:.3f} box cx {cx:.3f} cy {cy:.3f} w {w:.3f} h {h:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

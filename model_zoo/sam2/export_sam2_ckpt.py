#!/usr/bin/env python3
# Export SAM2.1 encoder/decoder ONNX at an arbitrary fixed img_size straight
# from the Meta checkpoint (512 chain: pos embed interpolates in forward).
# Outputs follow the X-AnyLabeling contract the task/board bench already uses:
#   encoder: image(raw 0..255 NOT in graph; input is NORMALIZED) -> fpn[3]
#   decoder(mem): image_embed, hr0, hr1, mask_input, has_mask_input,
#                 point_coords(orig scale), point_labels, orig_im_size
#             -> masks [1,3,S/4,S/4], iou [1,3]
#
# Two gotchas this script encodes:
# * torch 2.13 exports nn.Linear as a fused Gemm — gemmify2.py is NOT needed
#   and the toolkit 2.5.0 fuse_ops crash never triggers.
# * The sparse prompt embedding is built by calling _embed_points directly.
#   Going through PromptEncoder.forward drags in its `torch.empty((bs,0,256))`
#   cat, which onnxsim can't fold and rknn-toolkit2 2.5.0 rejects at build
#   (Concat shape-inference conflict); pad=False keeps the six input slots
#   as the only prompt tokens.
# Verify the export against SAM2ImagePredictor on the same image/prompt:
# expect cosine ~1.0 on the low-res logits (build the model with
# model.image_size=S so the predictor's sizes match).
import argparse, numpy as np, torch, torch.nn as nn
from pathlib import Path


def simplify_rounds(path, rounds):
    """Fold torch.onnx's shape machinery, round by round. The 512 graphs need a
    second round: the first exposes shape constants the next pass can fold."""
    if rounds <= 0:
        return
    import onnx
    import onnxsim
    model = onnx.load(str(path))
    for index in range(rounds):
        before = len(model.graph.node)
        model, ok = onnxsim.simplify(model)
        if not ok:
            raise SystemExit(f'onnxsim failed on {path} round {index + 1}')
        print(f'  {path.name}: onnxsim round {index + 1}, {before} -> {len(model.graph.node)} nodes')
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class EncWrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.enc = model.image_encoder
        self.conv_s0 = model.sam_mask_decoder.conv_s0  # 256->32
        self.conv_s1 = model.sam_mask_decoder.conv_s1  # 256->64
        self.no_mem_embed = model.no_mem_embed.reshape(1, -1, 1, 1)
    def forward(self, image):
        out = self.enc(image)
        fpn = out['backbone_fpn']  # [256,S/4],[256,S/8],[256,S/16] (scalp=1 drops stride32)
        return self.conv_s0(fpn[0]), self.conv_s1(fpn[1]), fpn[2] + self.no_mem_embed

class DecWrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.pe = model.sam_prompt_encoder
        self.md = model.sam_mask_decoder
        self.image_size = model.image_size
    def forward(self, image_embed, hr0, hr1, mask_input, has_mask_input,
                point_coords, point_labels, orig_im_size):
        # orig-scale coords -> model scale (stretch mapping, no letterbox)
        coords = (point_coords / orig_im_size) * float(self.image_size)
        sparse = self.pe._embed_points(coords, point_labels, pad=False)
        dense_mask = self.pe._embed_masks(mask_input)
        dense_nomask = self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            1, -1, image_embed.shape[2], image_embed.shape[3])
        dense = torch.where(has_mask_input.view(1, 1, 1, 1) > 0, dense_mask, dense_nomask)
        masks, iou, _, _ = self.md(
            image_embeddings=image_embed, image_pe=self.pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=True, repeat_image=False,
            high_res_features=[hr0, hr1])
        return masks, iou

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--img-size', type=int, required=True)
    ap.add_argument('--points', type=int, default=6)
    ap.add_argument('--sim-rounds', type=int, default=2,
                    help='onnxsim passes after export (default 2; 0 leaves the raw graph)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    S = args.img_size
    from sam2.build_sam import build_sam2
    model = build_sam2(args.config, args.ckpt, device='cpu',
                       hydra_overrides_extra=[f'model.image_size={S}'])
    model.eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    S4, S8, S32 = S // 4, S // 8, S // 16

    # ---- encoder ----
    enc_path = out / f'{args.tag}_encoder.onnx'
    torch.onnx.export(EncWrap(model),
        (torch.randn(1, 3, S, S),), str(enc_path),
        input_names=['image'],
        output_names=['high_res_feats_0', 'high_res_feats_1', 'image_embed'],
        opset_version=17, dynamo=False, do_constant_folding=True)
    simplify_rounds(enc_path, args.sim_rounds)
    print('encoder exported', enc_path.stat().st_size // 1024 // 1024, 'MB')

    # ---- decoder (mem) ----
    dec_path = out / f'{args.tag}_decoder_mem.onnx'
    rng = np.random.default_rng(7)
    coords = rng.uniform(0, S, (1, args.points, 2)).astype(np.float32)
    labels = np.array([[1.0, -1.0] + [-1.0] * (args.points - 2)], np.float32)
    dec_in = dict(
        image_embed=torch.randn(1, 256, S32, S32).numpy(),
        high_res_feats_0=torch.randn(1, 32, S4, S4).numpy(),
        high_res_feats_1=torch.randn(1, 64, S8, S8).numpy(),
        mask_input=torch.zeros(1, 1, S4, S4).numpy(),
        has_mask_input=np.zeros(1, np.float32),
        point_coords=coords, point_labels=labels,
        orig_im_size=np.array([S, S], np.float32))
    torch.onnx.export(DecWrap(model),
        tuple(torch.from_numpy(dec_in[k]) for k in
              ['image_embed','high_res_feats_0','high_res_feats_1','mask_input',
               'has_mask_input','point_coords','point_labels','orig_im_size']),
        str(dec_path),
        input_names=['image_embed','high_res_feats_0','high_res_feats_1','mask_input',
                     'has_mask_input','point_coords','point_labels','orig_im_size'],
        output_names=['masks', 'iou_predictions'],
        opset_version=17, dynamo=False, do_constant_folding=True)
    simplify_rounds(dec_path, args.sim_rounds)
    print('decoder exported', dec_path.stat().st_size // 1024 // 1024, 'MB')

    # ---- reference npz (raw 0..255 input + ORT outputs) ----
    import onnxruntime as ort
    raw = (rng.random((1, 3, S, S)) * 255).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(3,1,1)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(3,1,1)
    norm = ((raw / 255.0) - mean) / std
    so = ort.InferenceSession(str(enc_path), providers=['CPUExecutionProvider'])
    feats = dict(zip([o.name for o in so.get_outputs()], so.run(None, {'image': norm})))
    dec_feed = {k: torch.from_numpy(dec_in[k]).numpy() for k in dec_in}
    dec_feed['image_embed'] = feats['image_embed']
    dec_feed['high_res_feats_0'] = feats['high_res_feats_0']
    dec_feed['high_res_feats_1'] = feats['high_res_feats_1']
    do = ort.InferenceSession(str(dec_path), providers=['CPUExecutionProvider'])
    dec_out = dict(zip([o.name for o in do.get_outputs()], do.run(None, dec_feed)))
    np.savez_compressed(out / f'{args.tag}_ref.npz',
                        enc_in_raw=raw, enc_in_norm=norm, **feats,
                        **{k: v for k, v in dec_feed.items() if k not in feats}, **{f'dec_out_{k}': v for k, v in dec_out.items()})
    # inK/outK names are the order the board tools expect. rnpu --sample reads
    # the model's inputs from these, and rknn2_bench.py uses them for timing and
    # cosine checks, so the export leaves a directly reproducible pair.
    np.savez_compressed(out / f'{args.tag}_enc_bench.npz', in0=raw,
                        **{f'out{i}': feats[k] for i, k in
                           enumerate(['high_res_feats_0', 'high_res_feats_1', 'image_embed'])})
    dec_input_names = ['image_embed', 'high_res_feats_0', 'high_res_feats_1', 'mask_input',
                       'has_mask_input', 'point_coords', 'point_labels', 'orig_im_size']
    np.savez_compressed(out / f'{args.tag}_dec_bench.npz',
                        **{f'in{i}': dec_feed[k] for i, k in enumerate(dec_input_names)},
                        **{f'out{i}': dec_out[k] for i, k in enumerate(['masks', 'iou_predictions'])})
    print('ref npz written:', out / f'{args.tag}_ref.npz')
    print('board bench npz written:', out / f'{args.tag}_enc_bench.npz',
          out / f'{args.tag}_dec_bench.npz')
    print('shapes:', {k: v.shape for k, v in feats.items()},
          {k: v.shape for k, v in dec_out.items()})

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export Chinese-CLIP ViT-B/16 (OFA-Sys, Apache-2.0) as the ONNX models the
text-to-image search example runs: the image tower converts to a `.rnpu` the
board runs through `engine.embedder()`, and the text tower's vectors come out
as a query table (`.npy`, unit length) computed on the conversion host — the
same one-tower-on-the-board shape as SigLIP's zero-shot table, except the text
side is generated per query instead of per fixed vocabulary.

    python scripts/chinese_clip_export.py WEIGHTS_DIR OUT_DIR [--skip-text]

WEIGHTS_DIR holds the Hugging Face download of OFA-Sys/
chinese-clip-vit-base-patch16 (config.json, vocab.txt, pytorch_model.bin).
OUT_DIR gets:

  chinese_clip_b16_image_224.onnx    image [1,3,224,224] f32, RGB 0..255,
                                     the ImageNet-style mean/std folded in
                                     -> [1,512] (unit length only after the
                                     caller normalises).
  chinese_clip_b16_text_layers.onnx  the 12 transformer layers only: token
                                     embeddings ALREADY looked up — input
                                     [1,52,768] f32 (the embeddings module's
                                     position/token-type tables and its
                                     LayerNorm stay inside) -> [1,512]. This
                                     is the tensor the `.rnpu` compiles, so
                                     the board never needs an
                                     embedding-Gather input; the lookup is
                                     one numpy line wherever the tokenizer
                                     runs.
  chinese_clip_b16_text_full.onnx    the same tower with the token embedding
                                     as a Gather over input_ids [1,52]
                                     (int64) — reference form, for the
                                     sanity check and for a later runtime
                                     that can feed token ids.
  chinese_clip_b16_vocab.txt         the tokenizer vocabulary, verbatim.
  *_sample.npz                       compiler samples (float32).

Compile (from the repository root):

  PYTHONPATH=scripts python -m rnpu OUT/chinese_clip_b16_image_224.onnx \
      chinese_clip_b16_image_224_fp16.rnpu --precision fp16 \
      --input-type u8 --shape 1,3,224,224 \
      --sample OUT/chinese_clip_b16_image_sample.npz
  PYTHONPATH=scripts python -m rnpu OUT/chinese_clip_b16_text_layers.onnx \
      chinese_clip_b16_text_layers_fp16.rnpu --precision fp16 \
      --plain-inputs --shape 1,52,768 \
      --sample OUT/chinese_clip_b16_text_sample.npz

The image tower is a 12-layer ViT, and a ViT under int8 is what collapsed
SigLIP's embedding space (docs/MODELS.md, "Float, and this is the sharpest
int8 failure in this registry") — fp16 only, int8 builds are not part of this
export. The text tower pools at the [CLS] position (position 0: cn_clip puts
[CLS] first and pads on the right), so the layers build is a straight slice
plus the 768x512 projection.

Queries are padded to 52 tokens with [PAD] and NO attention mask — cn_clip
runs the encoder without one, so a build that dropped the padding rows would
diverge from the reference; keep the padding in whatever feeds the layers.

Requires torch, transformers and onnxruntime (sanity check only)."""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

SEQ = 52  # cn_clip's max text length: 50 content tokens + [CLS] + [SEP]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32) * 255.0
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32) * 255.0


class ImageTower(nn.Module):
    """The vision tower with its mean/std folded in. Squashed 224x224 RGB."""

    def __init__(self, vision, project):
        super().__init__()
        self.vision = vision
        self.project = project
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, image):  # [1,3,224,224] f32, 0..255 RGB
        x = (image - self.mean) / self.std
        return self.project(self.vision(pixel_values=x).pooler_output)


class TextLayers(nn.Module):
    """The 12 transformer layers, token embeddings ALREADY looked up.

    The caller gives raw word embeddings [1,52,768]; the model's own
    embeddings module adds the position and token-type tables and its
    LayerNorm (dropping any of those diverges from the full tower — measured
    3.7 in the features), runs the encoder with no attention mask (cn_clip's
    own behaviour), takes position 0 ([CLS]) and projects to the shared
    512-d space. Word embedding stays outside so the `.rnpu` build needs no
    embedding-Gather input: the lookup is one numpy line wherever the
    tokenizer runs."""

    def __init__(self, text_model, project):
        super().__init__()
        self.text_model = text_model
        self.project = project

    def forward(self, token_emb):  # [1,52,768] f32
        hidden = self.text_model(inputs_embeds=token_emb, attention_mask=None,
                                 return_dict=True).last_hidden_state
        return self.project(hidden[:, 0])


class TextFull(nn.Module):
    """Reference form: input_ids [1,52] int64 through the whole text tower."""

    def __init__(self, text_model, project):
        super().__init__()
        self.text_model = text_model
        self.project = project

    def forward(self, input_ids):
        hidden = self.text_model(input_ids=input_ids, attention_mask=None,
                                 return_dict=True).last_hidden_state
        return self.project(hidden[:, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="HF download of OFA-Sys/chinese-clip-vit-base-patch16")
    ap.add_argument("out", help="output directory for ONNX, vocab and samples")
    ap.add_argument("--skip-text", action="store_true", help="image tower only")
    args = ap.parse_args()

    from transformers import ChineseCLIPModel
    model = ChineseCLIPModel.from_pretrained(args.weights).eval()
    os.makedirs(args.out, exist_ok=True)

    import shutil
    shutil.copy(os.path.join(args.weights, "vocab.txt"),
                os.path.join(args.out, "chinese_clip_b16_vocab.txt"))

    # ---- image tower ------------------------------------------------------
    image_onnx = os.path.join(args.out, "chinese_clip_b16_image_224.onnx")
    tower = ImageTower(model.vision_model, model.visual_projection).eval()
    img_np = np.random.default_rng(7).integers(0, 256, (1, 3, 224, 224)).astype(np.float32)
    img = torch.from_numpy(img_np)
    # the compiler's sample key is in0, and the image input is fed NHWC
    np.savez(os.path.join(args.out, "chinese_clip_b16_image_sample.npz"),
             in0=img_np.transpose(0, 2, 3, 1).copy())
    torch.onnx.export(tower, img, image_onnx, opset_version=17,
                      input_names=["image"], output_names=["embedding"],
                      dynamic_axes=None, do_constant_folding=True)
    print("image tower:", image_onnx)

    if args.skip_text:
        return

    # ---- text towers ------------------------------------------------------
    text = model.text_model
    proj = model.text_projection

    layers = TextLayers(text, proj).eval()
    emb = text.embeddings.word_embeddings.weight.detach()  # [21128,768]
    tok = torch.randint(0, emb.shape[0], (1, SEQ))
    layers_onnx = os.path.join(args.out, "chinese_clip_b16_text_layers.onnx")
    torch.onnx.export(layers, emb[tok[0]].unsqueeze(0), layers_onnx, opset_version=17,
                      input_names=["token_emb"], output_names=["embedding"],
                      do_constant_folding=True)
    np.savez(os.path.join(args.out, "chinese_clip_b16_text_sample.npz"),
             in0=emb[tok[0]].unsqueeze(0).numpy().astype(np.float32))
    print("text layers:", layers_onnx)

    full = TextFull(text, proj).eval()
    full_onnx = os.path.join(args.out, "chinese_clip_b16_text_full.onnx")
    torch.onnx.export(full, tok, full_onnx, opset_version=17,
                      input_names=["input_ids"], output_names=["embedding"],
                      do_constant_folding=True)
    print("text full:", full_onnx)

    # ---- sanity check: reference vs ONNX ---------------------------------
    import onnxruntime as ort
    from transformers import BertTokenizerFast
    tokz = BertTokenizerFast.from_pretrained(args.weights)
    queries = ["一个戴安全帽的工人", "一辆红色的卡车", "有人翻越围栏", "车间里的叉车"]
    enc = tokz(queries, max_length=SEQ, padding="max_length",
               truncation=True, return_tensors="pt")

    with torch.no_grad():
        img_ref = model.get_image_features(
            pixel_values=(img / 255.0 - torch.tensor(MEAN / 255).view(1, 3, 1, 1))
            / torch.tensor(STD / 255).view(1, 3, 1, 1))
        # get_text_features() reads pooler_output, which is None for this
        # checkpoint (transformers builds the text model without a pooler);
        # cn_clip's own pooling takes the last hidden state at the argmax of
        # input_ids — the [CLS] token, whose id is the largest, position 0.
        hidden = model.text_model(input_ids=enc["input_ids"], attention_mask=None,
                                  return_dict=True).last_hidden_state
        txt_ref = model.text_projection(hidden[:, 0])

    ref_img = np.load(os.path.join(args.out, "chinese_clip_b16_image_sample.npz"))["image"]
    s = ort.InferenceSession(image_onnx, providers=["CPUExecutionProvider"])
    got_img = s.run(None, {"image": ref_img})[0]
    print("image tower max|ref-onnx| =", float(np.abs(got_img - img_ref.numpy()).max()))

    s = ort.InferenceSession(full_onnx, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(layers_onnx, providers=["CPUExecutionProvider"])
    te = text.embeddings.word_embeddings(enc["input_ids"]).detach().numpy()
    got_txt = np.stack([s.run(None, {"input_ids": enc["input_ids"][i:i+1].numpy()})[0][0]
                        for i in range(len(queries))])
    got_layers = np.stack([s2.run(None, {"token_emb": te[i:i+1]})[0][0]
                           for i in range(len(queries))])
    print("text full  max|ref-onnx| =", float(np.abs(got_txt - txt_ref.numpy()).max()))
    print("text layers max|ref-onnx| =", float(np.abs(got_layers - txt_ref.numpy()).max()))

    # cross-modal agreement: the [1,N] similarity matrix the search consumes
    sim_onnx = got_img.astype(np.float64) @ got_layers.astype(np.float64).T
    sim_ref = img_ref.numpy().astype(np.float64) @ txt_ref.numpy().astype(np.float64).T
    print("cross-modal sim matrix max|onnx-ref| =", float(np.abs(sim_onnx - sim_ref).max()))


if __name__ == "__main__":
    sys.exit(main())

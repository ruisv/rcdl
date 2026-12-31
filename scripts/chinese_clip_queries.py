#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a Chinese-CLIP text-query table (`.npy`, unit length) for the
board's text-to-image search.

This is the host-side half of `scripts/chinese_clip_export.py`'s export: the
image tower runs on the board through `engine.embedder()`; the text tower
never converts to a board build for this path — each query list is encoded
here, once, and ships as a table, exactly like SigLIP's COCO-80 zero-shot
table except the vocabulary is Chinese free text and yours to choose.

    python scripts/chinese_clip_queries.py WEIGHTS OUT.npy QUERY [QUERY ...]
    python scripts/chinese_clip_queries.py WEIGHTS OUT.npy --queries-file Q.txt

WEIGHTS is the Hugging Face download of OFA-Sys/chinese-clip-vit-base-patch16
(the tokenizer reads vocab.txt from it). OUT.npy gets an [N,512] float32
table, row i unit-normalized; the labels sidecar OUT.txt (written unless
--no-labels) keeps one query per line so `rcdl.EmbeddingBank.search` results
can be named. Queries are padded to 52 tokens with [PAD] and no attention
mask — cn_clip's encoder runs without one, and padding rows are part of what
the reference saw, so nothing may strip them here.

Requires torch and transformers. The table is text only: regenerating it for
another vocabulary is this script, not a conversion.

The torch-free path: pass --vocab-txt (vocab.txt) together with --emb-table
(the [21128,768] word-embedding table `chinese_clip_export.py` writes as
emb_table.npy) and --text-onnx (the exported text-tower ONNX). The ids then
come from the pure-python `chinese_clip_tokenizer.py` — byte-identical to
transformers on everything tested, CJK, punctuation, fullwidth and mixed
English included — and the tower runs through onnxruntime, so a query table
can be rebuilt on any machine without torch. The board does the same steps
with its own copy of the tokenizer script and the .rnpu tower, which is how
cc_e2e.py verified ids and query vectors against the host's."""
import argparse
import os
import sys

import numpy as np
import torch

SEQ = 52  # cn_clip's max text length; scripts/chinese_clip_export.py matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="HF download of OFA-Sys/chinese-clip-vit-base-patch16")
    ap.add_argument("out", help="output .npy path for the [N,512] table")
    ap.add_argument("queries", nargs="*", help="one query per argument")
    ap.add_argument("--queries-file", help="one query per line (UTF-8); overrides positional")
    ap.add_argument("--no-labels", action="store_true", help="skip the labels sidecar")
    ap.add_argument("--vocab-txt", help="torch-free path: vocab.txt for the pure-python tokenizer")
    ap.add_argument("--emb-table", help="torch-free path: emb_table.npy ([21128,768])")
    ap.add_argument("--text-onnx", help="torch-free path: text-tower ONNX for onnxruntime")
    args = ap.parse_args()

    queries = args.queries
    if args.queries_file:
        with open(args.queries_file, encoding="utf-8") as f:
            queries = [line.rstrip("\n") for line in f if line.strip()]
    if not queries:
        ap.error("no queries given")

    if args.vocab_txt:
        if not (args.emb_table and args.text_onnx):
            ap.error("--vocab-txt needs --emb-table and --text-onnx too")
        import onnxruntime as ort
        from chinese_clip_tokenizer import BertTokenizer
        tok = BertTokenizer(args.vocab_txt, SEQ)
        table = np.load(args.emb_table)
        sess = ort.InferenceSession(args.text_onnx, providers=["CPUExecutionProvider"])
        feats = np.empty((len(queries), 512), np.float32)
        for i, q in enumerate(queries):
            ids = tok.pad(tok.encode(q))
            te = table[np.asarray(ids, dtype=np.int64)].astype(np.float32)[None]
            feats[i] = sess.run(None, {"token_emb": te})[0][0]
    else:
        import torch
        from transformers import BertTokenizerFast, ChineseCLIPModel
        model = ChineseCLIPModel.from_pretrained(args.weights).eval()
        tokz = BertTokenizerFast.from_pretrained(args.weights)
        enc = tokz(queries, max_length=SEQ, padding="max_length",
                   truncation=True, return_tensors="pt")
        with torch.no_grad():
            # Not model.get_text_features(): it reads pooler_output, which is None
            # for this checkpoint (transformers builds the text model without a
            # pooler). cn_clip's own pooling takes the last hidden state at the
            # argmax of input_ids — the [CLS] token, id largest, at position 0.
            hidden = model.text_model(input_ids=enc["input_ids"], attention_mask=None,
                                      return_dict=True).last_hidden_state
            feats = model.text_projection(hidden[:, 0]).numpy()  # [N,512]

    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    np.save(args.out, feats.astype(np.float32))
    print(f"{len(queries)} queries -> {args.out} {feats.shape}")
    if not args.no_labels:
        labels = os.path.splitext(args.out)[0] + ".txt"
        with open(labels, "w", encoding="utf-8") as f:
            f.write("\n".join(queries) + "\n")
        print("labels ->", labels)


if __name__ == "__main__":
    sys.exit(main())

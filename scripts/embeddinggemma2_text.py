#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Encode texts into EmbeddingGemma 2 vectors (unit length, 768-d).

This is the text-only half of EmbeddingGemma 2: the 24-layer text tower runs on
token embeddings from the 262144x512 table and mean-pools the valid tokens.
The text-side helper for the board's semantic index — queries and documents
are encoded by the same tower, so a `rcdl.EmbeddingBank` over document vectors
searches with a query vector.

    # board: pure-python tokenizer -> bf16 table lookup -> .rnpu -> EmbeddingBank
    python3 scripts/embeddinggemma2_text.py OUT.npy --kind query \\
        --tokenizer tokenizer.json --emb-table eg2_emb_table_bf16.npy \\
        --rnpu eg2_text_128_fp16.rnpu --rnpu-lib /path/to/rcdl/site-packages \\
        --queries-file queries.txt

    # host: the same steps with onnxruntime over the exported ONNX
    python scripts/embeddinggemma2_text.py OUT.npy --kind query \\
        --tokenizer weights/tokenizer.json --emb-table eg2_emb_table_bf16.npy \\
        --onnx eg2_text_128.onnx --queries-file queries.txt

OUT.npy is [N,768] float32, row i L2-normalised; the labels sidecar OUT.txt
(written unless --no-labels) has one text per line. Texts are prefixed:
  --kind query     "task: search result | query: "   (a search query)
  --kind document  "title: none | text: "            (a corpus item, no title)
  --kind plain     no prefix

The tokenizer is the zero-dependency `embeddinggemma2_tokenizer.py` (reads the
model's tokenizer.json): ids are padded/truncated to SEQ=128 like the exported
tower (bos + text + eos; the tokenizer keeps eos on truncation). The table is
either the scaled float32 one `embeddinggemma2_export.py` writes
(eg2_emb_table_f32.npy) or, half the size, its bf16 storage bits
(eg2_emb_table_bf16.npy, uint16: decoded exactly by the shift and multiplied by
sqrt(512)). Only numpy plus onnxruntime (host) or rcdl (board) are imported."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from embeddinggemma2_tokenizer import GemmaTokenizer  # noqa: E402

SEQ = 128
HIDDEN = 512
PREFIX = {
    "query": "task: search result | query: ",
    "document": "title: none | text: ",
    "plain": "",
}


def load_table(path):
    """Return (rows_for_ids_fn, description)."""
    t = np.load(path, mmap_mode=None)
    if t.dtype == np.uint16:
        return ("bf16", t)
    if t.dtype == np.float32:
        return ("f32", t)  # assumed already scaled (as the export writes it)
    raise SystemExit("emb-table %s: expected uint16 (bf16 bits) or float32, got %s" % (path, t.dtype))


def text_embedding(table, ids, mask):
    kind, t = table
    if kind == "bf16":
        rows = t[ids].astype(np.uint32) << 16
        te = rows.view(np.float32) * np.float32(HIDDEN ** 0.5)
    else:
        te = t[ids].astype(np.float32)
    return te[None].astype(np.float32), mask.astype(np.float32)[None]


def embed_texts(texts, tok, table, run, kind="query", seq=SEQ):
    """Encode texts; `run(inputs_embeds[N,1,seq,512], mask[1,seq])` returns [N,768]."""
    prefix = PREFIX[kind]
    feats = np.empty((len(texts), 768), np.float32)
    for i, text in enumerate(texts):
        ids, mask = tok.encode(prefix + text, add_special_tokens=True,
                               max_len=seq, pad=True)
        te, m = text_embedding(table, np.asarray(ids, dtype=np.int64),
                               np.asarray(mask, dtype=np.float32))
        feats[i] = run(te, m)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    return feats


def main():
    ap = argparse.ArgumentParser(description="EmbeddingGemma 2 text embeddings (unit length)")
    ap.add_argument("out", help="output .npy path for [N,768] vectors")
    ap.add_argument("texts", nargs="*", help="texts to encode")
    ap.add_argument("--queries-file", help="one text per line (UTF-8); overrides positional")
    ap.add_argument("--kind", choices=sorted(PREFIX), default="query")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json (or the HF weights dir)")
    ap.add_argument("--emb-table", required=True, help="eg2_emb_table_f32.npy or eg2_emb_table_bf16.npy")
    ap.add_argument("--onnx", help="text-tower ONNX, run with onnxruntime (host)")
    ap.add_argument("--rnpu", help="text-tower .rnpu, run with rcdl Engine (board)")
    ap.add_argument("--rnpu-lib", default="", help="directory to add for `import rcdl` on the board")
    ap.add_argument("--seq", type=int, default=SEQ)
    ap.add_argument("--no-labels", action="store_true")
    args = ap.parse_args()
    if bool(args.onnx) == bool(args.rnpu):
        ap.error("give exactly one of --onnx (host) or --rnpu (board)")
    texts = list(args.texts)
    if args.queries_file:
        with open(args.queries_file, encoding="utf-8") as fh:
            texts = [ln.rstrip("\n") for ln in fh if ln.strip()]
    if not texts:
        ap.error("no texts given")
    prefix = PREFIX[args.kind]
    tok = GemmaTokenizer(args.tokenizer)
    table = load_table(args.emb_table)
    if table[0] == "bf16" and table[1].shape[1] != HIDDEN:
        raise SystemExit("emb-table width %d != %d" % (table[1].shape[1], HIDDEN))

    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        run = lambda te, m: sess.run(None, {"inputs_embeds": te, "attention_mask": m})[0][0]
    else:
        if args.rnpu_lib:
            sys.path.insert(0, args.rnpu_lib)
        import rcdl
        eng = rcdl.Engine(args.rnpu)
        def run(te, m):
            eng.set_input(0, te)
            eng.set_input(1, m)
            eng.run()
            return eng.output(0).astype(np.float32)[0]

    import time
    t0 = time.time()
    feats = embed_texts(texts, tok, table, run, kind=args.kind, seq=args.seq)
    np.save(args.out, feats.astype(np.float32))
    print("%d texts (%s) -> %s %s  %.1f ms/text" % (
        len(texts), args.kind, args.out, list(feats.shape), (time.time() - t0) * 1000 / len(texts)))
    if not args.no_labels:
        labels = os.path.splitext(args.out)[0] + ".txt"
        with open(labels, "w", encoding="utf-8") as fh:
            fh.write("\n".join(texts) + "\n")
        print("labels ->", labels)


if __name__ == "__main__":
    sys.exit(main())

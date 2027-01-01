#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-python Gemma tokenizer for EmbeddingGemma 2 (no torch, no tokenizers).

Reads the Hugging Face `tokenizer.json` of google/embeddinggemma-2 and does what
its fast tokenizer pipeline does:

  added tokens   split out first (the 24 special tokens: <bos>, <eos>, <pad>,
                 <|image|>, ...; these become their ids directly)
  normalizer     ASCII space -> U+2581 (the SentencePiece metaspace, written
                 here as META)
  pre-tokenizer  Split on " " merged with the previous piece — a no-op once
                 the normalizer has replaced every ASCII space
  BPE            the 514,906 merges; a character that is no vocabulary entry
                 falls back to its UTF-8 bytes as <0xXX> tokens
  post-processor <bos> + ids + <eos> (for a single sequence)

`encode(text)` returns the ids with special tokens; `encode(text, max_len=128,
pad=True)` the fixed-width ids and attention mask the exported text tower takes
(ids right-padded with <pad>=0; mask 1 for real tokens including bos/eos).

Usage:
    python3 embeddinggemma2_tokenizer.py TOKENIZER_JSON "一辆公交车" ["文字"...] \
        [--max-len 128] [--no-special]
  or  python3 embeddinggemma2_tokenizer.py TOKENIZER_JSON --file texts.txt \
        [--out ids.npy --mask-out mask.npy]
Tokens are printed space separated, one text per line.

The fast tokenizer was verified on the host against transformers 5.20.2 on
Chinese, mixed Chinese/English, punctuation, digits, fullwidth, emoji, tabs and
newlines, special tokens and long texts (see docs/MODELS.md); the reference is
`AutoTokenizer.from_pretrained(weights)`."""
import argparse
import json
import os
import re
import sys

META = "\u2581"  # SentencePiece metaspace: an ASCII space after the normalizer


class GemmaTokenizer:
    def __init__(self, path, max_len=None):
        if os.path.isdir(path):
            path = os.path.join(path, "tokenizer.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        model = data["model"]
        if model.get("type") != "BPE":
            raise ValueError("unsupported tokenizer model: %r" % model.get("type"))
        self.vocab = dict(model["vocab"])
        self.merges = {}
        for rank, merge in enumerate(model["merges"]):
            if isinstance(merge, str):
                a, b = merge.split(" ", 1)
            else:
                a, b = merge
            self.merges[(a, b)] = rank
        self.byte_fallback = bool(model.get("byte_fallback", False))
        self.pad_id = self.vocab.get("<pad>", 0)
        self.bos_id = self.vocab.get("<bos>", 2)
        self.eos_id = self.vocab.get("<eos>", 1)
        self.unk_id = self.vocab.get("<unk>", 3)
        self.max_len = max_len
        self._meta = META
        # added tokens: longest first so that <|image|> wins over <|image>
        added = data.get("added_tokens", [])
        self.added_ids = {a["content"]: a["id"] for a in added}
        if added:
            self._added_re = re.compile("|".join(
                re.escape(a["content"]) for a in sorted(added, key=lambda a: -len(a["content"]))))
        else:
            self._added_re = None

    # -- BPE over a plain (already special-split) segment -------------------
    def _bpe(self, segment):
        if not segment:
            return []
        symbols = []
        for ch in segment:
            if ch == " ":
                ch = self._meta
            if ch in self.vocab:
                symbols.append(ch)
            elif self.byte_fallback:
                symbols.extend("<0x%02X>" % b for b in ch.encode("utf-8"))
            else:
                symbols.append(None)
        merges = self.merges
        # BPE: one merge at a time — the adjacent pair with the best (lowest)
        # rank, leftmost on ties. Merging all occurrences of the pair in one
        # pass gives different results on long runs of one character, which
        # transformers' fast tokenizer is sensitive to.
        while len(symbols) > 1:
            best_rank, best_i = None, None
            for i in range(len(symbols) - 1):
                rank = merges.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_i = rank, i
            if best_i is None:
                break
            symbols = symbols[:best_i] + [symbols[best_i] + symbols[best_i + 1]] + symbols[best_i + 2:]
        return [self.vocab.get(s, self.unk_id) if s is not None else self.unk_id
                for s in symbols]

    def encode(self, text, add_special_tokens=True, max_len=None, pad=False):
        """Token ids for one text.

        max_len=None keeps everything. With max_len and pad=False the ids are
        truncated; with pad=True they are padded (right) with pad_id to max_len.
        Returns (ids, mask) when pad=True, else ids.

        Note: HF truncation keeps the first max_len ids, which can drop the
        trailing <eos>; with add_special_tokens the ids are <bos> + text + <eos>
        and only then truncated, exactly like the tokenizer's truncation.
        """
        if max_len is None:
            max_len = self.max_len
        ids = []
        if self._added_re is None:
            ids.extend(self._bpe(text))
        else:
            pos = 0
            for m in self._added_re.finditer(text):
                if m.start() > pos:
                    ids.extend(self._bpe(text[pos:m.start()]))
                ids.append(self.added_ids[m.group(0)])
                pos = m.end()
            if pos < len(text):
                ids.extend(self._bpe(text[pos:]))
        if add_special_tokens:
            # the fast tokenizer lets the post-processor truncate the sequence
            # so that the template's special tokens fit: <bos> + text[:n-2] + <eos>
            if max_len is not None and max_len > 0:
                ids = ids[:max(0, max_len - 2)]
            ids = [self.bos_id] + ids + [self.eos_id]
        elif max_len is not None:
            ids = ids[:max_len]
        mask = None
        if max_len is not None:
            ids = ids[:max_len]
            if pad:
                real = len(ids)
                ids = ids + [self.pad_id] * (max_len - real)
                mask = [1] * real + [0] * (max_len - real)
        if pad:
            if mask is None:
                mask = [1] * len(ids)
            return ids, mask
        return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pure-python Gemma tokenizer (EmbeddingGemma 2)")
    ap.add_argument("tokenizer", help="tokenizer.json or the HF weights directory")
    ap.add_argument("texts", nargs="*", help="texts to tokenize")
    ap.add_argument("--file", default="", help="read one text per line from this UTF-8 file")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--no-special", action="store_true", help="do not add <bos>/<eos>")
    ap.add_argument("--ids-out", default="", help="save int64 [N,max_len] ids (needs --max-len)")
    ap.add_argument("--mask-out", default="", help="save float32 [N,max_len] attention mask")
    ap.add_argument("--labels-out", default="", help="save the texts, one per line")
    args = ap.parse_args(argv)

    tok = GemmaTokenizer(args.tokenizer)
    texts = list(args.texts)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            texts += [ln.rstrip("\n") for ln in fh if ln.rstrip("\n")]

    want_pad = bool(args.ids_out or args.mask_out)
    if want_pad and args.max_len is None:
        ap.error("--ids-out/--mask-out need --max-len")

    all_ids, all_mask = [], []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=not args.no_special, max_len=args.max_len)
        if want_pad:
            ids, mask = tok.encode(t, add_special_tokens=not args.no_special,
                                   max_len=args.max_len, pad=True)
            all_ids.append(ids)
            all_mask.append(mask)
        print(" ".join(map(str, ids)))

    if want_pad:
        import numpy as np
        np.save(args.ids_out, np.asarray(all_ids, dtype=np.int64))
        if args.mask_out:
            np.save(args.mask_out, np.asarray(all_mask, dtype=np.float32))
    if args.labels_out:
        with open(args.labels_out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(texts) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

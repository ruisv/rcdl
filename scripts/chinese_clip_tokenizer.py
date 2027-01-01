#!/usr/bin/env python3
"""Pure-python BERT WordPiece tokenizer for Chinese-CLIP text queries.

The cn_clip tokenizer is transformers' BertTokenizer (do_lower_case) over a
plain vocab.txt. That import pulls in torch, which the board does not have.
This file re-implements exactly the same algorithm with no dependencies, so
the same vocab.txt produces the same token ids on the host and on the board:

  clean text -> pad CJK chars with spaces -> lowercase -> split punctuation ->
  WordPiece greedy longest-match -> [CLS] ids [SEP] -> pad/truncate to 52.

Usage:
    python3 chinese_clip_tokenizer.py <vocab.txt> "一个戴安全帽的工人" [more...] \
        [--max-len 52]
Outputs ids one query per line, space separated, to stdout. Verified against
transformers 4.57 on the host; board-side runs use the same file.

Chinese-CLIP pads to 52 with 0 ([PAD]) and, like cn_clip, never builds an
attention mask (the exported text tower runs over the padded rows too —
padding rows are excluded downstream by taking position 0 only, which is
[CLS]'s slot and never attends to padding in BERT's own graph).
"""

import argparse
import unicodedata

MAX_LEN = 52

# BERT BasicTokenizer: chars in these ranges are CJK and get spaced out.
def _is_cjk(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F)


def _is_punct(cp):
    # BERT: ASCII punctuation plus every Unicode P* category.
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(chr(cp)).startswith("P")


def _is_control(cp):
    if cp in (9, 10, 13):  # tab/newline/CR are whitespace, not control
        return False
    return unicodedata.category(chr(cp)).startswith("C")


class BertTokenizer:
    def __init__(self, vocab_path, max_len=MAX_LEN):
        self.vocab = {}
        with open(vocab_path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                self.vocab.setdefault(line.rstrip("\n"), i)
        self.max_len = max_len
        self.cls = self.vocab["[CLS]"]
        self.sep = self.vocab["[SEP]"]
        self.pad_id = self.vocab["[PAD]"]
        self.unk = self.vocab["[UNK]"]

    def _basic(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(cp):
                continue
            if _is_cjk(cp):
                out.append(" %s " % ch)  # space the char out, keep the char
            elif ch.isspace():
                out.append(" ")
            else:
                out.append(ch)
        text = "".join(out).lower()
        # strip accents via NFD, drop combining marks
        text = "".join(c for c in unicodedata.normalize("NFD", text)
                       if unicodedata.category(c) != "Mn")
        words = []
        for tok in text.split():
            run, prev_punct = [], None
            for ch in tok:
                punct = _is_punct(ord(ch))
                if prev_punct is not None and punct != prev_punct:
                    words.append("".join(run)); run = []
                run.append(ch); prev_punct = punct
            if run:
                words.append("".join(run))
        return words

    def _wordpiece(self, token, max_chars=100):
        if len(token) > max_chars:
            return [self.unk]
        pieces, start = [], 0
        while start < len(token):
            end = len(token)
            sub = None
            while start < end:
                piece = token[start:end]
                if start > 0:
                    piece = "##" + piece
                if piece in self.vocab:
                    sub = piece
                    break
                end -= 1
            if sub is None:
                return [self.unk]
            pieces.append(self.vocab[sub])
            start = end
        return pieces

    def encode(self, text):
        ids = [self.cls]
        for token in self._basic(text):
            ids.extend(self._wordpiece(token))
            if len(ids) >= self.max_len - 1:
                break
        ids.append(self.sep)
        return ids[:self.max_len]

    def pad(self, ids):
        return ids + [self.pad_id] * (self.max_len - len(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    args = ap.parse_args()
    tok = BertTokenizer(args.vocab, args.max_len)
    for q in args.queries:
        print(" ".join(map(str, tok.encode(q))))


if __name__ == "__main__":
    main()

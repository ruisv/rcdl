#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the Mandarin lexicon KokoroFrontend reads: every word of jieba's
dictionary (MIT) with its frequency, its part of speech and the pinyin
misaki's frontend gives it (pypinyin with its large phrase table, MIT:
initials and tone-3 finals, zi/zhi's finals told apart), then every other
character pypinyin knows, frequency 0 (read, never a dictionary word).

    python scripts/kokoro_lexicon.py OUT.txt

Needs misaki with the zh extra (jieba, pypinyin, pypinyin-dict). One line a
word, tab separated: word, frequency, tag, then initial:final per character
("-" for no initial), e.g.

    银行	3021	nt	-:in2 h:ang2

KokoroFrontend segments a sentence over these words as jieba does (its
dictionary's most probable route, without jieba's HMM for words it lacks),
then applies misaki's (PaddleSpeech's) merges, tone sandhi and erhua."""
import argparse
import os

import jieba
from misaki import zh
from pypinyin import pinyin_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    fe = zh.ZHG2P(version="1.1").frontend
    words = []
    for line in open(os.path.join(os.path.dirname(jieba.__file__), "dict.txt"), encoding="utf-8"):
        p = line.split()
        if len(p) >= 2:
            words.append((p[0], int(p[1]), p[2] if len(p) > 2 else "x"))
    seen = {w for w, _, _ in words}
    for cp in sorted(pinyin_dict.pinyin_dict):
        c = chr(cp)
        if "一" <= c <= "鿿" and c not in seen:
            words.append((c, 0, "x"))
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for w, freq, tag in words:
            if not all("一" <= c <= "鿿" for c in w):
                continue  # (the dictionary's Latin and digit words: the frontend reads those otherwise)
            ini, fin = fe._get_initials_finals(w)
            if len(ini) != len(w) or len(fin) != len(w) or not all(fin):
                continue
            f.write(f"{w}\t{freq}\t{tag}\t" + " ".join(f"{i or '-'}:{v}" for i, v in zip(ini, fin)) + "\n")
            n += 1
    print("wrote", a.out, n, "words")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the lexicons KokoroFrontend reads. Mandarin: every word of jieba's
dictionary (MIT) with its frequency, its part of speech and the pinyin
misaki's frontend gives it (pypinyin with its large phrase table, MIT:
initials and tone-3 finals, zi/zhi's finals told apart), then every other
character pypinyin knows, frequency 0 (read, never a dictionary word).

    python scripts/kokoro_lexicon.py OUT_ZH.txt [--en OUT_EN.txt [--cmudict cmudict.dict] [--context DIR]]

Needs misaki with the zh extra (jieba, pypinyin, pypinyin-dict). One line a
word, tab separated: word, frequency, tag, then initial:final per character
("-" for no initial), e.g.

    银行	3021	nt	-:in2 h:ang2

KokoroFrontend segments a sentence over these words as jieba does (its
dictionary's most probable route, without jieba's HMM for words it lacks),
then applies misaki's (PaddleSpeech's) merges, tone sandhi and erhua.

English (--en): misaki's American dictionaries (us_gold, then us_silver for
what gold lacks; Apache-2.0 as misaki ships them), grown as misaki grows
them (a lower-case word also capitalised, a capitalised one also lower
case), one word a line: word, its reading, and for a word whose reading
depends on its use, the reading misaki gives it at the end of a phrase
(its "None"), and flags: s for a word not from the gold dictionary
(misaki reads a proper noun only from gold), n for one misaki spells as a
noun (RE, WHO: their NOUN reading is none). With --cmudict (the CMU Pronouncing Dictionary, BSD-2-Clause:
its notice heads the file), the words neither has nor derives from a
stem (names: Paul, Neil), its ARPAbet in misaki's symbols. With --context
(a directory of plain-text books: we used ten public-domain ones from
Project Gutenberg, 84 98 158 174 345 1260 1342 1661 2701 76), lines
"%  word  context  reading  share" after the words: misaki picks the reading
of a word like live, read, use or that by its spaCy tag, which the board
has no tagger for, so the books are tagged as misaki tags them and, for
each such word, a neighbour (n: the next token, p: the previous one, pp:
the two before) that picks one reading in 70% of 3 or more uses is kept,
with that share; KokoroFrontend takes the reading of the surest of a
word's neighbours, else its default. E.g.

    weather	wˈɛðəɹ
    can	kæn	kˈæn
    WHO	hˌu		n
    %	live	p:to	lˈɪv	1.0"""
import argparse
import os

import jieba
from misaki import zh
from pypinyin import pinyin_dict


ARPA = {"AA": "ɑ", "AE": "æ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "EY": "A", "IH": "ɪ", "IY": "i", "OW": "O",
        "OY": "Y", "UH": "ʊ", "UW": "u", "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h",
        "JH": "ʤ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
        "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}


def arpabet(phones):
    """CMUdict's phones in misaki's American symbols: the stress mark before
    its vowel, AH and ER unstressed as ə and əɹ, a final unstressed AH L / AH
    N syllabic (ᵊl, ᵊn), a t between a vowel and an unstressed one a flap
    (ɾ, as misaki's dictionaries write it)."""
    out = []  # (symbols, is_vowel, stress)
    for k, p in enumerate(phones):
        base, st = (p[:-1], int(p[-1])) if p[-1].isdigit() else (p, None)
        if base == "AH":
            sym = "ə" if st == 0 else "ʌ"
        elif base == "ER":
            sym = "əɹ" if st == 0 else "ɜɹ"
        else:
            sym = ARPA[base]
        out.append([sym, st is not None, st or 0])
    n = len(out)
    if n >= 2 and out[-2][0] == "ə" and out[-2][2] == 0 and out[-1][0] in ("l", "n"):
        out[-2:] = [["ᵊ" + out[-1][0], True, 0]]
    for k in range(1, len(out) - 1):
        if out[k][0] == "t" and (out[k - 1][1] or out[k - 1][0] == "ɹ") and out[k + 1][1] and out[k + 1][2] == 0:
            out[k][0] = "ɾ"
    return "".join(("ˈ" if st == 1 else "ˌ" if st == 2 else "") + sym if v else sym for sym, v, st in out)


def _parent(tag):  # (misaki's Lexicon.get_parent_tag)
    return ("VERB" if tag.startswith("VB") else "NOUN" if tag.startswith("NN") else
            "ADV" if tag.startswith("ADV") or tag.startswith("RB") else
            "ADJ" if tag.startswith("ADJ") or tag.startswith("JJ") else tag)


def _reading(gold, w, tag, nxt):
    """The reading misaki gives word `w` tagged `tag` (its phrase-final one
    aside): get_special_case's by, in and used, else Lexicon.lookup's pick."""
    if w == "in":
        return "ˈɪn" if tag != "IN" else "ɪn"
    if w == "used":
        return gold["used"]["VBD"] if tag in ("VBD", "JJ") and nxt == "to" else gold["used"]["DEFAULT"]
    if w == "by" and _parent(tag) == "ADV":
        return "bˈI"
    v = gold[w]
    t = tag if tag in v else _parent(tag)
    return v.get(t, v["DEFAULT"]) if t in v else v["DEFAULT"]


def context_uses(books, gold):
    """(book, word, the two tokens before, the one after, misaki's reading) of
    every word whose reading hangs on its tag, in each book of `books`."""
    import glob
    import re

    from misaki import en
    nlp = en.G2P(trf=False, british=False, fallback=None).nlp
    tagged = {k for k, v in gold.items() if isinstance(v, dict)} | {"by", "in", "used"}
    uses = []
    for fn in sorted(glob.glob(os.path.join(books, "*.txt"))):
        txt = open(fn, encoding="utf-8", errors="replace").read()
        a, b = txt.find("*** START"), txt.find("*** END")
        txt = txt[txt.find("\n", a) + 1 if a >= 0 else 0:b if b > 0 else None]
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", txt)]
        for doc in nlp.pipe([p for p in paras if 20 < len(p) < 5000], batch_size=64):
            toks = [t.text.replace("\u2019", "'").replace("\u2018", "'") for t in doc]  # (as misaki folds them)
            for i, t in enumerate(doc):
                w = toks[i]
                if w not in tagged and w[1:] == w[1:].lower() and w.lower() in tagged:
                    w = w.lower()
                if w not in tagged:
                    continue
                nxt = toks[i + 1].lower() if i + 1 < len(toks) else ""
                r = _reading(gold, w, t.tag_, nxt)
                if r is None:
                    continue  # (spelled out, as a noun in capitals)
                p1 = toks[i - 1].lower() if i else ""
                p2 = toks[i - 2].lower() if i > 1 else ""
                uses.append((os.path.basename(fn), w, p2, p1, nxt, r))
    return uses


def context_rows(uses, min_uses=3, share=0.7):
    """word -> {context: (reading, share)}: the neighbours that pick one reading."""
    import collections
    cnt = collections.defaultdict(collections.Counter)
    for _, w, p2, p1, nxt, r in uses:
        for c in ("n:" + nxt, "p:" + p1, "pp:" + p2 + " " + p1):
            cnt[(w, c)][r] += 1
    rows = collections.defaultdict(dict)
    for (w, c), k in cnt.items():
        r, n = k.most_common(1)[0]
        tot = sum(k.values())
        if tot >= min_uses and n / tot >= share and "\t" not in c:
            rows[w][c] = (r, n / tot)
    return rows


def context_pick(rows, gold, w, p2, p1, nxt):
    """KokoroFrontend's choice: the surest context's reading, else the default."""
    best = None
    for c in ("pp:" + p2 + " " + p1, "n:" + nxt, "p:" + p1):
        e = rows.get(w, {}).get(c)
        if e and (best is None or e[1] > best[1]):
            best = e
    if best:
        return best[0]
    return {"in": "ɪn"}.get(w) or (gold[w]["DEFAULT"] if isinstance(gold.get(w), dict) else gold.get(w))


def english(out, cmudict=None, books=None):
    import importlib.resources
    import json

    from misaki import data

    def grow(d):  # (misaki's Lexicon.grow_dictionary)
        e = {}
        for k, v in d.items():
            if len(k) < 2:
                continue
            if k == k.lower():
                if k != k.capitalize():
                    e[k.capitalize()] = v
            elif k == k.lower().capitalize():
                e[k.lower()] = v
        return {**e, **d}
    with importlib.resources.open_text(data, "us_gold.json") as r:
        gold = grow(json.load(r))
    with importlib.resources.open_text(data, "us_silver.json") as r:
        silver = grow(json.load(r))
    cmu, notice = {}, []
    if cmudict:
        lic = os.path.join(os.path.dirname(cmudict), "LICENSE")
        notice = open(lic, encoding="utf-8").read().splitlines() if os.path.exists(lic) else []
        for line in open(cmudict, encoding="utf-8", errors="replace"):
            p = line.split("#")[0].split()
            if len(p) < 2 or "(" in p[0] or not p[0].replace("'", "").isalpha():
                continue
            w = p[0]
            if w not in cmu:
                cmu[w] = arpabet(p[1:])
        cmu = grow(cmu)
        # not the words misaki reads from their stems (created: create + d), which it reads its own way
        from misaki import en
        lex, ctx = en.Lexicon(british=False), en.TokenContext()
        known = set(gold) | set(silver)
        cmu = {w: v for w, v in cmu.items() if w in known or not any(
            f(w, None, None, ctx)[0] for f in (lex.stem_s, lex.stem_ed, lex.stem_ing))}
    rows = {}
    if books:
        with importlib.resources.open_text(data, "us_gold.json") as r:
            raw = json.load(r)
        uses = context_uses(books, raw)
        books_seen = sorted({u[0] for u in uses})
        held = set(books_seen[1::2])
        half = context_rows([u for u in uses if u[0] not in held])
        ok = sum(context_pick(half, raw, *u[1:5]) == u[5] for u in uses if u[0] in held)
        dflt = sum(context_pick({}, raw, *u[1:5]) == u[5] for u in uses if u[0] in held)
        n_held = sum(1 for u in uses if u[0] in held)
        print(f"context: {len(uses)} uses in {len(books_seen)} books; on the half held out of training, "
              f"{dflt / n_held:.4f} as misaki by the default alone, {ok / n_held:.4f} by the contexts")
        rows = context_rows(uses)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        if notice:
            f.write("# The words past misaki's dictionaries are the CMU Pronouncing Dictionary's, under its licence:\n")
            for line in notice:
                f.write(("# " + line).rstrip() + "\n")
        for d, skip in ((gold, set()), (silver, set(gold)), (cmu, set(gold) | set(silver))):
            for w, v in d.items():
                if w in skip or "\t" in w or "\n" in w:
                    continue
                flags = "" if d is gold else "s"
                if isinstance(v, dict):
                    dflt, none = v.get("DEFAULT"), v.get("None")
                    if not dflt:
                        continue
                    if "NOUN" in v and v["NOUN"] is None:
                        flags += "n"
                elif v:
                    dflt, none = v, None
                else:
                    continue
                f.write("\t".join([w, dflt] + ([none or "", flags] if flags else [none] if none else [])) + "\n")
                n += 1
        k = 0
        for w in sorted(rows):
            for c, (r, sh) in sorted(rows[w].items()):
                f.write(f"%\t{w}\t{c}\t{r}\t{sh:.3f}\n")
                k += 1
    print("wrote", out, n, "words", k, "contexts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--en")
    ap.add_argument("--cmudict")
    ap.add_argument("--context")
    a = ap.parse_args()
    if a.en:
        english(a.en, a.cmudict, a.context)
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

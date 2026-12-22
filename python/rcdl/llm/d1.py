# SPDX-License-Identifier: Apache-2.0
"""Decisions in one pass with a d1 model (LiquidAI's d1-2B: a post-trained LFM3-VL-2B).

A state (text, any JSON value, or pictures alone) and named questions go in; typed answers with
their probabilities come out of a single forward pass, with no generated tokens:

    from rcdl.llm import load
    from rcdl.llm.d1 import Decider
    d1 = Decider(load("d1-2b-w8", max_context=8192))
    out = d1.decide("I was charged twice and my parcel never arrived. Please refund one charge.", {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels"}},
        "urgency": {"type": "score", "instructions": "How urgent is this ticket?",
                    "criteria": ["low", "medium", "high"]},
    })
    out["answers"]["team"]["choice"]   # 'billing'

The answers take the shape d1's own runner gives them. The prompt is the one d1 was trained on:
the state, then each question with its options and an answer slot; up to 16 questions read
together after the state (the model's "set" attention: the state sees every question, a question
sees the state and itself). An option question is read off the vocabulary head at its slot (the
options' codes), a value (text, a number, a date) by pointing into the state, a box by its four
edges in thousandths of the picture.

Question types: noul (yes or no), choice (one of the options; with "multiple", each option's yes
or no), score (one of 2 to 10 ordered levels), text, number and date (a value read from the state),
number with "range" (an estimate on a grid), box and boxes (in the one picture of `media`).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from typing import Any, Optional, Sequence

import numpy as np

ZWSP = "​"  # after a special token's first character, so a state's text never becomes one
QUESTION = "QUESTION:\n"
LEAD = "<think></think>"
SPAN_CAPS = {"text": 512, "number": 32, "date": 32}  # a read's longest span, in tokens
EDGES = ("top", "bottom", "left", "right")
BOX_BLOCKS = 16  # a boxes question's blocks without "max"
TYPES = ("noul", "choice", "score", "text", "number", "date", "box", "boxes")


class DecisionError(ValueError):
    """A question or a request d1 cannot take, saying what to change."""


# ── a grid of values ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Grid:
    """`size` equally spaced values from low to high (both included)."""
    low: float
    high: float
    size: int = 128

    @property
    def step(self) -> float:
        return (self.high - self.low) / (self.size - 1)

    @property
    def values(self) -> list:
        return [self.low + i * self.step for i in range(self.size - 1)] + [self.high]

    def read(self, probs: Sequence[float], level=None) -> dict:
        """The distribution's mean, and the values where its cumulative mass first reaches 0.1, 0.5
        and 0.9 (`level` maps those levels first: a calibration's)."""
        p = np.asarray(probs, dtype=np.float64)
        total = float(p.sum())
        values = _grid_values(self)
        out = {"mean": float(np.dot(values, p) / total)}
        cdf = np.cumsum(p) / total
        last = self.size - 1
        for k, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
            target = level(q) if level else q
            idx = int(np.searchsorted(cdf, target, side="left"))
            out[k] = float(values[idx if idx <= last else last])
        return out


THOUSANDTHS = Grid(0.0, 0.999, 1000)  # a box edge as the tokenizer writes it: 0 .. 999 thousandths


# ── questions ────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Question:
    """One question, from the API's dict (`parse_question`)."""
    kind: str                       # noul, choice, score, text, number, date, estimate, box, boxes
    instructions: str
    criteria: Any = None            # choice: {name: description}; score: [levels]; noul: {"true", "false"}
    multiple: bool = False
    unit: Optional[str] = None
    grid: Optional[Grid] = None     # an estimate's
    blocks: int = 0                 # a boxes question's

    @property
    def typed(self) -> bool:
        """Answered in its own shape (and calibrated by its own table): reads, estimates, boxes, a
        multiple choice."""
        return self.kind in ("text", "number", "date", "estimate", "box", "boxes") or self.multiple


def parse_question(q: Any) -> Question:
    """A caller's question ({"type": ..., "instructions": ..., "criteria": ...}) as a Question, or a
    DecisionError saying what to change."""
    if isinstance(q, Question):
        return q
    if not isinstance(q, dict):
        raise DecisionError('a question is a dict such as {"type": "noul", "instructions": "Is it urgent?"}')
    kind, said, criteria = q.get("type"), q.get("instructions"), q.get("criteria")
    if kind not in TYPES:
        raise DecisionError(f'"type" is one of {", ".join(TYPES)}, not {kind!r}')
    if not isinstance(said, str) or not said.strip():
        raise DecisionError('"instructions" is the question as text')
    if kind == "choice" and not (isinstance(criteria, dict) and criteria and all(isinstance(k, str) for k in criteria)):
        raise DecisionError('a choice\'s "criteria" names the options: {"billing": "Charges", "shipping": "Delivery"}')
    if kind == "score" and not (isinstance(criteria, (list, tuple)) and 2 <= len(criteria) <= 10
                                and all(isinstance(c, str) for c in criteria)):
        raise DecisionError('a score\'s "criteria" lists 2 to 10 levels, lowest first: ["low", "medium", "high"]')
    if kind == "noul" and criteria is not None and not isinstance(criteria, dict):
        raise DecisionError('a noul\'s "criteria", when given, is {"true": "what yes means", "false": "what no means"}')
    if q.get("multiple") and kind != "choice":
        raise DecisionError('"multiple" belongs to a choice')
    if "max" in q and not (kind == "boxes" and isinstance(q["max"], int) and not isinstance(q["max"], bool)
                           and 1 <= q["max"] <= BOX_BLOCKS):
        raise DecisionError(f'"max" belongs to boxes, a whole number from 1 to {BOX_BLOCKS}')
    if "step" in q and "range" not in q:
        raise DecisionError('"step" needs a "range": {"type": "number", "range": [0, 10], "step": 1}')
    if "range" in q:
        r = q["range"]
        if kind != "number" or not (isinstance(r, (list, tuple)) and len(r) == 2 and
                                    all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in r)):
            raise DecisionError('an estimate is {"type": "number", "range": [low, high]}, with an optional "step"')
        low, high = r
        step = q.get("step")
        if not low < high or step is not None and not (
                step > 0 and math.isclose((high - low) / step, round((high - low) / step))):
            raise DecisionError(f"an estimate's range runs low to high and its step divides it: not {list(r)} "
                                f"in steps of {step}")
        size = 128 if step is None else min(128, round((high - low) / step) + 1)
        return Question("estimate", said, unit=q.get("unit"), grid=Grid(float(low), float(high), size))
    if kind in ("text", "number", "date"):
        return Question(kind, said, unit=q.get("unit"))
    if kind == "box":
        return Question("box", said)
    if kind == "boxes":
        return Question("boxes", said, blocks=q.get("max") or BOX_BLOCKS)
    if kind == "score":
        return Question("score", said, list(criteria))
    if kind == "noul":
        return Question("noul", said, criteria)
    return Question("choice", said, dict(criteria), multiple=bool(q.get("multiple", False)))


# ── the tokenizer ────────────────────────────────────────────────────────────────────────
def _byte_level() -> dict:
    """The characters a byte-level BPE vocabulary (GPT-2's scheme) writes bytes as, -> the bytes:
    the printable ones as themselves, the other 68 from U+0100 on, in byte order."""
    shown = [*range(ord("!"), ord("~") + 1), *range(ord("\u00a1"), ord("\u00ac") + 1),
             *range(ord("\u00ae"), ord("\u00ff") + 1)]
    out, n = {chr(b): b for b in shown}, 0
    for b in range(256):
        if b not in shown:
            out[chr(256 + n)] = b
            n += 1
    return out


BYTE_LEVEL = _byte_level()


class _Tokens:
    """What the prompt needs of the model's tokenizer: ids (and character offsets) of text with no
    special tokens added, single-token lookups, and the special tokens' strings."""

    def __init__(self, tokenizer, specials: Sequence[str]):
        self.tok = tokenizer
        names = sorted({s for s in specials if len(s) > 1 and ZWSP not in s}, key=len, reverse=True)
        self.specials = re.compile("|".join(map(re.escape, names))) if names else None
        self._single = {}
        self._bytes = {}
        self._added = None

    def ids(self, text: str) -> list:
        return self.tok.encode(text, add_special_tokens=False).ids

    def with_offsets(self, text: str):
        """The ids, and each token's character span in `text`: the tokenizer's (tokenizers 0.x),
        or worked out from the tokens' bytes when it gives none (1.0)."""
        e = self.tok.encode(text, add_special_tokens=False)
        offsets = getattr(e, "offsets", None)
        return e.ids, (list(offsets) if offsets is not None else self.offsets(text, e.ids))

    def offsets(self, text: str, ids) -> list:
        """Each token's character span in `text`, from its first byte's character to its last
        byte's: a character split over two tokens is in both, as the tokenizers package reported
        offsets for a byte-level vocabulary it does not trim them for (d1's)."""
        raw = text.encode("utf-8")
        char = [k for k, c in enumerate(text) for _ in range(len(c.encode("utf-8")))]
        out, at = [], 0
        for i in ids:
            b = self.token_bytes(i)
            if not b or raw[at:at + len(b)] != b:
                raise ValueError(f"token {i} is not the next bytes of the text: no offsets for it")
            out.append((char[at], char[at + len(b) - 1] + 1))
            at += len(b)
        if at != len(raw):
            raise ValueError("the tokens do not spell out the whole text")
        return out

    def token_bytes(self, i: int) -> bytes:
        """The bytes token i stands for: an added token's text, or its byte-level characters'."""
        b = self._bytes.get(i)
        if b is None:
            if self._added is None:
                added = getattr(self.tok, "added_tokens", None)  # (tokenizers 1.0; 0.x: the decoder)
                added = added if isinstance(added, dict) else self.tok.get_added_tokens_decoder()
                self._added = {k: t.content for k, t in added.items()}
            if i in self._added:
                b = self._added[i].encode("utf-8")
            else:
                s = self.tok.id_to_token(i) or ""
                b = bytes(BYTE_LEVEL[c] for c in s) if all(c in BYTE_LEVEL for c in s) else \
                    self.decode([i]).encode("utf-8")
            self._bytes[i] = b
        return b

    def single(self, text: str) -> Optional[int]:
        """The token id `text` is one token of, else None."""
        if text not in self._single:
            ids = self.ids(text)
            self._single[text] = ids[0] if len(ids) == 1 else None
        return self._single[text]

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def plain(self, text: str, offsets: bool = False):
        """`text` with every special token's string broken (a zero-width space after its first
        character): the caller's text, never a token of the template. With `offsets`, also each
        character boundary of the result mapped to the original text."""
        bounds = list(range(len(text) + 1)) if offsets else None
        if self.specials is None:
            return (text, bounds) if offsets else text
        while True:
            hits = [m.start() + 1 for m in self.specials.finditer(text)]
            if not hits:
                break
            if offsets:
                for at in reversed(hits):
                    bounds.insert(at, bounds[at])
            text = self.specials.sub(lambda m: m[0][0] + ZWSP + m[0][1:], text)
        return (text, bounds) if offsets else text


# ── the prompt ───────────────────────────────────────────────────────────────────────────
def state_block(state: Any) -> str:
    """The state as the prompt writes it, before the blank line after it: a string as it is, any
    other value as its JSON (indent 2, non-ASCII kept)."""
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)


LETTERS = [chr(ord("A") + i) for i in range(26)]
_POOL = (LETTERS + [f"{i:02d}" for i in range(100)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
         + [f"#{i}" for i in range(200)] + [a + b for a in LETTERS for b in LETTERS])


def option_codes(labels: Sequence[str], scheme: int = 2) -> list:
    """The options' codes: their own letters when every label is one, else A..Z, past 26 AA, AB, ..
    (scheme 2) or 00, 01, .. (scheme 1)."""
    labs = [str(x).strip() for x in labels]
    if labs and all(len(x) == 1 and x.isalpha() for x in labs):
        return labs
    if len(labs) <= 26:
        return LETTERS[:len(labs)]
    if scheme == 2:
        return (LETTERS + [a + b for a in LETTERS for b in LETTERS])[:len(labs)]
    return [f"{i:02d}" for i in range(len(labs))]


class Prompt:
    """A model's d1 prompt: the text before, between and after the questions, their answer slots
    and the tokens each slot is read on."""

    def __init__(self, toks: _Tokens, bos: str, codes: int = 2, numbers: bool = True):
        self.t, self.bos, self.scheme, self.numbers = toks, bos, codes, numbers
        yes = self._forms(("yes", "Yes", "YES"))
        no = self._forms(("no", "No", "NO"))
        if not yes or not no:
            raise DecisionError("this tokenizer has no single-token yes / no")
        self.yes_no = [yes, no]

    def _forms(self, texts) -> list:
        out = []
        for x in texts:
            i = self.t.single(x)
            if i is not None and i not in out:
                out.append(i)
        return out

    # the codes an option list is written and read with
    @lru_cache(maxsize=1024)
    def aliases(self, labels: tuple) -> tuple:
        """Each option's (code, token): its code when that is one token not taken, else the next
        free single-token code of a fixed pool."""
        used, out = set(), []

        def take(code):
            i = self.t.single(code)
            if i is None or i in used:
                return False
            out.append((code, i))
            used.add(i)
            return True
        for code in option_codes(labels, self.scheme):
            if not take(code) and not any(take(c) for c in _POOL):
                raise DecisionError(f"no single-token code left for {len(labels)} options")
        return tuple(out)

    @lru_cache(maxsize=256)
    def number_ids(self, grid: Grid, scale: int = 1) -> Optional[tuple]:
        """Each grid value times `scale` as the tokenizer writes it, plain and after a space (single
        tokens), or None when one is no integer or takes more tokens."""
        groups = []
        for v in grid.values:
            n = round(v * scale)
            if not math.isclose(n, v * scale, abs_tol=1e-6) or self.t.single(str(n)) is None:
                return None
            groups.append(tuple(self._forms((str(n), f" {n}"))))
        return tuple(groups)

    def grid_slot(self, grid: Grid, scale: int = 1) -> tuple:
        """A grid's answer slot: ("numbers", grid, scale) where the model reads grids as the
        tokenizer's numbers, else its values' digits (10 or fewer) or option codes."""
        if self.numbers and self.number_ids(grid, scale) is not None:
            return ("numbers", grid, scale)
        labels = tuple(f"{v:g}" for v in grid.values)
        return ("digits", len(labels)) if grid.size <= 10 else ("codes", tuple(str(i) for i in range(grid.size)))

    def slots(self, q: Question) -> list:
        """Each answer slot's reading, in order: ("yesno",), ("codes", labels), ("digits", n),
        ("numbers", grid, scale), ("start",) / ("end",) (a pointer into the state)."""
        if q.kind in ("text", "number", "date"):
            return [("start",), ("end",)]
        if q.kind == "estimate":
            return [self.grid_slot(q.grid)]
        if q.kind in ("box", "boxes"):
            edge = self.grid_slot(THOUSANDTHS, 1000)
            return ([("yesno",)] + [edge] * 4) * (q.blocks if q.kind == "boxes" else 1)
        if q.kind == "choice" and q.multiple:
            return [("yesno",)] * len(q.criteria)
        if q.kind == "noul":
            return [("yesno",)]
        if q.kind == "score":
            return [("digits", len(q.criteria))]
        return [("codes", tuple(q.criteria))]

    def read_ids(self, slot: tuple) -> list:
        """A code slot's token groups, one per option (its forms, max-pooled)."""
        if slot[0] == "yesno":
            return self.yes_no
        if slot[0] == "digits":
            groups = [self._forms((str(i),)) for i in range(slot[1])]
            if any(not g for g in groups):
                raise DecisionError("a score needs single-token digits")
            return groups
        if slot[0] == "numbers":
            return [list(g) for g in self.number_ids(slot[1], slot[2])]
        groups = []
        for code, tid in self.aliases(slot[1]):
            groups.append([tid] + [i for i in self._forms((f" {code}",)) if i != tid])
        return groups

    @lru_cache(maxsize=256)
    def read_plan(self, slot: tuple) -> tuple:
        """Cached (unique_tokens int32 ndarray, max_forms, col_indices) for a code slot's max-pool."""
        table = self.read_ids(slot)
        tokens = sorted({i for g in table for i in g})
        at = {t: i for i, t in enumerate(tokens)}
        width = max(len(g) for g in table)
        if width == 1:
            idx = np.array([at[g[0]] for g in table], dtype=np.int32)
        elif width == 2:
            c0 = np.array([at[g[0]] for g in table], dtype=np.int32)
            c1 = np.array([at[g[1]] if len(g) > 1 else at[g[0]] for g in table], dtype=np.int32)
            idx = (c0, c1)
        else:
            idx = np.array([[at[g[j]] if j < len(g) else at[g[0]] for j in range(width)] for g in table], dtype=np.int32)
        return np.array(tokens, dtype=np.int32), width, idx

    def edge_legend(self) -> str:
        if self.grid_slot(THOUSANDTHS, 1000)[0] == "numbers":
            return ("Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top "
                    "edge, left and right from its left edge.")
        grid = Grid(0.0, 1.0)
        codes = [c for c, _ in self.aliases(tuple(str(i) for i in range(grid.size)))]
        return (f"Each edge is a code on a {grid.size}-value scale: {codes[0]} is 0 (top or left), {codes[-1]} is 1 "
                "(bottom or right). Values are equally spaced.")

    def question_text(self, q: Question) -> str:
        said = q.instructions
        if q.kind == "box":
            one = "one number" if self.grid_slot(THOUSANDTHS, 1000)[0] == "numbers" else "one code"
            return (f"{said}\n\nPresence is yes or no. {self.edge_legend()} Reply with yes or no at present, "
                    f"then {one} at top, bottom, left and right.")
        if q.kind == "boxes":
            return (f"{said}\n\nEvery one of them, {BOX_BLOCKS} at most, in reading order (left edge, then top). "
                    f"Present k is yes when there are at least k. {self.edge_legend()} Reply with yes or no at each "
                    "present, then its top, bottom, left and right.")
        if q.kind == "estimate":
            unit = f" {q.unit}" if q.unit is not None else ""
            g = q.grid
            if self.grid_slot(g)[0] == "numbers":
                return (f"{said}\n\nEstimate from {g.low:g} to {g.high:g}{unit}, in steps of {g.step:g}. "
                        "Reply with the number only.")
            slot = self.grid_slot(g)
            codes = ([str(i) for i in range(g.size)] if slot[0] == "digits"
                     else [c for c, _ in self.aliases(slot[1])])
            return (f"{said}\n\nEstimate from {g.low:g} to {g.high:g}{unit} on {g.size} equally spaced values, "
                    f"step {g.step:g}: {codes[0]} is {g.low:g}, {codes[-1]} is {g.high:g}. Reply with the code only.")
        if q.kind in ("text", "number", "date"):
            unit = f" (unit: {q.unit})" if q.kind == "number" and q.unit else ""
            return f"{said}\n\nRead the {q.kind}{unit} from the state, or nothing if it is absent."
        if q.kind == "choice":
            names = list(q.criteria)
            if q.multiple:
                lines = "\n".join(f"{json.dumps(n, ensure_ascii=False)}: {q.criteria[n] or n}" for n in names)
                return f"{said}\n\nOptions:\n{lines}\n\nReply with yes or no for each option."
            lines = "\n".join(f"{code} {q.criteria[n] or n.replace('_', ' ')}"
                              for (code, _), n in zip(self.aliases(tuple(names)), names))
            return f"{said}\n\nOptions:\n{lines}\n\nReply with the option code only."
        if q.kind == "noul":
            extra = f"\nYes: {q.criteria.get('true')}\nNo: {q.criteria.get('false')}" if q.criteria else ""
            return f"{said}{extra}\n\nReply with yes or no only."
        legend = "\n".join(f"{i} {name}" for i, name in enumerate(q.criteria))
        return f"{said}\n\n{legend}\n\nReply with a single digit 0-{len(q.criteria) - 1} only."

    def prefix(self, state: Any, media: str = "") -> str:
        """Everything before the first question: the user turn's head, the pictures' markup, the
        state (the caller's text: special tokens broken) and the question header."""
        body = "" if state is None else f"{self.t.plain(state_block(state) + chr(10) * 2)}\n{QUESTION}"
        return f"{self.bos}<|im_start|>user\n{media}{body}"

    def _suffix_with_len(self, q: Question) -> tuple:
        """Like suffix(q), also returning the suffix's token count when already tokenized (else None)."""
        head = f"{self.t.plain(self.question_text(q))}<|im_end|>\n<|im_start|>assistant\n{LEAD}"
        if q.kind in ("text", "number", "date"):
            names = ["start", "end"]
        elif q.kind == "box":
            names = ["present", *EDGES]
        elif q.kind == "boxes":
            names = [f"{n} {k}" for k in range(1, q.blocks + 1) for n in ("present", *EDGES)]
        elif q.kind == "choice" and q.multiple:
            names = [json.dumps(n, ensure_ascii=False) for n in q.criteria]
        else:
            return head, [0], None
        if len(set(names)) != len(names) or any(not n or "\n" in n for n in names):
            raise DecisionError("a multiple choice's options are distinct single lines")
        text, ends = head, []
        for i, name in enumerate(names):
            text += ("\n" if i else "") + self.t.plain(name) + ":"
            ends.append(len(text))
        if q.kind == "boxes" and q.blocks < BOX_BLOCKS:
            # the last block ends on the newline a next block would follow, where the colon and it are one token
            if self.t.decode(self.t.ids(text + "\n")[-1:]).rstrip().endswith(":"):
                text += "\n"
        ids, offs = self.t.with_offsets(text)
        slots = []
        for c in ends:
            hit = [i for i, (a, b) in enumerate(offs) if a <= c - 1 < b]
            if len(hit) != 1 or text[c:offs[hit[0]][1]].strip() or not self.t.decode([ids[hit[0]]]).rstrip().endswith(":"):
                raise DecisionError("an answer marker's colon is not a token of its own")
            slots.append(hit[0] - len(ids) + 1)
        return text, slots, len(ids)

    def suffix(self, q: Question) -> tuple:
        """A question's text, the assistant's turn up to the answer, and its slots' token offsets from
        the suffix's last token (0: the last)."""
        text, slots, _ = self._suffix_with_len(q)
        return text, slots


# ── reading a span off the state ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StateSpans:
    """The tokens of a prompt that are state text: each position's character span in the state's
    text, None elsewhere (position 0, the BOS, is "nothing"); a JSON state's string values."""
    text: str
    spans: tuple
    strings: tuple = ()

    @property
    def mask(self) -> np.ndarray:
        """The positions a pointer scores: the BOS and the state's tokens, up to the last of them."""
        valid = [i == 0 or s is not None for i, s in enumerate(self.spans)]
        last = max(i for i, v in enumerate(valid) if v)
        return np.array(valid[:last + 1])

    def read(self, first: int, last: int) -> dict:
        if first == last == 0:
            return {"text": None, "span": None}
        a, b = self.spans[first], self.spans[last]
        span = [a[0], b[1]]
        while span[0] < span[1] and self.text[span[0]].isspace():
            span[0] += 1
        while span[1] > span[0] and self.text[span[1] - 1].isspace():
            span[1] -= 1
        held = [(s, e, p) for s, e, p in self.strings if s < span[1] and span[0] < e]
        if len(held) == 1:  # inside one JSON string: its characters, not their escapes
            s, e, path = held[0]
            span = [max(span[0], s), min(span[1], e)]
            raw = self.text[span[0]:span[1]]
            try:
                text = json.loads(f'"{raw}"')
            except ValueError:
                text = raw
            return {"text": text, "span": span, "path": path}
        return {"text": self.text[span[0]:span[1]], "span": span}


def json_strings(text: str) -> list:
    """The string values of rendered JSON: (start, end) without the quotes, and their JSON pointer."""
    dec = json.JSONDecoder()
    out = []

    def skip(i):
        while i < len(text) and text[i].isspace():
            i += 1
        return i

    def value(i, path):
        i = skip(i)
        if text[i] == "{":
            i = skip(i + 1)
            while text[i] != "}":
                key, e = dec.raw_decode(text, i)
                i = skip(value(skip(e) + 1, path + "/" + key.replace("~", "~0").replace("/", "~1")))
                if text[i] == ",":
                    i = skip(i + 1)
            return i + 1
        if text[i] == "[":
            i, k = skip(i + 1), 0
            while text[i] != "]":
                i = skip(value(i, f"{path}/{k}"))
                k += 1
                if text[i] == ",":
                    i = skip(i + 1)
            return i + 1
        item, e = dec.raw_decode(text, i)
        if isinstance(item, str):
            out.append((i + 1, e - 1, path))
        return e

    value(0, "")
    return out


def state_spans(toks: _Tokens, state: Any, prefix: str, text: str, offsets) -> StateSpans:
    """Which tokens of a prompt (`text`, its tokens' character offsets) are the state's text."""
    if state is None:
        return StateSpans("", tuple(None for _ in offsets))
    body = state_block(state)
    escaped, bounds = toks.plain(body + "\n\n", offsets=True)
    tail = escaped + "\n" + QUESTION
    start = len(prefix) - len(tail)
    stop = start + bisect_right(bounds, len(body)) - 1
    spans = []
    for a, b in offsets:
        span = None
        lo, hi = max(a, start), min(b, stop)
        if lo < hi and not text[a:lo].strip() and not text[hi:b].strip():
            left, right = bounds[lo - start], bounds[hi - start]
            if left < right <= len(body) and body[left:right].strip():
                span = (left, right)
        spans.append(span)
    if not spans or spans[0] is not None:
        raise DecisionError("the prompt's first token is not the BOS")
    strings = tuple(json_strings(body)) if not isinstance(state, str) else ()
    return StateSpans(body, tuple(spans), strings)


def best_span(logits: np.ndarray, cap: int) -> tuple:
    """A read's span from its start and end scores over the positions ([2, T]): (first, last) with
    first >= 1 and last - first < cap maximising start + end, or (0, 0) when P(found) < 0.5; and
    P(found) = 1 - P(start at 0)."""
    def logsoftmax(x):
        m = np.max(x)
        return x - m - np.log(np.sum(np.exp(x - m)))
    start, end = logsoftmax(logits[0].astype(np.float64)), logsoftmax(logits[1].astype(np.float64))
    found = float(-np.expm1(start[0]))
    T = logits.shape[1]
    if T == 1 or found < 0.5:
        return (0, 0), found
    cap = min(cap, T - 1)
    best, at = -np.inf, (0, 0)
    tail = end[1:]
    for i in range(T - 1):
        w = tail[i:i + cap]
        j = int(np.argmax(w))
        s = start[1 + i] + w[j]
        if s > best:
            best, at = s, (1 + i, 1 + i + j)
    return at, found


# ── calibration ──────────────────────────────────────────────────────────────────────────
@dataclass
class Calibration:
    """Option scores' temperature (one, or per kind of question) and monotone tables for the typed
    answers' probabilities, as the checkpoint's calibration.json gives them."""
    default: float = 1.0
    temperatures: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(float(d.get("default", 1.0)), d.get("temperatures", {}), d.get("tables", {}))

    def temperature(self, q: Question) -> float:
        if q.kind == "noul":
            key = "noul"
        elif q.kind == "score":
            key = f"score:{len(q.criteria)}"
        else:
            k = len(q.criteria)
            key = ("choice:small" if k <= 3 else "choice:mid" if k <= 8 else "choice:large" if k <= 26
                   else "choice:inventory")
        return float(self.temperatures.get(key, self.default))

    def through(self, name: str, value: float) -> float:
        """`value` through the table `name`'s knots (raw, calibrated), linear between them, flat past
        the ends; unchanged without the table."""
        knots = self.tables.get(name)
        if not knots:
            return value
        xs = [k[0] for k in knots]
        i = bisect_left(xs, value)
        if i == 0:
            return knots[0][1]
        if i == len(knots):
            return knots[-1][1]
        (a, pa), (b, pb) = knots[i - 1], knots[i]
        return pa + (value - a) * (pb - pa) / (b - a)

    def level(self, name: str, share: float) -> float:
        """The table read backwards: the raw level whose calibrated share is `share`."""
        knots = self.tables.get(name)
        if not knots:
            return share
        return Calibration(tables={"_": [[y, x] for x, y in knots]}).through("_", share)


@lru_cache(maxsize=64)
def _grid_values(grid: Grid) -> np.ndarray:
    return np.asarray(grid.values, dtype=np.float64)


def softmax(scores: Sequence[float], temperature: float = 1.0) -> list:
    s = np.asarray(scores, np.float64) / temperature
    e = np.exp(s - s.max())
    return (e / e.sum()).tolist()


# ── boxes ────────────────────────────────────────────────────────────────────────────────
def _halton(i: int, base: int) -> float:
    v, f = 0.0, 1.0
    while i:
        i, d = divmod(i, base)
        f /= base
        v += d * f
    return v


_DRAWS = [tuple(_halton(i, b) for b in (2, 3, 5, 7)) for i in range(1, 513)]  # the same 512 points every call
_DRAWS_ARR = np.asarray(_DRAWS, dtype=np.float64)


def _ordered_vec(a: np.ndarray, b: np.ndarray, half: float) -> tuple:
    mid = np.clip((a + b) * 0.5, half, 1.0 - half)
    return np.where(a < b, a, mid - half), np.where(a < b, b, mid + half)


def _edge_grid(row) -> Grid:
    return THOUSANDTHS if len(row) == THOUSANDTHS.size else Grid(0.0, 1.0)


def _ordered(a: float, b: float, grid: Grid) -> tuple:
    if a < b:
        return a, b
    half = grid.step / 2
    mid = min(1 - half, max(half, (a + b) / 2))
    return mid - half, mid + half


def _rectangle(edges: Sequence[float], grid: Grid) -> dict:
    top, bottom = _ordered(edges[0], edges[1], grid)
    left, right = _ordered(edges[2], edges[3], grid)
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def _iou(a: dict, b: dict) -> float:
    w = max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
    h = max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
    inter = w * h
    area = lambda r: (r["bottom"] - r["top"]) * (r["right"] - r["left"])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def _medians(edges: Sequence[Sequence[float]]) -> dict:
    grid = _edge_grid(edges[0])
    arr = np.asarray(edges, dtype=np.float64)
    cdfs = np.cumsum(arr, axis=1) / arr.sum(axis=1, keepdims=True)
    values = _grid_values(grid)
    last = grid.size - 1
    meds = [float(values[min(last, int(np.searchsorted(cdfs[i], 0.5, side="left")))]) for i in range(4)]
    return _rectangle(meds, grid)


def _box_confidence(edges: Sequence[Sequence[float]], box: dict) -> float:
    """The share of 512 boxes drawn from the four edges' distributions (fixed quasi-random draws,
    through each CDF) that overlap `box` at IoU 0.5 or more."""
    grid = _edge_grid(edges[0])
    values = _grid_values(grid)
    arr = np.asarray(edges, dtype=np.float64)
    cdfs = np.cumsum(arr, axis=1) / arr.sum(axis=1, keepdims=True)
    last = grid.size - 1
    drawn = np.empty_like(_DRAWS_ARR)
    for e in range(4):
        idx = np.searchsorted(cdfs[e], _DRAWS_ARR[:, e], side="left")
        drawn[:, e] = values[np.minimum(idx, last)]
    half = grid.step * 0.5
    top, bottom = _ordered_vec(drawn[:, 0], drawn[:, 1], half)
    left, right = _ordered_vec(drawn[:, 2], drawn[:, 3], half)
    w = np.maximum(0.0, np.minimum(right, box["right"]) - np.maximum(left, box["left"]))
    h = np.maximum(0.0, np.minimum(bottom, box["bottom"]) - np.maximum(top, box["top"]))
    inter = w * h
    area_d = (bottom - top) * (right - left)
    area_b = (box["bottom"] - box["top"]) * (box["right"] - box["left"])
    return float(np.count_nonzero(inter / (area_d + area_b - inter) >= 0.5)) / len(_DRAWS_ARR)


# ── written values: numbers and dates ────────────────────────────────────────────────────
# A read span is taken at its word: no arithmetic, no unit conversion, no guessed part of a date.
# Whatever the writing leaves open (a lone "1,250", "03/04/2026" with nothing to say which comes
# first) reads as None.

# Each currency with the decimal mark its amounts are written with: "." or ",", "" for whole units
# only, "?" where either is usual.
_CURRENCY_MARK = {name: mark for mark, names in (
    (".", "$ £ ₹ USD GBP CAD AUD NZD INR Rs. Rs MXN CNY RMB 元 HKD SGD"),
    (",", "R$ BRL ₽ RUB zł PLN kr SEK NOK DKK ₺ TRY"),
    ("", "¥ ￥ 円 ₩ ₫ Rp. Rp IDR JPY KRW VND CLP"),
    ("?", "€ EUR CHF")) for name in names.split()}
_CURRENCY_BY_KEY = {name.casefold(): name for name in _CURRENCY_MARK}


def _currency_pattern() -> str:
    parts = []
    for name in sorted(_CURRENCY_MARK, key=len, reverse=True):
        word = name[0].isascii() and name[0].isalpha()
        parts.append(rf"\b{re.escape(name)}(?![a-z])" if word else re.escape(name))
    return "(?i:" + "|".join(parts) + ")"


_CURRENCY_RE = re.compile(_currency_pattern())
# Multipliers written after the number (apart or attached); German "Billion" (10^12) is left out.
_MULTIPLIERS = {}
for _factor, _words in ((10 ** 3, "thousand mil tausend тыс 千"), (10 ** 4, "万 萬"), (10 ** 5, "lakh lakhs"),
                        (10 ** 7, "crore crores"), (10 ** 8, "亿 億"), (10 ** 12, "trillion"),
                        (10 ** 6, "million millions mio mln millón millones milhão milhões milione milioni млн"),
                        (10 ** 9, "billion billions milliard milliards milliarde milliarden mrd miliardo miliardi млрд")):
    _MULTIPLIERS.update(dict.fromkeys(_words.split(), _factor))
_MULTIPLIER_RE = re.compile(r"\s*(" + "|".join(sorted(map(re.escape, _MULTIPLIERS), key=len, reverse=True))
                            + r")\.?$", re.I)
_SHORTHAND_RE = re.compile(r"(?<=\d)(k|m|bn|b)$", re.I)  # 12k, 3M: magnitudes only beside money or a count
_SHORTHAND = {"k": 10 ** 3, "m": 10 ** 6, "b": 10 ** 9, "bn": 10 ** 9}
_COUNTING_RE = re.compile(r"\b(?:money|price|invoice|revenue|cost|count|quantity|population|people|items|units|"
                          r"users|downloads)\b", re.I)
# the document's own numbers, as evidence of its decimal mark
_GROUPED_THEN_DECIMAL = re.compile(r"(?<![\d.,])\d{1,3}(?:([,.   '’])\d{3})+(?!\1)([.,])\d+(?![\d.,])")
_SHORT_DECIMAL = re.compile(r"(?<![\d.,])\d+([.,])\d{1,2}(?![\d.,])")
_MANY_GROUPS = re.compile(r"(?<![\d.,])\d{1,3}(?:([.,])\d{3}){2,}(?![\d.,])")
_LOCALE_RE = re.compile(r'\b(?:locale|language|lang)["\']?\s*[=:]\s*["\']?(en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)'
                        r"(?:[-_][a-z]{2})?\b")


def written_unit(text: str) -> Optional[str]:
    """The unit a span writes: a percent sign, or its one currency; else None."""
    if text.rstrip().endswith("%"):
        return "%"
    found = _CURRENCY_RE.findall(text)
    return _CURRENCY_BY_KEY[found[0].casefold()] if len(found) == 1 else None


def _currency_marks(text: str) -> set:
    """The decimal marks of the currencies `text` names, those used either way left out."""
    return {_CURRENCY_MARK[_CURRENCY_BY_KEY[c.casefold()]] for c in _CURRENCY_RE.findall(text)} - {"?"}


def _decimal_mark(written: str, context: str) -> Optional[str]:
    """The decimal mark the span's amount is written with ("" for none), by the first evidence
    there is: its own currency; the document's other numbers; the document's currencies; a declared
    locale. Evidence pointing both ways settles nothing (None)."""
    context = re.sub(r"<\?[^>]*\?>", "", context)  # (an XML declaration's version="1.0" is no amount)
    numbers = {m[2] for m in _GROUPED_THEN_DECIMAL.finditer(context)}
    numbers |= {m[1] for m in _SHORT_DECIMAL.finditer(context)}
    numbers |= {{".": ",", ",": "."}[m[1]] for m in _MANY_GROUPS.finditer(context)}
    locales = {"." if code in ("en", "ja", "zh", "ko") else "," for code in _LOCALE_RE.findall(context.casefold())}
    for marks in (_currency_marks(written), numbers, _currency_marks(context), locales):
        if marks:
            return next(iter(marks)) if len(marks) == 1 else None
    return None


def _whole_groups(head: str, groups: Sequence[str]) -> bool:
    return 1 <= len(head) <= 3 and all(len(g) == 3 for g in groups)


def _canonical(core: str, written: str, context: str) -> Optional[str]:
    """`core` (digits and separators) as plain digits with "." for the decimal point, or None."""
    if not re.fullmatch(r"\d[\d., '’]*", core):
        return None
    if re.search(r"[ '’]", core):  # spaces and apostrophes group thousands, nothing else
        m = re.fullmatch(r"(\d{1,3}(?:[ '’]\d{3})+)([.,]\d+)?", core)
        if m is None:
            return None
        return _canonical(re.sub(r"[ '’]", "", m[1]) + (m[2] or ""), written, context)
    rupee = re.search(r"₹|\bINR\b|\bRs\b|lakh|crore", written + "\n" + context, re.I)
    if rupee and re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?", core):  # 12,34,567: India's lakh grouping
        return core.replace(",", "")
    if "." in core and "," in core:  # both: the last one is the point, the other groups
        point = "." if core.rfind(".") > core.rfind(",") else ","
        group = "," if point == "." else "."
        whole, _, fraction = core.rpartition(point)
        parts = whole.split(group)
        if not fraction.isdigit() or not _whole_groups(parts[0], parts[1:]):
            return None
        return "".join(parts) + "." + fraction
    marks = [c for c in ".," if c in core]
    if not marks:
        return core
    mark = marks[0]
    parts = core.split(mark)
    if not all(parts):
        return None
    point = _decimal_mark(written, context)
    if len(parts) > 2 or (point is not None and point != mark):  # the mark groups thousands
        return "".join(parts) if _whole_groups(parts[0], parts[1:]) else None
    if point is None and len(parts[1]) == 3 and len(parts[0]) <= 3:  # 1,250: either reading
        return None
    return parts[0] + "." + parts[1]


def parse_number(text: str, context: str = "", unit: Optional[str] = None):
    """The magnitude a span writes, percent points included: its currency and its sign set apart,
    a multiplier word applied, the decimal mark from the evidence (`context`: the whole state; a
    currency `unit` counts as evidence). An int when whole, else a float; None when unsettled."""
    if unit and _CURRENCY_RE.fullmatch(unit.strip()):
        context = f"{context}\n{unit}"
    written = text
    rest = text.strip().replace("−", "-").replace(" ", " ").replace(" ", " ")
    rest = rest.removesuffix("%").rstrip()
    negative = rest.startswith("(") and rest.endswith(")")
    if negative:
        rest = rest[1:-1].strip()
    currency = sign = None
    for _ in range(2):  # a currency and a sign, in either order
        if currency is None:
            m = re.fullmatch(rf"({_CURRENCY_RE.pattern})\s*(.*)", rest) or \
                re.fullmatch(rf"(.*?)\s*({_CURRENCY_RE.pattern})", rest)
            if m:
                head = _CURRENCY_RE.fullmatch(m[1])
                currency, rest = (m[1], m[2].strip()) if head else (m[2], m[1].strip())
        if sign is None and rest[:1] in ("-", "+"):
            sign, rest = rest[0], rest[1:].strip()
    if negative and sign:
        return None
    factor = 1
    if word := _MULTIPLIER_RE.search(rest):
        if word[1] == "Billion":  # (German: 10^12, unlike the English word)
            return None
        factor, rest = _MULTIPLIERS[word[1].lower()], rest[:word.start()]
    elif short := _SHORTHAND_RE.search(rest):
        if not (_CURRENCY_RE.search(written + "\n" + context) or _COUNTING_RE.search(context)):
            return None
        factor, rest = _SHORTHAND[short[1].lower()], rest[:short.start()]
    digits = _canonical(rest, written, context)
    if digits is None:
        return None
    value = Decimal(("-" if negative else sign or "") + digits) * factor
    if value == value.to_integral_value():
        return int(value)
    out = float(value)
    return out if math.isfinite(out) else None


# Month names in the forms dates take (accents folded; Polish and Russian genitives), by month.
_MONTH_WORDS = [
    "january janvier januar enero gennaio janeiro januari stycznia styczen января",
    "february fevrier februar febrero febbraio fevereiro februari lutego luty февраля",
    "march mars marz marzo marco maart marca марта",
    "april avril abril aprile kwietnia kwiecien апреля",
    "may mai mayo maggio maio mei maj maja мая",
    "june juin juni junio giugno junho czerwca czerwiec июня",
    "july juillet juli julio luglio julho lipca lipiec июля",
    "august aout agosto augustus augusti sierpnia sierpien августа",
    "september septembre septiembre settembre setembro wrzesnia wrzesien сентября",
    "october octobre oktober octubre ottobre outubro pazdziernika pazdziernik октября",
    "november novembre noviembre novembro listopada listopad ноября",
    "december decembre dezember diciembre dicembre dezembro grudnia grudzien декабря",
]
MONTHS = {}
for _number, _names in enumerate(_MONTH_WORDS, 1):
    for _name in _names.split():
        MONTHS[_name] = _number
_prefixes: dict = {}
for _name, _number in list(MONTHS.items()):
    _prefixes.setdefault(_name[:3], set()).add(_number)
for _prefix, _numbers in _prefixes.items():  # a three-letter abbreviation that names one month
    if len(_numbers) == 1:
        MONTHS.setdefault(_prefix, next(iter(_numbers)))
MONTHS.update(janv=1, fevr=2, juil=7, sept=9)
WEEKDAYS = set("""monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun
lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag sonntag lunes
martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi sabato domenica segunda terca
quarta quinta sexta""".split())
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d)")
_CJK_DATE_RE = re.compile(r"(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]\s*(\d{1,2})\s*[日일]")
_ANY_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_WORDED_DATE = re.compile(rf"\b(?:\d{{1,2}}\w*[ .]+(?:de\s+)?(?:{_ANY_MONTH})[ ,.]+(?:de\s+)?\d{{4}}"
                          rf"|(?:{_ANY_MONTH})[ .]+\d{{1,2}}\w*[ ,.]+\d{{4}})\b")
_TIMED = re.compile(r"(.+?)[T\s]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)")
_DAY_WORD = r"(?:dd?|jj?|tt?|gg?|day|jour|tag|dia|giorno)"
_MONTH_WORD = r"(?:mm?|month|mois|monat|mes|mese)"
_YEAR_WORD = r"(?:yy(?:yy)?|aa(?:aa)?|jj(?:jj)?|year|annee|jahr|ano|anno)"
_DECLARED = ((re.compile(rf"\b{_DAY_WORD}\s*[/.-]\s*{_MONTH_WORD}\s*[/.-]\s*{_YEAR_WORD}\b"), "dmy"),
             (re.compile(rf"\b{_MONTH_WORD}\s*[/.-]\s*{_DAY_WORD}\s*[/.-]\s*{_YEAR_WORD}\b"), "mdy"))
_DATE_LOCALE = re.compile(r'\b(?:locale|language|lang|langue|sprache|idioma|lingua)["\']?\s*[=:]\s*["\']?'
                          r"(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|es(?:[-_]es)?|it(?:[-_]it)?)\b")


def _folded(text: str) -> str:
    """Lower case without accents."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def _settled(values: set):
    return next(iter(values)) if len(values) == 1 else None


def date_order(context: str) -> Optional[str]:
    """Whether the document's numeric dates put the day ("dmy") or the month ("mdy") first: by a
    declared format, else a declared locale, else its own dates that only one order reads; None
    when nothing settles it."""
    folded = _folded(context)
    declared = {order for pattern, order in _DECLARED if pattern.search(folded)}
    if declared:
        return _settled(declared)
    locales = _DATE_LOCALE.findall(folded)
    if locales:
        return _settled({"mdy" if code.replace("_", "-") in ("en", "en-us") else "dmy" for code in locales})
    seen = set()
    for m in _NUMERIC_DATE.finditer(context):
        a, b, year = int(m[1]), int(m[3]), m[4]
        if len(year) != 4 or not (1 <= a <= 31 and 1 <= b <= 31) or (a > 12) == (b > 12):
            continue
        order = "dmy" if a > 12 else "mdy"
        day, month = (a, b) if order == "dmy" else (b, a)
        if _real_date(int(year), month, day):
            seen.add(order)
    return _settled(seen)


def _real_date(year: int, month: int, day: int) -> Optional[str]:
    try:
        return _dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def _century(context: str) -> Optional[int]:
    """The one century the document's complete dates are in, or None."""
    complete = [m[0] for m in _NUMERIC_DATE.finditer(context) if len(m[1]) == 4 or len(m[4]) == 4]
    complete += [m[0] for m in _WORDED_DATE.finditer(_folded(context))]
    found = set()
    for written in complete:
        value, unsure = parse_date(written, context)
        if value is not None and not unsure:
            found.add(int(value[:4]) // 100 * 100)
    return _settled(found)


def parse_date(text: str, context: str = "") -> tuple:
    """(the ISO date a span writes, with its time when it writes one; whether it is ambiguous):
    None when it writes no date, or one only the reader's guess would settle (ambiguous then True
    when two readings are both dates)."""
    text = text.strip()
    if not text:
        return None, False
    timed = _TIMED.fullmatch(text)
    if timed:
        day, unsure = parse_date(timed[1], context)
        if day is None:
            return None, unsure
        clock = timed[2] if timed[2][1] != ":" else "0" + timed[2]
        try:
            return _dt.datetime.fromisoformat(f"{day}T{clock}").isoformat(), False
        except ValueError:
            return None, False
    numeric = _NUMERIC_DATE.fullmatch(text)
    if numeric:
        a, b, c = int(numeric[1]), int(numeric[3]), int(numeric[4])
        if len(numeric[1]) == 4:  # year first: year, month, day
            return _real_date(a, b, c), False
        if len(numeric[4]) == 4:
            year = c
        elif len(numeric[4]) == 2:
            century = _century(context)
            if century is None:
                return None, False
            year = century + c
        else:
            return None, False
        order = date_order(context)
        readings = [("dmy", (year, b, a)), ("mdy", (year, a, b))]
        values = {_real_date(*ymd) for name, ymd in readings if order in (None, name)} - {None}
        if len(values) > 1:
            return None, True
        return _settled(values), False
    cjk = _CJK_DATE_RE.fullmatch(text)
    if cjk:
        return _real_date(*map(int, cjk.groups())), False
    words = _folded(text)
    words = re.sub(r"(?<=\d)(?:st|nd|rd|th|er)\b", "", words)
    words = re.sub(r"(?<=\d)\.?(?:o|a|°)\b", "", words)
    words = re.sub(r"\b(?:de|of|the|le|el|il|den)\b", " ", words)
    tokens = re.sub(r"[,.]", " ", words).split()
    if tokens and tokens[0].removesuffix("-feira") in WEEKDAYS:
        tokens = tokens[1:]
    if len(tokens) != 3:
        return None, False
    if tokens[0] in MONTHS:
        month, day, year = MONTHS[tokens[0]], tokens[1], tokens[2]
    elif tokens[1] in MONTHS:
        day, month, year = tokens[0], MONTHS[tokens[1]], tokens[2]
    else:
        return None, False
    if not (day.isdigit() and year.isdigit() and len(year) == 4):
        return None, False
    return _real_date(int(year), month, int(day)), False


# ── answers ──────────────────────────────────────────────────────────────────────────────
SCORE_READOUTS = ("median", "mean", "argmax")


def _score_level(probs: Sequence[float], readout: str) -> float:
    if readout == "mean":
        return float(sum(i * p for i, p in enumerate(probs)))
    if readout == "argmax":
        return float(max(range(len(probs)), key=probs.__getitem__))
    mass, total = 0.0, sum(probs) or 1.0
    for i, p in enumerate(probs):
        mass += p / total
        if mass >= 0.5:
            return float(i)
    return float(len(probs) - 1)


def answer(q: Question, probs, cal: Calibration, context: str = "", score_readout: str = "median") -> dict:
    """A question's answer from its slots' readings (`probs`: option probabilities; a read's span
    and P(found); a box's presence and edges), the typed ones through the calibration's tables."""
    if q.kind == "box":
        found = cal.through("found:box", probs[0][0])
        if found < 0.5:
            return {"type": "box", "box": None, "found": found, "confidence": 0.0}
        box = _medians(probs[1:5])
        return {"type": "box", "box": box, "found": found, "confidence": cal.through("box", _box_confidence(probs[1:5], box))}
    if q.kind == "boxes":
        presence, below = [], 1.0
        for k in range(0, len(probs), 5):
            below = min(below, cal.through("found:boxes", probs[k][0]))
            presence.append(below)
        boxes = []
        for k, found in enumerate(presence):
            if found < 0.5:
                break
            edges = probs[5 * k + 1:5 * k + 5]
            box = _medians(edges)
            boxes.append({"box": box, "found": found, "confidence": cal.through("boxes", _box_confidence(edges, box))})
        boxes.sort(key=lambda b: (b["box"]["left"], b["box"]["top"]))
        return {"type": "boxes", "boxes": boxes, "count": len(boxes),
                "at_least": bool(boxes) and len(boxes) == len(presence), "presence": presence}
    if q.kind == "estimate":
        v = q.grid.read(probs, lambda share: cal.level("estimate", share))
        return {"type": "number", "number": v["median"], "interval": [v["p10"], v["p90"]], "unit": q.unit}
    if q.kind in ("text", "number", "date"):
        found = cal.through(f"found:{q.kind}", probs["found"])
        present = found >= 0.5
        text = probs["text"] if present else None
        span = probs["span"] if present else None
        value, unit = text, q.unit
        if text is not None and q.kind == "number":
            unit = unit or written_unit(text)
            value = parse_number(text, context, unit=q.unit)
        elif text is not None and q.kind == "date":
            value = parse_date(text, context)[0]
        out = {"type": q.kind, q.kind: value, "span": span, "found": found}
        if q.kind != "text":
            out["text"] = text
        if present and "path" in probs:
            out["path"] = probs["path"]
        if q.kind == "number":
            out["unit"] = unit
        return out
    if q.kind == "noul":
        return {"type": "noul", "noul": probs[0]}
    if q.kind == "choice" and q.multiple:
        p = [cal.through("multiple", x) for x in probs]
        return {"type": "choice", "choices": [n for n, x in zip(q.criteria, p) if x >= 0.5],
                "probabilities": dict(zip(q.criteria, p))}
    best = max(range(len(probs)), key=probs.__getitem__)
    if q.kind == "choice":
        names = list(q.criteria)
        return {"type": "choice", "choice": names[best], "confidence": probs[best],
                "probabilities": dict(zip(names, probs))}
    return {"type": "score", "score": _score_level(probs, score_readout), "confidence": probs[best],
            "probabilities": {str(i): p for i, p in enumerate(probs)},
            "legend": {str(i): text for i, text in enumerate(q.criteria)}}


# ── the decider ──────────────────────────────────────────────────────────────────────────
def cap_pixels(rgb: np.ndarray, max_pixels: int) -> np.ndarray:
    """A picture downscaled to at most `max_pixels` (bicubic), as d1 bounds its pictures before the
    processor sizes them."""
    h, w = rgb.shape[:2]
    if w * h <= max_pixels:
        return rgb
    from .vision import resize
    scale = math.sqrt(max_pixels / (w * h))
    return resize(rgb, max(1, int(h * scale)), max(1, int(w * scale)))


class Decider:
    """d1's decisions over a loaded d1 model (rcdl.llm.load of a model converted from d1-2B, its
    vision encoder attached for pictures)."""

    def __init__(self, model, set_size: Optional[int] = None):
        spec = model.manifest.get("d1")
        if not spec:
            raise DecisionError("this model is no d1 model (python -m rcdl.llm.convert of LiquidAI's d1-2B)")
        self.model, self.spec = model, spec
        self.toks = _Tokens(model.tokenizer, spec["specials"])
        self.prompt = Prompt(self.toks, spec["bos"], int(spec.get("codes", 2)), bool(spec.get("numbers", True)))
        cal = spec.get("calibration")
        self.calibration = Calibration.load(os.path.join(model.path, cal)) if cal else Calibration()
        self.set_size = int(set_size or spec.get("set_size", 16))
        if self.set_size < 1:
            raise DecisionError("set_size is a whole number from 1")
        self.max_pixels = int(spec.get("vision_max_pixels", 1638400))
        self.image_token = int(model.manifest["tokenizer"]["special"]["<|image|>"])
        self.trace: Optional[list] = None  # a list: each sequence run, its ids, positions read and their rows

    # pictures
    def _picture(self, image) -> np.ndarray:
        from .vision import FACTOR, PATCH, grid, load_image, resize, smart_resize
        v = self.model.vision
        if v is None:
            raise DecisionError("this d1 model has no vision encoder (python -m rcdl.llm.vision attach)")
        rgb = cap_pixels(load_image(image), min(self.max_pixels, v.max_pixels))
        h, w = smart_resize(rgb.shape[0], rgb.shape[1], v.min_pixels, 16777216)
        if (h // PATCH) * (w // PATCH) > v.capacity:  # (rounding up past the encoder's patches: within them)
            h, w = smart_resize(rgb.shape[0], rgb.shape[1], FACTOR * FACTOR, v.capacity * PATCH * PATCH)
        rgb = resize(rgb, h, w)
        grid(rgb.shape)
        return rgb

    def _sequences(self, state: Any, qs: list, pictures: list) -> tuple:
        """Each group's packed sequence: ids (an image row's -1), the state's length, each token's
        question, each question's slot positions, the first question's text and offsets (a read's
        state positions)."""
        v = self.model.vision
        rows = [v.embed(rgb) for rgb in pictures]
        markup = "".join("<|vision_start|>" + "<|image|>" * len(r) + "<|vision_end|>" for r in rows)
        prefix = self.prompt.prefix(state, markup)
        suffix_info = [self.prompt._suffix_with_len(q) for q in qs]
        out = []
        for g0 in range(0, len(qs), self.set_size):
            part = list(range(g0, min(len(qs), g0 + self.set_size)))
            reads = any(qs[k].kind in ("text", "number", "date") for k in part)
            s0_text, s0_slots, s0_len = suffix_info[part[0]]
            text = prefix + s0_text
            if reads:
                ids, offsets = self.toks.with_offsets(text)
            else:
                ids, offsets = self.toks.ids(text), []
            if s0_len is None:
                s0_len = len(self.toks.ids(s0_text))
            state_len = len(ids) - s0_len
            group = [-1] * state_len + [part[0]] * (len(ids) - state_len)
            ends = [[len(ids) - 1 + o for o in s0_slots]]
            header = QUESTION if state is not None else ""  # (pictures alone: no question header)
            for k in part[1:]:
                sk_text, sk_slots, _ = suffix_info[k]
                own = self.toks.ids(header + sk_text)
                ids, group = ids + own, group + [k] * len(own)
                ends.append([len(ids) - 1 + o for o in sk_slots])
            out.append(dict(questions=part, ids=ids, state=state_len, group=group, ends=ends, text=text,
                            offsets=offsets[:state_len + 1] if reads else [], prefix=prefix))
        return out, rows

    def _run(self, seq: dict, rows: list, qs: list, state: Any) -> dict:
        """One packed sequence through the model: each of its questions' slot readings."""
        ids = np.array([-1 if t == self.image_token else t for t in seq["ids"]], np.int32)
        images = np.concatenate(rows).astype(np.float32) if rows else None
        if images is not None and len(images) != int((ids < 0).sum()):
            raise DecisionError("the pictures' rows do not match their tokens")
        slots, kinds = [], []
        for k, ends in zip(seq["questions"], seq["ends"]):
            for s, at in zip(self.prompt.slots(qs[k]), ends):
                slots.append(at)
                kinds.append((k, s))
        reads = any(qs[k].kind in ("text", "number", "date") for k in seq["questions"])
        spans = None
        if reads:
            spans = state_spans(self.toks, state, seq["prefix"], seq["text"], seq["offsets"][:seq["state"]])
            width = len(spans.mask)
        want = slots + (list(range(width)) if reads else [])
        hidden = self.model._m.encode(ids, images, seq["state"], np.array(seq["group"], np.int32),
                                      np.array(want, np.int32))
        if self.trace is not None:
            self.trace.append({"ids": list(seq["ids"]), "positions": want, "hidden": hidden})
        slot_h = np.ascontiguousarray(hidden[:len(slots)])
        out: dict = {}
        code = [j for j, (_, s) in enumerate(kinds) if s[0] not in ("start", "end")]
        if code:
            by_slot: dict = {}
            for j in code:
                by_slot.setdefault(kinds[j][1], []).append(j)
            slot_probs: list = [None] * len(slots)
            for s, js in by_slot.items():
                tok_arr, width, idx = self.prompt.read_plan(s)
                logits = self.model._m.token_logits(np.ascontiguousarray(slot_h[js]), tok_arr)
                if width == 1:
                    scores = logits[:, idx]
                elif width == 2:
                    scores = np.maximum(logits[:, idx[0]], logits[:, idx[1]])
                else:
                    scores = logits[:, idx].max(axis=2)
                temps = np.array([1.0 if qs[kinds[j][0]].typed else self.calibration.temperature(qs[kinds[j][0]])
                                  for j in js], dtype=np.float64)
                scaled = scores.astype(np.float64) / temps[:, None]
                e = np.exp(scaled - scaled.max(axis=1, keepdims=True))
                probs = e / e.sum(axis=1, keepdims=True)
                for r, j in enumerate(js):  # (the edges' long rows stay arrays; an answer's own are plain floats)
                    slot_probs[j] = probs[r] if qs[kinds[j][0]].kind in ("box", "boxes") and s[0] != "yesno" else probs[r].tolist()
            for j in code:
                out.setdefault(kinds[j][0], []).append(slot_probs[j])
        if reads:
            keys = hidden[len(slots):]
            mask = spans.mask
            for j, (k, s) in enumerate(kinds):
                if s[0] != "start":
                    continue
                q2 = slot_h[[j, j + 1]] @ keys.T / math.sqrt(keys.shape[1])
                q2[:, ~mask] = -np.inf
                (first, last), found = best_span(q2, SPAN_CAPS[qs[k].kind])
                out[k] = {**spans.read(first, last), "found": found}
        return out

    def decide(self, state: Any, questions: dict, media: Optional[Sequence] = None,
               score_readout: str = "median") -> dict:
        """Named questions over one state (a string, any JSON value, or None with pictures alone)
        and its pictures (`media`: paths, PIL images or RGB arrays), in one pass for each group of
        up to set_size questions. Returns {"answers": {name: answer}, "usage": {"input_tokens": n,
        "output_tokens": 0}}."""
        if not isinstance(questions, dict) or not questions:
            raise DecisionError('questions are a dict of name to question: {"refund": {"type": "noul", ...}}')
        if score_readout not in SCORE_READOUTS:
            raise DecisionError(f"score_readout is one of {SCORE_READOUTS}")
        names, qs = [], []
        for name, q in questions.items():
            try:
                qs.append(parse_question(q))
            except DecisionError as e:
                raise DecisionError(f"question {name!r}: {e}") from None
            names.append(name)
        pictures = [self._picture(m.get("path", m.get("image")) if isinstance(m, dict) else m) for m in media or ()]
        if any(q.kind in ("box", "boxes") for q in qs) and len(pictures) != 1:
            raise DecisionError(f"a box or boxes question reads exactly one picture; this request has {len(pictures)}")
        if state is None and not pictures:
            raise DecisionError("a request needs a state, pictures, or both")
        seqs, rows = self._sequences(state, qs, pictures)
        probs: dict = {}
        used = 0
        for seq in seqs:
            used += len(seq["ids"])
            for k, p in self._run(seq, rows, qs, state).items():
                probs[k] = p
        context = state_block(state) if state is not None else ""
        answers = {}
        for k, (name, q) in enumerate(zip(names, qs)):
            p = probs[k]
            if q.kind in ("noul", "score", "estimate") or (q.kind == "choice" and not q.multiple):
                p = p[0]
            elif q.kind == "choice":
                p = [x[0] for x in p]
            answers[name] = answer(q, p, self.calibration, context, score_readout)
        return {"answers": answers, "usage": {"input_tokens": used, "output_tokens": 0}}

    def sequences(self, state: Any, questions: dict, media: Optional[Sequence] = None) -> list:
        """The packed sequences decide() runs (ids with -1 for image rows, the state's length, each
        token's question, the slots): for checking the prompt."""
        qs = [parse_question(q) for q in questions.values()]
        pictures = [self._picture(m.get("path", m.get("image")) if isinstance(m, dict) else m) for m in media or ()]
        return self._sequences(state, qs, pictures)[0]

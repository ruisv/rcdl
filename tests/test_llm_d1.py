"""rcdl.llm.d1's host side, numpy only: questions, grids, option codes, the calibration, a read's span,
written numbers and dates, boxes and the answers' shapes. Runs anywhere numpy is installed; the prompt
itself is checked against d1's own runner on the board (tests/test_llm_d1_board.py).
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


d1 = _load("rcdl_llm_d1", ROOT / "python" / "rcdl" / "llm" / "d1.py")


def test_questions_are_checked_and_typed():
    q = d1.parse_question({"type": "choice", "instructions": "Which team?", "criteria": {"a": "A", "b": None}})
    assert q.kind == "choice" and not q.typed and list(q.criteria) == ["a", "b"]
    assert d1.parse_question({"type": "choice", "instructions": "Which?", "criteria": {"a": "", "b": ""},
                              "multiple": True}).typed
    est = d1.parse_question({"type": "number", "instructions": "How many?", "range": [0, 10], "step": 1})
    assert est.kind == "estimate" and est.grid.size == 11 and est.typed
    assert d1.parse_question({"type": "number", "instructions": "Price?", "range": [0, 1000]}).grid.size == 128
    assert d1.parse_question({"type": "boxes", "instructions": "Every cup.", "max": 4}).blocks == 4
    assert d1.parse_question({"type": "boxes", "instructions": "Every cup."}).blocks == d1.BOX_BLOCKS
    for bad in ({"type": "maybe", "instructions": "?"}, {"type": "noul", "instructions": " "},
                {"type": "choice", "instructions": "?", "criteria": ["a", "b"]},
                {"type": "score", "instructions": "?", "criteria": ["only"]},
                {"type": "noul", "instructions": "?", "multiple": True},
                {"type": "number", "instructions": "?", "range": [5, 1]},
                {"type": "number", "instructions": "?", "range": [0, 10], "step": 3},
                {"type": "text", "instructions": "?", "step": 1},
                {"type": "boxes", "instructions": "?", "max": 99}, "not a dict"):
        with pytest.raises(d1.DecisionError):
            d1.parse_question(bad)


def test_a_grid_reads_its_quantiles_where_the_mass_first_reaches_them():
    g = d1.Grid(0.0, 4.0, 5)
    assert g.values == [0.0, 1.0, 2.0, 3.0, 4.0] and g.step == 1.0
    r = g.read([0.05, 0.06, 0.5, 0.35, 0.04])
    assert r["p10"] == 1.0 and r["median"] == 2.0 and r["p90"] == 3.0
    assert r["mean"] == pytest.approx(0.06 + 1.0 + 1.05 + 0.16)
    assert g.read([1, 0, 0, 0, 0], level=lambda q: 0.99)["p90"] == 0.0


def test_option_codes_are_letters_then_pairs():
    assert d1.option_codes(["a", "B"]) == ["a", "B"]  # their own letters
    assert d1.option_codes(["billing", "shipping"]) == ["A", "B"]
    codes = d1.option_codes([f"o{i}" for i in range(30)])
    assert codes[25] == "Z" and codes[26:28] == ["AA", "AB"]
    assert d1.option_codes([f"o{i}" for i in range(30)], scheme=1)[29] == "29"


def test_the_calibration_maps_through_its_knots_and_back():
    cal = d1.Calibration(1.5, {"noul": 2.0}, {"found:text": [[0.1, 0.0], [0.5, 0.4], [0.9, 1.0]]})
    assert cal.through("found:text", 0.05) == 0.0 and cal.through("found:text", 0.95) == 1.0
    assert cal.through("found:text", 0.3) == pytest.approx(0.2)
    assert cal.through("missing", 0.3) == 0.3
    assert cal.level("found:text", 0.2) == pytest.approx(0.3)
    noul = d1.parse_question({"type": "noul", "instructions": "?"})
    choice = d1.parse_question({"type": "choice", "instructions": "?", "criteria": {"a": "", "b": ""}})
    assert cal.temperature(noul) == 2.0 and cal.temperature(choice) == 1.5
    p = d1.softmax([1.0, 0.0], 2.0)
    assert p[0] == pytest.approx(1 / (1 + np.exp(-0.5)))


def test_a_span_is_the_best_start_and_end_within_its_cap():
    T = 8
    logits = np.full((2, T), -10.0)
    logits[0, 3], logits[1, 5] = 5.0, 5.0
    (first, last), found = d1.best_span(logits, cap=4)
    assert (first, last) == (3, 5) and found > 0.99
    (first, last), _ = d1.best_span(logits, cap=2)  # the end out of reach: the best within two tokens
    assert first <= last <= first + 1
    logits[0, 0] = 20.0  # most of the start's mass on position 0: nothing
    assert d1.best_span(logits, cap=4) == ((0, 0), pytest.approx(0.0, abs=1e-6))


def test_state_spans_trim_and_unescape_inside_a_json_string():
    text = '{\n  "note": "a \\"quoted\\" word",\n  "n": 5\n}'
    strings = d1.json_strings(text)
    assert [p for _, _, p in strings] == ["/note"]
    s, e, _ = strings[0]
    spans = d1.StateSpans(text, (None, (s - 1, s + 3), (s + 3, e + 1)), tuple(strings))
    got = spans.read(1, 2)
    assert got["text"] == 'a "quoted" word' and got["path"] == "/note"
    assert spans.read(0, 0) == {"text": None, "span": None}
    assert list(spans.mask) == [True, True, True]


@pytest.mark.parametrize("written,context,value", [
    ("1 234,50 EUR", "", 1234.5),
    ("$518.40", "", 518.4),
    ("205,75 EUR", "Total 1 234,50 EUR", 205.75),
    ("1,250", "", None),                       # a group or a decimal: unsettled
    ("1,250", "Unit price 3.50 USD", 1250),   # the document's decimals are points
    ("12%", "", 12),
    ("(40)", "", -40),
    ("3.4 million", "", 3400000),
    ("12k", "", None),                         # a magnitude only beside money or a count
    ("12k", "revenue", 12000),
    ("¥3,390", "", 3390),
    ("abc", "", None),
])
def test_written_numbers_are_read_strictly(written, context, value):
    assert d1.parse_number(written, context) == value


def test_units_are_the_written_ones():
    assert d1.written_unit("12%") == "%" and d1.written_unit("$5") == "$" and d1.written_unit("5 EUR") == "EUR"
    assert d1.written_unit("5") is None


@pytest.mark.parametrize("written,context,value", [
    ("2026-04-03", "", "2026-04-03"),
    ("03/04/2026", "Pay before 03/04/2026 (day/month/year)", "2026-04-03"),
    ("03/04/2026", "", None),                       # day or month first: unsettled
    ("13/04/2026", "", "2026-04-13"),
    ("April 11, 2026", "", "2026-04-11"),
    ("22 July 2026", "", "2026-07-22"),
    ("Tuesday, 20 Oct 2026", "", "2026-10-20"),
    ("2026年6月7日", "", "2026-06-07"),
    ("2026年6月7日前", "", None),                  # more than the date
    ("05/06/26", "", None),                         # a century is never invented
    ("2026-04-03T09:30", "", "2026-04-03T09:30:00"),
])
def test_written_dates_are_read_strictly(written, context, value):
    assert d1.parse_date(written, context)[0] == value


def test_a_box_is_its_edges_medians_and_a_boxes_answer_keeps_presence_falling():
    def peaked(at, n=1000):
        p = np.full(n, 1e-6)
        p[at] = 1.0
        return list(p / p.sum())
    probs = [[0.9, 0.1], peaked(100), peaked(400), peaked(200), peaked(600)]
    cal = d1.Calibration()
    q = d1.parse_question({"type": "box", "instructions": "Where?"})
    a = d1.answer(q, probs, cal)
    assert a["box"] == {"top": pytest.approx(0.1), "bottom": pytest.approx(0.4), "left": pytest.approx(0.2),
                        "right": pytest.approx(0.6)}
    assert a["found"] == 0.9 and a["confidence"] == pytest.approx(1.0)
    assert d1.answer(q, [[0.2, 0.8]] + probs[1:], cal)["box"] is None
    many = d1.parse_question({"type": "boxes", "instructions": "Every one.", "max": 3})
    blocks = [[0.9, 0.1], peaked(100), peaked(400), peaked(600), peaked(800),
              [0.95, 0.05], peaked(100), peaked(400), peaked(100), peaked(300),
              [0.3, 0.7], peaked(1), peaked(2), peaked(3), peaked(4)]
    out = d1.answer(many, blocks, cal)
    assert out["count"] == 2 and out["presence"] == [0.9, 0.9, 0.3] and not out["at_least"]
    assert [b["box"]["left"] for b in out["boxes"]] == [pytest.approx(0.1), pytest.approx(0.6)]  # reading order
    crossed = d1._rectangle([0.5, 0.3, 0.2, 0.2], d1.THOUSANDTHS)  # crossed edges: one bin about their middle
    assert crossed["top"] < crossed["bottom"] and crossed["left"] < crossed["right"]


def test_answers_take_d1_s_shapes():
    cal = d1.Calibration()
    choice = d1.parse_question({"type": "choice", "instructions": "?", "criteria": {"x": "", "y": ""}})
    assert d1.answer(choice, [0.3, 0.7], cal) == {"type": "choice", "choice": "y", "confidence": 0.7,
                                                  "probabilities": {"x": 0.3, "y": 0.7}}
    score = d1.parse_question({"type": "score", "instructions": "?", "criteria": ["lo", "mid", "hi"]})
    a = d1.answer(score, [0.2, 0.25, 0.55], cal)
    assert a["score"] == 2.0 and a["legend"] == {"0": "lo", "1": "mid", "2": "hi"}
    assert d1.answer(score, [0.2, 0.25, 0.55], cal, score_readout="mean")["score"] == pytest.approx(1.35)
    many = d1.parse_question({"type": "choice", "instructions": "?", "criteria": {"x": "", "y": ""}, "multiple": True})
    assert d1.answer(many, [0.8, 0.1], cal)["choices"] == ["x"]
    num = d1.parse_question({"type": "number", "instructions": "Total?"})
    a = d1.answer(num, {"text": "$518.40", "span": [6, 13], "found": 0.99}, cal, "Total $518.40")
    assert a["number"] == 518.4 and a["unit"] == "$" and a["text"] == "$518.40"
    assert d1.answer(num, {"text": None, "span": None, "found": 0.2}, cal)["number"] is None
    est = d1.parse_question({"type": "number", "instructions": "How many?", "range": [0, 4], "step": 1})
    assert d1.answer(est, [0.0, 0.1, 0.6, 0.3, 0.0], cal) == {"type": "number", "number": 2.0, "interval": [1.0, 3.0],
                                                             "unit": None}


class _Added:
    def __init__(self, content):
        self.content = content


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class _ByteLevelTokens:
    """A tokenizer as tokenizers 1.0 gives one (an encoding with ids and no offsets), over a
    byte-level vocabulary: "Hi", the space, 世's first two bytes, its last one with all of 界, and
    an added token."""
    vocab = {0: "Hi", 1: "Ġ", 2: "ä¸", 3: "ĸçķĮ"}
    added_tokens = {9: _Added("<|im_end|>")}

    def encode(self, text, add_special_tokens=False):
        assert text == "Hi 世界<|im_end|>" and not add_special_tokens
        return _Encoding([0, 1, 2, 3, 9])

    def id_to_token(self, i):
        return self.vocab.get(i)


def test_without_the_tokenizer_s_offsets_each_token_s_span_comes_from_its_bytes():
    # the spans tokenizers 0.x gave: from a token's first byte's character to its last byte's,
    # so the two tokens that 世's bytes are split between both cover it
    t = d1._Tokens(_ByteLevelTokens(), [])
    ids, offsets = t.with_offsets("Hi 世界<|im_end|>")
    assert ids == [0, 1, 2, 3, 9]
    assert offsets == [(0, 2), (2, 3), (3, 4), (3, 5), (5, 15)]
    assert t.token_bytes(2) + t.token_bytes(3) == "世界".encode("utf-8")
    with pytest.raises(ValueError, match="not the next bytes"):
        t.offsets("Ho 世界<|im_end|>", ids)


def test_the_tokenizer_s_own_offsets_are_taken_as_they_are():
    class WithOffsets(_ByteLevelTokens):
        def encode(self, text, add_special_tokens=False):
            e = _Encoding([0, 1, 2, 3, 9])
            e.offsets = [(0, 2), (2, 3), (3, 4), (3, 5), (5, 15)]
            return e
    assert d1._Tokens(WithOffsets(), []).with_offsets("Hi 世界<|im_end|>")[1] == [(0, 2), (2, 3), (3, 4), (3, 5), (5, 15)]

"""Unit tests for model_zoo/grounding_dino/export_onnx.py, the conversion host
side of the GroundingDINO / MM-Grounding-DINO exporter.

These cover the pure functions (caption merging, token spans, the contrastive
head's math, the prompt sidecar) and the family/module selection, so the export
design is pinned without downloading a checkpoint or running the board. They
need torch (and transformers for the family/module selection); on a CI host
without them the whole module is skipped.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_EXPORT_PATH = Path(__file__).resolve().parents[1] / "model_zoo" / "grounding_dino" / "export_onnx.py"
_spec = importlib.util.spec_from_file_location("export_grounding_dino", _EXPORT_PATH)
assert _spec and _spec.loader, _EXPORT_PATH
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


# ---------------------------------------------------------------------------
# merge_labels / validate_labels
# ---------------------------------------------------------------------------

def test_merge_labels_joins_lowercases_and_terminates():
    assert export.merge_labels(["person", "bus"]) == "person. bus."
    assert export.merge_labels([" Person ", "BUS"]) == "person. bus."
    assert export.merge_labels(["car"]) == "car."


def test_validate_labels_cleans_and_keeps_non_empty():
    assert export.validate_labels([" person ", "", "bus"]) == ["person", "bus"]
    assert export.validate_labels(["person", "bus"]) == ["person", "bus"]


@pytest.mark.parametrize("labels", [[], [""], ["   "]])
def test_validate_labels_requires_a_phrase(labels):
    with pytest.raises(SystemExit):
        export.validate_labels(labels)


@pytest.mark.parametrize("bad", ["a.b", "a?b", "a.b.c", "what?"])
def test_validate_labels_rejects_punctuation_separators(bad):
    with pytest.raises(SystemExit):
        export.validate_labels([bad])


@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "line1\nline2"])
def test_validate_labels_rejects_line_breaks(bad):
    with pytest.raises(SystemExit):
        export.validate_labels([bad])


# ---------------------------------------------------------------------------
# phrase_spans
# ---------------------------------------------------------------------------

# [CLS] person . bus . [SEP]
def test_phrase_spans_basic():
    ids = [101, 2711, 1012, 3902, 1012, 102]
    assert export.phrase_spans(ids, ["person", "bus"]) == [(1, 2), (3, 4)]


def test_phrase_spans_question_delimiter():
    # BERT tokenizes '?' to 1029 (SPECIAL_TOKENS) which also splits phrases.
    ids = [101, 2711, 1029, 3902, 1012, 102]
    assert export.phrase_spans(ids, ["person", "bus"]) == [(1, 2), (3, 4)]


def test_phrase_spans_trailing_phrase_without_dot():
    # A caption that never gets a closing '.' still closes at end of tokens.
    ids = [101, 2711, 3902, 102]
    assert export.phrase_spans(ids, ["person bus"]) == [(1, 3)]


def test_phrase_spans_multitoken_phrase():
    ids = [101, 2711, 3902, 1012, 102]
    assert export.phrase_spans(ids, ["person bus"]) == [(1, 3)]


@pytest.mark.parametrize("ids,labels", [
    ([2711, 1012, 3902, 102], ["person", "bus"]),      # no [CLS]
    ([101, 2711, 1012, 1012, 3902, 102], ["person", "bus"]),  # empty phrase
    ([101, 2711, 1012, 102], ["person", "bus"]),       # wrong label count
])
def test_phrase_spans_errors(ids, labels):
    with pytest.raises(ValueError):
        export.phrase_spans(ids, labels)


# ---------------------------------------------------------------------------
# contrastive_logits: the one math difference between the two families
# ---------------------------------------------------------------------------

def _logits(shapes=(2, 4), tokens=5, dtype=torch.float32):
    rng = torch.Generator().manual_seed(7)
    vision = torch.randn(1, shapes[0], shapes[1], generator=rng, dtype=dtype)
    text = torch.randn(1, tokens, shapes[1], generator=rng, dtype=dtype)
    return vision, text


def test_contrastive_logits_plain_match():
    vision, text = _logits()
    mask = torch.ones(1, text.shape[1], dtype=torch.bool)
    out = export.contrastive_logits(vision, text, mask, max_len=text.shape[1])
    want = vision @ text.transpose(-1, -2)
    assert torch.allclose(out, want, atol=1e-6), (out, want)


def test_contrastive_logits_applies_scale_and_bias_like_mm():
    vision, text = _logits()
    mask = torch.ones(1, text.shape[1], dtype=torch.bool)
    d = text.shape[-1]
    scale = d ** -0.5
    bias = torch.tensor(0.37)
    out = export.contrastive_logits(vision, text, mask, max_len=text.shape[1], scale=scale, bias=bias)
    want = (vision @ text.transpose(-1, -2)) * scale + bias
    assert torch.allclose(out, want, atol=1e-6), (out, want)


def test_contrastive_logits_masks_padded_tokens_with_floor():
    vision, text = _logits(tokens=3)
    # token 2 is padded (mask False): must become -1e4, not -inf.
    mask = torch.tensor([[True, True, False]], dtype=torch.bool)
    out = export.contrastive_logits(vision, text, mask, max_len=3)
    assert out[..., 2].abs().max() == pytest.approx(1e4, rel=1e-4)
    assert torch.isfinite(out).all()


def test_contrastive_logits_pads_token_axis_to_max_len_with_floor():
    vision, text = _logits(tokens=3)
    mask = torch.ones(1, 3, dtype=torch.bool)
    out = export.contrastive_logits(vision, text, mask, max_len=8)
    assert out.shape == (1, vision.shape[1], 8)
    assert out[..., 3:].abs().max() == pytest.approx(1e4, rel=1e-4)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# family / module selection
# ---------------------------------------------------------------------------

def test_hf_modeling_module_grounding_dino():
    hf = export.hf_modeling_module("grounding-dino")
    assert hasattr(hf, "GroundingDinoModel")


def test_hf_modeling_module_rejects_unknown():
    with pytest.raises(ValueError):
        export.hf_modeling_module("some-other-model")


def test_hf_modeling_module_mm_only_when_transformers_has_it():
    pytest.importorskip("transformers")
    # The MM family was added to transformers at 4.55; an older conversion env
    # cannot export the MM family, so that path is skipped rather than failed.
    try:
        hf = export.hf_modeling_module("mm-grounding-dino")
    except ModuleNotFoundError:
        pytest.skip("transformers lacks mm_grounding_dino (needs >= 4.55)")
    assert hasattr(hf, "MMGroundingDinoModel")


# ---------------------------------------------------------------------------
# prompt sidecar: headers + digest round-trip
# ---------------------------------------------------------------------------

def test_prompt_digest_matches_reference():
    # The digest is FNV-1a over the canonical "<begin> <end> <label>\n" lines.
    assert export.prompt_digest(["person", "bus"], [(1, 2), (3, 4)]) == 0x7D1545FB2D234E92


def test_prompt_digest_is_order_and_content_sensitive():
    assert export.prompt_digest(["bus", "person"], [(1, 2), (3, 4)]) != export.prompt_digest(["person", "bus"], [(1, 2), (3, 4)])
    assert export.prompt_digest(["person", "car"], [(1, 2), (3, 4)]) != export.prompt_digest(["person", "bus"], [(1, 2), (3, 4)])


def test_write_prompt_sidecar_includes_tokens_and_digest(tmp_path):
    p = tmp_path / "model.prompt.txt"
    export.write_prompt_sidecar(str(p), ["person", "bus"], [(1, 2), (3, 4)], tokens=6)
    text = p.read_text(encoding="utf-8")
    assert "# tokens: 6\n" in text
    assert f"# digest: 0x{0x7D1545FB2D234E92:016x}\n" in text
    assert "1 2 person\n3 4 bus\n" in text


def test_write_prompt_sidecar_omits_tokens_when_zero(tmp_path):
    p = tmp_path / "model.prompt.txt"
    export.write_prompt_sidecar(str(p), ["person"], [(1, 2)], tokens=0)
    text = p.read_text(encoding="utf-8")
    assert "# tokens:" not in text
    assert text.endswith("1 2 person\n")

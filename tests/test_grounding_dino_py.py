"""GroundingDINO through the compiled module: GroundingDinoPrompt and
decode_grounding_dino against the same numpy oracle the C++ driver test uses.
"""
import numpy as np
import pytest

from test_grounding_dino import ref_decode

rcdl = pytest.importorskip("rcdl")

pytestmark = pytest.mark.skipif(not hasattr(rcdl, "decode_grounding_dino"),
                                reason="compiled rcdl module without GroundingDINO")


def _same(got, want, tol=1e-5):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.class_id == w["class_id"]
        assert g.score == pytest.approx(w["score"], abs=tol)
        np.testing.assert_allclose([g.x1, g.y1, g.x2, g.y2], w["box"], atol=1e-3)


def test_prompt_from_list_and_file(tmp_path):
    p = rcdl.GroundingDinoPrompt.from_list(["person", "traffic light"], [(1, 2), (3, 5)])
    assert len(p) == 2 and p.labels == ["person", "traffic light"]
    assert p.spans == [(1, 2), (3, 5)]
    assert p.label(1) == "traffic light" and p.label(-1) == "?" and p.label(9) == "?"
    assert p[0] == "person" and p[-1] == "traffic light"
    with pytest.raises(IndexError):
        p[2]
    assert "GroundingDinoPrompt" in repr(p)

    f = tmp_path / "model.prompt.txt"
    f.write_text("# comment\n\n 2 3 person  \n 5 7  traffic light \n", encoding="utf-8")
    q = rcdl.GroundingDinoPrompt.from_file(str(f))
    assert list(q.labels) == ["person", "traffic light"]
    assert list(q.spans) == [(2, 3), (5, 7)]

    with pytest.raises(Exception):
        rcdl.GroundingDinoPrompt.from_file(str(tmp_path / "missing.txt"))
    with pytest.raises(Exception):
        rcdl.GroundingDinoPrompt.from_list(["a"], [(1, 2), (3, 4)])


def test_decode_matches_numpy():
    rng = np.random.default_rng(5)
    Q, L, W, H = 10, 16, 810.0, 1080.0
    boxes = rng.uniform(0.1, 0.9, (Q, 4)).astype(np.float32)[None]
    logits = rng.normal(-5, 2, (Q, L)).astype(np.float32)[None]
    logits[0, 1, 2:4] = 4.0
    logits[0, 4, 6] = 2.0
    spans, labels = [(2, 4), (6, 9)], ["person", "bus"]
    prompt = rcdl.GroundingDinoPrompt.from_list(labels, spans)
    got = rcdl.decode_grounding_dino(boxes, logits, prompt, W, H)
    want = ref_decode(boxes[0], logits[0], spans, labels, W, H)
    assert len(want) >= 2
    _same(got, want)

    # thresholds and apply_sigmoid go through unchanged
    got = rcdl.decode_grounding_dino(boxes, logits, prompt, W, H, box_thresh=0.6, text_thresh=0.5, max_dets=1)
    want = ref_decode(boxes[0], logits[0], spans, labels, W, H, 0.6, 0.5, 1)
    _same(got, want)
    probs = rng.uniform(0, 1, (Q, L)).astype(np.float32)[None]
    got = rcdl.decode_grounding_dino(boxes, probs, prompt, W, H, apply_sigmoid=False)
    want = ref_decode(boxes[0], probs[0], spans, labels, W, H, apply_sigmoid=False)
    _same(got, want)


def test_decode_rejects_mismatched_shapes():
    prompt = rcdl.GroundingDinoPrompt.from_list(["a"], [(0, 1)])
    boxes = np.zeros((1, 2, 4), np.float32)
    logits = np.zeros((1, 3, 5), np.float32)
    with pytest.raises(ValueError):
        rcdl.decode_grounding_dino(boxes, logits, prompt, 100, 100)
    with pytest.raises(ValueError):
        rcdl.decode_grounding_dino(np.zeros((1, 2, 3), np.float32), logits[:, :2], prompt, 100, 100)

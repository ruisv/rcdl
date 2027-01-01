"""On-board MM-Grounding-DINO test: the tiny build (openmmlab-community,
mm_grounding_dino_tiny_o365v1_goldg_v3det) with the prompt "person . bus ."
baked in, on bus.jpg, against its float model's detections
(data/grounding_dino/mm_gd_tiny_person_bus_bus_ref.npz), each through
GroundingDinoDetector.

Build the model from model_zoo/grounding_dino/export_onnx.py --model
openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det and compile it to
`mm_gd_tiny_person_bus_fp16.rnpu` (model_zoo/grounding_dino/README.md);
`RCDL_MM_GROUNDING_DINO_MODEL` overrides the path. Skips when the build is
missing.

    PYTHONPATH=build:python pytest -s tests/test_mm_grounding_dino_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.environ.get("RCDL_MM_GROUNDING_DINO_MODEL",
                        os.path.join(_MODELS, "mm_gd_tiny_person_bus_fp16.rnpu"))
_IMG = os.path.join(_REPO, "data", "images", "bus.jpg")
_REF = os.path.join(_REPO, "data", "grounding_dino", "mm_gd_tiny_person_bus_bus_ref.npz")
_MULTI_REF = os.path.join(_REPO, "data", "grounding_dino", "mm_gd_tiny_person_bus_multi_ref.npz")

model = pytest.mark.skipif(not (os.path.exists(_MODEL) and hasattr(rcdl, "GroundingDinoDetector")),
                           reason="MM-Grounding-DINO build or binding missing")

_PROMPT = None


def prompt():
    # The exporter's sidecar for "person . bus .": [CLS] person . bus . [SEP]
    # — the same bert-base-uncased tokenizer both families use.
    global _PROMPT
    if _PROMPT is None:
        _PROMPT = rcdl.GroundingDinoPrompt.from_list(["person", "bus"], [(1, 2), (3, 4)])
    return _PROMPT


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u


@model
def test_geometry():
    det = rcdl.Engine(_MODEL).grounding_dino_detector(prompt())
    assert (det.num_queries, det.num_tokens) == (900, 256)
    assert list(det.prompt.labels) == ["person", "bus"]
    assert list(det.prompt.spans) == [(1, 2), (3, 4)]


@model
def test_matches_the_float_model():
    img = cv2.imread(_IMG)
    det = rcdl.Engine(_MODEL).grounding_dino_detector(prompt(), backend="cpu")
    got = rcdl.detect_grounding_dino(det, img)
    ref = np.load(_REF)["dets"]
    assert len(got) == len(ref) == 5
    for r in ref:
        best = max((d for d in got if d.class_id == int(r[5])),
                   key=lambda d: _iou((d.x1, d.y1, d.x2, d.y2), r[:4]))
        assert _iou((best.x1, best.y1, best.x2, best.y2), r[:4]) > 0.97
        assert best.score == pytest.approx(float(r[4]), abs=0.03)
        # the model stretches bus.jpg onto 800 x 800, so the boxes are in
        # bus.jpg's pixels (810 x 1080) here
        assert 0 <= best.x1 < best.x2 <= img.shape[1] and 0 <= best.y1 < best.y2 <= img.shape[0]
    names = [det.prompt.label(d.class_id) for d in got]
    assert names.count("person") == 4 and names.count("bus") == 1


@model
def test_all_three_cores_give_the_same():
    """Three NPU cores through the same model: the same detections as one
    core, to within fp16 rounding. Matched by IoU, not by order."""
    img = cv2.imread(_IMG)
    p = prompt()
    one = rcdl.detect_grounding_dino(rcdl.Engine(_MODEL).grounding_dino_detector(p, backend="cpu"), img)
    three = rcdl.detect_grounding_dino(
        rcdl.Engine(_MODEL, core=rcdl.NpuCore.ALL).grounding_dino_detector(p, backend="cpu"), img)
    assert len(one) == len(three)
    assert sorted(d.class_id for d in one) == sorted(d.class_id for d in three)
    for a in one:
        b = max((d for d in three if d.class_id == a.class_id),
                key=lambda d: _iou((a.x1, a.y1, a.x2, a.y2), (d.x1, d.y1, d.x2, d.y2)))
        assert _iou((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2)) > 0.999
        assert a.score == pytest.approx(b.score, abs=0.005)


@model
def test_zidane_and_bird_expectations():
    """The other two images of the three-image reference set, checked box by box.

    zidane.jpg has two persons and bird.jpg one. The checked-in float references
    are raw outputs, so decode them with the same rule as the task here: every
    kept (query, phrase) must have a board counterpart of the same class, the
    same count, score within 0.05 and IoU >= 0.97. In particular this catches a
    query swap that keeps the top score but moves the box.
    """
    ref = np.load(_MULTI_REF)
    det = rcdl.Engine(_MODEL).grounding_dino_detector(prompt(), backend="cpu")
    for image, refname in (("bird.jpg", 1), ("zidane.jpg", 2)):
        img = cv2.imread(os.path.join(_REPO, "data", "images", image))
        assert img is not None, image
        h, w = img.shape[:2]
        got = rcdl.detect_grounding_dino(det, img)
        names = [det.prompt.label(d.class_id) for d in got]
        assert names.count("bus") == 0, (image, names)
        logits = ref[f"out0_{refname}"][0]
        boxes = ref[f"out1_{refname}"][0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        want = []
        for phrase, (begin, end) in enumerate(([1, 2], [3, 4])):
            scores = probs[:, begin:end].max(axis=1)
            for query in np.nonzero(scores >= 0.35)[0]:
                cx, cy, bw, bh = boxes[query] * [w, h, w, h]
                want.append((phrase, float(scores[query]),
                             max(0.0, float(cx - bw / 2)), max(0.0, float(cy - bh / 2)),
                             min(float(w), float(cx + bw / 2)), min(float(h), float(cy + bh / 2))))
        assert len(got) == len(want), (image, names, want)
        assert all(d.score >= 0.35 and d.class_id in (0, 1) for d in got), image
        for phrase, score, x1, y1, x2, y2 in want:
            best = max((d for d in got if d.class_id == phrase),
                       key=lambda d: _iou((d.x1, d.y1, d.x2, d.y2), (x1, y1, x2, y2)), default=None)
            assert best is not None, (image, phrase)
            assert _iou((best.x1, best.y1, best.x2, best.y2), (x1, y1, x2, y2)) > 0.97, (image, best)
            assert best.score == pytest.approx(score, abs=0.05), (image, best)
        # every box lies inside the frame the model stretched onto 800 x 800
        for d in got:
            assert 0 <= d.x1 < d.x2 <= w and 0 <= d.y1 < d.y2 <= h, image


@model
def test_prompt_sidecar_beside_the_model():
    """`engine.grounding_dino_detector()` with no argument finds the sidecar
    the exporter writes (`<model>.prompt.txt`)."""
    sidecar = os.path.splitext(_MODEL)[0] + ".prompt.txt"
    if not os.path.exists(sidecar):
        pytest.skip(f"no prompt sidecar beside {_MODEL}")
    det = rcdl.Engine(_MODEL).grounding_dino_detector()
    assert list(det.prompt.labels) == ["person", "bus"]

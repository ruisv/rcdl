"""On-board DETR tests: RF-DETR Nano and D-FINE Nano on bus.jpg, and
PP-DocLayout_plus-L on a rendered document page (fp16, open NPU backend),
through DetrDetector, each against its float ONNX model's detections for the
same stretched image (data/detr/*_bus_ref.npz:
OpenCV's bilinear resize to the model input, which is what RCDL's CPU resize
does).

    PYTHONPATH=build:python pytest -s tests/test_detr_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "rfdetr_nano_384_fp16.rnpu")
_DFINE = os.path.join(_MODELS, "dfine_n_640_fp16.rnpu")
_LAYOUT = os.path.join(_MODELS, "pp_doclayout_plus_l_800_fp16.rnpu")
_IMG = os.path.join(_REPO, "data", "images", "bus.jpg")

rfdetr = pytest.mark.skipif(not os.path.exists(_MODEL), reason="RF-DETR build missing")
dfine = pytest.mark.skipif(not os.path.exists(_DFINE), reason="D-FINE build missing")
layout = pytest.mark.skipif(not os.path.exists(_LAYOUT), reason="PP-DocLayout build missing")


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u


def _matches(got, ref):
    print("  ", [(rcdl.coco_class_name(d.class_id), round(d.score, 3)) for d in got])
    assert len(got) == len(ref)
    for r in ref:
        best = max(got, key=lambda d: _iou((d.x1, d.y1, d.x2, d.y2), r[:4]) if d.class_id == int(r[5]) else -1)
        assert best.class_id == int(r[5])
        assert _iou((best.x1, best.y1, best.x2, best.y2), r[:4]) > 0.98
        assert best.score == pytest.approx(float(r[4]), abs=0.02)


@pytest.fixture(scope="module")
def engine():
    return rcdl.Engine(_MODEL)


@rfdetr
def test_geometry(engine):
    d = engine.detr_detector()
    assert (d.num_queries, d.num_classes) == (300, 91)


@rfdetr
def test_matches_the_float_model(engine):
    got = rcdl.detect_detr(engine.detr_detector(backend="cpu"), cv2.imread(_IMG))
    _matches(got, np.load(os.path.join(_REPO, "data", "detr", "rfdetr_nano_bus_ref.npz"))["dets"])


@rfdetr
def test_all_three_cores_give_the_same(engine):
    """One submission per step on the three cores (with a barrier between
    steps): the same detections as one core."""
    img = cv2.imread(_IMG)
    one = rcdl.detect_detr(engine.detr_detector(backend="cpu"), img)
    three = rcdl.detect_detr(rcdl.Engine(_MODEL, core=rcdl.NpuCore.ALL).detr_detector(backend="cpu"), img)
    assert [(d.class_id, d.score, d.x1, d.y2) for d in one] == [(d.class_id, d.score, d.x1, d.y2) for d in three]


@dfine
def test_dfine_matches_the_float_model():
    """D-FINE's 80 classes are already the contiguous indices: no COCO id map."""
    det = rcdl.Engine(_DFINE).detr_detector(backend="cpu", coco_category_ids=False)
    assert (det.num_queries, det.num_classes) == (300, 80)
    _matches(rcdl.detect_detr(det, cv2.imread(_IMG)), np.load(os.path.join(_REPO, "data", "detr", "dfine_n_bus_ref.npz"))["dets"])


@layout
def test_document_layout_matches_the_float_model():
    """PP-DocLayout_plus-L (RT-DETR-L, 20 layout classes), cut before
    PaddleDetection's post-processing: titles, text, an image, a formula."""
    det = rcdl.Engine(_LAYOUT).detr_detector(backend="cpu", coco_category_ids=False)
    assert (det.num_queries, det.num_classes) == (300, 20)
    names = open(os.path.join(_REPO, "data", "pp_doclayout_plus_l_labels.txt")).read().split()
    got = rcdl.detect_detr(det, cv2.imread(os.path.join(_REPO, "data", "images", "doc_page.jpg")))
    _matches(got, np.load(os.path.join(_REPO, "data", "detr", "pp_doclayout_plus_l_page_ref.npz"))["dets"])
    assert {"paragraph_title", "text", "image", "formula"} <= {names[d.class_id] for d in got}


@rfdetr
def test_rga_and_a_video_frame_size(engine):
    img = cv2.resize(cv2.imread(_IMG), (800, 1072))  # (RGA: 16-aligned)
    got = rcdl.detect_detr(engine.detr_detector(), img)
    names = sorted(rcdl.coco_class_name(d.class_id) for d in got)
    assert names.count("person") >= 4 and "bus" in names
    assert all(0 <= d.x1 < d.x2 <= 800 and 0 <= d.y1 < d.y2 <= 1072 for d in got)

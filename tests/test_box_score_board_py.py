"""On-board test of a dense head decoded in the graph: PP-DocLayout-S
(PicoDet-S, 23 layout classes, fp16, open NPU backend) through
BoxScoreDetector on a rendered document page, against the float ONNX
model's detections for the same stretched image
(data/detr/pp_doclayout_s_page_ref.npz: OpenCV's bilinear resize to 480 x
480, the export's own NMS IoU 0.6).

    PYTHONPATH=build:python pytest -s tests/test_box_score_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "pp_doclayout_s_480_fp16.rnpu")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="PP-DocLayout-S build missing")


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u


def test_document_layout_matches_the_float_model():
    det = rcdl.Engine(_MODEL).box_score_detector(backend="cpu")
    assert (det.num_boxes, det.num_classes) == (4789, 23)
    names = open(os.path.join(_REPO, "data", "pp_doclayout_s_labels.txt")).read().split()
    got = rcdl.detect_boxes(det, cv2.imread(os.path.join(_REPO, "data", "images", "doc_page.jpg")))
    ref = np.load(os.path.join(_REPO, "data", "detr", "pp_doclayout_s_page_ref.npz"))["dets"]
    print("  ", [(names[d.class_id], round(d.score, 3)) for d in got])
    assert len(got) == len(ref)
    for r in ref:
        best = max(got, key=lambda d: _iou((d.x1, d.y1, d.x2, d.y2), r[:4]) if d.class_id == int(r[5]) else -1)
        assert best.class_id == int(r[5])
        assert _iou((best.x1, best.y1, best.x2, best.y2), r[:4]) > 0.95
        assert best.score == pytest.approx(float(r[4]), abs=0.02)
    assert {"paragraph_title", "text", "image"} <= {names[d.class_id] for d in got}

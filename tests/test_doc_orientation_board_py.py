"""On-board document orientation test: PP-LCNet_x1_0_doc_ori (fp16, open
NPU backend, softmax in the graph) through the plain Classifier on a page
turned 0, 90 clockwise, 180 and 90 counter-clockwise, against the float
model on the same centre crops (data/doc_ori: RCDL's crop box, OpenCV's
bilinear resize). Class k is a page turned k x 90 degrees clockwise.

    PYTHONPATH=build:python pytest -s tests/test_doc_orientation_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "pp_lcnet_doc_ori_224_fp16.rnpu")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="document orientation build missing")


def test_a_turned_page_and_the_float_model():
    cls = rcdl.Engine(_MODEL).classifier(apply_softmax=False, top_k=4, backend="cpu")
    ref = np.load(os.path.join(_REPO, "data", "doc_ori", "pp_lcnet_doc_ori_page_ref.npz"))["probs"]
    page = cv2.imread(os.path.join(_REPO, "data", "images", "doc_page.jpg"))
    turns = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    for k, r in enumerate(turns):
        img = page if r is None else np.ascontiguousarray(cv2.rotate(page, r))
        res = rcdl.classify(cls, img)
        probs = np.zeros(4)
        for c in res:
            probs[c.class_id] = c.score
        print(f"  turned {k * 90} clockwise:", np.round(probs, 4))
        assert res[0].class_id == k and res[0].score > 0.8
        np.testing.assert_allclose(probs, ref[k], atol=0.01)

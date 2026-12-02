"""On-board face liveness test: FaceLiveness (MiniFASNet V2 at 2.7x and V1SE at
4.0x, fp16, open NPU backend) on the two faces RetinaFace finds in
data/images/zidane.jpg.

data/face/minifasnet_ref.npz holds the float ONNX models' probabilities for
those boxes' crops, cut by the same rule and resized by cv2.resize; the NPU
builds, fed by FaceLiveness's own crop and resample, must agree to 0.01.

    PYTHONPATH=build:python pytest -s tests/test_liveness_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_A = os.path.join(_MODELS, "minifasnet_v2_80_fp16.rnpu")
_B = os.path.join(_MODELS, "minifasnet_v1se_80_fp16.rnpu")
_REF = os.path.join(_REPO, "data", "face", "minifasnet_ref.npz")

pytestmark = pytest.mark.skipif(not (os.path.exists(_A) and os.path.exists(_B)), reason="MiniFASNet builds missing")


@pytest.fixture(scope="module")
def liveness():
    return rcdl.FaceLiveness(rcdl.Engine(_A), rcdl.Engine(_B))


def test_matches_the_float_models(liveness):
    img = cv2.imread(os.path.join(_REPO, "data", "images", "zidane.jpg"))
    ref = np.load(_REF)
    for i, box in enumerate(ref["boxes"]):
        pa, pb = rcdl.liveness_probabilities(liveness, img, box)
        print(f"  face {i}: V2 {pa.round(4)} (float {ref['probs_a'][i].round(4)}), "
              f"V1SE {pb.round(4)} (float {ref['probs_b'][i].round(4)})")
        np.testing.assert_allclose(pa, ref["probs_a"][i], atol=0.01)
        np.testing.assert_allclose(pb, ref["probs_b"][i], atol=0.01)
        s = rcdl.liveness_score(liveness, img, box)
        assert s == pytest.approx((pa[1] + pb[1]) / 2, abs=1e-5)


def test_one_model_alone(liveness):
    img = cv2.imread(os.path.join(_REPO, "data", "images", "zidane.jpg"))
    box = np.load(_REF)["boxes"][1]
    one = rcdl.FaceLiveness(rcdl.Engine(_A))
    assert len(rcdl.liveness_probabilities(one, img, box)) == 1
    assert 0.0 <= rcdl.liveness_score(one, img, box) <= 1.0

"""On-board test of LVFace-T (MIT weights, fp16, open NPU backend) through
the FaceRecognizer ArcFace uses: the same five-point alignment and 112 x 112
crop, a 512-wide identity vector.

- Against the float model on two aligned faces (data/face/lvface_t_ref.npz:
  the crops and the float model's unit embeddings).
- Four different people (zidane.jpg, bus.jpg) score low against each other.
- The same face rotated, scaled, dimmed or blurred stays the same identity.

    PYTHONPATH=build:python pytest -s tests/test_lvface_board_py.py
"""
import os

import numpy as np
import pytest

import board_models as bm

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "lvface_t_112_fp16.rnpu")
_DETECTOR = bm.model_path("retinaface_rk3588.rknn")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="LVFace build missing")


@pytest.fixture(scope="module")
def rec():
    return rcdl.Engine(_MODEL).face_recognizer()


def _faces(names=("zidane.jpg", "bus.jpg")):
    if not os.path.exists(_DETECTOR):
        pytest.skip(bm.missing(_DETECTOR))
    det = rcdl.Engine(_DETECTOR).face_detector()
    out = []
    for name in names:
        img = cv2.imread(os.path.join(_REPO, "data", "images", name))
        for i, f in enumerate(rcdl.detect_faces(det, img)):
            out.append((f"{name}#{i}", img, np.array(f.landmarks, np.float32).reshape(5, 2)))
    return out


def test_matches_the_float_model(rec):
    assert rec.dim == 512
    ref = np.load(os.path.join(_REPO, "data", "face", "lvface_t_ref.npz"))
    for crop, want in zip(ref["crops"], ref["embeddings"]):
        v = rec.embed_aligned(np.ascontiguousarray(crop).reshape(-1), 112, 112, "rgb888")
        c = float(v @ want / np.linalg.norm(v))
        print(f"  cosine to the float model {c:.6f}")
        assert c > 0.999


def test_different_people_score_low(rec):
    vecs = {n: rcdl.embed_face(rec, img, lm) for n, img, lm in _faces()}
    assert len(vecs) >= 4
    names = list(vecs)
    worst = max(float(vecs[a] @ vecs[b]) for i, a in enumerate(names) for b in names[i + 1:])
    print(f"  most similar pair of different people: {worst:+.3f}")
    assert worst < 0.35


def test_the_same_face_through_nuisances(rec):
    name, img, lm = _faces(("zidane.jpg",))[0]
    base = rcdl.embed_face(rec, img, lm)
    h, w = img.shape[:2]
    worst = 1.0
    for m in (cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1.0), cv2.getRotationMatrix2D((w / 2, h / 2), 0, 0.85)):
        m = m.astype(np.float32)
        pts = (np.hstack([lm, np.ones((5, 1), np.float32)]) @ m.T).astype(np.float32)
        worst = min(worst, float(base @ rcdl.embed_face(rec, cv2.warpAffine(img, m, (w, h)), pts)))
    for im in (np.clip(img.astype(np.float32) * 0.7, 0, 255).astype(np.uint8), cv2.GaussianBlur(img, (3, 3), 0)):
        worst = min(worst, float(base @ rcdl.embed_face(rec, im, lm)))
    print(f"  same face, worst nuisance: {worst:+.3f}")
    assert worst > 0.85

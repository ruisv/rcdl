"""On-board PE-Core test: Meta's Perception Encoder S16-384 image tower
(Apache-2.0, fp16, open NPU backend) through the plain ImageEmbedder, with
the text table of COCO's 80 names computed by its text tower off the board
("a photo of a <name>.", staged beside the model).

- Against the float model on bus.jpg stretched to 384 x 384 by OpenCV, as
  the ImageEmbedder's CPU path does (data/embedding/pe_core_s16_bus_ref.npz).
- Zero-shot: the frame's best COCO name, with a margin.

    PYTHONPATH=build:python pytest -s tests/test_pe_core_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "pe_core_s16_384_fp16.rnpu")
_TEXT = os.path.join(_MODELS, "pe_core_s16_384_text_coco80.npy")
_LABELS = os.path.join(_MODELS, "pe_core_s16_384_labels.txt")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="PE-Core build missing")


@pytest.fixture(scope="module")
def emb():
    return rcdl.Engine(_MODEL).embedder(backend="cpu")


def _embed(emb, name):
    v = np.asarray(rcdl.embed(emb, cv2.imread(os.path.join(_REPO, "data", "images", name))), np.float32).ravel()
    return v / np.linalg.norm(v)


def test_matches_the_float_model(emb):
    assert emb.dim == 512
    want = np.load(os.path.join(_REPO, "data", "embedding", "pe_core_s16_bus_ref.npz"))["embedding"]
    c = float(_embed(emb, "bus.jpg") @ want)
    print(f"  cosine to the float model {c:.6f}")
    assert c > 0.999


@pytest.mark.skipif(not (os.path.exists(_TEXT) and os.path.exists(_LABELS)), reason="PE-Core text table not staged")
def test_names_what_is_in_the_frame(emb):
    labels = [l.strip() for l in open(_LABELS, encoding="utf-8") if l.strip()]
    T = np.load(_TEXT)
    assert T.shape == (len(labels), 512)
    for name, want in (("bus.jpg", "bus"), ("bird.jpg", "bird"), ("space_shuttle_224.jpg", "airplane")):
        s = T @ _embed(emb, name)
        o = np.argsort(-s)
        print(f"  {name:<24} -> " + ", ".join(f"{labels[i]} {s[i]:+.3f}" for i in o[:3]))
        assert labels[o[0]] == want and s[o[0]] - s[o[1]] > 0.02

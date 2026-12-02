"""On-board audio tagging test: AudioTagger (EfficientAT mn10_as, fp16, open
NPU backend) on AISHELL-1 clip 1, against the float model's probabilities for
the same audio (data/audio_tag/efficientat_ref.npz: rcdl's upsampler, then
EfficientAT's own front end and model).

    PYTHONPATH=build:python pytest -s tests/test_audio_tag_board_py.py
"""
import os
import wave

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "efficientat_mn10_as_1000_fp16.rnpu")
_LABELS = os.path.join(_MODELS, "audioset_labels.csv")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="EfficientAT build missing")


def _clip(k):
    with wave.open(os.path.join(_REPO, "data", "audio", f"aishell1_test_{k}.wav")) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def tagger():
    return rcdl.AudioTagger.from_files(_MODEL, _LABELS if os.path.exists(_LABELS) else None)


def test_geometry(tagger):
    assert tagger.num_classes == 527
    assert tagger.window_seconds == pytest.approx(10.0)
    assert rcdl.Engine(_MODEL).input_format(0) == "NCHW"  # (a 4-D input fed as declared)


def test_matches_the_float_model(tagger):
    p = tagger.probabilities(_clip(1))
    ref = np.load(os.path.join(_REPO, "data", "audio_tag", "efficientat_ref.npz"))["probs"]
    print("  top 5:", tagger.top(_clip(1), 5), " largest difference", float(np.abs(p - ref).max()))
    np.testing.assert_allclose(p, ref, atol=0.01)
    assert int(np.argmax(p)) == 0  # Speech


def test_long_recording_keeps_each_class_best(tagger):
    long = np.concatenate([_clip(k) for k in (1, 2, 3, 4)] * 2)  # about 27 s: several windows
    p = tagger.probabilities(long)
    assert p.shape == (527,) and int(np.argmax(p)) == 0


def test_rates(tagger):
    pcm = _clip(2)
    a = tagger.probabilities(pcm, 16000)
    b = tagger.probabilities(rcdl.upsample2x(pcm), 32000)
    np.testing.assert_allclose(a, b, atol=1e-6)
    with pytest.raises(Exception):
        tagger.probabilities(pcm, 44100)

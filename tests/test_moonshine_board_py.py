"""On-board English speech recognition: Moonshine v2 streaming small (MIT,
fp16, open NPU backend) as its two builds, a 10 s encoder and one decoder
step, through MoonshineAsr on a LibriSpeech utterance (CC BY 4.0). The float
model's own transcript (transformers, the same checkpoint) is the reference,
and the NPU builds reproduce it to the character.

    PYTHONPATH=build:python pytest -s tests/test_moonshine_board_py.py
"""
import os
import wave

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_ENC = os.path.join(_MODELS, "moonshine_s_enc_10s_fp16.rnpu")
_DEC = os.path.join(_MODELS, "moonshine_s_step_l128_fp16.rnpu")
_TOK = os.path.join(_MODELS, "moonshine_s_tokens.json")
_WANT = "Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."

pytestmark = pytest.mark.skipif(not all(os.path.exists(p) for p in (_ENC, _DEC, _TOK)), reason="Moonshine builds missing")


def _clip():
    with wave.open(os.path.join(_REPO, "data", "audio", "librispeech_1272-128104-0000.wav")) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def asr():
    return rcdl.MoonshineAsr.from_files(_ENC, _DEC, _TOK)


def test_geometry(asr):
    assert asr.window_seconds == pytest.approx(10.0) and asr.max_tokens == 128


def test_transcribes_as_the_float_model(asr):
    text = asr.transcribe(_clip())
    print("  ", text)
    assert text == _WANT


def test_a_recording_longer_than_the_window(asr):
    """Twice the utterance with a 3 s pause between, longer than the window:
    the pause reaches into the window's last 2 s, so the window ends in it
    and each window holds one whole sentence."""
    a = _clip()
    x = np.concatenate([a, np.zeros(48000, np.float32), a])
    assert len(a) <= rcdl.quiet_cut(x, 160000) < len(a) + 48000
    text = asr.transcribe(x)
    print("  ", text)
    # (with silence around it the model may write "Mr." for "Mister": either is the sentence)
    assert text.replace("Mr. ", "Mister ") == _WANT + " " + _WANT

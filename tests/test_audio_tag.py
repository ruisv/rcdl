"""Audio tagging's front end without the NPU: the 2x upsampler against its
formula, and the log-mel against EfficientAT's own (its AugmentMelSTFT in eval
mode, on AISHELL-1 clip 1 upsampled here; data/audio_tag/efficientat_ref.npz)."""
import os
import wave

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _clip1():
    with wave.open(os.path.join(_REPO, "data", "audio", "aishell1_test_1.wav")) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def _upsample_reference(x, taps=32):
    half = taps // 2
    d = 2.0 * np.arange(half) + 1.0
    h = np.sin(np.pi * d / 2) / (np.pi * d / 2) * 0.5 * (1 + np.cos(np.pi * d / taps))
    h /= 2 * h.sum()
    xp = np.concatenate([np.zeros(half), x.astype(np.float64), np.zeros(half)])
    out = np.zeros(2 * len(x))
    out[0::2] = x
    for m in range(len(x)):
        left = xp[half + m - np.arange(half)]  # x[m - i]
        right = xp[half + m + 1 + np.arange(half)]  # x[m + 1 + i]
        out[2 * m + 1] = h @ (left + right)
    return out


def test_upsample2x_matches_its_formula():
    x = np.random.default_rng(0).standard_normal(400).astype(np.float32)
    np.testing.assert_allclose(rcdl.upsample2x(x), _upsample_reference(x), atol=1e-5)
    assert rcdl.upsample2x(np.zeros(0, np.float32)).shape == (0,)


def test_upsample2x_keeps_a_low_tone():
    t = np.arange(16000) / 16000.0
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = rcdl.upsample2x(x)
    want = np.sin(2 * np.pi * 440 * np.arange(32000) / 32000.0)
    assert np.abs(y[200:-200] - want[200:-200]).max() < 0.01


def test_audio_mel_is_efficientats():
    up = rcdl.upsample2x(_clip1())
    seg = np.zeros(320000, np.float32)
    seg[:len(up)] = up
    mel = rcdl.audio_mel(seg)
    assert mel.shape == (128, 1000)
    ref = np.load(os.path.join(_REPO, "data", "audio_tag", "efficientat_ref.npz"))["mel_40"]
    np.testing.assert_allclose(mel[:, ::40], ref, atol=1e-3)


def test_audioset_labels_parse_quoted_names(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text('index,mid,display_name\n0,/m/09x0r,"Speech"\n1,/m/05zppz,"Male speech, man speaking"\n2,/m/x,Dog\n')
    assert rcdl.load_audioset_labels(str(p)) == ["Speech", "Male speech, man speaking", "Dog"]

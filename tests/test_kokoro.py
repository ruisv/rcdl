# SPDX-License-Identifier: Apache-2.0
"""Kokoro's CPU steps (rcdl.kokoro_*) against numpy written from the model's
own torch code (StyleTTS 2 / iSTFTNet): frames per token, the harmonic
source, the STFT and its inverse; and the English reader's rules over a
small lexicon, against misaki's readings. No model needed."""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def _win():
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(20) / 20)


def _stft(x):
    p = np.pad(np.asarray(x, np.float64), 10, mode="reflect")
    frames = 1 + (len(p) - 20) // 5
    seg = np.stack([p[5 * k:5 * k + 20] for k in range(frames)], 1) * _win()[:, None]
    z = np.fft.rfft(seg, axis=0)
    return np.abs(z), np.angle(z)


def _istft(x, frames):
    z = np.exp(x[:11, :frames]) * np.exp(1j * np.sin(x[11:, :frames]))
    seg = np.fft.irfft(z, n=20, axis=0) * _win()[:, None]
    n = 20 + 5 * (frames - 1)
    y, env = np.zeros(n), np.zeros(n)
    for k in range(frames):
        y[5 * k:5 * k + 20] += seg[:, k]
        env[5 * k:5 * k + 20] += _win() ** 2
    return y[10:n - 10] / env[10:n - 10]


def _source(f0, w, b):
    """SineGen + SourceModuleHnNSF, noise off, the phase in float64."""
    f0 = np.asarray(f0, np.float32)
    k = np.arange(1, 10, dtype=np.float32)
    rad = np.fmod((f0[None, :] * k[:, None]).astype(np.float64) / 24000.0, 1.0)  # [9, n]
    phase = np.cumsum(rad, axis=1) * 2 * np.pi * 300
    n = len(f0)
    src = np.maximum((np.arange(300 * n) + 0.5) / 300 - 0.5, 0)
    i0 = np.minimum(np.floor(src).astype(int), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    fr = src - i0
    p = phase[:, i0] * (1 - fr) + phase[:, i1] * fr
    uv = np.repeat(f0, 300) > 10
    s = np.sin(np.fmod(p, 2 * np.pi)) * 0.1 * uv
    return np.tanh(np.asarray(w, np.float64) @ s + b)


def test_frames_round_half_to_even_and_at_least_one():
    dur = np.array([0.2, 1.5, 2.5, 3.49, 7.0, 0.0], np.float32)
    assert rcdl.kokoro_frames(dur, 1.0) == [1, 2, 2, 3, 7, 1]
    assert rcdl.kokoro_frames(dur, 2.0) == [1, 1, 1, 2, 4, 1]


def test_stft_as_torch_computes_it():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(600 * 7).astype(np.float32)
    got = rcdl.kokoro_stft(x)
    mag, ph = _stft(x)
    assert got.shape == (22, 600 * 7 // 5 + 1)
    np.testing.assert_allclose(got[:11], mag, rtol=1e-4, atol=1e-5)
    big = mag > 1e-3  # (a phase of nothing is any)
    d = np.angle(np.exp(1j * (got[11:][big] - ph[big])))
    assert np.abs(d).max() < 1e-3


def test_istft_of_the_generator_output():
    rng = np.random.default_rng(1)
    frames, stride = 121, 130
    x = np.zeros((22, stride), np.float32)
    x[:11, :frames] = rng.standard_normal((11, frames)) - 2
    x[11:, :frames] = rng.standard_normal((11, frames)) * 3
    got = rcdl.kokoro_istft(x, frames)
    want = _istft(x.astype(np.float64), frames)
    assert got.shape == (5 * (frames - 1),)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_harmonic_source_as_sinegen_without_noise():
    rng = np.random.default_rng(2)
    n = 40
    f0 = np.where(np.arange(n) % 13 < 9, 180 + 40 * np.sin(np.arange(n) / 5), 0).astype(np.float32)
    w = (rng.standard_normal(9) * 0.5).astype(np.float32)
    got = rcdl.kokoro_harmonic_source(f0, w, 0.1, 0)
    want = _source(f0, w, 0.1)
    assert got.shape == (300 * n,)
    np.testing.assert_allclose(got, want, atol=2e-6)
    noisy = rcdl.kokoro_harmonic_source(f0, w, 0.1, 7)
    assert 1e-4 < np.std(noisy - got) < 0.05  # (noise where asked, small)


_EN_LEXICON = """# (a notice line, skipped)
the\tði
to\ttu
walk\twˈɔk
apple\tˈæpᵊl
eat\tˈit
live\tlˈIv
we\twi
music\tmjˈuzɪk
is\tɪz
great\tɡɹˈAt
dollar\tdˈɑləɹ
cent\tsˈɛnt
one\twˈʌn
fifty\tfˈɪfti
five\tfˈIv
nineteen\tnˌIntˈin
ninety\tnˈIndi
and\tænd
F\tˈɛf
B\tbˈi
I\tˈI
minus\tmˈInəs
%\tlive\tp:we\tlˈɪv\t0.950
"""


@pytest.mark.parametrize("text,want", [
    ("We walked to the apple.", "wˌi wˈɔkt tə ði ˈæpᵊl."),       # a capital's stress, -ed on its stem, to and the
    ("We walk to eat.", "wˌi wˈɔk tʊ ˈit."),                      # by the next word's vowel
    ("We walk to", "wˌi wˈɔk tu"),                                # at the end: the lexicon's own
    ("Live music is great; we live to eat.", "lˈIv mjˈuzɪk ɪz ɡɹˈAt; wi lˈɪv tʊ ˈit."),  # live by its neighbour
    ("$1.50", "wˈʌn dˈɑləɹ ænd fˈɪfti sˈɛnts"),
    ("1995, the FBI", "nˌIntˈin nˈIndi fˈIv, ði ˌɛfbˌiˈI"),       # a year; capitals as letters
    ("-5 apples", "mˈInəs fˈIv ˈæpᵊlz"),
    ("walkapple", "wˈɔkˌæpᵊl"),                                    # in no dictionary: its known parts
])
def test_english_reader_as_misaki(tmp_path, text, want):
    """Each want is what misaki's English G2P gives with these entries (its gold dictionary's)."""
    zh, en = tmp_path / "zh.txt", tmp_path / "en.txt"
    zh.write_text("银行\t3021\tnt\t-:in2 h:ang2\n", encoding="utf-8")
    en.write_text(_EN_LEXICON, encoding="utf-8")
    fe = rcdl.KokoroFrontend(str(zh), str(en))
    assert fe.phonemes(text) == want
    assert fe.english(text) == want
    assert "wˈɔk" in fe.phonemes("银行walk") and "wˈɔk" not in rcdl.KokoroFrontend(str(zh)).phonemes("银行walk")

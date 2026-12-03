"""On-board speech synthesis: Kokoro-82M v1.1-zh (Apache-2.0, fp16, open NPU
backend) as its three builds, through KokoroAcoustic and KokoroTts. The
references are the PyTorch model's own (the kokoro package's KModel, the
same checkpoint, its source noise off): each token's frames and the log-mel
spectrum of a Mandarin and an English sentence (data/tts/kokoro_ref.npz),
and misaki's phonemes of 30 Mandarin sentences (data/tts/kokoro_g2p_zh.tsv)
and of 36 English ones (data/tts/kokoro_g2p_en.tsv: misaki's English G2P,
no fallback; the English lexicon, kokoro_lexicon_en.txt, is optional).

    PYTHONPATH=build:python pytest -s tests/test_kokoro_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_F = {k: os.path.join(_MODELS, v) for k, v in dict(
    text="kokoro_text_l128_fp16.rnpu", f0n="kokoro_f0n_t512_fp16.rnpu", dec="kokoro_dec_t512_fp16.rnpu",
    source="kokoro_source.npy", tokens="kokoro_tokens.json", lexicon="kokoro_lexicon_zh.txt",
    zf="kokoro_voice_zf_001.npy", af="kokoro_voice_af_maple.npy").items()}
_DATA = os.path.join(_REPO, "data", "tts")
_EN = os.path.join(_MODELS, "kokoro_lexicon_en.txt")

pytestmark = pytest.mark.skipif(not all(os.path.exists(p) for p in _F.values()), reason="Kokoro builds missing")


def _logmel(x, sr=24000, n_fft=1024, hop=256, n_mels=80):
    x = np.asarray(x, np.float64)
    win = np.hanning(n_fft + 1)[:-1]
    frames = 1 + max(0, len(x) - n_fft) // hop
    S = np.abs(np.fft.rfft(np.stack([x[i * hop:i * hop + n_fft] * win for i in range(frames)]), axis=1)) ** 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = imel(np.linspace(mel(0), mel(sr / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for m in range(n_mels):
        lo, c, hi = pts[m:m + 3]
        fb[m] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return np.log(S @ fb.T + 1e-5)


def _aligned_distance(a, b, band=40):
    """Mean |a - b| of two log-mels along their best alignment (DTW in a band):
    a token one frame longer moves everything after it."""
    C = np.abs(a[:, None, :] - b[None, :, :]).mean(2)
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, steps = n, m, 0
    while i > 0 and j > 0:
        steps += 1
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return D[n, m] / steps


def _edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


@pytest.fixture(scope="module")
def acoustic():
    return rcdl.KokoroAcoustic(_F["text"], _F["f0n"], _F["dec"], _F["source"], _F["tokens"])


def test_geometry(acoustic):
    assert acoustic.max_tokens == 128 and acoustic.max_frames == 512


@pytest.mark.parametrize("lang,voice", [("zh", "zf"), ("en", "af")])
def test_frames_and_spectrum_as_the_float_model(acoustic, lang, voice):
    ref = np.load(os.path.join(_DATA, "kokoro_ref.npz"))
    cfg = rcdl.KokoroConfig()
    cfg.seed = 0  # (the source's noise off, as the reference)
    r = acoustic.synthesize(str(ref[f"ps_{lang}"]), np.load(_F[voice]), cfg)
    d, want = np.array(r.durations), ref[f"dur_{lang}"]
    assert len(d) == len(want) and not r.truncated
    assert (d == want).mean() >= 0.98 and np.abs(d - want).max() <= 1
    assert len(r.pcm) == 600 * int(d.sum())
    dist = _aligned_distance(_logmel(r.pcm), ref[f"mel_{lang}"].astype(np.float64))
    print(f"   {lang}: durations {(d == want).mean():.3f} the same, log-mel {dist:.3f} from the float model's")
    assert dist <= 0.5


def test_frontend_as_misaki():
    fe = rcdl.KokoroFrontend(_F["lexicon"])
    err = tot = 0
    for line in open(os.path.join(_DATA, "kokoro_g2p_zh.tsv"), encoding="utf-8"):
        text, want = line.rstrip("\n").split("\t")
        err += _edit(fe.phonemes(text), want)
        tot += len(want)
    print(f"   {err} of {tot} symbols differ from misaki's")
    assert err <= 0.03 * tot


@pytest.mark.skipif(not os.path.exists(_EN), reason="English lexicon missing")
def test_english_frontend_as_misaki():
    fe = rcdl.KokoroFrontend(_F["lexicon"], _EN)
    err = tot = same = 0
    lines = open(os.path.join(_DATA, "kokoro_g2p_en.tsv"), encoding="utf-8").read().splitlines()
    for line in lines:
        text, want = line.split("\t")
        got = fe.phonemes(text)
        err += _edit(got, want)
        tot += len(want)
        same += got == want
    print(f"   {same} of {len(lines)} sentences as misaki's, {err} of {tot} symbols differ")
    assert err <= 0.01 * tot and same >= len(lines) - 3
    # Latin words in Mandarin text read as English; without the English lexicon, left out
    mixed = "我今天用iPhone给Tom打电话。"
    assert "tˈɑm" in fe.phonemes(mixed) and "tˈɑm" not in rcdl.KokoroFrontend(_F["lexicon"]).phonemes(mixed)


def test_text_to_speech(acoustic):
    tts = rcdl.KokoroTts(rcdl.KokoroFrontend(_F["lexicon"]), acoustic, _F["tokens"], _F["zf"])
    r = tts.synthesize("今天天气很好，我们去公园散步吧。下午三点，我们在图书馆门口见面。")
    assert r.chunks == 2 and not r.truncated and r.sample_rate == 24000
    pcm = np.asarray(r.pcm)
    assert 4.0 < len(pcm) / 24000 < 12.0 and 0.02 < np.abs(pcm).max() < 1.0


@pytest.mark.skipif(not os.path.exists(_EN), reason="English lexicon missing")
def test_english_text_to_speech(acoustic):
    tts = rcdl.KokoroTts(rcdl.KokoroFrontend(_F["lexicon"], _EN), acoustic, _F["tokens"], _F["af"])
    r = tts.synthesize("The weather is lovely today. Let's meet at 3 pm by the library.")
    assert r.chunks == 2 and not r.truncated
    pcm = np.asarray(r.pcm)
    assert 2.5 < len(pcm) / 24000 < 10.0 and 0.02 < np.abs(pcm).max() < 1.0

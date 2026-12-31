"""On-board speaker embedding test: SpeakerEmbedder (CAM++ zh-en, fp16, open NPU
backend).

- The NPU build against the float model: data/speaker/campplus_zh_en_ref.npz
  holds the float ONNX's unit embeddings of AISHELL-1 clips 1 and 3, from this
  front end's features, windowed and averaged as SpeakerEmbedder does.
- Telling speakers apart: two different sentences in the one synthetic voice
  of the Matcha TTS are closer to each other than either is to a person in
  the AISHELL-1 clips (skipped without the TTS models).
- A gain change and a little noise move the embedding little.

    PYTHONPATH=build:python pytest -s tests/test_speaker_board_py.py
"""
import os
import wave

import numpy as np
import pytest

import board_models as bm

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_AUDIO = os.environ.get("RCDL_AUDIO", os.path.join(_REPO, "data", "audio"))
_MODEL = os.path.join(_MODELS, "campplus_zh_en_300_fp16.rnpu")
_REF = os.path.join(_REPO, "data", "speaker", "campplus_zh_en_ref.npz")
_TTS = {k: bm.model_path(v) for k, v in {
    "encoder": "matcha_zh_en_enc_l128_fp16_rk3588.rknn", "decoder": "matcha_zh_en_dec_t512_fp16_rk3588.rknn",
    "embedding": "matcha_zh_en_embedding.npy", "vocoder": "vocos_16k_t256_fp16_rk3588.rknn",
    "tokens": "matcha_zh_en_tokens.txt", "lexicon": "matcha_zh_en_lexicon.txt"}.items()}

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="CAM++ build missing")


def _clip(k):
    with wave.open(os.path.join(_AUDIO, f"aishell1_test_{k}.wav")) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def spk():
    return rcdl.SpeakerEmbedder.from_file(_MODEL)


def test_geometry(spk):
    assert spk.dim == 192
    assert spk.window_seconds == pytest.approx(3.015)


def test_matches_the_float_model(spk):
    ref = np.load(_REF)
    for k in (1, 3):
        e = spk.embed(_clip(k))
        assert np.linalg.norm(e) == pytest.approx(1.0, abs=1e-4)
        c = float(e @ ref[f"clip{k}"])
        print(f"  clip {k}: cosine to the float model {c:.6f}")
        assert c > 0.999


def test_gain_and_noise_move_it_little(spk):
    pcm = _clip(1)
    noisy = 0.5 * pcm + np.random.default_rng(0).normal(0, 0.002, pcm.shape).astype(np.float32)
    c = float(spk.embed(pcm) @ spk.embed(noisy))
    print(f"  same clip at half gain with noise: {c:.4f}")
    assert c > 0.9


def test_short_and_long_recordings(spk):
    pcm = _clip(2)
    short = spk.embed(pcm[:8000])  # 0.5 s, repeated to fill the window
    long = spk.embed(np.concatenate([pcm] * 4))  # several windows, averaged
    assert short.shape == long.shape == (192,)
    assert float(spk.embed(pcm) @ long) > 0.8
    assert np.all(spk.embed(np.zeros(0, np.float32)) == 0)


@pytest.mark.skipif(not all(os.path.exists(p) for p in _TTS.values()), reason=bm.missing(*_TTS.values()))
def test_one_synthetic_voice_against_people(spk):
    tts = rcdl.TextToSpeech.from_files(_TTS["encoder"], _TTS["decoder"], _TTS["embedding"], _TTS["vocoder"],
                                       _TTS["tokens"], _TTS["lexicon"])
    a = spk.embed(tts.synthesize("今天天气很好，我们一起去公园散步吧。").pcm)
    b = spk.embed(tts.synthesize("请把这份文件发给我，谢谢。").pcm)
    people = [spk.embed(_clip(k)) for k in (1, 2, 3, 4)]
    same = float(a @ b)
    cross = max(float(v @ p) for v in (a, b) for p in people)
    print(f"  one voice, two sentences: {same:.3f}; voice against the clips' speakers: at most {cross:.3f}")
    assert same > cross + 0.2

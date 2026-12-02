"""On-board speech recognition test: SenseVoiceAsr (SenseVoice-Small, fp16, open
NPU backend) on the AISHELL-1 clips in data/audio.

SenseVoice is a different model from Paraformer, trained on other data, so
the gate is the character error rate over the four clips (at most 10%) and the
language tag, not an exact match. That the NPU build computes what the float
model does is checked where it is compiled (every frame's argmax the same).

    PYTHONPATH=build:python pytest -s tests/test_sensevoice_board_py.py

Model files (env-overridable RCDL_MODELS / RCDL_AUDIO):
  sensevoice_small_166_fp16.rnpu  the compiled model (166 LFR rows, about 10 s)
  sensevoice_tokens.txt           the export's tokens.txt
  sensevoice_am.mvn               scripts/sensevoice_mvn.py on the export
"""
import os
import time
import wave

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_AUDIO = os.environ.get("RCDL_AUDIO", os.path.join(_REPO, "data", "audio"))
_FILES = {"model": "sensevoice_small_166_fp16.rnpu", "tokens": "sensevoice_tokens.txt", "cmvn": "sensevoice_am.mvn"}
_PATHS = {k: os.path.join(_MODELS, v) for k, v in _FILES.items()}

pytestmark = pytest.mark.skipif(not all(os.path.exists(p) for p in _PATHS.values()),
                                reason="SenseVoice build missing (see the docstring)")


def _read(path):
    with wave.open(path) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def _clips():
    out = []
    with open(os.path.join(_AUDIO, "transcripts.tsv"), encoding="utf-8") as f:
        for line in f:
            name, text = line.rstrip("\n").split("\t")
            out.append((name, _read(os.path.join(_AUDIO, name)), text))
    return out


def _edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


@pytest.fixture(scope="module")
def asr():
    return rcdl.SenseVoiceAsr.from_files(**_PATHS)


def test_geometry(asr):
    assert asr.feature_dim == 560
    assert asr.max_frames == 166
    assert asr.max_seconds == pytest.approx(9.96)


def test_aishell_clips_in_chinese(asr):
    errors = chars = 0
    for name, pcm, text in _clips():
        t0 = time.perf_counter()
        r = asr.transcribe(pcm, language="auto", itn=False)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  {name}: {r.text!r} [{r.language} {r.emotion} {r.event}] ({ms:.0f} ms) want {text!r}")
        assert r.language == "zh", name
        assert not r.truncated, name
        errors += _edits(r.text.replace(" ", ""), text)
        chars += len(text)
    print(f"  CER {errors / chars:.3%} over {chars} characters")
    assert errors / chars <= 0.10


def test_int16_and_float_pcm_agree(asr):
    _, pcm, _ = _clips()[0]
    a = asr.transcribe(pcm, itn=False)
    b = asr.transcribe((pcm * 32768).astype(np.int16), itn=False)
    assert a.text == b.text and a.token_ids == b.token_ids


def test_features_path_is_the_same_pipeline(asr):
    _, pcm, _ = _clips()[0]
    f = asr.features(pcm)
    assert f.shape[1] == 560
    assert asr.transcribe_features(f, itn=False).text == asr.transcribe(pcm, itn=False).text


def test_long_audio_is_truncated_and_flagged(asr):
    pcm = np.concatenate([c[1] for c in _clips()] * 3)
    r = asr.transcribe(pcm, itn=False)
    assert r.truncated and r.feature_frames > asr.max_frames


def test_silence_says_nothing(asr):
    r = asr.transcribe(np.zeros(16000, np.float32), itn=False)
    assert r.text == ""


def test_a_language_it_does_not_know_is_refused(asr):
    with pytest.raises(Exception):
        asr.transcribe(np.zeros(16000, np.float32), language="fr")


def test_wrong_token_list_is_refused():
    with pytest.raises(Exception):
        rcdl.SenseVoiceAsr(rcdl.Engine(_PATHS["model"]), ["a", "b"], rcdl.load_kaldi_cmvn(_PATHS["cmvn"]))

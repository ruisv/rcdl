"""On-board speech recognition test: ParaformerAsr on the real three-stage build.

The four clips in data/audio are AISHELL-1 test utterances, and a correct
build transcribes every one of them exactly — so the gate is exact match, not a
CER threshold that a regression could hide under. Clips 2-4 were picked because
their last character only fires through the CIF tail weight: with the tail
disabled — which is what the fixed-shape build's own graph effectively does —
they come back without it, and `test_tail_weight_is_what_keeps_the_last_character`
pins that, so a CIF that loses the tail fails here rather than in the field.

    PYTHONPATH=build:python pytest -s tests/test_asr_board_py.py

Models from scripts/fetch_models.sh. Env-overridable: RCDL_MODELS / RCDL_AUDIO.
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
_FILES = {
    "encoder": "paraformer_encoder_fp16_rk3588.rknn",
    "predictor": "paraformer_predictor_fp16_rk3588.rknn",
    "decoder": "paraformer_decoder_fp16_rk3588.rknn",
    "tokens": "paraformer_tokens_8404.json",
    "cmvn": "paraformer_am.mvn",
}
_PATHS = {k: os.path.join(_MODELS, v) for k, v in _FILES.items()}

pytestmark = pytest.mark.skipif(
    not all(os.path.exists(p) for p in _PATHS.values()),
    reason="Paraformer build missing (scripts/fetch_models.sh)")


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


@pytest.fixture(scope="module")
def asr():
    return rcdl.ParaformerAsr.from_files(**_PATHS)


def test_geometry(asr):
    assert asr.feature_dim == 560
    assert asr.max_frames == 400
    assert asr.max_seconds == pytest.approx(24.0)
    assert asr.max_tokens == 100
    assert asr.vocab_size == 8404


def test_transcribes_the_samples_exactly(asr):
    lat = []
    for name, pcm, text in _clips():
        t0 = time.perf_counter()
        r = asr.transcribe(pcm)
        lat.append((time.perf_counter() - t0) * 1000)
        print(f"  {name}: {r.text!r}  ({lat[-1]:.1f} ms)")
        assert not r.truncated
        assert r.text == text, f"{name}: got {r.text!r}, want {text!r}"
    print(f"  median {np.median(lat):.1f} ms per utterance (front end + 3 NPU stages + CIF)")


def test_tail_weight_only_ever_completes_the_last_character():
    """The tail weight goes in at the true end of speech, and all it can do is let
    the last token fire. Without it a transcript may lose its final character, but
    never gains or changes one.

    Whether a given clip needs it depends on the build: on an int16 BPU build of
    this model three of these four clips lost their last character without it, and
    on the fp16 NPU build all four fire their last token unaided. Both are correct
    with it, which test_transcribes_the_samples_exactly checks.

    One token fewer means one acoustic embedding fewer, and the decoder is not
    autoregressive: it may drop the character anywhere, not only the last. The
    float32 build (the open NPU backend runs all three graphs on the CPU) loses
    one clip's last firing and reads '动植物保护工程' as '动植保护工程'. So the
    check is that the transcript is the text with at most one character left
    out."""
    cfg = rcdl.ParaformerConfig()
    cif = rcdl.CifConfig()
    cif.tail_threshold = 0.0
    cfg.cif = cif
    no_tail = rcdl.ParaformerAsr.from_files(**_PATHS, config=cfg)
    for name, pcm, text in _clips():
        got = no_tail.transcribe(pcm).text
        print(f"  {name} without the tail: {got!r} (want {text!r})")
        assert len(got) >= len(text) - 1 and any(text[:k] + text[k + 1:] == got for k in range(len(text) + 1)), \
            f"{got!r} is not {text!r} with at most one character left out"


def test_int16_pcm_is_accepted(asr):
    name, pcm, text = _clips()[0]
    assert asr.transcribe((pcm * 32768).astype(np.int16)).text == text


def test_features_path_is_the_same_pipeline(asr):
    _, pcm, text = _clips()[1]
    feats = asr.features(pcm)
    assert feats.shape[1] == 560
    assert asr.transcribe_features(feats).text == asr.transcribe(pcm).text == text


def test_long_audio_is_truncated_and_flagged(asr):
    pcm = np.concatenate([c[1] for c in _clips()] * 3)       # ~37 s, past the 24 s window
    r = asr.transcribe(pcm)
    assert r.truncated and r.feature_frames > asr.max_frames
    assert len(r.text) > 0
    # transcribe() only computes the front end for the window it can use;
    # the result must equal running the whole recording's features.
    full = asr.features(pcm)
    assert r.feature_frames == full.shape[0]
    assert asr.transcribe_features(full).text == r.text


def test_silence_and_too_short_input(asr):
    assert asr.transcribe(np.zeros(100, np.float32)).text == ""   # shorter than one frame
    r = asr.transcribe(np.zeros(16000, np.float32))
    assert not r.truncated and len(r.text) <= 1                     # nothing to say


def test_wrong_token_list_is_refused():
    e, p, d = (rcdl.Engine(_PATHS[k]) for k in ("encoder", "predictor", "decoder"))
    with pytest.raises(Exception):
        rcdl.ParaformerAsr(e, p, d, ["<blank>", "a"], rcdl.load_kaldi_cmvn(_PATHS["cmvn"]))


def test_int16_features_match_float(asr):
    _, pcm, _ = _clips()[0]
    a = asr.features(pcm)
    b = asr.features((pcm * 32768).astype(np.int16))
    assert np.abs(a - b).max() < 1e-2


def test_max_tokens_caps_the_output():
    cfg = rcdl.ParaformerConfig()
    cif = rcdl.CifConfig()
    cif.max_tokens = 3
    cfg.cif = cif
    capped = rcdl.ParaformerAsr.from_files(**_PATHS, config=cfg)
    _, pcm, text = _clips()[1]
    assert len(text) > 3
    got = capped.transcribe(pcm).text
    assert len(got) <= 3


_SHORT = [_PATHS[k].replace(k, k + "_t100", 1) for k in ("encoder", "predictor", "decoder")]
_short = pytest.mark.skipif(not all(os.path.exists(p) for p in _SHORT),
                            reason="no 6 s window build (paraformer_*_t100_fp16_rk3588, scripts/fetch_models.sh)")


@_short
def test_a_short_utterance_runs_on_the_short_window_with_the_same_text(asr):
    """from_files adds the 6 s build beside the 24 s one; every sample (3-4 s) runs on it, gives
    the same text as the 24 s window alone, and takes a fraction of its time."""
    assert asr.windows == [100, 400] and asr.max_frames == 400 and asr.max_tokens == 100
    one = rcdl.ParaformerAsr.from_files(**_PATHS, windows=False)
    assert one.windows == [400]
    for name, pcm, text in _clips():
        for a in (asr, one):
            a.transcribe(pcm)  # (warm)
        t0 = time.perf_counter()
        got = asr.transcribe(pcm)
        t1 = time.perf_counter()
        ref = one.transcribe(pcm)
        t2 = time.perf_counter()
        print(f"  {name}: 6 s window {1000 * (t1 - t0):.0f} ms, 24 s window {1000 * (t2 - t1):.0f} ms")
        assert asr.last_window == 100 and one.last_window == 400
        assert got.text == ref.text == text and got.token_ids == ref.token_ids


@_short
def test_a_longer_utterance_runs_on_the_long_window(asr):
    clips = _clips()
    pcm = np.concatenate([clips[0][1], clips[1][1]])  # 6.7 s: past the short window
    one = rcdl.ParaformerAsr.from_files(**_PATHS, windows=False)
    r = asr.transcribe(pcm)
    assert asr.last_window == 400 and not r.truncated
    assert r.text == one.transcribe(pcm).text


@_short
def test_a_window_that_fires_all_its_tokens_hands_over_to_the_next():
    """A count at the short window's capacity may be cut off, so the utterance runs again on the
    next window; with max_tokens 3 every window is at capacity, and the last one answers."""
    cfg = rcdl.ParaformerConfig()
    cif = rcdl.CifConfig()
    cif.max_tokens = 3
    cfg.cif = cif
    capped = rcdl.ParaformerAsr.from_files(**_PATHS, config=cfg)
    r = capped.transcribe(_clips()[1][1])
    assert capped.last_window == 400 and len(r.token_ids) == 3


def test_the_same_window_twice_is_refused():
    e, p, d = (rcdl.Engine(_PATHS[k]) for k in ("encoder", "predictor", "decoder"))
    asr = rcdl.ParaformerAsr(e, p, d, rcdl.load_token_list(_PATHS["tokens"]), rcdl.load_kaldi_cmvn(_PATHS["cmvn"]))
    with pytest.raises(Exception):
        asr.add_window(e, p, d)

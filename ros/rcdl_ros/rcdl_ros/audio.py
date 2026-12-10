# SPDX-License-Identifier: Apache-2.0
"""Sound for the speech nodes: rcdl_msgs/Audio to and from numpy, .wav files, and where the
speech models are.

The speech nodes work at 16 kHz, mono, float32 samples in [-1, 1].
"""
import os
import wave

import numpy as np

RATE = 16000

# The models each speech node loads, by file name (scripts/fetch_models.sh puts them in models/).
MODELS = {
    "kws": ["kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn", "kws_zipformer_zh_en_3m_decoder_joiner.npy",
            "kws_zipformer_zh_en_3m_tokens.txt"],
    "vad": ["silero_vad_16k_fp16_rk3588.rknn"],
    "asr": ["paraformer_encoder_fp16_rk3588.rknn", "paraformer_predictor_fp16_rk3588.rknn",
            "paraformer_decoder_fp16_rk3588.rknn", "paraformer_tokens_8404.json", "paraformer_am.mvn"],
    "tts": ["matcha_zh_en_enc_l128_fp16_rk3588.rknn", "matcha_zh_en_dec_t512_fp16_rk3588.rknn",
            "matcha_zh_en_embedding.npy", "vocos_16k_t256_fp16_rk3588.rknn", "matcha_zh_en_tokens.txt",
            "matcha_zh_en_lexicon.txt"],
}


def model_files(directory, what):
    """The paths of one speech model's files in `directory`; a clear error when one is missing."""
    paths = [os.path.join(os.path.expanduser(directory), f) for f in MODELS[what]]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("missing (scripts/fetch_models.sh fetches them; the parameter `models` says where "
                                "they are): " + ", ".join(missing))
    return paths


def to_msg(pcm, stamp, rate=RATE, channels=1):
    """A block of float32 samples as rcdl_msgs/Audio."""
    from rcdl_msgs.msg import Audio
    m = Audio()
    m.header.stamp = stamp
    m.sample_rate = rate
    m.channels = channels
    m.samples = np.asarray(pcm, dtype=np.float32)
    return m


def from_msg(msg):
    """rcdl_msgs/Audio as 16 kHz mono float32 (other channel counts are mixed down; another rate is refused)."""
    if msg.sample_rate != RATE:
        raise ValueError(f"audio at {msg.sample_rate} Hz: the speech models take {RATE}")
    a = np.asarray(msg.samples, dtype=np.float32)
    if msg.channels > 1:
        a = a.reshape(-1, msg.channels).mean(axis=1)
    return a


def read_wav(path):
    """A 16 kHz mono PCM16 .wav as float32 samples."""
    with wave.open(path, "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: 16 kHz mono 16-bit PCM is needed, not {w.getframerate()} Hz, "
                             f"{w.getnchannels()} channels, {8 * w.getsampwidth()} bits")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def write_wav(path, pcm, rate=RATE):
    pcm16 = (np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16.tobytes())

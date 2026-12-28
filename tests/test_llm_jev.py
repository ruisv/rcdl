"""JevDecider (src/llm/jev.cc) request handling, prompt bytes/token ids, audio placeholder counts
and answer JSON against a Python reference. The text model is the stub in jev_driver.cc (every
wanted row gets the fixed hidden vector 0.25 * (k + 1)); the audio encoder runs on a tiny
synthetic model folder (8-dim encoder, one block) and FFmpeg decodes the test WAV."""
import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from _cxx import build

np = pytest.importorskip("numpy")

SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
BYTE_CHARS = None
ADDED = {256: "<|im_start|>", 257: "<|im_end|>", 258: "<decide>", 259: "<decide_streaming>",
         260: "<|audio_start|>", 261: "<|audio_end|>", 262: "<|endoftext|>"}
H = 64


def _byte_chars():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in keep]
    return {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(other)}}


def _write_safetensors(path, tensors):
    head, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        b = a.tobytes()
        head[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(head, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is needed to decode the test WAV")
    return build(tmp_path_factory.mktemp("bin") / "jev_driver",
                 ["tests/native/jev_driver.cc", "src/llm/weights.cc", "src/llm/tokenizer.cc",
                  "src/llm/image.cc", "src/core/status.cc"])


def _make_folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("jev")
    rng = np.random.default_rng(31)
    E, C, D, heads, kv = 8, 4, 2, 2, 1
    qd, kd = heads * D, kv * D
    mc, ms = 4, 3
    t = {
        "mel_filters": rng.random((128, 201)),
        "conv1.wt": rng.standard_normal((128 * 3, C)), "conv1.bias": rng.standard_normal(C),
        "conv2.wt": rng.standard_normal((C * 3, E)), "conv2.bias": rng.standard_normal(E),
        "l0.in_norm": rng.random(E) + 0.5, "l0.post_norm": rng.random(E) + 0.5,
        "l0.q_norm": rng.random(D) + 0.5, "l0.k_norm": rng.random(D) + 0.5,
        "l0.q.wt": rng.standard_normal((E, qd)), "l0.k.wt": rng.standard_normal((E, kd)),
        "l0.v.wt": rng.standard_normal((E, kd)), "l0.o.wt": rng.standard_normal((qd, E)),
        "l0.gate.wt": rng.standard_normal((E, 8)), "l0.up.wt": rng.standard_normal((E, 8)),
        "l0.down.wt": rng.standard_normal((8, E)),
        "norm": rng.random(E) + 0.5,
        "adaptor.l1.wt": rng.standard_normal((E * 4, 8)), "adaptor.l1.bias": rng.standard_normal(8),
        "adaptor.l2.wt": rng.standard_normal((8, H)), "adaptor.l2.bias": rng.standard_normal(H),
        "head.choice.wt": rng.standard_normal((H, mc)), "head.choice.bias": rng.standard_normal(mc),
        "head.noul.wt": rng.standard_normal((H, 1)), "head.noul.bias": rng.standard_normal(1),
        "head.score.wt": rng.standard_normal((H, ms)), "head.score.bias": rng.standard_normal(ms),
    }
    _write_safetensors(str(d / "audio.safetensors"), t)
    (d / "weights.safetensors").write_bytes(b"")
    bc = _byte_chars()
    (d / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [
            {"id": 256, "content": "<|im_start|>", "special": True},
            {"id": 257, "content": "<|im_end|>", "special": True},
            {"id": 258, "content": "<decide>", "special": True},
            {"id": 262, "content": "<|endoftext|>", "special": True},
        ],
        "normalizer": None, "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        "model": {"type": "BPE", "vocab": {c: b for b, c in bc.items()}, "merges": []}}))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|endoftext|>",
        "added_tokens_decoder": {
            "259": {"content": "<decide_streaming>", "special": True},
            "260": {"content": "<|audio_start|>", "special": True},
            "261": {"content": "<|audio_end|>", "special": True}}}))
    (d / "model.json").write_text(json.dumps({
        "format": "rcdl-llm", "version": 1, "arch": "qwen35_hybrid", "precision": "fp16",
        "config": {"hidden": H, "quant": {"rotation": False}},
        "tokenizer": {"file": "tokenizer.json", "chat_dialect": "qwen3.5"},
        "audio": {
            "format": "qwen-audio-jev-tiny", "model": "qwen-audio-3.1-jev-tiny", "weights": "audio.safetensors",
            "head_basis": "native", "system_prompt": SYSTEM,
            "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "mel_bins": 128,
            "encoder_dim": E, "conv_dim": C, "attention_heads": heads, "kv_heads": kv, "head_dim": D,
            "layers": 1, "intermediate": 8, "block_causal_size": 4, "rms_norm_eps": 1e-6,
            "rope_theta": 1e6, "adaptor_downsample_rate": 4, "adaptor_ffn_dim": 8,
            "window_size": 6000, "bin_threshold": 200, "max_windows_per_batch": 48,
            "max_choice_options": mc, "max_score_levels": ms,
            "decision_token": "<decide>", "decision_token_id": 258,
            "streaming_token": "<decide_streaming>", "streaming_token_id": 259,
            "audio_start_token": "<|audio_start|>", "audio_start_id": 260,
            "audio_end_token": "<|audio_end|>", "audio_end_id": 261}}))
    wav = d / "audio.wav"
    n = 4000  # 0.25 s at 16 kHz -> 25 mel frames -> ceil(25/16) = 2 audio tokens
    x = rng.standard_normal(n)
    pcm = np.clip(np.rint(x * 4000), -32768, 32767).astype("<i2")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return d, wav, t


def ids_text(ids):
    raw = bytearray()
    for i in ids:
        if i < 0:
            raw += b"\x00"
        elif i < 256:
            raw.append(i)
        elif i in ADDED:
            raw += ADDED[i].encode()
        else:
            raise AssertionError(f"unexpected token id {i}")
    return raw.decode("utf-8")


def expected_prompt(payload, counts):
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    s = "<|im_start|>system\n" + SYSTEM + "\n\n" + text + "<|im_end|>\n<|im_start|>user\n"
    for c in counts:
        s += "<|audio_start|>" + "\x00" * c + "<|audio_end|>"
    return s + "<decide>"


def ask(driver, model_dir, bodies, base_dir=""):
    args = [str(driver), str(model_dir)] + ([str(base_dir)] if base_dir else [])
    r = subprocess.run(args, input="".join(b + "\n" for b in bodies).encode(), capture_output=True)
    assert r.returncode == 0, r.stderr
    out = []
    for line in r.stdout.decode("utf-8").split("\n")[:-1]:
        parts = line.split("\t")
        if parts[0].startswith("OK "):
            ids = [int(x) for x in parts[1].split()[1:]] if len(parts) > 1 else []
            rows = int(parts[2].split()[1]) if len(parts) > 2 else 0
            out.append(("OK", parts[0][3:], ids, rows))
        else:
            out.append(("ERR", parts[0][4:], [], 0))
    return out


def hidden_ref():
    return np.array([0.25 * (k + 1) for k in range(H)], dtype=np.float64)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def head_choice_ref(t, count):
    return softmax(hidden_ref() @ t["head.choice.wt"][:, :count].astype(np.float64) +
                   t["head.choice.bias"][:count].astype(np.float64))


def head_score_ref(t, count):
    return softmax(hidden_ref() @ t["head.score.wt"][:, :count].astype(np.float64) +
                   t["head.score.bias"][:count].astype(np.float64))


def head_noul_ref(t):
    z = float(hidden_ref() @ t["head.noul.wt"][:, 0].astype(np.float64) +
              t["head.noul.bias"][0].astype(np.float64))
    return 1.0 / (1.0 + math.exp(-z))


def simple_payload(task, question, criteria, qid="q1", audio_count=1, roles=None):
    roles = roles or ["input"] * audio_count
    return {"state": {"audio": [{"id": f"audio_{i}", "role": roles[i]} for i in range(audio_count)]},
            "model": "qwen-audio-jev",
            "questions": {qid: {"type": task, "instructions": question, "criteria": criteria}}}


@pytest.fixture(scope="module")
def fixture(driver, tmp_path_factory):
    return _make_folder(tmp_path_factory)


def test_simple_choice_prompt_and_answer(driver, fixture):
    d, wav, t = fixture
    body = json.dumps({"task": "choice", "question_id": "q1",
                       "question": "Which sound is most prominent in audio_0?",
                       "criteria": ["sea waves", "dog"], "audio": ["audio.wav"]}, ensure_ascii=False)
    (kind, text, ids, rows), = ask(driver, d, [body], base_dir=d)
    assert kind == "OK", text
    resp = json.loads(text)
    p = head_choice_ref(t, 2)
    assert resp["model"] == "qwen-audio-3.1-jev-tiny"
    ans = resp["answers"]["q1"]
    assert ans["type"] == "choice" and ans["choice"] == "sea waves"
    assert ans["probabilities"]["sea waves"] == pytest.approx(p[0], abs=1e-9)
    assert ans["probabilities"]["dog"] == pytest.approx(p[1], abs=1e-9)
    payload = simple_payload("choice", "Which sound is most prominent in audio_0?",
                             {"sea waves": "sea waves", "dog": "dog"})
    assert ids_text(ids) == expected_prompt(payload, [2])
    assert rows == 2 and sum(1 for x in ids if x < 0) == 2


def test_simple_noul_default_criteria_and_unicode_question(driver, fixture):
    d, wav, t = fixture
    body = json.dumps({"type": "noul", "instructions": "Does audio_0 含有 speech?",
                       "audio": [str(wav)]}, ensure_ascii=False)
    (kind, text, ids, rows), = ask(driver, d, [body])
    assert kind == "OK", text
    resp = json.loads(text)
    ans = resp["answers"]["q1"]
    assert ans["type"] == "noul" and ans["noul"] == pytest.approx(head_noul_ref(t), abs=1e-9)
    crit = {"true": "The proposition in the question is true.",
            "false": "The proposition in the question is false."}
    payload = simple_payload("noul", "Does audio_0 含有 speech?", crit)
    assert ids_text(ids) == expected_prompt(payload, [2])
    assert rows == 2 and sum(1 for x in ids if x < 0) == 2


def test_simple_score_with_and_without_score_values(driver, fixture):
    d, wav, t = fixture
    criteria = ["absent", "in the background", "in the foreground"]
    p = head_score_ref(t, 3)
    score = sum(i * p[i] for i in range(3))
    req = {"task": "score", "question_id": "waves", "question": "How prominent are the sea waves in audio_0?",
           "criteria": criteria, "audio": [str(wav)]}
    (kind, text1, ids, _), = ask(driver, d, [json.dumps(req)])
    assert kind == "OK", text1
    a1 = json.loads(text1)["answers"]["waves"]
    assert a1["type"] == "score" and a1["score"] == pytest.approx(score, abs=1e-9)
    assert a1["legend"] == {"0": "absent", "1": "in the background", "2": "in the foreground"}
    for i in range(3):
        assert a1["probabilities"][str(i)] == pytest.approx(p[i], abs=1e-9)
    assert "mapped_score" not in a1
    assert ids_text(ids) == expected_prompt(simple_payload("score", req["question"], criteria, "waves"), [2])
    req["score_values"] = [1, 2, 3]
    (kind, text2, _, _), = ask(driver, d, [json.dumps(req)])
    assert kind == "OK", text2
    a2 = json.loads(text2)["answers"]["waves"]
    assert a2["mapped_score"] == pytest.approx(score + 1.0, abs=1e-9)
    assert a2["score_mapping"]["values"] == {"0": 1, "1": 2, "2": 3}
    assert a2["score_mapping"]["formula"] == "mapped_score = sum(probabilities[i] * values[i])"


def test_simple_request_aliases_and_two_audio_attachments(driver, fixture):
    d, wav, t = fixture
    body = json.dumps({"type": "noul", "instructions": "Are audio_0 and audio_1 the same speaker?",
                       "range": {"false": "Different speakers.", "true": "The same speaker."},
                       "audio": [str(wav), str(wav)], "audio_roles": ["reference", "comparison"],
                       "question_id": "same"}, ensure_ascii=False)
    (kind, text, ids, rows), = ask(driver, d, [body])
    assert kind == "OK", text
    assert json.loads(text)["answers"]["same"]["noul"] == pytest.approx(head_noul_ref(t), abs=1e-9)
    crit = {"false": "Different speakers.", "true": "The same speaker."}
    payload = simple_payload("noul", "Are audio_0 and audio_1 the same speaker?", crit, "same", 2,
                             ["reference", "comparison"])
    assert ids_text(ids) == expected_prompt(payload, [2, 2])
    assert rows == 4 and sum(1 for x in ids if x < 0) == 4


def test_pipeline_request_answers_and_confidence(driver, fixture):
    d, wav, t = fixture
    req = {"state": {"audio": [{"id": "audio_0", "role": "input"}]},
           "assets": {"audio_0": "audio.wav"},
           "questions": {
               "q1": {"type": "choice", "instructions": "Which sound?",
                      "criteria": {"sea waves": "sea waves", "dog": "dog"}},
               "speech": {"type": "noul", "instructions": "Speech?"},
               "waves": {"type": "score", "instructions": "How prominent?",
                         "criteria": ["absent", "in the background", "in the foreground"]}}}
    (kind, text, ids, rows), = ask(driver, d, [json.dumps(req, ensure_ascii=False)], base_dir=d)
    assert kind == "OK", text
    got = json.loads(text)
    pc, pn, ps = head_choice_ref(t, 2), head_noul_ref(t), head_score_ref(t, 3)
    bestc = int(np.argmax(pc))
    conf_c = max(0.0, (pc[bestc] - 0.5) / (1.0 - 0.5))
    bests = int(np.argmax(ps))
    dist = sum(ps[i] * abs(i - bests) for i in range(3))
    udist = sum(abs(i - 1.0) for i in range(3)) / 3.0
    conf_s = max(0.0, 1.0 - dist / udist)
    assert got["q1"] == {"type": "choice", "choice": "sea waves", "confidence": pytest.approx(conf_c, abs=1e-9),
                         "probabilities": {"sea waves": pytest.approx(pc[0], abs=1e-9),
                                           "dog": pytest.approx(pc[1], abs=1e-9)}}
    assert got["speech"] == {"type": "noul", "noul": pytest.approx(pn, abs=1e-9)}
    assert got["waves"]["type"] == "score" and got["waves"]["confidence"] == pytest.approx(conf_s, abs=1e-9)
    assert got["waves"]["score"] == pytest.approx(sum(i * ps[i] for i in range(3)), abs=1e-9)
    assert got["waves"]["legend"] == {"0": "absent", "1": "in the background", "2": "in the foreground"}
    # the driver's captured prompt is the last question's ("waves")
    payload = {"state": {"audio": [{"id": "audio_0", "role": "input"}]}, "model": "qwen-audio-jev",
               "questions": {"waves": {"type": "score", "instructions": "How prominent?",
                                       "criteria": ["absent", "in the background", "in the foreground"]}}}
    assert ids_text(ids) == expected_prompt(payload, [2])
    assert rows == 2


def test_pipeline_inline_base64_audio_and_two_attachments(driver, fixture):
    import base64
    d, wav, t = fixture
    raw = wav.read_bytes()
    req = {"state": {"audio": [{"id": "audio_0", "role": "reference"}, {"id": "audio_1", "role": "comparison"}]},
           "assets": {"audio_0": {"type": "audio", "data_base64": base64.b64encode(raw).decode()},
                      "audio_1": str(wav)},
           "questions": {"same": {"type": "noul", "instructions": "Same speaker?",
                                  "criteria": {"true": "Yes", "false": "No"}}}}
    (kind, text, ids, rows), = ask(driver, d, [json.dumps(req)])
    assert kind == "OK", text
    assert json.loads(text)["same"]["noul"] == pytest.approx(head_noul_ref(t), abs=1e-9)
    assert rows == 4 and sum(1 for x in ids if x < 0) == 4
    payload = {"state": {"audio": [{"id": "audio_0", "role": "reference"},
                                   {"id": "audio_1", "role": "comparison"}]},
               "model": "qwen-audio-jev",
               "questions": {"same": {"type": "noul", "instructions": "Same speaker?",
                                      "criteria": {"true": "Yes", "false": "No"}}}}
    assert ids_text(ids) == expected_prompt(payload, [2, 2])


def test_bad_requests_are_refused(driver, fixture):
    d, wav, t = fixture
    good = {"task": "choice", "question": "q", "criteria": {"a": "a", "b": "b"}, "audio": [str(wav)]}
    bad = [
        {**good, "bogus": 1},
        {**good, "type": "noul"},
        {"task": "wrong", "question": "q", "criteria": {"a": "a", "b": "b"}, "audio": [str(wav)]},
        {"task": "choice", "question": "q", "criteria": {"a": "a"}, "audio": [str(wav)]},
        {"task": "choice", "question": "q", "criteria": ["a", "a"], "audio": [str(wav)]},
        {"task": "choice", "question": "q", "criteria": {"a": "a", "b": "b"}},
        {"task": "choice", "question": "q", "criteria": {"a": "a", "b": "b"}, "audio": ["http://x/y.wav"]},
        {**good, "streaming": True},
        {**good, "score_values": [1, 2]},
        {"task": "score", "question": "q", "criteria": ["a", "b"], "score_values": [2, 1],
         "audio": [str(wav)]},
        {"task": "choice", "question": "q <decide>", "criteria": {"a": "a", "b": "b"}, "audio": [str(wav)]},
        {"state": {"audio": [{"id": "audio_0", "role": "input"}], "x": 1},
         "assets": {"audio_0": str(wav)},
         "questions": {"q": {"type": "noul", "instructions": "q"}}},
        {"state": {"audio": [{"id": "audio_0", "role": "input"}]},
         "assets": {"audio_0": str(wav)},
         "questions": {"q": {"type": "choice", "instructions": "q", "criteria": ["a", "b"]}}},
        {"state": {"audio": [{"id": "audio_0", "role": "input"}]},
         "assets": {"audio_0": {"type": "audio", "data_base64": "!!!"}},
         "questions": {"q": {"type": "noul", "instructions": "q"}}},
        "[]",
    ]
    got = ask(driver, d, [json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x for x in bad])
    assert [k for k, *_ in got] == ["ERR"] * len(bad), got

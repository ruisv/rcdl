"""SageDecider (src/llm/sage.cc) against a small reference of Sage-Decision-1.5's inference.py:
the prompt (state JSON, schema, skeleton, template), marker positions, option resolution,
temperature scaling and answer JSON. A stub model gives each field's marker read-out a known
hidden value and its candidates known logits; the tokenizer is byte-level so the prompt can be
read back from its token ids byte for byte."""
import json
import math
import subprocess
from pathlib import Path

import pytest
from _cxx import build

SYSTEM = "You are a careful decision assistant."
SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
MARKER_ID, OPTION_ID = 1000, 1001


def _byte_chars():
    """GPT-2's bytes_to_unicode: every byte as one character (byte -> character)."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in keep]
    out = {b: chr(b) for b in keep}
    out.update({b: chr(256 + i) for i, b in enumerate(other)})
    return out


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bin") / "sage_driver",
                 ["tests/native/sage_driver.cc", "src/llm/tokenizer.cc", "src/llm/image.cc", "src/core/status.cc"])


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("sage")
    if not d.exists():
        d.mkdir()
    (d / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [
            {"id": MARKER_ID, "content": "<decision>", "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True},
            {"id": OPTION_ID, "content": "<decision_option>", "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True},
        ],
        "normalizer": None, "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        "model": {"type": "BPE", "vocab": {c: b for b, c in _byte_chars().items()}, "merges": []}}))
    (d / "model.json").write_text(json.dumps({
        "format": "rcdl-llm", "version": 1, "arch": "qwen35_hybrid", "precision": "w8",
        "config": {"hidden": 4, "attention": {}},
        "tokenizer": {"file": "tokenizer.json", "chat_dialect": "qwen3.5"},
        "decision": {"format": "sage-decision-1.5", "version": 1, "model": "Sage-Test",
                     "prompt_attention": "noncausal_full_attention", "temperature": 1.5,
                     "codebook_capacity": len(SYMBOLS), "system_prompt": SYSTEM,
                     "marker_token": "<decision>", "marker_token_id": MARKER_ID,
                     "option_token": "<decision_option>"}}))
    return d


def ask(driver, d, bodies):
    r = subprocess.run([str(driver), str(d)], input="".join(b + "\n" for b in bodies).encode(),
                       capture_output=True)
    assert r.returncode == 0, r.stderr
    out = []
    for line in r.stdout.decode("utf-8").split("\n")[:-1]:
        parts = line.split("\t")
        if parts[0].startswith("OK "):
            out.append(("OK", parts[0][3:], parts[1], parts[2]))
        else:
            out.append(("ERR", parts[0][4:], "", ""))
    return out


def reference_options(question):
    kind = question["type"]
    crit = question.get("criteria")
    if kind == "choice":
        return [(str(k), str(v)) for k, v in crit.items()]
    if kind == "score":
        if isinstance(crit, list):
            return [(str(i), str(v)) for i, v in enumerate(crit)]
        return [(str(k), str(v)) for k, v in crit.items()]
    desc = crit if isinstance(crit, dict) else {}
    yes = next((str(desc[k]) for k in desc if str(k).lower() in {"yes", "true", "1"}),
               "The answer is yes (affirmative, or align with the claim).")
    no = next((str(desc[k]) for k in desc if str(k).lower() in {"no", "false", "0"}),
              "The answer is no (negative, or disagree with the claim).")
    return [("no", no), ("yes", yes)]


def reference_prompt(req):
    fields, schema = [], []
    for field, q in req["questions"].items():
        opts = reference_options(q)
        fields.append(field)
        schema.append(f"{field}: {q.get('instructions', '')}")
        for sym, (value, desc) in zip(SYMBOLS, opts):
            schema.append(f"    {sym} = {value}: {desc}")
    user = ("Return one answer for every field using the supplied answer symbols.\n\n## State\n"
            + json.dumps(req["state"], ensure_ascii=False, indent=2)
            + "\n## Decision schema\n" + "\n".join(schema))
    skeleton = json.dumps({f: "<decision>" for f in fields}, ensure_ascii=False, indent=4)
    return ("<|im_start|>system\n" + SYSTEM.strip() + "<|im_end|>\n"
            "<|im_start|>user\n" + user.strip() + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n" + skeleton.strip() + "<|im_end|>\n")


def ids_text(ids):
    raw = bytearray()
    for i in ids:
        if i == MARKER_ID:
            raw += b"<decision>"
        elif i < 256:
            raw.append(i)
        else:
            raise AssertionError(f"unexpected token id {i}")
    return raw.decode("utf-8")


def scaled_probs(logits, temperature):
    mx = max(logits)
    e = [math.exp(z - mx) for z in logits]
    s = sum(e)
    p = [x / s for x in e]
    if temperature == 1.0:
        return p
    logs = [math.log(x) for x in p]
    mx = max(logs)
    w = [math.exp((l - mx) / temperature) for l in logs]
    s = sum(w)
    return [x / s for x in w]


def expected_answers(req):
    out = {}
    for j, (field, q) in enumerate(req["questions"].items()):
        opts = reference_options(q)
        k = len(opts)
        logits = [(j + 1) * 0.5 + i * 0.25 for i in range(k)]
        p = scaled_probs(logits, 1.5)
        best = min(range(k), key=lambda i: (-p[i], opts[i][0]))
        probs = {value: p[i] for i, (value, _) in enumerate(opts)}
        a = {"type": q["type"], "probabilities": probs, "confidence": p[best]}
        if q["type"] == "noul":
            a["noul"] = probs["yes"]
        elif q["type"] == "score":
            a["score"] = sum(float(v) * probs[v] for v in probs)
            a["legend"] = dict(opts)
        else:
            a["choice"] = opts[best][0]
        a["source"] = "local"
        a["decision"] = opts[best][0]
        out[field] = a
    return out


CASES = [
    {"state": {"ticket": "I was charged twice for order #4411."},
     "questions": {
         "team": {"type": "choice", "instructions": "Which team?",
                  "criteria": {"billing": "Payments and refunds", "shipping": "Delivery"}},
         "urgent": {"type": "noul", "instructions": "Urgent?"},
         "severity": {"type": "score", "instructions": "How severe?", "criteria": ["cosmetic", "annoying", "blocks"]}}},
    {"state": [1, 2.0, 1e5, -0, {"a": "\"quoted\"\n\\", "b": False}, None],  # noqa: E741
     "questions": {"only": {"type": "choice", "instructions": "Pick one",
                            "criteria": {"x": "the x option", "y": "the y option"}}}},
    {"state": "unicode 中文 🚀 end   ",
     "questions": {"q": {"type": "noul", "instructions": "yes or no?", "criteria": {"yes": "affirm", "no": "deny"}}}},
]


def test_prompts_markers_and_answers(driver, folder):
    bodies = [json.dumps(c, ensure_ascii=False) for c in CASES]
    for req, (kind, body, ids_s, want_s) in zip(CASES, ask(driver, folder, bodies), strict=True):
        assert kind == "OK", body
        resp = json.loads(body)
        ids = [int(x) for x in ids_s.split()[1:]]
        want = [int(x) for x in want_s.split()[1:]]
        assert ids_text(ids) == reference_prompt(req)
        markers = [i for i, t in enumerate(ids) if t == MARKER_ID]
        assert want == [i - 1 for i in markers]
        want_answers = expected_answers(req)
        assert resp["answers"].keys() == want_answers.keys()
        for field, a in resp["answers"].items():
            w = want_answers[field]
            assert a.keys() == w.keys()
            assert a["type"] == w["type"]
            assert a["source"] == "local"
            if "choice" in w:
                assert a["choice"] == w["choice"]
            if "decision" in a:
                assert a["decision"] == w["decision"]
            if "legend" in w:
                assert a["legend"] == w["legend"]
            for key in ("confidence", "noul", "score"):
                if key in w:
                    assert a[key] == pytest.approx(w[key], abs=1e-6)
            assert a["probabilities"].keys() == w["probabilities"].keys()
            for k, v in w["probabilities"].items():
                assert a["probabilities"][k] == pytest.approx(v, abs=1e-6)
        assert resp["usage"] == {"input_tokens": len(ids), "output_tokens": len(req["questions"]),
                                 "decision_count": len(req["questions"])}
        assert resp["calibration"] == {"method": "temperature-scaling", "temperature": 1.5}
        assert resp["model"] == "Sage-Test" and resp["attention_mode"] == "noncausal_full_attention"
        assert resp["backend"] == "rcdl"


def test_requests_that_are_refused(driver, folder):
    q = '{"q":{"type":"noul","instructions":"q"}}'
    bad = ["[]", '{"questions":' + q + "}", '{"state":"s"}', '{"state":"s","questions":{}}',
           '{"state":"s","questions":{"q":1}}', '{"state":"s","questions":{"q":{"type":"x","criteria":{"a":"b"}}}}',
           '{"state":"s","questions":{"q":{"type":"choice","criteria":["a","b"]}}}',
           '{"state":"s","questions":{"q":{"type":"score","criteria":{"nan":"x"}}}}',
           '{"state":"has <decision>","questions":' + q + "}",
           '{"state":"s","questions":{"q":{"type":"choice","criteria":{"a":"b"}}},"images":[123]}',
           '{"state":"s","questions":{"q":{"type":"choice","instructions":"q","criteria":{'
           + ",".join(f'"k{i}":"v{i}"' for i in range(len(SYMBOLS) + 1)) + "}}}}"]
    got = ask(driver, folder, bad)
    assert all(kind == "ERR" for kind, *_rest in got), got


def test_temperature_is_applied_before_probabilities_can_underflow(driver, folder, tmp_path):
    for name in ("tokenizer.json", "model.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    config = json.loads((folder / "model.json").read_text())
    config["decision"]["temperature"] = 120.0
    (tmp_path / "model.json").write_text(json.dumps(config))
    question = {"state": "x", "questions": {"q": {"type": "noul"}}}
    r = subprocess.run([driver, tmp_path, "--wide"], input=json.dumps(question) + "\n",
                       text=True, capture_output=True, check=True)
    a = json.loads(r.stdout.split("\t")[0][3:])["answers"]["q"]
    assert a["noul"] == pytest.approx(1 / (1 + math.exp(-1)), abs=1e-8)
    assert a["probabilities"]["no"] == pytest.approx(1 / (1 + math.exp(1)), abs=1e-8)


@pytest.mark.parametrize("change", [{"marker_token_id": 42}, {"temperature": 0}, {"format": "sage-decision-unknown"}])
def test_wrong_decision_metadata(driver, folder, tmp_path, change):
    config = json.loads((folder / "model.json").read_text())
    config["decision"].update(change)
    (tmp_path / "model.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_bytes((folder / "tokenizer.json").read_bytes())
    r = subprocess.run([driver, tmp_path], input="", text=True, capture_output=True)
    assert r.returncode == 1 and "RCDL sage" in r.stderr

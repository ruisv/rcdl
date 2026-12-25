"""StartLuxDecider (src/llm/startlux.cc) against the reference package: the prompts (through a stand-in
model whose logits are the prompt's CRC-32), the knock-out of long choice lists and the answers.

startlux_reference.json holds requests with the answers of StartLux-Decision's own prompt.py and readout.py
(github.com/StartLuxLabs/StartLux-Decision, Apache-2.0), the prompts rendered with the qwen3.5 template."""
import json
import subprocess
from pathlib import Path

import pytest
from _cxx import build

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "startlux_reference.json").read_text(encoding="utf-8"))
CONFIG = {"temperature_by_type": {"choice": 1.25, "noul": 0.8, "score": 2.0},
          "wide_choice": {"group": 25, "keep": 3, "residual": 0.001}}


def _byte_chars():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in keep]
    return {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(other)}}


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bin") / "startlux_driver",
                 ["tests/native/startlux_driver.cc", "src/llm/chat_format.cc", "src/llm/tokenizer.cc",
                  "src/llm/image.cc", "src/core/status.cc"])


def folder(d, decision=None, config=CONFIG):
    """A model directory without a model: a token per byte."""
    (d / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [], "normalizer": None, "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        "model": {"type": "BPE", "vocab": {c: b for b, c in _byte_chars().items()}, "merges": []}}))
    (d / "decision_config.json").write_text(json.dumps(config))
    (d / "model.json").write_text(json.dumps({
        "tokenizer": {"file": "tokenizer.json", "chat_dialect": "qwen3.5"},
        "decision": decision or {"config": "decision_config.json", "prompt_attention": "bidirectional"}}))
    return d


def ask(driver, d, bodies):
    r = subprocess.run([str(driver), str(d)], input="".join(b + "\n" for b in bodies).encode(), capture_output=True)
    assert r.returncode == 0, r.stderr
    return [line.split(" ", 1) for line in r.stdout.decode("utf-8").split("\n")[:-1]]


def same(got, want):
    if isinstance(want, dict):
        return got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    if isinstance(want, float) and not isinstance(got, (bool, str)) and got is not None:
        return abs(got - want) <= 1e-9
    return got == want


def test_answers_are_the_references(driver, tmp_path):
    bodies = [json.dumps({"none_check": False, **c["request"]}, ensure_ascii=False) for c in CASES]
    for c, (kind, text) in zip(CASES, ask(driver, folder(tmp_path), bodies), strict=True):
        if "error" in c:
            assert kind == "ERR", (c, text)
            continue
        assert kind == "OK", (c, text)
        got = json.loads(text)
        assert same(got["answers"]["q"], c["answer"]), (c, text)
        # (a question with one option reads nothing)
        assert got["usage"] == {"input_tokens": c["tokens"], "output_tokens": 0}, (c, text)


def test_requests_that_are_refused(driver, tmp_path):
    q = '"questions":{"q":{"instructions":"q","criteria":["a","b"]}}'
    bad = ["", "[]", "{", '{"questions":{}}', '{"questions":{"q":1}}', "{" + q + ',"think_mode":"always"}',
           "{" + q + ',"think_budget":1e99}', "{" + q + ',"think_budget":0}', "{" + q + ',"gate":NaN}',
           "{" + q + ',"images":["AAAA"]}', '{"state":' + "[" * 5000 + "]" * 5000 + "," + q + "}", "{" + q + "} x"]
    got = ask(driver, folder(tmp_path), bad)
    # A budget past every context is one past the context; the others are errors.
    assert [k for k, _ in got] == ["OK" if "1e99" in b else "ERR" for b in bad], got


@pytest.mark.parametrize("config", [{}, {"temperature_by_type": {"choice": 0}}, {**CONFIG, "max_options_per_pass": 25},
                                    {**CONFIG, "wide_choice": {"group": 1e30}}, {**CONFIG, "auto_think": {}},
                                    {**CONFIG, "letter_token_ids": [1e12] * 26}, {**CONFIG, "letter_token_ids": [1] * 26}])
def test_folders_that_are_refused(driver, tmp_path, config):
    r = subprocess.run([str(driver), str(folder(tmp_path, config=config))], input=b"", capture_output=True)
    assert r.returncode == 1, r.stderr

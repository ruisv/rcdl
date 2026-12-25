"""The C++ chat templates (src/llm/chat_format.cc) against the Python reference
(python/rcdl/llm/_chatfmt.py), byte for byte, for every dialect.

Compiles ``tests/native/chatfmt_driver.cc`` with the real implementation and
renders the same conversations (messages, tools, thinking, tool calls and
results, the templates' error cases) through both; the Python module is the
one tests/test_llm_chatfmt.py holds to the checkpoints' Jinja templates.
Pure logic: runs anywhere with a C++17 compiler.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from _cxx import build

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rcdl_llm_chatfmt_cpp_ref", ROOT / "python" / "rcdl" / "llm" / "_chatfmt.py")
cf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cf
_spec.loader.exec_module(cf)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bin") / "chatfmt_driver",
                 ["src/llm/chat_format.cc", "tests/native/chatfmt_driver.cc", "src/core/status.cc"])


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "查询城市天气 (weather by city)",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "城市名"},
        "days": {"type": "integer"}, "metric": {"type": "boolean"}, "ratio": {"type": "number"}},
        "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "now", "description": "Current time.",
                                          "parameters": {"type": "object", "properties": {}}}}
DEFERRED = {"type": "function", "function": {"name": "later", "description": "Deferred.", "defer_loading": True,
                                              "parameters": {"type": "object", "properties": {}}}}

CASES = [
    ([{"role": "user", "content": "你好"}], None),
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None),
    ([{"role": "system", "content": ""}, {"role": "user", "content": "Hi"}], None),
    ([{"role": "system", "content": "  sys \n"}, {"role": "user", "content": "\n hi  "}], None),
    ([{"role": "developer", "content": "dev rule"}, {"role": "user", "content": "Hi"}], None),
    ([{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"},
      {"role": "user", "content": "And 2+2?"}], None),
    ([{"role": "user", "content": "Q1"},
      {"role": "assistant", "content": "<think>\nhmm\n</think>\n\nA1"},
      {"role": "user", "content": "Q2"}], None),
    ([{"role": "user", "content": "Q1"},
      {"role": "assistant", "content": "A1", "reasoning_content": "hmm"},
      {"role": "user", "content": "Q2"}], None),
    ([{"role": "user", "content": "Q1"},
      {"role": "assistant", "content": "A1", "reasoning_content": "hmm"}], None),
    ([{"role": "user", "content": "北京天气？"}], [WEATHER]),
    ([{"role": "system", "content": "You are a weather bot."}, {"role": "user", "content": "Weather in Paris?"}],
     [WEATHER, CLOCK]),
    ([{"role": "user", "content": "北京和上海天气？"},
      {"role": "assistant", "content": "", "tool_calls": [
          {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 2}}},
          {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "上海", "metric": True}}}]},
      {"role": "tool", "tool_call_id": "c1", "content": "晴，25°C"},
      {"role": "tool", "tool_call_id": "c2", "content": "{\"sky\": \"rain\"}"}], [WEATHER]),
    ([{"role": "user", "content": "Time?"},
      {"role": "assistant", "content": "", "tool_calls": [
          {"type": "function", "function": {"name": "now", "arguments": {}}}]},
      {"role": "tool", "content": "12:00"},
      {"role": "assistant", "content": "It is noon."},
      {"role": "user", "content": "Thanks! And tomorrow's weather in 杭州?"}], [CLOCK, WEATHER]),
    ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "tool_calls": [
        {"type": "function", "function": {"name": "now", "arguments": {"x": [1, 2.5, None, True, "s"],
                                                                        "o": {"a": 1}}}}]}], [CLOCK, DEFERRED]),
    ([{"role": "user", "content": "tool call string"}, {"role": "assistant", "content": "ok", "tool_calls": [
        {"type": "function", "function": {"name": "now", "arguments": "{}"}}]},
      {"role": "tool", "content": "<tool_response>already</tool_response>"}], [CLOCK]),
    ([{"role": "user", "content": "text with <tool_call> inside"}], None),
    ([{"role": "user", "content": "multi\nline\n  indented\tcontent"}], None),
    ([{"role": "user", "content": "  <tool_response>x</tool_response>  "}, {"role": "user", "content": "real"}], None),
    ([{"role": "user", "content": "tool_call empty arguments"},
      {"role": "assistant", "content": "", "tool_calls": [
          {"type": "function", "function": {"name": "now", "arguments": ""}}]}], [CLOCK]),
    ([{"role": "user", "content": "\x1c\u3000numbers\x85 "}, {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "now", "arguments": {
            "a": 100000.0, "b": 0.0001, "c": 1e16, "d": 1e-05, "e": 12345678901234567890, "f": -0.0, "g": 1.5e300,
            "h": "\u2028\x7f\x01\"\\\n", "i": {}, "j": [], "k": -3, "l": [[1.0], {"x": None}]}}}]}], [CLOCK]),
]
DIALECTS = ["", "qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5", "lfm3", "paddleocr_vl", "minicpm", "nanbeige", "spark"]


def _requests():
    reqs, expect = [], []
    for dialect in DIALECTS:
        for msgs, tools in CASES:
            if dialect == "paddleocr_vl":
                tools = None    # its template has no tools; the tool cases test that
            for thinking in ([False, True] if dialect in ("qwen3", "qwen3.5", "lfm3", "minicpm", "nanbeige", "spark") else [False]):
                msgs_for_driver = json.loads(json.dumps(msgs))
                for m in msgs_for_driver:
                    for tc in m.get("tool_calls", []):
                        fn = tc.get("function", tc)
                        if not isinstance(fn.get("arguments"), str):
                            fn["arguments"] = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                req = {"dialect": dialect, "thinking": thinking, "messages": msgs_for_driver}
                if tools is not None:
                    req["tools_json"] = [json.dumps(t, ensure_ascii=False) for t in tools]
                reqs.append(req)
                try:
                    h, op = cf.ChatFormat(dialect=dialect).render(json.loads(json.dumps(msgs)), tools=tools,
                                                                   enable_thinking=thinking)
                    expect.append(("OK", h + op))
                except cf.ChatError as e:
                    expect.append(("ERR", str(e)))
    return reqs, expect


def test_rendering_matches_python(driver):
    reqs, expect = _requests()
    proc = subprocess.run([str(driver)], input="\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n",
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == len(reqs)
    for req, want, line in zip(reqs, expect, lines):
        kind, text = line.split(" ", 1)
        got = bytes.fromhex(text).decode("utf-8") if text else ""
        if want[0] == "OK":
            assert kind == "OK", f"{req['dialect']} {req['thinking']} {req['messages']}: C++ raised {got!r}"
            assert got == want[1], f"{req['dialect']} {req['thinking']} {req['messages']}:\nwant {want[1]!r}\n got {got!r}"
        else:
            assert kind == "ERR", f"{req['dialect']}: C++ accepted a conversation Python refuses: {got!r}"


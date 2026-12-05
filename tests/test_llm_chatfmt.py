"""rcdl.llm._chatfmt against the template it stands in for.

Every rendering is compared byte for byte with jinja2 rendering the model's own Hugging
Face chat template (tests/fixtures/chat_templates/), in an environment set up as
transformers sets it up. Pure Python: runs anywhere jinja2 is installed.
"""
import importlib.util
import json
import pathlib
import sys

import pytest

jinja2 = pytest.importorskip("jinja2")
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "chat_templates"


def _load_chatfmt():
    # By file: `import rcdl` needs the compiled extension, this module does not.
    spec = importlib.util.spec_from_file_location("rcdl_llm_chatfmt", ROOT / "python" / "rcdl" / "llm" / "_chatfmt.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # (dataclasses look their module up there)
    spec.loader.exec_module(mod)
    return mod


cf = _load_chatfmt()


def _env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


ENV = _env()
TEMPLATE = (FIXTURES / "qwen3.5.jinja").read_text(encoding="utf-8")


def _hf(messages, tools=None, enable_thinking=False):
    kw = {"messages": messages, "add_generation_prompt": True, "enable_thinking": enable_thinking}
    if tools is not None:
        kw["tools"] = tools
    return ENV.from_string(TEMPLATE).render(**kw)


def _ours(messages, tools=None, enable_thinking=False):
    history, opener = cf.ChatFormat(dialect="qwen3.5").render(messages, tools=tools, enable_thinking=enable_thinking)
    return history + opener


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "查询城市天气 (weather by city)",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "城市名"},
        "days": {"type": "integer"}, "metric": {"type": "boolean"}},
        "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "now", "description": "Current time.",
                                          "parameters": {"type": "object", "properties": {}}}}

CASES = {
    "one user": ([{"role": "user", "content": "你好"}], None),
    "system + user": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None),
    "empty system": ([{"role": "system", "content": ""}, {"role": "user", "content": "Hi"}], None),
    "multi-turn": ([{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"},
                    {"role": "user", "content": "And 2+2?"}], None),
    "thinking kept inline in history": (
        [{"role": "user", "content": "Q1"},
         {"role": "assistant", "content": "<think>\nhmm\n</think>\n\nA1"},
         {"role": "user", "content": "Q2"}], None),
    "padded contents": ([{"role": "system", "content": "  sys \n"}, {"role": "user", "content": "\n hi  "}], None),
    "tools, no system": ([{"role": "user", "content": "北京天气？"}], [WEATHER]),
    "tools + system": ([{"role": "system", "content": "You are a weather bot."},
                        {"role": "user", "content": "Weather in Paris?"}], [WEATHER, CLOCK]),
    "tool loop": ([{"role": "user", "content": "北京和上海天气？"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c1", "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 2}}},
                       {"id": "c2", "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "上海", "metric": True}}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "晴，25°C"},
                   {"role": "tool", "tool_call_id": "c2", "content": "{\"sky\": \"rain\"}"}], [WEATHER]),
    "finished tool turn, next question": (
        [{"role": "user", "content": "Time?"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"type": "function", "function": {"name": "now", "arguments": {}}}]},
         {"role": "tool", "content": "12:00"},
         {"role": "assistant", "content": "It is noon."},
         {"role": "user", "content": "Thanks! And tomorrow's weather in 杭州?"}], [CLOCK, WEATHER]),
}


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_rendering_matches_the_template(case, thinking):
    messages, tools = CASES[case]
    try:
        want = _hf(json.loads(json.dumps(messages)), tools, thinking)
    except jinja2.exceptions.TemplateError:
        with pytest.raises(cf.ChatError):
            _ours(messages, tools, thinking)
        return
    assert _ours(messages, tools, thinking) == want


def test_thinking_is_split_out_of_the_reply():
    # With thinking on, the prompt opens the think block: the reply starts inside it.
    m = cf.ChatFormat(dialect="qwen3.5").parse_reply("Let me add.\n</think>\n\n2", enable_thinking=True)
    assert m["reasoning_content"] == "Let me add." and m["content"] == "2"


def test_a_reply_without_thinking_is_all_content():
    m = cf.ChatFormat(dialect="qwen3.5").parse_reply("Paris.")
    assert m["content"] == "Paris." and "reasoning_content" not in m

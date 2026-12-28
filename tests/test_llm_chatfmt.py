"""rcdl.llm._chatfmt against the template it stands in for.

Every rendering is compared byte for byte with jinja2 rendering the model's own Hugging
Face chat template (tests/fixtures/chat_templates/), in an environment set up as
transformers sets it up. Pure Python: runs anywhere jinja2 is installed.
"""
import importlib.util
import json
import os
import pathlib
import sys

import pytest

jinja2 = pytest.importorskip("jinja2")
import jinja2.ext  # noqa: E402
import jinja2.nodes  # noqa: E402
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


@pytest.mark.parametrize("dialect", ["", "qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5", "lfm3", "minicpm", "nanbeige", "spark"])
def test_a_developer_message_is_the_system_message(dialect):
    """OpenAI's developer role, which clients written for its newer models send in place of system:
    the same prompt as a system message, in every dialect; where a system message has to come first,
    so does a developer message."""
    fmt = cf.ChatFormat(dialect=dialect)
    later = [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Be brief."},
             {"role": "user", "content": "Again?"}]
    for messages, tools in (CASES["system + user"], CASES["empty system"], CASES["tools + system"], (later, None)):
        if tools and not fmt.tool_format:
            continue
        dev = [dict(m, role="developer") if m["role"] == "system" else m for m in messages]
        try:
            want = fmt.render(messages, tools=tools)
        except cf.ChatError:
            with pytest.raises(cf.ChatError, match="must come first"):
                fmt.render(dev, tools=tools)
            continue
        assert fmt.render(dev, tools=tools) == want
    with pytest.raises(cf.ChatError, match="system, developer, user, assistant or tool"):
        fmt.render([{"role": "critic", "content": "?"}])


# ── LFM3 ──────────────────────────────────────────────────────────────────────────────
# The template belongs to the model (its own license): read from the converted model directory
# (RCDL_LLM_LFM3) or the checkpoint's template file (RCDL_LFM3_TEMPLATE); skipped without either.
def _lfm3_template():
    path = os.environ.get("RCDL_LFM3_TEMPLATE") or (
        os.path.join(os.environ["RCDL_LLM_LFM3"], "chat_template.jinja") if os.environ.get("RCDL_LLM_LFM3") else "")
    if not path or not os.path.isfile(path):
        pytest.skip("no LFM3 chat template: set RCDL_LLM_LFM3 to a converted LFM3 model directory")
    return pathlib.Path(path).read_text(encoding="utf-8")


class _Generation(jinja2.ext.Extension):
    """transformers' {% generation %}...{% endgeneration %} block, rendered as its body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _lfm3_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", _Generation])
    env.filters["tojson"] = ENV.filters["tojson"]
    env.globals["raise_exception"] = ENV.globals["raise_exception"]
    return env


def _args_as_objects(messages):
    """The template wants tool-call arguments as objects; OpenAI clients send JSON strings."""
    out = json.loads(json.dumps(messages))
    for m in out:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
    return out


SEARCH = {"type": "function", "function": {"name": "search_docs", "description": "Search the manuals.",
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                                           "defer_loading": True}}
LFM3_CASES = dict(CASES)
LFM3_CASES.update({
    "reasoning_content after the last question": (
        [{"role": "user", "content": "2+2?"},
         {"role": "assistant", "content": "4", "reasoning_content": "Two and two."}], None),
    "reasoning_content before it": (
        [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "reasoning_content": "Two and two."},
         {"role": "user", "content": "3+3?"}], None),
    "reasoning_content null": ([{"role": "user", "content": "Hi"},
                                {"role": "assistant", "content": "Hello", "reasoning_content": None}], None),
    "text parts": ([{"role": "user", "content": [{"type": "text", "text": "Part one, "},
                                                  {"type": "text", "text": "part two."}]}], None),
    "content before a call": (
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "content": "Let me check.", "tool_calls": [
             {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
         {"role": "tool", "tool_call_id": "a", "content": "-3 C"}], [WEATHER]),
    "arguments of every kind": (
        [{"role": "user", "content": "Plan it."},
         {"role": "assistant", "content": None, "tool_calls": [
             {"type": "function", "function": {"name": "get_weather", "arguments": {
                 "city": "Rome", "days": 3, "metric": False, "ratio": 0.25, "none": None, "list": [1, "a"],
                 "obj": {"k": "v"}}}}]}], [WEATHER]),
    "one call's results merged": (
        [{"role": "user", "content": "Time?"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "t", "type": "function", "function": {"name": "now", "arguments": {}}}]},
         {"role": "tool", "tool_call_id": "t", "content": "12:00"},
         {"role": "tool", "tool_call_id": "t", "content": "UTC"}], [CLOCK]),
    "tool result as parts": (
        [{"role": "user", "content": "Time?"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "t", "type": "function", "function": {"name": "now", "arguments": {}}}]},
         {"role": "tool", "tool_call_id": "t", "content": [{"type": "text", "text": "12:00"},
                                                           {"type": "text", "text": "UTC"}]}], [CLOCK]),
    "tool result as an object": (
        [{"role": "user", "content": "Time?"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"type": "function", "function": {"name": "now", "arguments": {}}}]},
         {"role": "tool", "content": {"time": "12:00", "zone": "UTC"}}], [CLOCK]),
    "deferred tools": (
        [{"role": "user", "content": "How do I reset it?"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "s", "type": "function", "function": {"name": "now", "arguments": {}}}]},
         {"role": "tool", "tool_call_id": "s", "content": [{"type": "tool_reference", "name": "search_docs"}]}],
        [CLOCK, SEARCH]),
    "a later turn after tools": (
        [{"role": "system", "content": "运维助手。"}, {"role": "user", "content": "现在几点？"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "n", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
         {"role": "tool", "tool_call_id": "n", "content": "08:30"},
         {"role": "assistant", "content": "现在是 8:30。", "reasoning_content": "工具说 08:30。"},
         {"role": "user", "content": "谢谢！"}], [CLOCK]),
})


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("case", list(LFM3_CASES))
def test_lfm3_rendering_matches_the_template(case, thinking):
    template = _lfm3_env().from_string(_lfm3_template())
    messages, tools = LFM3_CASES[case]
    kw = {"messages": _args_as_objects(messages), "add_generation_prompt": True, "enable_thinking": thinking,
          "bos_token": "<|startoftext|>"}
    if tools is not None:
        kw["tools"] = tools
    try:
        want = template.render(**kw)
    except jinja2.exceptions.TemplateError:
        with pytest.raises(cf.ChatError):
            cf.ChatFormat(dialect="lfm3").render(messages, tools=tools, enable_thinking=thinking)
        return
    history, opener = cf.ChatFormat(dialect="lfm3").render(messages, tools=tools, enable_thinking=thinking)
    assert history + opener == want


def test_lfm3_replies_split_thinking_and_parse_calls():
    fmt = cf.ChatFormat(dialect="lfm3")
    m = fmt.parse_reply("Two plus two.</think>4", enable_thinking=True)  # the prompt opened the block
    assert m["reasoning_content"] == "Two plus two." and m["content"] == "4"
    m = fmt.parse_reply("<tool_call>\n<function=get_weather>\n<parameter=city>\n北京\n</parameter>\n"
                        "</function>\n</tool_call>", tools=[WEATHER])
    assert m["content"] is None and m["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"city": "北京"}


@pytest.mark.parametrize("dialect", ["qwen3", "qwen3.5", "lfm3", "minicpm", "nanbeige", "spark"])
@pytest.mark.parametrize("step", [1, 7, 10**6])
def test_a_call_is_read_back_as_the_template_writes_it(dialect, step):
    """What the dialect renders for an assistant's two calls, streamed back as a reply."""
    tools = [{"type": "function", "function": {"name": "find", "parameters": {"type": "object", "properties": {
        "text": {"type": "string"}, "n": {"type": "integer"}, "on": {"type": "boolean"},
        "tags": {"type": "array"}}}}}]
    calls = [{"text": "a <b> & c\nd", "n": 3, "on": True, "tags": ["x"]}, {"text": "北京", "n": -1}]
    fmt = cf.ChatFormat(dialect=dialect)
    ask = [{"role": "user", "content": "q"}]
    h, _ = fmt.render(ask + [{"role": "assistant", "content": "Looking.", "tool_calls": [
        {"function": {"name": "find", "arguments": c}} for c in calls]}], tools=tools)
    reply = h[h.rindex("Looking."):]
    for end in ("<|im_end|>\n", "<｜end▁of▁sentence｜>"):
        reply = reply.removesuffix(end)
    rs = fmt.reply_stream(tools=tools)
    parts = [p for i in range(0, len(reply), step) for p in rs.feed(reply[i:i + step])] + rs.finish()
    assert "".join(t for _, t in parts).strip() == "Looking."
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in rs.tool_calls] == [
        ("find", c) for c in calls]


@pytest.mark.parametrize("dialect,text", [
    ("minicpm", '<function name="find"><param name="text">a'), ("minicpm", '<function name="find"><![CDATA[</function>'),
    ("minicpm", '<function name="f">' + "<![CDATA[" * 2000), ("spark", "<tool_call>find<arg_key>text</arg_key>"),
    ("spark", "<tool_call>" + "<arg_key>a</arg_key><arg_value>" * 500)])
def test_a_call_that_is_cut_off_stays_text(dialect, text):
    m = cf.ChatFormat(dialect=dialect).parse_reply(text, tools=[WEATHER])
    assert m["content"] == text and "tool_calls" not in m


@pytest.mark.parametrize("text,want", [
    ("['Santa Barbara', \"L'Aquila\"]", ["Santa Barbara", "L'Aquila"]), ('["a", true]', ["a", True]),
    ("{'k': [1, None, True], 'o': {'x': -1.5}}", {"k": [1, None, True], "o": {"x": -1.5}}), (" ['a'] ", ["a"]),
    # what JSON cannot say, or is cut off, or is no literal, stays the text it was
    ("{'a', 'b'}", None), ("('a', 'b')", None), ("[('a', 1)]", None), ("{1: 'a'}", None), ("[b'a']", None),
    ("['a', 1e999]", None), ("['a', ", None), ("[" * 3000, None), ("[open('x')]", None), ("Paris", None)])
def test_minicpm_writes_lists_and_objects_as_python_does(text, want):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "v": {"type": ["array", "object"]}, "s": {"type": "string"}}}}}]
    m = cf.ChatFormat(dialect="minicpm").parse_reply(
        f'<function name="f"><param name="v">{text}</param><param name="s">{text}</param></function>', tools=tools)
    args = json.loads(m["tool_calls"][0]["function"]["arguments"])
    assert args == {"v": text if want is None else want, "s": text}  # (a string parameter is never read)


def test_qwen3_instruct_has_no_think_block_in_opener():
    fmt = cf.ChatFormat(dialect="qwen3-instruct")
    assert not fmt.thinks and fmt.tool_format == "hermes"
    assert fmt.opener(False) == "<|im_start|>assistant\n"
    assert fmt.opener(True) == "<|im_start|>assistant\n"
    history, opener = fmt.render([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "<|vision_start|><|image_pad|><|vision_end|>Hi"}]},
    ])
    assert history + opener == (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Hi<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

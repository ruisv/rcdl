"""Conversations in, prompt text out; reply text in, an OpenAI-style message out — per
template family.

A caller has to turn an OpenAI ``messages[]`` array into the exact prompt the model was
trained on, and turn the reply back into ``content`` / ``reasoning_content`` /
``tool_calls``. The checkpoints' Jinja templates decide both, and they differ in more than
their tool syntax:

  * ``qwen2.5``         a default system prompt when none is given, tools or not;
  * ``qwen3``           (Qwen3, Qwen3-Thinking-2507) the assistant's thinking is kept in the
                        history only after the last user question, and dropped before it;
  * ``qwen3-instruct``  (Qwen3-Instruct-2507, Qwen3-VL) the same without any thinking;
  * ``qwen3.5``         XML tool calls, the system prompt after the tool instructions, every
                        message stripped, and a think block on every assistant turn after
                        the last question.
  * ``lfm3``            (LiquidAI LFM3) a BOS first, the tools as bare function objects in the
                        system prompt, XML tool calls, tool results under their own ``tool`` role
                        (consecutive results of one call merged), deferred tools, the thinking of
                        earlier turns dropped, and a generation prompt that opens the think block
                        (``<think>``) or closes it at once (``<think></think>``).
  * ``paddleocr_vl``    (PaddleOCR-VL's ERNIE template) ``<|begin_of_sentence|>`` first, then
                        ``User: `` turns with the message's images ahead of its text, ``Assistant:\n``
                        replies closed by ``</s>``, system text on lines of its own; no tools, no
                        thinking.
  * ``minicpm``         (MiniCPM5) a BOS first, ChatML turns, an empty think block on assistant
                        turns without one, XML function calls ``<function name=...><param ...>``
                        and tool results in their own user-shaped turn.
  * ``nanbeige``        (Nanbeige4.3) a default system turn, every assistant turn with a
                        ``<think>`` block, XML tool calls, tool results under the user role.
  * ``spark``           (Spark-X2.6) ``<｜start▁of▁sentence｜>`` turns with <|System|>, <|User|>,
                        <|Bot|>, <|Tool|> markers, a think channel and Spark's tool-call tags.

The first three call tools in the Hermes format (``<tool_call>{json}</tool_call>``).
Without a dialect a model gets plain ChatML: no tools, no reasoning split. No Jinja at
runtime: tests/test_llm_chatfmt.py renders the checkpoint's own template with jinja2 and
requires these renderings to match it byte for byte.
"""
from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass
from typing import Optional

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
MINICPM_OPEN = "<function name="
DIALECTS = ("qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5", "lfm3", "paddleocr_vl", "minicpm",
            "nanbeige", "spark")
LFM_BOS = "<|startoftext|>"
ERNIE_CLS, ERNIE_EOS = "<|begin_of_sentence|>", "</s>"
_VISION = {"image": "<|vision_start|><|image|><|vision_end|>", "video": "<|vision_start|><|video|><|vision_end|>"}
_CLOSED_THINK = "<think>\n\n</think>\n\n"

_HERMES_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>")
_HERMES_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name "
                "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
_XML_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
_XML_TAIL = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO "
    "suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your "
    "function call in natural language BEFORE the function call, but NOT after\n- If there is "
    "no function call available, answer the question like normal with your current knowledge "
    "and do not tell the user about function calls\n</IMPORTANT>")


class ChatError(ValueError):
    """A conversation this format cannot render — the caller's error (an HTTP 400)."""


def _tojson(x) -> str:
    # HF's `tojson` filter: json.dumps with ensure_ascii off and default separators.
    return json.dumps(x, ensure_ascii=False)


def _text(content) -> str:
    """OpenAI content (a string, None, or text parts) as one string. Images never reach
    here: the text path refuses them and the VLM path renders its own turns."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict) and p.get("type", "text") == "text":
                out.append(p.get("text", "") or "")
            else:
                raise ChatError("only text content parts can be rendered here")
        return "".join(out)
    raise ChatError("message content must be a string, null, or an array of parts")


def _calls(msg: dict) -> list:
    """An assistant message's tool calls as [(name, arguments-dict)]. OpenAI sends the
    arguments as a JSON string; the templates want the object."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", tc) if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ChatError("a tool call needs function.name")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as e:
                raise ChatError(f"tool call {fn['name']!r}: arguments are not JSON ({e})")
        if not isinstance(args, dict):
            raise ChatError(f"tool call {fn['name']!r}: arguments must be a JSON object")
        out.append((fn["name"], args))
    return out


def _split_think(content: str) -> tuple[str, str]:
    """The templates' own split of an assistant message that carries its thinking inline."""
    if THINK_CLOSE not in content:
        return "", content
    reasoning = content.split(THINK_CLOSE)[0].rstrip("\n").split(THINK_OPEN)[-1].lstrip("\n")
    return reasoning, content.split(THINK_CLOSE)[-1].lstrip("\n")


@dataclass
class ChatFormat:
    dialect: str = ""                 # "" = plain ChatML
    system: str = ""                  # default system prompt (the template's own)
    think_on: str = ""                # generation prompt tail with thinking on / off
    think_off: str = _CLOSED_THINK

    @classmethod
    def from_config(cls, chat: dict) -> "ChatFormat":
        """From a session's `chat_config` (model.json's chat block)."""
        d = chat.get("dialect") or ""
        if d and d not in DIALECTS:
            raise ChatError(f"unknown chat dialect {d!r}")
        return cls(dialect=d, system=chat.get("system", "") or "",
                   think_on=chat.get("think_on", ""), think_off=chat.get("think_off", _CLOSED_THINK))

    # ── what the format can do ────────────────────────────────────────────────────────
    @property
    def tool_format(self) -> str:
        """"hermes", "xml", or "" when this model has no tool-calling format."""
        if self.dialect == "paddleocr_vl":
            return ""
        if self.dialect == "minicpm":
            return "minicpm"
        if self.dialect == "spark":
            return "spark"
        return "xml" if self.dialect in ("qwen3.5", "lfm3", "nanbeige") else ("hermes" if self.dialect else "")

    @property
    def thinks(self) -> bool:
        """Whether replies may carry a <think> block to split into reasoning_content."""
        return self.dialect in ("qwen3", "qwen3.5", "lfm3", "minicpm", "nanbeige", "spark")

    def opener(self, enable_thinking: bool) -> str:
        """The generation prompt: the assistant marker plus the template's think tail."""
        if self.dialect == "paddleocr_vl":     # (it does not think: enable_thinking changes nothing)
            return "Assistant:\n"
        if self.dialect == "spark":
            return "<｜start▁of▁sentence｜><|Bot|>" + ("<think>" if enable_thinking else "</think>")
        if self.dialect == "qwen3-instruct":
            tail = ""
        elif self.dialect in ("qwen3.5", "minicpm", "nanbeige"):   # the templates' own, whatever the manifest says
            tail = "<think>\n" if enable_thinking else _CLOSED_THINK
        elif self.dialect == "lfm3":
            tail = THINK_OPEN if enable_thinking else THINK_OPEN + THINK_CLOSE
        else:
            tail = self.think_on if enable_thinking else self.think_off
        return IM_START + "assistant\n" + tail

    # ── rendering ─────────────────────────────────────────────────────────────────────
    def render(self, messages: list, *, tools: Optional[list] = None,
               enable_thinking: bool = False) -> tuple[str, str]:
        """(history, opener). Only `history` is stable across turns — next turn the opener's
        position holds the reply — so only it is cacheable."""
        if not isinstance(messages, list) or not messages:
            raise ChatError("messages[] required")
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise ChatError("each message needs a role of system, developer, user, assistant or tool")
        # OpenAI's developer role is the system prompt by another name (clients written for its newer
        # models send it); the templates know only system.
        messages = [dict(m, role="system") if m["role"] == "developer" else m for m in messages]
        if self.dialect == "lfm3":            # (its template takes content parts itself)
            if tools and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
                raise ChatError("tools must be an array of objects")
            return self._render_lfm3(messages, tools), self.opener(enable_thinking)
        if self.dialect == "paddleocr_vl":    # (so does this one: a user turn's images go first)
            if tools:
                raise ChatError("this model declares no tool-calling format (chat.dialect), so "
                                "it cannot be given tools")
            return self._render_paddleocr_vl(messages), self.opener(enable_thinking)
        if self.dialect == "minicpm":
            if tools and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
                raise ChatError("tools must be an array of objects")
            return self._render_minicpm(messages, tools), self.opener(enable_thinking)
        # Content as one string up front, as an inference server hands it to a template: the templates
        # test `content is string`, and a text-parts array would otherwise render empty.
        messages = [dict(m, content=_text(m.get("content"))) for m in messages]
        if tools:
            if not self.tool_format:
                raise ChatError("this model declares no tool-calling format (chat.dialect), so "
                                "it cannot be given tools")
            if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
                raise ChatError("tools must be an array of objects")
        if not self.dialect:
            history = self._render_plain(messages)
        elif self.dialect == "qwen3.5":
            history = self._render_qwen35(messages, tools)
        elif self.dialect == "nanbeige":
            history = self._render_nanbeige(messages, tools)
        elif self.dialect == "spark":
            history = self._render_spark(messages, tools, enable_thinking)
        else:
            history = self._render_hermes(messages, tools)
        return history, self.opener(enable_thinking)

    def _render_plain(self, messages: list) -> str:
        # Plain ChatML: no default system, roles as given.
        return "".join(f"{IM_START}{m['role']}\n{_text(m.get('content'))}{IM_END}\n" for m in messages)

    def _system(self, messages: list) -> tuple[Optional[str], int]:
        if messages[0]["role"] == "system":
            return _text(messages[0].get("content")), 1
        return (self.system or None), 0

    def _render_hermes(self, messages: list, tools: Optional[list]) -> str:
        d = self.dialect
        out = []
        sys_text, _ = self._system(messages)
        if tools:
            out.append(IM_START + "system\n")
            if messages[0]["role"] == "system" or sys_text:   # an empty one still gets "\n\n"
                out.append(sys_text + "\n\n")
            out.append(_HERMES_HEAD + "".join("\n" + _tojson(t) for t in tools) + _HERMES_TAIL
                       + IM_END + "\n")
        elif sys_text is not None and (messages[0]["role"] == "system" or sys_text):
            out.append(IM_START + "system\n" + sys_text + IM_END + "\n")

        last_query = len(messages) - 1
        if d == "qwen3":
            for i in range(len(messages) - 1, -1, -1):
                m = messages[i]
                c = m.get("content")
                if m["role"] == "user" and isinstance(c, str) and not (
                        c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                    last_query = i
                    break

        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            content = _text(m.get("content"))
            if role == "user" or (role == "system" and i > 0):
                out.append(f"{IM_START}{role}\n{content}{IM_END}\n")
            elif role == "assistant":
                calls = _calls(m)
                if d == "qwen2.5":
                    if not calls:
                        out.append(f"{IM_START}assistant\n{content}{IM_END}\n")
                        continue
                    out.append(IM_START + "assistant" + ("\n" + content if content else ""))
                    for name, args in calls:
                        out.append('\n<tool_call>\n{"name": "' + name + '", "arguments": '
                                   + _tojson(args) + "}\n</tool_call>")
                    out.append(IM_END + "\n")
                    continue
                if d == "qwen3":
                    rc = m.get("reasoning_content")
                    if isinstance(rc, str):
                        reasoning = rc
                    else:
                        reasoning, content = _split_think(content)
                    if i > last_query and (i == n - 1 or reasoning):
                        out.append(IM_START + "assistant\n<think>\n" + reasoning.strip("\n")
                                   + "\n</think>\n\n" + content.lstrip("\n"))
                    else:
                        out.append(IM_START + "assistant\n" + content)
                else:                                     # qwen3-instruct
                    out.append(IM_START + "assistant\n" + content)
                for j, (name, args) in enumerate(calls):
                    if (j == 0 and content) or j > 0:
                        out.append("\n")
                    out.append('<tool_call>\n{"name": "' + name + '", "arguments": '
                               + _tojson(args) + "}\n</tool_call>")
                out.append(IM_END + "\n")
            elif role == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    out.append(IM_START + "user")
                out.append("\n<tool_response>\n" + content + "\n</tool_response>")
                if i == n - 1 or messages[i + 1]["role"] != "tool":
                    out.append(IM_END + "\n")
        return "".join(out)

    def _render_qwen35(self, messages: list, tools: Optional[list]) -> str:
        out = []
        first_system = messages[0]["role"] == "system"
        sys_text = _text(messages[0].get("content")).strip() if first_system else (self.system or "").strip()
        if tools:
            out.append(IM_START + "system\n" + _XML_HEAD
                       + "".join("\n" + _tojson(t) for t in tools) + _XML_TAIL)
            if sys_text:
                out.append("\n\n" + sys_text)
            out.append(IM_END + "\n")
        elif first_system or sys_text:
            out.append(IM_START + "system\n" + sys_text + IM_END + "\n")

        last_query = None
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m["role"] == "user":
                c = _text(m.get("content")).strip()
                if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                    last_query = i
                    break
        if last_query is None:
            raise ChatError("no user question in messages")

        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            content = _text(m.get("content")).strip()
            if role == "system":
                if i > 0:
                    raise ChatError("a system (or developer) message must come first")
            elif role == "user":
                out.append(f"{IM_START}user\n{content}{IM_END}\n")
            elif role == "assistant":
                rc = m.get("reasoning_content")
                if isinstance(rc, str):
                    reasoning = rc
                else:
                    reasoning, content = _split_think(content)
                reasoning = reasoning.strip()
                if i > last_query:
                    out.append(IM_START + "assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content)
                else:
                    out.append(IM_START + "assistant\n" + content)
                for j, (name, args) in enumerate(_calls(m)):
                    if j == 0:
                        out.append(("\n\n" if content.strip() else "") + "<tool_call>\n<function=" + name + ">\n")
                    else:
                        out.append("\n<tool_call>\n<function=" + name + ">\n")
                    for k, v in args.items():
                        val = _tojson(v) if isinstance(v, (dict, list, tuple)) else str(v)
                        out.append("<parameter=" + k + ">\n" + val + "\n</parameter>\n")
                    out.append("</function>\n</tool_call>")
                out.append(IM_END + "\n")
            elif role == "tool":
                if i > 0 and messages[i - 1]["role"] != "tool":
                    out.append(IM_START + "user")
                out.append("\n<tool_response>\n" + content + "\n</tool_response>")
                if i == n - 1 or messages[i + 1]["role"] != "tool":
                    out.append(IM_END + "\n")
        return "".join(out)

    def _render_paddleocr_vl(self, messages: list) -> str:
        """PaddleOCR-VL's template: a user turn is "User: ", its images (placeholder parts marked
        image=True, in their order), its text parts, a newline; a reply "Assistant:\n", its text and
        </s>; a system message its text parts, each on a line. Images only in user turns."""
        out = [ERNIE_CLS]
        for m in messages:
            role, parts = m["role"], _ernie_parts(m.get("content"))
            if role == "tool" or m.get("tool_calls"):
                raise ChatError("this model has no tool calls or tool results")
            if role != "user" and any(img for img, _ in parts):
                raise ChatError("this model takes images in user messages only")
            if role == "user":
                out.append("User: ")
                out += [t for img, t in parts if img] + [t for img, t in parts if not img]
                out.append("\n")
            elif role == "assistant":
                out += ["Assistant:\n"] + [t for _, t in parts] + [ERNIE_EOS]
            else:
                out += [t + "\n" for _, t in parts]
        return "".join(out)

    def _render_minicpm(self, messages: list, tools: Optional[list]) -> str:
        """MiniCPM5's template: BOS, ChatML turns, an empty think block on assistant turns
        without one, XML function calls and tool results under the user role."""
        defs = ("# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
                + "".join("\n" + _tojson(t) for t in (tools or []))
                + "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no "
                "function calls are needed, just answer normally and do not include any "
                "<function ... </function>.\n- When calling a function, return an XML object within "
                "<function ... </function> using:\n<function name=\"function-name\"><param "
                "name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it "
                "contains <, & or newline characters, wrap it in a CDATA block: <param "
                "name=\"param-name\"><![CDATA[...multi-line value...]]></param>")
        out = ["<s>"]
        if tools:
            out.append(IM_START + "system\n")
            first = messages[0]
            if first["role"] == "system":
                c = first.get("content")
                c = c if isinstance(c, str) else ""
                if "<tool_def_sep>" in c:
                    out.append(c.replace("<tool_def_sep>", defs))
                else:
                    out.append(c + "\n\n" + defs)
            else:
                out.append(defs.lstrip())
            out.append(IM_END + "\n")
        elif messages[0]["role"] == "system":
            c = messages[0].get("content")
            out.append(IM_START + "system\n" + (c if isinstance(c, str) else "") + IM_END + "\n")
        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            c = m.get("content")
            content = c if isinstance(c, str) else ""
            if role == "user" or (role == "system" and i > 0):
                out.append(f"{IM_START}{role}\n{content}{IM_END}\n")
            elif role == "assistant":
                reasoning = ""
                rc = m.get("reasoning_content")
                if isinstance(rc, str):
                    reasoning = rc
                elif THINK_CLOSE in content:
                    reasoning = content.split(THINK_CLOSE)[0].rstrip("\n").split(THINK_OPEN)[-1].lstrip("\n")
                    content = content.split(THINK_CLOSE)[-1].lstrip("\n")
                if reasoning:
                    out.append(IM_START + "assistant\n<think>\n" + reasoning.strip("\n")
                               + "\n</think>\n\n" + content.lstrip("\n"))
                elif THINK_OPEN not in content and THINK_CLOSE not in content:
                    out.append(IM_START + "assistant\n<think>\n\n</think>\n\n" + content.lstrip("\n"))
                else:
                    out.append(IM_START + "assistant\n" + content)
                for j, (name, args) in enumerate(_calls(m)):
                    if (j == 0 and content) or j > 0:
                        out.append("\n")
                    out.append('<function name="' + name + '">')
                    for k, v in args.items():
                        out.append('<param name="' + k + '">')
                        if isinstance(v, str) and ("<" in v or "&" in v or "\n" in v):
                            out.append("<![CDATA[" + v + "]]>")
                        else:
                            out.append(v if isinstance(v, str) else str(v))
                        out.append("</param>")
                    out.append("</function>")
                out.append(IM_END + "\n")
            elif role == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    out.append(IM_START + "user")
                out.append("\n<tool_response>\n")
                out.append(c if isinstance(c, str) else _tojson(c))
                out.append("\n</tool_response>")
                if i == n - 1 or messages[i + 1]["role"] != "tool":
                    out.append(IM_END + "\n")
        return "".join(out)

    def _render_nanbeige(self, messages: list, tools: Optional[list]) -> str:
        """Nanbeige4.3's template: a default system turn, every assistant turn with a think block,
        XML tool calls and tool results under the user role."""
        nb_tools_system = (
            "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，"
            "请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，"
            "请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。")
        nb_default_system = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。"
        nb_hermes_head = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        nb_hermes_tail = ("\n</tools>\n\nFor each function call, output the function name and arguments within the "
                          "following XML format:\n<tool_call>\n<function=example_function_name>\n"
                          "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                          "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can "
                          "span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n")
        out = []
        first = messages[0]
        if tools:
            out.append(IM_START + "system\n")
            if first["role"] == "system":
                out.append(_text(first.get("content")) + "\n\n")
            else:
                out.append(nb_tools_system)
            out.append(nb_hermes_head)
            for t in tools:
                out.append("\n" + _tojson(t))
            out.append(nb_hermes_tail)
        else:
            if first["role"] == "system":
                out.append(IM_START + "system\n" + _text(first.get("content")) + IM_END + "\n")
            else:
                out.append(IM_START + "system\n" + nb_default_system + IM_END + "\n")
        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            content = _text(m.get("content"))
            if role == "system":
                if i > 0:
                    raise ChatError("a system (or developer) message must come first")
            elif role == "assistant":
                reasoning = ""
                rc = m.get("reasoning_content")
                if isinstance(rc, str):
                    reasoning = rc
                elif THINK_CLOSE in content:
                    reasoning = content.split(THINK_CLOSE)[0].rstrip("\n").split(THINK_OPEN)[-1].lstrip("\n")
                    content = content.split(THINK_CLOSE)[-1].lstrip("\n").rstrip("\n")
                content = content.strip()
                reasoning = reasoning.strip()
                out.append(IM_START + "assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content)
                for j, (name, args) in enumerate(_calls(m)):
                    if j == 0:
                        if content.strip():
                            out.append("\n\n<tool_call>\n<function=" + name + ">\n")
                        else:
                            out.append("<tool_call>\n<function=" + name + ">\n")
                    else:
                        out.append("\n<tool_call>\n<function=" + name + ">\n")
                    for k, v in args.items():
                        out.append("<parameter=" + k + ">\n")
                        out.append(v if isinstance(v, str) else _tojson(v))
                        out.append("\n</parameter>\n")
                    out.append("</function>\n</tool_call>")
                out.append(IM_END + "\n")
            elif role == "tool":
                if i > 0 and messages[i - 1]["role"] != "tool":
                    out.append(IM_START + "user")
                out.append("\n<tool_response>\n" + content + "\n</tool_response>")
                if i == n - 1 or messages[i + 1]["role"] != "tool":
                    out.append(IM_END + "\n")
            elif role != "":
                out.append(IM_START + role + "\n" + content + IM_END + "\n")
        return "".join(out)

    def _render_spark(self, messages: list, tools: Optional[list], enable_thinking: bool = False) -> str:
        """Spark-X2.6's template: a default system block with its think-channel instruction,
        <|System|>/<|User|>/<|Bot|>/<|Tool|> turns and <tool_call> tags."""
        bos, eos = "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
        reasoning_instructions = ""
        if enable_thinking:
            reasoning_instructions = (
                "\n`thinking_effort` guides on how much to think in your thinking channel (not including the response "
                "channel), supported values include `low` and `high`.\nNow the system is invoked with "
                "`thinking_effort=high`.")
        default_system = "you are a helpful assistant." + reasoning_instructions
        initial_system = _text(messages[0].get("content")) if messages[0]["role"] == "system" else ""
        out = [bos + "<|System|>\n" + default_system]
        if tools:
            out.append("\n\n## Tools\nYou have access to the following functions:\n<tools>")
            for t in tools:
                fn = t.get("function") if isinstance(t, dict) else None
                if not isinstance(fn, dict):
                    raise ChatError("a tool needs function")
                out.append("\n" + json.dumps(fn, ensure_ascii=False, separators=(",", ":")))
            out.append("\n</tools>")
        if initial_system:
            out.append("\n\n" + initial_system)
        out.append(eos)
        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            if role == "system":
                if i > 0:
                    out.append(bos + "<|System|>\n" + _text(m.get("content")) + eos)
            elif role == "user":
                out.append(bos + "<|User|>" + _text(m.get("content")) + eos)
            elif role == "assistant":
                acontent = _text(m.get("content"))
                rc = m.get("reasoning_content")
                out.append(bos + "<|Bot|>")
                if rc:
                    out.append("<think>" + rc + "</think>")
                else:
                    out.append("</think>")
                if acontent:
                    out.append(acontent)
                if m.get("tool_calls") is not None:
                    for name, args in _calls(m):
                        out.append("<tool_call>" + name)
                        for k, v in args.items():
                            out.append("<arg_key>" + k + "</arg_key><arg_value>")
                            out.append(v if isinstance(v, str) else _tojson(v))
                            out.append("</arg_value>")
                        out.append("</tool_call>")
                out.append(eos)
            elif role == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    out.append(bos + "<|Tool|>")
                out.append("<tool_response>" + _text(m.get("content")) + "</tool_response>")
                if i == n - 1 or messages[i + 1]["role"] != "tool":
                    out.append(eos)
            else:
                raise ChatError("Unsupported message role: " + role)
        return "".join(out)

    def _render_lfm3(self, messages: list, tools: Optional[list]) -> str:
        """LFM3's template (see the module docstring), message by message."""
        out = [LFM_BOS]
        sys_prompt = ""
        if messages[0]["role"] == "system":
            if messages[0].get("content"):
                sys_prompt = _lfm_content(messages[0]["content"])
            messages = messages[1:]
        else:
            sys_prompt = self.system or ""
        tools = tools or []
        lines = [_lfm_tool_json(_fn(t)) for t in tools if not _deferred(t)]
        if lines:
            sys_prompt += ("\n\n" if sys_prompt else "") + "<tools>\n" + "\n".join(lines) + "\n</tools>"
        if sys_prompt:
            out.append(IM_START + "system\n" + sys_prompt + IM_END + "\n")
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        pending: list = []
        n = len(messages)
        for i, m in enumerate(messages):
            role = m["role"]
            nxt = messages[i + 1] if i + 1 < n else None
            merge = (role == "tool" and not m.get("additional_tools") and nxt is not None and nxt["role"] == "tool"
                     and not nxt.get("additional_tools") and m.get("tool_call_id")
                     and nxt.get("tool_call_id") == m.get("tool_call_id"))
            items: list = []
            if role == "tool" and not m.get("additional_tools"):
                c = m.get("content")
                if isinstance(c, str):
                    items = [{"type": "text", "text": c}] if c else []
                elif isinstance(c, dict):
                    items = [c]
                elif isinstance(c, (list, tuple)):
                    items = list(c)
                elif c is not None:
                    items = [c]
            if merge:
                pending += items
                continue
            out.append(IM_START + role + "\n")
            if role == "assistant":
                keep = i > last_user
                raw = m.get("content")
                thinking = next((m[k] for k in ("thinking", "reasoning", "reasoning_content") if k in m), _UNSET)
                if thinking is not _UNSET and keep:
                    out.append(THINK_OPEN + (thinking or "") + THINK_CLOSE)
                elif keep and THINK_CLOSE not in (raw if isinstance(raw, str) else ""):
                    out.append(THINK_OPEN + THINK_CLOSE)
                content = _lfm_content(raw) if raw else ""
                if not keep:
                    if THINK_CLOSE in content:
                        content = content.split(THINK_CLOSE)[-1].strip()
                    content = THINK_OPEN + THINK_CLOSE + content
                out.append(content)
                for j, (name, args) in enumerate(_calls(m)):
                    out.append(("\n\n" if j else "") + "<tool_call>\n<function=" + name + ">\n")
                    for k, v in args.items():
                        out.append("<parameter=" + k + ">\n" + _lfm_value(v) + "\n</parameter>\n")
                    out.append("</function>\n</tool_call>")
            elif role == "tool":
                if m.get("additional_tools"):
                    out.append(_lfm_additional(m))
                elif pending:
                    out.append(_lfm_tool_response(pending + items, tools))
                    pending = []
                else:
                    c = m.get("content")
                    out.append(_lfm_tool_response("" if c is None else c, tools))
            elif m.get("content"):
                out.append(_lfm_content(m["content"]))
            out.append(IM_END + "\n")
        return "".join(out)

    # ── replies ───────────────────────────────────────────────────────────────────────
    def reply_stream(self, *, enable_thinking: bool = False,
                     tools: Optional[list] = None) -> "ReplyStream":
        """An incremental splitter for one reply (see ReplyStream). `tools` is what the
        prompt offered — tool calls are only looked for when there were some."""
        return ReplyStream(self, enable_thinking, tools)

    def parse_reply(self, text: str, *, enable_thinking: bool = False,
                    tools: Optional[list] = None) -> dict:
        """A whole reply as an OpenAI assistant message: content, and reasoning_content /
        tool_calls when present. The same state machine as streaming, fed in one piece."""
        rs = self.reply_stream(enable_thinking=enable_thinking, tools=tools)
        parts = rs.feed(text) + rs.finish()
        reasoning = "".join(t for k, t in parts if k == "reasoning")
        content = "".join(t for k, t in parts if k == "content")
        msg: dict = {"role": "assistant", "content": content}
        if rs.saw_reasoning:
            msg["reasoning_content"] = reasoning
        if rs.tool_calls:
            msg["tool_calls"] = rs.tool_calls
            if not content.strip():
                msg["content"] = None
        return msg


def _ernie_parts(content) -> list:
    """A message's content as [(is_image, text)]: a string is one text part; an image part (an
    image placeholder put in its place: a text part marked image=True) keeps its place."""
    if content is None:
        return []
    if isinstance(content, str):
        return [(False, content)]
    if not isinstance(content, list):
        raise ChatError("message content must be a string, null, or an array of parts")
    out = []
    for p in content:
        if not isinstance(p, dict) or p.get("type", "text") != "text":
            raise ChatError("only text and image content parts can be rendered here")
        out.append((bool(p.get("image")), p.get("text", "") or ""))
    return out


# ── LFM3's template, piece by piece ───────────────────────────────────────────────────────
_UNSET = object()


def _lfm_content(c) -> str:
    """The template's parse_content: text as is, image / video parts as their markers, any other
    object as JSON."""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        kind = c.get("type")
        if kind in _VISION:
            return _VISION[kind]
        if kind == "text":
            return str(c.get("text") or "")
        return _tojson(c)
    if isinstance(c, (list, tuple)):
        return "".join(x if isinstance(x, str) else _lfm_content(x) if isinstance(x, dict) and x.get("type") in
                       (*_VISION, "text") else _tojson(x) for x in c)
    return "" if c is None else _tojson(c)


def _fn(tool: dict) -> dict:
    return tool["function"] if isinstance(tool.get("function"), dict) else tool


def _deferred(tool: dict) -> bool:
    return bool(_fn(tool).get("defer_loading") or tool.get("defer_loading"))


def _lfm_tool_json(fn: dict) -> str:
    """The template's tool_to_json: the function's keys in order, defer_loading left out."""
    return "{" + ", ".join(_tojson(k) + ": " + _tojson(v) for k, v in fn.items() if k != "defer_loading") + "}"


def _lfm_value(v) -> str:
    """A tool call argument as the template renders it."""
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list, tuple)):
        return _tojson(v)
    return str(v)


def _lfm_referenced(name, tools: list) -> str:
    found = None
    for t in tools:
        if _fn(t).get("name") == name:
            found = _fn(t)
    if found is None:
        raise ChatError(f"tool reference {name!r} is not among the tools: every tool a tool_reference "
                        "names must be in `tools` on every request")
    return _lfm_tool_json(found)


def _lfm_tools_block(tl) -> str:
    if isinstance(tl, str):
        return tl
    if isinstance(tl, dict):
        return _lfm_tool_json(tl)
    return "\n".join(_lfm_tool_json(t) for t in tl)


def _lfm_tool_response(content, tools: list) -> str:
    """The template's render_tool_response: a tool's result (or the merged results of one call)."""
    if isinstance(content, str) and "<tool_response>" in content:
        return content
    out = ["<tool_response>\n"]
    if isinstance(content, str):
        out.append(content)
    elif isinstance(content, dict):
        out.append(_lfm_content(content))
    elif isinstance(content, (list, tuple)):
        ref = [isinstance(x, dict) and x.get("type") == "tool_reference" for x in content]
        for j, item in enumerate(content):
            if j:
                out.append("\n")
            if ref[j]:
                if j == 0 or not ref[j - 1]:
                    out.append("<additional_tools>\n")
                out.append(_lfm_referenced(item.get("name"), tools))
                if j == len(content) - 1 or not ref[j + 1]:
                    out.append("\n</additional_tools>")
            elif isinstance(item, dict) and isinstance(item.get("result"), dict) and "tools" in item["result"]:
                out.append("<additional_tools>\n" + _lfm_tools_block(item["result"]["tools"]) + "\n</additional_tools>")
            else:
                out.append(_lfm_content(item))
    elif content is not None:
        out.append(_tojson(content))
    out.append("\n</tool_response>")
    return "".join(out)


def _lfm_additional(m: dict) -> str:
    """A tool message that hands the model more tools (its additional_tools, or its content)."""
    at = m["additional_tools"]
    src = at if isinstance(at, (dict, list, tuple)) else m.get("content")
    if isinstance(src, str) and "<tool_response>" in src:
        return src
    if isinstance(src, str) and "<additional_tools>" in src:
        return "<tool_response>\n" + src + "\n</tool_response>"
    if src:
        return "<tool_response>\n<additional_tools>\n" + _lfm_tools_block(src) + "\n</additional_tools>\n</tool_response>"
    return ""


def _hold(buf: str, tag: str) -> int:
    """How many trailing characters of `buf` could be the start of `tag`."""
    for k in range(min(len(buf), len(tag) - 1), 0, -1):
        if tag.startswith(buf[-k:]):
            return k
    return 0


def _keep(buf: str, tag: str, ws) -> int:
    """Trailing characters to hold back until the next piece decides: a possible start of
    `tag`, plus the whitespace before it — which is dropped if the tag does come."""
    k = _hold(buf, tag)
    rest = buf[:len(buf) - k]
    return k + len(rest) - len(rest.rstrip(ws))


class ReplyStream:
    """Splits a reply, piece by piece, into ("reasoning", text) / ("content", text) deltas
    and collects tool calls.

    Thinking is split only for dialects that think: a reply that opens with <think> (or
    whose prompt opened it) is reasoning up to </think>; the newlines the templates put
    around the block are dropped. With tools on offer, everything from the first
    <tool_call> on is held back and parsed at the end; if it does not parse, it comes out
    as content after all, so nothing the model wrote is ever lost.
    """

    def __init__(self, fmt: ChatFormat, enable_thinking: bool, tools: Optional[list]):
        self.fmt = fmt
        self.tools = tools or []
        self.tool_calls: list = []
        self.saw_reasoning = False
        self._buf = ""
        self._tool = ""                       # held tool-call text
        opener = fmt.opener(enable_thinking)
        if fmt.thinks and (opener.endswith(THINK_OPEN + "\n") or opener.endswith(THINK_OPEN)):
            self._mode = "reasoning"          # the prompt opened the block
            self.saw_reasoning = True
        elif fmt.thinks:
            self._mode = "pre"                # may open with <think>
        else:
            self._mode = "content"
        self._lead = True                     # drop leading newlines of the current segment
        self._content_out = False             # any content emitted yet

    def _emit(self, out: list, kind: str, text: str):
        if self._lead:
            text = text.lstrip("\n")
            if text:
                self._lead = False
        if text:
            out.append((kind, text))
            self._content_out = self._content_out or kind == "content"

    def feed(self, piece: str) -> list:
        out: list = []
        self._buf += piece
        while True:
            if self._mode == "pre":
                s = self._buf.lstrip()
                if s.startswith(THINK_OPEN):
                    self._buf = s[len(THINK_OPEN):]
                    self._mode, self._lead, self.saw_reasoning = "reasoning", True, True
                    continue
                if not s or THINK_OPEN.startswith(s):
                    return out                # undecided yet
                self._mode = "content"
                continue
            if self._mode == "reasoning":
                k = self._buf.find(THINK_CLOSE)
                if k >= 0:
                    self._emit(out, "reasoning", self._buf[:k].rstrip("\n"))
                    self._buf = self._buf[k + len(THINK_CLOSE):]
                    self._mode, self._lead = "content", True
                    continue
                keep = _keep(self._buf, THINK_CLOSE, "\n")
                self._emit(out, "reasoning", self._buf[:len(self._buf) - keep])
                self._buf = self._buf[len(self._buf) - keep:]
                return out
            if self._mode == "content":
                if self.tools and self.fmt.tool_format:
                    opens = MINICPM_OPEN if self.fmt.tool_format == "minicpm" else TOOL_OPEN
                    k = self._buf.find(opens)
                    if k >= 0:
                        self._emit(out, "content", self._buf[:k].rstrip())
                        self._tool, self._buf, self._mode = self._buf[k:], "", "tool"
                        continue
                    keep = _keep(self._buf, opens, None)
                else:
                    keep = 0
                self._emit(out, "content", self._buf[:len(self._buf) - keep])
                self._buf = self._buf[len(self._buf) - keep:]
                return out
            # tool: hold everything until the end
            self._tool += self._buf
            self._buf = ""
            return out

    def finish(self) -> list:
        """Flush the reply's end: held text, and the tool calls if they parse."""
        out: list = []
        if self._mode == "pre":
            self._mode = "content"
        if self._mode == "reasoning":
            self._emit(out, "reasoning", self._buf.rstrip("\n"))   # cut off while thinking
        elif self._mode == "content":
            self._emit(out, "content", self._buf)
        elif self._mode == "tool":
            parse = {"hermes": _parse_hermes, "minicpm": _parse_minicpm, "spark": _parse_spark}
            calls, rest = parse.get(self.fmt.tool_format, _parse_xml)(self._tool + self._buf, self.tools)
            if calls:
                self.tool_calls = calls
                if rest.strip():                # text the model wrote around its calls
                    self._lead = False
                    self._emit(out, "content", ("\n\n" if self._content_out else "") + rest.strip())
            else:                               # not a well-formed call: it was content
                self._lead = False
                self._emit(out, "content", self._tool + self._buf)
        self._buf = self._tool = ""
        return out


def _call(name: str, args: dict) -> dict:
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


_HERMES_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_XML_CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _parse_hermes(text: str, tools: list) -> tuple[list, str]:
    """(calls, text outside them) for every <tool_call>{"name", "arguments"}</tool_call>;
    no calls at all if any block does not parse — then the whole text is content."""
    blocks = list(_HERMES_RE.finditer(text))
    calls = []
    for b in blocks:
        try:
            obj = json.loads(b.group(1))
        except json.JSONDecodeError:
            return [], text
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return [], text
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return [], text
        if not isinstance(args, dict):
            return [], text
        calls.append(_call(obj["name"], args))
    rest = _HERMES_RE.sub("", text)
    if TOOL_OPEN in rest:                     # an unclosed block: cut off mid-call
        return [], text
    return calls, rest


def _param_types(tools: list, name: str) -> dict:
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return {}


def _typed(value: str, kind) -> object:
    """An XML parameter's text as the schema's type says; text when it does not convert."""
    kinds = kind if isinstance(kind, list) else [kind]
    if "string" in kinds or kind is None:
        return value
    try:
        if "integer" in kinds:
            return int(value)
        if "number" in kinds:
            f = float(value)
            return int(f) if f.is_integer() and "." not in value and "e" not in value.lower() else f
        if "boolean" in kinds:
            v = value.strip().lower()
            if v in ("true", "false"):
                return v == "true"
            return value
        if "null" in kinds and value.strip().lower() in ("null", "none"):
            return None
        if "object" in kinds or "array" in kinds:
            return json.loads(value)
    except (ValueError, json.JSONDecodeError):
        return value
    return value


def _python_value(value: str, kind) -> object:
    """_typed, and a list or object written as Python prints it (['a', 'b'], {'k': True}): MiniCPM5's template
    shows such values to the model that way, and it answers in kind. Text when it is neither."""
    v = _typed(value, kind)
    kinds = kind if isinstance(kind, list) else [kind]
    if not isinstance(v, str) or "string" in kinds or not ("object" in kinds or "array" in kinds):
        return v
    try:
        x = ast.literal_eval(value.strip())
        # (only what JSON can say: no sets, bytes or numbers as keys)
        return x if isinstance(x, (list, dict)) and json.loads(json.dumps(x, allow_nan=False)) == x else v
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return v


def _parse_xml(text: str, tools: list) -> tuple[list, str]:
    """Qwen3.5's <tool_call><function=n><parameter=k>v</parameter>…</function></tool_call>."""
    blocks = list(_XML_CALL_RE.finditer(text))
    rest = _XML_CALL_RE.sub("", text)
    if not blocks or TOOL_OPEN in rest:
        return [], text
    calls = []
    for b in blocks:
        name = b.group(1).strip()
        types = _param_types(tools, name)
        args = {m.group(1).strip(): _typed(m.group(2), types.get(m.group(1).strip()))
                for m in _XML_PARAM_RE.finditer(b.group(2))}
        calls.append(_call(name, args))
    return calls, rest


_CDATA = r"<!\[CDATA\[.*?\]\]>"
_MINICPM_CALL_RE = re.compile(
    rf'<function name="([^"\n]+)">((?:{_CDATA}|(?!</function>|<!\[CDATA\[).)*)</function>', re.S)
_MINICPM_PARAM_RE = re.compile(rf'<param name="([^"\n]+)">({_CDATA}|.*?)</param>', re.S)
_SPARK_CALL_RE = re.compile(r"<tool_call>\s*([^<>\s]+)\s*((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)"
                            r"</tool_call>", re.S)
_SPARK_ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def _parse_minicpm(text: str, tools: list) -> tuple[list, str]:
    """MiniCPM5's <function name="n"><param name="k">v</param>…</function>; a value may be CDATA."""
    rest = _MINICPM_CALL_RE.sub("", text)
    if MINICPM_OPEN in rest:                  # an unclosed call: cut off in it
        return [], text
    calls = []
    for b in _MINICPM_CALL_RE.finditer(text):
        types = _param_types(tools, b.group(1))
        args = {}
        for m in _MINICPM_PARAM_RE.finditer(b.group(2)):
            v = m.group(2)
            v = v[len("<![CDATA["):-len("]]>")] if v.startswith("<![CDATA[") else v
            args[m.group(1)] = _python_value(v, types.get(m.group(1)))
        calls.append(_call(b.group(1), args))
    return calls, rest


def _parse_spark(text: str, tools: list) -> tuple[list, str]:
    """Spark's <tool_call>n<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>."""
    rest = _SPARK_CALL_RE.sub("", text)
    if TOOL_OPEN in rest:
        return [], text
    calls = []
    for b in _SPARK_CALL_RE.finditer(text):
        types = _param_types(tools, b.group(1))
        calls.append(_call(b.group(1), {k: _typed(v, types.get(k)) for k, v in _SPARK_ARG_RE.findall(b.group(2))}))
    return calls, rest

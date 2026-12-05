# SPDX-License-Identifier: Apache-2.0
"""Language models on the open NPU backend (Qwen3.5 first).

    import rcdl.llm
    m = rcdl.llm.load("qwen3.5-0.8b-fp16")          # a directory made by rcdl.llm.convert
    print(m.chat([{"role": "user", "content": "Hello!"}]))
    for piece in m.stream_chat([{"role": "user", "content": "Tell me a story."}]):
        print(piece, end="", flush=True)

A model directory comes from a Hugging Face checkpoint:

    python -m rcdl.llm.convert SRC_DIR DST_DIR       (or python path/to/rcdl/llm/convert.py,
                                                     on a machine without rcdl installed)

Tokenizing uses the `tokenizers` package (Hugging Face's, from conda-forge or PyPI); the chat
template is rendered in Python (rcdl.llm._chatfmt), checked against the model's own template.
"""
from __future__ import annotations

import json
import os
from typing import Iterator, Optional, Sequence

from . import _chatfmt

__all__ = ["load", "Model"]


def _native():
    import rcdl_py
    return rcdl_py


class Model:
    """A loaded language model: token ids or text in, tokens or text out.

    The context persists between calls: a prompt that extends what the context already
    holds (the next turn of a conversation) only feeds the new tokens.
    """

    def __init__(self, path: str, *, max_context: int = 4096, prefill_chunk: int = 64, threads: int = 4,
                 pin_threads: bool = True, all_logits: bool = False, speculative: bool = True):
        self.path = path
        with open(os.path.join(path, "model.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self._m = _native().LlmModel.load(path, max_context, prefill_chunk, threads, pin_threads, all_logits,
                                          speculative)
        tok = self.manifest.get("tokenizer", {})
        self._tok = None
        self._tok_file = os.path.join(path, tok.get("file", "tokenizer.json"))
        self.chat_format = _chatfmt.ChatFormat(dialect=tok.get("chat_dialect", ""))
        self.stop_ids = list(self._m.stop_ids)
        self._ctx: list[int] = []  # the token ids the native context holds, in order

    # ── tokens ────────────────────────────────────────────────────────────────────────
    @property
    def tokenizer(self):
        if self._tok is None:
            try:
                from tokenizers import Tokenizer
            except ImportError as e:
                raise ImportError("rcdl.llm needs the `tokenizers` package for text: "
                                  "conda install -c conda-forge tokenizers (or pip install tokenizers)") from e
            self._tok = Tokenizer.from_file(self._tok_file)
        return self._tok

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @property
    def native(self):
        """The rcdl_py.LlmModel underneath (feed, feed_all, timing, ...)."""
        return self._m

    def reset(self) -> None:
        self._m.reset()
        self._ctx = []

    @property
    def position(self) -> int:
        return self._m.position

    def timing(self):
        return self._m.timing()

    # ── generation ────────────────────────────────────────────────────────────────────
    def _sampler(self, temperature, top_k, top_p, min_p, repetition_penalty, seed):
        n = _native()
        p = n.LlmSamplingParams()
        p.temperature = float(temperature)
        p.top_k = int(top_k)
        p.top_p = float(top_p)
        p.min_p = float(min_p)
        p.repetition_penalty = float(repetition_penalty)
        if seed is not None:
            p.seed = int(seed)
        return n.LlmSampler(p)

    def generate_ids(self, prompt_ids: Sequence[int], *, max_new_tokens: int = 256, temperature: float = 0.0,
                     top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0, repetition_penalty: float = 1.0,
                     seed: Optional[int] = None, stop_ids: Optional[Sequence[int]] = None) -> Iterator[int]:
        """Yields generated token ids (a stop id ends it and is not yielded)."""
        ids = list(prompt_ids)
        if not ids:
            raise ValueError("generate: an empty prompt")
        stops = set(self.stop_ids if stop_ids is None else stop_ids)
        sampler = self._sampler(temperature, top_k, top_p, min_p, repetition_penalty, seed)
        # Reuse the context when the prompt extends it (the next turn of a chat).
        n = len(self._ctx)
        if 0 < n <= len(ids) and ids[:n] == self._ctx:
            todo = ids[n:]  # (empty: the context is the prompt already)
        else:
            self.reset()
            todo = ids
        if len(ids) + max_new_tokens > self._m.max_context:
            raise ValueError(f"prompt ({len(ids)}) + max_new_tokens ({max_new_tokens}) exceed the context "
                             f"({self._m.max_context})")
        nxt = self._m.feed_sample(todo, sampler) if todo else self._m.sample(sampler)
        self._ctx.extend(todo)
        spec = self._m.speculative
        emitted = 0
        while emitted < max_new_tokens:
            if nxt < 0 or nxt in stops:
                if nxt >= 0:  # the stop token closes the turn in the context too
                    self._m.feed([nxt])
                    self._ctx.append(nxt)
                return
            yield nxt
            emitted += 1
            if emitted >= max_new_tokens:
                return
            cur = nxt
            if spec:  # one or two tokens a step; all but the last are fed
                toks = self._m.spec_step(cur, sampler)
                self._ctx.append(cur)
                if len(toks) == 2:
                    self._ctx.append(toks[0])
                    if toks[0] in stops:
                        return
                    yield toks[0]
                    emitted += 1
                    if emitted >= max_new_tokens:
                        return
                nxt = toks[-1]
            else:
                nxt = self._m.feed_sample([cur], sampler)
                self._ctx.append(cur)

    def stream(self, prompt: str, **kw) -> Iterator[str]:
        """Text pieces as they are generated, for a raw prompt (no chat template)."""
        return self._text(self.generate_ids(self.encode(prompt), **kw))

    def generate(self, prompt: str, **kw) -> str:
        return "".join(self.stream(prompt, **kw))

    def _text(self, ids: Iterator[int]) -> Iterator[str]:
        # Decode the whole reply each time and emit what is new, holding back an
        # incomplete UTF-8 sequence (the tokenizer's byte fallback shows it as U+FFFD).
        out: list[int] = []
        sent = ""
        for i in ids:
            out.append(i)
            text = self.decode(out)
            if text.endswith("�"):
                continue
            if len(text) > len(sent):
                yield text[len(sent):]
                sent = text
        text = self.decode(out)
        if len(text) > len(sent):
            yield text[len(sent):]

    # ── chat ──────────────────────────────────────────────────────────────────────────
    def chat_prompt(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None) -> str:
        history, opener = self.chat_format.render(messages, tools=tools, enable_thinking=enable_thinking)
        return history + opener

    def stream_chat(self, messages: list, *, enable_thinking: bool = False, **kw) -> Iterator[str]:
        """The reply's text as it is generated (thinking included when enabled)."""
        prompt = self.chat_prompt(messages, enable_thinking=enable_thinking)
        return self._text(self.generate_ids(self.encode(prompt), **kw))

    def chat(self, messages: list, *, enable_thinking: bool = False, **kw) -> str:
        """The reply's content (a thinking block, when enabled, is left out: chat_message has it)."""
        return self.chat_message(messages, enable_thinking=enable_thinking, **kw).get("content") or ""

    def chat_message(self, messages: list, *, enable_thinking: bool = False, **kw) -> dict:
        """The reply as an OpenAI-style assistant message (content, reasoning_content)."""
        text = "".join(self.stream_chat(messages, enable_thinking=enable_thinking, **kw))
        return self.chat_format.parse_reply(text, enable_thinking=enable_thinking)

    # ── evaluation ────────────────────────────────────────────────────────────────────
    def perplexity(self, ids: Sequence[int], *, start: Optional[int] = None) -> float:
        """exp(mean NLL) of ids[start+1:] given what precedes each, from an empty context
        (needs all_logits=True at load). start defaults to len(ids) // 2."""
        import numpy as np
        ids = list(ids)
        lo = len(ids) // 2 if start is None else start
        self.reset()
        C = self._m.prefill_chunk
        nll = []
        for p0 in range(0, len(ids), C):
            blk = ids[p0:p0 + C]
            lg = self._m.feed_all(blk).astype(np.float64)
            for r in range(len(blk)):
                p = p0 + r
                if lo <= p < len(ids) - 1:
                    row = lg[r]
                    m = row.max()
                    nll.append(m + np.log(np.exp(row - m).sum()) - row[ids[p + 1]])
        self._ctx = []
        self._m.reset()
        return float(np.exp(np.mean(nll)))


def load(path: str, **kw) -> Model:
    """A converted model directory -> Model. Keywords: max_context (4096), prefill_chunk (64),
    threads (4), pin_threads (True), all_logits (False), speculative (True: decode with the model's
    multi-token-prediction layer when it has one; the same tokens, faster)."""
    return Model(path, **kw)

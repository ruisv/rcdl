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

A model with a vision encoder (rcdl.llm.vision) takes images in chat messages, as content parts
{"type": "image", "image": path / PIL image / RGB array} or OpenAI's {"type": "image_url",
"image_url": {"url": "data:image/...;base64,..." or a file path}}.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import os
import threading
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import _chatfmt
from . import reply as _reply
from ._grammar import gbnf_literal, json_grammar, json_object_grammar
from ._tokenizer import load_tokenizer

__all__ = ["load", "Model", "json_grammar", "json_object_grammar", "gbnf_literal"]


def _native():
    import rcdl_py
    return rcdl_py


def _added_tokens(tok) -> dict:
    """A tokenizer's added tokens (special or not), id -> AddedToken: tokenizers 1.0's
    added_tokens, 0.x's get_added_tokens_decoder()."""
    added = getattr(tok, "added_tokens", None)
    return added if isinstance(added, dict) else tok.get_added_tokens_decoder()


def _data_image(url: str):
    """A data: URL's image, decoded (PIL). ChatError when it holds none that can be read."""
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        img.load()
    except Exception as e:  # (the sender's bytes: whatever they make the decoder raise)
        raise _chatfmt.ChatError(f"a data: URL that holds no image that can be read ({e})") from None
    return img


class _Generation(collections.namedtuple(
        "_Generation", "ids sampler stops max_new_tokens save_at keep_at later logprobs images")):
    """A generation's settings and sampler (Model._prepare); images: its images' pixels by id."""


class _ChatIds(list):
    """Model.chat_ids' token ids, carrying the images they stand for (images: negative id -> the
    encoder's view of the image). A generation takes its images from here, so what the model's
    cache of recent images still holds does not matter to it."""
    __slots__ = ("images",)

    def __init__(self, ids, images: dict):
        super().__init__(ids)
        self.images = images


class Model:
    """A loaded language model: token ids or text in, tokens or text out.

    The context persists between calls: a prompt that extends what the context already
    holds (the next turn of a conversation) only feeds the new tokens. Besides, the last
    `prefix_cache` contexts are saved (at the end of each generation, and at the end of a
    chat's system prompt): a prompt that starts with one of them, such as another
    conversation with the same system prompt, continues from it.
    """

    def __init__(self, path: str, *, max_context: int = 8192, prefill_chunk: int = 64, threads: int = 4,
                 pin_threads: bool = True, all_logits: bool = False, speculative: bool = True,
                 prefix_cache: int = 4, npu_core: int = -1, npu_attention: bool = True, overlap: bool = True,
                 front: str = "", front_layers: int = 0, address_space_split: int = 0, sequences: int = 1,
                 load_head: bool = True, vision_core: int = -1):
        self.path = path
        with open(os.path.join(path, "model.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self._m = _native().LlmModel.load(path, max_context, prefill_chunk, threads, pin_threads, all_logits,
                                          speculative, npu_core, npu_attention, overlap, front, front_layers,
                                          address_space_split, sequences, load_head)
        self._front = bool(front)
        self._npu_core = npu_core
        tok = self.manifest.get("tokenizer", {})
        self._tok = None
        self._tok_file = os.path.join(path, tok.get("file", "tokenizer.json"))
        self.chat_format = _chatfmt.ChatFormat(dialect=tok.get("chat_dialect", ""))
        self.stop_ids = list(self._m.stop_ids)
        self._ctx: list[int] = []  # the token ids the native context holds, in order
        self._seq = 0  # the current sequence; the others' token ids in _ctxs
        self._ctxs: list = [[] for _ in range(sequences)]
        self._table = None  # token bytes for grammars (token_table)
        # generate_ids(logprobs=N): one (id, logprob, [(id, logprob), ...]) per token yielded
        self.last_logprobs: list = []
        # generate_ids(capture_hidden=...): (token id, hidden [hidden]) for each captured token
        self.last_hidden_captures: list = []
        self.last_cached = 0  # how many of the last prompt's tokens a saved context held
        self.prefix_cache = prefix_cache
        self.front = front
        self._vision_core = vision_core
        self._saved: "collections.OrderedDict[tuple, object]" = collections.OrderedDict()  # ids -> LlmState
        self._system: set = set()  # the saved contexts that end with a system prompt
        # Images: in a prompt's ids an image is its rows' count of one negative id, made from its
        # pixels (so contexts with different images never match). chat_ids' ids carry the pixels;
        # the last 16 images are kept here too (for ids that come back as a plain list), and the
        # rows of the last 8.
        self._lock = threading.RLock()  # (the lazy members and _images: the server's threads)
        self._vision = None
        self._images: "collections.OrderedDict[int, object]" = collections.OrderedDict()
        self._rows: "collections.OrderedDict[int, object]" = collections.OrderedDict()
        self._deepstack: "collections.OrderedDict[int, object]" = collections.OrderedDict()
        self._premerge: "collections.OrderedDict[int, object]" = collections.OrderedDict()

    @property
    def vision(self):
        """The model's vision encoder (rcdl.llm.vision.Vision), or None."""
        if self._vision is None and "vision" in self.manifest:
            with self._lock:
                if self._vision is None and "vision" in self.manifest:
                    from .vision import open_vision
                    # vision_core is independent of npu_core; when it is left at -1 the
                    # language model's npu_core also pins the encoder (upstream behaviour).
                    vcore = (self._vision_core if self._vision_core >= 0
                             else (self._npu_core if self._npu_core >= 0 else None))
                    self._vision = open_vision(self.path, self.manifest["vision"], core=vcore)
        return self._vision

    # ── tokens ────────────────────────────────────────────────────────────────────────
    @property
    def tokenizer(self):
        if self._tok is None:
            with self._lock:
                if self._tok is None:
                    try:
                        import tokenizers  # noqa: F401
                    except ImportError as e:
                        raise ImportError("rcdl.llm needs the `tokenizers` package for text: "
                                          "conda install -c conda-forge tokenizers (or pip install tokenizers)") from e
                    self._tok = load_tokenizer(self._tok_file)
        return self._tok

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    # ── several sequences ─────────────────────────────────────────────────────────────
    @property
    def sequences(self) -> int:
        """Sequences held at once (load(sequences=N)); rcdl.llm.batch.Batcher decodes them together."""
        return self._m.sequences

    def use(self, i: int) -> None:
        """Makes sequence i current: generation, saved contexts and reset() work on it."""
        if i == self._seq:
            return
        self._m.use(i)
        self._ctxs[self._seq] = self._ctx
        self._ctx = self._ctxs[i]
        self._seq = i

    def _ctx_of(self, i: int) -> list:
        """The token ids sequence i's context holds."""
        return self._ctx if i == self._seq else self._ctxs[i]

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
    def _sampler(self, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty,
                 frequency_penalty, penalty_last_n, logit_bias, seed, grammar=None):
        n = _native()
        p = n.LlmSamplingParams()
        p.eos = list(self.stop_ids)
        p.temperature = float(temperature)
        p.top_k = int(top_k)
        p.top_p = float(top_p)
        p.min_p = float(min_p)
        p.repetition_penalty = float(repetition_penalty)
        p.presence_penalty = float(presence_penalty)
        p.frequency_penalty = float(frequency_penalty)
        p.penalty_last_n = int(penalty_last_n)
        if logit_bias:
            vocab = self._m.vocab
            bias = {}
            for k, v in logit_bias.items():
                i = int(k)
                if not 0 <= i < vocab:
                    raise ValueError(f"logit_bias: token id {i} is outside the vocabulary (0..{vocab - 1})")
                bias[i] = min(100.0, max(-100.0, float(v)))
            p.logit_bias = bias
        if seed is not None:
            p.seed = int(seed)
        return n.LlmSampler(p, grammar)

    # ── structured output ─────────────────────────────────────────────────────────────
    @property
    def token_table(self):
        """Each token's bytes, for grammars: built once, from the tokenizer. Stop ids and every
        added token (chat, thinking, tool and image markers) are never offered to a grammar."""
        if self._table is None:
            with self._lock:
                if self._table is None:
                    tok = self.tokenizer
                    raw = [""] * self._m.vocab
                    for text, i in tok.get_vocab(with_added_tokens=False).items():
                        if 0 <= i < len(raw):
                            raw[i] = text
                    control = list(self.stop_ids) + list(_added_tokens(tok))
                    self._table = _native().LlmTokenTable(raw, control)
        return self._table

    def grammar(self, gbnf: str, root: str = "root"):
        """A GBNF grammar (llama.cpp's format) for generate_ids(grammar=...). ValueError when it
        does not parse."""
        return _native().LlmGrammar(gbnf, self.token_table, root)

    def token_bytes(self, i: int) -> bytes:
        """The bytes token i stands for: its text even when that is half a character."""
        b = self.token_table.token_bytes(i)
        return b if b else self.decode([i]).encode("utf-8")

    # ── saved contexts ────────────────────────────────────────────────────────────────
    def save_context(self, *, system: bool = False) -> None:
        """Keeps the context as it stands (the oldest saved one goes past prefix_cache).

        A saved context holds the key / value cache of all its positions, so a conversation's
        earlier saves, each a start of the next, would add up to several copies of it. Of the
        saved contexts this one continues, only the closest is kept (a reply generated again
        resumes from it), besides those saved at the end of a system prompt (system=True)."""
        if self.prefix_cache <= 0 or not self._ctx:
            return
        key = tuple(self._ctx)
        if key in self._saved:
            self._saved.move_to_end(key)
            return
        older = sorted((k for k in self._saved if len(k) < len(key) and k not in self._system
                        and key[:len(k)] == k), key=len)
        for k in older[:-1]:
            del self._saved[k]
        self._saved[key] = self._m.save()
        if system:
            self._system.add(key)
        while len(self._saved) > self.prefix_cache:
            self._system.discard(self._saved.popitem(last=False)[0])

    def _resume(self, ids: list) -> list:
        """Puts the context at the longest start of ids it holds or has saved; returns the rest."""
        n = len(self._ctx)
        if 0 < n <= len(ids) and ids[:n] == self._ctx:
            return ids[n:]  # the next turn of a chat (empty: the context is the prompt already)
        best = None
        for key in self._saved:
            if len(key) <= len(ids) and (best is None or len(key) > len(best)) and tuple(ids[:len(key)]) == key:
                best = key
        if best is None:
            self.reset()
            return ids
        try:
            self._m.restore(self._saved[best])
        except RuntimeError as e:
            if not (self.front and "front board" in str(e)):
                raise
            # The front board no longer holds its part of the saved contexts (it went away, or
            # the connection to it was made again since): none is of use. Start over, which
            # connects again (and raises if that board is still away).
            self._saved.clear()
            self._system.clear()
            self.reset()
            return ids
        self._saved.move_to_end(best)
        self._ctx = list(best)
        return ids[len(best):]

    def generate_ids(self, prompt_ids: Sequence[int], *, max_new_tokens: int = 256, temperature: float = 0.0,
                     top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0, repetition_penalty: float = 1.0,
                     presence_penalty: float = 0.0, frequency_penalty: float = 0.0, penalty_last_n: int = -1,
                     logit_bias: Optional[dict] = None, seed: Optional[int] = None,
                     stop_ids: Optional[Sequence[int]] = None, save_at: int = 0,
                     keep_at: int = 0, grammar: Optional[str] = None, grammar_after: Optional[int] = None,
                     logprobs: int = -1, cancelled: Optional[Callable[[], bool]] = None,
                     capture_hidden: Optional[Sequence[int]] = None) -> Iterator[int]:
        """Yields generated token ids (a stop id ends it and is not yielded).

        cancelled: a quick check such as threading.Event.is_set, on the model thread. True
        ends generation. On one board it stops prefill at the next block boundary, clearing the
        active sequence. Completed prefix saves remain usable. With a front board, a feed already
        in progress runs to completion.

        The penalties look at the tokens this call generates (the last penalty_last_n of them;
        -1: all): repetition_penalty divides a positive logit of a token already generated
        (multiplies a negative one), presence_penalty subtracts once from it and
        frequency_penalty once per time it occurred, as OpenAI's do. logit_bias maps token ids to
        values added to their logits (clamped to -100..100). save_at: also save the context after
        the prompt's first save_at tokens (a system prompt). keep_at: save the context after the
        prompt's first keep_at tokens instead of after the reply: a chat's next prompt agrees with
        this one up to there (turn_length), not through the reply as the model wrote it.

        grammar: GBNF (llama.cpp's format; rcdl.llm.json_grammar() writes it from a JSON Schema):
        only tokens that keep the reply a possible match are sampled, and the reply ends when it
        is a whole match that cannot go on (or at a stop id, allowed once it is a whole match).
        grammar_after: a token id after which the grammar starts (a thinking block's end), the
        tokens up to it unconstrained. logprobs >= 0: last_logprobs gets, for each token yielded,
        its log probability under the model's own distribution (before temperature, penalties,
        bias and grammar) and the `logprobs` most likely alternatives; decoding then goes one
        token a step (no speculative steps), since each step's logits are read. capture_hidden:
        token ids whose hidden state at the token's own position is kept -- the last decoder
        layer's output before the final norm ([hidden] float32), which is what a mask decoder
        reads: after the generation, last_hidden_captures holds (token, hidden) in emission
        order, one per emitted captured token (decoding then goes one token a step too)."""
        g = self._prepare(prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                          top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty,
                          presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                          penalty_last_n=penalty_last_n, logit_bias=logit_bias, seed=seed, stop_ids=stop_ids,
                          save_at=save_at, keep_at=keep_at, grammar=grammar, grammar_after=grammar_after,
                          logprobs=logprobs)
        self.last_logprobs = []
        self.last_hidden_captures = []
        capture = set(capture_hidden) if capture_hidden else None
        try:
            yield from self._generate(g.ids, g.sampler, g.stops, g.max_new_tokens, g.save_at, g.keep_at, g.later,
                                      g.logprobs, g.images, cancelled, capture)
        except RuntimeError as e:
            if self.front and "front board" in str(e):
                # The other board went away: what this one holds no longer matches anything
                # there. The next call starts from an empty context and connects again.
                self._ctx = []
                self._saved.clear()
                self._system.clear()
            raise

    def _prepare(self, prompt_ids, *, max_new_tokens=256, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0,
                 repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, penalty_last_n=-1,
                 logit_bias=None, seed=None, stop_ids=None, save_at=0, keep_at=0, grammar=None, grammar_after=None,
                 logprobs=-1) -> "_Generation":
        """A generation's settings, checked, and its sampler(s) (generate_ids' arguments)."""
        ids = list(prompt_ids)
        if not ids:
            raise ValueError("generate: an empty prompt")
        stops = set(self.stop_ids if stop_ids is None else stop_ids)
        knobs = (temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty,
                 penalty_last_n, logit_bias, seed)
        g = self.grammar(grammar) if grammar else None  # (a bad grammar fails before anything runs)
        sampler = self._sampler(*knobs, None if grammar_after is not None else g)
        later = (grammar_after, lambda: self._sampler(*knobs, g)) if g is not None and grammar_after is not None else None
        if len(ids) + max_new_tokens > self._m.max_context:
            raise ValueError(f"prompt ({len(ids)}) + max_new_tokens ({max_new_tokens}) exceed the context "
                             f"({self._m.max_context})")
        return _Generation(ids, sampler, stops, max_new_tokens, save_at, keep_at, later, logprobs,
                           self._images_of(prompt_ids, ids))

    def _images_of(self, prompt_ids, ids: list) -> dict:
        """The pixels of the images a prompt's ids stand for, by id: those chat_ids gave the ids,
        else those the cache of recent images holds now (ids that come as a plain list), so that
        a generation waiting its turn keeps them."""
        images = dict(getattr(prompt_ids, "images", None) or {})
        want = {t for t in ids if t < 0}.difference(images)
        if want:
            with self._lock:
                images.update((k, self._images[k]) for k in want if k in self._images)
        return images

    def _generate(self, ids, sampler, stops, max_new_tokens, save_at, keep_at, later=None,
                  logprobs=-1, images=None, cancelled=None, capture=None) -> Iterator[int]:
        nxt, kept = self._prefill(ids, sampler, save_at, keep_at, images, cancelled)
        if nxt is None:
            return
        try:
            yield from self._decode(nxt, sampler, stops, max_new_tokens, later, logprobs, cancelled, capture)
        finally:
            if not kept:
                self.save_context()

    def _prefill(self, ids, sampler, save_at, keep_at, images=None, cancelled=None) -> tuple:
        """The prompt into the context (from a saved one where it can), saving it at save_at and
        keep_at on the way: (the token sampled after it, whether the context the next turn wants
        is saved already). None in place of a token means cancelled. images: its images'
        pixels by id (_images_of)."""
        def feed(part, pick=None):
            # Only a complete feed can extend the Python context or become a cache key.
            try:
                token = self._feed(part, pick, images, cancelled)
            except BaseException:
                if cancelled is not None and not self._front:
                    self.reset()  # a failed cancellation check also discards native state
                raise
            if token is None:
                self._ctx = []  # the native call has emptied the current sequence
            else:
                self._ctx.extend(part)
            return token

        if cancelled is not None and cancelled():
            return None, False
        todo = self._resume(ids)
        self.last_cached = len(ids) - len(todo)
        kept = False
        for at, system in sorted({(save_at, True), (keep_at, False)}, key=lambda x: (x[0], not x[1])):
            cut = at - len(self._ctx)
            if at <= 0 or self.prefix_cache <= 0:
                continue
            if cut == 0 and tuple(self._ctx) in self._saved:
                kept = kept or not system  # (resumed from that very save)
            elif 0 < cut < len(todo) and (todo[cut - 1] >= 0 or todo[cut] >= 0):
                # (a cut between text tokens, or right after an image's rows -- not inside one)
                if feed(todo[:cut]) is None:
                    return None, False
                self.save_context(system=system)
                todo = todo[cut:]
                kept = kept or not system
        return feed(todo, sampler), kept

    def _image_data(self, ids: list, i: int, images: Optional[dict]) -> tuple:
        """The image whose negative id starts at ids[i]: its rows (and optional DeepStack features,
        encoded once and cached), its prepared shape and the index past its run."""
        v = self.vision
        rgb = images.get(ids[i]) if images else None
        if rgb is None:
            with self._lock:
                rgb = self._images.get(ids[i])
        if v is None or rgb is None:
            raise ValueError("negative ids stand for images given in chat messages")
        count = v.tokens(rgb.shape)
        j, n = i, len(ids)
        while j < n and ids[j] == ids[i] and j - i < count:
            j += 1
        if j - i != count:
            raise ValueError("an image's rows are fed whole")
        key = ids[i]
        rows = self._rows.get(key)
        ds_cache = getattr(self, "_deepstack", None)
        pre_cache = getattr(self, "_premerge", None)
        has_ds = getattr(v, "deepstack", 0) > 0
        has_pre = getattr(v, "premerge", 0) > 0
        ds = ds_cache.get(key) if (has_ds and ds_cache is not None) else None
        pre = pre_cache.get(key) if (has_pre and pre_cache is not None) else None
        if rows is None or (has_ds and ds is None) or (has_pre and pre is None):
            if has_ds or has_pre:
                rows, ds, pre = v.embed_all(rgb)
            else:
                rows, ds, pre = v.embed(rgb), None, None
            self._rows[key] = rows
            if has_ds and ds_cache is not None:
                ds_cache[key] = ds
            if has_pre and pre_cache is not None:
                pre_cache[key] = pre
            while len(self._rows) > 8:
                old = self._rows.popitem(last=False)[0]
                if ds_cache is not None:
                    ds_cache.pop(old, None)
                if pre_cache is not None:
                    pre_cache.pop(old, None)
        return rows, ds, rgb.shape, j

    def _image_rows(self, ids: list, i: int, images: Optional[dict]) -> tuple:
        """The image whose negative id starts at ids[i]: (rows, shape, end_index)."""
        rows, _, shape, j = self._image_data(ids, i, images)
        return rows, shape, j

    def _feed(self, ids: list, sampler=None, images: Optional[dict] = None, cancelled=None):
        """Feeds ids, an image's rows where its negative id stands (its pixels from `images`, else
        from the cache of recent images); with a sampler, returns the token sampled after them.
        Tokens and images go in as one prompt (in blocks across them), each row's numbers what
        feeding the runs one by one gives. Returns True without a sampler, None on cancellation."""
        checks = {"cancelled": cancelled} if cancelled is not None and not self._front else {}
        if any(t < 0 for t in ids) and not self._front:
            v = self.vision
            rows, ds_list, pos3, cur, i = [], [], [], self._m.rope_position, 0
            while i < len(ids):
                if ids[i] >= 0:
                    pos3.append((cur, cur, cur))
                    cur, i = cur + 1, i + 1
                    continue
                if cancelled is not None and cancelled():
                    self.reset()
                    return None
                r, ds, shape, i = self._image_data(ids, i, images)
                p = v.positions(shape, cur)
                rows.append(r)
                if ds is not None:
                    ds_list.append(ds)
                pos3.extend(map(tuple, p))
                cur = int(p.max()) + 1
            if ds_list and len(ds_list) != len(rows):
                raise ValueError("deepstack features missing for one or more images")
            cat_rows = np.ascontiguousarray(np.concatenate(rows), dtype=np.float32)
            pos_arr = np.ascontiguousarray(pos3, dtype=np.int32)
            if ds_list:
                checks["deepstack"] = np.ascontiguousarray(np.concatenate(ds_list, axis=1), dtype=np.float32)
            if self._m.feed_mixed(np.array(ids, np.int32), cat_rows, pos_arr, v.image_token, **checks) is None:
                return None
            return self._m.sample(sampler) if sampler is not None else True
        i, n = 0, len(ids)
        while i < n:
            if self._front and cancelled is not None and cancelled():
                self.reset()
                return None
            j = i
            if ids[i] >= 0:
                while j < n and ids[j] >= 0:
                    j += 1
                if j == n and sampler is not None:
                    return self._m.feed_sample(ids[i:j], sampler, **checks)
                if self._m.feed(ids[i:j], **checks) is None:
                    return None
            else:
                v = self.vision
                rows, ds, shape, j = self._image_data(ids, i, images)
                if ds is not None:
                    self._m.feed_embeddings(rows, v.positions(shape, self._m.rope_position), v.image_token,
                                            deepstack=ds)
                else:
                    self._m.feed_embeddings(rows, v.positions(shape, self._m.rope_position), v.image_token)
            i = j
        return self._m.sample(sampler) if sampler is not None else True

    def _decode(self, nxt: int, sampler, stops: set, max_new_tokens: int, later=None,
                logprobs: int = -1, cancelled=None, capture: Optional[set] = None) -> Iterator[int]:
        # (logprobs and capture read every step's logits/hidden, so they disable speculative steps)
        spec = self._m.speculative and logprobs < 0 and not capture
        emitted = 0
        while emitted < max_new_tokens:
            if cancelled is not None and cancelled():
                return
            if nxt < 0 or nxt in stops:
                if nxt >= 0:  # the stop token closes the turn in the context too
                    self._m.feed([nxt])
                    self._ctx.append(nxt)
                return
            if logprobs >= 0:  # (the logits after the token before it are still the last ones)
                lp, top = self._m.logprobs(nxt, logprobs)
                self.last_logprobs.append((nxt, lp, top))
            yield nxt
            emitted += 1
            if emitted >= max_new_tokens or (cancelled is not None and cancelled()):
                return
            if later is not None and nxt == later[0]:  # (the grammar starts here)
                sampler, later = later[1](), None
            cur = nxt
            if spec:  # one or two tokens a step; all but the last are fed
                toks = self._m.spec_step(cur, sampler)
                self._ctx.append(cur)
                if len(toks) == 2:
                    self._ctx.append(toks[0])
                    if toks[0] in stops or (cancelled is not None and cancelled()):
                        return
                    yield toks[0]
                    emitted += 1
                    if emitted >= max_new_tokens:
                        return
                    if later is not None and toks[0] == later[0]:
                        # (the grammar starts after the first of the two, which is fed: the
                        # second was sampled without it, so it is sampled again, with it, from
                        # the same logits)
                        sampler, later = later[1](), None
                        nxt = self._m.sample(sampler)
                        continue
                nxt = toks[-1]
            elif capture and cur in capture:
                # (before the final norm: the last decoder layer's residual stream, which is
                # what the mask decoder reads; last_hidden() is the final norm's output)
                self._m.capture_layers(True)
                try:
                    nxt = self._m.feed_sample([cur], sampler)
                    layers = self._m.layer_outputs()
                finally:
                    self._m.capture_layers(False)
                self.last_hidden_captures.append((cur, np.array(layers[-1, 0], dtype=np.float32)))
                self._ctx.append(cur)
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

    def system_length(self, messages: list, ids: Sequence[int], *, tools: Optional[list] = None) -> int:
        """How many of a chat prompt's tokens (ids) are its system message (and tools): a
        start several conversations share, worth saving (generate_ids' save_at). 0: none."""
        if not messages or messages[0].get("role") not in ("system", "developer") and not tools:
            return 0
        head = [messages[0]] if messages[0].get("role") in ("system", "developer") else []
        try:
            history, _ = self.chat_format.render(head, tools=tools)
            sys_ids = self.encode(history)
        except _chatfmt.ChatError:
            # A template that wants a question after the system message: what two prompts with
            # different questions share (the system message and the question's opening).
            try:
                two = [self.encode(self.chat_format.render(head + [{"role": "user", "content": q}], tools=tools)[0])
                       for q in ("a", "Z")]
            except _chatfmt.ChatError:
                return 0
            n = 0
            while n < min(len(two[0]), len(two[1])) and two[0][n] == two[1][n]:
                n += 1
            sys_ids = two[0][:n]
        return len(sys_ids) if sys_ids and list(ids[:len(sys_ids)]) == sys_ids else 0

    def turn_length(self, messages: list, ids: Sequence[int], *, enable_thinking: bool = False,
                    tools: Optional[list] = None) -> int:
        """How many of a chat prompt's tokens (ids) the conversation's next prompt starts with:
        all but the opening of the reply. (The template writes an earlier reply into the next
        prompt without its thinking block, an empty one included, so the context after a reply
        is not a start of the next prompt; the context here is: generate_ids' keep_at.) 0: unknown."""
        try:
            history, opener = self.chat_format.render(self._marked(messages)[0], tools=tools,
                                                      enable_thinking=enable_thinking)
        except _chatfmt.ChatError:
            return 0
        head, whole = self.encode(history), self.encode(history + opener)
        n = len(whole) - len(head)
        return len(ids) - n if 0 < n < len(ids) and whole[:len(head)] == head else 0

    def _marked(self, messages: list) -> tuple:
        """The messages with every image part replaced by its placeholder text, and the parts."""
        parts_out, msgs = [], []
        # (marked image=True: a template that orders a turn's images itself, PaddleOCR-VL's, finds them)
        mark = {"type": "text", "text": getattr(self.vision, "placeholder", None) or
                "<|vision_start|><|image_pad|><|vision_end|>", "image": True}
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, dict) and p.get("type") in ("image", "image_url"):
                        parts_out.append(p)
                        parts.append(mark)
                    else:
                        parts.append(p)
                m = dict(m, content=parts)
            msgs.append(m)
        return msgs, parts_out

    def _image(self, part: dict):
        """An image content part -> the encoder's view of it (Vision.prepare: RGB uint8, resized
        with its aspect ratio kept)."""
        img = part.get("image")
        if img is None and isinstance(part.get("image_url"), (dict, str)):
            url = part["image_url"].get("url") if isinstance(part["image_url"], dict) else part["image_url"]
            if not isinstance(url, str):
                raise _chatfmt.ChatError("an image_url part needs a url")
            if url.startswith("data:"):
                img = _data_image(url)
            elif url.startswith(("http://", "https://")):
                raise _chatfmt.ChatError("images by http(s) URL are not fetched: send a data: URL")
            else:
                img = url[len("file://"):] if url.startswith("file://") else url
        if img is None:
            raise _chatfmt.ChatError("an image part needs 'image' or 'image_url'")
        return self.vision.prepare(img)

    def chat_ids(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None) -> list:
        """A chat prompt's token ids, an image's rows standing as negative ids (see _feed). With
        images, the list carries their pixels too (its `images`): a generation from it (generate_ids,
        rcdl.llm.batch.Batcher.submit) takes them from there, however long it waits its turn."""
        if not any(isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") in
                   ("image", "image_url") for p in m["content"]) for m in messages):
            return self.encode(self.chat_prompt(messages, enable_thinking=enable_thinking, tools=tools))
        if self.vision is None:
            raise _chatfmt.ChatError("this model has no vision encoder (rcdl.llm.vision attach)")
        msgs, parts = self._marked(messages)
        images = [self._image(p) for p in parts]
        ids = self.encode(self.chat_prompt(msgs, enable_thinking=enable_thinking, tools=tools))
        pad, v = self.vision.image_token, self.vision
        if ids.count(pad) != len(images):
            raise _chatfmt.ChatError(f"the text itself holds {self.tokenizer.id_to_token(pad)}")
        out, pixels, k = [], {}, 0
        for t in ids:
            if t != pad:
                out.append(t)
                continue
            rgb = images[k]
            k += 1
            digest = hashlib.sha1(repr(rgb.shape).encode() + rgb.tobytes()).digest()
            key = -1 - int.from_bytes(digest[:4], "little") % (1 << 30)
            pixels[key] = rgb
            out += [key] * v.tokens(rgb.shape)
        with self._lock:
            for key, rgb in pixels.items():
                self._images[key] = rgb
                self._images.move_to_end(key)
            while len(self._images) > 16:
                self._images.popitem(last=False)
        return _ChatIds(out, pixels)

    def stream_chat(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None,
                    **kw) -> Iterator[str]:
        """The reply's raw text as it is generated (thinking and tool calls included, in the
        model's own syntax: chat_message parses them). tools: OpenAI-style function tools.
        grammar= (see generate_ids) constrains the reply; with thinking on, from after the
        thinking block."""
        ids = self.chat_ids(messages, enable_thinking=enable_thinking, tools=tools)
        if kw.get("grammar") and enable_thinking and "grammar_after" not in kw:
            kw["grammar_after"] = _reply.after_thinking(self)
        kw.setdefault("save_at", self.system_length(messages, ids, tools=tools))
        kw.setdefault("keep_at", self.turn_length(messages, ids, enable_thinking=enable_thinking, tools=tools))
        return self._text(self.generate_ids(ids, **kw))

    def reply(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None,
              stop: Sequence[str] = (), max_new_tokens: Optional[int] = None, **kw) -> "_reply.Reply":
        """The reply as it is generated, its thinking apart from its text: iterate for ("reasoning" |
        "content", text); then its message, tool calls, finish_reason and token counts (rcdl.llm.reply).
        stop: end it before any of these texts. Without max_new_tokens: up to 512, or what the
        context has left. A prompt that does not fit raises rcdl.llm.reply.TooLong. kw: generate_ids'."""
        return _reply.ModelReply(self, messages, enable_thinking=enable_thinking, tools=tools, stop=stop,
                                 max_new_tokens=max_new_tokens, **kw)

    def chat(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None, **kw) -> str:
        """The reply's content (a thinking block, when enabled, is left out: chat_message has it,
        and the tool calls)."""
        return self.chat_message(messages, enable_thinking=enable_thinking, tools=tools, **kw).get("content") or ""

    def chat_message(self, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None,
                     **kw) -> dict:
        """The reply as an OpenAI-style assistant message: role, content, and reasoning_content
        (thinking on) or tool_calls (when the model calls one of `tools`) when present. Append it
        to the messages as it is to continue the conversation."""
        text = "".join(self.stream_chat(messages, enable_thinking=enable_thinking, tools=tools, **kw))
        return self.chat_format.parse_reply(text, enable_thinking=enable_thinking, tools=tools)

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
    """A converted model directory -> Model. Keywords: max_context (8192), prefill_chunk (64),
    threads (4), pin_threads (True), all_logits (False), speculative (True: decode with the model's
    multi-token-prediction layer when it has one; the same tokens, faster), prefix_cache (4: the
    contexts kept to continue from, each in memory; the server keeps 8, as it serves several
    conversations), npu_core (-1: all the NPU cores; 0, 1 or 2: that one only,
    leaving the others to vision models running at the same time), npu_attention (True: a prompt
    block over a long context computes its attention's matrix products on the NPU, several times
    faster for long prompts, for a copy of the key / value cache in NPU memory), overlap (True: a
    prompt of more than one block runs two blocks at once, a layer apart, the CPU's work on one
    overlapping the NPU's on the other; the same results), front ("": none; "host:port": the
    model's first layers run on another board, which serves them with `python -m rcdl.llm.front`,
    and this one runs the rest: the same results, a long prompt about twice as fast), load_head (True:
    set False for encode() / token_logits() callers such as Decider to skip packing the NPU vocabulary
    head, saving ~262 MB of NPU memory on d1-2b-w8), vision_core (-1: the vision encoder uses all the
    NPU cores; 0, 1 or 2: that one only, so the language model on another core can overlap with it)."""
    return Model(path, **kw)

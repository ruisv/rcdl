# SPDX-License-Identifier: Apache-2.0
"""Several generations at once on one model: rcdl.llm.load(..., sequences=N), then

    b = Batcher(model)
    job = b.submit(prompt_ids, max_new_tokens=256, temperature=0.7)   # generate_ids' arguments
    for token in job.tokens():
        ...

A thread owns the model. A new generation's prompt is fed on a free sequence (from a saved context
where one starts it, as Model.generate_ids does); then every step takes one token of each running
generation through the model together (decode_batch), which reads the weights once for all of
them. Generation is bandwidth-bound, so four at once give about 2.7 times the tokens of one. A
generation alone goes on with speculative steps, as generate_ids does. Each generation's tokens are
the ones generate_ids would give it alone (greedy: the same; sampling: from the same
distribution); a reply that would have used speculative steps alone gives the same tokens either way.
"""
from __future__ import annotations

import queue
import threading
from typing import Iterator, Sequence

from . import Model, _native

__all__ = ["Batcher", "Job"]


class Job:
    """One generation in a Batcher: its tokens as they come (tokens()), and its logprob entries
    when asked for (logprobs: (id, logprob, [(id, logprob), ...]) per token, as Model.last_logprobs)."""

    def __init__(self, gen, cancelled=None):
        self._cancelled = cancelled
        self.gen = gen
        self.logprobs: list = []
        self._q: "queue.Queue" = queue.Queue()
        self._closed = False
        self.seq = -1
        self.cur = -1        # the token sampled and not yet given out
        self.cur_lp = None   # its logprob entry
        self.emitted = 0
        self.kept = False
        self.sampler = gen.sampler
        self.later = gen.later

    def tokens(self) -> Iterator[int]:
        """The generated token ids (a stop id ends it and is not given), as they come."""
        while True:
            kind, value = self._q.get()
            if kind == "token":
                yield value
            elif kind == "end":
                return
            else:
                raise value

    def _stopped(self):
        return self._closed or (self._cancelled is not None and self._cancelled())

    def close(self) -> None:
        """No more tokens wanted (a stop string came, or the client went): the generation ends at
        its next prompt block or decoding step. Calling it after the end does nothing."""
        self._closed = True


class Batcher:
    """Runs generations on a Model loaded with sequences > 1, decoding them together."""

    def __init__(self, model: Model):
        if model.sequences < 2:
            raise ValueError("Batcher: load the model with sequences=2 or more")
        self.m = model
        self._pending: "queue.Queue" = queue.Queue()
        self._free = list(range(model.sequences))
        self._active: list = []
        self._closing = False
        self._thread = threading.Thread(target=self._loop, name="rcdl-llm-batcher", daemon=True)
        self._thread.start()

    def submit(self, prompt_ids: Sequence[int], *, cancelled=None, **kw) -> Job:
        """A generation (Model.generate_ids' keyword arguments); its errors in the settings raise
        here, the rest from Job.tokens()."""
        if self._closing:
            raise RuntimeError("Batcher: closed")
        job = Job(self.m._prepare(prompt_ids, **kw), cancelled)
        self._pending.put(job)
        return job

    def close(self) -> None:
        """Finishes the generations under way and the ones submitted, then lets go of the model."""
        if not self._closing:
            self._closing = True
            self._pending.put(None)
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def running(self) -> int:
        return len(self._active)

    # ── the model's thread ──────────────────────────────────────────────────────────
    def _loop(self):
        done = False  # (close(): the end marker came; the generations under way still finish)
        while not (done and not self._active):
            try:
                if not self._active and not done:
                    job = self._pending.get()
                    if job is None:
                        done = True
                        continue
                    self._start(job)
                while self._free and not self._pending.empty():
                    job = self._pending.get_nowait()
                    if job is None:
                        done = True
                        break
                    self._start(job)
                self._step()
            except Exception as e:  # (a failure of the model itself: every running generation ends with it)
                for j in list(self._active):
                    self._end(j, error=e)

    def _start(self, job: Job):
        # The free sequence whose context the prompt continues (the next turn of a chat), else any.
        ids = job.gen.ids

        def held(i):
            c = self.m._ctx_of(i)
            return len(c) if 0 < len(c) <= len(ids) and ids[:len(c)] == c else 0

        seq = max(self._free, key=held)
        self._free.remove(seq)
        job.seq = seq
        try:
            self.m.use(seq)
            job.cur, job.kept = self.m._prefill(ids, job.sampler, job.gen.save_at, job.gen.keep_at,
                                                job.gen.images, job._stopped)
            if job.cur is None:
                self._free.append(seq)
                job._q.put(("end", None))
                return
            if job.gen.logprobs >= 0 and job.cur >= 0:
                job.cur_lp = (job.cur, *self.m._m.logprobs(job.cur, job.gen.logprobs))
        except Exception as e:
            self._free.append(seq)
            job._q.put(("error", e))
            return
        self._active.append(job)

    def _give(self, job: Job) -> bool:
        """Gives out job.cur, or ends the job; True when it needs the next token."""
        g, nxt = job.gen, job.cur
        try:
            stopped = job._stopped()
        except Exception as e:  # a request's callback must not stop other sequences
            self._end(job, error=e)
            return False
        if stopped:
            self._end(job)
            return False
        if nxt < 0 or nxt in g.stops:
            self._end(job, stop=nxt if nxt >= 0 else None)
            return False
        if job.cur_lp is not None:
            job.logprobs.append(job.cur_lp)
            job.cur_lp = None
        job._q.put(("token", nxt))
        job.emitted += 1
        if job.emitted >= g.max_new_tokens:
            self._end(job)
            return False
        if job.later is not None and nxt == job.later[0]:  # (the grammar starts here)
            job.sampler, job.later = job.later[1](), None
        return True

    def _step(self):
        go = [j for j in list(self._active) if self._give(j)]
        if not go:
            return
        if len(go) == 1 and self._pending.empty() and self.m._m.speculative and go[0].gen.logprobs < 0:
            self._spec(go[0])
            return
        rows = self.m._m.decode_batch([j.cur for j in go], [j.seq for j in go])
        for j, row in zip(go, rows):
            self.m._ctx_of(j.seq).append(j.cur)
            nxt = j.sampler.pick(row)
            if j.gen.logprobs >= 0 and nxt >= 0:
                j.cur_lp = (nxt, *_native().llm_logprobs(row, nxt, j.gen.logprobs))
            j.cur = nxt

    def _spec(self, j: Job):
        """A generation alone: a speculative step (one or two tokens), as Model._decode takes it."""
        m = self.m
        m.use(j.seq)
        toks = m._m.spec_step(j.cur, j.sampler)
        m._ctx.append(j.cur)
        if len(toks) == 2:
            m._ctx.append(toks[0])
            if toks[0] in j.gen.stops:  # (fed already: it closes the turn)
                self._end(j)
                return
            switch = j.later is not None and toks[0] == j.later[0]
            j.cur = toks[0]
            if not self._give(j):
                return
            if switch:
                # (the grammar started after the first of the two, which is fed: the second was
                # sampled without it, so it is sampled again, with it, from the same logits)
                j.cur = m._m.sample(j.sampler)
                return
        j.cur = toks[-1]

    def _end(self, job: Job, stop=None, error=None):
        m = self.m
        if job in self._active:
            self._active.remove(job)
            try:
                m.use(job.seq)
                if stop is not None:  # the stop token closes the turn in the context too
                    m._m.feed([stop])
                    m._ctx.append(stop)
                if not job.kept:
                    m.save_context()
            except Exception as e:  # (the reply is out; a context not saved only costs the next turn)
                error = error or e
            self._free.append(job.seq)
        job._q.put(("error", error) if error is not None else ("end", None))

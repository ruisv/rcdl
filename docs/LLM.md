# Language models on the NPU

[中文](LLM.zh.md)

RCDL runs large language models on the RK3588 NPU with its own NPU stack: no
librknnrt and no rkllm. The first model family is **Qwen3.5** (text), a hybrid
of Gated DeltaNet and gated attention layers. Qwen3.5-0.8B and 2B have been
verified. Dense **Qwen3** models (attention only) run on the same engine; Qwen3-0.6B has been
verified. Qwen3.5 also reads **images**: its vision encoder runs on the NPU too.

- [What runs where](#what-runs-where)
- [Speculative decoding](#speculative-decoding)
- [Converting a model](#converting-a-model)
- [Python](#python)
- [C++ and the command-line tool](#c-and-the-command-line-tool)
- [An OpenAI-compatible server](#an-openai-compatible-server)
- [In the voice assistant](#in-the-voice-assistant)
- [Images](#images)
- [Sharing the NPU with vision models](#sharing-the-npu-with-vision-models)
- [Accuracy](#accuracy)
- [Speed](#speed)
- [Limits](#limits)

## What runs where

Every linear layer runs on the NPU, on all three cores: the projections into and out of each
Gated DeltaNet and attention layer, the MLP, and the vocabulary head. The CPU does the rest in
float32 on the four big cores: the norms and the residual stream, the Gated DeltaNet's causal
convolution and its recurrent state, attention over a float16 key / value cache, and the SwiGLU
product. A prompt is fed in blocks of tokens (64 by default), so the NPU reads each layer's
weights once per block; decoding reads all of them once per token.

Two precisions:

| | weights | activations into the NPU | weights read per token |
|---|---|---|---:|
| `fp16` | float16 | float16 | 1.50 GB |
| `w8` | int8, one scale per output channel | int8, one scale per token, computed on the CPU | 0.75 GB |

`w8` also rotates the residual stream with a Hadamard transform and the inputs of three
layers (the Gated DeltaNet's and attention's output projections and the MLP's down
projection) with Hadamard transforms applied on the CPU: the rotations are folded into the
weights where they can be, cost no extra weight bytes, and remove most of what int8 activations
would otherwise lose (see [Accuracy](#accuracy)). The NPU computes the int8 products exactly
and hands the integer sums back as float32; the CPU multiplies them by the token's and the
channel's scales.

## Speculative decoding

Qwen3.5 comes with a multi-token-prediction (MTP) layer: from a position's hidden state and the
token after it, it drafts the token after that. RCDL decodes with it by default. Each step drafts
one token, runs the current token and the draft through the model together (two rows: the same
weight reads as one), and takes the draft when the model's own choice for that position is the
draft. A step yields one or two tokens. The tokens are exactly the ones decoding a token at a
time gives: greedy, the same tokens (checked token by token in the tests); sampled, the same
distribution, as every token is drawn from the model's own logits and the draft only decides how
many come out of one step. A rejected draft is undone without copying: the Gated DeltaNet keeps
two copies of its state and the step writes the first token's state to the spare one.

The draft's logits come from the vocabulary head, which a draft would otherwise read in full
(254 MB in `w8`). A draft vocabulary, the tokens the model actually uses, makes it a fraction:

```bash
python -m rcdl.llm.draft_vocab qwen3.5-0.8b-w8      # about 20 minutes on the board
```

It counts the tokens of the model's own replies to built-in prompts (Chinese and English; add
your own text with `--text FILE`) and keeps the 65536 most common, filling up with the lowest ids,
in `draft_vocab.txt` (named in `model.json`). A token outside it is never drafted; the output is
unchanged either way. `load(..., speculative=False)` decodes a token at a time.

## Converting a model

A model is a directory made from the Hugging Face checkpoint as published
(`config.json`, `*.safetensors`, `tokenizer.json`, `tokenizer_config.json`):

```bash
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-w8 --precision w8
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-fp16 --precision fp16
python -m rcdl.llm.convert Qwen3-0.6B qwen3-0.6b-w8 --precision w8
```

The converter needs only numpy, so it also runs on a machine without RCDL installed:
`python path/to/rcdl/llm/convert.py SRC DST --precision w8`. It takes about 3 minutes on the
board for `w8` (1 minute for `fp16`). The directory holds `model.json` (the architecture,
sizes, precision and the files' SHA-256), `weights.safetensors` (the weights in the engine's
layout, read in place when the model loads) and the two tokenizer files.

`--no-rotate` makes a `w8` model without the rotations (for comparison: it loses more, see
below); `--seed` picks the rotations' random signs.

## Python

Tokenizing needs Hugging Face's `tokenizers` package (`conda install -c conda-forge tokenizers`
or `pip install tokenizers`).

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")

print(m.chat([{"role": "user", "content": "用两句话介绍一下长江。"}]))

for piece in m.stream_chat([{"role": "user", "content": "Write a haiku about autumn."}],
                           temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=128):
    print(piece, end="", flush=True)
```

- `load(path, max_context=4096, prefill_chunk=64, threads=4, pin_threads=True, all_logits=False,
  speculative=True, prefix_cache=4)`.
  `max_context` sizes the key / value cache (12 KiB per token). The CPU workers are pinned to
  the big cores; the calling thread is pinned to one of them while it runs the model and is
  given back its own affinity afterwards.
- `chat(messages, enable_thinking=False, **sampling)` returns the reply's text;
  `chat_message(...)` the reply as an OpenAI-style message (`content`, and
  `reasoning_content` when thinking is on); `stream_chat(...)` yields text as it is generated.
  The chat template is the model's own, rendered in Python (checked byte for byte against the
  checkpoint's Jinja template in the tests). Qwen3.5 thinks only when `enable_thinking=True`.
- `generate(prompt, ...)` / `stream(prompt, ...)` take a raw prompt (no chat template);
  `generate_ids(ids, ...)` works on token ids.
- Sampling: `max_new_tokens`, `temperature` (0 = greedy, the default), `top_k`, `top_p`,
  `min_p`, `repetition_penalty`, `seed`, `stop_ids`.
- The context carries over: a prompt that extends what the model has already seen (the next
  turn of the same conversation, rendered again) only feeds the new tokens. Besides, the last
  `prefix_cache` contexts are saved, at the end of every generation and at the end of a chat's
  system prompt: a prompt that starts with one of them (another conversation with the same
  system prompt, or one of several conversations taking turns) continues from it. Only saved
  points can be reused: the Gated DeltaNet's recurrent state cannot be cut back to an earlier
  position. Anything else starts from an empty context. `reset()` empties it.
- `perplexity(ids)` scores a token sequence (load with `all_logits=True`).
- `m.native` is the extension object underneath: `feed(ids)` returns the logits after the last
  token, `feed_all(ids)` after every token, `save()` / `restore(state)` a context (in C++,
  `Model::save()` / `restore()`), `timing()` where the time went.

## C++ and the command-line tool

`include/rcdl/llm/model.h`: `rcdl::llm::Model::load(dir, options)`, then `feed(ids, n)` returns
the logits after the last token (`feedAll` writes them after every one), `reset()`, `position()`,
`timing()`. `include/rcdl/llm/sampler.h` picks the next token (temperature, top-k, top-p, min-p,
typical-p, repetition / frequency / presence penalties, logit bias). The model works on token ids;
tokenizing is the caller's.

`llm_run` (built with the examples) runs a converted model on token ids:

```bash
llm_run qwen3.5-0.8b-w8 bench --prompt 512 --tokens 64      # prefill and decode speed
llm_run qwen3.5-0.8b-w8 greedy 248045,846,198,... --tokens 64
llm_run qwen3.5-0.8b-w8 ppl windows.npy --out nll.npy      # perplexity over int32 [n, L] windows
llm_run qwen3.5-0.8b-w8 mc tasks.txt                        # multiple choice by the options' logits
```

## An OpenAI-compatible server

```bash
python -m rcdl.llm.serve qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000 [--api-key KEY]
```

Python's standard library only. `GET /v1/models`, `POST /v1/chat/completions` (with `"stream":
true` as server-sent events; `"enable_thinking": true` or `chat_template_kwargs` for thinking, which
comes back as `reasoning_content`; `tools`, which come back as `tool_calls`), `POST
/v1/completions`, `GET /health`. Sampling: `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`repetition_penalty`, `seed`, `stop`. One request runs at a time; a conversation's next turn reuses
the context the model already holds.

## In the voice assistant

`examples/voice_assistant.py --llm qwen3.5-0.8b-w8`: what matches no command is answered by the
model in a sentence or two, spoken by the speech synthesis, and the conversation is kept for the
session (wake word, voice activity, recognition and synthesis as before, all on the NPU).

## Images

The checkpoint's vision encoder (for 0.8B a 12-layer vision transformer) is compiled for the NPU
at one image size, 384 x 384: an image is resized to it (its aspect ratio is not kept), cut into
16 x 16 patches, and becomes 144 rows of the language model's input, each turning by its row and
column in the model's rotary positions. Making the encoder takes a PC with torch and
transformers for the export, and this repository's NPU compiler:

```bash
python -m rcdl.llm.vision export Qwen3.5-0.8B vision_384.onnx
PYTHONPATH=scripts python -m rnpu vision_384.onnx vision_384.rnpu --precision fp16
python -m rcdl.llm.vision attach qwen3.5-0.8b-w8 vision_384.rnpu
```

`attach` copies the encoder into the model directory and records it in `model.json` (the model
must have been converted by this version: its `model.json` describes the multimodal rotary
positions). Then images go into chat messages as content parts:

```python
m = rcdl.llm.load("qwen3.5-0.8b-w8")
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "photo.jpg"},          # a path, a PIL image or an RGB array
    {"type": "text", "text": "Describe this image."}]}]))
```

OpenAI's `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` works too,
also through `rcdl.llm.serve`. An image already in the context (the next turn about the same
picture) is not encoded or fed again. Against Hugging Face's model in float32 on three photos:
the encoder's rows have a mean cosine similarity of 0.9992 to 0.9996 with float32's, and with
`fp16` greedy descriptions are the same token for token for 64 tokens on two of them, the
third parting where float32's top two logits are 0.036 apart.

## Sharing the NPU with vision models

A step of the language model is about a hundred short NPU jobs on all three cores. Next to a
vision model running back to back on any core, each of them waits behind that model's jobs:
with yolo11n on one core, `w8` decoding falls from 28.6 to 8.0 tokens/s (pinned clocks). Give
them cores of their own instead: `load(..., npu_core=0)` (C++ `LoadOptions::npu_core`,
`llm_run --core 0`) runs the language model on core 0 alone (12.8 tokens/s, 21.9 speculative),
and with yolo11n on cores 1 and 2 they mostly keep their speeds (9.4 to 11.2 tokens/s; yolo11n
124 frames/s against 132 alone). The tokens are the same on one core as on three.

## Accuracy

Measured against Hugging Face transformers' Qwen3.5-0.8B in float32 on the same token ids.
WikiText-2 (test split), 32 windows of 512 tokens, the logits at positions 256-510 scoring the
tokens after them (8160 targets); "top-1" is how often the most likely next token agrees with
the float32 model's.

| | perplexity | vs float32 | top-1 |
|---|---:|---:|---:|
| Hugging Face, float32 | 15.2279 | | |
| RCDL `fp16` | 15.2276 | −0.002% | 99.8% |
| RCDL `w8` | 15.2480 | +0.13% | 97.7% |
| RCDL `w8 --no-rotate` | 15.5085 | +1.84% | 93.6% |
| rkllm 1.3.1 W8A8 (its body with a float32 head)¹ | 15.6756 | +2.94% | |

¹ rkllm returns the logits of the last position only, so its perplexity was scored from the
last hidden states it can return for every position, through the checkpoint's float32 head.
Its full number, with its own int8 head, would be higher, not lower.

In the near-lossless range a perplexity moves by a few tenths of a percent with details that do
not make a model better or worse (the rotation's random signs, the order of a sum): the top-1
agreement is the steadier measure. On 4 windows of 4096 tokens: `fp16` +0.004%, `w8` +0.08%
against float32, and neither drifts with position. Over 8 chat prompts of 128 tokens, `fp16`'s
greedy tokens left float32's only at near ties (where float32's two most likely tokens were
less than 0.007 apart). The `w8` model's replies are fluent and its arithmetic right; they part
from float32's after a few to a few dozen tokens, mostly at near ties.

Multiple choice (0-shot, the option letter with the largest logit), 500 questions each from
MMLU (test) and C-Eval (validation):

| | MMLU | C-Eval |
|---|---:|---:|
| Hugging Face, float32 | 43.4% | 51.6% |
| RCDL `fp16` | 43.0% | 52.0% |
| RCDL `w8` | 45.0% | 51.2% |
| rkllm 1.3.1 W8A8 (its body with a float32 head)¹ | 39.0% | 47.6% |

With 500 questions, one standard error is about 2.2 points.

Qwen3-0.6B (dense): `fp16` perplexity 19.3783 against float32's 19.3781 (+0.001%), top-1 99.7%;
greedy over 128 tokens the same as float32's on 4 of the 8 prompts, the others parting where
float32's top two logits are within 0.02. `w8`: 19.5310 (+0.79%), top-1 95.8%.

Qwen3.5-2B in `w8` (1.88 GB of weights a token): perplexity 10.6523 against float32's 10.6327
(+0.18%), top-1 agreement 98.0%; speculative greedy identical to plain greedy on the 8 prompts
(0.77 of the drafts taken); 13.9 tokens/s a token at a time and 18.0 speculative without a draft
vocabulary (pinned clocks).

The prompt and the token-by-token paths give bit-identical results (`fp16` and `w8`), and the
two boards the engine was tested on (RK3588S and RK3588) give bit-identical perplexity targets.

## Speed

RK3588S, tokens per second, 64 tokens generated after a prompt of 64, 512 or 2048 tokens.
"Pinned": NPU at 1 GHz, DDR at its highest clock (2112 MHz), CPU on the performance governor;
"default": the board's own governors.

| | decode, 64 / 512 / 2048 | prompt, 64 / 512 / 2048 |
|---|---|---|
| RCDL `w8` + speculative, pinned³ | **38.2 / 42.7 / 34.1** | |
| RCDL `w8` + speculative, default³ | 35.6 / — / — | |
| RCDL `w8`, pinned | 28.9 / 28.0 / 26.0 | 195 / 196 / 151 |
| RCDL `w8`, default | 28.3 / 26.7 / 23.2 | 175 / 148 / 118 |
| RCDL `fp16`, pinned | 17.6 / 17.3 / 16.5 | 236 / 211 / 160 |
| rkllm 1.3.1 W8A8, pinned² | 23.4 / 23.3 / 22.2 | 137 / 178 / 200 |
| rkllm 1.3.1 W8A8, default² | 12.4 / 12.9 / 13.2 | 105 / 150 / 168 |

Qwen3-0.6B (pinned, 64-token prompt): `w8` 33.0 tokens/s, `fp16` 21.1 (no multi-token-prediction
layer, so no speculative decoding).

² rkllm's own timing, with prompts of 39, 266 and 746 tokens.
³ With a draft vocabulary from `rcdl.llm.draft_vocab`. "64": the mean over 8 chat prompts of 24
to 323 tokens (32.0 to 42.4 tok/s; 0.68 of the drafts taken); 512 and 2048: continuing WikiText
text, where drafts are right more often (0.94 and 0.83). Without a draft vocabulary: 34.3 on the
chat prompts.

Decoding reads every weight once per token, so its speed is the DDR bandwidth divided by the
weight bytes: `w8` reads 752 MB a token at about 29 GB/s, close to what the DDR delivers;
speculative decoding gets past that by taking more than one token from one read. Under
the board's default governors rkllm decodes at about half its pinned speed, while RCDL's hardly
changes: its load keeps the DDR governor at the top clock. Loading
takes about 5 s (`fp16`) or 7 s (`w8`) with the file in the page cache; memory use is the
weights (0.75 or 1.5 GB) plus the key / value cache.

## Limits

- Qwen3.5 0.8B and 2B, and dense Qwen3. Qwen3.5-4B's int8 weights (4.2 GB) are past the 4 GB
  the NPU addresses at once. Images at one size (384 x 384, resized); no video.
- Long prompts are bound by the CPU (attention and the Gated DeltaNet's recurrence for every
  token): fine for chat-sized prompts, slow for thousands of tokens.
- One sequence at a time.

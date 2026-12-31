# Language models on the NPU

[中文](LLM.zh.md)

RCDL runs large language models on the RK3588 NPU with its own NPU stack: no librknnrt and no
rkllm. The models are **Qwen3.5-0.8B** and **Qwen3.5-2B**, ready to download in `w8` (int8 on
the NPU). They chat in Chinese, English and other languages, call **tools** and can think before
they answer. The 0.8B also reads **images**. Both use their multi-token prediction layer to
draft tokens. In [0.14.0 chat tests](#speed-2) on an RK3588S at pinned clocks, the 0.8B
averaged 39.2 tokens/s and the 2B 20.4 tokens/s. For tools and agents, see [Which model](#which-model). RCDL
also runs LiquidAI's LFM3-1.7B, LFM3-VL-2B and the decision model d1-2B, under their own license
([see below](#liquidais-lfm3-models-and-d1)), PaddleOCR-VL-1.8, which reads documents
([document recognition](#document-recognition-paddleocr-vl)), and Tencent's WeVisOne-VL, which
locates and counts objects in an image
([visual tasks](#visual-tasks-wevisone-vl)).

- [Quick start](#quick-start) · [Chat without Python](#rcdl-cli-without-python)
- [Which model](#which-model)
- [Python](#python): [a conversation](#a-conversation), [streaming](#streaming),
  [sampling](#sampling), [thinking](#thinking), [tools](#tools), [images](#images),
  [the context](#the-context), [reference](#reference)
- [An OpenAI-compatible server](#an-openai-compatible-server)
- [In the voice assistant](#in-the-voice-assistant)
- [C++ and the command-line tool](#c-and-the-command-line-tool)
- [Sharing the NPU with vision models](#sharing-the-npu-with-vision-models)
- [LiquidAI's LFM3 models and d1](#liquidais-lfm3-models-and-d1): [making them](#making-the-models),
  [LFM3](#lfm3-17b-and-lfm3-vl-2b), [decisions with d1](#decisions-with-d1)
- [Document recognition: PaddleOCR-VL](#document-recognition-paddleocr-vl)
- [Visual tasks: WeVisOne-VL](#visual-tasks-wevisone-vl)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [Making the model yourself](#making-the-model-yourself)
- [Accuracy](#accuracy)
- [Speed](#speed-2)
- [Limits](#limits)

Timings marked **0.14.0** use a source build of that release. Other timings come from
earlier tests, including model loading, tool use, the voice assistant and multi-board serving.

## Quick start

**What you need:**

- an RK3588 or RK3588S board running aarch64 Linux;
- a Rockchip BSP kernel's NPU driver (RKNPU 0.9.x, which gives a `/dev/dri/renderD*` node);
- your user in the `video` and `render` groups;
- about 2.5 GB of free memory and 1 GB of disk (the 2B: about 5 GB and 2 GB).

[INSTALL.md](INSTALL.md) has the details.

1. Install RCDL and the packages the language model uses: `tokenizers` for text, `pillow` for
   images and `huggingface_hub` for the download.

   ```bash
   conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl tokenizers pillow huggingface_hub
   conda activate rcdl
   ```

2. Download a model: the 0.8B (950 MB), or the 2B (1.96 GB, text only). To download through a
   mirror, set `HF_ENDPOINT` to the mirror's URL.

   ```bash
   hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-0.8b-w8/*" --local-dir .
   hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-2b-w8/*" --local-dir .
   ```

   In a checkout of this repository, `scripts/fetch_models.sh qwen3.5-0.8b-w8` (or
   `qwen3.5-2b-w8`) puts it in `models/` and checks every file's SHA-256.

3. Talk to it:

   ```python
   import rcdl.llm

   m = rcdl.llm.load("qwen3.5-0.8b-w8")        # about 1 s once its files are cached
   print(m.chat([{"role": "user", "content": "用两句话介绍一下长江。"}]))
   ```

4. Or serve it to other programs with OpenAI's API:

   ```bash
   python -m rcdl.llm.serve qwen3.5-0.8b-w8 --port 8000
   ```

   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
        -d '{"messages": [{"role": "user", "content": "Hello! Who are you?"}]}'
   ```

## Which model

Both are Qwen3.5, with the same 24 layers of Gated DeltaNet and gated attention, the same tokenizer
and the same chat format; the 2B is twice as wide (a hidden size of 2048 against 1024).

| RK3588S | `qwen3.5-0.8b-w8` | `qwen3.5-2b-w8` |
|---|---:|---:|
| 0.14.0 chat, speculative decoding, pinned clocks | 39.2 tokens/s | 20.4 tokens/s |
| 0.14.0 prefill, 512 tokens, pinned clocks | 625 tokens/s | 435 tokens/s |
| tool calls, BFCL v3 (1240 questions) | 63.8% | 75.0% |
| the right call among 100 tools | 63 of 100 | 71 of 100 |
| MMLU / C-Eval, 0-shot | 43.2% / 51.4% | 57.6% / 61.0% |
| images | yes (576-patch encoder) | with an attached 2,048-patch encoder |
| download, free memory | 0.95 GB, 2.5 GB | 1.96 GB, 5 GB |

- **Take the 0.8B** for a chat that should answer fast, a voice assistant, images, or a board that
  also runs vision models.
- **Take the 2B** for tool calls and agents, and for questions that need knowledge or reasoning:
  it calls the right function with the right arguments more often, in a long list of tools too,
  and knows more. It writes about half as fast; with a vision encoder attached it also reads
  images.

**Tool calls.** BFCL v3, the Berkeley Function-Calling Leaderboard's sets that run offline
(Apache-2.0), scored by its own checker: the function's name, every required argument, no unknown
ones, each value among those the answer accepts. Thinking off, greedy. Float32 is Hugging Face
transformers' model on the same prompts, read by the same parser.

| | 0.8B `w8` | 0.8B float32 | 2B `w8` | 2B float32 |
|---|---:|---:|---:|---:|
| simple (400) | 68.0% | 72.5% | 78.0% | 76.5% |
| multiple (200): one function among several | 69.0% | 70.0% | 85.5% | 86.5% |
| parallel (200): one function, several calls | 38.0% | 41.5% | 52.5% | 52.0% |
| parallel multiple (200): several functions, several calls | 56.5% | 55.5% | 75.5% | 74.5% |
| irrelevance (240): no function fits, none called | 80.0% | 74.2% | 79.6% | 78.8% |
| **all 1240** | **63.8%** | 64.7% | **75.0%** | 74.3% |

Half of the 2B's misses and 60% of the 0.8B's are replies in words where a call was due. The
0.8B's `w8` answers in words more often than its float32 model (simple, parallel), and so also calls
a function where none fits less often (irrelevance); the 2B's `w8` scores as its float32 model does.

**An agent's tool list.** In an earlier test, each of 100 simple questions came with a list
of all 100 functions. The tool definitions alone took 14,858 tokens. Through `rcdl.llm.serve`
(`--max-context 16384`, the board's default governors) the 2B made the right call 71 times and the 0.8B 63 (float32: 75 and 58);
given only its own function, they answer 82 and 70 of the same questions. The server keeps the
context at the end of the tools, so only the first request feeds them: about 49 s on the 2B (37 s
on the 0.8B), then 6.8 s on average for each request after it (3.2 s). Each saved context holds the
keys and values up to it, 14 KiB a token: after this tool list about 230 MB each, and the server
keeps the last 8 (`--prefix-cache`). In this test the 2B's server peaked at 7.1 GB of memory, the
0.8B's at 4.6 GB; with `--prefix-cache 2` the 2B's kept the tools' context all the same (5 to 10 s a
request after the first) and peaked at 5.7 GB.

**Long prompts on the 2B.** RCDL 0.14.0, RK3588S, default governors. Each run fed one complete
prompt and generated 64 tokens. Times and rates are medians of three fresh processes, excluding
model loading. Memory is the highest peak resident set size (RSS) of the three processes.

| Prompt | Prefill time | Decode, one token per step | Peak RSS |
|---|---:|---:|---:|
| 4,096 tokens | 10.1 s | 11.7 tokens/s | 4.1 GB |
| 8,192 tokens | 21.6 s | 11.0 tokens/s | 4.2 GB |
| 16,384 tokens | 48.6 s | 10.0 tokens/s | 4.5 GB |
| 32,768 tokens | 120.3 s | 8.5 tokens/s | 5.0 GB |

As on the 0.8B, only six attention layers and the MTP layer store keys and values.
Their cache uses 14 KiB per token, or 448 MiB for a capacity of 32,768 tokens.

**The 2B's vision encoder.** Its tower is twice as deep as the 0.8B's (24 layers) and writes
2,048-wide rows (the text hidden size). In float16, as the NPU runs it, it reads pictures about as
well as in float32: TextVQA 76.3 against 76.9, DocVQA 87.9 against 87.7, ChartQA 79.7 against 80.1
(1,000 questions each; the NPU's arithmetic computed on a PC, the language model in float32 on both
sides). The ready-made 2B download is
text-only: attach a 2,048-patch encoder (up to 524,288 pixels) as described under
[The vision encoder](#making-the-model-yourself), and `--image` uses it like the 0.8B's.

## Python

### A conversation

`chat_message` returns the reply as an OpenAI-style message. To continue the conversation,
append the reply to the messages, then append the next question:

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")
messages = [{"role": "system", "content": "You are a helpful assistant. Answer briefly."}]
while True:
    messages.append({"role": "user", "content": input("> ")})
    reply = m.chat_message(messages)       # {"role": "assistant", "content": "..."}
    messages.append(reply)
    print(reply["content"])
```

The model keeps the context between calls, so each turn feeds only its new message (see
[The context](#the-context)). `chat(messages)` returns the reply's text alone.

### Streaming

`stream_chat` yields the reply's text as the model writes it:

```python
for piece in m.stream_chat(messages, max_new_tokens=512):
    print(piece, end="", flush=True)
```

A reply ends at the model's end-of-turn token or after `max_new_tokens` tokens, 256 by default.
Raise `max_new_tokens` for long answers. With thinking on or tools offered, the stream is the raw
text: the reasoning and tool calls appear in the model's own markup. `chat_message` splits
them apart.

### Sampling

By default replies are greedy: the model takes its most likely token at every step, so the same
question always gets the same reply. Sampling gives more varied and more natural text. These are
Qwen's settings for this model:

| | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| text, without thinking | 1.0 | 1.0 | 20 | 2.0 |
| images, without thinking | 0.7 | 0.8 | 20 | 1.5 |
| with thinking | 1.0 | 0.95 | 20 | 1.5 |

```python
TEXT = dict(temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0)
print(m.chat(messages, max_new_tokens=512, **TEXT))
```

`chat`, `chat_message`, `stream_chat`, `generate` and `stream` all take these parameters:

| parameter | default | what it does |
|---|---|---|
| `max_new_tokens` | 256 | the most tokens the reply may have |
| `temperature` | 0 | 0 is greedy; higher values make the reply more varied |
| `top_k` | 0 (off) | sample only among the k most likely tokens |
| `top_p` | 1.0 (off) | sample only among the most likely tokens whose probabilities add up to p |
| `min_p` | 0 (off) | drop the tokens less likely than min_p × the most likely token's probability |
| `presence_penalty` | 0 | subtracted once from the logit of every token already in the reply (as OpenAI defines it) |
| `frequency_penalty` | 0 | subtracted from a token's logit once for each time it occurs in the reply (as OpenAI defines it) |
| `repetition_penalty` | 1.0 | divides a positive logit of a token already in the reply, and multiplies a negative one |
| `penalty_last_n` | −1 | the penalties count only the reply's last n tokens; −1 counts all of them |
| `logit_bias` | none | `{token id: value}`, added to those tokens' logits: −100 bans a token, 100 forces it |
| `seed` | a new one each time | the same seed gives the same sampled reply |
| `stop_ids` | the model's end tokens | token ids that end the reply |

The penalties count the tokens of the reply being written, not the prompt's. To see token ids,
use `m.encode("text")`; `m.decode(ids)` turns ids back into text.

### Thinking

With `enable_thinking=True` the model reasons before it answers. `chat_message` returns the
reasoning and the answer separately:

```python
m = rcdl.llm.load("qwen3.5-0.8b-w8", max_context=16384)
reply = m.chat_message([{"role": "user", "content": "Is 91 a prime number?"}],
                       enable_thinking=True, max_new_tokens=12000,
                       temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
print(reply["reasoning_content"])     # the reasoning
print(reply["content"])               # the answer: "No, 91 is not a prime number. ..."
```

An earlier test used Qwen's settings and sampled one complete reply per question.

| question | tokens | time |
|---|---:|---:|
| "Is 91 a prime number?" | 1,056 | 30 s |
| "What is 17 * 23?" | 1,438 | 40 s |
| the same two questions asked in Chinese | 2,961 and 3,756 | 1.5 and 2 min |
| two word problems in Chinese | about 6,200 | 3.5 min |
| "Write a haiku about autumn." | 9,545 | 6 min |

So give a thinking reply a `max_new_tokens` of 8,000 to 12,000, and a context large enough to
hold it, as `max_context=16384` does above (see [The context](#the-context)). If the reply is cut off while the model is still
reasoning, its `content` is empty. Sample with Qwen's thinking settings, as above: greedy
thinking tends to go round in circles. Asked the question above greedily, the model was still
reasoning after 3,000 tokens. Thinking is off by default.

### Tools

Offer the model functions as OpenAI-style tools. When the model decides to call one,
`chat_message` returns the calls in `tool_calls`. Run them, append each result as a `tool`
message, and ask the model again for its answer:

```python
import json

tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string", "description": "The city, e.g. Beijing"}},
                   "required": ["city"]}}}]

def get_weather(city):                       # yours; here, a stand-in
    return {"city": city, "weather": "sunny", "temperature_c": 23}

functions = {"get_weather": get_weather}
messages = [{"role": "user", "content": "What's the weather like in Beijing right now?"}]
reply = m.chat_message(messages, tools=tools)
for _ in range(5):                           # at most five rounds of calls
    if not reply.get("tool_calls"):
        break
    messages.append(reply)
    for call in reply["tool_calls"]:
        args = json.loads(call["function"]["arguments"])        # {"city": "Beijing"}
        result = functions[call["function"]["name"]](**args)
        messages.append({"role": "tool", "content": json.dumps(result)})
    reply = m.chat_message(messages, tools=tools)
print(reply["content"])    # The weather in Beijing is sunny, with a temperature of 23°C.
```

A model this small calls tools readily. Asked for a joke with only the weather tool on offer, it
called `get_weather`. A system prompt that says when to use the tools helps. With this one, the
model told the joke instead:

```python
{"role": "system", "content": "Use a tool only when the user's request needs what the tool "
                              "provides; otherwise answer directly."}
```

Even so, check a call's name and arguments before you act on them.

### Images

An image goes into a message as a content part. The part can hold a file path, a PIL image or
an HxWx3 uint8 RGB array:

```python
IMAGE = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "photo.jpg"},
    {"type": "text", "text": "Describe this image."}]}], max_new_tokens=256, **IMAGE))
```

- **Several images:** put them in one message, or in successive messages.
- **OpenAI's form also works:** `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`.
  Images given by an http(s) URL are not fetched; open the file yourself or send a data: URL.
- **Size:** an image keeps its aspect ratio and is resized to at most the vision encoder's
  `max_pixels` (147,456 pixels for the 0.8B's 576 patches; 524,288 for a 2,048-patch encoder) and
  at least 65,536. At 576 patches it takes 130 to 144 tokens of the context; at 2,048, 64 to 512.
- **Time:** an image takes about 0.3 s. A later turn about the same picture does not encode it again.

### The context

The context is everything the model holds at once: the system prompt, the conversation so far
(images included), and the reply it is writing. Its size is set when the model loads, as
`load(..., max_context=8192)`, in tokens. As a rough guide, a Chinese character is about half a
token, and an English word is about 1.3 tokens.

- **When it is full,** a prompt and its `max_new_tokens` must still fit in it. If they do not,
  `chat` raises `ValueError: prompt (…) + max_new_tokens (…) exceed the context (8192)`. Drop
  old turns from `messages`, or load the model with a larger context.
- **Only new tokens are fed.** A conversation's next turn reads the last reply and the new
  message, not the conversation again: the model saves the context just before each reply
  starts, and the next prompt continues from there. (The chat template writes an earlier reply
  into the next prompt without its thinking block, so the context after a reply is not where the
  next prompt continues.) A raw prompt (`generate`) that continues what the model holds feeds
  only its new tokens too.
- **Saved contexts.** The model keeps its last `prefix_cache` (4) saved contexts: a chat's turns,
  the end of a system prompt, the end of a raw generation. Another conversation with the same
  system prompt, or one of several conversations taking turns, continues from one of them.
- **Anything else starts over.** Editing an earlier message, for example, feeds the whole
  conversation again. `m.reset()` empties the context.

**Qwen3.5-0.8B W8 on RCDL 0.14.0.** These [speed tests](#speed-2) used an RK3588S at default
clocks. Each run fed one complete prompt and generated 64 tokens. The 64-token row uses three
runs after warm-up. Longer prompts use three fresh processes. Both columns show medians and
exclude model loading. For the 2B, see [Which model](#which-model).

| Prompt | Prefill time | Decode, one token per step | KV cache at this capacity |
|---|---:|---:|---:|
| 64 tokens | 0.11 s | 29.3 tokens/s | — |
| 4,096 tokens | 7.3 s | 26.6 tokens/s | 56 MiB |
| 8,192 tokens | 16.1 s | 24.8 tokens/s | 112 MiB |
| 16,384 tokens | 37.4 s | 21.4 tokens/s | 224 MiB |
| 32,768 tokens | 98.4 s | 16.8 tokens/s | 448 MiB |

The last column gives the KV cache size for `max_context` equal to the listed length.
The timing runs reserved additional room for the reply. The model allocates the cache at
load time. With `npu_attention` enabled and `max_context` above 1,024, long prompts also use
an NPU copy of the active part of the cache for attention matrix products
([How it works](#how-it-works)).

**Which size to use:**

- **The default, 8192,** holds a long conversation, a few pages of text, or most thinking
  replies (six of the seven in [Thinking](#thinking)).
- **A larger context is just as accurate** (see [Accuracy](#accuracy)), but it is slow to fill
  on this board. Prefill took about 37 seconds for 16,384 tokens in the test above. Raise it
  for thinking replies (`max_context=16384`), or for work that can wait.
- **To save memory, lower it.** The voice assistant uses 2048.

Saved contexts take memory too: 14 KiB for each token they hold, plus 19 MB each. A conversation
keeps at most two of its own, besides the one at its system prompt.

### Reference

`rcdl.llm.load(path, ...)` keywords:

| keyword | default | |
|---|---|---|
| `max_context` | 8192 | the context's size in tokens ([The context](#the-context)) |
| `speculative` | True | decode with the model's multi-token-prediction layer: the same tokens, faster |
| `npu_core` | −1 | −1 uses all the NPU cores; 0, 1 or 2 (an RK3576: 0 or 1) runs on that core alone ([sharing the NPU](#sharing-the-npu-with-vision-models)) |
| `vision_core` | −1 | the vision encoder's NPU core: −1 uses all cores; 0, 1 or 2 pins one core (independent of `npu_core`; on WeVisOne-VL splitting cores is slower, see [Vision tasks](#vision-taskswevisone-vl)) |
| `overlap` | True | a prompt of more than one block runs two blocks at once, a layer apart ([How it works](#how-it-works)): the same results, faster; False feeds one block at a time |
| `npu_attention` | True | a prompt over a context of 1024 tokens or more computes its attention's matrix products on the NPU, in float16 ([How it works](#how-it-works)); False keeps all of it on the CPU, and the NPU memory for the cache's copy |
| `prefix_cache` | 4 | how many contexts are saved to continue from (0 saves none). Each takes memory; the server's `--prefix-cache` is 8, as it serves several conversations |
| `front` | `""` | `"host:port"`: the model's first layers run on another board ([one model over two boards](#one-model-over-two-boards)) |
| `threads` | 4 | the CPU worker threads, pinned to the big cores (`pin_threads=True`) |
| `prefill_chunk` | 64 | how many prompt tokens are fed to the NPU at once |
| `all_logits` | False | keep the logits of every prompt position (for `perplexity`) |
| `load_head` | True | False leaves out the output layer over the whole vocabulary, about 260 MB of NPU memory, for a program that generates no text (d1's `Decider`): generating fails with a message that says so |

The model's methods:

- `chat(messages, enable_thinking=False, tools=None, **sampling)` returns the reply's text.
- `chat_message(...)` returns the reply as a message: `content`, plus `reasoning_content` and
  `tool_calls` when the reply has them.
- `stream_chat(...)` yields the reply's raw text as it is written.
- `reply(...)` gives it with the thinking apart from the text, and stop texts: iterate for `("reasoning" | "content", text)`,
  then read `message` (tool calls included), `finish_reason`, `prompt_tokens`, `cached_tokens`, `new_tokens` and
  `thinking_tokens`. Call `cancel()` from any thread to stop at the next prompt block boundary
  (`prefill_chunk`, 64 tokens by default) or generated token. The client of a server,
  `rcdl.llm.client.reply()`, ends iteration immediately once connected or once the connection attempt fails.
- `generate(prompt, ...)` and `stream(prompt, ...)` take a raw prompt, without the chat template.
- `generate_ids(ids, ...)` works on token ids. It and the streaming methods accept
  `cancelled=event.is_set` for a `threading.Event` that another thread can set.
- `encode(text)` and `decode(ids)` convert between text and token ids. `chat_prompt(messages)`
  returns the prompt the chat template renders.
- `reset()` empties the context. `position` is how many tokens the context holds.
- `perplexity(ids)` scores a sequence of tokens. Load the model with `all_logits=True` for it.
- `m.native` is the extension object underneath:
  - `feed(ids)` returns the logits after the last token; `feed_all(ids)` returns them after
    every token;
  - `save()` and `restore(state)` save and restore a context;
  - `timing()` shows where the time went.

**Cancelling a prompt.** On one board, `reply.cancel()`, a batch job's `close()` and
`cancelled` stop prefill after at most the current block. The engine discards any work on the
overlapping block and clears the current sequence. Other sequences and complete saved prefixes
are still usable. The same applies to image rows and speculative models. Image encoding itself
finishes the current image. With `front` (a model split across boards), an ongoing feed finishes
before cancellation takes effect.

In C++, use `Model::feedCancellable` or `feedMixedCancellable` with a quick check such as
`[&] { return stop.load(); }` for an atomic flag. In Python the native `feed`, `feed_sample`
and `feed_mixed` take `cancelled`. These low-level options require one board. The check
runs on the thread calling the model and must never call the model itself. Cancellation returns `nullptr`
in C++ or `None` in Python, without sampling a token.

The chat template is the model's own, rendered in Python. The tests check it byte for byte
against the checkpoint's Jinja template.

## An OpenAI-compatible server

The server checks for a disconnect during prefill and generation, even before writing a
response. This applies to both completion endpoints with or without streaming or batching.
Keep the sending side of the connection open until the reply arrives. The server treats an
end of input as cancellation.

The server closes a connection when a single response write takes longer than 30 seconds.
Use `--write-timeout SECONDS` to change that limit. It applies separately to each write,
including each streaming event. A slow generation or a long prompt does not consume this limit.

```bash
python -m rcdl.llm.serve qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

| option | default | |
|---|---|---|
| `--host` | `127.0.0.1` | the address to listen on: `127.0.0.1` accepts only this machine, `0.0.0.0` accepts the network |
| `--port` | 8000 | |
| `--api-key` | none (or `$RCDL_LLM_API_KEY`) | require `Authorization: Bearer KEY` on every request except `/health` |
| `--max-context` | 8192 | the context's size in tokens ([The context](#the-context)) |
| `--prefix-cache` | 8 | how many contexts are saved to continue from |
| `--name` | the directory's name | the model id that `/v1/models` reports |
| `--front` | none | `HOST:PORT`: the model's first layers run on another board ([one model over two boards](#one-model-over-two-boards)) |
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | none: greedy, no penalties | the sampling of a request that does not set these fields itself |

**A client that sends no sampling parameters** (some agent frameworks cannot) gets greedy decoding,
the best for tool calls. A long greedy reply can fall into a loop, though, the same passage over and
over, and Qwen's suggested settings ([Sampling](#sampling)) all carry a `presence_penalty` against
it. The penalty costs tool calls: it also pushes down the markup a second call repeats. On BFCL v3's
1240 questions the 2B with greedy and `presence_penalty` 2.0 made the right call 71.8% of the time
against greedy's 75.0%, and on the questions that call one function several times 46.0% against
52.5% (RK3588, `w8`). Defaults set on the server apply to every request that does not set the
fields itself:

```bash
python -m rcdl.llm.serve qwen3.5-2b-w8 --host 0.0.0.0 --presence-penalty 2.0
```

Besides what the model needs (`tokenizers`, and `pillow` for images), the server uses only
Python's standard library. Its endpoints:

- `POST /v1/chat/completions` for chat;
- `POST /v1/completions` for a raw prompt, without the chat template;
- `GET /v1/models`;
- `GET /health`.

**With curl:**

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer change-me" -d '{
    "messages": [{"role": "system", "content": "Answer briefly."},
                 {"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 20, "presence_penalty": 2.0}'
```

With `"stream": true` the reply comes as server-sent events: `data: {...}` lines, ending with
`data: [DONE]`. Use `curl -N` to see them as they arrive.

**With OpenAI's Python package** (`pip install openai`, or `openai` from conda-forge), on any
machine that can reach the board:

```python
from openai import OpenAI

client = OpenAI(base_url="http://BOARD_IP:8000/v1", api_key="change-me")
r = client.chat.completions.create(
    model="qwen3.5-0.8b-w8",
    messages=[{"role": "user", "content": "Write a haiku about autumn."}],
    max_tokens=256, temperature=1.0, top_p=1.0, presence_penalty=2.0,
    extra_body={"top_k": 20})
print(r.choices[0].message.content)

stream = client.chat.completions.create(
    model="qwen3.5-0.8b-w8", stream=True,
    messages=[{"role": "user", "content": "Count from one to five."}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- **The API key:** if the server was started without `--api-key`, any key works.
- **The model name:** the server serves one model, so any name works.
- **Extra fields:** fields that OpenAI does not define, such as `top_k`, go in `extra_body`.

**Images** go in an `image_url` part, as a data: URL:

```python
import base64

with open("photo.jpg", "rb") as f:
    url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", max_tokens=256, messages=[
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                 {"type": "text", "text": "Describe this image."}]}])
```

**Thinking:** turn it on with `extra_body={"enable_thinking": True}`, or with
`{"chat_template_kwargs": {"enable_thinking": True}}` as vLLM takes it.

- The reasoning comes back in `r.choices[0].message.reasoning_content`; in a stream, it is in
  `delta.reasoning_content`.
- Give it a `max_tokens` in the thousands, on a server started with a context to match.
- Send Qwen's thinking settings with the request: greedy thinking tends to go round in circles.

**Tools:** pass `tools` as OpenAI defines them.

- The calls come back in `message.tool_calls`, with the `finish_reason` `"tool_calls"`.
- Append that message to the conversation, then each result as a `tool` message, and ask again.
- `tool_choice` is not supported; the model decides.

**Structured output:** ask for JSON, or for any grammar, and the reply is constrained to it token
by token: only tokens that keep it a possible match are sampled, so the reply always parses.

```python
schema = {"type": "object", "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}},
          "required": ["city", "temp_c"]}
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", messages=messages,
    response_format={"type": "json_schema", "json_schema": {"name": "weather", "schema": schema}})
json.loads(r.choices[0].message.content)        # {"city": "...", "temp_c": ...}
```

- `{"type": "json_object"}` asks for any JSON object.
- `{"type": "json_schema", ...}` asks for the schema's shape. A schema may use `type`, `enum`,
  `const`, `properties` with `required`, `items`, `anyOf` / `oneOf` and `$ref` into `$defs`.
  Anything else in it constrains nothing.
- Two narrowings: the properties come in the schema's order, and no property outside the
  schema appears.
- `grammar` (llama.cpp's field) takes a GBNF grammar instead, for any other format.
- With thinking on, the thinking block stays free text; the grammar applies to the reply after it.
- A `max_tokens` too small for the whole document cuts it short (`finish_reason` `"length"`).
- In an earlier RK3588S test at default clocks, constrained replies reached 36–38 tokens/s
  and unconstrained replies reached 43 tokens/s.
- In Python: `m.chat(messages, grammar=rcdl.llm.json_grammar(schema))`, or
  `rcdl.llm.json_object_grammar()`.

**Log probabilities:** `"logprobs": true` with `"top_logprobs": N` (0–20; on `/v1/completions`,
`"logprobs": N`, 0–5) gives each token of the reply with its log probability, its bytes and the
N most likely tokens at that step, in OpenAI's shape.

- These are the model's own probabilities: before temperature, penalties, `logit_bias` and any
  grammar. A sampled token may not be the most likely one.
- Requests for log probabilities decode one token per step. In an earlier RK3588S test at
  default clocks they reached 26 tokens/s. Speculative replies reached 43 tokens/s in that test.
  The option only affects the request that sets it.

**The fields of a request:**

| field | |
|---|---|
| `messages` | system (or developer, taken as system), user, assistant and tool messages; a message's content is a string or a list of `text` and `image_url` parts |
| `max_tokens` or `max_completion_tokens` | the most tokens the reply may have; without it, up to 512 tokens or what is left of the context |
| `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `seed`, `stop` | as OpenAI defines them |
| `top_k`, `min_p`, `repetition_penalty` | as in [Sampling](#sampling) |
| `stream`, `stream_options: {"include_usage": true}` | server-sent events; `include_usage` adds the token counts in a last chunk |
| `tools` | OpenAI-style function tools |
| `response_format`, `grammar` | structured output, see above |
| `logprobs`, `top_logprobs` | log probabilities, see above |
| `enable_thinking`, or `chat_template_kwargs: {"enable_thinking": true}` | thinking on |

A sampling field the request leaves out (`temperature`, `top_p`, `top_k`, `min_p` and the three
penalties) takes the server's default, set with the option of the same name.

**What comes back:**

- Every reply carries `usage`, the prompt's and the reply's token counts.
- Its `finish_reason` is one of these:
  - `stop`: the model ended the reply, or a `stop` string came;
  - `length`: the reply reached `max_tokens`;
  - `tool_calls`: the reply calls tools.

**Errors:**

- These requests get a 400 before any reply starts:
  - `n` above 1;
  - `top_logprobs` without `logprobs`, or above 20;
  - a `response_format` that is not text, `json_object` or `json_schema` with a schema;
  - a `grammar` that does not parse, or one given together with a `response_format`;
  - a grammar together with `tools`;
  - a prompt and `max_tokens` that do not fit in the context;
  - a `logit_bias` token id outside the vocabulary;
  - a sampling field that is not a number;
  - an image that is not a data: URL (an http(s) URL, a path, or an `image` part), or a data: URL
    that holds no image that can be read.
- The error comes in OpenAI's shape: `{"error": {"message": "...", "type": "invalid_request_error"}}`.
- A wrong API key gets a 401.

**One request at a time, or several together:** by default the others wait their turn. With
`--sequences N` (2 to 4), up to N requests generate together: a new request's prompt is read on its
own, then every step takes one token of each request through the model at once, reading the
weights once for all of them. Sharing these reads can improve total throughput when memory
bandwidth limits generation. A request alone still uses the speculative step.

| Earlier RK3588S test, default clocks, Qwen3.5-0.8B W8 | tokens/s |
|---|---:|
| one request, speculative | 36 |
| one request, one token a step | 28 |
| 2 / 3 / 4 together, all of them | 45 / 66 / 76 |
| four chat requests sent at once (prompts, a logprobs request and a JSON schema included) | 57, against 24 one at a time |

- Each request gets the reply it gets alone: greedy, the same tokens.
- Each sequence more costs a context's memory: about 180 MB at the default 8192.
- Not with `--front` (one model over two boards).
- In Python: `rcdl.llm.load(path, sequences=4)`, then `rcdl.llm.batch.Batcher(model)`; its
  `submit(prompt_ids, **generate_ids' arguments)` returns a job whose `tokens()` yields the reply.
  The ids `chat_ids` gives carry their images, so a prompt can be made well before it is submitted.

A conversation's next turn continues from the context saved before its last reply: the model reads
that reply and the new message, not the conversation again. Several conversations taking turns, or
sharing a system prompt, continue from their saved contexts (`--prefix-cache`). For more people at
once, see [Several boards](#several-boards).

**As a service** that starts with the board, `/etc/systemd/system/rcdl-llm.service`:

```ini
[Unit]
Description=RCDL language model server
After=network-online.target

[Service]
User=YOUR_USER
Environment=RCDL_LLM_API_KEY=change-me
ExecStart=/path/to/conda/envs/rcdl/bin/python -m rcdl.llm.serve /path/to/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Then:

1. Run `sudo systemctl daemon-reload && sudo systemctl enable --now rcdl-llm`.
2. Run `journalctl -u rcdl-llm` to see its output.

`YOUR_USER` must be in the `video` and `render` groups. `ExecStart` uses the environment's own
Python, so there is no need to activate it.

## In the voice assistant

Run `examples/voice_assistant.py --llm models/qwen3.5-0.8b-w8`.

- **What the model answers:** whatever matches no command. It answers in a sentence or two, and
  the speech synthesis speaks the answer.
- **The conversation** is kept for the session.
- **The rest works as before:** the wake word, voice activity detection, recognition and
  synthesis, all on the NPU.
- **Speaking early:** the system prompt is fed once at start. The reply is spoken a sentence at a
  time, each sentence as soon as the model has written it.

In an earlier test, the time from the end of a 1.1 s request to the first audio was 1.84 s
at default clocks and 1.42 s at pinned clocks. The table breaks down the 1.84 s.

| stage | time |
|---|---:|
| the voice activity detector closing the utterance | 0.21 s |
| recognising it | 639 ms |
| the reply's first sentence | 719 ms |
| synthesising it | 271 ms |

Generating the first sentence took the longest in this example. Recognition took 639 ms
because the recogniser reads its full 24 s window even for a short request.

## C++ and the command-line tool

**The model** (`include/rcdl/llm/model.h`):

- `rcdl::llm::Model::load(dir, options)` loads a model.
- `feed(ids, n)` returns the logits after the last token; `feedAll` writes them after every token.
- `reset()`, `position()`, `save()` and `restore()` manage the context; `timing()` shows where
  the time went.

**The sampler** (`include/rcdl/llm/sampler.h`) picks the next token. It supports temperature,
top-k, top-p, min-p, typical-p, the repetition, frequency and presence penalties, and logit bias.

**Tokenizer and chat templates** (no Python needed):

- `include/rcdl/llm/tokenizer.h`: `rcdl::llm::Tokenizer::load(path)` loads a Hugging Face
  `tokenizer.json`; `loadModel(dir)` loads the one `model.json` names in a converted model
  directory. `encode(text)` (like Python's `Model.encode`: no special tokens added) and
  `decode(ids)`. The pipelines of the model families RCDL converts are supported: ByteLevel BPE
  (Qwen3.5, Qwen3, LFM3, MiniCPM5, Spark — the GPT-style Split regex, MiniCPM5's number /
  Digits splits, Spark's CJK / punctuation splits, LFM3's `ignore_merges`), Metaspace and
  byte-fallback BPE (PaddleOCR-VL's ERNIE, Nanbeige), NFC normalization, added tokens (special
  and not).
- `include/rcdl/llm/chat_format.h`: `rcdl::llm::ChatFormat::loadModel(dir)` renders conversations
  in the dialect `model.json` names (`tokenizer.chat_dialect`: qwen3.5, qwen3, qwen2.5,
  qwen3-instruct, lfm3, paddleocr_vl, minicpm, nanbeige, spark; empty is ChatML), with
  system/developer/user/assistant/tool messages, thinking and tools — byte for byte what Python's
  `_chatfmt.py` renders.
- `include/rcdl/llm/vision.h`: `rcdl::llm::VisionEncoder::load(model_dir)` reads `model.json`'s
  `vision` block, prepares an image and runs the `.rnpu` vision encoder through `rcdl::Engine`,
  returning the rows and rotary positions `Model::feedMixed` and `Model::encode` take (Qwen3.5's
  and StartLux-Decision's ViT). For Qwen3-VL, use `embedWithDeepStack` and
  `feedMixedDeepStack` to pass the additional rows in layer order.

The model itself works on token ids; use these two classes for the text side in your own C++.
CMake finds the library with `find_package(rcdl)` ([INSTALL.md](INSTALL.md)).

### rcdl-cli: without Python

`rcdl-cli` chats with a model from the shell, like llama.cpp's `llama-cli`. It comes with the C++ package, which
needs no Python; a build from source installs it too (`cmake --install`; `-DRCDL_BUILD_CLI=OFF` leaves it out).

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge librcdl
rcdl-cli --version
rcdl-cli -m qwen3.5-0.8b-w8                       # a conversation; -p "..." asks one question
```

`-m` takes the model's directory, the one with `model.json` ([download one](#quick-start) or convert it). It says what is
wrong when the directory is not a model, an option is out of range or the NPU may not be opened, and exits with 1
(2 for wrong options). More:

```bash
rcdl-cli -m qwen3.5-0.8b-w8 -p "Introduce the Yangtze in two sentences."  # one turn, streaming
rcdl-cli -m qwen3.5-0.8b-w8 -i                    # a conversation, one message a line (/exit, /reset)
rcdl-cli -m qwen3.5-0.8b-w8 -s "You are a poet." -p "Write a poem" -n 128 --temp 0.7 --top-p 0.9
rcdl-cli -m qwen3.5-0.8b-w8 --raw -p "The capital of France is"   # completion, no chat template
rcdl-cli -m qwen3.5-0.8b-w8 -p "Hello" --show-prompt --tokenize   # rendered prompt / token ids, no model load
rcdl-cli -m qwen3.5-0.8b-w8 --image data/images/bus.jpg -p "Describe this image."  # vision (Qwen3.5)
```

`--image PATH` (repeatable, before `-p`; single-turn) feeds images to a vision model: images go through
`VisionEncoder` (`include/rcdl/llm/vision.h`: smart_resize, the same bicubic resize as PIL, the
patches / position / rotary tables, the NPU `.rnpu` encoder) into the language model's rows, fed with
the text through `Model::feedMixed`. JPEG is decoded on the VPU (`rcdl::JpegDecoder`; baseline only,
a build with MPP); PNG (non-interlaced, 8-bit RGB / gray + alpha / RGBA and 1, 2, 4 or 8-bit gray or
palette) needs a build with zlib, PPM P6 always works; an image has at most 64 megapixels
(`include/rcdl/llm/image.h`). `VisionEncoder` supports Qwen3.5, StartLux-Decision and Qwen3-VL.
For Qwen3-VL, the CLI passes each image's DeepStack features to the early text layers.
LFM3-VL and PaddleOCR-VL's multi-piece towers remain in Python's
`rcdl.llm.vision`. `data/images/` holds the test pictures (`bus.jpg`, `bird.jpg`, `zidane.jpg`,
`doc_page.jpg`, ...).

Greedy by default (`--temp 0`), thinking off (`--think` turns it on); `-n/--predict -1` generates
until EOS or the context is full; `--top-k`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`,
`--presence-penalty`, `--frequency-penalty` and `--seed` are the sampling knobs;
`-c/--ctx-size`, `-t/--threads`, `--chunk`, `--core`, `--no-spec`, `--no-overlap`,
`--cpu-attention` and `--front HOST:PORT` map to `LoadOptions`. The reply goes to stdout;
load info, timings (`--no-stats` off) and the prompt preview of `-v` go to stderr. `rcdl-cli
--help` lists everything.

### StartLux-Decision v1.1

[Download the text-only models](https://huggingface.co/ruisv/rcdl-startlux-decision)
(CC BY-NC 4.0, noncommercial use only). Choose 0.8B or 2B Instant, or 4B AutoThink.
The prebuilt directories accept text and JSON. The image example below needs a
separate vision encoder. Request the model by name when using the download script.

```bash
hf download ruisv/rcdl-startlux-decision --include "startlux-decision-v1.1-0.8b-instant-w8/*" --local-dir .
```

**StartLux-Decision models** (`include/rcdl/llm/startlux.h`): `rcdl::llm::StartLuxDecider::load(dir, options)`
loads a converted StartLux folder and its `decide(request_json)` answers one `/v1/systemone` request — a
state, named `choice` / `noul` (yes-no) / `score` questions, and controls such as `allow_none`, `none_check`,
`think_mode`, `gate`, `mix` and `think_budget` — with the same prompt, letter read-out, knock-out (>26 options)
and answer JSON as StartLuxLabs' reference package. The answer comes from the option letters' logits right
after the prompt (`Model::encode` + `Model::tokenLogits`), not from generated text. Instant folders (0.8B, 2B)
read the prompt with bidirectional attention in the global attention layers (`Model::encode`'s state `-2`:
linear-attention and short-convolution layers stay causal); AutoThink folders (4B) read it causally and, when
the first read-out is unsure, write a thought and read the letters again after it, mixing the two read-outs. A thought that repeats itself is cut where the reference cuts it.
`convert.py` copies `decision_config.json` into the converted folder and records the prompt attention in
`model.json`'s `decision` block. A folder may also carry a vision encoder (Qwen3.5's ViT, attached with
`python -m rcdl.llm.vision attach`); requests then read images, as below.

**License: CC BY-NC 4.0, not Apache-2.0.** The StartLux-Decision models are StartLux Labs' and may be used for
non-commercial purposes only, with attribution; commercial use needs a license from StartLux Labs. The conversion and
quantization are RCDL's; StartLux Labs did not make or review them. RCDL itself is Apache-2.0.

### Sage-Decision-1.5

**Sage-Decision-1.5 models** (`include/rcdl/llm/sage.h`): `rcdl::llm::SageDecider::load(dir, options)` loads a
converted Sage-Decision-1.5 folder and its `decide(request_json)` answers one request (`state`, named `questions` of
`choice` / `noul` / `score`, optional `images`) with the same prompt, answer-symbol codebook (A-Z, a-z, 0-9 and
single-token CJK symbols, 1,203 in all), temperature scaling and response JSON as Shanghai AI Laboratory's reference
`inference.py`. One prompt holds the state, the decision schema and an assistant JSON skeleton with a `<decision>`
marker per field; the full-attention layers read it without a causal mask (`Model::encode`'s state `-2`; the Gated
DeltaNet layers stay causal) and each field's distribution is the softmax over its candidate symbols' logits at the
position before its marker. `convert.py` reads the checkpoint's `config.json` (`sage_decision_attention`) and
`inference.py` (model name, fitted temperature, prompt, marker), and records them in `model.json`'s `decision` block.
A folder may carry a vision encoder (Qwen3.5's ViT, attached with `python -m rcdl.llm.vision attach`). The converted
folders keep the checkpoint's Apache-2.0 `LICENSE` and `LICENSE-QWEN` when present.

### Qwen-Audio-3.1-Jev-Tiny

**Qwen-Audio-3.1-Jev-Tiny models** (`include/rcdl/llm/jev.h`): `rcdl::llm::JevDecider::load(dir, options)` loads a
converted Qwen-Audio-Jev-Tiny folder and its `decide(request_json)` answers one audio decision request: either the
SDK's simple request (`task`, `question`, `criteria`, one or two `audio` paths, optional `question_id`, `audio_roles`,
`score_values`) or the Transformers decision-pipeline request (`state`, `assets`, `questions`). The Whisper log-mel
front end (16 kHz, 400-point FFT, 160 hop, 128 mel bins), the audio encoder and adaptor (five Qwen3
attention/MLP layers and a 4x linear adaptor), and the decision heads run in float32 on the CPU; the Qwen3.5 text
backbone runs on the NPU with the audio rows standing in for the `<|audio_start|>..<|audio_end|>` tokens, and the
heads (`choice` / `noul` / `score`) are read at `<decide>` (`Model::encode`, `load_head=false`). Answer probabilities
use the first N logits of the head (softmax), or the `noul` logit's sigmoid, matching `protocol.py`. Audio files are
decoded with FFmpeg (relative paths in a request file resolve against its directory); inline base64 audio assets are
accepted in pipeline requests. Streaming (`streaming: true`) is not supported. `convert.py` writes the audio encoder,
adaptor, decision heads (turned into the rotated residual basis for w8) and mel filters to `audio.safetensors`, and
records the configuration in `model.json`'s `audio` block; the converted folder follows the checkpoint's
[CC BY-NC-SA 4.0 license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/7337ca43a6a2337867b87cf7c4c772e35d00a4bc/LICENSE).

### Decisions on the command line

`rcdl-cli --decide` chooses `StartLuxDecider` for StartLux folders, `SageDecider` for Sage-Decision-1.5 ones and
`JevDecider` for Qwen-Audio-3.1-Jev-Tiny ones.

```bash
rcdl-cli -m sage-decision-1.5-0.8b-w8 --decide request.json
```

```bash
rcdl-cli -m qwen-audio-3.1-jev-tiny-w8 --decide audio_request.json
```

```bash
rcdl-cli -m startlux-decision-v1.1-0.8b-instant-w8 --decide request.json
rcdl-cli -m startlux-decision-v1.1-4b-autothink-w8 --space-split 12 --decide request.json
```

`--decide FILE` reads a request JSON (`FILE` or `-` for stdin) and prints the response JSON
(`answers`, `usage`, `model`); it cannot be combined with `-p` / `-i` / `--image` / `--raw` /
`--show-prompt` (images go in the request JSON). `--space-split L` puts the layers from `L` on in a second
NPU address space, for a model whose weights do not fit one: when loading the 4B fails to allocate
memory, try half of its layers. A request:

```json
{
  "state": {"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "Payments and refunds", "shipping": "Delivery", "technical": "App and login"}},
    "urgent": {"type": "noul", "instructions": "Should this ticket be answered today?"},
    "severity": {"type": "score", "instructions": "How severe is the impact?",
                 "criteria": ["cosmetic", "annoying", "blocks the customer"]}
  }
}
```

**Images.** A request with a vision-encoder folder may carry up to 8 images in `"images"`: base64
strings or data URIs of JPEG (baseline; decoded on the VPU in an MPP build), PNG (non-interlaced:
8-bit RGB / gray + alpha / RGBA, and 1, 2, 4 or 8-bit gray or palette) or PPM P6. `<image>` marks
in the state place them in order (a JSON state's strings may hold the marks); without marks they
come first, as `Image 1: ...` lines when there are several, then a blank line and the state. Every
question reads every image, once embedded per request; `usage.input_tokens` counts the image rows.
Each image is resized to between 65,536 and the encoder's `max_pixels` (524,288 for the 2,048-patch
encoders, at most 512 rows) keeping its aspect ratio. A folder without a vision encoder refuses
images (`this model folder has no vision tower: it reads text only`):

```bash
rcdl-cli -m startlux-decision-v1.1-0.8b-instant-w8 --decide request-with-images.json
```

### Unlimited-SVG

**Unlimited-SVG** (`include/rcdl/llm/unlimited_svg.h`): `rcdl::llm::UnlimitedSvgGenerator::load(dir, threads)` loads a
converted `baidu/Unlimited-SVG` folder, and `generate(image_path, prompt, max_new_tokens, max_context, on_text)` turns one
image into SVG text. It is a hybrid NPU/CPU runtime:
- **NPU vision** (`vision_npu/`, 49 graphs, ~790 MB, float16): when the folder has the assets and an RK3588 NPU is
  available (the default), every SAM block's LayerNorm1 + qkv projection (`pre`) and projection + residual + LayerNorm2 +
  MLP (`post`), all 24 full CLIP ViT-L/14 blocks (attention included) and the projector run on the NPU.
- **NPU text prefill** (`text_npu/`, 36 graphs, ~350 MB, float16): attention qkv and o projections (12 layers), the 11
  shared-expert MLPs and the dense first-layer MLP run on the NPU for fixed 276-token chunks (shorter prompts are
  zero-padded, longer ones chunked). These graphs live in NPU address space 1 because the vision graphs fill much of
  space 0.
- **CPU:** image patch extraction, SAM window/global attention with relative position bias, the SAM neck, the tokenizer,
  text RMSNorm/RoPE/attention/KV cache, MoE router/top-6 and routed experts, decode's int8 dot-product GEMV and `lm_head`.
The CPU keeps the dynamic top-6 MoE routing and the per-token int8 GEMV decode because the static `.rnpu` graph engine
does not represent those data-dependent shapes. Without `vision_npu`/`text_npu` assets, on a machine without the RK NPU,
or with `RCDL_UNLIMITED_SVG_CPU=1`, the complete float32 CPU vision + CPU text path runs; `RCDL_UNLIMITED_SVG_TEXT_CPU=1`
keeps the NPU vision graphs but runs text prefill on the CPU. `usingNpuVision()` / `usingNpuText()` report the active
paths. The CLI reports the vision and text prefill back ends separately on stderr, unless you pass `--no-stats`.

The vision preprocessing pads the image to 1024x1024 (bicubic, gray 127 background). SAM ViT-B has 12 blocks (window-14
attention except global blocks 2/5/8/11, relative position bias); CLIP ViT-L/14 has 24 blocks; the projector produces 273
image rows (16x16 tokens with an `image_newline` per row and a `view_separator`). The text model (standard MHA 10 heads x
128, RoPE theta 10000, a dense 6848-hidden first MLP, then 64 routed experts top-6 with 896 hidden + 2 shared experts with
1792 hidden per layer) takes the rows in place of `<image>` (token id 128815) and decodes greedily to eos id 1. Text linear
weights are int8 per output channel: prefill uses the NPU fp16 graphs when available (else `sgemm` on dequantized float32
weights), decode uses int8 dot-product GEMV with per-token int8 activations; the embedding and MoE router gates stay
bfloat16. `convert.py` writes `text.safetensors` (int8/float32/BF16), `vision.safetensors` (BF16) and `model.json`'s
`unlimited_svg` block, and copies the tokenizer (dialect `deepseek`; `tokenizer.cc` handles DeepSeek's Split regex) and the
[MIT license](https://huggingface.co/baidu/Unlimited-SVG/blob/63a509cb38ff64917dbc76662bf2fdf4856e47b2/LICENSE). Text after `<image>` in the prompt is tokenized as-is; `-p "SVG:"` and `-p "<image> SVG:"` both
produce the model's ` SVG:` prompt. `rcdl-cli` requests 4096 generated tokens by default. The prompt and output must fit in
`--ctx-size` (at most 32768). Set `-n` to a smaller count or use `-n -1` to generate until EOS or the context limit.

The [contributor](https://github.com/ruisv/rcdl/pull/17) measured the following on an RK3588 with native 1024x1024 input and four threads.
With these settings, the combined NPU runtime takes ~4.2 s to load
(vision ~3.5 s opening 49 graphs, text ~0.7 s opening 36 graphs in address space 1), ~6.7 s for vision (NPU SAM pre/post
1.2 s, NPU CLIP 0.27 s, CPU SAM attention 5.0 s, neck 0.12 s), ~4.2 s prefill (down from ~5.2 s with CPU prefill), and
~40-44 ms/token decode. On the `shapes.ppm` example (276-token prompt, 200 generated tokens) the CLI takes ~25.1 s total
(~18.9 s generation); on a 1024x1024 house/sun/text scene (342 generated tokens) it takes ~32.0 s total (~25.8 s
generation). The float32 CPU path takes ~31.6 s total for `shapes.ppm`. NPU float16 vision/prefill produces slightly
different numbers than the CPU path (still valid SVGs with the same elements/text). Other image sizes are resized/padded as
the reference processor does; images far from 1024x1024 lose detail and may generate inaccurate drawings.

```bash
# convert the checkpoint (source directory here is models/baidu/Unlimited-SVG)
python python/rcdl/llm/convert.py models/baidu/Unlimited-SVG rcdl-unlimited-svg-w8 --precision w8 --source baidu/Unlimited-SVG

# build the NPU graphs (needs torch, onnx, onnxruntime, safetensors; no board needed; ~2 min on a PC)
python python/rcdl/llm/unlimited_svg_npu.py export-vision rcdl-unlimited-svg-w8 --image sample.png --jobs 4
python python/rcdl/llm/unlimited_svg_npu.py export-text rcdl-unlimited-svg-w8 --jobs 4
# (--samples-dir DIR can supply representative prefill activations xnorm_XX.bin/mix_XX.bin/postnorm_XX.bin;
#  otherwise deterministic normal samples are used for the fp16 ranges)

# image to SVG on the board (PNG/JPEG/PPM P6; PNG needs a zlib-enabled build, PPM always works)
rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024 > shapes.svg

# disable text prefill NPU graphs, or all NPU graphs
RCDL_UNLIMITED_SVG_TEXT_CPU=1 rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024
RCDL_UNLIMITED_SVG_CPU=1 rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024

# C++ API: auto gen = rcdl::llm::UnlimitedSvgGenerator::load(dir, 4);
#          bool npu_vision = gen.usingNpuVision(), npu_text = gen.usingNpuText();
#          std::string svg = gen.generate("shapes.png", "SVG:", 300, 1024, [](const std::string& piece) { ... });
```

### MiniCPM5-2B W8

The [MiniCPM5-2B W8 download](https://huggingface.co/ruisv/rcdl-minicpm5) is about 2.53 GB and runs on RK3588 or RK3588S with RCDL 0.14.0 or later. Install the [quick start dependencies](#quick-start) and run these commands in the same directory.

```bash
hf download ruisv/rcdl-minicpm5 --include "minicpm5-2b-w8/*" --local-dir .
rcdl-cli -m minicpm5-2b-w8 --space-split 21 -i
```

Type `/exit` to leave the chat. To use a local OpenAI-compatible client, start the server below. Set the base URL to `http://127.0.0.1:8000/v1` and the model ID to `minicpm5-2b-w8`. The client receives calls in `message.tool_calls`. Your application validates the arguments and runs the tools.

```bash
python -m rcdl.llm.serve minicpm5-2b-w8 --host 127.0.0.1 --port 8000 --max-context 8192 --space-split 21
```

For long prompts, keep `--space-split 21` (`address_space_split=21` in Python). On RK3588S, a single 8,192-token input exhausted one NPU address space and succeeded with two. Leave room in the context for your reply.

### Converting other text models

**Other dense families** converted with the same `convert.py` (all text-only):

- **MiniCPM5-2B** (`LlamaForCausalLM`, dialect `minicpm`): a Llama-style dense model (42 layers,
  GQA, 130,560-token byte-level BPE vocabulary) and MiniCPM5's ChatML-like template with a BOS,
  empty closed think blocks and `<function name=...><param ...>` tool calls.
- **Nanbeige4.3-3B** (`NanbeigeForCausalLM`, dialect `nanbeige`): a dense model whose 22 physical
  layers run `num_loops = 2` times with the final RMSNorm between passes. The converted
  `model.json` stores `"layers": 22, "loops": 2`; the engine shares the physical layers' weights
  and keeps a KV cache per logical layer (44 caches total), applying the final norm between
  passes. Its template adds a default Nanbeige system prompt and an always-present `<think>` block.
  We offer no converted folder for it, you convert it yourself: our W8 build missed our accuracy
  limit (the same next token as the fp32 model in 94.5% of positions, the limit is 95.8%).
- **Spark-X2.6-4B** (`Spark2_5ForCausalLM`, dialect `spark`): a dense hybrid of 512-token sliding
  window and full attention layers, per-layer-type RoPE (partial 25% on full-attention layers),
  a per-head sigmoid output gate and a GELU MLP. Its template uses `<｜start▁of▁sentence｜>` turns
  with `<|System|>`, `<|User|>`, `<|Bot|>` and `<|Tool|>` markers.

**Version 0.14.0 only:** Spark can return incorrect results beyond its 512-token sliding window. This is
fixed in later versions; folders converted before stay valid.

```bash
# These two state Apache-2.0 without a LICENSE file: give its text (https://www.apache.org/licenses/LICENSE-2.0.txt)
python python/rcdl/llm/convert.py MiniCPM5-2B minicpm5-2b-w8 --precision w8 --license LICENSE-2.0.txt
python python/rcdl/llm/convert.py Nanbeige4.3-3B nanbeige4.3-3b-w8 --precision w8 --license LICENSE-2.0.txt
python python/rcdl/llm/convert.py Spark-X2.6-4B spark-x2.6-4b-w8 --precision w8
rcdl-cli -m minicpm5-2b-w8 -p "用两句话介绍一下长江。"
rcdl-cli -m nanbeige4.3-3b-w8 -p "用两句话介绍一下长江。"
rcdl-cli -m spark-x2.6-4b-w8 -p "用两句话介绍一下长江。"
```

The weights of Nanbeige4.3-3B and Spark-X2.6-4B are over 4 GB, more than one NPU address space
holds: when loading fails to allocate memory, put the later layers in a second one, with
`--space-split L` here and in `rcdl.llm.serve`, or `address_space_split=L` in Python. Start with
half of the layers; each side has to fit its own space. These families are converted from unmodified Hugging Face checkpoints; Qwen3.5 and StartLux-Decision have
C++ vision encoders ([`VisionEncoder`](#c-and-the-command-line-tool)), the other families above
are text-only.

`llm_run` (built with the examples) runs a converted model on token ids, for evaluation:

```bash
llm_run qwen3.5-0.8b-w8 bench --prompt 512 --tokens 64      # prompt and decode speed
llm_run qwen3.5-0.8b-w8 greedy 248045,846,198,... --tokens 64
llm_run qwen3.5-0.8b-w8 ppl windows.npy --out nll.npy      # perplexity over int32 [n, L] windows
llm_run qwen3.5-0.8b-w8 mc tasks.txt                        # multiple choice by the options' logits
```

## Sharing the NPU with vision models

A step of the language model is about a hundred short NPU jobs on all three cores. When a vision
model runs back to back on any core, each of those jobs waits behind the vision model's jobs.
In an earlier test with yolo11n on one core, `w8` decoding fell from 28.6 to 8.0 tokens/s at pinned clocks.

Give them cores of their own instead. `load(..., npu_core=0)` runs the language model on core 0
alone (in C++ `LoadOptions::npu_core`, in `llm_run` `--core 0`).

| setup | language model | yolo11n |
|---|---|---|
| each alone (language model on core 0) | 12.8 tokens/s; 21.9 speculative | 132 frames/s |
| both: language model on core 0, yolo11n on cores 1 and 2 | 9.4 to 11.2 tokens/s | 124 frames/s |

The tokens are the same on one core as on three.

## Several boards

Boards on one network can share the work in three ways. The first two change nothing in the
model; the third runs one model over two boards.

| you have | use | what you get |
|---|---|---|
| several people talking to the model at once | [a router](#a-router-in-front-of-several-boards) in front of boards that each run the whole model | each board serves a different person |
| speech or vision models beside the language model | [the language model on a board of its own](#the-language-model-on-a-board-of-its-own) | neither waits for the other's NPU jobs |
| long prompts from one person | [one model over two boards](#one-model-over-two-boards) | the boards can process different blocks of a long prompt at once |

These earlier tests connected an RK3588S and an RK3588 through a gigabit Ethernet switch.
Both ran Qwen3.5-0.8B `w8` at pinned clocks unless stated. In the commands, `board-a` and
`board-b` stand for the boards' host names or addresses.

### A router in front of several boards

Every board serves the model; one address stands in front of them:

```bash
# on every board
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000

# on one of them. (The router uses only Python's standard library: on a machine without RCDL,
# copy the package's rcdl/llm/router.py there and run `python router.py` with the same arguments.)
python -m rcdl.llm.router --backend http://board-a:8000 --backend http://board-b:8000 \
    --host 0.0.0.0 --port 8080
```

Clients talk to `http://ROUTER:8080/v1` as they would to one board: the same endpoints, the same
`Authorization` header, which the router passes on.

- **A conversation stays on its board.** Its next turn goes to the board that answered the last
  one, which still holds its context and reads only the new message.
- **A new conversation goes to the board with the fewest requests in flight**, so two boards
  answer two people at once.
- **A board that cannot be reached is left out** for `--retry-after` seconds (10), and its
  requests go to the others; its conversations start over there. A reply that already started is
  not restarted. `GET /health` reports every board.

| | tokens/s in all |
|---|---:|
| one board, one conversation | 32.9 |
| one board, two conversations at once (the second waits) | 32.1 |
| two boards behind the router, two conversations at once | 65.3 |

The text is the same as from a board asked directly. A 950-token conversation's next turn starts
answering after 0.25 s, through the router as directly.

### The language model on a board of its own

Speech and vision models that run beside the language model on one board make its NPU jobs wait
([Sharing the NPU](#sharing-the-npu-with-vision-models)). With a second board, serve the language
model there and reach it over the network:

```bash
# on the language model's board
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000

# on the board with the microphone
python examples/voice_assistant.py --llm http://board-a:8000
```

In your own code, `rcdl.llm.client` is a small client for such a server (the standard library
only):

```python
from rcdl.llm import client

for piece in client.stream_chat("http://board-a:8000", messages, max_tokens=80):
    print(piece, end="", flush=True)
text = client.chat("http://board-a:8000", messages)
```

Any other field of the request goes in as a keyword (`temperature`, `stop`, `enable_thinking`,
...); `api_key=` sends the key. A request the server refuses, or a server that cannot be reached,
raises `client.ServerError`.

With speech synthesis running without pause on the same board, generation fell from 29.7 to
18.3 tokens/s (default governors); on a board of its own it kept its speed.

### One model over two boards

One board, the front board, runs the model's first layers. The other runs the rest and
everything else: the prompt goes to it and the text comes from it. Both need the same model
directory.

```bash
# on the front board
python -m rcdl.llm.front models/qwen3.5-0.8b-w8 --port 8001

# on the other board: any of
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --front board-a:8001 --host 0.0.0.0
python -c 'import rcdl.llm; m = rcdl.llm.load("models/qwen3.5-0.8b-w8", front="board-a:8001"); print(m.chat([{"role": "user", "content": "Hello!"}]))'
llm_run models/qwen3.5-0.8b-w8 bench --prompt 8000 --front board-a:8001
```

(In C++: `LoadOptions::front_layers` and `Model::serveFront()` on the front board,
`LoadOptions::front` on the other; `llm_run MODEL_DIR front --front-layers 12` is a front board
without Python.)

**The results are those of one board**, bit for bit: the same logits, the same tokens with
speculative decoding, the same text for the same seed. The tests check it.

**What it is for: long prompts.** A prompt's blocks are in flight on both boards at once, each
block passing from the front board's layers to the other's:

| | one board | two boards |
|---|---:|---:|
| a 2048-token prompt | 3.9 s | 2.1 s |
| an 8000-token prompt | 17.3 s | 8.9 s |
| generation, a token at a time | 29.3 tokens/s | 28.7 tokens/s |
| generation, speculative | 40.9 tokens/s | 40.9 tokens/s |

**What it does not do: generate faster.** A generated token passes through one board's layers,
then the other's, so it takes as long as on one board, plus a quarter of a millisecond on the
network. For several people at once, a router in front of two whole models does more: it doubles
generation as well.

**Under the default governors, generation over two boards is slower** than on one, unless the
clocks are held: see [the next section](#clocks-when-one-model-runs-over-two-boards).

Things to know:

- **Each board holds only its layers' weights** in NPU memory. `--layers N` on the front board
  sets how many it runs (default: half). The other board learns it when it connects.
- **Start the front board first**; the other connects when it loads the model. `--max-context` on
  the front board must be at least the other board's.
- **One board at a time** uses a front board; a second one is refused at once.
- **If the front board goes away**, the request in progress fails with a message that names the
  front board, and the server answers it with an error. The next request connects again, from an
  empty context (the saved contexts were on the front board too). If it is still away, that
  request fails the same way.
- **The connection** is plain TCP on a port of its own: neither authenticated nor encrypted. Use
  it on a network you trust, and do not expose the port.
- **The network** is not the limit on gigabit Ethernet: a token is 4 KB, a prompt block 256 KB,
  under 2% of the time either way. Wi-Fi works but adds its latency to every token.

### Clocks when one model runs over two boards

A board under its default governors lowers its CPU, memory and NPU clocks when it is idle. When
one model generates over two boards, each board waits while the other works on the token, about
half of the time, and the governors treat that as idle. Generation is then slower than on one
board, which is busy all the time and keeps its clocks up by itself. Reading a prompt is not
affected: both boards are busy.

| generation, tokens/s | a token at a time | speculative |
|---|---:|---:|
| one board, default governors | 29.2 | 36.1 |
| two boards, default governors | 19.1 | 26.8 |
| two boards, CPU governor `performance` on both | 26.4 | 34.9 |
| two boards, CPU, memory and NPU clocks held on both | 28.7 | 40.9 |

RCDL does not change a board's governors by itself: held clocks cost power and heat whenever the
board is idle, and that is your decision. To hold them, on **both** boards:

```bash
# CPU: the performance governor (this matters most)
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo performance | sudo tee $p/scaling_governor
done
# memory (DDR) and NPU: the lowest frequency they may choose, raised to the highest
cat /sys/class/devfreq/dmc/max_freq | sudo tee /sys/class/devfreq/dmc/min_freq
NPU=$(ls -d /sys/class/devfreq/*.npu)
cat $NPU/max_freq | sudo tee $NPU/min_freq
```

Check what is set, and what the board is doing now:

```bash
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
cat /sys/class/devfreq/dmc/min_freq /sys/class/devfreq/dmc/cur_freq
```

To go back to the defaults, write the former values (they are also what a reboot restores):

```bash
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo schedutil | sudo tee $p/scaling_governor     # or the governor the first command showed before
done
cat /sys/class/devfreq/dmc/available_frequencies     # the first is the lowest
echo 528000000 | sudo tee /sys/class/devfreq/dmc/min_freq
echo 300000000 | sudo tee $NPU/min_freq
```

The names differ between kernels: if `/sys/class/devfreq/dmc` is missing, the kernel does not
scale the memory clock and there is nothing to hold; the governor names a board offers are in
`scaling_available_governors`.

To hold the clocks only while the service runs, let its systemd unit set and restore them
(the front board's unit; the other board's is the same with its own `ExecStart`):

```ini
[Unit]
Description=RCDL language model, front board
After=network-online.target

[Service]
User=rcdl
# "+": these lines run as root
ExecStartPre=+/bin/sh -c 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
ExecStartPre=+/bin/sh -c 'cat /sys/class/devfreq/dmc/max_freq > /sys/class/devfreq/dmc/min_freq'
ExecStart=/opt/conda/envs/rcdl/bin/python -m rcdl.llm.front /opt/models/qwen3.5-0.8b-w8 --port 8001
ExecStopPost=+/bin/sh -c 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo schedutil > $p/scaling_governor; done'
ExecStopPost=+/bin/sh -c 'echo 528000000 > /sys/class/devfreq/dmc/min_freq'
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

If power matters more than generation speed, leave the governors alone. In these earlier
tests, splitting the model still reduced prefill time on long prompts. To serve multiple
people, each board can also run the whole model behind a router.

## LiquidAI's LFM3 models and d1

RCDL also runs three of LiquidAI's models, as an option beside Qwen3.5:

| model | what it does | size in `w8` |
|---|---|---:|
| **LFM3-1.7B** | chats, thinks, calls tools | 1.7 GB |
| **LFM3-VL-2B** | the same, and reads images | 1.7 GB + a 0.4 GB vision encoder |
| **d1-2B** | answers named questions about a state (text, JSON or pictures) in one pass: probabilities, values read from the state, boxes | 1.7 GB + a 0.4 GB vision encoder |

> **License.** These models are under the **LFM Open License v1.0**, not Apache-2.0. It allows
> commercial use only to a company (counting the companies it controls, is controlled by or shares
> control with) whose annual revenue is at most US$10 million; above that, commercial use needs a
> license from Liquid AI. Non-profit organisations may use them for research and other
> non-commercial work. A converted model is a derivative of the weights and keeps their license:
> the converter copies the `LICENSE` into the model directory and writes a `NOTICE.md` of what it
> changed. RCDL's own code stays Apache-2.0.

**Ready-made `w8` models** are on Hugging Face, in `ruisv/rcdl-lfm3` (LFM3-1.7B and LFM3-VL-2B) and
`ruisv/rcdl-d1`. They need RCDL 0.10.1 or newer (0.10.0 gets prompts of 66, 194, 322 … tokens wrong
with them), and about 3.5 GB of free memory.

```bash
hf download ruisv/rcdl-lfm3 --include "lfm3-vl-2b-w8/*" --local-dir .   # 2.15 GB (lfm3-1.7b-w8: 1.75 GB)
hf download ruisv/rcdl-d1 --include "d1-2b-w8/*" --local-dir .           # 2.15 GB
```

In a checkout of this repository, `scripts/fetch_models.sh lfm3-1.7b-w8` (or `lfm3-vl-2b-w8`,
`d1-2b-w8`) puts one in `models/` and checks every file's SHA-256.

### Making the models

Convert each from its Hugging Face checkpoint (`LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-VL-2B`,
`LiquidAI/d1-2B`), as for Qwen3.5:

```bash
python -m rcdl.llm.convert LFM3-1.7B lfm3-1.7b-w8 --precision w8 --source LiquidAI/LFM3-1.7B   # about 8 minutes on the board
python -m rcdl.llm.convert d1-2B d1-2b-w8 --precision w8 --source LiquidAI/d1-2B
```

- **Memory:** converting to `w8` takes about 5.5 GB.
- **What travels with the model:** the chat template and the `LICENSE`; for d1 also its
  `calibration.json` (the tables its probabilities go through) and its prompt settings, in
  `model.json`.
- **`NOTICE.md`:** what the conversion changed, which the license asks a changed copy to say.
  `--source` names the checkpoint in it and in `model.json`; the revision is read from the
  checkpoint's folder when `hf download --local-dir` made it.
- **`fp16`:** its weights (3.5 GB) do not fit one NPU address space. Load it with
  `address_space_split=12`, which puts the layers from the 12th on into a second one.

**The vision encoder** of LFM3-VL-2B and of d1-2B (d1's is trained further, so it has its own) is
made on a PC with torch (transformers is not needed), compiled with this repository's NPU compiler
and attached to the model:

```bash
python -m rcdl.llm.vision export-lfm3 LFM3-VL-2B out/ --image photo.jpg --patches 576
for f in out/vision_576_p?.onnx; do
  PYTHONPATH=scripts python -m rnpu $f ${f%.onnx}.rnpu --precision fp16 --sample ${f%.onnx}_sample.npz
done
python -m rcdl.llm.vision attach lfm3-vl-2b-w8 out/vision_576_p0.rnpu
```

- **Why nine files:** the encoder has 3 x 3 convolutions over the image's grid of patches, whose
  shape changes with the image. It runs on the NPU in nine pieces, and the convolutions run on the
  CPU between them, so one compiled encoder takes images of any shape up to its patches.
- **`--image`:** a photo. The compiler sets the float16 ranges from what this photo makes inside
  the encoder.
- **For d1:** export with `--patches 640` and attach with `--max-pixels 147456`. d1 first bounds a
  picture to 147,456 pixels and then rounds its sides to multiples of 32, which can take it past
  576 patches (a 3:2 photo takes 600).
- **A larger budget:** `--patches 2304` (and for d1 `--patches 2560 ... --max-pixels 589824`)
  reads images of up to 589,824 pixels. Earlier tests took about 2.1 s per image at this
  budget and 0.4 s at the smaller budget.

### LFM3-1.7B and LFM3-VL-2B

They work as Qwen3.5 does, with `rcdl.llm.load`, `chat`, streaming, tools, images and the server:

```python
m = rcdl.llm.load("lfm3-vl-2b-w8")
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "photo.jpg"},
    {"type": "text", "text": "Describe this image."}]}], max_new_tokens=128))
```

- **Thinking is off** unless you pass `enable_thinking=True`, as for every RCDL model. (The
  model's own chat template defaults to on.)
- **Sampling:** RCDL defaults to greedy. LiquidAI suggests temperature 0.1, top_k 50 and
  repetition_penalty 1.1; `model.json` records them under `generation`.
- **Tools** use the same XML format as Qwen3.5's.
- **Images:** up to 147,456 pixels; an image takes 64 to 144 tokens. LiquidAI's card advises
  against long multi-turn conversations with LFM3-VL-2B.
- **No draft model:** LFM3 has no multi-token-prediction layer, so replies come one token at a time.

### Decisions with d1

d1 answers named questions about a state in one forward pass, with no generated text:

```python
from rcdl.llm import load
from rcdl.llm.d1 import Decider

d1 = Decider(load("d1-2b-w8", max_context=8192, load_head=False))   # (no text is generated)
out = d1.decide("I was charged twice and my parcel never arrived. Please refund one charge.", {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels"}},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?",
                "criteria": ["low", "medium", "high"]},
})
a = out["answers"]
print(a["refund"]["noul"], a["team"]["choice"], a["urgency"]["score"])   # 0.997 billing 1.0
```

| `type` | the question | the answer |
|---|---|---|
| `noul` | yes or no | `noul`: P(yes) |
| `choice` | one of the options `criteria` names (`{name: description}`) | `choice`, `confidence`, `probabilities` |
| `choice` with `"multiple": true` | any of the options | `choices`, `probabilities` (each option's own P(yes)) |
| `score` | one of 2 to 10 levels, lowest first | `score` (the median level), `confidence`, `probabilities`, `legend` |
| `text`, `number`, `date` | a value to read from the state | the value (a number with its `unit`, a date in ISO 8601), `span`, `found` |
| `number` with `range` (and `step`) | an estimate | `number` (the median), `interval` (10th and 90th percentiles) |
| `box`, `boxes` (`max`) | one object, or every one (16 at most), in the picture | `box` (`top`, `bottom`, `left`, `right` as fractions of the picture), `found`, `confidence`; or `boxes` and `count` |

- **The state:** a string, any JSON value, or `None` when the pictures are the whole state.
- **Pictures:** `media=["photo.jpg"]` (paths, PIL images or RGB arrays), at the head of the state.
  A `box` or `boxes` question reads exactly one picture.
- **One pass for up to 16 questions:** questions are read together after the state; more take
  another pass over the state. `Decider(model, set_size=...)` changes the group size.
- **The answers** take the shapes LiquidAI's own `system_one` gives them, with the probabilities
  calibrated by the model's `calibration.json`. `decide(..., score_readout="mean")` gives a
  score's expected level instead of its median.
- **Wrong questions** raise `rcdl.llm.d1.DecisionError`, naming the question and what to change.

### Accuracy

Against Hugging Face's models in float32 on the same inputs:

- **LFM3-1.7B `w8`:** perplexity (WikiText-2, 32 x 512) 0.02% lower than float32's; top-1
  agreement 97.8%. MMLU 52.4% and C-Eval 44.0% on 500 questions each (float32: 52.6% and 44.6%).
  20 of 20 tool calls parse and call what float32 calls.
- **LFM3-VL-2B:** the vision encoder's rows have a cosine of 0.9996 to 0.9998 with float32's, on
  five photos. Given the same image, the `fp16` model writes the same 64 tokens as float32 at
  either pixel budget, except one photo at 589,824 pixels, where float32 itself nearly tied. `w8`
  describes the photos as well, in words that drift from float32's after a while.
- **d1-2B**, on 51 requests with 177 questions of every type (our own, in English and Chinese; 12
  with pictures): `fp16` gives float32's answers to every question, its probabilities within 0.01,
  the same spans and counts, and boxes that overlap float32's at an IoU of 0.99 or more. `w8` gives the same answers too, but for one score whose
  float32 distribution sat on the edge between two levels; its probabilities are within 0.03.

### Speed

**LFM3-1.7B.** With RCDL 0.14.0, the `w8` model read a 512-token prompt at **500 tokens/s**
on an RK3588S at pinned clocks. This uses the median prefill time of 18 runs with a 1,024-token
context. Each run generated 128 tokens after prefill.

The following measurements are from earlier tests at pinned clocks on the same chip.
The RCDL models used `w8`. llama.cpp used four big CPU cores. An earlier llama.cpp
Q8_0 run read a 512-token LFM3-1.7B prompt at 85 tokens/s.

| Earlier test | RCDL | llama.cpp |
|---|---:|---:|
| LFM3-1.7B decode, 64 / 2,048 / 8,192 tokens of context (tokens/s) | 15.3 / 15.0 / 13.8 | Q8_0 13.2 / 11.3 / 6.5 |
| LFM3-VL-2B, encoding an image (147,456 pixels) | 0.38 s | about 2.3 s (Q8_0 projector) |
| LFM3-VL-2B, first token after "Describe this image." | 1.4 s | Q8_0 3.9 to 4.3 s |

An earlier 10-minute LFM3-1.7B generation test at default clocks measured 13.1 tokens/s
with RCDL at 69 °C. With llama.cpp, the board reached 90 °C and the rate fell from 12.8 to 9.5 tokens/s.

**d1-2B decisions.** RCDL 0.14.0, `w8`, RK3588S at pinned clocks. Each call to `decide`
evaluates the state and all questions in one pass. Timings include tokenisation, image processing
where applicable, encoding and reading the answers. Each cell gives the median of three calls
after one warm-up. Earlier tests reported the fastest call.

| State tokens | 1 question | 4 questions | 16 questions | Total input tokens for 1 / 4 / 16 |
|---:|---:|---:|---:|---:|
| 183 | 0.409 s | 0.641 s | 1.553 s | 211 / 326 / 810 |
| 963 | 2.104 s | 2.441 s | 3.692 s | 991 / 1,106 / 1,590 |
| 3,849 | 13.308 s | 13.996 s | 16.634 s | 3,877 / 3,992 / 4,476 |

The 183-token state ran at 508–522 tokens/s including the questions. The 3,849-token
state ran at 269–291 tokens/s. Each state token attends to all the others, so this part
of the work grows quadratically with state length. It runs in float32 on the CPU.

For three questions about one image with a 147,456-pixel budget, the full decision took
**0.831 s** (237 input tokens). An earlier test at a 589,824-pixel budget took 4.8 s.
The larger budget was not retested for 0.14.0.

### Limits

- No video, and none of LiquidAI's audio models.
- One board: these models do not split across two boards.
- `w8` and `fp16` only.

## Document recognition: PaddleOCR-VL

RCDL runs **PaddleOCR-VL-1.8**'s 0.9B recognizer, the model at the heart of PaddleOCR's document
parser. It reads one element of a page at a time, given as an image crop: a block of text, a
table, a formula, a chart or a seal, with the task as the prompt. Both halves run on the NPU: the
vision encoder (SigLIP-400M, in float16) and the ERNIE-4.5-0.3B decoder (`w8` or `fp16`).
`ocr.DocParser` reads [whole pages](#whole-pages): it finds their elements with a layout model,
reads them in reading order and joins them as Markdown.

```python
import rcdl.llm
from rcdl.llm import ocr

m = rcdl.llm.load("paddleocr-vl-1.8-w8")

def read(image, task):
    return m.chat([{"role": "user", "content": [{"type": "image", "image": image},
                                                {"type": "text", "text": ocr.PROMPTS[task]}]}],
                  max_new_tokens=ocr.MAX_NEW_TOKENS[task])

print(read("paragraph.png", "ocr"))
print(ocr.otsl_to_html(read("table.png", "table")))
print(read("equation.png", "formula"))   # LaTeX
```

- **The tasks** (`ocr.PROMPTS`): `OCR:` (text), `Table Recognition:`, `Formula Recognition:`,
  `Chart Recognition:`, `Spotting:` (text with its position on the image) and `Seal Recognition:`.
- **One element per call.** For a whole page, see [Whole pages](#whole-pages). Each `chat` call is
  a conversation of its own.
- **Tables** come back in OTSL, a tag per cell: `<fcel>` opens a cell with text, `<ecel>` an empty
  one, `<lcel>` / `<ucel>` / `<xcel>` continue the cell to the left / above / both, and `<nl>`
  ends a row. `ocr.otsl_to_html` turns that into an HTML table with `colspan` and `rowspan`.
- **Formulas** come back in LaTeX, usually inside `\[ ... \]`.
- **The image keeps its aspect ratio.** It is resized the way the model's own image processor
  resizes it: the sides become multiples of 28, with Pillow's bicubic filter. With the same Pillow
  version the pixels are the processor's, bit for bit. Pillow 13 resizes some crops differently
  from Pillow 12.3, mostly those scaled by about 1% (31 of our 744 resizes: up to 29 levels at a
  few pixels, 0.1 to 0.4 on average); the replies to our 145 elements come out the same with either.
- **Up to 200,704 pixels** (1,024 patches of 14 x 14; the processor's own limit is 1,003,520).
  A larger crop is scaled down. On our evaluation this budget costs nothing against the ground
  truth (see its accuracy below). An image takes 144 to 256 tokens of the context.
- **Loading:** `load` takes about 1 s once the files are cached, and 0.6 GB of memory. The first image also loads the vision
  encoder: about 6 s more, and 1.5 GB.
- **The server** (`python -m rcdl.llm.serve paddleocr-vl-1.8-w8`) takes images as data: URLs, as
  for the other models. There are no tools and no thinking.

**A ready-made `w8` model** is on Hugging Face, in `ruisv/rcdl-paddleocr-vl`, with the 1,024-patch
encoder (1.40 GB). It needs RCDL 0.11.0 or newer, and about 2.5 GB of free memory.

```bash
hf download ruisv/rcdl-paddleocr-vl --include "paddleocr-vl-1.8-w8/*" --local-dir .
```

In a checkout of this repository, `scripts/fetch_models.sh paddleocr-vl-1.8-w8` puts it in
`models/` and checks every file's SHA-256.

### Making the model

Convert the decoder from the checkpoint (`PaddlePaddle/PaddleOCR-VL-1.8`), then export the vision
encoder, compile it and attach it:

```bash
python -m rcdl.llm.convert PaddleOCR-VL-1.8 paddleocr-vl-1.8-w8 --precision w8 \
    --source PaddlePaddle/PaddleOCR-VL-1.8
python -m rcdl.llm.vision export-pocr PaddleOCR-VL-1.8 out/ --image crop.png --patches 1024
PYTHONPATH=scripts python -m rnpu out/pocr_vision_1024.onnx out/pocr_vision_1024.rnpu \
    --precision fp16 --ksplit-linear 2048 --sample out/pocr_vision_1024_sample.npz
python -m rcdl.llm.vision attach paddleocr-vl-1.8-w8 out/pocr_vision_1024.rnpu
```

- **The converter** takes the decoder only (`w8`: 0.47 GB, `fp16`: 0.93 GB) and needs only numpy.
- **`export-pocr`** needs torch, not transformers: it is our own implementation of the tower and
  its projector over the checkpoint's weights. Its rows match the original model's to a cosine of
  0.99999997 in float32.
- **`--image`:** a document crop, such as a paragraph or a table. The compiler sets the float16
  ranges from what it makes inside the encoder.
- **`--ksplit-linear 2048`:** the encoder's widest layers (each MLP's 4,304 → 1,152, and two of
  the projector's, from 4,608) run in slices of their inputs, each adding the one before, which
  takes the encoder from 3.2 s to 2.0 s an image. The partial sums are rounded to float16 between
  slices: the replies stay as accurate (see the table below), but a few more of them differ from
  float32's. 2048 is the default; with `--ksplit-linear 0` the encoder is the slower one.
  [NPU_COMPILER.md](NPU_COMPILER.md#fp16-options) explains it.
- **A larger budget:** export and attach `--patches 2048` as well (401,408 pixels). An image runs
  on the smallest encoder that takes it, and `attach --max-pixels` sets the budget. Each encoder is
  0.92 GB and loads when an image first needs it; the 2048 one takes 5.3 s an image. A 4096-patch
  encoder compiles but does not load: it needs more than the 4,095 NPU tasks a job can hold.

### Accuracy

On 145 layout elements cut from OmniDocBench pages (80 text blocks, 40 formulas, 25 tables) and
76 more tables, greedy, against Hugging Face's model in float32 at the same 200,704-pixel budget:

| | `w8` | `fp16` | float32 |
|---|---:|---:|---:|
| text: NED against the ground truth (lower is better) | 0.0524 | 0.0536 | 0.0536 |
| formulas: NED against the ground truth | 0.1758 | 0.1784 | 0.1784 |
| tables (101): TEDS against the ground truth (1 is a perfect table) | 0.9750 | 0.9769 | 0.9769 |
| replies identical to float32's (text / formulas / tables) | 96.3% / 95.0% / 86.1% | 97.5% / 100% / 91.1% | |

- **The measures:** NED is the edit distance divided by the longer text's length, after the
  whitespace is normalised (and a formula's `$` or `\[ \]` wrapper removed). TEDS compares the
  two tables' HTML as trees, cells and their text.
- **The budget:** float32 at the processor's own 1,003,520 pixels scores 0.0537, 0.1813 and 0.9754.
  On these elements the smaller budget loses nothing measurable, although 43% of the tables come
  out differently.
- **The vision encoder:** its rows have a mean cosine of 0.9998 with float32's over the 145 crops.
  The worst crop's is 0.993, from low-detail patches that float16 reads about as badly on a GPU.
- **The encoder's slices** (`--ksplit-linear`): compiled without them (`--ksplit-linear 0`), the encoder gave `w8`
  0.0537, 0.1785 and 0.9758 (98.8% / 95.0% / 89.1% identical) and `fp16` 0.0535, 0.1784 and
  0.9767 (98.8% / 100% / 90.1%). Against the ground truth that is the same; a few more replies
  differ from float32's.

### Speed

These image and decoder timings come from earlier RK3588S tests at pinned clocks.

| | RCDL | llama.cpp (4 big cores) |
|---|---:|---:|
| encoding an image | 2.0 s (1,024 patches) | 23 to 44 s (the crop's own size, f16 projector) |
| first token of a reply | 2.2 to 2.3 s | about 24 to 45 s (the encoding, then the prompt) |
| generating, tokens/s | `w8`: 49 to 54; `fp16`: 30 to 34 | Q8_0: 60 |

- **The encoder takes the same time for every image:** it always runs at its 1,024 patches,
  padding included. That is most of a short reply's time: a line of text takes about 2.4 s, a
  1,000-token table about 21 s.
- **Where the encoder's time goes:** its matrix products on the NPU in float16 (1.6 of its 2.0 s);
  the CPU's part (the rotary embedding, the hand-offs) is about a fifth.
- **llama.cpp generates a little faster** on this small decoder, with four CPU cores busy; RCDL
  leaves the CPU nearly idle and reads the image 11 to 22 times as fast.

### Whole pages

`ocr.DocParser` reads a whole page. PP-DocLayout_plus-L, which RCDL runs on the NPU too
([API.md](API.md)), finds the page's elements; an XY cut puts them in reading order; each is read
with the prompt its class needs, and the results are joined as Markdown.

```python
from rcdl.llm import ocr

parser = ocr.DocParser(m, "models/pp_doclayout_plus_l_800_fp16.rnpu")
page = parser.parse("page.png")
print(page.markdown)
for b in page.blocks:          # every element, in reading order
    print(b.label, b.score, b.box, b.text[:40])
```

- **The layout model** is in `ruisv/rcdl-pp-doc` (`scripts/fetch_models.sh
  pp_doclayout_plus_l_800_fp16.rnpu`). It takes about 0.6 s a page. Its 20 classes are in
  `ocr.LAYOUT_LABELS`. Each class needs its own score (`ocr.LAYOUT_THRESHOLDS`, PP-StructureV3's
  values). Of two boxes that overlap, the better one stays, and an element inside a larger one is
  read with it.
- **Reading order** (`ocr.xy_cut`): columns of text left to right, then bands top to bottom.
  Two columns whose gaps happen to line up are still read column by column, and a grid of pictures
  and captions row by row. A page in vertical writing (old Chinese books) is read right to left,
  page by page in a spread. Headers come first; footers and page numbers come last.
- **What is read with which prompt** (`ocr.task_of`): tables with `Table Recognition:`, formulas
  with `Formula Recognition:`, everything else with `OCR:`. Images are kept as boxes. So are charts
  and seals, unless you pass `parse(page, unread=())`: PaddleOCR-VL's own pipeline leaves them
  unread too. Page furniture (headers, footers, page numbers, notes in the margin) is read only
  with `read_furniture=True`, and stays out of the Markdown.
- **The Markdown:** `#` for the document's title and `##` for section titles. Formulas go
  between `$$`, and a formula number beside a formula becomes its `\tag`. Tables are HTML.
- **Earlier page timings.** Each element took about 2.3 s for the encoder and the
  prompt, plus the reply. On 50 pages of OmniDocBench (below), a page held 16 elements on average
  and took 60 s (median 49 s; a full newspaper page up to 4 minutes).

**Accuracy** on 50 pages of OmniDocBench v1.6, five from each of its ten sources (books, papers,
slides, exam papers, newspapers, magazines, notes, reports, textbooks, old Chinese books), scored
with OmniDocBench's own end-to-end evaluation (`quick_match`; lower is better except for TEDS):

| | `w8` |
|---|---:|
| text: edit distance | 0.071 |
| formulas: edit distance | 0.053 |
| tables: TEDS | 0.864 |
| reading order: edit distance | 0.191 |

The text was worst on the magazines (0.26) and the old Chinese books (0.20), the reading order on
the magazines (0.39), the old Chinese books (0.33) and the reports (0.31); on books, papers and
exam papers both were 0.02 to 0.12. The pages are a small sample, picked with a fixed seed: the
numbers say how the pipeline does, not where it would rank on the full benchmark.

### Limits

- Whole pages go through PP-DocLayout_plus-L and an XY cut, not through PaddleOCR-VL-1.8's own
  layout model (PP-DocLayoutV4, which learns the reading order, gives four-cornered boxes and
  straightens photographed pages). RCDL does not run that model. Its reading order is better on
  complex layouts, and its OmniDocBench scores are not ours.
- `w8` and `fp16` (Hugging Face has the `w8`); the vision encoder in float16 only.
- The licence: Apache-2.0, as PaddleOCR-VL-1.8's model card states (its repository has no LICENSE
  file of its own).

## Visual tasks: WeVisOne-VL

RCDL runs Tencent WeChat Vision's **WeVisOne-VL** (2B or 4B, Apache-2.0; every measurement on this page is 2B, 4B has not been tested), a Qwen3-VL checkpoint
whose decoder answers a fixed family of task prompts about one image with a compact, parseable
reply. Both halves run on the NPU: the vision tower in float16 and the Qwen3-VL decoder in `w8`
or `fp16` (`w4` is experimental: see [Limits](#limits)); `segmentation` / `matting` can also attach an NPU coarse mask decoder
(`mask_coarse.rnpu`) that gives every box a pixel-level probability mask. `rcdl.llm.wevisone`
builds the prompts, runs a task and turns the reply into target-level objects.

```python
import rcdl.llm
from rcdl.llm import wevisone

m = rcdl.llm.load("wevisone-vl-2b-w8")

r = wevisone.run(m, "street.jpg", task="detection", query=["person", "car"])
for obj in r.objects:
    print(obj.label, obj.coords)          # pixel-space [x1, y1, x2, y2]
print(wevisone.run(m, "street.jpg", task="count_point", query="person").count())
```

- **The tasks** (`wevisone.TASKS`): the prompts are the checkpoint's own, word for word
  (`wevisone.build_prompt` builds them).
  - `detection`: one or more labels (a list, or newline-separated) → every instance as a box.
  - `referring`: one phrase → the instances it picks, as boxes.
  - `point`: labels → a point per instance. `count_box` / `count_point`: one label → a box or a
    point per instance.
  - `ocr`: all words as boxes. `ocr_grounding`: a text → the box that holds it.
  - `visual_prompt`: pixel-space reference boxes as `reference_boxes` → boxes of similar objects;
    the prompt carries them as `<ref>object 1</ref><box>...</box>` on the 0..1000 grid.
  - `segmentation` / `matting` (`wevisone.PIXEL_TASKS`): prompts that ask for the alpha branch.
    The reply carries the box and an `<OBJ>` marker; when the model directory has a mask decoder
    attached, `result.masks` also holds one `[H, W]` float32 probability map per box (otherwise
    just the boxes and `<OBJ>`).
  - `freeform`: the query verbatim; the reply is parsed like any other, and is always in
    `result.response`.
- **The conversation.** `run` sends the system message `"You are a helpful assistant."`, the image,
  then the task prompt, greedy (temperature 0) with the reference engine's defaults: repetition
  penalty 1.05, top-k 50, top-p 0.95. Keyword arguments override them.
- **The reply.** Each annotation is `<ref>label</ref>` followed by a `<box>`, `<point>` or
  `<polygon>` holding the model's coordinate tokens `<0>`..`<1000>`. `wevisone.parse_result(text,
  task, width=..., height=...)` returns a `VisualTaskResult`:
  - `.objects`: `VisualObject`s with `label`, `kind`, `normalized` (0..1) and `coords` (pixels
    when the image size is known; `[x, y]` for a point, flat pairs for a polygon), `has_obj`
    (whether an `<OBJ>` marker follows) and `raw` (the integer tokens);
  - `.obj_boxes` and `.raw_boxes`: the boxes next to `<OBJ>`, read the way the reference
    `parse_seg_boxes` does it — each `<box>` body is split at `<OBJ>`, and the last four
    coordinate tokens before each marker give one xyxy box;
  - `.rejected`: the reply was `None` or empty (the checkpoint's way of saying no); `.warnings`:
    what could not be read (e.g. `<OBJ>` without a valid box); `.count()`: targets, points
    counted individually.
- **What is dropped.** A box must have x2 > x1 and y2 > y1, a point and a polygon must have even,
  in-range tokens (at least 6 for a polygon). Anything else is skipped. Parsing never raises on a
  malformed reply. For `point` and `count_point`, shapes without a `<ref>` block are accepted
  (`allow_bare=True`), as the checkpoint sometimes omits the label there.
- **Image size.** `run` takes width and height from the image (a PIL image, a path, or a numpy
  array); pass `width=`/`height=` for anything else. Pixel coordinates are scaled by the original
  image's width and height.
- **Pixel masks** (`segmentation` / `matting`, when `model.json` has a `mask` block). `run`
  resizes the image to the decoder's `grid × patch` square (28 × 16 = 448 by default) for the
  language model, captures the hidden state at every `<OBJ>` token from the **last decoder layer's
  output (before the final norm)** during generation (`generate_ids(..., capture_hidden=[<OBJ>])`,
  through `capture_layers` / `layer_outputs()`). The converted `w8` model rotates its residual
  stream by a Hadamard matrix, so the captured vector is un-rotated with an FWHT using
  `model.json`'s `config.quant` (`rotation`, `residual_blocks`, `seed`) back into the checkpoint's
  basis before being passed as `t_seg`. It also takes the pre-merge features the vision tower
  cached for that image (`[4, 1024, 28, 28]`) and runs `mask_coarse.rnpu` (7 inputs: the 448²
  image resampled to 1024² RGB, the 4 pre-merge maps, `t_seg` and normalized xyxy boxes, zero
  padded to `queries=8`; output coarse logits `[8, 512, 512]`) → sigmoid → bilinear resize to
  the photo's own size. Each `obj_boxes` entry gets a `[H, W]` float32 probability map (0..1)
  in `result.masks`; without an attached decoder, with `decode_masks=False`, or when no `<OBJ>`
  hidden state was captured, `masks` stays empty and the rest of the result is unchanged
  (missing pre-merge features or a grid mismatch are reported in `.warnings`).
  `wevisone.MaskDecoder.decode(...)` and `wevisone.attach_mask(...)` can also be used on their
  own. RCDL integrates the coarse branch only (512×512); the checkpoint's highres_refine pass
  is not ported. On the official reference, coarse and refined s1 differ by only 0.005 IoU
  (0.914 vs 0.909), so coarse already matches the checkpoint's mask accuracy. On all 8 COCO images
  (11 GT) with the host official engine decoding both branches on the same board boxes, s1 scores
  0.818 / 0.715 and coarse 0.818 / 0.719 (recall@0.5 / mean best IoU); per-GT s1−coarse averages
  −0.004 and the two branches' pixel masks agree at IoU@0.5 0.973 on average (mean |Δp| 0.0015),
  so porting highres_refine brings no gain.
- **Image-prefix reuse for multiple tasks on one photo.** `run` puts the context save point at
  the end of the image rows (`save_at` = system text + image rows), so switching task or query
  on the same photo prefills only the task text instead of recomputing the 247 image tokens;
  `_prefill` allows a save boundary right after an image's rows.
- **The CLI.** `python -m rcdl.llm.wevisone --model wevisone-vl-2b-w8 --image street.jpg --task
  detection --query "person"` prints one JSON object (task, objects, count, obj_boxes, masks
  (each mask's shape), warnings, rejected, response). For pixel tasks `--masks DIR` writes each
  probability map as an 8-bit PNG (probability × 255) and `--no-masks` skips the mask decoder.
  `--reference-boxes '[[10,20,100,200]]'` for `visual_prompt`; `--max-new-tokens`,
  `--address-space-split`, `--npu-core` and `--vision-core` as for the other models.
  For multiple photos use `--batch DIR` (mutually exclusive with `--image`): it processes every
  image in the directory in one process, printing one JSON object per line (with an extra `image`
  field), reusing the loaded NPU engines; with `--masks DIR` each photo's probability maps go to
  `DIR/<stem>/`. Restarting the process per photo repeats the vision/mask engine's first-call
  initialization; in batch mode the second and later photos take 5.93–6.04 s (first photo 11.03 s,
  see [Limits](#limits)).
  `python -m rcdl.llm.wevisone attach-mask <model_dir> <rnpu>` attaches a compiled mask decoder
  to a model directory (writes the `mask` block and the file's sha256 in `model.json`).

### Making the model

WeVisOne-VL is an ordinary `Qwen3VLForConditionalGeneration` checkpoint with its own `lm_head` and
a vocabulary extended by the shape and coordinate tokens (`<0>`..`<1000>`, `<ref>`, `<box>`,
`<point>`, `<polygon>`, `<OBJ>`). Convert it and attach its tower as for
[Qwen3-VL](#qwen3-vl):

```bash
hf download tencent/WeVisOne-VL-2B --local-dir WeVisOne-VL-2B
python -m rcdl.llm.convert WeVisOne-VL-2B wevisone-vl-2b-w8 --precision w8 \
    --source tencent/WeVisOne-VL-2B
python -m rcdl.llm.vision export WeVisOne-VL-2B out/ --patches 1024 --premerge
PYTHONPATH=scripts python -m rnpu out/vision_1024.onnx out/vision_1024.rnpu --precision fp16 \
    --sample out/vision_1024_sample.npz
python -m rcdl.llm.vision attach wevisone-vl-2b-w8 out/vision_1024.rnpu

# optional: the coarse mask decoder (needed only for masks on pixel tasks)
python scripts/wevisone_mask_export.py WeVisOne-VL-2B/upstream/src WeVisOne-VL-2B/mask_decoder.pt \
    out/mask_coarse.onnx
PYTHONPATH=scripts python -m rnpu out/mask_coarse.onnx out/mask_coarse.rnpu --precision fp16 \
    --plain-inputs --sample out/mask_sample.npz
python -m rcdl.llm.wevisone attach-mask wevisone-vl-2b-w8 out/mask_coarse.rnpu
```

- **The decoder** (`w8` or `fp16`) is written in model format 3 with `tie_embeddings: false`. The
  tokenizer keeps the added task tokens as single tokens and selects the `qwen3-instruct` dialect,
  which renders the checkpoint's `chat_template.jinja` byte for byte.
- **The vision tower** is 24 layers (1,024 wide, projecting to 2,048) with three DeepStack taps at
  layers 5, 11 and 17. `export` writes `embeds` and `deepstack_0..2`; keep the `.rnpu` and `.npz`
  together. As for Qwen3-VL, `--patches` fixes the budget (1,024 patches is a 262,144-pixel square
  cap; `vision_1024.rnpu` is about 848 MB); a larger budget is a separate export and compile.
  With `--premerge` it also writes `premerge_0..3`: the hidden states before the merger at layers
  5, 11, 17 (the DeepStack layers) and 23 (the last block), `[gh*gw, 1024]` each, which RCDL
  reshapes into the `[4, 1024, gh, gw]` pre-merge grid (`gh = gw = side / 16`); the `.npz` also
  records `premerge_layers=[5, 11, 17, 23]` and `attach` writes `premerge` and `premerge_layers`
  into the `vision` block of `model.json`. Without `--premerge` the model still runs, just without
  masks.
- **The mask decoder** (`mask_decoder.pt` in the checkpoint, 9.6M parameters, 38 MB) is read by
  neither `convert` nor `vision export`. `scripts/wevisone_mask_export.py` exports its coarse
  branch only (`visual_encoder`, `query_builder`, `transformer`, `pixel_fusion`,
  `mask_predictor` with its kernel/bias written as a matmul) as an ONNX model with 7 inputs
  (`image [1,3,1024,1024]`, `f0..f3 [1,1024,28,28]`, `t_seg [8,2048]`, `boxes [8,4]`) and one
  output `[8,512,512]` coarse logits. Compile with `--plain-inputs`: `f0..f3` are NCHW and `rnpu`
  would otherwise read 4-D inputs as NHWC; the `--sample` npz carries keys `in0..in6` in the
  input order and shapes above (an image and its real pre-merge features, zeros for
  `t_seg`/`boxes` will do). `attach-mask` copies the `.rnpu` into the model directory, records
  its sha256 in `files`, and writes the `mask` block (`grid=28`, `queries=8`, `image_size=1024`,
  `layers=4`, `patch=16`, `obj_token`, `premerge_layers`). On the board the coarse logits agree
  with the CPU float32 reference at IoU@0.5 0.988–0.998 (8 non-empty queries), about 0.61 s per
  call on RK3588 with all NPU cores.

### W4 weights (experimental)

`w8` stays the default. W4 quantizes only the language model's body linears (q/k/v/o/gate/up/down,
int4 ±7 with one scale per output row); the embedding and lm_head stay int8, and the vision tower
and mask decoder are shared with the w8 folder. No W4 weights ship with the repository: calibrate
the HF checkpoint on the host (torch / transformers; about 22 s on a GPU) and pack it with
`convert`:

```bash
python -m rcdl.llm.w4_export --checkpoint WeVisOne-VL-2B --images calib_images \
    --out w4.safetensors --hess-cache hess.npz
python -m rcdl.llm.convert WeVisOne-VL-2B wevisone-vl-2b-w4 --precision w4 \
    --w4-weights w4.safetensors --source tencent/WeVisOne-VL-2B
python -m rcdl.llm.vision attach wevisone-vl-2b-w4 out/vision_1024.rnpu
python -m rcdl.llm.wevisone attach-mask wevisone-vl-2b-w4 out/mask_coarse.rnpu
```

The calibration is 36 samples = 12 images × (detection / point / ocr), with synthesized
`<ref>/<box>` replies (no `<point>`, `<polygon>`, `<OBJ>` or real replies). On the `.3` board
(8 GB RK3588), same vision tower and same 130 items as w8: decode 870→550 ms per 10 tokens
(−36%), 130-item total 383.3→283.9 s (1.35×), and about 0.64 s for a second task on the same
image. **Accuracy is not at parity per task**: recomputing the same replies by task, `person`
detection F1@0.5 0.830→0.798, `car`+`bus` F1 0.727→0.609, `count_point` exact 18/30→15/30,
`point` instance recall 0.781→0.762, `count_box` 18/30→19/30; only 6 of the 130 replies are
byte-identical to w8, 87.4% of comparable coordinate tokens are within 1% and the worst is 43.6%.
W4 was accepted only on those 5 tasks; OCR, referring, ocr_grounding, visual_prompt,
segmentation, matting, freeform and masks were not checked under w4. `w4_export` covers only the
power-of-two hidden size (WeVisOne-VL-2B), not 4B. **Use `w8` by default; do not treat w4 as
accuracy-equivalent to w8.** The 130-call benchmark scripts, `gt.json` and the per-task
comparison script are in `benchmarks/wevisone/`.

### Limits

- **Coarse masks only.** The `[H, W]` probability maps from `segmentation` and `matting` come
  from 512×512 coarse logits upscaled to the photo; the checkpoint's highres_refine pass
  (1,024×1,024 s1/s2) is not ported. On 8 COCO val2017 images (11 GT instances, one or two
  people each): 9 predicted masks, 9 matched at IoU≥0.5 (mask recall@0.5 = **0.818**), mean best
  IoU = **0.696**, in line with the host official engine's result on the same subset
  (0.818 / 0.719). On `coco_785` the board mask agrees with the official mask at IoU 0.998–0.999
  and reaches IoU 0.917 against GT (official 0.914). The two remaining misses are in two-person
  images where the box itself was not detected, not mask-decoder errors. An earlier build scored
  0.273 / 0.398 because `capture_hidden` took the post-final-norm output and left the `w8`
  residual rotation in place; taking the last layer's residual before the final norm and
  un-rotating it with FWHT brought the board up to the official engine.
  For reference, the older rkllm stack recorded macro IoU@0.5 0.33 (8 instances) / 0.71 (single
  instance) for coarse masks against fp32 — a different subset and definition, not directly
  comparable.
- **Accuracy is benchmarked only at the "labels match the picture" level.** On the board with
  `w8` (COCO val2017 subset, the same vision-tower build, box coordinates on the original-image
  grid, greedy IoU 0.5 matching): `person` on 30 images P=0.940 / R=0.743 / F1=0.830 /
  meanIoU=0.855; `car`+`bus` on 10 images P=0.800 / R=0.667 / F1=0.727; `count_box` 18/30 exact
  (MAE 0.600, biased low by 0.600); `count_point` 18/30 exact (MAE 0.700); `point` 82 of 84
  points inside the GT box (precision 0.976), instance recall 0.781 (82/105). Reading the same
  replies as boxes on an expand2square canvas instead drops `person` F1 to 0.574 and `car`+`bus`
  to 0.364; RCDL's original-image normalization (`smart_resize` semantics) is the grid the model
  was trained on. The 130 replies had no parser warnings or rejections.
- **Speed and memory on the board (`w8` + 1,024-patch vision tower).** The 11-task matrix on both
  boards: warm `detection` about 3.3 s (10–13 s extra for the first image encoder pass), `point`
  2.3–2.6 s, `segmentation` 1.9–2.2 s, `matting` 3.4–3.8 s, `count_point` 3.0–3.2 s, `ocr`
  13.8–14.6 s, `freeform` 7.0–7.3 s. Across 130 COCO subset calls (four tasks per image):
  `person` detection averages 5.52 s (including each image's first vision pass), `point` 1.44 s,
  `count_point` 2.03 s, `count_box` 2.66 s — the last three are 14–27% faster than before
  prefix reuse (1.96 / 2.50 / 3.11 s), with accuracy within run-to-run variance (`person` F1
  0.830, `vehicle` F1 0.727, `point` precision 0.976).
  A single-process phase profile on `.4` (`coco_785`): first vision pass 12.62 s, prefill 1.18 s
  (281 tokens), decode 0.89 s; switching task on the same photo needs only 91–214 ms of prefill
  (3–19 tokens) and 0.91–1.72 s wall time (before the change: 2.44 s prefill, 2.37 s `count_box`).
  A pixel task on a new 448² square image adds 2.45 s vision, 0.85 s prefill and 0.64–1.49 s
  mask decoding (5.85 s total); a repeat segmentation/matting on the same image takes 1.72 s.
  Switching images (multi-photo batch) measured on `.14` (`address_space_split=2`, three different
  COCO images in one warm process, `segmentation` person): first image 11.03 s (vision 6.68 s,
  prefill 1.22 s, decode 0.98 s, mask 1.48 s), second/third 5.93 / 6.04 s (vision 2.74 / 2.95 s,
  prefill 1.09 / 1.07 s, decode 0.95 s, mask 1.07 / 1.00 s) — 45% faster per image after the first.
  The extra ~3.9 s on the first vision pass is the tower's one-time NPU initialization, so use
  `--batch DIR` or a long-lived `Model` instead of restarting the process per photo. Splitting NPU
  cores was measured and rejected: vision on one core takes 4.05–4.36 s (2.72 s on all cores,
  49–60% slower), LLM on one core decodes in 1680 ms (900 ms on all cores, 87% slower), and
  `vision_core=0` / `npu_core=1` runs detection in 8.04 s (6.02 s on all cores, 34% slower).
  `vision_core` remains available for multi-model core sharing; do not split cores for WeVisOne's
  single-image pipeline.
  **Same-board comparison with RKNN2 (RKLLM + `vision.rknn`)** (both WeVisOne-VL-2B W8A8,
  `detection` person, steady state, mean over three COCO images): RCDL 4.315 s (vision 2.476 s,
  prefill 0.856 s, decode 0.860 s) vs RKNN2 3.455 s (ViT 2.420 s, prefill 0.109 s, gen 0.926 s) —
  RKNN2 is 0.86 s / 19.9% faster; on crowd5 (2 people, 15 decode tokens) RCDL 4.721 s vs RKNN2
  3.905 s. The entire gap is prefill: RKNN2's 448² input has 196 image tokens and RKLLM's warm
  prefill is about 0.11 s, while RCDL's 1,024-patch tower produces 226–281 image tokens and takes
  0.77–0.95 s (buying original-image coordinate accuracy: COCO `person` F1 0.830 vs 0.564 with
  square mapping). Vision encoding is essentially tied, and RCDL's decode is slightly faster
  (10 tokens 0.86 vs 0.93 s; 15 tokens 1.29 vs 1.42 s). Time to first result is about 33 s for
  RCDL (`llm.load` 17.8 s + first vision initialization 12.5 s) vs 16.6 s for RKNN2 (vision 3.9 s
  + RKLLM 8.1 s + first iteration 4.6 s). However, a second task on the same image takes 1.01 s
  with RCDL's KV-prefix reuse versus 3.44 s for RKNN2 without prefix caching, and pixel masks are
  RCDL-only. Use RKNN2 for single-image single-shot detection (~20% faster), and RCDL for
  same-image multi-task or pixel-level work; a resident service amortizes the cold-start gap.
  **Equal-resolution retest (448×448, 196 image tokens on both sides, boxes verified)**: with RCDL fed
  the exact RKNN2 pre-processing (`expand2square` + 448² cv2 resize; 448 is a multiple of the vision
  factor, so `smart_resize` keeps it: grid 28×28, 196 image tokens, `prefill_tokens` 230), both stacks
  produce the same boxes (mutual IoU 0.95–0.997, GT IoU 0.95–0.99 on the three COCO images) and the
  steady-state gap holds at 0.66 s / 17.8% (RCDL 4.371 s: vision 2.460, prefill 0.791, decode 1.011;
  RKNN2 3.710 s: 2.448, 0.125, 1.137). **The prefill gap is not the token count**: at the same 230
  tokens RCDL still takes 0.79 s versus RKLLM's 0.125 s — the token numbers of the dynamic input
  (226–281 tokens, 0.77–0.95 s) and of the 448² input (0.79 s) prefill almost identically. **The
  prefill root cause (corrected by the M1 diagnosis)**: the block convolutions already run int8
  weights with int8 activations and float32 accumulation (`linearDesc`'s `w8` path) — the gap is
  not an fp16 compute tier; a C++ micro-bench shows the weight streaming already at the DDR limit
  of 20 GB/s (M≤16 has no fixed submission cost, M=64 reaches 1.7–2.0 TOPS) while M=230 collapses
  to 3.9 GB/s. A `Timing` breakdown of the same 230-token prefill (0.79 s) gives conv ~210 ms +
  attention ~180 ms + io ~360 ms; 91% of the io is CPU-side NEON compute (de/quantization and the
  fused norms/SiLU/rotations — get→put were already fused into one pass on the w8 fast paths),
  while cache maintenance (new field `io_sync_ms`) is only 9%; the largest segment is the FFN's
  SwiGLU (dominated by the gather access of the NPU int32 accumulator layout `[c/4][M][4]`).
  New fields `io_in_ms` / `io_out_ms` / `io_ffn_ms` / `io_down_ms` plus the FFN sub-timings make
  this reproducible; a cheaper degree-4 exponential in `vsiluq` / `vsigmoidq` (`vexpq16`,
  relative error 4e-5) was measured and rejected — accumulated over ~50 layers it flips the
  argmax of coordinate tokens, drifting 89/130 COCO benchmark responses (up to 5.1% on a
  point), so it was reverted to keep the output identical to the baseline. A 14-config sweep of the
  load options (`prefill_chunk` 32/64/76/115/128/230/256 × `overlap` × `npu_attention` × `threads`)
  found the defaults already optimal: `prefill_chunk=64` with `overlap` on gives 0.79 s, larger
  chunks only shrink the NPU time while growing the serial CPU share, `overlap` off costs 7%,
  `npu_attention` off is slower, more threads change nothing. Closing the prefill gap needs
  in-NPU rescale chains (narrow conv outputs, chained int8) and large-M convolution scheduling
  aligned with the vendor runtime, not a configuration change or a lower resolution.
  Loading `w8` takes about 17.5 s; peak
  memory VmHWM 5.09 GB, VmRSS 4.0 GB. On an 8 GB RK3588 board (with ~1.3 GB of resident
  rtsp/webserver services) about 3.2 GB is available after loading and ~1.0 GB remains during
  one image; **run `echo 3 > /proc/sys/vm/drop_caches` first**, otherwise only ~1.2 GB is left
  after loading and the first image is OOM-killed. `--address-space-split` is not needed on `.4`.
  On `.14` (kernel 6.1) the three engines coexisting in one process fail to allocate 32–64 MB of
  contiguous NPU DMA (`rknpu_gem_get_pages: dma map ... fail`); `address_space_split=2` fixes it,
  and the board test fixture accepts `RCDL_LLM_ADDRESS_SPACE_SPLIT=2`.
  `tests/test_llm_wevisone_board.py` (5 tests, 2 of them mask decoding) and
  `tests/test_llm_wevisone.py` pass on `.4` (27 passed / 1 skipped) and on `.14` with
  `address_space_split=2` (26 passed / 2 skipped) with `RCDL_LLM_WEVISONE` and
  `RCDL_WEVISONE_TOKENIZER` pointing at the converted directory; the
  11-task matrix above was run on both RK3588 boards (`.4`, `.14`), while the benchmark and
  fp16 measurements are from `.4` only; `.14` now carries the premerge vision tower and mask
  decoder and passes the board mask tests.
- **`fp16` does not run on an 8 GB RK3588 board.** The `fp16` decoder's `weights.safetensors` is
  4.07 GB: loading it (27 s) succeeds, but the first convolution fails with `RCDL npu: allocate
  6291456 bytes of NPU memory (4083 MB in 502 buffers held already): Bad address (errno 14)` —
  one NPU address space is 4 GB. With `--address-space-split 8` loading works (35 s) but
  inference is OOM-killed by the kernel (`shmem-rss 4.5 GB`; 8 GB of RAM cannot hold two address
  spaces). Measured on the 8 GB V15B (`.4`) only; `w8` is the usable tier on these boards.
- **`w8` is the default**; `fp16` does not fit on 8 GB boards (see above); `w4` is experimental
  (decode −36%, 130 items 1.35×, but several tasks are below w8 accuracy; only 5 tasks were
  checked and masks were not, and only the power-of-two hidden 2B is covered, not 4B). The
  W4 weights must be calibrated and exported on the host with `rcdl.llm.w4_export`; the converter
  itself does not run GPTQ calibration.
- **One image per call**, no video.
- **The licence:** Apache-2.0, as the checkpoint repository's `LICENSE` states.

## Troubleshooting

**`ImportError: rcdl.llm needs the tokenizers package`**: run `conda install -c conda-forge
tokenizers` (or `pip install tokenizers`). For images, `pillow` is needed too.

**`RCDL npu: no rknpu DRM node found under /dev/dri`**: one of two things is wrong.

- The NPU driver is not loaded: `ls /dev/dri` shows no `renderD*` node.
- Your user cannot open the node. Check with `ls -l /dev/dri/renderD*`, then add your user to its
  group: `sudo usermod -aG video,render $USER`, then log out and back in. See
  [INSTALL.md](INSTALL.md#permissions).

**`ValueError: prompt (…) + max_new_tokens (…) exceed the context (…)`**: the conversation
has outgrown the context. Drop old turns, lower `max_new_tokens`, or load the model with a larger
`max_context` (see [The context](#the-context)). The server answers such a request with a 400.

**A reply stops in the middle of a sentence**: it reached `max_new_tokens` (256 by default in
Python; on the server, 512 when `max_tokens` is not given). Raise the limit.

**A thinking reply has an empty `content`**: the limit cut it off while the model was still
reasoning. See [Thinking](#thinking).

**Replies repeat themselves**: greedy replies from a small model can loop. Sample with Qwen's
settings, which include a `presence_penalty` (see [Sampling](#sampling)).

**Slower than the numbers here**:

- Another program may be using the NPU: see [sharing the NPU](#sharing-the-npu-with-vision-models).
- The first load reads 950 MB from disk; later loads take about 1 s.
- Check the board, model, clock settings and prompt length listed for each test.

**The model gets facts wrong**: these are small models, the 0.8B most of all. They are fluent,
but they can be confidently wrong about facts, names and numbers. Check what matters, or give the
model the facts in the prompt; the 2B knows more ([which model](#which-model)).

## How it works

Every linear layer runs on the NPU, on all three cores:

- the projections into and out of each Gated DeltaNet and attention layer;
- the MLP;
- the vocabulary head.

The CPU does the rest in float32 on its four big cores:

- the norms and the residual stream;
- the Gated DeltaNet's causal convolution and its recurrent state;
- attention over a float16 key / value cache;
- the SwiGLU product.

A prompt is fed in blocks of tokens (64 by default), so the NPU reads each layer's weights once
per block. Decoding reads all of them once per token.

**Attention over a long context.** Once a prompt block's context reaches 1024 tokens, the two
matrix products of its attention move to the NPU, in float16: the scores, queries times keys, and
the values weighted by the softmax's numerators. The CPU still masks the scores, takes their
softmax and adds up the parts. The NPU reads the keys and values from a copy of the cache in its
own layout, brought up to date when a block needs it. Decoding stays on the CPU, a token's
attention being small.

**Two blocks in flight.** A prompt of more than one block runs two blocks at once, a layer apart:
while the NPU computes one block's linear layers, the CPU computes the other's recurrences,
attention and norms. Block b's layer l waits for block b−1's layer l, which wrote the recurrent
states and the caches it reads, so every block computes exactly what it would alone: the same
bits. `overlap=False` feeds one block at a time. On a 32K-token window this changes the perplexity by 0.001% in `fp16`
(see [Accuracy](#accuracy)); `npu_attention=False` keeps it all on the CPU.

There are two precisions:

| | weights | activations into the NPU | weights read per token |
|---|---|---|---:|
| `fp16` | float16 | float16 | 1.50 GB |
| `w8` | int8, one scale per output channel | int8, one scale per token, computed on the CPU | 0.75 GB |

`w8` also rotates values with Hadamard transforms. It rotates the residual stream, and on the CPU
it rotates the inputs of three layers: the Gated DeltaNet's and attention's output projections
and the MLP's down projection.

- Where they can be, the rotations are folded into the weights.
- They cost no extra weight bytes.
- They remove most of what int8 activations would otherwise lose (see [Accuracy](#accuracy)).

The NPU computes the int8 products exactly and hands the integer sums back as float32. The CPU
then multiplies them by the token's and the channel's scales.

**Speculative decoding.** Qwen3.5 has a multi-token-prediction (MTP) layer. From a position's
hidden state and the token after it, the layer drafts the token after that. RCDL decodes with it
by default. Each step:

1. drafts one token;
2. runs the current token and the draft through the model together (two rows read the weights
   only once, as one row does);
3. takes the draft if the model's own choice for that position is the draft.

So a step yields one or two tokens, and they are exactly the tokens that decoding a token at a
time gives:

- **Greedy:** the same tokens. The tests check this token by token.
- **Sampled:** the same distribution. Every token is drawn from the model's own logits; the draft
  only decides how many tokens one step yields.

A rejected draft is undone without copying. The Gated DeltaNet keeps two copies of its state,
and the step writes the first token's state to the spare one.

The draft's logits come from the vocabulary head, which a draft would otherwise read in full
(254 MB in `w8`). A draft vocabulary limits the draft to the 65536 tokens the model actually uses
(`draft_vocab.txt`, named in `model.json`), which cuts that cost to a fraction. A token outside
the draft vocabulary is never drafted, and the output is the same either way.
`load(..., speculative=False)` decodes a token at a time.

## Making the model yourself

You only need this section to make the model directory yourself. Downloading it gives the same
files.

**Converting.** A model is a directory made from the Hugging Face checkpoint as published
(`config.json`, `*.safetensors`, `tokenizer.json` and `tokenizer_config.json`):

```bash
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-w8 --precision w8
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-fp16 --precision fp16
```

- **Where it runs:** the converter needs only numpy, so it also runs on a machine without RCDL:
  `python path/to/rcdl/llm/convert.py SRC DST --precision w8`.
- **How long:** about 3 minutes on the board for `w8`, and 1 minute for `fp16`. The 2B takes about
  6 minutes and 6.6 GB of memory at its peak (`python -m rcdl.llm.convert Qwen3.5-2B qwen3.5-2b-w8
  --precision w8`); the same files come out on the board and on a PC.
- **What it writes:**
  - `model.json`: the architecture, the sizes, the precision and the files' SHA-256;
  - `weights.safetensors`: the weights in the engine's layout, read in place when the model loads;
  - the two tokenizer files.
- **Options:** `--no-rotate` makes a `w8` model without the rotations, for comparison (it loses
  more; see [Accuracy](#accuracy)). `--seed` picks the rotations' random signs.
- **Architectures:** the converter reads the Hugging Face `config.json` architecture and accepts
  Qwen3.5 (hybrid and dense Qwen3), LFM3 / LFM3-VL, d1, PaddleOCR-VL's ERNIE-4.5,
  `LlamaForCausalLM` (MiniCPM5), `NanbeigeForCausalLM` (looped layers, `num_loops`),
  `Spark2_5ForCausalLM` (sliding/full attention, partial RoPE, head gates, GELU) and
  `JevForAudioDecision` (Qwen-Audio-3.1-Jev-Tiny: a Qwen3.5 text model plus the audio encoder,
  adaptor and decision heads written to `audio.safetensors`).

**The draft vocabulary:**

```bash
python -m rcdl.llm.draft_vocab qwen3.5-0.8b-w8      # about 20 minutes on the board (the 2B: 50)
```

It counts the tokens in the model's own replies to built-in prompts, in Chinese and English (add
your own text with `--text FILE`). It keeps the 65536 most common and fills up with the lowest ids.

**The vision encoder.** Qwen3.5-0.8B's vision tower is a 12-layer vision transformer (768 wide);
Qwen3.5-2B's is 24 layers (1,024 wide, projecting to 2,048). StartLux-Decision's 0.8B / 2B / 4B
folders each carry their own tower of the same architecture (2B's is identical to Qwen3.5-2B's;
0.8B's differs in its position table and merger; 4B's projects to 2,560). They run on the NPU in
float16.

- **How images become input.** Images are resized the way Hugging Face's image processor for this
  model resizes them: the sides become a multiple of 32, and the image keeps its aspect ratio.
  Each image is cut into 16 x 16 patches, and every 2 x 2 patches become one row of the language
  model's input: 144 rows for a square or 16:9 photo, 130 for a 4:3 one at 576 patches.
- **Compiled sizes.** An encoder is compiled once, for a fixed patch budget: 576 patches (at most
  144 rows, 147,456 pixels) for the 0.8B's; 2,048 patches (at most 512 rows, 524,288 pixels) for
  the 2B's and the StartLux-Decision folders'. A smaller image is padded, and the padding is masked
  out of the attention, so it changes nothing. `model.json`'s `vision` block records the budget
  (`patches`, `min_pixels`, `max_pixels`); a larger image is scaled down to fit.
- **What making it takes:** a PC with torch and transformers with Qwen3.5's classes (5.8) for the
  export (only the tower's `model.visual.*` weights are read, so the 2B and 4B take
  about 6 GB of memory), then this repository's NPU compiler.

```bash
python -m rcdl.llm.vision export Qwen3.5-0.8B out/                 # vision_576.onnx, .npz, _sample.npz
python -m rcdl.llm.vision export Qwen3.5-2B out2/ --patches 2048   # vision_2048.* (StartLux checkpoints the same way)
PYTHONPATH=scripts python -m rnpu out/vision_576.onnx out/vision_576.rnpu --precision fp16 \
    --sample out/vision_576_sample.npz
PYTHONPATH=scripts python -m rnpu out2/vision_2048.onnx out2/vision_2048.rnpu --precision fp16 \
    --sample out2/vision_2048_sample.npz
python -m rcdl.llm.vision attach qwen3.5-0.8b-w8 out/vision_576.rnpu
python -m rcdl.llm.vision attach qwen3.5-2b-w8 out2/vision_2048.rnpu
python -m rcdl.llm.vision attach startlux-decision-v1.1-0.8b-instant-w8 out3/vision_2048.rnpu  # exported from its checkpoint
```

- **`--sample`:** the compiler sets its float16 ranges from it. Without it, the encoder's rows
  lose precision: a cosine of 0.993 against float32, instead of 0.9995.
- **`attach`:** it copies the encoder and its tables (the `.npz`: the position table and the
  rotary frequencies) into the model directory and records them in `model.json`. The model must
  have been converted by this version, whose `model.json` describes the multimodal rotary
  positions.
- **Time per image:** 277 ms on the NPU (pinned clocks), plus about 25 ms on the CPU. The CPU
  resizes the image, and computes the position tables for a size it has not seen before.
- **No int8 encoder:**
  - Compiled the usual way, its rows come out wrong: a cosine of 0.1 to 0.4.
  - It would save at most a fifth of the time. Most of the encoder's time goes to its hand-offs
    between the CPU and the NPU, not to its matrix products.

### Qwen3-VL

Use a matching `Qwen3VLForConditionalGeneration` checkpoint for the language model
and vision tower. Convert the text weights with `rcdl.llm.convert`, then follow the
vision export, compilation and attachment steps above with the same checkpoint.
The 576-patch export produces `embeds` followed by one output per DeepStack layer.
Keep the `.rnpu` and `.npz` together. Rebuild both if you change the tower or patch budget.

The resulting directory uses model format 3. Use a build with Qwen3-VL support for
both the Python package and native library. With a converted model, try
`rcdl-cli -m MODEL_DIR --image data/images/bird.jpg --image data/images/bus.jpg -p "Name the main object in each image, in order."`

The experimental W4 path needs an independently calibrated GPTQ export using the
converter's matching rotation and scales. It runs on RK3588. Use W8 on RK3576.
The converter does not create a GPTQ export from the original checkpoint.

## Accuracy

These are measured against Hugging Face transformers' Qwen3.5-0.8B in float32, on the same token
ids. The test text is WikiText-2's test split, in 32 windows of 512 tokens. In each window, the
logits at positions 256 to 510 score the tokens after them, which gives 8160 targets. "Top-1" is
how often the model's most likely next token agrees with the float32 model's.

| | perplexity | vs float32 | top-1 |
|---|---:|---:|---:|
| Hugging Face, float32 | 15.2279 | | |
| RCDL `fp16` | 15.2280 | +0.001% | 99.8% |
| RCDL `w8` | 15.2626 | +0.23% | 97.6% |
| RCDL `w8 --no-rotate` | 15.5085 | +1.84% | 93.6% |
| rkllm 1.3.1 W8A8 (its body with a float32 head)¹ | 15.6756 | +2.94% | |

¹ rkllm returns the logits of the last position only. Its perplexity was therefore scored from
the last hidden states, which it can return for every position, through the checkpoint's float32
head. Its full number, with its own int8 head, would be higher, not lower.

In this near-lossless range, the perplexity moves by a few tenths of a percent with details that
make a model neither better nor worse, such as the rotations' random signs or the order of a sum.
The top-1 agreement is the steadier measure. RCDL 0.4.0 measured 15.2480 (+0.13%) for `w8`: a
faster exponential and a reordered sum on the CPU moved it by a tenth of a percent here and the
other way on the long windows below (+0.11% to +0.07%), while `fp16`, which has no int8
activations to round, stayed within 0.001%.

On long text, both precisions stay close to float32 and do not drift with position:

- 2 windows of 32,768 tokens: `w8` +0.07% against float32, with a top-1 agreement of 97.7%. Each
  4,096-token stretch is within −0.07% to +0.24%, with no trend along the window.
- The first of those windows in `fp16`: +0.001% against float32.

Over 8 chat prompts of 128 tokens:

- **`fp16`:** its greedy tokens left float32's only at near ties, where float32's two most likely
  tokens were less than 0.007 apart.
- **`w8`:** its replies are fluent and its arithmetic is right. They part from float32's after a
  few to a few dozen tokens, mostly at near ties.

Multiple choice (0-shot; the answer is the option letter with the largest logit), on 500
questions each from MMLU (test) and C-Eval (validation):

| | MMLU | C-Eval |
|---|---:|---:|
| Hugging Face, float32 | 43.4% | 51.6% |
| RCDL `fp16` | 43.2% | 51.8% |
| RCDL `w8` | 43.2% | 51.4% |
| rkllm 1.3.1 W8A8 (its body with a float32 head)¹ | 39.0% | 47.6% |

With 500 questions, one standard error is about 2.2 points. RCDL 0.4.0 scored 45.0% / 51.2% with
`w8` and 43.0% / 52.0% with `fp16`: the same reordering as above, within a standard error. Earlier
versions of this page gave 43.2% / 50.6% for `w8` and 43.8% / 51.6% for `fp16`: the command-line tool
that scored them fed 16 of these prompts (66, 194 or 322 tokens long) wrongly, a bug since fixed.

**Images.** On five photos, the model was compared with Hugging Face's float32 model given the
same pixels. The photos were square, 16:9, 3:4, 5:4, and a small one enlarged.

- The prompt's token ids and rotary positions are the same.
- The encoder's rows have a mean cosine similarity of 0.9995 to 0.9997 with float32's.
- With `fp16`, the greedy descriptions are the same token for token for 64 tokens on three of
  the photos. On the other two they part where float32's top two logits are 0.006 and 0.021 apart.

**Qwen3.5-2B** (`w8`), against its own float32 model the same way:

- perplexity 10.6652 against 10.6327 (+0.31%), with a top-1 agreement of 97.8%;
- 2 windows of 32,768 tokens: +0.26%, with a top-1 agreement of 98.0%; each 4,096-token stretch is within
  +0.04% to +0.71%, the largest at the windows' start, so it does not get worse along the window;
- MMLU 57.6% and C-Eval 61.0% (float32: 57.8% and 61.0%), with the same answer as float32 on 97.0%
  and 95.4% of the questions;
- speculative and plain greedy give the same tokens on the 8 chat prompts;
- tool calls: see [Which model](#which-model).

**Paths and boards.** Feeding a prompt in blocks and feeding it a token at a time give
bit-identical results, in `fp16` and in `w8`, within 1024 tokens of context. Past that, a block's
attention runs on the NPU in float16 while a token at a time stays on the CPU: they agree within
float16's rounding (on a 1500-token prompt in the tests, the same next token and logits within
0.5 of each other). Two blocks in flight and one at a time give bit-identical results. The two
boards the engine was tested on, an RK3588S and an RK3588, give bit-identical perplexity targets.

## Speed

**Qwen3.5 W8 on RCDL 0.14.0.** The following tests used one RK3588S with all three
NPU cores, four worker threads and 64-token prefill blocks. Rates are in tokens/s,
excluding model loading.

- **Pinned clocks** used a 1 GHz NPU, 2,112 MHz DDR and the CPU's `performance` governor.
- **Default clocks** used the board's governors, including `schedutil` for the CPU.

**Fixed-length inputs.** `llm_run bench` read a fixed sequence of token IDs and generated
64 tokens, one per step. Each run started with an empty context. For each input length,
the table gives the median decode rate and the input length divided by the median prefill
time over three runs after one warm-up. Context capacity was 1,024 tokens for the two
shorter prompts and 2,304 for the longest.

| Model | Clocks | Decode after 64 / 512 / 2,048 tokens | Prefill of 64 / 512 / 2,048 tokens |
|---|---|---:|---:|
| 0.8B | Pinned | 29.4 / 28.9 / 28.0 | 563 / 625 / 597 |
| 0.8B | Default | 29.3 / 28.9 / 28.3 | 572 / 629 / 597 |
| 2B | Pinned | 14.1 / 14.0 / 13.8 | 379 / 435 / 420 |
| 2B | Default | 12.5 / 12.3 / 12.2 | 352 / 432 / 425 |

For longer prompts, see [the 0.8B](#the-context) and [the 2B](#which-model).

**Chat.** Each of eight prompts (24–323 tokens) was run once per mode with
128 tokens of greedy output (`--suppress 248044`). The table gives arithmetic means
over the eight prompts for decode speed and draft acceptance. The first token comes from prefill.
Speculative decoding used the draft vocabulary and returned the same tokens as
ordinary decoding on every prompt in this test.

| Model | Clocks | One token per step | Speculative | Drafts accepted |
|---|---|---:|---:|---:|
| 0.8B | Pinned | 29.0 | **39.2** | 65.6% |
| 0.8B | Default | 28.9 | **37.0** | 65.6% |
| 2B | Pinned | 14.0 | **20.4** | 70.2% |
| 2B | Default | 12.4 | **17.4** | 70.2% |

**Weight traffic.** For a 512-token prompt at pinned clocks, ordinary decoding read
751.9 MB of weights per step on the 0.8B and 1,881.3 MB on the 2B. Multiplying by the
decode rates gives effective weight bandwidths of 21.7 and 26.3 GB/s respectively.
A successful speculative step can produce two output tokens from a single read.

**Prefill breakdown.** The 0.8B processed 8,192 input tokens at default clocks in
17.54 s with `--no-overlap` and 16.14 s with the default overlap between blocks.
Each time is the median of three fresh processes. The breakdown below uses the
prefill-only run with overlap disabled. Each stage has its own median.

| Stage | Time |
|---|---:|
| NPU linear layers and long-context attention matrix products | 5.37 s |
| Gated DeltaNet recurrence on the CPU | 5.33 s |
| Preparing NPU inputs and handling outputs on the CPU | 4.18 s |
| Remaining attention work on the CPU, including masks and softmax | 2.65 s |

**Earlier comparisons.** These measurements used different inputs or model formats
and were not repeated for 0.14.0. The RCDL runs used Qwen3.5-0.8B.

| Earlier test | Prompt lengths | Decode (tokens/s) | Prefill (tokens/s) |
|---|---:|---:|---:|
| RCDL `fp16`, pinned | 64 / 512 / 2,048 | 17.4 / 16.8 / 16.9 | 415 / 466 / 446 |
| RCDL `w8`, speculative WikiText continuation, pinned | 512 / 2,048 | 42.7 / 34.1 | — |
| rkllm 1.3.1 W8A8, pinned | 39 / 266 / 746 | 23.4 / 23.3 / 22.2 | 137 / 178 / 200 |
| rkllm 1.3.1 W8A8, default | 39 / 266 / 746 | 12.4 / 12.9 / 13.2 | 105 / 150 / 168 |

rkllm supplied its own timings. Draft acceptance on the two WikiText continuations was
94% and 83%. An earlier chat test without a draft vocabulary reached 34.3 tokens/s.

**Loading and memory.** Earlier tests with cached files took about 1 s to load the
0.8B `w8`, 2 s for its `fp16` version and 2 s for the 2B `w8`. The weights account
for about 0.75, 1.5 and 1.9 GB respectively. The KV cache and working buffers use
additional memory. Earlier RK3576 load times for the two `w8` models were 1.5 and 3.3 s.

### On an RK3576

The same model directories load on an RK3576, on its two NPU cores or on one. Tokens per second
on one board (kernel 6.1.141, 16 GB), 64 tokens after a prompt of 512, with the NPU at 950 MHz,
the DDR at 2736 MHz and the CPU governor `performance`. The table gives the median of three runs after one warm-up on RCDL 0.14.0.

| `w8` | decode | prompt |
|---|---:|---:|
| Qwen3.5-0.8B + speculative, with the draft vocabulary | **26.2** | 243 |
| Qwen3.5-0.8B | 17.6 | 251 |
| Qwen3.5-2B | 8.3 | 192 |
| LFM3-1.7B | 9.2 | 243 |
| PaddleOCR-VL-1.8's decoder | 35.2 | 455 |

- **The results are the RK3588's:** after prompts of 100 and 1500 tokens the logits of Qwen3.5-0.8B
  and 2B, LFM3-1.7B, LFM3-VL-2B, d1-2B and PaddleOCR-VL-1.8 are equal to the bit. Replies about an
  image can differ in wording: the vision encoders' float16 results are not bit-identical on the two
  chips.
- **Decoding** has about 60% of the RK3588S's speed: the memory delivers less.
- **Prompts** are read at about 40% of its speed. The NPU's part takes 1.7 times as long, but most
  of the time is the CPU's: the Gated DeltaNet's recurrence and the copies to and from the NPU, on
  A72 cores.

## Limits

- **The chip:** RK3588 / RK3588S and [RK3576](#on-an-rk3576).
- **The models:** Qwen3.5-0.8B and Qwen3.5-2B, and LiquidAI's ([above](#liquidais-lfm3-models-and-d1)).
  The ready-made 2B download is text-only; its vision encoder can be attached ([above](#making-the-model-yourself)).
- **Images:** up to the vision encoder's patch budget: 147,456 pixels for the 0.8B's 576 patches,
  524,288 for the 2,048-patch encoders (2B and StartLux-Decision); larger ones are scaled down.
  There is no video.
- **Long prompts:** the CPU limits them: the Gated DeltaNet's recurrence and the attention's
  softmax run there for every token (see [The context](#the-context)).
- **Requests:** up to four generating together (`--sequences`).

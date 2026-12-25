---
license: apache-2.0
library_name: rcdl
base_model:
- Qwen/Qwen3.5-0.8B
- Qwen/Qwen3.5-2B
pipeline_tag: image-text-to-text
language:
- zh
- en
tags:
- rnpu
- rockchip
- rk3588
- npu
- edge
- llm
- qwen3.5
- vision-language
- tool-calling
---

# Qwen3.5-0.8B and Qwen3.5-2B for RK3588: chat, tools and images on the NPU

Converted models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no transformers, no
conversion, no compiler run on your side. They run on the own NPU stack of
[**RCDL**](https://github.com/ruisv/rcdl), a C++17 / Python library for vision, speech and language
models on these boards. RCDL's engine drives the board's rknpu kernel driver directly, so librknnrt,
rkllm and rknn-toolkit2 are not needed
([how the stack works](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
[the language-model guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md)).
They need RCDL 0.10.0 or newer: a new environment gets tokenizers 1.0, and earlier releases
fail on text with it.

| directory | the model | download |
|---|---|---:|
| `qwen3.5-0.8b-w8/` | **Qwen3.5-0.8B**: chats, thinks, calls tools, reads images; the fast one | 0.95 GB |
| `qwen3.5-2b-w8/` | **Qwen3.5-2B**: chats, thinks, calls tools, text only; the one for tools and agents | 1.96 GB |

Qwen3.5 is a hybrid of Gated DeltaNet and gated-attention layers; the 2B is twice as wide as the
0.8B. In this build every linear layer runs on the NPU in int8 (weights per channel, activations
quantized per token as they come); the recurrences, the attention and the norms run on the CPU in
float32. The model's own multi-token-prediction layer drafts a second token at each step, which
the model checks, so replies come faster and are unchanged. The 0.8B's images keep their aspect
ratio and go through the checkpoint's vision encoder on the NPU (float16). The 2B's vision encoder
is not included yet: compiled in float16 it is not yet as accurate as the 0.8B's.

Upstream: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364`) and
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (revision `15852e8c`), Apache-2.0.

## Files

Each directory loads on its own.

| file | what it is | 0.8B | 2B |
|---|---|---:|---:|
| `model.json` | the architecture, sizes, quantization, chat dialect and every file's SHA-256 | < 0.1 MB | < 0.1 MB |
| `weights.safetensors` | the weights in the engine's layout: int8 with a scale per output channel, norms and recurrence parameters in float32 | 741.1 MB | 1857.5 MB |
| `tokenizer.json`, `tokenizer_config.json` | the checkpoint's tokenizer, unchanged | 12.2 MB | 12.2 MB |
| `draft_vocab.txt` | the 65536 tokens the draft step scores (the ones the model's replies use) | 0.4 MB | 0.4 MB |
| `vision_576.rnpu` | the vision encoder, float16, over 576 patches of 16 × 16 pixels | 197.9 MB | |
| `vision_576.npz` | its learned position table and rotary frequencies, resampled per image size on the CPU | 6.8 MB | |

Made from the checkpoints by `python -m rcdl.llm.convert ... --precision w8`,
`python -m rcdl.llm.draft_vocab` and, for the 0.8B, `python -m rcdl.llm.vision`
(export, compile, attach): the same files come out on any machine.

## Measured on RK3588S and RK3588

| | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---:|---:|
| reply speed, speculative (the default) | **38.2 tokens/s** (35.6 under the default governor) | **20.4 tokens/s** (17.0 under the default governor) |
| reply speed, a token at a time | 28.6 tokens/s | 14.0 tokens/s |
| prompt speed (512 tokens) | 540 tokens/s | 360 tokens/s |
| an image | 277 ms on the NPU, about 25 ms on the CPU | |
| perplexity, WikiText-2, against float32 | **+0.23%** (15.263 against 15.228); next-token agreement 97.6% | **+0.31%** (10.665 against 10.633); 97.8% |
| MMLU / C-Eval, 500 questions each, 0-shot | 43.2% / 51.4% (float32: 43.4% / 51.6%) | 57.6% / 61.0% (float32: 57.8% / 61.0%) |
| tool calls, BFCL v3, 1240 questions | 63.8% (float32: 64.7%) | **75.0%** (float32: 74.3%) |
| the right call among 100 tools (14,858 tokens of them) | 63 of 100 (float32: 58) | **71 of 100** (float32: 75) |
| images: the encoder's rows against float32 | mean cosine 0.9995 to 0.9997 over five photos of four shapes | |

For comparison, Rockchip's rkllm 1.3.1 (W8A8) with the 0.8B on the same board and clocks: 23.4
tokens/s, perplexity +2.94%, MMLU / C-Eval 39.0% / 47.6%.

Speeds on an RK3588S (BSP kernel 6.1.118, NPU driver 0.9.8) with the NPU at 1 GHz,
the memory at its top clock and the CPU governor `performance`. An RK3588 board
(kernel 6.1.141) gives the same tokens and the same perplexity to the last bit.
The perplexity is over 32 windows of 512 tokens (8160 targets) against Hugging
Face transformers' model in float32 on the same token ids.

**Tool calls.** BFCL v3 is the Berkeley Function-Calling Leaderboard's offline sets, scored by its
own checker: the function's name, every required argument, no unknown ones, each value among those
the answer accepts. Thinking off, greedy; float32 is Hugging Face transformers' model on the same
prompts, read by the same parser.

| BFCL v3 | 0.8B | 0.8B float32 | 2B | 2B float32 |
|---|---:|---:|---:|---:|
| simple (400) | 68.0% | 72.5% | 78.0% | 76.5% |
| multiple (200): one function among several | 69.0% | 70.0% | 85.5% | 86.5% |
| parallel (200): one function, several calls | 38.0% | 41.5% | 52.5% | 52.0% |
| parallel multiple (200): several functions, several calls | 56.5% | 55.5% | 75.5% | 74.5% |
| irrelevance (240): no function fits, none called | 80.0% | 74.2% | 79.6% | 78.8% |
| **all 1240** | **63.8%** | 64.7% | **75.0%** | 74.3% |

The long list: 100 of the simple questions, each asked with all 100 of their functions in one list,
through `rcdl.llm.serve`; given only its own function, the same questions go right 70 (0.8B) and 82
(2B) times. The server feeds the tools with the first request (about 49 s on the 2B) and continues from
there for each one after it (6.8 s on average). The 0.8B's `w8` answers in words where a call was
due more often than its float32 model, and calls where none fits less often; the 2B's scores as its
float32 model does.

## Use it

You need an RK3588, RK3588S or RK3576 (RCDL 0.12.0 or newer) board with a Rockchip BSP kernel's NPU driver (RKNPU 0.9.x), your
user in the `video` and `render` groups, and about 2.5 GB of free memory (the 2B: about 5 GB).

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10" tokenizers huggingface_hub pillow
conda activate rcdl
hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-0.8b-w8/*" --local-dir .
hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-2b-w8/*" --local-dir .     # the 2B
```

A conversation:

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")                 # about 1 s once its files are cached (rcdl 0.12)
messages = [{"role": "user", "content": "用两句话介绍一下长江。"}]
reply = m.chat_message(messages)                       # {"role": "assistant", "content": "..."}
print(reply["content"])
messages += [reply, {"role": "user", "content": "Now say it in English."}]
for piece in m.stream_chat(messages, max_new_tokens=512):   # streaming
    print(piece, end="", flush=True)
```

Images (a path, a PIL image or an RGB array; several per message work too), with the 0.8B:

```python
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "bus.jpg"},
    {"type": "text", "text": "Describe this image."}]}], max_new_tokens=256))
```

Tools, OpenAI-style: the calls come back parsed.

```python
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
reply = m.chat_message([{"role": "user", "content": "What's the weather like in Beijing?"}], tools=tools)
print(reply["tool_calls"])    # [{"id": ..., "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Beijing\"}"}}]
```

The 2B loads, chats and calls tools the same way: `rcdl.llm.load("qwen3.5-2b-w8")` (about 2 s once cached).

**Sampling.** Replies are greedy unless you ask for sampling. Qwen's settings for these models:

| | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| text, without thinking | 1.0 | 1.0 | 20 | 2.0 |
| images, without thinking | 0.7 | 0.8 | 20 | 1.5 |
| with thinking | 1.0 | 0.95 | 20 | 1.5 |

Pass them to `chat`, `chat_message` or `stream_chat`, or in a server request. Also available:
`min_p`, `frequency_penalty`, `repetition_penalty`, `logit_bias` and `seed`.

**Thinking** (`enable_thinking=True`): the model reasons first, and `chat_message` returns the
reasoning in `reasoning_content`. The reasoning runs to thousands of tokens, so give it a large
`max_new_tokens` and a context to match: `rcdl.llm.load(..., max_context=16384)`.

**An OpenAI-compatible server** (chat completions, streaming, tool calls, thinking, images as
data: URLs):

```bash
python -m rcdl.llm.serve qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://BOARD_IP:8000/v1", api_key="change-me")
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", max_tokens=256,
                                   messages=[{"role": "user", "content": "Write a haiku about autumn."}])
print(r.choices[0].message.content)
```

For an agent, serve the 2B with a context that holds its tools and the conversation. The tools
are fed with the first request; later requests with the same tools continue from there:

```bash
python -m rcdl.llm.serve qwen3.5-2b-w8 --host 0.0.0.0 --port 8000 --api-key change-me --max-context 32768
```

Everything else is in [the language-model guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md):
every parameter, curl examples, running the server as a service, and troubleshooting.

## What to know before deploying

**The context.** The engine holds one context of `max_context` tokens: 8192 by default, set
when the model loads. A later turn of the same conversation, or a new conversation with the same
system prompt and tools, feeds only the new tokens.

A longer context is just as accurate (two windows of 32,768 tokens: the 0.8B +0.07% perplexity
against float32, top-1 agreement 97.7%; the 2B +0.26%, 98.0%), but a long prompt still takes a while to feed
on this board: the CPU computes the Gated DeltaNet's recurrence and the attention's softmax for
every token. Fed in one go (RK3588S, the board's default governors), with decoding a token at a
time after it:

| prompt | 0.8B: before the reply starts | decoding after it | 2B: before the reply starts | decoding after it |
|---|---:|---:|---:|---:|
| 4,096 tokens | 8.8 s | 26.5 tokens/s | 12 s | 11.7 tokens/s |
| 8,192 tokens | 18 s | 23.7 tokens/s | 25 s | 11.1 tokens/s |
| 16,384 tokens | 42 s | 21.2 tokens/s | 55 s | 10.0 tokens/s |
| 32,768 tokens | 1.8 min | 16.4 tokens/s | 2.2 min | 8.4 tokens/s |

A conversation does not pay this, since each turn feeds only its new tokens. A thinking reply
runs from 1,000 to 9,500 tokens, so load the model with `max_context=16384` for thinking.

**One conversation at a time.** The server queues requests (`--sequences` lets up to four
generate together).

**Thinking is off by default.** `enable_thinking=True` lets the model reason first, as Qwen3.5
does; the reply then takes longer.

**Sharing the NPU.** Next to a vision model running on the same cores, each of the language
model's many short NPU jobs waits behind the vision model's. Give it a core of its own,
`rcdl.llm.load(..., npu_core=0)`, and run the vision model on cores 1 and 2.

**Small models.** They are fluent, but they can be confidently wrong about facts, names and
numbers, the 0.8B most of all. They also call tools readily: say in the system prompt when to use
them (the guide has an example), and check a call before you act on it.

## Licence

**Apache-2.0**, as Qwen3.5-0.8B and Qwen3.5-2B: these are their weights, converted (int8,
rearranged for the engine) by RCDL; the 0.8B's vision encoder is its vision tower, compiled. The
tokenizer files are the checkpoints'.

**RCDL itself is Apache-2.0** and loads any converted model; how these files were
made is in its
[`docs/LLM.md`](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md).

## 中文说明

这是 Qwen3.5-0.8B 和 Qwen3.5-2B 面向**瑞芯微 RK3588 / RK3588S** NPU 的转换模型，下载即可加载：不需要
transformers，不用自己转换，也不用跑编译器。它们运行在 [RCDL](https://github.com/ruisv/rcdl)
的自研 NPU 栈上：RCDL 的引擎直接驱动板子上的 rknpu 内核驱动，不需要 librknnrt、rkllm，也不需要
rknn-toolkit2（[自研栈介绍](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)、
[大模型说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md)）。需要 RCDL 0.10.0 或更新版本：新建的环境会装上 tokenizers 1.0，更早的版本用它处理文字会出错。

| 目录 | 模型 | 下载 |
|---|---|---:|
| `qwen3.5-0.8b-w8/` | **Qwen3.5-0.8B**：对话、思考、工具调用、看图；速度快 | 0.95 GB |
| `qwen3.5-2b-w8/` | **Qwen3.5-2B**：对话、思考、工具调用，只有文字；工具调用和 agent 用它 | 1.96 GB |

Qwen3.5 由 Gated DeltaNet 层和门控注意力层混合而成；2B 比 0.8B 宽一倍。这个构建里所有线性层在 NPU 上以 int8 运行
（权重按通道量化，激活按 token 动态量化）；递推、注意力和 norm 在 CPU 上以 float32 运行。模型自带的多 token 预测层每步多起草一个
token、由模型验证，所以回复更快且内容不变。0.8B 的图像保持宽高比，经 checkpoint 自带的视觉编码器在 NPU 上（float16）处理。2B 的
视觉编码器暂不提供：以 float16 编译后精度还达不到 0.8B 的水平。上游是 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
（revision `2fc06364`）和 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)（revision `15852e8c`），Apache-2.0。

### 文件

每个目录都可以单独加载。

| 文件 | 内容 | 0.8B | 2B |
|---|---|---:|---:|
| `model.json` | 结构、尺寸、量化方式、对话格式，以及每个文件的 SHA-256 | < 0.1 MB | < 0.1 MB |
| `weights.safetensors` | 引擎布局的权重：int8，每个输出通道一个 scale；norm 与递推参数为 float32 | 741.1 MB | 1857.5 MB |
| `tokenizer.json`、`tokenizer_config.json` | checkpoint 的分词器，未改动 | 12.2 MB | 12.2 MB |
| `draft_vocab.txt` | 起草时打分的 65536 个 token（模型回复里用到的那些） | 0.4 MB | 0.4 MB |
| `vision_576.rnpu` | 视觉编码器，float16，576 个 16 × 16 像素的 patch | 197.9 MB | |
| `vision_576.npz` | 它的位置表与旋转频率，按每张图的尺寸在 CPU 上重采样 | 6.8 MB | |

由 `python -m rcdl.llm.convert ... --precision w8`、`python -m rcdl.llm.draft_vocab`，以及（0.8B）
`python -m rcdl.llm.vision`（导出、编译、attach）从 checkpoint 生成；在任何机器上生成的文件都相同。

### 实测

- 回复速度：0.8B 投机解码（默认）**38.2 token/s**（默认调频下 35.6），逐 token 28.6 token/s，prompt 512 个 token 时 540 token/s，
  一张图在 NPU 上 277 ms、CPU 约 25 ms；2B 投机解码 **20.4 token/s**（默认调频下 17.0），逐 token 14.0 token/s，prompt 512 个 token 时 360 token/s。
- 精度：WikiText-2 困惑度比 float32 高 0.8B **0.23%**（15.263 对 15.228，下一个 token 一致 97.6%）、2B **0.31%**（10.665 对 10.633，97.8%）；
  MMLU / C-Eval（各 500 题，0-shot）0.8B 43.2% / 51.4%（float32 为 43.4% / 51.6%），2B 57.6% / 61.0%（float32 为 57.8% / 61.0%）；
  0.8B 的图像编码器输出与 float32 的平均余弦相似度 0.9995–0.9997（四种形状的五张照片）。
- 工具调用：BFCL v3（伯克利函数调用榜的离线题集，1240 题，按它自己的判分器）0.8B 63.8%（float32 64.7%），**2B 75.0%**（float32 74.3%）；
  100 道题共用一份含 100 个函数（14,858 个 token）的工具表、经 `rcdl.llm.serve` 发送时，0.8B 调对 63 次（float32 58），**2B 71 次**
  （float32 75）；同样的题只给自己那个函数时，两者答对 70 和 82 次。服务随第一个请求喂入工具定义（2B 上约 49 秒），之后每个请求从那里接着算
  （平均 6.8 秒）。0.8B 的 `w8` 比它的 float32 模型更常在该调用时用文字回答，在没有合适函数时也更少乱调用；2B 的 `w8` 与 float32 得分相当。
- 对比：同板同频率下瑞芯微的 rkllm 1.3.1（W8A8）跑 0.8B 为 23.4 token/s，困惑度 +2.94%，MMLU / C-Eval 39.0% / 47.6%。
- 测量条件：RK3588S（BSP 内核 6.1.118，NPU 驱动 0.9.8），NPU 固定 1 GHz、内存最高频率、CPU 调频
  `performance`。RK3588 板（内核 6.1.141）给出的 token 和困惑度逐位相同。

### 用法

需要一块 RK3588、RK3588S 或 RK3576（RCDL 0.12.0 或更新版本）板子，带瑞芯微 BSP 内核的 NPU 驱动（RKNPU 0.9.x），当前用户在 `video` 和 `render` 组里，约 2.5 GB 空闲内存（2B 约 5 GB）。

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10" tokenizers huggingface_hub pillow
conda activate rcdl
export HF_ENDPOINT=https://hf-mirror.com      # 国内网络
hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-0.8b-w8/*" --local-dir .
hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-2b-w8/*" --local-dir .     # 2B
```

多轮对话、流式输出：

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")                 # 文件已缓存时约 1 秒（rcdl 0.12）
messages = [{"role": "user", "content": "用两句话介绍一下长江。"}]
reply = m.chat_message(messages)                       # {"role": "assistant", "content": "..."}
print(reply["content"])
messages += [reply, {"role": "user", "content": "再介绍一下黄河。"}]
for piece in m.stream_chat(messages, max_new_tokens=512):
    print(piece, end="", flush=True)
```

看图（0.8B；路径、PIL 图像或 RGB 数组；一条消息里也可以放多张）：

```python
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "bus.jpg"},
    {"type": "text", "text": "描述这张图片。"}]}], max_new_tokens=256))
```

工具调用（OpenAI 格式，调用会解析好返回）：

```python
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询一个城市当前的天气",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
reply = m.chat_message([{"role": "user", "content": "北京现在天气怎么样？"}], tools=tools)
print(reply["tool_calls"])
```

2B 的加载、对话和工具调用完全一样：`rcdl.llm.load("qwen3.5-2b-w8")`（文件已缓存时约 2 秒）。

**采样**。默认 greedy。Qwen 对这些模型建议的参数：

| | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| 文字，不思考 | 1.0 | 1.0 | 20 | 2.0 |
| 图像，不思考 | 0.7 | 0.8 | 20 | 1.5 |
| 思考 | 1.0 | 0.95 | 20 | 1.5 |

把它们传给 `chat`、`chat_message` 或 `stream_chat`，或者写在服务请求里。另外还支持 `min_p`、`frequency_penalty`、`repetition_penalty`、
`logit_bias` 和 `seed`。

**思考模式**（`enable_thinking=True`）：模型先推理，`chat_message` 把推理过程放在 `reasoning_content` 里返回。推理动辄几千个 token，
要给足 `max_new_tokens`，并相应调大上下文：`rcdl.llm.load(..., max_context=16384)`。

**OpenAI 兼容服务**（对话、流式、工具调用、思考、data: URL 图像）：

```bash
python -m rcdl.llm.serve qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://板子的IP:8000/v1", api_key="change-me")
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", max_tokens=256,
                                   messages=[{"role": "user", "content": "写一首关于秋天的短诗。"}])
print(r.choices[0].message.content)
```

给 agent 用时，用 2B，并给足装得下工具定义和对话的上下文。工具定义随第一个请求喂入，之后工具相同的请求都从那里接着算：

```bash
python -m rcdl.llm.serve qwen3.5-2b-w8 --host 0.0.0.0 --port 8000 --api-key change-me --max-context 32768
```

完整内容见[大模型说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md)：所有参数、curl 示例、作为系统服务运行、常见问题。

### 部署前须知

- **上下文**。引擎保存一个 `max_context` 个 token 的上下文，默认 8192，在加载时设定。同一段对话的下一轮、或系统提示与工具相同的新对话，只喂新增的 token。
  更长的上下文精度一样（2 个 32,768 token 的窗口：0.8B 困惑度比 float32 高 0.07%、top-1 一致率 97.7%；2B 高 0.26%、98.0%），但在这块板子上喂入长 prompt
  仍要一些时间：每个 token 的 Gated DeltaNet 递推和注意力的 softmax 都在 CPU 上算。一次喂入时（RK3588S，板子默认调频），回复开始前的等待和之后的逐 token 生成速度：
  0.8B 4,096 个 token 8.8 秒、26.5 token/s，8,192 个 18 秒、23.7 token/s，16,384 个 42 秒、21.2 token/s，32,768 个 1.8 分钟、16.4 token/s；2B 依次为 12 秒、11.7 token/s，25 秒、11.1 token/s，55 秒、10.0 token/s，2.2 分钟、8.4 token/s。多轮对话不付这个代价，因为每轮只喂新增的 token。思考模式的回复有 1,000 到 9,500 个 token，用思考模式时以 `max_context=16384` 加载。
- **一次一段对话**。服务端会排队（`--sequences` 最多让四个请求一起生成）。
- **默认关闭思考**。`enable_thinking=True` 让模型先推理（Qwen3.5 的做法），回复会更慢。
- **与视觉模型共用 NPU**。和视觉模型跑在同样的核上时，语言模型大量很短的 NPU 作业都要排在视觉模型后面。给它单独一个核：
  `rcdl.llm.load(..., npu_core=0)`，视觉模型用核 1 和 2。
- **小模型**。它们说话通顺，但在事实、人名和数字上可能自信地说错，0.8B 尤其如此；它们也很容易调用工具：在系统提示里说明什么时候该用工具（说明文档里有例子），执行调用之前先检查。

### 许可

**Apache-2.0**，与 Qwen3.5-0.8B、Qwen3.5-2B 相同：这是它们的权重，由 RCDL 转换（int8、按引擎重排）；0.8B 的视觉编码器是它的
视觉塔编译而成；分词器文件是 checkpoint 原样的。RCDL 本身也是 Apache-2.0。

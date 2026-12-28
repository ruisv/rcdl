---
license: other
license_name: lfm1.0
license_link: https://huggingface.co/ruisv/rcdl-lfm3/blob/main/lfm3-1.7b-w8/LICENSE
library_name: rcdl
base_model:
- LiquidAI/LFM3-1.7B
- LiquidAI/LFM3-VL-2B
base_model_relation: quantized
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- rnpu
- rockchip
- rk3588
- npu
- edge
- llm
- lfm3
- vision-language
---

# LFM3-1.7B and LFM3-VL-2B for RK3588: chat, tools and images on the NPU

> **License: the LFM Open License v1.0, not Apache-2.0.** These are Liquid AI's models, converted.
> Commercial use is allowed only to a legal entity whose annual revenue (counting the entities it
> controls, is controlled by or shares control with) is under US$10 million; above that, commercial
> use needs a license from [Liquid AI](https://www.liquid.ai/). Non-profit organisations may use
> them for research and other non-commercial work. The license's full text is in `LICENSE` beside
> each model, and `NOTICE.md` says what the conversion changed. This conversion is RCDL's, not a
> release of Liquid AI's, who did not make or review it.

Converted models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no transformers, no
conversion, no compiler run on your side. They run on the own NPU stack of
[**RCDL**](https://github.com/ruisv/rcdl), a C++17 / Python library for vision, speech and language
models on these boards. RCDL's engine drives the board's rknpu kernel driver directly, so librknnrt,
rkllm and rknn-toolkit2 are not needed
([the language-model guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#liquidais-lfm3-models-and-d1)).
They need RCDL 0.10.1 or newer: 0.10.0 gets prompts of 66, 194, 322 … tokens (an odd multiple of
64, plus 2) wrong with these models.

| directory | the model | download |
|---|---|---:|
| `lfm3-1.7b-w8/` | **LFM3-1.7B**: chats, thinks, calls tools | 1.75 GB |
| `lfm3-vl-2b-w8/` | **LFM3-VL-2B**: the same, and reads images | 2.15 GB |

LFM3's language model has 24 layers: short gated convolutions, sliding-window attention and six
global attention layers. In this build every linear layer runs on the NPU in int8 (weights per
output channel after Hadamard rotations, activations quantized per token as they come); the
convolutions, the attention and the norms run on the CPU in float32. LFM3-VL-2B's vision encoder
runs on the NPU in float16, in nine pieces with its 3 × 3 convolutions on the CPU between them, so
images keep their aspect ratio.

Upstream: [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (revision `f382538c`)
and [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) (revision `2c4698d3`).

## Files

Each directory loads on its own.

| file | what it is | size |
|---|---|---:|
| `model.json` | the architecture, sizes, quantization, chat format, the source and every file's SHA-256 | < 0.1 MB |
| `weights.safetensors` | the language model's weights in the engine's layout: int8 with a scale per output channel; norms and convolution taps in float32 | 1652.9 MB |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | the checkpoint's tokenizer and chat template, unchanged | 17.1 MB |
| `LICENSE`, `NOTICE.md` | the LFM Open License v1.0, and what the conversion changed | < 0.1 MB |
| `vision_576_p0.rnpu` … `vision_576_p8.rnpu` (LFM3-VL-2B) | the vision encoder and projector, float16, in nine pieces, over up to 576 patches of 16 × 16 pixels | 379.5 MB |
| `vision_576.npz` (LFM3-VL-2B) | the weights of the 3 × 3 convolutions between the pieces, and the rotary frequencies | 0.3 MB |

Made from the checkpoints by `python -m rcdl.llm.convert ... --precision w8` and
`python -m rcdl.llm.vision` (export-lfm3, compile, attach).

## Measured on RK3588S and RK3588

The LFM3-1.7B prefill rate uses a source build of **RCDL 0.14.0** on RK3588S at pinned clocks.
It uses the median prefill time of 18 runs with a 1,024-token context. Each run generated 128
tokens after prefill. Other timings and comparisons come from earlier tests.

| | |
|---|---|
| generating (64 / 2048 / 8192 tokens of context) | **15.3 / 15.0 / 13.8 tokens/s** (13.2 at 64 under the default governors) |
| LFM3-1.7B prefill, 512 tokens | **500 tokens/s** |
| 10 minutes of generation, default governors | 13.1 tokens/s throughout; the board settles at 69 °C |
| perplexity, WikiText-2, against float32 | **−0.02%** (13.850 against 13.853); next-token agreement 97.8% |
| MMLU / C-Eval, 500 questions each, 0-shot | 52.4% / 44.0% (float32: 52.6% / 44.6%) |
| tool calls, 20 prompts | all 20 parse and call what float32 calls |
| an image of 147,456 pixels | encoded in 0.38 s; "Describe this image." answered from 1.4 s |
| images: the encoder's rows against float32 | mean cosine 0.9996 to 0.9998 over five photos of four shapes |

For comparison, llama.cpp with Liquid AI's Q8_0 GGUF on the same board's four big cores: 13.2 /
11.3 / 6.5 tokens/s generating, 85 tokens/s on the prompt, and 3.9 to 4.3 s to the first token with
an image. Over 10 minutes it heats the board to 90 °C and slows from 12.8 to 9.5 tokens/s.

Speeds on an RK3588S (BSP kernel 6.1.118, NPU driver 0.9.8) with the NPU at 1 GHz, the memory at its
top clock and the CPU governor `performance`, unless noted. An RK3588 board (kernel 6.1.141) gives
the same tokens and perplexity to the last bit. The perplexity is over 32 windows of 512 tokens
against Hugging Face transformers' model in float32 on the same token ids. The two models'
language models have the same shape, so LFM3-VL-2B generates as fast as LFM3-1.7B.

## Use it

You need an RK3588, RK3588S or RK3576 (RCDL 0.12.0 or newer) board with a Rockchip BSP kernel's NPU driver (RKNPU 0.9.x), your user
in the `video` and `render` groups, and about 3.5 GB of free memory.

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10.1" tokenizers huggingface_hub pillow
conda activate rcdl
hf download ruisv/rcdl-lfm3 --include "lfm3-vl-2b-w8/*" --local-dir .
```

A conversation (with `lfm3-1.7b-w8` the same, without images):

```python
import rcdl.llm

m = rcdl.llm.load("lfm3-vl-2b-w8")
messages = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
reply = m.chat_message(messages)                       # {"role": "assistant", "content": "..."}
print(reply["content"])
messages += [reply, {"role": "user", "content": "Now say it in Chinese."}]
for piece in m.stream_chat(messages, max_new_tokens=256):   # streaming
    print(piece, end="", flush=True)
```

Images (a path, a PIL image or an RGB array):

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

**Thinking** (`enable_thinking=True`): the model reasons first, and `chat_message` returns the
reasoning in `reasoning_content`. Give it a large `max_new_tokens`.

**An OpenAI-compatible server** (chat completions, streaming, tool calls, thinking, images as data:
URLs):

```bash
python -m rcdl.llm.serve lfm3-vl-2b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

Everything else is in [the language-model guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md):
every parameter, the server, and how these files were made.

## What to know before deploying

- **Thinking is off by default**, as for every RCDL model; the model's own chat template defaults
  to on.
- **Sampling.** Replies are greedy unless you ask for sampling. Liquid AI suggests temperature 0.1,
  top_k 50 and repetition_penalty 1.1 (`model.json` records them under `generation`); pass them to
  `chat`, `chat_message` or `stream_chat`, or in a server request.
- **Images** of up to 147,456 pixels; larger ones are scaled down, keeping their aspect ratio. An
  image takes 64 to 144 tokens. Liquid AI advises against long multi-turn conversations with
  LFM3-VL-2B.
- **One token at a time.** LFM3 has no multi-token-prediction layer, so there is no speculative
  step.
- **The context** is 8192 tokens by default, set when the model loads (`max_context=`).
- **One board.** These models do not split over two boards.

## License

The models are Liquid AI's, under the **LFM Open License v1.0** (`LICENSE` in each directory), with
its US$10 million revenue threshold for commercial use; they keep that license after the
conversion. What RCDL changed is listed in each directory's `NOTICE.md`: the weights converted to
int8 and rearranged for the engine, `model.json` written, the vision encoder compiled for the NPU;
the tokenizer, chat template and license are the checkpoint's, unchanged. The names are Liquid AI's
and describe where the models come from.

**RCDL itself is Apache-2.0.**

## 中文说明

> **许可证：LFM Open License v1.0，不是 Apache-2.0**。这是 Liquid AI 的模型，经过转换。只有年收入低于 1000 万美元的法律实体
> （连同它控制的、控制它的、与它同受控制的实体一起算）可以商用；超过这个门槛，商用要向 [Liquid AI](https://www.liquid.ai/)
> 另取许可。非营利组织可以把它们用于研究和其它非商业用途。许可证全文在每个模型目录的 `LICENSE` 里，`NOTICE.md` 写明了转换改动了
> 什么。这份转换由 RCDL 制作，不是 Liquid AI 的发布，Liquid AI 没有参与制作或审核。

这是 LFM3-1.7B 与 LFM3-VL-2B 面向**瑞芯微 RK3588 / RK3588S** NPU 的转换模型，下载即可加载：不需要 transformers，不用自己转换，
也不用跑编译器。它们运行在 [RCDL](https://github.com/ruisv/rcdl) 的自研 NPU 栈上：RCDL 的引擎直接驱动板子上的 rknpu 内核驱动，
不需要 librknnrt、rkllm，也不需要 rknn-toolkit2
（[大模型说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md#liquidai-的-lfm3-模型与-d1)）。需要 RCDL 0.10.1 或更新版本：0.10.0 用这两个模型时，长度为 66、194、322……个 token（64 的奇数倍加 2）的 prompt 会算错。

| 目录 | 模型 | 下载大小 |
|---|---|---:|
| `lfm3-1.7b-w8/` | **LFM3-1.7B**：对话、思考、调用工具 | 1.75 GB |
| `lfm3-vl-2b-w8/` | **LFM3-VL-2B**：同上，还能看图 | 2.15 GB |

LFM3 的语言模型有 24 层：短的门控卷积、滑窗注意力和 6 个全局注意力层。这个构建里所有线性层在 NPU 上以 int8 运行（权重经
Hadamard 旋转后按输出通道量化，激活按 token 动态量化）；卷积、注意力和 norm 在 CPU 上以 float32 运行。LFM3-VL-2B 的视觉编码器
在 NPU 上以 float16 运行，分成九段，段与段之间的 3 × 3 卷积在 CPU 上做，所以图像保持宽高比。上游是
[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)（revision `f382538c`）与
[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B)（revision `2c4698d3`）。

### 文件

每个目录单独加载。

| 文件 | 内容 | 大小 |
|---|---|---:|
| `model.json` | 结构、尺寸、量化方式、对话格式、来源，以及每个文件的 SHA-256 | < 0.1 MB |
| `weights.safetensors` | 引擎布局的语言模型权重：int8，每个输出通道一个 scale；norm 与卷积抽头为 float32 | 1652.9 MB |
| `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` | checkpoint 的分词器与对话模板，未改动 | 17.1 MB |
| `LICENSE`、`NOTICE.md` | LFM Open License v1.0，以及转换改动了什么 | < 0.1 MB |
| `vision_576_p0.rnpu` … `vision_576_p8.rnpu`（LFM3-VL-2B） | 视觉编码器与投影，float16，分九段，最多 576 个 16 × 16 像素的 patch | 379.5 MB |
| `vision_576.npz`（LFM3-VL-2B） | 段间 3 × 3 卷积的权重与旋转频率 | 0.3 MB |

由 `python -m rcdl.llm.convert ... --precision w8` 和 `python -m rcdl.llm.vision`（export-lfm3、编译、attach）从 checkpoint 生成。

### 实测

- 在 RK3588S 固定频率下，RCDL 0.14.0 源码构建的 LFM3-1.7B 预填 512 个 token 的速度为 **500 token/s**。
  上下文容量为 1,024 个 token，按 18 次预填时间的中位数换算。每次预填后生成 128 个 token。其余耗时和对照数据来自早期测试。
- 上下文为 64 / 2048 / 8192 个 token 时，生成速度为 **15.3 / 15.0 / 13.8 token/s**（默认调频下 64 时为 13.2）。
  默认调频下连续生成 10 分钟一直是 13.1 token/s，板温稳定在 69 °C。
- 精度：WikiText-2 困惑度比 float32 **低 0.02%**（13.850 对 13.853），下一个 token 与 float32 一致 97.8%；MMLU / C-Eval
  （各 500 题，0-shot）52.4% / 44.0%（float32 为 52.6% / 44.6%）；20 条工具调用全部能解析，调用的函数与参数都与 float32 相同。
- 图像：147,456 像素的图编码 0.38 s，"描述这张图片"1.4 s 后开始回答；编码器输出与 float32 的平均余弦 0.9996–0.9998（四种形状的
  五张照片）。
- 对比：同一块板上 llama.cpp 用 Liquid AI 的 Q8_0 GGUF（4 个大核）：生成 13.2 / 11.3 / 6.5 token/s，prompt 85 token/s，带图首 token
  3.9–4.3 s；连续 10 分钟后板温到 90 °C，从 12.8 降到 9.5 token/s。
- 测量条件：RK3588S（BSP 内核 6.1.118，NPU 驱动 0.9.8），NPU 固定 1 GHz、内存最高频率、CPU 调频 `performance`（另有说明的除外）。
  RK3588 板（内核 6.1.141）给出的 token 和困惑度逐位相同。两个模型的语言模型形状相同，LFM3-VL-2B 的生成速度与 LFM3-1.7B 一样。

### 用法

需要一块 RK3588、RK3588S 或 RK3576（RCDL 0.12.0 或更新版本）板子，带瑞芯微 BSP 内核的 NPU 驱动（RKNPU 0.9.x），当前用户在 `video` 和 `render` 组里，约 3.5 GB 空闲内存。

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10.1" tokenizers huggingface_hub pillow
conda activate rcdl
export HF_ENDPOINT=https://hf-mirror.com      # 国内网络
hf download ruisv/rcdl-lfm3 --include "lfm3-vl-2b-w8/*" --local-dir .
```

对话（`lfm3-1.7b-w8` 用法相同，只是不能看图）：

```python
import rcdl.llm

m = rcdl.llm.load("lfm3-vl-2b-w8")
messages = [{"role": "user", "content": "用两句话介绍一下长江。"}]
reply = m.chat_message(messages)
print(reply["content"])
messages += [reply, {"role": "user", "content": "再介绍一下黄河。"}]
for piece in m.stream_chat(messages, max_new_tokens=256):
    print(piece, end="", flush=True)
```

看图（路径、PIL 图像或 RGB 数组）：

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

**思考模式**（`enable_thinking=True`）：模型先推理，`chat_message` 把推理过程放在 `reasoning_content` 里返回。要给足 `max_new_tokens`。

**OpenAI 兼容服务**（对话、流式、工具调用、思考、data: URL 图像）：

```bash
python -m rcdl.llm.serve lfm3-vl-2b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

完整内容见[大模型说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md)：所有参数、服务端，以及这些文件是怎么做出来的。

### 部署前须知

- **默认关闭思考**，与 RCDL 的其它模型一样；模型自带的对话模板默认是打开的。
- **采样**。默认 greedy。Liquid AI 建议 temperature 0.1、top_k 50、repetition_penalty 1.1（`model.json` 的 `generation` 里有记录）；
  把它们传给 `chat`、`chat_message` 或 `stream_chat`，或者写在服务请求里。
- **图像**最多 147,456 像素，更大的保持宽高比缩小；一张图占 64 到 144 个 token。Liquid AI 不建议用 LFM3-VL-2B 做长的多轮对话。
- **逐个 token 生成**。LFM3 没有多 token 预测层，没有投机解码。
- **上下文**默认 8192 个 token，在加载时设定（`max_context=`）。
- **只能一块板**。这些模型不能拆到两块板上。

### 许可

模型属于 Liquid AI，使用 **LFM Open License v1.0**（每个目录里的 `LICENSE`），商用有年收入 1000 万美元的门槛；转换后沿用这个许可证。
RCDL 的改动列在每个目录的 `NOTICE.md` 里：权重转成 int8 并按引擎重排、写了 `model.json`、视觉编码器编译成 NPU 的格式；分词器、对话模板
和许可证是 checkpoint 原样的。模型名称属于 Liquid AI，这里只用来说明模型的来源。**RCDL 本身是 Apache-2.0。**

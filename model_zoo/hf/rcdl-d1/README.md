---
license: other
license_name: lfm1.0
license_link: https://huggingface.co/ruisv/rcdl-d1/blob/main/d1-2b-w8/LICENSE
library_name: rcdl
base_model:
- LiquidAI/d1-2B
base_model_relation: quantized
language:
- en
- zh
tags:
- rnpu
- rockchip
- rk3588
- npu
- edge
- d1
- decision-model
- lfm3
---

# d1-2B for RK3588: decisions about a state, on the NPU

> **License: the LFM Open License v1.0, not Apache-2.0.** This is Liquid AI's model, converted.
> Commercial use is allowed only to a legal entity whose annual revenue (counting the entities it
> controls, is controlled by or shares control with) is under US$10 million; above that, commercial
> use needs a license from [Liquid AI](https://www.liquid.ai/). Non-profit organisations may use it
> for research and other non-commercial work. The license's full text is in `d1-2b-w8/LICENSE`, and
> `d1-2b-w8/NOTICE.md` says what the conversion changed. This conversion is RCDL's, not a release of
> Liquid AI's, who did not make or review it.

d1-2B answers named questions about a state (text, any JSON value, or pictures) in one forward
pass, with no generated text: the probability of yes, which option, which level, a text, number or
date read from the state, an estimate, the boxes of objects in a picture. This is a converted build
for the **Rockchip RK3588 / RK3588S** NPU, ready to load, with the host-side code that puts the
questions to it: [**RCDL**](https://github.com/ruisv/rcdl)'s `rcdl.llm.d1`, which builds d1's prompt
token for token as Liquid AI's own runner does, reads the answers and calibrates them, in the shapes
of Liquid AI's `system_one`. RCDL's engine drives the board's rknpu kernel driver directly, so
librknnrt, rkllm and rknn-toolkit2 are not needed
([the guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#decisions-with-d1)). It needs
RCDL 0.10.1 or newer: 0.10.0 gets d1's prompt wrong when it is 66, 194, 322 … tokens long (an odd
multiple of 64, plus 2).

d1-2B is LFM3-VL-2B trained further for decisions. In this build every linear layer of its language
model runs on the NPU in int8 (weights per output channel after Hadamard rotations, activations
quantized per token as they come); the convolutions, the attention (on the global layers with d1's
mask: the state sees every question, each question the state and itself) and the norms run on the
CPU in float32.
Its vision encoder runs on the NPU in float16, in nine pieces with its 3 × 3 convolutions on the CPU
between them.

Upstream: [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) (revision `8d1a2371`).

## Files

Everything is in `d1-2b-w8/`; load that directory.

| file | what it is | size |
|---|---|---:|
| `model.json` | the architecture, sizes, quantization, d1's prompt settings, the source and every file's SHA-256 | < 0.1 MB |
| `weights.safetensors` | the language model's weights in the engine's layout: int8 with a scale per output channel; norms and convolution taps in float32 | 1652.9 MB |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | the checkpoint's tokenizer and chat template, unchanged | 17.1 MB |
| `calibration.json` | the checkpoint's calibration: the temperature and tables the probabilities go through, unchanged | < 0.1 MB |
| `LICENSE`, `NOTICE.md` | the LFM Open License v1.0, and what the conversion changed | < 0.1 MB |
| `vision_640_p0.rnpu` … `vision_640_p8.rnpu` | the vision encoder and projector, float16, in nine pieces, over up to 640 patches of 16 × 16 pixels (pictures of up to 147,456 pixels: d1 rounds a picture's sides up, which can take it past 576 patches) | 380.0 MB |
| `vision_640.npz` | the weights of the 3 × 3 convolutions between the pieces, and the rotary frequencies | 0.3 MB |

Made from the checkpoint by `python -m rcdl.llm.convert ... --precision w8` and
`python -m rcdl.llm.vision` (export-lfm3, compile, attach).

## Measured on RK3588S and RK3588

On 51 requests with 177 questions of every type (our own, in English and Chinese; 12 with pictures),
against Liquid AI's runner with the model in float32 on the same token ids: this build gives the
same answer to every question but one, a score whose float32 distribution sat on the edge between
two levels (a cumulative probability of 0.492 in float32 and 0.503 here, either side of the median's
0.5); its probabilities are within 0.03, its
spans and counts the same, its boxes overlap float32's at an IoU of 0.97 or more. The prompts are
the runner's, token for token.

**RCDL 0.14.0, d1-2B W8.** Each call to `decide` evaluates the state and all questions
together. Times include tokenization, image processing where applicable, encoding and reading
the answers. Each cell shows the median of three calls after one warm-up. Earlier tests used
the fastest call.

| State tokens | 1 question | 4 questions | 16 questions | Total input tokens for 1 / 4 / 16 |
|---:|---:|---:|---:|---:|
| 183 | 0.409 s | 0.641 s | 1.553 s | 211 / 326 / 810 |
| 963 | 2.104 s | 2.441 s | 3.692 s | 991 / 1,106 / 1,590 |
| 3,849 | 13.308 s | 13.996 s | 16.634 s | 3,877 / 3,992 / 4,476 |

Three questions about one image with a 147,456-pixel budget took **0.831 s** in total
(237 input tokens).

The source build ran on an RK3588S (BSP kernel 6.1.118, NPU driver 0.9.8) with the NPU at
1 GHz, DDR at 2,112 MHz and the CPU governor set to `performance`. In earlier tests an
RK3588 board (kernel 6.1.141) gave the same answers to the last bit.

## Use it

You need an RK3588, RK3588S or RK3576 (RCDL 0.12.0 or newer) board with a Rockchip BSP kernel's NPU driver (RKNPU 0.9.x), your user
in the `video` and `render` groups, and about 3.5 GB of free memory.

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10.1" tokenizers huggingface_hub pillow
conda activate rcdl
hf download ruisv/rcdl-d1 --include "d1-2b-w8/*" --local-dir .
```

```python
from rcdl.llm import load
from rcdl.llm.d1 import Decider

d1 = Decider(load("d1-2b-w8", max_context=8192))
out = d1.decide("I was charged twice and my parcel never arrived. Please refund one charge.", {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels"}},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?",
                "criteria": ["low", "medium", "high"]},
})
a = out["answers"]
print(a["refund"]["noul"], a["team"]["choice"], a["urgency"]["score"])
```

A picture (a path, a PIL image or an RGB array) at the head of the state, or as the whole state:

```python
out = d1.decide(None, {
    "bus": {"type": "noul", "instructions": "Is there a bus in the picture?"},
    "where": {"type": "box", "instructions": "Where is the bus?"},
}, media=["bus.jpg"])
print(out["answers"]["where"]["box"])    # top, bottom, left, right as fractions of the picture
```

| `type` | the question | the answer |
|---|---|---|
| `noul` | yes or no | `noul`: P(yes) |
| `choice` | one of the options `criteria` names (`{name: description}`) | `choice`, `confidence`, `probabilities` |
| `choice` with `"multiple": true` | any of the options | `choices`, `probabilities` (each option's own P(yes)) |
| `score` | one of 2 to 10 levels, lowest first | `score` (the median level), `confidence`, `probabilities`, `legend` |
| `text`, `number`, `date` | a value to read from the state | the value (a number with its `unit`, a date in ISO 8601), `span`, `found` |
| `number` with `range` (and `step`) | an estimate | `number` (the median), `interval` (10th and 90th percentiles) |
| `box`, `boxes` (`max`) | one object, or every one (16 at most), in the picture | `box` (`top`, `bottom`, `left`, `right`), `found`, `confidence`; or `boxes` and `count` |

The questions of a request are read together after the state, 16 to a pass; more take another pass
over the state. A wrong question raises `rcdl.llm.d1.DecisionError`, naming the question and what to
change. Everything else is in [the guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#decisions-with-d1).

## What to know before deploying

- **State length affects latency.** Each state token attends to all the others. This part of
  the computation runs in float32 on the CPU and grows quadratically with state length.
  With one question, a 183-token state took 0.409 s and a 3,849-token state took 13.308 s.
- **Pictures** of up to 147,456 pixels; larger ones are scaled down, keeping their aspect ratio. A
  `box` or `boxes` question reads exactly one picture.
- **The answers** are calibrated by `calibration.json`, as Liquid AI's runner calibrates them;
  `decide(..., score_readout="mean")` gives a score's expected level instead of its median.

## License

The model is Liquid AI's, under the **LFM Open License v1.0** (`d1-2b-w8/LICENSE`), with its US$10
million revenue threshold for commercial use; it keeps that license after the conversion. What
RCDL changed is listed in `d1-2b-w8/NOTICE.md`: the weights converted to int8 and rearranged for the
engine, `model.json` written, the vision encoder compiled for the NPU; the tokenizer, chat template,
calibration and license are the checkpoint's, unchanged. The names are Liquid AI's and describe
where the model comes from.

**RCDL itself, `rcdl.llm.d1` included, is Apache-2.0**: it is RCDL's own code, written against the
model's behaviour, not a copy of Liquid AI's runner.

## 中文说明

> **许可证：LFM Open License v1.0，不是 Apache-2.0**。这是 Liquid AI 的模型，经过转换。只有年收入低于 1000 万美元的法律实体
> （连同它控制的、控制它的、与它同受控制的实体一起算）可以商用；超过这个门槛，商用要向 [Liquid AI](https://www.liquid.ai/)
> 另取许可。非营利组织可以把它用于研究和其它非商业用途。许可证全文在 `d1-2b-w8/LICENSE`，`d1-2b-w8/NOTICE.md` 写明了转换改动了
> 什么。这份转换由 RCDL 制作，不是 Liquid AI 的发布，Liquid AI 没有参与制作或审核。

d1-2B 一次前向就回答关于一个状态（文本、任意 JSON 值或图片）的具名问题，不生成文字：是的概率、选哪一项、哪个等级、从状态里读出的
文本 / 数字 / 日期、估计值、图里物体的框。这是它面向**瑞芯微 RK3588 / RK3588S** NPU 的转换模型，下载即可加载，提问的宿主侧代码
在 [RCDL](https://github.com/ruisv/rcdl) 的 `rcdl.llm.d1` 里：它按 Liquid AI 自己的 runner 逐 token 地构造 d1 的提示，读出并校准
答案，答案的形式与 Liquid AI 的 `system_one` 相同。RCDL 的引擎直接驱动板子上的 rknpu 内核驱动，不需要 librknnrt、rkllm，也不需要
rknn-toolkit2（[说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md#用-d1-做决策)）。需要 RCDL 0.10.1 或更新版本：d1 的提示长为 66、194、322……个 token（64 的奇数倍加 2）时，0.10.0 会算错。

d1-2B 是在 LFM3-VL-2B 上为决策继续训练的模型。这个构建里语言模型的所有线性层在 NPU 上以 int8 运行（权重经 Hadamard 旋转后按输出
通道量化，激活按 token 动态量化）；卷积、注意力（全局层用 d1 的掩码：状态看得到所有问题，每个问题看得到状态和它自己）和 norm
在 CPU 上以 float32 运行。视觉编码器在 NPU 上以 float16 运行，分成九段，段与段之间的 3 × 3 卷积在 CPU 上做。上游是
[LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B)（revision `8d1a2371`）。

### 文件

全部在 `d1-2b-w8/` 目录里，加载这个目录即可。

| 文件 | 内容 | 大小 |
|---|---|---:|
| `model.json` | 结构、尺寸、量化方式、d1 的提示设置、来源，以及每个文件的 SHA-256 | < 0.1 MB |
| `weights.safetensors` | 引擎布局的语言模型权重：int8，每个输出通道一个 scale；norm 与卷积抽头为 float32 | 1652.9 MB |
| `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` | checkpoint 的分词器与对话模板，未改动 | 17.1 MB |
| `calibration.json` | checkpoint 的校准：概率要经过的温度与校准表，未改动 | < 0.1 MB |
| `LICENSE`、`NOTICE.md` | LFM Open License v1.0，以及转换改动了什么 | < 0.1 MB |
| `vision_640_p0.rnpu` … `vision_640_p8.rnpu` | 视觉编码器与投影，float16，分九段，最多 640 个 16 × 16 像素的 patch（图片最多 147,456 像素：d1 会把图片的边长向上取整，可能超过 576 个 patch） | 380.0 MB |
| `vision_640.npz` | 段间 3 × 3 卷积的权重与旋转频率 | 0.3 MB |

由 `python -m rcdl.llm.convert ... --precision w8` 和 `python -m rcdl.llm.vision`（export-lfm3、编译、attach）从 checkpoint 生成。

### 实测

- 精度：51 个请求、177 个各种类型的问题（我们自己写的中英文内容，12 个带图），对照 Liquid AI 的 runner 在同样的 token id 上以 float32
  运行的结果：这个构建只有一个问题的答案不同，是一个 score，float32 的分布正落在两个等级的分界上（累积概率 float32 是 0.492、这里是 0.503，
  分在中位数 0.5 的两边）；概率相差
  不超过 0.03，片段与数量相同，框与 float32 的 IoU 在 0.97 以上。提示与 runner 的逐 token 相同。

**RCDL 0.14.0，d1-2B W8**。每次调用 `decide` 把状态和所有问题一起送入模型，计时包括分词、图像处理（如有）、
编码和读出答案。每格预热一次后测三次，取中位数。早期测试取最快一次。

| 状态 token 数 | 1 个问题 | 4 个问题 | 16 个问题 | 1 / 4 / 16 题时的总输入 token 数 |
|---:|---:|---:|---:|---:|
| 183 | 0.409 s | 0.641 s | 1.553 s | 211 / 326 / 810 |
| 963 | 2.104 s | 2.441 s | 3.692 s | 991 / 1,106 / 1,590 |
| 3,849 | 13.308 s | 13.996 s | 16.634 s | 3,877 / 3,992 / 4,476 |

一张图配 3 个问题，像素预算 147,456，总输入 237 个 token，整次决策耗时 **0.831 s**。

源码构建运行在 RK3588S 上（BSP 内核 6.1.118，NPU 驱动 0.9.8），NPU 固定 1 GHz，内存 2,112 MHz，CPU 用
`performance` 调频。早期测试中，RK3588 板（内核 6.1.141）给出的答案逐位相同。

### 用法

需要一块 RK3588、RK3588S 或 RK3576（RCDL 0.12.0 或更新版本）板子，带瑞芯微 BSP 内核的 NPU 驱动（RKNPU 0.9.x），当前用户在 `video` 和 `render` 组里，约 3.5 GB 空闲内存。

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.10.1" tokenizers huggingface_hub pillow
conda activate rcdl
export HF_ENDPOINT=https://hf-mirror.com      # 国内网络
hf download ruisv/rcdl-d1 --include "d1-2b-w8/*" --local-dir .
```

```python
from rcdl.llm import load
from rcdl.llm.d1 import Decider

d1 = Decider(load("d1-2b-w8", max_context=8192))
out = d1.decide("我被扣了两次款，包裹也一直没到。请退回其中一笔。", {
    "refund": {"type": "noul", "instructions": "顾客是否要求退款？"},
    "team": {"type": "choice", "instructions": "这张工单该由哪个团队处理？",
             "criteria": {"billing": "扣款、退款、发票", "shipping": "物流与包裹"}},
    "urgency": {"type": "score", "instructions": "这张工单有多紧急？", "criteria": ["低", "中", "高"]},
})
a = out["answers"]
print(a["refund"]["noul"], a["team"]["choice"], a["urgency"]["score"])
```

图片（路径、PIL 图像或 RGB 数组）放在状态开头，也可以单独作为状态：

```python
out = d1.decide(None, {
    "bus": {"type": "noul", "instructions": "图里有公交车吗？"},
    "where": {"type": "box", "instructions": "公交车在哪里？"},
}, media=["bus.jpg"])
print(out["answers"]["where"]["box"])    # top、bottom、left、right，图片的比例
```

题型与答案见上面英文部分的表；一遍最多读 16 个问题，更多的问题要再过一遍状态；问题写错时抛出 `rcdl.llm.d1.DecisionError`，指出是哪个
问题、要改什么。完整内容见[说明](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md#用-d1-做决策)。

### 部署前须知

- **状态长度会影响用时**。每个状态 token 都要关注所有其他状态 token。这部分运算在 CPU 上以 float32 进行，
  计算量随状态长度的平方增长。回答 1 个问题时，183 个 token 的状态用时 0.409 秒，3,849 个 token 的状态用时 13.308 秒。
- **图片**最多 147,456 像素，更大的保持宽高比缩小。`box` 与 `boxes` 问题要求正好一张图片。
- **答案**经过 `calibration.json` 校准，与 Liquid AI 的 runner 相同；`decide(..., score_readout="mean")` 给出 score 的期望等级，而不是中位数。

### 许可

模型属于 Liquid AI，使用 **LFM Open License v1.0**（`d1-2b-w8/LICENSE`），商用有年收入 1000 万美元的门槛；转换后沿用这个许可证。RCDL 的
改动列在 `d1-2b-w8/NOTICE.md` 里：权重转成 int8 并按引擎重排、写了 `model.json`、视觉编码器编译成 NPU 的格式；分词器、对话模板、校准表
和许可证是 checkpoint 原样的。模型名称属于 Liquid AI，这里只用来说明模型的来源。**RCDL 本身（包括 `rcdl.llm.d1`）是 Apache-2.0**：
那是 RCDL 自己按模型的行为写的代码，不是 Liquid AI runner 的拷贝。

---
license: apache-2.0
library_name: rcdl
base_model:
- csukuangfj/matcha-icefall-zh-en
pipeline_tag: text-to-speech
language:
- zh
- en
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- tts
- matcha-tts
- speech
---

# Matcha-TTS zh-en for RK3588: speech synthesis

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
PyTorch, no ONNX export, no rknn-toolkit2. Two fp16 graphs, each in two builds.
The `.rknn` graphs are built with rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt. The `.rnpu` graphs are the same models compiled by RCDL's own
compiler, for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library for vision and speech on these boards; the NPU, RGA and
VPU run as one zero-copy pipeline. Together with the
[Vocos vocoder](https://huggingface.co/ruisv/rcdl-vocos), the text goes to
16 kHz audio entirely on the board.

Upstream: the Matcha-TTS zh-en model
([ModelScope](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010),
packaged for sherpa-onnx as `matcha-icefall-zh-en`), on the
[Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) architecture.

> [!WARNING]
> **Redistributable per the model card, with one thing to check before a
> commercial build: the training data.** The card declares Apache-2.0 but does
> not say what the model was trained on. The author's earlier zh-en model used a
> recipe built on the Baker corpus (BZNSYP, non-commercial), and whether that
> data is in this one is not stated. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `matcha_zh_en_enc_l128_fp16_rk3588.rknn` | text encoder + duration predictor, up to 128 tokens | 16.7 MB |
| `matcha_zh_en_dec_t512_fp16_rk3588.rknn` | decoder, three flow-matching steps compiled in, up to 512 frames (8.2 s) | 42.5 MB |
| `matcha_zh_en_enc_l128_fp16_rk3588.rnpu` | the same encoder, fp16, for RCDL's own runtime | 15.5 MB |
| `matcha_zh_en_dec_t512_fp16_rk3588.rnpu` | the same decoder, fp16, for RCDL's own runtime | 53.6 MB |
| `matcha_zh_en_embedding.npy` | the token embedding table, looked up on the CPU | 1.6 MB |
| `matcha_zh_en_tokens.txt` | token table of the text front end | 21 KB |
| `matcha_zh_en_lexicon.txt` | Chinese lexicon of the text front end | 1.3 MB |

RCDL's front end reproduces sherpa-onnx's for this model, checked id for id on
100 sentences. It normalises punctuation, reads digits out, splits sentences,
and does a longest-match lexicon lookup. Durations, length regulation and the
decoder's starting noise run on the CPU between the two graphs.

## Measured on RK3588S

| | |
|---|---|
| one sentence → 3.3 s of audio, with Vocos | 0.90 s (real-time factor 0.27) |
| the 512-frame decoder, one call | 0.23 s of NPU |
| per-token mel vs the float model | mean abs error 0.05–0.10 log-mel, no duration off by a frame |
| synthesised speech through [`rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer) | transcribes back to its own text |

librknnrt 2.3.2, NPU driver 0.9.8, measured through RCDL's `TextToSpeech`.

## On RCDL's own NPU runtime

The `.rnpu` graphs load like the `.rknn` ones, through the same `TextToSpeech`.
They need RCDL 0.3.0 or newer and no librknnrt. The `hf download` lines under
[Use it](#use-it) fetch both builds; the `.rnpu` graphs alone are

```bash
curl -LO https://huggingface.co/ruisv/rcdl-matcha-tts/resolve/main/matcha_zh_en_enc_l128_fp16_rk3588.rnpu
curl -LO https://huggingface.co/ruisv/rcdl-matcha-tts/resolve/main/matcha_zh_en_dec_t512_fp16_rk3588.rnpu
```

plus the embedding table, token table and lexicon, which both builds share.
Pass the `.rnpu` paths (and Vocos's `.rnpu`) to `TextToSpeech.from_files` in
place of the `.rknn` ones. A program written for the `.rknn` files can also
switch without a change: keep both builds side by side and set
`RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine` then loads the `.rnpu`
beside it (the same name, extension changed), when there is one. `Engine.path`
says which file was loaded.

The model has no row in RCDL's benchmark table. RCDL's changelog records the
encoder at 8.4 ms a call (one NPU core of an RK3588S, fixed clocks) and the
512-frame decoder at 67.9 ms (RK3588S). On RCDL's runtime the decoder's `sin²`
polynomial runs as one lookup table in the convolution before it, its masked
GroupNorm as a per-channel scale and shift on the NPU with only the statistics
on the CPU, and its attention mask as the scores' run-time bias. RCDL's board
test suite, its speech synthesis tests included, gives the same results on both
builds.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
pip install -U huggingface_hub   # provides the hf command
hf download ruisv/rcdl-matcha-tts --local-dir tts
hf download ruisv/rcdl-vocos --local-dir tts
```

```python
import wave, numpy as np, rcdl

tts = rcdl.TextToSpeech.from_files(
    "tts/matcha_zh_en_enc_l128_fp16_rk3588.rknn", "tts/matcha_zh_en_dec_t512_fp16_rk3588.rknn",
    "tts/matcha_zh_en_embedding.npy", "tts/vocos_16k_t256_fp16_rk3588.rknn",
    "tts/matcha_zh_en_tokens.txt", "tts/matcha_zh_en_lexicon.txt")
pcm = np.asarray(tts.synthesize("今天天气很好，我们一起去公园散步吧。").pcm)
with wave.open("hello.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(tts.sample_rate)
    w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
```

## What to know before deploying

**The decoder has no `Sin` in it, though Matcha does.** The decoder's SnakeBeta
activation is `sin²(αx)`, and RK3588's NPU has no `Sin`. A plain build runs it
on the CPU 18 times per call, which is half of a 955 ms decoder. This build folds
the input onto [0, π/2] with nested `Abs`, which is exact, and evaluates a
polynomial there. On librknnrt the decoder then takes 253 ms and its mel is
unchanged.

**The decoder's padding mask is fixed.** The published export lets the padding
leak into the speech once the graph has a fixed 512-frame shape, by up to ~10
log-mel. This graph masks its GroupNorm and its attention past the valid frames.

**The token lookup stays on the CPU.** Token ids run to 2190, which fp16 cannot
represent exactly above 2048. That is why the embedding table ships as a `.npy`.

**Latin words are dropped by the front end**, as sherpa-onnx's front end for this
model does. Spell English words in Chinese characters if they must be spoken.

## Licence

The model card declares **Apache-2.0**, and the Matcha-TTS code is **MIT**. The
training data is not disclosed; check it before a commercial build, as the
banner above says. `matcha_zh_en_tokens.txt` and `matcha_zh_en_lexicon.txt` are
the sherpa-onnx packaging of the same model.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How the `.rknn` build is made, including the `sin²` rewrite, is in RCDL's
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech);
the compiler that makes the `.rnpu` builds, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).

## 中文说明

**Matcha-TTS 中英文语音合成（RK3588）**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要 PyTorch、不需要
导出 ONNX，也不需要 rknn-toolkit2。它是两个 fp16 计算图，每个都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同样的模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个面向这类板子上
视觉和语音的 C++17 / Python 库，NPU、RGA 和 VPU 串成一条零拷贝流水线。配合
[Vocos 声码器](https://huggingface.co/ruisv/rcdl-vocos)，从文字到 16 kHz 音频全部在板上完成。
上游是 Matcha-TTS 中英文模型（[ModelScope](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010)，
sherpa-onnx 打包为 `matcha-icefall-zh-en`），架构是
[Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS)。

> **按模型卡可以再分发，但商用前要先确认训练数据。** 模型卡声明 Apache-2.0，但没有说明用什么
> 数据训练。作者更早的中英文模型用的配方基于标贝数据集（BZNSYP，非商用），这个模型是否用了
> 这份数据并未说明。

### 文件

| 模型 | 内容 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `matcha_zh_en_enc_l128_fp16_rk3588` | 文本编码器 + 时长预测器，最多 128 个 token | 16.7 MB | 15.5 MB |
| `matcha_zh_en_dec_t512_fp16_rk3588` | 解码器，编译进三步流匹配，最多 512 帧（8.2 s） | 42.5 MB | 53.6 MB |

两种构建共用 `matcha_zh_en_embedding.npy`（token 嵌入表，在 CPU 上查表，1.6 MB）、
`matcha_zh_en_tokens.txt`（文本前端的 token 表，21 KB）和 `matcha_zh_en_lexicon.txt`（文本
前端的中文词典，1.3 MB）。RCDL 的前端复现了 sherpa-onnx 对这个模型的前端，在 100 个句子上
逐个 id 核对过：规范化标点、读出数字、切分句子，并按最长匹配查词典。时长、长度调节和解码器的
初始噪声在两个计算图之间由 CPU 完成。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，通过 RCDL 的
`TextToSpeech` 测量）：一句话 → 3.3 s 音频（含 Vocos）用时 0.90 s（实时率 0.27）；512 帧的
解码器一次调用占 NPU 0.23 s；与浮点模型相比，逐 token 的 mel 平均绝对误差 0.05–0.10
log-mel，没有任何时长差一帧；合成的语音经
[`rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer) 能转写回原文。

**`.rnpu`，自研运行时：** 这个模型不在 RCDL 的基准测试表里。据 RCDL 的变更日志，编码器一次
调用 8.4 ms（RK3588S 单个 NPU 核，固定频率），512 帧的解码器 67.9 ms（RK3588S）。在自研
运行时上，解码器的 `sin²` 多项式作为一张查找表在它前面的卷积里一起算；带掩码的 GroupNorm 在
NPU 上按通道缩放和平移，只有统计量在 CPU 上算；注意力掩码作为分数的运行时偏置。RCDL 的整套
板上测试（包括语音合成的测试）在两种构建上结果相同。

### 用法

用法见上面的代码。把两个 `.rnpu` 的路径（以及 Vocos 的 `.rnpu`）传给
`TextToSpeech.from_files`，代替 `.rknn` 路径即可（`hf download` 会把两种构建都下载下来）；
需要 RCDL 0.3.0 或更新版本。已经按 `.rknn` 写好的程序也可以不改：把两种构建放在同一目录，
设置 `RCDL_OPEN_NPU=1`，传给 `Engine` 的每个 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`；
`Engine.path` 会告诉你实际加载的是哪个文件。

### 部署前要知道的

- **解码器里没有 `Sin`，尽管 Matcha 本身有。** 解码器的 SnakeBeta 激活是 `sin²(αx)`，而
  RK3588 的 NPU 没有 `Sin`。普通构建每次调用要在 CPU 上跑它 18 次，占了 955 ms 解码器的一半。
  这里用嵌套的 `Abs` 把输入折到 [0, π/2]（这一步是精确的），再在这个区间上算多项式。在
  librknnrt 上，解码器因此降到 253 ms，mel 不变。
- **解码器的填充掩码已经修好。** 公开的导出在计算图固定为 512 帧后，会让填充部分泄漏进语音，
  最多差约 10 log-mel；这个图在有效帧之后对 GroupNorm 和注意力做了掩码。
- **token 查表留在 CPU 上。** token id 最大到 2190，fp16 无法精确表示 2048 以上的整数，所以
  嵌入表以 `.npy` 发布。
- **前端会丢掉拉丁字母的词**，和 sherpa-onnx 对这个模型的前端一样。英文词如果必须读出来，
  请用汉字拼写。

### 许可证

模型卡声明 **Apache-2.0**，Matcha-TTS 的代码是 **MIT**。训练数据未公开，商用前请先确认，见
上面的提示。`matcha_zh_en_tokens.txt` 和 `matcha_zh_en_lexicon.txt` 是同一模型的 sherpa-onnx
打包。**RCDL 本身是 Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它
自己的编译器生成的任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。`.rknn` 的
构建方法（包括 `sin²` 改写）见
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech)，生成 `.rnpu`
的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

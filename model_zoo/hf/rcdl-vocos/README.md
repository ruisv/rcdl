---
license: apache-2.0
library_name: rcdl
pipeline_tag: text-to-speech
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- vocoder
- vocos
- speech
---

# Vocos 16 kHz for RK3588: mel spectrogram to waveform

A compiled model for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no rknn-toolkit2. It comes in two builds, both fp16. The `.rknn` is
built with rknn-toolkit2 2.3.2 for Rockchip's runtime, librknnrt. The `.rnpu`
is the same model compiled by RCDL's own compiler, for
[RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library for vision and speech on these boards; the NPU, RGA and
VPU run as one zero-copy pipeline. It is the vocoder of
[Matcha-TTS zh-en](https://huggingface.co/ruisv/rcdl-matcha-tts).

Upstream: `vocos-16khz-univ`, published with Matcha-TTS zh-en by the same author
([ModelScope](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010)),
on the [Vocos](https://github.com/gemelo-ai/vocos) architecture.

> [!TIP]
> **Redistributable, including commercially.** The model card declares
> Apache-2.0 and the Vocos code is MIT. The training data is not disclosed,
> which is a gap rather than a known restriction. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `vocos_16k_t256_fp16_rk3588.rknn` | `mels [1,80,256]` → log-magnitude and raw phase, each `[1,513,256]` | 26.6 MB |
| `vocos_16k_t256_fp16_rk3588.rnpu` | the same model, fp16, for RCDL's own runtime | 26.4 MB |

The graph stops at the head. RCDL runs the rest on the CPU: exp and clip,
cos/sin of the phase, and a centred inverse STFT (n_fft 1024, hop 256). It also
cuts a mel of any length into 256-frame windows that overlap by 32 frames on
each side. The receptive field is 27 frames, so the seams are exact.

## Measured on RK3588S

| | |
|---|---|
| 3 s of mel → waveform | 53 ms, 26 ms of it NPU |
| spectral distance to the float model, audible cells | 0.17–0.32 dB |

librknnrt 2.3.2, NPU driver 0.9.8, measured through RCDL's `VocosVocoder`.

## On RCDL's own NPU runtime

The `.rnpu` loads like the `.rknn`, through the same `VocosVocoder`. It needs
RCDL 0.3.0 or newer and no librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-vocos/resolve/main/vocos_16k_t256_fp16_rk3588.rnpu
```

```python
import rcdl

voc = rcdl.VocosVocoder("vocos_16k_t256_fp16_rk3588.rnpu")   # then as below
```

A program written for the `.rknn` can switch without a change: keep both builds
side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine`
then loads the `.rnpu` beside it (the same name, extension changed), when there
is one. `Engine.path` says which file was loaded.

The model has no row in RCDL's benchmark table. RCDL's changelog records one
256-frame call at 12.6 ms on an RK3588S, with its linear layers and their
activations on the NPU and nothing going to the CPU between them. RCDL's board
test suite, its vocoder tests included, gives the same results on both builds.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-vocos/resolve/main/vocos_16k_t256_fp16_rk3588.rknn
```

```python
import numpy as np, rcdl

voc = rcdl.VocosVocoder("vocos_16k_t256_fp16_rk3588.rknn")
mel = np.load("mel.npy")                 # (80, frames) natural-log mel, 16 kHz, hop 256
pcm = voc.synthesize(mel)                # float32 PCM, 256 samples per frame
```

For speech from text, use `rcdl.TextToSpeech` with
[`ruisv/rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts), which
drives this vocoder itself.

## What to know before deploying

**cos/sin stay outside the graph.** Raw phase spans about ±42 rad, which a
reduced-precision graph cannot hold well enough for cos/sin to come out right.
The head's outputs are carried out as they are, and the trigonometry runs in
float on the CPU.

## Licence

The model card declares **Apache-2.0**, and the Vocos code is **MIT**. The
training data is not disclosed.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How the `.rknn` build is made is in RCDL's
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech);
the compiler that makes the `.rnpu` build, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).

## 中文说明

**Vocos 16 kHz（RK3588）：从 mel 频谱到波形**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX，
也不需要 rknn-toolkit2。它有两种构建，都是 fp16：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个面向这类板子上
视觉和语音的 C++17 / Python 库，NPU、RGA 和 VPU 串成一条零拷贝流水线。它是
[Matcha-TTS 中英文模型](https://huggingface.co/ruisv/rcdl-matcha-tts)的声码器。上游是同一
作者随 Matcha-TTS 中英文模型发布的 `vocos-16khz-univ`
（[ModelScope](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010)），架构是
[Vocos](https://github.com/gemelo-ai/vocos)。**可以再分发，包括商用**：模型卡声明
Apache-2.0，Vocos 的代码是 MIT；训练数据未公开，这是信息缺失，而不是已知的限制。

### 文件

| 文件 | 内容 | 大小 |
|---|---|---|
| `vocos_16k_t256_fp16_rk3588.rknn` | `mels [1,80,256]` → 对数幅度和原始相位，各为 `[1,513,256]` | 26.6 MB |
| `vocos_16k_t256_fp16_rk3588.rnpu` | 同一个模型，fp16，给自研运行时用 | 26.4 MB |

计算图停在输出头。其余部分由 RCDL 在 CPU 上完成：取指数并截断、对相位求 cos/sin、居中的
逆 STFT（n_fft 1024，hop 256）。它还把任意长度的 mel 切成 256 帧的窗口，每侧重叠 32 帧；
模型的感受野是 27 帧，所以拼接处是精确的。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，通过 RCDL 的
`VocosVocoder` 测量）：3 s 的 mel → 波形用时 53 ms，其中 NPU 26 ms；在可听的时频单元上，
与浮点模型的频谱距离为 0.17–0.32 dB。

**`.rnpu`，自研运行时：** 这个模型不在 RCDL 的基准测试表里。据 RCDL 的变更日志，在 RK3588S
上一次 256 帧的调用为 12.6 ms，线性层及其激活都在 NPU 上，中间没有任何部分回到 CPU。RCDL 的
整套板上测试（包括声码器的测试）在两种构建上结果相同。

### 用法

用法见上面的代码，把其中的 `.rknn` 换成 `.rnpu` 即可，`VocosVocoder` 照用；需要 RCDL 0.3.0
或更新版本。已经按 `.rknn` 写好的程序也可以不改：把两种构建放在同一目录，设置
`RCDL_OPEN_NPU=1`，传给 `Engine` 的 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`；
`Engine.path` 会告诉你实际加载的是哪个文件。要从文字合成语音，用 `rcdl.TextToSpeech` 配合
[`ruisv/rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts)，它会自己驱动这个
声码器。

### 部署前要知道的

**cos/sin 留在图外。** 原始相位的范围约为 ±42 rad，降低精度的计算图保不住足够的精度让 cos/sin
算对。输出头的结果原样带出，三角函数在 CPU 上用浮点计算。

### 许可证

模型卡声明 **Apache-2.0**，Vocos 的代码是 **MIT**；训练数据未公开。**RCDL 本身是
Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的
任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。`.rknn` 的构建方法见
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech)，生成 `.rnpu`
的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

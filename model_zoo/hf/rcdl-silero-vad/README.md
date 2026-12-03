---
license: mit
library_name: rcdl
pipeline_tag: voice-activity-detection
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- vad
- silero
- speech
---

# Silero VAD v6 for RK3588: voice activity detection

A compiled model for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no rknn-toolkit2. It comes in two builds, both fp16. The `.rknn` is
built with rknn-toolkit2 2.3.2 for Rockchip's runtime, librknnrt. The `.rnpu`
is the same model compiled by RCDL's own compiler, for
[RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library for vision and speech on these boards; the NPU, RGA and
VPU run as one zero-copy pipeline.

Upstream: [Silero VAD](https://github.com/snakers4/silero-vad) v6.2.3, 16 kHz.

> [!TIP]
> **Redistributable, including commercially.** Silero VAD is MIT on the code
> and on the published weights. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `silero_vad_16k_fp16_rk3588.rknn` | one 32 ms chunk → speech probability, LSTM state carried in and out | 0.6 MB |
| `silero_vad_16k_fp16_rk3588.rnpu` | the same model, fp16, for RCDL's own runtime | 0.5 MB |

The graph starts at the magnitude spectrum: `mag [1,129,4]` plus the LSTM state
`h`, `c [1,128]`, giving `prob [1,1]` and the new state. RCDL computes the STFT
on the CPU: 64 samples of context, 512 new and 64 reflected, cut into four
periodic-Hann frames of 256. It also carries the state from chunk to chunk.

## Measured on RK3588S

| | |
|---|---|
| one 32 ms chunk, STFT + NPU + state | 0.83 ms (real-time factor 0.026) |
| probability vs the float model | mean \|Δ\| 0.0010, max 0.015 |
| speech / non-speech decisions vs the float model | 100% agree |

librknnrt 2.3.2, NPU driver 0.9.8, measured through RCDL's `SileroVad` on a
board under its default governors.

## On RCDL's own NPU runtime

The `.rnpu` loads like the `.rknn`, through the same `SileroVad`. It needs RCDL
0.3.0 or newer and no librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-silero-vad/resolve/main/silero_vad_16k_fp16_rk3588.rnpu
```

```python
import rcdl

seg = rcdl.VadSegmenter(rcdl.SileroVad("silero_vad_16k_fp16_rk3588.rnpu"))   # then as below
```

A program written for the `.rknn` can switch without a change: keep both builds
side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine`
then loads the `.rnpu` beside it (the same name, extension changed), when there
is one. `Engine.path` says which file was loaded.

The model has no row in RCDL's benchmark table, and no separate measurement of
its own. RCDL's board test suite, its VAD tests included, gives the same results
on both builds.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-silero-vad/resolve/main/silero_vad_16k_fp16_rk3588.rknn
```

```python
import wave, numpy as np, rcdl

seg = rcdl.VadSegmenter(rcdl.SileroVad("silero_vad_16k_fp16_rk3588.rknn"))
with wave.open("speech.wav") as w:                 # 16 kHz mono PCM16
    pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
for s in seg.segments(pcm):
    print(f"speech {s.start / 16000:.2f} - {s.end / 16000:.2f} s")
```

`seg.feed(block)` takes audio of any length as it arrives and returns the
utterances that closed during that call, so the same object serves a live
microphone. Each segment's `pcm` is ready for speech recognition
([`ruisv/rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer)).

## What to know before deploying

**The STFT stays outside the graph on purpose.** In the graph, squaring the real
and imaginary parts puts power spectra at a range of about 5000. A
reduced-precision build loses the quiet bins there, and the probability drifts
mid-sentence. Feeding the magnitude avoids that.

**The segmenter's defaults were chosen on noisy speech.** Threshold 0.5, 250 ms
to open, 300 ms to close, 30 ms padding and 20 s at most per segment. These
were tuned on AISHELL sessions at 10 and 0 dB SNR plus MUSAN noise. They give
no false segments on pure noise, and declare the end of speech a median 0.36 s
after the speaker stops. Change them through `rcdl.VadConfig`.

## Licence

MIT, on the Silero VAD code and on the published weights these builds are
converted from.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How the `.rknn` build is made is in RCDL's
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech);
the compiler that makes the `.rnpu` build, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).
The input contract is in
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md#speech).

## 中文说明

**Silero VAD v6（RK3588）：语音活动检测**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX，
也不需要 rknn-toolkit2。它有两种构建，都是 fp16：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个面向这类板子上
视觉和语音的 C++17 / Python 库，NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[Silero VAD](https://github.com/snakers4/silero-vad) v6.2.3，16 kHz。**可以再分发，包括
商用**：Silero VAD 的代码和公开权重都是 MIT。

### 文件

| 文件 | 内容 | 大小 |
|---|---|---|
| `silero_vad_16k_fp16_rk3588.rknn` | 一个 32 ms 的音频块 → 语音概率，LSTM 状态传入传出 | 0.6 MB |
| `silero_vad_16k_fp16_rk3588.rnpu` | 同一个模型，fp16，给自研运行时用 | 0.5 MB |

计算图从幅度谱开始：输入 `mag [1,129,4]` 加上 LSTM 状态 `h`、`c [1,128]`，输出
`prob [1,1]` 和新的状态。RCDL 在 CPU 上做 STFT：64 个样本的上下文、512 个新样本和 64 个
反射样本，切成四个 256 点的周期 Hann 帧；它还负责在块与块之间传递状态。

### 实测

**`.rknn`，官方运行时**（librknnrt 2.3.2，NPU 驱动 0.9.8，通过 RCDL 的 `SileroVad` 测量，
板子用默认调频策略）：一个 32 ms 的块（STFT + NPU + 状态）0.83 ms（实时率 0.026）；
与浮点模型相比，概率的平均绝对差 0.0010、最大 0.015；语音 / 非语音的判定 100% 一致。

**`.rnpu`，自研运行时：** 这个模型不在 RCDL 的基准测试表里，也没有单独的测量。RCDL 的整套
板上测试（包括 VAD 的测试）在两种构建上结果相同。

### 用法

用法见上面的代码，把其中的 `.rknn` 换成 `.rnpu` 即可，`SileroVad` 照用；需要 RCDL 0.3.0 或
更新版本。已经按 `.rknn` 写好的程序也可以不改：把两种构建放在同一目录，设置
`RCDL_OPEN_NPU=1`，传给 `Engine` 的 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`；
`Engine.path` 会告诉你实际加载的是哪个文件。`seg.feed(block)` 接受随到随喂、任意长度的音频，
返回这次调用里结束的语音段，所以同一个对象也能用于实时麦克风；每段的 `pcm` 可以直接交给语音
识别（[`ruisv/rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer)）。

### 部署前要知道的

- **STFT 故意放在图外。** 在图里对实部和虚部求平方，会让功率谱的范围达到约 5000；降低精度的
  构建会在这里丢掉安静的频点，概率在句子中途漂移。直接输入幅度谱就避免了这个问题。
- **分段器的默认值是在嘈杂语音上选的。** 阈值 0.5，250 ms 开启，300 ms 关闭，前后各补
  30 ms，每段最长 20 s。这些值是在 AISHELL 录音叠加 MUSAN 噪声、信噪比 10 dB 和 0 dB 的条件
  下调出来的：在纯噪声上不产生误报的语音段，说话人停下后中位数 0.36 s 判定语音结束。可通过
  `rcdl.VadConfig` 修改。

### 许可证

MIT，适用于 Silero VAD 的代码和这些构建所来自的公开权重。**RCDL 本身是 Apache-2.0，与这些
条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的任何 `.rnpu`。上面的
许可证只适用于这些权重和这些编译好的文件。`.rknn` 的构建方法见
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech)，生成 `.rnpu`
的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)，
输入约定见 [`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md#speech)。

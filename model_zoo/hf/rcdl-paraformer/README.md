---
license: other
license_name: funasr-model-license
license_link: https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
library_name: rcdl
pipeline_tag: automatic-speech-recognition
language:
- zh
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- asr
- paraformer
- funasr
- speech
---

# Paraformer-large (Chinese) for RK3588: speech recognition

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
FunASR, no ONNX export, no rknn-toolkit2. Three fp16 stages, each in two builds.
The `.rknn` stages are built with rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt. The `.rnpu` stages are the same models compiled by RCDL's own
compiler, for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library for vision and speech on these boards; the NPU, RGA and
VPU run as one zero-copy pipeline.

Upstream: FunASR
[`iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`](https://modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404),
Paraformer-large, a non-autoregressive model for Mandarin with a vocabulary of
8404 tokens.

> [!TIP]
> **Redistributable, including commercially, with attribution.** The FunASR
> Model License lets you use, copy, modify and share the weights, provided the
> source, the authors and the model's name are kept. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `paraformer_encoder_fp16_rk3588.rknn` | SANM encoder: `[1,400,560]` LFR features → `[1,400,512]` | 318.4 MB |
| `paraformer_predictor_fp16_rk3588.rknn` | CIF predictor: per-frame weights `[1,401]` + hidden `[1,401,512]` | 2.3 MB |
| `paraformer_decoder_fp16_rk3588.rknn` | decoder: context, token count, bias, acoustic embeddings → logits `[1,100,8404]` | 118.3 MB |
| `paraformer_encoder_fp16_rk3588.rnpu` | the same encoder, fp16, for RCDL's own runtime | 356.7 MB |
| `paraformer_predictor_fp16_rk3588.rnpu` | the same predictor, fp16, for RCDL's own runtime | 1.5 MB |
| `paraformer_decoder_fp16_rk3588.rnpu` | the same decoder, fp16, for RCDL's own runtime | 135.8 MB |
| `paraformer_{encoder,predictor,decoder}_t100_fp16_rk3588.{rknn,rnpu}` | the same three stages for a 6 s window: `[1,100,560]` in, `[1,40,8404]` out | 311.1 / 1.7 / 117.4 MB (`.rknn`), 322.8 / 1.5 / 122.1 MB (`.rnpu`) |
| `paraformer_tokens_8404.json` | the vocabulary | 91 KB |
| `paraformer_am.mvn` | CMVN statistics for the front end | 11 KB |

One call handles one utterance of up to 24 s (400 LFR frames) and up to 100
tokens. The `_t100` stages are the same model for utterances of up to 6 s (100
frames, 40 tokens); see [Two windows](#two-windows). The pieces between the stages run on the CPU in RCDL: the front end
(Kaldi fbank, LFR 7/6, CMVN), continuous integrate-and-fire between predictor
and decoder, and the argmax decode.

## Measured on RK3588S

| | |
|---|---|
| one 2.7–3.9 s utterance → text | 0.76 s, 0.50 s of it the encoder |
| the four AISHELL-1 reference clips | identical to FunASR's own transcription, character for character |
| a sentence synthesised by [`rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts) | transcribes back to its own text |

librknnrt 2.3.2, NPU driver 0.9.8, measured through RCDL's `ParaformerAsr`.
The time is the fixed 24 s window's: a short command costs what a long sentence
costs, unless the 6 s window is there too.

## Two windows

A fixed window costs the same for a one-second command as for its whole length.
The `_t100` stages are the same model exported for a 6 s window. With RCDL 0.9.0
or newer, `ParaformerAsr.from_files` adds them when they are beside the 24 s
stages, and each utterance runs on the smallest window it fits. An utterance
that fires all 40 of the short window's tokens runs again on the long one.

| one 2.7–3.9 s utterance → text, RK3588S | 24 s window | 6 s window |
|---|---|---|
| `.rknn`, librknnrt 2.3.2 | 605–656 ms | 153–178 ms |
| `.rnpu`, RCDL's runtime | 401–436 ms | 109–136 ms |

The four AISHELL-1 clips give the same text on both windows, the same as FunASR's
own. The encoder sees the zero padding after an utterance as audio, so a shorter
window can change a transcript where the padding mattered: on a 5.9 s English
LibriSpeech clip the 6 s window read "we are" where the 24 s window read "we're"
(the reference says "we are"). In RCDL's voice assistant demo, the time from the
end of a request to the first audio of the reply went from 1.84 s to 1.23 s
(`.rknn`) and 1.02 s (`.rnpu`).

## On RCDL's own NPU runtime

The `.rnpu` stages load like the `.rknn` ones, through the same `ParaformerAsr`.
They need RCDL 0.3.0 or newer and no librknnrt. The `hf download` line under
[Use it](#use-it) fetches both builds; the `.rnpu` stages alone are

```bash
for s in encoder predictor decoder; do
  curl -LO https://huggingface.co/ruisv/rcdl-paraformer/resolve/main/paraformer_${s}_fp16_rk3588.rnpu
done
```

plus `paraformer_tokens_8404.json` and `paraformer_am.mvn`, which both builds
share. Pass the three `.rnpu` paths to `ParaformerAsr.from_files` in place of
the `.rknn` ones. A program written for the `.rknn` files can also switch
without a change: keep both builds side by side and set `RCDL_OPEN_NPU=1`.
Every `.rknn` path given to `Engine` then loads the `.rnpu` beside it (the same
name, extension changed), when there is one. `Engine.path` says which file was
loaded.

The model has no row in RCDL's benchmark table. RCDL's changelog records, on one
NPU core of an RK3588S at fixed clocks, the encoder at 339.8 ms a call and the
decoder at 51.8 ms. On RCDL's runtime the encoder's LayerNorms, residual
additions and attention run on the NPU, and the decoder's 8404-way output layer
too. RCDL's board test suite, its speech recognition tests included, gives the
same results on both builds.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
pip install -U huggingface_hub   # provides the hf command
hf download ruisv/rcdl-paraformer --local-dir paraformer   # or curl each file from resolve/main/
```

```python
import wave, numpy as np, rcdl

asr = rcdl.ParaformerAsr.from_files(
    "paraformer/paraformer_encoder_fp16_rk3588.rknn",
    "paraformer/paraformer_predictor_fp16_rk3588.rknn",
    "paraformer/paraformer_decoder_fp16_rk3588.rknn",
    "paraformer/paraformer_tokens_8404.json", "paraformer/paraformer_am.mvn")
with wave.open("utterance.wav") as w:              # 16 kHz mono PCM16
    pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
r = asr.transcribe(pcm)
print(r.text, "(truncated)" if r.truncated else "")
```

Longer recordings go through a VAD first
([`ruisv/rcdl-silero-vad`](https://huggingface.co/ruisv/rcdl-silero-vad)), one
utterance per call.

## What to know before deploying

**The encoder carries its residual stream at 1/32, and it has to.** Paraformer's
49 SANM blocks add into one residual stream that passes 500 000 in the last
third of the encoder. fp16 stops at 65 504, so a plain fp16 build returns NaN.
CIF then counts zero tokens and every transcript is empty, with no error. Every
block reads the stream through a LayerNorm, which does not care about scale, so
this build scales the stream and every branch added into it by 1/32. The float
output is unchanged bit for bit.

**CIF runs on the CPU so the tail lands at the true end of speech.** The
predictor stops at the per-frame weights. The tail weight (0.45) that lets the
last token fire is added at the last real frame, not at the end of the padding.

**There is no resampler.** The input must already be 16 kHz mono. Audio longer
than 24 s is cut and `truncated` is set on the result.

## Licence

**FunASR Model License 1.1.** You may use, copy, modify and share these weights.
You must attribute the source and authors and keep the model's name: this is
Alibaba's FunASR Paraformer-large, converted for RK3588 by RCDL. The ModelScope
card declares Apache-2.0 for the model. The training data, in-house Mandarin
audio, is not disclosed.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

The export and the `.rknn` conversion are in RCDL's
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech).
That covers the three-stage split, the residual rescale, and the check against
FunASR. The compiler that makes the `.rnpu` builds is in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).

## 中文说明

**Paraformer-large 中文语音识别（RK3588）**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要 FunASR、不需要
导出 ONNX，也不需要 rknn-toolkit2。模型分三段，都是 fp16，每段都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同样的模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个面向这类板子上
视觉和语音的 C++17 / Python 库，NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是 FunASR 的
[`iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`](https://modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404)：
Paraformer-large，非自回归的普通话识别模型，词表 8404 个 token。**可以再分发，包括商用，
但要署名**：FunASR 模型许可允许使用、复制、修改和分享权重，前提是保留来源、作者和模型名称。

### 文件

| 模型 | 内容 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `paraformer_encoder_fp16_rk3588` | SANM 编码器：`[1,400,560]` LFR 特征 → `[1,400,512]` | 318.4 MB | 356.7 MB |
| `paraformer_predictor_fp16_rk3588` | CIF 预测器：逐帧权重 `[1,401]` + 隐状态 `[1,401,512]` | 2.3 MB | 1.5 MB |
| `paraformer_decoder_fp16_rk3588` | 解码器：上下文、token 数、偏置、声学嵌入 → logits `[1,100,8404]` | 118.3 MB | 135.8 MB |

两种构建共用 `paraformer_tokens_8404.json`（词表，91 KB）和 `paraformer_am.mvn`（前端的
CMVN 统计量，11 KB）。一次调用处理一句不超过 24 s（400 个 LFR 帧）、不超过 100 个 token
的语音。各段之间的部分由 RCDL 在 CPU 上完成：前端（Kaldi fbank、LFR 7/6、CMVN）、预测器
与解码器之间的连续积分发放（CIF），以及 argmax 解码。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，通过 RCDL 的
`ParaformerAsr` 测量）：一句 2.7–3.9 s 的语音转成文字用时 0.76 s，其中编码器 0.50 s；四条
AISHELL-1 参考音频的转写与 FunASR 自己的结果逐字相同；
[`rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts) 合成的句子能转写回原文。
耗时取决于固定的 24 s 窗口：没有 6 s 窗口时，一条短指令和一句长句花的时间一样。

**两个窗口：** `_t100` 三段是同一个模型按 6 s 窗口（100 帧、40 个 token）导出的构建，大小
`.rknn` 311.1 / 1.7 / 117.4 MB、`.rnpu` 322.8 / 1.5 / 122.1 MB。RCDL 0.9.0 及以上版本的
`ParaformerAsr.from_files` 发现它们在 24 s 三段旁边时会自动加上，每句话用能装下它的最小窗口；
用满了短窗口全部 40 个 token 的句子再用长窗口跑一遍。RK3588S 上一句 2.7–3.9 s 的语音：`.rknn`
从 605–656 ms 降到 153–178 ms，`.rnpu` 从 401–436 ms 降到 109–136 ms；四条 AISHELL-1 音频在两种
窗口上的转写相同，都与 FunASR 一致。编码器把语音之后的补零也当作音频，所以窗口变短可能改变
补零有影响的转写：一段 5.9 s 的英文 LibriSpeech 音频，6 s 窗口识别为 "we are"，24 s 窗口为
"we're"（参考文本是 "we are"）。RCDL 的语音助手演示里，从请求说完到回复的第一段音频从 1.84 s
降到 1.23 s（`.rknn`）和 1.02 s（`.rnpu`）。

**`.rnpu`，自研运行时：** 这个模型不在 RCDL 的基准测试表里。据 RCDL 的变更日志，在 RK3588S
的单个 NPU 核上、固定频率下，编码器一次调用 339.8 ms，解码器 51.8 ms。在自研运行时上，
编码器的 LayerNorm、残差加法和注意力都在 NPU 上运行，解码器 8404 路的输出层也是。RCDL 的整套
板上测试（包括语音识别的测试）在两种构建上结果相同。

### 用法

用法见上面的代码。把三段 `.rnpu` 的路径传给 `ParaformerAsr.from_files`，代替 `.rknn` 路径
即可（`hf download` 会把两种构建都下载下来）；需要 RCDL 0.3.0 或更新版本。已经按 `.rknn`
写好的程序也可以不改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给 `Engine` 的每个
`.rknn` 路径就会改为加载旁边同名的 `.rnpu`；`Engine.path` 会告诉你实际加载的是哪个文件。
更长的录音先过 VAD（[`ruisv/rcdl-silero-vad`](https://huggingface.co/ruisv/rcdl-silero-vad)），
每次调用处理一句。

### 部署前要知道的

- **编码器以 1/32 的比例承载残差流，而且必须这样。** Paraformer 的 49 个 SANM 块都加进同一条
  残差流，在编码器的后三分之一超过 500 000；fp16 的上限是 65 504，普通的 fp16 构建会返回
  NaN，CIF 于是数出零个 token，每条转写都是空的，而且不报错。每个块都经过 LayerNorm 读这条
  残差流，LayerNorm 不在乎尺度，所以这个构建把残差流和加进来的每条分支都缩放 1/32；浮点输出
  逐位不变。
- **CIF 放在 CPU 上，好让尾部落在真正的语音结束处。** 预测器只算到逐帧权重；让最后一个 token
  触发的尾部权重（0.45）加在最后一个真实帧上，而不是填充的末尾。
- **没有重采样器。** 输入必须已经是 16 kHz 单声道；超过 24 s 的音频会被截断，并在结果上设置
  `truncated`。

### 许可证

**FunASR Model License 1.1。** 可以使用、复制、修改和分享这些权重，但必须注明来源和作者并
保留模型名称：这是阿里巴巴 FunASR 的 Paraformer-large，由 RCDL 转换到 RK3588。ModelScope
上的模型卡声明模型为 Apache-2.0。训练数据是未公开的内部普通话音频。**RCDL 本身是
Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的
任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。导出和 `.rknn` 转换见
[`model_zoo/speech/`](https://github.com/ruisv/rcdl/tree/main/model_zoo/speech)（三段拆分、
残差缩放以及与 FunASR 的对照检查），生成 `.rnpu` 的编译器见
[`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

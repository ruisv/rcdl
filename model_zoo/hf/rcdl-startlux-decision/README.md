---
license: cc-by-nc-4.0
library_name: rcdl
base_model:
- startlux-models/StartLux-Decision-v1.1-0.8B-Instant
- startlux-models/StartLux-Decision-v1.1-2B-Instant
- startlux-models/StartLux-Decision-v1.1-4B-AutoThink
base_model_relation: quantized
pipeline_tag: text-classification
language:
- en
tags:
- rnpu
- rockchip
- rk3588
- rk3576
- npu
- edge
- llm
- decision-model
- classification
- non-commercial
---

# StartLux-Decision v1.1 for RCDL

**Noncommercial use only.** The converted weights retain StartLux Labs’ [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). Credit StartLux Labs when sharing the model. Contact [StartLux Labs](https://huggingface.co/startlux-models) for commercial licensing.

**仅限非商业用途。** 权重由 RCDL 转换，沿用 StartLux Labs 的 CC BY-NC 4.0 许可，分发时必须署名。商用请向原作者另行取得授权。每个目录均附原始 LICENSE、NOTICE 和本次转换说明 NOTICE.md。

These **text-only** W8 models evaluate typed questions about a state supplied as text or JSON. Use `choice` for a list of options, `noul` for yes/no, or `score` for a rating. The Instant models return decisions in one pass. The AutoThink model can generate a short reasoning sequence before deciding. These downloads do not include vision encoders.

| Model directory | Original checkpoint | Download |
|---|---|---:|
| `startlux-decision-v1.1-0.8b-instant-w8/` | [StartLux-Decision-v1.1-0.8B-Instant · 6496ae64](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-0.8B-Instant/tree/6496ae641cc71b149ce9dad69bd97f2a44e7bf11) | 790 MB |
| `startlux-decision-v1.1-2b-instant-w8/` | [StartLux-Decision-v1.1-2B-Instant · f1e6cd14](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-2B-Instant/tree/f1e6cd147dda82c9ffa3e8e725d5c1f175566fb1) | 1.96 GB |
| `startlux-decision-v1.1-4b-autothink-w8/` | [StartLux-Decision-v1.1-4B-AutoThink · 23dd4c51](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-4B-AutoThink/tree/23dd4c513ef387705bb13fd8caadc2d5c863082f) | 4.23 GB |

## Run a decision

Use RCDL 0.14.0 or later on a supported Linux aarch64 board. See the [installation guide](https://docs.rcdl.org/en/install/) for driver and permission requirements. Download the directory of the model you want.

```bash
conda create -n decision -c https://mirrors.ruis.ai/conda -c conda-forge "librcdl>=0.14.0" huggingface_hub
conda activate decision
hf download ruisv/rcdl-startlux-decision --include "startlux-decision-v1.1-0.8b-instant-w8/*" --local-dir .
```

Save this request as `request.json`.

```json
{
  "state": "The delivery is delayed by two days.",
  "questions": {
    "late": {"type": "noul", "instructions": "Is the delivery late?"}
  },
  "think_mode": "never",
  "none_check": false
}
```

```bash
rcdl-cli -m startlux-decision-v1.1-0.8b-instant-w8 --decide request.json
```

The 0.8B model returned approximately 0.839 in `answers.late.noul` for this request on RK3576. This is a model score, not a guarantee. The response also includes token counts under `usage`. For the 4B download, pass `--space-split 12` to use two NPU address spaces. Your driver must support the second address space. See the [decision API and examples](https://docs.rcdl.org/en/llm/#rcdl-cli-without-python).

## Measurements

On an RK3576 board with 16 GB memory, a 950 MHz NPU, 2,736 MHz DDR and the CPU performance governor, we compared the W8 decisions against the original FP32 model on the same 1,900 text questions per model. Agreement measures how often the two versions selected the same answer. It does not measure whether the decision was correct. For latency, we sent a single question with a fixed input length, disabled thinking, warmed up once and took the median of three calls, excluding model load.

| Model | Decision agreement | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---:|---:|---:|---:|
| 0.8B Instant | 98.21% | 0.99 s | 5.26 s | 60.05 s |
| 2B Instant | 98.79% | 1.31 s | 6.55 s | 65.07 s |
| 4B AutoThink, first pass | 99.05% | 3.10 s | 13.51 s | 57.01 s |

These measurements use the first readout with thinking disabled. We used `--space-split 12` for the 4B model and one address space for each Instant model. On the 4B model, the initial decision to think or answer immediately agreed with the FP32 reference on 1,872 of 1,900 requests (98.53%). We separately ran 40 requests in automatic mode. All returned the expected answer structure and 8 triggered thinking.

The timings above cover the first decision only. In automatic mode the 8 requests that triggered additional reasoning generated 503 to 3,572 tokens each, which can take several minutes on a board. Use `"think_mode": "never"` if you need a single pass.

## 中文说明

本仓库提供三款纯文本决策模型。输入一段文本或 JSON 状态，再提交选择、是非或评分问题。Instant 一次前向计算即可返回答案。AutoThink 在不确定时可以先生成一段思考。上面的例子判断货物是否延期，`answers.late.noul` 是回答“是”的概率。

使用 RCDL 0.14.0 或更新版本。下载时指定一个目录即可。4B 请加 `--space-split 12`，需要驱动支持第二个 NPU 地址空间。上表列出 RK3576 上与原版 FP32 决策的一致率，以及三个输入长度下单次决策的耗时中位数。实测关闭思考，不含模型加载时间。上述 4B 单次决策速度不包含额外思考。在自动模式的 40 个测试请求里，有 8 个触发思考，各生成 503 到 3,572 个 token，可能需要数分钟。要只做一遍决策，请使用 `"think_mode": "never"`。当前包没有视觉编码器。[安装说明](https://docs.rcdl.org/install/) · [命令行示例](https://docs.rcdl.org/llm/#rcdl-cli不用-python)

## Attribution

Copyright 2026 StartLux Labs. RCDL converted the original weights to int8 with per-output-channel scales and rearranged them for the RCDL engine. StartLux Labs did not produce or endorse these conversions. Each directory contains its original LICENSE and NOTICE, the conversion notes, tokenizer, model manifest and decision configuration. The original notices describe which files retain Apache-2.0 terms.

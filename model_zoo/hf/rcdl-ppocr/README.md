---
license: apache-2.0
library_name: rcdl
base_model:
- PaddlePaddle/PP-OCRv4_mobile_det
- PaddlePaddle/PP-OCRv4_mobile_rec
- PaddlePaddle/PP-OCRv5_mobile_det
- PaddlePaddle/PP-OCRv5_server_rec
- PaddlePaddle/PP-OCRv6_medium_det
- PaddlePaddle/PP-OCRv6_medium_rec
pipeline_tag: image-to-text
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- ocr
- text-detection
- text-recognition
---

# PP-OCR v4 · v5 · v6 for RK3588: text detection, direction and recognition

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
Paddle export, no calibration, no rknn-toolkit2. Every model comes in two builds.
The `.rknn` is built with rknn-toolkit2 2.3.2 for Rockchip's runtime, librknnrt.
The `.rnpu` is the same model compiled by RCDL's own compiler, for
[RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library that drives the NPU, RGA and VPU on these boards as one
zero-copy pipeline.

Upstream: [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR): PP-OCRv4
mobile, PP-OCRv5 (mobile detection, server recognition) and PP-OCRv6 medium.

> [!TIP]
> **Redistributable, including commercially.** PaddleOCR is Apache-2.0 on the
> code and on every one of these models' cards. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `ppocrv6_medium_det_rk3588.rknn` | text detection (DBNet), 480×480, int8 | 17.0 MB |
| `ppocrv6_medium_rec_logits_rk3588.rknn` | text recognition, 48×320, fp16, emits logits | 38.3 MB |
| `ppocrv5_det_rk3588.rknn` | text detection, v5 mobile, 480×480, int8 | 2.5 MB |
| `ppocrv5_server_rec_logits_rk3588.rknn` | text recognition, v5 server, 48×320, fp16, emits logits | 42.2 MB |
| `ppocrv4_det_rk3588.rknn` | text detection, v4 mobile, int8 | 2.5 MB |
| `ppocrv4_rec_rk3588.rknn` | text recognition, v4 mobile (CRNN) | 6.7 MB |
| `ppocr_cls_rk3588.rknn` | text-line direction, 0° or 180°, 192×48 | 0.8 MB |
| `ppocrv6_medium_det_rk3588.rnpu` | the v6 detector for RCDL's own runtime, int8 | 16.2 MB |
| `ppocrv6_medium_rec_logits_rk3588.rnpu` | the v6 recogniser for RCDL's own runtime, fp16, emits logits | 37.3 MB |
| `ppocrv5_det_rk3588.rnpu` | the v5 detector for RCDL's own runtime, int8 | 1.5 MB |
| `ppocrv5_server_rec_logits_rk3588.rnpu` | the v5 recogniser for RCDL's own runtime, fp16, emits logits | 40.6 MB |
| `ppocrv4_det_rk3588.rnpu` | the v4 detector for RCDL's own runtime, int8 | 1.5 MB |
| `ppocrv4_rec_rk3588.rnpu` | the v4 recogniser for RCDL's own runtime | 6.2 MB |
| `ppocr_cls_rk3588.rnpu` | the direction classifier for RCDL's own runtime | 0.4 MB |
| `ppocr_keys_v6_18710.txt` | dictionary for the v6 recogniser | 73 KB |
| `ppocr_keys_v5_18385.txt` | dictionary for the v5 recogniser | 72 KB |
| `ppocr_keys_v1_6625.txt` | dictionary for the v4 recogniser | 26 KB |

The three generations are complete stacks: a detector, then one recognition per
detected line. The direction classifier is shared and goes between the two.

## Measured on RK3588S

| | v4 | v5 | v6 |
|---|---|---|---|
| detection, one frame (NPU) | 42 ms | as v4 | 62 ms |
| recognition, one line | 36 ms | 88 ms | 40 ms |
| mean line confidence on the sample page | 0.661 | 0.928 | 0.930 |

librknnrt 2.3.2, NPU driver 0.9.8, one NPU core. All three detectors find the
same regions on the sample page. On harder pictures they differ: **take the v6
detector for quality and v4 for speed.** On the 500 street photographs of the
ICDAR 2015 test set (hmean at IoU 0.5, whole detection call, RK3588, performance
governor):

| Detector (int8, 480×480) | `.rnpu`: hmean | `.rnpu`: time | `.rknn`: hmean | `.rknn`: time |
|---|---|---|---|---|
| **PP-OCRv6 medium** | **0.364** | 55 ms | **0.357** | 58 ms |
| PP-OCRv4 | 0.233 | 21 ms | 0.224 | 22 ms |
| PP-OCRv5 mobile | 0.205 | 21 ms | 0.131 | 27 ms |

On the sample page the difference is in the recognisers: v5 and v6 agree on the one character v4
reads differently, and v6 is the most confident and close to v4's speed.

## On RCDL's own NPU runtime

An `.rnpu` loads like the `.rknn` and gives the same task API, with the same
decoder settings. It needs RCDL 0.3.0 or newer and no librknnrt. The
`hf download` line under [Use it](#use-it) fetches both builds; the v6 pair for
RCDL's runtime alone is

```bash
curl -LO https://huggingface.co/ruisv/rcdl-ppocr/resolve/main/ppocrv6_medium_det_rk3588.rnpu
curl -LO https://huggingface.co/ruisv/rcdl-ppocr/resolve/main/ppocrv6_medium_rec_logits_rk3588.rnpu
```

Open these where the code below opens the `.rknn` files. A program written for
the `.rknn` files can also switch without a change: keep both builds side by
side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine` then loads
the `.rnpu` beside it (the same name, extension changed), when there is one.
`Engine.path` says which file was loaded.

| stack | infer, RK3588S | whole page, RK3588S | infer, RK3588 | whole page, RK3588 | result on the sample page |
|---|---|---|---|---|---|
| v4: `ppocrv4_det` + `ppocrv4_rec` | 24.41 ms | 206.3 ms | 21.35 ms | 203.3 ms | 16 boxes, 15 lines read |
| v6: `ppocrv6_medium_det` + `ppocrv6_medium_rec_logits` | 69.30 ms | 367.2 ms | 68.04 ms | 363.0 ms | 16 boxes, 15 lines read |

From RCDL's
[benchmark](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md), run
on two boards: an RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel
6.1.141), both with NPU driver 0.9.8 and RCDL from the 0.3.0 conda packages.
One NPU core, CPU governor `performance`, the process pinned to the four A76
cores, medians of nine runs after a warm-up of at least a second. **Infer** is
the detector's model run as RCDL's runtime times it (its NPU segments and any
CPU operators between them). **Whole page** is detection plus each of the 16
crops through the recogniser, one inference each. The v5 stack and the
direction classifier have no row.

The detectors are int8 builds and the v5 and v6 recognisers fp16, like their
`.rknn` counterparts. RCDL's changelog records the v6 recogniser picking the
float model's class on 99.88% of time steps over 60 images.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
pip install -U huggingface_hub   # provides the hf command
hf download ruisv/rcdl-ppocr --local-dir ppocr    # or curl each file from resolve/main/
```

```python
import cv2, numpy as np, rcdl

img = cv2.imread("page.jpg")

cfg = rcdl.OcrDetConfig()
cfg.bin_thresh, cfg.box_thresh, cfg.unclip_ratio = 0.2, 0.45, 1.4   # PP-OCRv6's own DB constants
det = rcdl.Engine("ppocr/ppocrv6_medium_det_rk3588.rknn").text_detector(config=cfg)

rcfg = rcdl.OcrRecConfig()
rcfg.apply_softmax = True        # the softmax is deliberately not in this graph
rec = rcdl.Engine("ppocr/ppocrv6_medium_rec_logits_rk3588.rknn").text_recognizer(
    "ppocr/ppocr_keys_v6_18710.txt", config=rcfg,
    input_scale=1.0, input_shift=0.0, model_input="rgb888")

for box in rcdl.detect_text(det, img, "bgr888"):
    pts = np.asarray(box.pts, np.float32).reshape(4, 2)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[3] - pts[2])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    if w < 4 or h < 4 or h > w:   # a vertical line needs rotating upright first
        continue
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst), (w, h))
    line = rcdl.recognize_text(rec, crop, "bgr888")
    print(f"{line.score:.2f}", line.text)
```

When lines may be upside down, run the direction classifier on each crop before
recognising it:

```python
angle = rcdl.Engine("ppocr/ppocr_cls_rk3588.rknn").text_angle_classifier()
r = angle.process(np.ascontiguousarray(crop), crop.shape[1], crop.shape[0], "bgr888")
if r.flip180:
    crop = cv2.rotate(crop, cv2.ROTATE_180)
```

## What to know before deploying

**The v5 and v6 recognisers emit logits, on purpose.** The 18k-way softmax is
the one operation that does not survive librknnrt's fp16 path. In the graph,
its output sums to anywhere between 0.64 and 1.00 per step and has no peak.
CTC needs only the argmax, so the softmax moved to the CPU. Decode with
`apply_softmax=True`, and feed raw 0..255 (`input_scale=1, input_shift=0`).
The `.rnpu` recognisers are built from the same logits graphs and are decoded
the same way.

**The dictionary must match the recogniser.** v6 has 18710 classes, v5 18385 and
v4 6625. A recogniser paired with the wrong file decodes to plausible-looking
wrong characters rather than failing. The right file for each one ships here.

**Use v6's own detection thresholds.** PP-OCRv6 publishes its own DB constants
(`bin 0.2, box 0.45, unclip 1.4`). The library defaults are the earlier
generations' constants.

**The direction classifier is not optional on rotated input.** A CTC recogniser
fed an upside-down line does not fail; it returns confident nonsense. The
classifier takes BGR at 192×48, with the softmax in the graph.

## Licence

Apache-2.0, on the PaddleOCR code and on every model card these builds come
from. The dictionaries are PaddleOCR's own files.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How each `.rknn` build was made, and the input contract for every model, are
documented in RCDL's
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md); the
compiler that makes the `.rnpu` builds, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).
The licence status of every model RCDL has verified is in
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo).

## 中文说明

**PP-OCR v4 · v5 · v6（RK3588）：文字检测、方向分类和识别**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 Paddle
模型、不需要校准，也不需要 rknn-toolkit2。每个模型都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python
库，把这类板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：PP-OCRv4 mobile、PP-OCRv5（mobile
检测、server 识别）和 PP-OCRv6 medium。**可以再分发，包括商用**：PaddleOCR 的代码和这些
模型的模型卡都是 Apache-2.0。

### 文件

| 模型 | 内容 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `ppocrv6_medium_det_rk3588` | 文字检测（DBNet），480×480，int8 | 17.0 MB | 16.2 MB |
| `ppocrv6_medium_rec_logits_rk3588` | 文字识别，48×320，fp16，输出 logits | 38.3 MB | 37.3 MB |
| `ppocrv5_det_rk3588` | 文字检测，v5 mobile，480×480，int8 | 2.5 MB | 1.5 MB |
| `ppocrv5_server_rec_logits_rk3588` | 文字识别，v5 server，48×320，fp16，输出 logits | 42.2 MB | 40.6 MB |
| `ppocrv4_det_rk3588` | 文字检测，v4 mobile，int8 | 2.5 MB | 1.5 MB |
| `ppocrv4_rec_rk3588` | 文字识别，v4 mobile（CRNN） | 6.7 MB | 6.2 MB |
| `ppocr_cls_rk3588` | 文本行方向，0° 或 180°，192×48 | 0.8 MB | 0.4 MB |

另有三个字典：`ppocr_keys_v6_18710.txt`（v6 识别用，73 KB）、`ppocr_keys_v5_18385.txt`
（v5，72 KB）、`ppocr_keys_v1_6625.txt`（v4，26 KB）。三代各自是完整的一套：先检测，再对
每个检测到的文本行做一次识别；方向分类器三代通用，放在两者之间。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核）：

| | v4 | v5 | v6 |
|---|---|---|---|
| 检测，一帧（NPU） | 42 ms | 同 v4 | 62 ms |
| 识别，一行 | 36 ms | 88 ms | 40 ms |
| 示例页面上的平均行置信度 | 0.661 | 0.928 | 0.930 |

三代检测器在示例页面上找到的区域相同，差别在识别器：v4 有一个字符读得不同，v5 和 v6 在这个
字符上一致；v6 置信度最高，速度接近 v4。

换成更难的图，检测器就有差别了：**要质量用 v6，要速度用 v4**。用 ICDAR 2015 测试集的 500 张
街景照片实测（IoU 0.5 的 hmean，时间是一次完整的检测调用，RK3588，CPU 调频策略 `performance`）：

| 检测器（int8，480×480） | `.rnpu`：hmean | `.rnpu`：用时 | `.rknn`：hmean | `.rknn`：用时 |
|---|---|---|---|---|
| **PP-OCRv6 medium** | **0.364** | 55 ms | **0.357** | 58 ms |
| PP-OCRv4 | 0.233 | 21 ms | 0.224 | 22 ms |
| PP-OCRv5 mobile | 0.205 | 21 ms | 0.131 | 27 ms |

**`.rnpu`，自研运行时**（RCDL 的[基准测试](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)，
两块板：RK3588S，BSP 内核 6.1.118；RK3588，BSP 内核 6.1.141；NPU 驱动都是 0.9.8，RCDL
都是 0.3.0 的 conda 包。单个 NPU 核，CPU 调频策略 `performance`，进程绑定在四个 A76
大核上，预热至少一秒后九次取中位数）：

| 组合 | 推理，RK3588S | 整页，RK3588S | 推理，RK3588 | 整页，RK3588 | 示例页面上的结果 |
|---|---|---|---|---|---|
| v4：`ppocrv4_det` + `ppocrv4_rec` | 24.41 ms | 206.3 ms | 21.35 ms | 203.3 ms | 16 个框，读出 15 行 |
| v6：`ppocrv6_medium_det` + `ppocrv6_medium_rec_logits` | 69.30 ms | 367.2 ms | 68.04 ms | 363.0 ms | 16 个框，读出 15 行 |

「推理」是自研运行时计的一次检测器运行（各个 NPU 段和夹在其间的 CPU 算子）；「整页」是检测
加上 16 个文本行各过一次识别器。v5 和方向分类器没有这一行。`.rnpu` 的检测器是 int8，v5 和
v6 的识别器是 fp16，与对应的 `.rknn` 相同。据 RCDL 的变更日志，在 60 张图上，v6 识别器
`.rnpu` 每个时间步选出的类别有 99.88% 与浮点模型相同。

### 用法

用法见上面的代码。`.rnpu` 的加载方式和 `.rknn` 一样，任务接口和解码设置也相同，需要 RCDL
0.3.0 或更新版本；把代码里的 `.rknn` 路径换成对应的 `.rnpu` 即可。已经按 `.rknn` 写好的程序
也可以不改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给 `Engine` 的每个 `.rknn`
路径就会改为加载旁边同名的 `.rnpu`（如果有的话）；`Engine.path` 会告诉你实际加载的是哪个
文件。

### 部署前要知道的

- **v5 和 v6 的识别器故意输出 logits。** 18k 类的 softmax 是唯一过不了 librknnrt fp16
  路径的算子：放在图里时，它每一步的输出加起来在 0.64 到 1.00 之间，而且没有峰值。CTC 只需要
  argmax，所以 softmax 挪到了 CPU 上。解码时用 `apply_softmax=True`，输入直接给 0..255 的
  原始值（`input_scale=1, input_shift=0`）。`.rnpu` 识别器由同样输出 logits 的图编译而来，
  解码方式相同。
- **字典必须和识别器配套。** v6 有 18710 类，v5 有 18385 类，v4 有 6625 类。配错字典不会
  报错，只会解出看似合理的错字。每个识别器对应的字典都在这里。
- **v6 要用它自己的检测阈值。** PP-OCRv6 发布了自己的 DB 常数
  （`bin 0.2, box 0.45, unclip 1.4`），库的默认值是前几代的常数。
- **输入可能旋转时，方向分类器不能省。** CTC 识别器遇到倒置的文本行不会失败，而是自信地输出
  乱码。分类器的输入是 192×48 的 BGR，softmax 在图里。

### 许可证

Apache-2.0，适用于 PaddleOCR 的代码和这些构建所来自的每个模型卡；字典是 PaddleOCR 自己的
文件。**RCDL 本身是 Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及
它自己的编译器生成的任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。每个
`.rknn` 构建的制作方式和输入约定见
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，生成 `.rnpu` 的
编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

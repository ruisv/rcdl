---
license: apache-2.0
library_name: rcdl
base_model:
- depth-anything/Depth-Anything-V2-Small
pipeline_tag: depth-estimation
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- depth-estimation
- monocular-depth
---

# Depth-Anything-V2-Small for RK3588: monocular relative depth

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no calibration, no rknn-toolkit2. Each model comes in two builds.
The `.rknn` is an int8 build from rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt. The `.rnpu` is a build of the same model from RCDL's own
compiler, for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library that drives the NPU, RGA and VPU on these boards as one
zero-copy pipeline.

Upstream: [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)
**Small** (ViT-S encoder, DPT head).

> [!TIP]
> **Redistributable, including commercially.** Depth-Anything-V2-Small is
> Apache-2.0 on the code and on the weights. The Base and larger checkpoints are
> CC-BY-NC-4.0 and are **not** here. See [Licence](#licence).

## Files

| file | input | size |
|---|---|---|
| `depth_anything_v2_vits_308_rk3588.rknn` | 308×308 uint8 RGB (the default) | 28.3 MB |
| `depth_anything_v2_vits_rk3588.rknn` | 518×518 uint8 RGB, the network's native size | 31.9 MB |
| `depth_anything_v2_vits_308_rk3588.rnpu` | 308×308 uint8 RGB, for RCDL's own runtime | 37.4 MB |
| `depth_anything_v2_vits_rk3588.rnpu` | 518×518 uint8 RGB, for RCDL's own runtime | 58.4 MB |

The output is `[1, H, W]` **relative inverse depth**: disparity, where a larger
value is nearer. It is not distance, and there is no metric build of this
model. ImageNet mean/std are folded into the model, so the NPU takes raw bytes.

## Measured on RK3588S

Against the untouched fp32 ONNX, run on the identical letterboxed input:

| build | frame → depth map | NPU / CPU | cosine vs fp32 | Spearman | normalised MAE |
|---|---|---|---|---|---|
| 518×518 | 963 ms | 681 / 252 ms | 0.9839 | 0.9717 | 0.080 |
| **308×308** | **330 ms** | **142 / 108 ms** | **0.9894** | **0.9951** | **0.059** |

librknnrt 2.3.2, NPU driver 0.9.8, one NPU core.

**The smaller build wins on both speed and accuracy.** Speed: ViT attention is
quadratic in token count, and 308 has 22² patches against 518's 37². Accuracy is
the surprise: fewer, larger patches quantize better here. The CPU share is the
DPT head's `align_corners` upsamples, which run outside the NPU.

## On RCDL's own NPU runtime

An `.rnpu` loads like the `.rknn` and gives the same task API. It needs RCDL
0.3.0 or newer and no librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-depth-anything-v2-small/resolve/main/depth_anything_v2_vits_308_rk3588.rnpu
```

```python
import rcdl

dep = rcdl.Engine("depth_anything_v2_vits_308_rk3588.rnpu").depth_estimator()   # then as below
```

A program written for the `.rknn` files can switch without a change: keep both
builds side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to
`Engine` then loads the `.rnpu` beside it (the same name, extension changed),
when there is one. `Engine.path` says which file was loaded.

| build | infer, RK3588S | frame → depth map, RK3588S | infer, RK3588 | frame → depth map, RK3588 | result on the test image |
|---|---|---|---|---|---|
| 308×308 | 100.11 ms | 103.5 ms | 113.34 ms | 116.6 ms | 810×1080 disparity, [0.00, 0.96] |

From RCDL's
[benchmark](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md), run
on two boards: an RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel
6.1.141), both with NPU driver 0.9.8 and RCDL from the 0.3.0 conda packages.
One NPU core, CPU governor `performance`, the process pinned to the four A76
cores, medians of nine runs after a warm-up of at least a second. **Infer** is
the model run as RCDL's runtime times it: its NPU segments and any CPU operators
between them. The 518×518 build has no row there.

The `.rnpu` 308×308 build runs its transformer on the NPU: the linear layers in
int8, the LayerNorms, attention and residual stream in fp16 (`--int8-linear`).
RCDL's changelog records it at cosine 0.9998 against the float model, and, on
one core under the default `schedutil` governor, the 518×518 build at 515 ms a
run against 102.9 ms for the 308×308 one: the smaller build is the faster one
on this runtime too.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-depth-anything-v2-small/resolve/main/depth_anything_v2_vits_308_rk3588.rknn
```

```python
import cv2, numpy as np, rcdl

dep = rcdl.Engine("depth_anything_v2_vits_308_rk3588.rknn").depth_estimator()
m = rcdl.estimate_depth(dep, cv2.imread("room.jpg"))    # mapped back to source pixels
disparity = np.asarray(m.data)                           # m.width x m.height
cv2.imwrite("depth.png", np.asarray(rcdl.depth_colorize(m)))
```

## What to know before deploying

**int8 keeps the order of depths, not their values.** Read the map as "which
pixel is nearer", and normalise per frame for display, which
`depth_estimator()` does by default (`normalize`). `depth_estimator(inverse=True)`
turns disparity back into a relative depth. Leave it off for visualisation,
because disparity is what the network was trained to be smooth in.

## Licence

Apache-2.0, on the Depth-Anything-V2 code and on the **Small** weights. The
Base and Large checkpoints are released under CC-BY-NC-4.0. A build made from
them would not be redistributable for commercial use, which is why only Small
is published.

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

**Depth-Anything-V2-Small（RK3588）：单目相对深度**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX、
不需要校准，也不需要 rknn-toolkit2。每个模型都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译的 int8 构建，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译的构建，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python
库，把这类板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) **Small**（ViT-S
编码器，DPT 头）。**可以再分发，包括商用**：Small 的代码和权重都是 Apache-2.0；Base 及更大的
版本是 CC-BY-NC-4.0，不在这里。

### 文件

| 模型 | 输入 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `depth_anything_v2_vits_308_rk3588` | 308×308 uint8 RGB（默认） | 28.3 MB | 37.4 MB |
| `depth_anything_v2_vits_rk3588` | 518×518 uint8 RGB，网络的原生尺寸 | 31.9 MB | 58.4 MB |

输出是 `[1, H, W]` 的**相对逆深度**，即视差：值越大越近。它不是距离，这个模型也没有度量
（米制）版本。ImageNet 的均值和方差已经折叠进模型，NPU 直接吃原始字节。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核），与原样
未改的 fp32 ONNX 在完全相同的 letterbox 输入上对比：

| 构建 | 一帧 → 深度图 | NPU / CPU | 与 fp32 的余弦 | Spearman | 归一化 MAE |
|---|---|---|---|---|---|
| 518×518 | 963 ms | 681 / 252 ms | 0.9839 | 0.9717 | 0.080 |
| **308×308** | **330 ms** | **142 / 108 ms** | **0.9894** | **0.9951** | **0.059** |

**小尺寸的构建在速度和精度上都胜出。** 速度：ViT 注意力的开销随 token 数平方增长，308 有
22² 个 patch，518 有 37² 个。精度出乎意料：在这里，更少、更大的 patch 量化得更好。CPU 那部分
时间是 DPT 头里 `align_corners` 的上采样，它们不在 NPU 上跑。

**`.rnpu`，自研运行时**（RCDL 的[基准测试](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)，
两块板：RK3588S，BSP 内核 6.1.118；RK3588，BSP 内核 6.1.141；NPU 驱动都是 0.9.8，RCDL
都是 0.3.0 的 conda 包。单个 NPU 核，CPU 调频策略 `performance`，进程绑定在四个 A76
大核上，预热至少一秒后九次取中位数）。「推理」是自研运行时计的一次模型运行，包括各个 NPU
段和夹在其间的 CPU 算子：

| 构建 | 推理，RK3588S | 一帧 → 深度图，RK3588S | 推理，RK3588 | 一帧 → 深度图，RK3588 | 测试图上的结果 |
|---|---|---|---|---|---|
| 308×308 | 100.11 ms | 103.5 ms | 113.34 ms | 116.6 ms | 810×1080 视差图，[0.00, 0.96] |

518×518 的构建没有这一行。308×308 的 `.rnpu` 把 Transformer 也放在 NPU 上：线性层用 int8，
LayerNorm、注意力和残差流用 fp16（`--int8-linear`）。据 RCDL 的变更日志，它与浮点模型的
余弦为 0.9998；在单个核、默认的 `schedutil` 调频策略下，518×518 构建一次运行 515 ms，
308×308 为 102.9 ms：在自研运行时上也是小尺寸的更快。

### 用法

用法见上面的代码。`.rnpu` 的加载方式和 `.rknn` 一样，任务接口也相同，需要 RCDL 0.3.0 或更新
版本。已经按 `.rknn` 写好的程序不用改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给
`Engine` 的每个 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`（如果有的话）；`Engine.path`
会告诉你实际加载的是哪个文件。

### 部署前要知道的

**int8 保住的是深度的先后顺序，不是数值。** 把深度图当作「哪个像素更近」来读，显示时逐帧
归一化，`depth_estimator()` 默认就这样做（`normalize`）。`depth_estimator(inverse=True)`
会把视差转回相对深度；可视化时别开它，因为网络训练时平滑的正是视差。

### 许可证

Apache-2.0，适用于 Depth-Anything-V2 的代码和 **Small** 的权重。Base 和 Large 以
CC-BY-NC-4.0 发布，用它们做的构建不能用于商业再分发，所以这里只发布 Small。**RCDL 本身是
Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的
任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。每个 `.rknn` 构建的制作方式和
输入约定见 [`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，生成
`.rnpu` 的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

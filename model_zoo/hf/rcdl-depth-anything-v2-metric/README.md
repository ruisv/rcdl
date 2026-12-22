---
license: apache-2.0
library_name: rcdl
pipeline_tag: depth-estimation
tags:
- rnpu
- rockchip
- rk3588
- npu
- edge
- depth-estimation
- metric-depth
- depth-anything
---

# Depth Anything V2 Metric Small for RK3588: depth in metres

Compiled models (`.rnpu`) for the **Rockchip RK3588 / RK3588S** NPU, ready to
load. They are fp16 builds for the NPU stack of
[**RCDL**](https://github.com/ruisv/rcdl), a C++17 / Python library for vision
and speech on these boards. RCDL's own compiler made them from ONNX, and its
own runtime runs them by driving the rknpu kernel driver directly. That means
no librknnrt and no rknn-toolkit2, only the rknpu driver the board image already
has. There is no `.rknn` build of these models. The stack is described in
[`docs/OPEN_NPU.md`](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md).

Upstream: the metric depth models of
[Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth),
**Small** (ViT-S encoder). There are two: indoor (Hypersim, up to 20 m) and
outdoor (Virtual KITTI, up to 80 m).

> [!TIP]
> **Redistributable, including commercially.** The Small metric models are
> Apache-2.0. The Base and Large metric models are non-commercial and are
> **not** here. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `depth_anything_v2_metric_indoor_vits_518_fp16.rnpu` | indoor, up to 20 m | 81.5 MB |
| `depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu` | outdoor, up to 80 m | 81.5 MB |

Both take 518×518 uint8 RGB and give `[1, 1, 518, 518]` depth in **metres**.
The ImageNet mean and std are inside the model, so the NPU takes raw bytes.
`depth_estimator(normalize=False)` keeps the metres and returns the map at the
source image's size. The default, `normalize=True`, rescales every map for
display and loses the metres.

## Measured

The outdoor build on `bus.jpg` (a street, 810×1080), against the float ONNX on
the same 518×518 input, reaches a cosine of 0.999999 and a median relative
difference of about 0.1%.

| | RK3588S | RK3588 |
|---|---|---|
| model run | 574.69 ms | 565.32 ms |
| photo → depth map | 579.5 ms | 570.0 ms |

The map spans 4.2 to 38.1 m. The nearest person reads 9.6 m and the bus
12.5 m. Almost all of the time is the model itself, a ViT-S at 518×518 in fp16.
These numbers are from RCDL 0.3.0 packages on its own NPU runtime, with one NPU
core and NPU driver 0.9.8 (BSP kernels 6.1.118 and 6.1.141), under the
`performance` CPU governor. Each is a median over nine runs.

## Use it

On the board (linux-aarch64), with RCDL 0.3.1 or newer:

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-depth-anything-v2-metric/resolve/main/depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu
# indoor scenes: .../resolve/main/depth_anything_v2_metric_indoor_vits_518_fp16.rnpu
```

```python
import cv2, numpy as np, rcdl

e = rcdl.Engine("depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu")
est = e.depth_estimator(normalize=False)      # keep metres
img = cv2.imread("bus.jpg")
m = rcdl.estimate_depth(est, img)             # at the source size
d = m.data                                    # (h, w) float32, metres
print(f"{m.width}x{m.height}: {d.min():.1f} to {d.max():.1f} m, median {np.median(d):.1f} m")

x1, y1, x2, y2 = 222, 408, 343, 855           # a person in bus.jpg
cx, cy, qw, qh = (x1 + x2) // 2, (y1 + y2) // 2, (x2 - x1) // 4, (y2 - y1) // 4
print(f"person: {np.median(d[cy - qh:cy + qh, cx - qw:cx + qw]):.1f} m")
cv2.imwrite("depth.png", rcdl.depth_colorize(m))
```

`bus.jpg` is in RCDL's repository under
[`data/images/`](https://github.com/ruisv/rcdl/tree/main/data/images).

## What to know before deploying

**Pick the model for the scene.** The indoor model's depth goes up to 20 m,
the outdoor model's up to 80 m. Switching is a file name; the code stays the
same.

**The accuracy figures are the outdoor build's.** RCDL's reference data and
board test cover the outdoor build on `bus.jpg`. The indoor build has the same
input and output, but no float reference in the repository.

**From one camera, the metres are learned.** The scale comes from what the
network learned, not from geometry. With a calibrated, rectified stereo pair,
the [Lite Any Stereo build](https://huggingface.co/ruisv/rcdl-lite-any-stereo)
gets depth from the focal length and baseline instead.

**For relative depth only,** the
[Depth-Anything-V2-Small builds](https://huggingface.co/ruisv/rcdl-depth-anything-v2-small)
give relative inverse depth.

**These files need RCDL's NPU stack.** It runs on RK3588 / RK3588S, and from
RCDL 0.12.0 on RK3576, under the
Rockchip BSP kernels' rknpu driver (0.9.8). It has been verified on two boards
and two kernels (6.1.118, 6.1.141). The `rocket` driver of mainline kernels is
not supported. The stack is marked experimental, and the `.rnpu` format may
still change.

## Licence

Apache-2.0, on the Depth-Anything-V2 code and on the **Small** metric weights.
The Base and Large metric models are non-commercial. A build made from them
would not be redistributable for commercial use, which is why only Small is
published.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rnpu` or `.rknn`. The licence above
applies to *these weights and these compiled files* only.

The input contract for every model is in RCDL's
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md). The
licence status of every model RCDL has verified is in
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo).

## 中文说明

### 简介

这是 Depth Anything V2 Metric Small（米制深度）为 **Rockchip RK3588 / RK3588S**
NPU 编译好的文件（`.rnpu`），下载即可加载。它们是
[RCDL](https://github.com/ruisv/rcdl) 自有 NPU 栈的 fp16 构建：由 RCDL 自己的
编译器从 ONNX 编译，再由它自己的运行时直接驱动 rknpu 内核驱动来运行。不需要
librknnrt，也不需要 rknn-toolkit2，只要板子镜像自带的 rknpu 驱动即可。这两个模型
没有 `.rknn` 版本。整套 NPU 栈的介绍见
[`docs/OPEN_NPU.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)。

上游是 [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
的米制深度模型，**Small** 规格（ViT-S 编码器），分室内（Hypersim，最远 20 m）和
室外（Virtual KITTI，最远 80 m）两个。

> [!TIP]
> 可以再分发，包括商用。Small 米制模型是 Apache-2.0；Base 和 Large 米制模型仅限非商用，**不在**这里。

### 文件

- `depth_anything_v2_metric_indoor_vits_518_fp16.rnpu`（81.5 MB）：室内，最远 20 m。
- `depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu`（81.5 MB）：室外，最远 80 m。

输入都是 518×518 的 uint8 RGB，输出 `[1, 1, 518, 518]`，单位是**米**。ImageNet
均值和方差已经放进模型，NPU 直接吃原始字节。`depth_estimator(normalize=False)`
保留米制数值，并把深度图映射回原图尺寸；默认的 `normalize=True` 会把每张图归一化
用于显示，米制信息就没了。

### 实测

- 室外模型在 `bus.jpg`（街景，810×1080）上，与浮点 ONNX 在同一 518×518 输入上对比：余弦相似度 0.999999，相对误差中位数约 0.1%。
- 模型推理：RK3588S 574.69 ms，RK3588 565.32 ms；整张照片到深度图：579.5 ms / 570.0 ms。时间几乎全花在模型本身上（518×518 的 ViT-S，fp16）。
- 深度范围 4.2 到 38.1 m；最近的人读数 9.6 m，公交车 12.5 m。
- 测试条件：RCDL 0.3.0 的 conda 包，自有 NPU 运行时，单个 NPU 核心，NPU 驱动 0.9.8（BSP 内核 6.1.118 和 6.1.141），CPU 调频策略为 `performance`，取九次运行的中位数。

### 用法

需要 RCDL 0.3.1 或更新版本，从上面的 conda 频道安装。用法见上面的代码：下载室外
模型，对 `bus.jpg` 估计米制深度，打印深度范围和一个人所在位置的深度，并保存一张
彩色深度图。室内场景把文件名换成室内模型即可。`bus.jpg` 在 RCDL 仓库的
`data/images/` 目录下。

### 部署前须知

- **按场景选模型。** 室内模型最远 20 m，室外模型最远 80 m。切换只需改文件名，代码不变。
- **精度数据来自室外模型。** RCDL 的参考数据和板上测试覆盖的是室外模型在 `bus.jpg` 上的结果。室内模型的输入输出相同，但仓库里没有它的浮点参考。
- **单目的米制尺度是学出来的。** 尺度是网络学出来的，不是由几何关系算出来的。如果有标定好、已校正的双目相机，[Lite Any Stereo 构建](https://huggingface.co/ruisv/rcdl-lite-any-stereo)可以用焦距和基线直接算出深度。
- **只需要相对深度时，** 可以用更小的 [Depth-Anything-V2-Small 构建](https://huggingface.co/ruisv/rcdl-depth-anything-v2-small)，它输出相对逆深度。
- **这些文件只能在 RCDL 的 NPU 栈上运行。** 支持 RK3588 / RK3588S，从 RCDL 0.12.0 起也支持 RK3576，使用 Rockchip BSP 内核的 rknpu 驱动（0.9.8），已在两块板子、两个内核（6.1.118、6.1.141）上验证；主线内核的 `rocket` 驱动不支持。这套栈仍处于实验阶段，`.rnpu` 格式以后还可能改变。

### 许可证

Depth-Anything-V2 的代码和 **Small** 米制权重都是 Apache-2.0。Base 和 Large
米制模型仅限非商用，用它们做的构建不能用于商业再分发，所以这里只发布 Small。
RCDL 本身是 Apache-2.0，与上述条款无关；上面的许可证只适用于这些权重和编译后的
文件。各模型的输入约定见 RCDL 的
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，
RCDL 核实过的所有模型的许可证情况见
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo)。

---
license: apache-2.0
library_name: rcdl
pipeline_tag: image-feature-extraction
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- xfeat
- local-features
- feature-matching
---

# XFeat for RK3588: sparse keypoints, descriptors and matching

A compiled model for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no calibration, no rknn-toolkit2. It comes in two builds. The
`.rknn` is an int8 build from rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt. The `.rnpu` is an int8 build of the same model from RCDL's own
compiler, for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library that drives the NPU, RGA and VPU on these boards as one
zero-copy pipeline.

Upstream: [XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024),
accelerated features for lightweight image matching.

> [!TIP]
> **Redistributable, including commercially.** XFeat is Apache-2.0, and its
> weights are committed in the same Apache-2.0 repository. See
> [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `xfeat_640x480_i8_rk3588.rknn` | 640×480 grey input → dense descriptor, keypoint and reliability maps | 1.3 MB |
| `xfeat_640x480_i8_rk3588.rnpu` | the same model, for RCDL's own runtime | 0.8 MB |

The three outputs are `feats [1,64,60,80]`, `keypoints [1,65,60,80]` and
`reliability [1,1,60,80]`, int8, NCHW. RCDL's decoder turns them into up to 4096
keypoints with 64-d descriptors. Positions are in the original frame's pixels,
and descriptor rows are L2-normalised.

## Measured on RK3588S

Scored against a warp that is known exactly: a photograph rotated 12°, scaled
0.85 and shifted, so every keypoint has one correct answer.

| build | keypoints | matches | within 3 px | median error |
|---|---|---|---|---|
| ONNX float (CPU) | 4096 + 4096 | 2192 | 77.4% | 1.35 px |
| RKNN int8, toolkit simulator | 4096 + 4096 | 2022 | 77.5% | 1.34 px |
| **the `.rknn` build, on the NPU** | 4096 + 4096 | 2033 | **76.6%** | **1.36 px** |

Descriptors reach cosine 0.9978 (minimum 0.9910) against the float model's, on
the 3348 keypoints both builds detected at the same pixel. As a control, two
*different* scenes give 69 mutual matches, where the warped pair gives 2033.

| stage | time |
|---|---|
| extract: preprocessing, NPU and decode | 56–85 ms, of which 35 ms is the NPU |
| match 4096 × 4096 | 213–243 ms on 8 threads (824 ms on one) |

librknnrt 2.3.2, NPU driver 0.9.8, one NPU core.

## On RCDL's own NPU runtime

The `.rnpu` loads like the `.rknn` and gives the same task API, including the
`float_inputs=[0]` the extractor needs. It needs RCDL 0.3.0 or newer and no
librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-xfeat/resolve/main/xfeat_640x480_i8_rk3588.rnpu
```

```python
import rcdl

e = rcdl.Engine("xfeat_640x480_i8_rk3588.rnpu", float_inputs=[0])   # then as below
```

A program written for the `.rknn` can switch without a change: keep both builds
side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine`
then loads the `.rnpu` beside it (the same name, extension changed), when there
is one. `Engine.path` says which file was loaded.

| | infer, RK3588S | extract, RK3588S | infer, RK3588 | extract, RK3588 | result |
|---|---|---|---|---|---|
| `xfeat_640x480_i8` | 17.54 ms | 47.2 ms | 16.51 ms | 45.7 ms | 4096 + 4096 features, 1986 matches (+206 ms to match) |

From RCDL's
[benchmark](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md), run
on two boards: an RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel
6.1.141), both with NPU driver 0.9.8 and RCDL from the 0.3.0 conda packages.
One NPU core, CPU governor `performance`, the process pinned to the four A76
cores, medians of nine runs after a warm-up of at least a second. **Infer** is
the model run as RCDL's runtime times it: its NPU segments and any CPU operators
between them. **Extract** is one frame to features: preprocessing, inference
and decode. Matching the pair took another 206 ms (the result column): here
too, matching costs more than inference.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-xfeat/resolve/main/xfeat_640x480_i8_rk3588.rknn
```

```python
import cv2, rcdl

e  = rcdl.Engine("xfeat_640x480_i8_rk3588.rknn", float_inputs=[0])
ex = e.feature_extractor()                         # config=rcdl.XfeatConfig()

fa = rcdl.extract_features(ex, cv2.imread("a.jpg"))
fb = rcdl.extract_features(ex, cv2.imread("b.jpg"))
pairs, cosines = rcdl.match_features(fa, fb)       # (M,2) indices, (M,) cosines
print(len(fa), len(fb), "features,", len(pairs), "mutual matches")
# fa.xy[pairs[:, 0]] and fb.xy[pairs[:, 1]] go straight into cv2.findHomography
```

## What to know before deploying

**`float_inputs=[0]` is not optional.** The graph starts after XFeat's
InstanceNorm, so its input is a normalised map, not image bytes. RCDL computes
that map on the CPU and writes it as float. `FeatureExtractor` refuses an
Engine opened without the flag rather than feeding it bytes.

**Matching costs more than inference.** It is `O(|a|·|b|·64)`, about 10⁹
multiply-adds at 4096 keypoints a side. `XfeatConfig.top_k` decides whether a
pair costs milliseconds or a quarter of a second. Fewer points are not free:
`top_k = 1024` cut matching to 72 ms, but known-warp agreement fell to 62.7%.
The highest-scoring points are also the most repetitive ones.

**int8 is measured equivalent to float here**, in the known-warp test above on
the `.rknn` build. That is a finding for this model, not a rule. Several other networks in RCDL's registry ship fp16 because
int8 broke them.

## Licence

Apache-2.0, on the XFeat code and on the weights committed in its repository.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How the `.rknn` build was made, and the input contract for every model, are
documented in RCDL's
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md); the
compiler that makes the `.rnpu` build, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).
The licence status of every model RCDL has verified is in
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo).

## 中文说明

**XFeat（RK3588）：稀疏关键点、描述子与匹配**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX、
不需要校准，也不需要 rknn-toolkit2。它有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译的 int8 构建，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译的 int8 构建，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python
库，把这类板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[XFeat](https://github.com/verlab/accelerated_features)（CVPR 2024），面向轻量图像匹配的
加速特征。**可以再分发，包括商用**：XFeat 是 Apache-2.0，权重也提交在同一个 Apache-2.0
仓库里。

### 文件

| 文件 | 内容 | 大小 |
|---|---|---|
| `xfeat_640x480_i8_rk3588.rknn` | 640×480 灰度输入 → 稠密描述子、关键点和可靠度图 | 1.3 MB |
| `xfeat_640x480_i8_rk3588.rnpu` | 同一个模型，给自研运行时用 | 0.8 MB |

三个输出是 `feats [1,64,60,80]`、`keypoints [1,65,60,80]` 和 `reliability [1,1,60,80]`，
int8，NCHW。RCDL 的解码器把它们变成最多 4096 个带 64 维描述子的关键点；坐标是原图像素，
描述子按行做了 L2 归一化。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核）。用一个
完全已知的变换打分：把照片旋转 12°、缩放 0.85 并平移，每个关键点都只有一个正确答案。

| 构建 | 关键点 | 匹配数 | 3 像素以内 | 误差中位数 |
|---|---|---|---|---|
| ONNX 浮点（CPU） | 4096 + 4096 | 2192 | 77.4% | 1.35 px |
| RKNN int8，toolkit 模拟器 | 4096 + 4096 | 2022 | 77.5% | 1.34 px |
| **`.rknn` 构建，在 NPU 上** | 4096 + 4096 | 2033 | **76.6%** | **1.36 px** |

在两种构建都在同一像素检出的 3348 个关键点上，描述子与浮点模型的余弦为 0.9978（最低
0.9910）。作为对照，两张**不同**场景的图只有 69 对互相匹配，而变换前后的这一对有 2033 对。
耗时：提取（预处理、NPU 和解码）56–85 ms，其中 NPU 35 ms；匹配 4096 × 4096 在 8 个线程上
213–243 ms（单线程 824 ms）。

**`.rnpu`，自研运行时**（RCDL 的[基准测试](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)，
两块板：RK3588S，BSP 内核 6.1.118；RK3588，BSP 内核 6.1.141；NPU 驱动都是 0.9.8，RCDL
都是 0.3.0 的 conda 包。单个 NPU 核，CPU 调频策略 `performance`，进程绑定在四个 A76
大核上，预热至少一秒后九次取中位数）：推理在 RK3588S 上 17.54 ms、RK3588 上 16.51 ms；
一帧提取特征（预处理、推理和解码）分别为 47.2 ms 和 45.7 ms；结果是 4096 + 4096 个特征、
1986 对匹配，匹配另外花了 206 ms。在这里同样是匹配比推理贵。

### 用法

用法见上面的代码。`.rnpu` 的加载方式和 `.rknn` 一样，任务接口也相同（同样要
`float_inputs=[0]`），需要 RCDL 0.3.0 或更新版本。已经按 `.rknn` 写好的程序不用改：把两种
构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给 `Engine` 的 `.rknn` 路径就会改为加载旁边
同名的 `.rnpu`；`Engine.path` 会告诉你实际加载的是哪个文件。

### 部署前要知道的

- **`float_inputs=[0]` 不能省。** 图从 XFeat 的 InstanceNorm 之后开始，所以输入是归一化后的
  特征图，不是图像字节。RCDL 在 CPU 上算出这张图并以浮点写入；没带这个参数打开的 Engine，
  `FeatureExtractor` 会拒绝，而不是给它喂字节。
- **匹配比推理贵。** 复杂度是 `O(|a|·|b|·64)`，每边 4096 个关键点时约 10⁹ 次乘加。
  `XfeatConfig.top_k` 决定一对图花几毫秒还是四分之一秒。点少了也有代价：`top_k = 1024` 把
  匹配降到 72 ms，但已知变换下的一致率降到 62.7%，因为得分最高的点也往往是重复纹理上的点。
- **在这里 int8 与浮点实测等价**（上面的已知变换测试，`.rknn` 构建）。这是这个模型的结论，
  不是通则：RCDL 注册表里有好几个网络因为 int8 会坏掉而用 fp16 发布。

### 许可证

Apache-2.0，适用于 XFeat 的代码和提交在其仓库中的权重。**RCDL 本身是 Apache-2.0，与这些
条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的任何 `.rnpu`。上面的
许可证只适用于这些权重和这些编译好的文件。`.rknn` 构建的制作方式和输入约定见
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，生成 `.rnpu` 的
编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

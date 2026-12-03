---
license: bsd-3-clause
library_name: rcdl
pipeline_tag: image-to-image
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- super-resolution
- real-esrgan
---

# Real-ESRGAN Compact ×4 for RK3588: super-resolution

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no calibration, no rknn-toolkit2. Each model comes in two builds.
The `.rknn` is built with rknn-toolkit2 2.3.2 for Rockchip's runtime, librknnrt.
The `.rnpu` is the same model, in the same precision, compiled by RCDL's own
compiler for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library that drives the NPU, RGA and VPU on these boards as one
zero-copy pipeline.

Upstream: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
`realesr-general-x4v3`, the compact general-purpose ×4 model.

> [!TIP]
> **Redistributable, including commercially.** Real-ESRGAN is BSD-3-Clause, and
> these weights were released by its copyright holder. See [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `realesr_general_x4v3_128_fp16_rk3588.rknn` | 128×128 tile → 512×512, fp16 (the default) | 3.5 MB |
| `realesr_general_x4v3_128_i8_rk3588.rknn` | the same, int8: about 1.6× faster and visibly noisier | 1.9 MB |
| `realesr_general_x4v3_128_fp16_rk3588.rnpu` | the fp16 model, for RCDL's own runtime | 2.4 MB |
| `realesr_general_x4v3_128_i8_rk3588.rnpu` | the int8 model, for RCDL's own runtime | 1.2 MB |

Each file upscales one fixed 128×128 RGB tile. RCDL's `SuperResolver` cuts a
frame of any size into overlapping tiles, runs one inference per tile, and
cross-fades the results back together. Both builds take 0..255: bytes for int8,
float32 still in 0..255 for fp16. The `/255` is inside the model.

## Measured on RK3588S

| build | agreement with the float ONNX | edge energy | one 128×128 tile |
|---|---|---|---|
| **fp16** (default) | **63.2 dB** | 55.3 (as the float model) | 70–82 ms |
| int8 | 31.5 dB | 66.4, past the original's 62.3 | 40–53 ms |

librknnrt 2.3.2, NPU driver 0.9.8, one NPU core. The cost is linear in tiles:
480×270 → 1920×1080 is 15 tiles and 1237 ms in fp16, 796 ms in int8.

**Judge this family by sharpness, not PSNR.** It is trained perceptually: it
invents plausible texture rather than the blur that minimises squared error.
Over six ×4 downscale-and-upscale pairs it scores *below* bicubic on PSNR while
being much sharper:

| | PSNR vs the original | mean gradient magnitude |
|---|---|---|
| bicubic ×4 | 28.35 dB | 40.5 |
| **the model** | **24.55 dB** | **55.3** |
| the original | — | 62.3 |

## On RCDL's own NPU runtime

An `.rnpu` loads like the `.rknn` and gives the same task API. It needs RCDL
0.3.0 or newer and no librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-superres/resolve/main/realesr_general_x4v3_128_fp16_rk3588.rnpu
```

```python
import rcdl

sr = rcdl.Engine("realesr_general_x4v3_128_fp16_rk3588.rnpu").upscaler(overlap=16)   # then as below
```

A program written for the `.rknn` files can switch without a change: keep both
builds side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to
`Engine` then loads the `.rnpu` beside it (the same name, extension changed),
when there is one. `Engine.path` says which file was loaded.

| build | infer, RK3588S | one tile, RK3588S | infer, RK3588 | one tile, RK3588 | result |
|---|---|---|---|---|---|
| fp16 | 52.56 ms | 58.9 ms | 50.97 ms | 56.9 ms | 128×128 → 512×512, 1 tile |

From RCDL's
[benchmark](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md), run
on two boards: an RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel
6.1.141), both with NPU driver 0.9.8 and RCDL from the 0.3.0 conda packages.
One NPU core, CPU governor `performance`, the process pinned to the four A76
cores, medians of nine runs after a warm-up of at least a second. **Infer** is
the model run as RCDL's runtime times it: its NPU segments and any CPU operators
between them. **One tile** is the whole `upscale` call on a 128×128 image.

The int8 `.rnpu` has no row there. RCDL's changelog records that it runs on
the NPU alone, PReLUs and tail included: 34 ms a tile on one core, 19 ms on
three. It is calibrated with bias correction, which brought it to cosine
0.99924 against the float model.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-superres/resolve/main/realesr_general_x4v3_128_fp16_rk3588.rknn
```

```python
import cv2, rcdl

sr = rcdl.Engine("realesr_general_x4v3_128_fp16_rk3588.rknn").upscaler(overlap=16)
big = rcdl.upscale(sr, cv2.imread("small.jpg"))     # BGR uint8 in, BGR uint8 out
print(sr.scale, sr.tile, sr.last_tile_count)        # 4, 128, tiles the last call ran
```

## What to know before deploying

**fp16 is the default because int8's extra edge energy is not detail.** The int8
`.rknn` build's edges go past the original image's. That is quantization noise
landing on edges. Take int8 only when 1.6× matters more than that noise. (The
int8 `.rnpu` was measured by cosine, above, not by edge energy.)

**Feed the fp16 build 0..255, not 0..1.** The model divides by 255 itself, and a
caller that normalises first gets a dark, wrong image. `SuperResolver` writes
whatever type the Engine reports. The trap only bites callers who drive the
Engine by hand.

## Licence

BSD-3-Clause, on the Real-ESRGAN code and on these weights, which its copyright
holder released.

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

**Real-ESRGAN Compact ×4（RK3588）：超分辨率**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX、
不需要校准，也不需要 rknn-toolkit2。每个模型都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型、同样的精度，由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python
库，把这类板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 的 `realesr-general-x4v3`，紧凑的通用
×4 模型。**可以再分发，包括商用**：Real-ESRGAN 是 BSD-3-Clause，这些权重由其版权方发布。

### 文件

| 模型 | 内容 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `realesr_general_x4v3_128_fp16_rk3588` | 128×128 图块 → 512×512，fp16（默认） | 3.5 MB | 2.4 MB |
| `realesr_general_x4v3_128_i8_rk3588` | 同上，int8 | 1.9 MB | 1.2 MB |

每个文件放大一个固定的 128×128 RGB 图块。RCDL 的 `SuperResolver` 把任意尺寸的画面切成
互相重叠的图块，每块推理一次，再交叉淡化拼回去。两种精度的输入都是 0..255：int8 吃字节，
fp16 吃仍在 0..255 的 float32，`/255` 在模型内部。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核）：

| 构建 | 与浮点 ONNX 的一致度 | 边缘能量 | 一个 128×128 图块 |
|---|---|---|---|
| **fp16**（默认） | **63.2 dB** | 55.3（与浮点模型相同） | 70–82 ms |
| int8 | 31.5 dB | 66.4，超过原图的 62.3 | 40–53 ms |

耗时与图块数成正比：480×270 → 1920×1080 是 15 个图块，fp16 1237 ms，int8 796 ms。

**评价这类模型看锐度，不看 PSNR。** 它是按感知损失训练的：会编造合理的纹理，而不是能让平方
误差最小的模糊。在六对 ×4 先缩小再放大的图上，它的 PSNR **低于**双三次插值，却锐利得多：
双三次 ×4 为 28.35 dB、平均梯度幅值 40.5；模型为 24.55 dB、55.3；原图的梯度幅值是 62.3。

**`.rnpu`，自研运行时**（RCDL 的[基准测试](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)，
两块板：RK3588S，BSP 内核 6.1.118；RK3588，BSP 内核 6.1.141；NPU 驱动都是 0.9.8，RCDL
都是 0.3.0 的 conda 包。单个 NPU 核，CPU 调频策略 `performance`，进程绑定在四个 A76
大核上，预热至少一秒后九次取中位数）：fp16 构建一次推理在 RK3588S 上 52.56 ms、RK3588 上
50.97 ms；对一张 128×128 图做一次完整的 `upscale`（一个图块，输出 512×512）分别为 58.9 ms
和 56.9 ms。int8 的 `.rnpu` 不在表里；据 RCDL 的变更日志，它连 PReLU 和尾部都在 NPU 上运行，
单核一个图块 34 ms、三核 19 ms，并用偏置校正做了校准，与浮点模型的余弦为 0.99924。

### 用法

用法见上面的代码。`.rnpu` 的加载方式和 `.rknn` 一样，任务接口也相同，需要 RCDL 0.3.0 或更新
版本。已经按 `.rknn` 写好的程序不用改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给
`Engine` 的每个 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`（如果有的话）；`Engine.path`
会告诉你实际加载的是哪个文件。

### 部署前要知道的

- **默认用 fp16，因为 int8 多出来的边缘能量不是细节。** int8 `.rknn` 构建的边缘能量超过了
  原图，那是落在边缘上的量化噪声。只有 1.6 倍的速度比这些噪声更重要时才选 int8。（int8
  `.rnpu` 测的是余弦，见上文，没有测边缘能量。）
- **给 fp16 构建喂 0..255，不要喂 0..1。** 模型自己会除以 255，调用方先归一化会得到一张发暗
  的错误图像。`SuperResolver` 按 Engine 报告的类型写入，只有自己直接驱动 Engine 的调用方才会
  踩到这个坑。

### 许可证

BSD-3-Clause，适用于 Real-ESRGAN 的代码和这些由其版权方发布的权重。**RCDL 本身是
Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的编译器生成的
任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。每个 `.rknn` 构建的制作方式和
输入约定见 [`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，生成
`.rnpu` 的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

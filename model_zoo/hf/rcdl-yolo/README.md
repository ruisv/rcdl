---
license: agpl-3.0
library_name: rcdl
base_model:
- Ultralytics/YOLOv8
- Ultralytics/YOLO11
- Ultralytics/YOLO26
pipeline_tag: object-detection
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- yolo
- instance-segmentation
- pose-estimation
- oriented-object-detection
- image-classification
---

# YOLOv8n · YOLO11n · YOLO26n for RK3588: detection, segmentation, pose, oriented boxes, classification

Compiled models for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no calibration, no rknn-toolkit2. Every model comes in two builds.
The `.rknn` is an int8 build from rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt. The `.rnpu` is an int8 build of the same model from RCDL's own
compiler, for [RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. Both are
decoded and measured with [**RCDL**](https://github.com/ruisv/rcdl). RCDL is a
C++17 / Python library that drives the NPU, RGA and VPU on these boards as one
zero-copy pipeline.

Upstream: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOv8n,
YOLO11n and YOLO26n. Training data per task: COCO for detection, segmentation and
pose; DOTA v1 for oriented boxes; ImageNet for classification.

> [!WARNING]
> **AGPL-3.0.** These are Ultralytics models, and the compiled builds carry the
> same licence. Software that ships them or serves them over a network falls
> under AGPL-3.0 too. A closed-source or commercial product needs an
> [Ultralytics Enterprise licence](https://www.ultralytics.com/license). See
> [Licence](#licence).

## Files

| file | task | size |
|---|---|---|
| `yolov8n_rk3588.rknn` | detection, 80 COCO classes | 4.1 MB |
| `yolo11n_rk3588.rknn` | detection, 80 COCO classes | 4.1 MB |
| `yolo26n_rk3588.rknn` | detection, 80 COCO classes, NMS-free head | 4.1 MB |
| `yolov8n-seg_rk3588.rknn` | instance segmentation | 4.5 MB |
| `yolo26n-seg_rk3588.rknn` | instance segmentation | 4.6 MB |
| `yolov8n-pose_rk3588.rknn` | person pose, 17 keypoints | 5.0 MB |
| `yolo26n-pose_rk3588.rknn` | person pose, 17 keypoints | 4.7 MB |
| `yolov8n-obb_rk3588.rknn` | oriented boxes, 15 DOTA classes | 4.2 MB |
| `yolo26n-obb_rk3588.rknn` | oriented boxes, 15 DOTA classes | 4.2 MB |
| `yolo26n-cls_rk3588.rknn` | classification, 1000 ImageNet classes | 3.5 MB |
| `yolov8n_rk3588.rnpu` | the same detector, for RCDL's own runtime | 3.1 MB |
| `yolo11n_rk3588.rnpu` | the same detector, for RCDL's own runtime | 2.9 MB |
| `yolo26n_rk3588.rnpu` | the same detector, for RCDL's own runtime | 2.9 MB |
| `yolov8n-seg_rk3588.rnpu` | the same segmenter, for RCDL's own runtime | 3.4 MB |
| `yolo26n-seg_rk3588.rnpu` | the same segmenter, for RCDL's own runtime | 2.8 MB |
| `yolov8n-pose_rk3588.rnpu` | the same pose model, for RCDL's own runtime | 3.4 MB |
| `yolo26n-pose_rk3588.rnpu` | the same pose model, for RCDL's own runtime | 3.0 MB |
| `yolov8n-obb_rk3588.rnpu` | the same oriented-box model, for RCDL's own runtime | 3.1 MB |
| `yolo26n-obb_rk3588.rnpu` | the same oriented-box model, for RCDL's own runtime | 2.6 MB |
| `yolo26n-cls_rk3588.rnpu` | the same classifier, for RCDL's own runtime | 2.9 MB |

Each model takes uint8 **RGB** at 640×640 (224×224 for the classifier). The
`/255` is inside the model. RCDL letterboxes the frame into the input tensor on
the RGA and maps the boxes back to source pixels.

## Measured on RK3588S

| model | NPU | whole task | result on the test image |
|---|---|---|---|
| `yolov8n` | 18.4 ms | 33.3 ms | 1 bus, 4 people |
| `yolo11n` | 27.7 ms | 67.9 ms | 1 bus, 4 people |
| `yolo26n` | 36.9 ms | 70.5 ms | 1 bus, 4 people |
| `yolov8n-seg` | 31.3 ms | 122.1 ms | 5 instances |
| `yolov8n-pose` | 35.2 ms | 79.7 ms | 4 people |
| `yolov8n-obb` | 21.7 ms | 70.0 ms | 33 rotated boxes |
| `yolo26n-cls` | 2.9 ms | 3.8 ms | space shuttle, 0.931 |

The table is from an earlier run of RCDL's benchmark on the `.rknn` builds:
librknnrt 2.3.2, NPU driver 0.9.8, one NPU core, median of five runs after a
warm-up (`benchmarks/bench.py --runtime rknn` still runs it that way). **NPU**
is the runtime's own measurement of inference alone. **Whole task** adds
preprocessing and the CPU decode. The benchmark's
[published table](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)
now gives the `.rnpu` builds' numbers, in the next section.

**Newer is not faster on this NPU.** YOLO11n and YOLO26n both infer slower than
YOLOv8n here and find the same five objects. YOLO26's gain is on the CPU: its
head has no DFL to reduce.

## On RCDL's own NPU runtime

An `.rnpu` loads like the `.rknn` and gives the same task API. It needs RCDL
0.3.0 or newer and no librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rnpu
```

```python
import rcdl

det = rcdl.Engine("yolov8n_rk3588.rnpu").detector(model_input="rgb888")   # then as below
```

A program written for the `.rknn` files can switch without a change: keep both
builds side by side and set `RCDL_OPEN_NPU=1`. Every `.rknn` path given to
`Engine` then loads the `.rnpu` beside it (the same name, extension changed),
when there is one. `Engine.path` says which file was loaded.

| model | infer, RK3588S | whole task, RK3588S | infer, RK3588 | whole task, RK3588 | result on the test image |
|---|---|---|---|---|---|
| `yolov8n` | 12.47 ms | 15.1 ms | 12.47 ms | 15.9 ms | 1 bus, 4 people |
| `yolo11n` | 15.15 ms | 17.8 ms | 15.14 ms | 17.8 ms | 1 bus, 4 people |
| `yolo26n` | 16.05 ms | 18.7 ms | 16.00 ms | 18.6 ms | 1 bus, 4 people |
| `yolov8n-seg` | 16.73 ms | 38.8 ms | 20.34 ms | 45.2 ms | 5 instances |
| `yolov8n-pose` | 13.59 ms | 16.4 ms | 13.51 ms | 16.6 ms | 4 people, 44 joints over 0.5 |
| `yolov8n-obb` | 11.56 ms | 15.8 ms | 11.29 ms | 15.3 ms | 30 rotated boxes |
| `yolo26n-cls` | 1.35 ms | 1.6 ms | 1.33 ms | 1.6 ms | class 812 (space shuttle), 0.988 |

From RCDL's
[benchmark](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md), run
on two boards: an RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel
6.1.141), both with NPU driver 0.9.8 and RCDL from the 0.3.0 conda packages.
One NPU core, CPU governor `performance`, the process pinned to the four A76
cores, medians of nine runs after a warm-up of at least a second. **Infer** is
the model run as RCDL's runtime times it: its NPU segments and any CPU operators
between them. **Whole task** adds preprocessing and the CPU decode. Newer is not
faster on this runtime either.

How the `.rnpu` builds were quantized, as RCDL's changelog records it:

- YOLOv8n: percentile ranges, 20 calibration images.
- YOLO26: MSE ranges, without bias correction.
- YOLO11n and YOLO26n: their attention block runs on the NPU too (`--int8-linear`).
- YOLOv8n-pose: a step per channel for the box and keypoint outputs
  (`--pc-outputs`), which raised its AP from 0.4804 to 0.4924 on 4,409 test
  images.

For the detectors from RCDL's compiler, the changelog also records box AP over
471 COCO val2017 images outside every calibration set: YOLOv8n 0.408 (the float
model 0.411), YOLO11n 0.428 (0.436), YOLO26n 0.428 (0.440).

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
```

```python
import cv2, rcdl

det = rcdl.Engine("yolov8n_rk3588.rknn").detector(model_input="rgb888")
for d in rcdl.detect(det, cv2.imread("bus.jpg")):
    print(rcdl.coco_class_name(d.class_id), f"{d.score:.2f}", d.x1, d.y1, d.x2, d.y2)
```

The other heads, and the three settings YOLO26 needs. They need the whole set
first:

```bash
pip install -U huggingface_hub   # provides the hf command
hf download ruisv/rcdl-yolo --local-dir .   # every file, both builds
```

```python
seg  = rcdl.Engine("yolo26n-seg_rk3588.rknn").instance_segmenter()
pose = rcdl.Engine("yolo26n-pose_rk3588.rknn").pose_estimator(
           kpt_decode="cell_relative_whole", kpt_apply_sigmoid=True)
obb  = rcdl.Engine("yolo26n-obb_rk3588.rknn").obb_detector(angle_bias=0.0, angle_scale=1.0)
cls  = rcdl.Engine("yolo26n-cls_rk3588.rknn").classifier(apply_softmax=False)
```

## What to know before deploying

**The head layout is read from the file.** Grid sizes, class count, whether the
box branch uses DFL (v8, v11) or plain LTRB (v26), channel order and
quantization all come from the model. A file that does not match the decoder it
was handed fails at construction, with its output signature printed. It does
not decode garbage.

**Three YOLO26 conventions are not in the file.** The library default is the v8
convention, and using it on YOLO26 still produces output that looks plausible:

- **Pose:** YOLO26 dropped the doubling in the keypoint offset. Use
  `kpt_decode="cell_relative_whole"`. With the default, joints land outside
  their own person's box.
- **Oriented boxes:** YOLO26 regresses the angle in radians. Use
  `angle_bias=0, angle_scale=1`. The v8 default is `(sigmoid − 0.25)·π`.
- **Classification:** the softmax is in the graph. Use `apply_softmax=False`.

**The `.rknn` files are plain int8 builds, and int8 can lower YOLO26's scores.**
The YOLO26 `.rknn` files use rknn-toolkit2's default `normal` calibration (the
`.rnpu` ones use MSE ranges, above). On a separate
YOLO26 model, that recipe lowered class scores to about 0.64× the PyTorch
model's, which costs recall at a fixed confidence threshold. Two changes
recovered almost all of it: `kl_divergence` calibration, and
fp16 for the last two stages of the classification branch plus the box branch.
If recall at your threshold matters, compare scores against the `.pt` on your
own images before choosing the threshold.

**The output layout is not the stock Ultralytics export.** Each scale's box,
class and score branches are separate tensors: the layout from Rockchip's
[rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo). That split keeps
the int8 quantization of the boxes separate from the scores.

- **v8 and v11:** exported and converted the rknn_model_zoo way.
- **YOLO26:** cut at the same place from its one-to-one, NMS-free branch. The
  detection, segmentation, pose and oriented-box `.rknn` builds are calibrated
  on rknn_model_zoo's 20-image COCO subset; the `.rknn` classifier is calibrated
  on ImageNet images.
- **The `.rnpu` builds** are compiled from the same exports, so they have the
  same output layout and the same decoders read them.

## Licence

**AGPL-3.0**, inherited from the Ultralytics weights. Redistributing these files
is permitted under its terms. Combining them with your own software brings that
software under the same terms. Ultralytics sells an Enterprise licence for
closed or commercial use.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How each `.rknn` build was made, and the input contract and decoder settings for
every model, are documented in RCDL's
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md); the
compiler that makes the `.rnpu` builds, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).
The licence status of every model RCDL has verified is in
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo).

## 中文说明

**YOLOv8n · YOLO11n · YOLO26n（RK3588）：目标检测、实例分割、姿态、旋转框、分类**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出
ONNX、不需要校准，也不需要 rknn-toolkit2。每个模型都有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译的 int8 构建，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译的 int8 构建，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

两种构建都用 [RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python
库，把这类板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[Ultralytics](https://github.com/ultralytics/ultralytics) 的 YOLOv8n、YOLO11n 和 YOLO26n；
训练数据：检测、分割和姿态是 COCO，旋转框是 DOTA v1，分类是 ImageNet。

> **许可证是 AGPL-3.0。** 这些是 Ultralytics 的模型，编译后的文件沿用同一许可证。分发它们、
> 或者通过网络用它们提供服务的软件，也要遵守 AGPL-3.0。闭源或商业产品需要
> [Ultralytics Enterprise 许可](https://www.ultralytics.com/license)。

### 文件

| 模型 | 任务 | `.rknn` | `.rnpu` |
|---|---|---|---|
| `yolov8n_rk3588` | 检测，COCO 80 类 | 4.1 MB | 3.1 MB |
| `yolo11n_rk3588` | 检测，COCO 80 类 | 4.1 MB | 2.9 MB |
| `yolo26n_rk3588` | 检测，COCO 80 类，无需 NMS 的检测头 | 4.1 MB | 2.9 MB |
| `yolov8n-seg_rk3588` | 实例分割 | 4.5 MB | 3.4 MB |
| `yolo26n-seg_rk3588` | 实例分割 | 4.6 MB | 2.8 MB |
| `yolov8n-pose_rk3588` | 人体姿态，17 个关键点 | 5.0 MB | 3.4 MB |
| `yolo26n-pose_rk3588` | 人体姿态，17 个关键点 | 4.7 MB | 3.0 MB |
| `yolov8n-obb_rk3588` | 旋转框，DOTA 15 类 | 4.2 MB | 3.1 MB |
| `yolo26n-obb_rk3588` | 旋转框，DOTA 15 类 | 4.2 MB | 2.6 MB |
| `yolo26n-cls_rk3588` | 分类，ImageNet 1000 类 | 3.5 MB | 2.9 MB |

每个模型的输入是 640×640 的 uint8 **RGB**（分类器是 224×224），`/255` 在模型内部。RCDL
在 RGA 上把画面 letterbox 进输入张量，再把框映射回原图像素。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核，预热后五次
取中位数）。「NPU」是运行时自己测的纯推理时间，「整个任务」再加上预处理和 CPU 解码：

| 模型 | NPU | 整个任务 | 测试图上的结果 |
|---|---|---|---|
| `yolov8n` | 18.4 ms | 33.3 ms | 1 辆公交车，4 个人 |
| `yolo11n` | 27.7 ms | 67.9 ms | 1 辆公交车，4 个人 |
| `yolo26n` | 36.9 ms | 70.5 ms | 1 辆公交车，4 个人 |
| `yolov8n-seg` | 31.3 ms | 122.1 ms | 5 个实例 |
| `yolov8n-pose` | 35.2 ms | 79.7 ms | 4 个人 |
| `yolov8n-obb` | 21.7 ms | 70.0 ms | 33 个旋转框 |
| `yolo26n-cls` | 2.9 ms | 3.8 ms | 航天飞机，0.931 |

**`.rnpu`，自研运行时**（RCDL 的[基准测试](https://github.com/ruisv/rcdl/blob/main/benchmarks/RESULTS.md)，
两块板：RK3588S，BSP 内核 6.1.118；RK3588，BSP 内核 6.1.141；NPU 驱动都是 0.9.8，RCDL
都是 0.3.0 的 conda 包。单个 NPU 核，CPU 调频策略 `performance`，进程绑定在四个 A76
大核上，预热至少一秒后九次取中位数）。「推理」是自研运行时计的一次模型运行，包括各个 NPU
段和夹在其间的 CPU 算子：

| 模型 | 推理，RK3588S | 整个任务，RK3588S | 推理，RK3588 | 整个任务，RK3588 | 测试图上的结果 |
|---|---|---|---|---|---|
| `yolov8n` | 12.47 ms | 15.1 ms | 12.47 ms | 15.9 ms | 1 辆公交车，4 个人 |
| `yolo11n` | 15.15 ms | 17.8 ms | 15.14 ms | 17.8 ms | 1 辆公交车，4 个人 |
| `yolo26n` | 16.05 ms | 18.7 ms | 16.00 ms | 18.6 ms | 1 辆公交车，4 个人 |
| `yolov8n-seg` | 16.73 ms | 38.8 ms | 20.34 ms | 45.2 ms | 5 个实例 |
| `yolov8n-pose` | 13.59 ms | 16.4 ms | 13.51 ms | 16.6 ms | 4 个人，44 个关节置信度超过 0.5 |
| `yolov8n-obb` | 11.56 ms | 15.8 ms | 11.29 ms | 15.3 ms | 30 个旋转框 |
| `yolo26n-cls` | 1.35 ms | 1.6 ms | 1.33 ms | 1.6 ms | 第 812 类（航天飞机），0.988 |

**在这块 NPU 上，新一代并不更快。** 两种运行时上，YOLO11n 和 YOLO26n 的推理都比 YOLOv8n
慢，找到的也是同样五个目标。YOLO26 的好处在 CPU 侧：它的检测头没有 DFL 要算。

`.rnpu` 的量化方式（据 RCDL 的变更日志）：YOLOv8n 用 percentile 范围、20 张校准图；
YOLO26 用 MSE 范围，不做偏置校正；YOLO11n 和 YOLO26n 的注意力块也放在 NPU 上
（`--int8-linear`）；YOLOv8n-pose 的框和关键点输出每个通道各有自己的量化步长
（`--pc-outputs`），在 4,409 张测试图上 AP 从 0.4804 提高到 0.4924。在 471 张不属于任何
校准集的 COCO val2017 图片上，框 AP 为：YOLOv8n 0.408（浮点模型 0.411），YOLO11n 0.428
（0.436），YOLO26n 0.428（0.440）。

### 用法

用法见上面的代码。`.rnpu` 的加载方式和 `.rknn` 一样，任务接口也相同，需要 RCDL 0.3.0 或更新
版本。已经按 `.rknn` 写好的程序不用改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给
`Engine` 的每个 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`（如果有的话）；`Engine.path`
会告诉你实际加载的是哪个文件。

### 部署前要知道的

- **检测头的布局从文件里读。** 网格尺寸、类别数、框分支用 DFL（v8、v11）还是直接回归
  LTRB（v26）、通道顺序和量化参数都来自模型。文件和交给它的解码器不匹配时，会在构造时报错
  并打印输出签名，而不是解出一堆垃圾。
- **YOLO26 有三个约定不在文件里。** 库的默认值是 v8 的约定，用在 YOLO26 上照样能出看似
  合理的结果：姿态要用 `kpt_decode="cell_relative_whole"`（YOLO26 去掉了关键点偏移里的
  乘 2，用默认值时关节会落到人框外面）；旋转框的角度是弧度，要用
  `angle_bias=0, angle_scale=1`；分类的 softmax 已经在图里，要用 `apply_softmax=False`。
- **`.rknn` 是普通 int8 构建，int8 会压低 YOLO26 的分数。** YOLO26 的 `.rknn` 用的是
  rknn-toolkit2 默认的 `normal` 校准（`.rnpu` 用 MSE 范围）。在另一个 YOLO26 模型上，这种
  做法把类别分数压到 PyTorch 模型的约 0.64 倍，固定置信度阈值时会丢召回；改用
  `kl_divergence` 校准，并把分类分支最后两级和框分支放在 fp16，几乎全部找回。如果你在意
  某个阈值下的召回，先在自己的图片上和 `.pt` 对比分数再定阈值。
- **输出布局不是 Ultralytics 的默认导出。** 每个尺度的框、类别和分数分支是分开的张量，即
  瑞芯微 [rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) 的布局，这样框的 int8
  量化和分数分开。v8 和 v11 按 rknn_model_zoo 的方式导出和转换；YOLO26 在同一位置从一对一、
  无需 NMS 的分支切出。检测、分割、姿态和旋转框的 `.rknn` 在 rknn_model_zoo 的 20 张 COCO
  子集上校准，分类的 `.rknn` 在 ImageNet 图片上校准。`.rnpu` 由同样的导出编译而来，输出
  布局相同，用的也是同样的解码器。

### 许可证

**AGPL-3.0**，继承自 Ultralytics 的权重。按其条款可以再分发这些文件；把它们和你自己的软件
组合，你的软件也要遵守同样的条款。闭源或商业用途可向 Ultralytics 购买 Enterprise 许可。
**RCDL 本身是 Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的
编译器生成的任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。每个 `.rknn`
构建的制作方式、输入约定和解码设置见
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，生成 `.rnpu` 的
编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。

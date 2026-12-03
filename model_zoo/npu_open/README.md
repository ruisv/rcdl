# Models for the open NPU backend

> **This page documents the first compiler, `scripts/npu_compile.py`** (QDQ
> ONNX in, `.rnpu` format 2 out, read by `rcdl::npu::Network`), kept for the
> two models below. Its `--mean` / `--std` are in other units than the
> current compiler's. Every model RCDL ships is now compiled by
> `scripts/rnpu` (format 3 / 4, run through `Engine`): see
> [docs/NPU_COMPILER.md](../../docs/NPU_COMPILER.md)
> ([中文](../../docs/NPU_COMPILER.zh.md)).

RCDL's open NPU backend (`rcdl::npu`, experimental) runs quantized networks on
the RK3588 NPU without librknnrt. It writes the NPU's register commands itself
and submits a whole network as one job. Its models are not `.rknn` files: they
start as ONNX, are quantized with onnxruntime's open-source static quantization,
and are compiled by [`scripts/npu_compile.py`](../../scripts/npu_compile.py)
into an `.rnpu` file that `rcdl::npu::Network` loads.

```
float ONNX ──onnxruntime quantize_static (QDQ)──▶ QDQ ONNX ──npu_compile.py──▶ .rnpu
```

## ResNet18 (ImageNet)

torchvision's ResNet18 with its ImageNet weights (BSD-3-Clause). Validation
uses the [Imagenette](https://github.com/fastai/imagenette) subset of ImageNet
(Apache-2.0, freely downloadable). Its 10 classes are ImageNet classes, so the
model's 1000-way output is scored directly.

On the conversion host (torch, torchvision, onnx, onnxruntime):

```bash
python model_zoo/npu_open/resnet18/export.py --out r18 --imagenette PATH/imagenette2-320
python model_zoo/npu_open/resnet18/quantize.py --dir r18
python scripts/npu_compile.py r18/resnet18_qdq.onnx r18/resnet18.rnpu
```

`export.py` also writes the validation images, preprocessed the way torchvision
evaluates (resize to 256, centre crop 224), and 200 training images for
calibration. On the board, with RCDL built:

```bash
./build/npu_classify r18/resnet18.rnpu r18/val_224.u8 --labels r18/val_labels.txt --logits npu.f32
```

The network runs as 23 layers, one NPU submission of 26 tasks:

- the first layer reads the RGB pixels and normalises them in the NPU's
  input converter. The 7×7 stride-2 convolution then runs as a 2×2
  space-to-depth copy (3 → 12 channels) followed by a 4×4 stride-1
  convolution. That gives the same integers, so the logits are bit-identical,
  and half the time of the first layer: the image's 3 channels fill only 3 of
  the 16 lanes the convolution engine reads per pixel, while 12 fill most of
  them;
- the max pool runs in the same task as that 4×4 convolution, on its output
  as it leaves the DPU (`rcdl::npu::Network` fuses it when it loads the
  file), so the 112×112×64 tensor never goes to memory;
- each residual addition and the ReLU after it are fused into the
  convolution that runs last;
- global average pooling runs as a 7×7 depthwise convolution;
- the classifier runs as a 1×1 convolution.

Measured on an RK3588S board, vendor kernel, rknpu driver 0.9.8, NPU core 0
fixed at 1 GHz, CPU governor `performance`. Accuracy is on all 3,925 Imagenette
validation images, 1000-way. "Agrees" is the share of images whose top-1 matches
the float model.

| | top-1 | top-5 | agrees with float | NPU time per image |
|---|---|---|---|---|
| float, onnxruntime | 77.99% | 95.13% | — | — |
| **int8, open NPU backend** | **78.19%** | **95.06%** | 97.6% | **2.94 ms** (min 2.86) |
| int8, librknnrt 2.3.2 (same ONNX, rknn-toolkit2 2.3.2, same calibration images) | 77.76% | 94.98% | 97.2% | 3.90 ms (min 3.84) |

Both optimisations compute the same integers: the logits are bit-identical
with them and without them. Keeping the max pool a separate task
(`npu_classify --no-fuse`) gives 3.13 ms. Running the first layer as one plain
7×7 convolution as well (`npu_compile.py --no-stem-s2d`) gives 3.94 ms, of
which that layer alone takes 1.31 ms.

With `--core 3` every layer is split across the three NPU cores, and the max
pool runs as a layer of its own. The logits stay bit-identical and NPU time is
**1.45 ms** (1.44–1.46, min 1.36), against 1.93–2.02 ms (min 1.73) for
librknnrt's own three-core mode on the same `.rknn`. The early layers split
by output rows, with core 0 fetching the weights for all three. Layer2,
layer3, layer4 and the classifier have weights larger than their inputs, so
they split by output channels, with core 0 fetching the input for all three.
The network runs as one job of the three cores.

The int8 QDQ model, run on onnxruntime's x86 CPU kernels, scores lower (74.39%
top-1). That is the CPU kernels' arithmetic: the same quantized model on the NPU,
whose integer arithmetic is exact, scores 78.19%.

## YOLOv8n (COCO detection)

The YOLOv8n export from Rockchip's
[rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo), the same
layout as RCDL's `yolov8n_rk3588.rknn`. It takes RGB / 255, NCHW 1×3×640×640,
and has 9 outputs: per scale, a 4 × 16 box distribution, 80 sigmoid class
scores and their clipped sum. The weights are Ultralytics' (AGPL-3.0). Neither
the weights nor anything built from them is in this repository.

Images and labels come from COCO val2017. `prepare.py` letterboxes the
images to 640×640 (scaled to fit, centred, padded with grey 114). It
evaluates on the first 500 by id and calibrates on the last 200, so no
evaluated image is used for calibration.

On the conversion host (onnx, onnxruntime, Pillow, pycocotools):

```bash
python model_zoo/npu_open/yolov8/prepare.py --coco PATH/coco --out y8
python model_zoo/npu_open/yolov8/quantize.py --model yolov8n.onnx --dir y8
python scripts/npu_compile.py y8/yolov8n_qdq.onnx y8/yolov8n.rnpu --mean 0,0,0 --std 1,1,1
```

On the board:

```bash
./build/npu_infer y8/yolov8n.rnpu y8/eval_640.u8 y8/npu_out.u8
```

Back on the conversion host:

```bash
python model_zoo/npu_open/yolov8/evaluate.py --dir y8 --coco PATH/coco --onnx yolov8n.onnx --run open-npu=y8/npu_out.u8
```

`npu_infer` writes every output of every image as uint8 NCHW, plus a
`.txt` file giving each output's shape and quantization. `evaluate.py` reads
any runner's outputs in that format. Its decoder is rknn_model_zoo's:
expected box distance from the 16-bin distribution, class-wise NMS at IoU
0.7, at most 300 boxes, confidence 0.001.

The network runs as 77 layers: 66 convolutions, 6 additions, 3 max pools
and 2 upsamplings. On the NPU that is one submission of 162 tasks.
librknnrt runs the same network as 50 submissions.

- The layers with a 16-channel output pack two rows into 32 channels: the
  NPU computes 32 channels at a time, and a 16-channel tensor read two rows
  per line is a 32-channel tensor of half the height. The stem runs as a
  5×3 kernel with a vertical stride of 4, the C2f bottleneck's 3×3
  16→16 layers as 32→32. The DPU writes half as many rows, and those layers
  take 45% less time.

- SiLU runs in the DPU's lookup table, in the same task as its convolution.
  Ultralytics' activation is Sigmoid followed by Mul; the compiler fuses the
  pair. The class-score convolutions take their sigmoid the same way. A
  task of its own loads the table wherever the function changes: six
  times in YOLOv8n.
- Concat and Split cost nothing: the tensors they join are channel slices
  of one buffer, quantized alike. Each layer writes its slice in place.
- The SPPF block's three 5×5 max pools run on the pooling unit. The C2f
  bottleneck's residual addition comes after an activation, so it runs as
  its own element-wise layer rather than inside the convolution.
- Upsampling runs through the DPU's read DMA.
- The score-sum output, ReduceSum then Clip(0, 1), runs as a 1×1
  convolution with weights of ones. The decoder above does not need it.
- The class scores keep the sigmoid's full [0, 1] range at a scale of 1/255,
  whatever range the calibration images reached. A range calibrated on 200
  images clips the confident scores a detector ranks by.

Measured on an RK3588S board, vendor kernel, rknpu driver 0.9.8, NPU core 0
fixed at 1 GHz, DDR fixed at 2112 MHz, CPU governor `performance`. NPU time
is one image run 300 times. librknnrt runs RCDL's `yolov8n_rk3588.rknn`
(rknn-toolkit2 2.3.2, int8, calibrated the rknn_model_zoo way), timed around
`rknn_run`.

| | mAP50-95 | mAP50 | NPU time per image |
|---|---|---|---|
| float, onnxruntime | 0.4001 | 0.5540 | — |
| **int8, open NPU backend (percentile calibration)** | **0.3998** | **0.5522** | **11.0 ms** (min 11.0) |
| int8, open NPU backend (MinMax calibration) | 0.3926 | 0.5464 | the same tasks |
| int8, librknnrt 2.3.2 | 0.3941 | 0.5449 | 16.1–16.7 ms (min 14.4) |

These are 500-image numbers, not the full val2017 figure. Treat differences
of a few thousandths as noise.

With `--core 3`, every layer is split across the three NPU cores: each core
takes a band of a convolution's output rows (the weights fetched once, by
core 0, for all three), or a group of a pool's or upsampling's channels. The
whole network runs as one job of the three cores, which keep in step among
themselves. The outputs are bit-identical to one core on all 500 images, and
NPU time drops to **4.25 ms** (median 4.24, min 4.20) under the conditions
above. librknnrt's own three-core mode (`RKNN_NPU_CORE_0_1_2`) runs the same
`.rknn` in 16.2–16.4 ms, no faster than one core: it keeps every convolution
that loads a lookup table on one core.

Left to their default on-demand governors, the NPU and DDR clocks follow the
load and set the time more than the code does. Over the 500 images one core
averages 13.1 ms per image, and three cores 5.2–8.1 ms from one run to the
next. With only the DDR clock left free, the three-core median stays at
4.24 ms, but the mean over 20 images rises to 5.1–5.3 ms.

The space-to-depth first layer that speeds up ResNet18 slows this network
down. YOLOv8n's 3×3 stem writes 16 channels at 320×320, and that output, not
its multiplies, sets its time. The copy costs 1.26 ms, the convolution after
it 2.03 ms, against 1.94 ms for the plain layer. The compiler therefore uses
it only for first-layer kernels of 5 and up. Packing the stem's output rows
attacks that output instead: the stem takes 1.01 ms.

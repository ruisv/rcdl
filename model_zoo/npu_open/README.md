# Models for the open NPU backend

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

The int8 QDQ model, run on onnxruntime's x86 CPU kernels, scores lower (74.39%
top-1). That is the CPU kernels' arithmetic: the same quantized model on the NPU,
whose integer arithmetic is exact, scores 78.19%.

# The NPU compiler and quantizer (scripts/rnpu)

[中文](NPU_COMPILER.zh.md)

RCDL compiles models for its own NPU stack with `scripts/rnpu`, a compiler and
quantizer written in Python. It reads an ONNX model and writes an `.rnpu` file:
a graph in which every node runs either on the RK3588 NPU (int8 or fp16) or on
the CPU in float32, with the conversions between the two already placed. The
runtime that loads and runs an `.rnpu` file is described in
[NPU_RUNTIME.md](NPU_RUNTIME.md), and the kernel driver under it in
[NPU_DRIVER.md](NPU_DRIVER.md). [OPEN_NPU.md](OPEN_NPU.md) gives the overall
design and the hardware notes.

This page is the reference for compiling your own models: what the compiler
does, every option and environment variable, how quantization works, how to
check a build, which operators reach the NPU, and what to do when a build is
slow or wrong.

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How a model is compiled](#how-a-model-is-compiled)
- [The input contract](#the-input-contract)
- [Command-line options](#command-line-options)
- [Environment variables](#environment-variables)
- [Quantization in depth](#quantization-in-depth)
- [fp16 builds](#fp16-builds)
- [Operator coverage](#operator-coverage)
- [Verification](#verification)
- [Worked examples](#worked-examples)
- [Troubleshooting](#troubleshooting)
- [The .rnpu file](#the-rnpu-file)

## Overview

```
model.onnx ──► scripts/rnpu (Python) ──► model.rnpu ──► rcdl::npu::Model / rcdl.Engine
               shapes, folding,                          NPU segments: one submission each
               calibration, placement                    CPU operators: float32 kernels
```

- **Input:** an ONNX model (float, or already quantized by onnxruntime in QDQ
  form). Every shape is fixed at compile time.
- **Output:** one `.rnpu` file. It holds static shapes, the NPU operators with
  their weights and quantization already resolved, the CPU operators with their
  attributes resolved, and the conversions where a tensor crosses between NPU
  and CPU. The runtime does no shape inference.
- **Precision** (`--precision`):
  - `int8`: the NPU runs per-channel int8 weights and per-tensor uint8
    activations, calibrated on your images or taken from a QDQ model;
  - `fp16`: the NPU runs its float path, with no calibration;
  - `cpu` (the default): every node runs on the CPU in float32, as a
    reference for the other two.

  In every mode, what the NPU cannot run stays on the CPU in float32.
- **Placement** is decided per node. A run of consecutive NPU nodes (in graph
  order) becomes one NPU submission at load time, called a *segment*. Each CPU
  node between two NPU nodes ends a segment. Fewer, longer segments are faster.

The compiler's modules:

| File | Role |
|---|---|
| `__main__.py` | Command line, the input contract, the emission of NPU and CPU nodes in graph order |
| `ir.py` | The graph; loading, cutting, onnxruntime runs, constant folding and graph rewrites, cross-layer equalization |
| `legal.py` | fp16 legalization: operators the NPU has no unit for, rewritten with the ones it has |
| `npu.py` | The planner (`plan()`): which nodes become NPU operators; NPU attributes and weight quantization |
| `lower.py` | The emitter, and the attributes of CPU nodes |
| `calib.py` | Calibration ranges, QDQ stripping, uint8 scale and zero point |
| `quant.py` | MSE ranges, the fake-quantized simulation, bias correction, sensitivity |
| `mpack.py` | The `.rnpu` container |
| `check.py`, `trace.py`, `opcheck.py` | Verification tools |

## Requirements

- Python 3 with `numpy`, `onnx` and `onnxruntime`. [OPEN_NPU.md](OPEN_NPU.md)
  names onnx 1.23 and onnxruntime 1.32 as the versions in use.
- `Pillow`, only when `--calib` or `--sample` names image files (the compiler
  loads them with `PIL.Image`).
- Nothing from Rockchip. The compiler runs onnxruntime on the CPU and touches no
  NPU, so it runs on any machine with Python, the board included. The `.rnpu`
  file it writes does not depend on the machine that wrote it.

```bash
pip install numpy "onnx<1.24" onnxruntime pillow
```

Checking a build (`rnpu.check`) does need the board: it runs the model through
`build/npu_run`, which comes with an RCDL build there.

The compiler is a Python package under `scripts/`. Run it from the repository
root with `scripts` on the path:

```bash
PYTHONPATH=scripts python -m rnpu MODEL.onnx OUT.rnpu [options]
```

`python3` works the same. `python -m rnpu --help` prints every option.

## Quick start

```bash
# int8, calibrated on a list of images
PYTHONPATH=scripts python -m rnpu model.onnx model.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 --input-type u8 \
    --precision int8 --calib calib.txt --calib-method percentile \
    --sample image.jpg --ref model.npz

# fp16: no calibration, but a representative sample matters
PYTHONPATH=scripts python -m rnpu model.onnx model_fp16.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 \
    --precision fp16 --sample image.jpg --ref model_fp16.npz

# on the board: run it and compare with onnxruntime's float outputs
PYTHONPATH=scripts python -m rnpu.check model.rnpu model.npz --repeat 5
```

Then load it like any model: `rcdl.Engine("model.rnpu")` in Python, or the C++
`Engine` (see [NPU_RUNTIME.md](NPU_RUNTIME.md)).

Without `--precision` the model is compiled for the CPU alone. Pass `int8` or
`fp16` to use the NPU.

## How a model is compiled

### 1. Loading and fixing shapes (`ir.load`, `ir.cut`)

- The ONNX file is read. Operators the standard defines as functions of
  others, and that neither the planner nor the CPU kernels know by name, are
  replaced by their definitions. These are `Attention`, `GroupNormalization`,
  `RMSNormalization`, `RotaryEmbedding`, `LayerNormalization` with more than
  one output, `Range`, `Swish` and the window and loss functions, among others.
- The integer operators `ConvInteger`, `MatMulInteger`, `QLinearConv` and
  `QLinearMatMul` become the float operators between dequantizations that they
  stand for.
- Each input gets a static shape from `--shape`. A dimension the file leaves
  symbolic or unknown becomes 1 when no `--shape` is given.
- `--inputs` / `--outputs` cut the graph, and `--fix-input` turns inputs into
  constants.
- Control flow (an attribute that holds a subgraph: `If`, `Loop`, `Scan`) stops
  the compiler.

### 2. Probing (`ir.probe`)

The model runs once in onnxruntime on the sample (or on random input) to learn
every tensor's shape and type. The statistics are computed inside the graph,
and only the numbers leave onnxruntime, so a model whose activations would not
fit in memory at once still compiles. Where onnxruntime has no kernel for an
operator, the compiler falls back to ONNX's reference evaluator, which is slow
but complete.

### 3. Simplification (`ir.simplify`)

- Attributes the backend does not implement stop the compiler: a
  BatchNormalization in training mode, an antialiased Resize, and an LSTM,
  GRU or RNN with `clip`, `activation_alpha`/`activation_beta` or (LSTM)
  `input_forget`.
- A ConvTranspose given by its output shape gets explicit pads.
- Constants are folded to a fixed point. This covers `Shape` and `Size` of the
  now static shapes and everything that hangs off them, `Identity`, `Dropout`,
  and multiplications by 1 or additions of 0.
- A Pad by nothing is dropped.
- BatchNormalization goes into the Conv or ConvTranspose before it. So does a
  per-channel Mul, Add, Sub or Div after a Conv, and a zero constant Pad
  before one.
- A stride-1 "same" MaxPool larger than 5x5 becomes an exact cascade of pools
  of at most 5x5 (the NPU's pooling hangs on 13x13).

The float reference for `--ref` is computed here, on the simplified float
graph.

### 4. Precision-specific rewrites

The rewritten graphs compute the same numbers.

- **fp16:**
  - Reshape → Gemm → Reshape on tokens becomes a linear layer on the tokens
    again (`gemm_on_tokens`).
  - A large constant Gemm, or a MatMul by constant weights against a few rows,
    that the CPU runs reads its weights in fp16 (`RNPU_W16`).
  - A MatMul by constant weights with K ≥ 1536 rows on token sequences is
    split into groups of 512 input columns whose results are added
    (`split_wide_linear`). The group weights stay in the convolution buffer.
- **int8:**
  - YOLOv5's Focus (Slices by 2 and a Concat before a convolution) becomes one
    stride-2 convolution (`focus_conv`).
  - With `--int8-linear`, YOLO11 / YOLO26's PSA attention gets its Q, K and V
    channels reordered so that the planner can take it (`psa_attention`).

### 5. Ranges

- **int8:** the activation ranges come from a QDQ model's nodes, or from
  calibration on `--calib` (after `--equalize` when given). See
  [Quantization in depth](#quantization-in-depth).
- **fp16:** each tensor's largest magnitude on the sample decides which tensors
  stay on the CPU and the step of each lookup-table output. See
  [fp16 builds](#fp16-builds).

### 6. Lowering forms and legalization

- Spelled-out activations are recognised as one node. This covers HardSwish
  (`x * HardSigmoid(x)`, `x * Clip(x + 3, 0, 6) / 6`), GELU (the erf form and
  the tanh form), Mish, HardSigmoid, and a LayerNorm exported below opset 17.
- A `DepthToSpace` by 2, 4 or 8 becomes two one-axis transposed convolutions.
- An AveragePool whose windows tile the map past stride 7 becomes two pools.
- **int8:**
  - a linear half-pixel Resize by an even whole factor becomes NPU
    convolutions (`RNPU_BILINEAR`);
  - PP-LiteSeg's fusion blocks become NPU operators (`RNPU_FUSION`).
- **fp16:**
  - a batch of 2 to 8 through operators that treat each element on its own is
    unrolled to batch 1;
  - a ViT patch embedding past stride 7 is cut into patches on the CPU, and a
    1x1 convolution on the NPU runs it;
  - then `legal.py` rewrites operators the NPU has no unit for (see
    [Legalization](#legalization)).

### 7. Planning (`npu.plan`)

The planner walks the graph several times and decides, node by node, what
becomes an NPU operator:

1. Convolutions and operators that run as convolutions take the activation
   after them. These are ConvTranspose, AveragePool, a Gemm or MatMul of one
   vector, and global average pooling.
2. Group normalisations, LayerNorms, linear layers on token sequences and
   attention (fp16, or int8 with `--int8-linear`).
3. Elementwise operators after an NPU tensor, and in int8 a residual Add fused
   into the convolution that finishes last.
4. Max pools, additions, upsampling, concatenation, splits and slices along
   channels, sums over channels, and free transposes and reshapes.
5. fp16: a sum of a convolution's or linear layer's output goes into that
   convolution, once it is known which tensors hold multiples of a lookup
   table's step.

Concatenations and splits become channel slices of one buffer. In int8 their
slices start at multiples of 16 channels, and in fp16 at multiples of 8. One
that cannot be laid out so goes back to the CPU. Everything not taken runs on
the CPU.

### 8. Emission and writing

- The nodes are written in graph order (`__main__.emit`).
- Each NPU operator becomes one or more `NpuConv`, `NpuDpu`, `NpuPool`,
  `NpuAdd` or `NpuUpsample` nodes with their hardware attributes.
- Each CPU node keeps its ONNX name, with its attributes resolved
  (`lower.cpu_node`).
- Wherever a tensor is needed on the other side from where it was made, a
  `CpuToNpu` or `NpuToCpu` conversion is inserted.
- An image input the NPU does not read directly gets a `Preprocess` node, the
  normalisation on the CPU.
- `mpack.py` writes the file, and the compiler prints a summary (see
  [Verification](#verification)).

## The input contract

An `.rnpu` is fed the way rknn-toolkit2 feeds a converted model, so it can stand
in for an `.rknn` of the same ONNX model:

- **4-D inputs are images, fed NHWC.** The type and normalisation options
  apply by input position:
  - The model's first input, when it is 4-D, is fed in the type
    `--input-type` gives (`u8`, the default, or `f32`). The runtime
    normalises it as `(x - mean) / std` per channel with `--mean` / `--std`,
    before the network sees it. Mean and std are in the units the input is
    fed in: for `u8`, pixel values 0..255.
  - A list such as `--input-type u8,u8` gives the 4-D inputs at the listed
    positions their types, and they all take the same `--mean` / `--std` (a
    stereo pair).
  - Any other 4-D input is float32, normalised by 0 / 1.
- **Every other input** (token ids, lengths, audio, 3-D sequences) is fed as the
  ONNX model declares its shape, in float32. That includes integer inputs: the
  runtime's CPU tensors are float32.
- **`--plain-input`** feeds the first input as declared, and
  **`--plain-inputs`** feeds every input as declared. Use them for 4-D inputs
  that are not images: a mel spectrogram `[1, 1, 128, T]`, a decoder's cache,
  a streaming encoder's state.
- **Outputs** come back as float32 in the ONNX model's shapes (NCHW).

Where the normalisation runs:

- In an **int8** build with a `u8` image input, the first convolution reads
  the 3-channel pixels directly. The NPU's input converter applies the
  normalisation, and no CPU pass touches the image.
- Otherwise (an **fp16** build, `f32` input, or an image the NPU's tasks cannot
  read in place) a `Preprocess` node normalises the image on the CPU, and the
  result is converted for the NPU.

## Command-line options

`PYTHONPATH=scripts python -m rnpu ONNX OUT [options]`. `ONNX` is the input
model, and `OUT` is the `.rnpu` to write.

### Inputs, shapes and subgraphs

| Option | Default | What it does |
|---|---|---|
| `--shape 1,3,640,640` | the file's shapes, unknown dims = 1 | Static shape of an input. Repeat it once per input, in the model's input order (`--shape 1,8,256 --shape 1,8,5 --shape 1,8,2`). With `--inputs`, the shapes belong to the `--inputs` tensors, in their order. |
| `--inputs T1,T2,...` | the model's inputs | Compile the part of the model that starts at these tensors, as rknn-toolkit2's `load_onnx(inputs=)` does. A tensor the model computes becomes a float32 input. Its shape must come from `--shape`, or the compiler stops with `--inputs T: give its shape with --shape`. The model's other inputs, and the nodes only they fed, go. |
| `--outputs T1,T2,...` | the model's outputs | Compile the part of the model up to these tensors. Nodes that only fed other outputs are dropped. Use it to cut a detector before its NMS or TopK. |
| `--fix-input NAME=V[,V...]` | none | Hold an input at constant values, as many as it has elements, folded into the graph. The input is no longer fed. Use it for a length that must equal the padded size the model is compiled for: SenseVoice-Small is compiled with `--fix-input x_length=166`, since the mask it makes from `Range(0, length)` takes the length's value as its shape. Repeatable. |
| `--mean M[,M...]` | 0 | Per-channel mean of the image inputs, in the units they are fed in. One value applies to every channel; otherwise give one per channel. |
| `--std S[,S...]` | 1 | Per-channel standard deviation, the same way. A model that divides by 255 takes `--mean 0,0,0 --std 255,255,255`. One that expects raw 0..255 takes `--mean 0,0,0 --std 1,1,1`. ImageNet normalisation in 0..255 units is `--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375`. |
| `--input-type u8\|f32` | `u8` | How the model's first input is fed when it is 4-D: bytes or float32. A comma-separated list (`u8,u8`) gives each 4-D input at those positions its type, normalised with the same `--mean` / `--std`. Inputs fed as declared are float32 whatever this says. |
| `--plain-input` | off | Feed the first input as the ONNX model declares it, not NHWC (an audio or feature input). |
| `--plain-inputs` | off | Feed every input as declared: 4-D state or cache tensors that are not images. |
| `--bgr` | off | The model takes BGR. Image files given to `--calib` and `--sample` are converted to BGR after loading. The application must feed BGR too: nothing is converted at run time. |

### Precision

| Option | Default | What it does |
|---|---|---|
| `--precision cpu\|int8\|fp16` | `cpu` | `int8`: the NPU in int8. It needs `--calib` or a QDQ model. `fp16`: the NPU in fp16. It needs no calibration, but give a `--sample`. `cpu`: every node on the CPU in float32, the reference a build is checked against. |

### Calibration and quantization (int8)

| Option | Default | What it does |
|---|---|---|
| `--calib LIST` | none | Calibration inputs: a text file, one sample per line (format below). Required for `int8` unless the model is already quantized (QDQ). Ignored by `fp16` and `cpu`. |
| `--calib-count N` | 100 | Use the first N lines of the list. |
| `--calib-method minmax\|percentile\|mse` | `minmax` | How each activation's range is set from the calibration runs (see [Range methods](#range-methods)). |
| `--equalize` | off | Cross-layer equalization of Conv → [ReLU \| LeakyReLU] → Conv pairs before calibration. Exact in float, it helps depthwise networks whose channels differ widely after BatchNorm folding. It is not applied to a QDQ model. |
| `--bias-correct N` | 0 (off) | Remove the mean error quantization adds to each NPU convolution's output, per channel, measured on the first N calibration inputs in a fake-quantized simulation. Check the result: it helps some models and harms others. |
| `--sensitivity N` | 0 (off) | Print the NPU operators whose float copy would buy the most accuracy (leave-one-out over N calibration inputs). Diagnostic only: the build is unchanged. |
| `--fp16-ops N` | 0 (off) | Mixed precision: compute in fp16 the N convolutions that `--sensitivity`'s ranking puts first. Their input and output stay int8, while their weights are not quantized and their sum is fp16. The ranking uses max(`--sensitivity`, 8) calibration inputs. |
| `--pc-outputs` | off | Give an int8 convolution whose output only the CPU reads its own step and zero point per channel. Use it for heads whose channels hold different quantities (a pose head's coordinates and visibilities, a box's distribution bins). It needs `--calib`. |
| `--float-outputs` | off | The convolutions that make the graph's outputs (through Concat, Reshape, Transpose, Sigmoid, Flatten, Squeeze, Unsqueeze, Mul, Add, Slice or Split only) run on the CPU in float32, so no output passes an int8 quantization. |
| `--int8-linear` | off | Run a transformer's linear layers on token sequences on the NPU in int8. Its LayerNorms, attention heads and residual stream then also run on the NPU, in fp16 between int8 tensors. Without it an int8 model's transformer parts stay on the CPU. YOLO11n / YOLO26n's PSA attention moves to the NPU with it. |
| `--int8-gates` | off | A squeeze-and-excitation's product by its gate runs on the NPU, through fp16 and back (one more rounding), not on the CPU. It pays where the maps are large and costs accuracy where they are small. |
| `--int8-se16` | off | A whole squeeze-and-excitation block runs in fp16 on the NPU and is quantized once at the end: the mean over the map, 1x1 conv → ReLU → 1x1 conv → HardSigmoid, and x × gate. |

### fp16 options

| Option | Default | What it does |
|---|---|---|
| `--legal 0\|1\|all` | `RNPU_LEGAL`, else `1` | Which operators without an NPU unit are rewritten with the units the NPU has (see [Legalization](#legalization)). `0`: none. `1`: those not measured slower than the CPU's own operator. `all`: every one that can be. |
| `--lut-once` | off | Load the lookup table once a run. Hard sigmoids of small outputs (at most 65536 values, squeeze-and-excitation gates) run without the table, as the EW stage's minimum with ones and a ReLU, which is exact. Every hard swish then shares one table step, the coarsest the sample needs. It means fewer NPU tasks, at the cost of coarser steps. |
| `--gate-step-max STEP` | off | An activation x·g(x) (GELU, SiLU, Mish, HardSwish) whose table would hold its outputs in steps coarser than STEP is computed as x times its gate instead: g from a table in steps of 2^-13, the product on the DPU. The table truncates its interpolated outputs to whole steps, which biases large outputs. Example: `--gate-step-max 0.00390625` (2^-8). |
| `--cpu-attention` | off | Products of two activations (attention's scores and values) stay on the CPU. fp16 only: in an int8 build, attention runs on the NPU only with `--int8-linear`, and this option does not change that. |
| `--ksplit-linear K` | `2048` | A linear layer over more than K input channels runs as several convolutions over slices of K / 2 channels or fewer, each adding the one before it. Whole, such a layer's weights pass through the convolution buffer again for every narrow band of tokens the buffer has room for. A vision transformer's MLP projects 4,304 channels back to 1,152; over 1,024 tokens that takes 51.5 ms whole and 7.6 ms in five slices on the RK3588. On the RK3576 the layer by itself takes 34.7 ms and 13.6 ms on both cores. The partial sums are rounded to fp16 between slices, so the outputs change slightly: the relative error of that layer goes from 2.1e-4 to 3.6e-4. A layer with an activation after it gets the activation as a depthwise convolution of its own. `0` keeps such layers whole. A `MatMul` that `RNPU_WIDE` splits into even groups (3,072 or 4,096 channels over at least 64 tokens) is not affected; a `Gemm` of that width over rows is sliced here. |
| `--target both\|rk3588\|rk3576` | `both` | The chip to choose the slices of a large convolution for, one whose weights do not fit the convolution buffer (a 7 x 7 kernel over 512 channels). `rk3576` takes slices whose 16 kernels fit that chip's three 64 KiB weight banks (7 x 7: 96 channels, not 128), so that they need not run in halves. The file runs on both chips either way, and nothing else depends on it. `rk3588` is the same as `both`. |

### Placement

| Option | Default | What it does |
|---|---|---|
| `--npu-until TENSOR` | off | The NPU takes the graph up to the node that makes TENSOR. Every node after that one, in graph order, runs on the CPU. Use it for a model whose head is a few large convolutions and whose rest is many small operators that would cut the NPU's work into many segments. The compiler stops if no node makes TENSOR. |

### Other options

| Option | Default | What it does |
|---|---|---|
| `--no-s2d` | off | int8: keep a stride-2 first convolution of kernel ≥ 5 on the image as it is. By default it runs as a 2x2 space-to-depth copy and a stride-1 convolution: the same integers, about a third of the work. A patch embedding past stride 7 is always rewritten so. |
| `--sample FILE` | random input | The input the float model is run on, to probe shapes, to set fp16 ranges, and for `--ref`. Give an `.npz` holding every raw input as `in0`, `in1`, ... (by the model's input order), or, when the first input is an NHWC image of 1, 3 or 4 channels, an image file or an `.npy` of that input (the other inputs are then random). Without it, or with an image or `.npy` for a model whose first input is not such an image, the inputs are random. |
| `--ref FILE.npz` | none | Save the raw inputs the runtime is fed (`in0`, `in1`, ...) and the float model's outputs on them (`out0`, `out1`, ...), for `rnpu.check`. |

Two notes on `--sample`:

- **Raw inputs.** The arrays are what the runtime is fed: an image NHWC
  (`[1, H, W, C]`, uint8 for a `u8` input), anything else as declared. Store
  them as float32, or uint8 for a `u8` image: `rnpu.check` hands them to
  `npu_run`, which accepts only those two types. An input held by
  `--fix-input` needs no entry; the `--ref` file numbers the remaining inputs
  from `in0` in order.
- **Representative values.** Give the sample what the application gives. In
  fp16 the sample's value range sets the lookup-table steps and which tensors
  stay on the CPU. Random input, the default, is uniform 0..255 for the first
  image input, normal(0, 1) for other float inputs, and zeros for integer
  inputs, which rarely looks like real data.

## Environment variables

The compiler reads these `RNPU_*` variables. Variables marked "on" by default
are turned off with `=0`. Variables marked "set" act when they hold any
non-empty value; `=0` counts as set too.

| Variable | Default | Precision | Effect | Use |
|---|---|---|---|---|
| `RNPU_LEGAL` | `1` | fp16 | The legalization mode when `--legal` is not given: `0`, `1` or `all`. | tuning |
| `RNPU_LUT_ONCE` | unset | fp16 | Set: the same as `--lut-once`. | tuning |
| `RNPU_INT8_GATES` | unset | int8 | Set: the same as `--int8-gates`. | tuning |
| `RNPU_INT8_SE16` | unset | int8 | Set: the same as `--int8-se16`. | tuning |
| `RNPU_W16` | on | fp16 | A large constant Gemm (≥ 2^20 weights), or a MatMul by constant `[K, N]` weights (≥ 2^18) against at most 16 rows, that the CPU runs reads its weights in fp16, halving the memory traffic. `0` keeps float32 weights. | tuning |
| `RNPU_GEMM_TOKENS` | on | fp16 | The Reshape → Gemm → Reshape rewrite to a linear layer on tokens. | tuning |
| `RNPU_WIDE` | on | fp16 | Split MatMuls by constant weights with K ≥ 1536 into column groups, where the groups divide K evenly. `--ksplit-linear` takes the others past 2,048 channels. | tuning |
| `RNPU_WIDE_COLS` | `512` | fp16 | The group width of that split. | tuning |
| `RNPU_FOCUS` | on | int8 | YOLOv5's Focus as one stride-2 convolution. | tuning |
| `RNPU_PSA` | on | int8 | The PSA attention rewrite (with `--int8-linear`, not for QDQ models). | tuning |
| `RNPU_BILINEAR` | on | int8 | Linear half-pixel Resizes by an even factor as NPU convolutions. `0` keeps them on the CPU. | tuning |
| `RNPU_FUSION` | on | int8 | PP-LiteSeg's fusion blocks as NPU operators. | tuning |
| `RNPU_POST_AFFINE` | on | int8 | w·x + b after a hard swish (PP-LCNetV3's learnable affine blocks) applied in the activation's output converter: one quantization instead of two. | tuning |
| `RNPU_INT8_EW2` | on | int8 | Add, Mul and Max of two tensors on the NPU. `0`: Add only. | tuning |
| `RNPU_INT8_HEAD_ACT` | on | int8 | An activation alone whose result is a model output stays on the CPU, where the runtime looks it up as the int8 tensor comes over. `0` puts it on the NPU. | tuning |
| `RNPU_PC_SPREAD` | `1024` | int8 | Each weight channel's scale is kept at 1/N of the largest channel's or more (the DPU's per-channel multiplier has 16 bits). | tuning |
| `RNPU_SRC_ROOT` | unset | int8 | A prefix for calibration-list paths that exist neither as written nor relative to the list. The prefix is prepended as is, so `RNPU_SRC_ROOT=/path/to/copy` turns `/path/in/list.jpg` into `/path/to/copy/path/in/list.jpg`. Use it for a list written on another machine. | convenience |
| `RNPU_LN_WIDE` | unset | fp16 | Set: every LayerNorm keeps its sums in bf16, even where the sample shows fp16 holds them. | debugging |
| `RNPU_LN_DEBUG` | unset | fp16 | Set: print each LayerNorm input's largest magnitude, smallest variance and prescale. | debugging |
| `RNPU_CPU_LAYERNORM` | unset | fp16, int8 | Set: LayerNorms stay on the CPU. | debugging |
| `RNPU_ATTENTION_CPU_HEADS` | unset | fp16, int8 | Set: attention heads are not read in place from their projections. Each head's rows are converted per head instead. | debugging |
| `RNPU_CPU_SOFTMAX` | unset | fp16, int8 | Set: attention not read in place leaves its softmax to the CPU (its two products may still run on the NPU). | debugging |
| `RNPU_INT8_NO_EW` | unset | int8 | Set: skip the int8 elementwise pass that runs after pools, additions and concatenations are planned (per-channel scales and shifts and lone activations after them), and with it the `--int8-gates` products. | debugging |

The runtime's own variables (`RCDL_NPU_*`, for example `RCDL_NPU_DUMP`) are
described in [NPU_RUNTIME.md](NPU_RUNTIME.md).

## Quantization in depth

### What is quantized, and how

- **Activations:** per-tensor, asymmetric uint8. A range [lo, hi], widened to
  include 0, gives the step s = (hi − lo) / 255 and the zero point
  zp = round(−lo / s), clipped to 0..255. A value x is stored as
  q = clip(round(x / s) + zp, 0, 255); the NPU holds q − 128 as int8.
- **Weights:** per output channel, symmetric int8 in [−127, 127], with the
  scale s_c = max|w_c| / 127. A channel whose weights are all multiples of half
  its largest one (a bilinear filter's 1/2 and 1) takes 126 steps for the
  largest instead, which makes it exact. Two limits raise a channel's scale:
  - the bias must fit int32 in units of s_x · s_c (s_x is the input's step);
  - no channel's scale may fall below 1/1024 of the largest channel's
    (`RNPU_PC_SPREAD`). The DPU requantizes each channel with a 16-bit
    multiplier, so a channel far below the largest would keep too few bits.
- **Biases:** int32, in units of s_x · s_c.
- **Tensors that share one quantization:** these are tensors joined into one
  buffer by a concatenation or split (channel views), a max pool's or
  upsampling's input and output, and a pixel shuffle's copies. Each such
  group takes the union of its members' ranges.
- **Sigmoid outputs** fused into a convolution keep the full [0, 1] range
  (s = 1/255, zp = 0), whatever range calibration saw. A detector ranks by its
  most confident scores, and a calibrated range would clip them.
- **What stays in float:**
  - the CPU's operators (float32);
  - with `--int8-linear`, the fp16 islands (LayerNorms, attention, the
    residual stream);
  - `--int8-se16` blocks and `--fp16-ops` convolutions (fp16);
  - outputs that `--float-outputs` keeps on the CPU.

### Models that are already quantized (QDQ)

A model with QuantizeLinear / DequantizeLinear nodes, as onnxruntime's static
quantization writes it, is taken as it is.

- **Activations:** a QuantizeLinear that only DequantizeLinears read, with one
  constant scale, marks its tensor's scale and zero point. The QDQ marks win
  over calibration.
- **ReLUs:** the ReLU that the quantizer folds into a uint8 zero point of 0 is
  put back.
- **Weights:** the int8 weights of a DequantizeLinear of a constant are used
  as they are, per tensor or per channel, with their zero points. They must
  be int8.
- **Other Q/DQ nodes:** a QuantizeLinear or DequantizeLinear that computes
  values stays in the graph and runs on the CPU.

With a QDQ model, `--calib`, `--calib-method` and `--equalize` are not used.
`--bias-correct`, `--sensitivity` and `--fp16-ops` stop with "needs --calib",
and `--pc-outputs` does nothing. If a tensor the NPU needs carries no QDQ mark,
the compiler stops with `<tensor>: no calibration range`. Compiling a QDQ model
with `--precision fp16` or `cpu` drops the quantization and runs the
dequantized weights.

### Calibration data

`--calib` names a text file with one sample per line. A line holds one file per
model input, in input order, separated by whitespace (rknn-toolkit2's dataset
format):

```
images/0001.jpg
images/0002.jpg
pairs/left_07.png pairs/right_07.png
```

- **Image files** (any format Pillow reads) are converted to RGB, or to
  grayscale for a 1-channel input, and resized to the input's height and width
  with bilinear filtering. The resize stretches: no letterbox and no crop.
  With `--bgr` the channels are then reversed.
- **`.npy` files** hold the raw input. A 4-D image input accepts NHWC
  `[1, H, W, C]` as it is and NCHW `[1, C, H, W]` transposed, cast to uint8
  for a `u8` input. Other inputs take the declared shape (or the same number
  of elements). Use `.npy` when the application preprocesses differently from
  a plain resize, for example a letterbox or a centre crop: store exactly what
  it will feed.
- **Inputs a line leaves out** are filled with random data (uniform bytes for
  the first image input, normal(0, 1) for float inputs, zeros for integer
  inputs). Give every input on every line unless that input does not matter.
- **Paths** resolve as written, then relative to the list file's directory,
  then under `RNPU_SRC_ROOT`.
- **Line count:** the first `--calib-count` lines are used (default 100). Every
  calibration input is held in memory and run through onnxruntime once per
  pass. The shipped ResNet18 and YOLOv8n builds were calibrated on 20 images
  (CHANGELOG).
- **Preprocessing:** the image is normalised with `--mean` / `--std`, exactly
  as at run time, before calibration. So the normalisation flags must be right
  before calibration means anything.

**Use calibration images like the ones the model will see, and never the
images you evaluate on.** A driving model should see its own scenes, a
text-line classifier text lines, and a face model faces. This choice often
matters more than the method. Keep the evaluation set separate: a recipe tuned
on the images it is then scored on looks better than it is. The repository's
YOLOv8n measurements, for instance, use COCO images outside every calibration
set.

### Range methods

Calibration runs the float graph in onnxruntime on every calibration input and
records each float tensor's values. The model inputs' ranges are always the
min / max over the calibration set. For every other tensor `--calib-method`
chooses:

| Method | Range | Passes |
|---|---|---|
| `minmax` | The smallest and largest value seen. | 1 |
| `percentile` | A 4096-bin histogram over [min, max]. The top is clipped at the 99.999 % point, and the bottom at the 0.001 % point when the tensor goes below zero (never above 0). A few outliers no longer stretch the range. | 2 |
| `mse` | From the same histogram, the [a, b] of least uint8 quantization error. The search covers 48 fractions (5 % to 100 %) of the low and high ends, weighing a coarser step against clipped tails. | 2 |

`--pc-outputs` calibrates the channels it applies to one by one, with the same
method.

### Cross-layer equalization

`--equalize` (int8, before calibration) looks for Conv → [ReLU | LeakyReLU] →
Conv chains, where the middle tensor has one reader. The first convolution must
be plain or depthwise, and so must the second.

- Output channel c of the first convolution is divided by
  s_c = √(r1_c / r2_c), clipped to [10^-3, 10^3]. Input channel c of the second
  is multiplied by s_c. r1_c and r2_c are the channel's weight ranges in the
  two layers.
- ReLU and LeakyReLU are positively homogeneous, so the float result is
  unchanged.
- Per-tensor int8 then no longer has to share one step between a channel of
  range 5 and one of 0.05 that the next layer multiplies by 60 (RetinaFace's
  depthwise convolutions after BatchNorm folding).
- Four passes are made over the graph.

`rnpu.trace` needs `--equalize` too when it is used on such a build, because
the intermediate tensors are those of the equalized graph.

### Bias correction

`--bias-correct N` follows the empirical form of Nagel et al., "Data-Free
Quantization Through Weight Equalization and Bias Correction" (2019):

1. It builds a fake-quantized copy of the planned network in onnxruntime.
   Every tensor the NPU holds in int8 is quantized and dequantized with its
   scale and zero point, and every NPU convolution gets the int8 weights the
   runtime gets.
2. It measures each convolution's mean output error per channel, simulation
   against float, over the first N calibration inputs, and subtracts it from
   the bias.
3. It works one convolution depth at a time, each measured with the layers
   before it already corrected. Correcting all at once corrects the upstream
   error twice and diverges.

It prints the number of convolutions and passes and the largest shifts.
Results recorded in CHANGELOG differ by model. Bias correction raised
Real-ESRGAN's closeness to float, while YOLOv8n's box AP fell from 0.406 to
0.301 with it, so no YOLO build uses it. Judge it on a task metric over
held-out images, not on one sample's cosine.

### Sensitivity analysis and mixed precision

`--sensitivity N` runs the same fake-quantized simulation on N calibration
inputs:

- once with every NPU operator quantized;
- then once per NPU operator with only that one left in float (concats,
  splits and reshapes are skipped).

It prints the cosine of all outputs against the float model for the all-int8
build, and the 20 operators whose float copy gains the most:

```
rnpu: sensitivity: all int8 <cosine>; leave one op in float, the 20 that gain most:
rnpu:   +<gain>  conv   <node name>  -> <tensor> [shape]
```

`--fp16-ops N` acts on that ranking. It takes the first N convolutions with a
positive gain that qualify and computes them in fp16 between their int8 input
and output. The weights are unquantized, and the bias is the one from before
`--bias-correct`. It prints `rnpu: fp16: <tensor> (+gain)` for each.

A convolution qualifies when all of these hold:

- it is plain or depthwise, with ReLU at most (no fused addend, PReLU or
  table activation);
- it does not read the image;
- neither its input nor its output is a view into a concatenation or a token
  tensor.

Where a model's error is spread over its activations rather than in a few
layers' weights, mixed precision changes little: PP-OCRv5's detector went from
a character error rate of 19.8 % to 19.7 % on synthetic pages
([OPEN_NPU.md](OPEN_NPU.md)).

Both analyses run the whole network once per NPU operator per input, so on a
large model keep N small.

### Tensors with non-finite values

Calibration uses only the finite values of a tensor: infinities and NaN are
left out of the min / max and the histograms. Some models hold an infinity by
design (RT-DETR fills the anchors it masks out with one), and the range that
matters is that of the values a quantized tensor could carry. A tensor with no
finite value gets no range, and in the per-channel calibration a channel with
none gets [0, 0].

### Choosing a recipe

1. Make sure the float side is right first. Check the `--precision cpu` build
   with `rnpu.check`: it should reproduce onnxruntime (cosine 1.000000).
2. Get the calibration data right: representative, preprocessed as the
   application does, with the right `--mean` / `--std` / `--bgr`, and separate
   from the evaluation images.
3. Start with `minmax` or `percentile`. Compare with `rnpu.check`, and then on
   a task metric over held-out data.
4. Try `--equalize` for depthwise-heavy networks (MobileNet-style backbones,
   face detectors, OCR detectors).
5. Try `--calib-method mse`. It often gives the best cosine. A better cosine is
   not always better accuracy, though: YOLO26n's MSE ranges raised its worst
   output's cosine from 0.900 to 0.938 and changed its AP by 0.001 (CHANGELOG).
6. Use `--sensitivity` to see whether a few layers dominate. If they do, use
   `--fp16-ops`, `--float-outputs` (for output heads), or `--pc-outputs` (for
   heads whose channels hold different quantities).
7. Try `--bias-correct` last, and keep it only if the task metric improves.

Whether a method helps depends on the model: OSNet is best with plain min / max
([OPEN_NPU.md](OPEN_NPU.md)). The recipes CHANGELOG records for shipped
builds include:

- ResNet18: `mse`, 20 ImageNet images;
- YOLOv8n: `percentile`, 20 images;
- YOLO26: `mse` alone, without bias correction;
- YOLOv8n-pose: `--pc-outputs`;
- YOLO11n / YOLO26n: `--int8-linear`.

### When fp16 is the better choice

- **Transformers and attention-heavy models.** Their activations, outliers in
  the residual stream above all, are what int8 handles worst. An int8 build
  keeps them on the CPU unless `--int8-linear` is given. The repository builds
  its vision transformers (SigLIP, Depth Anything, RF-DETR, EdgeTAM) and every
  speech graph in fp16.
- **Outputs that must match closely:** super-resolution, depth, flow,
  embeddings compared by distance.
- **No representative calibration data.** ArcFace, for example, would need
  aligned 112x112 face crops. fp16 needs none, only a representative sample.
- **An int8 build that stays wrong** after the steps above.

int8 is faster for CNNs that run mostly on the NPU. Build both and compare when
in doubt.

## fp16 builds

An fp16 build has no calibration, but the single `--sample` run still sets
three things:

- **Large tensors stay on the CPU.** A tensor whose largest magnitude on the
  sample passes 32768 (half of fp16's range, which ends at 65504) stays on the
  CPU in float32. The exception is attention scores that are large only below
  zero: the softmax gives such a key probability zero whatever the value, so
  they stay on the NPU.
- **Lookup-table steps.**
  - The DPU's lookup table writes int16 integers, so a table output carries
    its step as a scale, a power of two.
  - The step starts at 2^-12, or 2^-15 for functions bounded by 1 that no
    weight folds in. It doubles until the sample's largest output is under
    15000 steps.
  - Past a step of 2^-4 the table is not used. An x·g(x) activation then runs
    in its gated form, and other activations run on the CPU.
  - `--gate-step-max` lowers that limit for GELU, SiLU, Mish and HardSwish.
- **LayerNorm sums.** A LayerNorm keeps its sums in bf16. Where the sample
  shows the inputs are small (|x| under 100) and the variance clear of fp16's
  subnormals, they stay in fp16, whose mantissa is finer.

So feed `--sample` the kind of input the application feeds, at the same scale.
A sample at the wrong scale gives the wrong steps and moves tensors to the
CPU.

### Legalization

`legal.py` rewrites, in fp16 builds, operators the NPU has no unit for in terms
of units it has (convolutions, the DPU's elementwise stages, tables, pools).
Each rewrite is plain ONNX that computes the same result, and the CPU could run
it too. Rewrites cover:

- dilated and grouped convolutions;
- transposed convolutions at strides 1, 2, 4 and 8;
- padded average pools, `LpPool`, `GlobalMaxPool`;
- linear Resizes;
- edge and reflect Pads, zero Pads;
- slices, splits and concatenations along rows and columns;
- `SpaceToDepth`, `Tile`, `Expand`, `Trilu`, `CumSum`, `LRN`, `LpNormalization`;
- Max / Min of two maps or with a constant, `Where`, `Mod`;
- comparisons followed by a Cast;
- reductions;
- `Softmax` and `LogSoftmax` along any axis;
- `InstanceNormalization`, GroupNorm, MeanVarianceNormalization;
- `Floor`, `Ceil`, `Round`, `Sign`, `ThresholdedRelu`, `Hardmax`,
  `ArgMax` / `ArgMin` over channels;
- `GatherElements` and `Gather` by constant indices;
- forward single-sequence `LSTM` / `GRU`, run step by step;
- elementwise functions (`Exp`, `Log`, `Sqrt`, `Sin`, `Erf`, `Softplus`, ...)
  through the table.

Rules:

- Only nodes whose input the NPU makes are rewritten, plus LSTM, GRU and
  ConvTranspose, which are heavy enough to bring their input over.
- A rewrite is kept only if the planner then takes all of it, and nothing that
  ran on the NPU moves to the CPU.
- It works in up to four rounds and prints
  `rnpu: N operators written with the NPU's`.
- `--legal 1` (the default) leaves out the forms measured slower than the CPU's
  own operator on maps of 40 to 160 pixels a side. These are `Round`, `Sign`,
  `ThresholdedRelu`, `InstanceNormalization`, GroupNorm, `Expand`, `CumSum`,
  `ReduceMin`, `ReduceL1`, `Hardmax`, `LSTM`, `GRU`, `GatherElements`,
  comparisons with their Cast, Max / Min with a constant,
  softmaxes / concats / splits along rows or columns, `ReduceMax` other than
  over the spatial axes, `ReduceL2` over channels, and linear Resizes by more
  than 2.
- `--legal all` takes them too. Use it when a CPU operator would split the
  graph between two NPU parts: Lite Any Stereo is built with `--legal all` so
  that the InstanceNorm before its correlation runs on the NPU. `--legal 0`
  turns legalization off.

Coverage measured on random single-operator models (CHANGELOG): of 463
models over 101 operators, 299 ran wholly on the NPU and correct with the
default, and 393 with `all`.

## Operator coverage

This is a summary of what the planner (`npu.py`) and the legalization
(`legal.py`) put on the NPU. Every condition comes from the code. When a
condition fails, the node runs on the CPU.

### On the NPU in int8 and fp16

| Operator | Conditions and notes |
|---|---|
| `Conv` (2-D, and 1-D over `[1, C, L]`) | Groups 1 or depthwise; kernel ≤ 16×16, stride ≤ 7, padding ≤ 15, batch 1; the weights must fit the convolution buffer. `auto_pad` SAME is converted. Dilation only in fp16 (taps up to 31 apart). In fp16, other groupings come through legalization, and a convolution whose weights do not fit runs over slices of its input channels. In int8, a 1-channel input is taken only by a plain (not depthwise) convolution that does not feed a sigmoid gate. |
| Activations fused into the convolution or linear layer | `Relu`, `LeakyRelu`, `PRelu` (one slope per channel; in int8 slopes in [−2, 2)), `Sigmoid`, SiLU (`x * Sigmoid(x)`), `HardSwish`, `HardSigmoid`, `Gelu` (erf and tanh forms), `Tanh`, `Mish`, `Elu`, `Clip` within [−8, 8]. In fp16, also any chain of elementwise operators whose other operands are constant numbers, as one table of its values. |
| `ConvTranspose` | Kernel = stride ∈ {2, 4, 8} on both axes or on one (no padding, group 1), in the NPU's deconvolution mode. 1-D along a row with stride ∈ {2, 4, 8} ≤ kernel ≤ 16 and padding < kernel. The deconvolution mode computes another result at other strides, so those are not given to it. fp16 legalization adds other kernels and paddings at strides 1, 2, 4 and 8, and 1-D ones at any stride by their output phases. |
| `DepthToSpace` (block 2, 4, 8) | Two one-axis transposed convolutions. |
| `MaxPool` | Square kernel, equal strides, at least 2 channels; `ceil_mode` only at stride 1; stride-1 "same" pools past 5x5 are cascaded. |
| `AveragePool` | As a depthwise convolution (kernel ≤ 16, stride ≤ 7). In int8 a pool that excludes the padding its windows reach takes a factor per output row and column; in fp16 that form comes through legalization. |
| `GlobalAveragePool`, `ReduceMean` over H and W | A map up to 16×16 in one step; larger maps through staged block means. |
| `Gemm` / `MatMul` of one vector `[1, K]` by constant weights | A 1x1 convolution. |
| `Add` of two tensors of one shape | int8 and fp16 (int8 also `Mul` and `Max`). In int8 a residual Add (and its ReLU) goes into the convolution that finishes last, if that convolution has no activation and is not depthwise. In fp16 the same, for an ordinary convolution or a linear layer whose output nothing else reads, unless an operand comes from a lookup table (its values are multiples of the table's step). |
| Per-channel scale and shift (BatchNormalization, Mul / Add / Sub / Div by a constant) after an NPU tensor | fp16: always. int8: with an activation after it, or alone between two NPU operators (otherwise one more requantization would cost accuracy). |
| An activation alone after an NPU tensor | As an identity depthwise convolution with the activation. In int8, not when its result is a model output (`RNPU_INT8_HEAD_ACT`). |
| `Resize` nearest ×2, ×4, ×8, ×16 | A chain of ×2. |
| `Resize` linear | int8: half-pixel by an even whole factor, rewritten into convolutions. fp16: through legalization (×2 by default, ×4 and ×8 with `--legal all`). |
| `Concat`, `Split`, `Slice` along channels | As views of one buffer, offsets a multiple of 16 channels (int8) or 8 (fp16); otherwise on the CPU. |
| `ReduceSum` over channels | A 1x1 convolution of ones. |
| `Transpose`, `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze` | Free where the NPU layout is the same (`[1, M, K]` tokens and `[1, K, M]` channels; `[1, H, W, C]` and `[1, C, H, W]`); otherwise on the CPU. |

### On the NPU in fp16 (and in int8 with `--int8-linear`)

| Operator | Conditions and notes |
|---|---|
| Linear layers on token sequences: `MatMul` / `Gemm` by constant weights over `[..., M, K]` | A 1x1 convolution over M pixels of K channels, with the bias Add after it, a per-channel layer scale (fp16) and a ReLU or table activation. More than 8191 outputs run as slices of 8176. In int8 the layer itself is int8. |
| Attention: `MatMul(Q, Kᵀ)` [× or ÷ a constant] [+ a mask per key] → `Softmax` → `MatMul(·, V)` | Per head, in fp16, in one NPU segment for all heads. The scale and a constant or computed mask fold into the scores. Q is read as channel slices of its projection, and each head's values are written into the merged tensor. Up to 64 heads, and up to 8191 queries, keys and channels. `--cpu-attention` keeps it on the CPU (fp16). |
| `MatMul` of two activations (other) | One fp16 1x1 convolution per batch element, the second operand loaded as its weights on every run. |
| `LayerNormalization` over the last axis of a token sequence | K from 8 to 8191 channels. In int8 the LayerNorm runs in fp16 between int8 tensors. |
| Residual stream | fp16: a sum where one side comes from the CPU is taken once its readers are on the NPU. int8 with `--int8-linear`: the stream stays fp16, and each sum adds the int8 branch times its layer scale. |

### On the NPU in fp16 only

- **Elementwise:**
  - `Add` and `Mul` of two NPU tensors; a sum of operands in two units has the
    finer one converted;
  - x × a per-channel gate (squeeze-and-excitation), and x × a per-token mask
    made on the CPU;
  - `Max`, `Min`, `Sub`, `Abs`, `Floor`, `Ceil` in the EW unit, when they come
    from legalization;
  - `Sqrt` and `Reciprocal` of non-negative maps (a bit trick and Newton
    steps).
- **Softmax** over channels, or over a token tensor's last axis: up to 8191
  pixels and 8176 channels.
- **Group normalisation exported elementwise:** the statistics on the CPU, the
  per-channel scale and shift a depthwise convolution with run-time weights.
- **Batches of 2 to 8** through per-element operators, unrolled.
- **Patch embeddings** with kernel = stride > 7.
- **Everything legalization adds** (see [Legalization](#legalization)).

### int8-only forms

- **The image input:** the first convolution reads the image's pixels and
  normalises them in the NPU's input converter. A stride-2 kernel-≥5 stem runs
  as a space-to-depth copy plus a stride-1 convolution, and a patch embedding
  (kernel = stride, 8 to 14) on the image is rewritten the same way.
- **Pattern rewrites:** YOLOv5 Focus, PP-LiteSeg fusion blocks, linear
  Resizes.
- **w·x + b after a hard swish** goes into the output converter.
- **Squeeze-and-excitation** with `--int8-gates` / `--int8-se16`.

### On the CPU

- **Integer tensors** (token ids, indices, TopK's indices): fp16 cannot hold
  large integers exactly, and int8 none.
- **Everything the planner does not take:** the CPU runs it in float32 with
  the runtime's CPU kernels. These cover:
  - elementwise operators with broadcasting, and comparisons;
  - reductions, softmaxes, normalizations;
  - `MatMul`, `Gemm`, `Conv`, `ConvTranspose`, pools (also over three
    dimensions);
  - the data-movement operators: `Gather*`, `Scatter*`, `Slice`, `Pad`,
    `Tile`, `Expand`, `Transpose`, `Concat`, `Split`, `DepthToSpace`;
  - `Resize`, `GridSample`;
  - `LSTM`, `GRU`, `RNN`;
  - `TopK`, `OneHot`, `CumSum`, `CumProd`, `Einsum`, `Trilu`, `LRN`, `Det`,
    `MaxUnpool`, `ReverseSequence`;
  - bitwise operators and `QuantizeLinear` / `DequantizeLinear`.

  `lower.cpu_node` lists them. CHANGELOG records 129 of the 172 operators
  that ONNX's own node tests cover running in full on these kernels.

### What stops the compiler

- Control flow (`If`, `Loop`, `Scan`).
- An operator neither the planner nor `lower.cpu_node` knows. It prints
  `<node>: <op> is not supported on the CPU`; examples are
  `NonMaxSuppression`, `NonZero` and the `Random*` operators. Cut the model
  before such an operator with `--outputs`, or feed its result as an input with
  `--inputs`.
- Refused attributes (see step 3 of the pipeline), MaxPool's indices output,
  Resize's `tf_crop_and_resize`, and bitwise operators on integers wider than
  16 bits.

## Verification

### The compiler's own summary

At the end the compiler prints:

```
rnpu: OUT.rnpu: <nodes> nodes, <tensors> tensors; CpuToNpu:<n> NpuConv:<n> NpuDpu:<n> NpuToCpu:<n> Relu:<n> ...
rnpu: OUT.npz: <k> inputs, <j> reference outputs        (with --ref)
```

The list counts the emitted nodes by type:

- **`Npu*` nodes** (`NpuConv`, `NpuDpu`, `NpuPool`, `NpuAdd`, `NpuUpsample`)
  run on the NPU;
- **`CpuToNpu` / `NpuToCpu`** are conversions, and `Preprocess` is the image's
  normalisation on the CPU;
- **every other name** is a CPU operator: an ONNX operator name, or
  `GroupNormCoef`.

A CPU operator between NPU nodes splits the NPU work into segments, and the
names show which operators did it. Other lines can come earlier: the
legalization count, `--pc-outputs`, bias correction, sensitivity and
`--fp16-ops` reports, and on stderr `rnpu: note: cannot fold ...` for a
constant that is left to the runtime. Errors end the compiler with
`rnpu: <message>` and a non-zero exit status.

### `--sample` and `--ref`

`--sample` sets the input, and `--ref model.npz` saves two things:

- the raw inputs as the runtime takes them, `in0`, `in1`, ... (an image NHWC);
- the float model's outputs on them, `out0`, `out1`, ... (float32), computed by
  onnxruntime on the simplified float graph before any quantization.

This file is what `rnpu.check` compares against.

### rnpu.check

On the board, from the repository root, with RCDL built (`build/npu_run`):

```bash
PYTHONPATH=scripts python -m rnpu.check model.rnpu model.npz [--core N] [--repeat N] [--min-cos X] [--profile] [--npu-run PATH]
```

| Option | Default | Meaning |
|---|---|---|
| `--core N` | `0` | NPU core 0, 1 or 2; `3` runs on all three. |
| `--repeat N` | `1` | Runs, for the timing. |
| `--min-cos X` | `0.999` | The exit status is 1 if any output's cosine is below X. |
| `--profile` | off | Pass `--profile` to `npu_run`: each step's median time, the slowest 30. |
| `--npu-run PATH` | `build/npu_run` | The runner to use. |

It writes the reference inputs as `.npy` files, runs `npu_run` on them, prints
`npu_run`'s report, and then prints one line per output:

```
npu: <ops> ops in <segments> segments, cpu: <nodes> nodes (<Op> <count>, ...); <x> MB of NPU tensors, <y> MB of CPU ones
run: mean <t> ms, min <t>, median <t> (npu <t> ms of the last)
out0 [1, 1000]: cos 0.999xxx, max |diff| <d> (<p>% of range <r>)
```

- **`npu: ... ops in ... segments`** counts the NPU operators and the
  submissions they run as. One segment is the ideal.
- **`cpu: ... nodes (...)`** lists every CPU step by type, conversions
  included (a constant's conversion runs once at load and is not counted).
  This is where an unexpected CPU operator shows.
- **MB of NPU / CPU tensors** is the memory the NPU tensors and the CPU
  arena take.
- **`run:`** gives the wall time per run and the NPU's share of the last run.
- **Per output:** the cosine similarity against the float model, the largest
  absolute difference, and that difference as a share of the output's range.
  A `cpu` build should give cosine 1.000000. fp16 builds are typically 0.9999
  or better (CHANGELOG). int8 builds land lower, and how much lower is
  acceptable depends on the model: set `--min-cos` to suit.

The cosine on one sample is a smoke test, not an accuracy measurement. Judge a
quantized build on a task metric over held-out data.

### npu_run

`build/npu_run model.rnpu in0.npy [in1.npy ...] [--core N] [--repeat N] [--profile | --profile-all] [--profile-segment N] [--out PREFIX]`
runs a model on `.npy` inputs and writes its outputs as `PREFIX0.npy`, ... (the
default prefix is `out`). The inputs must match the model's input shapes and
types (uint8 for a `u8` image, float32 otherwise). See
[NPU_RUNTIME.md](NPU_RUNTIME.md) for its other options.

### Finding where a build drifts: rnpu.trace and rnpu.opcheck

Both read a dump of every tensor of a run, which the runtime writes with
`RCDL_NPU_DUMP=dir`. Set `RCDL_NPU_NO_REUSE=1` with it, so that no tensor's
memory is reused before the dump:

```bash
RCDL_NPU_DUMP=dump RCDL_NPU_NO_REUSE=1 build/npu_run model.rnpu in0.npy
```

- **`python -m rnpu.trace model.onnx dump model.npz [--shape ...] [--mean ... --std ...] [--input-type ...] [--plain-input] [--bgr] [--equalize] [--warn 0.99] [--all]`**
  - It rebuilds the float graph the way the compiler does. Pass the same
    shape, normalisation and input flags as the compile, and `--equalize` if
    the build used it. Other compile options are ignored.
  - It then compares, in graph order, every dumped tensor with onnxruntime's
    value of it.
  - It prints `cosine  max-diff (pct)  Op  tensor`, marks with `<<<` each
    tensor below `--warn`, and ends with the worst cosine. `--all` prints every
    tensor.
  - The first marked tensor is where the drift starts.
- **`python -m rnpu.opcheck model.rnpu dump [--top N]`** (int8 builds)
  - It recomputes each int8 NPU convolution in numpy from the input it
    actually read and the integer weights in the file.
  - It prints the largest difference from what the NPU wrote, in units of the
    output's quantization step, worst first.
  - A difference of a step or two is quantization. More than that points at
    the NPU operator itself, not the quantization.

### A CPU reference build

`--precision cpu` puts every node on the CPU in float32. Checked with
`rnpu.check`, it should reproduce onnxruntime (cosine 1.000000). If it does
not, the problem is in a CPU operator or the graph handling, not in the NPU or
quantization.

## Worked examples

### An int8 classifier: ResNet18

torchvision's ResNet18 exported to ONNX takes the normalised image, NCHW float
1x3x224x224 (`model_zoo/npu_open/resnet18/export.py` writes such a file). The
build feeds bytes and puts torchvision's ImageNet normalisation into the model,
in 0..255 units:

```bash
# calib.txt: 20 ImageNet training images, one path per line (none of them evaluated)
PYTHONPATH=scripts python -m rnpu resnet18.onnx resnet18.rnpu \
    --shape 1,3,224,224 --input-type u8 \
    --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
    --precision int8 --calib calib.txt --calib-method mse \
    --sample cat.jpg --ref resnet18.npz

# on the board
PYTHONPATH=scripts python -m rnpu.check resnet18.rnpu resnet18.npz --repeat 20
```

- The first convolution reads the pixels on the NPU. Its 7x7 stride-2 kernel
  runs as a space-to-depth copy and a stride-1 convolution.
- CHANGELOG records the whole network as one NPU submission.
- With MSE ranges and 20 calibration images, the build scores top-1 78.25 % on
  the 3,925 Imagenette validation images (1000-way), against 77.99 % for the
  float model (CHANGELOG). A difference this small is noise, not a gain.
- The compiler resizes `--calib` images to 224x224 directly. torchvision
  evaluates with a resize to 256 and a centre crop, so to calibrate on exactly
  that, store the crops as `.npy` files (`[1, 224, 224, 3]`, uint8) and list
  those.

### An int8 detector with a calibration list: YOLOv8n

The rknn_model_zoo export of YOLOv8n takes RGB / 255, 1x3x640x640:

```bash
# calib.txt: COCO images that are not in the evaluation set
ls coco_calib/*.jpg > calib.txt

PYTHONPATH=scripts python -m rnpu yolov8n.onnx yolov8n.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 --input-type u8 \
    --precision int8 --calib calib.txt --calib-count 20 --calib-method percentile \
    --sample bus.jpg --ref yolov8n.npz

PYTHONPATH=scripts python -m rnpu.check yolov8n.rnpu yolov8n.npz --repeat 20
```

- **Recorded results.** CHANGELOG records this recipe (percentile ranges, 20
  calibration images) for the repository's int8 YOLOv8n. For that int8 model
  it records a box AP of 0.408 over 471 COCO val2017 images outside every
  calibration set, against 0.411 for the float model. Bias correction lowered
  YOLOv8n's AP (0.406 → 0.301), so this recipe does not use it.
- **The exit status.** `rnpu.check` exits with status 1 when an output's
  cosine is under 0.999, which an int8 output can be. Read the per-output
  lines, or pass `--min-cos`.
- **Letterboxing.** An application that letterboxes frames to 640x640 feeds
  other pixels than calibration images given as files, which are stretched. For calibration that
  matches exactly, write letterboxed frames as `.npy` (`[1, 640, 640, 3]`,
  uint8) and list those.
- **Sigmoid scores** keep the full [0, 1] range, whatever the calibration saw.
- **Pose heads.** For YOLOv8n-pose, add `--pc-outputs`: its box and keypoint
  outputs then get a step per channel. CHANGELOG records AP
  0.4804 → 0.4924 on 4,409 test images.
- **YOLO11n / YOLO26n:** add `--int8-linear` to put their PSA attention on the
  NPU.

### An fp16 speech transformer: Moonshine

`scripts/moonshine_export.py OUT_DIR` writes the encoder over a 10 s window
(`moonshine_s_enc_10s.onnx`, audio `[1, 160000]`), one decoder step
(`moonshine_s_step_l128.onnx`), and a sample of each model's inputs
(`enc_sample.npz`, `step_sample.npz`). Every input is a computed tensor, fed as
declared:

```bash
python scripts/moonshine_export.py moonshine

PYTHONPATH=scripts python -m rnpu moonshine/moonshine_s_enc_10s.onnx moonshine_s_enc_10s_fp16.rnpu \
    --precision fp16 --shape 1,160000 --plain-inputs --input-type f32 \
    --sample moonshine/enc_sample.npz --ref enc_ref.npz

PYTHONPATH=scripts python -m rnpu moonshine/moonshine_s_step_l128.onnx moonshine_s_step_l128_fp16.rnpu \
    --precision fp16 --plain-inputs --input-type f32 \
    --sample moonshine/step_sample.npz --ref step_ref.npz

PYTHONPATH=scripts python -m rnpu.check moonshine_s_enc_10s_fp16.rnpu enc_ref.npz --repeat 5
```

- **The NPU's share.** In an fp16 build the planner takes linear layers,
  LayerNorms, attention (scores, softmax, values) and residual sums to the NPU
  where their conditions hold. `rnpu.check`'s `cpu:` line shows what stayed
  on the CPU.
- **The samples come from real audio.** In fp16 the sample's range sets the
  table steps and decides which tensors stay on the CPU, so a random or silent
  sample gives a worse build.
- **Same pattern elsewhere.** The other speech builds use the same flags with
  their own samples: Kokoro's graphs with
  `--plain-inputs --input-type f32 --sample`, SenseVoice-Small with
  `--fix-input x_length=166`.

Two image inputs, fp16, with full legalization (Lite Any Stereo V2, from
`scripts/las2_export.py`; the sample is an `.npz` of the left and right images
as `[1, 384, 640, 3]` uint8):

```bash
PYTHONPATH=scripts python -m rnpu las2_s.onnx las2_s_640x384_fp16.rnpu \
    --precision fp16 --input-type u8,u8 --mean 0,0,0 --std 1,1,1 --legal all \
    --sample pair.npz --ref las2.npz
```

### Compiling part of a model

PP-DocLayout_plus-L's published ONNX ends in post-processing that the
application does itself. The shipped build is cut before it:

```bash
PYTHONPATH=scripts python -m rnpu PP-DocLayout_plus-L.onnx pp_doclayout_plus_l_800_fp16.rnpu \
    --inputs image --shape 1,3,800,800 \
    --outputs p2o.pd_op.slice.85.0,p2o.pd_op.slice.86.0 \
    --mean 0,0,0 --std 255,255,255 --precision fp16 \
    --sample page.png --ref doclayout.npz
```

- `--inputs image` keeps only the image input. The model's other inputs, and
  what only they fed, go. `--shape` gives the shape of the `--inputs` tensor.
- `--outputs` names the two tensors to stop at, here boxes `[1, 300, 4]` and
  logits `[1, 300, 20]`.
- Tensor names can be found with a viewer such as Netron, or with
  `python -c "import onnx; m = onnx.load('model.onnx'); print([o for n in m.graph.node for o in n.output])"`.
- The same options cut a detection head before its `TopK` or NMS. They can
  also replace a node the backend cannot run by an input: name a
  `RandomNormalLike`'s output in `--inputs`, give its shape with `--shape`,
  and the application feeds the noise.

## Troubleshooting

### An operator falls back to the CPU and splits the graph

1. **Find it.** Look at the compiler's node list for names that are not `Npu*`
   or conversions, or at `rnpu.check`'s `cpu: ... nodes (...)` line.
   `--profile` shows what each step costs.
2. **Find out why.** The planner leaves a node to the CPU when one of the
   conditions in [Operator coverage](#operator-coverage) fails. Common causes:
   - a map wider or taller than 2047, a kernel past 16, a stride past 7, a
     padding past 15;
   - a dilated or grouped (not depthwise) convolution in int8;
   - weights that do not fit the convolution buffer;
   - a concatenation whose channel offsets are not multiples of 16 (int8) or
     8 (fp16);
   - an integer tensor;
   - in fp16, a tensor past 32768 on the sample;
   - a table activation whose outputs need a step past 2^-4.
3. **What to try:**
   - fp16: `--legal all`, a representative `--sample`, and `--gate-step-max`
     for activations past the table's reach.
   - int8 transformers: `--int8-linear`. Squeeze-and-excitation blocks:
     `--int8-se16` or `--int8-gates`.
   - Re-export the model in a simpler form: static shapes, opset 17 or later
     (a native LayerNorm), and no post-processing in the graph.
   - When the CPU part is unavoidable and the NPU part is cut into many small
     segments, `--npu-until` gives the head to the NPU and the rest to the
     CPU. A streaming keyword spotter went from 94 NPU segments and 9.2 ms to
     one segment and 4.7 ms (OPEN_NPU.md).
   - Build fp16 instead of int8, or the reverse: their coverage differs.

### Accuracy is too low

Work through these in order, checking each step with `rnpu.check` and then a
task metric:

1. Is the CPU reference right? A `--precision cpu` build should give cosine
   1.000000. If it does not, report the model; the problem is not
   quantization.
2. Is the input contract right? Check `--mean` / `--std` (in the units fed:
   0..255 for `u8`), `--bgr`, `--input-type`, and whether the model expects
   NHWC images or plain inputs.
3. Is the calibration data representative, preprocessed as the application
   does (letterbox or crop: use `.npy`), and separate from the evaluation
   images?
4. Range method: `percentile` or `mse` instead of `minmax`, with `--equalize`
   for depthwise networks.
5. `--sensitivity 8` to see whether a few operators dominate. If they do, use
   `--fp16-ops N`, `--float-outputs`, or `--pc-outputs`.
6. `--bias-correct 8`, kept only if the task metric improves.
7. In fp16: give a representative `--sample`, and try `--gate-step-max` (for
   example 2^-8) where GELU or SiLU outputs are large. MobileSAM's encoder went
   from cosine 0.99888 to 0.99991 with it (OPEN_NPU.md).
8. `rnpu.trace` to find the first tensor that drifts. For int8,
   `rnpu.opcheck` shows whether an NPU convolution computes what its integers
   say.
9. Build fp16.

### Very slow compiles or running out of memory

- **Calibration** runs the float model on every calibration input with every
  tensor kept as an output, once for `minmax` and twice for `percentile` and
  `mse`. All the inputs are held in memory too. Lower `--calib-count`, or
  compile on a machine with more memory: the `.rnpu` does not depend on the
  machine.
- **`--sensitivity N`** and **`--fp16-ops`** run the fake-quantized network
  once per NPU operator per input. `--fp16-ops` uses at least 8 inputs.
  **`--bias-correct N`** runs it once per convolution depth. On a large model
  use small N, and only when needed.
- **fp16 legalization** plans the graph several times (up to four rounds, more
  attempts when a rewrite is refused), and each plan runs the sample through
  onnxruntime once. `--legal 0` skips it, at the cost of the rewrites.
- **Operators onnxruntime has no kernel for** fall back to ONNX's reference
  evaluator, which is much slower. Re-export with standard operators where
  possible.
- The fp16 statistics are already computed inside the graph, so the sample's
  run needs the memory of one inference. CHANGELOG records Kokoro's
  decoder going from 15 GB (killed) to 1.9 GB this way.

### Shape problems

- **A dynamic dimension becomes 1** when no `--shape` is given, and that is
  rarely what you want. Give `--shape` once per input, in input order.
- **Every shape is static.** A build runs only the shape it was compiled for.
  For variable lengths, compile one build per size and pad (Kokoro ships 256-
  and 512-frame builds). For a length input, use `--fix-input`.
- **A 4-D input that is not an image** is still fed NHWC unless
  `--plain-input` / `--plain-inputs` is given. The symptom is wrong values, or
  no error at all when two dimensions happen to match.
- **`--mean / --std need C values`:** give one value, or exactly one per
  channel.
- **`--inputs T: give its shape with --shape`:** a computed tensor used as an
  input needs its shape.
- **`--inputs T: nothing reads it`:** the cut left that input unused; check
  the names.
- **Batch above 1:** in int8, convolutions need batch 1 and run on the CPU
  otherwise. In fp16, batches of 2 to 8 are unrolled through per-element
  operators.
- **`rnpu.check` reports `outK: N values, expected M`:** the reference and the
  build disagree on a shape. Rebuild both from the same flags.

## The .rnpu file

The compiler writes one binary file: the bytes `RNPU`, a little-endian u32
format version, then a tagged value tree (`mpack.py`) holding the model's
inputs, outputs, tensors and nodes. The version is 3, or 4 when a weight blob
of 64 KiB or more repeats and is stored once (ALBERT's repeated layer in
Kokoro). Every shape is static, the NPU nodes carry their integer or fp16
weights and quantization, and the CPU nodes keep their ONNX operator names with
resolved attributes; `compiler` says which version of RCDL made the file. A
file of a newer compiler that an older RCDL would run wrongly gets a higher
format version, and the older one refuses it and says so. In Python,
`rnpu.mpack.loads(open(path, "rb").read())` returns the tree for inspection.
The format, and how the runtime loads and schedules it, are described in
[NPU_RUNTIME.md](NPU_RUNTIME.md).

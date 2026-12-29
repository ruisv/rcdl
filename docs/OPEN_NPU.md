# The open NPU backend

[中文](OPEN_NPU.zh.md)

RCDL can run models on the RK3588 NPU **without any Rockchip user-space
software**: no librknnrt, no rknn-toolkit2, and no Rockchip header to build.
Its own runtime drives the rknpu kernel driver directly, and its own
compiler and quantizer turn an ONNX model into an `.rnpu` file. Every model
in `scripts/fetch_models.sh` compiles and runs this way, through the same
`Engine` the `.rknn` builds use, and the whole board test suite gives the
same result on both backends.

The stack is three parts, all open source, each with a guide in English and
Chinese:

| Part | Source | Guide |
|---|---|---|
| Compiler and quantizer (ONNX → `.rnpu`) | `scripts/rnpu` (Apache-2.0) | [NPU_COMPILER.md](NPU_COMPILER.md) · [中文](NPU_COMPILER.zh.md) |
| Runtime (runs `.rnpu`: the NPU's command streams and the CPU operators) | `src/npu`, `include/rcdl/npu` (Apache-2.0) | [NPU_RUNTIME.md](NPU_RUNTIME.md) · [中文](NPU_RUNTIME.zh.md) |
| Kernel driver (rknpu 0.9.8 with RCDL's fixes, a loadable module) | `kernel/rknpu-rcdl` (GPL-2.0) | [NPU_DRIVER.md](NPU_DRIVER.md) · [中文](NPU_DRIVER.zh.md) |

The runtime also runs on the board's own (vendor) rknpu driver; the driver in
`kernel/rknpu-rcdl` is for running the NPU on a driver whose source you have,
with its fixes.

This page is the overview: how the backend is put together, how to compile
and check a model, how to debug one, what the hardware does that the code
relies on, and how to extend the backend. The guides above go into each part
in full.

- [Which model file: `.rnpu` or `.rknn`](#which-model-file)
- [Status and scope](#status-and-scope)
- [RK3576](#rk3576)
- [Architecture](#architecture)
- [Compiling a model](#compiling-a-model)
- [Quantization](#quantization)
- [Running and checking](#running-and-checking)
- [Debugging](#debugging)
- [Hardware notes](#hardware-notes)
- [Extending the backend](#extending-the-backend)
- [Tests](#tests)

<a id="which-model-file"></a>
## Which model file: `.rnpu` or `.rknn`

RCDL's own runtime runs an `.rnpu`, Rockchip's librknnrt an `.rknn`. The same `Engine`
opens both, and the task interfaces (detection, segmentation, speech and the rest) are
the same.

| Your case | Take | Why |
|---|---|---|
| RK3576 | **`.rnpu`** | an `.rknn` could return old data up to version 0.12.1; 0.13.0 and newer cure that, at some cost in speed ([below](#rknn-on-rk3576)) |
| RK3588 / RK3588S | either | `.rnpu` is faster for CNNs that run mainly on the NPU ([measurements](#status-and-scope)) |
| RK3588 / RK3588S, the wake-word encoder | **`.rnpu`** | on librknnrt this model's output changes from run to run while other programs read and write much memory, or with several engines of it at once ([measurements](API.md#keyword-spotting-wake-word)) |
| RK356x | `.rknn` | RCDL's own runtime does not support these chips; RCDL is not tested on RK356x at all |
| you have only an `.rknn`, no ONNX | `.rknn` | an `.rnpu` is compiled from ONNX |
| language models | RCDL's model directories | they run on RCDL's own engine only, not through librknnrt ([LLM.md](LLM.md)) |

`.rnpu` is not faster for every model: on one core of an RK3576, ResNet-18 (int8) takes
3.7 ms as `.rnpu` and 3.4 ms on librknnrt ([conditions and other models](#rk3576)). If
speed matters, measure your own model on your own board.

### Changing to `.rnpu`

On Hugging Face the `.rnpu` files are in the same repositories as the `.rknn` files, under
the same names but for the ending (a few models have only an `.rnpu`). Never mind the
`rk3588` in the name: the same `.rnpu` runs on an RK3576 too.

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rnpu
```

**Open it directly;** the rest of the program stays as it is:

```python
engine = rcdl.Engine("yolov8n_rk3588.rnpu")
```

A C++ program that reads `outputData()` itself should know that the outputs of an `.rnpu`
are always FLOAT32 in NCHW, while those of an `.rknn` keep the model's own encoding.

**Without changing the program,** put the `.rnpu` beside the `.rknn`, under the same name,
and set an environment variable:

```bash
RCDL_OPEN_NPU=1 python my_app.py
```

For the whole machine, write the line `open_npu = 1` into `/etc/rcdl/rcdl.conf`. The
environment variable goes first: with `RCDL_OPEN_NPU=0` a program still takes the `.rknn`.
If there is no `.rnpu` of that name beside it, the `.rknn` is loaded as usual, **without
any message**. Do not set this on an RK356x: an `.rnpu` that is found is loaded, and fails.

**To see which one is really in use:**

```python
print(engine.sdk_version())   # "rcdl open npu" for an .rnpu, librknnrt's version for an .rknn
```

Your own model is compiled from ONNX: see [NPU_COMPILER.md](NPU_COMPILER.md).

<a id="rknn-on-rk3576"></a>
### `.rknn` on the RK3576

**On version 0.12.1 or older, update to 0.13.0 or newer, or use the `.rnpu`.** In those versions an `.rknn`
model now and then returns part of the previous run's result, without an error: 0.5 to 6
times in a thousand runs of YOLOv8n in our tests on an RK3576. The cause is in librknnrt.
It writes some of the outputs with the CPU and at the end of a run drops the cache; what
had not reached the memory yet is lost. Programs that use librknnrt without RCDL can see
it too. An `.rnpu` does not use librknnrt and does not have this fault. The same tests on an
RK3588S showed no error.

From 0.13.0 on, `Engine` writes the cache out first and drops it then, and the results
are right. The price depends on how a program uses the inputs and outputs. For YOLOv8n
with librknnrt 2.5.0:

| Conditions | Runs a second |
|---|---|
| `Engine`, RGA writes the input, the CPU does not read the outputs, fixed clocks (about 69 a second) | about 1 % fewer (0.13 ms more for each) |
| a program that calls the rknn API directly, the CPU writes the input and reads all outputs, clocks not fixed (about 45 a second) | 3.0 % ± 1.1 and 5.6 % ± 2.1 fewer in two measurements |

`dup()` is slower too, since it reads the
model file again: 45 ms instead of about 25 for YOLOv8n.

**A program that calls `rknn_run` itself** has to do this step itself on the RK3576,
whether it uses librknnrt directly or through `Engine::handle()`. A context that `Engine`
made has the flag already; for one of your own, give it to `rknn_init`:

```cpp
rknn_init(&ctx, model, size, RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE, nullptr);
// ... rknn_create_mem() and rknn_set_io_mem() for the inputs and outputs, as usual
for (rknn_tensor_mem* out : outputs)  // once, before the first run
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_TO_DEVICE);  // the zeros of new memory are still in the cache: out first

rknn_run(ctx, nullptr);
for (rknn_tensor_mem* out : outputs) {
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_TO_DEVICE);    // first write the CPU's cache out to memory
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_FROM_DEVICE);  // then drop it, and only now read the outputs
}
```

Do not copy such a context with `rknn_dup_context`, which does not pass the flag on; use
`Engine::dup()`.

## Status and scope

- **Experimental.** The file format (`.rnpu` format 3, or 4 when a large
  weight repeats; the runtime reads both) and the C++ API
  (`include/rcdl/npu/`) may still change.
- **SoC:** RK3588 / RK3588S, through the rknpu DRM driver of the vendor BSP
  kernels (rknpu 0.9.8: the vendor's own build or `kernel/rknpu-rcdl`),
  verified on two boards and two kernels (6.1.118, 6.1.141). One core or all
  three. RK3576: through the same driver, verified on one board (kernel
  6.1.141), one core or both; it runs the same `.rnpu` files
  ([RK3576](#rk3576)). RK356x: not supported; opening a model there fails with
  a message that names the chip. Mainline kernels (the `rocket` driver): not
  supported.
- **Building:** RCDL builds and runs `.rnpu` models without Rockchip's
  `rknn_api.h` (`RCDL_WITH_RKNN` off); the header is needed only for the
  `.rknn` path through librknnrt.
- **Precision:**
  - int8: per-channel weights and per-tensor uint8 activations;
  - fp16: the NPU's float path;
  - float32: on the CPU, for what the NPU does not run.
- **Comparing fp16 results across cores.** On RK3588 and RK3588S, the same input
  can produce slightly different values on different NPU cores. For example, with
  every input element set to 0.25, SigLIP B/16 produced identical embeddings on
  cores 0 and 1. Core 2 differed by at most 0.000117 per element. With the sample
  bus and bird photos on RK3588, all three cores agreed byte for byte. For a
  byte-level regression test, select the same core for both runs (for example,
  `rcdl.NpuCore.CORE_0` in Python) and keep a separate reference for each core.
- **Speed:** CNNs that run mostly on the NPU are faster than librknnrt.
  ResNet-18 takes 2.94 ms against 3.90 ms on one core. YOLOv8n takes 11.0 ms
  on one core and 4.25 ms on three, against librknnrt's 16.1-16.7 ms. These
  were measured with the NPU at 1 GHz, DDR at 2112 MHz and the `performance`
  CPU governor.
- **Transformers and speech graphs** run their linear layers (with a GELU
  after them), their LayerNorms, their residual additions, their 1-D
  convolutions and their attention (scores, softmax, values) on the NPU.
  Under the default `schedutil` governor:
  - Paraformer's encoder (fp16, 400 frames) takes 0.51 s on one NPU core and
    0.36 s on three, against 4.6 s with all of it on the CPU (librknnrt's
    build: 0.46 s and 0.40 s);
  - SigLIP (fp16) takes 0.14 s on one core and 0.095 s on three, against
    1.5 s with its LayerNorms, GELUs and MLP outputs on the CPU (librknnrt's
    build: 0.18 s and 0.12 s).

## RK3576

An RK3576 runs the same `.rnpu` files as an RK3588: nothing is compiled again, and
the files on Hugging Face work on both. The runtime reads the chip from the device
tree and writes the registers that NPU has.

- **Cores:** two (`NpuCore.CORE_0`, `CORE_1`), or both on one model (`NpuCore.ALL`).
  `AUTO` spreads engines over the two.
- **Results:** checked on one board (kernel 6.1.141, rknpu 0.9.8) with 80 compiled
  models, on one core and on both. Every run of a model gives the same output. In 79
  of them each NPU convolution, addition, pool and upsampling was also recomputed in
  floating point from its own input (23,535 operators): the RK3576 comes as close as
  the RK3588 does. The compiler's operator tests pass there too, against ONNX Runtime. The two chips' outputs are not always the same to the bit: their
  int8 stages can round differently in the last place.
- **Speed**, the median time of a run with the NPU at 950 MHz, DDR at 2736 MHz and
  the `performance` CPU governor (librknnrt 2.5.0, models converted by toolkit 2.3.2):

  | ms | one core | two cores | librknnrt, one core | librknnrt, two cores |
  |---|---|---|---|---|
  | ResNet-18 (int8) | 3.7 | 2.3 | 3.4 | 2.6 |
  | YOLOv8n (int8) | 10.9 | 7.1 | 12.3 | 9.0 |
  | YOLO11n (int8) | 11.8 | 8.0 | – | – |
  | YOLO26n (int8) | 12.7 | 8.8 | – | – |
  | PP-OCRv5 detector (int8) | 23 | 20 | – | – |
  | ArcFace R50 (fp16) | 25.3 | 17.0 | – | – |
  | Vocos 16 kHz (fp16) | 13.3 | 10.0 | 13.4 | 12.0 |
  | SigLIP B/16 (fp16) | 86 | 67 | – | – |
  | Depth-Anything V2 S, 308 (int8) | 117 | 96 | – | – |

  Two engines, one on each core, do more work in all than one engine on both (YOLOv8n: 177
  images a second against 141). Of our models most take as long as on one core of an RK3588;
  those with much of their work on the CPU take 1.2 to 1.7 times as long, since the A72 cores
  read memory at a third of the A76s' rate.

- **Language models** (`rcdl.llm`) run too, from the same model directories, on both
  cores or on one: results and speeds in [LLM.md](LLM.md#on-an-rk3576).
- **Not supported:** int4 convolutions (`Conv2dDesc::int4`), and a bias on an int8
  convolution with a float32 output (`float_output`).

## Architecture

```
model.onnx ──► scripts/rnpu (Python, offline) ──► model.rnpu ──► rcdl::npu::Model (C++) ──► Engine
               load, fold, calibrate,                           NPU segments: one submission each
               place on NPU / CPU, emit                         CPU operators: float32 kernels
```

**The compiler** (`scripts/rnpu`, `python3 -m rnpu`) works in these steps:

1. It fixes the input shapes. It runs the model once in onnxruntime to learn
   every tensor's shape and type.
2. It folds what the static shapes make constant. BatchNormalization goes
   into the convolution before it, and so does a per-channel Mul / Add / Sub
   / Div that follows one. A max pool larger than 5x5 at stride 1 becomes an
   exact cascade of 5x5 pools.
3. It calibrates, or takes the quantization from a QDQ model.
4. It places each operator:
   - **on the NPU:**
     - convolutions, 2-D and 1-D, with their activation, a residual addition
       and a following max pool fused into them (a zero Pad before a
       convolution becomes its padding);
     - transposed convolutions whose kernel equals their stride, in the
       NPU's deconvolution mode;
     - linear layers over token sequences (fp16, and int8 with
       `--int8-linear`): a MatMul or Gemm by constant weights, with its
       bias and its ReLU or lookup-table activation;
     - products of two activations (attention's scores and values), one
       fp16 convolution per head, with one operand loaded as its weights on
       every run, and the softmax between them (scale and per-key mask
       folded into the scores); Q read as channel slices of its projection,
       each head's values written into the merged token tensor;
     - global average pooling;
     - max pooling and 2x nearest upsampling;
     - additions of two tensors, and in fp16 multiplications, on the DPU
       alone (in fp16 also a transformer's residual sum where only one side
       comes from the NPU);
     - LayerNorm over a token sequence's channels (fp16), as the vendor
       runtime builds it: see [Hardware notes](#hardware-notes);
     - a group normalisation exported elementwise: its statistics on the
       CPU, its per-channel scale and shift (and the activation after it)
       a depthwise convolution with run-time weights and bias;
     - any chain of elementwise operators on one tensor with constant
       numbers, as one lookup table of its values, in the convolution
       before it;
     - with `--int8-linear`, a transformer's LayerNorms, attention heads
       and residual stream in an int8 model: the DPU converts between int8
       and fp16, the LayerNorms and attention run in fp16 between int8
       tensors, and the residual stream stays in fp16 (each sum adds the
       int8 branch times its layer scale and step, per channel);
     - per-channel scales and shifts (BatchNormalization, Mul / Add by a
       constant) after a tensor the NPU made;
     - concatenation and splitting along channels, as views of one buffer;
   - **on the CPU in float32:** everything else.
5. It writes the result, with conversions where the NPU and the CPU meet.

**The runtime** (`src/npu/`) runs the result:

- `Model` loads the file and turns each run of consecutive NPU operators
  into one `Program`, a single submission. It builds every CPU operator once
  at load time (`cpu_ops.cc`, about 125 ONNX operators). It also plans memory
  (see below).
- The NPU layers (`Conv2d`, `Pool2d`, `Add`, `Upsample`) emit register
  commands. `Program` chains the commands into one job, on one core or on
  all three.
- `Device` and `Buffer` talk to the driver: allocation, cache
  synchronisation, submission, and dma-buf import and export.

NPU tensors are int8 `[C/16][H][W][16]` or fp16 `[C/8][H][W][8]`. CPU
tensors are float32 and row-major.

A token sequence `[..., M, K]` is K channels of M pixels on the NPU (the
"rows" layout). It converts to and from the CPU without a transpose, and
`[1, M, K]` and `[1, K, M]` are then the same NPU tensor, so a Transpose
between them costs nothing.

**During a run** the CPU work moves to the fast cores (the A76s), and the
idle worker threads spin instead of sleeping. A thread that waits for the
NPU and then runs a CPU operator would otherwise run it on a slow core at a
lowered clock under `schedutil`. For a graph that alternates between the two
hundreds of times, that costs several times its run time.

**fp16 through the lookup table:** the DPU's table holds int16 integers.
In fp16 the layer writes those integers as fp16 values, so the tensor
carries the table's step as its scale (`q`, a power of two):

- a convolution that reads it folds the scale into its weights;
- a conversion to the CPU multiplies by it;
- a sum needs both operands in one unit, and a product's unit is the two
  scales multiplied;
- in a concatenation that mixes units, the scaled members are copied in
  with a gain.

Each layer's step is chosen from the sample's range, so values stay under
15000 steps. `OUT_CVT_SHIFT` cannot do this scaling instead: in fp16 it is
an integer shift and drops the fraction. librknnrt's own fp16 builds write
int16 activations there instead.

**Memory** is planned by lifetime:

- NPU tensors whose lives do not overlap share a buffer.
- Layer constants (weights, biases, slopes) are slices of shared 4 MB
  buffers, and a layer builds its own command chain only when run on its
  own: a model holds a few hundred NPU buffers. Thousands fragment the NPU's
  address space.
- The CPU's intermediate tensors share one arena.
- Constants stay where the loaded file holds them.
- A layer allocates buffers of its own only when it is run outside a
  model.

**The Engine** runs an `.rnpu` through the usual interface. It is used when
the path ends in `.rnpu`, or when `RCDL_OPEN_NPU=1` is set and an `.rnpu`
sits beside the `.rknn`:

- Inputs are presented as librknnrt presents them:
  - an image is NHWC uint8, with the normalisation inside the model;
  - a float input of an int8 model shows as uint8 unless it is listed in
    `float_inputs`.
- Outputs are float32 NCHW.

Credits: the register database (`src/npu/registers.xml`) and the first
convolution tiling and weight packing come from Mesa's rocket driver (MIT).
The rest was measured on hardware.

## Compiling a model

```bash
PYTHONPATH=scripts python3 -m rnpu model.onnx model.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 --input-type u8 \
    --precision int8 --calib calib.txt --calib-method percentile \
    --sample image.jpg --ref model.npz
```

It needs Python with `numpy`, `onnx` (1.23), `onnxruntime` (1.32) and
Pillow (for image inputs). It runs on any host, the board included. Every
option is explained in [NPU_COMPILER.md](NPU_COMPILER.md).

The input contract is the one rknn-toolkit2 gives a converted model, so an
`.rnpu` stands in for its `.rknn`:

- Every 4-D input is fed NHWC.
- `--input-type` says how the 4-D inputs are fed: one value for the first
  (the others are then float32, normalised by 0 / 1), or a comma-separated
  list, one per 4-D input (`u8,u8`). `--mean` / `--std` normalise the first,
  in the units it is fed in.
- Every other input is fed as the ONNX model declares it.
- `--plain-input` feeds the first input as the ONNX model declares it
  (speech models).

| Flag | Meaning |
|---|---|
| `--shape` | Input shape; repeat it once per input. |
| `--mean`, `--std` | Normalisation of the first input, in the units it is fed in. |
| `--input-type u8\|f32[,...]` | How the 4-D inputs are fed: one value for the first, or one per input. |
| `--plain-input` | Feed the first input as the ONNX model declares it. |
| `--plain-inputs` | Feed every input as the ONNX model declares it: 4-D state or cache tensors (a decoder's keys and values, a streaming encoder's caches), not images. |
| `--fix-input NAME=V[,V...]` | Hold an input at a constant value, folded into the model: a length input that must equal the padded size the model is compiled for (SenseVoice's `x_length`, whose mask `Range(0, length)` takes the input's shape). |
| `--inputs T1,T2,...`, `--outputs T1,...` | Compile the part of the model between these tensors, as rknn-toolkit2's `load_onnx(inputs=, outputs=)`: a tensor the model computes becomes an input (its shape from `--shape`), what only fed the cut part goes. For a noise input in place of a `RandomNormalLike`, or a head cut before its TopK. |
| `--precision int8\|fp16\|cpu` | How the heavy operators run. `cpu` puts everything on the CPU, a reference for the other two. |
| `--calib list.txt` | Calibration images, one path per line. `--calib-count N` uses the first N (default 100).  A line may name one file per input (an image and a `.npy`), as rknn-toolkit2's dataset lists do; inputs a line leaves out are random. |
| `--calib-method minmax\|percentile\|mse` | How activation ranges are set (see [Quantization](#quantization)). |
| `--equalize` | Cross-layer equalization of Conv → Conv pairs, with a ReLU or LeakyReLU between them or nothing. |
| `--bias-correct N` | Empirical bias correction on N calibration inputs. |
| `--sensitivity N` | Print which NPU operators cost the most accuracy. |
| `--float-outputs` | int8: the convolutions that make the outputs run on the CPU in float32. |
| `--cpu-attention` | fp16: products of two activations stay on the CPU. |
| `--legal 0\|1\|all` | fp16: operators the NPU has no unit for, written with the ones it has: 0 none, 1 (the default) those that run faster so, `all` every one that can. |
| `--pc-outputs` | int8: a step and zero point per channel for the convolutions only the CPU reads. |
| `--int8-linear` | int8: a transformer runs on the NPU too: its linear layers in int8, its LayerNorms, attention and residual stream in fp16 (by default an int8 model's transformer stays on the CPU). |
| `--npu-until TENSOR` | The NPU takes the graph up to the node that makes TENSOR; every node after it (graph order) runs on the CPU. For a model whose head is a few large convolutions and whose rest is many small operators that would cut the NPU's work into segments: a streaming keyword spotter (zipformer) goes from 94 NPU segments and 9.2 ms to one and 4.7 ms. |
| `--gate-step-max STEP` | fp16: an activation x·g(x) (GELU, SiLU, Mish, HardSwish) whose lookup table would hold its outputs in steps coarser than STEP is computed as x times its gate instead (g from a table in steps of 2^-13, the product on the DPU). The table truncates its interpolated outputs to whole steps, a bias where its outputs reach the hundreds. Two more operations per activation: MobileSAM's TinyViT encoder, cosine 0.99888 → 0.99991 against the float model at STEP 2^-8, 166 → 197 ms. |
| `--lut-once` | fp16: the lookup table loaded once a run: hard sigmoids of small outputs (squeeze-and-excitation gates) as the EW stage's minimum with ones, exactly, and every hard swish with one table step, the coarsest the sample needs. PP-OCR's direction classifier: 125 → 103 tasks, 0.90 → 0.86 ms. Not the default: in other builds the coarser steps cost up to 2e-4 of cosine. |
| `--fp16-ops N` | int8, mixed precision: the N convolutions whose float copy buys the most accuracy (the leave-one-out ranking `--sensitivity` prints) computed in fp16 between their int8 input and output, with their weights unquantized and their bias as it was before `--bias-correct`. Plain and depthwise convolutions only (no fused addend, PReLU or table activation; not a view into a concatenation). Where a model's error is in its activations rather than a few layers' weights it changes little: PP-OCRv5's detector, CER 19.8 % → 19.7 % on synthetic pages. |
| `--int8-se16` | int8: a squeeze-and-excitation block (mean over the map, two 1x1 convolutions, hard sigmoid, x × gate) as one fp16 step on the NPU, quantized once at the end, instead of its mean and product on the CPU. PP-OCRv6's detector runs in one NPU segment, 55.6 → 52.8 ms; on 120 synthetic pages of known text its F1 and character error rate are as good as the default build's. |
| `--int8-gates` | int8: a squeeze-and-excitation's product by its gate on the NPU (to fp16 and back, one more rounding), not on the CPU. Faster where the maps are large: PP-OCRv4's detector 20.7 → 19.5 ms; its masks agree with the default build's on 99.9 % of the pixels. Not for small maps, where it saves little and the extra rounding costs (PP-OCR's int8 direction classifier lost cosine 0.996 → 0.970). |
| `--bgr` | The model takes BGR: calibration and sample images are loaded as BGR. |
| `--no-s2d` | Keep a stride-2 first convolution of k ≥ 5 as it is, instead of a space-to-depth copy and a stride-1 convolution (a first convolution of stride above 7, a patch embedding, is rewritten either way). |
| `--sample` | An `.npz` (`in0`, `in1`, ...) of inputs to run the float model on; an image or `.npy` for a model whose first input is an NHWC image of 1, 3 or 4 channels (for any other model those are replaced by random inputs). |
| `--ref` | Where to save the sample's input and outputs, for checking. |

Feed `--sample` what the application feeds. The value range matters: in
fp16, any tensor that the sample drives past half of fp16's range stays on
the CPU.

## Quantization

int8 uses per-channel symmetric weights and per-tensor asymmetric uint8
activations, which is what the NPU computes. The compiler offers these
tools, roughly in order of cost:

- **Calibration data like the real input.** A driving model should see its
  own scenes. A text-line classifier should see text lines. People and face
  models should see people. This one choice often matters more than the
  method.
- **`--calib-method`** sets the activation ranges:
  - `minmax` takes the extremes seen;
  - `percentile` clips each range at its 0.001 % and 99.999 % points;
  - `mse` searches each tensor's histogram for the range with the least
    uint8 quantization error.
- **`--equalize`** balances the channels of a Conv → Conv pair (with a ReLU
  or LeakyReLU between them, or nothing). The result is exact in float, and it lets a depthwise layer whose
  channels differ a hundredfold share one int8 step.
- **`--bias-correct N`** works like this:
  1. It simulates the planned int8 network in onnxruntime. Every tensor the
     NPU holds in int8 is fake-quantized with its scale and zero point, and
     every NPU convolution gets the int8 weights the runtime gets.
  2. It measures each convolution's mean output error per channel and
     removes it from the bias.
  3. It works layer by layer: one pass per convolution depth, each measured
     with the layers before it already corrected.
- **`--sensitivity N`** ranks the NPU operators by how much the outputs'
  cosine against the float model improves when only that one stays in
  float. It shows where more precision would pay.

Measured on the board, against the float model, these are the cosines of
the int8 builds. librknnrt's builds of the same models score lower.

| Model | Recipe | Cosine | librknnrt |
|---|---|---|---|
| PP-OCRv5 detection | `--equalize --calib-method mse --bias-correct 8` | 0.980 | 0.905 |
| PP-OCRv5 detection | `--equalize --calib-method percentile` | 0.934 | 0.905 |
| RetinaFace | `--equalize --calib-method mse --bias-correct 8`, calibrated on COCO images of people | 0.989 | 0.987 |

Whether a method helps depends on the model: OSNet is best with plain min /
max. Check every recipe with `rnpu.check`.

## Running and checking

```bash
# Through the Engine (Python or C++), anywhere an .rknn is accepted:
RCDL_OPEN_NPU=1 python3 my_app.py          # uses model.rnpu beside model.rknn
python3 -c "import rcdl; e = rcdl.Engine('model.rnpu')"

# On .npy inputs, with the operator summary and per-step profile:
./build/npu_run model.rnpu input.npy --repeat 20 --profile [--core 3]

# Against onnxruntime on the --ref sample (cosine and max error per output):
PYTHONPATH=scripts python3 -m rnpu.check model.rnpu model.npz --repeat 5
```

`npu_run` prints:

- the placement: NPU operators and segments, CPU nodes by type;
- how much NPU and CPU memory the tensors take;
- the wall time, and the NPU's share of it.

## Debugging

| Variable | Effect |
|---|---|
| `RCDL_NPU_ONE_BY_ONE=1` | Every NPU operator in its own submission. A hang then names the operator. |
| `RCDL_NPU_DUMP=dir` | Writes every tensor of the run as float32 `.npy`, with NPU tensors dequantized. Use it with `RCDL_NPU_NO_REUSE=1`, so that no tensor's memory is reused before the dump. Call `dumpTensors()` before writing the next input. The runtime can reconstruct a fused transpose from the current input. |
| `RCDL_NPU_NO_REUSE=1` | Every tensor gets memory of its own. |
| `RCDL_NPU_POISON=1` | Fills the CPU arena with NaN before each run. It names the first operator that reads memory it never wrote, or that makes NaN from inputs without any. With `=warn` it reports and continues. |
| `RCDL_NPU_LEAKY_LUT=1` | int8 LeakyReLU through the lookup table, not the BN stage, for comparison. |
| `RCDL_NPU_SPIN=0` | Idle worker threads sleep during a run instead of spinning. This uses less power and runs slower under `schedutil`. |
| `RCDL_NPU_BIG_CORES=0` | No pinning of the CPU work to the fast cores. |
| `RCDL_NPU_UCLAMP=N` | Ask the scheduler for a minimum utilization N (0-1024) during a run. It is off by default, because it measured no better. |

`python3 -m rnpu.trace model.onnx dumpdir model.npz [compile flags] [--all]`
compares every dumped tensor with onnxruntime and prints where the cosine
drops. Pass `--equalize` if the model was compiled with it: equalization
rescales intermediate channels, and only the equalized float graph matches
them.

A job that times out ("submit ... failed: Connection timed out") leaks the
driver's IOVA space. Allocations start failing after a few of them, and
then the board needs a reboot.

## Hardware notes

These are measured on RK3588, and each one has a probe case (see
[Tests](#tests)).

**Submission and DMA**

- **No ping-pong submission.** In ping-pong mode the command processor
  prefetches the next task. A lookup-table load writes the table itself, so
  it would rewrite the table under a layer still using it.
- **Feature DMA.** It reads lines in groups of four, contiguous within a
  group: `LINE_STRIDE` is the stride from one group to the next. Any other
  layout needs `GROUP_LINE_OFF`, which makes the stride per line.
- **A task's input address is 16-byte aligned.** An image whose rows are not
  whole 16-byte cells (518 RGB pixels, 1554 bytes) can start a row task only
  at a row a multiple of 16 / gcd(row bytes, 16) (8 for 518) apart; from any
  other row the task reads its rows shifted.

**Convolution buffer**

- **One input row holds at most 2048 64-byte entries** (an fp16 1x1 over
  1024 channels, 80 wide, needs 2560). A wider row runs in column bands,
  with the output's and the addend's line notches set for each band.
- **`FEATURE_GRAINS` is the buffer's ring of input rows.** It must hold the
  task's rows plus the kernel's. Mesa's value of 52 corrupts the first
  output rows of a taller task, and differently on every run.
- **Streamed weights** need room for two groups of kernels. They must not be
  shared across the three cores.
- **Depthwise** reads channels in 64-byte groups, the last one padded to a
  quarter, a half or the whole group. Depthwise with a fused addition hangs.

- **Deconvolution** (a transposed convolution, kernel == stride s): set
  `CONV_CON1.DECONV` and `CONV_CON3.DECONV_X/Y_STRIDE` = s − 1, with conv
  strides 1. `DATA_SIZE0` is the task's input rows, `DATA_SIZE2/3` and the
  DPU take the output's (s times as many), and `PAD_CON0` is k − 1 on top
  and left. The weights are those of the convolution over the input with
  zeros inserted: ConvTranspose's in and out swapped, the kernel rotated by
  180°. Input row i makes output rows [s·i, s·i + s), so tasks are runs of
  whole input rows. Also, width and height registers hold 11 bits: 2047 is
  the most. On one row (`DECONV_Y_STRIDE` 0, a 1 x k kernel) the kernel may
  pass the stride and the left and right padding are k − 1 − p (the
  ConvTranspose's p): a ConvTranspose1d of kernel 4, stride 2, padding 1 runs
  as it is. Down the columns alone (`DECONV_X_STRIDE` 0, a k x 1 kernel)
  works too. An odd number of output channels comes out wrong (3 and 7 do;
  4 to 24 even are exact): `Conv2d` adds a zero channel. DECONV costs as a
  convolution over the output: a k x k kernel takes k² taps of every input
  channel per output pixel, so a pixel shuffle runs as a 1 x k one along
  the row and a k x 1 one down the columns (`pixel_shuffle` in the
  compiler), 1/8 of the 2-D one's time at k = 4.

- **Register groups.** CNA and DPU registers come in two groups that
  alternate between tasks (ping-pong): a task the vendor runtime writes
  only in part inherits the rest from two tasks back, not from the one
  before. RCDL writes every register of every task.

**Arithmetic**

- **Precision codes** (CNA `CONV_CON1`, DPU `DATA_FORMAT`, RDMA
  `FEATURE_MODE_CFG`): 0 int8, 1 int16, 2 fp16, 3 bf16. A stage's 16-bit
  operand (`BS_MUL_CFG`) is in its processing precision: −0.5 is 0xbf00 in
  bf16 and 0xb800 in fp16; an ALU operand (`BS_ALU_CFG`) is fp32.
- **LayerNorm** (the vendor runtime's fp16 recipe, rebuilt from RCDL's
  layers): the negated mean by a K → 16 convolution, x − mean by a 16 → K
  broadcast convolution with x added in the EW stage, the squares written as
  bf16 (fp16 overflows past 65504), their sum by a bf16 convolution, then
  1/√v without a lookup table: read v's bf16 bits as int16 and compute
  `0x5f37 − (i >> 1)` in the BS and BN stages (the fast inverse square root;
  4% off), refined by two Newton steps y·(1.5 − 0.5·v·y²) on the DPU alone.
  A last broadcast convolution multiplies by x − mean in the EW stage. Every
  channel of an atom must hold the sum: a padding channel at 0 becomes
  0x5f37 (10¹⁹), then infinity, and infinity times a zero weight is NaN.
  Where the sample shows the squares fit fp16 (|x| under 100), the squares,
  their mean and both Newton steps stay in fp16 instead (constant 0x59ba),
  the mean taken times 4^k to keep small variances out of fp16's
  subnormals: bf16's 8-bit mantissa costs 0.1% on every 1/√v.

- **Softmax** over channels: `DATA_CUBE_HEIGHT.MINMAX_CTL` = 7 with fp16
  processing, `OFFSET_PEND` = 0xfbff (−65504, the start), surfaces written to
  one place and `FEATURE_MODE` NONALIGN with SURF_LEN = ⌈W/8⌉ gives each
  pixel's maximum over all its channels, one fp16 value per pixel, packed.
  A task takes at most 128 pixels (more hang) and writes from a 16-byte
  aligned address. A convolution reads the packed values as one-element
  pixels (`CONV_CON1` NONALIGN_DMA, GROUP_LINE_OFF, ARGB_IN 8) to broadcast
  them; 1/z is `0x7800 − bits(z)` and three Newton steps. In int16 the
  maximum compares fp16 bit patterns, wrong for negative ones.

- **int8 ↔ fp16 on the DPU alone** (the vendor runtime's conversions
  around its int8 LayerNorm):
  - int8 → fp16: `DATA_FORMAT` 0x40000000 (int8 in and processing, fp16
    out), RDMA mode 0x7801, `BS_OW_CFG` 0x126, `SURFACE_ADD` twice the
    plane (each 16-channel input surface is two 8-channel output ones). It
    writes the stored integers. Processing is integer: the BS ALU adds an
    int32 operand exactly (`+ 128 − zp` gives q − zp), but its multiplier
    saturates past 17 bits, and fp16 processing of an int8 input gives
    garbage.
  - fp16 → int8: `DATA_FORMAT` 0x08000002, `FEATURE_MODE` 0x800001e5
    (COMB_USE), RDMA mode 0x17b49. MRDMA reads each even fp16 surface and
    ERDMA the odd one, a surface further on (`EW_BASE` one plane on,
    `EW_SURF_STRIDE` two planes, both `SURF_NOTCH` one plane more). BS
    multiplies by 1/s and BN adds zp − 128 (fp32 operand). It lands within
    one step of exact rounding (0.3% one off).
  - With `BS_OW_CFG` 0x2 or any other RDMA mode, both hang.
- **Transpose mode** (`DPU_FEATURE_MODE_CFG.TP_EN`, the vendor runtime's
  head split before its attention, int16 processing, `BS_OW_CFG` 0x7fe,
  `WDMA_SIZE_0.TP_PRECISION`): the DPU writes each surface's W x H
  16-byte atoms transposed, atom (w, h) at w·H + h. It moves whole atoms
  (8 fp16 values), so it can lay out K as a convolution's weights but not
  V, which needs its values transposed within the atoms. Not used yet.
- **A multiplier per channel from memory:** BN with `BN_MUL_SRC` reads one
  fp16 value per channel from `BN_BASE_ADDR` with `NRDMA_CFG` DATA_USE 4
  (the fp16 PReLU's slopes are read the same way). DATA_USE 1, 2 and 3
  hang.

- **Rounding** is different in each stage:
  - the BS stage's multiplier rounds half up;
  - the output and addend converters round half to even;
  - lookup-table interpolation rounds down;
  - the BN stage's PReLU rounds half up.
  - the BS stage's per-channel multiply rounds to nearest, a tie to even
    (2832 · 2560 / 2^14 = 442.5 gives 442).
- **int8 LeakyReLU** runs in the BN stage's PReLU mode: the operand is
  round(α·2^14), and `DATA_FORMAT.BN_MUL_SHIFT_VALUE_NEG` = 14. It is exact.
  One slope per channel is the same with the multipliers read from memory
  as int16 (`BN_MUL_SRC`, NRDMA DATA_USE 4), exact for slopes in [0, 1). A
  negative slope saturates, and one past 1 is off by a step here and there.
- **int8 PReLU with any slope in [-2, 2)** (the vendor runtime's
  Real-ESRGAN, read from its trace: the same int16 round(α·2^14) slopes,
  BN shift 0). The BS stage's shifts differ by sign: `BS_MUL_CFG`'s shift
  for a value ≥ 0, `DATA_FORMAT.BS_MUL_SHIFT_VALUE_NEG` for a negative
  one. With the second 14 more than the first, a negative value reaches BN
  with the slope's 2^14 already off, and BN's product needs no shift. So
  the BS multiplier per channel scales the accumulator up to 2^L units per
  output step, and the output converter takes 2^L off (scale 2^14, shift
  L + 14). L is as large as the multiplier's 15 bits and int32 for the
  value before the PReLU allow (its calibrated range, twice), 15 at least.
  A negative value's truncation by 2^14 then costs at most |α|·2^(14 − L)
  steps. Bit-exact against that model: BS rounds to nearest (a tie to
  even), and the output converter rounds half to even.
- **One input channel** (int8): the convolution runs as two, the
  second's weights the zero point. A one-channel tensor fills its 16-channel
  atom all the same, so the second reads that atom's padding times nothing
  (row packing off: it would build its weights from the one).
- **Factors per output row and column** (`Conv2dDesc::row_scale` /
  `col_scale`; an average pool that excludes the padding its windows
  reach, a bilinear filter's edges). Each task reads its BS operands from
  its own address, so a task per region of equal factor reads its own
  multipliers per channel, the factor in them; the output converter is
  sized for the largest. Column regions are column bands. A task over the
  whole input's width that writes fewer output columns needs the DPU's
  notch (the columns at a line's end it leaves to others), as a band does.
- **The per-channel multiplier has 16 bits.** A channel's scale is kept at
  1/1024 of the largest or more.

**Pooling**

- **Pooling unit.** A stride-1 pool with out_w x k over about 80 is split
  into column tasks. A 13x13 pool hangs.
- **Fused pool.** The DPU writes no memory (`OUTPUT_MODE` 1), but its
  destination address must still be valid.

**Three cores**

- Core 0 can fetch the weights (`CONV_CON2` 0x20) or the input (0x50) for
  all three.
- Shared tasks act as a barrier: every core needs the same number of them,
  with the same shared data.

**RK3576**

The units are the RK3588's, their register maps partly not. What differs, measured on
an RK3576:

- **Two cores share one convolution buffer** of 1 MB. Core 0 works in banks 0 to 6
  (64 KB each), core 1 in 7 to 13: the window is in 0x1018, 0x1038, 0x103c and
  0x1040, and a task with the other core's window corrupts what runs there. Of the
  7, data takes 5 beside weights whose group of kernels fits one bank, else 4. One
  row may fill the 5.
- **Weights are always streamed**, a group of kernels (16 fp16, 32 int8) at a time.
  A group past 3 banks runs as two halves, one output surface a task, its weights
  packed in halves.
- **`S_POINTER` is 0x30** in every task of a job submitted without ping-pong. With
  0xe, the last pixels of a task sometimes come out with the next task's parameters.
- **An addend in column bands:** 0x507c is the pixels between its lines; its surface
  notch (0x504c, 0x506c) counts the skipped columns once more.
- **DPU tasks over part of the rows:** 0x40b8 is the output's surface stride less the
  pixels the task writes. Left at 0, two cores write over each other.
- **There is no maximum across the surfaces.** They are compared in the EW stage, a
  block at a time and then the block's halves, and the last one's 8 lanes by three 1x1
  convolutions that swap them. The lanes past the last channel hold zeros: they are brought down to the
  lowest value first, or a pixel whose channels are all negative gives 0.
- **An int8 to fp16 conversion** writes two surfaces a task; `BS_OW_CFG` 0x21111. Set
  for one surface, a tensor of 24 channels hangs.
- **Image rows** are read in units of 16 pixels: others are copied to padded rows.
- **Both cores in one job.** A 1x1 convolution of one pixel with bit 28 of 0x1014, bits 30
  and 31 of 0x1038 and bit 24 of the operation enable is a barrier: neither core goes past
  its own before the other has reached its. Both cores' tasks run back to back, a barrier
  before each step.
- **The DPU writes lanes past the last channel as 0** when 0x402c holds the real count (and
  0x4030 too); with the padded count there, 1 / 0 stays in them, and a convolution that reads
  a NaN, weight 0 or not, gives 0 everywhere.
- **The int8 accumulator out as float32** (`float_output`): precision 5 in bits 29 to 31 of
  0x4010 (the vendor's int32 is 4), `BS_OW_CFG` 0x27777, and the step at 0x40b8 over 8
  surfaces. The BS stage is off and the DPU's RDMA left out of the task: with a bias read
  there the task never ends. Nor does it when the channels are not whole groups of 32, so
  the last group is filled up, and a group of kernels must fit 3 banks (6144 inputs for a
  1x1).
- **Element-wise operations** have the RK3588's numbers but for |a| (5), which is max(-a, a)
  here.

## Extending the backend

**A CPU operator:**

1. In the compiler, map the ONNX node to resolved attributes in
   `cpu_node()` (`scripts/rnpu/lower.py`).
2. In the runtime, add a `build*` function in `src/npu/cpu_ops.cc` and
   dispatch it in `build()`.
3. Kernels:
   - read and write through `Tensor::ptr()`;
   - write every element of the output, since the arena holds another
     tensor's old values;
   - split heavy loops with `parallelFor`.
4. Check the operator with `--precision cpu` and `rnpu.check` (cosine
   1.000000 expected), and with `RCDL_NPU_POISON=1`.

**An NPU operator or a new layer configuration:**

1. Reproduce the configuration in a probe first: `examples/npu_conv_probe`
   for int8, `npu_f16_probe` for fp16, `npu_layer_probe` for pools and
   chains. Probes compare every output against a CPU model of the
   arithmetic and run twice, to catch nondeterminism. Run them on one core
   and on three.
2. If librknnrt runs the same layer, compare its register stream with
   yours. Trace its submissions with an `LD_PRELOAD` shim, then decode them
   with `scripts/npu_regcmd_decode.py`.
3. Add placement in `npu.plan()` (`scripts/rnpu/npu.py`), the node's
   attributes in the emitter, and its parsing and binding in
   `src/npu/model.cc`.

## Tests

On the board, with RCDL built:

```bash
./build/npu_conv_probe [--core 3]     # int8 convolutions: 208 cases, bit-exact
./build/npu_f16_probe  [--core 3]     # fp16 convolutions (with an addend, transposed), linear layers,
                                      # lookup tables, add / multiply, pools, upsampling: 92 cases
./build/npu_ln_probe   [--core 3]     # LayerNorm on the NPU, stage by stage: both recipes, 9 cases
./build/npu_softmax_probe --softmax  # softmax on the NPU, stage by stage: 9 shapes
./build/npu_cvt_probe  [--core 3]     # int8 <-> fp16 on the DPU, the per-channel multiply, element-wise operations: 70 cases
./build/npu_layer_probe [--core 3]    # pools, chains, fused pools: 39 (41 on three cores)
./build/npu_dpu_raw IN OUT 0xREG=0xVAL ...  # one DPU task, every register given, its input
                                      # filled with element indices: what a setting does to the data
RCDL_OPEN_NPU=1 PYTHONPATH=build:python python -m pytest tests/
```

Where a board test depends on one librknnrt build's quantization noise or
on a librknnrt limitation, it states what holds for any faithful build.
`tests/board_models.open_backend()` tells which backend a model path runs
on.

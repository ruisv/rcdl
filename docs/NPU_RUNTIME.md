# The NPU runtime

[中文](NPU_RUNTIME.zh.md)

RCDL's NPU runtime runs `.rnpu` models on the NPU of an RK3588. An `.rnpu`
file is what RCDL's own compiler, `scripts/rnpu`, makes from an ONNX model
([NPU_COMPILER.md](NPU_COMPILER.md)). The runtime drives the NPU through the
ioctl interface of the `rknpu` DRM kernel driver
([NPU_DRIVER.md](NPU_DRIVER.md)), runs the part of the graph that stays on
the CPU with its own kernels, and needs no Rockchip user-space library: no
librknnrt and no `rknn_api.h`.

This page is the reference for that runtime: what it is made of, the file
format it reads, how to call it from C++ and Python, its tools and
environment variables, how to build it, and how to debug it. The measured
hardware rules the code relies on are in [OPEN_NPU.md](OPEN_NPU.md)
("Hardware notes").

- [What the runtime is and is not](#what-the-runtime-is-and-is-not)
- [Requirements](#requirements)
- [Architecture](#architecture)
  - [Overview](#overview)
  - [Tensor layouts](#tensor-layouts)
  - [Device and buffers](#device-and-buffers)
  - [Command streams](#command-streams)
  - [Programs](#programs)
  - [Loading a model](#loading-a-model)
  - [Memory planning](#memory-planning)
  - [CPU operators and threads](#cpu-operators-and-threads)
  - [One core or three](#one-core-or-three)
  - [One inference, step by step](#one-inference-step-by-step)
  - [Network: the format-2 path](#network-the-format-2-path)
- [The .rnpu file format](#the-rnpu-file-format)
  - [Container](#container)
  - [Tagged values](#tagged-values)
  - [Shared blobs (format 4)](#shared-blobs-format-4)
  - [Top-level map](#top-level-map)
  - [Tensors](#tensors)
  - [Inputs and outputs](#inputs-and-outputs)
  - [Nodes](#nodes)
  - [Reading a file](#reading-a-file)
- [Using the runtime](#using-the-runtime)
  - [Through rcdl::Engine (C++)](#through-rcdlengine-c)
  - [What the Engine reports for an .rnpu model](#what-the-engine-reports-for-an-rnpu-model)
  - [From Python](#from-python)
  - [Directly through rcdl::npu::Model](#directly-through-rcdlnpumodel)
  - [The layer API](#the-layer-api)
- [Tools](#tools)
- [Environment variables](#environment-variables)
- [Building](#building)
- [Debugging and profiling](#debugging-and-profiling)
  - [Per-step profile](#per-step-profile)
  - [Dumping every tensor](#dumping-every-tensor)
  - [Checking against the compiler's reference](#checking-against-the-compilers-reference)
  - [Finding a faulty operator](#finding-a-faulty-operator)
  - [Common failures](#common-failures)
- [Related documents](#related-documents)

## What the runtime is and is not

The runtime is:

- **C++17 code** in `src/npu/` and `include/rcdl/npu/`, built as the static
  library `rcdl_npu` (CMake alias `rcdl::npu`). It needs nothing but the C
  and C++ standard libraries and POSIX threads.
- **An executor for `.rnpu` files** of format 3 and 4
  ([The .rnpu file format](#the-rnpu-file-format)). It loads a file once,
  builds the register commands of every NPU operator and the kernel of every
  CPU operator, plans memory, and then runs the model as a fixed list of
  steps, every shape static.
- **A user-space driver for the NPU.** It opens the rknpu DRM node,
  allocates NPU memory through the driver, keeps the CPU caches coherent, and
  submits chains of register-command tasks to one NPU core or to all three.
- **The backend behind `rcdl::Engine`** (and Python's `rcdl.Engine`) for
  `.rnpu` paths, so a compiled model is used exactly like an `.rknn` one.

It is not:

- **A compiler.** Shapes, placement on the NPU or the CPU, quantization,
  fusion and every CPU operator's attributes are decided offline by
  `scripts/rnpu`. The runtime does no shape inference. The few rewrites it
  does at load time are listed in [Loading a model](#loading-a-model).
- **A reader of `.rknn` files.** Those run through Rockchip's librknnrt, in
  RCDL builds that include the `.rknn` path ([Building](#building)).
- **A kernel driver.** It talks to Rockchip's rknpu driver, or to RCDL's
  build of it, rknpu-rcdl, which keeps the same interface
  ([NPU_DRIVER.md](NPU_DRIVER.md)).
- **Portable to mainline kernels.** Mainline Linux drives this NPU with the
  `rocket` accel driver, which has a different interface. `Device::open()`
  looks for a DRM device whose driver is named `rknpu` and fails without one.

The runtime is **experimental**: the file format and the C++ API under
`include/rcdl/npu/` may still change, and those headers are not installed with
the rest of RCDL.

## Requirements

| | |
|---|---|
| SoC | RK3588 and RK3588S (three cores: 0, 1, 2) and RK3576 (two cores: 0, 1), verified. The RK3576's convolution and DPU registers differ from the RK3588's, so it has task emitters of its own (`rk3576…` in `src/npu/conv.cc` and `src/npu/eltwise.cc`); the chip is read from the device tree. The RK3588S2, J and M and the RK3576S, J and M count as the RK3588 and the RK3576. The RK3582 and the RK3583 count as RK3588s; where the vendor driver leaves the third core out (RK3583), RCDL uses two cores. None of these variants has been tested. RK356x and every other Rockchip chip are not supported: `Device::open` refuses them and names the chip. Where the device tree cannot be read (some containers), the chip is taken for an RK3588. |
| Kernel | A Rockchip BSP 6.1 kernel with the rknpu DRM driver. Verified with rknpu 0.9.8 on 6.1.118 and 6.1.141 kernels, and with rknpu-rcdl. Mainline kernels (the `rocket` driver) are not supported. |
| Driver interface | The structures in `src/npu/rknpu_abi.h` are rknpu 0.9.x's, and their sizes are checked at compile time. The runtime reads the driver's version (`Device::driverVersion()`) but does not refuse other versions. |
| Device node | A DRM node of the rknpu driver, opened read-write. Without an explicit path the runtime tries `/dev/dri/renderD128` to `renderD191`, then `/dev/dri/card0` to `card15`. |
| Permissions | The user must be able to open that node read-write. On Rockchip images the render node usually belongs to the `render` group: `sudo usermod -aG video,render $USER`, then log in again. |
| NPU memory | Every NPU buffer comes from the rknpu driver. Its NPU address must be below 4 GiB (the NPU's addresses are 32-bit); the runtime checks every buffer. |
| dma-buf heaps | Not needed by the runtime itself. They matter when a frame from another device is imported (`Buffer::import()`, for example an RGA output in a `/dev/dma_heap/system` buffer), and for the rest of RCDL, which uses more than `system` ([INSTALL.md](INSTALL.md#permissions)). |
| CPU | aarch64; the build refuses any other architecture. The CPU kernels use NEON. The fast cores are found from `/sys/devices/system/cpu/cpu*/cpu_capacity`. |
| Libraries | The C and C++ standard libraries and POSIX threads. No librknnrt, librga or MPP. |

When it scans for the node, the runtime skips any node it cannot open. A
user without permission therefore gets the same error as a board without the
driver: `no rknpu DRM node found under /dev/dri`. Check with:

```bash
ls -l /dev/dri/            # the renderD* nodes and their groups
id                         # is the user in that group?
./build/model_info model.rnpu   # prints "driver 0.9.8" when the node opens
```

## Architecture

### Overview

```
model.onnx ──► scripts/rnpu (offline, Python) ──► model.rnpu
                                                      │
rcdl::Engine / rcdl.Engine ──► rcdl::npu::Model ──────┤ loads, plans memory, builds every step
                                                      │
                     NPU segment ──► Program ──► Device::submit ──► rknpu ioctls ──► NPU
                     CPU step ─────► float32 kernel (cpu_ops.cc), on the worker threads
```

A model runs as a list of **steps** in the order of the file's nodes. A run
of consecutive NPU operators is one step, an **NPU segment**: one submission
to the driver. Every other node is a **CPU step**: an ONNX operator, a
conversion between the NPU's and the CPU's tensors, or the normalisation of
an image input.

| File | What it holds |
|---|---|
| `include/rcdl/npu/device.h`, `src/npu/device.cc` | `Device` (the DRM node, driver actions, submission) and `Buffer` (NPU memory: allocation, mapping, cache sync, dma-buf import and export) |
| `src/npu/rknpu_abi.h` | The driver's ioctl structures and request numbers, restated |
| `include/rcdl/npu/conv.h`, `src/npu/conv.cc` | `Conv2d`: every convolution, tiled into tasks, and its register commands |
| `include/rcdl/npu/pool.h`, `src/npu/pool.cc` | `Pool2d`: max pooling on the PPU |
| `include/rcdl/npu/eltwise.h`, `src/npu/eltwise.cc` | `Add`, `DpuOp` and `Upsample`: operators of the DPU alone |
| `src/npu/ppu_emit.h` | The PPU's register sequence, shared by `Pool2d` and a pool fused into a convolution |
| `src/npu/lut.h` | The DPU's lookup tables: sampling, table ids, the task that loads a table |
| `src/npu/registers.xml`, `src/npu/regs.h` | The register database and the field packers generated from it |
| `src/npu/const_pool.h`, `src/npu/const_pool.cc` | Layer constants as slices of shared NPU buffers |
| `include/rcdl/npu/program.h`, `src/npu/program.cc` | `Program`: tasks chained into one submission, on one core or on three |
| `include/rcdl/npu/model.h`, `src/npu/model.cc` | `Model`: an `.rnpu` file loaded, planned and run |
| `src/npu/mpack.h` | The reader of the `.rnpu` container |
| `src/npu/cpu_ops.h`, `src/npu/cpu_ops.cc`, `src/npu/cpu_index.cc` | The CPU kernels, the worker threads, the scheduling hints |
| `src/npu/layout.h`, `src/npu/half.h`, `src/npu/transpose.h` | Conversions between the CPU's float planes and the NPU's layouts, fp16, blocked transposes |
| `include/rcdl/npu/network.h`, `src/npu/network.cc` | `Network`: the older whole-network format 2 |

The register database (`src/npu/registers.xml`) and the first convolution
tiling and weight packing in `src/npu/conv.cc` come from Mesa's rocket driver
(MIT; the notices are in those files). The rest is RCDL's own.

### Tensor layouts

**On the NPU** a tensor is a stack of 16-byte atoms:

- **int8:** `[C/16][H][W][16]`. Each group of 16 channels is one surface of
  H x W atoms. The stored byte is the uint8 quantized value minus 128, and
  the zero point is given in the uint8 domain, so a value is
  `(stored + 128 - zero_point) * scale`.
- **fp16:** `[C/8][H][W][8]`, a value is `stored * scale`. The scale is 1 for
  a plain fp16 tensor. A tensor that holds a lookup table's integers carries
  the table's step as its scale, a power of two (see OPEN_NPU.md, "fp16
  through the lookup table").
- The channel count is padded up to a whole atom.
- A **view** is a run of channels of another tensor, its root, starting at a
  channel offset that is a whole number of atoms. Its bytes start
  `off / atom * 16 * H * W` into the root's buffer. Concatenation and
  splitting along channels are views, with no copy.
- A **token sequence** `[..., M, K]` is held as K channels of M pixels (the
  "rows" layout). On the CPU the same tensor is row-major `[M][K]`, so the
  conversion needs no transpose.

**On the CPU** every tensor is float32, row-major, whatever its ONNX type.
Integers and booleans are exact in float32 over the ranges these models use.
An input fed NHWC keeps the caller's bytes (uint8 or float32) until the first
step that reads it.

### Device and buffers

`rcdl::npu::Device` is an open DRM node of the rknpu driver.

- `Device::open(path)` opens `path`, or with an empty path scans the nodes
  listed in [Requirements](#requirements). It keeps the first node whose
  `DRM_IOCTL_VERSION` reports the driver name `rknpu`, then reads the
  driver's version and whether the NPU's IOMMU is on.
- Copies of a `Device` share one file descriptor.
- `driverVersion()` is `MAJOR * 10000 + MINOR * 100 + PATCH` (0.9.8 is 908).
- `action(act, value)` issues a raw driver action (`abi::kAct*`: hardware
  version, driver version, frequency, reset, IOMMU state, power on and off).

The runtime uses these driver requests (`src/npu/rknpu_abi.h`):

| Request | Used for |
|---|---|
| `DRM_IOCTL_VERSION` | Finding the rknpu node |
| `RKNPU_ACTION` | Driver version, IOMMU state, other actions |
| `RKNPU_MEM_CREATE`, `RKNPU_MEM_MAP`, `RKNPU_MEM_DESTROY` | Allocating, mapping and freeing NPU memory; querying an imported dma-buf |
| `RKNPU_MEM_SYNC` | Cache maintenance of a buffer the runtime allocated |
| `RKNPU_SUBMIT` | Running a chain of tasks |
| `DRM_IOCTL_PRIME_FD_TO_HANDLE`, `DRM_IOCTL_PRIME_HANDLE_TO_FD` | dma-buf import and export |
| `DMA_BUF_IOCTL_SYNC` | Cache maintenance of an imported dma-buf |

`rcdl::npu::Buffer` is NPU memory with a CPU mapping.

- **Allocation.** `Buffer(dev, size, flags, core_mask)` asks the driver for
  zeroed memory (cacheable by default; `kKernelMapping` is needed for a
  task-descriptor array). With the IOMMU on, the memory is non-contiguous and
  at least 33 pages long: the kernel caches the addresses of freed ranges of
  up to 32 pages for reuse, the rknpu driver does not flush that cache when a
  large allocation finds no room, and a buffer of 33 pages or more stays out
  of it. The buffer is mapped with `mmap`, and `dmaAddr()` is the address the
  NPU sees. A buffer above 4 GiB is refused.
- **Cache coherency.** Buffers are cacheable. Call `syncToDevice()` after the
  CPU writes and `syncFromDevice()` before the CPU reads what the NPU wrote.
  A buffer the NPU will write needs one `syncToDevice()` before its first
  use: the driver zeroes new memory through a cached mapping, and those dirty
  lines could later land on top of the NPU's output.
- **Small buffers.** `Buffer::small(dev, size)` cuts a buffer of at most
  128 KB, at a page boundary, from a 1 MB block that the device's small
  buffers share (only with the IOMMU on; otherwise it is an ordinary buffer).
  Command lists and scratch buffers use it, because a model needs hundreds of
  them and many small allocations leave no address range for a large one. A
  small buffer has no driver object: it cannot be exported and cannot hold
  task descriptors.
- **Import.** `Buffer::import(dev, fd)` makes a dma-buf from another device
  (V4L2, RGA, a dma-heap) usable by the NPU in place. It keeps its own
  reference to the dma-buf, maps it through the dma-buf when the exporter
  allows that, and syncs it with `DMA_BUF_IOCTL_SYNC`, the whole buffer at a
  time. Import a dma-buf once per device, and never one this device exported.
  Rockchip's rknpu maps foreign pages through the NPU's IOMMU, scattered or
  contiguous. A driver build that keeps a private IOMMU domain per core and
  does not map foreign pages accepts only a contiguous dma-buf and refuses a
  scattered one with `ERANGE`; then allocate on the NPU and export instead.
- **Export.** `exportFd()` returns a new dma-buf fd (the caller closes it) for
  another device to read or write in place. The rknpu driver's dma-bufs
  ignore `DMA_BUF_IOCTL_SYNC`, so a CPU that writes through the exported
  fd's mapping must still call `syncToDevice()` on the `Buffer`.

**Submission.**

- `Device::submit(tasks, count, core_mask, timeout_ms = 2000)` runs `count`
  task descriptors on one core (mask 1, 2 or 4) and blocks until the last
  task's interrupt. It returns the driver's hardware time in nanoseconds.
- Jobs are submitted in the driver's PC mode **without ping-pong**, as the
  vendor runtime submits. The command processor then fetches a task only
  once the one before it is done. With ping-pong, a lookup-table load fetched
  early rewrote the table under a layer still using it.
- `Device::submitAllCores(tasks, starts, counts, wait)` is one job of all
  three cores (mask 7, the driver's sub-core slots 2, 3 and 4). Core c runs
  `counts[c]` descriptors from index `starts[c]`, and every core needs at
  least one. With `wait` false the call returns once the job is queued. The
  driver starts a three-core job only when each core has finished the job
  before it, so jobs queued back to back run in order. A queued job is
  submitted with 60000 in its timeout field: when a job is queued, Rockchip's
  driver resets the NPU if a running job is older than that field, which it
  compares in microseconds (see NPU_DRIVER.md, "Job timeouts in the right
  unit").
- A failed submission throws `rcdl::Error` with the `errno` and, on one
  core, how many tasks completed.

### Command streams

An NPU **task** is a list of 64-bit register commands that the NPU's command
processor (the PC) fetches and executes. Each word is
`(target << 48) | (value << 16) | register`: bits 48-63 name the hardware
block (its id plus 1, for example `0x0201` for the CNA), bits 16-47 the
32-bit value, bits 0-15 the register offset. Every list ends with a 4-word
tail: `PC_BASE_ADDRESS` and `PC_REGISTER_AMOUNTS` (the next list's address and
how much of it to fetch, filled in when tasks are chained), a version word,
and `PC_OPERATION_ENABLE`, which starts the blocks.

A layer describes its tasks as `TaskCommands` (`program.h`): the words, the
blocks to enable and the interrupt to wait for, the lookup table the task
needs, the core it runs on when the layer is split across three, and whether
it shares an operand with the other cores.

The layer classes turn a descriptor into tasks:

| Class | Hardware | What it runs |
|---|---|---|
| `Conv2d` (`conv.h`) | CNA, core, DPU (and PPU for a fused pool) | Convolutions in int8 (per-tensor or per-channel weights), fp16 or bf16: depthwise, dilated (up to 31), transposed with kernel equal to stride (the NPU's deconvolution mode); an image input (`PixelInput`: interleaved 8-bit RGB or RGBA pixels, normalised in the input converter); an addend added, or in fp16 multiplied or taken the minimum of, in the EW stage; a fused max pool; an activation (ReLU, a lookup table, or the BN stage's PReLU for an int8 LeakyReLU / PReLU); factors per output row and column; two rows packed into 32 channels for narrow layers; run-time weights and bias for fp16 1x1 convolutions |
| `Pool2d` (`pool.h`) | PPU | Max pooling, int8 or fp16 |
| `Add` (`eltwise.h`) | DPU | `a + b`, `a * b`, or in int8 `max(a, b)`, with an optional ReLU |
| `DpuOp` (`eltwise.h`) | DPU | One DPU pass configured register by register: LayerNorm's steps, a softmax's reduction across channels, int8 to fp16 conversions and back, multiplies per channel |
| `Upsample` (`eltwise.h`) | DPU read DMA | Nearest-neighbour x2 |

Each layer object:

- builds its tasks when it is constructed. A convolution is tiled to the
  convolution buffer, 12 banks of 256 entries of 128 bytes per core: runs of
  output rows, column bands where one input row is too wide, and weights
  streamed through the buffer when they do not fit beside the input;
- can be bound to tensors in NPU memory at a byte offset (`bindInput()`,
  `bindOutput()`, `bindAddend()`, ...) and hands its tasks to a `Program`
  with `commands()`;
- can also run alone with `run()`, and most layers also with `run(in, out)`
  on NHWC uint8 arrays, which is what the probes do. A layer allocates
  buffers of its own only when it runs unbound.

**Constants.** A layer's weights, biases and PReLU slopes are slices of
shared NPU buffers (`const_pool.h`): 4 MB chunks per device and core mask,
each slice 256-byte aligned, a chunk freed with its last slice. A constant
over 1 MB gets a buffer of its own. A transformer compiles to thousands of
layers, and a buffer each would fragment the NPU's address space.

**Registers.** `src/npu/regs.h` is generated from `src/npu/registers.xml` by
`scripts/gen_npu_regs.py` (`--check` reports a stale header). It gives every
register's offset (`REG_<BLOCK>_<NAME>`) and a packer per field that throws
`value V does not fit register field F` instead of truncating.

**Lookup tables** (`lut.h`). The DPU's table is two 513-entry int16 tables:
LE covers inputs from -16384 to 0, LO from 0 to 16384, 32 apart, with values
between entries interpolated and a slope past either end. RCDL samples each
function over [-8, 8] with an input step of 2^-11. A table is identified by
its function, parameters and output step, so layers with the same function
share one. The tables stay loaded in the DPU across tasks; a short DPU-only
task writes them.

### Programs

`rcdl::npu::Program` chains layers into one submission:

```c++
Program prog(dev, core);          // core 0, 1, 2, or kAllCores
prog.append(conv.commands());     // the addresses of the layer's bindings now
prog.append(pool.commands());
prog.compile();                   // optional: run() compiles on first use
prog.run();                       // returns when the last task is done
```

`compile()` builds a **chain**:

- Every task's list is copied, 64-byte aligned, into one command buffer, and
  the tail of each list but the last points at the next one. The fetch
  amount is `ceil((n + 4) / 2) - 1` register pairs for a next list of `n`
  register words, the driver's formula.
- A task descriptor (40 bytes: enable mask, interrupt mask, list address and
  length) is written per task into a kernel-mapped buffer.
- Before a task that needs a lookup table other than the one loaded, a
  table-load task is inserted. A run starts with no table loaded.

**On one core** the whole chain is one `submit()`. The PC walks from list to
list without returning to the CPU.

**On all three cores** (`kAllCores`) each `append()` is one step:

- The step's tasks go to the list of the core each task names. The whole
  program is one job of the three cores, at most 4095 tasks per core.
- A step whose tasks are shared convolutions on every core waits for the
  step before by itself.
- Any other step starts behind a barrier: the same tiny shared 1x1
  convolution on each core, built once per program.
- A shared convolution is one whose operand core 0 fetches for all three
  (`CNA_CONV_CON2` bits 28-30: `0x20` the weights, `0x50` the input). The
  cores' k-th shared tasks run together, which makes them a barrier.
- A core with nothing to do in a job runs a no-op task.

`lastNpuUs()` is the wall time of the last `run()`, and `lastHwUs()` the
driver's own time (commit to completion; on three cores, that of the last
job).

### Loading a model

`rcdl::npu::Model(dev, path, core, fuse_pools, pack_rows)` does all the work
before the first run:

1. **Read and parse.** The whole file is read, its magic and format checked,
   and the value tree parsed; the raw bytes are then freed. CPU constants
   stay where the parsed tree holds them: no copy, unless the data is not
   aligned for floats.
2. **Tensors.** Each tensor is a CPU tensor or an NPU tensor (shape, format,
   quantization, root and channel offset). A view must point at a root NPU
   tensor.
3. **Inputs and outputs.**
   - An input fed NHWC holds the caller's bytes. If the compiler marked it
     `npu_raw`, it lives in an NPU buffer, which the first convolution reads
     itself.
   - A uint8 input must be an NHWC image.
   - An output must be a CPU tensor: the compiler converts NPU outputs.
4. **NPU operators.** For each `Npu*` node the matching layer is built from
   the node's attributes, and each tensor's required size is recorded. With
   `fuse_pools` (default on, one core only), a max pool that alone reads a
   convolution's output, and whose windows reach the output's last row and
   column, runs inside that convolution's task, if the convolution fits in
   one task. With `pack_rows` (default on), narrow convolutions pack two rows
   into 32 channels.
5. **Memory.** NPU buffers and the CPU arena are planned by lifetime
   ([Memory planning](#memory-planning)).
6. **Binding.** Every NPU operator is bound to its tensors' buffers and byte
   offsets.
7. **Steps.**
   - Nodes are taken in file order, and consecutive NPU operators become one
     segment (`RCDL_NPU_ONE_BY_ONE` makes each its own).
   - Each CPU node gets its kernel (`cpu::build()`), and each conversion its
     copy loop.
   - A `CpuToNpu` of a constant into an NPU tensor nothing else writes runs
     once, now, and is not a step.
   - Each segment's layers are appended to a `Program`, which is compiled.
8. **Load-time rewrites** (the same numbers, fewer CPU passes):
   - *Direct run-time weights.* An fp16 1x1 convolution whose weights are a
     CPU tensor converted from one NPU fp16 tensor, read by nothing else,
     takes its weights straight from that NPU tensor. The float copy on the
     CPU is skipped. Off with `RCDL_NPU_NO_DIRECT`.
   - *Tables per channel.* An int8 NPU tensor brought to the CPU, passed
     through elementwise operators of one value per channel, and converted
     back to int8 becomes one table of 256 integers per channel, computed by
     the operators' own kernels.
   - *Tables of one operator.* An elementwise operator that alone reads an
     int8 tensor converted for the CPU, in the step right after the
     conversion (with any additions, subtractions, multiplications or
     divisions by one constant number before it), becomes a table of its 256
     values, looked up as the tensor comes over.
   - The two table rewrites are off with `RCDL_NPU_NO_TABLE`.
   - *RMSNorm in one step.* The chain an exporter makes of RMSNorm,
     `Pow(x, 2)`, `ReduceMean` over the last axis, `Add(eps)`, `Sqrt`,
     `Div(number, .)`, with its intermediate tensors read by the next step
     alone, becomes one kernel in the chain's last step; the multiplications
     by the factor and by a weight of one value per channel after it, and a
     `CpuToNpu` of the result in fp16 rows, join it. The kernel does each
     step's arithmetic in the same order (the squares added in order, in
     double), so the numbers are the unfused chain's.
   - *A conversion with its addition or multiplication.* A whole fp16
     `NpuToCpu` in rows followed by an `Add` or `Mul` of a tensor of the same
     shape, the only reader of the converted tensor, becomes one pass that
     reads the NPU tensor and writes the sum or product (an addition only
     when the tensor's scale is a power of two, by which a product is
     exact).
   - The last two are off with `RCDL_NPU_NO_FUSE`. None of these rewrites
     runs with `RCDL_NPU_DUMP` or `RCDL_NPU_POISON` set, so that every
     intermediate tensor stays visible.

Construction throws `rcdl::Error` with a message that names the node by its
operator and output tensor, for example `NpuConv -> <tensor name>: ...`.

### Memory planning

**NPU tensors.**

- Each root tensor's life runs from the first node that touches it (or any of
  its views) to the last.
- Roots are taken in order of first use, and each gets the smallest free
  slot that holds it, else the largest free one, which then grows. A slot is
  one NPU buffer, a multiple of 4 KB.
- An image input that lives in NPU memory, and a constant converted once at
  load time, keep slots of their own.
- An NPU tensor converted (in the rows layout) into a CPU tensor that serves
  as run-time weights lives until the operator that uses those weights,
  since they may be read from it directly.
- Every buffer gets one `syncToDevice()` when it is allocated.
- `npuBytes()` is the total size of these tensor buffers.

**CPU tensors.**

- Inputs, outputs and tensors that no node touches have storage of their own.
  Constants stay in the parsed file.
- Every other tensor gets a block of one float arena, shared by tensors whose
  lives do not overlap, with the same best-fit rule. Blocks are 64-byte
  aligned.
- A `Reshape` or `Identity` result shares its input's block. Nothing writes a
  tensor once it has been read, so no copy is needed.
- `cpuArenaBytes()` is the arena's size.

**Constants and command lists.** Weights and biases are slices of 4 MB
chunks (see [Command streams](#command-streams)). Command lists are small
buffers, and task descriptors are buffers of their own. A model ends up
holding a few hundred NPU buffers rather than thousands.

`RCDL_NPU_NO_REUSE` turns all sharing off: every NPU root gets its own
buffer, every CPU tensor its own block, and no `Reshape` shares storage.
Use it for dumps.

### CPU operators and threads

The CPU kernels (`src/npu/cpu_ops.cc`, `src/npu/cpu_index.cc`) are float32,
built once at load time from attributes the compiler resolved
(`scripts/rnpu/lower.py`), so no kernel infers a shape. A kernel writes every
element of its output, because its arena block holds another tensor's old
values. The operators, by the name in the file:

| Group | Operators |
|---|---|
| Unary | `Relu`, `Sigmoid`, `Tanh`, `Exp`, `Log`, `Sqrt`, `Abs`, `Neg`, `Erf`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Floor`, `Ceil`, `Round`, `Reciprocal`, `Sign`, `Not`, `IsNaN`, `IsInf`, `Softplus`, `Softsign`, `Mish`, `HardSwish`, `HardSigmoid`, `LeakyRelu`, `Elu`, `Celu`, `Selu`, `ThresholdedRelu`, `Gelu`, `Clip`, `Cast`, `BitwiseNot` |
| Binary, broadcasting | `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max`, `Min`, `Mean`, `Sum`, `Mod`, `PRelu`, `Equal`, `Greater`, `Less`, `GreaterOrEqual`, `LessOrEqual`, `And`, `Or`, `Xor`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitShift`, `Where` |
| Reductions and scans | `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceMin`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ReduceSumSquare`, `ReduceLogSumExp`, `ArgMax`, `ArgMin`, `CumSum`, `CumProd`, `TopK` |
| Softmax and normalisation | `Softmax`, `LogSoftmax`, `Hardmax`, `LayerNormalization`, `InstanceNormalization`, `BatchNormalization`, `LpNormalization`, `LRN`, `GroupNormCoef` (a group normalisation's statistics, RCDL's own) |
| Linear algebra | `MatMul`, `Gemm`, `Einsum`, `Det` |
| Convolution and pooling | `Conv`, `ConvTranspose`, `MaxPool`, `AveragePool`, `LpPool`, `GlobalAveragePool`, `GlobalMaxPool`, `MaxUnpool`, `PoolNd` (pooling over three dimensions, RCDL's own) |
| Data movement | `Reshape` (also written for `Flatten`, `Squeeze`, `Unsqueeze`, `Identity`), `Concat`, `Split`, `Slice`, `Transpose`, `Expand`, `Tile`, `Pad`, `DepthToSpace`, `SpaceToDepth`, `Trilu`, `ReverseSequence` |
| Indexing | `Gather`, `GatherElements`, `GatherND`, `ScatterElements`, `ScatterND`, `OneHot` |
| Resampling | `Resize`, `GridSample` |
| Recurrent | `LSTM`, `GRU`, `RNN` |
| Quantization | `QuantizeLinear`, `DequantizeLinear` |
| Runtime nodes | `Preprocess` (an NHWC input normalised into float NCHW); `NpuToCpu` and `CpuToNpu` are handled by `Model` itself |

An operator outside this list fails at load time with
`RCDL npu cpu: operator X is not supported`. Together with the operators the
compiler rewrites into others, these kernels run 129 of the 172 operators
that ONNX's own node tests cover in full (CHANGELOG).

**Threads.**

- Heavy loops are split with `parallelFor` over a process-wide pool of four
  threads: the calling thread and three workers. Each worker takes chunks as
  it finishes, up to four chunks per thread.
- The pool runs one job at a time. A caller that finds it busy (another
  model's run in another thread) runs its own loop on its own thread.
- The worker threads are pinned to the fast cores.

**During a run** (`Model::run()`):

- The calling thread is pinned to the fast cores, and its affinity is
  restored afterwards.
- The idle workers spin instead of sleeping.
- Under the `schedutil` governor, a thread that waits for the NPU and then
  runs a CPU operator would otherwise run it on a slow core at a lowered
  clock.
- The fast cores are those whose `cpu_capacity` is at least 3/4 of the
  largest. With equal capacities, or none readable, nothing is pinned.
- Optional hints: `RCDL_NPU_UCLAMP` sets the scheduler's minimum utilisation
  for the run's threads, and `RCDL_NPU_KEEP_AWAKE` keeps the CPU that takes
  the NPU's interrupts out of deep idle. Both are off by default
  ([Environment variables](#environment-variables)).

### One core or three

A `Model` is built for **one core** (`core` 0, 1 or 2) or for **all three**
(`kAllCores`, which is 3). This choice is fixed at load time:

- **One core:** every segment is one chain on that core.
- **All three cores:**
  - Every NPU operator is split across the three cores, and every segment is
    one job of the three, with barriers between its operators where needed
    ([Programs](#programs)). Fused pools are not used.
  - **A convolution** is split in one of three ways:
    - by bands of output rows, the default: core 0 fetches the weights for
      all three when every band has work and the weights are not streamed;
    - by groups of output channels (whole groups of 32 in int8, 16 in fp16):
      core 0 fetches the input for all three. This is chosen for a
      convolution that is neither depthwise nor fed an image and has at
      least three such groups, when its weights outweigh its input, its
      output is under 3 rows high, or a row needs column bands;
    - by column bands, band b on core b mod 3, when a row needs column bands
      but there are too few kernels for that (or the convolution is
      depthwise).
  - On the RK3588, a 1x1 convolution over one row of M pixels (a linear layer
    over M tokens) is first read as h rows of w pixels, M = h x w, where
    fewer tasks then fetch the weights: the memory is the same, a long row
    no longer needs column bands, and the outputs of all published models
    we tested are identical.
    Off with `RCDL_NPU_FOLD_ROWS=0`.
  - A transposed convolution is split by input rows. A convolution with
    factors per output row or column runs on core 0.
  - A max pool and an upsample are split by channel groups; `Add` and
    `DpuOp` by row bands.

**Through the Engine**, the core comes from `EngineOptions::core`:

| `NpuCore` | Open backend |
|---|---|
| `Core0`, `Core1`, `Core2` | That core |
| `Core012`, `All` | All three (`kAllCores`) |
| `Auto` (default) | The core with the fewest engines of this process (the lowest of equals), chosen when the engine is made |
| `Core01` | Core 0 or 1, the one with fewer engines |
| Any other mask, such as cores 0 and 2 | Refused |

`Engine::assignedCore()` (Python: `assigned_core`) says which: 0, 1, 2, or 3
for all three. Several engines with `Auto` spread over the cores: three
YOLOv8n engines went from 81 frames a second, all on core 0, to 216 spread
(RK3588S, default governors; CHANGELOG). For throughput, run one engine per
core in its own thread. For the latency of one large model, use all three.

### One inference, step by step

`Model::run()`:

1. Pins the calling thread to the fast cores, turns on spinning for the
   worker threads (unless `RCDL_NPU_SPIN=0`), sets the utilisation clamp if
   `RCDL_NPU_UCLAMP` asks for one, and wakes the keep-awake thread if
   `RCDL_NPU_KEEP_AWAKE` is set.
2. Flushes the CPU cache over every image input that lives in NPU memory,
   since it may have been written in place.
3. With `RCDL_NPU_POISON`, fills the CPU arena with NaN.
4. Runs the steps in order, one at a time, with no overlap between the NPU
   and the CPU:
   - **An NPU segment.** If the segment has run-time weights (attention's K
     and V), they are written into the convolutions' fp16 weight layout,
     from the CPU tensor or straight from the NPU tensor, and flushed. Then
     the segment's chain is submitted, and the call blocks until the NPU is
     done.
   - **A CPU step.** Its kernel runs on the calling thread and splits its
     heavy loops over the worker threads. A conversion from the NPU
     invalidates the source's cache lines first, and a conversion to the NPU
     flushes its result.
   - With `RCDL_NPU_POISON`, a CPU step's inputs are checked for NaN before
     it runs, and its outputs after.
5. Records each step's time in a ring of the last 32 runs, for `profile()`.
6. With `RCDL_NPU_DUMP`, writes every tensor to that directory.
7. Restores the thread's affinity, the clamp and the spinning.

A failure during a step throws `rcdl::Error` naming the step, for example
`RCDL npu model: npu segment K (N ops, T tasks): RCDL npu: submit of T task(s) ...`.
The outputs are float32 in the ONNX output shapes, valid until the next
`run()`. One `Model` runs one inference at a time: `run()` is not meant to be
called on the same object from two threads at once.

### Network: the format-2 path

`rcdl::npu::Network` (`network.h`) loads the older `.rnpu` **format 2**
written by `scripts/npu_compile.py`, a whole quantized CNN from a QDQ ONNX
model, run as one NPU submission (or one three-core job) with the image bound
in place. It is what `npu_classify` and `npu_infer` use. `Model` does not
read format 2; `Network` reads nothing else.

## The .rnpu file format

The writer is `scripts/rnpu/mpack.py` (`dumps()`, used by the compiler), and
there are two readers: `src/npu/mpack.h` in the runtime and `mpack.loads()`
in the same Python module.

### Container

| Offset | Size | Content |
|---|---|---|
| 0 | 4 | The magic `RNPU` (ASCII) |
| 4 | 4 | The format, a little-endian u32: 3 or 4 |
| 8 | to the end | One tagged value, the root: a map |

The runtime reads formats 3 and 4. Format 4 is format 3 plus references to
repeated blobs. Format 2 is the older layout read only by `Network`. Any
other number fails with
`.rnpu format N, ... (this version reads formats 3 and 4)`.

### Tagged values

Every value starts with a one-byte tag. All numbers are little-endian.

| Tag | Kind | Payload |
|---|---|---|
| 0 | nil | Nothing |
| 1 | int | int64 |
| 2 | float | float64 (IEEE 754) |
| 3 | str | u32 byte count, then UTF-8 bytes |
| 4 | bytes | u64 byte count, then the bytes |
| 5 | list | u32 count, then that many values |
| 6 | map | u32 count, then per entry: u32 key length, the key's UTF-8 bytes (no tag), the value |
| 7 | reference (format 4 only) | u32 index: the same bytes as an earlier tag-4 value ([below](#shared-blobs-format-4)) |

Notes for a reader:

- Booleans are written as ints, 0 or 1.
- Numeric arrays are written as bytes, C order, little-endian. Their element
  type is fixed by the field (float32 constants, int32 or float32 biases,
  uint8 or fp16 weights).
- Where a number is expected the runtime accepts an int or a float, and a
  float read as an int is truncated.
- The order of a map's keys is not significant.
- Any other tag, or a value that runs past the end of the file, fails as
  `corrupt model file (bad tag)` or `truncated model file`.

### Shared blobs (format 4)

A model that runs one layer's weights many times (ALBERT, twelve times)
stores each large blob once:

- **Reading.** While reading a format-4 file, the reader keeps, in file
  order, every tag-4 value of **65536 bytes or more** (`SHARED` in
  `mpack.py`, `kShared` in `mpack.h`). This includes those never referred
  to later. A tag-7 value with index `k` stands for the k-th of them. A
  reference itself is not added to the list.
- **Writing.** The writer hashes each such blob (BLAKE2b, 20-byte digest) and
  writes a repeat as a reference. It sets the header's format to 4 only if
  it wrote at least one reference. A file without repeats is format 3, byte
  for byte what it was before format 4 existed.
- **Format 3** has no tag 7. The runtime rejects one there with
  `corrupt model file (bad reference)`, as it does an index past the list.
- At load time each reference becomes its own copy of the bytes. Format 4
  makes the file smaller, not the loaded model.

### Top-level map

| Key | Type | Content |
|---|---|---|
| `tensors` | list of maps | Every tensor. A tensor's id is its index in this list. |
| `nodes` | list of maps | Every operator, in execution order |
| `inputs` | list of maps | The model's inputs, in order |
| `outputs` | list of ints | The output tensors' ids, in order |
| `chips` | list of strings, optional | The chips the file was compiled for (`rk3588`, `rk3576`); the runtime refuses the file on another. The compiler does not write it: without a list, both |

### Tensors

| Key | Present | Type | Meaning |
|---|---|---|---|
| `name` | always | str | The ONNX tensor's name. Tensors the compiler adds carry suffixes, such as `:raw` (an input as fed) and `@npu` (a tensor's NPU copy). |
| `shape` | always | list of ints | The tensor's shape, as the CPU holds it (an NHWC input: `[N, H, W, C]`) |
| `where` | always | str | `"cpu"` or `"npu"` |
| `data` | CPU constants | bytes | The values, float32, exactly `numel * 4` bytes |
| `npu_raw` | an input's tensor, optional | int | 1: the image input lives in NPU memory, and the first convolution reads it itself |
| `c`, `h`, `w` | NPU | int | Channels, height and width on the NPU |
| `root` | NPU | int | -1, or the id of the NPU tensor this one is a channel slice of (which must itself have root -1) |
| `off` | NPU | int | The first channel within the root, a multiple of the atom (16 for int8, 8 for fp16) |
| `q` | NPU | `[float, int]` | Scale and zero point. The zero point is in the uint8 domain; fp16 tensors have 0. |
| `fmt` | NPU, optional | str | `"i8"` (the default) or `"f16"` |

### Inputs and outputs

Each entry of `inputs` is a map:

| Key | Type | Meaning |
|---|---|---|
| `tensor` | int | The tensor that holds the input as fed |
| `dtype` | str | `"u8"` or `"f32"` |
| `layout` | str | `"nhwc"`: an image, fed NHWC, normalised inside the model; `"plain"`: fed as the ONNX model declares it (always `"f32"`) |

A `"u8"` input must be `"nhwc"`. An NHWC input's tensor is named after the
ONNX input with `:raw` appended. The runtime reports the name without it.

Each entry of `outputs` is a tensor id. The tensor must be a CPU tensor
(`where: "cpu"`): the compiler converts NPU results before they leave the
model.

### Nodes

Every node is a map with:

| Key | Type | Meaning |
|---|---|---|
| `op` | str | The operator |
| `in` | list of ints | Input tensor ids; -1 for an optional input left out |
| `out` | list of ints | Output tensor ids |

Its other keys are the operator's attributes. A node whose `op` starts with
`Npu` (other than `NpuToCpu`) is an NPU operator, and consecutive NPU
operators form one segment. Every other node is a CPU step.

**Conversions and the image input.**

| `op` | `in` -> `out` | Attributes |
|---|---|---|
| `NpuToCpu` | NPU tensor -> CPU tensor | `rows` (int, optional): the rows layout. `at` (int, optional, -1): write into elements `[at, at + C*H*W)` of the CPU tensor (one head of a batched product; needs `rows`). `pc_scale`, `pc_zp` (floats, optional): an int8 tensor dequantized with a scale and zero point per channel. |
| `CpuToNpu` | CPU tensor -> NPU tensor | `rows`, `at`: as above, reading from element `at` |
| `Preprocess` | raw NHWC input -> float32 NCHW | `mean`, `std` (floats, one per channel): `(x - mean[c]) / std[c]` |

**NPU operators.** Quantization pairs are `[scale, zero_point]`, with the
zero point in the uint8 domain.

`NpuConv` (`in`: the input, and the addend when `add` is 1):

| Key | Type | Meaning |
|---|---|---|
| `in_h`, `in_w`, `in_c`, `out_c` | int | Geometry |
| `kh`, `kw` | int | Kernel height and width |
| `sh`, `sw` | int | Vertical and horizontal stride |
| `pads` | 4 ints | `[top, bottom, left, right]` |
| `depthwise` | int | 1: one filter per channel |
| `dil` | `[h, w]`, optional | Dilation |
| `deconv`, `deconv_h` | int, optional | A transposed convolution of this stride; `deconv_h` is the vertical stride where it differs |
| `relu` | int | ReLU on the result |
| `act` | int | Activation: 0 none, 1 ReLU, 2 sigmoid, 3 SiLU, 4 HardSwish, 5 HardSigmoid, 6 LeakyReLU, 7 GELU, 8 tanh, 9 Mish, 10 ELU, 11 clip, 12 exp, 13 table |
| `act_alpha`, `act_beta` | float, optional | The activation's parameters |
| `lut_table` | floats, with `act` 13 | The function's values at `-8 + k/64`, k = 0 .. 1024 |
| `lut_step` | float, optional | fp16: the step of the table's output |
| `add` | int | 1: add the second input to the result |
| `add_q` | pair, with `add` | The addend's quantization |
| `add_mul`, `add_min` | int, optional | fp16: multiply by the addend, or take the minimum, instead of adding |
| `in_q`, `out_q`, `w_q` | pairs | Input, output and weight quantization |
| `w_scales`, `w_zps` | floats, ints | Per-output-channel weight scales and zero points (empty: `w_q` for all) |
| `fp16`, `bf16` | int, optional | The float path; bf16 elements |
| `packed_input` | int, optional | fp16 with `in_c` 1: one value per pixel, packed |
| `prelu`, `prelu_in_absmax` | floats, float, optional | A PReLU slope per output channel; the largest magnitude before it |
| `post_mul`, `post_add` | float, optional (1, 0) | int8 with a table activation: `act(x) * post_mul + post_add` |
| `row_scale`, `col_scale` | floats, optional | A factor per output row and column |
| `pixels` | map, optional | `{mean, std, channels}`: the input is an image the NPU normalises itself (the input must be the NPU-resident raw input) |
| `dyn_w`, `dyn_off`, `dyn_scale`, `dyn_stride`, `dyn_t` | optional | Run-time weights from CPU tensor `dyn_w` (fp16 1x1 only) |
| `dyn_b`, `dyn_b_off` | optional | A run-time bias from CPU tensor `dyn_b` |
| `weights` | bytes | int8: uint8 `[out_c][kh][kw][in_c]` (depthwise `[kh][kw][c]`); fp16: fp16 bit patterns in the same order |
| `bias` | bytes | `out_c * 4` bytes: int32 at scale `input * weight` (int8), or float32 (fp16) |

The other NPU operators:

| `op` | `in` | Attributes |
|---|---|---|
| `NpuPool` | `[x]` | `k` (square kernel), `stride`, `pads` `[top, bottom, left, right]`, `q`. Max pooling; the input's and output's formats must match. |
| `NpuAdd` | `[a, b]` | `a_q`, `b_q`, `out_q`, `relu`; optional `mul` (a product), `max` (int8 maximum), `bf16` (an fp16 result written as bf16) |
| `NpuDpu` | `[x]` or `[x, operand]` | Raw register values: `data_format`, `rdma_mode`, `bs_cfg`, `bs_alu`, `bs_mul`, `bn_cfg`, `bn_alu`, `bn_mul`, `ew_cfg`, `out_scale`; optional `out_shift` (0), `feature_mode` (`0x1e5`), `minmax`, `offset_pend`, `reduce`, `bs_ow_cfg` (`0x2`), `bn_mul_pc` (floats); `bn_mul_operand` (the second input is the BN stage's multiplier per channel, an fp16 `[1, C, 1, 1]` tensor) |
| `NpuUpsample` | `[x]` | None: nearest-neighbour x2 |

**CPU operators.** `op` is the ONNX operator's name (or one of RCDL's own in
the table of [CPU operators](#cpu-operators-and-threads)). Its attributes are
resolved by the compiler (`cpu_node()` in `scripts/rnpu/lower.py`): axes made
non-negative, defaults filled in, shapes taken from the tensors. The keys are
those the matching `build*` function in `src/npu/cpu_ops.cc` or
`src/npu/cpu_index.cc` reads. Two examples:

```
{"op": "Softmax",   "in": [41], "out": [42], "axis": 3, "flatten": 0}
{"op": "Transpose", "in": [42], "out": [43], "perm": [0, 2, 1, 3]}
```

A required key that is missing fails as `missing field 'NAME'`, which usually
means the file and the runtime come from different versions of RCDL.

### Reading a file

The Python reader returns the tree as dicts, lists, numbers and `bytes`:

```python
import collections
import sys

sys.path.insert(0, "scripts")          # from the repository root
from rnpu import mpack

blob = open("model.rnpu", "rb").read()
print("format", int.from_bytes(blob[4:8], "little"))
m = mpack.loads(blob)
T = m["tensors"]
for i in m["inputs"]:
    t = T[i["tensor"]]
    print("in ", t["name"], t["shape"], i["dtype"], i["layout"])
for o in m["outputs"]:
    print("out", T[o]["name"], T[o]["shape"])
print(collections.Counter(n["op"] for n in m["nodes"]))
```

A reader in another language needs, in order:

1. Check the magic and read the format.
2. Parse one value at offset 8, recursively.
3. In format 4, keep every tag-4 value of 65536 bytes or more in a list in
   file order, and resolve tag 7 against that list.
4. Interpret the tree with the tables above.

## Using the runtime

### Through rcdl::Engine (C++)

`rcdl::Engine` (`include/rcdl/backend/engine.h`) chooses the backend by the
path:

- **A path ending in `.rnpu`** loads on the open backend (`rcdl::npu::Model`).
- **A path ending in `.rknn`** loads through librknnrt, in a build with the
  `.rknn` path.
- With **`RCDL_OPEN_NPU=1`** in the environment, an `.rknn` path whose
  sibling `.rnpu` exists (the same name, extension changed) loads that file
  instead. A program, or the test suite, then runs on the open backend
  unchanged. `Engine::path()` says which file was loaded.
- **For every program on a machine**, without touching their environment:
  `open_npu = 1` in `/etc/rcdl/rcdl.conf` (`key = value` lines, `#`
  comments; `RCDL_CONFIG` names another file). It is read once a process and
  only when `RCDL_OPEN_NPU` is not set at all: the variable, set to anything,
  decides (`RCDL_OPEN_NPU=0` turns it off for one program).

  ```bash
  sudo mkdir -p /etc/rcdl && echo 'open_npu = 1' | sudo tee /etc/rcdl/rcdl.conf
  ```

```c++
#include <cstdint>
#include <vector>

#include "rcdl/backend/engine.h"

int main() {
  rcdl::EngineOptions opts;
  opts.core = rcdl::NpuCore::Auto;               // the least-used core of this process
  rcdl::Engine engine("model.rnpu", opts);       // .rnpu: the open NPU backend

  // An int8 image model takes NHWC uint8, the bytes of inputShape(0).
  std::vector<std::uint8_t> image(engine.inputPackedBytes(0));
  engine.setInput(0, image.data(), image.size());
  engine.infer();

  std::vector<float> out = engine.outputAsFloat(0);   // float32, outputShape(0)
  long us = engine.lastRunMicros();                   // the whole run: NPU and CPU
  return out.empty() || us < 0;
}
```

The same code runs an `.rknn` model. A build without the `.rknn` path refuses
one; `Engine::rknnSupported()` says which build this is:

```c++
const char* path = rcdl::Engine::rknnSupported() ? "model.rknn" : "model.rnpu";
```

The input convention is the one rknn-toolkit2 gives a converted model, so an
`.rnpu` stands in for its `.rknn`:

- An image input is NHWC, uint8 or float32, with the normalisation inside the
  model.
- An int8 model's float image input is shown as uint8, as librknnrt shows it,
  unless its index is in `EngineOptions::float_inputs`.
- Other inputs are fed as the ONNX model declares them, in float32.
- Outputs are float32 in the ONNX model's shapes, reported as NCHW.

For zero-copy input, `Engine::inputFd(i)` returns a dma-buf of the input when
it lives in NPU memory (an image the first convolution reads itself). RGA or
a decoder can then write the frame straight into it, and the next `infer()`
flushes it to the NPU. For other inputs it returns -1; write them through
`inputData(i)` or `setInput()`.

### What the Engine reports for an .rnpu model

| Call | On the open backend |
|---|---|
| `inputAttr(i).type` | `Int8` for an int8 build, `Float16` otherwise (the model's side) |
| `inputType(i)` | `Uint8` for a uint8 input or a staged float image (see above), else `Float32` |
| `inputFormat(i)` | `NHWC` for an image fed NHWC, `NCHW` for another 4-D input, `Undefined` otherwise |
| `inputBytes(i)`, `inputPackedBytes(i)` | Equal: elements x 1 or x 4. There is no row padding, and `inputWidthStride(i)` is the width. |
| `setInput(i, data, bytes)` | `bytes` must be `inputPackedBytes(i)` |
| `inputData(i)` | The input's own storage (or the staging bytes), written in place |
| `inputFd(i)` | A dma-buf of an NPU-resident image input, exported once and owned by the Engine; -1 otherwise |
| `swapInput(i)` | Changes an NPU-resident image input's buffer for a second one, and back the next time; `inputFd(i)` and `inputData(i)` then mean that one. False if the model does not read the input in place, or there is no memory |
| `outputType(i)`, `outputAttr(i)` | `Float32`, NCHW, no quantization, scale 1 |
| `outputData(i)` | The float32 output; `outputBytes(i)` equals `outputPackedBytes(i)` |
| `outputFd(i)` | -1 |
| `outputAsFloat(i)` | A copy of the output |
| `infer()` | Converts staged bytes to floats, then `Model::run()` |
| `inferAsync()`, `wait()` | `inferAsync()` runs to completion; `wait()` returns at once |
| `lastRunMicros()` | The wall time of the last run, NPU and CPU together |
| `perfDetail()` | `Model::summary()` and the per-step profile (50 lines) |
| `sdkVersion()` | `"rcdl open npu"` |
| `driverVersion()` | The rknpu driver's version, for example `"0.9.8"` |
| `handle()` | 0 |
| `dup(core)` | A new `Engine` that loads the same `.rnpu` again: its own device handle, weights and buffers |
| `assignedCore()` | 0, 1 or 2, or 3 for all three |
| `EngineOptions::init_flags`, `custom_ops` | Ignored (they concern librknnrt) |

The constructor that takes a model image in memory is for `.rknn` only.

### From Python

`rcdl.Engine` wraps the same class:

```python
import numpy as np
import rcdl

e = rcdl.Engine("model.rnpu")                  # core=rcdl.NpuCore.AUTO
print(e.sdk_version(), e.driver_version(), e.assigned_core)
x = np.zeros(e.input_shape(0), e.input_dtype(0))   # NHWC uint8 for an int8 image model
outs = e.infer(x)                              # a list of float32 arrays
print([o.shape for o in outs], e.last_run_micros())
print(e.perf_detail())                         # the placement summary and the per-step profile
```

- `rcdl.Engine(path, core=NpuCore.AUTO, init_flags=0, float_inputs=(), custom_ops=True)`
  takes `.rnpu` and `.rknn` paths, with the same `RCDL_OPEN_NPU` rule.
- `infer()`, `run()` and the other calls that touch the hardware release the
  GIL, so engines on different cores run concurrently from Python threads.
- `rcdl.WITH_RKNN` is `False` in a build without the `.rknn` path. `.rnpu`
  models run either way.

```python
engines = [rcdl.Engine("model.rnpu", core=c)
           for c in (rcdl.NpuCore.CORE_0, rcdl.NpuCore.CORE_1, rcdl.NpuCore.CORE_2)]
big = rcdl.Engine("large_model.rnpu", core=rcdl.NpuCore.ALL)   # every operator over three cores
```

### Directly through rcdl::npu::Model

`rcdl::npu::Model` (`include/rcdl/npu/model.h`) is the runtime without the
Engine around it. It is what `npu_run` uses, and it gives the profile,
memory and dump calls.

```c++
#include <cstdio>
#include <vector>

#include "rcdl/npu/device.h"
#include "rcdl/npu/model.h"
#include "rcdl/npu/program.h"   // kAllCores

int main() {
  using namespace rcdl::npu;
  Device dev = Device::open();                       // the first rknpu node under /dev/dri
  Model model(dev, "model.rnpu", /*core=*/0);        // or kAllCores

  for (int i = 0; i < model.inputCount(); ++i) {
    const ModelTensorInfo& in = model.inputInfo(i);  // name, shape (NHWC for an image), u8, nhwc
    size_t n = 1;
    for (int64_t d : in.shape) n *= size_t(d);
    std::vector<unsigned char> bytes(n * (in.u8 ? 1 : 4));
    model.setInput(i, bytes.data(), bytes.size());   // exactly these bytes
  }
  model.run();

  std::vector<float> y = model.output(0);            // float32 in outputInfo(0).shape
  std::printf("%s\n%.3f ms, of which NPU %.3f ms\n", model.summary().c_str(),
              model.lastRunUs() / 1e3, model.lastNpuUs() / 1e3);
  std::printf("%s", model.profile(10).c_str());       // the 10 slowest steps
  return y.empty();
}
```

| Call | What it does |
|---|---|
| `Model(dev, path, core = 0, fuse_pools = true, pack_rows = true)` | Loads and plans ([Loading a model](#loading-a-model)). `core` is 0, 1, 2 or `kAllCores`. |
| `inputCount()`, `inputInfo(i)` | `ModelTensorInfo`: `name`, `shape` as fed, `u8`, `nhwc` |
| `outputCount()`, `outputInfo(i)` | `name` and `shape` of each output |
| `setInput(i, data, bytes)` | Copies exactly the bytes of `inputInfo(i).shape` in its type |
| `inputPointer(i)` | Where input `i` lives, to write it in place; `run()` makes it visible to the NPU |
| `inputFd(i)` | A new dma-buf fd of an NPU-resident image input (the caller closes it), else -1 |
| `swapInput(i)` | Changes an NPU-resident image input's buffer for a second one, and back the next time; `inputFd(i)` and `inputPointer(i)` then mean that one. False if the model does not read the input in place, or there is no memory |
| `run()` | One inference ([One inference, step by step](#one-inference-step-by-step)) |
| `outputData(i)`, `output(i)` | Output `i` of the last run, float32 |
| `lastRunUs()`, `lastNpuUs()` | Wall time of the last run, and the NPU segments' share of it |
| `profile(top = 30)` | Each step's median time over the last 32 runs at most, the slowest first |
| `profileSegment(segment, iters = 15)` | Each operator's share of one NPU segment |
| `summary()` | `npu: N ops in S segments, cpu: M nodes (Op count, ...)` |
| `npuBytes()`, `cpuArenaBytes()` | NPU tensor buffers and the CPU arena, in bytes |
| `quantized()` | Whether any NPU tensor is int8 |
| `dumpTensors(dir)` | Writes every tensor of the last run as `.npy` |

Errors are thrown as `rcdl::Error` (`include/rcdl/core/status.h`); for a
system call, `code()` is the negated `errno`.

The headers under `include/rcdl/npu/` are not installed by `cmake --install`.
To use `rcdl::npu` directly, build it from the source tree, for example:

```cmake
set(RCDL_NPU_ONLY ON)            # the open backend alone
set(RCDL_BUILD_EXAMPLES OFF)
add_subdirectory(rcdl)           # a checkout of this repository
target_link_libraries(app PRIVATE rcdl::npu)
```

### The layer API

Below `Model`, the layer classes and `Program` can be used on their own. The
probes do this to check one configuration against a CPU model of the
arithmetic. Two convolutions chained in one submission:

```c++
using namespace rcdl::npu;
Device dev = Device::open();
Conv2d a(dev, desc_a, weights_a.data(), bias_a.data(), /*core=*/0);   // OHWI uint8, int32 bias
Conv2d b(dev, desc_b, weights_b.data(), bias_b.data(), 0);

Buffer in(dev, a.inputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
Buffer mid(dev, a.outputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
Buffer out(dev, b.outputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
mid.syncToDevice();                    // once, before the NPU first writes them
out.syncToDevice();
a.bindInput(&in);
a.bindOutput(&mid);
b.bindInput(&mid);
b.bindOutput(&out);

// ... write the input into `in` as [C/16][H][W][16] int8, then:
in.syncToDevice();
Program prog(dev, 0);
prog.append(a.commands());             // bind first: append() takes the addresses bound now
prog.append(b.commands());
prog.run();                            // one submission
out.syncFromDevice();                  // before the CPU reads the result
```

The descriptors (`Conv2dDesc`, `Pool2dDesc`, `AddDesc`, `DpuOpDesc`,
`UpsampleDesc`) are documented field by field in their headers.

## Tools

These are built with the examples (`RCDL_BUILD_EXAMPLES`, on by default)
into `build/`.

**`npu_run`** runs an `.rnpu` model on `.npy` inputs through
`rcdl::npu::Model`, without the Engine.

```bash
./build/npu_run model.rnpu [--core N] [--repeat N] [--profile | --profile-all]
                [--profile-segment N] [--no-fuse] [--no-pack] [--out PREFIX] in0.npy ...
```

| Option | Meaning |
|---|---|
| `--core N` | NPU core 0, 1 or 2; 3 runs on all three (default 0) |
| `--repeat N` | Run N times and report the mean, minimum and median wall time (default 1) |
| `--profile` | Print the 30 slowest steps (`Model::profile()`) |
| `--profile-all` | Print every step |
| `--profile-segment N` | Print each operator's share of NPU segment N (`Model::profileSegment()`) |
| `--no-fuse` | Keep every max pool an operator of its own |
| `--no-pack` | Keep narrow convolutions in the plain layout |
| `--out PREFIX` | Write the outputs to `PREFIX0.npy`, `PREFIX1.npy`, ... (default `out`) |

The inputs are given in order. Each must have exactly the shape of
`inputInfo(i).shape` (NHWC for an image) and the type it is fed in (`uint8`
or `float32`). `npu_run` prints the placement summary, how much NPU and CPU
memory the tensors take, and the run time with the NPU's share of it.

**`model_info`** loads an `.rnpu` or `.rknn` through the Engine. It prints
each input and output (shape, format, model and I/O types), the RCDL,
runtime and driver versions, then runs 20 inferences on zeros after a
warm-up and prints the time per inference.

```bash
./build/model_info model.rnpu [auto|0|1|2|01|012]
```

**`npu_bench`** measures throughput through the Engine: one thread per core
entry, each running back-to-back inferences for a fixed time. On the open
backend each extra entry is an `Engine::dup()`, which loads the model again.

```bash
./build/npu_bench model.rnpu [seconds=5] [cores=0,1,2]     # entries: auto|0|1|2|01|012
```

`model_info` and `npu_bench` link the full `rcdl` library, so a
`RCDL_NPU_ONLY` build does not have them.

**Probes.** Most of them compare the NPU's output with a CPU model of the
arithmetic the layer is programmed with, print PASS or FAIL per case, and
exit non-zero when a case fails.

| Program | What it is for |
|---|---|
| `npu_conv_probe` | int8 convolutions, byte for byte, including image input and dma-buf import cases (`--device`, `--core`, `--iters`, `--case`, `--dump-regcmd`, `--heap`) |
| `npu_f16_probe` | fp16 convolutions (with an addend, transposed), linear layers, lookup tables, add and multiply, pools, upsampling (`--core`, `--case`) |
| `npu_ln_probe` | LayerNorm on the NPU, stage by stage (`--core`, `--case`) |
| `npu_softmax_probe` | `--softmax [CORE]`: a softmax on the NPU, stage by stage, checked. Without it: what the DPU's maximum across channels writes, for the register settings given (`--minmax`, `--fmt`, `--rdma`, ...) |
| `npu_cvt_probe` | int8 to fp16 and back on the DPU, and the multiply per channel (`--core`, `--c`, `--h`, `--w`) |
| `npu_layer_probe` | Max pools, `Add`, `Upsample`, fused pools and layers chained in one `Program` (`--core`, `--iters`) |
| `npu_dpu_raw` | One DPU task with every register given, its input filled with element indices: what a setting does to the data. It checks nothing. |
| `npu_rga_probe` | RGA writing a frame straight into memory the NPU's first convolution reads, checked bit for bit against what RGA wrote |
| `npu_classify`, `npu_infer` | Format-2 networks through `rcdl::npu::Network`: a classifier's top-1 / top-5, or every output |

With `--core 3` a probe splits every layer across the three cores.
`npu_conv_probe` and `npu_layer_probe` also run each case twice and report a
result that changes between runs.

**Scripts.** `scripts/rnpu/check.py`, `trace.py` and `opcheck.py` compare a
model's outputs and intermediate tensors with onnxruntime
([Debugging and profiling](#debugging-and-profiling)).
`scripts/npu_regcmd_decode.py` turns register-command dumps into register and
field names, and diffs two of them. `scripts/gen_npu_regs.py` regenerates
`regs.h`.

## Environment variables

The runtime reads these. A variable marked "set" takes effect with any value,
including `0`; the others say which values count.

| Variable | Default | Effect | Read | Use |
|---|---|---|---|---|
| `RCDL_OPEN_NPU` | off | Any non-empty value other than `0`: an `.rknn` path given to `Engine` loads the `.rnpu` beside it, if there is one | Each `Engine` | Normal use |
| `RCDL_CONFIG` | `/etc/rcdl/rcdl.conf` | The machine's configuration file; its `open_npu` stands in for `RCDL_OPEN_NPU` when that is not set | Once a process | A machine-wide default |
| `RCDL_RKNNRT` | `librknnrt.so`, through the loader's search | The path of librknnrt, for `.rknn` models only | First `.rknn` load | Normal use |
| `RCDL_NPU_POISON` | off | Set: fills the CPU arena with NaN before each run, and fails at the first CPU step whose input holds NaN, or whose output holds NaN that its inputs did not. `warn`: prints the same and goes on. Also turns off the load-time rewrites. | Model load and first run | Debugging only |
| `RCDL_NPU_DUMP` | off | A directory, which must exist: after every run, writes every tensor there as float32 `.npy` (NPU tensors dequantized, NCHW). Also turns off the load-time rewrites. | Model load and every run | Debugging only |
| `RCDL_NPU_NO_REUSE` | off | Set: no memory sharing. Every NPU root tensor gets a buffer of its own, every CPU tensor a block of its own. Use it with `RCDL_NPU_DUMP`. | Model load | Debugging only |
| `RCDL_NPU_ONE_BY_ONE` | off | Set: every NPU operator is a segment and a submission of its own | Model load | Debugging only |
| `RCDL_NPU_STEPS` | off | Set: on all cores every step of a segment is a job of its own, without the barriers of one job | Model load | Debugging only |
| `RCDL_NPU_FILL` | off | A byte's value: every NPU tensor but the inputs is filled with it before each run. Results that depend on it come from an operator that reads what none has written | Every run | Debugging only |
| `RCDL_NPU_NO_TABLE` | off | Set: no int8 tables on the CPU side ([Loading a model](#loading-a-model)) | Model load | Comparison, debugging |
| `RCDL_NPU_NO_DIRECT` | off | Set: run-time weights go through the CPU's float copy instead of straight from the NPU tensor | Model load | Comparison, debugging |
| `RCDL_NPU_NO_FUSE` | off | Set: RMSNorm chains and fp16 conversions followed by an addition or multiplication run step by step ([Loading a model](#loading-a-model)) | Model load | Comparison, debugging |
| `RCDL_NPU_LEAKY_LUT` | off | Set: int8 LeakyReLU through the lookup table instead of the BN stage's exact PReLU | First convolution built | Comparison, debugging |
| `RCDL_NPU_UCLAMP` | 0 (off) | N in 0..1024: the scheduler's minimum utilisation (uclamp_min) for the thread that runs the model, during each run, and for the worker threads from their start. Silently not applied where the kernel or the permissions do not allow it. | Once per process | Tuning; off because it measured no better |
| `RCDL_NPU_SPIN` | on | `0`: idle worker threads sleep during a run instead of spinning. That uses less CPU and runs slower under `schedutil`. | Once per process | Tuning |
| `RCDL_NPU_FOLD_ROWS` | on | RK3588 only. `0`: a linear layer over M tokens always runs as one row of M pixels. By default a layer spread over the cores is read as h rows of w pixels where fewer tasks then fetch the weights. `all`: also in a model that runs on one core, where some models get slightly slower. The outputs of all published models we tested are identical in all three. | First convolution built | Comparison, tuning |
| `RCDL_NPU_BIG_CORES` | on | `0`: no pinning of the run's thread and the worker threads to the fast cores | Once per process | Tuning |
| `RCDL_NPU_KEEP_AWAKE` | off | Any non-empty value other than `0`: a thread of idle priority, pinned to the CPU that has served the most NPU interrupts (from the `.npu` lines of `/proc/interrupts`), spins while a model runs and for 2 ms after, so that the next interrupt finds that CPU awake | Once per process | Tuning; see below |

`RCDL_NPU_KEEP_AWAKE` is **off by default on purpose**: it keeps one CPU
busy for as long as models run, which costs power. It helps models that wait
for many NPU segments, each ending in an interrupt: the keyword spotter went
from 8.6 to 5.9 ms and OSNet from 3.9 to 2.9 ms (medians, RK3588S,
`performance` governor; CHANGELOG). Turn it on only where that latency
matters more than the power.

## Building

The runtime builds on the board (aarch64; CMake stops on any other
architecture).

| Option | Default | Effect on the runtime |
|---|---|---|
| `RCDL_NPU_ONLY` | `OFF` | `ON` builds only `rcdl_npu` and, with the examples, `npu_run` and the probes. It stops before librknnrt, RGA, MPP, OpenCV, the `Engine` library and Python. |
| `RCDL_WITH_RKNN` | `ON` when `rknn_api.h` is found, else `OFF` | Whether the `.rknn` path through librknnrt is built. `OFF` (no header): RCDL builds whole, runs `.rnpu` models, and refuses an `.rknn` one with a message saying how to get it; `Engine::rknnSupported()` and `rcdl.WITH_RKNN` are false. `ON` without the header stops the configure. |
| `RKNN_ROOT` | empty | Where to look for `rknn_api.h` (besides the conda environment, `third_party/rknpu2` from `scripts/fetch_sdk.sh`, and `/usr/include`) |
| `RCDL_BUILD_EXAMPLES` | `ON` | The tools and probes |
| `RCDL_BUILD_PYTHON` | `ON` | The Python module (not in a `RCDL_NPU_ONLY` build) |

`rcdl_npu` is a static library of `src/npu/*.cc`. It is linked privately into
`librcdl`, which is how the `Engine` runs `.rnpu` models, and it is not
installed. librknnrt is never a link dependency: with `RCDL_WITH_RKNN` on,
it is loaded with `dlopen` when the first `.rknn` model opens. A board
without it still loads RCDL and runs `.rnpu` models.

```bash
# Everything (Engine, Python, tools). Without rknn_api.h, .rnpu models only.
scripts/build.sh

# The open backend alone: rcdl_npu, npu_run and the probes.
cmake -S . -B build-npu -G Ninja -DRCDL_NPU_ONLY=ON
cmake --build build-npu

# The whole library without the .rknn path, even where the header exists.
cmake -S . -B build -G Ninja -DRCDL_WITH_RKNN=OFF
cmake --build build
```

The configure log says `RCDL_WITH_RKNN: ON` or `OFF`, and
`RCDL_NPU_ONLY: building the open NPU backend only` for an NPU-only build.

## Debugging and profiling

### Per-step profile

`npu_run --profile` (or `Model::profile()`, or `Engine::perfDetail()`) prints
one line per step, the slowest first: the median of its time over the last 32
runs at most, since one run's step can be a large outlier.

```bash
./build/npu_run model.rnpu input.npy --repeat 20 --profile        # one core
./build/npu_run model.rnpu input.npy --repeat 20 --profile --core 3
```

- An NPU segment is named `npu segment K (N ops, T tasks)`. With a single
  operator, its description follows, for example
  `NpuConv -> name [3x3/1x1 64->64 80x80 relu, 2 tasks]`.
- A segment with run-time weights gets a second line: the part spent writing
  those weights on the CPU.
- A CPU step is named `Op -> first output`. A suffix marks the steps the
  load-time rewrites changed: `(looked up)`, `(in the table)` and
  `(read by its run-time weights)` steps do nothing at run time.
- The first line of `npu_run` is the summary, for example
  `npu: N ops in S segments, cpu: M nodes (Op count, ...)`: many segments mean
  many round trips between the NPU and the CPU.

`npu_run --profile-segment K` splits NPU segment K into its operators. It
runs the segment's first k operators, for every k, and reports the difference
of medians. On one core this is the driver's hardware time; on three cores,
wall time.

Timings depend on the CPU governor and the NPU clock. Say which ones a number
was taken under, as the measurements in [OPEN_NPU.md](OPEN_NPU.md) do.

### Dumping every tensor

```bash
mkdir -p dump
RCDL_NPU_DUMP=dump RCDL_NPU_NO_REUSE=1 ./build/npu_run model.rnpu in0.npy
```

Every tensor of the run is written as `dump/<name>.npy`: float32, NPU tensors
dequantized and shaped `[1, C, H, W]`, CPU tensors in their own shape. `/`,
`:` and `@` in a name become `_`. Use `RCDL_NPU_NO_REUSE=1` with it:

- Without it, a tensor's memory may hold a later tensor by the time of the
  dump.
- The load-time rewrites are off while `RCDL_NPU_DUMP` is set, so the
  steps they would skip write their tensors.

Then compare with the float model:

```bash
# Each dumped tensor against onnxruntime's value, in graph order, marking the drops:
PYTHONPATH=scripts python3 -m rnpu.trace model.onnx dump model.npz [the compile's flags] [--all]

# Each NPU convolution recomputed in numpy from the input it read, in output steps:
PYTHONPATH=scripts python3 -m rnpu.opcheck model.rnpu dump [--top N]
```

`trace` takes the compile's own flags (`--shape`, `--mean`, `--std`,
`--input-type`, `--equalize`, ...). An error of more than a step or two in
`opcheck` points at the NPU operator, not at the quantization.

### Checking against the compiler's reference

The compiler saves a reference with `--sample IMG --ref model.npz`: the raw
inputs (`in0`, `in1`, ...) and the float model's outputs (`out0`, ...).
`rnpu.check` runs `npu_run` on those inputs and prints, per output, the cosine
similarity, the largest absolute difference and its share of the output's
range:

```bash
PYTHONPATH=scripts python3 -m rnpu.check model.rnpu model.npz \
    [--npu-run build/npu_run] [--core 3] [--repeat 5] [--min-cos 0.999] [--profile]
```

It exits 1 if any cosine is below `--min-cos` (default 0.999). To get the
inputs as `.npy` files for `npu_run`:

```bash
python3 -c "import numpy as np; r = np.load('model.npz'); np.save('in0.npy', r['in0'])"
```

### Finding a faulty operator

| Symptom | Next step |
|---|---|
| A submission times out or fails | `RCDL_NPU_ONE_BY_ONE=1`: each NPU operator is a submission of its own, so the failing step names the operator |
| Wrong on three cores, right on one | Run `rnpu.check` with `--core 0` and with `--core 3`, then reproduce the operator in a probe with `--core 3` |
| NaN in the outputs | `RCDL_NPU_POISON=1` names the first CPU step that reads memory it never wrote, or makes NaN from inputs without any |
| Outputs drift from the float model | `RCDL_NPU_DUMP` with `RCDL_NPU_NO_REUSE`, then `rnpu.trace` and `rnpu.opcheck` |
| A load-time rewrite is suspected | `RCDL_NPU_NO_TABLE=1`, `RCDL_NPU_NO_DIRECT=1` or `RCDL_NPU_NO_FUSE=1`, and compare |
| One register configuration is suspected | `npu_conv_probe --dump-regcmd` and `scripts/npu_regcmd_decode.py`, or `npu_dpu_raw` for a DPU setting |

### Common failures

| Message (abridged) | Meaning |
|---|---|
| `no rknpu DRM node found under /dev/dri (is the rknpu kernel module loaded?)` | No node of the rknpu driver could be opened: the driver is not loaded, the kernel is mainline (`rocket`), or the user may not open the node (the scan skips nodes it cannot open). See [Requirements](#requirements). |
| `open /dev/dri/renderDN: Permission denied` | An explicit path that the user may not open |
| `/dev/dri/cardN is not an rknpu DRM node` | An explicit path that belongs to another driver |
| `X is not an .rnpu file`, `.rnpu format N, ... (this version reads formats 3 and 4)` | Not a file this runtime reads. Format 2 comes from `scripts/npu_compile.py` and is read by `Network`; recompile with `scripts/rnpu`. |
| `truncated model file`, `corrupt model file (...)`, `missing field 'NAME'` | A damaged file, or a file and a runtime from different versions |
| `RCDL npu cpu: operator X is not supported` | A CPU node this runtime has no kernel for |
| `NpuConv -> T: ... does not fit the convolution buffer`, `value V does not fit register field F` | A layer the hardware cannot take as compiled, found at load time |
| `allocate N bytes of NPU memory: ...` | The driver refused an allocation: memory, or the NPU's 32-bit address space, is exhausted or fragmented |
| `buffer landed above the NPU's 32-bit address space` | The driver returned an address the NPU cannot use |
| `submit of N task(s) on core mask M failed: Connection timed out (errno 110), K task(s) completed` | The job did not finish within 2 s: the NPU stopped at a task, after K completed. Find the operator with `RCDL_NPU_ONE_BY_ONE=1`. |
| `all-core submit of A+B+C task(s) failed: ...` | The same for a job of the three cores; compare with one core |
| `more than 4095 tasks on one core in a job` | A segment too long for one three-core job; run it on one core |
| `input I: expected N bytes`, `setInput: byte count is not inputPackedBytes(i)` | The input's size does not match the model's |
| `... holds NaN at ... (RCDL_NPU_POISON)`, `NaN from inputs without (RCDL_NPU_POISON)` | The poison check found the step that read unwritten memory, or that made NaN |
| `RCDL was built without the .rknn path (RCDL_WITH_RKNN off ...)` | An `.rknn` model in a build without the `.rknn` path: use its `.rnpu` build |
| `an .rknn model needs Rockchip's librknnrt, ...` | librknnrt is missing: install it, set `RCDL_RKNNRT`, or use the `.rnpu` build |

A failure during a run names the step, so the message starts with
`RCDL npu model: npu segment K (...)` or `RCDL npu model: Op -> tensor: ...`.

With Rockchip's rknpu driver, a job that times out leaks the driver's NPU
address space. After a few timeouts allocations start failing, and the board
needs a reboot. Find a hang with `RCDL_NPU_ONE_BY_ONE=1` on a freshly booted
board.

## Related documents

- [OPEN_NPU.md](OPEN_NPU.md): the open backend as a whole, the compiler's
  options and quantization, the measured hardware notes, how to extend the
  backend, and the tests.
- [NPU_COMPILER.md](NPU_COMPILER.md): the compiler that writes `.rnpu` files.
- [NPU_DRIVER.md](NPU_DRIVER.md): the kernel driver, and RCDL's build of it.
- [CPP_API.md](CPP_API.md) and [API.md](API.md): the C++ and Python APIs,
  `Engine` included.
- [INSTALL.md](INSTALL.md): installing and building RCDL, permissions.

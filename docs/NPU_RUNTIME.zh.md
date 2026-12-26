# NPU 运行时

[English](NPU_RUNTIME.md)

RCDL 的 NPU 运行时在 RK3588 的 NPU 上运行 `.rnpu` 模型。`.rnpu` 文件由 RCDL 自己的编译器
`scripts/rnpu` 从 ONNX 模型生成（见 [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md)）。运行时通过
`rknpu` DRM 内核驱动的 ioctl 接口驱动 NPU（见 [NPU_DRIVER.zh.md](NPU_DRIVER.zh.md)），图中
留在 CPU 上的部分由它自己的算子实现执行；它不依赖瑞芯微的任何用户态库：不需要 librknnrt，
也不需要 `rknn_api.h`。

本页是这个运行时的参考文档：它由哪些部分组成，读取什么文件格式，怎样从 C++ 和 Python
调用，有哪些工具和环境变量，怎样编译，以及怎样调试。代码所依赖的实测硬件规律见
[OPEN_NPU.zh.md](OPEN_NPU.zh.md) 的“硬件规律”一节。

- [运行时是什么，不是什么](#运行时是什么不是什么)
- [系统要求](#系统要求)
- [架构](#架构)
  - [总览](#总览)
  - [张量布局](#张量布局)
  - [Device 与 Buffer](#device-与-buffer)
  - [命令流](#命令流)
  - [Program](#program)
  - [加载模型](#加载模型)
  - [内存规划](#内存规划)
  - [CPU 算子与线程](#cpu-算子与线程)
  - [单核还是三核](#单核还是三核)
  - [一次推理的全过程](#一次推理的全过程)
  - [Network：格式 2 的路径](#network格式-2-的路径)
- [.rnpu 文件格式](#rnpu-文件格式)
  - [容器](#容器)
  - [带标签的值](#带标签的值)
  - [共享数据块（格式 4）](#共享数据块格式-4)
  - [顶层映射](#顶层映射)
  - [张量](#张量)
  - [输入与输出](#输入与输出)
  - [节点](#节点)
  - [读取文件](#读取文件)
- [使用运行时](#使用运行时)
  - [通过 rcdl::Engine（C++）](#通过-rcdlenginec)
  - [Engine 对 .rnpu 模型报告的信息](#engine-对-rnpu-模型报告的信息)
  - [在 Python 中使用](#在-python-中使用)
  - [直接使用 rcdl::npu::Model](#直接使用-rcdlnpumodel)
  - [层级 API](#层级-api)
- [工具](#工具)
- [环境变量](#环境变量)
- [编译](#编译)
- [调试与性能分析](#调试与性能分析)
  - [逐步耗时](#逐步耗时)
  - [导出全部张量](#导出全部张量)
  - [与编译器的参考结果对比](#与编译器的参考结果对比)
  - [定位出错的算子](#定位出错的算子)
  - [常见错误](#常见错误)
- [相关文档](#相关文档)

## 运行时是什么，不是什么

运行时是：

- **C++17 代码**，位于 `src/npu/` 和 `include/rcdl/npu/`，编译成静态库 `rcdl_npu`（CMake
  别名 `rcdl::npu`）。除了 C 和 C++ 标准库以及 POSIX 线程，它不需要别的东西。
- **`.rnpu` 文件的执行器**，支持格式 3 和格式 4（见 [.rnpu 文件格式](#rnpu-文件格式)）。
  它把文件加载一次，为每个 NPU 算子生成寄存器命令、为每个 CPU 算子构建内核，规划好内存，
  之后就把模型当作一串固定的步骤来运行，所有形状都是静态的。
- **NPU 的用户态驱动。** 它打开 rknpu 的 DRM 节点，通过驱动分配 NPU 内存，维护 CPU 缓存
  一致性，并把一串串寄存器命令任务提交给某一个 NPU 核或全部三个核。
- **`rcdl::Engine`（以及 Python 的 `rcdl.Engine`）处理 `.rnpu` 路径时的后端**，因此编译出的
  模型和 `.rknn` 模型用法完全一样。

运行时不是：

- **编译器。** 形状、放在 NPU 还是 CPU 上、量化、融合以及每个 CPU 算子的属性，都由
  `scripts/rnpu` 离线决定。运行时不做形状推断。它在加载时做的少量改写列在
  [加载模型](#加载模型)中。
- **`.rknn` 文件的读取器。** `.rknn` 模型经由瑞芯微的 librknnrt 运行，前提是 RCDL 的构建
  包含 `.rknn` 路径（见[编译](#编译)）。
- **内核驱动。** 它与瑞芯微的 rknpu 驱动通信，也可以与 RCDL 自己构建的 rknpu-rcdl 通信，
  后者保持同样的接口（见 [NPU_DRIVER.zh.md](NPU_DRIVER.zh.md)）。
- **可移植到主线内核。** 主线 Linux 用 `rocket` accel 驱动来驱动这颗 NPU，接口不同。
  `Device::open()` 只找驱动名为 `rknpu` 的 DRM 设备，找不到就失败。

运行时目前是**实验性的**：文件格式和 `include/rcdl/npu/` 下的 C++ API 都可能变化，这些头文件
也不会随 RCDL 的其他部分一起安装。

## 系统要求

| | |
|---|---|
| SoC | RK3588 和 RK3588S（三个核：0、1、2）以及 RK3576（两个核：0、1），已验证。RK3576 的卷积和 DPU 寄存器与 RK3588 不同，所以有自己的任务生成代码（`src/npu/conv.cc` 和 `src/npu/eltwise.cc` 里的 `rk3576…`）；芯片型号从设备树读取。RK3588S2 / J / M 按 RK3588 处理，RK3576S / J / M 按 RK3576 处理。RK3582 和 RK3583 也按 RK3588 处理；厂商驱动不启用第三个核时（RK3583），RCDL 只用两个核。这些型号都没有实测过。不支持 RK356x 和其他 Rockchip 芯片：`Device::open` 会拒绝并说明是哪种芯片。读不到设备树时（某些容器里）当作 RK3588。 |
| 内核 | 带 rknpu DRM 驱动的瑞芯微 BSP 6.1 内核。已在 6.1.118 和 6.1.141 内核上用 rknpu 0.9.8 验证，也在 rknpu-rcdl 上验证过。不支持主线内核（`rocket` 驱动）。 |
| 驱动接口 | `src/npu/rknpu_abi.h` 中的结构体与 rknpu 0.9.x 一致，其大小在编译期检查。运行时会读取驱动版本（`Device::driverVersion()`），但不会拒绝其他版本。 |
| 设备节点 | rknpu 驱动的一个 DRM 节点，以读写方式打开。不给路径时，运行时依次尝试 `/dev/dri/renderD128` 到 `renderD191`，然后是 `/dev/dri/card0` 到 `card15`。 |
| 权限 | 用户必须能以读写方式打开该节点。瑞芯微镜像上 render 节点通常属于 `render` 组：`sudo usermod -aG video,render $USER`，然后重新登录。 |
| NPU 内存 | 所有 NPU 缓冲区都来自 rknpu 驱动，其 NPU 地址必须低于 4 GiB（NPU 的地址是 32 位的）；运行时会检查每个缓冲区。 |
| dma-buf heap | 运行时本身不需要。导入其他设备的帧时（`Buffer::import()`，例如 RGA 输出到 `/dev/dma_heap/system` 缓冲区的帧）才需要，RCDL 的其他部分也需要，而且不只用 `system`（见 [INSTALL.zh.md](INSTALL.zh.md#permissions)）。 |
| CPU | aarch64；其他架构上构建会直接报错。CPU 内核使用 NEON。快核根据 `/sys/devices/system/cpu/cpu*/cpu_capacity` 确定。 |
| 库 | C 和 C++ 标准库以及 POSIX 线程。不需要 librknnrt、librga 或 MPP。 |

扫描节点时，运行时会跳过打不开的节点。所以没有权限的用户得到的错误，和板子上没有驱动时
一样：`no rknpu DRM node found under /dev/dri`。可以这样检查：

```bash
ls -l /dev/dri/            # renderD* 节点及其所属组
id                         # 用户在不在那个组里？
./build/model_info model.rnpu   # 节点能打开时会打印 "driver 0.9.8"
```

## 架构

### 总览

```
model.onnx ──► scripts/rnpu (offline, Python) ──► model.rnpu
                                                      │
rcdl::Engine / rcdl.Engine ──► rcdl::npu::Model ──────┤ 加载、规划内存、构建每个步骤
                                                      │
                     NPU segment ──► Program ──► Device::submit ──► rknpu ioctls ──► NPU
                     CPU step ─────► float32 kernel (cpu_ops.cc)，在工作线程上运行
```

模型按文件中节点的顺序，作为一串**步骤**运行。一串连续的 NPU 算子是一个步骤，称为
**NPU 段**：对驱动的一次提交。其余每个节点都是一个 **CPU 步骤**：一个 ONNX 算子、NPU 张量
与 CPU 张量之间的一次转换，或者图像输入的归一化。

| 文件 | 内容 |
|---|---|
| `include/rcdl/npu/device.h`、`src/npu/device.cc` | `Device`（DRM 节点、驱动操作、提交）和 `Buffer`（NPU 内存：分配、映射、缓存同步、dma-buf 导入导出） |
| `src/npu/rknpu_abi.h` | 驱动 ioctl 的结构体和请求号，在此重新声明 |
| `include/rcdl/npu/conv.h`、`src/npu/conv.cc` | `Conv2d`：所有卷积，切分成任务，以及它们的寄存器命令 |
| `include/rcdl/npu/pool.h`、`src/npu/pool.cc` | `Pool2d`：在 PPU 上做最大池化 |
| `include/rcdl/npu/eltwise.h`、`src/npu/eltwise.cc` | `Add`、`DpuOp` 和 `Upsample`：只用 DPU 的算子 |
| `src/npu/ppu_emit.h` | PPU 的寄存器序列，`Pool2d` 和融合进卷积的池化共用 |
| `src/npu/lut.h` | DPU 的查找表：采样、表编号、加载表的任务 |
| `src/npu/registers.xml`、`src/npu/regs.h` | 寄存器数据库，以及由它生成的字段打包函数 |
| `src/npu/const_pool.h`、`src/npu/const_pool.cc` | 把层的常量放进共享 NPU 缓冲区的切片 |
| `include/rcdl/npu/program.h`、`src/npu/program.cc` | `Program`：把任务串成一次提交，单核或三核 |
| `include/rcdl/npu/model.h`、`src/npu/model.cc` | `Model`：加载、规划并运行一个 `.rnpu` 文件 |
| `src/npu/mpack.h` | `.rnpu` 容器的读取器 |
| `src/npu/cpu_ops.h`、`src/npu/cpu_ops.cc`、`src/npu/cpu_index.cc` | CPU 内核、工作线程、调度提示 |
| `src/npu/layout.h`、`src/npu/half.h`、`src/npu/transpose.h` | CPU 浮点平面与 NPU 布局之间的转换、fp16、分块转置 |
| `include/rcdl/npu/network.h`、`src/npu/network.cc` | `Network`：较早的整网格式 2 |

寄存器数据库（`src/npu/registers.xml`）以及 `src/npu/conv.cc` 中最初的卷积切分和权重打包
来自 Mesa 的 rocket 驱动（MIT 许可，声明在这些文件里）。其余部分是 RCDL 自己的。

### 张量布局

**在 NPU 上**，张量由 16 字节的原子（atom）堆叠而成：

- **int8：** `[C/16][H][W][16]`。每 16 个通道为一个面（surface），由 H x W 个原子组成。
  存储的字节是 uint8 量化值减 128，零点按 uint8 域给出，所以实际值是
  `(stored + 128 - zero_point) * scale`。
- **fp16：** `[C/8][H][W][8]`，实际值是 `stored * scale`。普通 fp16 张量的 scale 为 1。存放
  查找表整数输出的张量，以表的步长作为 scale，是 2 的幂（见 OPEN_NPU.zh.md 的“fp16 经查找表”）。
- 通道数向上补齐到整数个原子。
- **视图**是另一个张量（它的根张量）中连续的一段通道，起始通道偏移是原子的整数倍。它的字节
  从根张量缓冲区的 `off / atom * 16 * H * W` 处开始。沿通道的拼接和拆分都是视图，不复制数据。
- **token 序列** `[..., M, K]` 以 K 个通道、M 个像素的形式存放（“rows”布局）。在 CPU 上同一个
  张量是行主序的 `[M][K]`，所以转换时不需要转置。

**在 CPU 上**，不论 ONNX 类型是什么，每个张量都是行主序的 float32。在这些模型用到的范围内，
整数和布尔值用 float32 表示是精确的。以 NHWC 输入的张量保留调用者给的字节（uint8 或
float32），直到第一个读取它的步骤。

### Device 与 Buffer

`rcdl::npu::Device` 是一个打开的 rknpu DRM 节点。

- `Device::open(path)` 打开 `path`；路径为空时，扫描[系统要求](#系统要求)中列出的节点，取第一个
  `DRM_IOCTL_VERSION` 报告驱动名为 `rknpu` 的节点，然后读取驱动版本以及 NPU 的 IOMMU 是否开启。
- `Device` 的各个副本共享同一个文件描述符。
- `driverVersion()` 等于 `MAJOR * 10000 + MINOR * 100 + PATCH`（0.9.8 是 908）。
- `action(act, value)` 发出一个原始驱动操作（`abi::kAct*`：硬件版本、驱动版本、频率、复位、
  IOMMU 状态、上电和下电）。

运行时用到的驱动请求（`src/npu/rknpu_abi.h`）：

| 请求 | 用途 |
|---|---|
| `DRM_IOCTL_VERSION` | 找到 rknpu 节点 |
| `RKNPU_ACTION` | 驱动版本、IOMMU 状态及其他操作 |
| `RKNPU_MEM_CREATE`、`RKNPU_MEM_MAP`、`RKNPU_MEM_DESTROY` | 分配、映射、释放 NPU 内存；查询导入的 dma-buf |
| `RKNPU_MEM_SYNC` | 对运行时自己分配的缓冲区做缓存维护 |
| `RKNPU_SUBMIT` | 运行一串任务 |
| `DRM_IOCTL_PRIME_FD_TO_HANDLE`、`DRM_IOCTL_PRIME_HANDLE_TO_FD` | dma-buf 导入和导出 |
| `DMA_BUF_IOCTL_SYNC` | 对导入的 dma-buf 做缓存维护 |

`rcdl::npu::Buffer` 是带 CPU 映射的 NPU 内存。

- **分配。** `Buffer(dev, size, flags, core_mask)` 向驱动申请已清零的内存（默认可缓存；任务
  描述符数组需要 `kKernelMapping`）。IOMMU 开启时，内存是不连续的，且至少 33 页：内核会把
  不超过 32 页的已释放地址区间缓存起来复用，而 rknpu 驱动在大块分配找不到空间时不会清空这个
  缓存；33 页及以上的缓冲区不进入这个缓存。缓冲区用 `mmap` 映射，`dmaAddr()` 是 NPU 看到的
  地址。地址高于 4 GiB 的缓冲区会被拒绝。
- **缓存一致性。** 缓冲区是可缓存的。CPU 写完后调用 `syncToDevice()`，CPU 读 NPU 写的内容前
  调用 `syncFromDevice()`。NPU 将要写入的缓冲区，在第一次使用前需要调用一次
  `syncToDevice()`：驱动通过带缓存的映射把新内存清零，这些脏缓存行之后可能覆盖在 NPU 的
  输出上。
- **小缓冲区。** `Buffer::small(dev, size)` 从一个 1 MB 的块中按页边界切出最多 128 KB 的
  缓冲区，同一设备的小缓冲区共用这些块（仅在 IOMMU 开启时；否则就是普通缓冲区）。命令列表和
  临时缓冲区用它，因为一个模型需要几百个这样的缓冲区，而大量小分配会让大块分配找不到地址
  区间。小缓冲区没有驱动对象：不能导出，也不能存放任务描述符。
- **导入。** `Buffer::import(dev, fd)` 让来自其他设备（V4L2、RGA、dma-heap）的 dma-buf 可以被
  NPU 原地使用。它持有自己对该 dma-buf 的引用，在导出方允许时通过 dma-buf 做 CPU 映射，并用
  `DMA_BUF_IOCTL_SYNC` 同步（每次整个缓冲区）。同一个 dma-buf 每个设备只导入一次，也不要导入
  本设备自己导出的缓冲区。瑞芯微的 rknpu 通过 NPU 的 IOMMU 映射外来页面，不论分散还是连续。
  如果某个驱动构建为每个核维护私有的 IOMMU 域、不映射外来页面，它就只接受连续的 dma-buf，
  对分散的会以 `ERANGE` 拒绝；这时应在 NPU 上分配，再导出给生产者。
- **导出。** `exportFd()` 返回一个新的 dma-buf fd（由调用者关闭），供其他设备原地读写。
  rknpu 驱动的 dma-buf 会忽略 `DMA_BUF_IOCTL_SYNC`，所以 CPU 通过导出 fd 的映射写入后，仍然要
  对这个 `Buffer` 调用 `syncToDevice()`。

**提交。**

- `Device::submit(tasks, count, core_mask, timeout_ms = 2000)` 在一个核（掩码 1、2 或 4）上
  运行 `count` 个任务描述符，并阻塞到最后一个任务的中断到来。返回驱动报告的硬件时间，单位
  纳秒。
- 作业以驱动的 PC 模式提交，**不使用 ping-pong**，和厂商运行时的提交方式一样。这样命令处理器
  只有在前一个任务完成后才取下一个任务。使用 ping-pong 时，提前取到的查找表加载任务会在还在
  使用旧表的层下面把表改写掉。
- `Device::submitAllCores(tasks, starts, counts, wait)` 是三个核的一个作业（掩码 7，驱动的
  子核槽位 2、3、4）。核 c 从下标 `starts[c]` 起运行 `counts[c]` 个描述符，每个核至少要有
  一个。`wait` 为 false 时，作业一入队就返回。驱动只有在每个核都完成了前一个作业后才启动下一个
  三核作业，所以背靠背入队的作业会按顺序运行。入队的作业在超时字段里填 60000：作业入队时，
  瑞芯微的驱动会在某个正在运行的作业比这个字段更老时复位 NPU，而它比较时用的单位是微秒（见
  NPU_DRIVER.zh.md 中关于作业超时单位的修复）。
- 提交失败时抛出 `rcdl::Error`，带上 `errno`；单核时还会说明完成了多少个任务。

### 命令流

NPU 的一个**任务**是一串 64 位的寄存器命令，由 NPU 的命令处理器（PC）取出并执行。每个字的
格式是 `(target << 48) | (value << 16) | register`：第 48–63 位指明硬件模块（模块编号加 1，
例如 CNA 是 `0x0201`），第 16–47 位是 32 位的值，第 0–15 位是寄存器偏移。每个列表都以一个
4 个字的尾部结束：`PC_BASE_ADDRESS` 和 `PC_REGISTER_AMOUNTS`（下一个列表的地址和要取多少，
在任务串起来时填入）、一个版本字，以及启动各模块的 `PC_OPERATION_ENABLE`。

层用 `TaskCommands`（`program.h`）描述它的任务：命令字、要启用的模块和要等待的中断、任务
需要的查找表、层被拆到三个核上时任务所在的核，以及它是否与其他核共享操作数。

各个层类把描述符转换成任务：

| 类 | 硬件 | 运行什么 |
|---|---|---|
| `Conv2d`（`conv.h`） | CNA、core、DPU（融合池化时还有 PPU） | int8（按张量或按通道的权重）、fp16 或 bf16 的卷积：depthwise、空洞卷积（最大 31）、卷积核等于步长的转置卷积（NPU 的反卷积模式）；图像输入（`PixelInput`：交错排列的 8 位 RGB 或 RGBA 像素，在输入转换器里归一化）；在 EW 阶段加上一个加数，fp16 下也可以相乘或取最小值；融合的最大池化；激活（ReLU、查找表，或 int8 LeakyReLU / PReLU 用的 BN 阶段 PReLU）；按输出行和列的系数；窄层把两行打包进 32 个通道；fp16 1x1 卷积的运行时权重和偏置 |
| `Pool2d`（`pool.h`） | PPU | 最大池化，int8 或 fp16 |
| `Add`（`eltwise.h`） | DPU | `a + b`、`a * b`，或 int8 下的 `max(a, b)`，可选 ReLU |
| `DpuOp`（`eltwise.h`） | DPU | 逐个寄存器配置的一次 DPU 运算：LayerNorm 的各步、softmax 跨通道的归约、int8 与 fp16 之间的转换、逐通道乘法 |
| `Upsample`（`eltwise.h`） | DPU 读 DMA | 最近邻 x2 |

每个层对象：

- 在构造时生成自己的任务。卷积按卷积缓冲区切分，每个核 12 个 bank，每个 bank 256 个
  128 字节的条目：按输出行分段，一行输入太宽时按列分带，权重放不下时让权重从缓冲区中流过；
- 可以按字节偏移绑定到 NPU 内存中的张量（`bindInput()`、`bindOutput()`、`bindAddend()` 等），
  并通过 `commands()` 把任务交给 `Program`；
- 也可以用 `run()` 单独运行，大多数层还可以用 `run(in, out)` 直接处理 NHWC uint8 数组，probe
  就是这样用的。层只有在未绑定时运行，才会分配自己的缓冲区。

**常量。** 层的权重、偏置和 PReLU 斜率是共享 NPU 缓冲区（`const_pool.h`）的切片：按设备和核
掩码划分的 4 MB 块，每个切片 256 字节对齐，最后一个切片释放时整块释放。超过 1 MB 的常量单独
占一个缓冲区。一个 transformer 会编译出成千上万个层，每层一个缓冲区会把 NPU 的地址空间弄得
支离破碎。

**寄存器。** `src/npu/regs.h` 由 `scripts/gen_npu_regs.py` 从 `src/npu/registers.xml` 生成
（`--check` 会报告头文件是否过期）。它给出每个寄存器的偏移（`REG_<BLOCK>_<NAME>`），并为每个
字段提供打包函数；值放不下时抛出 `value V does not fit register field F`，而不是截断。

**查找表**（`lut.h`）。DPU 的表由两张 513 项的 int16 表组成：LE 覆盖 -16384 到 0 的输入，
LO 覆盖 0 到 16384，间隔 32，表项之间插值，两端之外按斜率外推。RCDL 在 [-8, 8] 上以 2^-11
的输入步长对每个函数采样。表由函数、参数和输出步长确定，所以函数相同的层共用一张表。表在
DPU 中跨任务保持加载，由一个很短的、只用 DPU 的任务写入。

### Program

`rcdl::npu::Program` 把多个层串成一次提交：

```c++
Program prog(dev, core);          // 核 0、1、2，或 kAllCores
prog.append(conv.commands());     // 取的是该层此刻绑定的地址
prog.append(pool.commands());
prog.compile();                   // 可省略：run() 第一次调用时会编译
prog.run();                       // 最后一个任务完成时返回
```

`compile()` 构建一条**链**：

- 每个任务的列表按 64 字节对齐复制进同一个命令缓冲区，除最后一个外，每个列表的尾部都指向
  下一个列表。对一个有 `n` 个寄存器字的下一个列表，取数量是 `ceil((n + 4) / 2) - 1` 个寄存器
  对，这是驱动的公式。
- 每个任务在一个内核映射的缓冲区里写一个任务描述符（40 字节：启用掩码、中断掩码、列表的
  地址和长度）。
- 某个任务需要的查找表与当前已加载的不同时，在它前面插入一个加载表的任务。一次运行开始时
  认为没有加载任何表。

**单核时**，整条链是一次 `submit()`。PC 从一个列表走到下一个列表，中途不回到 CPU。

**三核时**（`kAllCores`），每次 `append()` 是一步：

- 这一步的任务进入各自指定的核的列表。整个 Program 是三个核的一个作业，每个核最多 4095 个
  任务。
- 如果一步中每个核上的任务都是共享卷积，这一步自己就会等待前一步完成。
- 其他的步骤要排在一道屏障之后：每个核上放同一个很小的共享 1x1 卷积，每个 Program 只构建
  一次。
- 共享卷积是指由核 0 为三个核取操作数的卷积（`CNA_CONV_CON2` 的第 28–30 位：`0x20` 共享
  权重，`0x50` 共享输入）。各核的第 k 个共享任务会一起运行，因此它们构成一道屏障。
- 某个核在一个作业里无事可做时，运行一个空操作任务。

`lastNpuUs()` 是最近一次 `run()` 的墙钟时间，`lastHwUs()` 是驱动自己的计时（从提交到完成；
三核时是最后一个作业的计时）。

### 加载模型

`rcdl::npu::Model(dev, path, core, fuse_pools, pack_rows)` 在第一次运行之前完成所有工作：

1. **读取并解析。** 读入整个文件，检查魔数和格式，解析出值树，然后释放原始字节。CPU 常量
   就留在解析树持有的位置：不复制，除非数据没有按 float 对齐。
2. **张量。** 每个张量要么是 CPU 张量，要么是 NPU 张量（形状、格式、量化参数、根张量和通道
   偏移）。视图必须指向一个根 NPU 张量。
3. **输入与输出。**
   - 以 NHWC 输入的张量保存调用者给的字节。如果编译器把它标为 `npu_raw`，它就放在 NPU
     缓冲区里，由第一个卷积直接读取。
   - uint8 输入必须是 NHWC 图像。
   - 输出必须是 CPU 张量：NPU 上的输出由编译器负责转换。
4. **NPU 算子。** 对每个 `Npu*` 节点，按节点属性构建相应的层，并记录每个张量所需的大小。开启
   `fuse_pools`（默认开启，仅限单核）时，如果一个最大池化是某个卷积输出的唯一读者，且它的
   窗口能覆盖到输出的最后一行和最后一列，那么只要这个卷积能放进一个任务，池化就在卷积的任务里
   完成。开启 `pack_rows`（默认开启）时，窄卷积把两行打包进 32 个通道。
5. **内存。** 按生命周期规划 NPU 缓冲区和 CPU arena（见[内存规划](#内存规划)）。
6. **绑定。** 把每个 NPU 算子绑定到其张量所在的缓冲区和字节偏移。
7. **步骤。**
   - 按文件顺序处理节点，连续的 NPU 算子合成一个段（`RCDL_NPU_ONE_BY_ONE` 让每个算子单独
     成段）。
   - 每个 CPU 节点得到自己的内核（`cpu::build()`），每个转换得到自己的复制循环。
   - 一个常量经 `CpuToNpu` 转到一个没有其他写者的 NPU 张量时，这个转换在此时执行一次，不作为
     运行中的步骤。
   - 每个段的层依次追加到一个 `Program`，并完成编译。
8. **加载时的改写**（数值相同，CPU 上的处理更少）：
   - *直接读取运行时权重。* 一个 fp16 1x1 卷积的权重如果是从某个 NPU fp16 张量转换来的 CPU
     张量，且没有别的读者，它就直接从那个 NPU 张量取权重，省掉 CPU 上的浮点副本。用
     `RCDL_NPU_NO_DIRECT` 关闭。
   - *逐通道的表。* 一个 int8 NPU 张量被搬到 CPU，经过若干每通道一个值的逐元素算子，再转回
     int8，这整个过程变成每通道一张 256 个整数的表，表由这些算子自己的内核算出。
   - *单个算子的表。* 一个逐元素算子如果是某个转到 CPU 的 int8 张量的唯一读者，并且紧跟在
     转换之后（前面可以有若干与常数做的加、减、乘、除），它就变成一张 256 个值的表，在张量
     转过来时查表。
   - 两种表的改写用 `RCDL_NPU_NO_TABLE` 关闭。
   - *一步完成的 RMSNorm。* 导出器给 RMSNorm 生成的那串算子：`Pow(x, 2)`、沿最后一维的
     `ReduceMean`、`Add(eps)`、`Sqrt`、`Div(常数, .)`，中间张量都只被下一步读取，就变成放在
     这串算子最后一步的一个内核；其后乘以因子、乘以每通道一个值的权重，以及把结果以 fp16
     rows 布局 `CpuToNpu`，也一并并入。内核按原来每一步的顺序做同样的运算（平方按顺序以
     double 累加），所以数值与不融合时相同。
   - *转换连同其后的加法或乘法。* 一个整张、rows 布局的 fp16 `NpuToCpu`，后面紧跟与同形张量
     的 `Add` 或 `Mul`，且这一步是转换结果的唯一读者，就变成一遍读 NPU 张量、直接写出和或积
     的循环（加法只在张量的 scale 是 2 的幂时这样做：乘以它是精确的）。
   - 后两种用 `RCDL_NPU_NO_FUSE` 关闭。设置了 `RCDL_NPU_DUMP` 或 `RCDL_NPU_POISON` 时，这些
     改写都不做，以便每个中间张量都可见。

构造失败时抛出 `rcdl::Error`，消息会以算子和输出张量指明出错的节点，例如
`NpuConv -> <tensor name>: ...`。

### 内存规划

**NPU 张量。**

- 每个根张量的生命周期，从第一个触及它（或它的任何视图）的节点开始，到最后一个为止。
- 根张量按首次使用的顺序处理，每个分到能放下它的最小空闲槽位，否则分到最大的空闲槽位并把
  它扩大。一个槽位就是一个 NPU 缓冲区，大小是 4 KB 的整数倍。
- 放在 NPU 内存里的图像输入，以及加载时转换一次的常量，各自独占槽位。
- 一个 NPU 张量如果（以 rows 布局）转换成了用作运行时权重的 CPU 张量，就会一直存活到使用
  这些权重的算子，因为权重可能直接从它读取。
- 每个缓冲区在分配时调用一次 `syncToDevice()`。
- `npuBytes()` 是这些张量缓冲区的总大小。

**CPU 张量。**

- 输入、输出以及没有任何节点触及的张量有自己的存储。常量留在解析后的文件里。
- 其余每个张量从同一块 float arena 里分到一个块，生命周期不重叠的张量按同样的最佳适配规则
  共用块。块按 64 字节对齐。
- `Reshape` 或 `Identity` 的结果与其输入共用一个块。张量一旦被读过就不会再被写，所以不需要
  复制。
- `cpuArenaBytes()` 是 arena 的大小。

**常量与命令列表。** 权重和偏置是 4 MB 块的切片（见[命令流](#命令流)）。命令列表是小缓冲区，
任务描述符各自占一个缓冲区。一个模型最终持有几百个 NPU 缓冲区，而不是几千个。

`RCDL_NPU_NO_REUSE` 关闭所有共享：每个 NPU 根张量独占一个缓冲区，每个 CPU 张量独占一个块，
`Reshape` 也不再共用存储。导出张量时使用它。

### CPU 算子与线程

CPU 内核（`src/npu/cpu_ops.cc`、`src/npu/cpu_index.cc`）都是 float32 的，在加载时按编译器
解析好的属性（`scripts/rnpu/lower.py`）构建一次，所以没有哪个内核需要推断形状。内核会写满
输出的每个元素，因为它在 arena 里的块还留着别的张量的旧值。按文件中的名字列出这些算子：

| 类别 | 算子 |
|---|---|
| 一元 | `Relu`、`Sigmoid`、`Tanh`、`Exp`、`Log`、`Sqrt`、`Abs`、`Neg`、`Erf`、`Sin`、`Cos`、`Tan`、`Asin`、`Acos`、`Atan`、`Sinh`、`Cosh`、`Asinh`、`Acosh`、`Atanh`、`Floor`、`Ceil`、`Round`、`Reciprocal`、`Sign`、`Not`、`IsNaN`、`IsInf`、`Softplus`、`Softsign`、`Mish`、`HardSwish`、`HardSigmoid`、`LeakyRelu`、`Elu`、`Celu`、`Selu`、`ThresholdedRelu`、`Gelu`、`Clip`、`Cast`、`BitwiseNot` |
| 二元，支持广播 | `Add`、`Sub`、`Mul`、`Div`、`Pow`、`Max`、`Min`、`Mean`、`Sum`、`Mod`、`PRelu`、`Equal`、`Greater`、`Less`、`GreaterOrEqual`、`LessOrEqual`、`And`、`Or`、`Xor`、`BitwiseAnd`、`BitwiseOr`、`BitwiseXor`、`BitShift`、`Where` |
| 归约与扫描 | `ReduceSum`、`ReduceMean`、`ReduceMax`、`ReduceMin`、`ReduceProd`、`ReduceL1`、`ReduceL2`、`ReduceSumSquare`、`ReduceLogSumExp`、`ArgMax`、`ArgMin`、`CumSum`、`CumProd`、`TopK` |
| Softmax 与归一化 | `Softmax`、`LogSoftmax`、`Hardmax`、`LayerNormalization`、`InstanceNormalization`、`BatchNormalization`、`LpNormalization`、`LRN`、`GroupNormCoef`（组归一化的统计量，RCDL 自己的算子） |
| 线性代数 | `MatMul`、`Gemm`、`Einsum`、`Det` |
| 卷积与池化 | `Conv`、`ConvTranspose`、`MaxPool`、`AveragePool`、`LpPool`、`GlobalAveragePool`、`GlobalMaxPool`、`MaxUnpool`、`PoolNd`（三维池化，RCDL 自己的算子） |
| 数据搬移 | `Reshape`（`Flatten`、`Squeeze`、`Unsqueeze`、`Identity` 也写成它）、`Concat`、`Split`、`Slice`、`Transpose`、`Expand`、`Tile`、`Pad`、`DepthToSpace`、`SpaceToDepth`、`Trilu`、`ReverseSequence` |
| 索引 | `Gather`、`GatherElements`、`GatherND`、`ScatterElements`、`ScatterND`、`OneHot` |
| 重采样 | `Resize`、`GridSample` |
| 循环网络 | `LSTM`、`GRU`、`RNN` |
| 量化 | `QuantizeLinear`、`DequantizeLinear` |
| 运行时节点 | `Preprocess`（把 NHWC 输入归一化成 float NCHW）；`NpuToCpu` 和 `CpuToNpu` 由 `Model` 自己处理 |

不在这张表里的算子会在加载时失败，报 `RCDL npu cpu: operator X is not supported`。加上编译器
改写成其他算子的那些，这些内核能运行 ONNX 自带节点测试完整覆盖的 172 个算子中的 129 个
（见 CHANGELOG）。

**线程。**

- 重循环用 `parallelFor` 切分到一个进程级的线程池上，共四个线程：调用线程加三个工作线程。每个
  线程做完一块就领下一块，每个线程最多分到四块。
- 线程池一次只跑一个任务。调用者发现它正忙时（比如另一个线程里另一个模型在运行），就在自己的
  线程上跑自己的循环。
- 工作线程绑定在快核上。

**运行期间**（`Model::run()`）：

- 调用线程被绑定到快核上，结束后恢复原来的亲和性。
- 空闲的工作线程自旋而不睡眠。
- 在 `schedutil` 调频策略下，一个先等 NPU、再跑 CPU 算子的线程，否则会在降频后的慢核上
  运行这些算子。
- 快核是 `cpu_capacity` 不低于最大值 3/4 的那些核。各核容量相同，或一个都读不到时，不做绑定。
- 可选的提示：`RCDL_NPU_UCLAMP` 为运行所用的线程设置调度器的最低利用率，
  `RCDL_NPU_KEEP_AWAKE` 让负责 NPU 中断的 CPU 不进入深度空闲。两者默认都关闭（见
  [环境变量](#环境变量)）。

### 单核还是三核

`Model` 要么为**单个核**构建（`core` 为 0、1 或 2），要么为**全部三个核**构建（`kAllCores`，
值为 3）。这个选择在加载时就固定了：

- **单核：** 每个段是该核上的一条链。
- **三核：**
  - 每个 NPU 算子都拆到三个核上，每个段是三个核的一个作业，需要时在算子之间加屏障（见
    [Program](#program)）。不使用融合池化。
  - **卷积**按以下三种方式之一拆分：
    - 按输出行分带，这是默认方式：每个带都有工作且权重不需要流式传入时，由核 0 为三个核取权重；
    - 按输出通道分组（int8 为整组 32 个，fp16 为 16 个）：由核 0 为三个核取输入。对于既不是
      depthwise、也不是图像输入、且至少有三组这样通道的卷积，在其权重比输入大、输出不足 3 行，
      或一行需要按列分带时，选用这种方式；
    - 按列分带，第 b 个带放在核 b mod 3 上：一行需要按列分带、但卷积核太少不够分组（或卷积是
      depthwise）时使用。
  - 在 RK3588 上，一行 M 个像素的 1x1 卷积（M 个 token 上的线性层）如果改读成 h 行、每行 w 个像素（M = h x w）
    能减少取权重的任务，就先这样改：内存不变，长行不再需要按列分带，测试过的所有已发布模型输出都相同。用
    `RCDL_NPU_FOLD_ROWS=0` 关闭。
  - 转置卷积按输入行拆分。带有按输出行或列系数的卷积在核 0 上运行。
  - 最大池化和上采样按通道组拆分；`Add` 和 `DpuOp` 按行分带。

**通过 Engine 使用时**，核由 `EngineOptions::core` 决定：

| `NpuCore` | 开放后端 |
|---|---|
| `Core0`、`Core1`、`Core2` | 对应的核 |
| `Core012`、`All` | 全部三个核（`kAllCores`） |
| `Auto`（默认） | 本进程中 Engine 最少的那个核（数量相同时取编号最小的），在 Engine 创建时选定 |
| `Core01` | 核 0 或核 1 中 Engine 较少的那个 |
| 其他组合，例如核 0 加核 2 | 拒绝 |

`Engine::assignedCore()`（Python 中为 `assigned_core`）给出结果：0、1、2，或者 3 表示三核。
多个 `Auto` 的 Engine 会分散到各个核上：三个 YOLOv8n Engine 从全部挤在核 0 上的每秒 81 帧，
变成分散后的 216 帧（RK3588S，默认调频策略；见 CHANGELOG）。追求吞吐量时，每个核一个 Engine，
各用一个线程；追求单个大模型的延迟时，用三核。

### 一次推理的全过程

`Model::run()`：

1. 把调用线程绑定到快核，开启工作线程的自旋（除非 `RCDL_NPU_SPIN=0`），如果
   `RCDL_NPU_UCLAMP` 要求就设置利用率下限，如果设置了 `RCDL_NPU_KEEP_AWAKE` 就唤醒保持唤醒的
   线程。
2. 对放在 NPU 内存里的每个图像输入刷新 CPU 缓存，因为它可能被原地写过。
3. 设置了 `RCDL_NPU_POISON` 时，用 NaN 填满 CPU arena。
4. 按顺序逐个运行各步骤，NPU 与 CPU 之间不重叠：
   - **NPU 段。** 如果这个段有运行时权重（注意力的 K 和 V），先把它们从 CPU 张量或直接从
     NPU 张量写进卷积的 fp16 权重布局并刷新，然后提交这个段的链，调用阻塞到 NPU 完成。
   - **CPU 步骤。** 它的内核在调用线程上运行，把重循环分给工作线程。从 NPU 转出的转换先让源
     张量的缓存行失效，转到 NPU 的转换在结束时刷新结果。
   - 设置了 `RCDL_NPU_POISON` 时，在 CPU 步骤运行前检查其输入是否含 NaN，运行后检查其输出。
5. 把每个步骤的耗时记入最近 32 次运行的环形缓冲区，供 `profile()` 使用。
6. 设置了 `RCDL_NPU_DUMP` 时，把每个张量写进那个目录。
7. 恢复线程亲和性、利用率下限和自旋设置。

某个步骤失败时抛出 `rcdl::Error`，消息会指明是哪一步，例如
`RCDL npu model: npu segment K (N ops, T tasks): RCDL npu: submit of T task(s) ...`。
输出是 ONNX 输出形状的 float32，在下一次 `run()` 之前有效。一个 `Model` 同一时间只做一次
推理：不要从两个线程同时对同一个对象调用 `run()`。

### Network：格式 2 的路径

`rcdl::npu::Network`（`network.h`）加载较早的 `.rnpu` **格式 2**，它由
`scripts/npu_compile.py` 从 QDQ ONNX 模型生成，是一个完整的量化 CNN，作为一次 NPU 提交（或
一个三核作业）运行，图像原地绑定。`npu_classify` 和 `npu_infer` 用的就是它。`Model` 不读格式 2，
`Network` 也只读格式 2。

## .rnpu 文件格式

写入方是 `scripts/rnpu/mpack.py`（编译器调用其 `dumps()`），读取方有两个：运行时里的
`src/npu/mpack.h`，以及同一个 Python 模块里的 `mpack.loads()`。

### 容器

| 偏移 | 大小 | 内容 |
|---|---|---|
| 0 | 4 | 魔数 `RNPU`（ASCII） |
| 4 | 4 | 格式号，小端 u32：3 或 4 |
| 8 | 到文件末尾 | 一个带标签的值，即根：一个映射 |

运行时读取格式 3 和格式 4。格式 4 就是格式 3 加上对重复数据块的引用。格式 2 是只有 `Network`
读取的旧布局。其他任何格式号都会失败，报
`.rnpu format N, ... (this version reads formats 3 and 4)`。

### 带标签的值

每个值以一个字节的标签开头。所有数字都是小端的。

| 标签 | 类型 | 内容 |
|---|---|---|
| 0 | nil | 无 |
| 1 | int | int64 |
| 2 | float | float64（IEEE 754） |
| 3 | str | u32 字节数，然后是 UTF-8 字节 |
| 4 | bytes | u64 字节数，然后是这些字节 |
| 5 | list | u32 个数，然后是这么多个值 |
| 6 | map | u32 个数，然后每一项是：u32 键长、键的 UTF-8 字节（无标签）、值 |
| 7 | 引用（仅格式 4） | u32 下标：与前面某个标签 4 的值字节相同（见[下文](#共享数据块格式-4)） |

读取时需要注意：

- 布尔值写成 int，0 或 1。
- 数值数组写成 bytes，C 顺序、小端。元素类型由字段决定（float32 常量，int32 或 float32 偏置，
  uint8 或 fp16 权重）。
- 需要数字的地方，运行时接受 int 或 float；把 float 当 int 读时截断。
- 映射中键的顺序没有意义。
- 其他标签，或者值超出文件末尾，会以 `corrupt model file (bad tag)` 或
  `truncated model file` 失败。

### 共享数据块（格式 4）

一个反复使用同一层权重的模型（ALBERT，重复 12 次）只把每个大数据块存一次：

- **读取。** 读格式 4 文件时，读取方按文件顺序记下每个 **65536 字节及以上**的标签 4 的值
  （`mpack.py` 中的 `SHARED`，`mpack.h` 中的 `kShared`），包括之后从未被引用的那些。下标为
  `k` 的标签 7 值代表其中第 k 个。引用本身不加入这个列表。
- **写入。** 写入方对每个这样的数据块计算哈希（BLAKE2b，20 字节摘要），把重复出现的写成引用。
  只有至少写了一个引用时，才把文件头的格式号设为 4。没有重复的文件就是格式 3，与格式 4 出现
  之前逐字节相同。
- **格式 3** 中没有标签 7。运行时遇到它会以 `corrupt model file (bad reference)` 拒绝，下标
  超出列表时也一样。
- 加载时每个引用都会变成一份独立的字节副本。格式 4 减小的是文件，不是加载后的模型。

### 顶层映射

| 键 | 类型 | 内容 |
|---|---|---|
| `tensors` | 映射的列表 | 所有张量。张量的 id 就是它在这个列表中的下标。 |
| `nodes` | 映射的列表 | 所有算子，按执行顺序 |
| `inputs` | 映射的列表 | 模型的输入，按顺序 |
| `outputs` | int 的列表 | 输出张量的 id，按顺序 |
| `chips` | 字符串的列表，可选 | 文件是为哪些芯片编译的（`rk3588`、`rk3576`）；在其他芯片上运行时会拒绝加载。编译器目前不写这一项：没有时表示两种都可以 |

### 张量

| 键 | 何时出现 | 类型 | 含义 |
|---|---|---|---|
| `name` | 总是 | str | ONNX 张量的名字。编译器新加的张量带后缀，如 `:raw`（按输入方式存放的输入）和 `@npu`（张量在 NPU 上的副本）。 |
| `shape` | 总是 | int 的列表 | 张量在 CPU 上的形状（NHWC 输入为 `[N, H, W, C]`） |
| `where` | 总是 | str | `"cpu"` 或 `"npu"` |
| `data` | CPU 常量 | bytes | 数值，float32，正好 `numel * 4` 字节 |
| `npu_raw` | 输入的张量，可选 | int | 1：该图像输入放在 NPU 内存里，由第一个卷积直接读取 |
| `c`、`h`、`w` | NPU | int | 在 NPU 上的通道数、高、宽 |
| `root` | NPU | int | -1，或者本张量作为其通道切片的那个 NPU 张量的 id（该张量自己的 root 必须是 -1） |
| `off` | NPU | int | 在根张量中的起始通道，是原子的整数倍（int8 为 16，fp16 为 8） |
| `q` | NPU | `[float, int]` | scale 和零点。零点在 uint8 域；fp16 张量为 0。 |
| `fmt` | NPU，可选 | str | `"i8"`（默认）或 `"f16"` |

### 输入与输出

`inputs` 的每一项是一个映射：

| 键 | 类型 | 含义 |
|---|---|---|
| `tensor` | int | 按输入方式存放该输入的张量 |
| `dtype` | str | `"u8"` 或 `"f32"` |
| `layout` | str | `"nhwc"`：图像，以 NHWC 输入，在模型内部归一化；`"plain"`：按 ONNX 模型声明的方式输入（总是 `"f32"`） |

`"u8"` 输入必须是 `"nhwc"`。NHWC 输入的张量名是 ONNX 输入名加上 `:raw`，运行时报告名字时会
去掉这个后缀。

`outputs` 的每一项是一个张量 id。该张量必须是 CPU 张量（`where: "cpu"`）：NPU 上的结果在离开
模型之前由编译器负责转换。

### 节点

每个节点是一个映射，包含：

| 键 | 类型 | 含义 |
|---|---|---|
| `op` | str | 算子 |
| `in` | int 的列表 | 输入张量 id；省略的可选输入为 -1 |
| `out` | int 的列表 | 输出张量 id |

其余的键是算子的属性。`op` 以 `Npu` 开头的节点（`NpuToCpu` 除外）是 NPU 算子，连续的 NPU 算子
组成一个段。其余节点都是 CPU 步骤。

**转换与图像输入。**

| `op` | `in` -> `out` | 属性 |
|---|---|---|
| `NpuToCpu` | NPU 张量 -> CPU 张量 | `rows`（int，可选）：rows 布局。`at`（int，可选，默认 -1）：写入 CPU 张量的元素 `[at, at + C*H*W)`（批量乘积中的一个头；需要 `rows`）。`pc_scale`、`pc_zp`（float 列表，可选）：用逐通道的 scale 和零点反量化一个 int8 张量。 |
| `CpuToNpu` | CPU 张量 -> NPU 张量 | `rows`、`at`：同上，从第 `at` 个元素开始读 |
| `Preprocess` | 原始 NHWC 输入 -> float32 NCHW | `mean`、`std`（float 列表，每通道一个）：`(x - mean[c]) / std[c]` |

**NPU 算子。** 量化参数对是 `[scale, zero_point]`，零点在 uint8 域。

`NpuConv`（`in`：输入；`add` 为 1 时还有加数）：

| 键 | 类型 | 含义 |
|---|---|---|
| `in_h`、`in_w`、`in_c`、`out_c` | int | 几何尺寸 |
| `kh`、`kw` | int | 卷积核的高和宽 |
| `sh`、`sw` | int | 纵向和横向步长 |
| `pads` | 4 个 int | `[top, bottom, left, right]` |
| `depthwise` | int | 1：每个通道一个卷积核 |
| `dil` | `[h, w]`，可选 | 空洞率 |
| `deconv`、`deconv_h` | int，可选 | 以此为步长的转置卷积；纵向步长不同时由 `deconv_h` 给出 |
| `relu` | int | 对结果做 ReLU |
| `act` | int | 激活：0 无，1 ReLU，2 sigmoid，3 SiLU，4 HardSwish，5 HardSigmoid，6 LeakyReLU，7 GELU，8 tanh，9 Mish，10 ELU，11 clip，12 exp，13 表 |
| `act_alpha`、`act_beta` | float，可选 | 激活的参数 |
| `lut_table` | float 列表，`act` 为 13 时 | 函数在 `-8 + k/64` 处的值，k = 0 .. 1024 |
| `lut_step` | float，可选 | fp16：表输出的步长 |
| `add` | int | 1：把第二个输入加到结果上 |
| `add_q` | 参数对，`add` 时 | 加数的量化参数 |
| `add_mul`、`add_min` | int，可选 | fp16：与加数相乘或取最小值，而不是相加 |
| `in_q`、`out_q`、`w_q` | 参数对 | 输入、输出和权重的量化参数 |
| `w_scales`、`w_zps` | float 列表、int 列表 | 按输出通道的权重 scale 和零点（为空时一律用 `w_q`） |
| `fp16`、`bf16` | int，可选 | 浮点路径；bf16 元素 |
| `packed_input` | int，可选 | fp16 且 `in_c` 为 1：每像素一个值，紧密排列 |
| `prelu`、`prelu_in_absmax` | float 列表、float，可选 | 每个输出通道一个 PReLU 斜率；其前面值的最大幅度 |
| `post_mul`、`post_add` | float，可选（1、0） | int8 且为表激活：`act(x) * post_mul + post_add` |
| `row_scale`、`col_scale` | float 列表，可选 | 每个输出行和列的系数 |
| `pixels` | 映射，可选 | `{mean, std, channels}`：输入是一幅由 NPU 自己归一化的图像（输入必须是放在 NPU 上的原始输入） |
| `dyn_w`、`dyn_off`、`dyn_scale`、`dyn_stride`、`dyn_t` | 可选 | 来自 CPU 张量 `dyn_w` 的运行时权重（仅限 fp16 1x1） |
| `dyn_b`、`dyn_b_off` | 可选 | 来自 CPU 张量 `dyn_b` 的运行时偏置 |
| `weights` | bytes | int8：uint8 `[out_c][kh][kw][in_c]`（depthwise 为 `[kh][kw][c]`）；fp16：同样顺序的 fp16 位模式 |
| `bias` | bytes | `out_c * 4` 字节：int8 下是 scale 为 `input * weight` 的 int32，fp16 下是 float32 |

其他 NPU 算子：

| `op` | `in` | 属性 |
|---|---|---|
| `NpuPool` | `[x]` | `k`（方形卷积核）、`stride`、`pads` `[top, bottom, left, right]`、`q`。最大池化；输入和输出的格式必须一致。 |
| `NpuAdd` | `[a, b]` | `a_q`、`b_q`、`out_q`、`relu`；可选的 `mul`（乘积）、`max`（int8 最大值）、`bf16`（fp16 结果以 bf16 写出） |
| `NpuDpu` | `[x]` 或 `[x, operand]` | 原始寄存器值：`data_format`、`rdma_mode`、`bs_cfg`、`bs_alu`、`bs_mul`、`bn_cfg`、`bn_alu`、`bn_mul`、`ew_cfg`、`out_scale`；可选的 `out_shift`（0）、`feature_mode`（`0x1e5`）、`minmax`、`offset_pend`、`reduce`、`bs_ow_cfg`（`0x2`）、`bn_mul_pc`（float 列表）；`bn_mul_operand`（第二个输入是 BN 阶段的逐通道乘数，一个 fp16 的 `[1, C, 1, 1]` 张量） |
| `NpuUpsample` | `[x]` | 无：最近邻 x2 |

**CPU 算子。** `op` 是 ONNX 算子名（或者 [CPU 算子](#cpu-算子与线程)表中 RCDL 自己的算子名）。
其属性由编译器解析好（`scripts/rnpu/lower.py` 中的 `cpu_node()`）：轴变成非负数，默认值已
填入，形状取自张量。键就是 `src/npu/cpu_ops.cc` 或 `src/npu/cpu_index.cc` 中对应的 `build*`
函数读取的那些。两个例子：

```
{"op": "Softmax",   "in": [41], "out": [42], "axis": 3, "flatten": 0}
{"op": "Transpose", "in": [42], "out": [43], "perm": [0, 2, 1, 3]}
```

缺少必需的键会以 `missing field 'NAME'` 失败，这通常说明文件和运行时来自不同版本的 RCDL。

### 读取文件

Python 读取器把整棵树返回成 dict、list、数字和 `bytes`：

```python
import collections
import sys

sys.path.insert(0, "scripts")          # 在仓库根目录下运行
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

用其他语言写读取器，依次需要：

1. 检查魔数，读出格式号。
2. 从偏移 8 处递归解析一个值。
3. 格式 4 下，按文件顺序把每个 65536 字节及以上的标签 4 值记进一个列表，并据此解析标签 7。
4. 按上面的各张表解释这棵树。

## 使用运行时

### 通过 rcdl::Engine（C++）

`rcdl::Engine`（`include/rcdl/backend/engine.h`）根据路径选择后端：

- **以 `.rnpu` 结尾的路径**在开放后端（`rcdl::npu::Model`）上加载。
- **以 `.rknn` 结尾的路径**经由 librknnrt 加载，前提是构建中包含 `.rknn` 路径。
- 环境中设置了 **`RCDL_OPEN_NPU=1`** 时，如果 `.rknn` 路径旁边存在同名的 `.rnpu`（只换扩展名），
  就改为加载它。这样程序或测试集不用改动就能跑在开放后端上。`Engine::path()` 给出实际加载的
  文件。
- **对一台机器上的所有程序生效**，不用动它们的环境：在 `/etc/rcdl/rcdl.conf` 里写 `open_npu = 1`
  （`key = value` 的行，`#` 是注释；`RCDL_CONFIG` 可以指向另一个文件）。每个进程读一次，而且只在
  完全没有设置 `RCDL_OPEN_NPU` 时才读：这个变量只要设了，就以它为准（`RCDL_OPEN_NPU=0` 可以为
  某一个程序关掉）。

  ```bash
  sudo mkdir -p /etc/rcdl && echo 'open_npu = 1' | sudo tee /etc/rcdl/rcdl.conf
  ```

```c++
#include <cstdint>
#include <vector>

#include "rcdl/backend/engine.h"

int main() {
  rcdl::EngineOptions opts;
  opts.core = rcdl::NpuCore::Auto;               // 本进程中负载最少的核
  rcdl::Engine engine("model.rnpu", opts);       // .rnpu：开放 NPU 后端

  // int8 图像模型接收 NHWC uint8，即 inputShape(0) 的字节。
  std::vector<std::uint8_t> image(engine.inputPackedBytes(0));
  engine.setInput(0, image.data(), image.size());
  engine.infer();

  std::vector<float> out = engine.outputAsFloat(0);   // float32，形状为 outputShape(0)
  long us = engine.lastRunMicros();                   // 整次运行：NPU 加 CPU
  return out.empty() || us < 0;
}
```

同样的代码也能运行 `.rknn` 模型。没有 `.rknn` 路径的构建会拒绝它；`Engine::rknnSupported()`
说明当前是哪种构建：

```c++
const char* path = rcdl::Engine::rknnSupported() ? "model.rknn" : "model.rnpu";
```

输入约定与 rknn-toolkit2 转换出的模型一致，因此 `.rnpu` 可以直接替代对应的 `.rknn`：

- 图像输入为 NHWC，uint8 或 float32，归一化在模型内部完成。
- int8 模型的 float 图像输入显示为 uint8（与 librknnrt 的显示方式相同），除非它的下标在
  `EngineOptions::float_inputs` 里。
- 其他输入按 ONNX 模型声明的方式以 float32 输入。
- 输出是 ONNX 模型形状的 float32，报告为 NCHW。

需要零拷贝输入时，如果输入放在 NPU 内存里（由第一个卷积直接读取的图像），
`Engine::inputFd(i)` 返回它的 dma-buf。RGA 或解码器可以把帧直接写进去，下一次 `infer()` 会把它
刷新给 NPU。其他输入返回 -1，通过 `inputData(i)` 或 `setInput()` 写入。

### Engine 对 .rnpu 模型报告的信息

| 调用 | 在开放后端上 |
|---|---|
| `inputAttr(i).type` | int8 构建为 `Int8`，否则为 `Float16`（模型一侧的类型） |
| `inputType(i)` | uint8 输入或暂存的 float 图像（见上文）为 `Uint8`，否则为 `Float32` |
| `inputFormat(i)` | 以 NHWC 输入的图像为 `NHWC`，其他 4 维输入为 `NCHW`，否则为 `Undefined` |
| `inputBytes(i)`、`inputPackedBytes(i)` | 两者相等：元素个数 x 1 或 x 4。没有行填充，`inputWidthStride(i)` 就是宽度。 |
| `setInput(i, data, bytes)` | `bytes` 必须等于 `inputPackedBytes(i)` |
| `inputData(i)` | 该输入自己的存储（或暂存字节），可原地写入 |
| `inputFd(i)` | 放在 NPU 上的图像输入的 dma-buf，只导出一次，由 Engine 持有；否则为 -1 |
| `swapInput(i)` | 把放在 NPU 上的图像输入换成第二个缓冲，下次再换回来；之后 `inputFd(i)`、`inputData(i)` 指的就是换上的那个。模型不直接读这个输入，或内存不够时返回 false |
| `outputType(i)`、`outputAttr(i)` | `Float32`，NCHW，无量化，scale 为 1 |
| `outputData(i)` | float32 输出；`outputBytes(i)` 等于 `outputPackedBytes(i)` |
| `outputFd(i)` | -1 |
| `outputAsFloat(i)` | 输出的一份拷贝 |
| `infer()` | 把暂存字节转成 float，然后 `Model::run()` |
| `inferAsync()`、`wait()` | `inferAsync()` 会一直运行到完成；`wait()` 立即返回 |
| `lastRunMicros()` | 最近一次运行的墙钟时间，NPU 和 CPU 合计 |
| `perfDetail()` | `Model::summary()` 加逐步耗时（50 行） |
| `sdkVersion()` | `"rcdl open npu"` |
| `driverVersion()` | rknpu 驱动的版本，例如 `"0.9.8"` |
| `handle()` | 0 |
| `dup(core)` | 一个重新加载同一 `.rnpu` 的新 `Engine`：有自己的设备句柄、权重和缓冲区 |
| `assignedCore()` | 0、1 或 2，或者 3 表示三核 |
| `EngineOptions::init_flags`、`custom_ops` | 忽略（它们针对 librknnrt） |

接收内存中模型镜像的那个构造函数只用于 `.rknn`。

### 在 Python 中使用

`rcdl.Engine` 封装的是同一个类：

```python
import numpy as np
import rcdl

e = rcdl.Engine("model.rnpu")                  # core=rcdl.NpuCore.AUTO
print(e.sdk_version(), e.driver_version(), e.assigned_core)
x = np.zeros(e.input_shape(0), e.input_dtype(0))   # int8 图像模型为 NHWC uint8
outs = e.infer(x)                              # float32 数组的列表
print([o.shape for o in outs], e.last_run_micros())
print(e.perf_detail())                         # 放置摘要和逐步耗时
```

- `rcdl.Engine(path, core=NpuCore.AUTO, init_flags=0, float_inputs=(), custom_ops=True)`
  接受 `.rnpu` 和 `.rknn` 路径，`RCDL_OPEN_NPU` 的规则相同。
- `infer()`、`run()` 以及其他涉及硬件的调用会释放 GIL，所以不同核上的 Engine 可以在多个
  Python 线程中并发运行。
- 没有 `.rknn` 路径的构建中，`rcdl.WITH_RKNN` 为 `False`。`.rnpu` 模型两种构建都能运行。

```python
engines = [rcdl.Engine("model.rnpu", core=c)
           for c in (rcdl.NpuCore.CORE_0, rcdl.NpuCore.CORE_1, rcdl.NpuCore.CORE_2)]
big = rcdl.Engine("large_model.rnpu", core=rcdl.NpuCore.ALL)   # 每个算子都分到三个核上
```

### 直接使用 rcdl::npu::Model

`rcdl::npu::Model`（`include/rcdl/npu/model.h`）是去掉 Engine 外壳的运行时。`npu_run` 用的就是
它，它还提供耗时分析、内存统计和导出张量的调用。

```c++
#include <cstdio>
#include <vector>

#include "rcdl/npu/device.h"
#include "rcdl/npu/model.h"
#include "rcdl/npu/program.h"   // kAllCores

int main() {
  using namespace rcdl::npu;
  Device dev = Device::open();                       // /dev/dri 下第一个 rknpu 节点
  Model model(dev, "model.rnpu", /*core=*/0);        // 或 kAllCores

  for (int i = 0; i < model.inputCount(); ++i) {
    const ModelTensorInfo& in = model.inputInfo(i);  // name、shape（图像为 NHWC）、u8、nhwc
    size_t n = 1;
    for (int64_t d : in.shape) n *= size_t(d);
    std::vector<unsigned char> bytes(n * (in.u8 ? 1 : 4));
    model.setInput(i, bytes.data(), bytes.size());   // 字节数必须正好如此
  }
  model.run();

  std::vector<float> y = model.output(0);            // float32，形状为 outputInfo(0).shape
  std::printf("%s\n%.3f ms, of which NPU %.3f ms\n", model.summary().c_str(),
              model.lastRunUs() / 1e3, model.lastNpuUs() / 1e3);
  std::printf("%s", model.profile(10).c_str());       // 最慢的 10 个步骤
  return y.empty();
}
```

| 调用 | 作用 |
|---|---|
| `Model(dev, path, core = 0, fuse_pools = true, pack_rows = true)` | 加载并规划（见[加载模型](#加载模型)）。`core` 为 0、1、2 或 `kAllCores`。 |
| `inputCount()`、`inputInfo(i)` | `ModelTensorInfo`：`name`、按输入方式的 `shape`、`u8`、`nhwc` |
| `outputCount()`、`outputInfo(i)` | 每个输出的 `name` 和 `shape` |
| `setInput(i, data, bytes)` | 复制 `inputInfo(i).shape` 按其类型对应的全部字节，不多不少 |
| `inputPointer(i)` | 输入 `i` 所在的位置，可原地写入；`run()` 会让 NPU 看到写入的内容 |
| `inputFd(i)` | 放在 NPU 上的图像输入的一个新 dma-buf fd（由调用者关闭），否则为 -1 |
| `swapInput(i)` | 把放在 NPU 上的图像输入换成第二个缓冲，下次再换回来；之后 `inputFd(i)`、`inputPointer(i)` 指的就是换上的那个。模型不直接读这个输入，或内存不够时返回 false |
| `run()` | 一次推理（见[一次推理的全过程](#一次推理的全过程)） |
| `outputData(i)`、`output(i)` | 最近一次运行的输出 `i`，float32 |
| `lastRunUs()`、`lastNpuUs()` | 最近一次运行的墙钟时间，以及其中 NPU 段所占的时间 |
| `profile(top = 30)` | 每个步骤在最近至多 32 次运行中的中位耗时，最慢的在前 |
| `profileSegment(segment, iters = 15)` | 一个 NPU 段中每个算子所占的时间 |
| `summary()` | `npu: N ops in S segments, cpu: M nodes (Op count, ...)` |
| `npuBytes()`、`cpuArenaBytes()` | NPU 张量缓冲区和 CPU arena 的字节数 |
| `quantized()` | 是否有 NPU 张量是 int8 |
| `dumpTensors(dir)` | 把最近一次运行的每个张量写成 `.npy` |

错误以 `rcdl::Error`（`include/rcdl/core/status.h`）抛出；系统调用出错时，`code()` 是取负的
`errno`。

`include/rcdl/npu/` 下的头文件不会被 `cmake --install` 安装。要直接使用 `rcdl::npu`，需从源码树
构建，例如：

```cmake
set(RCDL_NPU_ONLY ON)            # 只构建开放后端
set(RCDL_BUILD_EXAMPLES OFF)
add_subdirectory(rcdl)           # 本仓库的一份检出
target_link_libraries(app PRIVATE rcdl::npu)
```

### 层级 API

在 `Model` 之下，各个层类和 `Program` 也可以单独使用。probe 就是这样把某个配置与这套运算的
CPU 模型做对比的。下面把两个卷积串成一次提交：

```c++
using namespace rcdl::npu;
Device dev = Device::open();
Conv2d a(dev, desc_a, weights_a.data(), bias_a.data(), /*core=*/0);   // OHWI uint8，int32 偏置
Conv2d b(dev, desc_b, weights_b.data(), bias_b.data(), 0);

Buffer in(dev, a.inputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
Buffer mid(dev, a.outputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
Buffer out(dev, b.outputBytes(), Buffer::kCacheable, coreMaskOf(0, dev));
mid.syncToDevice();                    // 在 NPU 第一次写入之前做一次
out.syncToDevice();
a.bindInput(&in);
a.bindOutput(&mid);
b.bindInput(&mid);
b.bindOutput(&out);

// ……把输入按 [C/16][H][W][16] int8 写进 `in`，然后：
in.syncToDevice();
Program prog(dev, 0);
prog.append(a.commands());             // 先绑定：append() 取的是此刻绑定的地址
prog.append(b.commands());
prog.run();                            // 一次提交
out.syncFromDevice();                  // CPU 读取结果之前
```

各描述符（`Conv2dDesc`、`Pool2dDesc`、`AddDesc`、`DpuOpDesc`、`UpsampleDesc`）的每个字段都在
各自的头文件里有说明。

## 工具

这些程序随示例一起构建（`RCDL_BUILD_EXAMPLES`，默认开启），输出到 `build/`。

**`npu_run`** 通过 `rcdl::npu::Model`、不经 Engine，在 `.npy` 输入上运行 `.rnpu` 模型。

```bash
./build/npu_run model.rnpu [--core N] [--repeat N] [--profile | --profile-all]
                [--profile-segment N] [--no-fuse] [--no-pack] [--out PREFIX] in0.npy ...
```

| 选项 | 含义 |
|---|---|
| `--core N` | NPU 核 0、1 或 2；3 表示三核（默认 0） |
| `--repeat N` | 运行 N 次，报告墙钟时间的均值、最小值和中位数（默认 1） |
| `--profile` | 打印最慢的 30 个步骤（`Model::profile()`） |
| `--profile-all` | 打印所有步骤 |
| `--profile-segment N` | 打印第 N 个 NPU 段中每个算子所占的时间（`Model::profileSegment()`） |
| `--no-fuse` | 每个最大池化都保持为单独的算子 |
| `--no-pack` | 窄卷积保持普通布局 |
| `--out PREFIX` | 把输出写成 `PREFIX0.npy`、`PREFIX1.npy` 等（默认 `out`） |

输入按顺序给出。每个输入的形状必须与 `inputInfo(i).shape` 完全一致（图像为 NHWC），类型必须是
它的输入类型（`uint8` 或 `float32`）。`npu_run` 会打印放置摘要、张量占用的 NPU 和 CPU 内存，
以及运行时间和其中 NPU 所占的部分。

**`model_info`** 通过 Engine 加载 `.rnpu` 或 `.rknn`。它打印每个输入和输出（形状、格式、模型
类型和 I/O 类型），以及 RCDL、运行时和驱动的版本，然后在预热之后用全零输入运行 20 次，打印
每次推理的时间。

```bash
./build/model_info model.rnpu [auto|0|1|2|01|012]
```

**`npu_bench`** 通过 Engine 测吞吐量：核列表中每一项一个线程，各自在固定时间内背靠背地推理。
在开放后端上，除第一项外每一项都是一次 `Engine::dup()`，会重新加载模型。

```bash
./build/npu_bench model.rnpu [seconds=5] [cores=0,1,2]     # 每一项：auto|0|1|2|01|012
```

`model_info` 和 `npu_bench` 链接完整的 `rcdl` 库，所以 `RCDL_NPU_ONLY` 构建中没有它们。

**probe。** 大多数 probe 把 NPU 的输出与该层所编程运算的 CPU 模型做对比，每个用例打印 PASS
或 FAIL，有用例失败时以非零状态退出。

| 程序 | 用途 |
|---|---|
| `npu_conv_probe` | int8 卷积，逐字节比对，包括图像输入和 dma-buf 导入的用例（`--device`、`--core`、`--iters`、`--case`、`--dump-regcmd`、`--heap`） |
| `npu_f16_probe` | fp16 卷积（带加数、转置）、线性层、查找表、加法与乘法、池化、上采样（`--core`、`--case`） |
| `npu_ln_probe` | NPU 上的 LayerNorm，逐阶段检查（`--core`、`--case`） |
| `npu_softmax_probe` | `--softmax [CORE]`：NPU 上的 softmax，逐阶段检查。不带它时：在给定的寄存器设置下（`--minmax`、`--fmt`、`--rdma` 等），DPU 跨通道取最大值写出了什么 |
| `npu_cvt_probe` | DPU 上 int8 与 fp16 的互相转换，以及逐通道乘法（`--core`、`--c`、`--h`、`--w`） |
| `npu_layer_probe` | 最大池化、`Add`、`Upsample`、融合池化，以及串在一个 `Program` 里的多个层（`--core`、`--iters`） |
| `npu_dpu_raw` | 一个每个寄存器都由命令行给出的 DPU 任务，输入填充为元素下标：看某个设置对数据做了什么。它不做任何检查。 |
| `npu_rga_probe` | RGA 把帧直接写进 NPU 第一个卷积读取的内存，并与 RGA 实际写出的内容逐位比对 |
| `npu_classify`、`npu_infer` | 通过 `rcdl::npu::Network` 运行格式 2 的网络：分类器的 top-1 / top-5，或全部输出 |

加 `--core 3` 时，probe 把每个层拆到三个核上。`npu_conv_probe` 和 `npu_layer_probe` 还会把每个
用例运行两次，报告两次结果不一致的情况。

**脚本。** `scripts/rnpu/check.py`、`trace.py` 和 `opcheck.py` 把模型的输出和中间张量与
onnxruntime 对比（见[调试与性能分析](#调试与性能分析)）。`scripts/npu_regcmd_decode.py` 把寄存器
命令的导出内容解码成寄存器名和字段名，并能对比两份导出。`scripts/gen_npu_regs.py` 重新生成
`regs.h`。

## 环境变量

运行时读取以下变量。标为“设置”的变量取任何值都生效，包括 `0`；其他变量写明了哪些值有效。

| 变量 | 默认 | 作用 | 读取时机 | 用途 |
|---|---|---|---|---|
| `RCDL_OPEN_NPU` | 关 | 任何非空且不为 `0` 的值：传给 `Engine` 的 `.rknn` 路径旁边如果有 `.rnpu`，就加载它 | 每个 `Engine` | 正常使用 |
| `RCDL_CONFIG` | `/etc/rcdl/rcdl.conf` | 机器的配置文件；没有设置 `RCDL_OPEN_NPU` 时，其中的 `open_npu` 起同样的作用 | 每个进程一次 | 全机默认值 |
| `RCDL_RKNNRT` | `librknnrt.so`，按加载器的搜索路径 | librknnrt 的路径，只用于 `.rknn` 模型 | 第一次加载 `.rknn` 时 | 正常使用 |
| `RCDL_NPU_POISON` | 关 | 设置：每次运行前用 NaN 填满 CPU arena，遇到第一个输入含 NaN 的 CPU 步骤，或输出含有输入中没有的 NaN 的 CPU 步骤，就失败。`warn`：打印同样的信息并继续。同时关闭加载时的改写。 | 加载模型时和第一次运行时 | 仅用于调试 |
| `RCDL_NPU_DUMP` | 关 | 一个已存在的目录：每次运行后把每个张量以 float32 `.npy` 写进去（NPU 张量已反量化，NCHW）。同时关闭加载时的改写。 | 加载模型时和每次运行后 | 仅用于调试 |
| `RCDL_NPU_NO_REUSE` | 关 | 设置：不共享内存。每个 NPU 根张量独占一个缓冲区，每个 CPU 张量独占一个块。与 `RCDL_NPU_DUMP` 一起使用。 | 加载模型时 | 仅用于调试 |
| `RCDL_NPU_ONE_BY_ONE` | 关 | 设置：每个 NPU 算子单独成段、单独提交 | 加载模型时 | 仅用于调试 |
| `RCDL_NPU_STEPS` | 关 | 设置：用所有核运行时，段内每一步单独成为一个作业，不用单个作业里的栅栏 | 加载模型时 | 仅用于调试 |
| `RCDL_NPU_FILL` | 关 | 一个字节的值：每次运行前用它填满除输入以外的所有 NPU 张量。结果随它变化，说明有算子读了没人写过的内存 | 每次运行 | 仅用于调试 |
| `RCDL_NPU_NO_TABLE` | 关 | 设置：CPU 一侧不使用 int8 查表（见[加载模型](#加载模型)） | 加载模型时 | 对比、调试 |
| `RCDL_NPU_NO_DIRECT` | 关 | 设置：运行时权重经过 CPU 上的浮点副本，而不是直接从 NPU 张量读取 | 加载模型时 | 对比、调试 |
| `RCDL_NPU_NO_FUSE` | 关 | 设置：RMSNorm 的算子串、以及后接加法或乘法的 fp16 转换都逐步执行（见[加载模型](#加载模型)） | 加载模型时 | 对比、调试 |
| `RCDL_NPU_LEAKY_LUT` | 关 | 设置：int8 LeakyReLU 走查找表，而不是 BN 阶段精确的 PReLU | 构建第一个卷积时 | 对比、调试 |
| `RCDL_NPU_UCLAMP` | 0（关） | 0..1024 之间的 N：调度器的最低利用率（uclamp_min），每次运行期间作用于运行模型的线程，工作线程则从启动起一直生效。内核或权限不允许时静默不生效。 | 每个进程一次 | 调优；默认关闭，因为实测没有更好 |
| `RCDL_NPU_SPIN` | 开 | `0`：运行期间空闲的工作线程睡眠而不是自旋。占用的 CPU 更少，在 `schedutil` 下运行更慢。 | 每个进程一次 | 调优 |
| `RCDL_NPU_FOLD_ROWS` | 开 | 仅 RK3588。`0`：M 个 token 上的线性层始终按一行 M 个像素运行。默认情况下，分到各核上运行的这种层，如果改成 h 行、每行 w 个像素能减少取权重的任务，就这样读。`all`：只用一个核的模型也这样做，其中有些模型会略微变慢。在测试过的所有已发布模型上，三种设置的输出相同。 | 构建第一个卷积时 | 对比、调优 |
| `RCDL_NPU_BIG_CORES` | 开 | `0`：不把运行线程和工作线程绑定到快核 | 每个进程一次 | 调优 |
| `RCDL_NPU_KEEP_AWAKE` | 关 | 任何非空且不为 `0` 的值：一个空闲优先级的线程，绑定到处理 NPU 中断最多的 CPU（依据 `/proc/interrupts` 中的 `.npu` 行），在模型运行期间及其后 2 ms 内自旋，让下一个中断到来时那个 CPU 处于唤醒状态 | 每个进程一次 | 调优；见下文 |

`RCDL_NPU_KEEP_AWAKE` **默认关闭是有意为之**：只要有模型在运行，它就让一个 CPU 一直忙着，
这会耗电。它对需要等待很多个 NPU 段（每段以一次中断结束）的模型有帮助：唤醒词模型从 8.6 ms
降到 5.9 ms，OSNet 从 3.9 ms 降到 2.9 ms（中位数，RK3588S，`performance` 调频策略；见
CHANGELOG）。只有在这点延迟比功耗更重要时才打开它。

## 编译

运行时在板子上编译（aarch64；在其他架构上 CMake 会直接停止）。

| 选项 | 默认 | 对运行时的影响 |
|---|---|---|
| `RCDL_NPU_ONLY` | `OFF` | `ON` 时只构建 `rcdl_npu`，开启示例时再加上 `npu_run` 和各 probe。它在 librknnrt、RGA、MPP、OpenCV、`Engine` 库和 Python 之前就停止。 |
| `RCDL_WITH_RKNN` | 找到 `rknn_api.h` 时为 `ON`，否则为 `OFF` | 是否构建经由 librknnrt 的 `.rknn` 路径。`OFF`（没有头文件）时：RCDL 照样完整构建，运行 `.rnpu` 模型，遇到 `.rknn` 模型会拒绝并提示如何获得支持；`Engine::rknnSupported()` 和 `rcdl.WITH_RKNN` 为 false。没有头文件却设为 `ON` 时，配置阶段报错停止。 |
| `RKNN_ROOT` | 空 | 查找 `rknn_api.h` 的位置（此外还会找 conda 环境、`scripts/fetch_sdk.sh` 下载到的 `third_party/rknpu2` 以及 `/usr/include`） |
| `RCDL_BUILD_EXAMPLES` | `ON` | 工具和 probe |
| `RCDL_BUILD_PYTHON` | `ON` | Python 模块（`RCDL_NPU_ONLY` 构建中没有） |

`rcdl_npu` 是由 `src/npu/*.cc` 构成的静态库。它被私有地链接进 `librcdl`，`Engine` 正是借此运行
`.rnpu` 模型；它本身不会被安装。librknnrt 从来不是链接依赖：开启 `RCDL_WITH_RKNN` 时，它在第一个
`.rknn` 模型打开时才用 `dlopen` 加载。没有它的板子照样能加载 RCDL、运行 `.rnpu` 模型。

```bash
# 全部（Engine、Python、工具）。没有 rknn_api.h 时只支持 .rnpu 模型。
scripts/build.sh

# 只构建开放后端：rcdl_npu、npu_run 和各 probe。
cmake -S . -B build-npu -G Ninja -DRCDL_NPU_ONLY=ON
cmake --build build-npu

# 完整的库，但不带 .rknn 路径，即使头文件存在。
cmake -S . -B build -G Ninja -DRCDL_WITH_RKNN=OFF
cmake --build build
```

配置日志会显示 `RCDL_WITH_RKNN: ON` 或 `OFF`；只构建 NPU 时还会显示
`RCDL_NPU_ONLY: building the open NPU backend only`。

## 调试与性能分析

### 逐步耗时

`npu_run --profile`（或 `Model::profile()`、`Engine::perfDetail()`）每个步骤打印一行，最慢的
在前：取该步骤在最近至多 32 次运行中的中位耗时，因为单次运行里某一步可能出现很大的离群值。

```bash
./build/npu_run model.rnpu input.npy --repeat 20 --profile        # 单核
./build/npu_run model.rnpu input.npy --repeat 20 --profile --core 3
```

- NPU 段的名字是 `npu segment K (N ops, T tasks)`。段中只有一个算子时，后面跟着它的描述，例如
  `NpuConv -> name [3x3/1x1 64->64 80x80 relu, 2 tasks]`。
- 有运行时权重的段会多一行：在 CPU 上写这些权重所花的时间。
- CPU 步骤的名字是 `Op -> first output`。被加载时改写改变过的步骤带有后缀：标有
  `(looked up)`、`(in the table)` 和 `(read by its run-time weights)` 的步骤在运行时什么也不做。
- `npu_run` 输出的第一行是摘要，例如 `npu: N ops in S segments, cpu: M nodes (Op count, ...)`：
  段越多，NPU 与 CPU 之间来回的次数就越多。

`npu_run --profile-segment K` 把第 K 个 NPU 段拆到每个算子：对每个 k，运行该段的前 k 个算子，
报告中位数之差。单核时用的是驱动的硬件时间，三核时用墙钟时间。

耗时取决于 CPU 调频策略和 NPU 频率。给出一个数字时要说明它是在什么条件下测的，就像
[OPEN_NPU.zh.md](OPEN_NPU.zh.md) 中的测量那样。

### 导出全部张量

```bash
mkdir -p dump
RCDL_NPU_DUMP=dump RCDL_NPU_NO_REUSE=1 ./build/npu_run model.rnpu in0.npy
```

这次运行的每个张量都写成 `dump/<name>.npy`：float32，NPU 张量已反量化、形状为
`[1, C, H, W]`，CPU 张量保持自己的形状。名字里的 `/`、`:` 和 `@` 换成 `_`。要与
`RCDL_NPU_NO_REUSE=1` 一起用：

- 不加它，导出时某个张量的内存里可能已经是后面另一个张量的内容。
- 设置了 `RCDL_NPU_DUMP` 时加载时的改写都会关闭，所以那些本会被跳过的步骤也会写出自己的张量。

然后与浮点模型对比：

```bash
# 按图的顺序把每个导出的张量与 onnxruntime 的值对比，标出下降的地方：
PYTHONPATH=scripts python3 -m rnpu.trace model.onnx dump model.npz [the compile's flags] [--all]

# 用每个 NPU 卷积实际读到的输入在 numpy 中重算，以输出量化步长为单位：
PYTHONPATH=scripts python3 -m rnpu.opcheck model.rnpu dump [--top N]
```

`trace` 要带上编译时用的参数（`--shape`、`--mean`、`--std`、`--input-type`、`--equalize` 等）。
`opcheck` 中超过一两个步长的误差，问题出在 NPU 算子上，而不是量化上。

### 与编译器的参考结果对比

编译器用 `--sample IMG --ref model.npz` 保存参考结果：原始输入（`in0`、`in1`……）和浮点模型的
输出（`out0`……）。`rnpu.check` 在这些输入上运行 `npu_run`，对每个输出打印余弦相似度、最大绝对
误差及其占输出取值范围的比例：

```bash
PYTHONPATH=scripts python3 -m rnpu.check model.rnpu model.npz \
    [--npu-run build/npu_run] [--core 3] [--repeat 5] [--min-cos 0.999] [--profile]
```

只要有一个余弦低于 `--min-cos`（默认 0.999），它就以 1 退出。要把输入取成 `npu_run` 用的
`.npy` 文件：

```bash
python3 -c "import numpy as np; r = np.load('model.npz'); np.save('in0.npy', r['in0'])"
```

### 定位出错的算子

| 现象 | 下一步 |
|---|---|
| 提交超时或失败 | `RCDL_NPU_ONE_BY_ONE=1`：每个 NPU 算子单独提交，失败的步骤就指明了算子 |
| 三核出错、单核正确 | 分别用 `--core 0` 和 `--core 3` 运行 `rnpu.check`，然后用 `--core 3` 在 probe 中复现该算子 |
| 输出中有 NaN | `RCDL_NPU_POISON=1` 会指出第一个读取了从未写入的内存、或从不含 NaN 的输入算出 NaN 的 CPU 步骤 |
| 输出偏离浮点模型 | `RCDL_NPU_DUMP` 加 `RCDL_NPU_NO_REUSE`，然后用 `rnpu.trace` 和 `rnpu.opcheck` |
| 怀疑是加载时的改写 | 设 `RCDL_NPU_NO_TABLE=1`、`RCDL_NPU_NO_DIRECT=1` 或 `RCDL_NPU_NO_FUSE=1` 后对比 |
| 怀疑某个寄存器配置 | `npu_conv_probe --dump-regcmd` 配合 `scripts/npu_regcmd_decode.py`；DPU 的设置用 `npu_dpu_raw` |

### 常见错误

| 消息（节选） | 含义 |
|---|---|
| `no rknpu DRM node found under /dev/dri (is the rknpu kernel module loaded?)` | 打不开任何 rknpu 驱动的节点：驱动没有加载、内核是主线内核（`rocket`），或者用户无权打开节点（扫描时会跳过打不开的节点）。见[系统要求](#系统要求)。 |
| `open /dev/dri/renderDN: Permission denied` | 显式给出的路径用户无权打开 |
| `/dev/dri/cardN is not an rknpu DRM node` | 显式给出的路径属于别的驱动 |
| `X is not an .rnpu file`、`.rnpu format N, ... (this version reads formats 3 and 4)` | 不是这个运行时能读的文件。格式 2 来自 `scripts/npu_compile.py`，由 `Network` 读取；请用 `scripts/rnpu` 重新编译。 |
| `truncated model file`、`corrupt model file (...)`、`missing field 'NAME'` | 文件损坏，或者文件和运行时来自不同版本 |
| `RCDL npu cpu: operator X is not supported` | 这个运行时没有该 CPU 节点的内核 |
| `NpuConv -> T: ... does not fit the convolution buffer`、`value V does not fit register field F` | 按编译结果，这个层硬件无法承接，在加载时发现 |
| `allocate N bytes of NPU memory: ...` | 驱动拒绝了分配：内存或 NPU 的 32 位地址空间耗尽或碎片化 |
| `buffer landed above the NPU's 32-bit address space` | 驱动返回了 NPU 无法使用的地址 |
| `submit of N task(s) on core mask M failed: Connection timed out (errno 110), K task(s) completed` | 作业没有在 2 s 内完成：NPU 在完成 K 个任务之后停在了某个任务上。用 `RCDL_NPU_ONE_BY_ONE=1` 找出算子。 |
| `all-core submit of A+B+C task(s) failed: ...` | 三核作业的同类错误；与单核对比 |
| `more than 4095 tasks on one core in a job` | 段太长，放不进一个三核作业；改在单核上运行 |
| `input I: expected N bytes`、`setInput: byte count is not inputPackedBytes(i)` | 输入大小与模型不符 |
| `... holds NaN at ... (RCDL_NPU_POISON)`、`NaN from inputs without (RCDL_NPU_POISON)` | poison 检查找到了读取未写入内存、或产生 NaN 的步骤 |
| `RCDL was built without the .rknn path (RCDL_WITH_RKNN off ...)` | 在不带 `.rknn` 路径的构建中使用了 `.rknn` 模型：改用它的 `.rnpu` 构建 |
| `an .rknn model needs Rockchip's librknnrt, ...` | 缺少 librknnrt：安装它、设置 `RCDL_RKNNRT`，或改用 `.rnpu` 构建 |

运行中的失败会指明步骤，所以消息以 `RCDL npu model: npu segment K (...)` 或
`RCDL npu model: Op -> tensor: ...` 开头。

在瑞芯微的 rknpu 驱动上，超时的作业会泄漏驱动的 NPU 地址空间。超时几次之后分配就开始失败，
板子需要重启。查找卡死的算子时，在刚启动的板子上使用 `RCDL_NPU_ONE_BY_ONE=1`。

## 相关文档

- [OPEN_NPU.zh.md](OPEN_NPU.zh.md)：开放后端的总体介绍、编译器的选项与量化、实测的硬件规律、
  如何扩展后端，以及测试。
- [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md)：生成 `.rnpu` 文件的编译器。
- [NPU_DRIVER.zh.md](NPU_DRIVER.zh.md)：内核驱动，以及 RCDL 对它的构建。
- [CPP_API.md](CPP_API.md) 和 [API.md](API.md)：C++ 和 Python API，包括 `Engine`。
- [INSTALL.zh.md](INSTALL.zh.md)：安装和构建 RCDL、权限设置。

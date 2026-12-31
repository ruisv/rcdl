# 开放 NPU 后端

[English](OPEN_NPU.md)

RCDL 可以在 RK3588 的 NPU 上运行模型，**不需要瑞芯微的任何用户态软件**：不用
librknnrt，不用 rknn-toolkit2，编译时也不需要瑞芯微的头文件。它自己的运行时直接驱动
rknpu 内核驱动，自己的编译器和量化工具把 ONNX 模型转成 `.rnpu` 文件。
`scripts/fetch_models.sh` 里的每个模型都能这样编译和运行，走的是 `.rknn` 构建所用的
同一个 `Engine`；整套板上测试集在两种后端上结果相同。

这套栈分三部分，全部开源，每部分都有中英文指南：

| 部分 | 源码 | 指南 |
|---|---|---|
| 编译器与量化工具（ONNX → `.rnpu`） | `scripts/rnpu`（Apache-2.0） | [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md) · [English](NPU_COMPILER.md) |
| 运行时（执行 `.rnpu`：NPU 的命令流与 CPU 算子） | `src/npu`、`include/rcdl/npu`（Apache-2.0） | [NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md) · [English](NPU_RUNTIME.md) |
| 内核驱动（rknpu 0.9.8 加上 RCDL 的修复，可加载模块） | `kernel/rknpu-rcdl`（GPL-2.0） | [NPU_DRIVER.zh.md](NPU_DRIVER.zh.md) · [English](NPU_DRIVER.md) |

运行时在板子自带的（厂商的）rknpu 驱动上也能运行；`kernel/rknpu-rcdl` 里的驱动，是为了
让 NPU 跑在一个你有源码、并带有这些修复的驱动上。

本页是总览：后端如何构成，如何编译和检查模型，如何调试模型，代码依赖哪些硬件行为，以及
如何扩展后端。上面的指南会完整介绍每一部分。

- [选哪种模型文件：`.rnpu` 还是 `.rknn`](#which-model-file)
- [现状与范围](#现状与范围)
- [RK3576](#rk3576)
- [架构](#架构)
- [编译模型](#编译模型)
- [量化](#量化)
- [运行与检查](#运行与检查)
- [调试](#调试)
- [硬件规律](#硬件规律)
- [扩展后端](#扩展后端)
- [测试](#测试)

<a id="which-model-file"></a>
## 选哪种模型文件：`.rnpu` 还是 `.rknn`

`.rnpu` 由 RCDL 自带的运行时执行，`.rknn` 由瑞芯微的 librknnrt 执行。两种文件用同一个 `Engine`
打开，检测、分割、语音等任务接口也相同。

| 你的情况 | 建议 | 原因 |
|---|---|---|
| RK3576 | **`.rnpu`** | `.rknn` 在 0.12.1 及以前可能返回旧数据，0.13.0 起已修复，但要慢一些（[见下](#rknn-on-rk3576)） |
| RK3588 / RK3588S | 两种都可以 | 主要在 NPU 上运行的 CNN，`.rnpu` 更快（[测量结果](#现状与范围)） |
| RK3588 / RK3588S，唤醒词编码器 | **`.rnpu`** | 板上有别的程序大量读写内存，或同时开几个这个模型的 `Engine` 时，它在 librknnrt 上每次的输出会变（[测量结果](API.md#keyword-spotting-wake-word)） |
| RK356x | `.rknn` | RCDL 自带的运行时不支持这些芯片；RCDL 在 RK356x 上也没有测试过 |
| 只有 `.rknn`，没有 ONNX | `.rknn` | `.rnpu` 要从 ONNX 编译 |
| 大语言模型 | RCDL 的模型目录 | 只由 RCDL 自带的引擎运行，不经过 librknnrt（[LLM.zh.md](LLM.zh.md)） |

不是每个模型都是 `.rnpu` 更快：在 RK3576 单核上，ResNet-18（int8）用 `.rnpu` 要 3.7 ms，
用 librknnrt 是 3.4 ms（[条件和其他模型](#rk3576)）。在意速度时，请用自己的模型在自己的板子上测一次。

### 换成 `.rnpu`

Hugging Face 上的 `.rnpu` 和 `.rknn` 放在同一个仓库里，文件名只差后缀（少数模型只有 `.rnpu`）。
文件名里的 `rk3588` 不用管：同一份 `.rnpu` 也能在 RK3576 上运行。

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rnpu
```

连不上 huggingface.co 时，可以把网址里的主机名换成 `hf-mirror.com`（第三方镜像，`-L` 不能省）。

**直接打开它，** 程序其余部分不变：

```python
engine = rcdl.Engine("yolov8n_rk3588.rnpu")
```

在 C++ 里自己读 `outputData()` 的程序要注意：`.rnpu` 的输出都是 FLOAT32、NCHW；`.rknn` 的输出
保持模型自己的编码。

**不改程序，** 把 `.rnpu` 放在 `.rknn` 旁边，文件名相同，然后设环境变量：

```bash
RCDL_OPEN_NPU=1 python my_app.py
```

要对整台机器生效，就在 `/etc/rcdl/rcdl.conf` 里写一行 `open_npu = 1`。环境变量优先：
`RCDL_OPEN_NPU=0` 会让这个程序仍用 `.rknn`。旁边没有同名的 `.rnpu` 时，照常加载 `.rknn`，
**没有任何提示**。RK356x 上不要设这一项：找到 `.rnpu` 就会加载它，然后报错。

**确认实际用的是哪一个：**

```python
print(engine.sdk_version())   # .rnpu 显示 "rcdl open npu"，.rknn 显示 librknnrt 的版本
```

自己的模型从 ONNX 编译，见 [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md)。

<a id="rknn-on-rk3576"></a>
### RK3576 上的 `.rknn`

**0.12.1 及以前的版本请升级到 0.13.0 或更新的版本，或者改用 `.rnpu`。** 这些版本里，`.rknn` 模型偶尔返回一部分上一次
推理的结果，不报任何错；我们在 RK3576 上测 YOLOv8n，每千次推理出现 0.5 到 6 次。原因在 librknnrt：
它用 CPU 写出一部分输出，运行结束时又直接丢弃缓存，还没写进内存的部分就丢了。不经过 RCDL、直接用
librknnrt 的程序也会遇到。`.rnpu` 不使用 librknnrt，没有这个问题。同样的测试在 RK3588S 上没有出错。

从 0.13.0 起，`Engine` 先写回、再丢弃缓存，结果不再出错。代价取决于程序怎样用输入和输出，
YOLOv8n 在 librknnrt 2.5.0 上测得：

| 条件 | 每秒的推理次数 |
|---|---|
| 用 `Engine`，RGA 写输入，CPU 不读输出，时钟固定（约 69 次/秒） | 少约 1 %（每次多约 0.13 ms） |
| 程序直接调用 rknn API，CPU 写输入并读出全部输出，时钟不固定（约 45 次/秒） | 两次测量分别少 3.0 % ± 1.1 和 5.6 % ± 2.1 |

`dup()` 也慢一些：它要再读一次模型文件，YOLOv8n 从约 25 ms 变为 45 ms。

**自己调用 `rknn_run` 的程序**在 RK3576 上要自己做这一步，直接用 librknnrt 或通过
`Engine::handle()` 都一样。`Engine` 建立的上下文已经带有这个标志；自己建立上下文时，要在
`rknn_init` 里加上：

```cpp
rknn_init(&ctx, model, size, RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE, nullptr);
// ... 输入和输出照常用 rknn_create_mem() 和 rknn_set_io_mem()
for (rknn_tensor_mem* out : outputs)  // 只做一次，在第一次运行之前
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_TO_DEVICE);  // 新内存清零时留在缓存里的内容，先写出去

rknn_run(ctx, nullptr);
for (rknn_tensor_mem* out : outputs) {
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_TO_DEVICE);    // 先把 CPU 缓存写进内存
  rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_FROM_DEVICE);  // 再丢弃缓存，之后才读输出
}
```

不要用 `rknn_dup_context` 复制这样的上下文，它不带过去这个标志；请用 `Engine::dup()`。

## 现状与范围

- **实验性。** 文件格式（`.rnpu` 格式 3，有大权重重复出现时为格式 4；运行时两种都能读）
  和 C++ API（`include/rcdl/npu/`）都可能还会改变。
- **芯片：** RK3588 / RK3588S，通过厂商 BSP 内核的 rknpu DRM 驱动（rknpu 0.9.8：厂商
  自己的构建或 `kernel/rknpu-rcdl`），已在两块板子、两种内核（6.1.118、6.1.141）上验证。
  单核或三核全用。RK3576：用同一个驱动，已在一块板子（内核 6.1.141）上验证，单核或双核全用，
  直接运行同一份 `.rnpu` 文件（见 [RK3576](#rk3576)）。RK356x：不支持，打开模型会报错并说明
  是哪种芯片。主线内核（`rocket` 驱动）：不支持。
- **编译：** RCDL 不需要瑞芯微的 `rknn_api.h` 就能编译并运行 `.rnpu` 模型
  （`RCDL_WITH_RKNN` 关闭）；只有经 librknnrt 走 `.rknn` 路径时才需要这个头文件。
- **精度：**
  - int8：逐通道量化的权重，逐张量量化的 uint8 激活；
  - fp16：NPU 的浮点路径；
  - float32：在 CPU 上，用于 NPU 不运行的部分。
- **跨核比较 fp16 结果。** RK3588 和 RK3588S 的不同 NPU 核心处理相同输入时，输出可能有细微差异。
  以 SigLIP B/16 为例，把输入全部设为 0.25 时，核 0 和核 1 的图像向量完全一致，
  核 2 与它们的单个元素最大绝对差小于 0.000117。在 RK3588 上用公交车和鸟两张示例图片测试，
  三个核心的输出逐字节一致。需要逐字节回归时，请让两次测试使用相同的核
  （例如在 Python 中指定 `rcdl.NpuCore.CORE_0`），并为各个核分别保存参考结果。
- **速度：** 主要在 NPU 上运行的 CNN 比 librknnrt 快。单核上 ResNet-18 用时 2.94 ms，
  librknnrt 为 3.90 ms。YOLOv8n 单核 11.0 ms、三核 4.25 ms，librknnrt 为 16.1-16.7 ms。
  以上测量条件为：NPU 1 GHz，DDR 2112 MHz，CPU 调频策略 `performance`。
- **Transformer 和语音计算图** 的线性层（及其后的 GELU）、LayerNorm、残差加法、一维卷积
  和注意力（分数、softmax、值）都在 NPU 上运行。在默认的 `schedutil` 调频策略下：
  - Paraformer 的编码器（fp16，400 帧）在单个 NPU 核上 0.51 s、三核 0.36 s，全部放在
    CPU 上则是 4.6 s（librknnrt 的构建：0.46 s 和 0.40 s）；
  - SigLIP（fp16）单核 0.14 s、三核 0.095 s，把 LayerNorm、GELU 和 MLP 输出放在 CPU
    上则是 1.5 s（librknnrt 的构建：0.18 s 和 0.12 s）。

## RK3576

RK3576 直接运行 RK3588 的 `.rnpu` 文件，不需要重新编译，Hugging Face 上的文件两种芯片都能用。
运行时从设备树读出芯片型号，写入对应 NPU 的寄存器。

- **核：** 两个（`NpuCore.CORE_0`、`CORE_1`），也可以两个核一起跑一个模型（`NpuCore.ALL`）。
  `AUTO` 会把多个引擎分到两个核上。
- **结果：** 在一块板子（内核 6.1.141，rknpu 0.9.8）上用 80 个编译好的模型检查过，单核和双核都测了。
  同一个模型每次运行的输出都相同。其中 79 个模型，NPU 上的每个卷积、加法、池化和上采样
  （23,535 个算子）还用它自己的输入按浮点重算了一遍，误差与 RK3588 相当。编译器的算子测试以
  ONNX Runtime 为参照，在它上面也全部通过。两种芯片的输出不保证
  逐位相同：int8 运算在最后一位的舍入可能不同。
- **速度**，每次运行的中位耗时，NPU 950 MHz，DDR 2736 MHz，CPU 调频策略 `performance`
  （librknnrt 2.5.0，模型由 toolkit 2.3.2 转换）：

  | 毫秒 | 单核 | 双核 | librknnrt 单核 | librknnrt 双核 |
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

  两个引擎各占一个核，总吞吐比一个引擎用双核更高（YOLOv8n：每秒 177 张对 141 张）。大多数模型的耗时与
  RK3588 单核相当；CPU 上工作量大的模型是它的 1.2～1.7 倍，因为 A72 读内存的速度只有 A76 的三分之一。

- **大语言模型**（`rcdl.llm`）也能运行，用同一份模型目录，双核或单核都可以：结果与速度见
  [LLM.zh.md](LLM.zh.md#在-rk3576-上)。
- **不支持：** int4 卷积（`Conv2dDesc::int4`），以及 float32 输出（`float_output`）的 int8 卷积带偏置。

## 架构

```
model.onnx ──► scripts/rnpu (Python, offline) ──► model.rnpu ──► rcdl::npu::Model (C++) ──► Engine
               load, fold, calibrate,                           NPU segments: one submission each
               place on NPU / CPU, emit                         CPU operators: float32 kernels
```

**编译器**（`scripts/rnpu`，`python3 -m rnpu`）按以下步骤工作：

1. 固定输入形状。在 onnxruntime 里把模型跑一遍，得到每个张量的形状和类型。
2. 折叠静态形状下成为常量的部分。BatchNormalization 并入它前面的卷积，紧跟在卷积之后的
   逐通道 Mul / Add / Sub / Div 也同样并入。步长为 1、大于 5x5 的最大池化变成一串与之
   精确等价的 5x5 池化。
3. 做校准，或直接采用 QDQ 模型里的量化参数。
4. 为每个算子分配位置：
   - **在 NPU 上：**
     - 卷积，二维和一维，把激活、一次残差加法和随后的最大池化融合进去（卷积前的零值
       Pad 变成卷积自身的 padding）；
     - 卷积核等于步长的转置卷积，使用 NPU 的反卷积模式；
     - token 序列上的线性层（fp16；加 `--int8-linear` 时也可以是 int8）：与常量权重相乘
       的 MatMul 或 Gemm，连同其偏置和 ReLU 或查找表激活；
     - 两个激活之积（注意力的分数和值），每个头一个 fp16 卷积，其中一个操作数在每次运行
       时作为权重载入，两者之间的 softmax 也一样（缩放和逐 key 的掩码折叠进分数）；Q 按
       其投影的通道切片读取，每个头的值写进合并后的 token 张量；
     - 全局平均池化；
     - 最大池化和 2 倍最近邻上采样；
     - 两个张量相加，以及 fp16 下的相乘，只用 DPU 完成（在 fp16 下还包括 transformer 中
       只有一侧来自 NPU 的残差求和）；
     - token 序列按通道做的 LayerNorm（fp16），按厂商运行时的方式搭建：见
       [硬件规律](#硬件规律)；
     - 以逐元素形式导出的组归一化：统计量在 CPU 上计算，逐通道的缩放和平移（以及其后的
       激活）是一个在运行时给出权重和偏置的 depthwise 卷积；
     - 一个张量上与常数进行的任意逐元素算子链，做成其取值的一张查找表，放进它前面的卷积；
     - 加 `--int8-linear` 时，int8 模型中 transformer 的 LayerNorm、注意力头和残差流：DPU
       在 int8 和 fp16 之间转换，LayerNorm 和注意力在 int8 张量之间以 fp16 运行，残差流
       保持 fp16（每次求和都逐通道地加上 int8 分支乘以其层缩放和量化步长的结果）；
     - NPU 生成的张量之后的逐通道缩放和平移（BatchNormalization、与常量的 Mul / Add）；
     - 沿通道的拼接和拆分，作为同一个缓冲区的视图；
   - **在 CPU 上以 float32 运行：** 其余一切。
5. 写出结果，在 NPU 与 CPU 交界处插入转换。

**运行时**（`src/npu/`）执行编译结果：

- `Model` 加载文件，把每一串连续的 NPU 算子变成一个 `Program`，即一次提交。它在加载时把
  每个 CPU 算子建好一次（`cpu_ops.cc`，约 125 个 ONNX 算子），还会规划内存（见下文）。
- NPU 层（`Conv2d`、`Pool2d`、`Add`、`Upsample`）生成寄存器命令。`Program` 把这些命令
  串成一个作业，在单核或三核上运行。
- `Device` 和 `Buffer` 与驱动打交道：分配、缓存同步、提交，以及 dma-buf 的导入和导出。

NPU 张量为 int8 `[C/16][H][W][16]` 或 fp16 `[C/8][H][W][8]`。CPU 张量为 float32，行主序。

token 序列 `[..., M, K]` 在 NPU 上是 K 个通道、每个通道 M 个像素（“rows” 布局）。它与 CPU
之间的转换不需要转置，而且这样一来 `[1, M, K]` 和 `[1, K, M]` 就是同一个 NPU 张量，所以
两者之间的 Transpose 没有任何开销。

**运行期间**，CPU 的工作移到快核（A76）上，空闲的工作线程自旋而不睡眠。否则，一个先等
NPU 再执行 CPU 算子的线程，在 `schedutil` 下会以降低了的频率跑在慢核上。对于在两者之间
来回切换数百次的图，这样的代价是它运行时间的好几倍。

**fp16 经查找表：** DPU 的表存的是 int16 整数。在 fp16 下，层把这些整数当作 fp16 值写出，
因此张量以表的量化步长作为自己的缩放系数（`q`，2 的幂）：

- 读取它的卷积把缩放系数折叠进权重；
- 转到 CPU 时乘以它；
- 求和需要两个操作数单位相同，乘积的单位是两个缩放系数之积；
- 在混合了不同单位的拼接中，带缩放的成员乘以一个增益复制进去。

每层的量化步长根据样本的取值范围选择，使数值保持在 15000 步以内。`OUT_CVT_SHIFT` 不能
代替这种缩放：在 fp16 下它是整数移位，会丢掉小数部分。librknnrt 自己的 fp16 构建在这些
地方改为写出 int16 激活。

**内存**按生命周期规划：

- 生命周期互不重叠的 NPU 张量共用一个缓冲区。
- 层的常量（权重、偏置、斜率）是共享的 4 MB 缓冲区的切片，层只有在单独运行时才构建自己
  的命令链：一个模型持有几百个 NPU 缓冲区。数千个会让 NPU 的地址空间碎片化。
- CPU 的中间张量共用一块 arena（内存池）。
- 常量就留在已加载文件中它们所在的位置。
- 层只有在模型之外运行时才分配自己的缓冲区。

**Engine** 通过常规接口运行 `.rnpu`。路径以 `.rnpu` 结尾时，或者设置了 `RCDL_OPEN_NPU=1`
且 `.rknn` 旁边有 `.rnpu` 时，就会使用它：

- 输入的呈现方式与 librknnrt 相同：
  - 图像是 NHWC uint8，归一化在模型内部；
  - int8 模型的浮点输入显示为 uint8，除非它列在 `float_inputs` 里。
- 输出是 float32 NCHW。

致谢：寄存器数据库（`src/npu/registers.xml`）以及最初的卷积分块和权重打包来自 Mesa 的
rocket 驱动（MIT）。其余部分都是在硬件上实测得到的。

## 编译模型

```bash
PYTHONPATH=scripts python3 -m rnpu model.onnx model.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 --input-type u8 \
    --precision int8 --calib calib.txt --calib-method percentile \
    --sample image.jpg --ref model.npz
```

需要装有 `numpy`、`onnx`（1.23）、`onnxruntime`（1.32）和 Pillow（用于图像输入）的 Python。
可以在任何主机上运行，包括板子本身。全部选项的说明见 [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md)。

输入约定与 rknn-toolkit2 给转换后模型的约定相同，因此 `.rnpu` 可以替代对应的 `.rknn`：

- 每个 4 维输入都以 NHWC 传入。
- `--input-type` 指定 4 维输入以什么类型传入：只给一个值时作用于第一个输入（其余 4 维输入
  为 float32，按 0 / 1 归一化），或者给逗号分隔的列表，每个 4 维输入一个（`u8,u8`）。
  `--mean` / `--std` 对第一个输入做归一化，按它传入时的单位给出。
- 其他输入都按 ONNX 模型的声明传入。
- `--plain-input` 让第一个输入按 ONNX 模型的声明传入（语音模型）。

| 选项 | 含义 |
|---|---|
| `--shape` | 输入形状；每个输入重复一次。 |
| `--mean`, `--std` | 第一个输入的归一化参数，按它传入时的单位给出。 |
| `--input-type u8\|f32[,...]` | 4 维输入以什么类型传入：一个值作用于第一个输入，或每个输入一个。 |
| `--plain-input` | 第一个输入按 ONNX 模型的声明传入。 |
| `--plain-inputs` | 每个输入都按 ONNX 模型的声明传入：用于 4 维的状态或缓存张量（解码器的 key 和 value、流式编码器的缓存），而不是图像。 |
| `--fix-input NAME=V[,V...]` | 把一个输入固定为常量值并折叠进模型：用于必须等于模型编译时所用填充尺寸的长度输入（SenseVoice 的 `x_length`，它的掩码 `Range(0, length)` 的形状取自这个输入）。 |
| `--inputs T1,T2,...`, `--outputs T1,...` | 只编译模型中这些张量之间的部分，相当于 rknn-toolkit2 的 `load_onnx(inputs=, outputs=)`：模型计算出的张量变成输入（形状由 `--shape` 给出），只为被切掉部分提供输入的部分被去掉。用于以噪声输入代替 `RandomNormalLike`，或在 TopK 之前截断的头部。 |
| `--precision int8\|fp16\|cpu` | 重算子如何运行。`cpu` 把一切放在 CPU 上，作为另外两种的参照。 |
| `--calib list.txt` | 校准图像，每行一个路径。`--calib-count N` 使用前 N 个（默认 100）。一行可以为每个输入各写一个文件（一张图像和一个 `.npy`），与 rknn-toolkit2 的数据集列表一样；一行中没有给出的输入用随机值。 |
| `--calib-method minmax\|percentile\|mse` | 如何设定激活范围（见[量化](#量化)）。 |
| `--equalize` | 对 Conv → Conv 结构做跨层均衡，两者之间可以有 ReLU 或 LeakyReLU，也可以什么都没有。 |
| `--bias-correct N` | 用 N 个校准输入做经验偏置校正。 |
| `--sensitivity N` | 打印哪些 NPU 算子造成的精度损失最大。 |
| `--float-outputs` | int8：生成输出的那些卷积在 CPU 上以 float32 运行。 |
| `--cpu-attention` | fp16：两个激活之积留在 CPU 上。 |
| `--legal 0\|1\|all` | fp16：NPU 没有对应单元的算子，用它已有的单元改写：0 不改写，1（默认）只改写这样更快的，`all` 改写所有能改写的。 |
| `--pc-outputs` | int8：只有 CPU 读取的卷积，量化步长和零点按通道给出。 |
| `--int8-linear` | int8：transformer 也在 NPU 上运行：线性层用 int8，LayerNorm、注意力和残差流用 fp16（默认情况下，int8 模型的 transformer 留在 CPU 上）。 |
| `--npu-until TENSOR` | NPU 负责图中直到生成 TENSOR 的那个节点为止的部分；它之后的每个节点（按图中顺序）都在 CPU 上运行。适用于开头是几个大卷积、其余是许多小算子的模型，那些小算子会把 NPU 的工作切成很多段：一个流式唤醒词模型（zipformer）从 94 个 NPU 段、9.2 ms 变成 1 个段、4.7 ms。 |
| `--gate-step-max STEP` | fp16：对于 x·g(x) 形式的激活（GELU、SiLU、Mish、HardSwish），如果它的查找表输出的量化步长会比 STEP 更粗，就改为计算 x 乘以它的门控值（g 取自量化步长为 2^-13 的查找表，乘积在 DPU 上计算）。查找表会把插值得到的输出截断为整数步，在输出达到几百时就形成偏差。每个激活多两次运算：MobileSAM 的 TinyViT 编码器在 STEP 为 2^-8 时，相对浮点模型的余弦 0.99888 → 0.99991，166 → 197 ms。 |
| `--lut-once` | fp16：每次运行只加载一次查找表：输出较小的 hard sigmoid（squeeze-and-excitation 的门控）精确地实现为 EW 阶段与 1 取最小值，每个 hard swish 都只用一种表步长，即样本所需的最粗步长。PP-OCR 的方向分类器：125 → 103 个任务，0.90 → 0.86 ms。不是默认选项：在其他构建中，更粗的步长会让余弦最多损失 2e-4。 |
| `--fp16-ops N` | int8 混合精度：浮点副本能换回最多精度的 N 个卷积（即 `--sensitivity` 打印的留一法排名），在其 int8 输入和输出之间以 fp16 计算，权重不量化，偏置保持 `--bias-correct` 之前的值。仅限普通卷积和 depthwise 卷积（不能带融合的加数、PReLU 或查找表激活；不能是拼接中的视图）。如果模型的误差出在激活上，而不是少数几层的权重上，它的作用不大：PP-OCRv5 的检测器，在合成页面上 CER 19.8 % → 19.7 %。 |
| `--int8-se16` | int8：把 squeeze-and-excitation 块（在特征图上求均值、两个 1x1 卷积、hard sigmoid、x × gate）作为 NPU 上的一个 fp16 步骤，只在末尾量化一次，而不是把它的均值和乘积放在 CPU 上。PP-OCRv6 的检测器在一个 NPU 段内跑完，55.6 → 52.8 ms；在 120 张已知文字的合成页面上，它的 F1 和字符错误率与默认构建一样好。 |
| `--int8-gates` | int8：squeeze-and-excitation 中与门控值的乘积放在 NPU 上（转成 fp16 再转回，多一次舍入），而不是在 CPU 上。特征图大时更快：PP-OCRv4 的检测器 20.7 → 19.5 ms；它的掩码与默认构建在 99.9 % 的像素上一致。不适用于小特征图：在那里省得很少，多出的舍入反而有代价（PP-OCR 的 int8 方向分类器余弦 0.996 → 0.970）。 |
| `--bgr` | 模型以 BGR 为输入：校准图像和样本图像按 BGR 加载。 |
| `--no-s2d` | k ≥ 5、步长为 2 的第一个卷积保持原样，不改成 space-to-depth 拷贝加步长为 1 的卷积（步长大于 7 的第一个卷积，即 patch embedding，无论如何都会改写）。 |
| `--sample` | 用来运行浮点模型的输入，`.npz`（`in0`, `in1`, ...）；第一个输入是 1、3 或 4 通道 NHWC 图像的模型也可以给图像或 `.npy`（其他模型给这两种会被换成随机输入）。 |
| `--ref` | 保存样本输入和输出的位置，用于检查。 |

`--sample` 要给应用实际会输入的数据。取值范围很重要：在 fp16 下，任何被样本推到超过
fp16 范围一半的张量都会留在 CPU 上。

## 量化

int8 使用逐通道对称量化的权重和逐张量非对称量化的 uint8 激活，这正是 NPU 的计算方式。
编译器提供以下工具，大致按代价从低到高排列：

- **与真实输入相似的校准数据。** 驾驶模型应当看到它自己的场景，文本行分类器应当看到文本
  行，人体和人脸模型应当看到人。这一个选择往往比方法本身更重要。
- **`--calib-method`** 设定激活范围：
  - `minmax` 取见到的极值；
  - `percentile` 把每个范围截断在 0.001 % 和 99.999 % 分位点；
  - `mse` 在每个张量的直方图上搜索 uint8 量化误差最小的范围。
- **`--equalize`** 平衡 Conv → Conv 结构（两者之间有 ReLU 或 LeakyReLU，或者什么都没有）中的各通道。结果在浮点下是
  精确的，它能让通道之间相差百倍的 depthwise 层共用一个 int8 量化步长。
- **`--bias-correct N`** 的工作方式如下：
  1. 在 onnxruntime 中模拟规划好的 int8 网络。NPU 以 int8 存放的每个张量都用它的缩放
     系数和零点做伪量化，每个 NPU 卷积都使用与运行时相同的 int8 权重。
  2. 测出每个卷积逐通道的平均输出误差，并从偏置中减去。
  3. 逐层进行：每个卷积深度一遍，每一遍测量时，前面的层都已经校正过。
- **`--sensitivity N`** 按“只让该算子保持浮点时，输出相对浮点模型的余弦提升多少”给 NPU
  算子排名，可以看出在哪里提高精度最划算。

板上实测，相对浮点模型，int8 构建的余弦如下。同样模型的 librknnrt 构建得分更低。

| 模型 | 配方 | 余弦 | librknnrt |
|---|---|---|---|
| PP-OCRv5 检测 | `--equalize --calib-method mse --bias-correct 8` | 0.980 | 0.905 |
| PP-OCRv5 检测 | `--equalize --calib-method percentile` | 0.934 | 0.905 |
| RetinaFace | `--equalize --calib-method mse --bias-correct 8`，用 COCO 中有人的图像校准 | 0.989 | 0.987 |

方法是否有帮助取决于模型：OSNet 用普通的 min / max 效果最好。每种配方都要用 `rnpu.check`
检查。

## 运行与检查

```bash
# Through the Engine (Python or C++), anywhere an .rknn is accepted:
RCDL_OPEN_NPU=1 python3 my_app.py          # uses model.rnpu beside model.rknn
python3 -c "import rcdl; e = rcdl.Engine('model.rnpu')"

# On .npy inputs, with the operator summary and per-step profile:
./build/npu_run model.rnpu input.npy --repeat 20 --profile [--core 3]

# Against onnxruntime on the --ref sample (cosine and max error per output):
PYTHONPATH=scripts python3 -m rnpu.check model.rnpu model.npz --repeat 5
```

`npu_run` 会打印：

- 放置情况：NPU 算子和段，以及按类型统计的 CPU 节点；
- 张量占用多少 NPU 内存和 CPU 内存；
- 墙钟时间，以及其中 NPU 所占的份额。

## 调试

| 变量 | 作用 |
|---|---|
| `RCDL_NPU_ONE_BY_ONE=1` | 每个 NPU 算子单独一次提交。这样一旦卡死，就能知道是哪个算子。 |
| `RCDL_NPU_DUMP=dir` | 把运行中的每个张量写成 float32 `.npy`，NPU 张量先反量化。与 `RCDL_NPU_NO_REUSE=1` 一起用，这样在转储之前没有张量的内存会被复用。手动调用 `dumpTensors()` 时，请在写入下一次输入前完成转储。运行时可能用当前输入重建已融合的转置结果。 |
| `RCDL_NPU_NO_REUSE=1` | 每个张量都有自己独立的内存。 |
| `RCDL_NPU_POISON=1` | 每次运行前用 NaN 填满 CPU arena。它会指出第一个读取了从未写入过的内存的算子，或第一个从不含 NaN 的输入算出 NaN 的算子。设为 `=warn` 时只报告并继续运行。 |
| `RCDL_NPU_LEAKY_LUT=1` | int8 LeakyReLU 改走查找表而不是 BN 阶段，用于对比。 |
| `RCDL_NPU_SPIN=0` | 运行期间空闲的工作线程睡眠而不是自旋。功耗更低，在 `schedutil` 下运行更慢。 |
| `RCDL_NPU_BIG_CORES=0` | 不把 CPU 工作固定在快核上。 |
| `RCDL_NPU_UCLAMP=N` | 运行期间请求调度器保证最低利用率 N（0-1024）。默认关闭，因为实测没有更好。 |

`python3 -m rnpu.trace model.onnx dumpdir model.npz [compile flags] [--all]` 把每个转储出来
的张量与 onnxruntime 对比，打印余弦在哪里下降。如果模型编译时用了 `--equalize`，这里也要
传：均衡会重新缩放中间通道，只有均衡后的浮点图才能与它们对上。

超时的作业（“submit ... failed: Connection timed out”）会泄漏驱动的 IOVA 空间。出现几次
之后分配就开始失败，然后板子就需要重启。

## 硬件规律

以下内容都是在 RK3588 上实测的，每一条都有对应的 probe 用例（见[测试](#测试)）。

**提交与 DMA**

- **不用 ping-pong 提交。** 在 ping-pong 模式下，命令处理器会预取下一个任务。而加载查找表
  会直接写表本身，因此会在仍在使用该表的层底下改写它。
- **特征 DMA。** 它以四行为一组读取，组内连续：`LINE_STRIDE` 是从一组到下一组的跨度。
  任何其他布局都需要 `GROUP_LINE_OFF`，它让跨度变成逐行的。
- **任务的输入地址按 16 字节对齐。** 如果图像的行不是整数个 16 字节单元（518 个 RGB 像素，
  1554 字节），行任务只能从彼此相隔 16 / gcd(行字节数, 16) 的整数倍的行开始（518 时为 8）；
  从其他任何行开始，任务读到的行都会错位。

**卷积缓冲区**

- **一行输入最多容纳 2048 个 64 字节的条目**（fp16 的 1x1 卷积，1024 通道、宽 80，需要
  2560 个）。更宽的行按列带运行，每个列带都要分别设置输出和加数的行 notch。
- **`FEATURE_GRAINS` 是缓冲区中输入行的环。** 它必须能容纳任务的行加上卷积核的行。Mesa 的
  取值 52 会损坏较高任务的前几行输出，而且每次运行坏得都不一样。
- **流式加载的权重**需要能放下两组卷积核的空间。它们不能在三个核之间共享。
- **Depthwise** 以 64 字节为一组读取通道，最后一组补齐到四分之一、一半或整组。带融合加法
  的 depthwise 会卡死。

- **反卷积**（转置卷积，kernel == stride s）：设置 `CONV_CON1.DECONV`，并令
  `CONV_CON3.DECONV_X/Y_STRIDE` = s − 1，卷积步长为 1。`DATA_SIZE0` 是任务的输入行数，
  `DATA_SIZE2/3` 和 DPU 取输出的行数（s 倍），`PAD_CON0` 的上边和左边为 k − 1。权重是对
  插零后的输入做卷积所用的权重：ConvTranspose 的输入和输出通道互换，卷积核旋转 180°。
  输入第 i 行产生输出的 [s·i, s·i + s) 行，所以任务由若干完整的输入行组成。另外，宽和高
  寄存器只有 11 位：最大 2047。在单行上（`DECONV_Y_STRIDE` 为 0，1 x k 的卷积核），卷积核
  可以超过步长，左右 padding 为 k − 1 − p（p 是 ConvTranspose 的 padding）：卷积核 4、
  步长 2、padding 1 的 ConvTranspose1d 可以原样运行。只沿列方向（`DECONV_X_STRIDE` 为 0，
  k x 1 的卷积核）同样可行。奇数个输出通道的结果是错的（3 和 7 都错；4 到 24 的偶数都精确）：
  `Conv2d` 会补一个零通道。DECONV 的开销相当于在输出上做卷积：k x k 的卷积核对每个输出像素
  要取每个输入通道的 k² 个抽头，所以 pixel shuffle 拆成沿行的 1 x k 和沿列的 k x 1 来运行
  （编译器中的 `pixel_shuffle`），k = 4 时耗时是二维版本的 1/8。

- **寄存器组。** CNA 和 DPU 的寄存器分为两组，在任务之间交替使用（ping-pong）：厂商运行时
  只写了一部分寄存器的任务，其余部分继承自前两个任务，而不是前一个。RCDL 为每个任务写全部
  寄存器。

**运算**

- **精度编码**（CNA `CONV_CON1`、DPU `DATA_FORMAT`、RDMA `FEATURE_MODE_CFG`）：0 int8，
  1 int16，2 fp16，3 bf16。一个阶段的 16 位操作数（`BS_MUL_CFG`）采用该阶段的处理精度：
  −0.5 在 bf16 中是 0xbf00，在 fp16 中是 0xb800；ALU 操作数（`BS_ALU_CFG`）是 fp32。
- **LayerNorm**（厂商运行时的 fp16 做法，用 RCDL 自己的层重新搭建）：负均值由一个 K → 16
  卷积求得，x − mean 由一个 16 → K 的广播卷积在 EW 阶段加上 x 得到；平方以 bf16 写出（fp16
  超过 65504 会溢出），平方和由一个 bf16 卷积求得；然后不用查找表计算 1/√v：把 v 的 bf16
  位模式当作 int16 读入，在 BS 和 BN 阶段计算 `0x5f37 − (i >> 1)`（快速平方根倒数；误差
  4%），再只用 DPU 做两步牛顿迭代 y·(1.5 − 0.5·v·y²) 来细化。最后一个广播卷积在 EW 阶段
  乘以 x − mean。一个 atom 的每个通道都必须存有这个和：值为 0 的填充通道会变成 0x5f37
  （10¹⁹），再变成无穷大，而无穷大乘以零权重得到 NaN。如果样本表明平方能放进 fp16（|x| 小于
  100），平方、它们的均值和两步牛顿迭代就改为都留在 fp16 中（常数 0x59ba），均值乘以 4^k
  后求取，使小方差不落入 fp16 的次正规数范围：bf16 的 8 位尾数会让每个 1/√v 损失 0.1%。

- **Softmax**（沿通道）：`DATA_CUBE_HEIGHT.MINMAX_CTL` = 7 并采用 fp16 处理，`OFFSET_PEND`
  = 0xfbff（−65504，初始值），各 surface 写到同一个位置，`FEATURE_MODE` 设为 NONALIGN 且
  SURF_LEN = ⌈W/8⌉，这样得到每个像素在其全部通道上的最大值，每个像素一个 fp16 值，紧密
  排列。一个任务最多处理 128 个像素（再多会卡死），且从 16 字节对齐的地址开始写。卷积把这些
  紧密排列的值当作单元素像素读入（`CONV_CON1` NONALIGN_DMA、GROUP_LINE_OFF、ARGB_IN 8）来
  广播它们；1/z 用 `0x7800 − bits(z)` 加三步牛顿迭代求得。在 int16 下，求最大值时比较的是
  fp16 的位模式，对负数是错的。

- **只用 DPU 做 int8 ↔ fp16 转换**（厂商运行时在其 int8 LayerNorm 前后所做的转换）：
  - int8 → fp16：`DATA_FORMAT` 0x40000000（int8 输入和处理，fp16 输出），RDMA 模式
    0x7801，`BS_OW_CFG` 0x126，`SURFACE_ADD` 为平面的两倍（每个 16 通道的输入 surface
    变成两个 8 通道的输出 surface）。它写出的是存储的整数。处理是整数运算：BS ALU 能精确
    地加上一个 int32 操作数（`+ 128 − zp` 得到 q − zp），但它的乘法器超过 17 位会饱和，
    而对 int8 输入做 fp16 处理得到的是垃圾值。
  - fp16 → int8：`DATA_FORMAT` 0x08000002，`FEATURE_MODE` 0x800001e5（COMB_USE），RDMA
    模式 0x17b49。MRDMA 读每个偶数 fp16 surface，ERDMA 读奇数的那个，即再往后一个 surface
    （`EW_BASE` 往后一个平面，`EW_SURF_STRIDE` 为两个平面，两者的 `SURF_NOTCH` 都再多一个
    平面）。BS 乘以 1/s，BN 加上 zp − 128（fp32 操作数）。结果与精确舍入相差不超过一个量化
    步长（0.3% 差一步）。
  - `BS_OW_CFG` 设为 0x2 或用任何其他 RDMA 模式时，两种转换都会卡死。
- **转置模式**（`DPU_FEATURE_MODE_CFG.TP_EN`，厂商运行时在注意力之前用来拆分头，int16
  处理，`BS_OW_CFG` 0x7fe，`WDMA_SIZE_0.TP_PRECISION`）：DPU 把每个 surface 的 W x H 个
  16 字节 atom 转置写出，atom (w, h) 位于 w·H + h。它以整个 atom 为单位搬移（8 个 fp16
  值），所以能把 K 排布成卷积的权重，却排不了 V，因为 V 需要在 atom 内部转置其值。尚未使用。
- **来自内存的逐通道乘数：** BN 在 `BN_MUL_SRC` 下以 `NRDMA_CFG` DATA_USE 4 从
  `BN_BASE_ADDR` 为每个通道读取一个 fp16 值（fp16 PReLU 的斜率也是这样读的）。DATA_USE 1、
  2 和 3 会卡死。

- **舍入**在每个阶段都不同：
  - BS 阶段的乘法器：半值向上舍入；
  - 输出转换器和加数转换器：半值舍入到偶数；
  - 查找表插值：向下舍入；
  - BN 阶段的 PReLU：半值向上舍入；
  - BS 阶段的逐通道乘法：舍入到最近，恰为一半时取偶数（2832 · 2560 / 2^14 = 442.5 得到
    442）。
- **int8 LeakyReLU** 在 BN 阶段的 PReLU 模式下运行：操作数为 round(α·2^14)，
  `DATA_FORMAT.BN_MUL_SHIFT_VALUE_NEG` = 14。结果精确。每个通道一个斜率时也一样，乘数以
  int16 从内存读取（`BN_MUL_SRC`，NRDMA DATA_USE 4），对 [0, 1) 内的斜率是精确的。负斜率会
  饱和，大于 1 的斜率偶尔会差一个量化步长。
- **斜率可在 [-2, 2) 内任取的 int8 PReLU**（厂商运行时的 Real-ESRGAN，从它的 trace 中读出：
  同样是 int16 的 round(α·2^14) 斜率，BN 移位为 0）。BS 阶段的移位按符号区分：值 ≥ 0 时用
  `BS_MUL_CFG` 的移位，负值时用 `DATA_FORMAT.BS_MUL_SHIFT_VALUE_NEG`。后者比前者多 14 时，
  负值到达 BN 时已经去掉了斜率的 2^14，BN 的乘积就不再需要移位。于是 BS 的逐通道乘数把累加器
  放大到每个输出量化步长 2^L 个单位，再由输出转换器去掉 2^L（缩放 2^14，移位 L + 14）。L 在
  乘数的 15 位和 PReLU 之前那个值的 int32 表示（按其校准范围的两倍计）所允许的范围内取最大，
  且至少为 15。这样负值被 2^14 截断，代价至多为 |α|·2^(14 − L) 个量化步长。与这个模型对比
  逐位相同：BS 舍入到最近（恰为一半时取偶数），输出转换器半值舍入到偶数。
- **单输入通道**（int8）：卷积按两个通道运行，第二个通道的权重为零点。单通道张量同样会占满
  它的 16 通道 atom，所以第二个通道读到的是该 atom 的填充值乘以零（行打包关闭：否则它会用
  那一个通道来构建权重）。
- **逐输出行和逐输出列的因子**（`Conv2dDesc::row_scale` / `col_scale`；用于不计入窗口所
  覆盖 padding 的平均池化、双线性滤波器的边缘）。每个任务从自己的地址读取 BS 操作数，所以
  因子相同的每个区域各用一个任务，读取自己的逐通道乘数，因子就包含在其中；输出转换器按最大的
  因子来定。列区域就是列带。覆盖整个输入宽度、但写出的输出列更少的任务，像列带一样需要 DPU
  的 notch（行尾留给其他任务的那些列）。
- **逐通道乘数只有 16 位。** 每个通道的缩放系数保持在最大值的 1/1024 或以上。

**池化**

- **池化单元。** out_w x k 超过约 80 的步长 1 池化会被拆成列任务。13x13 的池化会卡死。
- **融合池化。** DPU 不写内存（`OUTPUT_MODE` 1），但它的目标地址仍必须有效。

**三核**

- 核 0 可以为三个核取权重（`CONV_CON2` 0x20）或取输入（0x50）。
- 共享任务起屏障作用：每个核需要相同数量的共享任务，共享的数据也要相同。

**RK3576**

各硬件单元与 RK3588 相同，寄存器布局有一部分不同。以下是在 RK3576 上实测的差别：

- **两个核共用一块 1 MB 的卷积缓冲。** 核 0 用 bank 0 到 6（每个 64 KB），核 1 用 7 到 13：窗口写在
  0x1018、0x1038、0x103c 和 0x1040 里，任务用错窗口会破坏另一个核正在算的东西。这 7 个 bank 中，
  一组卷积核的权重放得进一个 bank 时，数据用 5 个，否则用 4 个。一行数据可以占满 5 个 bank。
- **权重总是边读边算**，一次一组卷积核（fp16 16 个，int8 32 个）。一组超过 3 个 bank 时分成两半，
  每个任务只写一个输出 surface，权重也按半组排布。
- **`S_POINTER` 要写 0x30**，用于不带 ping-pong 提交的作业里的每个任务。写成 0xe 时，一个任务的最后
  几个像素有时会用下一个任务的参数算出来。
- **按列分段时的加数：** 0x507c 是它两行之间跳过的像素数；它的 surface notch（0x504c、0x506c）
  还要再加一次跳过的列数。
- **只处理一部分行的 DPU 任务：** 0x40b8 是输出的 surface 步长减去这个任务写出的像素数。留 0 时
  两个核会互相覆盖。
- **没有跨 surface 取最大值的功能。** 改在 EW 阶段比较：先一块一块比，再把这一块对半比，最后一个
  surface 的 8 个通道用三个交换通道的 1x1 卷积比出来。末尾不满 8 个通道时，多出来的位置是 0：要先压到最小值，
  否则所有通道都为负的像素会得到 0。
- **int8 → fp16 转换**每个任务写两个 surface，`BS_OW_CFG` 为 0x21111。按一个 surface 设置时，
  24 通道的张量会卡死。
- **图像行**按 16 像素为单位读取，不满的会先复制到补齐的行里。
- **双核可以合成一个作业。** 一个像素的 1x1 卷积，置 0x1014 的第 28 位、0x1038 的第 30 和 31 位、
  启动字的第 24 位，就是一道栅栏：两个核都到了才会继续。两个核的任务首尾相接，每一步之前放一道栅栏。
- **DPU 会把末尾多出来的通道写成 0**，前提是 0x402c（和 0x4030）写实际通道数。写成补齐后的通道数时，
  1 / 0 会留在里面，后面的卷积只要读到 NaN，不管权重是不是 0，输出全为 0。
- **int8 累加值直接输出 float32**（`float_output`）：精度码 5 写在 0x4010 的第 29–31 位（厂商的 int32 是 4），
  `BS_OW_CFG` 为 0x27777，0x40b8 按 8 个 surface 算步长。BS 级要关掉，任务里也不带 DPU 的 RDMA：在那里读偏置，
  任务就永远不结束。输出通道不是 32 的整数倍时同样不结束，所以最后一组要补满；一组卷积核必须放得进
  3 个 bank（1x1 卷积最多 6144 个输入通道）。
- **逐元素运算**的编号与 RK3588 相同，只有 |a|（5）例外，这里用 max(−a, a) 代替。

## 扩展后端

**添加 CPU 算子：**

1. 在编译器中，于 `cpu_node()`（`scripts/rnpu/lower.py`）里把 ONNX 节点映射为解析后的属性。
2. 在运行时中，在 `src/npu/cpu_ops.cc` 里添加一个 `build*` 函数，并在 `build()` 中分派到它。
3. 核函数：
   - 通过 `Tensor::ptr()` 读写；
   - 输出的每个元素都要写，因为 arena 里留着其他张量的旧值；
   - 用 `parallelFor` 拆分重循环。
4. 用 `--precision cpu` 和 `rnpu.check` 检查算子（预期余弦 1.000000），再用
   `RCDL_NPU_POISON=1` 检查。

**添加 NPU 算子或新的层配置：**

1. 先在 probe 中复现该配置：int8 用 `examples/npu_conv_probe`，fp16 用 `npu_f16_probe`，
   池化和链用 `npu_layer_probe`。probe 把每个输出与这套运算的 CPU 模型对比，并运行两次，以
   发现不确定性。在单核和三核上都要运行。
2. 如果 librknnrt 也运行同样的层，就把它的寄存器流与你的对比。用 `LD_PRELOAD` shim 跟踪它的
   提交，再用 `scripts/npu_regcmd_decode.py` 解码。
3. 在 `npu.plan()`（`scripts/rnpu/npu.py`）中添加放置规则，在 emitter 中添加节点的属性，在
   `src/npu/model.cc` 中添加它的解析和绑定。

## 测试

在板上编译好 RCDL 之后：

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

如果某个板上测试依赖某个 librknnrt 构建的量化噪声，或依赖 librknnrt 的某个限制，测试会写明
对任何忠实还原模型的构建都成立的结论。`tests/board_models.open_backend()` 可以判断一个模型
路径会在哪个后端上运行。

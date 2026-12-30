# NPU 编译器与量化器（scripts/rnpu）

[English](NPU_COMPILER.md)

RCDL 用 `scripts/rnpu` 为自己的 NPU 栈编译模型。它是一个用 Python 写的编译器兼量化器：
读入 ONNX 模型，输出一个 `.rnpu` 文件。文件里是一张图，每个节点要么跑在 RK3588 的
NPU 上（int8 或 fp16），要么以 float32 跑在 CPU 上，两者之间的数据转换也已经安排好。
加载并运行 `.rnpu` 的运行时见 [NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)，其下的内核驱动见
[NPU_DRIVER.zh.md](NPU_DRIVER.zh.md)，整体设计与硬件要点见 [OPEN_NPU.zh.md](OPEN_NPU.zh.md)。

本文是编译自己模型时用的参考手册，内容包括：编译器做了什么，每个选项和环境变量，
量化的原理，怎样检查一个构建，哪些算子能上 NPU，以及构建太慢或结果不对时怎么办。

- [概述](#概述)
- [环境要求](#环境要求)
- [快速上手](#快速上手)
- [编译流程](#编译流程)
- [输入约定](#输入约定)
- [命令行选项](#命令行选项)
- [环境变量](#环境变量)
- [量化详解](#量化详解)
- [fp16 构建](#fp16-构建)
- [算子覆盖](#算子覆盖)
- [验证](#验证)
- [完整示例](#完整示例)
- [故障排查](#故障排查)
- [.rnpu 文件](#rnpu-文件)

## 概述

```
model.onnx ──► scripts/rnpu (Python) ──► model.rnpu ──► rcdl::npu::Model / rcdl.Engine
               shapes, folding,                          NPU segments: one submission each
               calibration, placement                    CPU operators: float32 kernels
```

- **输入**：一个 ONNX 模型（浮点模型，或已由 onnxruntime 量化成 QDQ 形式的模型）。
  所有形状在编译时固定。
- **输出**：一个 `.rnpu` 文件。其中包括：静态形状；权重和量化参数都已确定的 NPU 算子；
  属性已解析好的 CPU 算子；以及张量在 NPU 与 CPU 之间往来处的转换。运行时不做任何
  形状推导。
- **精度**（`--precision`）：
  - `int8`：NPU 使用逐通道 int8 权重和逐张量 uint8 激活，量化参数来自对你的图片做的
    校准，或直接取自 QDQ 模型；
  - `fp16`：NPU 走它的浮点通路，不需要校准；
  - `cpu`（默认）：所有节点都以 float32 跑在 CPU 上，作为另外两种的对照基准。

  无论哪种模式，NPU 跑不了的部分都留在 CPU 上以 float32 计算。
- **放置**逐节点决定。按图顺序连续的一串 NPU 节点在加载时合成一次 NPU 提交，称为一个
  *段*（segment）。两个 NPU 节点之间的每个 CPU 节点都会结束一个段。段越少、越长，
  速度越快。

编译器各模块：

| 文件 | 作用 |
|---|---|
| `__main__.py` | 命令行、输入约定、按图顺序输出 NPU 与 CPU 节点 |
| `ir.py` | 图结构；加载、裁剪、onnxruntime 运行、常量折叠与图改写、跨层均衡 |
| `legal.py` | fp16 合法化：把 NPU 没有对应硬件单元的算子改写成它有的单元 |
| `npu.py` | 规划器（`plan()`）：哪些节点成为 NPU 算子；NPU 属性与权重量化 |
| `lower.py` | 输出器，以及 CPU 节点的属性 |
| `calib.py` | 校准范围、剥离 QDQ、uint8 步长与零点 |
| `quant.py` | MSE 范围、伪量化仿真、偏置校正、敏感度分析 |
| `mpack.py` | `.rnpu` 容器格式 |
| `check.py`、`trace.py`、`opcheck.py` | 验证工具 |

## 环境要求

- Python 3，装有 `numpy`、`onnx` 和 `onnxruntime`。[OPEN_NPU.zh.md](OPEN_NPU.zh.md) 给出的
  在用版本是 onnx 1.23 和 onnxruntime 1.32。
- `Pillow`：只有 `--calib` 或 `--sample` 用到图片文件时才需要（编译器用 `PIL.Image`
  读图）。
- 不需要瑞芯微的任何组件。编译器只在 CPU 上跑 onnxruntime，不碰 NPU，所以任何装了
  Python 的机器都能运行，板子本身也可以。生成的 `.rnpu` 文件与生成它的机器无关。

```bash
pip install numpy "onnx<1.24" onnxruntime pillow
```

检查构建（`rnpu.check`）则必须在板子上做：它通过 `build/npu_run` 运行模型，这个程序
随板子上的 RCDL 构建一起生成。

编译器是 `scripts/` 下的一个 Python 包。在仓库根目录下、把 `scripts` 加进路径后运行：

```bash
PYTHONPATH=scripts python -m rnpu MODEL.onnx OUT.rnpu [options]
```

用 `python3` 也一样。`python -m rnpu --help` 会列出全部选项。

## 快速上手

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

之后像加载其他模型一样使用：Python 中用 `rcdl.Engine("model.rnpu")`，或者用 C++ 的
`Engine`（见 [NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)）。

不给 `--precision` 时，模型只会编译成纯 CPU 版本。要用 NPU，请传 `int8` 或 `fp16`。

## 编译流程

### 1. 加载并固定形状（`ir.load`、`ir.cut`）

- 读入 ONNX 文件。ONNX 标准中以其他算子定义的“函数型”算子，如果规划器和 CPU 内核都
  不认识它的名字，就展开成它的定义。这类算子包括 `Attention`、`GroupNormalization`、
  `RMSNormalization`、`RotaryEmbedding`、有多个输出的 `LayerNormalization`、`Range`、
  `Swish`，以及各种窗函数和损失函数等。
- 整数算子 `ConvInteger`、`MatMulInteger`、`QLinearConv`、`QLinearMatMul` 改写成它们
  所代表的“反量化 + 浮点算子”。
- 每个输入的静态形状取自 `--shape`。文件中是符号或未知的维度，在没给 `--shape` 时取 1。
- `--inputs` / `--outputs` 裁剪计算图，`--fix-input` 把输入变成常量。
- 控制流（带子图属性的 `If`、`Loop`、`Scan`）会让编译器直接报错退出。

### 2. 探测（`ir.probe`）

在样本（或随机输入）上用 onnxruntime 把模型跑一遍，得到每个张量的形状和类型。统计量
在图内计算，只有这些数字离开 onnxruntime，因此激活一次装不进内存的模型也能编译。
onnxruntime 没有某个算子的内核时，编译器退回到 ONNX 自带的参考求值器，慢但完整。

### 3. 简化（`ir.simplify`）

- 后端未实现的属性会让编译器报错退出：训练模式的 BatchNormalization、带抗锯齿的
  Resize，以及带 `clip`、`activation_alpha`/`activation_beta` 或（LSTM 的）
  `input_forget` 的 LSTM、GRU、RNN。
- 以输出形状给定的 ConvTranspose 改成显式 pads。
- 常量折叠到不动点为止。折叠对象包括：形状固定后的 `Shape`、`Size` 及其下游的一切，
  `Identity`、`Dropout`，以及乘 1、加 0。
- 什么都不填充的 Pad 被删除。
- BatchNormalization 并入它前面的 Conv 或 ConvTranspose。Conv 之后的逐通道
  Mul、Add、Sub、Div，以及 Conv 之前的零值常量 Pad，也同样并进去。
- 步长为 1、尺寸不变（"same"）且大于 5x5 的 MaxPool，改写成一串不超过 5x5 的池化，
  结果完全相同（NPU 的池化单元遇到 13x13 会挂死）。

`--ref` 用的浮点参考输出就在这一步之后、在简化后的浮点图上计算。

### 4. 按精度做的改写

改写后的图计算结果完全相同。

- **fp16：**
  - token 上的 Reshape → Gemm → Reshape 还原成作用在 token 上的线性层
    （`gemm_on_tokens`）。
  - CPU 运行的大型常量 Gemm，或只对少量行做的常量权重 MatMul，改为以 fp16 读权重
    （`RNPU_W16`）。
  - token 序列上 K ≥ 1536 行的常量权重 MatMul，拆成每组 512 个输入列、结果相加的
    几个 MatMul（`split_wide_linear`），这样每组权重能留在卷积缓冲区里。
- **int8：**
  - YOLOv5 的 Focus（两个方向各隔一取样的 Slice 加 Concat，后接卷积）合并成一个
    步长为 2 的卷积（`focus_conv`）。
  - 给了 `--int8-linear` 时，YOLO11 / YOLO26 的 PSA 注意力会重排 Q、K、V 的通道，
    让规划器能接手（`psa_attention`）。

### 5. 数值范围

- **int8**：激活范围来自 QDQ 模型的节点，或来自在 `--calib` 上的校准（给了
  `--equalize` 时，先均衡再校准）。见[量化详解](#量化详解)。
- **fp16**：每个张量在样本上的最大绝对值，决定哪些张量留在 CPU 上，以及每个查找表
  输出的步长。见 [fp16 构建](#fp16-构建)。

### 6. 形式降级与合法化

- 展开写法的激活函数识别为单个节点。包括 HardSwish（`x * HardSigmoid(x)`、
  `x * Clip(x + 3, 0, 6) / 6`）、GELU（erf 形式和 tanh 形式）、Mish、HardSigmoid，
  以及 opset 17 以下导出的 LayerNorm。
- 块大小为 2、4、8 的 `DepthToSpace` 改写成两个单轴转置卷积。
- 窗口铺满特征图、步长超过 7 的 AveragePool 拆成两个池化。
- **int8：**
  - 半像素、整数偶数倍的线性 Resize 改写成 NPU 卷积（`RNPU_BILINEAR`）；
  - PP-LiteSeg 的融合模块改写成 NPU 算子（`RNPU_FUSION`）。
- **fp16：**
  - 对逐元素独立处理的算子，2 到 8 的 batch 展开成多个 batch 1；
  - 步长超过 7 的 ViT patch embedding，先在 CPU 上切成 patch，再由 NPU 上的 1x1 卷积
    计算；
  - 然后由 `legal.py` 改写 NPU 没有对应单元的算子（见[合法化](#合法化)）。

### 7. 规划（`npu.plan`）

规划器多次遍历计算图，逐个节点决定是否成为 NPU 算子：

1. 卷积，以及以卷积方式运行的算子，连同其后的激活一起取走。后者包括 ConvTranspose、
   AveragePool、单个向量的 Gemm 或 MatMul、全局平均池化。
2. 组归一化、LayerNorm、token 序列上的线性层和注意力（fp16，或带 `--int8-linear` 的
   int8）。
3. NPU 张量之后的逐元素算子；int8 下还有并入“最后完成的那个卷积”的残差 Add。
4. 最大池化、加法、上采样、沿通道的拼接 / 拆分 / 切片、沿通道求和，以及不需要真正搬数
   的转置和 reshape。
5. fp16：等到能确定哪些张量存的是查表步长的倍数之后，把卷积或线性层输出上的加法并入
   该卷积。

拼接和拆分会变成同一块缓冲区的通道切片。int8 下切片起点须是 16 通道的倍数，fp16 下须是
8 通道的倍数。排不成这样的就退回 CPU。所有没被取走的节点都在 CPU 上运行。

### 8. 输出并写文件

- 按图顺序输出节点（`__main__.emit`）。
- 每个 NPU 算子变成一个或多个带硬件属性的 `NpuConv`、`NpuDpu`、`NpuPool`、`NpuAdd`
  或 `NpuUpsample` 节点。
- 每个 CPU 节点保留其 ONNX 算子名，属性已解析好（`lower.cpu_node`）。
- 张量在一侧产生而在另一侧使用时，插入 `CpuToNpu` 或 `NpuToCpu` 转换。
- NPU 不能直接读取的图像输入，会加一个 `Preprocess` 节点，在 CPU 上做归一化。
- 由 `mpack.py` 写出文件，编译器打印一行汇总（见[验证](#验证)）。

## 输入约定

`.rnpu` 的喂数据方式与 rknn-toolkit2 转换出的模型相同，因此可以直接替换同一个 ONNX
模型的 `.rknn`：

- **4 维输入视为图像，按 NHWC 喂入。** 类型和归一化选项按输入位置生效：
  - 模型的第一个输入若是 4 维，就按 `--input-type` 给的类型喂入（`u8`，默认；或
    `f32`）。运行时在网络看到它之前，按通道做 `(x - mean) / std`，mean 和 std 由
    `--mean` / `--std` 给出，单位与喂入数据相同：对 `u8` 就是 0..255 的像素值。
  - 列表形式如 `--input-type u8,u8`，为所列位置上的 4 维输入分别指定类型，它们都用
    同一组 `--mean` / `--std`（例如双目图像对）。
  - 其余 4 维输入一律为 float32，按 0 / 1 归一化（即不变）。
- **其他所有输入**（token id、长度、音频、3 维序列）按 ONNX 模型声明的形状、以
  float32 喂入。整数输入也是如此：运行时的 CPU 张量都是 float32。
- **`--plain-input`** 让第一个输入按声明形状喂入，**`--plain-inputs`** 让所有输入都
  按声明形状喂入。用于不是图像的 4 维输入：梅尔谱 `[1, 1, 128, T]`、解码器缓存、
  流式编码器状态等。
- **输出**以 float32 返回，形状与 ONNX 模型一致（NCHW）。

归一化在哪里做：

- **int8** 构建且图像输入为 `u8` 时，第一个卷积直接读 3 通道像素，由 NPU 的输入转换器
  完成归一化，图像不经过任何 CPU 处理。
- 其他情况（**fp16** 构建、`f32` 输入，或 NPU 任务无法原地读取的图像）由
  `Preprocess` 节点在 CPU 上归一化，结果再转换给 NPU。

## 命令行选项

`PYTHONPATH=scripts python -m rnpu ONNX OUT [options]`。`ONNX` 是输入模型，`OUT` 是要
写出的 `.rnpu`。

### 输入、形状与子图

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--shape 1,3,640,640` | 文件中的形状，未知维度取 1 | 某个输入的静态形状。每个输入给一次，按模型的输入顺序（`--shape 1,8,256 --shape 1,8,5 --shape 1,8,2`）。与 `--inputs` 同用时，这些形状依次属于 `--inputs` 列出的张量。 |
| `--inputs T1,T2,...` | 模型的输入 | 只编译从这些张量开始的那部分模型，与 rknn-toolkit2 的 `load_onnx(inputs=)` 相同。模型内部计算出的张量变成 float32 输入，它的形状必须由 `--shape` 给出，否则编译器以 `--inputs T: give its shape with --shape` 报错。模型的其他输入，以及只由它们驱动的节点，都被去掉。 |
| `--outputs T1,T2,...` | 模型的输出 | 只编译到这些张量为止的那部分模型。只为其他输出服务的节点被删除。可用来在检测器的 NMS 或 TopK 之前截断。 |
| `--fix-input NAME=V[,V...]` | 无 | 把一个输入固定为常量值（个数等于该输入的元素数），折叠进计算图，此后不再喂入。适用于必须等于编译时填充长度的“长度”输入：SenseVoice-Small 用 `--fix-input x_length=166` 编译，因为它由 `Range(0, length)` 生成的掩码以该长度的值为形状。可重复给出。 |
| `--mean M[,M...]` | 0 | 图像输入的逐通道均值，单位与喂入数据相同。给一个值则所有通道共用，否则每个通道给一个。 |
| `--std S[,S...]` | 1 | 逐通道标准差，规则同上。模型内部要求除以 255 的，用 `--mean 0,0,0 --std 255,255,255`；要求原始 0..255 的，用 `--mean 0,0,0 --std 1,1,1`。以 0..255 为单位的 ImageNet 归一化是 `--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375`。 |
| `--input-type u8\|f32` | `u8` | 模型第一个输入为 4 维时的喂入类型：字节或 float32。逗号分隔的列表（`u8,u8`）为对应位置上的各个 4 维输入指定类型，并都用同一组 `--mean` / `--std` 归一化。按声明形状喂入的输入总是 float32，不受此项影响。 |
| `--plain-input` | 关 | 第一个输入按 ONNX 声明的形状喂入，而不是 NHWC（音频或特征输入）。 |
| `--plain-inputs` | 关 | 所有输入都按声明形状喂入：不是图像的 4 维状态或缓存张量。 |
| `--bgr` | 关 | 模型要求 BGR。`--calib` 和 `--sample` 中的图片文件读入后转成 BGR。应用程序也必须喂 BGR：运行时不做任何转换。 |

### 精度

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--precision cpu\|int8\|fp16` | `cpu` | `int8`：NPU 跑 int8，需要 `--calib` 或 QDQ 模型。`fp16`：NPU 跑 fp16，不需要校准，但应给 `--sample`。`cpu`：所有节点以 float32 跑在 CPU 上，是检查其他构建时的对照。 |

### 校准与量化（int8）

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--calib LIST` | 无 | 校准输入：一个文本文件，每行一个样本（格式见下文）。`int8` 必需，除非模型已经量化（QDQ）。`fp16` 和 `cpu` 忽略此项。 |
| `--calib-count N` | 100 | 只用列表的前 N 行。 |
| `--calib-method minmax\|percentile\|mse` | `minmax` | 由校准运行确定各激活范围的方法（见[范围方法](#范围方法)）。 |
| `--equalize` | 关 | 校准前对 Conv → [ReLU \| LeakyReLU] → Conv 做跨层均衡。在浮点意义下完全等价；对 BatchNorm 折叠后各通道差异很大的深度可分离网络有帮助。不作用于 QDQ 模型。 |
| `--bias-correct N` | 0（关） | 在伪量化仿真中，用前 N 个校准输入测出量化给每个 NPU 卷积输出带来的逐通道平均误差，并从偏置中减去。务必检查效果：它对有的模型有益，对有的有害。 |
| `--sensitivity N` | 0（关） | 打印哪些 NPU 算子保留浮点时收益最大（在 N 个校准输入上做留一分析）。纯诊断，不改变构建结果。 |
| `--fp16-ops N` | 0（关） | 混合精度：把 `--sensitivity` 排名最靠前的 N 个卷积改用 fp16 计算。它们的输入、输出仍是 int8，权重不再量化，累加用 fp16。排名使用 max(`--sensitivity`, 8) 个校准输入。 |
| `--pc-outputs` | 关 | 输出只被 CPU 读取的 int8 卷积，每个输出通道使用各自的步长和零点。适用于各通道物理量不同的输出头（姿态头的坐标与可见度、框的分布 bin）。需要 `--calib`。 |
| `--float-outputs` | 关 | 生成图输出的那些卷积（中间只经过 Concat、Reshape、Transpose、Sigmoid、Flatten、Squeeze、Unsqueeze、Mul、Add、Slice 或 Split）改在 CPU 上以 float32 运行，使任何输出都不经过 int8 量化。 |
| `--int8-linear` | 关 | 把 Transformer 在 token 序列上的线性层以 int8 放到 NPU 上；随之它的 LayerNorm、注意力头和残差流也上 NPU，在 int8 张量之间以 fp16 计算。不加此项时，int8 模型的 Transformer 部分留在 CPU 上。YOLO11n / YOLO26n 的 PSA 注意力靠它上 NPU。 |
| `--int8-gates` | 关 | 挤压-激励（SE）模块中“乘以门控”这一步改在 NPU 上做，经 fp16 再转回（多一次舍入），而不是在 CPU 上。特征图大时划算，特征图小时损失精度。 |
| `--int8-se16` | 关 | 整个 SE 模块在 NPU 上以 fp16 运行，最后只量化一次：对特征图求均值、1x1 conv → ReLU → 1x1 conv → HardSigmoid，再 x × gate。 |

### fp16 选项

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--legal 0\|1\|all` | `RNPU_LEGAL`，否则 `1` | 哪些没有 NPU 单元的算子要用 NPU 已有的单元改写（见[合法化](#合法化)）。`0`：不改写。`1`：只改写实测不比 CPU 自身算子慢的那些。`all`：凡能改写的都改写。 |
| `--lut-once` | 关 | 每次运行只加载一次查找表。输出较小（不超过 65536 个值，即 SE 的门控）的 hard sigmoid 不用查找表，改用 EW 阶段与全 1 取最小再接 ReLU，结果精确。所有 hard swish 共用一个查表步长，取样本所需的最粗步长。NPU 任务更少，代价是步长更粗。 |
| `--gate-step-max STEP` | 关 | 对 x·g(x) 型激活（GELU、SiLU、Mish、HardSwish），若查找表需要比 STEP 更粗的输出步长，就改为“x 乘以门控”计算：g 用步长 2^-13 的查找表，乘法在 DPU 上做。查找表会把插值结果截断到整步长，输出大时会带来偏差。示例：`--gate-step-max 0.00390625`（2^-8）。 |
| `--cpu-attention` | 关 | 两个激活之间的乘积（注意力的打分和取值）留在 CPU 上。仅对 fp16 有效：int8 构建中注意力只有在 `--int8-linear` 下才上 NPU，此选项改变不了这一点。 |
| `--ksplit-linear K` | `2048` | 输入通道多于 K 的线性层拆成几个卷积，每个只算 K / 2 个或更少的输入通道，后一个加上前一个的结果。不拆时，卷积缓冲每次只放得下一窄条 token，每一条都要把这层的权重重新过一遍。视觉 Transformer 的 MLP 把 4,304 个通道投回 1,152 个，在 RK3588 上算 1,024 个 token，不拆要 51.5 ms，拆成五段要 7.6 ms；RK3576 双核单独跑这一层，分别是 34.7 ms 和 13.6 ms。各段之间的部分和舍入到 fp16，输出会有很小的变化：这一层的相对误差从 2.1e-4 变为 3.6e-4。后面跟激活函数的层，激活单独做成一个逐通道卷积。设为 `0` 时不拆。`RNPU_WIDE` 能均分的 `MatMul`（例如至少 64 个 token 上的 3,072、4,096 个通道）不受影响；同样宽度、按行计算的 `Gemm` 由这一项拆开。 |
| `--target both\|rk3588\|rk3576` | `both` | 大卷积（权重放不进卷积缓冲，例如 512 个输入通道的 7 x 7）按哪种芯片选择切片。`rk3576` 让每片的 16 个卷积核放得进该芯片的三个 64 KiB 权重分区（7 x 7 取 96 个通道，不是 128 个），不必分成两半运行。无论选哪个，文件在两种芯片上都能运行；除此之外没有别的影响。`rk3588` 与 `both` 相同。 |

### 放置

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--npu-until TENSOR` | 关 | NPU 只负责到生成 TENSOR 的那个节点为止；按图顺序在它之后的所有节点都在 CPU 上运行。适用于前端是少量大卷积、其余是大量小算子的模型：那些小算子会把 NPU 的工作切成许多段。若没有节点生成 TENSOR，编译器报错退出。 |

### 其他选项

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--no-s2d` | 关 | int8：作用在图像上、核 ≥ 5、步长为 2 的第一层卷积保持原样。默认它会改写为一次 2x2 space-to-depth 拷贝加一个步长 1 的卷积：整数结果相同，工作量约为三分之一。步长超过 7 的 patch embedding 总是这样改写。 |
| `--sample FILE` | 随机输入 | 浮点模型在其上运行的输入，用于探测形状、设定 fp16 范围以及生成 `--ref`。可以给一个 `.npz`，以 `in0`、`in1`……（按模型输入顺序）保存每个原始输入；当第一个输入是 1、3 或 4 通道的 NHWC 图像时，也可以给图片文件或该输入的 `.npy`（此时其他输入取随机值）。不给，或模型第一个输入不是这样的图像却给了图片或 `.npy` 时，所有输入都是随机的。 |
| `--ref FILE.npz` | 无 | 保存运行时实际喂入的原始输入（`in0`、`in1`……）以及浮点模型在其上的输出（`out0`、`out1`……），供 `rnpu.check` 使用。 |

关于 `--sample` 的两点说明：

- **原始输入。** 数组就是运行时要喂的数据：图像是 NHWC（`[1, H, W, C]`，`u8` 输入为
  uint8），其余按声明形状。请以 float32 保存，`u8` 图像则用 uint8：`rnpu.check` 会把
  它们原样交给 `npu_run`，而后者只接受这两种类型。被 `--fix-input` 固定的输入不需要
  条目；`--ref` 文件会把剩下的输入按顺序从 `in0` 起重新编号。
- **数值要有代表性。** 给样本的应当是应用实际会给的数据。fp16 下，样本的数值范围决定
  查找表步长以及哪些张量留在 CPU 上。默认的随机输入是：第一个图像输入取 0..255 均匀
  分布，其他浮点输入取 normal(0, 1)，整数输入取 0，很少像真实数据。

## 环境变量

编译器读取下列 `RNPU_*` 变量。默认“开”的变量用 `=0` 关闭；标为“设置即生效”的变量
只要非空就起作用，`=0` 也算设置了。

| 变量 | 默认值 | 精度 | 作用 | 用途 |
|---|---|---|---|---|
| `RNPU_LEGAL` | `1` | fp16 | 未给 `--legal` 时的合法化模式：`0`、`1` 或 `all`。 | 调优 |
| `RNPU_LUT_ONCE` | 未设置 | fp16 | 设置即生效：等同 `--lut-once`。 | 调优 |
| `RNPU_INT8_GATES` | 未设置 | int8 | 设置即生效：等同 `--int8-gates`。 | 调优 |
| `RNPU_INT8_SE16` | 未设置 | int8 | 设置即生效：等同 `--int8-se16`。 | 调优 |
| `RNPU_W16` | 开 | fp16 | 由 CPU 运行的大型常量 Gemm（权重 ≥ 2^20 个），或对至多 16 行做的常量 `[K, N]` 权重（≥ 2^18 个）MatMul，以 fp16 读取权重，内存流量减半。`0` 保持 float32 权重。 | 调优 |
| `RNPU_GEMM_TOKENS` | 开 | fp16 | 把 Reshape → Gemm → Reshape 改写为 token 上的线性层。 | 调优 |
| `RNPU_WIDE` | 开 | fp16 | 把 K ≥ 1536 的常量权重 MatMul 按列分组拆开，只用于能均分的宽度；其余超过 2,048 个通道的由 `--ksplit-linear` 处理。 | 调优 |
| `RNPU_WIDE_COLS` | `512` | fp16 | 上述拆分的分组宽度。 | 调优 |
| `RNPU_FOCUS` | 开 | int8 | 把 YOLOv5 的 Focus 合并为一个步长 2 的卷积。 | 调优 |
| `RNPU_PSA` | 开 | int8 | PSA 注意力改写（需 `--int8-linear`，不用于 QDQ 模型）。 | 调优 |
| `RNPU_BILINEAR` | 开 | int8 | 半像素、偶数倍的线性 Resize 改写为 NPU 卷积。`0` 让它们留在 CPU 上。 | 调优 |
| `RNPU_FUSION` | 开 | int8 | PP-LiteSeg 的融合模块改写为 NPU 算子。 | 调优 |
| `RNPU_POST_AFFINE` | 开 | int8 | hard swish 之后的 w·x + b（PP-LCNetV3 的可学习仿射块）放进激活的输出转换器里做：一次量化而不是两次。 | 调优 |
| `RNPU_INT8_EW2` | 开 | int8 | 两个张量的 Add、Mul、Max 上 NPU。`0`：只有 Add。 | 调优 |
| `RNPU_INT8_HEAD_ACT` | 开 | int8 | 结果直接作为模型输出的单独激活留在 CPU 上，由运行时在 int8 张量传过来时查表计算。`0` 把它放到 NPU 上。 | 调优 |
| `RNPU_PC_SPREAD` | `1024` | int8 | 每个权重通道的尺度不小于最大通道尺度的 1/N（DPU 的逐通道乘数只有 16 位）。 | 调优 |
| `RNPU_SRC_ROOT` | 未设置 | int8 | 校准列表中的路径既不能按原样找到、也不能相对列表文件找到时，加上的前缀。前缀按原样拼接，例如 `RNPU_SRC_ROOT=/path/to/copy` 把 `/path/in/list.jpg` 变成 `/path/to/copy/path/in/list.jpg`。用于在另一台机器上写成的列表。 | 便利 |
| `RNPU_LN_WIDE` | 未设置 | fp16 | 设置即生效：所有 LayerNorm 都用 bf16 求和，即使样本表明 fp16 足够。 | 调试 |
| `RNPU_LN_DEBUG` | 未设置 | fp16 | 设置即生效：打印每个 LayerNorm 输入的最大绝对值、最小方差和预缩放系数。 | 调试 |
| `RNPU_CPU_LAYERNORM` | 未设置 | fp16、int8 | 设置即生效：LayerNorm 留在 CPU 上。 | 调试 |
| `RNPU_ATTENTION_CPU_HEADS` | 未设置 | fp16、int8 | 设置即生效：注意力头不再从各自的投影结果中原地读取，而是逐个头转换其行。 | 调试 |
| `RNPU_CPU_SOFTMAX` | 未设置 | fp16、int8 | 设置即生效：没有原地读取的注意力把 softmax 交给 CPU（其两个乘积仍可能在 NPU 上）。 | 调试 |
| `RNPU_INT8_NO_EW` | 未设置 | int8 | 设置即生效：跳过在池化、加法、拼接规划完之后运行的那一轮 int8 逐元素规划（其后的逐通道缩放平移和单独激活），连带跳过 `--int8-gates` 的乘积。 | 调试 |

运行时自己的变量（`RCDL_NPU_*`，例如 `RCDL_NPU_DUMP`）见
[NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)。

## 量化详解

### 量化了什么，怎么量化

- **激活**：逐张量、非对称 uint8。范围 [lo, hi] 先扩展到包含 0，步长
  s = (hi − lo) / 255，零点 zp = round(−lo / s) 并截断到 0..255。数值 x 存为
  q = clip(round(x / s) + zp, 0, 255)；NPU 中以 int8 保存 q − 128。
- **权重**：逐输出通道、对称 int8，取值 [−127, 127]，尺度 s_c = max|w_c| / 127。若某
  通道的权重全是其最大值一半的整数倍（如双线性滤波器的 1/2 和 1），最大值改用 126 个
  步长表示，从而精确无误差。有两个下限会抬高通道尺度：
  - 偏置以 s_x · s_c 为单位时必须放得进 int32（s_x 是输入的步长）；
  - 任何通道的尺度不得低于最大通道尺度的 1/1024（`RNPU_PC_SPREAD`）。DPU 用 16 位
    乘数对每个通道重新量化，远小于最大通道的通道会剩下太少有效位。
- **偏置**：int32，以 s_x · s_c 为单位。
- **共用同一组量化参数的张量**：被拼接或拆分合进同一块缓冲区的张量（通道视图）、最大
  池化和上采样的输入与输出、像素重排（pixel shuffle）的拷贝。每组取其成员范围的并集。
- **Sigmoid 输出**（并入卷积时）总是保留完整的 [0, 1] 范围（s = 1/255，zp = 0），
  不管校准时看到的范围是多少。检测器按最有把握的分数排序，校准出的范围会把它们截掉。
- **保持浮点的部分**：
  - CPU 上的算子（float32）；
  - `--int8-linear` 下的 fp16 区块（LayerNorm、注意力、残差流）；
  - `--int8-se16` 的模块和 `--fp16-ops` 选中的卷积（fp16）；
  - `--float-outputs` 留在 CPU 上的输出。

### 已经量化的模型（QDQ）

带 QuantizeLinear / DequantizeLinear 节点的模型（onnxruntime 静态量化写出的形式）会
按原样采用其量化参数。

- **激活**：只被 DequantizeLinear 读取、且只有一个常量尺度的 QuantizeLinear，标记了
  其张量的尺度和零点。QDQ 标记优先于校准。
- **ReLU**：量化器把 ReLU 折进 uint8 零点 0 时，编译器会把这个 ReLU 补回来。
- **权重**：对常量做 DequantizeLinear 的那些 int8 权重直接使用，逐张量或逐通道均可，
  连同其零点。它们必须是 int8。
- **其他 Q/DQ 节点**：真正参与数值计算的 QuantizeLinear 或 DequantizeLinear 保留在图
  中，在 CPU 上运行。

对 QDQ 模型，`--calib`、`--calib-method` 和 `--equalize` 不起作用；`--bias-correct`、
`--sensitivity` 和 `--fp16-ops` 会以 "needs --calib" 报错退出；`--pc-outputs` 不产生
任何效果。NPU 需要的某个张量若没有 QDQ 标记，编译器以
`<tensor>: no calibration range` 报错退出。用 `--precision fp16` 或 `cpu` 编译 QDQ
模型时，量化信息被丢弃，使用反量化后的权重。

### 校准数据

`--calib` 指定一个文本文件，每行一个样本。每行按模型输入顺序给出每个输入对应的文件，
以空白分隔（rknn-toolkit2 的数据集格式）：

```
images/0001.jpg
images/0002.jpg
pairs/left_07.png pairs/right_07.png
```

- **图片文件**（Pillow 能读的格式）转为 RGB，单通道输入则转为灰度，再用双线性插值缩放
  到输入的高和宽。这是直接拉伸：不做 letterbox，也不裁剪。给了 `--bgr` 时再把通道
  顺序反过来。
- **`.npy` 文件**保存原始输入。4 维图像输入接受 NHWC `[1, H, W, C]`（原样使用）和
  NCHW `[1, C, H, W]`（自动转置），`u8` 输入会转成 uint8。其他输入使用声明的形状（或
  元素个数相同的数组）。应用的预处理不是简单缩放时（例如 letterbox 或中心裁剪），
  请用 `.npy`，把应用实际会喂的数据原样存下来。
- **某行缺少的输入**用随机数据填充（第一个图像输入为均匀分布的字节，浮点输入为
  normal(0, 1)，整数输入为 0）。除非某个输入无关紧要，否则每行都应给全。
- **路径**依次按原样、相对列表文件所在目录、在 `RNPU_SRC_ROOT` 之下查找。
- **行数**：使用前 `--calib-count` 行（默认 100）。每个校准输入都留在内存中，每一遍
  校准都要用 onnxruntime 跑一次。仓库发布的 ResNet18 和 YOLOv8n 构建都只用了 20 张
  图校准（CHANGELOG）。
- **预处理**：校准前图像会像运行时一样用 `--mean` / `--std` 归一化。所以归一化参数
  必须先设对，校准才有意义。

**校准图片要像模型将来看到的数据，而且绝不能用你拿来评估的图片。** 驾驶模型应看它
自己的场景，文本行分类器看文本行，人脸模型看人脸。这个选择常常比校准方法更重要。
评估集要单独留出：在自己的打分图片上调出来的配方，看上去会比实际好。例如，仓库里
YOLOv8n 的测量用的就是不在任何校准集中的 COCO 图片。

### 范围方法

校准时，用 onnxruntime 在每个校准输入上运行浮点图，记录每个浮点张量的数值。模型输入的
范围总是取校准集上的最小 / 最大值。其余张量由 `--calib-method` 决定：

| 方法 | 范围 | 遍数 |
|---|---|---|
| `minmax` | 见到的最小值和最大值。 | 1 |
| `percentile` | 在 [min, max] 上建 4096 个 bin 的直方图。上端截在 99.999 % 分位点；张量有负值时，下端截在 0.001 % 分位点（但不会高于 0）。少数离群值不再撑大范围。 | 2 |
| `mse` | 在同一直方图上，找 uint8 量化误差最小的 [a, b]。搜索低端和高端各自的 48 个比例（5 % 到 100 %），在步长变粗与截掉尾部之间权衡。 | 2 |

`--pc-outputs` 对它所作用的那些张量逐通道校准，方法相同。

### 跨层均衡

`--equalize`（int8，在校准之前）寻找 Conv → [ReLU | LeakyReLU] → Conv 链，要求中间
张量只有一个读者，两个卷积都须是普通卷积或深度可分离卷积。

- 第一个卷积的输出通道 c 除以 s_c = √(r1_c / r2_c)（截断到 [10^-3, 10^3]），第二个
  卷积的输入通道 c 乘以 s_c。r1_c、r2_c 是该通道在两层中的权重范围。
- ReLU 和 LeakyReLU 是正齐次的，所以浮点结果不变。
- 这样，逐张量 int8 就不必让一个范围为 5 的通道，和一个范围为 0.05、却被下一层乘以
  60 的通道共用同一个步长（BatchNorm 折叠后 RetinaFace 的深度可分离卷积就是这样）。
- 对整张图做四遍。

对这样的构建使用 `rnpu.trace` 时也要加 `--equalize`，因为中间张量是均衡后那张图的。

### 偏置校正

`--bias-correct N` 采用 Nagel 等人 "Data-Free Quantization Through Weight
Equalization and Bias Correction"（2019）中的经验形式：

1. 在 onnxruntime 中构建规划后网络的伪量化副本：NPU 以 int8 保存的每个张量都按其尺度
   和零点量化再反量化，每个 NPU 卷积都使用运行时实际拿到的 int8 权重。
2. 在前 N 个校准输入上，测出每个卷积输出的逐通道平均误差（仿真减浮点），从偏置中
   减去。
3. 按卷积深度逐层进行，每层都在前面各层已校正的情况下测量。一次性全部校正会把上游
   误差校正两次，结果发散。

它会打印卷积个数、遍数和最大的偏移量。CHANGELOG 记录的结果因模型而异：偏置校正
让 Real-ESRGAN 更接近浮点，而 YOLOv8n 的框 AP 却从 0.406 降到 0.301，因此所有 YOLO
构建都不用它。请用留出数据上的任务指标来判断，而不是看单个样本的余弦。

### 敏感度分析与混合精度

`--sensitivity N` 在 N 个校准输入上运行同样的伪量化仿真：

- 先跑一次所有 NPU 算子都量化的版本；
- 再对每个 NPU 算子各跑一次，只让这一个保持浮点（拼接、拆分和 reshape 跳过）。

它打印全 int8 版本所有输出相对浮点模型的余弦，以及保留浮点时收益最大的 20 个算子：

```
rnpu: sensitivity: all int8 <cosine>; leave one op in float, the 20 that gain most:
rnpu:   +<gain>  conv   <node name>  -> <tensor> [shape]
```

`--fp16-ops N` 依据这个排名行事：取收益为正且符合条件的前 N 个卷积，在其 int8 输入
与输出之间改用 fp16 计算。权重不量化，偏置用 `--bias-correct` 之前的值。每选中一个就
打印 `rnpu: fp16: <tensor> (+gain)`。

卷积须同时满足以下条件才能入选：

- 普通卷积或深度可分离卷积，激活至多是 ReLU（没有融合加数、PReLU 或查表激活）；
- 不直接读取图像；
- 输入、输出都不是拼接缓冲区或 token 张量中的视图。

如果模型的误差分散在激活上，而不是集中在少数几层的权重上，混合精度帮助不大：
PP-OCRv5 检测器在合成页面上的字符错误率只从 19.8 % 降到 19.7 %
（[OPEN_NPU.zh.md](OPEN_NPU.zh.md)）。

这两种分析对每个输入、每个 NPU 算子都要把整网跑一遍，大模型上 N 要取小。

### 含非有限值的张量

校准只使用张量中的有限值：无穷大和 NaN 不计入最小 / 最大值和直方图。有些模型按设计
就含无穷大（RT-DETR 用它填充被屏蔽的锚点），而真正重要的是量化张量能承载的那些数值的
范围。没有任何有限值的张量得不到范围；逐通道校准中，没有有限值的通道范围记为 [0, 0]。

### 如何选择配方

1. 先确认浮点一侧没问题：用 `rnpu.check` 检查 `--precision cpu` 构建，它应当与
   onnxruntime 一致（余弦 1.000000）。
2. 把校准数据弄对：有代表性，预处理与应用一致，`--mean` / `--std` / `--bgr` 正确，
   且与评估图片分开。
3. 从 `minmax` 或 `percentile` 开始，先用 `rnpu.check` 比较，再在留出数据上看任务
   指标。
4. 深度可分离为主的网络（MobileNet 类主干、人脸检测器、OCR 检测器）试试 `--equalize`。
5. 试试 `--calib-method mse`。它常常给出最好的余弦，但余弦更好不等于精度更好：
   YOLO26n 用 MSE 范围后最差输出的余弦从 0.900 升到 0.938，AP 却只变化了 0.001
   （CHANGELOG）。
6. 用 `--sensitivity` 看是否少数几层占了主导。若是，用 `--fp16-ops`、
   `--float-outputs`（针对输出头），或 `--pc-outputs`（针对各通道物理量不同的输出头）。
7. 最后才试 `--bias-correct`，只有任务指标提升时才保留。

某种方法是否有用取决于模型：OSNet 用最普通的 min / max 最好（[OPEN_NPU.zh.md](OPEN_NPU.zh.md)）。
CHANGELOG 记录的已发布构建所用配方包括：

- ResNet18：`mse`，20 张 ImageNet 图片；
- YOLOv8n：`percentile`，20 张图片；
- YOLO26：只用 `mse`，不做偏置校正；
- YOLOv8n-pose：`--pc-outputs`；
- YOLO11n / YOLO26n：`--int8-linear`。

### 什么时候 fp16 更合适

- **Transformer 和以注意力为主的模型。** 它们的激活，尤其是残差流中的离群值，正是
  int8 最难处理的。除非给 `--int8-linear`，int8 构建会把这些部分留在 CPU 上。仓库中的
  视觉 Transformer（SigLIP、Depth Anything、RF-DETR、EdgeTAM）以及所有语音图都用 fp16
  构建。
- **输出需要高度吻合的模型**：超分辨率、深度、光流、按距离比较的嵌入向量。
- **没有有代表性的校准数据时。** 例如 ArcFace 需要对齐好的 112x112 人脸裁剪图。fp16
  不需要校准数据，只需要一个有代表性的样本。
- **按上面步骤做完仍然不对的 int8 构建。**

对主要跑在 NPU 上的 CNN，int8 更快。拿不准时两种都编，比较一下。

## fp16 构建

fp16 构建没有校准，但那一次 `--sample` 运行仍决定三件事：

- **大张量留在 CPU 上。** 在样本上最大绝对值超过 32768（fp16 范围的一半，fp16 最大到
  65504）的张量，以 float32 留在 CPU 上。例外是只在负方向很大的注意力打分：softmax
  不管其具体值都给该键零概率，所以它们留在 NPU 上。
- **查找表步长。**
  - DPU 的查找表写出 int16 整数，所以查表输出带着它的步长（2 的幂）作为尺度。
  - 步长从 2^-12 起步；对有界于 1、且没有被权重吸收的函数从 2^-15 起步。之后不断
    加倍，直到样本上的最大输出小于 15000 个步长。
  - 步长超过 2^-4 就不再用查找表：x·g(x) 型激活改用门控形式，其他激活留在 CPU 上。
  - `--gate-step-max` 可为 GELU、SiLU、Mish 和 HardSwish 降低这个上限。
- **LayerNorm 的求和精度。** LayerNorm 默认用 bf16 求和。若样本表明输入较小（|x| 小于
  100）且方差远离 fp16 的次正规数区间，就改用尾数更精细的 fp16。

所以给 `--sample` 的应当是与应用同类、同量级的输入。量级不对的样本会得到错误的步长，
还会把张量挤到 CPU 上。

### 合法化

`legal.py` 在 fp16 构建中，把 NPU 没有对应单元的算子，改写成 NPU 已有的单元（卷积、
DPU 的逐元素阶段、查找表、池化）。每种改写都是计算结果相同的普通 ONNX，CPU 同样能跑。
覆盖范围包括：

- 空洞卷积和分组卷积；
- 步长为 1、2、4、8 的转置卷积；
- 带填充的平均池化、`LpPool`、`GlobalMaxPool`；
- 线性 Resize；
- edge 和 reflect 填充、零填充；
- 沿行、列方向的切片、拆分和拼接；
- `SpaceToDepth`、`Tile`、`Expand`、`Trilu`、`CumSum`、`LRN`、`LpNormalization`；
- 两个特征图之间或与常量之间的 Max / Min，`Where`，`Mod`；
- 比较运算及其后的 Cast；
- 各种归约；
- 沿任意轴的 `Softmax` 和 `LogSoftmax`；
- `InstanceNormalization`、GroupNorm、MeanVarianceNormalization；
- `Floor`、`Ceil`、`Round`、`Sign`、`ThresholdedRelu`、`Hardmax`，沿通道的
  `ArgMax` / `ArgMin`；
- 按常量索引的 `GatherElements` 和 `Gather`；
- 前向、单序列的 `LSTM` / `GRU`，逐步展开运行；
- 逐元素函数（`Exp`、`Log`、`Sqrt`、`Sin`、`Erf`、`Softplus` 等）走查找表。

规则：

- 只改写输入由 NPU 产生的节点，外加 LSTM、GRU 和 ConvTranspose：它们计算量大，值得
  把输入搬过来。
- 只有规划器随后能把改写结果整个取走，且原本在 NPU 上的东西不会因此挪到 CPU，改写才
  保留。
- 最多进行四轮，并打印 `rnpu: N operators written with the NPU's`。
- `--legal 1`（默认）不采用那些在 40 到 160 像素见方的特征图上实测比 CPU 自身算子慢的
  形式。它们是 `Round`、`Sign`、`ThresholdedRelu`、`InstanceNormalization`、GroupNorm、
  `Expand`、`CumSum`、`ReduceMin`、`ReduceL1`、`Hardmax`、`LSTM`、`GRU`、
  `GatherElements`、比较运算及其 Cast、与常量的 Max / Min、沿行或列的
  softmax / 拼接 / 拆分、不在空间轴上的 `ReduceMax`、沿通道的 `ReduceL2`，以及放大
  倍数大于 2 的线性 Resize。
- `--legal all` 连这些也采用。当某个 CPU 算子会把图从两段 NPU 之间切开时用它：
  Lite Any Stereo 就用 `--legal all` 构建，好让相关体（correlation）计算之前的 InstanceNorm 也在 NPU 上。
  `--legal 0` 关闭合法化。

在随机生成的单算子模型上测得的覆盖率（CHANGELOG）：101 种算子共 463 个模型中，默认
设置下 299 个完全跑在 NPU 上且结果正确，用 `all` 时为 393 个。

## 算子覆盖

下面概括规划器（`npu.py`）和合法化（`legal.py`）放到 NPU 上的内容，每个条件都出自
代码。条件不满足时，该节点在 CPU 上运行。

### int8 与 fp16 都上 NPU 的

| 算子 | 条件与说明 |
|---|---|
| `Conv`（2 维，以及 `[1, C, L]` 上的 1 维） | 分组为 1 或深度可分离；核 ≤ 16×16，步长 ≤ 7，填充 ≤ 15，batch 为 1；权重须放得进卷积缓冲区。`auto_pad` SAME 会被转换。空洞卷积只在 fp16 下（抽头间距至多 31）。fp16 下其他分组方式经合法化处理，权重放不下的卷积按输入通道切片分段计算。int8 下，单通道输入只能由普通（非深度可分离）且不接 sigmoid 门控的卷积接手。 |
| 融合进卷积或线性层的激活 | `Relu`、`LeakyRelu`、`PRelu`（每通道一个斜率；int8 下斜率须在 [−2, 2)）、`Sigmoid`、SiLU（`x * Sigmoid(x)`）、`HardSwish`、`HardSigmoid`、`Gelu`（erf 与 tanh 两种形式）、`Tanh`、`Mish`、`Elu`、范围在 [−8, 8] 内的 `Clip`。fp16 下还包括：其他操作数为常数的任意逐元素算子链，合成一张查找表。 |
| `ConvTranspose` | 核 = 步长 ∈ {2, 4, 8}，作用于两个轴或其中一个轴（无填充，分组为 1），用 NPU 的反卷积模式。也支持沿一行的 1 维形式：步长 ∈ {2, 4, 8} ≤ 核 ≤ 16，填充 < 核。反卷积模式在其他步长下会算出别的结果，所以那些不交给它。fp16 合法化在步长 1、2、4、8 下补充其他核与填充，并通过输出相位支持任意步长的 1 维转置卷积。 |
| `DepthToSpace`（块大小 2、4、8） | 两个单轴转置卷积。 |
| `MaxPool` | 方形核，两向步长相同，至少 2 个通道；`ceil_mode` 只允许在步长 1 时；超过 5x5 的步长 1 "same" 池化会级联化。 |
| `AveragePool` | 作为深度可分离卷积（核 ≤ 16，步长 ≤ 7）。窗口触及填充且不计入填充的池化，int8 下给每个输出行和列乘一个系数；fp16 下经合法化处理。 |
| `GlobalAveragePool`、沿 H 和 W 的 `ReduceMean` | 16×16 以内的特征图一步完成；更大的分阶段按块求均值。 |
| 单个向量 `[1, K]` 与常量权重的 `Gemm` / `MatMul` | 1x1 卷积。 |
| 两个同形张量的 `Add` | int8 与 fp16 都支持（int8 还支持 `Mul` 和 `Max`）。int8 下，残差 Add（及其后的 ReLU）并入最后完成的那个卷积，前提是该卷积没有激活、且不是深度可分离卷积。fp16 下也这样做，限于输出没有别的读者的普通卷积和线性层；某一个加数来自查找表时除外（它的值是查表步长的倍数）。 |
| NPU 张量之后的逐通道缩放与平移（BatchNormalization，与常量的 Mul / Add / Sub / Div） | fp16：总是。int8：后面跟激活时，或单独夹在两个 NPU 算子之间时（否则多一次重量化会损失精度）。 |
| NPU 张量之后的单独激活 | 作为带该激活的恒等深度可分离卷积。int8 下，结果是模型输出时不上 NPU（`RNPU_INT8_HEAD_ACT`）。 |
| 最近邻 `Resize` ×2、×4、×8、×16 | 串联的 ×2。 |
| 线性 `Resize` | int8：半像素、整数偶数倍，改写为卷积。fp16：经合法化（默认 ×2；×4、×8 需 `--legal all`）。 |
| 沿通道的 `Concat`、`Split`、`Slice` | 作为同一缓冲区的视图，偏移须是 16 通道（int8）或 8 通道（fp16）的倍数；否则在 CPU 上。 |
| 沿通道的 `ReduceSum` | 全 1 权重的 1x1 卷积。 |
| `Transpose`、`Reshape`、`Flatten`、`Squeeze`、`Unsqueeze` | 在 NPU 布局相同时免费（`[1, M, K]` 的 token 与 `[1, K, M]` 的通道；`[1, H, W, C]` 与 `[1, C, H, W]`）；否则在 CPU 上。 |

### fp16 上 NPU（int8 需 `--int8-linear`）的

| 算子 | 条件与说明 |
|---|---|
| token 序列上的线性层：`[..., M, K]` 与常量权重的 `MatMul` / `Gemm` | M 个像素、K 个通道上的 1x1 卷积，连同其后的偏置 Add、逐通道层缩放（fp16）以及 ReLU 或查表激活。输出超过 8191 时按 8176 分片。int8 下该层本身是 int8。 |
| 注意力：`MatMul(Q, Kᵀ)` [× 或 ÷ 常数] [+ 每个键一个掩码] → `Softmax` → `MatMul(·, V)` | 逐头以 fp16 计算，所有头在一个 NPU 段内。尺度和常量或运行时计算的掩码折进打分。Q 作为其投影结果的通道切片读取，每个头的取值结果直接写入合并后的张量。至多 64 个头，查询、键和通道数至多 8191。`--cpu-attention` 让它留在 CPU 上（fp16）。 |
| 其他两个激活之间的 `MatMul` | 每个 batch 元素一个 fp16 1x1 卷积，第二个操作数每次运行时作为其权重载入。 |
| token 序列最后一轴上的 `LayerNormalization` | K 为 8 到 8191 个通道。int8 下 LayerNorm 在 int8 张量之间以 fp16 运行。 |
| 残差流 | fp16：一侧来自 CPU 的求和，在其读者都上了 NPU 时被取走。int8 加 `--int8-linear`：残差流保持 fp16，每次求和加上 int8 分支乘以其层缩放。 |

### 只在 fp16 下上 NPU 的

- **逐元素运算：**
  - 两个 NPU 张量的 `Add` 和 `Mul`；两个操作数单位不同时，把步长较细的一方转换过来；
  - x × 逐通道门控（SE），以及 x × CPU 生成的逐 token 掩码；
  - 来自合法化的 `Max`、`Min`、`Sub`、`Abs`、`Floor`、`Ceil`，在 EW 单元中计算；
  - 非负特征图的 `Sqrt` 和 `Reciprocal`（位运算初值加牛顿迭代）。
- **Softmax**：沿通道，或沿 token 张量的最后一轴；至多 8191 个像素、8176 个通道。
- **以逐元素方式导出的组归一化**：统计量在 CPU 上算，逐通道缩放与平移由运行时权重的
  深度可分离卷积完成。
- **2 到 8 的 batch**：经过逐元素算子时展开。
- **核 = 步长 > 7 的 patch embedding。**
- **合法化加入的一切**（见[合法化](#合法化)）。

### 只在 int8 下有的形式

- **图像输入**：第一个卷积读取图像像素，并在 NPU 的输入转换器中归一化。步长 2、
  核 ≥ 5 的首层改为 space-to-depth 拷贝加步长 1 的卷积；作用在图像上的 patch
  embedding（核 = 步长，8 到 14）也同样改写。
- **模式改写**：YOLOv5 Focus、PP-LiteSeg 融合模块、线性 Resize。
- **hard swish 之后的 w·x + b** 放进输出转换器。
- **SE 模块**：配合 `--int8-gates` / `--int8-se16`。

### 留在 CPU 上的

- **整数张量**（token id、索引、TopK 的索引）：fp16 无法精确表示大整数，int8 完全不能。
- **规划器没取走的一切**：CPU 用运行时的 CPU 内核以 float32 运行，覆盖：
  - 带广播的逐元素运算和比较；
  - 归约、softmax、各种归一化；
  - `MatMul`、`Gemm`、`Conv`、`ConvTranspose`、池化（含三维）；
  - 数据搬移算子：`Gather*`、`Scatter*`、`Slice`、`Pad`、`Tile`、`Expand`、
    `Transpose`、`Concat`、`Split`、`DepthToSpace`；
  - `Resize`、`GridSample`；
  - `LSTM`、`GRU`、`RNN`；
  - `TopK`、`OneHot`、`CumSum`、`CumProd`、`Einsum`、`Trilu`、`LRN`、`Det`、
    `MaxUnpool`、`ReverseSequence`；
  - 位运算，以及 `QuantizeLinear` / `DequantizeLinear`。

  完整列表见 `lower.cpu_node`。据 CHANGELOG 记录，ONNX 官方节点测试覆盖的 172 种
  算子中，有 129 种能在这些内核上完整通过。

### 会让编译器报错退出的

- 控制流（`If`、`Loop`、`Scan`）。
- 规划器和 `lower.cpu_node` 都不认识的算子，报 `<node>: <op> is not supported on the CPU`，
  例如 `NonMaxSuppression`、`NonZero` 和 `Random*` 系列。可用 `--outputs` 在它之前
  截断模型，或用 `--inputs` 把它的结果改为输入。
- 被拒绝的属性（见编译流程第 3 步）、MaxPool 的索引输出、Resize 的
  `tf_crop_and_resize`，以及作用于超过 16 位整数的位运算。

## 验证

### 编译器自己的汇总

编译结束时，编译器打印：

```
rnpu: OUT.rnpu: <nodes> nodes, <tensors> tensors; CpuToNpu:<n> NpuConv:<n> NpuDpu:<n> NpuToCpu:<n> Relu:<n> ...
rnpu: OUT.npz: <k> inputs, <j> reference outputs        (with --ref)
```

列表按类型统计输出的节点：

- **`Npu*` 节点**（`NpuConv`、`NpuDpu`、`NpuPool`、`NpuAdd`、`NpuUpsample`）在 NPU 上
  运行；
- **`CpuToNpu` / `NpuToCpu`** 是转换，`Preprocess` 是图像在 CPU 上的归一化；
- **其他名字**都是 CPU 算子：ONNX 算子名，或 `GroupNormCoef`。

夹在 NPU 节点之间的 CPU 算子会把 NPU 工作切成多段，从这些名字可以看出是谁切的。前面
还可能有其他输出行：合法化计数，`--pc-outputs`、偏置校正、敏感度和 `--fp16-ops` 的
报告；以及 stderr 上的 `rnpu: note: cannot fold ...`，表示某个常量留给运行时计算。出错
时编译器打印 `rnpu: <message>` 并以非零状态退出。

### `--sample` 与 `--ref`

`--sample` 指定输入，`--ref model.npz` 保存两样东西：

- 运行时实际接收的原始输入 `in0`、`in1`……（图像为 NHWC）；
- 浮点模型在这些输入上的输出 `out0`、`out1`……（float32），在任何量化之前、由
  onnxruntime 在简化后的浮点图上算出。

`rnpu.check` 就拿这个文件做比较。

### rnpu.check

在板子上、仓库根目录下、RCDL 已构建好（有 `build/npu_run`）时：

```bash
PYTHONPATH=scripts python -m rnpu.check model.rnpu model.npz [--core N] [--repeat N] [--min-cos X] [--profile] [--npu-run PATH]
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--core N` | `0` | NPU 核 0、1 或 2；`3` 表示三个核一起跑。 |
| `--repeat N` | `1` | 运行次数，用于计时。 |
| `--min-cos X` | `0.999` | 任一输出的余弦低于 X 时，退出状态为 1。 |
| `--profile` | 关 | 给 `npu_run` 传 `--profile`：每一步的中位时间，列出最慢的 30 步。 |
| `--npu-run PATH` | `build/npu_run` | 使用的运行程序。 |

它把参考输入写成 `.npy` 文件，在上面运行 `npu_run`，先打印 `npu_run` 的报告，再为每个
输出打印一行：

```
npu: <ops> ops in <segments> segments, cpu: <nodes> nodes (<Op> <count>, ...); <x> MB of NPU tensors, <y> MB of CPU ones
run: mean <t> ms, min <t>, median <t> (npu <t> ms of the last)
out0 [1, 1000]: cos 0.999xxx, max |diff| <d> (<p>% of range <r>)
```

- **`npu: ... ops in ... segments`**：NPU 算子数，以及它们分成的提交次数。理想情况是
  一个段。
- **`cpu: ... nodes (...)`**：按类型列出每个 CPU 步骤，包括转换（常量的转换只在加载时
  做一次，不计入）。意料之外的 CPU 算子会在这里现身。
- **NPU / CPU 张量的 MB 数**：NPU 张量和 CPU 内存池占用的内存。
- **`run:`**：每次运行的墙钟时间，以及最后一次运行中 NPU 所占的时间。
- **每个输出**：相对浮点模型的余弦相似度、最大绝对差，以及该差值占输出取值范围的比例。
  `cpu` 构建应得到余弦 1.000000。fp16 构建通常在 0.9999 或以上（CHANGELOG）。int8
  构建会低一些，可接受到什么程度取决于模型，请按需设置 `--min-cos`。

单个样本上的余弦只是冒烟测试，不是精度测量。量化构建要在留出数据上用任务指标来评判。

### npu_run

`build/npu_run model.rnpu in0.npy [in1.npy ...] [--core N] [--repeat N] [--profile | --profile-all] [--profile-segment N] [--out PREFIX]`
在 `.npy` 输入上运行模型，把输出写成 `PREFIX0.npy`……（默认前缀为 `out`）。输入必须与
模型的输入形状和类型一致（`u8` 图像为 uint8，其他为 float32）。其他选项见
[NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)。

### 找出构建在哪里偏离：rnpu.trace 与 rnpu.opcheck

两者都读取一次运行中所有张量的转储，转储由运行时在设置 `RCDL_NPU_DUMP=dir` 时写出。
同时设置 `RCDL_NPU_NO_REUSE=1`，以免某个张量的内存在转储前被复用：

```bash
RCDL_NPU_DUMP=dump RCDL_NPU_NO_REUSE=1 build/npu_run model.rnpu in0.npy
```

- **`python -m rnpu.trace model.onnx dump model.npz [--shape ...] [--mean ... --std ...] [--input-type ...] [--plain-input] [--bgr] [--equalize] [--warn 0.99] [--all]`**
  - 按编译器的方式重建浮点图。传入与编译时相同的形状、归一化和输入选项；构建用了
    `--equalize` 的也要加上。其他编译选项会被忽略。
  - 然后按图顺序，把每个转储张量与 onnxruntime 算出的对应值比较。
  - 打印 `cosine  max-diff (pct)  Op  tensor`，低于 `--warn` 的张量用 `<<<` 标出，最后
    给出最差的余弦。`--all` 打印所有张量。
  - 第一个被标出的张量就是偏离开始的地方。
- **`python -m rnpu.opcheck model.rnpu dump [--top N]`**（int8 构建）
  - 用 numpy，根据每个 int8 NPU 卷积实际读到的输入和文件中的整数权重，重新计算它。
  - 打印与 NPU 写出的结果之间的最大差值（以输出量化步长为单位），最差的排在前面。
  - 差一两个步长属于量化误差；更大的差值说明问题出在 NPU 算子本身，而不是量化。

### CPU 参考构建

`--precision cpu` 把所有节点以 float32 放在 CPU 上。用 `rnpu.check` 检查时，它应当与
onnxruntime 一致（余弦 1.000000）。若不一致，问题出在某个 CPU 算子或图处理上，与 NPU 和
量化无关。

## 完整示例

### int8 分类器：ResNet18

torchvision 的 ResNet18 导出成 ONNX 后，输入是归一化后的图像，NCHW float
1x3x224x224（`model_zoo/npu_open/resnet18/export.py` 会写出这样的文件）。下面的构建
喂入字节，并把 torchvision 的 ImageNet 归一化（以 0..255 为单位）放进模型：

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

- 第一个卷积在 NPU 上直接读取像素；它的 7x7 步长 2 核改为 space-to-depth 拷贝加步长 1
  的卷积。
- CHANGELOG 记录整个网络为一次 NPU 提交。
- 用 MSE 范围和 20 张校准图，该构建在 3,925 张 Imagenette 验证图（1000 类）上 top-1 为
  78.25 %，浮点模型为 77.99 %（CHANGELOG）。这么小的差别是噪声，不是提升。
- 编译器会把 `--calib` 中的图片直接缩放到 224x224。torchvision 评估时先缩放到 256 再
  中心裁剪；要完全按这个方式校准，请把裁剪结果存成 `.npy`（`[1, 224, 224, 3]`，
  uint8）并在列表里列出它们。

### 带校准列表的 int8 检测器：YOLOv8n

rknn_model_zoo 导出的 YOLOv8n 输入为 RGB / 255，1x3x640x640：

```bash
# calib.txt: COCO images that are not in the evaluation set
ls coco_calib/*.jpg > calib.txt

PYTHONPATH=scripts python -m rnpu yolov8n.onnx yolov8n.rnpu \
    --shape 1,3,640,640 --mean 0,0,0 --std 255,255,255 --input-type u8 \
    --precision int8 --calib calib.txt --calib-count 20 --calib-method percentile \
    --sample bus.jpg --ref yolov8n.npz

PYTHONPATH=scripts python -m rnpu.check yolov8n.rnpu yolov8n.npz --repeat 20
```

- **已记录的结果。** CHANGELOG 记录仓库的 int8 YOLOv8n 用的就是这个配方（percentile
  范围，20 张校准图）。对这个 int8 模型，它记录在 471 张不属于任何校准集的 COCO
  val2017 图片上框 AP 为 0.408，浮点模型为 0.411。偏置校正会让 YOLOv8n 的 AP 下降
  （0.406 → 0.301），所以这个配方不用它。
- **退出状态。** 只要有输出的余弦低于 0.999，`rnpu.check` 就以状态 1 退出，int8 输出
  可能达不到这个值。请看每个输出的那一行，或者传 `--min-cos`。
- **Letterbox。** 把帧 letterbox 到 640x640 的应用，喂的像素与列表中被直接拉伸的图片
  文件不同。要完全一致地校准，请把 letterbox 后的帧存成 `.npy`（`[1, 640, 640, 3]`，
  uint8）并列出它们。
- **Sigmoid 分数**保留完整的 [0, 1] 范围，与校准看到的范围无关。
- **姿态头。** YOLOv8n-pose 请加 `--pc-outputs`，它的框和关键点输出由此获得逐通道步长。
  CHANGELOG 记录在 4,409 张测试图上 AP 从 0.4804 升到 0.4924。
- **YOLO11n / YOLO26n**：加 `--int8-linear`，让它们的 PSA 注意力上 NPU。

### fp16 语音 Transformer：Moonshine

`scripts/moonshine_export.py OUT_DIR` 写出 10 秒窗口的编码器
（`moonshine_s_enc_10s.onnx`，音频 `[1, 160000]`）、单步解码器
（`moonshine_s_step_l128.onnx`），以及两个模型各自的输入样本（`enc_sample.npz`、
`step_sample.npz`）。所有输入都是计算出来的张量，按声明形状喂入：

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

- **NPU 承担的部分。** fp16 构建中，规划器会在条件满足时，把线性层、LayerNorm、注意力
  （打分、softmax、取值）和残差求和放到 NPU 上。`rnpu.check` 的 `cpu:` 那一行显示留在
  CPU 上的部分。
- **样本来自真实音频。** fp16 下样本的范围决定查表步长和哪些张量留在 CPU 上，随机或
  静音样本会得到更差的构建。
- **其他模型同理。** 其他语音构建用同样的选项加各自的样本：Kokoro 的各个图用
  `--plain-inputs --input-type f32 --sample`，SenseVoice-Small 用
  `--fix-input x_length=166`。

两个图像输入、fp16、完全合法化（Lite Any Stereo V2，由 `scripts/las2_export.py` 导出；
样本是一个 `.npz`，存放左右两幅 `[1, 384, 640, 3]` uint8 图像）：

```bash
PYTHONPATH=scripts python -m rnpu las2_s.onnx las2_s_640x384_fp16.rnpu \
    --precision fp16 --input-type u8,u8 --mean 0,0,0 --std 1,1,1 --legal all \
    --sample pair.npz --ref las2.npz
```

### 只编译模型的一部分

PP-DocLayout_plus-L 发布的 ONNX 末尾带有后处理，而应用会自己做后处理。发布的构建在
那之前截断：

```bash
PYTHONPATH=scripts python -m rnpu PP-DocLayout_plus-L.onnx pp_doclayout_plus_l_800_fp16.rnpu \
    --inputs image --shape 1,3,800,800 \
    --outputs p2o.pd_op.slice.85.0,p2o.pd_op.slice.86.0 \
    --mean 0,0,0 --std 255,255,255 --precision fp16 \
    --sample page.png --ref doclayout.npz
```

- `--inputs image` 只保留图像输入，模型的其他输入以及只由它们驱动的部分都被去掉。
  `--shape` 给出这个 `--inputs` 张量的形状。
- `--outputs` 指定停在哪两个张量：这里是框 `[1, 300, 4]` 和 logits `[1, 300, 20]`。
- 张量名可以用 Netron 之类的查看器找，也可以用
  `python -c "import onnx; m = onnx.load('model.onnx'); print([o for n in m.graph.node for o in n.output])"`。
- 同样的选项也能把检测头截在 `TopK` 或 NMS 之前。还可以把后端跑不了的节点换成输入：
  把 `RandomNormalLike` 的输出写进 `--inputs`，用 `--shape` 给出形状，由应用喂入噪声。

## 故障排查

### 某个算子退回 CPU，把图切开了

1. **找到它。** 在编译器的节点列表里找不是 `Npu*`、也不是转换的名字，或者看
   `rnpu.check` 的 `cpu: ... nodes (...)` 一行。`--profile` 显示每一步的耗时。
2. **弄清原因。** 节点不满足[算子覆盖](#算子覆盖)中的某个条件时，规划器就把它留给
   CPU。常见原因：
   - 特征图宽或高超过 2047，核超过 16，步长超过 7，填充超过 15；
   - int8 下的空洞卷积或分组（非深度可分离）卷积；
   - 权重放不进卷积缓冲区；
   - 拼接的通道偏移不是 16（int8）或 8（fp16）的倍数；
   - 整数张量；
   - fp16 下样本上超过 32768 的张量；
   - 查表激活的输出需要超过 2^-4 的步长。
3. **可以尝试：**
   - fp16：`--legal all`，给有代表性的 `--sample`，对超出查找表范围的激活用
     `--gate-step-max`。
   - int8 的 Transformer：`--int8-linear`。SE 模块：`--int8-se16` 或 `--int8-gates`。
   - 以更简单的形式重新导出模型：静态形状，opset 17 或更新（原生 LayerNorm），图中
     不带后处理。
   - CPU 部分无法避免、而 NPU 部分被切成许多小段时，用 `--npu-until` 把前端交给 NPU、
     其余交给 CPU。一个流式关键词检测模型因此从 94 个 NPU 段、9.2 ms 变为 1 个段、
     4.7 ms（OPEN_NPU.zh.md）。
   - 改用 fp16 构建代替 int8，或者反过来：两者的覆盖范围不同。

### 精度太低

按顺序逐项排查，每一步先用 `rnpu.check`，再用任务指标检验：

1. CPU 参考对吗？`--precision cpu` 构建应得到余弦 1.000000。若不是，请报告这个模型：
   问题不在量化。
2. 输入约定对吗？检查 `--mean` / `--std`（单位与喂入数据相同：`u8` 为 0..255）、
   `--bgr`、`--input-type`，以及模型要的是 NHWC 图像还是按声明形状的输入。
3. 校准数据有代表性吗？预处理与应用一致吗（letterbox 或裁剪请用 `.npy`）？与评估图片
   分开了吗？
4. 范围方法：用 `percentile` 或 `mse` 代替 `minmax`；深度可分离网络加 `--equalize`。
5. 用 `--sensitivity 8` 看是否少数几个算子占主导。若是，用 `--fp16-ops N`、
   `--float-outputs` 或 `--pc-outputs`。
6. `--bias-correct 8`，只有任务指标提升时才保留。
7. fp16：给有代表性的 `--sample`；GELU 或 SiLU 输出较大时试 `--gate-step-max`（例如
   2^-8）。MobileSAM 的编码器因此从余弦 0.99888 提高到 0.99991（OPEN_NPU.zh.md）。
8. 用 `rnpu.trace` 找出第一个偏离的张量。int8 下，`rnpu.opcheck` 能看出 NPU 卷积算出的
   是否就是它的整数所决定的结果。
9. 改用 fp16 构建。

### 编译很慢或内存不足

- **校准**在每个校准输入上运行浮点模型，并把每个张量都作为输出保留；`minmax` 跑一遍，
  `percentile` 和 `mse` 跑两遍。所有输入也都留在内存里。可以减小 `--calib-count`，或换
  一台内存更大的机器编译：`.rnpu` 与机器无关。
- **`--sensitivity N`** 和 **`--fp16-ops`** 对每个输入、每个 NPU 算子都要把伪量化网络跑
  一遍，`--fp16-ops` 至少用 8 个输入。**`--bias-correct N`** 对每个卷积深度跑一遍。大模型
  上请用小的 N，非必要不用。
- **fp16 合法化**要对图做多次规划（至多四轮，有改写被拒时尝试次数更多），每次规划都用
  onnxruntime 跑一遍样本。`--legal 0` 跳过它，代价是没有这些改写。
- **onnxruntime 没有内核的算子**会退回 ONNX 参考求值器，慢得多。尽量用标准算子重新
  导出。
- fp16 的统计量已经在图内计算，所以样本那一次运行只需要一次推理的内存。据 CHANGELOG
  记录，Kokoro 的解码器因此从 15 GB（被系统杀掉）降到 1.9 GB。

### 形状问题

- **没给 `--shape` 时，动态维度变成 1**，这通常不是你想要的。每个输入按输入顺序给一次
  `--shape`。
- **所有形状都是静态的。** 一个构建只能跑它编译时的形状。可变长度的数据，每种尺寸编一个
  构建并做填充（Kokoro 发布了 256 帧和 512 帧两个构建）。长度类输入用 `--fix-input`。
- **不是图像的 4 维输入**，若不给 `--plain-input` / `--plain-inputs`，仍会按 NHWC 喂入。
  症状是数值错误，两个维度恰好相等时甚至不会报错。
- **`--mean / --std need C values`**：要么给一个值，要么每个通道正好一个。
- **`--inputs T: give its shape with --shape`**：作为输入的计算张量需要给出形状。
- **`--inputs T: nothing reads it`**：裁剪后这个输入没人用了，检查张量名。
- **batch 大于 1**：int8 下卷积要求 batch 为 1，否则在 CPU 上运行。fp16 下，2 到 8 的
  batch 经过逐元素算子时会展开。
- **`rnpu.check` 报 `outK: N values, expected M`**：参考文件与构建对某个形状看法不一。
  用同一组选项重新生成两者。

## .rnpu 文件

编译器写出一个二进制文件：开头是字节 `RNPU` 和一个小端 u32 格式版本号，之后是一棵带
标签的值树（`mpack.py`），包含模型的输入、输出、张量和节点。版本号为 3；当某个 64 KiB
或更大的权重块重复出现、只存一份时为 4（Kokoro 中 ALBERT 重复使用的层）。所有形状都是
静态的，NPU 节点带有它们的整数或 fp16 权重及量化参数，CPU 节点保留 ONNX 算子名和已解析
的属性。在 Python 中，`rnpu.mpack.loads(open(path, "rb").read())` 返回这棵树，便于查看。
文件格式，以及运行时如何加载和调度它，见 [NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)。

文件里的 `compiler` 是生成它的 RCDL 版本。新编译器的文件如果会让旧版 RCDL 算错，
就会用更高的格式版本号，旧版会拒绝加载并说明原因。

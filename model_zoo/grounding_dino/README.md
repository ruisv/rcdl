# GroundingDINO（开放词汇检测，词表在导出时固化）

GroundingDINO 固定输出 900 个查询，每个查询给出一个框和**文本提示词各 token**
一个 logit——不是按类别给分。提示词中某个短语的得分，是它 token 区间内最大的
token 概率，所以模型检出的就是提示词所说的东西：`person`、`bus`、
`traffic light`、`red helmet`……

RCDL 运行 tiny 版本（`IDEA-Research/grounding-dino-tiny`，Apache-2.0，HuggingFace
的 `GroundingDinoForObjectDetection`：Swin-T 主干、900 个查询、256 个文本
token、800×800 输入），走自己的 NPU 运行时。同一导出管线也支持
**MM-Grounding-DINO**（`openmmlab-community/mm_grounding_dino_*`，Apache-2.0，
同一架构、更多训练数据，指标更强，见下文 [MM-Grounding-DINO](#mm-grounding-dinoopenmmlab-community-同一管线更多数据)）。任务类是
`GroundingDinoDetector`
（Python 中为 `engine.grounding_dino_detector()`），见
[`docs/API.md`](../../docs/API.md) 和 [`docs/CPP_API.md`](../../docs/CPP_API.md)。

## 提示词在导出时固化

GroundingDINO 的文本塔是 BERT。板端 NPU 运行时接收的是图像字节而不是 token id，
而且 BERT 本来也不适合它。所以文本塔**只在转换主机上跑一次**，导出的模型只含
图像一侧——主干、特征增强器、解码器和两个头——并把提示词的文本特征、token
掩码、position ids 和文本自注意力掩码固化为常量：

```
inputs   pixel_values   [1, 3, 800, 800]  float32  RGB，ImageNet mean / std
outputs  logits         [1, 900, 256]     float32  sigmoid 之前的 token 相似度
         pred_boxes     [1, 900, 4]       float32  相对输入的 cx, cy, w, h（0..1）
```

换提示词就是换一次导出（一个新的 `.rnpu`），与 YOLOE 的词表属于转换期参数
是一个道理。

每个短语的 token 区间——它的词片在 256 个 token 序列里的位置——取决于 BERT
分词器，无法从模型文件里恢复，因此导出器把它作为 `<stem>.prompt.txt` 写在模型
旁边：

```
# GroundingDINO prompt: <begin> <end> <label> (token span, end exclusive)
1 2 person
3 4 bus
```

对 `person bus`，caption 是 `person. bus.`，分词为
`[CLS] person . bus . [SEP]`：`person` 是 token 1，`bus` 是 token 3。RCDL 读取
这个边车文件（`GroundingDinoPrompt::fromFile`），检查每个 span 都在模型的
token 数以内，并在每个短语自己的 span 上取分——即收尾分隔符之前的连续词片，
与 GroundingDINO 自带的 `get_phrases_from_posmap` 一致。

## 导出 ONNX

在装有 `torch`、`onnx`、`onnxruntime`（CPU 版要带 `GridSample`，如 1.32）和
`numpy` 的主机上。GroundingDINO 要求 `transformers` ≥ 4.45
（`GroundingDinoForObjectDetection`），**MM-Grounding-DINO 要求 ≥ 4.55**：
`mm_grounding_dino` 模块在 4.54.1 中仍不存在，4.55.0 才加入。导出脚本会镜像
HF 的私有图像侧模块和掩码，请在独立的转换环境里固定已验证的
`torch`/`transformers` 版本，不要依赖无上限的最新版。

```bash
python model_zoo/grounding_dino/export_onnx.py \
    --model IDEA-Research/grounding-dino-tiny \
    --labels person bus \
    --out grounding_dino_tiny_person_bus.onnx \
    --verify-image data/images/bus.jpg \
    --verify-tensors grounding_dino_tiny_person_bus_bus_ref.npz
```

脚本会打印 caption、每个短语的 token 区间，检查“只含图像侧的包装模型”与
HuggingFace 原始模型的结果一致（按保留的检测框比较，框差 / 分数差均有容差；
见下文关于两阶段 topk 的说明），带 `--verify-image` 时再比较一张真实图像上的
检测结果。带 `--verify-tensors` 时保存浮点模型的输入和原始输出，供板端对照
（`data/grounding_dino/` 里存的是 `bus.jpg` + `person bus` 这份：默认阈值下
4 个 person、1 个 bus）。

导出脚本会拒绝两类提示词错误：总 token 数超过模型的 `max_text_len`（截断会悄悄
丢掉短语），以及标签本身包含 `.` 或 `?`（它们是 GroundingDINO 的短语分隔符）。

导出中有两点需要知道，脚本都已处理：

- **可变形注意力的采样网格。** HuggingFace 用 float64 构造网格。ONNX Runtime
  的 CPU `GridSample` 和 NPU 都只接受 float32，且 opset 17 把模式名写作
  `bilinear` 而 PyTorch 2.9 写的是 `linear`。导出时把网格转成与数值同 dtype，
  并统一模式名；不做这两步，图能编译成功，但会在第一个可变形注意力层出错。
- **填充 token。** 原始对比头的填充位置是 `-inf`。解码器从不读这些位置（短语
  span 在填充前就结束），但编译到 fp16 的图里出现 `-inf` 常量容易溢出，所以
  导出用有限下界（`-1e4`）。两阶段 proposal 的 topk 不变：它只在有效 token
  上取最大值。

脚本还会把全 1 常量掩码的 resize（`F.interpolate`）直接写成常量而不是 `Resize`
节点。若保留为节点，`scripts/rnpu` 会用 ONNX 的参考实现去折叠它，那个 Python
循环在 800×800 掩码上要跑好几分钟。

### 为提速改写了两处注意力前向

导出包装模型在 `with fast_attention_paths():` 中把 HuggingFace 的两个注意力
前向替换为数学等价的写法，减少逐元素搬运（只影响导出的图，原始模型校验仍走
原始实现）：

- **可变形注意力按层累加。** 原始实现把 4 层的采样值 `stack` 成一个
  `[heads, head_dim, queries, levels*points]` 的大张量（800×800 下每层数百 MB）
  再乘权重求和；改写后逐层乘权重累加，省去一次整块复制。
- **融合注意力去掉冗余的预平移和恒为空的掩码。** 原始实现在每个 softmax 前
  先减全局最大值并裁剪到 ±50000（那是给 fp16 CUDA kernel 的数值保护；softmax
  本身平移不变且自带行最大值归约），并在图像键方向做一次全 False 的
  `masked_fill`。改写只保留文本键掩码（常量，填充位置用 `-1e4`）。

导出图节点数从 5,817 变为 6,238（`Concat` 204→138，`ReduceMax` 13→1），板上
单帧耗时从 6.8 s 降到 5.8 s，检测结果与浮点模型一致。

在此基础上，可变形注意力又把“采样点”轴放到“查询”轴前面（`fast_ms_deform_attn`），
使 `GridSample` 的输出按点连续、沿内层保留轴归约，而不必逐标量归约尾部轴；
这一版导出（下文称 v7）与浮点模型的 5 个检测框差 8.559e-05、分数差 7.048e-05。

## 编译到开放 NPU 后端

```bash
PYTHONPATH=scripts python3 -m rnpu grounding_dino_tiny_person_bus.onnx \
    grounding_dino_tiny_person_bus_fp16.rnpu \
    --shape 1,3,800,800 --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
    --precision fp16 --sample data/images/bus.jpg \
    --ref ref_bus.npz
```

mean / std 是 0–255 单位下的 ImageNet 数值：输入是 RGB u8 NHWC，归一化在模型
内部完成。（不传 `--bgr`：`bus.jpg` 与归一化后的像素都是 RGB，与 RCDL 的
`model_input="rgb888"` 对应。）

编译出的模型是 fp16：v7 图编译后 5,362 个节点，其中 2,503 个 NPU 算子
（293 段）、2,728 个 CPU 节点，含 48 个 `GridSample`（可变形注意力）和
DETR 家族模型常见的 reshape / transpose 流量；101.1 MB NPU 张量、269.5 MB
CPU 张量。
`--sample` 把样例喂给 onnxruntime 里的浮点模型，`--ref` 保存其输出，供板端
`rnpu.check` 对照（见 [`docs/NPU_COMPILER.md`](../../docs/NPU_COMPILER.md)）。
在主机 CPU 上编译约两分钟，大部分时间花在那一次测量激活范围的 onnxruntime
运行上。

### 编译与运行时的提速

RK3588 上把单帧耗时从 6.8 s 降到约 4.45 s，除导出层的两处注意力改写外还做了三处：

| 改动 | 作用 | 实测 |
|---|---|---|
| `scripts/rnpu/ir.py` 的 `unroll_batch` 只展开模型输入自带的 batch | 图中间由 `Reshape` 拉出的 4/8 个注意力头不是调用方给的批，展开它会把每层 13294×256 的分数逐头整块复制（`Split` 178→6、`Concat` 139→62、CPU 张量 412→269.5 MB） | `.rnpu` 6,238→5,314 节点，5.8→5.34 s |
| 导出层 `fast_ms_deform_attn` 点轴在前 | `GridSample` 输出按点连续，点上的归约落在保留的内层轴（CPU 尾轴逐标量归约 447→139 ms） | 5.34→约 5.0 s，`.rnpu` 5,362 节点 |
| `src/npu/cpu_ops.cc` 的 `buildGridSample` 把偏移和四个双线性权重提到通道循环外 | 48 个 `GridSample` 的内部循环去掉每通道的边界判断与重复计算 | `GridSample` 930→426 ms，端到端约 4.45 s |

`unroll_batch` 的守卫有主机测试（`tests/test_rnpu_graph_forms.py`），`GridSample`
的新内核与参考公式有 72 组 CPU 算子测试（`tests/native/npu_grid_sample_test.cc` /
`tests/test_npu_grid_sample.py`，覆盖 bilinear / nearest、三种 padding、
`align_corners` 和 1 像素边界；最大差 2.38e-07，为乘加融合带来的舍入差别）。

把 `.rnpu` 放到 `models/`，边车文件放在它旁边并保持**同一主文件名**：

```
models/grounding_dino_tiny_person_bus_fp16.rnpu
models/grounding_dino_tiny_person_bus_fp16.prompt.txt
```

## 板端使用

```python
import cv2, rcdl

det = rcdl.Engine("models/grounding_dino_tiny_person_bus_fp16.rnpu") \
          .grounding_dino_detector()          # 提示词取模型旁的边车文件
img = cv2.imread("bus.jpg")
for d in rcdl.detect_grounding_dino(det, img):
    print(det.prompt.label(d.class_id), d.score, d.x1, d.y1, d.x2, d.y2)
```

`grounding_dino_detector()` 默认读 `<模型主名>.prompt.txt` 边车；也可以传
`GroundingDinoPrompt` 或路径覆盖。默认参数：`box_thresh=0.35`、
`text_thresh=0.25`、`max_dets=300`、`model_input="rgb888"`。图像**直接拉伸**
到 800×800（不做 letterbox，与训练一致），框坐标换算回源图像素。没有 NMS——
这是 DETR 系列的头。

`tests/test_grounding_dino_board_py.py` 是板端测试：`bus.jpg` 上的 5 个检测
对照浮点模型（`data/grounding_dino/grounding_dino_tiny_person_bus_bus_ref.npz`），
要求 IoU > 0.97、分数差 < 0.03，并在单核与三核上各验证一遍。

### RK3588 实测

RK3588（8 核，RKNPU 驱动，`--precision fp16`，单 NPU 核，RCDL 0.15.0 构建，
2026-12-31，`bus.jpg` 810×1080）：

| | |
|---|---|
| `.rnpu`（fp16，v7 + 新 `GridSample`） | 4.45 s/帧，预热后（优化轨迹：6.8 → 5.8 → 5.34 → 5.0 → 4.45 s） |
| `bus.jpg` 上的检测 | 5 个（4 个 person、1 个 bus），与浮点模型相同的 5 个 |
| 与浮点框的 IoU | 0.9928 – 0.9970 |
| 分数差（对比浮点） | ≤ 0.0621 |
| 框差（对比浮点） | ≤ 0.9 px |

用 15 张图（5 张标准验证图 + 10 张极限图：纯白/纯黑/纯灰/过曝 2.2×/欠曝
0.1×/噪声/棋盘/条纹/渐变/直方图均衡）对照 HuggingFace 浮点模型：
`bus`、`zidane`、`bus_bright`、`bus_dark`、`bus_x2.2`、`bus_x0.1`、
`checker`、`equalized` 全部检测级一致（配对 IoU ≥ 0.9872，10 张极限图
最小 IoU ≥ 0.9952、最大分数差 ≤ 0.0451），纯色与噪声图均为 0 检测。`bird.jpg`
多出一个 `person 0.398`（与浮点参考不符）：两阶段 proposal 的 topk 会把阈值
边界附近的查询换掉，这个 fp16 边界多检在 v4–v7 各版构建中都存在。

另一台 RK3588 板（内核 6.1 + DRM `rknpu` 驱动）部署同一份 v7 `.rnpu` 和
新 CPU 内核复测：5 张标准图与 10 张极限图的检测结果和逐框数值与上表
完全一致（连 `bird.jpg` 边界多检的框都逐位相同：`person 0.398`，框
[238.6, 63.6, 396.3, 336.8]），15 张图 14 张检测级一致；单帧 5.8 – 6.0 s
（NPU 段 1.25 s 与上表相同，CPU 段慢约 1.4 s），板端 GroundingDINO
测试 4/4 通过。改写前的构建在同板上是 9 – 10 s/帧：提速同样成立。

关于这处边界多检的两项对照实测：

- **校准样例。** 过曝的 `bus_x2.2.png` 作 `--sample` 能把激活表不足 6× 倍率
  的警告从 5/12 降到 4/12，但 `bus_x2.2` 上反而多出一个 `person 0.361`；
  因此仍用 `bus.jpg`。
- **阈值。** 把 `box_thresh` 从 0.35 提到 0.40 可以消掉 `bird.jpg` 的多检，
  但会漏掉 `checker.png` 的 `person 0.388`（15 张图仍是 14 张一致），所以
  默认阈值不变；需要压低误报的应用可自行按场景调阈值。

CPU 一侧仍占大头：NPU 部分约 1.25 s，融合注意力与 48 个可变形注意力
`GridSample` 节点及其周边的 scatter / gather / reshape / transpose 流量留在
CPU 上（逐算子 profile 之和约 3.6 s：MatMul 831 ms、Transpose 522 ms、
NPU↔CPU 传输 753 ms、Softmax 272 ms、`GridSample` 426 ms，其余是 Mul /
ReduceSum / Add 等）。低分查询的原始
logits 和框可能比保留下来的检测差得多：两阶段 proposal 的 topk 会把正好落在
截断边界上的查询换掉，而它们远低于阈值。这是用来端到端验证任务的转换，不是
实时构建。

### 与 RKNN2 的对比

同一块 RK3588 上用 rknn-toolkit2 的既有集成（cosmo-edge 的 8 输入切分 encoder
+ 自定义 CPU GridSample 算子 + 独立 CPU decoder）跑同一模型：encoder
`rknn_run` 12.1–12.3 s（librknnrt 2.3.2 + 自定义算子，2026-12-31 复测），
decoder 约 1.1 s，端到端约 13.2–13.5 s。rknn-toolkit2 2.5.0 的 GridSample
(GPU) 支持只对 `--op-target` 专门转换的 GPU 模型生效：标准转换模型在 2.5.0
运行时上仍报 "Unsupport CPU op: GridSample"（无法原生运行），且 GPU 路径实测
（12.5–25.9 s）反而慢于 NPU + 自定义算子路径。对比细节见 cosmo-edge-css 的
《RK3588-DINO-RCDL-vs-RKNN2框架对比-20261231》。RCDL 端到端约 4.45 s，约快
3 倍，且不需要模型切分与自定义算子代码。

## MM-Grounding-DINO（openmmlab-community：同一管线，更多数据）

`openmmlab-community/mm_grounding_dino_*`（Apache-2.0）与 GroundingDINO tiny
同架构——Swin 主干、BERT 文本塔、900 查询、256 token、800×800——训练数据
更多（O365/GoldG/V3Det/Cap4M），各基准全面更高（tiny 的 COCO 0-shot 50.4 vs
48.4，LVIS +12.6）。与 GroundingDINO 唯一的数学差异在对比头：匹配值除以
`sqrt(d_model)` 并加每层一个可学习的 bias，导出器把它们折进烘焙常量。
两个家族都使用英文 BERT 分词器；非英文或词表外提示词会得到 `[UNK]` 警告
（或让导出结果静默变差），要用其他语言需换多语言文本塔，而不是只改标签文件。

```bash
python model_zoo/grounding_dino/export_onnx.py \
    --model openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det \
    --labels person bus \
    --out mm_gd_tiny_person_bus.onnx \
    --verify-image data/images/bus.jpg \
    --verify-tensors mm_gd_tiny_person_bus_bus_ref.npz

PYTHONPATH=scripts python3 -m rnpu mm_gd_tiny_person_bus.onnx \
    mm_gd_tiny_person_bus_fp16.rnpu \
    --shape 1,3,800,800 --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
    --precision fp16 --sample data/images/bus.jpg --ref rnpu_ref_bus.npz
```

`base_all`（Swin-B，window 12、depths 2,2,18,2）与各数据组合 checkpoint 走
同一条命令，只换 `--model`：**主机侧导出与编译链已验证架构兼容**（用 `base_all`
配置的随机权重：ONNX 导出 wrapper/ORT 形状同 tiny、数值有限；fp16 `.rnpu` 编译
成功 6080 节点、1.46k NpuConv），但 Swin-B 的**真实结果尚未实测**——无真实
checkpoint、无精度/耗时数据。板端模型、prompt 边车、任务类与 GroundingDINO 的
逐字节兼容。

**阻塞（`base_all` 真实权重获取）**：主机 HF 缓存
`models--openmmlab-community--mm_grounding_dino_base_all` 里只有一个约
808 MB 的 `*.incomplete` blob 与若干配置/分词器文件（snapshot 里的
`config.json` 等为 0 字节），即 Swin-B 权重从未完整下载，无 safetensors、无
可加载 checkpoint。主机 `C:` 仅剩约 2.5 GB，板端 `/dev/shm` 剩约 3.0 GB，而
Swin-B 的导出 ONNX 预估远超这两个余量，故**本轮未下载/导出/上板**。

**可执行步骤**（资源具备后，按顺序）：
1. 下载真实权重：
   `huggingface-cli download openmmlab-community/mm_grounding_dino_base_all`
   （需约 1 GB 以上磁盘，并补全当前 `.incomplete` 的分片；先确保 `C:` 有 ≥ 6 GB）。
2. 主机导出 ONNX + 真实 checkpoint 校验（命令同 tiny，`--model` 指向
   `base_all` 的 safetensors；见上文导出与 `--verify-tensors`）。
3. 主机编译 fp16 `.rnpu`（`python -m rnpu ...`；Swin-B 图更大，需确认主内存
   与 onnxruntime 校准不超限）。
4. 板端上板：拷贝 `.rnpu` 到 `/dev/shm`（或用网络盘），用
   `tests/test_mm_grounding_dino_board_py.py` 与
   `evaluate.py eval`/`bench` 对照浮点参考测精度与性能。
5. 把结果（P/R/F1、单/三核耗时、峰值 RSS）回填到本节与
   `results_mm_gd_tiny_*.json` 旁的 `results_mm_gd_base_*.json`。

### RK3588 实测（2027-01-01，192.168.111.3，RCDL 本分支源码构建，gcc 10.2.1）

| | |
|---|---|
| `.rnpu`（fp16，单 NPU 核） | 4.45 s/帧（3 次：4.45 / 4.38 / 4.43 s），NPU 段 1.24 s —— 与 GroundingDINO tiny v7 同级 |
| `rnpu.check`（bus.jpg，对浮点 ONNX） | logits cos **1.000000**（900×256 全量）；boxes 的离群项只出现在两阶段 topk 截断边界的低分查询上（与 GroundingDINO 同现象） |
| `bus.jpg` 板端 E2E（`tests/test_mm_grounding_dino_board_py.py`） | **5/5 通过**：与浮点模型相同 5 个检测（4 person、1 bus，配对 IoU > 0.97、分数差 < 0.03）；三核与单核一致 |
| `zidane.jpg` | 2 个 person：板端 `0.731`@[119.8,201.2,1154.3,719.6] / `0.645`@[746.8,40.8,1154.3,719.5]，浮点 `0.737`@[119.9,201.2,1154.2,719.6] / `0.677`@[747.1,40.8,1154.1,719.5]（分数差 ≤ 0.033，配对 IoU ≥ 0.998，坐标差 ≤ 0.4px） |
| `bird.jpg` | 1 个 person：板端 `0.545`@[238.2,63.9,396.3,337.4]，浮点 `0.548`@[238.2,63.9,396.3,337.4]（IoU 0.995，分数差 0.003；单核与三核一致）。三图参考 `data/grounding_dino/mm_gd_tiny_person_bus_multi_ref.npz` 由同一测试逐框覆盖 |

板端构建注意：gcc 10 的 libstdc++ 没有浮点 `std::to_chars`，本仓库
`src/llm/json_text.h` 已加 `__cpp_lib_to_chars` 回退（pySci）。

耗时分布（`--profile-all` 汇总，总 4465 ms）：NPU 段 1242 ms；融合注意力
（6 层双向注意力，CPU 上的 MatMul/Transpose/Softmax 及其 CpuToNpu/NpuToCpu）
约 1294 ms，占 ~29%。这部分能否上 NPU 由 `scripts/rnpu/npu.py::_attention`
识别，本分支做了两件事：

**① 已实现：查询列带分割（`M>8191` 的标准注意力现在能融合）。**
`attn_hw`（`npu.py:220`）只把 `2≤M≤8191` 当作一行像素，`M=13294` 超限回
`None`，于是 `_attention` 从不建 attention Op。现已新增 `attn_bands(M)`
（`npu.py`）把 M 个查询拆成若干宽度 ≤8191、逐查询独立的列带，并把
`__main__.py` 的 plain attention 发射改为按列带循环（每带一个完整 attention
段，Q 行偏移与输出写回偏移按带累加；softmax 沿 key 轴、逐查询独立，故分带
在数学上等价）。该改动**只对 `M>8191` 生效**：`M≤8191` 仍返回单带
`[(0,M)]`，发射的 tensor 名与节点与原路径逐字一致（用合成 `M=13294` 标准
注意力在主机编译验证：成功发射 2 个 band，32 节点；`M=400` 单带 16 节点且
无 band 后缀；`git diff` 下原路径未变）。

**② 已核实仍阻塞：MM/tiny 的多模态注意力与文本自注意力不能被 `_attention`
增量融合。** 用主机真实 MM ONNX（`mm_gd_tiny_person_bus.onnx`）经
`ir.load + probe + simplify` 实查图结构（`_attention`/`_heads_source` 的
ground-truth 判定）：
- 多模态 `encoder_attn` / `fusion_layer/attn` / `deformable_layer/self_attn`
  （共 18 层）的 K 都是**常量**（`fusion_layer/attn` 的 layer.0 或可变形
  `sampling_offsets` 链，`[1,13294,256]×[256,128]` 之类），触发 `_matmul_dyn`
  的 `g.is_const` 拒绝；`fusion_layer/attn` 的 layers.1-5 的 scores 还有多个
  消费者或被 `Where` 遮挡，`_attention_rest`（要求恰好一个 Softmax 消费者）
  也拒绝。
- backbone `conv_encoder` 是**窗口注意力**（12 层）：`[841,3,49,32]×[841,3,32,49]`
  等，batch = 窗口×头 >64，被 `_matmul_dyn` 拒绝。
- 文本塔 `text_enhancer_layer/self_attn`（6 层）是标准 `Q@K^T`，但掩码
  `/encoder/layers.N/text_enhancer_layer/Mul_output_0`（`[1,4,256,256]`）
  **沿查询轴真逐行不同**（254 unique rows，因果/padding 随位置变），是最
  **不是**按 key 偏置，正确保持 CPU。

**③ 已实现：查询无关的广播掩码折叠（`encoder_attn_text` 6 层现在能融合）。**
解码器的文本交叉注意力 `encoder_attn_text`（6 层，`[1,8,900,32]×[1,8,32,256]`）
带掩码 `/decoder/Mul_output_0`（`[1,8,900,256]`），导出时广播成查询全形，但
**沿查询轴恒为常数**（unique M-rows=1）——是文本 padding 掩码广播后逐查询
相同。softmax 按查询独立，逐行相等意味着把整行加到每个查询等价于只加一行；
`_attention` 新增：常量掩码沿查询轴（`-2`）逐行相同时折叠成 `[...,1,N]` 按
key 偏置再融合。该改动**只新增**融合：查询相关掩码（如 `text_enhancer`）不
折叠、仍返回 `None`，不会误融。真实 MM 编译后 `Softmax 49→43`（−6，正对
这 6 层交叉注意力）、`NpuDpu`/`NpuConv` 增加、`CpuToNpu`/`NpuToCpu` 各 −102；
板端 `tests/test_mm_grounding_dino_board_py.py` 5/5、`rnpu.check` 不变。

**这意味着**：①（列带）与③（掩码折叠）落地后，`encoder_attn_text` 6 层已
上 NPU；但 `self_attn`（文本塔，查询相关掩码）、`encoder_attn`/`fusion_layer`/
`deformable_layer`（常量 K/多消费者/可变形）与 backbone 窗口注意力（batch>64）
仍在 CPU。板端实测这 6 层交叉注意力很小（`M=900,K=32,N=256`），端到端提速
仅约 0.5–1.3%（NPU 段 1242 ms 中占比小，端到端大头在预处理/后处理）。要再
提速需在编译器额外「放宽 batch>64 的窗口注意力」+「分解多消费者 scores」+
「为常量 K / 可变形结构建识别路径」，三者都是正确性敏感且改动面大的工作。

**上板前必须先验证**：若日后实现 ②，先导出真实 MM ONNX（见上文导出命令），
在主机用 `scripts/rnpu` 编译，再用 `evaluate.py eval --ref
data/grounding_dino/mm_gd_tiny_person_bus_multi_ref.npz` 在板端把融合后的
输出与浮点参考逐框对（P/R/F1），确认改装不破坏精度后再合入。

### 可复现评测（`evaluate.py`）

`model_zoo/grounding_dino/evaluate.py` 在板端对真实 `.rnpu` 做可复现的精度与
性能测量，数据来自浮点参考张量（`--verify-tensors` 保存的
`mm_gd_tiny_person_bus_multi_ref.npz`）与真实图像。两个子命令：

```bash
# 精度：阈值扫描 + IoU 匹配 + 负样本
PYTHONPATH=build:python python model_zoo/grounding_dino/evaluate.py eval \
    --model ~/mm-gd-src/mm_gd_tiny_person_bus_fp16.rnpu \
    --ref ~/mm-gd-src/data/grounding_dino/mm_gd_tiny_person_bus_multi_ref.npz \
    --images ~/mm-gd-src/data/images --out /dev/shm/mm_gd_eval.json
# 性能：单/三核、冷/热、p50/p95、端到端、峰值 RSS
PYTHONPATH=build:python python model_zoo/grounding_dino/evaluate.py bench \
    --model ~/mm-gd-src/mm_gd_tiny_person_bus_fp16.rnpu \
    --image ~/mm-gd-src/data/images/bus.jpg --out /dev/shm/mm_gd_bench.json
```

参考解码与 C++ 任务 `decodeGroundingDino` 完全一致：短语得分 = span 内最大
sigmoid token 概率，`>=` 同时满足 text 与 box 阈值才保留，框按源图像素换回。
`eval` 把浮点参考在名义阈值下解码为真值，把板端在扫描的 `box_thresh` 下的检测
按同短语 IoU（默认 ≥ 0.5）贪心匹配，逐图统计 TP/FP/FN 与 precision/recall/F1，
并在纯色与随机噪声图上统计误检。

板上基线（2027-01-01，`192.168.111.3`，本分支源码构建，gcc 10.2.1）：
`results_mm_gd_tiny_eval.json` / `results_mm_gd_tiny_bench.json`。

| | |
|---|---|
| eval 整体（参考阈值 0.35，IoU≥0.5） | 真值 8（bus.jpg 5 + bird.jpg 1 + zidane.jpg 2），板端 8/8 TP，P=R=F1=1.0；纯色/噪声 0 检测 |
| 阈值扫描 | box_thresh∈{0.25…0.50}。bus.jpg 在 ≥0.45 时 1 个 person 掉出（分数落入 [0.40,0.45)），recall 0.8 / F1 0.889；其余图与其余阈值全 1.0 |
| bench 单核（core0，hot，10 次） | 中位 4461.6 ms，均值 4465.6 ms，p95 4518.1 ms；cold 4492.4 ms |
| bench 三核（all，hot，10 次） | 中位 4037.2 ms，均值 4041.1 ms，p95 4119.2 ms；cold 4047.8 ms（三核约快 9.5%） |
| 峰值 RSS | 1616.2 MB |

## 测试

- `tests/test_grounding_dino.py` —— C++ 纯解码器和提示词解析器，对照 numpy
  参考实现（编译 `tests/native/grounding_dino_driver.cc`，任何有 C++17
  编译器的环境都能跑）。
- `tests/test_grounding_dino_py.py` —— 同一套断言走编译后的 Python 模块
  （`decode_grounding_dino`、`GroundingDinoPrompt`）。
- `tests/test_grounding_dino_board_py.py` —— 上面的板端测试，没有 `.rnpu`
  时跳过（可用 `RCDL_GROUNDING_DINO_MODEL` 指定路径）。

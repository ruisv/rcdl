<h1 align="center">RCDL<br><sub><b>R</b>eal-Time <b>C</b>ompute for <b>D</b>eep <b>L</b>earning</sub></h1>
<h3 align="center">端侧与物理 AI 开发框架</h3>
<p align="center"><b>用 C++、Python 或 ROS 2 为机器人、智能相机和边缘设备开发本地视觉与语音交互应用。当前支持 Rockchip RK3588（含 RK3588S）和 RK3576。</b><br>
统一的 C++ / Python API：VPU 硬件编解码 → RGA 硬件预处理 → NPU 推理 → 后处理，整条链路零拷贝。<br>
大模型也在 NPU 上：对话、看图、工具调用、整页文档解析，带 OpenAI 兼容服务。<br>
<b>NPU 这一层是自研的：编译器、量化工具、运行时、内核驱动，全部开源；官方 <code>.rknn</code> 也能直接加载。</b></p>

<p align="center">
<a href="https://github.com/ruisv/rcdl/releases"><img src="https://img.shields.io/github/v/release/ruisv/rcdl?color=2ea44f" alt="release"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="license"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
<img src="https://img.shields.io/badge/python-3.10%E2%80%933.14-3776AB.svg" alt="python">
<img src="https://img.shields.io/badge/platform-RK3588%20%C2%B7%20RK3588S%20%C2%B7%20RK3576-0A7BBB.svg" alt="platform">
<img src="https://img.shields.io/badge/tested%20on-RK3588%20%C2%B7%20RK3576-2ea44f.svg" alt="tested on RK3588 and RK3576">
<a href="model_zoo/README.md"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-FFD21E.svg" alt="models on Hugging Face"></a>
</p>

<p align="center"><a href="README.en.md">English</a> | <b>简体中文</b></p>

<p align="center"><a href="https://rcdl.org/">官网</a> · <a href="https://docs.rcdl.org/">使用文档</a> · <a href="mailto:support@rcdl.org">support@rcdl.org</a></p>

<p align="center"><a href="#安装">安装</a> · <a href="#快速上手">快速上手</a> · <a href="#支持的任务">支持的任务</a> · <a href="#性能">性能</a> · <a href="#模型">模型</a> · <a href="#文档">文档</a> · <a href="#社区交流">社区交流</a></p>

| | | |
|:--:|:--:|:--:|
| <img src="benchmarks/figures/det.jpg" width="260"> | <img src="benchmarks/figures/instance_seg.jpg" width="260"> | <img src="benchmarks/figures/pose.jpg" width="260"> |
| 检测 | 实例分割 | 姿态 |
| <img src="benchmarks/figures/depth.jpg" width="260"> | <img src="benchmarks/figures/ocr.jpg" width="260"> | <img src="benchmarks/figures/open_vocab_prompts.jpg" width="260"> |
| 单目深度 | OCR | 开放词表检测 |
| <img src="benchmarks/figures/vlm.jpg" width="260"> | <img src="benchmarks/figures/doc_parse.jpg" width="260"> | <img src="benchmarks/figures/llm_tools.jpg" width="260"> |
| 看图对话（Qwen3.5-0.8B） | 整页文档解析（PaddleOCR-VL） | 工具调用（Qwen3.5-2B） |

36 类任务（视觉、语音与大模型）的效果图见[下方图库](#效果图库)，每一张都是在板上用自研 NPU 运行时实跑生成的。

## 为什么用 RCDL

Rockchip 官方给的是三套互不相干的 C 库：`librknnrt`（NPU，闭源）、`librga`（2D 加速）、
`MPP`（视频编解码）。把它们拼成一条不拷贝内存的流水线，再写对每个模型的后处理，
通常要几周。RCDL 把这件事做完了，还把 NPU 这一层换成了自己的实现：

- **自研 NPU 栈，自主可控。** 从 ONNX 到上板运行，编译器、量化工具、运行时和内核驱动都是 RCDL 自己的，全部开源，不需要 librknnrt、rknn-toolkit2 或瑞芯微的头文件（[总览](docs/OPEN_NPU.zh.md)）。注册表里的每个模型都有自研栈的 `.rnpu` 构建，整套板上测试在自研栈和官方运行时上结果相同；官方的 `.rknn` 照样能加载。
- **十行代码出结果。** `Engine` 加一个任务类，检测、分割、姿态、OCR、人脸、深度、跟踪等 28 类视觉任务和 10 类语音任务开箱即用。
- **整条语音链也在板上。** 唤醒词、端点检测、语音识别、指令匹配、语音合成，和视觉任务共用同一套 `Engine` + 任务类写法；网络在 NPU，特征提取、搜索、解码和文本前端在 CPU，不引入任何第三方库。
- **大模型也在自研栈上。** `rcdl.llm` 有自己的推理引擎，不依赖 rkllm，所有线性层都在 NPU 上、用满全部核（[说明](docs/LLM.zh.md)）：
  - **对话、看图与工具调用**。Qwen3.5-0.8B 和 2B 的 W8 困惑度都与 float32 相差约 0.3%。0.8B 用模型自带的 MTP 层做无损投机解码，在 RK3588S 上实测生成约 37 token/s（默认调频），也能用 NPU 上的视觉编码器看图。2B 在 BFCL v3 工具调用测试中答对 75%。两种模型均支持流式输出、多轮对话和思考模式。
  - **文档识别**：PaddleOCR-VL-1.8 的视觉编码器与解码器都在 NPU 上，读一个版面元素（文字、表格、公式）首 token 2.2 s，同板 llama.cpp 用 CPU 光编码图像就要 23–44 s；`ocr.DocParser` 用 PP-DocLayout_plus-L 找出页面上的元素，按阅读顺序读完，拼成 Markdown。
  - **还有**：LiquidAI 的 LFM3-1.7B、LFM3-VL-2B 和做结构化决策的 d1-2B（可选，LFM 许可）。提供 OpenAI 兼容服务和语音助手；一个模型还能跑在两块板上，长 prompt 快一倍。转换好的模型都在 Hugging Face 上，下载即用。
- **硬件各司其职。** 模型在 NPU，缩放和色彩转换在 RGA，编解码在 VPU。CPU 只做后处理，以及硬件做不了时的回退。
- **真正的零拷贝。** 解码帧、RGA、NPU 输入张量、编码器共用同一块 dma-buf，中间没有 `memcpy`。
- **FFmpeg 里也有。** `ffmpeg-rcdl`：FFmpeg 加上板子的硬解硬编、RGA 和 NPU 检测与分类，一条命令从 RTSP 相机到带框的 MP4，帧不离开硬件缓冲（[说明](ffmpeg/README.md)）。
- **IP 相机和容器文件直接进来。** RTSP、RTMP、SRT、HLS 网络流和 MP4、MKV、MPEG-TS 等文件由 FFmpeg 的 libavformat 拆包，VPU 解码，帧照样是 dma-buf，直接进 RGA 和 NPU；直播流低延迟、断开自动重连，帧带着码流标明的颜色范围和矩阵；画面按显示顺序给出，VPU 解不了的码流（如 RK3576 上的 VP8）自动改用 CPU 解（[说明](docs/API.md#containers-and-network-streams)）。
- **ROS 2 里也是零拷贝。** 相机、硬解码 / 硬编码（含 JPEG）、RGA，以及 NPU 上的检测（YOLO、RF-DETR、旋转框）、实例 / 语义分割、姿态、深度、双目、跟踪（含越线与区域计数）、分类、人脸（含按图库认人）、文字识别都是标准的 ROS 2 节点，且都是受管（生命周期）节点；帧在节点之间不拷贝，跨进程也一样：一跳 0.8 ms，与分辨率无关（标准图像消息在 1080p 是 24 ms）。另有唤醒词、语音识别、语音合成和语言模型节点，一条 launch 就是一个语音助手。conda 一步安装，与 RoboStack 的 ROS 2 Jazzy 或 Lyrical 并列；用 apt 装的 ROS 2 也可以从源码编译（[说明](docs/ROS2.zh.md)）。
- **三个 NPU 核都用上。** 异步流水线把帧分给各个核，1080p H.264 → YOLOv8n 约 233 fps（RK3588S），结果与同步版逐帧一致且保序。
- **结果可复现。** 每个解码器都有 numpy 参考测试，整套约 6600 个测试，覆盖板上的完整硬件路径、编译器和运行时。RK3588 上那些文档没写的坑（RGA 的 4 GB 限制、两代 RGA 核缩放结果不一致等）已经替你踩过，见 [`docs/RGA.md`](docs/RGA.md)。

## 安装

在板子上（linux-aarch64），从我们的 conda 源一条命令装好：

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
python -c "import rcdl; print(rcdl.__version__, rcdl.rga_version())"
```

Python 绑定、C++ 库、`librga` 和 `rockchip-mpp` 一起装好。跑 `.rnpu` 模型（自研 NPU 栈）只需要
板子镜像自带的 rknpu 内核驱动；跑官方 `.rknn` 模型还需要 NPU 运行时 `librknnrt.so`（≥ 2.3.2，Rockchip
的镜像自带在 `/usr/lib`；没有或太旧时的安装方法见 [`docs/INSTALL.zh.md`](docs/INSTALL.zh.md#librknnrt)）。已经有 conda 环境的话，把 `create -n rcdl` 换成 `install` 装进当前环境；
只用 C++ 的话装 `librcdl`，其中带有不用 Python 就能跑大模型的 `rcdl-cli`。

已有[下载好的 Qwen3.5 模型](docs/LLM.zh.md#快速上手)时，传入模型目录就能提问。把 `-p` 和问题换成 `-i` 可多轮对话，带视觉编码器的 0.8B 还可以用 [`--image` 看图](docs/LLM.zh.md#rcdl-cli不用-python)。

```bash
rcdl-cli -m qwen3.5-0.8b-w8 -p "为什么天空是蓝色的？"
```

板子上还没有 conda，就先装一次 [Miniforge](https://github.com/conda-forge/miniforge)：

```bash
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3 && ~/miniforge3/bin/conda init && exec "$SHELL"
```

**支持的芯片：**
- **自研 NPU 栈（`.rnpu`）：** RK3588 / RK3588S，已在两块板子、两种 BSP 内核（6.1.118、6.1.141）上验证；RK3576，已在一块板子（内核 6.1.141）上用 80 个模型验证，[直接用同一份 `.rnpu` 文件](docs/OPEN_NPU.zh.md#rk3576)；大语言模型也用同一份模型目录（[速度](docs/LLM.zh.md#在-rk3576-上)）。
- **官方运行时（`.rknn`）：** RKNPU2 支持的平台都能加载，包括 RK3576、RK356x。主要在 RK3588 / RK3588S 上测试；RK3576 在一块板子上用少量模型（分类、检测、VAD、声码器）和 1080p 视频测过，**RK356x 未测试**；
  在其他芯片上要用为该芯片编译的 `.rknn`（`target_platform` 不同），Hugging Face 上的 `.rknn` 都是 RK3588 版本（`.rnpu` 两种芯片都能用）。
- **选哪种文件：** RK3576 上建议用 `.rnpu`，RK3588 / RK3588S 上两种都可以。原因和切换方法见[选哪种模型文件](docs/OPEN_NPU.zh.md#which-model-file)。

**要求：** Linux aarch64，瑞芯微 BSP 内核（rknpu 驱动 0.9.x；主线内核的 rocket 驱动暂不支持），当前用户在 `video` 和 `render` 组里。源码构建、权限设置和常见问题见 [`docs/INSTALL.zh.md`](docs/INSTALL.zh.md)。

## 快速上手

先下载一个编译好的模型（YOLOv8n，4 MB）和一张测试图。其他模型见[模型](#模型)一节：

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
curl -LO https://raw.githubusercontent.com/ruisv/rcdl/main/data/images/bus.jpg
```

连不上 huggingface.co 时，可以把网址里的主机名换成 `hf-mirror.com`（第三方镜像，`-L` 不能省）。

**一张图片里找目标（Python）**

```python
import cv2, rcdl

det = rcdl.Engine("yolov8n_rk3588.rknn").detector(model_input="rgb888")
for d in rcdl.detect(det, cv2.imread("bus.jpg")):
    print(rcdl.coco_class_name(d.class_id), f"{d.score:.2f}", d.x1, d.y1, d.x2, d.y2)
```

框已经还原到原图坐标。网格、类别数、DFL、通道布局都从模型里读出来，模型不匹配会在构造时直接报错，而不是默默解出一堆垃圾。

**同一个程序跑在自研 NPU 栈上：** `Engine` 也接受 `.rnpu`（`rcdl.Engine("yolov8n.rnpu")`），接口不变，
结果与官方运行时一致。`.rnpu` 用 RCDL 自带的编译器从 ONNX 生成（[NPU_COMPILER.zh.md](docs/NPU_COMPILER.zh.md)）；
已经用 `.rknn` 写好的程序，设 `RCDL_OPEN_NPU=1`（或在 `/etc/rcdl/rcdl.conf` 里写 `open_npu = 1`，对整台机器生效）就会改为加载同目录下同名的 `.rnpu`。自研的内核驱动可以装成开机即用（[NPU_DRIVER.zh.md](docs/NPU_DRIVER.zh.md#开机即用)）。

**视频进，带框视频出，帧数据全程不离开硬件**

```python
enc = None
with open("annotated.h264", "wb") as out:
    for frame in rcdl.decode_video("clip.h264"):             # VPU 解码，帧是 dma-buf
        dets = det.process_frame(frame)                      # RGA 直接写进 NPU 输入张量
        frame.draw_rects([(d.x1, d.y1, d.x2, d.y2) for d in dets])  # RGA 先给这帧一份自己的 dma-buf
        enc = enc or rcdl.VideoEncoder(width=frame.width, height=frame.height)
        while not enc.feed_frame(frame):                     # VPU 编码，直接读这块 dma-buf
            out.write(enc.receive(5) or b"")
        while (pkt := enc.receive(0)) is not None:
            out.write(pkt)
    while (pkt := enc.flush()) is not None:
        out.write(pkt)
```

`decode_video` 也接受 `.mp4` 等容器文件和 `rtsp://` 相机地址。

要吞吐就用 `engine.video_detector()`：解码、预处理、三核推理全在 C++ 线程里，1080p H.264 → YOLOv8n 约 233 fps（RK3588S，`.rnpu`，CPU 固定在最高频率）。

**C++**

```cpp
#include "rcdl/rcdl.h"

rcdl::Engine engine("yolov8n_rk3588.rknn");
rcdl::PipelineConfig cfg;
cfg.model_input = rcdl::PixelFormat::RGB888;
rcdl::DetectionPipeline pipe(engine, cfg);

for (const rcdl::Detection& d : pipe.process(frame.view()))   // frame：解码帧或任意 ImageView
  std::printf("%s %.2f\n", rcdl::cocoClassName(d.class_id), d.score);
```

```cmake
find_package(rcdl REQUIRED)
target_link_libraries(app PRIVATE rcdl::rcdl)
```

更多示例在 [`examples/`](examples)：检测、分割、深度、SAM、光流、超分、视频流水线等二十多个可独立编译的程序。

## 支持的任务

| 任务 | Python 入口 | 已验证的模型 |
|---|---|---|
| 目标检测 | `engine.detector()` | YOLOv8 · YOLO11 · YOLO26 |
| 目标检测，DETR（无 NMS） | `engine.detr_detector()` | RF-DETR Nano · D-FINE Nano（仅自研栈） |
| 开放词表短语检测（提示词导出时固化） | `engine.grounding_dino_detector()` | GroundingDINO tiny · MM-Grounding-DINO tiny（仅自研栈，需自己导出） |
| 实例分割，DETR（无 NMS） | `engine.detr_segmenter()` | RF-DETR-Seg Nano（仅自研栈） |
| 文档版面分析（20 类） | `engine.detr_detector()` | PP-DocLayout_plus-L（仅自研栈） |
| 文档版面分析，快速（23 类） | `engine.box_score_detector()` | PP-DocLayout-S（仅自研栈） |
| 文档方向（0/90/180/270°） | `engine.classifier(apply_softmax=False)` | PP-LCNet doc_ori（仅自研栈） |
| 多人姿态，一阶段（17 点） | `rcdl.RtmoPoseEstimator` | RTMO-s（仅自研栈，两段构建） |
| 开放词表检测 / 分割 | `engine.detector()` · `engine.instance_segmenter()` | YOLOE-11s |
| 分类 | `engine.classifier()` | ResNet-18 · YOLO26-cls |
| 实例分割 | `engine.instance_segmenter()` | YOLOv8-seg · YOLO26-seg |
| 语义分割 | `engine.segmenter()` | PP-LiteSeg · YOLO26-sem |
| 可提示分割（SAM） | `engine.prompt_segmenter()` | EdgeSAM |
| 人体姿态 17 点 | `engine.pose_estimator()` | YOLOv8-pose · YOLO26-pose |
| 全身姿态 133 点 | `engine.wholebody_estimator()` | RTMW-s |
| 旋转框 | `engine.obb_detector()` | YOLOv8-obb · YOLO26-obb |
| 单目深度 | `engine.depth_estimator()` | Depth-Anything-V2-Small |
| OCR（检测 · 方向 · 识别） | `engine.text_detector()` 等 | PP-OCRv4 · v5 · v6 |
| 人脸检测 + 识别 | `engine.face_detector()` · `engine.face_recognizer()` | RetinaFace · ArcFace R50 · LVFace-T（MIT 权重，仅自研栈） |
| 图像 / 行人特征 | `engine.embedder()` | SigLIP · PE-Core-S16（仅自研栈）· OSNet |
| 稀疏特征与匹配 | `engine.feature_extractor()` | XFeat |
| 稠密光流 | `engine.flow_estimator()` | NeuFlow v2 |
| ×4 超分 | `engine.upscaler()` | Real-ESRGAN Compact |
| 全景驾驶（检测 + 可行驶区域 + 车道线） | `engine.anchor_detector()` · `engine.segmenter()` | YOLOP |
| 多目标跟踪、轨迹与短时预测、越线和区域计数 | `engine.tracker()` · `rcdl.TrackHistory` · `rcdl.LineCounter` · `rcdl.ZoneCounter` | ByteTrack + BoT-SORT 外观关联；计数在 CPU 上，不需要额外的模型（[示例](examples/track_count.py)） |
| 唤醒词 | `rcdl.KeywordSpotter` | sherpa-onnx zipformer KWS（中英） |
| 语音端点检测 | `rcdl.SileroVad` · `rcdl.VadSegmenter` | Silero VAD v6 |
| 语音识别 | `rcdl.ParaformerAsr` | Paraformer-large（中文） |
| 多语种语音识别（语种 / 情感 / 事件标签） | `rcdl.SenseVoiceAsr` | SenseVoice-Small（中、英、粤、日、韩；仅自研栈） |
| 英文语音识别 | `rcdl.MoonshineAsr` | Moonshine v2 small（仅自研栈） |
| 中英文语音合成（多音色，24 kHz） | `rcdl.KokoroTts` | Kokoro-82M v1.1-zh（仅自研栈） |
| 说话人识别（声纹嵌入） | `rcdl.SpeakerEmbedder` | CAM++ 中英（仅自研栈） |
| 人脸活体检测 | `rcdl.FaceLiveness` | MiniFASNet V2 + V1SE（仅自研栈） |
| 度量深度（米） | `Engine.depth_estimator(normalize=False)` | Depth Anything V2 Metric Small 室内 / 室外（仅自研栈） |
| 双目深度（视差 → 米） | `Engine.stereo_matcher()` | Lite Any Stereo V2 S（仅自研栈） |
| 视频目标跟踪（点一下或框一下，逐帧掩码） | `rcdl.VideoObjectTracker` | EdgeTAM（仅自研栈） |
| 声音事件识别（AudioSet 527 类） | `rcdl.AudioTagger` | EfficientAT mn10_as（仅自研栈） |
| 语音指令匹配 | `rcdl.CommandMatcher` | 拼音编辑距离，纯 CPU |
| 语音合成 | `rcdl.TextToSpeech` | Matcha-TTS 中英 + Vocos |
| 大语言模型对话（流式、多轮、图像、工具调用、思考） | `rcdl.llm.load()` | Qwen3.5-0.8B W8 与 Qwen3.5-2B W8（预转换，下载即用；工具调用与 agent 用 2B，只有文字；也可自己转换 W8 或 fp16；仅自研栈，[说明](docs/LLM.zh.md)） |
| 文档识别（整页或单个版面元素：文字、表格、公式） | `rcdl.llm.load()` · `rcdl.llm.ocr` | PaddleOCR-VL-1.8 W8（视觉编码器与解码器都在 NPU 上；整页由 PP-DocLayout_plus-L 找出元素、排好阅读顺序，拼成 Markdown；预转换，下载即用；也可自己转换 W8 或 fp16；仅自研栈，[说明](docs/LLM.zh.md#文档识别paddleocr-vl)） |
| 大语言模型对话与看图（LiquidAI，可选） | `rcdl.llm.load()` | LFM3-1.7B · LFM3-VL-2B W8（预转换，下载即用；LFM Open License v1.0，年收入超过 1000 万美元的公司商用要另获授权；仅自研栈，[说明](docs/LLM.zh.md#lfm3-17b-与-lfm3-vl-2b)） |
| 结构化决策（关于一段状态的具名问题，一次前向给出校准过的概率与取值） | `rcdl.llm.d1.Decider` | d1-2B W8（预转换，下载即用；许可同上；仅自研栈，[说明](docs/LLM.zh.md#用-d1-做决策)） |

所有模型都能在自研 NPU 栈上运行；标「仅自研栈」的只有 `.rnpu` 构建，没有 `.rknn`。
每个任务都是「与引擎无关的纯函数解码器 + numpy 测试 + 板上测试」。C++ 里有一一对应的类，见 [`docs/CPP_API.md`](docs/CPP_API.md)。

## 性能

下表是 RK3588S 实测（官方运行时 librknnrt 2.3.2，驱动 0.9.8；大模型的几行在自研栈上，它们只能在自研栈上跑）。全部任务在自研 NPU 运行时上的延迟和结果
（RK3588S 与 RK3588 两块板）及复现方法见 [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)；
自研 NPU 栈上各模型的单独计时见 [`docs/OPEN_NPU.zh.md`](docs/OPEN_NPU.zh.md) 和 [`docs/MODELS.md`](docs/MODELS.md)。

| | |
|---|---|
| ResNet-18 int8，单核 / 三核并发 | 4.0 ms · **707 fps** |
| 1080p H.264 解码 / 4K H.265 解码 | **324 fps** · **244 fps**，每帧都是 dma-buf |
| 1080p H.264 编码（直接读解码帧） | **197 fps** |
| 压缩视频 → 检测结果（1080p H.264，YOLOv8n `.rnpu`，CPU 最高频率） | **约 233 fps** |
| 语音：唤醒词 / 一句识别 / 一句合成 | 实时率 0.21 · 0.76 s · 实时率 0.27，全部在板上 |
| Qwen3.5-0.8B W8 投机解码，默认调频 / 固定最高频率 | **37.0 / 39.2 token/s** |
| Qwen3.5-2B W8 一次读入 16,384 个 token，默认调频 | 48.6 s，之后生成 10.0 token/s |
| 文档识别：PaddleOCR-VL 编码一张图 / 读一整页 | **2.0 s**（llama.cpp 用 CPU 23–44 s）· 平均 60 s |

两行 Qwen3.5 数据用 0.14.0 源码构建复测。0.8B 取 8 条对话的平均生成速度，每条请求生成 128 个 token。2B 取 3 次独立运行的中位数，每次读完整段输入后逐个生成 64 个 token。详见[大模型速度测试](docs/LLM.zh.md#速度-2)。

## 模型

编译好、在板上验证过的模型发布在 Hugging Face，下载即可加载：前 10 个仓库同时有 `.rknn`（官方运行时）和 `.rnpu`（自研运行时），接下来 13 个只有 `.rnpu`，只需要 RCDL 和板子自带的 NPU 内核驱动。其余仓库提供大模型目录，加载方法见各模型卡。每个仓库的 model card 写明了实测速度和精度、可运行的示例，以及部署前要知道的事：

| 仓库 | 内容 | 许可证 |
|---|---|---|
| [`ruisv/rcdl-yolo`](https://huggingface.co/ruisv/rcdl-yolo) | YOLOv8n · YOLO11n · YOLO26n：检测、实例分割、姿态、旋转框、分类 | **AGPL-3.0** |
| [`ruisv/rcdl-ppocr`](https://huggingface.co/ruisv/rcdl-ppocr) | PP-OCR v4 · v5 · v6：文字检测、方向、识别，附字典 | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-small`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-small) | 单目相对深度 | Apache-2.0 |
| [`ruisv/rcdl-siglip-b16`](https://huggingface.co/ruisv/rcdl-siglip-b16) | 图像向量、零样本分类 | Apache-2.0 |
| [`ruisv/rcdl-xfeat`](https://huggingface.co/ruisv/rcdl-xfeat) | 稀疏特征与匹配 | Apache-2.0 |
| [`ruisv/rcdl-superres`](https://huggingface.co/ruisv/rcdl-superres) | ×4 超分 | BSD-3-Clause |
| [`ruisv/rcdl-silero-vad`](https://huggingface.co/ruisv/rcdl-silero-vad) | 语音端点检测 | MIT |
| [`ruisv/rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer) | 中文语音识别（三段 + 词表 + CMVN） | FunASR 模型协议（保留署名） |
| [`ruisv/rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts) | 中英语音合成（声学模型 + 文本前端文件） | Apache-2.0（训练数据未公开） |
| [`ruisv/rcdl-vocos`](https://huggingface.co/ruisv/rcdl-vocos) | 声码器，和 Matcha 配套 | Apache-2.0 |
| [`ruisv/rcdl-kokoro`](https://huggingface.co/ruisv/rcdl-kokoro) | 中英文语音合成（Kokoro-82M v1.1-zh）：五个构建、音色和发音词典 | Apache-2.0（词典：MIT、BSD-2-Clause） |
| [`ruisv/rcdl-sensevoice`](https://huggingface.co/ruisv/rcdl-sensevoice) | 多语种语音识别（SenseVoice-Small），带语种、情感、事件标签 | FunASR 模型协议（保留署名） |
| [`ruisv/rcdl-moonshine`](https://huggingface.co/ruisv/rcdl-moonshine) | 英文语音识别（Moonshine v2 small） | MIT |
| [`ruisv/rcdl-campplus`](https://huggingface.co/ruisv/rcdl-campplus) | 说话人识别（CAM++ 中英） | Apache-2.0 |
| [`ruisv/rcdl-efficientat`](https://huggingface.co/ruisv/rcdl-efficientat) | 声音事件识别（EfficientAT，AudioSet 527 类） | MIT（类名 CC BY-SA 4.0） |
| [`ruisv/rcdl-rf-detr`](https://huggingface.co/ruisv/rcdl-rf-detr) | DETR 检测与实例分割（RF-DETR Nano、RF-DETR-Seg Nano） | Apache-2.0 |
| [`ruisv/rcdl-d-fine`](https://huggingface.co/ruisv/rcdl-d-fine) | DETR 检测（D-FINE Nano） | Apache-2.0 |
| [`ruisv/rcdl-pp-doc`](https://huggingface.co/ruisv/rcdl-pp-doc) | 文档版面分析（PP-DocLayout_plus-L、PP-DocLayout-S）与文档方向（PP-LCNet） | Apache-2.0 |
| [`ruisv/rcdl-pe-core`](https://huggingface.co/ruisv/rcdl-pe-core) | 图文向量、零样本分类（PE-Core-S16） | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-metric`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-metric) | 度量深度（米），室内 / 室外 | Apache-2.0 |
| [`ruisv/rcdl-lite-any-stereo`](https://huggingface.co/ruisv/rcdl-lite-any-stereo) | 双目深度（Lite Any Stereo V2 S） | MIT |
| [`ruisv/rcdl-minifasnet`](https://huggingface.co/ruisv/rcdl-minifasnet) | 人脸活体（MiniFASNet V2 + V1SE） | Apache-2.0 |
| [`ruisv/rcdl-edgetam`](https://huggingface.co/ruisv/rcdl-edgetam) | 视频目标跟踪（EdgeTAM）：五个构建 | Apache-2.0 |
| [`ruisv/rcdl-qwen3.5`](https://huggingface.co/ruisv/rcdl-qwen3.5) | 大语言模型 Qwen3.5-0.8B（带视觉编码器）与 Qwen3.5-2B（文字），W8 | Apache-2.0 |
| [`ruisv/rcdl-minicpm5`](https://huggingface.co/ruisv/rcdl-minicpm5) | MiniCPM5-2B W8，文本对话、思考和工具调用，需要 RCDL 0.14.0 或更新版本 | Apache-2.0 |
| [`ruisv/rcdl-startlux-decision`](https://huggingface.co/ruisv/rcdl-startlux-decision) | StartLux-Decision v1.1，0.8B / 2B Instant、4B AutoThink。纯文本决策，需按模型名下载 | **CC BY-NC 4.0，仅限非商业用途** |
| [`ruisv/rcdl-paddleocr-vl`](https://huggingface.co/ruisv/rcdl-paddleocr-vl) | 文档识别 PaddleOCR-VL-1.8，W8，带视觉编码器 | Apache-2.0（按其模型卡的声明） |
| [`ruisv/rcdl-lfm3`](https://huggingface.co/ruisv/rcdl-lfm3) | LiquidAI 的 LFM3-1.7B 与 LFM3-VL-2B（带视觉编码器），W8 | **LFM Open License v1.0**（年收入超过 1000 万美元的公司商用要另获授权） |
| [`ruisv/rcdl-d1`](https://huggingface.co/ruisv/rcdl-d1) | LiquidAI 的 d1-2B 决策模型，W8，带视觉编码器 | **LFM Open License v1.0**（同上） |

在源码仓库里，`scripts/fetch_models.sh` 一条命令把它们全部拉到 `models/`，并逐个校验 SHA-256。国内网络可以先 `export HF_ENDPOINT=https://hf-mirror.com`。

- **YOLO 系列是 Ultralytics 的 AGPL-3.0 模型。** 随软件分发或通过网络提供服务，你的软件也要遵守 AGPL-3.0；闭源或商用需要 Ultralytics 的企业授权。
- **唤醒词模型暂不发布**：上游没有给出模型许可证，也没说训练数据。所有语音网络在 RK3588 上的构建方法和需要的改图见 [`model_zoo/speech/`](model_zoo/speech/)。
- **其余已验证的模型为什么没有发布**（预训练权重或训练数据带来的非商用限制、上游没有写许可证）逐个写在 [`model_zoo/README.md`](model_zoo/README.md)。
- **你自己的模型，** 用 RCDL 自带的编译器与量化工具直接从 ONNX 编译成 `.rnpu`，在板上或任意装了 Python 的机器上都行，不需要 rknn-toolkit2（[NPU_COMPILER.zh.md](docs/NPU_COMPILER.zh.md)）；仓库里每个 `.rnpu` 构建用的编译参数都写在 `scripts/fetch_models.sh` 里。也可以照旧用 [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) 在 x86 主机上转成 `.rknn`：`.rknn` 和芯片型号绑定，转换用的 toolkit 版本不能高于板上运行时的版本；Rockchip 的 [rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) 有下载脚本和转换示例，它的 YOLO 导出布局正是 RCDL 解码器读的那种。
- [`docs/MODELS.md`](docs/MODELS.md) 列出了每个已验证模型的输入格式、通道顺序、激活函数在图内还是图外，以及转换时实际踩过的坑。通道顺序和激活位置这两项从 `.rknn` 文件里读不出来，填错只会悄悄掉精度。

## 工作原理

```
                    你的应用（C++ / Python）
                              ↓
   ┌───────────────────────────────────────────────────────────────┐
   │  RCDL                                                         │
   │  tasks · tracks · pipeline · llm · media · preproc · backend  │
   └───────────────────────────────────────────────────────────────┘
                              ↓
   自研 NPU 运行时 (.rnpu) | librknnrt (.rknn)  ·  librga (im2d)  ·  librockchip_mpp (rk_mpi)
                              ↓
   rknpu 内核驱动（厂商的，或自研的 rknpu-rcdl）
                              ↓
        NPU ×3   ·   RGA3 ×2 + RGA2   ·   VPU（解码 / 编码 / JPEG）
```

一块 dma-buf 走完全程：VPU 把帧解码进去，RGA 按 fd 导入它，一次操作完成裁剪、缩放、NV12→RGB，
结果直接落在 NPU 已经绑定好的输入张量里；画完框的同一块内存再交给 VPU 编码。
CPU 需要碰缓冲区时才做 cache 同步，纯硬件路径上一次都不做。

### 自研 NPU 栈

NPU 这一层，RCDL 有一套完全自己的实现，全部开源，不需要瑞芯微的任何用户态软件（不用
librknnrt、不用 rknn-toolkit2，编译也不需要瑞芯微的头文件）：

| 部分 | 源码 | 文档 |
|---|---|---|
| 编译器与量化工具（ONNX → `.rnpu`） | `scripts/rnpu`（Apache-2.0） | [NPU_COMPILER.zh.md](docs/NPU_COMPILER.zh.md) |
| 运行时（执行 `.rnpu`：NPU 命令流与 CPU 算子） | `src/npu`、`include/rcdl/npu`（Apache-2.0） | [NPU_RUNTIME.zh.md](docs/NPU_RUNTIME.zh.md) |
| 内核驱动（rknpu 0.9.8 加 RCDL 的修复，可加载模块） | `kernel/rknpu-rcdl`（GPL-2.0） | [NPU_DRIVER.zh.md](docs/NPU_DRIVER.zh.md) |

注册表里的每个模型都有 `.rnpu` 构建，整套板上测试在两种后端上结果相同。总览见
[OPEN_NPU.zh.md](docs/OPEN_NPU.zh.md)。

## 文档

| | |
|---|---|
| [`docs/INSTALL.zh.md`](docs/INSTALL.zh.md) | 安装、板子要求、源码构建、常见问题 |
| [`docs/API.md`](docs/API.md) | Python API |
| [`docs/CPP_API.md`](docs/CPP_API.md) | C++ API |
| [`docs/MODELS.md`](docs/MODELS.md) | 已验证模型、各模型的输入约定、转换注意事项 |
| [`model_zoo/README.md`](model_zoo/README.md) | Hugging Face 上的预编译模型，以及每个模型的许可证能允许什么 |
| [`docs/RGA.md`](docs/RGA.md) | RK3588 上 RGA 能做什么、不能做什么，全部带实测数据 |
| [`docs/OPEN_NPU.zh.md`](docs/OPEN_NPU.zh.md) | 自研 NPU 栈总览（实验性）：架构、编译模型、量化、调试、实测的硬件规律 |
| [`docs/NPU_COMPILER.zh.md`](docs/NPU_COMPILER.zh.md) | 编译器与量化工具：全部选项、量化方法、混合精度、验证、完整流程 |
| [`docs/NPU_RUNTIME.zh.md`](docs/NPU_RUNTIME.zh.md) | 运行时：架构、`.rnpu` 文件格式、C++ / Python 用法、环境变量、调试 |
| [`docs/NPU_DRIVER.zh.md`](docs/NPU_DRIVER.zh.md) | 内核驱动 rknpu-rcdl：编译、接管与交还、参数、上电原理、排错 |
| [`docs/ROS2.zh.md`](docs/ROS2.zh.md) | ROS 2：安装（conda 的 Jazzy / Lyrical，apt 的 ROS）、节点（相机、硬解码 / 编码、RGA，NPU 上的检测、分割、姿态、深度、双目、跟踪、分类、人脸、文字，语音与语言模型）、生命周期、基准测试（含多路流）、帧在节点与进程之间的零拷贝传递、跨板、用 C++ / Python 写自己的节点、开发与测试 |
| [`docs/LLM.zh.md`](docs/LLM.zh.md) | 大语言模型：快速上手、多轮对话、采样、思考、工具调用、图像、上下文、OpenAI 兼容服务、语音助手、多块板（分发、一个模型跑在两块板上）、LFM3 与 d1、文档识别（PaddleOCR-VL，整页解析）、常见问题、精度与速度（与 rkllm、llama.cpp 对比） |
| [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) | 各任务延迟与结果，可在你的板子上重跑 |
| [`CHANGELOG.md`](CHANGELOG.md) | 版本记录（英文版：[`CHANGELOG.en.md`](CHANGELOG.en.md)） |

## 效果图库

<details>
<summary>展开全部 36 张</summary>

| | | |
|:--:|:--:|:--:|
| <img src="benchmarks/figures/det.jpg" width="250"> | <img src="benchmarks/figures/instance_seg.jpg" width="250"> | <img src="benchmarks/figures/semantic_seg.jpg" width="250"> |
| 检测 | 实例分割 | 语义分割 |
| <img src="benchmarks/figures/pose.jpg" width="250"> | <img src="benchmarks/figures/wholebody.jpg" width="250"> | <img src="benchmarks/figures/obb.jpg" width="250"> |
| 姿态（17 点） | 全身姿态（133 点） | 旋转框 |
| <img src="benchmarks/figures/depth.jpg" width="250"> | <img src="benchmarks/figures/flow.jpg" width="250"> | <img src="benchmarks/figures/superres.jpg" width="250"> |
| 单目深度 | 稠密光流 | ×4 超分 |
| <img src="benchmarks/figures/face.jpg" width="250"> | <img src="benchmarks/figures/face_recognition.jpg" width="250"> | <img src="benchmarks/figures/reid.jpg" width="250"> |
| 人脸 + 5 点 | 人脸识别 | 行人 ReID |
| <img src="benchmarks/figures/ocr.jpg" width="250"> | <img src="benchmarks/figures/features.jpg" width="250"> | <img src="benchmarks/figures/promptable_seg.jpg" width="250"> |
| OCR | 稀疏特征 + 匹配 | 可提示分割 |
| <img src="benchmarks/figures/open_vocab_prompts.jpg" width="250"> | <img src="benchmarks/figures/panoptic_drive.jpg" width="250"> | <img src="benchmarks/figures/cls.jpg" width="250"> |
| 开放词表检测（`sneakers`） | 全景驾驶 | 分类 |
| <img src="benchmarks/figures/det_rfdetr.jpg" width="250"> | <img src="benchmarks/figures/instance_seg_rfdetr.jpg" width="250"> | <img src="benchmarks/figures/pose_rtmo.jpg" width="250"> |
| DETR 检测（RF-DETR，无 NMS） | DETR 实例分割 | 一阶段多人姿态（RTMO） |
| <img src="benchmarks/figures/depth_metric.jpg" width="250"> | <img src="benchmarks/figures/stereo.jpg" width="250"> | <img src="benchmarks/figures/video_tracking.jpg" width="250"> |
| 度量深度（米） | 双目深度 | 视频目标跟踪（EdgeTAM） |
| <img src="benchmarks/figures/doc_layout.jpg" width="250"> | <img src="benchmarks/figures/doc_orientation.jpg" width="250"> | <img src="benchmarks/figures/zero_shot.jpg" width="250"> |
| 文档版面分析 | 文档方向 | 图文零样本分类（PE-Core） |
| <img src="benchmarks/figures/liveness.jpg" width="250"> | <img src="benchmarks/figures/speaker.jpg" width="250"> | <img src="benchmarks/figures/audio_tag.jpg" width="250"> |
| 人脸活体 | 说话人识别 | 声音事件识别 |
| <img src="benchmarks/figures/asr_sensevoice.jpg" width="250"> | <img src="benchmarks/figures/asr_moonshine.jpg" width="250"> | <img src="benchmarks/figures/tts_kokoro.jpg" width="250"> |
| 多语种语音识别（SenseVoice） | 英文语音识别（Moonshine） | 语音合成（Kokoro，板上识别回读） |
| <img src="benchmarks/figures/vlm.jpg" width="250"> | <img src="benchmarks/figures/doc_parse.jpg" width="250"> | <img src="benchmarks/figures/llm_tools.jpg" width="250"> |
| 看图对话（Qwen3.5-0.8B） | 整页文档解析（PaddleOCR-VL，按阅读顺序编号） | 工具调用（Qwen3.5-2B） |

这些图由 `benchmarks/bench.py --figures` 在板上用自研 NPU 运行时（`.rnpu`）生成，和
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) 的表格来自同一次运行，所以图和数字描述的是同一个构建。
语音任务的图是录音的频谱图加上识别或合成的结果；大模型的图是它实际的回复（看图描述、工具调用的往来、整页解析出的
Markdown）；凡是有标准答案的（参考文本、已知的运动、浮点模型的输出），图上都写明了对照结果。

</details>

## 参与贡献

欢迎提 issue 和 PR：bug、新的任务解码器、其他 Rockchip 芯片上的验证结果都很有价值。
动手前请看 [`CONTRIBUTING.md`](CONTRIBUTING.md)。报 bug 时请附上芯片型号、`model_info` 的输出和最小复现。

## 社区交流

欢迎加入 **RCDL 技术交流群**，一起讨论 Rockchip RK3588 上的 NPU / RGA / VPU 部署与本项目的使用。

<a href="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg"><img src="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg" alt="RCDL 交流群二维码" width="240"></a>

> 微信群二维码有有效期，上面这张会在同一链接上原地更新。GitHub 会把页面上的图片转存到自己的镜像，
> 有时刷新不及时：扫码失效时，请先打开[原始链接](https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg)看最新的二维码（点图片也会打开它）；
> 仍然失效的话，请在 [Issues](../../issues) 留言，也欢迎直接在 Issues 交流。

D-Robotics RDK 板子上的姊妹项目：[**BCDL**](https://github.com/ruisv/bcdl)（视觉）和
[**BLLM**](https://github.com/ruisv/bllm)（端侧大模型）。

## 致谢

- **Rockchip**：RK3588 平台、rknpu 内核驱动（rknpu-rcdl 基于它的 GPL 源码）、RKNPU2 运行时与 rknn-toolkit2、RGA、MPP。
- **Mesa** 的 rocket 驱动（MIT）：自研运行时的卷积分块和权重排布来自它。
- **[BCDL](https://github.com/ruisv/bcdl)**：D-Robotics RDK 上的姊妹项目，RCDL 的上层 API 设计和后处理算法源自它。
- Ultralytics YOLO、PaddleOCR、Depth-Anything、EdgeSAM、RTMW、XFeat、NeuFlow、Real-ESRGAN、YOLOP、SigLIP、OSNet、RetinaFace、ArcFace 等上游模型项目。

## 许可证

[Apache License 2.0](LICENSE)。例外：内核驱动 `kernel/rknpu-rcdl` 是 GPL-2.0（与它所基于的瑞芯微驱动一致）。Rockchip 的运行时库遵循其各自的许可证；模型权重遵循各自上游的许可证，见 [`model_zoo/README.md`](model_zoo/README.md)。

<h1 align="center">RCDL<br><sub><b>R</b>eal-Time <b>C</b>ompute for <b>D</b>eep <b>L</b>earning</sub></h1>
<h3 align="center">A framework for edge and physical AI</h3>
<p align="center"><b>Build local AI applications for robots, cameras and edge devices with C++, Python or ROS 2. RCDL currently supports Rockchip RK3588, RK3588S and RK3576.</b><br>
One C++ / Python API over VPU codecs → RGA preprocessing → NPU inference → post-processing, zero-copy end to end.<br>
Language models run on the NPU too: chat, images, tool calls and whole-page document parsing, with an OpenAI-compatible server.<br>
<b>Its NPU layer is its own: compiler, quantizer, runtime and kernel driver, all open source; Rockchip's <code>.rknn</code> models load too.</b></p>

<p align="center">
<a href="https://github.com/ruisv/rcdl/releases"><img src="https://img.shields.io/github/v/release/ruisv/rcdl?color=2ea44f" alt="release"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="license"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
<img src="https://img.shields.io/badge/python-3.10%E2%80%933.14-3776AB.svg" alt="python">
<img src="https://img.shields.io/badge/platform-RK3588%20%C2%B7%20RK3588S%20%C2%B7%20RK3576-0A7BBB.svg" alt="platform">
<img src="https://img.shields.io/badge/tested%20on-RK3588%20%C2%B7%20RK3576-2ea44f.svg" alt="tested on RK3588 and RK3576">
<a href="model_zoo/README.md"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-FFD21E.svg" alt="models on Hugging Face"></a>
</p>

<p align="center"><b>English</b> | <a href="README.md">简体中文</a></p>

<p align="center"><a href="https://rcdl.org/en/">Website</a> · <a href="https://docs.rcdl.org/en/">Documentation</a> · <a href="mailto:support@rcdl.org">support@rcdl.org</a></p>

<p align="center"><a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#tasks">Tasks</a> · <a href="#performance">Performance</a> · <a href="#models">Models</a> · <a href="#documentation">Documentation</a> · <a href="#community">Community</a></p>

| | | |
|:--:|:--:|:--:|
| <img src="benchmarks/figures/det.jpg" width="260"> | <img src="benchmarks/figures/instance_seg.jpg" width="260"> | <img src="benchmarks/figures/pose.jpg" width="260"> |
| Detection | Instance segmentation | Pose |
| <img src="benchmarks/figures/depth.jpg" width="260"> | <img src="benchmarks/figures/ocr.jpg" width="260"> | <img src="benchmarks/figures/open_vocab_prompts.jpg" width="260"> |
| Monocular depth | OCR | Open-vocabulary detection |
| <img src="benchmarks/figures/vlm.jpg" width="260"> | <img src="benchmarks/figures/doc_parse.jpg" width="260"> | <img src="benchmarks/figures/llm_tools.jpg" width="260"> |
| A question about a photo (Qwen3.5-0.8B) | A whole page as Markdown (PaddleOCR-VL) | A tool call (Qwen3.5-2B) |

36 tasks, vision, speech and language models, are in the [gallery below](#gallery); every picture was produced on the board, on RCDL's own NPU runtime.

## Why RCDL

Rockchip ships three unrelated C libraries: `librknnrt` (NPU, closed source),
`librga` (2-D acceleration) and `MPP` (video codecs). Wiring them into one
pipeline that never copies a frame, and then getting each model's
post-processing right, is usually weeks of work. RCDL is that work, done, with
an NPU layer of its own:

- **An NPU stack of its own, under your control.** From ONNX to the board, the compiler, the quantizer, the runtime and the kernel driver are RCDL's, all open source; no librknnrt, rknn-toolkit2 or Rockchip header is needed ([overview](docs/OPEN_NPU.md)). Every model in the registry has an `.rnpu` build for it, and the whole board test suite gives the same results on it as on Rockchip's runtime; Rockchip's `.rknn` models still load.
- **Ten lines to a result.** An `Engine` plus a task class. Detection, segmentation, pose, OCR, faces, depth, tracking — 28 vision tasks and 10 speech tasks work out of the box.
- **The whole voice chain is on the board too.** Wake word, voice activity, speech recognition, command matching and speech synthesis use the same `Engine` + task-class model as the vision tasks. The networks run on the NPU; feature extraction, search, decoding and the text front end run on the CPU, with no third-party library.
- **Language models on the same stack.** `rcdl.llm` has an inference engine of its own, not rkllm's, with every linear layer on the NPU, on all its cores ([guide](docs/LLM.md)):
  - **Chat, images and tool calls.** The W8 versions of Qwen3.5-0.8B and 2B come within about 0.3% of float32 perplexity. On RK3588S at default clock settings, the 0.8B model generates about 37 tokens/s using its MTP layer for lossless speculative decoding. Its vision encoder also runs on the NPU. The 2B model scored 75% on BFCL v3 tool calls. Both models support streaming, multi-turn conversations and thinking mode.
  - **Document recognition:** PaddleOCR-VL-1.8, its vision encoder and decoder both on the NPU, gives the first token for a layout element (text, a table, a formula) after 2.2 s, where llama.cpp on the same board's CPU takes 23 to 44 s to encode the image alone. `ocr.DocParser` finds a page's elements with PP-DocLayout_plus-L, reads them in reading order and joins them as Markdown.
  - **And more:** LiquidAI's LFM3-1.7B, LFM3-VL-2B and the d1-2B decision model (optional, LFM licence); an OpenAI-compatible server and a voice assistant; one model over two boards, reading long prompts twice as fast. The converted models are on Hugging Face, ready to load.
own aspect ratio) through the 0.8B's own vision encoder on the NPU, tool calls (the 2B for agents), thinking, and an
OpenAI-compatible server; the converted models are on Hugging Face ready to load
([guide](docs/LLM.md)).
- **Each block does its own job.** The model runs on the NPU, scaling and colour conversion on RGA, codecs on the VPU. The CPU does post-processing, and the fallback when the hardware cannot.
- **Actually zero-copy.** The decoded frame, RGA, the NPU input tensor and the encoder share one dma-buf. There is no `memcpy` between them.
- **In FFmpeg too.** `ffmpeg-rcdl`: FFmpeg with the board's hardware codecs, RGA, and detection and classification on the NPU; one command from an RTSP camera to an MP4 with the boxes on it, the frames never leaving the hardware's buffers ([guide](ffmpeg/README.md)).
- **IP cameras and container files, straight in.** RTSP, RTMP, SRT and HLS streams and MP4, MKV, MPEG-TS and other files are demuxed by FFmpeg's libavformat and decoded by the VPU; the frames are still dma-bufs, straight into RGA and the NPU. Live streams with low latency, reconnected when they drop; every frame says what its stream signals of its colour range and matrix. Pictures come in display order, and streams the VPU cannot decode (VP8 on an RK3576, for example) are decoded on the CPU by themselves ([guide](docs/API.md#containers-and-network-streams)).
- **Zero-copy in ROS 2 as well.** Cameras, hardware decode and encode (JPEG too), RGA, and detection (YOLO, RF-DETR, oriented boxes), instance and semantic segmentation, pose, depth, stereo, tracking (with line and zone counts), classification, faces (named from a gallery) and text recognition on the NPU as standard ROS 2 nodes, managed (lifecycle) nodes all; frames are not copied between nodes, across processes included: a hop takes 0.8 ms at any resolution (a standard image message takes 24 ms at 1080p). Wake word, speech recognition, speech synthesis and language model nodes too: one launch file is a voice assistant. One conda install beside RoboStack's ROS 2 Jazzy or Lyrical; with a ROS 2 from apt, built from source ([guide](docs/ROS2.md)).
- **All three NPU cores.** The async pipeline spreads the frames over the cores: about 233 fps on 1080p H.264 → YOLOv8n (RK3588S), with results identical to the synchronous one and in order.
- **Reproducible.** Every decoder has a numpy reference test, and about 6,600 tests cover the full hardware path on the board, the compiler and the runtime. The things RK3588's documentation does not tell you — RGA's 4 GB line, two RGA generations that resample differently — are already handled, and written up in [`docs/RGA.md`](docs/RGA.md).

## Install

On the board (linux-aarch64), one command from our conda channel:

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
python -c "import rcdl; print(rcdl.__version__, rcdl.rga_version())"
```

That brings the Python bindings, the C++ library, `librga` and `rockchip-mpp`.
`.rnpu` models (RCDL's own NPU stack) need only the board image's rknpu kernel
driver. Rockchip's `.rknn` models also need its NPU runtime, `librknnrt.so`
(2.3.2 or newer; Rockchip's images have it in `/usr/lib`, and
[`docs/INSTALL.md`](docs/INSTALL.md#librknnrt) says how to get it otherwise). To add RCDL to an environment you already
have, replace `create -n rcdl` with `install`. For C++ only, install `librcdl`; it brings `rcdl-cli`, which runs language models without Python.

Once you have [downloaded Qwen3.5](docs/LLM.md#quick-start), pass the model directory to ask a question.
Replace `-p` and the question with `-i` for an interactive session. The 0.8B download includes a vision encoder for [questions about images](docs/LLM.md#rcdl-cli-without-python).

```bash
rcdl-cli -m qwen3.5-0.8b-w8 -p "Why is the sky blue?"
```

No conda on the board yet? Install [Miniforge](https://github.com/conda-forge/miniforge) once:

```bash
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3 && ~/miniforge3/bin/conda init && exec "$SHELL"
```

**Supported SoCs:**
- **RCDL's NPU stack (`.rnpu`):** RK3588 / RK3588S, verified on two boards and
  two BSP kernels (6.1.118, 6.1.141); RK3576, verified on one board (kernel
  6.1.141) with 80 models, [the same `.rnpu` files](docs/OPEN_NPU.md#rk3576).
  Language models run on both from the same model directories
  ([speeds on the RK3576](docs/LLM.md#on-an-rk3576)).
- **Rockchip's runtime (`.rknn`):** the platforms RKNPU2 supports, RK3576 and
  RK356x included. Tested mainly on RK3588 / RK3588S; on RK3576 with a few models
  (classification, detection, VAD, a vocoder) and 1080p video, on one board;
  **RK356x is not tested**. On another SoC, use a `.rknn` compiled for it (a
  different `target_platform`); the prebuilt `.rknn` files on Hugging Face
  are RK3588 builds (the `.rnpu` files run on both).
- **Which file to take:** `.rnpu` on an RK3576; on an RK3588 / RK3588S either is
  fine. The reasons, and how to change over, are in
  [Which model file](docs/OPEN_NPU.md#which-model-file).

**Requirements:** Linux aarch64, a Rockchip BSP kernel (rknpu driver 0.9.x;
mainline kernels' rocket driver is not supported yet),
and your user in the `video` and `render` groups.
Building from source, permissions and troubleshooting are in
[`docs/INSTALL.md`](docs/INSTALL.md).

## Quick start

First download a compiled model (YOLOv8n, 4 MB) and a test image. The other models are listed under [Models](#models):

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
curl -LO https://raw.githubusercontent.com/ruisv/rcdl/main/data/images/bus.jpg
```

**Find objects in an image (Python)**

```python
import cv2, rcdl

det = rcdl.Engine("yolov8n_rk3588.rknn").detector(model_input="rgb888")
for d in rcdl.detect(det, cv2.imread("bus.jpg")):
    print(rcdl.coco_class_name(d.class_id), f"{d.score:.2f}", d.x1, d.y1, d.x2, d.y2)
```

Boxes come back in original-image pixels. Grids, class count, DFL and channel
layout are read from the model, and a model that does not match raises at
construction instead of quietly decoding garbage.

**The same program on RCDL's own NPU stack:** `Engine` takes an `.rnpu` too
(`rcdl.Engine("yolov8n.rnpu")`), with the same interface and the same results
as Rockchip's runtime. An `.rnpu` is compiled from ONNX with RCDL's own
compiler ([NPU_COMPILER.md](docs/NPU_COMPILER.md)); a program written for an
`.rknn` loads the `.rnpu` of the same name beside it when `RCDL_OPEN_NPU=1`
(or, for the whole machine, `open_npu = 1` in `/etc/rcdl/rcdl.conf`). RCDL's
kernel driver can be installed to drive the NPU from boot
([NPU_DRIVER.md](docs/NPU_DRIVER.md#from-boot-on)).

**Video in, annotated video out, and the frame never leaves the hardware**

```python
enc = None
with open("annotated.h264", "wb") as out:
    for frame in rcdl.decode_video("clip.h264"):             # VPU decode; the frame is a dma-buf
        dets = det.process_frame(frame)                      # RGA writes straight into the NPU input tensor
        frame.draw_rects([(d.x1, d.y1, d.x2, d.y2) for d in dets])  # RGA first gives the frame its own dma-buf
        enc = enc or rcdl.VideoEncoder(width=frame.width, height=frame.height)
        while not enc.feed_frame(frame):                     # VPU encode, reading that dma-buf
            out.write(enc.receive(5) or b"")
        while (pkt := enc.receive(0)) is not None:
            out.write(pkt)
    while (pkt := enc.flush()) is not None:
        out.write(pkt)
```

`decode_video` takes container files such as `.mp4` and `rtsp://` camera URLs too.

For throughput use `engine.video_detector()`: decode, preprocessing and
three-core inference all run in C++ threads, about 233 fps on 1080p H.264 → YOLOv8n
(RK3588S, `.rnpu`, CPU at its highest clock).

**C++**

```cpp
#include "rcdl/rcdl.h"

rcdl::Engine engine("yolov8n_rk3588.rknn");
rcdl::PipelineConfig cfg;
cfg.model_input = rcdl::PixelFormat::RGB888;
rcdl::DetectionPipeline pipe(engine, cfg);

for (const rcdl::Detection& d : pipe.process(frame.view()))   // frame: a decoded frame or any ImageView
  std::printf("%s %.2f\n", rcdl::cocoClassName(d.class_id), d.score);
```

```cmake
find_package(rcdl REQUIRED)
target_link_libraries(app PRIVATE rcdl::rcdl)
```

More in [`examples/`](examples): twenty-odd standalone programs covering
detection, segmentation, depth, SAM, optical flow, super-resolution and the
video pipelines.

## Tasks

| Task | Python entry point | Verified models |
|---|---|---|
| Object detection | `engine.detector()` | YOLOv8 · YOLO11 · YOLO26 |
| Object detection, DETR (no NMS) | `engine.detr_detector()` | RF-DETR Nano · D-FINE Nano (own stack only) |
| Open-vocabulary phrase detection (prompt baked at export) | `engine.grounding_dino_detector()` | GroundingDINO tiny · MM-Grounding-DINO tiny (own stack only, export it yourself) |
| Instance segmentation, DETR (no NMS) | `engine.detr_segmenter()` | RF-DETR-Seg Nano (own stack only) |
| Document layout (20 classes) | `engine.detr_detector()` | PP-DocLayout_plus-L (own stack only) |
| Document layout, fast (23 classes) | `engine.box_score_detector()` | PP-DocLayout-S (own stack only) |
| Document orientation (0/90/180/270°) | `engine.classifier(apply_softmax=False)` | PP-LCNet doc_ori (own stack only) |
| Multi-person pose, one stage (17 joints) | `rcdl.RtmoPoseEstimator` | RTMO-s (own stack only, two builds) |
| Open-vocabulary detection / segmentation | `engine.detector()` · `engine.instance_segmenter()` | YOLOE-11s |
| Classification | `engine.classifier()` | ResNet-18 · YOLO26-cls |
| Instance segmentation | `engine.instance_segmenter()` | YOLOv8-seg · YOLO26-seg |
| Semantic segmentation | `engine.segmenter()` | PP-LiteSeg · YOLO26-sem |
| Promptable segmentation (SAM) | `engine.prompt_segmenter()` | EdgeSAM |
| Human pose, 17 keypoints | `engine.pose_estimator()` | YOLOv8-pose · YOLO26-pose |
| Whole-body pose, 133 keypoints | `engine.wholebody_estimator()` | RTMW-s |
| Oriented boxes | `engine.obb_detector()` | YOLOv8-obb · YOLO26-obb |
| Monocular depth | `engine.depth_estimator()` | Depth-Anything-V2-Small |
| OCR (detection · direction · recognition) | `engine.text_detector()` and friends | PP-OCRv4 · v5 · v6 |
| Face detection + recognition | `engine.face_detector()` · `engine.face_recognizer()` | RetinaFace · ArcFace R50 · LVFace-T (MIT weights, own stack only) |
| Image / person embeddings | `engine.embedder()` | SigLIP · PE-Core-S16 (own stack only) · OSNet |
| Sparse features and matching | `engine.feature_extractor()` | XFeat |
| Dense optical flow | `engine.flow_estimator()` | NeuFlow v2 |
| ×4 super-resolution | `engine.upscaler()` | Real-ESRGAN Compact |
| Panoptic driving (detection + drivable area + lanes) | `engine.anchor_detector()` · `engine.segmenter()` | YOLOP |
| Multi-object tracking, paths and short-term prediction, line and zone counting | `engine.tracker()` · `rcdl.TrackHistory` · `rcdl.LineCounter` · `rcdl.ZoneCounter` | ByteTrack + BoT-SORT appearance association; counting runs on the CPU, no model of its own ([example](examples/track_count.py)) |
| Wake word | `rcdl.KeywordSpotter` | sherpa-onnx zipformer KWS (zh-en) |
| Voice activity detection | `rcdl.SileroVad` · `rcdl.VadSegmenter` | Silero VAD v6 |
| Speech recognition | `rcdl.ParaformerAsr` | Paraformer-large (Chinese) |
| Multilingual speech recognition (language / emotion / event tags) | `rcdl.SenseVoiceAsr` | SenseVoice-Small (zh, en, yue, ja, ko; own stack only) |
| English speech recognition | `rcdl.MoonshineAsr` | Moonshine v2 small (own stack only) |
| Mandarin and English speech synthesis (many voices, 24 kHz) | `rcdl.KokoroTts` | Kokoro-82M v1.1-zh (own stack only) |
| Speaker recognition (voice embedding) | `rcdl.SpeakerEmbedder` | CAM++ zh-en (own stack only) |
| Face liveness (anti-spoofing) | `rcdl.FaceLiveness` | MiniFASNet V2 + V1SE (own stack only) |
| Metric depth (metres) | `Engine.depth_estimator(normalize=False)` | Depth Anything V2 Metric Small, indoor / outdoor (own stack only) |
| Stereo depth (disparity, then metres) | `Engine.stereo_matcher()` | Lite Any Stereo V2 S (own stack only) |
| Video object tracking (a click or a box, then a mask a frame) | `rcdl.VideoObjectTracker` | EdgeTAM (own stack only) |
| Audio event tagging (AudioSet's 527 classes) | `rcdl.AudioTagger` | EfficientAT mn10_as (own stack only) |
| Voice commands | `rcdl.CommandMatcher` | pinyin edit distance, CPU only |
| Speech synthesis | `rcdl.TextToSpeech` | Matcha-TTS zh-en + Vocos |
| Language model chat (streaming, multi-turn, images, tool calls, thinking) | `rcdl.llm.load()` | Qwen3.5-0.8B W8 and Qwen3.5-2B W8 (converted, ready to download; the 2B for tools and agents, text only; or convert them yourself, W8 or fp16; own stack only, [guide](docs/LLM.md)) |
| Document recognition (whole pages or single layout elements: text, tables, formulas) | `rcdl.llm.load()` · `rcdl.llm.ocr` | PaddleOCR-VL-1.8 W8 (its vision encoder and decoder on the NPU; whole pages through PP-DocLayout_plus-L, in reading order, as Markdown; converted, ready to download; or convert it yourself, W8 or fp16; own stack only, [guide](docs/LLM.md#document-recognition-paddleocr-vl)) |
| Language model chat and images (LiquidAI, optional) | `rcdl.llm.load()` | LFM3-1.7B · LFM3-VL-2B W8 (converted, ready to download; LFM Open License v1.0, commercial use only below US$10 million in annual revenue; own stack only, [guide](docs/LLM.md#lfm3-17b-and-lfm3-vl-2b)) |
| Decisions (named questions about a state, answered in one pass with calibrated probabilities and values) | `rcdl.llm.d1.Decider` | d1-2B W8 (converted, ready to download; licence as above; own stack only, [guide](docs/LLM.md#decisions-with-d1)) |

Every model runs on RCDL's own NPU stack; those marked "own stack only" have an
`.rnpu` build and no `.rknn`. Every task is an engine-free pure decoder, a numpy
test and a board test. The
C++ classes mirror these one to one; see [`docs/CPP_API.md`](docs/CPP_API.md).

## Performance

The table below was measured on RK3588S with Rockchip's runtime (librknnrt 2.3.2,
driver 0.9.8); the language-model rows on RCDL's own stack, which they need. Every task's latency and result on RCDL's own NPU runtime, on an
RK3588S and an RK3588 board, and how to rerun it, are in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md); per-model times on the own NPU
stack are in [`docs/OPEN_NPU.md`](docs/OPEN_NPU.md) and [`docs/MODELS.md`](docs/MODELS.md).

| | |
|---|---|
| ResNet-18 int8, one core / three cores | 4.0 ms · **707 fps** |
| 1080p H.264 decode / 4K H.265 decode | **324 fps** · **244 fps**, every frame a dma-buf |
| 1080p H.264 encode, reading decoded frames directly | **197 fps** |
| Compressed video → detections (1080p H.264, YOLOv8n `.rnpu`, CPU at its highest clock) | **about 233 fps** |
| Speech: wake word / one utterance recognised / one sentence synthesised | real-time factor 0.21 · 0.76 s · real-time factor 0.27, all on the board |
| Qwen3.5-0.8B W8 speculative decoding, default / maximum clocks | **37.0 / 39.2 tokens/s** |
| Qwen3.5-2B W8 reading 16,384 tokens at once, default clocks | 48.6 s, then 10.0 tokens/s |
| Document recognition: PaddleOCR-VL encoding an image / reading a whole page | **2.0 s** (llama.cpp on the CPU: 23 to 44 s) · 60 s on average |

We measured both Qwen3.5 rows with a source build of 0.14.0. The 0.8B figure averages eight chats, each requesting 128 new tokens. The 2B row gives medians from three independent runs, each processing the full prompt and then generating 64 tokens one at a time. See the [language model benchmarks](docs/LLM.md#speed-2).

## Models

Compiled models, verified on the board, are published on Hugging Face and load as
downloaded. The first ten repos carry both an `.rknn` (Rockchip's runtime) and an
`.rnpu` (RCDL's own runtime) of each model; the next thirteen have only `.rnpu`,
which needs only RCDL and the board's NPU kernel driver. The remaining repos contain
language model directories with instructions for each model. Each repo's model
card gives the measured speed and accuracy, a working snippet, and what to know
before deploying:

| repo | what is in it | licence |
|---|---|---|
| [`ruisv/rcdl-yolo`](https://huggingface.co/ruisv/rcdl-yolo) | YOLOv8n · YOLO11n · YOLO26n: detection, instance segmentation, pose, oriented boxes, classification | **AGPL-3.0** |
| [`ruisv/rcdl-ppocr`](https://huggingface.co/ruisv/rcdl-ppocr) | PP-OCR v4 · v5 · v6: text detection, direction and recognition, with dictionaries | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-small`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-small) | monocular relative depth | Apache-2.0 |
| [`ruisv/rcdl-siglip-b16`](https://huggingface.co/ruisv/rcdl-siglip-b16) | image embeddings, zero-shot classification | Apache-2.0 |
| [`ruisv/rcdl-xfeat`](https://huggingface.co/ruisv/rcdl-xfeat) | sparse features and matching | Apache-2.0 |
| [`ruisv/rcdl-superres`](https://huggingface.co/ruisv/rcdl-superres) | ×4 super-resolution | BSD-3-Clause |
| [`ruisv/rcdl-silero-vad`](https://huggingface.co/ruisv/rcdl-silero-vad) | voice activity detection | MIT |
| [`ruisv/rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer) | Chinese speech recognition (three stages + vocabulary + CMVN) | FunASR Model License (keep the attribution) |
| [`ruisv/rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts) | zh-en speech synthesis (acoustic model + front-end files) | Apache-2.0 (training data undisclosed) |
| [`ruisv/rcdl-vocos`](https://huggingface.co/ruisv/rcdl-vocos) | vocoder, paired with Matcha | Apache-2.0 |
| [`ruisv/rcdl-kokoro`](https://huggingface.co/ruisv/rcdl-kokoro) | Speech synthesis, Mandarin and English (Kokoro-82M v1.1-zh): five builds, voices, lexicons | Apache-2.0 (lexicons: MIT, BSD-2-Clause) |
| [`ruisv/rcdl-sensevoice`](https://huggingface.co/ruisv/rcdl-sensevoice) | Multilingual speech recognition with language, emotion and event tags (SenseVoice-Small) | FunASR Model License (attribution) |
| [`ruisv/rcdl-moonshine`](https://huggingface.co/ruisv/rcdl-moonshine) | English speech recognition (Moonshine v2 small) | MIT |
| [`ruisv/rcdl-campplus`](https://huggingface.co/ruisv/rcdl-campplus) | Speaker embedding (CAM++ zh-en) | Apache-2.0 |
| [`ruisv/rcdl-efficientat`](https://huggingface.co/ruisv/rcdl-efficientat) | Sound event tagging, 527 AudioSet classes (EfficientAT) | MIT (class names CC BY-SA 4.0) |
| [`ruisv/rcdl-rf-detr`](https://huggingface.co/ruisv/rcdl-rf-detr) | DETR detection and instance segmentation (RF-DETR Nano, RF-DETR-Seg Nano) | Apache-2.0 |
| [`ruisv/rcdl-d-fine`](https://huggingface.co/ruisv/rcdl-d-fine) | DETR detection (D-FINE Nano) | Apache-2.0 |
| [`ruisv/rcdl-pp-doc`](https://huggingface.co/ruisv/rcdl-pp-doc) | Document layout (PP-DocLayout_plus-L, PP-DocLayout-S) and orientation (PP-LCNet) | Apache-2.0 |
| [`ruisv/rcdl-pe-core`](https://huggingface.co/ruisv/rcdl-pe-core) | Image-text embeddings, zero-shot classification (PE-Core-S16) | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-metric`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-metric) | Metric depth in metres, indoor and outdoor | Apache-2.0 |
| [`ruisv/rcdl-lite-any-stereo`](https://huggingface.co/ruisv/rcdl-lite-any-stereo) | Stereo depth (Lite Any Stereo V2 S) | MIT |
| [`ruisv/rcdl-minifasnet`](https://huggingface.co/ruisv/rcdl-minifasnet) | Face liveness (MiniFASNet V2 + V1SE) | Apache-2.0 |
| [`ruisv/rcdl-edgetam`](https://huggingface.co/ruisv/rcdl-edgetam) | Video object tracking (EdgeTAM): five builds | Apache-2.0 |
| [`ruisv/rcdl-qwen3.5`](https://huggingface.co/ruisv/rcdl-qwen3.5) | Language models Qwen3.5-0.8B (with its vision encoder) and Qwen3.5-2B (text), W8 | Apache-2.0 |
| [`ruisv/rcdl-minicpm5`](https://huggingface.co/ruisv/rcdl-minicpm5) | MiniCPM5-2B W8 for chat, thinking and tool calls. Requires RCDL 0.14.0 or later. | Apache-2.0 |
| [`ruisv/rcdl-startlux-decision`](https://huggingface.co/ruisv/rcdl-startlux-decision) | StartLux-Decision v1.1 text decisions, 0.8B / 2B Instant and 4B AutoThink. Download by name. | **CC BY-NC 4.0, noncommercial use only** |
| [`ruisv/rcdl-paddleocr-vl`](https://huggingface.co/ruisv/rcdl-paddleocr-vl) | Document recognition with PaddleOCR-VL-1.8, W8, with its vision encoder | Apache-2.0 (as its model card states) |
| [`ruisv/rcdl-lfm3`](https://huggingface.co/ruisv/rcdl-lfm3) | LiquidAI's LFM3-1.7B and LFM3-VL-2B (with its vision encoder), W8 | **LFM Open License v1.0** (commercial use only below US$10 million in annual revenue) |
| [`ruisv/rcdl-d1`](https://huggingface.co/ruisv/rcdl-d1) | LiquidAI's d1-2B decision model, W8, with its vision encoder | **LFM Open License v1.0** (as above) |

From a checkout, `scripts/fetch_models.sh` fetches all of them into `models/` and
checks each against its SHA-256. `HF_ENDPOINT` points it at a mirror.

- **The YOLO family is Ultralytics' AGPL-3.0.** Software that ships these models or serves them over a network falls under AGPL-3.0 too; closed-source or commercial use needs an Ultralytics Enterprise licence.
- **The wake-word model is not published**: upstream states neither a model licence nor its training data. How to build every speech graph for RK3588, and the rewrites they need there, is in [`model_zoo/speech/`](model_zoo/speech/).
- **Why the other verified models are not published** (non-commercial terms inherited from pretrained weights or training data, or no licence stated upstream) is set out model by model in [`model_zoo/README.md`](model_zoo/README.md).
- **For your own models,** compile them from ONNX to `.rnpu` with RCDL's own compiler and quantizer, on the board or any machine with Python, without rknn-toolkit2 ([NPU_COMPILER.md](docs/NPU_COMPILER.md)); the flags of every `.rnpu` build in the registry are in `scripts/fetch_models.sh`. Converting to `.rknn` with [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) on an x86 host works as before: a `.rknn` is tied to one SoC, and the toolkit version must not be newer than the runtime on the board; Rockchip's [rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) has download scripts and conversion examples, and its YOLO export layout is the one RCDL's decoders read.
- [`docs/MODELS.md`](docs/MODELS.md) lists, for every verified model, the input format, channel order, whether the activation is inside the graph, and the conversion traps actually hit. Channel order and activation placement cannot be read from a `.rknn`, and getting them wrong only costs accuracy silently.

## How it works

```
                    your application (C++ / Python)
                              ↓
   ┌───────────────────────────────────────────────────────────────┐
   │  RCDL                                                         │
   │  tasks · tracks · pipeline · llm · media · preproc · backend  │
   └───────────────────────────────────────────────────────────────┘
                              ↓
   RCDL's NPU runtime (.rnpu) | librknnrt (.rknn)  ·  librga (im2d)  ·  librockchip_mpp (rk_mpi)
                              ↓
   rknpu kernel driver (Rockchip's, or RCDL's rknpu-rcdl)
                              ↓
        NPU ×3   ·   RGA3 ×2 + RGA2   ·   VPU (decode / encode / JPEG)
```

One dma-buf goes the whole way. The VPU decodes into it, RGA imports it by fd
and crops, scales and converts NV12 → RGB in a single operation whose
destination is the input tensor the NPU already has bound; the same memory,
with boxes drawn on it, then goes to the VPU encoder. Caches are synchronised
only when the CPU touches a buffer, and never on the pure hardware path.

### Own NPU stack

For the NPU, RCDL has an implementation entirely its own, all open source,
that needs no Rockchip user-space software (no librknnrt, no rknn-toolkit2,
and no Rockchip header to build):

| Part | Source | Guide |
|---|---|---|
| Compiler and quantizer (ONNX → `.rnpu`) | `scripts/rnpu` (Apache-2.0) | [NPU_COMPILER.md](docs/NPU_COMPILER.md) |
| Runtime (runs `.rnpu`: the NPU's command streams and the CPU operators) | `src/npu`, `include/rcdl/npu` (Apache-2.0) | [NPU_RUNTIME.md](docs/NPU_RUNTIME.md) |
| Kernel driver (rknpu 0.9.8 with RCDL's fixes, a loadable module) | `kernel/rknpu-rcdl` (GPL-2.0) | [NPU_DRIVER.md](docs/NPU_DRIVER.md) |

Every model in the registry has an `.rnpu` build, and the whole board test
suite gives the same result on both backends. Overview:
[OPEN_NPU.md](docs/OPEN_NPU.md).

## Documentation

| | |
|---|---|
| [`docs/INSTALL.md`](docs/INSTALL.md) ([中文](docs/INSTALL.zh.md)) | installation, board requirements, building from source, troubleshooting |
| [`docs/API.md`](docs/API.md) | Python API |
| [`docs/CPP_API.md`](docs/CPP_API.md) | C++ API |
| [`docs/MODELS.md`](docs/MODELS.md) | verified models, each model's input contract, conversion notes |
| [`model_zoo/README.md`](model_zoo/README.md) | prebuilt models on Hugging Face, and what each model's licence allows |
| [`docs/RGA.md`](docs/RGA.md) | what RGA on RK3588 will and will not do, all of it measured |
| [`docs/OPEN_NPU.md`](docs/OPEN_NPU.md) | the own NPU stack (experimental): architecture, compiling a model, quantization, debugging, the hardware's measured rules |
| [`docs/NPU_COMPILER.md`](docs/NPU_COMPILER.md) | compiler and quantizer: every option, quantization methods, mixed precision, verification, the workflow |
| [`docs/NPU_RUNTIME.md`](docs/NPU_RUNTIME.md) | runtime: architecture, the `.rnpu` file format, C++ / Python use, environment variables, debugging |
| [`docs/NPU_DRIVER.md`](docs/NPU_DRIVER.md) | the rknpu-rcdl kernel driver: building, take-over and give-back, parameters, how power-up works, troubleshooting |
| [`docs/ROS2.md`](docs/ROS2.md) | ROS 2: installing (Jazzy or Lyrical from conda, a ROS from apt), the nodes (cameras, hardware decode and encode, RGA; detection, segmentation, pose, depth, stereo, tracking, classification, faces, text on the NPU; speech and a language model), the lifecycle, benchmarks (several streams too), frames between nodes and processes without copies, across boards, your own node in C++ or Python, developing and testing |
| [`docs/LLM.md`](docs/LLM.md) | language models: a quick start, conversations, sampling, thinking, tool calls, images, the context, an OpenAI-compatible server, the voice assistant, several boards (a router, one model over two boards), LFM3 and d1, document recognition (PaddleOCR-VL, whole pages), troubleshooting, accuracy and speed (against rkllm and llama.cpp) |
| [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) | per-task latency and results, rerunnable on your board |
| [`CHANGELOG.en.md`](CHANGELOG.en.md) | release notes (Chinese: [`CHANGELOG.md`](CHANGELOG.md)) |

## Gallery

<details>
<summary>All 36 pictures</summary>

| | | |
|:--:|:--:|:--:|
| <img src="benchmarks/figures/det.jpg" width="250"> | <img src="benchmarks/figures/instance_seg.jpg" width="250"> | <img src="benchmarks/figures/semantic_seg.jpg" width="250"> |
| Detection | Instance segmentation | Semantic segmentation |
| <img src="benchmarks/figures/pose.jpg" width="250"> | <img src="benchmarks/figures/wholebody.jpg" width="250"> | <img src="benchmarks/figures/obb.jpg" width="250"> |
| Pose (17 keypoints) | Whole-body pose (133 keypoints) | Oriented boxes |
| <img src="benchmarks/figures/depth.jpg" width="250"> | <img src="benchmarks/figures/flow.jpg" width="250"> | <img src="benchmarks/figures/superres.jpg" width="250"> |
| Monocular depth | Dense optical flow | ×4 super-resolution |
| <img src="benchmarks/figures/face.jpg" width="250"> | <img src="benchmarks/figures/face_recognition.jpg" width="250"> | <img src="benchmarks/figures/reid.jpg" width="250"> |
| Faces + 5 landmarks | Face recognition | Person ReID |
| <img src="benchmarks/figures/ocr.jpg" width="250"> | <img src="benchmarks/figures/features.jpg" width="250"> | <img src="benchmarks/figures/promptable_seg.jpg" width="250"> |
| OCR | Sparse features + matching | Promptable segmentation |
| <img src="benchmarks/figures/open_vocab_prompts.jpg" width="250"> | <img src="benchmarks/figures/panoptic_drive.jpg" width="250"> | <img src="benchmarks/figures/cls.jpg" width="250"> |
| Open-vocabulary detection (`sneakers`) | Panoptic driving | Classification |
| <img src="benchmarks/figures/det_rfdetr.jpg" width="250"> | <img src="benchmarks/figures/instance_seg_rfdetr.jpg" width="250"> | <img src="benchmarks/figures/pose_rtmo.jpg" width="250"> |
| DETR detection (RF-DETR, no NMS) | DETR instance segmentation | One-stage multi-person pose (RTMO) |
| <img src="benchmarks/figures/depth_metric.jpg" width="250"> | <img src="benchmarks/figures/stereo.jpg" width="250"> | <img src="benchmarks/figures/video_tracking.jpg" width="250"> |
| Metric depth (metres) | Stereo depth | Video object tracking (EdgeTAM) |
| <img src="benchmarks/figures/doc_layout.jpg" width="250"> | <img src="benchmarks/figures/doc_orientation.jpg" width="250"> | <img src="benchmarks/figures/zero_shot.jpg" width="250"> |
| Document layout | Document orientation | Zero-shot image-text (PE-Core) |
| <img src="benchmarks/figures/liveness.jpg" width="250"> | <img src="benchmarks/figures/speaker.jpg" width="250"> | <img src="benchmarks/figures/audio_tag.jpg" width="250"> |
| Face liveness | Speaker recognition | Sound event tagging |
| <img src="benchmarks/figures/asr_sensevoice.jpg" width="250"> | <img src="benchmarks/figures/asr_moonshine.jpg" width="250"> | <img src="benchmarks/figures/tts_kokoro.jpg" width="250"> |
| Multilingual speech recognition (SenseVoice) | English speech recognition (Moonshine) | Speech synthesis (Kokoro, read back on the board) |
| <img src="benchmarks/figures/vlm.jpg" width="250"> | <img src="benchmarks/figures/doc_parse.jpg" width="250"> | <img src="benchmarks/figures/llm_tools.jpg" width="250"> |
| A question about a photo (Qwen3.5-0.8B) | A whole page as Markdown (PaddleOCR-VL, numbered in reading order) | A tool call (Qwen3.5-2B) |

Generated on the board by `benchmarks/bench.py --figures` on RCDL's own NPU runtime
(`.rnpu`), in the same run as the table in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md),
so the pictures and the numbers describe the same build. A speech task's picture is
the recording's spectrogram with what was recognised or synthesised; a language
model's is its actual reply (a photo described, a tool call and its answer, a page's
Markdown); wherever there is a right answer (a reference text, a known motion, the
float model's output), the picture says how close the result came.

</details>

## Contributing

Issues and pull requests are welcome: bugs, new task decoders, and results from
other Rockchip SoCs are all valuable. Read [`CONTRIBUTING.md`](CONTRIBUTING.md)
first. For a bug report, include the SoC, the output of `model_info`, and a
minimal reproduction.

## Community

Join the **RCDL tech chat group** to discuss NPU / RGA / VPU deployment on
Rockchip RK3588 and using this project.

<a href="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg"><img src="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg" alt="RCDL chat group QR" width="240"></a>

> WeChat group QR codes expire; the image above is refreshed in place at the same
> link. GitHub shows its own cached copy of the image, which can lag behind: if scanning
> fails, open the [original link](https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/rcdl-qrcode.jpg) for the current code (clicking the image opens it
> too). If that fails as well, open an [Issue](../../issues) — you're also welcome to just
> discuss there.

Sister projects on D-Robotics RDK boards: [**BCDL**](https://github.com/ruisv/bcdl)
(vision) and [**BLLM**](https://github.com/ruisv/bllm) (on-device LLMs).

## Acknowledgements

- **Rockchip** — the RK3588 platform, the rknpu kernel driver (rknpu-rcdl is built from its GPL source), the RKNPU2 runtime and rknn-toolkit2, RGA, MPP.
- **Mesa**'s rocket driver (MIT) — the convolution tiling and weight packing of RCDL's NPU runtime come from it.
- **[BCDL](https://github.com/ruisv/bcdl)** — the sister project for D-Robotics RDK boards, where RCDL's API design and post-processing come from.
- The upstream model projects: Ultralytics YOLO, PaddleOCR, Depth-Anything, EdgeSAM, RTMW, XFeat, NeuFlow, Real-ESRGAN, YOLOP, SigLIP, OSNet, RetinaFace, ArcFace.

## License

[Apache License 2.0](LICENSE), except the kernel driver
`kernel/rknpu-rcdl`, which is GPL-2.0 like the Rockchip driver it is built
from. Rockchip's runtime libraries carry their own licenses, and model weights carry those of their upstreams; see
[`model_zoo/README.md`](model_zoo/README.md).

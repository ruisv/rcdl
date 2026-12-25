# 在 ROS 2 里使用 RCDL

[English](ROS2.md)

RCDL 的 ROS 2 包把板子上的硬件做成普通的 ROS 2 节点：相机、视频解码器与编码器（MPP）、2D 加速器（RGA）和 NPU，
并提供检测（YOLO、RF-DETR、旋转框）、实例与语义分割、姿态、深度（单目或双目）、跟踪、分类、人脸、文字、语音和语言模型的节点。
帧在这些节点之间从不拷贝：它一直留在相机或解码器写入的那块 dma-buf 里，需要它的节点拿到的都是同一块缓冲——
同一个进程里如此，同一块板上的不同进程之间也如此。

- **标准接口**。检测结果是 `vision_msgs/Detection2DArray`，分类是 `vision_msgs/Classification`，掩码和深度是
  `sensor_msgs/Image`。每个帧话题同时提供普通的 `sensor_msgs/Image`，rviz、rosbag 和其他节点不用改就能接。
  所有节点都是受管（生命周期）节点。
- **跨进程也零拷贝**。ROS 2 常见的零拷贝方案只在同一进程内的节点之间成立；这里不同进程也共用同一块缓冲。
- **一步安装**。conda 包，与 RoboStack 的 ROS 2 Jazzy 或 Lyrical 并列，不改动系统。用 apt 装的 ROS 2 则从源码编译。

**目录**：[代价对比](#代价对比) · [安装](#安装) · [快速上手](#快速上手) · [节点](#节点) · [多路流](#多路流) ·
[受管节点（生命周期）](#受管节点生命周期) · [语音与语言模型](#语音与语言模型) · [基准测试](#基准测试) · [帧是怎么传的](#帧是怎么传的) ·
[查看图像](#查看图像) · [跨板](#跨板) · [用 C++ 写自己的节点](#用-c-写自己的节点) ·
[用 Python 写自己的节点](#用-python-写自己的节点) · [调优](#调优) · [常见问题](#常见问题) · [限制](#限制) · [开发这些包](#开发这些包)

## 代价对比

一帧从一个节点到下一个节点的一跳，RK3588S 板（ROS 2 Jazzy，默认调频，每秒 30 帧；延迟从 `publish()` 之前算到订阅端拿到帧）：

| | 640 × 640 | 1920 × 1080 | 3840 × 2160 | 发布端的 CPU（1080p 一帧） |
|---|---:|---:|---:|---:|
| `sensor_msgs/Image`，两个进程，Fast DDS | 22 ms | 24 ms | 101 ms | 7.7 ms |
| `sensor_msgs/Image`，两个进程，Zenoh | 10 ms | 32 ms | 55 ms | 11.8 ms |
| `sensor_msgs/Image`，一个进程（intra-process） | 0.5 ms | 0.7 ms | 0.8 ms | 0.3 ms（另加填消息 2.9 ms） |
| **RCDL 帧，两个进程** | **0.8 ms** | **0.8 ms** | **0.8 ms** | **0.2 ms** |
| **RCDL 帧，一个进程** | **0.5 ms** | **0.5 ms** | **0.5 ms** | **0.2 ms** |

普通图像消息的代价随像素数增长；RCDL 的帧在任何分辨率下代价都一样，因为传的只是一个引用和一个文件描述符。

整条链路（H.264 1080p 解码，每帧跑 YOLO11n，不限速）在 RK3588S 板上是 54 帧/s，比不经 ROS、单线程的库内流水线在同一码流上的 46.8 还多：
在 ROS 里解码在自己的线程里，与模型同时进行。各条链路能持续跑多快、延迟多少，见[基准测试](#基准测试)。

## 安装

RCDL 的 ROS 2 包是 conda 包，与 [RoboStack](https://robostack.github.io) 的 ROS 2 Jazzy 或 Lyrical 装在同一个环境里。在板上（Miniforge 或任意 conda）：

```bash
conda create -n rcdl-ros -c https://mirrors.ruis.ai/conda -c robostack-jazzy -c conda-forge \
    python=3.12 ros-jazzy-rcdl ros-jazzy-ros-base rcdl
conda activate rcdl-ros

# 或者 ROS 2 Lyrical Luth：
conda create -n rcdl-ros-lyrical -c https://mirrors.ruis.ai/conda -c robostack-lyrical -c conda-forge \
    python=3.12 ros-lyrical-rcdl ros-lyrical-ros-base rcdl
```

| 包 | 内容 |
|---|---|
| `ros-jazzy-rcdl`（`ros-lyrical-rcdl`） | 下面三个的合集 |
| `ros-jazzy-rcdl-msgs` | `rcdl_msgs` 的消息 |
| `ros-jazzy-rcdl-transport` | `rcdl_transport`：节点之间不拷贝地传帧（C++ 库） |
| `ros-jazzy-rcdl-ros` | `rcdl_ros`：节点、launch 文件、Python 部分 |
| `librcdl`、`rcdl` | RCDL 本身（C++ 库、Python 包）：节点建立在它之上；不用 ROS 时只需要它们 |

板子的要求与 RCDL 相同（[INSTALL.zh.md](INSTALL.zh.md)）：当前用户能访问 NPU、RGA、视频编解码器和 `/dev/dma_heap/` 下的所有节点（不只是 `system`，见[权限](INSTALL.zh.md#permissions)）。
模型的获取方式也相同：`scripts/fetch_models.sh` 或 Hugging Face（[MODELS.md](MODELS.md)）。

自己编译这些包见[开发这些包](#开发这些包)。

### 用 apt 装的 ROS 2

在 Ubuntu 24.04 上、ROS 2 Jazzy 按常规方式装好（packages.ros.org，`/opt/ros/jazzy`）时，从源码编译 RCDL 和这些包，
全部用系统的编译器和库：在系统的 ROS 旁边装 conda 包，会让同一个进程里出现两套 C++ 运行库。

```bash
sudo apt install ros-jazzy-ros-base ros-jazzy-vision-msgs ros-jazzy-diagnostic-msgs \
    ros-jazzy-rclcpp-components ros-jazzy-rclcpp-lifecycle python3-colcon-common-extensions \
    python3-venv python3-dev libopencv-dev cmake ninja-build g++
# 板子镜像里的 librga、librockchip_mpp（及其头文件）直接使用

git clone https://github.com/ruisv/rcdl.git && cd rcdl
python3 -m venv --system-site-packages ~/rcdl-venv && ~/rcdl-venv/bin/pip install nanobind   # 编译 Python 模块用
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$HOME/rcdl-venv/bin/python
cmake --build build && cmake --install build --prefix $HOME/rcdl-prefix

source /opt/ros/jazzy/setup.bash
mkdir -p ~/ros_ws && ln -s $PWD/ros ~/ros_ws/src && cd ~/ros_ws
colcon build --cmake-args -DCMAKE_PREFIX_PATH=$HOME/rcdl-prefix
source install/setup.bash
source ~/rcdl-venv/bin/activate          # （Python 节点在它里面运行；它也能看到系统的包）
export LD_LIBRARY_PATH=$HOME/rcdl-prefix/lib:$LD_LIBRARY_PATH
export PYTHONPATH=<克隆目录>/build:<克隆目录>/python:$PYTHONPATH
```

Python 节点（语音、语言模型）用这个 Python 模块；chat 节点还要在 venv 里 `pip install tokenizers`。

## 快速上手

把一个视频文件解码、检测、画框、再编码：

```bash
ros2 launch rcdl_ros detect.launch.py video:=street.h264 model:=models/yolo11n_rk3588.rnpu \
    output:=detected.h264
```

```
video_source ──/image──▶ detector ──/detections──▶ overlay ──/overlay/image──▶ video_encoder
      └────────────────────/image──────────────────▶┘                              └▶ detected.h264
```

运行时在另一个终端里：

```bash
ros2 topic echo --once /detections          # vision_msgs/Detection2DArray
ros2 topic hz /image/rcdl                   # 帧引用：每帧一条
ros2 run rcdl_ros frame_info.py             # 一个 Python 节点，不拷贝地读帧
```

这些节点运行在同一个进程（组件容器）里。`separate:=true` 让每个节点各占一个进程；两种方式下帧都不拷贝。
`fps:=0.0` 让解码按整条链路能接受的最快速度进行。

每个节点也可以单独运行：

```bash
ros2 run rcdl_ros video_source --ros-args -p path:=street.h264
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu
```

**其他任务，以及相机**。`vision.launch.py` 把任意一个视觉节点接在视频文件或相机后面：

```bash
ros2 launch rcdl_ros vision.launch.py task:=segment model:=models/yolov8n-seg_rk3588.rnpu \
    video:=street.h264 overlay:=true
ros2 launch rcdl_ros vision.launch.py task:=pose model:=models/yolov8n-pose_rk3588.rnpu \
    camera:=/dev/video0 width:=1280 height:=720
```

`task` 为 `detect`、`segment`、`pose`、`depth`、`track`、`classify`、`semantic`、`obb`、`face` 或 `text`；结果分别发在
`/detections`（以及 `/mask`）、`/poses`、`/depth`、`/tracks`、`/classification`、`/labels`、`/faces`、`/text`。
`overlay:=true` 把框画到帧上（`/overlay/image`），`separate:=true` 让每个节点各占一个进程，`extra:="key=value,..."`
设置任务节点的其他参数（例如 YOLO26 姿态模型要 `extra:="keypoint_decode=cell_relative_whole"`，RF-DETR 要
`extra:="decoder=detr"`，文字要给识别模型：
`extra:="recognition_model=models/ppocrv4_rec_rk3588.rnpu,dictionary=data/ppocr_keys_v1_6625.txt"`）。

**多路流、双目：**

```bash
ros2 launch rcdl_ros streams.launch.py videos:=cam1.h264,cam2.h264,cam3.h264,cam4.h264 \
    model:=models/yolo11n_rk3588.rnpu                  # /stream0/detections ... /stream3/detections
ros2 launch rcdl_ros stereo.launch.py model:=models/las2_s_640x384_fp16.rnpu \
    left:=/dev/video0 right:=/dev/video2 focal_px:=700.0 baseline:=0.12   # /disparity、/depth
```

**语音助手**。唤醒词、一句请求、语音回答，所有模型都在 NPU 上：

```bash
ros2 launch rcdl_ros voice.launch.py models:=models llm:=qwen3.5-0.8b-w8
```

见[语音与语言模型](#语音与语言模型)。

## 节点

它们都是组件（`rcdl_ros::名字`，在 `rcdl_ros_components` 里）：可以装进容器，也可以运行同名的可执行文件。

### `video_source`（`rcdl_ros::VideoSource`）

视频经硬件解码器：基本码流文件、容器文件（MP4、MKV、MPEG-TS、MOV 等）或网络流（IP 相机的
`rtsp://`，以及 `rtmp://`、`srt://`、`http://` 等）。在 `image` 上发布帧：解码器自己的 NV12
缓冲，每帧带着码流标明的颜色信息（全范围还是 studio swing、BT.601 还是 BT.709），下游节点按它转换。
容器和网络流由 FFmpeg 的 libavformat 读取，由 VPU 解码；只有 VPU 解不了的码流才由 FFmpeg 在 CPU 上解码。

```bash
ros2 run rcdl_ros video_source --ros-args -p path:="rtsp://user:password@camera/stream"
```

直播流到一帧发一帧，低延迟读取（RTSP 走 TCP），断开后自动重连；相机没响应时节点会一直重试。
RTSP 地址里的密码不会写进日志。

| 参数 | 默认值 | |
|---|---|---|
| `path` | | 文件，或流的地址 |
| `codec` | `""` | 基本码流用：`h264`、`h265`、`mjpeg`；留空则按文件扩展名判断。VP8、VP9、AV1 要放在容器里（`.ivf`、`.mkv`、`.webm` 等），`codec` 留空 |
| `fps` | -1 | 每秒帧数；0 表示订阅者能接多快就解多快；-1 按文件自身的帧率（基本码流不带帧率，按 30）。直播流：到一帧发一帧 |
| `loop` | true | 文件到末尾后从头再来 |
| `exit_at_end` | false | `loop` 关闭时：最后一帧之后结束进程 |
| `wait_for_subscribers` | true | 只在有人订阅时解码 |
| `max_held` | 4 | 另一个进程里的一个订阅者同时最多持有几帧 |
| `frame_id` | `camera` | |

### `video_decoder`（`rcdl_ros::VideoDecoder`）

压缩图像经硬件解码器，在 `image` 上发布帧。收 `sensor_msgs/CompressedImage`：`image/compressed_video` 上的视频
（`format` 为 `h264` 或 `h265`，即 `video_encoder` 发布的格式；也可以是 `vp8`、`vp9`、`av1`，一条消息一帧完整的画面），或 `image/compressed` 上的 JPEG 图像（`format` 为 `jpeg`，
或 image_transport 的 `bgr8; jpeg compressed bgr8`）。参数：`max_held`（4）、`frame_id`（默认沿用收到的）。

### `video_encoder`（`rcdl_ros::VideoEncoder`）

`image` 上的帧经硬件编码器，发布为 `sensor_msgs/CompressedImage`，可同时写文件：

- `h264`、`h265`：发在 `image/compressed_video` 上，一条消息一个访问单元；
- `jpeg`：发在 `image/compressed` 上，每帧一张 JPEG。这正是 image_transport 的 `compressed` 传输所用的话题，rviz、
  `rqt_image_view`、Foxglove 和网页查看器都能直接看。

| 参数 | 默认值 | |
|---|---|---|
| `codec` | `h264` | `h264`、`h265` 或 `jpeg` |
| `bitrate_kbps` | 4000 | （视频） |
| `fps` | 30 | （视频）码率控制按它计算 |
| `gop` | 0 | （视频）关键帧间隔；0 用编码器默认值（两秒） |
| `quality` | 80 | （JPEG）1 到 100 |
| `output` | `""` | 同时把码流写到这个文件（JPEG：一张接一张，即 MJPEG 文件） |

### `detector`（`rcdl_ros::Detector`）

在 NPU 上做目标检测。从 `image` 收帧，在 `detections` 上发布 `vision_msgs/Detection2DArray`，沿用帧的 header。
帧从它的 dma-buf 经 RGA（缩放、转色、letterbox）直接进入 NPU 的输入，CPU 不碰像素。框的坐标是帧自身的像素坐标。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 检测模型，`.rnpu` 或 `.rknn` |
| `decoder` | `yolo` | `yolo`：RCDL 能解码的 YOLO 各系列（帧 letterbox 到输入上，做 NMS）；`detr`：RF-DETR 一类（帧拉伸到输入上，按查询输出，不做 NMS；库对它的默认阈值是 0.5） |
| `score_threshold` | 0.25 | |
| `nms_threshold` | 0.45 | |
| `max_detections` | 300 | |
| `labels` | `coco` | `coco`：`hypothesis.class_id` 里写 COCO 类名；`ids`：写数字 |
| `model_input` | `rgb888` | 模型训练时的通道顺序：`rgb888` 或 `bgr888` |
| `contexts` | 1 | （`yolo`）同时在飞的帧数，即 NPU 上下文个数。回调里只把帧 letterbox 进一个空闲上下文、随即放手；推理和解码重叠进行，结果仍按帧的顺序发出。`npu_core` 为 -1 时第 i 个上下文用核 i % 3，指定了核时都用那个核。见[多路流](#多路流) |

### `segmenter`（`rcdl_ros::Segmenter`）

实例分割（YOLO `-seg` 模型；`decoder:=detr` 时为 RF-DETR-Seg）。从 `image` 收帧；输出（沿用帧的 header）：

- `detections`（`vision_msgs/Detection2DArray`）：各实例的框，按分数从高到低；
- `mask`（`sensor_msgs/Image`，`mono8`，与帧同尺寸）：0 是背景，`i + 1` 是第 `i` 个检测的像素；两者重叠处归分数高的。

掩码在 CPU 上生成（720p 下每个实例约 6 ms），而且只在有人订阅 `mask` 时才算：没人订阅时节点只出框，速度就是模型本身的速度。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 实例分割模型，`.rnpu` 或 `.rknn` |
| `decoder` | `yolo` | `yolo` 或 `detr`，同 `detector` |
| `score_threshold`、`nms_threshold` | 0.25、0.45 | |
| `max_detections` | 100 | 最多 255（掩码的取值范围） |
| `mask_threshold` | 0.5 | 超过它的像素属于该实例 |
| `masks` | true | false：从不计算掩码 |
| `labels`、`model_input` | `coco`、`rgb888` | 同 `detector` |

### `pose_estimator`（`rcdl_ros::PoseEstimator`）

人体姿态（YOLO `-pose` 模型）。从 `image` 收帧；在 `poses` 上发布 `rcdl_msgs/PoseDetectionArray`（每个人的框和各关节点，
帧的像素坐标，各带分数），同样的框也发在 `detections` 上，供叠加或跟踪使用。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 姿态模型 |
| `score_threshold`、`nms_threshold`、`max_detections` | 0.25、0.45、300 | |
| `keypoint_decode` | `model_pixels` | 模型给出关节点的方式：`model_pixels`（YOLOv8 / YOLO11 的导出），`cell_relative_whole`（YOLO26） |
| `keypoints` | 17 | 每人的关节点数 |

### `depth_estimator`（`rcdl_ros::DepthEstimator`）

单目深度（Depth Anything V2 等）。从 `image` 收帧；在 `depth` 上发布 `32FC1` 的 `sensor_msgs/Image`。
数值的含义由模型决定：Depth Anything 给出相对的逆深度（越大越近），这里每帧缩放到 [0, 1]。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 深度模型 |
| `resolution` | `model` | `model`：模型自身分辨率的图，只取帧所在的区域（16:9 的帧配 308 的模型是 308 × 173）；`source`：缩放到帧的尺寸（1080p 一张 8 MB） |
| `normalize` | true | 每张图缩放到 [0, 1] |
| `inverse` | false | 取 1 / 值 |

### `tracker`（`rcdl_ros::Tracker`）

检测目标并逐帧跟踪（ByteTrack；配上重识别模型时还按外观）。从 `image` 收帧；在 `tracks` 上发布
`vision_msgs/Detection2DArray`，每个检测的 `id` 是它的轨迹编号，目标在画面里期间保持不变。
给 `overlay` 喂轨迹时，它按编号给每个目标上色，颜色与 `rcdl.track_color` 相同。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 检测模型 |
| `reid_model` | `""` | 重识别模型（一张裁图对应一个特征向量）；此时节点会为裁图映射帧 |
| `score_threshold`、`nms_threshold`、`max_detections` | 0.25、0.45、300 | |
| `track_threshold` | 0.5 | 超过它的检测才能开新轨迹 |
| `match_threshold` | 0.8 | |
| `track_buffer` | 30 | 丢失的轨迹保留多少帧 |
| `frame_rate` | 30 | 码流的帧率，配合 `track_buffer` |
| `use_stamps` | false | 按帧时间戳之间实际经过的时间移动轨迹，而不是每帧算一步。**相机、网络流或者会丢帧时请打开** |
| `predict_ahead` | 0.0 | 大于 0 时，另在 `predicted_tracks` 上发布（`Detection2DArray`，编号相同）各轨迹在这一帧之后若干秒的位置；消息的时间戳就是那一时刻 |

预测多远还有用，见 [API.md](API.md#prediction)。

### `track_counter`（`rcdl_ros::TrackCounter`）

统计越线和进出区域的目标。从 `tracks` 收轨迹，来自 `tracker` 节点或任何给检测结果编号的节点；不收帧，不用 NPU，
可以运行在任何机器上。

```bash
ros2 launch rcdl_ros vision.launch.py task:=track model:=models/yolo11n_rk3588.rnpu video:=street.h264 \
    line:="0,540,1920,540" zone:="600,600,1300,600,1500,1000,400,1000" overlay:=true paths:=true
ros2 topic echo /track_events
```

- `track_events`（`rcdl_msgs/TrackEvent`）：每次越线（`LINE_IN`、`LINE_OUT`）、进入或离开区域、第一次看到时已在区域内
  （`ZONE_APPEARED`）、在区域内丢失（`ZONE_VANISHED`）各发一条，带时刻、位置、目标的框、停留时间和计数。`header`
  取自框所在的那条轨迹消息：`frame_id` 是来源，时间戳对应一帧图像；`time` 是事件发生的时刻，在两帧之间。
- `track_counts`（`rcdl_msgs/TrackCounts`，保留最后一条，后来的订阅者也能收到）：每条线、每个区域的位置、计数以及按类别的计数。
  计数变化时发布。
- 服务 `~/reset`（`std_srvs/Trigger`）从零开始计数，激活节点时也是。两种消息里的 `counting_since` 是开始计数的时刻，
  `seq` 是此后事件的序号：序号不连续说明丢了消息；`counting_since` 变了或者 `seq` 变小，说明重新开始计数了。

| 参数 | 默认值 | |
|---|---|---|
| `lines`、`zones` | `[]` | 名字，如 `["gate"]`；至少一个 |
| `<名字>.points` | | 线：`[x, y, x, y]`，两个端点；区域：三个以上顶点的 `x, y`。单位是图像像素 |
| `anchor` | `bottom_center` | 用框的哪一点计数：下边中点（目标站立处）或 `center` |
| `margin` | 0.05 | 要越过边界多远才算，以框的大小为单位，避免抖动的框重复计数 |
| `forget_after` | 2.0 | 丢失的轨迹等多少秒；应比跟踪器的 `track_buffer` 长 |
| `publish_period` | 1.0 | 两条 `track_counts` 至少间隔多少秒；0：每次变化都发 |
| `image_width`、`image_height` | 0 | 图像尺寸，原样写进消息（轨迹消息里没有）；0：未知 |

“进”（in）是从第一个端点看向第二个端点时，从线的右侧到左侧：线从左画到右时就是向上。具体计数规则和目标丢失时的处理见
[API.md](API.md#paths-lines-and-zones)。

- 轨迹编号只在跟踪器重启之前唯一。节点按发布者识别重启过的跟踪器，把它的轨迹当成新目标。
- 节点被耽搁的时间超过队列能容纳的（100 条消息）时，会丢失轨迹消息，这段时间里发生的事可能没有计入。日志里会有警告，`track_counts`
  的 `messages_lost` 是开始计数以来丢失的条数；默认的 Fast DDS 下这个数是准确的；
  不给消息编号的 ROS 中间件（如 Cyclone DDS）下它是 -1（未知），日志里也会说明。
- 目标丢失要到下一条轨迹消息才会发现；没有消息时，什么都不变。

### `classifier`（`rcdl_ros::Classifier`）

判断画面内容（ImageNet 式的分类模型）。从 `image` 收帧；在 `classification` 上发布 `vision_msgs/Classification`，
类别按分数从高到低。帧的中心区域由 RGA 裁出并缩放进模型输入。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 分类模型 |
| `top_k` | 5 | 每个结果里的类别数 |
| `apply_softmax` | true | 模型里已含 softmax 时设 false（`yolo26n-cls`） |
| `crop_ratio` | 0.875 | 中心裁剪占帧短边的比例 |
| `labels` | `""` | 类名文本文件，一行一个；留空则用数字 |

### `semantic_segmenter`（`rcdl_ros::SemanticSegmenter`）

逐像素分类（PP-LiteSeg、YOLO 语义分割头、可行驶区域头）。从 `image` 收帧；在 `labels` 上发布与帧同尺寸的 `mono8`
`sensor_msgs/Image`：每个像素的类别号（大于 254 的记作 255）。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 语义分割模型 |
| `num_classes` | 0 | 0：用模型自己的类别数 |
| `output_index` | 0 | 放类别分数的那个模型输出 |

### `obb_detector`（`rcdl_ros::ObbDetector`）

旋转框检测（YOLO `-obb` 模型：航拍图、传送带上的包裹等不正放的东西）。从 `image` 收帧；在 `detections` 上发布
`vision_msgs/Detection2DArray`，框的旋转角放在 `bbox.center.theta`（弧度）。`overlay` 画的是包住旋转框的正框。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 旋转框模型 |
| `score_threshold`、`nms_threshold`、`max_detections` | 0.25、0.4、300 | 重叠按旋转框算 |
| `labels` | `dota` | `dota`：类别号写成 DOTA-v1 的 15 个类名；`ids`：写数字 |

### `face_detector`（`rcdl_ros::FaceDetector`）

人脸（RetinaFace）；配上身份模型和图库时还能认出是谁（ArcFace R50、LVFace-T）。从 `image` 收帧；输出：

- `faces`（`rcdl_msgs/PoseDetectionArray`）：每张脸的框和五个关键点（两眼、鼻尖、两个嘴角，画面左边的在前）；
- `detections`：同样的框，给 overlay 或跟踪器用。

没有图库时，每张脸的结果是（`face`，检测分数）。有图库时：最相似的那个人的余弦相似度达到 `match_threshold`，结果是
（人名，相似度），否则是（`unknown`，相似度）；后面再跟（`face`，检测分数）。图库是一个放照片的目录：`<人名>.jpg`
（或 `.png`），或者一个人一个子目录 `<人名>/`，放这个人的几张照片；每张照片取其中最大的那张脸。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 人脸检测模型（RetinaFace） |
| `score_threshold`、`nms_threshold`、`max_detections` | 0.5、0.4、100 | |
| `recognition_model` | `""` | 身份模型；有它时，节点会把有人脸的帧用 RGA 转成 BGR，供对齐使用 |
| `recognition_input` | `rgb888` | 身份模型的通道顺序 |
| `gallery` | `""` | 已知人脸的目录 |
| `match_threshold` | 0.4 | （RCDL 的测试里，不同人之间的相似度在 -0.1 到 0.1，同一张脸在 0.9 以上） |
| `model_input` | `bgr888` | RetinaFace 是用 BGR 训练的 |

### `text_reader`（`rcdl_ros::TextReader`）

读出画面里的文字（PP-OCR：检测模型找出文字行，识别模型逐行读）。从 `image` 收帧；在 `text` 上发布
`rcdl_msgs/TextLineArray`：每行的四边形（`corners`：左上、右上、右下、左下四个角的 x、y）、内容和两个模型的置信度，
从上到下排列。读不出内容的行不发。

检测模型和其他模型节点一样直接吃帧的 dma-buf。随后把每一行从帧里裁出来摆正（RGA 先把整帧转成 BGR 一次，CPU 逐行做透视变换），
有方向模型时把倒着的行转过来，再按 PP-OCR 的做法放进识别模型的输入（按高度缩放，右边补齐）。一页文字一帧有好几行，
每秒只能处理几帧。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 文字检测模型（`ppocrv4_det`、`ppocrv5_det`、`ppocrv6_medium_det`） |
| `recognition_model` | | 文字识别模型 |
| `dictionary` | | 它的字符表（`ppocr_keys_*.txt`） |
| `paddle_special` | false | 字符表是原始的 `ppocr_keys` 文件：补上空白符和空格 |
| `recognition_softmax` | false | 导出时没带 softmax 的识别模型（`_logits` 那些）设为 true |
| `recognition_input`、`input_scale`、`input_shift` | `rgb888`、1/255、0 | 识别模型的通道顺序；输入是浮点时像素的缩放 |
| `angle_model` | `""` | 方向模型（`ppocr_cls`）：倒着的行会被转过来 |
| `angle_threshold` | 0.9 | |
| `bin_threshold`、`box_threshold`、`unclip_ratio` | 0.3、0.6、1.5 | 检测模型的参数（PP-OCRv6：0.2、0.45、1.4） |

各版本模型该怎么设，见 Hugging Face 上的模型卡（`ruisv/rcdl-ppocr`）。

### `stereo_matcher`（`rcdl_ros::StereoMatcher`）

双目测深（Lite Any Stereo）。从 `left/image` 和 `right/image` 收帧（校正过的一对，尺寸相同），按时间戳配对；输出
（沿用左帧的 header）：

- `disparity`（`32FC1`，与左帧同尺寸）：左图每个像素在右图里的对应点偏了多少像素；
- `depth`（`32FC1`，设了 `focal_px` 和 `baseline` 时）：`focal_px * baseline / disparity`，单位同 baseline；视差小于
  `min_disparity` 处为 0。

默认由 CPU 把帧缩放到模型输入：RGA 的缩放可能让画面错开最多一个源像素，而视差是亚像素级的几何量。

| 参数 | 默认值 | |
|---|---|---|
| `model` | | 双目模型（`las2_s_640x384_fp16.rnpu`） |
| `max_skew` | 0.0 | 两个时间戳相差不超过这么多秒就能配对；0：时间戳必须相同（同一个同步的来源） |
| `focal_px`、`baseline`、`min_disparity` | 0、0、0.5 | 用于 `depth` |
| `preprocess` | `cpu` | `cpu` 或 `auto`（能用 RGA 就用） |

### `camera`（`rcdl_ros::Camera`）

V4L2 相机（USB、经 ISP 的 MIPI、HDMI 输入）在 `image` 上发布帧。相机自己的采集缓冲就是帧：每个缓冲导出为 dma-buf
交给订阅者，最后一个订阅者放手时还给驱动。NV12、NV21、BGR、RGB、灰度都不拷贝。MJPEG（多数 USB 相机 1080p 下给的格式）
由板上的 JPEG 解码器解进 dma-buf；YUYV 由 CPU 转成 NV12（一次拷贝）。帧的时间戳是驱动记录的采集时刻。
YUV 帧带着驱动给出的范围和矩阵（格式里的 quantization 和 Y'CbCr 编码），下游节点按它转换。

| 参数 | 默认值 | |
|---|---|---|
| `device` | `/dev/video0` | |
| `width`、`height` | 1280、720 | 请求的尺寸；驱动可能选别的（日志里会写） |
| `format` | `auto` | `nv12`、`nv21`、`bgr24`、`rgb24`、`grey`、`mjpeg`、`yuyv`；`auto`：按这个顺序取相机提供的第一个 |
| `fps` | 30.0 | 向驱动请求的帧率；0 保持驱动自己的 |
| `buffers` | 6 | 采集缓冲个数 |
| `max_held` | 2 | 另一个进程里的一个订阅者同时最多持有几帧 |
| `wait_for_subscribers` | true | 只在有人订阅时采集 |
| `frame_id` | `camera` | |

`v4l2-ctl --list-devices` 和 `v4l2-ctl -d /dev/videoN --list-formats-ext` 可以查看板上有哪些相机、支持什么格式。

### `image_converter`（`rcdl_ros::ImageConverter`）

用 RGA 缩放和转换帧，从 dma-buf 到 dma-buf：`image` 进，`image_out` 出。

| 参数 | 默认值 | |
|---|---|---|
| `width`、`height` | 0 | 输出尺寸；0 保持输入的 |
| `format` | `BGR888` | `NV12`、`BGR888`、`RGB888`、`RGBA8888`、`BGRA8888`、`GRAY8` |
| `pool` | 6 | 输出缓冲的个数；全部被持有时跳过这一帧 |

只在有人订阅它的输出时才工作。

### `overlay`（`rcdl_ros::Overlay`）

把检测框画在对应的帧上：`image` 与 `detections` 进（按时间戳配对），`image_out` 出。RGA 把帧拷进本节点自己的缓冲再画框，源帧不被改写。
参数：`thickness`（3）、`pool`（6）、`keep`（4：等待检测结果期间保留的帧数）。
输入是轨迹时，`draw_paths`（false）还会画出每个目标最近 `path_age`（2.0）秒走过的路径，`draw_counts`（false）画出话题
`track_counts`（由 `track_counter` 发布）里的线、区域和计数。

### 所有收帧的节点

| 参数 | 默认值 | |
|---|---|---|
| `transport` | `auto` | `auto`：本板上 RCDL 节点发的帧直接拿帧本身，其他来源收普通图像；`rcdl`：只收帧；`plain`：只收普通图像 |
| `report_period` | 5.0 | 日志里计时信息的间隔秒数；0 不输出 |
| `npu_core` | -1 | （模型节点）用哪个 NPU 核：-1 任意，0、1、2 指定一个核，3 所有核一起（RK3576 只有核 0 和 1）。`.rnpu` 模型在同一个进程里的节点会自己分散到各个核上；跨进程或用 `.rknn` 模型时请指定 |
| `autostart` | true | （所有节点）false：等待生命周期转换（见[受管节点](#受管节点生命周期)） |

每个推理节点都在日志里、并在 `/diagnostics` 上（供 `rqt_runtime_monitor` 等工具查看）报告：每秒处理的帧数、它自己每帧的用时、
从帧的时间戳到结果发出的用时，以及多少帧是不拷贝收到的、多少是普通图像、多少没收到。

### 工具

- `ros2 run rcdl_ros benchmark.py --video 码流 --models 目录`：在你的板子上跑下面的[基准测试](#基准测试)。
- `ros2 run rcdl_ros frame_bench pub 宽 高 帧率 帧数` 配合 `ros2 run rcdl_ros frame_bench sub 帧数 [plain]`，
  或 `frame_bench intra 宽 高 帧率 帧数`：测你的板子上一跳的代价（上面那张表）。
- `ros2 run rcdl_ros frame_info.py`：打印 `image` 上收到的内容；也是 Python 的示例。

## 受管节点（生命周期）

所有节点（C++ 和 Python）都是受管节点（[ROS 2 生命周期](https://design.ros2.org/articles/node_lifecycle.html)）。默认情况下
它启动时自己转到 `active`，用起来和普通节点一样；途中出错（比如模型加载失败）就带着错误信息退出。`autostart:=false` 时它停在
`unconfigured`，等生命周期管理器（Nav2 的、`launch_ros` 的事件）或你来操作：

| 转换 | 节点做什么 |
|---|---|
| `configure` | 读参数，加载模型（或打开相机、文件），创建发布者 |
| `activate` | 订阅输入：帧开始流过（来源节点开始解码或采集） |
| `deactivate` | 取消订阅：没有帧，也没有结果；模型仍在内存里 |
| `cleanup` | 释放模型、设备、发布者：NPU 内存还回去 |
| `shutdown` | 以上全部，节点进入 `finalized` |

```bash
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu -p autostart:=false
ros2 lifecycle set /detector configure      # 这时模型已加载
ros2 lifecycle set /detector activate       # 从下一帧起有检测结果
ros2 lifecycle get /detector                # active [3]
ros2 lifecycle set /detector deactivate     # 暂停
ros2 lifecycle set /detector cleanup        # 模型已卸载
```

参数在 `configure` 时读取：要改参数，在节点处于 `unconfigured` 时改，再重新 configure。`vision.launch.py autostart:=false`
让整张图都以未配置状态启动。模型节点在 `/diagnostics` 上的条目在激活之前显示 `inactive`。

## 语音与语言模型

基于 RCDL 语音模型（普通话，夹带的英文单词也能识别）和语言模型的 Python 节点，全部在 NPU 上运行。
声音以 `rcdl_msgs/Audio` 传递：16 kHz 单声道、[-1, 1] 的浮点采样，每 100 ms 一条。模型由 `scripts/fetch_models.sh` 下载；
各节点的 `models` 参数指向它们所在的目录。

```
audio_capture --/audio--> wake_word --/wake_word--> speech_recognizer --/text--> chat --/reply--> speech_synthesizer
                     \_________________________________^                                                  |
                                                         audio_player <--------------/speech---------------
```

| 节点 | 输入 | 输出 | 参数 |
|---|---|---|---|
| `audio_capture.py` | 麦克风（ALSA，经 `arecord`），或一个 `.wav` | `audio` | `device`（`default`）、`file`、`loop`、`exit_at_end`、`subscribers`（播放文件前等待的订阅者数） |
| `audio_player.py` | `speech` | 扬声器（`aplay`），或 `.wav` 文件；播放期间 `speaking`（`std_msgs/Bool`）为真 | `device`、`output_dir` |
| `wake_word.py` | `audio` | `wake_word`（`std_msgs/String`：唤醒词） | `models`、`keywords`（一行一个，`音素 @文字`；默认 你好小车、小车小车）、`reply`（听到时在 `say` 上说的话） |
| `speech_recognizer.py` | `audio` | `text`（`std_msgs/String`），一句一条 | `models`、`after_wake_word`（false）、`listen_timeout`（5.0） |
| `speech_synthesizer.py` | `say`（`std_msgs/String`） | `speech` | `models` |
| `chat.py` | `text`；action `chat` | `reply`（边写边按句发出）、`reply/full` | `model` 或 `server`、`system`、`max_new_tokens`（256）、`history`（4）、`max_context`（4096） |

- `speaking` 为真时唤醒词和识别节点不听，机器人不会听到自己说话。
- `chat.py` 把 `text` 上的请求放在一段对话里回答（保留最近 `history` 轮），回答边写边按句发出：语音合成在模型还在写后文时就开始说第一句。
  action `chat`（`rcdl_msgs/action/Chat`）单独回答一个请求，写出的文字作为反馈陆续返回，可以取消。
- `model` 是转换好的模型目录（[LLM.zh.md](LLM.zh.md)）；改用 `server` 则指向另一块板上 `python -m rcdl.llm.serve` 提供的服务，
  本板的 NPU 留给语音模型。本地模型需要 `tokenizers` 包（`conda install tokenizers`）。

`voice.launch.py` 把它们连起来：`models:=目录`；`llm:=` 模型目录或服务地址（不给则只发布识别出的文字）；
`wav:=` 用录音代替麦克风，`output_dir:=` 把回答写成 `.wav` 而不是放出来；`device:=`、`playback:=` 是 ALSA 设备；
`ack:=` 听到唤醒词时说的话（`我在。`）。

```bash
ros2 topic echo /text                      # 听到的内容
ros2 action send_goal --feedback /chat rcdl_msgs/action/Chat "{prompt: '你好'}"
```

## 基准测试

`benchmark.py` 按 ros2_benchmark 的方法测一条链路（NVIDIA 与高通公布的 ROS 2 数字就是这样测的）：以固定帧率把帧送进链路，
在链路末端、另一个进程里收结果。每条链路测两次：输入每秒 30 帧（相机的帧率），以及它的**峰值吞吐**——丢帧不超过 5% 的最高输入帧率，
每次把输入帧率提高四分之一，越界后再折半两次来找。延迟从帧在源头的时间戳（VPU 刚解出来）算到结果到达基准进程；CPU 是整块板、八个核的占用。

一块 RK3588 板（开着桌面会话，空闲），ROS 2 Jazzy（RoboStack），RCDL 0.7.0，默认调频（CPU `schedutil`，NPU `ondemand`），内核自带的 NPU 驱动；
H.264 1080p 码流；所有节点在一个进程里（隔离式容器）；`.rnpu` 模型跑在 RCDL 自己的 NPU 运行时上：

| 链路（模型） | 输入 | 输出（帧/秒） | 丢帧 | 延迟中位数 | p95 | 最大 | CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| 解码 → 检测（YOLO11n） | 每秒 30 帧 | 30.0 | 0% | 28.1 ms | 29.3 ms | 47.8 ms | 22% |
| | **峰值：57** | **54.7** | 3.9% | 45.6 ms | 53.7 ms | 55.7 ms | 23% |
| 解码 → 分割（YOLOv8n-seg） | 每秒 30 帧 | 29.2 | 2.7% | 81.7 ms | 101.3 ms | 104.4 ms | 14% |
| | **峰值：34** | **32.8** | 3.5% | 76.9 ms | 89.8 ms | 91.5 ms | 14% |
| 解码 → 姿态（YOLOv8n-pose） | 每秒 30 帧 | 30.0 | 0% | 29.1 ms | 29.8 ms | 33.0 ms | 22% |
| | **峰值：43** | **42.9** | 0.1% | 55.1 ms | 68.7 ms | 75.6 ms | 26% |
| 解码 → 深度（Depth Anything V2 S，308） | 每秒 30 帧 | 8.2 | 73% | 173.1 ms | 189.1 ms | 199.7 ms | 41% |
| | **峰值：7.8** | **7.8** | 0% | 130.1 ms | 144.1 ms | 150.6 ms | 40% |
| 解码 → 跟踪（YOLO11n + ByteTrack） | 每秒 30 帧 | 30.0 | 0% | 27.5 ms | 28.6 ms | 35.3 ms | 21% |
| | **峰值：57** | **54.9** | 3.7% | 45.9 ms | 53.7 ms | 54.8 ms | 23% |
| 解码 → 分类（YOLO26n-cls） | 每秒 30 帧 | 30.0 | 0% | 6.0 ms | 7.5 ms | 9.4 ms | 3% |
| | **峰值：240** | **230.4** | 4.0% | 4.4 ms | 9.1 ms | 22.3 ms | 28% |
| 解码 → 语义分割（PP-LiteSeg，Cityscapes） | 每秒 30 帧 | 20.2 | 33% | 121.5 ms | 137.5 ms | 141.3 ms | 19% |
| | **峰值：19.2** | **19.2** | 0% | 73.8 ms | 75.0 ms | 84.2 ms | 18% |
| 解码 → 旋转框（YOLOv8n-obb） | 每秒 30 帧 | 30.0 | 0% | 23.7 ms | 24.9 ms | 36.8 ms | 10% |
| | **峰值：54** | **54.0** | 0% | 36.7 ms | 54.6 ms | 57.7 ms | 11% |
| 解码 → 人脸（RetinaFace） | 每秒 30 帧 | 30.0 | 0% | 9.6 ms | 11.0 ms | 14.1 ms | 6% |
| | **峰值：166** | **160.5** | 3.3% | 15.2 ms | 18.6 ms | 26.8 ms | 28% |
| 解码 → 检测（RF-DETR Nano，fp16） | 每秒 30 帧 | 7.2 | 76% | 189.1 ms | 209.2 ms | 217.5 ms | 41% |
| | **峰值：6.8** | **6.8** | 0% | 140.2 ms | 159.1 ms | 195.0 ms | 39% |

- 每秒 30 帧时时钟在两帧之间降下来，每帧比满负荷时慢。峰值时节点的队列（两帧）是满的，那里的延迟大部分是排队。
- 分割链路只出框：没有人订阅 `mask`。要掩码时每个实例在 CPU 上多约 6 ms。
- Depth Anything 在 NPU 上每帧约 116 ms，fp16 的 RF-DETR 约 130 ms。
- 同一条检测链路每个节点各占一个进程（`--separate`）时峰值 54.5 帧/秒：跨进程的代价在吞吐上看不出来。
- 0.6.0 公布的同样几条链路峰值更低（检测 48、分割 26.9、姿态 38）：那时节点装在多线程容器里（见[调优](#调优)）。

### 多路流

`streams.launch.py` 每路一个来源、一个检测节点，每路一个进程，检测节点轮流用 NPU 的三个核。同一块板上四路 1080p H.264、YOLO11n，
每路按每秒 54 帧送（比它能处理的多）：

| | 四路合计（帧/秒） | 每路 |
|---|---:|---|
| ROS 2（`streams.launch.py`），`contexts:=2` | **176.8** | 34.4、54.1、54.0、34.2 |
| ROS 2（`streams.launch.py`），每个检测节点一个上下文 | 152.8 | 30.8、45.0、45.5、31.5 |
| 不经 ROS 的 RCDL：每路一个解码器和一个 `DetectionPipeline`，各一个线程 | 161.3 | |
| 不经 ROS 的 RCDL：每路一个 `AsyncVideoDetectionPipeline` | 170.3 | |

第一路和第四路共用一个核（四路、三个核），各种情形都一样。一个上下文时，ROS 链路约等于库的同步流水线（95%）；两个上下文
（`extra:="contexts=2"`）时，检测节点在解码一帧的同时 NPU 上还有下一帧，比库的异步流水线还多 4%，第二、三路跑满了送入的帧率。
第三个上下文在这里不再增加。`benchmark.py --streams 4 --contexts 2` 按 ros2_benchmark 的方法测（各路同一个帧率）。

只跑一路时（RK3588S 那块板，`benchmark.py --tasks detect` 的峰值）：一个上下文 52.5 帧/秒，`contexts:=3`（三个上下文在三个核上）
151.2 帧/秒。按相机的每秒 30 帧送时，延迟一个上下文 26 ms、三个 30 ms：需要吞吐时再开多个。

在你的板上跑：`ros2 run rcdl_ros benchmark.py --video 你的_1080p.h264 --models models`（`--tasks` 选链路，`--separate` 让每个节点各占一个进程，`--streams 4` 跑四路；其余见 `--help`）。

## 帧是怎么传的

在 `image` 上发布帧的节点提供两个话题：

| 话题 | 类型 | 给谁 |
|---|---|---|
| `image/rcdl` | `rcdl_msgs/FrameRef` | 本板上的 RCDL 节点：不拷贝地拿到帧 |
| `image` | `sensor_msgs/Image` | 其他所有节点：像素拷进消息，且只在有人订阅时才拷 |

**引用**是一条很小的消息：header、尺寸、像素格式、步长，以及去哪里取缓冲。`ros2 topic hz`、rosbag、`message_filters` 对它和对普通话题一样可用。

**缓冲**在它旁边走：

- 给**同一进程里**的订阅者：直接把帧对象交过去；
- 给**本板另一个进程里**的订阅者：dma-buf 的文件描述符经发布端的一个 Unix 套接字送过去。订阅者于是用自己的描述符持有同一块内存，
  可以原样交给 RGA、NPU 或编码器，也可以映射给 CPU。
- **另一台机器上**的订阅者无法共享内存：它收普通的 `image` 话题，更好的做法是用压缩视频（见[跨板](#跨板)）。

订阅者自己选择（`transport:=auto`）：本板有 RCDL 发布者提供帧时拿帧，否则收普通图像。
所以任何发布 `sensor_msgs/Image` 的相机驱动或 bag 都能直接喂给 RCDL 节点；那一跳会有一次拷贝，和 ROS 里任何地方一样。

**共用缓冲带来的规则：**

- **帧是只读的**。几个节点持有同一块内存。要改帧的节点自己另做一份（`overlay` 和 `image_converter` 就是这样）。
- **尽快放手**。解码器的缓冲不多，只有没人持有的缓冲才会被写入下一幅画面。发布端为其他进程里持有帧的订阅者保留每一帧；
  持有超过 `max_held` 帧的订阅者会失去最早的那帧（内存仍然有效，但可能被重新写入）。
- **订阅者出现后的第一帧它收不到**：那一帧的引用到达时，订阅者与发布端的连接还没建立。节点把这类帧计为"missed"。

## 查看图像

rviz 等查看工具收的是普通的 `image` 话题。解码器输出的帧是 NV12，多数查看工具不认：中间加一个 `image_converter`，按适合查看的尺寸看它的输出。

```bash
ros2 run rcdl_ros image_converter --ros-args -p width:=640 -p height:=360 -p format:=BGR888 \
    -r image:=/overlay/image -r image/rcdl:=/overlay/image/rcdl -r image_out:=/view
# 然后在 rviz2、rqt_image_view 或 Foxglove 里看 /view（bgr8）
```

转换在 RGA 上进行，而且只在有查看者订阅时才做。之后拷进普通消息的只是一幅小图。

在另一台机器上看，改发 JPEG：`ros2 run rcdl_ros video_encoder --ros-args -p codec:=jpeg -r image:=/overlay/image
-r image/rcdl:=/overlay/image/rcdl` 发布 `/overlay/image/compressed`，`rqt_image_view`、rviz（`compressed` 传输）和
Foxglove 都能直接显示。

## 跨板

机器之间传压缩视频：一块板上 `video_encoder`，另一块板上 `video_decoder`。到达后又是 dma-buf 帧，后面继续不拷贝。

```bash
# 板 A：相机或文件，加编码器
ros2 run rcdl_ros video_source --ros-args -p path:=street.h264
ros2 run rcdl_ros video_encoder --ros-args -p bitrate_kbps:=6000

# 板 B：解码器和模型
ros2 run rcdl_ros video_decoder --ros-args -r image:=/remote/image -r image/rcdl:=/remote/image/rcdl
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu \
    -r image:=/remote/image -r image/rcdl:=/remote/image/rcdl
```

两块板要用相同的 `ROS_DOMAIN_ID`，网络要能让 DDS 发现对方。1080p 在 6 Mbit/s 下每秒不到 1 MB，原始帧则是每秒 93 MB。
编码器设 `codec:=jpeg` 则每帧作为一张 JPEG 发在 `image/compressed` 上（带宽更大，但不用等关键帧，任何查看器都能读）；解码器也收这个话题。

## 用 C++ 写自己的节点

链接 `rcdl_transport`（用到硬件时再加 `rcdl`）。`package.xml` 里写 `<depend>rcdl_transport</depend>`；CMake：

```cmake
find_package(rcdl_transport REQUIRED)
find_package(rcdl REQUIRED)
target_link_libraries(my_node rclcpp::rclcpp rcdl_transport::rcdl_transport rcdl::rcdl)
```

**收帧：**

```cpp
#include "rcdl_transport/subscriber.hpp"

sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
    this, "image", rclcpp::QoS(2).reliable(),
    [this](rcdl_transport::FramePtr frame) {
      const rcdl::ImageView& v = frame->view;   // v.fd、v.width、v.height、v.format、步长
      auto dets = pipeline_->process(v);         // 硬件直接读这块 dma-buf
      // 需要 CPU 访问时：
      rcdl_transport::Mapped pixels(frame);      // pixels 存活期间保持映射
      use(pixels.data(), pixels.size());
    });                                          // 最后一个 FramePtr 释放时，帧归还
```

`frame->view` 就是 RCDL 的 `ImageView`：RCDL 里所有接收图像的函数都接收它
（`rcdl::rgaResize`、`DetectionPipeline::process`、`VideoEncoder::encode` 等）。第一个参数可以是任意节点：`rclcpp::Node`
里写 `this`，`rclcpp_lifecycle::LifecycleNode` 里写 `*this`（凡是能构造 `rclcpp::node_interfaces::NodeInterfaces` 的都行）。

**发帧：**

```cpp
#include "rcdl_transport/pool.hpp"
#include "rcdl_transport/publisher.hpp"

pub_ = std::make_unique<rcdl_transport::FramePublisher>(this, "image_out", rclcpp::QoS(4).reliable());
pool_ = rcdl_transport::FramePool::create(1280, 720, rcdl::PixelFormat::BGR888);

if (auto image = pool_->acquire()) {             // 订阅者持有全部缓冲时返回空
  rcdl::rgaResize(image->deviceView(), in->view);
  pub_->publish(rcdl_transport::FramePool::frame(in->header, std::move(image)));
}
```

`makeFrame(header, std::move(video_frame))` 包装解码器的 `rcdl::VideoFrame`；
`makeFrame(header, dma_buf, view)` 包装你自己的缓冲（比如相机导出成 dma-buf 的采集缓冲）。

## 用 Python 写自己的节点

```python
import rclpy
from rclpy.node import Node
from rcdl_ros.frames import FrameSubscriber

class Reader(Node):
    def __init__(self):
        super().__init__("reader")
        self.sub = FrameSubscriber(self, "image", self.on_frame)

    def on_frame(self, frame):
        with frame:                               # 结束时归还缓冲
            pixels = frame.numpy()                # 帧自己的内存，只读
            print(frame.width, frame.height, frame.format, pixels[:frame.height].mean())
```

- 打包格式（`BGR888` 等）得到 `[高, 宽, 通道]`。NV12 得到按行排列的整块缓冲，每行 `wstride` 字节：
  前 `height` 行是亮度平面，色度平面从第 `hstride` 行开始。
- `frame.fd` 是 dma-buf 的描述符，可交给接收 fd 的接口（要不拷贝地在帧上跑 RCDL 的模型，请用 C++ 写节点：RCDL 的 Python 接口收的是 numpy 数组）。
- 要在帧之后继续用的数据请拷贝（`pixels.copy()`），并尽快离开 `with` 块。
- 其他机器上的、以及非 RCDL 节点发布的帧不会从这里收到：按通常的方式订阅它们的 `sensor_msgs/Image`。

## 调优

- **吞吐**。源节点设 `fps:=0.0` 时，解码只受帧归还的速度限制，可能远快于最慢的节点：跟不上的节点会跳帧，多解的帧还会和它抢资源。
  要知道一条链路能持续跑多快，就像 `benchmark.py` 那样逐步提高 `fps`，直到开始丢帧（见[基准测试](#基准测试)）。节点的日志行能看出慢的是它自己（每帧用时）还是上游。
- **解码器的 `max_held`**：订阅者确实需要同时留住几帧（跟踪、攒批）时调大；每加一帧要多占解码器的缓冲（1080p 的 NV12 一帧 3 MB）。
- **一个进程还是多个**。进程内一跳 0.5 ms，进程间 0.8 ms：按想要的隔离程度来选，不必按速度选。
- **容器**。launch 文件把节点装进隔离式容器：每个节点有自己的执行器和线程，节点可以同时计算，谁也不等谁。
  多线程容器（`component_container_mt`）会让模型节点慢很多：实测检测链路在那里每秒 39 帧，隔离式容器里 54 帧
  （帧已就绪而节点还在忙时，它的执行器在空转）。`RCDL_ROS_CONTAINER=single`（所有节点一个线程）或 `multi` 让 launch 文件换用别的容器。
  自己写容器时，把模型节点装进 `component_container_isolated`（Lyrical：`component_container --isolated`），或单线程容器。
- **时钟**。默认调频下，帧率低时板子在两帧之间会降频，每帧的用时变长（YOLO11n 在每秒 30 帧时是 23 ms，而不是 18 ms）。
  帧率不受影响；对延迟敏感的链路可以把 CPU 调频策略设为 `performance`。
- **QoS**。节点在帧话题上用可靠、小深度的 QoS：引用很小，丢一条就是丢一帧。跟不上的订阅者会跳帧，而不是越积越晚。

## 常见问题

**节点日志里是 "0 frames without a copy, N as plain images"**：它的帧来自非 RCDL 的发布者，或另一台机器上的发布者。这是预期的退路。
如果发布者确实是本板上的 RCDL 节点，检查两者是否以同一用户、在同一网络命名空间里运行（有独立命名空间的容器连不上发布端的套接字）。

**"the decoder waits for a free buffer"**：订阅者占住了解码器的全部缓冲。更早放手，或调大 `max_held`（解码器的缓冲也会相应增加）。

**"every output buffer is held by a subscriber: frames skipped"**（`image_converter`、`overlay`）：同上，针对该节点自己的缓冲池；调大 `pool`。

**`ros2 topic echo /image/rcdl` 有引用，但查看工具里没有画面**：查看工具收的是普通话题 `/image`，而且需要它认识的格式，见[查看图像](#查看图像)。

**两块板之间什么都收不到**：帧本身不能跨机器；用 `video_encoder` 和 `video_decoder`（见[跨板](#跨板)），或者用普通话题。

**节点加载 `.rknn` 模型时报 `librknnrt.so: cannot open shared object file`**：RCDL 不附带瑞芯微的运行时（见 [INSTALL.zh.md](INSTALL.zh.md)）。`.rnpu` 模型不需要它。

## 限制

- 经 conda（RoboStack）安装的 ROS 2 Jazzy 与 Lyrical，Python 3.12；用 apt 装的 ROS 2 要从源码编译 RCDL（测过：Ubuntu 24.04 与 Jazzy）。
- RCDL 的其他任务（开放词表检测、可提示分割、超分辨率、光流、全身姿态……）没有节点：
  在自己的节点里通过 RCDL 的 C++ 或 Python 接口调用，帧的收取方式如上文所示。
- 相机节点用内核的虚拟测试相机（`vivid`）测过除 MJPEG 外的上述各格式；MJPEG 走的是 RCDL 单独测试过的同一个硬件 JPEG 解码器。
- 语音：上面列出的普通话模型，16 kHz 单声道，声音经 ALSA 的 `arecord` 和 `aplay`（alsa-utils）。
- 帧在同一用户、同一网络命名空间的进程之间共享。
- 在 RK3588 / RK3588S 上测试。

## 开发这些包

这些包在仓库的 `ros/` 下：它就是一个 colcon 工作区的 `src`。

```
ros/rcdl_msgs        FrameRef、Audio、Keypoint2D、PoseDetection(Array)、TextLine(Array)、TrackEvent、TrackCounts、Chat action
ros/rcdl_transport   Frame、FramePublisher、FrameSubscriber、FramePool、帧通道（C++）
ros/rcdl_ros         C++ 节点（src/）、Python 节点（scripts/）、launch 文件、
                     rcdl_ros.frames 与 rcdl_ros.audio（Python）、测试
```

在板上编译，依赖你自己编译的 RCDL（[INSTALL.zh.md](INSTALL.zh.md)）或 conda 包：

```bash
conda create -n rcdl-ros-dev -c robostack-jazzy -c conda-forge python=3.12 ros-jazzy-ros-base \
    ros-jazzy-vision-msgs ros-jazzy-diagnostic-msgs ros-jazzy-rclcpp-components ros-jazzy-rclcpp-lifecycle \
    ros-jazzy-ros2lifecycle colcon-common-extensions cmake ninja compilers libopencv
# （Lyrical：同样用 robostack-lyrical 和 ros-lyrical-*）
conda activate rcdl-ros-dev

cmake --install build --prefix $HOME/rcdl-prefix          # 把 RCDL 自己的构建安装到某处
mkdir -p ~/ros_ws && ln -s $PWD/ros ~/ros_ws/src && cd ~/ros_ws
colcon build --cmake-args -DCMAKE_PREFIX_PATH="$HOME/rcdl-prefix;$CONDA_PREFIX"
source install/setup.bash
export LD_LIBRARY_PATH=$HOME/rcdl-prefix/lib:$LD_LIBRARY_PATH
```

C++ 节点不使用 `cv_bridge`。有两个节点用到 OpenCV（人脸图库读照片、文字行的透视变换），用的也只是 RCDL 自己链接的那一份：
同一进程里再来一个版本容易出问题。

**测试**（`ros/rcdl_ros/test`）在板上运行，需要一段短视频和模型：

```bash
export RCDL_ROS_VIDEO=people.h264 RCDL_ROS_MODEL=models/yolo11n_rk3588.rnpu   # RCDL_ROS_MODELS：模型目录
export RCDL_ROS_DATA=data                     # 仓库里的图片
export RCDL_ROS_LLM=qwen3.5-0.8b-w8           # 可选：对话节点
export RCDL_ROS_CAMERA=/dev/video0 RCDL_ROS_CAMERA_FORMATS=nv12,yuyv           # 可选：相机
python -m pytest ros/rcdl_ros/test -q
```

`test_track_counter.py`（事件和计数与库的结果逐条对照）和 `test_interfaces.py` 不需要板子，只要编译好的工作区和 `rcdl`。后者把
`rcdl_msgs` 每个类型的类型哈希与 `ros/rcdl_msgs/type_hashes.txt` 对照：字段或名字一变，就是另一个类型，与旧节点和旧 bag 不再匹配。

`RCDL_ROS_DATA`（仓库的 `data/`，默认在模型目录旁边）里是测试用来生成视频的图片。它们检查：进程之间的一跳没有拷贝；
每个视觉节点的结果在每一帧上都与库本身的相同（框、关节点、轨迹、类别、人脸、文字相同，掩码与类别图的像素相同，深度图与视差图逐位相同）；
人脸节点能叫出图库里的人名；`autostart:=false` 的节点按生命周期转换工作；被重映射的节点能收另一个节点的普通图像；
帧能以 JPEG 发出、再解回帧；launch 文件里的整条链路能运行（一个进程和多个进程）；Python 节点能收到帧；
相机节点在每种格式下都直接交出采集缓冲，且各格式的画面一致；语音整图能听到唤醒词和随后的请求（有模型时还能回答）；
对话 action 能流式返回回答。缺少资源的测试会跳过。

**帧通道**（`rcdl_transport/channel.hpp`）：发布端在一个抽象的 Unix 套接字（`SOCK_SEQPACKET`）上监听。每一帧，每个已连接的订阅者收到一个包：
帧的令牌，附带描述符（`SCM_RIGHTS`）；订阅者放手时把令牌发回来。与发布端同进程的订阅者通过进程内的一张表找到发布端，直接拿到帧对象。
话题上的 `FrameRef` 带着通道的名字和板子的启动标识，订阅者据此区分本机与远端的发布者。

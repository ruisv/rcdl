# RCDL in ROS 2

[中文](ROS2.zh.md)

RCDL's ROS 2 packages put the board's hardware behind ordinary ROS 2 nodes: cameras, the video
decoder and encoder (MPP), the 2D accelerator (RGA) and the NPU, with nodes for detection
(YOLO, RF-DETR, oriented boxes), instance and semantic segmentation, pose, depth (one camera or a
stereo pair), tracking, classification, faces and text, for speech, and for a language model.
Between those nodes a frame is never copied. It stays in the dma-buf the camera or the decoder
wrote it to, and every node that needs it is handed that same buffer: inside one process, and
between processes on one board.

- **Standard interfaces.** Detections are `vision_msgs/Detection2DArray`, classes
  `vision_msgs/Classification`, masks and depth `sensor_msgs/Image`. Every frame topic also exists
  as a plain `sensor_msgs/Image`, so rviz, rosbag and any other node work unchanged. Every node is
  a managed (lifecycle) node.
- **Zero-copy across processes too.** The usual zero-copy schemes for ROS 2 work only between
  nodes loaded into one process; here separate processes share the buffer as well.
- **One install.** conda packages beside RoboStack's ROS 2 Jazzy or Lyrical; nothing changes in
  the system. With a ROS 2 installed from apt, build from source.

**Contents:** [What it costs](#what-it-costs) · [Install](#install) · [Quick start](#quick-start) ·
[The nodes](#the-nodes) · [Several streams](#several-streams) · [Speech and the language model](#speech-and-the-language-model) ·
[Managed nodes (lifecycle)](#managed-nodes-lifecycle) · [Benchmarks](#benchmarks) · [How frames travel](#how-frames-travel) · [Viewing frames](#viewing-frames) ·
[Across boards](#across-boards) · [Your own node in C++](#your-own-node-in-c) ·
[Your own node in Python](#your-own-node-in-python) · [Tuning](#tuning) ·
[Troubleshooting](#troubleshooting) · [Limits](#limits) · [Developing the packages](#developing-the-packages)

## What it costs

One hop of a frame from a node to the next, on an RK3588S board (ROS 2 Jazzy, default governors,
30 frames a second; the latency is from just before `publish()` to the subscriber holding the
frame):

| | 640 × 640 | 1920 × 1080 | 3840 × 2160 | the publisher's CPU, a 1080p frame |
|---|---:|---:|---:|---:|
| `sensor_msgs/Image`, two processes, Fast DDS | 22 ms | 24 ms | 101 ms | 7.7 ms |
| `sensor_msgs/Image`, two processes, Zenoh | 10 ms | 32 ms | 55 ms | 11.8 ms |
| `sensor_msgs/Image`, one process (intra-process) | 0.5 ms | 0.7 ms | 0.8 ms | 0.3 ms (+ 2.9 ms filling the message) |
| **RCDL frame, two processes** | **0.8 ms** | **0.8 ms** | **0.8 ms** | **0.2 ms** |
| **RCDL frame, one process** | **0.5 ms** | **0.5 ms** | **0.5 ms** | **0.2 ms** |

A plain image costs more with every pixel; an RCDL frame costs the same at any size, because
only a reference and a file descriptor move.

A whole graph (H.264 1080p decoded, YOLO11n on every frame, as fast as it goes) does 54 frames/s
on the RK3588S board, more than the library's own pipeline without ROS does on the same stream
in one thread (46.8): in ROS the decoding runs in a thread of its own, beside the model. What each
graph sustains, and its latency: [Benchmarks](#benchmarks).

## Install

RCDL's ROS 2 packages are conda packages that sit beside [RoboStack](https://robostack.github.io)'s
ROS 2 Jazzy or Lyrical. On the board (Miniforge or any conda):

```bash
conda create -n rcdl-ros -c https://mirrors.ruis.ai/conda -c robostack-jazzy -c conda-forge \
    python=3.12 ros-jazzy-rcdl ros-jazzy-ros-base rcdl
conda activate rcdl-ros

# or ROS 2 Lyrical Luth:
conda create -n rcdl-ros-lyrical -c https://mirrors.ruis.ai/conda -c robostack-lyrical -c conda-forge \
    python=3.12 ros-lyrical-rcdl ros-lyrical-ros-base rcdl
```

| package | what it holds |
|---|---|
| `ros-jazzy-rcdl` (`ros-lyrical-rcdl`) | all of the three below |
| `ros-jazzy-rcdl-msgs` | the `rcdl_msgs` messages |
| `ros-jazzy-rcdl-transport` | `rcdl_transport`: frames between nodes without a copy (a C++ library) |
| `ros-jazzy-rcdl-ros` | `rcdl_ros`: the nodes, the launch files, the Python side |
| `librcdl`, `rcdl` | RCDL itself (the C++ library, the Python package): what the nodes are built on, and all you need without ROS |

The board needs what RCDL needs ([INSTALL.md](INSTALL.md)): access to the NPU, RGA, the video
codecs and every node in `/dev/dma_heap/`, not `system` alone, for your user
([permissions](INSTALL.md#permissions)). Models come as for RCDL: `scripts/fetch_models.sh` or Hugging Face
([MODELS.md](MODELS.md)).

To build the packages yourself, see [Developing the packages](#developing-the-packages).

### With a ROS 2 from apt

On Ubuntu 24.04 with ROS 2 Jazzy installed the usual way (packages.ros.org, `/opt/ros/jazzy`),
build RCDL and the packages from source, with the system's compiler and libraries throughout: a
conda package beside a system ROS would bring a second C++ runtime into the same process.

```bash
sudo apt install ros-jazzy-ros-base ros-jazzy-vision-msgs ros-jazzy-diagnostic-msgs \
    ros-jazzy-rclcpp-components ros-jazzy-rclcpp-lifecycle python3-colcon-common-extensions \
    python3-venv python3-dev libopencv-dev cmake ninja-build g++
# the board image's librga and librockchip_mpp (and their headers) are used as they are

git clone https://github.com/ruisv/rcdl.git && cd rcdl
python3 -m venv --system-site-packages ~/rcdl-venv && ~/rcdl-venv/bin/pip install nanobind   # to build the Python module
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$HOME/rcdl-venv/bin/python
cmake --build build && cmake --install build --prefix $HOME/rcdl-prefix

source /opt/ros/jazzy/setup.bash
mkdir -p ~/ros_ws && ln -s $PWD/ros ~/ros_ws/src && cd ~/ros_ws
colcon build --cmake-args -DCMAKE_PREFIX_PATH=$HOME/rcdl-prefix
source install/setup.bash
source ~/rcdl-venv/bin/activate          # (the Python nodes run in it: it sees the system's packages too)
export LD_LIBRARY_PATH=$HOME/rcdl-prefix/lib:$LD_LIBRARY_PATH
export PYTHONPATH=<the clone>/build:<the clone>/python:$PYTHONPATH
```

The Python nodes (speech, the language model) use that Python module; the chat node also needs
`pip install tokenizers` in the venv.

## Quick start

A video file decoded, detected on, drawn on and encoded again:

```bash
ros2 launch rcdl_ros detect.launch.py video:=street.h264 model:=models/yolo11n_rk3588.rnpu \
    output:=detected.h264
```

```
video_source ──/image──▶ detector ──/detections──▶ overlay ──/overlay/image──▶ video_encoder
      └────────────────────/image──────────────────▶┘                              └▶ detected.h264
```

While it runs, in another terminal:

```bash
ros2 topic echo --once /detections          # vision_msgs/Detection2DArray
ros2 topic hz /image/rcdl                   # the frame references: one per frame
ros2 run rcdl_ros frame_info.py             # a Python node reading the frames, without a copy
```

The nodes run in one process (a component container). `separate:=true` gives each its own
process; the frames are not copied either way. `fps:=0.0` decodes as fast as the graph takes them.

Each node also runs alone:

```bash
ros2 run rcdl_ros video_source --ros-args -p path:=street.h264
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu
```

**Other tasks, and a camera.** `vision.launch.py` puts any of the vision nodes behind a video
file or a camera:

```bash
ros2 launch rcdl_ros vision.launch.py task:=segment model:=models/yolov8n-seg_rk3588.rnpu \
    video:=street.h264 overlay:=true
ros2 launch rcdl_ros vision.launch.py task:=pose model:=models/yolov8n-pose_rk3588.rnpu \
    camera:=/dev/video0 width:=1280 height:=720
```

`task` is `detect`, `segment`, `pose`, `depth`, `track`, `classify`, `semantic`, `obb`, `face`
or `text`; the results go to `/detections` (and `/mask`), `/poses`, `/depth`, `/tracks`,
`/classification`, `/labels`, `/faces` or `/text`. `overlay:=true` draws the boxes onto the
frames (`/overlay/image`), `separate:=true` gives each node its own process, and
`extra:="key=value,..."` sets the task node's other parameters (for example
`extra:="keypoint_decode=cell_relative_whole"` for a YOLO26 pose model, `extra:="decoder=detr"`
for RF-DETR, or the recognizer for text:
`extra:="recognition_model=models/ppocrv4_rec_rk3588.rnpu,dictionary=data/ppocr_keys_v1_6625.txt"`).

**Several streams, a stereo pair:**

```bash
ros2 launch rcdl_ros streams.launch.py videos:=cam1.h264,cam2.h264,cam3.h264,cam4.h264 \
    model:=models/yolo11n_rk3588.rnpu                  # /stream0/detections ... /stream3/detections
ros2 launch rcdl_ros stereo.launch.py model:=models/las2_s_640x384_fp16.rnpu \
    left:=/dev/video0 right:=/dev/video2 focal_px:=700.0 baseline:=0.12   # /disparity, /depth
```

**A voice assistant.** A wake word, one request, an answer spoken back, every model on the NPU:

```bash
ros2 launch rcdl_ros voice.launch.py models:=models llm:=qwen3.5-0.8b-w8
```

See [Speech and the language model](#speech-and-the-language-model).

## The nodes

All of them are components (`rcdl_ros::Name`, in `rcdl_ros_components`): load them into a
container, or run the executable of the same name.

### `video_source` (`rcdl_ros::VideoSource`)

A video through the hardware decoder: an elementary stream file, a file in a container (MP4,
MKV, MPEG-TS, MOV ...) or a network stream (an IP camera's `rtsp://`, `rtmp://`, `srt://`,
`http://` ...). Publishes frames on `image`: the decoder's own NV12 buffers, each saying what
its stream signals of its colours (full range or studio swing, BT.601 or BT.709), which the
nodes downstream convert by. Containers and streams are read by FFmpeg's libavformat and
decoded by the VPU; only what the VPU cannot decode is decoded by FFmpeg on the CPU.

```bash
ros2 run rcdl_ros video_source --ros-args -p path:="rtsp://user:password@camera/stream"
```

A live stream is published frame by frame as it arrives, read with low latency (RTSP over TCP),
and opened again when it drops; the node keeps trying until the camera answers. The password in
an RTSP URL is not logged.

| parameter | default | |
|---|---|---|
| `path` | | the file, or the stream's URL |
| `codec` | `""` | an elementary stream's: `h264`, `h265`, `mjpeg`; empty: by the file's extension. VP8, VP9 and AV1 need a container (`.ivf`, `.mkv`, `.webm` ...), with `codec` left empty |
| `fps` | -1 | frames a second; 0 decodes as fast as the subscribers take them; -1: the file's own rate (30 for an elementary stream, which carries none). A live stream: as it arrives |
| `loop` | true | start over at the end of a file |
| `exit_at_end` | false | with `loop` off: shut the process down after the last frame |
| `wait_for_subscribers` | true | decode only while somebody listens |
| `max_held` | 4 | frames one subscriber in another process may hold at once |
| `frame_id` | `camera` | |

### `video_decoder` (`rcdl_ros::VideoDecoder`)

Compressed pictures through the hardware decoder, as frames on `image`. `sensor_msgs/CompressedImage`
in on `image/compressed_video` (`format` `h264` or `h265`, as
`video_encoder` publishes, or `vp8`, `vp9`, `av1` with one whole picture a message) or on
`image/compressed` (JPEG images: `format` `jpeg`, or image_transport's `bgr8; jpeg compressed
bgr8`). Parameters: `max_held` (4), `frame_id` (the incoming one).

### `video_encoder` (`rcdl_ros::VideoEncoder`)

Frames on `image` through the hardware encoder, as `sensor_msgs/CompressedImage`, and optionally
into a file:

- `h264`, `h265`: on `image/compressed_video`, one access unit a message;
- `jpeg`: on `image/compressed`, every frame a JPEG image. That is the topic of image_transport's
  `compressed` transport, which rviz, `rqt_image_view`, Foxglove and web viewers read.

| parameter | default | |
|---|---|---|
| `codec` | `h264` | `h264`, `h265` or `jpeg` |
| `bitrate_kbps` | 4000 | (video) |
| `fps` | 30 | (video) what the rate control assumes |
| `gop` | 0 | (video) key-frame distance; 0: the encoder's default (two seconds) |
| `quality` | 80 | (JPEG) 1 to 100 |
| `output` | `""` | also write the stream to this file (JPEG: the images one after another, an MJPEG file) |

### `detector` (`rcdl_ros::Detector`)

Object detection on the NPU. Frames in on `image`, `vision_msgs/Detection2DArray` out on
`detections`, with the frame's header. The frame goes from its dma-buf through RGA (resize,
colour conversion, letterbox) into the NPU's input: the CPU touches no pixel. Boxes are in the
frame's own pixels.

| parameter | default | |
|---|---|---|
| `model` | | a detection model, `.rnpu` or `.rknn` |
| `decoder` | `yolo` | `yolo`: the YOLO families RCDL decodes (the frame letterboxed onto the input, NMS); `detr`: RF-DETR and alike (the frame stretched onto the input, queries, no NMS; the library's own threshold for it is 0.5) |
| `score_threshold` | 0.25 | |
| `nms_threshold` | 0.45 | |
| `max_detections` | 300 | |
| `labels` | `coco` | `coco`: class ids as COCO names in `hypothesis.class_id`; `ids`: as numbers |
| `model_input` | `rgb888` | the channel order the model was built with: `rgb888` or `bgr888` |
| `contexts` | 1 | (`yolo`) frames in flight on this many NPU contexts. The callback only letterboxes a frame into a free context and lets go of it; inference and decoding overlap, and the results still go out in the frames' order. With `npu_core` -1, context i runs on core i % 3; with a core given, all run on it. See [Several streams](#several-streams) |

### `segmenter` (`rcdl_ros::Segmenter`)

Instance segmentation (YOLO `-seg` models; RF-DETR-Seg with `decoder:=detr`). Frames in on
`image`; out, with the frame's header:

- `detections` (`vision_msgs/Detection2DArray`): the instances' boxes, best first;
- `mask` (`sensor_msgs/Image`, `mono8`, the frame's size): 0 is background, `i + 1` the pixels of
  detection `i`; where two overlap, the better one's.

The masks are made on the CPU (about 6 ms an instance at 720p), and only while somebody
subscribes to `mask`: without one the node computes boxes only, at the model's own speed.

| parameter | default | |
|---|---|---|
| `model` | | an instance segmentation model, `.rnpu` or `.rknn` |
| `decoder` | `yolo` | `yolo` or `detr`, as for `detector` |
| `score_threshold`, `nms_threshold` | 0.25, 0.45 | |
| `max_detections` | 100 | at most 255 (the mask's values) |
| `mask_threshold` | 0.5 | a pixel belongs to an instance above this |
| `masks` | true | false: never compute masks |
| `labels`, `model_input` | `coco`, `rgb888` | as for `detector` |

### `pose_estimator` (`rcdl_ros::PoseEstimator`)

Body poses (YOLO `-pose` models). Frames in on `image`; out on `poses`
(`rcdl_msgs/PoseDetectionArray`: each body's box and its joints, in the frame's pixels, each with
a score) and the same boxes on `detections`, for an overlay or a tracker.

| parameter | default | |
|---|---|---|
| `model` | | a pose model |
| `score_threshold`, `nms_threshold`, `max_detections` | 0.25, 0.45, 300 | |
| `keypoint_decode` | `model_pixels` | how the model gives its joints: `model_pixels` (YOLOv8 / YOLO11 exports), `cell_relative_whole` (YOLO26) |
| `keypoints` | 17 | joints a body |

### `depth_estimator` (`rcdl_ros::DepthEstimator`)

Depth from one camera (Depth Anything V2 and alike). Frames in on `image`; out on `depth`, a
`sensor_msgs/Image` of `32FC1`. The values are the model's: Depth Anything gives relative
inverse depth (big is near), here scaled to [0, 1] in each frame.

| parameter | default | |
|---|---|---|
| `model` | | a depth model |
| `resolution` | `model` | `model`: the map as the model made it, over the frame's area only (308 × 173 for a 16:9 frame and a 308 model); `source`: scaled to the frame's size (a 1080p map is 8 MB a message) |
| `normalize` | true | scale each map to [0, 1] |
| `inverse` | false | 1 / value |

### `tracker` (`rcdl_ros::Tracker`)

Objects detected and followed from frame to frame (ByteTrack; with a re-identification model,
by appearance too). Frames in on `image`; out on `tracks`, a `vision_msgs/Detection2DArray` whose
each detection's `id` is its track's number, kept while the object stays in view. An `overlay`
fed with tracks colours each by its number, as `rcdl.track_color` does.

| parameter | default | |
|---|---|---|
| `model` | | a detection model |
| `reid_model` | `""` | a re-identification model (one crop to one embedding); the node then maps the frame for the crops |
| `score_threshold`, `nms_threshold`, `max_detections` | 0.25, 0.45, 300 | |
| `track_threshold` | 0.5 | a detection above this may start a track |
| `match_threshold` | 0.8 | |
| `track_buffer` | 30 | frames a lost track is kept |
| `frame_rate` | 30 | the stream's, for `track_buffer` |
| `use_stamps` | false | move the tracks by the time between the frames' stamps instead of one step a frame. **Set it for a camera, a network stream, or whenever frames are left out** |
| `predict_ahead` | 0.0 | above 0: also publish on `predicted_tracks` (`Detection2DArray`, the same ids) where the tracks will be so many seconds after the frame; the message's stamp is that moment |

How far ahead a prediction is of use: [API.md](API.md#prediction).

### `track_counter` (`rcdl_ros::TrackCounter`)

Counts tracked objects at lines and in zones. Tracks in on `tracks`, from the `tracker` node or
any other that gives its detections ids; it takes no frames and no NPU, so it may run on any machine.

```bash
ros2 launch rcdl_ros vision.launch.py task:=track model:=models/yolo11n_rk3588.rnpu video:=street.h264 \
    line:="0,540,1920,540" zone:="600,600,1300,600,1500,1000,400,1000" overlay:=true paths:=true
ros2 topic echo /track_events
```

- `track_events` (`rcdl_msgs/TrackEvent`): one message for each object that crosses a line
  (`LINE_IN`, `LINE_OUT`), enters or leaves a zone, is inside when first seen (`ZONE_APPEARED`)
  or lost inside (`ZONE_VANISHED`); with the moment and the place, the object's box, how long it was inside, and the
  count after it. `header` is that of the tracks message the box is from: its `frame_id` names the
  source, its stamp fits one picture. `time` is the moment itself, between two frames.
- `track_counts` (`rcdl_msgs/TrackCounts`, latched: a late subscriber gets the last one): every line and zone
  with its position, its counts, and the same by class. Sent when a count changes.
- The service `~/reset` (`std_srvs/Trigger`) starts from zero, and so does activating the node. In both
  messages `counting_since` says when that was, and `seq` numbers the events since: a gap means
  events were lost; another `counting_since`, or a `seq` that goes back, that the counting began anew.

| parameter | default | |
|---|---|---|
| `lines`, `zones` | `[]` | names, e.g. `["gate"]`; at least one |
| `<name>.points` | | a line: `[x, y, x, y]`, its two ends; a zone: `x, y` of three corners or more. Pixels of the picture |
| `anchor` | `bottom_center` | the point of a box that counts, where the object stands; or `center` |
| `margin` | 0.05 | how far beyond the border it must be, in box sizes, so that a shaking box is not counted twice |
| `forget_after` | 2.0 | seconds a missing track is waited for; longer than the tracker's `track_buffer` |
| `publish_period` | 1.0 | seconds between two `track_counts` at least; 0: at every change |
| `image_width`, `image_height` | 0 | the picture's size, passed on in the messages (the tracks do not say it); 0: not known |

"In" is from the line's right side to its left, looking from its first end to its second: upwards over a
line drawn from left to right. What counts, and what happens to lost tracks: [API.md](API.md#paths-lines-and-zones).

- A track's id is unique only until its tracker is restarted. The node knows a restarted tracker by its
  publisher and takes its tracks for new ones.
- When the node is held up for longer than its queue lasts (100 messages), tracks messages are lost, and what happened
  meanwhile may be missing from the counts. The log says so, and `messages_lost` in `track_counts` is how many
  since the counting began. It is -1, not known, with a ROS middleware that does not number its messages, such as
  Cyclone DDS; the log says that too. With Fast DDS, the default, it is exact.
- A lost object is found missing at the next tracks message. While none come, nothing changes.

### `classifier` (`rcdl_ros::Classifier`)

What a frame shows (ImageNet-style classifiers). Frames in on `image`; out on `classification`, a
`vision_msgs/Classification` with the best classes first. The centre of the frame is cropped and
scaled into the model's input by RGA.

| parameter | default | |
|---|---|---|
| `model` | | a classification model |
| `top_k` | 5 | classes in each result |
| `apply_softmax` | true | false for a model with the softmax inside (`yolo26n-cls`) |
| `crop_ratio` | 0.875 | the centre crop's share of the frame's shorter side |
| `labels` | `""` | a text file of class names, one a line; empty: numbers |

### `semantic_segmenter` (`rcdl_ros::SemanticSegmenter`)

A class for every pixel (PP-LiteSeg, YOLO semantic heads, drivable-area heads). Frames in on
`image`; out on `labels`, a `sensor_msgs/Image` of `mono8` the frame's size: each pixel's class id
(255 for an id above 254).

| parameter | default | |
|---|---|---|
| `model` | | a semantic segmentation model |
| `num_classes` | 0 | 0: the model's own count |
| `output_index` | 0 | the model output that holds the class scores |

### `obb_detector` (`rcdl_ros::ObbDetector`)

Oriented (rotated) boxes (YOLO `-obb` models: aerial pictures, parcels on a belt, anything not
upright). Frames in on `image`; out on `detections`, a `vision_msgs/Detection2DArray` whose boxes
carry their rotation in `bbox.center.theta` (radians). `overlay` draws the upright rectangle
around each.

| parameter | default | |
|---|---|---|
| `model` | | an oriented-box model |
| `score_threshold`, `nms_threshold`, `max_detections` | 0.25, 0.4, 300 | the overlap is the rotated boxes' |
| `labels` | `dota` | `dota`: class ids as the 15 DOTA-v1 names; `ids`: as numbers |

### `face_detector` (`rcdl_ros::FaceDetector`)

Faces (RetinaFace) and, with an identity model and a gallery, whose they are (ArcFace R50,
LVFace-T). Frames in on `image`; out:

- `faces` (`rcdl_msgs/PoseDetectionArray`): each face's box and five landmarks (the eyes, the nose,
  the corners of the mouth, the viewer's left first);
- `detections`: the same boxes, for an overlay or a tracker.

Without a gallery a face's result is (`face`, the detector's score). With one it is (the person's
name, the cosine similarity of the best match) when the similarity reaches `match_threshold`,
(`unknown`, that similarity) otherwise; (`face`, the detector's score) follows. The gallery is a
directory of photos: `<name>.jpg` (or `.png`), or a directory `<name>/` of several photos of one
person; the biggest face in each photo is taken.

| parameter | default | |
|---|---|---|
| `model` | | a face detection model (RetinaFace) |
| `score_threshold`, `nms_threshold`, `max_detections` | 0.5, 0.4, 100 | |
| `recognition_model` | `""` | an identity model; the node then converts each frame with faces to BGR (RGA) for the alignment |
| `recognition_input` | `rgb888` | its channel order |
| `gallery` | `""` | the directory of known faces |
| `match_threshold` | 0.4 | (different people score about 0 to 0.1 against each other, one face against itself above 0.9) |
| `model_input` | `bgr888` | RetinaFace is trained on BGR |

### `text_reader` (`rcdl_ros::TextReader`)

Text in the picture (PP-OCR: a detector finds the lines, a recognizer reads each). Frames in on
`image`; out on `text`, an `rcdl_msgs/TextLineArray`: each line's quadrilateral (`corners`: x, y of
the top-left, top-right, bottom-right and bottom-left corners), what it says, and both models'
confidences, top to bottom. Lines that read as nothing are left out.

The detector takes the frame's dma-buf like every model node. Each line is then cut out of the
frame and turned upright (RGA converts the frame to BGR once, the CPU warps each line), turned
the right way up by the direction model if there is one, and fitted to the recognizer's input as
PP-OCR does (scaled to its height, padded on the right). A page of text is several lines a frame:
expect a few frames a second.

| parameter | default | |
|---|---|---|
| `model` | | a text detection model (`ppocrv4_det`, `ppocrv5_det`, `ppocrv6_medium_det`) |
| `recognition_model` | | a text recognition model |
| `dictionary` | | its character list (`ppocr_keys_*.txt`) |
| `paddle_special` | false | the dictionary is a bare `ppocr_keys` file: add the blank and the space |
| `recognition_softmax` | false | true for a recognizer exported without its softmax (the `_logits` models) |
| `recognition_input`, `input_scale`, `input_shift` | `rgb888`, 1/255, 0 | the recognizer's channel order, and its pixels' scaling when its input is float |
| `angle_model` | `""` | a direction model (`ppocr_cls`): lines upside down are turned over |
| `angle_threshold` | 0.9 | |
| `bin_threshold`, `box_threshold`, `unclip_ratio` | 0.3, 0.6, 1.5 | the detector's (PP-OCRv6: 0.2, 0.45, 1.4) |

The models' cards on Hugging Face (`ruisv/rcdl-ppocr`) give each version's settings.

### `stereo_matcher` (`rcdl_ros::StereoMatcher`)

Depth from a stereo pair (Lite Any Stereo). Frames in on `left/image` and `right/image` (a
rectified pair, one size), paired by their stamps; out, with the left frame's header:

- `disparity` (`32FC1`, the left frame's size): how far each left pixel's match lies in the right
  frame, in pixels;
- `depth` (`32FC1`, with `focal_px` and `baseline` set): `focal_px * baseline / disparity`, in the
  baseline's unit; 0 where the disparity is under `min_disparity`.

Each frame is resized onto the model's input by the CPU by default: RGA's resize can move the
picture by up to a source pixel, and a disparity is sub-pixel geometry.

| parameter | default | |
|---|---|---|
| `model` | | a stereo model (`las2_s_640x384_fp16.rnpu`) |
| `max_skew` | 0.0 | seconds two stamps may differ by and still pair; 0: equal stamps (one synchronized source) |
| `focal_px`, `baseline`, `min_disparity` | 0, 0, 0.5 | for `depth` |
| `preprocess` | `cpu` | `cpu` or `auto` (RGA where it can) |

### `camera` (`rcdl_ros::Camera`)

A V4L2 camera (USB, MIPI through the ISP, an HDMI input) as frames on `image`. The camera's own
capture buffers are the frames: each is exported as a dma-buf and handed to the subscribers, and
goes back to the driver when the last of them lets go of it. Nothing is copied for NV12, NV21,
BGR, RGB and grey. MJPEG, what most USB cameras give at 1080p, is decoded by the board's JPEG
decoder into a dma-buf; YUYV is converted to NV12 by the CPU (one copy). The frame's stamp is the
driver's capture time. A YUV frame carries what the driver says of its levels and matrix (its
format's quantization and Y'CbCr encoding), which the nodes downstream convert by.

| parameter | default | |
|---|---|---|
| `device` | `/dev/video0` | |
| `width`, `height` | 1280, 720 | what to ask for; the driver may choose another size (the log says which) |
| `format` | `auto` | `nv12`, `nv21`, `bgr24`, `rgb24`, `grey`, `mjpeg`, `yuyv`; `auto`: the first the camera offers, in that order |
| `fps` | 30.0 | asked of the driver; 0: leave its own |
| `buffers` | 6 | capture buffers |
| `max_held` | 2 | frames one subscriber in another process may hold at once |
| `wait_for_subscribers` | true | capture only while somebody listens |
| `frame_id` | `camera` | |

`v4l2-ctl --list-devices` and `v4l2-ctl -d /dev/videoN --list-formats-ext` show what a board has.

### `image_converter` (`rcdl_ros::ImageConverter`)

Frames resized and converted by RGA, from dma-buf to dma-buf: `image` in, `image_out` out.

| parameter | default | |
|---|---|---|
| `width`, `height` | 0 | the output size; 0 keeps the input's |
| `format` | `BGR888` | `NV12`, `BGR888`, `RGB888`, `RGBA8888`, `BGRA8888`, `GRAY8` |
| `pool` | 6 | output buffers; a frame is skipped while all are held |

It works only while somebody subscribes to its output.

### `overlay` (`rcdl_ros::Overlay`)

A frame with its detections' boxes drawn on it: `image` and `detections` in (matched by stamp),
`image_out` out. RGA copies the frame into a buffer of the node's own and draws there; the source
frame is not written to. Parameters: `thickness` (3), `pool` (6), `keep` (4: frames kept while
their detections are awaited). Fed with tracks, `draw_paths` (false) also draws the way each has come in the last
`path_age` (2.0) seconds, and `draw_counts` (false) the lines and zones of the topic `track_counts` with their numbers, as
the `track_counter` publishes them.

### Every node that takes frames

| parameter | default | |
|---|---|---|
| `transport` | `auto` | `auto`: the frame itself from an RCDL node on this board, a plain image from anything else; `rcdl`: frames only; `plain`: plain images only |
| `report_period` | 5.0 | seconds between timing lines in the log; 0: none |
| `npu_core` | -1 | (model nodes) the NPU core: -1 any, 0, 1 or 2 that core, 3 all of them together (an RK3576 has cores 0 and 1). With `.rnpu` models the nodes of one process spread over the cores by themselves; across processes, or with `.rknn` models, set it |
| `autostart` | true | (every node) false: wait for the lifecycle transitions ([Managed nodes](#managed-nodes-lifecycle)) |

Every inference node logs, and publishes on `/diagnostics` (for `rqt_runtime_monitor` and the
like), its frames a second, its own time a frame, the time from the frame's stamp to its result,
and how many frames came without a copy, as plain images, or not at all.

### Tools

- `ros2 run rcdl_ros benchmark.py --video V --models DIR`: the [benchmarks](#benchmarks) below, on
  your board.
- `ros2 run rcdl_ros frame_bench pub W H HZ N` with `ros2 run rcdl_ros frame_bench sub N [plain]`,
  or `frame_bench intra W H HZ N`: what one hop costs on your board (the table above).
- `ros2 run rcdl_ros frame_info.py`: prints what arrives on `image`; a Python example.

## Managed nodes (lifecycle)

Every node, C++ and Python, is a managed node ([ROS 2 lifecycle](https://design.ros2.org/articles/node_lifecycle.html)).
By default it moves itself to `active` as it starts, so it behaves like a plain node; a failure
on the way (a model that does not load) ends it with the message. With `autostart:=false` it
waits in `unconfigured` for a lifecycle manager (Nav2's, `launch_ros` events) or for you:

| transition | what the node does |
|---|---|
| `configure` | reads its parameters, loads its model (or opens its camera, its file), makes its publishers |
| `activate` | subscribes to its input: frames flow through it (a source starts decoding or capturing) |
| `deactivate` | unsubscribes: no frames, no results; the model stays loaded |
| `cleanup` | lets go of the model, the device, the publishers: the NPU memory is free again |
| `shutdown` | all of it, and the node is `finalized` |

```bash
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu -p autostart:=false
ros2 lifecycle set /detector configure      # the model is loaded now
ros2 lifecycle set /detector activate       # detections from the next frame on
ros2 lifecycle get /detector                # active [3]
ros2 lifecycle set /detector deactivate     # paused
ros2 lifecycle set /detector cleanup        # the model unloaded
```

Parameters are read at `configure`: change them while the node is `unconfigured`, and configure
again. `vision.launch.py autostart:=false` brings a whole graph up unconfigured. Every model node's
entry on `/diagnostics` says `inactive` until it is active.

## Speech and the language model

Python nodes on RCDL's speech models (Mandarin, and English words in it) and its language model,
everything on the NPU. Sound travels as `rcdl_msgs/Audio`: 16 kHz mono float samples in [-1, 1],
a message every 100 ms. The models come from `scripts/fetch_models.sh`; each node's `models`
parameter says where they are.

```
audio_capture --/audio--> wake_word --/wake_word--> speech_recognizer --/text--> chat --/reply--> speech_synthesizer
                     \_________________________________^                                                  |
                                                         audio_player <--------------/speech---------------
```

| node | in | out | parameters |
|---|---|---|---|
| `audio_capture.py` | a microphone (ALSA, through `arecord`), or a `.wav` | `audio` | `device` (`default`), `file`, `loop`, `exit_at_end`, `subscribers` (wait for this many before playing a file) |
| `audio_player.py` | `speech` | a loudspeaker (`aplay`), or `.wav` files; `speaking` (`std_msgs/Bool`) while it plays | `device`, `output_dir` |
| `wake_word.py` | `audio` | `wake_word` (`std_msgs/String`: the keyword) | `models`, `keywords` (one a line, `phones @text`; default 你好小车, 小车小车), `reply` (said on `say` when heard) |
| `speech_recognizer.py` | `audio` | `text` (`std_msgs/String`), an utterance at a time | `models`, `after_wake_word` (false), `listen_timeout` (5.0) |
| `speech_synthesizer.py` | `say` (`std_msgs/String`) | `speech` | `models` |
| `chat.py` | `text`; the action `chat` | `reply` (a sentence at a time, as written), `reply/full` | `model` or `server`, `system`, `max_new_tokens` (256), `history` (4), `max_context` (4096) |

- The wake word and the recogniser stop listening while `speaking` is true, so a robot does not
  hear itself.
- `chat.py` answers a request on `text` within a conversation (the last `history` exchanges),
  and publishes the answer a sentence at a time: the synthesiser speaks the first sentence while
  the model is still writing the rest. The action `chat` (`rcdl_msgs/action/Chat`) answers one
  request on its own, with the text as feedback while it is written; it can be cancelled.
- `model` is a converted model's directory ([LLM.md](LLM.md)); `server` instead is the address of
  one served by `python -m rcdl.llm.serve` on another board, which leaves this board's NPU to the
  speech models. A local model needs the `tokenizers` package (`conda install tokenizers`).

`voice.launch.py` connects them: `models:=DIR`, `llm:=` a model's directory or a server's
address (without it the recognised text is only published), `wav:=` a recording instead of the
microphone and `output_dir:=` the replies as `.wav` files instead of the loudspeaker, `device:=`
and `playback:=` the ALSA devices, `ack:=` what to say when the wake word is heard (`我在。`).

```bash
ros2 topic echo /text                      # what was heard
ros2 action send_goal --feedback /chat rcdl_msgs/action/Chat "{prompt: '你好'}"
```

## Benchmarks

`benchmark.py` measures a graph the way ros2_benchmark does (the method behind NVIDIA's and
Qualcomm's published ROS 2 numbers): frames are played into the graph at a fixed rate, and its
results are taken at its end, in another process. Each graph runs at 30 frames a second in (a
camera's rate), and at its **peak throughput**: the highest input rate it keeps up with, losing
at most 5% of the frames, found by raising the rate a quarter at a time and then halving the
step twice. Latency runs from a
frame's stamp at the source (just decoded by the VPU) to its result arriving at the benchmark;
CPU is the whole board's, all eight cores.

An RK3588 board (a desktop session open, idle), ROS 2 Jazzy (RoboStack), RCDL 0.7.0, the default
governors (CPU `schedutil`, NPU `ondemand`), the kernel's own NPU driver; an H.264 1080p stream;
every node in one process (an isolated container); `.rnpu` models on RCDL's NPU runtime:

| graph (model) | in | out (frames/s) | lost | latency median | p95 | max | CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| decode → detect (YOLO11n) | 30 frames/s | 30.0 | 0% | 28.1 ms | 29.3 ms | 47.8 ms | 22% |
| | **peak: 57** | **54.7** | 3.9% | 45.6 ms | 53.7 ms | 55.7 ms | 23% |
| decode → segment (YOLOv8n-seg) | 30 frames/s | 29.2 | 2.7% | 81.7 ms | 101.3 ms | 104.4 ms | 14% |
| | **peak: 34** | **32.8** | 3.5% | 76.9 ms | 89.8 ms | 91.5 ms | 14% |
| decode → pose (YOLOv8n-pose) | 30 frames/s | 30.0 | 0% | 29.1 ms | 29.8 ms | 33.0 ms | 22% |
| | **peak: 43** | **42.9** | 0.1% | 55.1 ms | 68.7 ms | 75.6 ms | 26% |
| decode → depth (Depth Anything V2 S, 308) | 30 frames/s | 8.2 | 73% | 173.1 ms | 189.1 ms | 199.7 ms | 41% |
| | **peak: 7.8** | **7.8** | 0% | 130.1 ms | 144.1 ms | 150.6 ms | 40% |
| decode → track (YOLO11n + ByteTrack) | 30 frames/s | 30.0 | 0% | 27.5 ms | 28.6 ms | 35.3 ms | 21% |
| | **peak: 57** | **54.9** | 3.7% | 45.9 ms | 53.7 ms | 54.8 ms | 23% |
| decode → classify (YOLO26n-cls) | 30 frames/s | 30.0 | 0% | 6.0 ms | 7.5 ms | 9.4 ms | 3% |
| | **peak: 240** | **230.4** | 4.0% | 4.4 ms | 9.1 ms | 22.3 ms | 28% |
| decode → semantic (PP-LiteSeg, Cityscapes) | 30 frames/s | 20.2 | 33% | 121.5 ms | 137.5 ms | 141.3 ms | 19% |
| | **peak: 19.2** | **19.2** | 0% | 73.8 ms | 75.0 ms | 84.2 ms | 18% |
| decode → oriented boxes (YOLOv8n-obb) | 30 frames/s | 30.0 | 0% | 23.7 ms | 24.9 ms | 36.8 ms | 10% |
| | **peak: 54** | **54.0** | 0% | 36.7 ms | 54.6 ms | 57.7 ms | 11% |
| decode → faces (RetinaFace) | 30 frames/s | 30.0 | 0% | 9.6 ms | 11.0 ms | 14.1 ms | 6% |
| | **peak: 166** | **160.5** | 3.3% | 15.2 ms | 18.6 ms | 26.8 ms | 28% |
| decode → detect (RF-DETR Nano, fp16) | 30 frames/s | 7.2 | 76% | 189.1 ms | 209.2 ms | 217.5 ms | 41% |
| | **peak: 6.8** | **6.8** | 0% | 140.2 ms | 159.1 ms | 195.0 ms | 39% |

- At 30 frames a second the clocks come down between frames, and a frame takes longer than it
  would at full load. At a peak the node's queue (two frames) is full, which is most of the
  latency there.
- The segmentation graph gives boxes: nobody subscribes to `mask`. With masks each instance adds
  about 6 ms on the CPU.
- Depth Anything takes about 116 ms a frame on the NPU, RF-DETR in fp16 about 130 ms.
- The same detection graph with each node in a process of its own (`--separate`) peaks at 54.5
  frames a second: what crossing processes costs is not visible in the throughput.
- 0.6.0 published lower peaks for the same graphs (detect 48, segment 26.9, pose 38): it loaded
  the nodes into a multi-threaded container ([Tuning](#tuning)).

### Several streams

`streams.launch.py` runs a source and a detector per stream, each stream in a process of its own,
the detectors on the NPU's three cores in turn. Four 1080p H.264 streams with YOLO11n on the board
above, each stream played at 54 frames a second (more than it can take):

| | frames/s, the four together | each stream |
|---|---:|---|
| ROS 2 (`streams.launch.py`), `contexts:=2` | **176.8** | 34.4, 54.1, 54.0, 34.2 |
| ROS 2 (`streams.launch.py`), one context a detector | 152.8 | 30.8, 45.0, 45.5, 31.5 |
| RCDL without ROS: a decoder and a `DetectionPipeline` per stream, a thread each | 161.3 | |
| RCDL without ROS: an `AsyncVideoDetectionPipeline` per stream | 170.3 | |

The first and the fourth stream share a core (four streams, three cores), in each case alike. With
one context, the ROS graph does about what the library's synchronous pipeline does (95%). With two
(`extra:="contexts=2"`), a detector has a second frame on the NPU while it decodes the first, and the
graph does 4% more than the library's asynchronous pipeline; the second and third streams then run
at the rate they are played at. A third context adds nothing here. `benchmark.py --streams 4
--contexts 2` measures it the ros2_benchmark way (every stream at one rate).

One stream alone, on the RK3588S board (`benchmark.py --tasks detect`, peak): 52.5 frames a second
with one context, 151.2 with `contexts:=3`, the three contexts on the three cores. At a camera's 30
frames a second the latency is 26 ms with one context and 30 ms with three: use more than one when
the throughput is needed.

Run it on your board: `ros2 run rcdl_ros benchmark.py --video your_1080p.h264 --models models`
(`--tasks` picks graphs, `--separate` puts each node in its own process, `--streams 4` runs four
streams; `--help` for the rest).

## How frames travel

A node that publishes frames on `image` offers two topics:

| topic | type | for |
|---|---|---|
| `image/rcdl` | `rcdl_msgs/FrameRef` | RCDL nodes on this board: the frame without a copy |
| `image` | `sensor_msgs/Image` | everything else: the pixels are copied into it, only while somebody subscribes |

**The reference** is a small message: the header, the size, the pixel format, the strides, and
where to get the buffer. `ros2 topic hz`, rosbag and `message_filters` work on it as on any topic.

**The buffer** goes beside it:

- to a subscriber **in the same process**, the frame object itself is handed over;
- to a subscriber **in another process on the board**, the dma-buf's file descriptor is sent over
  a Unix socket of the publisher's. The subscriber then has the same memory under a descriptor of
  its own, and can give it to RGA, the NPU or an encoder as it is, or map it for the CPU.
- A subscriber **on another machine** cannot share memory: it takes the plain `image` topic, or
  better a compressed one ([Across boards](#across-boards)).

A subscriber picks by itself (`transport:=auto`): the frame when an RCDL publisher on its board
offers it, the plain image otherwise. So any camera driver or bag that publishes
`sensor_msgs/Image` feeds an RCDL node as it is; that one hop then carries a copy, as it would
anywhere in ROS.

**Rules that follow from sharing the buffer:**

- **A frame is read-only.** Several nodes hold the same memory. A node that changes a frame makes
  one of its own (as `overlay` and `image_converter` do).
- **Let go of a frame soon.** A decoder has few buffers, and writes the next picture into one
  only when nobody holds it. The publisher keeps each frame for the subscribers in other processes
  that hold it; one that holds more than `max_held` loses its oldest (the memory stays valid, but
  may be written again).
- **The first frame after a subscriber appears is not delivered to it**: its reference arrives
  before the subscriber's connection to the publisher exists. Nodes count these as missed.

## Viewing frames

rviz and other viewers take the plain `image` topic. A decoder's frames are NV12, which few
viewers show: put an `image_converter` in between and view its output, at a size that suits the
viewer.

```bash
ros2 run rcdl_ros image_converter --ros-args -p width:=640 -p height:=360 -p format:=BGR888 \
    -r image:=/overlay/image -r image/rcdl:=/overlay/image/rcdl -r image_out:=/view
# then show /view (bgr8) in rviz2, rqt_image_view or Foxglove
```

The conversion runs on RGA, and only while a viewer is subscribed. The copy into the plain
message is then of a small image.

From another machine, view JPEG images instead: `ros2 run rcdl_ros video_encoder --ros-args -p
codec:=jpeg -r image:=/overlay/image -r image/rcdl:=/overlay/image/rcdl` publishes
`/overlay/image/compressed`, which `rqt_image_view`, rviz (`compressed` transport) and Foxglove
show as it is.

## Across boards

Between machines, send compressed video: `video_encoder` on one board, `video_decoder` on the
other. The frames are dma-buf frames again on arrival, and go on without copies.

```bash
# board A: the camera or file, and the encoder
ros2 run rcdl_ros video_source --ros-args -p path:=street.h264
ros2 run rcdl_ros video_encoder --ros-args -p bitrate_kbps:=6000

# board B: the decoder and the model
ros2 run rcdl_ros video_decoder --ros-args -r image:=/remote/image -r image/rcdl:=/remote/image/rcdl
ros2 run rcdl_ros detector --ros-args -p model:=models/yolo11n_rk3588.rnpu \
    -r image:=/remote/image -r image/rcdl:=/remote/image/rcdl
```

Both boards need the same `ROS_DOMAIN_ID` and a network DDS discovery works on. 1080p at 6 Mbit/s
is under 1 MB a second, where the raw frames would be 93 MB. `codec:=jpeg` on the encoder sends
each frame as a JPEG on `image/compressed` instead (more bandwidth, no key-frame wait, and any
viewer reads it); the decoder takes that topic as well.

## Your own node in C++

Link `rcdl_transport` (and `rcdl` for the hardware). `package.xml`: `<depend>rcdl_transport</depend>`;
CMake:

```cmake
find_package(rcdl_transport REQUIRED)
find_package(rcdl REQUIRED)
target_link_libraries(my_node rclcpp::rclcpp rcdl_transport::rcdl_transport rcdl::rcdl)
```

**Receiving frames:**

```cpp
#include "rcdl_transport/subscriber.hpp"

sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
    this, "image", rclcpp::QoS(2).reliable(),
    [this](rcdl_transport::FramePtr frame) {
      const rcdl::ImageView& v = frame->view;   // v.fd, v.width, v.height, v.format, the strides
      auto dets = pipeline_->process(v);         // hardware reads the dma-buf directly
      // CPU access, when you need it:
      rcdl_transport::Mapped pixels(frame);      // mapped while `pixels` lives
      use(pixels.data(), pixels.size());
    });                                          // the frame goes back when the last FramePtr does
```

`frame->view` is RCDL's `ImageView`: every RCDL function that takes an image takes it
(`rcdl::rgaResize`, `DetectionPipeline::process`, `VideoEncoder::encode`, ...). The first
argument is any node: `this` in an `rclcpp::Node`, `*this` in an `rclcpp_lifecycle::LifecycleNode`
(anything `rclcpp::node_interfaces::NodeInterfaces` is made from).

**Publishing frames:**

```cpp
#include "rcdl_transport/pool.hpp"
#include "rcdl_transport/publisher.hpp"

pub_ = std::make_unique<rcdl_transport::FramePublisher>(this, "image_out", rclcpp::QoS(4).reliable());
pool_ = rcdl_transport::FramePool::create(1280, 720, rcdl::PixelFormat::BGR888);

if (auto image = pool_->acquire()) {             // null while subscribers hold every buffer
  rcdl::rgaResize(image->deviceView(), in->view);
  pub_->publish(rcdl_transport::FramePool::frame(in->header, std::move(image)));
}
```

`makeFrame(header, std::move(video_frame))` wraps a decoder's `rcdl::VideoFrame`;
`makeFrame(header, dma_buf, view)` wraps a buffer of your own (a camera's, exported as a dma-buf).

## Your own node in Python

```python
import rclpy
from rclpy.node import Node
from rcdl_ros.frames import FrameSubscriber

class Reader(Node):
    def __init__(self):
        super().__init__("reader")
        self.sub = FrameSubscriber(self, "image", self.on_frame)

    def on_frame(self, frame):
        with frame:                               # gives the buffer back
            pixels = frame.numpy()                # the frame's own memory, read-only
            print(frame.width, frame.height, frame.format, pixels[:frame.height].mean())
```

- A packed format (`BGR888`, ...) gives `[height, width, channels]`. NV12 gives the buffer as
  rows of `wstride` bytes: the first `height` rows are the luma plane, and the chroma plane starts
  at row `hstride`.
- `frame.fd` is the dma-buf's descriptor, for APIs that take one (to run RCDL's models on a frame
  without copying it, write the node in C++: RCDL's Python API takes images as numpy arrays).
- Copy what must outlive the frame (`pixels.copy()`), and leave the `with` block soon.
- Frames from other machines and from nodes that are not RCDL's are not delivered here: subscribe
  to their `sensor_msgs/Image` the usual way.

## Tuning

- **Throughput.** `fps:=0.0` on the source decodes as fast as frames are let go of, which can be
  well ahead of the slowest node: a node that falls behind skips frames, and the extra decoding
  competes with it. To find what a graph sustains, raise `fps` until frames are lost, as
  `benchmark.py` does ([Benchmarks](#benchmarks)). A node's log line tells whether it is the slow
  one (its time a frame) or what feeds it.
- **`max_held`** on a decoder: raise it when a subscriber legitimately keeps several frames (a
  tracker, a batch); each unit costs decoder buffers (a 1080p NV12 frame is 3 MB).
- **One process or several.** A hop costs 0.5 ms inside a process and 0.8 ms between two: choose
  by what you want isolated, not by speed.
- **The container.** The launch files load the nodes into an isolated container: each node gets an
  executor and a thread of its own, so nodes compute at the same time and none waits on another.
  A multi-threaded container (`component_container_mt`) costs a model node a lot: measured, a
  detection graph did 39 frames a second there against 54 isolated (its executor spins on a frame
  that is ready but whose node is still busy). `RCDL_ROS_CONTAINER=single` (one thread for all) or
  `multi` makes the launch files use another kind. In a container of your own, load model nodes
  into `component_container_isolated` (Lyrical: `component_container --isolated`), or a
  single-threaded one.
- **Clocks.** Under the default governors a board clocks down between frames at low frame rates,
  and each frame then takes longer (23 ms instead of 18 ms for YOLO11n at 30 frames a second).
  The frame rate is unaffected; latency-critical graphs can pin the CPU governor to `performance`.
- **QoS.** The nodes use reliable, small-depth QoS on frame topics: a reference is tiny, and a
  lost one is a lost frame. A subscriber that falls behind skips frames rather than delaying them.

## Troubleshooting

**A node logs "0 frames without a copy, N as plain images"**: its frames come from a publisher
that is not an RCDL node, or one on another machine. That is the expected fallback. If the
publisher is an RCDL node on the same board, check that both run as the same user and in the same
network namespace (a container with its own namespace cannot reach the publisher's socket).

**"the decoder waits for a free buffer"**: subscribers hold every decoder buffer. Let go of
frames sooner, or raise `max_held` (which also gives the decoder more buffers).

**"every output buffer is held by a subscriber: frames skipped"** (`image_converter`, `overlay`):
the same, for that node's pool; raise `pool`.

**`ros2 topic echo /image/rcdl` shows references but a viewer shows nothing**: viewers take the
plain topic `/image`, and need a format they know: see [Viewing frames](#viewing-frames).

**Nothing arrives between two boards**: frames do not cross machines by themselves; use
`video_encoder` and `video_decoder` ([Across boards](#across-boards)), or the plain topic.

**`librknnrt.so: cannot open shared object file`** when a node loads a `.rknn` model: RCDL does
not ship Rockchip's runtime ([INSTALL.md](INSTALL.md)). `.rnpu` models do not need it.

## Limits

- ROS 2 Jazzy and Lyrical from conda (RoboStack), Python 3.12; a ROS 2 from apt with RCDL built
  from source (tested: Ubuntu 24.04 and Jazzy).
- RCDL's other tasks (open-vocabulary detection, promptable segmentation, super-resolution,
  optical flow, whole-body pose, ...) have no node: use them from a node of your own through
  RCDL's C++ or Python API, with frames taken as shown above.
- The camera node has been tested with the kernel's virtual test camera (`vivid`) in every format
  above but MJPEG, which goes through the same hardware JPEG decoder RCDL tests on its own.
- Speech: the Mandarin models listed above, 16 kHz mono, sound through ALSA's `arecord` and
  `aplay` (alsa-utils).
- Frames are shared between processes of one user in one network namespace.
- Tested on RK3588 / RK3588S.

## Developing the packages

The packages are in `ros/` of the repository: a colcon workspace's `src`.

```
ros/rcdl_msgs        FrameRef, Audio, Keypoint2D, PoseDetection(Array), TextLine(Array), TrackEvent, TrackCounts, the Chat action
ros/rcdl_transport   Frame, FramePublisher, FrameSubscriber, FramePool, the frame channel (C++)
ros/rcdl_ros         the C++ nodes (src/), the Python nodes (scripts/), launch files,
                     rcdl_ros.frames and rcdl_ros.audio (Python), tests
```

Build them on the board, against an RCDL you built ([INSTALL.md](INSTALL.md)) or the conda
package:

```bash
conda create -n rcdl-ros-dev -c robostack-jazzy -c conda-forge python=3.12 ros-jazzy-ros-base \
    ros-jazzy-vision-msgs ros-jazzy-diagnostic-msgs ros-jazzy-rclcpp-components ros-jazzy-rclcpp-lifecycle \
    ros-jazzy-ros2lifecycle colcon-common-extensions cmake ninja compilers libopencv
# (Lyrical: robostack-lyrical and ros-lyrical-* the same way)
conda activate rcdl-ros-dev

cmake --install build --prefix $HOME/rcdl-prefix          # RCDL's own build, installed somewhere
mkdir -p ~/ros_ws && ln -s $PWD/ros ~/ros_ws/src && cd ~/ros_ws
colcon build --cmake-args -DCMAKE_PREFIX_PATH="$HOME/rcdl-prefix;$CONDA_PREFIX"
source install/setup.bash
export LD_LIBRARY_PATH=$HOME/rcdl-prefix/lib:$LD_LIBRARY_PATH
```

The C++ nodes do not use `cv_bridge`. Two of them use OpenCV (the face gallery's photos, the
text lines' warp), and only the one RCDL itself links: a second version in the same process is
asking for trouble.

**Tests** (`ros/rcdl_ros/test`) run on the board with a short video and the models:

```bash
export RCDL_ROS_VIDEO=people.h264 RCDL_ROS_MODEL=models/yolo11n_rk3588.rnpu   # RCDL_ROS_MODELS: the
export RCDL_ROS_DATA=data                     # the repository's pictures      # models' directory
export RCDL_ROS_LLM=qwen3.5-0.8b-w8           # optional: the chat node
export RCDL_ROS_CAMERA=/dev/video0 RCDL_ROS_CAMERA_FORMATS=nv12,yuyv           # optional: a camera
python -m pytest ros/rcdl_ros/test -q
```

`RCDL_ROS_DATA` (the repository's `data/`, by default next to the models) holds the pictures the
tests make their streams of. They check that a hop between processes copies nothing; that every
vision node's results are the library's own on every frame (the same boxes, joints, tracks,
classes, faces and text, the same mask and label pixels, bit-identical depth and disparity maps);
that the face node names the people of its gallery; that a node with `autostart:=false` follows
its lifecycle transitions; that a remapped node takes another node's plain images; that frames
cross as JPEG images and come back as frames; that the launch files' graphs run (in one process
and in several); that a Python node receives the frames; that the camera node hands out its
capture buffers in each format, with the same picture in each; that the voice graph hears the wake
word and the requests after it (and, with a model, answers them); and that the chat action streams
its answer. A test without its assets is skipped.

`test_track_counter.py` (events and counts against the library's) and `test_interfaces.py` need no board, only the
built workspace and `rcdl`. The latter compares the type hash of every `rcdl_msgs` type with
`ros/rcdl_msgs/type_hashes.txt`: another field, or another name for one, is another type, which old nodes
and bags do not match.

**The frame channel** (`rcdl_transport/channel.hpp`): a publisher listens on an abstract Unix
socket (`SOCK_SEQPACKET`). Per frame, each connected subscriber gets one packet, the frame's
token with the descriptor attached (`SCM_RIGHTS`), and sends the token back when it lets the
frame go. A subscriber in the publisher's process is found in a process-wide table and is handed
the frame object instead. The `FrameRef` on the topic carries the channel's name and the board's
boot id, by which a subscriber tells a local publisher from a remote one.

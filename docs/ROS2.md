# RCDL in ROS 2

[中文](ROS2.zh.md)

RCDL's ROS 2 packages put the board's hardware behind ordinary ROS 2 nodes: the video decoder
and encoder (MPP), the 2D accelerator (RGA) and the NPU. Between those nodes a frame is never
copied. It stays in the dma-buf the decoder wrote it to, and every node that needs it is handed
that same buffer: inside one process, and between processes on one board.

- **Standard interfaces.** Detections are `vision_msgs/Detection2DArray`. Every frame topic also
  exists as a plain `sensor_msgs/Image`, so rviz, rosbag and any other node work unchanged.
- **Zero-copy across processes too.** The usual zero-copy schemes for ROS 2 work only between
  nodes loaded into one process; here separate processes share the buffer as well.
- **One install.** conda packages beside RoboStack's ROS 2 Jazzy; nothing changes in the system.

**Contents:** [What it costs](#what-it-costs) · [Install](#install) · [Quick start](#quick-start) ·
[The nodes](#the-nodes) · [How frames travel](#how-frames-travel) · [Viewing frames](#viewing-frames) ·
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

A whole graph (H.264 1080p decoded, YOLO11n on every frame): 55 frames/s with the nodes in one
process, 54 with each node its own process. The library's own pipeline without ROS, in one
thread, does 51.5 on the same stream: ROS adds no cost, and the decoder gets a thread of its own.

## Install

RCDL's ROS 2 packages are conda packages that sit beside [RoboStack](https://robostack.github.io)'s
ROS 2 Jazzy. On the board (Miniforge or any conda):

```bash
conda create -n rcdl-ros -c https://mirrors.ruis.ai/conda -c robostack-jazzy -c conda-forge \
    python=3.12 ros-jazzy-rcdl ros-jazzy-ros-base rcdl
conda activate rcdl-ros
```

| package | what it holds |
|---|---|
| `ros-jazzy-rcdl` | all of the three below |
| `ros-jazzy-rcdl-msgs` | the `rcdl_msgs` messages |
| `ros-jazzy-rcdl-transport` | `rcdl_transport`: frames between nodes without a copy (a C++ library) |
| `ros-jazzy-rcdl-ros` | `rcdl_ros`: the nodes, the launch files, the Python side |
| `librcdl`, `rcdl` | RCDL itself (the C++ library, the Python package): what the nodes are built on, and all you need without ROS |

The board needs what RCDL needs ([INSTALL.md](INSTALL.md)): access to the NPU, RGA and the video
codecs for your user. Models come as for RCDL: `scripts/fetch_models.sh` or Hugging Face
([MODELS.md](MODELS.md)).

To build the packages yourself, see [Developing the packages](#developing-the-packages).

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

## The nodes

All of them are components (`rcdl_ros::Name`, in `rcdl_ros_components`): load them into a
container, or run the executable of the same name.

### `video_source` (`rcdl_ros::VideoSource`)

A video elementary stream file through the hardware decoder. Publishes frames on `image`: the
decoder's own NV12 buffers.

| parameter | default | |
|---|---|---|
| `path` | | the stream's file: Annex-B H.264 / H.265, or VP9, AV1, MJPEG |
| `codec` | `""` | `h264`, `h265`, `vp9`, `av1`, `mjpeg`; empty: by the file's extension |
| `fps` | 30.0 | frames a second; 0 decodes as fast as the subscribers take them |
| `loop` | true | start over at the end |
| `exit_at_end` | false | with `loop` off: shut the process down after the last frame |
| `wait_for_subscribers` | true | decode only while somebody listens |
| `max_held` | 4 | frames one subscriber in another process may hold at once |
| `frame_id` | `camera` | |

### `video_decoder` (`rcdl_ros::VideoDecoder`)

A compressed video topic through the hardware decoder: `sensor_msgs/CompressedImage` in on
`image/compressed_video` (`format` `h264` or `h265`, as `video_encoder` publishes), frames out on
`image`. Parameters: `max_held` (4), `frame_id` (the incoming one).

### `video_encoder` (`rcdl_ros::VideoEncoder`)

Frames on `image` through the hardware encoder: `sensor_msgs/CompressedImage` on
`image/compressed_video`, one access unit a message, and optionally a file.

| parameter | default | |
|---|---|---|
| `codec` | `h264` | or `h265` |
| `bitrate_kbps` | 4000 | |
| `fps` | 30 | what the rate control assumes |
| `gop` | 0 | key-frame distance; 0: the encoder's default (two seconds) |
| `output` | `""` | also write the stream to this file |

### `detector` (`rcdl_ros::Detector`)

Object detection on the NPU. Frames in on `image`, `vision_msgs/Detection2DArray` out on
`detections`, with the frame's header. The frame goes from its dma-buf through RGA (resize,
colour conversion, letterbox) into the NPU's input: the CPU touches no pixel. Boxes are in the
frame's own pixels.

| parameter | default | |
|---|---|---|
| `model` | | a detection model, `.rnpu` or `.rknn` (the YOLO families RCDL decodes) |
| `score_threshold` | 0.25 | |
| `nms_threshold` | 0.45 | |
| `max_detections` | 300 | |
| `labels` | `coco` | `coco`: class ids as COCO names in `hypothesis.class_id`; `ids`: as numbers |
| `report_period` | 5.0 | seconds between timing lines in the log; 0: none |

The log line shows the node's frames a second, its own time a frame, the time from the frame's
stamp to its result, and how many frames came without a copy.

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
their detections are awaited).

### Every node that takes frames

| parameter | default | |
|---|---|---|
| `transport` | `auto` | `auto`: the frame itself from an RCDL node on this board, a plain image from anything else; `rcdl`: frames only; `plain`: plain images only |

### Tools

- `ros2 run rcdl_ros frame_bench pub W H HZ N` with `ros2 run rcdl_ros frame_bench sub N [plain]`,
  or `frame_bench intra W H HZ N`: what one hop costs on your board (the table above).
- `ros2 run rcdl_ros frame_info.py`: prints what arrives on `image`; a Python example.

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
is under 1 MB a second, where the raw frames would be 93 MB.

## Your own node in C++

Link `rcdl_transport` (and `rcdl` for the hardware). `package.xml`: `<depend>rcdl_transport</depend>`;
CMake:

```cmake
find_package(rcdl_transport REQUIRED)
find_package(rcdl REQUIRED)
ament_target_dependencies(my_node rclcpp rcdl_transport)
target_link_libraries(my_node rcdl::rcdl)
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
(`rcdl::rgaResize`, `DetectionPipeline::process`, `VideoEncoder::encode`, ...).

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
- `frame.fd` is the dma-buf's descriptor, for APIs that take one.
- Copy what must outlive the frame (`pixels.copy()`), and leave the `with` block soon.
- Frames from other machines and from nodes that are not RCDL's are not delivered here: subscribe
  to their `sensor_msgs/Image` the usual way.

## Tuning

- **Throughput.** `fps:=0.0` on the source runs the graph as fast as its slowest node. The
  detector's log line tells whether that is the node itself (its time a frame) or what feeds it.
- **`max_held`** on a decoder: raise it when a subscriber legitimately keeps several frames (a
  tracker, a batch); each unit costs decoder buffers (a 1080p NV12 frame is 3 MB).
- **One process or several.** A hop costs 0.5 ms inside a process and 0.8 ms between two: choose
  by what you want isolated, not by speed. In a container, use `component_container_mt` when
  several nodes compute at once.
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

- ROS 2 Jazzy, from conda (RoboStack). A system ROS installed with apt is not supported yet.
- One inference node so far: object detection. RCDL's other tasks (segmentation, pose, depth,
  tracking, faces, text, speech, language models) are used from a node of your own through RCDL's
  C++ or Python API, with frames taken as shown above. A language model is also reachable through
  its OpenAI-compatible server ([LLM.md](LLM.md)).
- No camera node. A camera driver's `sensor_msgs/Image` works (one copy on that hop); a V4L2
  source that publishes the capture buffers themselves is planned.
- Frames are shared between processes of one user in one network namespace.
- Tested on RK3588 / RK3588S.

## Developing the packages

The packages are in `ros/` of the repository: a colcon workspace's `src`.

```
ros/rcdl_msgs        FrameRef.msg
ros/rcdl_transport   Frame, FramePublisher, FrameSubscriber, FramePool, the frame channel (C++)
ros/rcdl_ros         the nodes (src/), launch files, rcdl_ros.frames (Python), tests
```

Build them on the board, against an RCDL you built ([INSTALL.md](INSTALL.md)) or the conda
package:

```bash
conda create -n rcdl-ros-dev -c robostack-jazzy -c conda-forge python=3.12 ros-jazzy-ros-base \
    ros-jazzy-vision-msgs ros-jazzy-rclcpp-components colcon-common-extensions cmake ninja compilers libopencv
conda activate rcdl-ros-dev

cmake --install build --prefix $HOME/rcdl-prefix          # RCDL's own build, installed somewhere
mkdir -p ~/ros_ws && ln -s $PWD/ros ~/ros_ws/src && cd ~/ros_ws
colcon build --cmake-args -DCMAKE_PREFIX_PATH="$HOME/rcdl-prefix;$CONDA_PREFIX"
source install/setup.bash
export LD_LIBRARY_PATH=$HOME/rcdl-prefix/lib:$LD_LIBRARY_PATH
```

The C++ nodes do not use OpenCV or `cv_bridge`: RCDL links its own OpenCV, and a second version
in the same process is asking for trouble.

**Tests** (`ros/rcdl_ros/test`) run on the board with a short video and a detection model:

```bash
export RCDL_ROS_VIDEO=people.h264 RCDL_ROS_MODEL=models/yolo11n_rk3588.rnpu
python -m pytest ros/rcdl_ros/test -q
```

They check that a hop between processes copies nothing, that the detector node's results are
the library's own on every frame, that a Python node receives the frames, and that the launch
file's graph runs in one process and in four.

**The frame channel** (`rcdl_transport/channel.hpp`): a publisher listens on an abstract Unix
socket (`SOCK_SEQPACKET`). Per frame, each connected subscriber gets one packet, the frame's
token with the descriptor attached (`SCM_RIGHTS`), and sends the token back when it lets the
frame go. A subscriber in the publisher's process is found in a process-wide table and is handed
the frame object instead. The `FrameRef` on the topic carries the channel's name and the board's
boot id, by which a subscriber tells a local publisher from a remote one.

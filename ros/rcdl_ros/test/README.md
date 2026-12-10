# Board tests of rcdl_ros

They run on the board, in an environment where the ROS workspace is sourced (`ros2 run rcdl_ros …`
works) and `rcdl` is importable:

```bash
export RCDL_ROS_VIDEO=/path/to/people.h264      # a short H.264 / H.265 stream with people in it
export RCDL_ROS_MODEL=/path/to/models/yolo11n_rk3588.rnpu
export RCDL_ROS_MODELS=/path/to/models          # the other models (default: RCDL_ROS_MODEL's directory)
export RCDL_ROS_LLM=/path/to/qwen3.5-0.8b-w8    # optional: a converted language model
export RCDL_ROS_CAMERA=/dev/video0              # optional: a V4L2 camera ...
export RCDL_ROS_CAMERA_FORMATS=nv12,yuyv        # ... and the formats to try on it
python -m pytest ros/rcdl_ros/test -q
```

A test whose assets are not given is skipped. What they check: a frame's hop between two
processes carries no copy and takes a millisecond or two; every vision node's results are the
library's own on every frame; the launch files' graphs run, in one process and in several; a
Python node receives the frames; the camera node hands out its capture buffers in each format,
with the same picture in each (the formats test wants a steady picture: the kernel's `vivid` test
driver gives one); the voice graph hears the wake word and the requests after it, and answers
them with a language model; the chat action streams its answer.

# Board tests of rcdl_ros

They run on the board, in an environment where the ROS workspace is sourced (`ros2 run rcdl_ros …`
works) and `rcdl` is importable:

```bash
export RCDL_ROS_VIDEO=/path/to/people.h264      # a short H.264 / H.265 stream with people in it
export RCDL_ROS_MODEL=/path/to/models/yolo11n_rk3588.rnpu
export RCDL_ROS_MODELS=/path/to/models          # the other models (default: RCDL_ROS_MODEL's directory)
export RCDL_ROS_DATA=/path/to/rcdl/data         # the repository's data/: pictures the tests make streams of,
                                                # the OCR dictionary (default: next to RCDL_ROS_MODELS)
export RCDL_ROS_LLM=/path/to/qwen3.5-0.8b-w8    # optional: a converted language model
export RCDL_ROS_CAMERA=/dev/video0              # optional: a V4L2 camera ...
export RCDL_ROS_CAMERA_FORMATS=nv12,yuyv        # ... and the formats to try on it
export RCDL_TEST_RTSP=rtsp://...                # optional: an RTSP camera (its URL is not printed)
python -m pytest ros/rcdl_ros/test -q
```

The tests that make their streams from pictures (and the text reader's reference) use OpenCV's
Python module (`py-opencv` in conda, `python3-opencv` from apt); those of container files and
live streams use the `ffmpeg` program (conda's `ffmpeg`), to remux the video and to serve it. A test whose assets are not given
is skipped. What they check:

- a frame's hop between two processes carries no copy and takes a millisecond or two;
- the video source plays container files (MP4, MKV) with the same results as the elementary
  stream, publishes a live network stream as it arrives (with its colour signal, across
  processes), and an RTSP camera;
- every vision node's results are the library's own on every frame that reaches it, each matched
  to its frame by the source's frame numbers (a few frames may be lost on the way): detection (YOLO
  and RF-DETR), instance segmentation (YOLO and RF-DETR-Seg), semantic segmentation, pose, depth,
  stereo, tracking, classification, oriented boxes, faces and text (the stream's every line read as
  the library's model card reads it);
- the face node names the people of its gallery;
- a node with `autostart:=false` waits, and follows its lifecycle transitions (no results until
  it is active, none after it is deactivated, the model let go at cleanup);
- a node remapped onto a plain `sensor_msgs/Image` topic of another node takes its images;
- frames cross as JPEG images (`video_encoder codec:=jpeg`, readable by any viewer) and come back
  as frames (`video_decoder`);
- a decoder node that is deactivated first hands out the pictures it still held for their order;
  if that fails for lack of memory, it works again once it is activated;
- the launch files' graphs run, in one process and in several; a Python node receives the frames;
- the camera node hands out its capture buffers in each format, with the same picture in each (the
  formats test wants a steady picture: the kernel's `vivid` test driver gives one);
- the voice graph hears the wake word and the requests after it, and answers them with a language
  model; the chat action streams its answer.

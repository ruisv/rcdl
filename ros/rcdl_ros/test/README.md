# Board tests of rcdl_ros

They run on the board, in an environment where the ROS workspace is sourced (`ros2 run rcdl_ros …`
works) and `rcdl` is importable:

```bash
export RCDL_ROS_VIDEO=/path/to/people.h264      # a short H.264 / H.265 stream with objects in it
export RCDL_ROS_MODEL=/path/to/yolo11n_rk3588.rnpu
python -m pytest ros/rcdl_ros/test -q
```

Without the two variables every test that needs them is skipped. What they check: a frame's hop
between two processes carries no copy and takes a millisecond or two; the detector node's results
are the library's own on every frame; a Python node receives the same frames; the launch file's
whole graph (decode, detect, overlay, encode) runs in one process and in four.

# SPDX-License-Identifier: Apache-2.0
"""Several video streams, each decoded and detected on, every node in one process.

    ros2 launch rcdl_ros streams.launch.py videos:=a.h264,b.h264,c.h264,d.h264 model:=yolo11n_rk3588.rnpu
    ros2 launch rcdl_ros streams.launch.py videos:=street.h264 count:=4 model:=yolo11n_rk3588.rnpu [fps:=30.0]
        [separate:=true] [extra:="score_threshold=0.4"]

    stream<i>: video_source --/stream<i>/image--> detector --> /stream<i>/detections

`videos` lists the streams' files or URLs (one `count` times over, when there are fewer than
`count`): elementary streams (.h264 / .h265), container files (.mp4 / .mkv / .ts ...) or network
streams (rtsp://, rtmp://, srt://, http://). The detectors spread over the NPU's cores (three on an
RK3588: stream i on core i % 3); each has its own model context. Each stream runs in a process of
its own (a container holding its source and its detector); `separate:=true` gives every node its
own. Frames are not copied either way.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ComposableNode

from rcdl_ros.launching import container, npu_cores


def _value(text):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _nodes(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    videos = [v.strip() for v in arg("videos").split(",") if v.strip()]
    if not videos:
        raise RuntimeError("give videos:=a.h264[,b.h264,...]")
    count = max(int(arg("count") or 0), len(videos))
    fps = float(arg("fps"))
    extra = {}
    for item in filter(None, (s.strip() for s in arg("extra").split(","))):
        key, _, value = item.partition("=")
        extra[key.strip()] = _value(value.strip())
    streams = []
    cores = npu_cores()
    for i in range(count):
        ns = f"stream{i}"
        # (the detector first, the source last: a container loads nothing more once frames flow through it)
        core = i % cores if cores > 1 else -1
        streams.append((ns, [("detector", "rcdl_ros::Detector", {"model": arg("model"), "npu_core": core, **extra}),
                             ("video_source", "rcdl_ros::VideoSource",
                              {"path": videos[i % len(videos)], "fps": fps, "frame_id": ns})]))
    if arg("separate").lower() in ("1", "true", "yes"):
        return [Node(package="rcdl_ros", executable=exe, name=exe, namespace=ns, parameters=[p], output="screen")
                for ns, nodes in streams for exe, _, p in nodes]
    return [container([ComposableNode(package="rcdl_ros", plugin=plugin, name=exe, namespace=ns, parameters=[p])
                       for exe, plugin, p in nodes], namespace=ns) for ns, nodes in streams]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("videos", description="the streams' files (.h264 / .h265), comma-separated"),
        DeclareLaunchArgument("count", default_value="0", description="streams; 0: one for each file"),
        DeclareLaunchArgument("model", description="a detection model (.rnpu / .rknn)"),
        DeclareLaunchArgument("fps", default_value="30.0", description="frames a second per stream; 0: as fast as it goes; "
                              "-1: each file's own rate (a live stream URL: as it arrives)"),
        DeclareLaunchArgument("separate", default_value="false", description="one process per node"),
        DeclareLaunchArgument("extra", default_value="", description="the detectors' other parameters: k=v,k=v"),
        OpaqueFunction(function=_nodes),
    ])

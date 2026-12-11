# SPDX-License-Identifier: Apache-2.0
"""A video stream decoded, detected on and encoded again, every node in one process.

    ros2 launch rcdl_ros detect.launch.py video:=street.h264 model:=yolo11n_rk3588.rnpu \
        [output:=out.h264] [fps:=30.0] [separate:=true]

    video_source --image--> detector --detections--> overlay --image_out--> video_encoder
                    \\________________________________/

Frames go from node to node as dma-bufs, without a copy. `separate:=true` runs each node as its
own process instead: the frames still are not copied. Topics: /image (and /image/rcdl),
/detections, /overlay/image (and /overlay/image/rcdl), /overlay/image/compressed_video.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ComposableNode

from rcdl_ros.launching import container


def _nodes(context):
    video = LaunchConfiguration("video").perform(context)
    model = LaunchConfiguration("model").perform(context)
    output = LaunchConfiguration("output").perform(context)
    fps = float(LaunchConfiguration("fps").perform(context))
    separate = LaunchConfiguration("separate").perform(context).lower() in ("1", "true", "yes")
    specs = [
        ("video_source", "rcdl_ros::VideoSource", {"path": video, "fps": fps}, []),
        ("detector", "rcdl_ros::Detector", {"model": model}, []),
        ("overlay", "rcdl_ros::Overlay", {}, [("image_out", "overlay/image"), ("image_out/rcdl", "overlay/image/rcdl")]),
        # (the encoder's rate is the one the stream says it has: fps when given, 30 otherwise)
        ("video_encoder", "rcdl_ros::VideoEncoder", {"output": output, "fps": max(1, round(fps)) if fps > 0 else 30},
         [("image", "overlay/image"), ("image/rcdl", "overlay/image/rcdl"),
          ("image/compressed_video", "overlay/image/compressed_video")]),
    ]
    specs = specs[1:] + specs[:1]  # (the source last: see vision.launch.py)
    if separate:
        return [Node(package="rcdl_ros", executable=name, name=name, parameters=[params], remappings=remaps,
                     output="screen") for name, _, params, remaps in specs]
    return [container([ComposableNode(package="rcdl_ros", plugin=plugin, name=name, parameters=[params],
                                      remappings=remaps) for name, plugin, params, remaps in specs])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("video", description="a video file (.h264 / .h265, or .mp4 / .mkv / .ts ...) "
                              "or a stream URL (rtsp://, rtmp://, srt://, http://)"),
        DeclareLaunchArgument("model", description="a detection model (.rnpu / .rknn)"),
        DeclareLaunchArgument("output", default_value="", description="write the encoded result to this file "
                              "(its stream says fps frames a second, 30 when fps is not given)"),
        DeclareLaunchArgument("fps", default_value="-1", description="frames a second; 0: as fast as they decode; "
                              "-1: the file's own rate (a live stream: as it arrives)"),
        DeclareLaunchArgument("separate", default_value="false", description="one process per node"),
        OpaqueFunction(function=_nodes),
    ])

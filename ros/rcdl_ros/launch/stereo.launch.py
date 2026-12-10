# SPDX-License-Identifier: Apache-2.0
"""A stereo pair (two cameras, or two video files) and depth from it on the NPU.

    ros2 launch rcdl_ros stereo.launch.py model:=las2_s_640x384_fp16.rnpu left:=/dev/video0 right:=/dev/video2
        [width:=1280 height:=720 format:=auto fps:=30.0] [focal_px:=700.0 baseline:=0.12] [max_skew:=0.02]
    ros2 launch rcdl_ros stereo.launch.py model:=las2_s_640x384_fp16.rnpu left_video:=l.h264 right_video:=r.h264

    camera | video_source --/left/image-->  stereo_matcher --> /disparity (and /depth)
    camera | video_source --/right/image-->

The pair must be rectified (each row of the left picture on the same row of the right) and one
size. A left and a right frame pair up when their stamps are at most `max_skew` seconds apart.
/disparity is in pixels; with `focal_px` (the cameras' focal length in pixels) and `baseline`
(the distance between them) /depth is focal_px * baseline / disparity, in the baseline's unit.
Every node runs in one process; frames are not copied.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.descriptions import ComposableNode

from rcdl_ros.launching import container


def _nodes(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    fps = float(arg("fps"))
    specs = []
    for side in ("left", "right"):
        if arg(side):
            specs.append((side, "camera", "rcdl_ros::Camera",
                          {"device": arg(side), "width": int(arg("width")), "height": int(arg("height")),
                           "format": arg("format"), "fps": fps, "frame_id": side}))
        elif arg(side + "_video"):
            specs.append((side, "video_source", "rcdl_ros::VideoSource",
                          {"path": arg(side + "_video"), "fps": fps, "frame_id": side}))
        else:
            raise RuntimeError(f"give {side}:=/dev/videoN or {side}_video:=<a .h264 / .h265 file>")
    specs.insert(0, ("", "stereo_matcher", "rcdl_ros::StereoMatcher",
                  {"model": arg("model"), "max_skew": float(arg("max_skew")), "focal_px": float(arg("focal_px")),
                   "baseline": float(arg("baseline"))}))
    return [container([ComposableNode(package="rcdl_ros", plugin=plugin, name=name, namespace=ns, parameters=[p])
                       for ns, name, plugin, p in specs])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model", description="a stereo model (.rnpu / .rknn)"),
        DeclareLaunchArgument("left", default_value="", description="the left camera (a V4L2 device)"),
        DeclareLaunchArgument("right", default_value="", description="the right camera"),
        DeclareLaunchArgument("left_video", default_value="", description="instead of a camera: a video file"),
        DeclareLaunchArgument("right_video", default_value="", description="instead of a camera: a video file"),
        DeclareLaunchArgument("width", default_value="1280", description="(cameras) the size to ask for"),
        DeclareLaunchArgument("height", default_value="720"),
        DeclareLaunchArgument("format", default_value="auto", description="(cameras) nv12 | yuyv | mjpeg | ..."),
        DeclareLaunchArgument("fps", default_value="30.0", description="frames a second"),
        DeclareLaunchArgument("max_skew", default_value="0.02", description="seconds two stamps of a pair may differ"),
        DeclareLaunchArgument("focal_px", default_value="0.0", description="the focal length in pixels, for /depth"),
        DeclareLaunchArgument("baseline", default_value="0.0", description="the distance between the cameras"),
        OpaqueFunction(function=_nodes),
    ])

# SPDX-License-Identifier: Apache-2.0
"""A camera or a video file, and one of RCDL's vision nodes on its frames.

    ros2 launch rcdl_ros vision.launch.py task:=segment model:=yolov8n-seg_rk3588.rnpu video:=street.h264
    ros2 launch rcdl_ros vision.launch.py task:=pose model:=yolov8n-pose_rk3588.rnpu camera:=/dev/video0
        [width:=1280 height:=720 format:=auto] [fps:=30.0] [overlay:=true] [separate:=true] [extra:="key=value,..."]

    video_source | camera --/image--> <task node> --> its results
                     \\________________________________> overlay --/overlay/image--> (with overlay:=true)

task: detect | segment | pose | depth | track | classify. The results: detect and segment on
/detections (segment also /mask), pose on /poses and /detections, depth on /depth, track on
/tracks, classify on /classification. `overlay:=true` draws the boxes onto the frames
(/overlay/image). `extra` sets the task node's other parameters, e.g.
extra:="keypoint_decode=cell_relative_whole" for yolo26n-pose. Every node runs in one process;
`separate:=true` gives each its own. Frames are not copied either way.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

TASKS = {  # task: (executable, plugin, the topic of its boxes, for an overlay)
    "detect": ("detector", "rcdl_ros::Detector", "detections"),
    "segment": ("segmenter", "rcdl_ros::Segmenter", "detections"),
    "pose": ("pose_estimator", "rcdl_ros::PoseEstimator", "detections"),
    "depth": ("depth_estimator", "rcdl_ros::DepthEstimator", None),
    "track": ("tracker", "rcdl_ros::Tracker", "tracks"),
    "classify": ("classifier", "rcdl_ros::Classifier", None),
}


def _value(text):
    """A parameter's value from text: a bool, an int, a float, or the text."""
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
    task = arg("task")
    if task not in TASKS:
        raise RuntimeError(f"task:={task}: one of {', '.join(TASKS)}")
    exe, plugin, boxes = TASKS[task]
    fps = float(arg("fps"))
    params = {"model": arg("model")}
    for item in filter(None, (s.strip() for s in arg("extra").split(","))):
        key, _, value = item.partition("=")
        params[key.strip()] = _value(value.strip())
    if arg("camera"):
        source = ("camera", "rcdl_ros::Camera", {"device": arg("camera"), "width": int(arg("width")),
                                                   "height": int(arg("height")), "format": arg("format"), "fps": fps}, [])
    elif arg("video"):
        source = ("video_source", "rcdl_ros::VideoSource", {"path": arg("video"), "fps": fps}, [])
    else:
        raise RuntimeError("give video:=<a .h264 / .h265 file> or camera:=/dev/videoN")
    specs = [source, (exe, plugin, params, [])]
    if arg("overlay").lower() in ("1", "true", "yes"):
        if not boxes:
            raise RuntimeError(f"overlay:=true: task {task} has no boxes to draw")
        specs.append(("overlay", "rcdl_ros::Overlay", {}, [("detections", boxes), ("image_out", "overlay/image"),
                                                           ("image_out/rcdl", "overlay/image/rcdl")]))
    if arg("separate").lower() in ("1", "true", "yes"):
        return [Node(package="rcdl_ros", executable=name, name=name, parameters=[p], remappings=r, output="screen")
                for name, _, p, r in specs]
    return [ComposableNodeContainer(
        name="rcdl", namespace="", package="rclcpp_components", executable="component_container_mt", output="screen",
        composable_node_descriptions=[ComposableNode(package="rcdl_ros", plugin=plugin, name=name, parameters=[p],
                                                     remappings=r) for name, plugin, p, r in specs])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("task", default_value="detect",
                              description="detect | segment | pose | depth | track | classify"),
        DeclareLaunchArgument("model", description="the task's model (.rnpu / .rknn)"),
        DeclareLaunchArgument("video", default_value="", description="a video stream file (.h264 / .h265)"),
        DeclareLaunchArgument("camera", default_value="", description="a V4L2 device, instead of video"),
        DeclareLaunchArgument("width", default_value="1280", description="(camera) the size to ask for"),
        DeclareLaunchArgument("height", default_value="720"),
        DeclareLaunchArgument("format", default_value="auto", description="(camera) nv12 | nv21 | bgr24 | rgb24 | grey | mjpeg | yuyv"),
        DeclareLaunchArgument("fps", default_value="30.0", description="frames a second; 0: (video) as fast as it goes"),
        DeclareLaunchArgument("overlay", default_value="false", description="draw the boxes on the frames"),
        DeclareLaunchArgument("separate", default_value="false", description="one process per node"),
        DeclareLaunchArgument("extra", default_value="", description="the task node's other parameters: k=v,k=v"),
        OpaqueFunction(function=_nodes),
    ])

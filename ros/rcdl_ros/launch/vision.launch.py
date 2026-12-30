# SPDX-License-Identifier: Apache-2.0
"""A camera or a video file, and one of RCDL's vision nodes on its frames.

    ros2 launch rcdl_ros vision.launch.py task:=segment model:=yolov8n-seg_rk3588.rnpu video:=street.h264
    ros2 launch rcdl_ros vision.launch.py task:=pose model:=yolov8n-pose_rk3588.rnpu camera:=/dev/video0
        [width:=1280 height:=720 format:=auto] [fps:=30.0] [overlay:=true] [separate:=true] [extra:="key=value,..."]

    video_source | camera --/image--> <task node> --> its results
                     \\________________________________> overlay --/overlay/image--> (with overlay:=true)

task: detect | segment | pose | depth | track | classify | semantic | obb | face | text. The
results: detect, segment and obb on /detections (segment also /mask), pose on /poses and
/detections, face on /faces and /detections, depth on /depth, track on /tracks, classify on
/classification, semantic on /labels, text on /text. `overlay:=true` draws the boxes onto the
frames (/overlay/image). `extra` sets the task node's other parameters, e.g.
extra:="keypoint_decode=cell_relative_whole" for yolo26n-pose, extra:="decoder=detr" for RF-DETR,
extra:="recognition_model=ppocrv4_rec_rk3588.rnpu,dictionary=ppocr_keys_v1_6625.txt" for text.
With task:=track, line:="0,540,1920,540" (x, y of its two ends, in pixels) and zone:="600,600,1300,600,..."
(three corners or more) add a track_counter: /track_events, /track_counts. An overlay then draws them with
their numbers, and with paths:=true the way each track has come. More lines and zones: the
track_counter's own parameters.
Every node runs in one process; `separate:=true` gives each its own. Frames are not copied
either way. `autostart:=false` leaves every node unconfigured, for a lifecycle manager.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ComposableNode

from rcdl_ros.launching import container

TASKS = {  # task: (executable, plugin, the topic of its boxes, for an overlay)
    "detect": ("detector", "rcdl_ros::Detector", "detections"),
    "segment": ("segmenter", "rcdl_ros::Segmenter", "detections"),
    "pose": ("pose_estimator", "rcdl_ros::PoseEstimator", "detections"),
    "depth": ("depth_estimator", "rcdl_ros::DepthEstimator", None),
    "track": ("tracker", "rcdl_ros::Tracker", "tracks"),
    "classify": ("classifier", "rcdl_ros::Classifier", None),
    "semantic": ("semantic_segmenter", "rcdl_ros::SemanticSegmenter", None),
    "obb": ("obb_detector", "rcdl_ros::ObbDetector", "detections"),
    "face": ("face_detector", "rcdl_ros::FaceDetector", "detections"),
    "text": ("text_reader", "rcdl_ros::TextReader", None),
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


def _points(name, text, least, most):
    """The numbers of line:= or zone:=, checked."""
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError:
        v = []
    if len(v) % 2 or not least <= len(v) // 2 <= most:
        raise RuntimeError(f"{name}:={text}: x,y,x,y,... of " + ("two ends" if most == 2 else "three corners or more"))
    return v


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
    counter = {}
    for kind, least, most in (("line", 2, 2), ("zone", 3, 10000)):
        if arg(kind):
            counter[kind + "s"] = [kind]
            counter[kind + ".points"] = _points(kind, arg(kind), least, most)
    paths = arg("paths").lower() in ("1", "true", "yes")
    if (counter or paths) and task != "track":
        raise RuntimeError("line:=, zone:= and paths:= are for task:=track")
    if counter:
        specs.append(("track_counter", "rcdl_ros::TrackCounter", counter, []))
    autostart = arg("autostart").lower() in ("1", "true", "yes")
    for _, _, p, _ in specs:
        p["autostart"] = autostart
    if arg("overlay").lower() in ("1", "true", "yes"):
        if not boxes:
            raise RuntimeError(f"overlay:=true: task {task} has no boxes to draw")
        drawn = {"autostart": autostart, "draw_paths": paths, "draw_counts": bool(counter)}
        specs.append(("overlay", "rcdl_ros::Overlay", drawn, [("detections", boxes), ("image_out", "overlay/image"),
                                                           ("image_out/rcdl", "overlay/image/rcdl")]))
    # The source last: frames flow from the moment it is up, and a container busy with them may not get
    # round to loading another component.
    specs = specs[1:] + specs[:1]
    if arg("separate").lower() in ("1", "true", "yes"):
        return [Node(package="rcdl_ros", executable=name, name=name, parameters=[p], remappings=r, output="screen")
                for name, _, p, r in specs]
    return [container([ComposableNode(package="rcdl_ros", plugin=plugin, name=name, parameters=[p], remappings=r)
                       for name, plugin, p, r in specs])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("task", default_value="detect",
                              description="detect | segment | pose | depth | track | classify | semantic | obb | face | text"),
        DeclareLaunchArgument("model", description="the task's model (.rnpu / .rknn)"),
        DeclareLaunchArgument("video", default_value="", description="a video file (.h264 / .h265, .mp4 / .mkv / .ts ...) "
                              "or a stream URL (rtsp://, rtmp://, srt://, http://)"),
        DeclareLaunchArgument("camera", default_value="", description="a V4L2 device, instead of video"),
        DeclareLaunchArgument("width", default_value="1280", description="(camera) the size to ask for"),
        DeclareLaunchArgument("height", default_value="720"),
        DeclareLaunchArgument("format", default_value="auto", description="(camera) nv12 | nv21 | bgr24 | rgb24 | grey | mjpeg | yuyv"),
        DeclareLaunchArgument("fps", default_value="30.0", description="frames a second; 0: (video) as fast as it goes"),
        DeclareLaunchArgument("overlay", default_value="false", description="draw the boxes on the frames"),
        DeclareLaunchArgument("line", default_value="", description="(track) count at this line: x,y,x,y"),
        DeclareLaunchArgument("zone", default_value="", description="(track) and in this zone: x,y,x,y,x,y,..."),
        DeclareLaunchArgument("paths", default_value="false", description="(track, with overlay) draw the tracks' paths"),
        DeclareLaunchArgument("separate", default_value="false", description="one process per node"),
        DeclareLaunchArgument("extra", default_value="", description="the task node's other parameters: k=v,k=v"),
        DeclareLaunchArgument("autostart", default_value="true",
                              description="false: the nodes wait for their lifecycle transitions"),
        OpaqueFunction(function=_nodes),
    ])

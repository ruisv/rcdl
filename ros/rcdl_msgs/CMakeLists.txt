cmake_minimum_required(VERSION 3.16)
project(rcdl_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/FrameRef.msg" "msg/Audio.msg" "msg/Keypoint2D.msg" "msg/PoseDetection.msg" "msg/PoseDetectionArray.msg"
  "msg/TextLine.msg" "msg/TextLineArray.msg"
  "msg/TrackEvent.msg" "msg/TrackCounts.msg" "msg/LineCount.msg" "msg/LineClassCount.msg" "msg/ZoneCount.msg"
  "msg/ZoneClassCount.msg"
  "action/Chat.action"
  DEPENDENCIES builtin_interfaces std_msgs vision_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()

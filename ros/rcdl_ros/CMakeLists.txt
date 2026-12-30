cmake_minimum_required(VERSION 3.16)
project(rcdl_ros)
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(rcdl_msgs REQUIRED)
find_package(rcdl_transport REQUIRED)
find_package(rcdl REQUIRED)

# The nodes, as components: load them into one container, or run each alone.
add_library(rcdl_ros_components SHARED
  src/video_source.cpp src/video_decoder.cpp src/video_encoder.cpp src/image_converter.cpp src/detector.cpp
  src/overlay.cpp src/camera.cpp src/segmenter.cpp src/pose_estimator.cpp src/depth_estimator.cpp src/tracker.cpp
  src/classifier.cpp src/semantic_segmenter.cpp src/obb_detector.cpp src/face_detector.cpp src/text_reader.cpp
  src/stereo_matcher.cpp src/track_counter.cpp)
# (targets, not ament_target_dependencies: ROS 2 Lyrical has dropped that)
target_link_libraries(rcdl_ros_components PUBLIC rcdl::rcdl rclcpp::rclcpp rclcpp_components::component
  rclcpp_lifecycle::rclcpp_lifecycle ${lifecycle_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS}
  ${std_srvs_TARGETS} ${vision_msgs_TARGETS} ${diagnostic_msgs_TARGETS} ${rcdl_msgs_TARGETS} rcdl_transport::rcdl_transport)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoSource" EXECUTABLE video_source)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Detector" EXECUTABLE detector)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoEncoder" EXECUTABLE video_encoder)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoDecoder" EXECUTABLE video_decoder)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::ImageConverter" EXECUTABLE image_converter)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Overlay" EXECUTABLE overlay)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Camera" EXECUTABLE camera)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Segmenter" EXECUTABLE segmenter)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::PoseEstimator" EXECUTABLE pose_estimator)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::DepthEstimator" EXECUTABLE depth_estimator)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Tracker" EXECUTABLE tracker)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Classifier" EXECUTABLE classifier)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::SemanticSegmenter" EXECUTABLE semantic_segmenter)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::ObbDetector" EXECUTABLE obb_detector)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::FaceDetector" EXECUTABLE face_detector)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::TextReader" EXECUTABLE text_reader)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::StereoMatcher" EXECUTABLE stereo_matcher)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::TrackCounter" EXECUTABLE track_counter)

add_executable(frame_bench src/frame_bench.cpp)
target_link_libraries(frame_bench rcdl::rcdl rclcpp::rclcpp ${sensor_msgs_TARGETS} ${rcdl_msgs_TARGETS}
  rcdl_transport::rcdl_transport)

install(TARGETS rcdl_ros_components ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS frame_bench DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
# The Python side: rcdl_ros.frames (frames in an rclpy node, without a copy), the speech and
# language-model nodes, the benchmark, and an example node.
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/frame_info.py scripts/audio_capture.py scripts/audio_player.py scripts/wake_word.py
  scripts/speech_recognizer.py scripts/speech_synthesizer.py scripts/chat.py scripts/benchmark.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # (the board tests: they need a video stream and a model; see test/README.md)
  install(DIRECTORY test DESTINATION share/${PROJECT_NAME})
endif()
ament_package()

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
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(rcdl_msgs REQUIRED)
find_package(rcdl_transport REQUIRED)
find_package(rcdl REQUIRED)

# The nodes, as components: load them into one container, or run each alone.
add_library(rcdl_ros_components SHARED
  src/video_source.cpp src/video_decoder.cpp src/video_encoder.cpp src/image_converter.cpp src/detector.cpp
  src/overlay.cpp)
target_link_libraries(rcdl_ros_components PUBLIC rcdl::rcdl)
ament_target_dependencies(rcdl_ros_components PUBLIC
  rclcpp rclcpp_components sensor_msgs std_msgs vision_msgs rcdl_msgs rcdl_transport)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoSource" EXECUTABLE video_source)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Detector" EXECUTABLE detector)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoEncoder" EXECUTABLE video_encoder)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::VideoDecoder" EXECUTABLE video_decoder)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::ImageConverter" EXECUTABLE image_converter)
rclcpp_components_register_node(rcdl_ros_components PLUGIN "rcdl_ros::Overlay" EXECUTABLE overlay)

add_executable(frame_bench src/frame_bench.cpp)
target_link_libraries(frame_bench rcdl::rcdl)
ament_target_dependencies(frame_bench rclcpp sensor_msgs rcdl_msgs rcdl_transport)

install(TARGETS rcdl_ros_components ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS frame_bench DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
# The Python side: rcdl_ros.frames (frames in an rclpy node, without a copy) and an example node.
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/frame_info.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # (the board tests: they need a video stream and a model; see test/README.md)
  install(DIRECTORY test DESTINATION share/${PROJECT_NAME})
endif()
ament_package()

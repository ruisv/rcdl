cmake_minimum_required(VERSION 3.16)
project(rcdl_transport)
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rcdl_msgs REQUIRED)
find_package(rcdl REQUIRED)  # RCDL itself: librcdl's CMake package

add_library(rcdl_transport SHARED src/frame.cpp src/channel.cpp src/publisher.cpp src/subscriber.cpp)
target_include_directories(rcdl_transport PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
# (targets, not ament_target_dependencies: ROS 2 Lyrical has dropped that)
target_link_libraries(rcdl_transport PUBLIC rcdl::rcdl rclcpp::rclcpp ${sensor_msgs_TARGETS} ${std_msgs_TARGETS}
  ${rcdl_msgs_TARGETS})

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS rcdl_transport EXPORT export_rcdl_transport
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
ament_export_targets(export_rcdl_transport HAS_LIBRARY_TARGET)
ament_export_dependencies(rclcpp sensor_msgs std_msgs rcdl_msgs rcdl)
ament_package()

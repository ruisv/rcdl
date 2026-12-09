// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "rcdl_msgs/msg/frame_ref.hpp"
#include "rcdl_transport/frame.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_transport {

namespace detail {
class Server;
}

/// Publishes frames without copying them.
///
/// Two topics: `<topic>/rcdl` carries a FrameRef per frame, and FrameSubscriber
/// on the same machine gets the frame's buffer itself (the same object in this
/// process, the dma-buf's descriptor in another). `<topic>` is the plain
/// sensor_msgs/Image for everything else (rviz, rosbag, a node on another
/// machine): the pixels are copied into it only while somebody subscribes.
class FramePublisher {
 public:
  struct Options {
    /// Frames a subscriber in another process may hold at once. A decoder's
    /// buffers are few: keep this below what it can spare
    /// (rcdl::VideoDecConfig::extra_buffers).
    std::size_t max_held = 4;
    /// Also offer the plain image topic.
    bool plain = true;
  };
  FramePublisher(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos);
  FramePublisher(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos, const Options& options);
  ~FramePublisher();

  void publish(const FramePtr& frame);
  /// Subscribers of either topic.
  std::size_t subscribers() const;
  /// Frames kept right now for subscribers in other processes.
  std::size_t held() const;
  /// Lets go of every frame this publisher still keeps for its subscribers.
  /// For a source about to give up the buffers its frames are in (a decoder
  /// it is closing): a subscriber that still holds one keeps its memory, but
  /// no longer the promise that nothing writes to it.
  void forget();

 private:
  rclcpp::Node* node_;
  std::shared_ptr<detail::Server> server_;
  rclcpp::Publisher<rcdl_msgs::msg::FrameRef>::SharedPtr ref_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr plain_pub_;
  std::uint64_t token_ = 0;
};

}  // namespace rcdl_transport

// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "rcdl_msgs/msg/frame_ref.hpp"
#include "rcdl_transport/frame.hpp"
#include "rcdl_transport/node.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_transport {

namespace detail {
class Client;
template <class T>
class Arrivals;
}  // namespace detail

/// Receives frames, without a copy when their publisher is a FramePublisher on
/// this machine, and as plain images otherwise.
///
/// The frame a callback gets is the publisher's own buffer: read it, hand it to
/// RGA, the NPU or an encoder, do not write to it. Let go of it (the FramePtr)
/// when done: a publisher keeps each frame for the subscribers that hold it,
/// and takes back the oldest from one that holds more than the publisher's
/// limit.
class FrameSubscriber {
 public:
  using Callback = std::function<void(FramePtr)>;
  enum class Mode {
    kAuto,   ///< the frame itself when a FramePublisher on this machine offers it, else the plain image
    kRcdl,   ///< only `<topic>/rcdl`
    kPlain,  ///< only the plain image topic (a copy, as any ROS subscriber gets)
  };
  /// `node`: any node (`*this` in an rclcpp::Node or an rclcpp_lifecycle::LifecycleNode).
  FrameSubscriber(NodeInterfaces node, const std::string& topic, const rclcpp::QoS& qos, Callback callback,
                  Mode mode = Mode::kAuto, rclcpp::CallbackGroup::SharedPtr group = nullptr);
  FrameSubscriber(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos, Callback callback,
                  Mode mode = Mode::kAuto, rclcpp::CallbackGroup::SharedPtr group = nullptr);
  ~FrameSubscriber();

  /// Frames delivered without a copy, and as plain images, so far.
  std::uint64_t zeroCopyFrames() const { return zero_copy_; }
  std::uint64_t plainFrames() const { return plain_; }
  /// References whose buffer did not come (the first after connecting, or lost).
  std::uint64_t missedFrames() const { return missed_; }

 private:
  struct Source;
  void onRef(rcdl_msgs::msg::FrameRef::ConstSharedPtr ref);
  void choose();
  NodeInterfaces node_;
  std::string topic_;
  std::string ref_name_, plain_name_;  // the two topics' names after remapping
  rclcpp::QoS qos_;
  Callback callback_;
  Mode mode_;
  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Subscription<rcdl_msgs::msg::FrameRef>::SharedPtr ref_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr plain_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::mutex mu_;
  std::map<std::string, std::shared_ptr<Source>> sources_;  // by endpoint
  bool remote_only_ = false;  // rcdl publishers exist, none on this machine
  std::uint64_t zero_copy_ = 0, plain_ = 0, missed_ = 0;
};

}  // namespace rcdl_transport

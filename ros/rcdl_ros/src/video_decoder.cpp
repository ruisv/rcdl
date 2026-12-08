// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::VideoDecoder: a compressed video topic, decoded by the board's
// hardware decoder, as frames. sensor_msgs/CompressedImage in on
// `image/compressed_video` (format "h264" or "h265", as rcdl_ros::VideoEncoder
// publishes it), frames out on `image`. With an encoder on one board and this
// on another, frames cross the network compressed and are dma-buf frames again
// on arrival.
//
// Parameters:
//   max_held (int, 4)  frame_id (string, "": the incoming header's)
#include <mutex>

#include "rcdl/rcdl.h"
#include "rcdl_transport/publisher.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

namespace rcdl_ros {

class VideoDecoder : public rclcpp::Node {
 public:
  explicit VideoDecoder(const rclcpp::NodeOptions& options) : Node("video_decoder", options) {
    po_.max_held = std::size_t(std::max<int64_t>(1, declare_parameter<int>("max_held", 4)));
    frame_id_ = declare_parameter<std::string>("frame_id", "");
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(this, "image", rclcpp::QoS(4).reliable(), po_);
    sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
        "image/compressed_video", rclcpp::QoS(30).reliable(),
        [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr m) { onPacket(*m); });
  }

 private:
  void onPacket(const sensor_msgs::msg::CompressedImage& m) {
    try {
      if (!dec_ || m.format != format_) {
        rcdl::VideoDecConfig cfg;
        if (!rcdl::codecFromExtension("x." + m.format, &cfg.codec)) {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "not a video format: %s", m.format.c_str());
          return;
        }
        cfg.extra_buffers = int(po_.max_held) * 2 + 4;
        dec_ = std::make_unique<rcdl::VideoDecoder>(cfg);
        format_ = m.format;
      }
      const std::uint64_t pts = std::uint64_t(rclcpp::Time(m.header.stamp).nanoseconds() / 1000);
      for (int tries = 0; !dec_->feed(m.data.data(), m.data.size(), pts, 20) && tries < 50; ++tries) drain(m.header);
      drain(m.header);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
    }
  }
  void drain(const std_msgs::msg::Header& latest) {
    rcdl::VideoFrame f;
    while (dec_->receive(f, 0)) {
      std_msgs::msg::Header hd = latest;
      if (f.ptsUs()) hd.stamp = rclcpp::Time(int64_t(f.ptsUs()) * 1000, RCL_ROS_TIME);  // the stamp its picture came with
      if (!frame_id_.empty()) hd.frame_id = frame_id_;
      pub_->publish(rcdl_transport::makeFrame(hd, std::move(f)));
      f = rcdl::VideoFrame();
    }
  }

  rcdl_transport::FramePublisher::Options po_;
  std::string frame_id_, format_;
  std::unique_ptr<rcdl::VideoDecoder> dec_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::VideoDecoder)

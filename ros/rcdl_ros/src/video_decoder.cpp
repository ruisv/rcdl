// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::VideoDecoder: a compressed video topic, decoded by the board's
// hardware decoder, as frames. sensor_msgs/CompressedImage in, frames out on
// `image`:
//   image/compressed_video  format "h264" or "h265" (as rcdl_ros::VideoEncoder publishes it)
//   image/compressed        JPEG images (format "jpeg", or image_transport's "bgr8; jpeg compressed bgr8")
// With an encoder on one board and this on another, frames cross the network
// compressed and are dma-buf frames again on arrival.
//
// Parameters:
//   max_held (int, 4)  frame_id (string, "": the incoming header's)  autostart (bool, true)
#include <chrono>
#include <mutex>

#include "node.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/publisher.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

namespace rcdl_ros {

class VideoDecoder : public ManagedNode {
 public:
  explicit VideoDecoder(const rclcpp::NodeOptions& options) : ManagedNode("video_decoder", options) {
    declare_parameter<int>("max_held", 4);
    declare_parameter<std::string>("frame_id", "");
    start();
  }

 private:
  void onConfigure() override {
    po_.max_held = std::size_t(std::max<int64_t>(1, get_parameter("max_held").as_int()));
    frame_id_ = get_parameter("frame_id").as_string();
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(*this, "image", rclcpp::QoS(4).reliable(), po_);
  }
  void onActivate() override {
    auto on = [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr m) { onPacket(*m); };
    video_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>("image/compressed_video",
                                                                         rclcpp::QoS(30).reliable(), on);
    jpeg_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>("image/compressed", rclcpp::QoS(10).reliable(), on);
  }
  void onDeactivate() override {
    video_sub_.reset();
    jpeg_sub_.reset();
    finish();
  }
  void onCleanup() override {
    onDeactivate();
    if (pub_) pub_->forget();
    dec_.reset();
    format_.clear();
    pub_.reset();
  }

  void onPacket(const sensor_msgs::msg::CompressedImage& m) {
    try {
      // (image_transport's compressed images say "bgr8; jpeg compressed bgr8"; a PNG is not for this decoder)
      const std::string format = m.format.find("jpeg") != std::string::npos ? "mjpeg" : m.format;
      if (!dec_ || format != format_) {
        rcdl::VideoDecConfig cfg;
        if (!rcdl::codecFromExtension("x." + format, &cfg.codec)) {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "not a format the decoder takes: %s", m.format.c_str());
          return;
        }
        finish();
        cfg.extra_buffers = int(po_.max_held) * 2 + 4;
        if (pub_) pub_->forget();
        dec_ = std::make_unique<rcdl::VideoDecoder>(cfg);
        format_ = format;
      }
      const std::uint64_t pts = std::uint64_t(rclcpp::Time(m.header.stamp).nanoseconds() / 1000);
      for (int tries = 0; !dec_->feed(m.data.data(), m.data.size(), pts, 20) && tries < 50; ++tries) drain(m.header);
      drain(m.header);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      restart(m);
    }
  }
  // A stream that changes to a size only software can decode ends the decoder it began with. The
  // packet at hand is the key picture of the new part: the decoder goes on from it.
  void restart(const sensor_msgs::msg::CompressedImage& m) {
    if (!dec_ || !dec_->endOfStream()) return;
    try {
      dec_->reset();
      dec_->feed(m.data.data(), m.data.size(), std::uint64_t(rclcpp::Time(m.header.stamp).nanoseconds() / 1000), 20);
      drain(m.header);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
    }
  }
  // The stream is over (the node stops, another format comes): the pictures the decoder still
  // holds, for their order or because their end was not seen yet, go out too. Takes a few
  // milliseconds; about 2 s when another program keeps the VPU busy or the decoder gives nothing
  // any more. (The decoder itself would wait up to 5 s for a stalled VPU; a node must stop sooner.)
  void finish() {
    if (!dec_ || !pub_) return;
    try {
      std_msgs::msg::Header hd;
      hd.stamp = now();
      const auto give_up = std::chrono::steady_clock::now() + std::chrono::milliseconds(2300);
      do {
        dec_->feedEndOfStream();  // (once; again only while the decoder's input is full)
        drain(hd, 20);
      } while (!dec_->endOfStream() && std::chrono::steady_clock::now() < give_up);
      dec_->reset();  // (ready for a stream from its start; the frames out of it stay valid)
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "%s", e.what());
      dec_.reset();  // (it would stay at its end: the next packet makes a new one)
    }
  }
  void drain(const std_msgs::msg::Header& latest, int timeout_ms = 0) {
    rcdl::VideoFrame f;
    while (dec_->receive(f, timeout_ms)) {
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
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr video_sub_, jpeg_sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::VideoDecoder)

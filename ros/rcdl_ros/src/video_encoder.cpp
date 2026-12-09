// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::VideoEncoder: frames on `image` through the board's hardware
// encoder, as sensor_msgs/CompressedImage on `image/compressed_video` (format
// "h264" or "h265": one access unit a message, the stream's parameter sets
// with every key frame) and, optionally, into a file.
//
// The encoder reads the frame's dma-buf directly.
//
// Parameters:
//   codec (string, "h264")   h264 | h265
//   bitrate_kbps (int, 4000) fps (int, 30)  gop (int, 0: the encoder's default)
//   output (string, "")      also write the elementary stream to this file
//   transport (string, "auto")
#include <cstdio>

#include "rcdl/rcdl.h"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

namespace rcdl_ros {

class VideoEncoder : public rclcpp::Node {
 public:
  explicit VideoEncoder(const rclcpp::NodeOptions& options) : Node("video_encoder", options) {
    codec_ = declare_parameter<std::string>("codec", "h264");
    if (codec_ != "h264" && codec_ != "h265") throw std::runtime_error("video_encoder: codec is h264 or h265");
    cfg_.codec = codec_ == "h265" ? rcdl::VideoCodec::H265 : rcdl::VideoCodec::H264;
    cfg_.bitrate_kbps = int(declare_parameter<int>("bitrate_kbps", 4000));
    cfg_.fps = int(declare_parameter<int>("fps", 30));
    cfg_.gop = int(declare_parameter<int>("gop", 0));
    const std::string output = declare_parameter<std::string>("output", "");
    const std::string transport = declare_parameter<std::string>("transport", "auto");
    if (!output.empty() && !(file_ = std::fopen(output.c_str(), "wb")))
      throw std::runtime_error("video_encoder: cannot write " + output);
    pub_ = create_publisher<sensor_msgs::msg::CompressedImage>("image/compressed_video", rclcpp::QoS(30).reliable());
    using Mode = rcdl_transport::FrameSubscriber::Mode;
    const Mode mode = transport == "rcdl" ? Mode::kRcdl : transport == "plain" ? Mode::kPlain : Mode::kAuto;
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(4).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
  }
  ~VideoEncoder() override {
    if (enc_) {
      try {  // (the last pictures into the file; the node may be past publishing anything)
        std::vector<std::uint8_t> pkt;
        enc_->feedEndOfStream();
        while (enc_->flush(pkt)) emit(pkt, last_);
      } catch (const std::exception&) {
      }
    }
    if (file_) std::fclose(file_);
    RCLCPP_INFO(get_logger(), "%llu frames encoded", static_cast<unsigned long long>(frames_));
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    const rcdl::ImageView& v = frame->view;
    try {
      if (!enc_ || v.width != cfg_.width || v.height != cfg_.height || v.format != cfg_.format) {
        cfg_.width = v.width;
        cfg_.height = v.height;
        cfg_.format = v.format;
        enc_ = std::make_unique<rcdl::VideoEncoder>(cfg_);
        RCLCPP_INFO(get_logger(), "%s %dx%d %s, %d kbit/s", codec_.c_str(), v.width, v.height, rcdl::formatName(v.format),
                    cfg_.bitrate_kbps);
      }
      last_ = frame->header;
      const std::vector<std::uint8_t> pkt = enc_->encode(v);
      if (!pkt.empty()) emit(pkt, frame->header);
      ++frames_;
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
    }
  }
  void emit(const std::vector<std::uint8_t>& pkt, const std_msgs::msg::Header& header) {
    if (file_) {
      if (!wrote_header_ && !enc_->extraData().empty() && !enc_->lastPacketWasKeyframe())
        std::fwrite(enc_->extraData().data(), 1, enc_->extraData().size(), file_);
      wrote_header_ = true;
      std::fwrite(pkt.data(), 1, pkt.size(), file_);
    }
    if (!rclcpp::ok() || pub_->get_subscription_count() == 0) return;
    auto m = std::make_unique<sensor_msgs::msg::CompressedImage>();
    m->header = header;
    m->format = codec_;
    m->data = pkt;
    pub_->publish(std::move(m));
  }

  std::string codec_;
  rcdl::VideoEncConfig cfg_;
  std::unique_ptr<rcdl::VideoEncoder> enc_;
  std::FILE* file_ = nullptr;
  bool wrote_header_ = false;
  std_msgs::msg::Header last_;
  std::uint64_t frames_ = 0;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::VideoEncoder)

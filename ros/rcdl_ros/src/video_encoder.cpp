// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::VideoEncoder: frames on `image` through the board's hardware
// encoder, as sensor_msgs/CompressedImage, and optionally into a file:
//   h264, h265  on `image/compressed_video` (format "h264" / "h265": one access unit a
//               message, the stream's parameter sets with every key frame)
//   jpeg        on `image/compressed` (format "jpeg"): every frame a JPEG image, the topic
//               image_transport's "compressed" transport and every viewer (rqt_image_view,
//               Foxglove, a web page) read
//
// The encoder reads the frame's dma-buf directly.
//
// Parameters:
//   codec (string, "h264")   h264 | h265 | jpeg
//   bitrate_kbps (int, 4000) fps (int, 30)  gop (int, 0: the encoder's default)
//   quality (int, 80)        a JPEG's quality (1..100)
//   output (string, "")      also write the stream to this file (JPEG: the images one after another, MJPEG)
//   transport (string, "auto")  autostart (bool, true)
#include <cstdio>

#include "common.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

namespace rcdl_ros {

class VideoEncoder : public ManagedNode {
 public:
  explicit VideoEncoder(const rclcpp::NodeOptions& options) : ManagedNode("video_encoder", options) {
    declare_parameter<std::string>("codec", "h264");
    declare_parameter<int>("bitrate_kbps", 4000);
    declare_parameter<int>("fps", 30);
    declare_parameter<int>("gop", 0);
    declare_parameter<int>("quality", 80);
    declare_parameter<std::string>("output", "");
    declare_parameter<std::string>("transport", "auto");
    start();
  }
  ~VideoEncoder() override { finish(); }

 private:
  void onConfigure() override {
    codec_ = get_parameter("codec").as_string();
    if (codec_ != "h264" && codec_ != "h265" && codec_ != "jpeg")
      throw std::runtime_error("video_encoder: codec is h264, h265 or jpeg");
    cfg_ = rcdl::VideoEncConfig();
    cfg_.codec = codec_ == "h265" ? rcdl::VideoCodec::H265 : rcdl::VideoCodec::H264;
    cfg_.bitrate_kbps = int(get_parameter("bitrate_kbps").as_int());
    cfg_.fps = int(get_parameter("fps").as_int());
    cfg_.gop = int(get_parameter("gop").as_int());
    quality_ = int(get_parameter("quality").as_int());
    mode_ = transportMode(get_parameter("transport").as_string());
    const std::string output = get_parameter("output").as_string();
    if (!output.empty() && !(file_ = std::fopen(output.c_str(), "wb")))
      throw std::runtime_error("video_encoder: cannot write " + output);
    pub_ = publisher<sensor_msgs::msg::CompressedImage>(codec_ == "jpeg" ? "image/compressed" : "image/compressed_video",
                                                        rclcpp::QoS(30).reliable());
  }
  void onActivate() override {
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        *this, "image", rclcpp::QoS(4).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); },
        mode_);
  }
  void onDeactivate() override {
    sub_.reset();
    flush();
  }
  void onCleanup() override {
    sub_.reset();
    finish();
    pub_.reset();
  }

  // The encoder's last pictures out (into the file; the node may be past publishing anything).
  void flush() {
    if (enc_) {
      try {
        std::vector<std::uint8_t> pkt;
        enc_->feedEndOfStream();
        while (enc_->flush(pkt)) emit(pkt, last_);
      } catch (const std::exception&) {
      }
    }
    enc_.reset();
    jpeg_.reset();
    wrote_header_ = false;
  }
  void finish() {
    flush();
    if (file_) std::fclose(file_);
    file_ = nullptr;
    if (frames_) RCLCPP_INFO(get_logger(), "%llu frames encoded", static_cast<unsigned long long>(frames_));
    frames_ = 0;
  }

  void onFrame(rcdl_transport::FramePtr frame) {
    const rcdl::ImageView& v = frame->view;
    try {
      if (codec_ == "jpeg") {
        if (!jpeg_ || jpeg_->width() != v.width || jpeg_->height() != v.height || v.format != jpeg_format_) {
          jpeg_ = std::make_unique<rcdl::JpegEncoder>(v.width, v.height, v.format, quality_);
          jpeg_format_ = v.format;
          RCLCPP_INFO(get_logger(), "jpeg %dx%d %s, quality %d", v.width, v.height, rcdl::formatName(v.format), quality_);
        }
        last_ = frame->header;
        const std::vector<std::uint8_t> img = jpeg_->encode(v);
        frame.reset();
        emit(img, last_);
        ++frames_;
        return;
      }
      if (!enc_ || v.width != cfg_.width || v.height != cfg_.height || v.format != cfg_.format ||
          v.yuv_range != cfg_.yuv.range || v.yuv_matrix != cfg_.yuv.matrix) {
        flush();
        cfg_.width = v.width;
        cfg_.height = v.height;
        cfg_.format = v.format;
        cfg_.yuv = {v.yuv_range, v.yuv_matrix};  // (what the frames' YUV is, said in the stream)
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
      if (enc_ && !wrote_header_ && !enc_->extraData().empty() && !enc_->lastPacketWasKeyframe())
        std::fwrite(enc_->extraData().data(), 1, enc_->extraData().size(), file_);
      wrote_header_ = true;
      std::fwrite(pkt.data(), 1, pkt.size(), file_);
    }
    if (!pub_ || !rclcpp::ok() || pub_->get_subscription_count() == 0) return;
    auto m = std::make_unique<sensor_msgs::msg::CompressedImage>();
    m->header = header;
    m->format = codec_;
    m->data = pkt;
    pub_->publish(std::move(m));
  }

  std::string codec_;
  rcdl::VideoEncConfig cfg_;
  int quality_ = 80;
  rcdl_transport::FrameSubscriber::Mode mode_ = rcdl_transport::FrameSubscriber::Mode::kAuto;
  std::unique_ptr<rcdl::VideoEncoder> enc_;
  std::unique_ptr<rcdl::JpegEncoder> jpeg_;
  rcdl::PixelFormat jpeg_format_ = rcdl::PixelFormat::Unknown;
  std::FILE* file_ = nullptr;
  bool wrote_header_ = false;
  std_msgs::msg::Header last_;
  std::uint64_t frames_ = 0;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::VideoEncoder)

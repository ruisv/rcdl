// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::ImageConverter: frames resized and converted by RGA, the board's
// 2D accelerator: `image` in, `image_out` out. From dma-buf to dma-buf, no
// pixel through the CPU. Typical use: a decoder's 1080p NV12 as 640 x 360
// BGR for a viewer (its plain topic is then `bgr8`).
//
// Parameters:
//   width, height (int, 0)   the output size; 0 keeps the input's
//   format (string, "BGR888")  NV12 | BGR888 | RGB888 | RGBA8888 | BGRA8888 | GRAY8
//   pool (int, 6)            output buffers; a frame is skipped while all are held
//   transport (string, "auto")  autostart (bool, true)
#include "common.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/pool.hpp"
#include "rcdl_transport/publisher.hpp"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class ImageConverter : public ManagedNode {
 public:
  explicit ImageConverter(const rclcpp::NodeOptions& options) : ManagedNode("image_converter", options) {
    declare_parameter<int>("width", 0);
    declare_parameter<int>("height", 0);
    declare_parameter<std::string>("format", "BGR888");
    declare_parameter<int>("pool", 6);
    declare_parameter<std::string>("transport", "auto");
    start();
  }

 private:
  void onConfigure() override {
    width_ = int(get_parameter("width").as_int());
    height_ = int(get_parameter("height").as_int());
    const std::string format = get_parameter("format").as_string();
    format_ = rcdl_transport::formatFromName(format);
    if (format_ == rcdl::PixelFormat::Unknown) throw std::runtime_error("image_converter: unknown format " + format);
    limit_ = std::size_t(std::max<int64_t>(2, get_parameter("pool").as_int()));
    mode_ = transportMode(get_parameter("transport").as_string());
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(*this, "image_out", rclcpp::QoS(4).reliable());
  }
  void onActivate() override {
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        *this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); },
        mode_);
  }
  void onDeactivate() override { sub_.reset(); }
  void onCleanup() override {
    sub_.reset();
    pub_.reset();
    pool_.reset();
  }

  void onFrame(rcdl_transport::FramePtr in) {
    if (pub_->subscribers() == 0) return;  // (nobody looks: no work)
    const rcdl::ImageView& v = in->view;
    const int w = width_ > 0 ? width_ : v.width, h = height_ > 0 ? height_ : v.height;
    if (!pool_ || pool_->width() != w || pool_->height() != h)
      pool_ = rcdl_transport::FramePool::create(w, h, format_, limit_);
    std::shared_ptr<rcdl::Image> out = pool_->acquire();
    if (!out) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "every output buffer is held by a subscriber: frames skipped");
      return;
    }
    try {
      rcdl::rgaResize(out->deviceView(), v);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    pub_->publish(rcdl_transport::FramePool::frame(in->header, std::move(out)));
  }

  int width_ = 0, height_ = 0;
  rcdl::PixelFormat format_ = rcdl::PixelFormat::BGR888;
  std::size_t limit_ = 6;
  rcdl_transport::FrameSubscriber::Mode mode_ = rcdl_transport::FrameSubscriber::Mode::kAuto;
  std::shared_ptr<rcdl_transport::FramePool> pool_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::ImageConverter)

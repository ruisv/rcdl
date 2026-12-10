// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Overlay: a frame with its detections' boxes drawn on it. `image`
// and `detections` in (matched by their stamp), `image_out` out. RGA copies
// the frame into a buffer of this node's and draws the rectangles there: the
// source frame is never written to.
//
// Parameters:
//   thickness (int, 3)   the boxes' line width, in pixels
//   pool (int, 6)        output buffers
//   keep (int, 4)        frames kept while waiting for their detections
//   transport (string, "auto")
#include <deque>
#include <mutex>

#include "rcdl/rcdl.h"
#include "rcdl_transport/pool.hpp"
#include "rcdl_transport/publisher.hpp"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace rcdl_ros {

class Overlay : public rclcpp::Node {
 public:
  explicit Overlay(const rclcpp::NodeOptions& options) : Node("overlay", options) {
    thickness_ = int(declare_parameter<int>("thickness", 3));
    limit_ = std::size_t(std::max<int64_t>(2, declare_parameter<int>("pool", 6)));
    keep_ = std::size_t(std::max<int64_t>(1, declare_parameter<int>("keep", 4)));
    const std::string transport = declare_parameter<std::string>("transport", "auto");
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(this, "image_out", rclcpp::QoS(4).reliable());
    using Mode = rcdl_transport::FrameSubscriber::Mode;
    const Mode mode = transport == "rcdl" ? Mode::kRcdl : transport == "plain" ? Mode::kPlain : Mode::kAuto;
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(4).reliable(),
        [this](rcdl_transport::FramePtr f) {
          std::lock_guard<std::mutex> g(mu_);
          frames_.push_back(std::move(f));
          while (frames_.size() > keep_) frames_.pop_front();  // (its detections never came)
        },
        mode);
    det_sub_ = create_subscription<vision_msgs::msg::Detection2DArray>(
        "detections", rclcpp::QoS(10).reliable(),
        [this](vision_msgs::msg::Detection2DArray::ConstSharedPtr d) { onDetections(*d); });
  }

 private:
  // A class's colour (ABGR), spread over the hue circle by the label's hash.
  static std::uint32_t colour(const std::string& label) {
    static const std::uint32_t table[] = {0xFF3B4BFFu, 0xFF50C878u, 0xFFFFB000u, 0xFF00D7FFu, 0xFFFF55AAu,
                                          0xFF00A5FFu, 0xFFE6E600u, 0xFFB469FFu, 0xFF32CD9Au, 0xFFFF9E5Eu};
    return table[std::hash<std::string>()(label) % (sizeof table / sizeof *table)];
  }
  void onDetections(const vision_msgs::msg::Detection2DArray& dets) {
    rcdl_transport::FramePtr in;
    {
      std::lock_guard<std::mutex> g(mu_);
      while (!frames_.empty()) {
        const rclcpp::Time a(frames_.front()->header.stamp), b(dets.header.stamp);
        if (a > b) break;  // (this result's frame is gone)
        rcdl_transport::FramePtr f = std::move(frames_.front());
        frames_.pop_front();
        if (a == b) {
          in = std::move(f);
          break;
        }
      }
    }
    if (!in || pub_->subscribers() == 0) return;
    const rcdl::ImageView& v = in->view;
    if (!pool_ || pool_->width() != v.width || pool_->height() != v.height || pool_->format() != v.format)
      pool_ = rcdl_transport::FramePool::create(v.width, v.height, v.format, limit_);
    std::shared_ptr<rcdl::Image> out = pool_->acquire();
    if (!out) return;
    try {
      rcdl::rgaResize(out->deviceView(), v);  // (same size and format: a copy)
      std::vector<rcdl::RectSpec> rects;
      for (const auto& d : dets.detections) {
        rcdl::RectSpec r;
        r.w = int(d.bbox.size_x);
        r.h = int(d.bbox.size_y);
        r.x = int(d.bbox.center.position.x - 0.5 * d.bbox.size_x);
        r.y = int(d.bbox.center.position.y - 0.5 * d.bbox.size_y);
        r.thickness = thickness_;
        // (a tracked object keeps its colour: by its track's number when it has one, else by its class)
        r.abgr = colour(!d.id.empty() ? "#" + d.id : d.results.empty() ? std::string() : d.results[0].hypothesis.class_id);
        rects.push_back(r);
      }
      if (!rects.empty()) rcdl::rgaDrawRects(out->deviceView(), rects.data(), rects.size());
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    pub_->publish(rcdl_transport::FramePool::frame(in->header, std::move(out)));
  }

  int thickness_ = 3;
  std::size_t limit_ = 6, keep_ = 4;
  std::mutex mu_;
  std::deque<rcdl_transport::FramePtr> frames_;
  std::shared_ptr<rcdl_transport::FramePool> pool_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Overlay)

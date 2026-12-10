// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::DepthEstimator: depth from one camera on the NPU (Depth Anything V2
// and alike). Frames in on `image`; out on `depth`, a sensor_msgs/Image 32FC1
// with the frame's header. What the values mean is the model's: Depth Anything
// gives relative inverse depth (big is near), here scaled to [0, 1] per frame.
//
// Parameters:
//   model (string)                    a depth model, .rnpu or .rknn
//   resolution (string, "model")      model: the map as the model made it, over the frame's
//                                     area only (308 x 173 for a 16:9 frame and a 308 model);
//                                     source: scaled to the frame's own size (a 1080p map is 8 MB)
//   normalize (bool, true)            scale each map to [0, 1]
//   inverse (bool, false)             1 / value (a model of disparity, as depth)
//   model_input (string, "rgb888")    transport (string, "auto") report_period (double, 5.0)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class DepthEstimator : public rclcpp::Node {
 public:
  explicit DepthEstimator(const rclcpp::NodeOptions& options) : Node("depth_estimator", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("depth_estimator: set the parameter `model` to a depth model");
    const std::string res = declare_parameter<std::string>("resolution", "model");
    if (res != "model" && res != "source") throw std::runtime_error("resolution: model or source, not " + res);
    source_ = res == "source";
    rcdl::DepthConfig cfg;
    cfg.normalize = declare_parameter<bool>("normalize", true);
    cfg.inverse = declare_parameter<bool>("inverse", false);
    const auto format = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    input_ = std::make_unique<ModelInput>(*engine_, format);
    task_ = std::make_unique<rcdl::DepthEstimator>(*engine_, cfg);
    pub_ = create_publisher<sensor_msgs::msg::Image>("depth", rclcpp::QoS(2).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), input_->width(), input_->height());
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    rcdl::DepthMap map;
    int x0 = 0, y0 = 0, w = 0, h = 0;
    try {
      const rcdl::LetterboxInfo lb = input_->run(frame->view);
      if (source_) {
        map = task_->postprocess(lb);
        w = map.width;
        h = map.height;
      } else {
        // The model's own map, cut to where the frame is (the letterbox's border is not the scene).
        map = task_->postprocess();
        const float sx = float(map.width) / float(std::max(1, lb.dstW)), sy = float(map.height) / float(std::max(1, lb.dstH));
        x0 = std::clamp(int(std::lround(lb.padX * sx)), 0, map.width - 1);
        y0 = std::clamp(int(std::lround(lb.padY * sy)), 0, map.height - 1);
        w = std::clamp(int(std::lround(lb.srcW * lb.scale * sx)), 1, map.width - x0);
        h = std::clamp(int(std::lround(lb.srcH * lb.scale * sy)), 1, map.height - y0);
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    const std_msgs::msg::Header header = frame->header;
    frame.reset();
    auto img = std::make_unique<sensor_msgs::msg::Image>();
    img->header = header;
    img->width = std::uint32_t(w);
    img->height = std::uint32_t(h);
    img->encoding = "32FC1";
    img->step = std::uint32_t(w) * 4;
    img->data.resize(std::size_t(img->step) * std::size_t(h));
    for (int y = 0; y < h; ++y)
      std::memcpy(img->data.data() + std::size_t(y) * img->step,
                  map.data.data() + std::size_t(y + y0) * std::size_t(map.width) + std::size_t(x0), img->step);
    pub_->publish(std::move(img));
    stats_.add(t0, header.stamp);
  }

  Stats stats_;
  bool source_ = false;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::DepthEstimator> task_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::DepthEstimator)

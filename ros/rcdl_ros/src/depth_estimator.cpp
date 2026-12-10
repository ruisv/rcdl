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
//   model_input (string, "rgb888")    npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class DepthEstimator : public ModelNode {
 public:
  explicit DepthEstimator(const rclcpp::NodeOptions& options)
      : ModelNode("depth_estimator", options, "a depth model") {
    declare_parameter<std::string>("resolution", "model");
    declare_parameter<bool>("normalize", true);
    declare_parameter<bool>("inverse", false);
    start();
  }

 private:
  void load() override {
    const std::string res = get_parameter("resolution").as_string();
    if (res != "model" && res != "source") throw std::runtime_error("resolution: model or source, not " + res);
    source_ = res == "source";
    rcdl::DepthConfig cfg;
    cfg.normalize = get_parameter("normalize").as_bool();
    cfg.inverse = get_parameter("inverse").as_bool();
    input_ = std::make_unique<ModelInput>(engine(), format());
    task_ = std::make_unique<rcdl::DepthEstimator>(engine(), cfg);
    pub_ = publisher<sensor_msgs::msg::Image>("depth", rclcpp::QoS(2).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), input_->width(), input_->height());
  }
  void unload() override {
    pub_.reset();
    task_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    rcdl::DepthMap map;
    int x0 = 0, y0 = 0, w = 0, h = 0;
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
    return true;
  }

  bool source_ = false;
  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::DepthEstimator> task_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::DepthEstimator)

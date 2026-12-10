// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::SemanticSegmenter: a class for every pixel, on the NPU (PP-LiteSeg,
// YOLO semantic heads, the drivable-area heads). Frames in on `image`; out on
// `labels`, a sensor_msgs/Image mono8 the frame's size: each pixel's class id
// (255 for an id above 254), with the frame's header.
//
// Parameters:
//   model (string)                  a semantic segmentation model, .rnpu or .rknn
//   num_classes (int, 0)            0: the model's own count
//   output_index (int, 0)           the model output that holds the class scores
//   model_input (string, "rgb888")  npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <algorithm>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class SemanticSegmenter : public ModelNode {
 public:
  explicit SemanticSegmenter(const rclcpp::NodeOptions& options)
      : ModelNode("semantic_segmenter", options, "a semantic segmentation model") {
    declare_parameter<int>("num_classes", 0);
    declare_parameter<int>("output_index", 0);
    start();
  }

 private:
  void load() override {
    rcdl::SegConfig cfg;
    cfg.num_classes = int(get_parameter("num_classes").as_int());
    input_ = std::make_unique<ModelInput>(engine(), format());
    task_ = std::make_unique<rcdl::Segmenter>(engine(), cfg, int(get_parameter("output_index").as_int()));
    pub_ = publisher<sensor_msgs::msg::Image>("labels", rclcpp::QoS(2).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), input_->width(), input_->height());
  }
  void unload() override {
    pub_.reset();
    task_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    const rcdl::SegMask m = task_->postprocess(input_->run(frame->view));
    auto img = std::make_unique<sensor_msgs::msg::Image>();
    img->header = frame->header;
    frame.reset();
    img->width = std::uint32_t(m.width);
    img->height = std::uint32_t(m.height);
    img->encoding = "mono8";
    img->step = std::uint32_t(m.width);
    img->data.resize(m.labels.size());
    std::transform(m.labels.begin(), m.labels.end(), img->data.begin(),
                   [](std::int32_t c) { return std::uint8_t(c < 0 || c > 254 ? 255 : c); });
    pub_->publish(std::move(img));
    return true;
  }

  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::Segmenter> task_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::SemanticSegmenter)

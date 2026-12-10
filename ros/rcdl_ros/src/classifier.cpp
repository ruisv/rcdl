// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Classifier: what a frame shows, on the NPU (ImageNet-style
// classifiers). Frames in on `image`; out on `classification`, a
// vision_msgs/Classification with the best classes first, with the frame's
// header. The centre of the frame is cropped and scaled straight into the
// model's input by RGA.
//
// Parameters:
//   model (string)                    a classification model, .rnpu or .rknn
//   top_k (int, 5)                    classes in each result
//   apply_softmax (bool, true)        false for a model with the softmax inside (yolo26n-cls)
//   crop_ratio (double, 0.875)        the centre crop's share of the frame's shorter side
//   labels (string, "")               a text file of class names, one a line; empty: numbers
//   model_input (string, "rgb888")    npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <fstream>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "vision_msgs/msg/classification.hpp"

namespace rcdl_ros {

class Classifier : public ModelNode {
 public:
  explicit Classifier(const rclcpp::NodeOptions& options)
      : ModelNode("classifier", options, "a classification model") {
    declare_parameter<int>("top_k", 5);
    declare_parameter<bool>("apply_softmax", true);
    declare_parameter<double>("crop_ratio", 0.875);
    declare_parameter<std::string>("labels", "");
    start();
  }

 private:
  void load() override {
    rcdl::ClsConfig cfg;
    cfg.top_k = int(get_parameter("top_k").as_int());
    cfg.apply_softmax = get_parameter("apply_softmax").as_bool();
    rcdl::ClsPreproc pre;
    pre.crop_ratio = float(get_parameter("crop_ratio").as_double());
    pre.model_input = format();
    names_.clear();
    const std::string labels = get_parameter("labels").as_string();
    if (!labels.empty()) {
      std::ifstream f(labels);
      if (!f) throw std::runtime_error("classifier: cannot read " + labels);
      for (std::string line; std::getline(f, line);) names_.push_back(line);
    }
    task_ = std::make_unique<rcdl::Classifier>(engine(), cfg, pre);
    pub_ = publisher<vision_msgs::msg::Classification>("classification", rclcpp::QoS(10).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d, %d classes", modelPath().c_str(), task_->inputWidth(),
                task_->inputHeight(), task_->numClasses());
  }
  void unload() override {
    pub_.reset();
    task_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    const std::vector<rcdl::ClsResult> found = task_->classify(frame->view);
    const std_msgs::msg::Header header = frame->header;
    frame.reset();
    auto out = std::make_unique<vision_msgs::msg::Classification>();
    out->header = header;
    for (const rcdl::ClsResult& r : found) {
      vision_msgs::msg::ObjectHypothesis h;
      h.class_id = r.class_id >= 0 && std::size_t(r.class_id) < names_.size() ? names_[std::size_t(r.class_id)]
                                                                              : std::to_string(r.class_id);
      h.score = r.score;
      out->results.push_back(std::move(h));
    }
    pub_->publish(std::move(out));
    return true;
  }

  std::vector<std::string> names_;
  std::unique_ptr<rcdl::Classifier> task_;
  rclcpp::Publisher<vision_msgs::msg::Classification>::SharedPtr pub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Classifier)

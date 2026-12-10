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
//   model_input (string, "rgb888")    transport (string, "auto") report_period (double, 5.0)
#include <chrono>
#include <fstream>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "vision_msgs/msg/classification.hpp"

namespace rcdl_ros {

class Classifier : public rclcpp::Node {
 public:
  explicit Classifier(const rclcpp::NodeOptions& options) : Node("classifier", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("classifier: set the parameter `model` to a classification model");
    rcdl::ClsConfig cfg;
    cfg.top_k = int(declare_parameter<int>("top_k", 5));
    cfg.apply_softmax = declare_parameter<bool>("apply_softmax", true);
    rcdl::ClsPreproc pre;
    pre.crop_ratio = float(declare_parameter<double>("crop_ratio", 0.875));
    pre.model_input = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    const std::string labels = declare_parameter<std::string>("labels", "");
    if (!labels.empty()) {
      std::ifstream f(labels);
      if (!f) throw std::runtime_error("classifier: cannot read " + labels);
      for (std::string line; std::getline(f, line);) names_.push_back(line);
    }
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    task_ = std::make_unique<rcdl::Classifier>(*engine_, cfg, pre);
    pub_ = create_publisher<vision_msgs::msg::Classification>("classification", rclcpp::QoS(10).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d, %d classes", model.c_str(), task_->inputWidth(), task_->inputHeight(),
                task_->numClasses());
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<rcdl::ClsResult> found;
    try {
      found = task_->classify(frame->view);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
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
    stats_.add(t0, header.stamp);
  }

  Stats stats_;
  std::vector<std::string> names_;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<rcdl::Classifier> task_;
  rclcpp::Publisher<vision_msgs::msg::Classification>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Classifier)

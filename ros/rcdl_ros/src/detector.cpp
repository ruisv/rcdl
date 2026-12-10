// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Detector: object detection on the NPU. Frames in on `image`
// (without a copy from an RCDL node on this machine, or any plain
// sensor_msgs/Image), vision_msgs/Detection2DArray out on `detections`, with
// the frame's header.
//
// The frame goes from its dma-buf through RGA (resize, colour conversion,
// letterbox) straight into the NPU's input: the CPU touches no pixel.
//
// Parameters:
//   model (string)                 a detection model, .rnpu or .rknn (YOLO families)
//   score_threshold (double, 0.25) nms_threshold (double, 0.45) max_detections (int, 300)
//   labels (string, "coco")        coco: class ids as COCO names; ids: as numbers
//   model_input (string, "rgb888") the channel order the model was built with (rgb888 | bgr888)
//   transport (string, "auto")     auto | rcdl | plain: how frames are taken (rcdl_transport)
//   report_period (double, 5.0)    seconds between the timing lines in the log; 0: none
#include <chrono>

#include "common.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace rcdl_ros {

class Detector : public rclcpp::Node {
 public:
  explicit Detector(const rclcpp::NodeOptions& options) : Node("detector", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("detector: set the parameter `model` to a detection model (.rnpu / .rknn)");
    rcdl::PipelineConfig cfg;
    cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = float(declare_parameter<double>("score_threshold", 0.25));
    cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(declare_parameter<double>("nms_threshold", 0.45));
    cfg.ltrb.max_dets = cfg.detect.max_dets = int(declare_parameter<int>("max_detections", 300));
    cfg.model_input = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    coco_ = declare_parameter<std::string>("labels", "coco") == "coco";
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    pipeline_ = std::make_unique<rcdl::DetectionPipeline>(*engine_, cfg);
    pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), pipeline_->config().input_w, pipeline_->config().input_h);
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<rcdl::Detection> dets;
    try {
      dets = pipeline_->process(frame->view);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = frame->header;
    out->detections.reserve(dets.size());
    for (const rcdl::Detection& d : dets)
      out->detections.push_back(toMessage(frame->header, d.x1, d.y1, d.x2, d.y2, cocoLabel(d.class_id, coco_), d.score));
    const auto stamp = frame->header.stamp;
    frame.reset();  // (the buffer goes back to its publisher before anything else)
    pub_->publish(std::move(out));
    stats_.add(t0, stamp);
  }

  Stats stats_;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<rcdl::DetectionPipeline> pipeline_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Detector)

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
//   transport (string, "auto")     auto | rcdl | plain: how frames are taken (rcdl_transport)
//   report_period (double, 5.0)    seconds between the timing lines in the log; 0: none
#include <chrono>
#include <cstdio>

#include "rcdl/rcdl.h"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace rcdl_ros {

class Detector : public rclcpp::Node {
 public:
  explicit Detector(const rclcpp::NodeOptions& options) : Node("detector", options) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("detector: set the parameter `model` to a detection model (.rnpu / .rknn)");
    rcdl::PipelineConfig cfg;
    cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = float(declare_parameter<double>("score_threshold", 0.25));
    cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(declare_parameter<double>("nms_threshold", 0.45));
    cfg.ltrb.max_dets = cfg.detect.max_dets = int(declare_parameter<int>("max_detections", 300));
    coco_ = declare_parameter<std::string>("labels", "coco") == "coco";
    const std::string transport = declare_parameter<std::string>("transport", "auto");
    period_ = declare_parameter<double>("report_period", 5.0);
    engine_ = std::make_unique<rcdl::Engine>(model);
    pipeline_ = std::make_unique<rcdl::DetectionPipeline>(*engine_, cfg);
    pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    using Mode = rcdl_transport::FrameSubscriber::Mode;
    const Mode mode = transport == "rcdl" ? Mode::kRcdl : transport == "plain" ? Mode::kPlain : Mode::kAuto;
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), pipeline_->config().input_w, pipeline_->config().input_h);
    t_report_ = std::chrono::steady_clock::now();
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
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
    for (const rcdl::Detection& d : dets) {
      vision_msgs::msg::Detection2D m;
      m.header = frame->header;
      m.bbox.center.position.x = 0.5 * (d.x1 + d.x2);
      m.bbox.center.position.y = 0.5 * (d.y1 + d.y2);
      m.bbox.size_x = d.x2 - d.x1;
      m.bbox.size_y = d.y2 - d.y1;
      vision_msgs::msg::ObjectHypothesisWithPose h;
      const auto& names = rcdl::cocoClassNames();
      h.hypothesis.class_id = coco_ && d.class_id >= 0 && d.class_id < int(names.size()) ? names[size_t(d.class_id)]
                                                                                          : std::to_string(d.class_id);
      h.hypothesis.score = d.score;
      m.results.push_back(std::move(h));
      out->detections.push_back(std::move(m));
    }
    const double latency = (now() - rclcpp::Time(frame->header.stamp)).seconds() * 1e3;
    frame.reset();  // (the buffer goes back to its publisher before anything else)
    pub_->publish(std::move(out));
    ++frames_;
    work_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    latency_ms_ += latency;
    report();
  }
  void report() {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - t_report_).count();
    if (period_ <= 0 || s < period_ || !frames_) return;
    RCLCPP_INFO(get_logger(),
                "%.1f frames/s; %.2f ms a frame here; %.2f ms from the frame's stamp to its result; "
                "%llu frames without a copy, %llu as plain images, %llu missed",
                frames_ / s, work_ms_ / frames_, latency_ms_ / frames_,
                static_cast<unsigned long long>(sub_->zeroCopyFrames()),
                static_cast<unsigned long long>(sub_->plainFrames()), static_cast<unsigned long long>(sub_->missedFrames()));
    frames_ = 0;
    work_ms_ = latency_ms_ = 0;
    t_report_ = now;
  }

  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<rcdl::DetectionPipeline> pipeline_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  bool coco_ = true;
  double period_ = 5.0, work_ms_ = 0, latency_ms_ = 0;
  std::uint64_t frames_ = 0;
  std::chrono::steady_clock::time_point t_report_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Detector)

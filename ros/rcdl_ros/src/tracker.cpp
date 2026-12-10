// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Tracker: objects detected on the NPU and followed from frame to
// frame (ByteTrack; with a re-identification model, by appearance too). Frames
// in on `image`; out on `tracks`, a vision_msgs/Detection2DArray whose each
// detection's `id` is its track's number, stable while the object stays in view.
//
// Parameters:
//   model (string)                  a detection model, .rnpu or .rknn
//   reid_model (string, "")         a re-identification model (one crop -> one embedding)
//   score_threshold (double, 0.25)  nms_threshold (double, 0.45) max_detections (int, 300)
//   track_threshold (double, 0.5)   a detection above this may start a track
//   match_threshold (double, 0.8)   track_buffer (int, 30): frames a lost track is kept
//   frame_rate (int, 30)            the stream's, for track_buffer
//   labels (string, "coco")         model_input (string, "rgb888")
//   transport (string, "auto")      report_period (double, 5.0)
#include <chrono>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class Tracker : public rclcpp::Node {
 public:
  explicit Tracker(const rclcpp::NodeOptions& options) : Node("tracker", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("tracker: set the parameter `model` to a detection model");
    const std::string reid = declare_parameter<std::string>("reid_model", "");
    rcdl::PipelineConfig cfg;
    cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = float(declare_parameter<double>("score_threshold", 0.25));
    cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(declare_parameter<double>("nms_threshold", 0.45));
    cfg.ltrb.max_dets = cfg.detect.max_dets = int(declare_parameter<int>("max_detections", 300));
    cfg.model_input = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    rcdl::ByteTrackConfig tc;
    tc.track_thresh = float(declare_parameter<double>("track_threshold", tc.track_thresh));
    tc.match_thresh = float(declare_parameter<double>("match_threshold", tc.match_thresh));
    tc.track_buffer = int(declare_parameter<int>("track_buffer", tc.track_buffer));
    tc.frame_rate = int(declare_parameter<int>("frame_rate", tc.frame_rate));
    coco_ = declare_parameter<std::string>("labels", "coco") == "coco";
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    if (reid.empty()) {
      pipeline_ = std::make_unique<rcdl::TrackingPipeline>(*engine_, cfg, tc);
    } else {
      reid_ = std::make_unique<rcdl::Engine>(reid);
      pipeline_ = std::make_unique<rcdl::TrackingPipeline>(*engine_, *reid_, cfg, tc);
    }
    pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("tracks", rclcpp::QoS(10).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s%s%s", model.c_str(), reid.empty() ? "" : ", re-identification by ", reid.c_str());
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<rcdl::Track> tracks;
    try {
      if (pipeline_->hasReid() && !frame->view.data) {
        // The crops for the appearance model are read by the CPU: the frame, mapped.
        rcdl_transport::Mapped mapped(frame);
        rcdl::ImageView v = frame->view;
        v.data = const_cast<std::uint8_t*>(mapped.data());
        tracks = pipeline_->process(v);
      } else {
        tracks = pipeline_->process(frame->view);
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    const std_msgs::msg::Header header = frame->header;
    frame.reset();
    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = header;
    for (const rcdl::Track& t : tracks) {
      out->detections.push_back(toMessage(header, t.x1, t.y1, t.x2, t.y2, cocoLabel(t.class_id, coco_), t.score));
      out->detections.back().id = std::to_string(t.track_id);
    }
    pub_->publish(std::move(out));
    stats_.add(t0, header.stamp);
  }

  Stats stats_;
  std::unique_ptr<rcdl::Engine> engine_, reid_;
  std::unique_ptr<rcdl::TrackingPipeline> pipeline_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Tracker)

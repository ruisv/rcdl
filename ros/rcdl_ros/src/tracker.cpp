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
//   npu_core (int, -1)              transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class Tracker : public ModelNode {
 public:
  explicit Tracker(const rclcpp::NodeOptions& options) : ModelNode("tracker", options, "a detection model") {
    declare_parameter<std::string>("reid_model", "");
    declare_parameter<double>("score_threshold", 0.25);
    declare_parameter<double>("nms_threshold", 0.45);
    declare_parameter<int>("max_detections", 300);
    const rcdl::ByteTrackConfig tc;
    declare_parameter<double>("track_threshold", tc.track_thresh);
    declare_parameter<double>("match_threshold", tc.match_thresh);
    declare_parameter<int>("track_buffer", tc.track_buffer);
    declare_parameter<int>("frame_rate", tc.frame_rate);
    declare_parameter<std::string>("labels", "coco");
    start();
  }

 private:
  void load() override {
    const std::string reid = get_parameter("reid_model").as_string();
    rcdl::PipelineConfig cfg;
    cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = float(get_parameter("score_threshold").as_double());
    cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(get_parameter("nms_threshold").as_double());
    cfg.ltrb.max_dets = cfg.detect.max_dets = int(get_parameter("max_detections").as_int());
    cfg.model_input = format();
    rcdl::ByteTrackConfig tc;
    tc.track_thresh = float(get_parameter("track_threshold").as_double());
    tc.match_thresh = float(get_parameter("match_threshold").as_double());
    tc.track_buffer = int(get_parameter("track_buffer").as_int());
    tc.frame_rate = int(get_parameter("frame_rate").as_int());
    coco_ = get_parameter("labels").as_string() == "coco";
    if (reid.empty()) {
      pipeline_ = std::make_unique<rcdl::TrackingPipeline>(engine(), cfg, tc);
    } else {
      reid_ = std::make_unique<rcdl::Engine>(reid, engineOptions());
      pipeline_ = std::make_unique<rcdl::TrackingPipeline>(engine(), *reid_, cfg, tc);
    }
    pub_ = publisher<vision_msgs::msg::Detection2DArray>("tracks", rclcpp::QoS(10).reliable());
    RCLCPP_INFO(get_logger(), "%s%s%s", modelPath().c_str(), reid.empty() ? "" : ", re-identification by ", reid.c_str());
  }
  void unload() override {
    pub_.reset();
    pipeline_.reset();
    reid_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    std::vector<rcdl::Track> tracks;
    if (pipeline_->hasReid() && !frame->view.data) {
      // The crops for the appearance model are read by the CPU: the frame, mapped.
      rcdl_transport::Mapped mapped(frame);
      rcdl::ImageView v = frame->view;
      v.data = const_cast<std::uint8_t*>(mapped.data());
      tracks = pipeline_->process(v);
    } else {
      tracks = pipeline_->process(frame->view);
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
    return true;
  }

  std::unique_ptr<rcdl::Engine> reid_;
  std::unique_ptr<rcdl::TrackingPipeline> pipeline_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Tracker)

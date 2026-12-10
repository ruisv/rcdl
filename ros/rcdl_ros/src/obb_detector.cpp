// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::ObbDetector: oriented (rotated) boxes on the NPU (YOLO -obb models:
// aerial pictures, parcels on a belt, anything not upright). Frames in on
// `image`; out on `detections`, a vision_msgs/Detection2DArray whose boxes
// carry their rotation in bbox.center.theta (radians), with the frame's header.
// (overlay draws the upright rectangle around each.)
//
// Parameters:
//   model (string)                  an oriented-box model, .rnpu or .rknn
//   score_threshold (double, 0.25)  nms_threshold (double, 0.4: rotated overlap) max_detections (int, 300)
//   labels (string, "dota")         dota: class ids as DOTA-v1 names; ids: as numbers
//   model_input (string, "rgb888")  npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class ObbDetector : public ModelNode {
 public:
  explicit ObbDetector(const rclcpp::NodeOptions& options)
      : ModelNode("obb_detector", options, "an oriented-box model") {
    declare_parameter<double>("score_threshold", 0.25);
    declare_parameter<double>("nms_threshold", 0.4);
    declare_parameter<int>("max_detections", 300);
    declare_parameter<std::string>("labels", "dota");
    start();
  }

 private:
  void load() override {
    rcdl::ObbConfig cfg;
    cfg.conf_thresh = float(get_parameter("score_threshold").as_double());
    cfg.iou_thresh = float(get_parameter("nms_threshold").as_double());
    cfg.max_dets = int(get_parameter("max_detections").as_int());
    dota_ = get_parameter("labels").as_string() == "dota";
    input_ = std::make_unique<ModelInput>(engine(), format());
    task_ = std::make_unique<rcdl::ObbDetector>(engine(), cfg);
    pub_ = publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), input_->width(), input_->height());
  }
  void unload() override {
    pub_.reset();
    task_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    const std::vector<rcdl::ObbDetection> found = task_->postprocess(input_->run(frame->view));
    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = frame->header;
    frame.reset();
    for (const rcdl::ObbDetection& d : found) {
      const rcdl::RotatedBox& r = d.rrect;
      vision_msgs::msg::Detection2D m =
          toMessage(out->header, r.cx - 0.5f * r.w, r.cy - 0.5f * r.h, r.cx + 0.5f * r.w, r.cy + 0.5f * r.h,
                    dota_ ? std::string(rcdl::dotaClassName(d.class_id)) : std::to_string(d.class_id), d.score);
      m.bbox.center.theta = r.angle;
      out->detections.push_back(std::move(m));
    }
    pub_->publish(std::move(out));
    return true;
  }

  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::ObbDetector> task_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  bool dota_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::ObbDetector)

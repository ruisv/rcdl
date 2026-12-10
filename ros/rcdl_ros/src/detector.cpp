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
//   model (string)                 a detection model, .rnpu or .rknn
//   decoder (string, "yolo")       yolo: the YOLO families (letterboxed input, NMS);
//                                  detr: RF-DETR and alike (the frame stretched onto the input, queries)
//   score_threshold (double, 0.25) nms_threshold (double, 0.45) max_detections (int, 300)
//   labels (string, "coco")        coco: class ids as COCO names; ids: as numbers
//   model_input (string, "rgb888") the channel order the model was built with (rgb888 | bgr888)
//   npu_core (int, -1)             -1: any; 0, 1, 2: that core; 3: all three
//   transport (string, "auto")     auto | rcdl | plain: how frames are taken (rcdl_transport)
//   report_period (double, 5.0)    seconds between the timing lines in the log; 0: none
//   autostart (bool, true)         false: wait for a lifecycle manager (configure, activate)
#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class Detector : public ModelNode {
 public:
  explicit Detector(const rclcpp::NodeOptions& options) : ModelNode("detector", options, "a detection model") {
    declare_parameter<std::string>("decoder", "yolo");
    declare_parameter<double>("score_threshold", 0.25);
    declare_parameter<double>("nms_threshold", 0.45);
    declare_parameter<int>("max_detections", 300);
    declare_parameter<std::string>("labels", "coco");
    start();
  }

 private:
  void load() override {
    const std::string decoder = get_parameter("decoder").as_string();
    coco_ = get_parameter("labels").as_string() == "coco";
    const float score = float(get_parameter("score_threshold").as_double());
    const int max_dets = int(get_parameter("max_detections").as_int());
    if (decoder == "yolo") {
      rcdl::PipelineConfig cfg;
      cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = score;
      cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(get_parameter("nms_threshold").as_double());
      cfg.ltrb.max_dets = cfg.detect.max_dets = max_dets;
      cfg.model_input = format();
      pipeline_ = std::make_unique<rcdl::DetectionPipeline>(engine(), cfg);
      RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), pipeline_->config().input_w,
                  pipeline_->config().input_h);
    } else if (decoder == "detr") {
      rcdl::DetrConfig cfg;
      cfg.conf_thresh = score;
      cfg.max_dets = max_dets;
      input_ = std::make_unique<StretchInput>(engine(), format());
      detr_ = std::make_unique<rcdl::DetrDetector>(engine(), cfg);
      RCLCPP_INFO(get_logger(), "%s: input %dx%d, %d queries", modelPath().c_str(), input_->width(), input_->height(),
                  detr_->numQueries());
    } else {
      throw std::runtime_error("decoder: yolo or detr, not " + decoder);
    }
    pub_ = publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
  }
  void unload() override {
    pub_.reset();
    pipeline_.reset();
    detr_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    std::vector<rcdl::Detection> dets;
    if (pipeline_) {
      dets = pipeline_->process(frame->view);
    } else {
      input_->run(frame->view);
      dets = detr_->postprocess(frame->view.width, frame->view.height);
    }
    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = frame->header;
    frame.reset();  // (the buffer goes back to its publisher before anything else)
    out->detections.reserve(dets.size());
    for (const rcdl::Detection& d : dets)
      out->detections.push_back(toMessage(out->header, d.x1, d.y1, d.x2, d.y2, cocoLabel(d.class_id, coco_), d.score));
    pub_->publish(std::move(out));
    return true;
  }

  std::unique_ptr<rcdl::DetectionPipeline> pipeline_;
  std::unique_ptr<StretchInput> input_;
  std::unique_ptr<rcdl::DetrDetector> detr_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Detector)

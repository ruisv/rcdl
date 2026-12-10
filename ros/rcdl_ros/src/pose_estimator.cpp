// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::PoseEstimator: body poses on the NPU (YOLO -pose models). Frames in
// on `image`; out:
//   poses       rcdl_msgs/PoseDetectionArray: each body's box and joints
//   detections  vision_msgs/Detection2DArray: the same boxes (for overlay, a tracker)
// Both with the frame's header.
//
// Parameters:
//   model (string)                  a pose model, .rnpu or .rknn
//   score_threshold (double, 0.25)  nms_threshold (double, 0.45) max_detections (int, 300)
//   keypoint_decode (string, "model_pixels")  how the model gives its joints: model_pixels
//                                   (YOLOv8 / YOLO11 exports), cell_relative_whole (YOLO26)
//   keypoints (int, 17)             joints a body
//   labels (string, "coco")         model_input (string, "rgb888")
//   npu_core (int, -1)              transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include "common.hpp"
#include "rcdl_msgs/msg/pose_detection_array.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class PoseEstimator : public ModelNode {
 public:
  explicit PoseEstimator(const rclcpp::NodeOptions& options) : ModelNode("pose_estimator", options, "a pose model") {
    declare_parameter<double>("score_threshold", 0.25);
    declare_parameter<double>("nms_threshold", 0.45);
    declare_parameter<int>("max_detections", 300);
    declare_parameter<int>("keypoints", 17);
    declare_parameter<std::string>("keypoint_decode", "model_pixels");
    declare_parameter<std::string>("labels", "coco");
    start();
  }

 private:
  void load() override {
    rcdl::PoseConfig cfg;
    cfg.num_classes = 1;
    cfg.conf_thresh = float(get_parameter("score_threshold").as_double());
    cfg.iou_thresh = float(get_parameter("nms_threshold").as_double());
    cfg.max_dets = int(get_parameter("max_detections").as_int());
    cfg.num_keypoints = int(get_parameter("keypoints").as_int());
    cfg.apply_sigmoid = true;
    cfg.kpt_apply_sigmoid = false;
    const std::string decode = get_parameter("keypoint_decode").as_string();
    if (decode == "model_pixels") cfg.kpt_decode = rcdl::KeypointDecode::kModelPixels;
    else if (decode == "cell_relative") cfg.kpt_decode = rcdl::KeypointDecode::kCellRelative;
    else if (decode == "cell_relative_whole") cfg.kpt_decode = rcdl::KeypointDecode::kCellRelativeWhole;
    else throw std::runtime_error("keypoint_decode: model_pixels, cell_relative or cell_relative_whole, not " + decode);
    coco_ = get_parameter("labels").as_string() == "coco";
    input_ = std::make_unique<ModelInput>(engine(), format());
    task_ = std::make_unique<rcdl::PoseEstimator>(engine(), cfg);
    pose_pub_ = publisher<rcdl_msgs::msg::PoseDetectionArray>("poses", rclcpp::QoS(10).reliable());
    det_pub_ = publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), input_->width(), input_->height());
  }
  void unload() override {
    pose_pub_.reset();
    det_pub_.reset();
    task_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    const std::vector<rcdl::PoseDetection> found = task_->postprocess(input_->run(frame->view));
    const std_msgs::msg::Header header = frame->header;
    frame.reset();
    auto poses = std::make_unique<rcdl_msgs::msg::PoseDetectionArray>();
    auto dets = std::make_unique<vision_msgs::msg::Detection2DArray>();
    poses->header = dets->header = header;
    for (const auto& p : found) {
      const rcdl::Detection& b = p.box;
      rcdl_msgs::msg::PoseDetection m;
      m.detection = toMessage(header, b.x1, b.y1, b.x2, b.y2, cocoLabel(b.class_id, coco_), b.score);
      m.keypoints.reserve(p.keypoints.size());
      for (const rcdl::Keypoint& k : p.keypoints) {
        rcdl_msgs::msg::Keypoint2D q;
        q.x = k.x;
        q.y = k.y;
        q.score = k.score;
        m.keypoints.push_back(q);
      }
      dets->detections.push_back(m.detection);
      poses->poses.push_back(std::move(m));
    }
    pose_pub_->publish(std::move(poses));
    det_pub_->publish(std::move(dets));
    return true;
  }

  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::PoseEstimator> task_;
  rclcpp::Publisher<rcdl_msgs::msg::PoseDetectionArray>::SharedPtr pose_pub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::PoseEstimator)

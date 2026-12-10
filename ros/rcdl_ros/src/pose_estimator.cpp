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
//   transport (string, "auto")      report_period (double, 5.0)
#include <chrono>

#include "common.hpp"
#include "rcdl_msgs/msg/pose_detection_array.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class PoseEstimator : public rclcpp::Node {
 public:
  explicit PoseEstimator(const rclcpp::NodeOptions& options) : Node("pose_estimator", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("pose_estimator: set the parameter `model` to a pose model");
    rcdl::PoseConfig cfg;
    cfg.num_classes = 1;
    cfg.conf_thresh = float(declare_parameter<double>("score_threshold", 0.25));
    cfg.iou_thresh = float(declare_parameter<double>("nms_threshold", 0.45));
    cfg.max_dets = int(declare_parameter<int>("max_detections", 300));
    cfg.num_keypoints = int(declare_parameter<int>("keypoints", 17));
    cfg.apply_sigmoid = true;
    cfg.kpt_apply_sigmoid = false;
    const std::string decode = declare_parameter<std::string>("keypoint_decode", "model_pixels");
    if (decode == "model_pixels") cfg.kpt_decode = rcdl::KeypointDecode::kModelPixels;
    else if (decode == "cell_relative") cfg.kpt_decode = rcdl::KeypointDecode::kCellRelative;
    else if (decode == "cell_relative_whole") cfg.kpt_decode = rcdl::KeypointDecode::kCellRelativeWhole;
    else throw std::runtime_error("keypoint_decode: model_pixels, cell_relative or cell_relative_whole, not " + decode);
    coco_ = declare_parameter<std::string>("labels", "coco") == "coco";
    const auto format = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    input_ = std::make_unique<ModelInput>(*engine_, format);
    task_ = std::make_unique<rcdl::PoseEstimator>(*engine_, cfg);
    pose_pub_ = create_publisher<rcdl_msgs::msg::PoseDetectionArray>("poses", rclcpp::QoS(10).reliable());
    det_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), input_->width(), input_->height());
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<rcdl::PoseDetection> found;
    try {
      found = task_->postprocess(input_->run(frame->view));
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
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
    stats_.add(t0, header.stamp);
  }

  Stats stats_;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::PoseEstimator> task_;
  rclcpp::Publisher<rcdl_msgs::msg::PoseDetectionArray>::SharedPtr pose_pub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::PoseEstimator)

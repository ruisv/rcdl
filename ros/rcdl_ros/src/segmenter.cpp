// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Segmenter: instance segmentation on the NPU (YOLO -seg models).
// Frames in on `image`; out:
//   detections  vision_msgs/Detection2DArray, the instances' boxes, best first
//   mask        sensor_msgs/Image mono8, the frame's size: 0 is background,
//               i + 1 the pixels of detection i (where two overlap, the better
//               one's). The masks are computed (on the CPU, about 6 ms an
//               instance at 720p) only while somebody subscribes to it.
// Both with the frame's header.
//
// Parameters:
//   model (string)                 an instance segmentation model, .rnpu or .rknn
//   score_threshold (double, 0.25) nms_threshold (double, 0.45)
//   max_detections (int, 100)      at most 255 (the mask's values)
//   mask_threshold (double, 0.5)   a pixel belongs to an instance above this
//   masks (bool, true)             false: never compute masks
//   labels (string, "coco")        coco | ids
//   model_input (string, "rgb888") transport (string, "auto") report_period (double, 5.0)
#include <algorithm>
#include <chrono>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class Segmenter : public rclcpp::Node {
 public:
  explicit Segmenter(const rclcpp::NodeOptions& options) : Node("segmenter", options), stats_(this) {
    const std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) throw std::runtime_error("segmenter: set the parameter `model` to an instance segmentation model");
    rcdl::InstanceSegConfig cfg;
    cfg.conf_thresh = float(declare_parameter<double>("score_threshold", 0.25));
    cfg.iou_thresh = float(declare_parameter<double>("nms_threshold", 0.45));
    cfg.max_dets = int(std::clamp<int64_t>(declare_parameter<int>("max_detections", 100), 1, 255));
    cfg.mask_thresh = float(declare_parameter<double>("mask_threshold", 0.5));
    cfg.compute_masks = declare_parameter<bool>("masks", true);
    cfg.full_frame_masks = false;  // (each mask over its own box: all that is ever set)
    coco_ = declare_parameter<std::string>("labels", "coco") == "coco";
    const auto format = modelInput(declare_parameter<std::string>("model_input", "rgb888"));
    const auto mode = transportMode(declare_parameter<std::string>("transport", "auto"));
    engine_ = std::make_unique<rcdl::Engine>(model);
    input_ = std::make_unique<ModelInput>(*engine_, format);
    task_ = std::make_unique<rcdl::InstanceSegmenter>(*engine_, cfg);
    rcdl::InstanceSegConfig boxes = cfg;
    boxes.compute_masks = false;
    boxes_ = std::make_unique<rcdl::InstanceSegmenter>(*engine_, boxes);  // (the same boxes, no masks)
    det_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    mask_pub_ = create_publisher<sensor_msgs::msg::Image>("mask", rclcpp::QoS(2).reliable());
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); }, mode);
    stats_.watch(sub_.get());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), input_->width(), input_->height());
  }

 private:
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<rcdl::InstanceMask> found;
    const int w = frame->view.width, h = frame->view.height;
    const bool masks = task_->config().compute_masks && mask_pub_->get_subscription_count() > 0;
    try {
      found = (masks ? task_ : boxes_)->postprocess(input_->run(frame->view));
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    const std_msgs::msg::Header header = frame->header;
    frame.reset();  // (the buffer goes back to its publisher before anything else)
    auto dets = std::make_unique<vision_msgs::msg::Detection2DArray>();
    dets->header = header;
    for (const auto& m : found)
      dets->detections.push_back(toMessage(header, m.x1, m.y1, m.x2, m.y2, cocoLabel(m.class_id, coco_), m.score));
    if (masks) {
      auto img = std::make_unique<sensor_msgs::msg::Image>();
      img->header = header;
      img->width = std::uint32_t(w);
      img->height = std::uint32_t(h);
      img->encoding = "mono8";
      img->step = std::uint32_t(w);
      img->data.assign(std::size_t(w) * std::size_t(h), 0);
      // The worst first, so that where two overlap the better one is left.
      for (std::size_t i = found.size(); i-- > 0;) {
        const auto& m = found[i];
        const auto value = std::uint8_t(i + 1);
        for (int y = 0; y < m.mask_h; ++y) {
          const int fy = m.mask_y0 + y;
          if (fy < 0 || fy >= h) continue;
          const std::uint8_t* src = m.mask.data() + std::size_t(y) * std::size_t(m.mask_w);
          std::uint8_t* dst = img->data.data() + std::size_t(fy) * std::size_t(w);
          for (int x = 0; x < m.mask_w; ++x) {
            const int fx = m.mask_x0 + x;
            if (src[x] && fx >= 0 && fx < w) dst[fx] = value;
          }
        }
      }
      mask_pub_->publish(std::move(img));
    }
    det_pub_->publish(std::move(dets));
    stats_.add(t0, header.stamp);
  }

  Stats stats_;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::InstanceSegmenter> task_, boxes_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mask_pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Segmenter)

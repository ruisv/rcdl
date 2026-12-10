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
//   decoder (string, "yolo")       yolo: YOLO -seg (letterboxed input, NMS); detr: RF-DETR-Seg (stretched, queries)
//   score_threshold (double, 0.25) nms_threshold (double, 0.45)
//   max_detections (int, 100)      at most 255 (the mask's values)
//   mask_threshold (double, 0.5)   a pixel belongs to an instance above this
//   masks (bool, true)             false: never compute masks
//   labels (string, "coco")        coco | ids
//   model_input (string, "rgb888") npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <algorithm>
#include <chrono>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class Segmenter : public ModelNode {
 public:
  explicit Segmenter(const rclcpp::NodeOptions& options)
      : ModelNode("segmenter", options, "an instance segmentation model") {
    declare_parameter<std::string>("decoder", "yolo");
    declare_parameter<double>("score_threshold", 0.25);
    declare_parameter<double>("nms_threshold", 0.45);
    declare_parameter<int>("max_detections", 100);
    declare_parameter<double>("mask_threshold", 0.5);
    declare_parameter<bool>("masks", true);
    declare_parameter<std::string>("labels", "coco");
    start();
  }

 private:
  void load() override {
    const std::string decoder = get_parameter("decoder").as_string();
    const float score = float(get_parameter("score_threshold").as_double());
    const int max_dets = int(std::clamp<int64_t>(get_parameter("max_detections").as_int(), 1, 255));
    masks_ = get_parameter("masks").as_bool();
    coco_ = get_parameter("labels").as_string() == "coco";
    if (decoder == "yolo") {
      rcdl::InstanceSegConfig cfg;
      cfg.conf_thresh = score;
      cfg.iou_thresh = float(get_parameter("nms_threshold").as_double());
      cfg.max_dets = max_dets;
      cfg.mask_thresh = float(get_parameter("mask_threshold").as_double());
      cfg.compute_masks = masks_;
      cfg.full_frame_masks = false;  // (each mask over its own box: all that is ever set)
      input_ = std::make_unique<ModelInput>(engine(), format());
      task_ = std::make_unique<rcdl::InstanceSegmenter>(engine(), cfg);
      rcdl::InstanceSegConfig boxes = cfg;
      boxes.compute_masks = false;
      boxes_ = std::make_unique<rcdl::InstanceSegmenter>(engine(), boxes);  // (the same boxes, no masks)
      RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), input_->width(), input_->height());
    } else if (decoder == "detr") {
      rcdl::DetrConfig cfg;
      cfg.conf_thresh = score;
      cfg.max_dets = max_dets;
      stretch_ = std::make_unique<StretchInput>(engine(), format());
      detr_ = std::make_unique<rcdl::DetrSegmenter>(engine(), cfg);
      RCLCPP_INFO(get_logger(), "%s: input %dx%d, %d queries", modelPath().c_str(), stretch_->width(),
                  stretch_->height(), detr_->numQueries());
    } else {
      throw std::runtime_error("decoder: yolo or detr, not " + decoder);
    }
    det_pub_ = publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    mask_pub_ = publisher<sensor_msgs::msg::Image>("mask", rclcpp::QoS(2).reliable());
  }
  void unload() override {
    det_pub_.reset();
    mask_pub_.reset();
    task_.reset();
    boxes_.reset();
    detr_.reset();
    input_.reset();
    stretch_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    std::vector<rcdl::InstanceMask> found;
    const int w = frame->view.width, h = frame->view.height;
    const bool masks = masks_ && mask_pub_->get_subscription_count() > 0;
    if (detr_) {
      stretch_->run(frame->view);
      found = detr_->postprocess(w, h);  // (RF-DETR's masks come with the queries: no cost to skip)
    } else {
      found = (masks ? task_ : boxes_)->postprocess(input_->run(frame->view));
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
    return true;
  }

  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<StretchInput> stretch_;
  std::unique_ptr<rcdl::InstanceSegmenter> task_, boxes_;
  std::unique_ptr<rcdl::DetrSegmenter> detr_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mask_pub_;
  bool masks_ = true, coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Segmenter)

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
//   contexts (int, 1)              yolo: frames in flight on this many NPU contexts (the library's
//                                  AsyncDetectionPipeline; with npu_core -1, context i on core i % 3 (RK3588),
//                                  else all on that core).
//                                  The callback only letterboxes a frame into a free context and lets
//                                  go of it; inference and decoding overlap, and the results go out
//                                  in the frames' order
//   transport (string, "auto")     auto | rcdl | plain: how frames are taken (rcdl_transport)
//   report_period (double, 5.0)    seconds between the timing lines in the log; 0: none
//   autostart (bool, true)         false: wait for a lifecycle manager (configure, activate)
#include <condition_variable>
#include <deque>
#include <thread>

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
    declare_parameter<int>("contexts", 1);
    start();
  }
  ~Detector() override { stopAsync(); }

 private:
  void load() override {
    const std::string decoder = get_parameter("decoder").as_string();
    coco_ = get_parameter("labels").as_string() == "coco";
    const float score = float(get_parameter("score_threshold").as_double());
    const int max_dets = int(get_parameter("max_detections").as_int());
    const int contexts = int(get_parameter("contexts").as_int());
    if (contexts < 1 || contexts > 6) throw std::runtime_error("contexts: 1 to 6, not " + std::to_string(contexts));
    if (contexts > 1 && decoder != "yolo") throw std::runtime_error("contexts above 1: decoder yolo only");
    if (decoder == "yolo") {
      rcdl::PipelineConfig cfg;
      cfg.ltrb.conf_thresh = cfg.detect.conf_thresh = score;
      cfg.ltrb.iou_thresh = cfg.detect.iou_thresh = float(get_parameter("nms_threshold").as_double());
      cfg.ltrb.max_dets = cfg.detect.max_dets = max_dets;
      cfg.model_input = format();
      if (contexts > 1) {
        rcdl::AsyncConfig a;
        a.workers = contexts;
        a.pin_cores = get_parameter("npu_core").as_int() == -1;
        async_ = std::make_unique<rcdl::AsyncDetectionPipeline>(engine(), cfg, a);
        drain_ = std::thread([this] { drain(); });
        RCLCPP_INFO(get_logger(), "%s: input %dx%d, %d contexts", modelPath().c_str(), async_->config().input_w,
                    async_->config().input_h, async_->workers());
      } else {
        pipeline_ = std::make_unique<rcdl::DetectionPipeline>(engine(), cfg);
        RCLCPP_INFO(get_logger(), "%s: input %dx%d", modelPath().c_str(), pipeline_->config().input_w,
                    pipeline_->config().input_h);
      }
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
    stopAsync();
    pub_.reset();
    pipeline_.reset();
    detr_.reset();
    input_.reset();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    if (async_) return submit(std::move(frame));
    std::vector<rcdl::Detection> dets;
    if (pipeline_) {
      dets = pipeline_->process(frame->view);
    } else {
      input_->run(frame->view);
      dets = detr_->postprocess(frame->view.width, frame->view.height);
    }
    const std_msgs::msg::Header header = frame->header;
    frame.reset();  // (the buffer goes back to its publisher before anything else)
    publish(header, dets);
    return true;
  }

  void publish(const std_msgs::msg::Header& header, const std::vector<rcdl::Detection>& dets) {
    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = header;
    out->detections.reserve(dets.size());
    for (const rcdl::Detection& d : dets)
      out->detections.push_back(toMessage(out->header, d.x1, d.y1, d.x2, d.y2, cocoLabel(d.class_id, coco_), d.score));
    pub_->publish(std::move(out));
  }

  // ---- contexts > 1 ----------------------------------------------------------------
  // The callback waits for a free context (holding no frame), letterboxes the frame into it and
  // lets go of the frame; the context's worker infers and decodes. drain() takes the results in
  // the frames' order and publishes them with the headers queued here in the same order.
  bool submit(rcdl_transport::FramePtr frame) {
    const auto t0 = std::chrono::steady_clock::now();
    const int slot = async_->acquireSlot();
    if (slot < 0) return false;
    rcdl::LetterboxInfo lb;
    try {
      lb = async_->letterboxIntoSlot(slot, frame->view);
    } catch (...) {
      async_->releaseSlot(slot);
      throw;
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      pending_.push_back({frame->header, t0});
    }
    frame.reset();
    async_->commitSlot(slot, lb);
    return false;  // (counted when its result goes out)
  }

  void drain() {
    std::vector<rcdl::Detection> dets;
    try {
      while (async_->next(dets)) {
        Pending p;
        {
          std::lock_guard<std::mutex> g(mu_);
          p = pending_.front();
          pending_.pop_front();
        }
        publish(p.header, dets);
        stats_.add(p.t0, p.header.stamp);
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }

  void stopAsync() {
    if (!async_) return;
    async_->finish();
    if (drain_.joinable()) drain_.join();
    async_.reset();
    pending_.clear();
  }

  struct Pending {
    std_msgs::msg::Header header;
    std::chrono::steady_clock::time_point t0;
  };

  std::unique_ptr<rcdl::DetectionPipeline> pipeline_;
  std::unique_ptr<rcdl::AsyncDetectionPipeline> async_;
  std::thread drain_;
  std::mutex mu_;
  std::deque<Pending> pending_;
  std::unique_ptr<StretchInput> input_;
  std::unique_ptr<rcdl::DetrDetector> detr_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  bool coco_ = true;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Detector)

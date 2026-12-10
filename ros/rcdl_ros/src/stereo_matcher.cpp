// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::StereoMatcher: depth from a stereo pair on the NPU (Lite Any
// Stereo). Frames in on `left/image` and `right/image` (a rectified pair, one
// size; paired by their stamps); out:
//   disparity  sensor_msgs/Image 32FC1, the left frame's size: how far each left pixel's
//              match lies in the right frame, in pixels
//   depth      sensor_msgs/Image 32FC1 (with focal_px and baseline set): focal_px * baseline
//              / disparity, in the baseline's unit; 0 where the disparity is under min_disparity
// Both with the left frame's header.
//
// Each frame is resized onto the model's input by the CPU by default (RGA's
// resize moves the picture by up to a source pixel; a disparity is sub-pixel
// geometry).
//
// Parameters:
//   model (string)                  a stereo model (las2_s_640x384), .rnpu or .rknn
//   max_skew (double, 0.0)          seconds two stamps may differ by and still pair; 0: equal stamps
//   focal_px (double, 0.0) baseline (double, 0.0) min_disparity (double, 0.5): for `depth`
//   preprocess (string, "cpu")      cpu | auto (RGA where it can)
//   model_input (string, "rgb888")  npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>

#include "common.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace rcdl_ros {

class StereoMatcher : public ManagedNode {
 public:
  explicit StereoMatcher(const rclcpp::NodeOptions& options) : ManagedNode("stereo_matcher", options), stats_(this) {
    declare_parameter<std::string>("model", "");
    declare_parameter<std::string>("model_input", "rgb888");
    declare_parameter<int>("npu_core", -1);
    declare_parameter<std::string>("transport", "auto");
    declare_parameter<double>("max_skew", 0.0);
    declare_parameter<double>("focal_px", 0.0);
    declare_parameter<double>("baseline", 0.0);
    declare_parameter<double>("min_disparity", 0.5);
    declare_parameter<std::string>("preprocess", "cpu");
    start();
  }

 private:
  void onConfigure() override {
    const std::string model = get_parameter("model").as_string();
    if (model.empty()) throw std::runtime_error("stereo_matcher: set the parameter `model` to a stereo model");
    const std::string pre = get_parameter("preprocess").as_string();
    if (pre != "cpu" && pre != "auto") throw std::runtime_error("preprocess: cpu or auto, not " + pre);
    backend_ = pre == "cpu" ? rcdl::PreprocBackend::Cpu : rcdl::PreprocBackend::Auto;
    mode_ = transportMode(get_parameter("transport").as_string());
    skew_ns_ = std::int64_t(std::llround(get_parameter("max_skew").as_double() * 1e9));
    focal_ = float(get_parameter("focal_px").as_double());
    baseline_ = float(get_parameter("baseline").as_double());
    min_disp_ = float(get_parameter("min_disparity").as_double());
    rcdl::Engine::Options o;
    o.core = npuCore(get_parameter("npu_core").as_int());
    engine_ = std::make_unique<rcdl::Engine>(model, o);
    const rcdl::PixelFormat fmt = modelInput(get_parameter("model_input").as_string());
    left_in_ = rcdl::engineInputView(*engine_, 0, fmt);
    right_in_ = rcdl::engineInputView(*engine_, 1, fmt);
    task_ = std::make_unique<rcdl::StereoMatcher>(*engine_);
    disp_pub_ = publisher<sensor_msgs::msg::Image>("disparity", rclcpp::QoS(2).reliable());
    if (focal_ > 0 && baseline_ > 0) depth_pub_ = publisher<sensor_msgs::msg::Image>("depth", rclcpp::QoS(2).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d", model.c_str(), task_->inputWidth(), task_->inputHeight());
  }
  void onActivate() override {
    left_sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        *this, "left/image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(0, std::move(f)); },
        mode_);
    right_sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        *this, "right/image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(1, std::move(f)); },
        mode_);
    stats_.watch(left_sub_.get());
  }
  void onDeactivate() override {
    stats_.watch(nullptr);
    left_sub_.reset();
    right_sub_.reset();
    for (auto& q : waiting_) q.clear();
  }
  void onCleanup() override {
    onDeactivate();
    disp_pub_.reset();
    depth_pub_.reset();
    task_.reset();
    engine_.reset();
  }

  // A frame from one side: with its partner from the other (the closest stamp within max_skew),
  // a pair; else it waits (the two newest of each side).
  void onFrame(int side, rcdl_transport::FramePtr f) {
    onFastCores();
    auto& other = waiting_[1 - side];
    const std::int64_t t = rclcpp::Time(f->header.stamp).nanoseconds();
    std::size_t best = other.size();
    std::int64_t best_d = 0;
    for (std::size_t i = 0; i < other.size(); ++i) {
      const std::int64_t d = std::llabs(rclcpp::Time(other[i]->header.stamp).nanoseconds() - t);
      if (d <= skew_ns_ && (best == other.size() || d < best_d)) {
        best = i;
        best_d = d;
      }
    }
    if (best == other.size()) {
      auto& mine = waiting_[side];
      mine.push_back(std::move(f));
      while (mine.size() > 2) mine.pop_front();
      return;
    }
    rcdl_transport::FramePtr partner = std::move(other[best]);
    other.erase(other.begin(), other.begin() + std::ptrdiff_t(best) + 1);  // (and every older one)
    if (side == 0)
      match(std::move(f), std::move(partner));
    else
      match(std::move(partner), std::move(f));
  }

  void match(rcdl_transport::FramePtr left, rcdl_transport::FramePtr right) {
    const auto t0 = std::chrono::steady_clock::now();
    const std_msgs::msg::Header header = left->header;
    rcdl::DepthMap disp;
    try {
      if (left->view.width != right->view.width || left->view.height != right->view.height)
        throw std::runtime_error("stereo_matcher: the left and right frames differ in size");
      rcdl::resize(left_in_, left->view, backend_, rcdl::YuvRange::kStudioToFull);
      rcdl::resize(right_in_, right->view, backend_, rcdl::YuvRange::kStudioToFull);
      const int w = left->view.width, h = left->view.height;
      left.reset();
      right.reset();
      engine_->infer();
      disp = task_->postprocess(w, h);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    disp_pub_->publish(image(header, disp));
    if (depth_pub_) depth_pub_->publish(image(header, rcdl::disparityToDepth(disp, focal_, baseline_, min_disp_)));
    stats_.add(t0, header.stamp);
  }

  static std::unique_ptr<sensor_msgs::msg::Image> image(const std_msgs::msg::Header& header, const rcdl::DepthMap& m) {
    auto img = std::make_unique<sensor_msgs::msg::Image>();
    img->header = header;
    img->width = std::uint32_t(m.width);
    img->height = std::uint32_t(m.height);
    img->encoding = "32FC1";
    img->step = std::uint32_t(m.width) * 4;
    img->data.resize(m.data.size() * 4);
    std::memcpy(img->data.data(), m.data.data(), img->data.size());
    return img;
  }

  Stats stats_;
  rcdl::PreprocBackend backend_ = rcdl::PreprocBackend::Cpu;
  rcdl_transport::FrameSubscriber::Mode mode_ = rcdl_transport::FrameSubscriber::Mode::kAuto;
  std::int64_t skew_ns_ = 0;
  float focal_ = 0, baseline_ = 0, min_disp_ = 0.5f;
  std::unique_ptr<rcdl::Engine> engine_;
  rcdl::ImageView left_in_, right_in_;
  std::unique_ptr<rcdl::StereoMatcher> task_;
  std::deque<rcdl_transport::FramePtr> waiting_[2];
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr disp_pub_, depth_pub_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> left_sub_, right_sub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::StereoMatcher)

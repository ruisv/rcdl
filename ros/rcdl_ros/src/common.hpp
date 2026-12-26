// SPDX-License-Identifier: Apache-2.0
//
// What the inference nodes share: how frames are taken, a model's input fed
// from a frame, the timing every node reports (in the log, and on
// /diagnostics for rqt_runtime_monitor and the like), and ModelNode, the
// managed node that runs a model on each frame.
#pragma once

#include <sched.h>
#include <strings.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "node.hpp"
#include "rcdl/rcdl.h"
#include "rcdl/tasks/detr.h"
#include "rcdl/tasks/stereo.h"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace rcdl_ros {

/// The `transport` parameter: auto | rcdl | plain.
inline rcdl_transport::FrameSubscriber::Mode transportMode(const std::string& name) {
  using Mode = rcdl_transport::FrameSubscriber::Mode;
  if (name == "rcdl") return Mode::kRcdl;
  if (name == "plain") return Mode::kPlain;
  if (name != "auto") throw std::runtime_error("transport: auto, rcdl or plain, not " + name);
  return Mode::kAuto;
}

/// The `npu_core` parameter: -1 any (the runtime's choice), 0, 1 or 2 one core, 3 all of them together
/// (a chip with two cores, the RK3576, has no mask of three).
inline rcdl::NpuCore npuCore(std::int64_t n) {
  switch (n) {
    case -1: return rcdl::NpuCore::Auto;
    case 0: return rcdl::NpuCore::Core0;
    case 1: return rcdl::NpuCore::Core1;
    case 2: return rcdl::NpuCore::Core2;
    case 3: return rcdl::npuCoreCount() == 3 ? rcdl::NpuCore::Core012 : rcdl::NpuCore::All;
    default: throw std::runtime_error("npu_core: -1 (any), 0, 1, 2 or 3 (all of them), not " + std::to_string(n));
  }
}

/// RCDL's name of a pixel format, as a parameter gives it (rgb888, bgr888), in any case.
inline rcdl::PixelFormat modelInput(const std::string& name) {
  const auto is = [&](const char* n) { return ::strcasecmp(name.c_str(), n) == 0; };
  if (is("rgb888") || is("rgb")) return rcdl::PixelFormat::RGB888;
  if (is("bgr888") || is("bgr")) return rcdl::PixelFormat::BGR888;
  throw std::runtime_error("model_input: rgb888 or bgr888, not " + name);
}

/// A model whose one input is an image: a frame goes into it the way the
/// library's own pipelines do it. RGA scales, converts and letterboxes the
/// frame's dma-buf straight into the NPU's input tensor; the CPU touches no
/// pixel. (The Python API's tasks do the same, so the results are the same.)
class ModelInput {
 public:
  ModelInput(rcdl::Engine& engine, rcdl::PixelFormat format, std::uint8_t pad = 114)
      : engine_(engine), input_(rcdl::engineInputView(engine, 0, format)), pad_(pad) {}
  /// Letterbox `src` into the input and run the model. The geometry, for the decoder.
  const rcdl::LetterboxInfo& run(const rcdl::ImageView& src) {
    lb_ = rcdl::letterbox(input_, src, pad_, rcdl::PreprocBackend::Auto, rcdl::YuvColorSpace());
    engine_.infer();
    return lb_;
  }
  int width() const { return input_.width; }
  int height() const { return input_.height; }

 private:
  rcdl::Engine& engine_;
  rcdl::ImageView input_;
  std::uint8_t pad_;
  rcdl::LetterboxInfo lb_;
};

/// A model trained on whole frames stretched onto its input, no letterbox (RF-DETR, stereo):
/// RGA resizes the frame straight into the input tensor, as the library's Python tasks do.
class StretchInput {
 public:
  StretchInput(rcdl::Engine& engine, rcdl::PixelFormat format, int index = 0)
      : engine_(engine), input_(rcdl::engineInputView(engine, index, format)) {}
  /// Resize `src` into the input (and run the model, with `infer`).
  void run(const rcdl::ImageView& src, bool infer = true) {
    rcdl::resize(input_, src, rcdl::PreprocBackend::Auto, rcdl::YuvColorSpace());
    if (infer) engine_.infer();
  }
  int width() const { return input_.width; }
  int height() const { return input_.height; }

 private:
  rcdl::Engine& engine_;
  rcdl::ImageView input_;
};

/// Runs the calling thread on the fast cores (RK3588: the four A76), once per thread. A model
/// node's callback does the NPU's part and then the decoding on the CPU; the runtime keeps the
/// first on the fast cores, and this the second (measured on a board with a desktop session: a
/// segmentation callback took 44 ms where the scheduler put it, 40 on the fast cores, 72 on the
/// slow ones). In a container this is the executor thread, which the other model nodes share.
inline void onFastCores() {
  thread_local bool done = false;
  if (done) return;
  done = true;
  std::map<int, int> caps;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
    int v = 0;
    if (!(f >> v)) break;
    caps[c] = v;
  }
  int hi = 0;
  for (auto& [c, v] : caps) hi = std::max(hi, v);
  cpu_set_t set;
  CPU_ZERO(&set);
  int n = 0;
  for (auto& [c, v] : caps)
    if (4 * v >= 3 * hi) {
      CPU_SET(c, &set);
      ++n;
    }
  if (n > 0 && n < int(caps.size())) sched_setaffinity(0, sizeof set, &set);
}

/// A COCO class id as its name, or as a number.
inline std::string cocoLabel(int id, bool names) {
  const auto& n = rcdl::cocoClassNames();
  return names && id >= 0 && id < int(n.size()) ? n[std::size_t(id)] : std::to_string(id);
}

/// Detections as vision_msgs: a box by its centre and size, one hypothesis (the class, the score).
inline vision_msgs::msg::Detection2D toMessage(const std_msgs::msg::Header& header, float x1, float y1, float x2,
                                               float y2, const std::string& label, float score) {
  vision_msgs::msg::Detection2D m;
  m.header = header;
  m.bbox.center.position.x = 0.5 * (x1 + x2);
  m.bbox.center.position.y = 0.5 * (y1 + y2);
  m.bbox.size_x = x2 - x1;
  m.bbox.size_y = y2 - y1;
  vision_msgs::msg::ObjectHypothesisWithPose h;
  h.hypothesis.class_id = label;
  h.hypothesis.score = score;
  m.results.push_back(std::move(h));
  return m;
}

/// A node's frames: how many, how long each took here, how old each was when
/// its result went out. A line in the log every `report_period` seconds, and
/// the same on /diagnostics.
class Stats {
 public:
  /// Declares the parameter `report_period` (seconds; 0: no log lines).
  explicit Stats(ManagedNode* node)
      : node_(node), period_(node->declare_parameter<double>("report_period", 5.0)) {
    diag_ = rclcpp::create_publisher<diagnostic_msgs::msg::DiagnosticArray>(*node, "/diagnostics", 10);
    t0_ = std::chrono::steady_clock::now();
    const double every = period_ > 0 ? period_ : 5.0;
    timer_ = node->create_wall_timer(std::chrono::duration<double>(every), [this] { report(); });
  }
  /// Where the frames come from (for its counts of copies and misses).
  void watch(const rcdl_transport::FrameSubscriber* sub) { sub_ = sub; }
  /// One frame done: `t0` when its work began, `stamp` the frame's own.
  void add(std::chrono::steady_clock::time_point t0, const builtin_interfaces::msg::Time& stamp) {
    const double work = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double age = (node_->now() - rclcpp::Time(stamp)).seconds() * 1e3;
    std::lock_guard<std::mutex> g(mu_);
    ++frames_;
    work_ms_ += work;
    latency_ms_ += age;
  }

 private:
  void report() {
    std::uint64_t frames;
    double work, latency;
    {
      std::lock_guard<std::mutex> g(mu_);
      frames = frames_;
      work = work_ms_;
      latency = latency_ms_;
      frames_ = 0;
      work_ms_ = latency_ms_ = 0;
    }
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - t0_).count();
    t0_ = now;
    const rcdl_transport::FrameSubscriber* sub = sub_;
    const auto zc = sub ? sub->zeroCopyFrames() : 0, plain = sub ? sub->plainFrames() : 0,
               missed = sub ? sub->missedFrames() : 0;
    if (frames && period_ > 0)
      RCLCPP_INFO(node_->get_logger(),
                  "%.1f frames/s; %.2f ms a frame here; %.2f ms from the frame's stamp to its result; "
                  "%llu frames without a copy, %llu as plain images, %llu missed",
                  frames / s, work / frames, latency / frames, static_cast<unsigned long long>(zc),
                  static_cast<unsigned long long>(plain), static_cast<unsigned long long>(missed));
    diagnostic_msgs::msg::DiagnosticArray a;
    a.header.stamp = node_->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    st.name = node_->get_fully_qualified_name();
    st.hardware_id = "rcdl";
    const auto state = node_->get_current_state().id();
    st.message = state != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE ? "inactive"
                 : frames                                                  ? "running"
                                                                           : "waiting for frames";
    auto kv = [&](const char* k, const std::string& v) {
      diagnostic_msgs::msg::KeyValue x;
      x.key = k;
      x.value = v;
      st.values.push_back(std::move(x));
    };
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", frames / s);
    kv("frames per second", b);
    std::snprintf(b, sizeof b, "%.2f", frames ? work / frames : 0.0);
    kv("ms a frame here", b);
    std::snprintf(b, sizeof b, "%.2f", frames ? latency / frames : 0.0);
    kv("ms from stamp to result", b);
    kv("frames without a copy", std::to_string(zc));
    kv("frames as plain images", std::to_string(plain));
    kv("frames missed", std::to_string(missed));
    a.status.push_back(std::move(st));
    diag_->publish(a);
  }

  ManagedNode* node_;
  const rcdl_transport::FrameSubscriber* sub_ = nullptr;
  double period_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::mutex mu_;
  std::uint64_t frames_ = 0;
  double work_ms_ = 0, latency_ms_ = 0;
  std::chrono::steady_clock::time_point t0_;
};

/// A node that runs a model on each frame it takes from `image`. The parameters every such
/// node has: model, model_input, npu_core, transport, report_period (and autostart). The model
/// is loaded at configure and let go of at cleanup; frames are taken while the node is active.
class ModelNode : public ManagedNode {
 protected:
  /// `kind`: what `model` must be, for the message when it is not set.
  ModelNode(const std::string& name, const rclcpp::NodeOptions& options, const std::string& kind,
            const std::string& model_input = "rgb888")
      : ManagedNode(name, options), stats_(this), kind_(kind) {
    declare_parameter<std::string>("model", "");
    declare_parameter<std::string>("model_input", model_input);
    declare_parameter<int>("npu_core", -1);
    declare_parameter<std::string>("transport", "auto");
  }

  /// At configure, the engine loaded: makes the task and the node's publishers.
  virtual void load() = 0;
  /// At cleanup: lets go of them (the engine goes after).
  virtual void unload() = 0;
  /// One frame: its results out. Let go of the frame as soon as the hardware is done with it.
  /// False: nothing went out (not counted).
  virtual bool process(rcdl_transport::FramePtr frame) = 0;

  rcdl::Engine& engine() { return *engine_; }
  const std::string& modelPath() const { return model_; }
  rcdl::PixelFormat format() { return modelInput(get_parameter("model_input").as_string()); }
  rcdl::Engine::Options engineOptions() {
    rcdl::Engine::Options o;
    o.core = npuCore(get_parameter("npu_core").as_int());
    return o;
  }

  Stats stats_;

 private:
  void onConfigure() override {
    model_ = get_parameter("model").as_string();
    if (model_.empty()) throw std::runtime_error(std::string(get_name()) + ": set the parameter `model` to " + kind_);
    transportMode(get_parameter("transport").as_string());  // (a wrong value fails here, not at activate)
    engine_ = std::make_unique<rcdl::Engine>(model_, engineOptions());
    load();
  }
  void onActivate() override {
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        *this, "image", rclcpp::QoS(2).reliable(), [this](rcdl_transport::FramePtr f) { onFrame(std::move(f)); },
        transportMode(get_parameter("transport").as_string()));
    stats_.watch(sub_.get());
  }
  void onDeactivate() override {
    stats_.watch(nullptr);
    sub_.reset();
  }
  void onCleanup() override {
    stats_.watch(nullptr);
    sub_.reset();
    unload();
    engine_.reset();
  }
  void onFrame(rcdl_transport::FramePtr frame) {
    onFastCores();
    const auto t0 = std::chrono::steady_clock::now();
    const auto stamp = frame->header.stamp;
    try {
      if (process(std::move(frame))) stats_.add(t0, stamp);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
    }
  }

  std::string kind_, model_;
  std::unique_ptr<rcdl::Engine> engine_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
};

}  // namespace rcdl_ros

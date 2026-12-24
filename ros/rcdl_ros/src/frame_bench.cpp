// SPDX-License-Identifier: Apache-2.0
//
// What one hop between two nodes costs, a frame passed by rcdl_transport
// against a plain sensor_msgs/Image.
//
//   frame_bench pub W H HZ N [plain]     frame_bench sub N [plain]     two processes
//   frame_bench intra W H HZ N [plain]                                 both nodes in one process
//
// The publisher stamps a frame just before publishing it; the subscriber
// reports now - stamp once it holds the frame and has read one byte of it.
// `plain` forces the image topic (pixels copied into the message), which is
// what any ROS 2 image publisher and subscriber pay.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "rcdl/rcdl.h"
#include "rcdl_transport/publisher.hpp"
#include "rcdl_transport/subscriber.hpp"
#include "rclcpp/rclcpp.hpp"

using namespace std::chrono_literals;
using rcdl_transport::FramePtr;

namespace {

rclcpp::QoS qos() { return rclcpp::QoS(5).reliable(); }
double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

struct Pub : rclcpp::Node {
  Pub(int w, int h, double hz, int n, bool plain, const rclcpp::NodeOptions& o) : Node("frame_bench_pub", o), n_(n) {
    rcdl_transport::FramePublisher::Options po;
    po.max_held = 4;
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(this, "image", qos(), po);
    (void)plain;
    view_.width = w;
    view_.height = h;
    view_.format = rcdl::PixelFormat::BGR888;
    for (int i = 0; i < 8; ++i) {  // a camera's ring of buffers
      pool_.push_back(std::make_shared<rcdl::DmaBuf>(rcdl::DmaBuf::alloc(std::size_t(w) * h * 3)));
      pool_.back()->syncStart(false, true);
      std::memset(pool_.back()->data(), 100 + i, pool_.back()->size());
      pool_.back()->syncEnd(false, true);
    }
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / hz), [this] { tick(); });
  }
  void tick() {
    if (sent_ >= n_ + 30) {
      rclcpp::shutdown();
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std_msgs::msg::Header hd;
    hd.frame_id = "bench";
    hd.stamp = now();
    pub_->publish(rcdl_transport::makeFrame(hd, pool_[size_t(sent_) % pool_.size()], view_));
    ms_ += msSince(t0);
    if (++sent_ == n_) {
      std::printf("publisher: publish() %.3f ms a frame; %zu frame(s) held for other processes\n", ms_ / n_, pub_->held());
      std::fflush(stdout);
    }
  }
  int n_, sent_ = 0;
  double ms_ = 0;
  rcdl::ImageView view_;
  std::vector<std::shared_ptr<rcdl::DmaBuf>> pool_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

struct Sub : rclcpp::Node {
  Sub(int n, bool plain, const rclcpp::NodeOptions& o) : Node("frame_bench_sub", o), n_(n) {
    sub_ = std::make_unique<rcdl_transport::FrameSubscriber>(
        this, "image", qos(), [this](FramePtr f) { got(std::move(f)); },
        plain ? rcdl_transport::FrameSubscriber::Mode::kPlain : rcdl_transport::FrameSubscriber::Mode::kAuto);
    idle_ = create_wall_timer(500ms, [this] {
      if (count_ && now().seconds() - last_ > 2.0) report();
    });
  }
  void got(FramePtr f) {
    // The hop ends here: this node holds the frame, and a hardware unit (RGA, the NPU, an
    // encoder) could take its descriptor as it is.
    const double ms = (now() - rclcpp::Time(f->header.stamp)).seconds() * 1e3;
    const auto t0 = std::chrono::steady_clock::now();
    volatile std::uint8_t x;
    {
      rcdl_transport::Mapped m(f);  // (a consumer on the CPU instead: map it and read from it)
      x = m.data()[m.size() / 2];
    }
    (void)x;
    if (++count_ > 10) lat_.push_back(ms), map_ms_ += msSince(t0);
    if (first_ == 0) first_ = now().seconds();
    last_ = now().seconds();
    if (int(lat_.size()) == n_) report();
  }
  void report() {
    if (lat_.empty()) {
      std::printf("subscriber: %d frames only\n", count_);
    } else {
      std::sort(lat_.begin(), lat_.end());
      std::printf("subscriber: %zu frames (%llu without a copy, %llu as plain images, %llu missed), latency median %.3f ms, "
                  "p90 %.3f, max %.3f; %.1f frames/s; mapping one for the CPU %.3f ms\n",
                  lat_.size(), static_cast<unsigned long long>(sub_->zeroCopyFrames()),
                  static_cast<unsigned long long>(sub_->plainFrames()), static_cast<unsigned long long>(sub_->missedFrames()),
                  lat_[lat_.size() / 2], lat_[lat_.size() * 9 / 10], lat_.back(), (count_ - 1) / (last_ - first_),
                  map_ms_ / lat_.size());
    }
    std::fflush(stdout);
    rclcpp::shutdown();
  }
  int n_, count_ = 0;
  double first_ = 0, last_ = 0, map_ms_ = 0;
  std::vector<double> lat_;
  std::unique_ptr<rcdl_transport::FrameSubscriber> sub_;
  rclcpp::TimerBase::SharedPtr idle_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  const std::vector<std::string> a = rclcpp::remove_ros_arguments(argc, argv);
  const std::string mode = a.size() > 1 ? a[1] : "";
  const bool plain = !a.empty() && a.back() == "plain";
  try {
    if (mode == "pub" && a.size() >= 6) {
      rclcpp::spin(std::make_shared<Pub>(std::stoi(a[2]), std::stoi(a[3]), std::stod(a[4]), std::stoi(a[5]), plain,
                                         rclcpp::NodeOptions()));
    } else if (mode == "sub" && a.size() >= 3) {
      rclcpp::spin(std::make_shared<Sub>(std::stoi(a[2]), plain, rclcpp::NodeOptions()));
    } else if (mode == "intra" && a.size() >= 6) {
      auto s = std::make_shared<Sub>(std::stoi(a[5]), plain, rclcpp::NodeOptions());
      auto p = std::make_shared<Pub>(std::stoi(a[2]), std::stoi(a[3]), std::stod(a[4]), std::stoi(a[5]), plain,
                                     rclcpp::NodeOptions());
      rclcpp::executors::MultiThreadedExecutor ex;
      ex.add_node(s);
      ex.add_node(p);
      ex.spin();
    } else {
      std::fprintf(stderr, "usage: frame_bench pub W H HZ N | sub N [plain] | intra W H HZ N [plain]\n");
      return 2;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "frame_bench: %s\n", e.what());
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}

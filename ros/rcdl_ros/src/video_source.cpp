// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::VideoSource: a video elementary stream (a .h264 / .h265 file),
// decoded by the board's hardware decoder, as frames on `image`. The frames
// are the decoder's own NV12 buffers: nothing is copied.
//
// Parameters:
//   path (string)        the stream's file (Annex-B H.264 / H.265, or what the extension says)
//   codec (string, "")   h264 | h265 | vp9 | av1 | mjpeg; empty: by the file's extension
//   fps (double, 30.0)   frames a second to publish at; 0: as fast as they decode
//   loop (bool, true)    start over at the end of the file
//   frame_id (string, "camera")
//   max_held (int, 4)    frames one subscriber in another process may hold at once
//   wait_for_subscribers (bool, true)  decode only while somebody listens
//   exit_at_end (bool, false)          with loop off: shut the process down after the last frame
//   autostart (bool, true)             false: wait for a lifecycle manager (each activation plays from the start)
#include <sched.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include "node.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/publisher.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

class VideoSource : public ManagedNode {
 public:
  explicit VideoSource(const rclcpp::NodeOptions& options) : ManagedNode("video_source", options) {
    declare_parameter<std::string>("path", "");
    declare_parameter<std::string>("codec", "");
    declare_parameter<double>("fps", 30.0);
    declare_parameter<bool>("loop", true);
    declare_parameter<std::string>("frame_id", "camera");
    declare_parameter<bool>("wait_for_subscribers", true);
    declare_parameter<bool>("exit_at_end", false);
    declare_parameter<int>("max_held", 4);
    start();
  }
  ~VideoSource() override { stopThread(); }

 private:
  void onConfigure() override {
    path_ = get_parameter("path").as_string();
    const std::string codec = get_parameter("codec").as_string();
    fps_ = get_parameter("fps").as_double();
    loop_ = get_parameter("loop").as_bool();
    frame_id_ = get_parameter("frame_id").as_string();
    wait_ = get_parameter("wait_for_subscribers").as_bool();
    exit_ = get_parameter("exit_at_end").as_bool();
    rcdl_transport::FramePublisher::Options po;
    po.max_held = std::size_t(std::max<int64_t>(1, get_parameter("max_held").as_int()));
    if (path_.empty()) throw std::runtime_error("video_source: set the parameter `path` to a video stream file");
    cfg_ = rcdl::VideoDecConfig();
    if (!codec.empty()) {
      if (!rcdl::codecFromExtension("x." + codec, &cfg_.codec))
        throw std::runtime_error("video_source: unknown codec " + codec);
    } else if (!rcdl::codecFromExtension(path_, &cfg_.codec)) {
      throw std::runtime_error("video_source: cannot tell the codec from " + path_ + ": set `codec`");
    }
    if (std::FILE* fp = std::fopen(path_.c_str(), "rb")) {
      std::fclose(fp);
    } else {
      throw std::runtime_error("video_source: cannot open " + path_);
    }
    // Buffers beyond what the decoder needs: those the subscribers hold while it goes on.
    cfg_.extra_buffers = int(po.max_held) * 2 + 4;
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(*this, "image", rclcpp::QoS(4).reliable(), po);
  }
  // Playing starts at the beginning of the file at each activation.
  void onActivate() override {
    stop_ = false;
    thread_ = std::thread([this] { run(); });
  }
  void onDeactivate() override { stopThread(); }
  void onCleanup() override {
    stopThread();
    pub_.reset();
  }
  void stopThread() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
  }

  void run() {
    // In a container, this thread starts from whichever thread loaded the component, and takes
    // its CPU affinity: a node that runs a model there pins itself to the big cores for the NPU's
    // sake. Decoding is not that node's work: every core is this thread's.
    cpu_set_t all;
    CPU_ZERO(&all);
    for (int i = 0; i < CPU_SETSIZE; ++i) CPU_SET(i, &all);
    sched_setaffinity(0, sizeof all, &all);
    try {
      do {
        play();
      } while (loop_ && !stop_ && rclcpp::ok());
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
    RCLCPP_INFO(get_logger(), "%llu frames published", static_cast<unsigned long long>(count_));
    if (exit_ && !stop_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));  // (the last frames reach their subscribers)
      rclcpp::shutdown();
    }
  }
  void play() {
    std::FILE* fp = std::fopen(path_.c_str(), "rb");
    if (!fp) throw std::runtime_error("video_source: cannot open " + path_);
    rcdl::VideoDecoder dec(cfg_);
    std::vector<std::uint8_t> buf(256 * 1024);
    std::size_t len = 0, fed = 0, pass = 0;
    bool eof = false;
    // A byte stream (H.264 / H.265 start codes, MJPEG) plays on in the same decoder when it loops:
    // the file starts again with its parameter sets and a key frame. (Closing the decoder at each
    // end waits for every frame out to come back first: a short file would pause at each loop.)
    const bool seamless = loop_ && (cfg_.codec == rcdl::VideoCodec::H264 || cfg_.codec == rcdl::VideoCodec::H265 ||
                                    cfg_.codec == rcdl::VideoCodec::MJPEG);
    int stall = 0;
    auto next = std::chrono::steady_clock::now();
    while (!stop_ && rclcpp::ok()) {
      if (wait_ && pub_->subscribers() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        next = std::chrono::steady_clock::now();
        continue;
      }
      rcdl::VideoFrame frame;
      bool have = dec.receive(frame, 0);
      if (!have) {
        if (fed < len) {
          if (dec.feed(buf.data() + fed, len - fed, 0, 20)) {
            fed = len;
            stall = 0;
          } else if (!(have = dec.receive(frame, 5)) && ++stall > 2000) {
            // (no buffer comes free: every one is held by a subscriber, or the stream is broken)
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "the decoder waits for a free buffer");
            stall = 0;
          }
        } else if (!eof) {
          len = std::fread(buf.data(), 1, buf.size(), fp);
          fed = 0;
          pass += len;
          if (len == 0 && seamless && pass > 0 && !stop_) {
            std::rewind(fp);
            pass = 0;
          } else if (len == 0) {
            eof = true;
            dec.feedEndOfStream();
          }
        } else if (!(have = dec.receive(frame, 20)) && dec.endOfStream()) {
          break;
        }
      }
      if (!have) continue;
      if (fps_ > 0) {
        std::this_thread::sleep_until(next);
        next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / fps_));
        const auto now = std::chrono::steady_clock::now();
        if (next < now) next = now;  // (behind: do not burst to catch up)
      }
      std_msgs::msg::Header hd;
      hd.stamp = this->now();
      hd.frame_id = frame_id_;
      pub_->publish(counted(hd, std::move(frame)));
      ++count_;
    }
    std::fclose(fp);
    // The decoder goes next, and with it the buffers its frames are in: not while somebody
    // still holds one. Subscribers give a frame back within a frame's time or so; what the
    // publisher keeps for one that does not (it is shutting down too, or stuck) is let go.
    if (!drained(stop_ || !rclcpp::ok() ? 300 : 1000)) {
      pub_->forget();
      drained(300);
    }
  }

  // A decoder's frame as a published frame, counted until its last holder lets go of it.
  struct Out {
    std::mutex mu;
    std::condition_variable cv;
    int frames = 0;
  };
  rcdl_transport::FramePtr counted(const std_msgs::msg::Header& hd, rcdl::VideoFrame&& frame) {
    auto f = std::make_shared<rcdl_transport::Frame>();
    f->header = hd;
    f->view = frame.view();
    f->view.data = nullptr;
    std::shared_ptr<Out> out = out_;
    {
      std::lock_guard<std::mutex> g(out->mu);
      ++out->frames;
    }
    f->owner = std::shared_ptr<rcdl::VideoFrame>(new rcdl::VideoFrame(std::move(frame)), [out](rcdl::VideoFrame* p) {
      delete p;
      {
        std::lock_guard<std::mutex> g(out->mu);
        --out->frames;
      }
      out->cv.notify_all();
    });
    return f;
  }
  bool drained(int wait_ms) {
    std::unique_lock<std::mutex> g(out_->mu);
    return out_->cv.wait_for(g, std::chrono::milliseconds(wait_ms), [this] { return out_->frames == 0; });
  }
  std::shared_ptr<Out> out_ = std::make_shared<Out>();

  std::string path_, frame_id_;
  double fps_ = 30.0;
  bool loop_ = true, wait_ = true, exit_ = false;
  rcdl::VideoDecConfig cfg_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  std::atomic<bool> stop_{false};
  std::uint64_t count_ = 0;
  std::thread thread_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::VideoSource)

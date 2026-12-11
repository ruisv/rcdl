// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::Camera: a V4L2 camera (USB, MIPI through the ISP, HDMI input) as
// frames on `image`.
//
// The camera's own capture buffers are the frames: each is exported as a
// dma-buf (VIDIOC_EXPBUF) and handed to the subscribers, and goes back to the
// driver when the last of them lets go of it. Nothing is copied for NV12,
// NV21, BGR, RGB and grey. MJPEG (what most USB cameras give at 1080p) is
// decoded by the board's JPEG decoder into a dma-buf; YUYV is converted to
// NV12 by the CPU (one copy).
//
// Parameters:
//   device (string, "/dev/video0")
//   width (int, 1280)  height (int, 720)   what to ask for; the driver may choose another size (logged)
//   format (string, "auto")  nv12 | nv21 | bgr24 | rgb24 | grey | mjpeg | yuyv; auto: the first the
//                            camera offers, in that order
//   fps (double, 30.0)       asked of the driver; 0: leave its own
//   buffers (int, 6)         capture buffers
//   frame_id (string, "camera")
//   max_held (int, 2)        frames one subscriber in another process may hold at once
//   wait_for_subscribers (bool, true)  capture only while somebody listens
//   autostart (bool, true)   false: wait for a lifecycle manager (configure opens the device,
//                            activate captures, deactivate stops, cleanup closes it)
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "node.hpp"
#include "rcdl/rcdl.h"
#include "rcdl_transport/pool.hpp"
#include "rcdl_transport/publisher.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace rcdl_ros {

namespace {

int xioctl(int fd, unsigned long req, void* arg) {
  int r;
  do r = ::ioctl(fd, req, arg);
  while (r < 0 && errno == EINTR);
  return r;
}

std::string fourcc(std::uint32_t f) {
  char s[5] = {char(f & 0xff), char((f >> 8) & 0xff), char((f >> 16) & 0xff), char((f >> 24) & 0xff), 0};
  return s;
}

struct Wanted {
  const char* name;
  std::uint32_t pixfmt;
  rcdl::PixelFormat format;  // Unknown: converted (MJPEG, YUYV)
};
const Wanted kFormats[] = {
    {"nv12", V4L2_PIX_FMT_NV12, rcdl::PixelFormat::NV12},     {"nv21", V4L2_PIX_FMT_NV21, rcdl::PixelFormat::NV21},
    {"bgr24", V4L2_PIX_FMT_BGR24, rcdl::PixelFormat::BGR888}, {"rgb24", V4L2_PIX_FMT_RGB24, rcdl::PixelFormat::RGB888},
    {"grey", V4L2_PIX_FMT_GREY, rcdl::PixelFormat::GRAY8},     {"mjpeg", V4L2_PIX_FMT_MJPEG, rcdl::PixelFormat::Unknown},
    {"yuyv", V4L2_PIX_FMT_YUYV, rcdl::PixelFormat::Unknown},
};

// The open device: shared by the node and by every frame still out, so that a
// frame let go of late still finds it (and the descriptor stays open).
struct Device {
  int fd = -1;
  std::uint32_t type = 0;
  bool mplane = false;
  std::mutex mu;
  bool streaming = false;
  struct Buffer {
    void* map = nullptr;
    std::size_t length = 0;
    std::shared_ptr<rcdl::DmaBuf> dmabuf;  // null: the driver cannot export it
  };
  std::vector<Buffer> buffers;
  ~Device() {
    for (auto& b : buffers)
      if (b.map) ::munmap(b.map, b.length);
    if (fd >= 0) ::close(fd);
  }
  void queue(std::uint32_t index) {
    std::lock_guard<std::mutex> g(mu);
    if (!streaming) return;
    v4l2_buffer b{};
    v4l2_plane planes[VIDEO_MAX_PLANES]{};
    b.type = type;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = index;
    if (mplane) {
      b.m.planes = planes;
      b.length = 1;
    }
    xioctl(fd, VIDIOC_QBUF, &b);
  }
};

}  // namespace

class Camera : public ManagedNode {
 public:
  explicit Camera(const rclcpp::NodeOptions& options) : ManagedNode("camera", options) {
    declare_parameter<std::string>("device", "/dev/video0");
    declare_parameter<int>("width", 1280);
    declare_parameter<int>("height", 720);
    declare_parameter<std::string>("format", "auto");
    declare_parameter<double>("fps", 30.0);
    declare_parameter<int>("buffers", 6);
    declare_parameter<std::string>("frame_id", "camera");
    declare_parameter<bool>("wait_for_subscribers", true);
    declare_parameter<int>("max_held", 2);
    start();
  }
  ~Camera() override { stopCapture(); }

 private:
  // configure: the device opened, its format set, its buffers made; activate: capture
  // (from the first subscriber on); deactivate: the stream stopped; cleanup: the device closed.
  void onConfigure() override {
    path_ = get_parameter("device").as_string();
    width_ = int(get_parameter("width").as_int());
    height_ = int(get_parameter("height").as_int());
    format_ = get_parameter("format").as_string();
    fps_ = get_parameter("fps").as_double();
    nbuf_ = int(std::max<int64_t>(2, get_parameter("buffers").as_int()));
    frame_id_ = get_parameter("frame_id").as_string();
    wait_ = get_parameter("wait_for_subscribers").as_bool();
    rcdl_transport::FramePublisher::Options po;
    po.max_held = std::size_t(std::max<int64_t>(1, get_parameter("max_held").as_int()));
    pixel_ = rcdl::PixelFormat::Unknown;
    open();
    pub_ = std::make_unique<rcdl_transport::FramePublisher>(*this, "image", rclcpp::QoS(4).reliable(), po);
  }
  void onActivate() override {
    stop_ = false;
    thread_ = std::thread([this] { run(); });
  }
  void onDeactivate() override { stopCapture(); }
  void onCleanup() override {
    stopCapture();
    pub_.reset();
    jpeg_.reset();
    pool_.reset();
    dev_.reset();  // (closed when the last frame out lets go of it too)
  }
  void stopCapture() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    if (dev_) {
      if (pub_) pub_->forget();
      std::lock_guard<std::mutex> g(dev_->mu);
      if (dev_->streaming) {
        dev_->streaming = false;
        std::uint32_t type = dev_->type;
        xioctl(dev_->fd, VIDIOC_STREAMOFF, &type);
      }
    }
  }

  void fail(const std::string& what) { throw std::runtime_error("camera " + path_ + ": " + what + ": " + std::strerror(errno)); }

  void open() {
    dev_ = std::make_shared<Device>();
    dev_->fd = ::open(path_.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (dev_->fd < 0) fail("cannot open");
    v4l2_capability cap{};
    if (xioctl(dev_->fd, VIDIOC_QUERYCAP, &cap) < 0) fail("not a V4L2 device");
    const std::uint32_t caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
    if (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE) {
      dev_->mplane = true;
      dev_->type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    } else if (caps & V4L2_CAP_VIDEO_CAPTURE) {
      dev_->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    } else {
      throw std::runtime_error("camera " + path_ + ": not a capture device");
    }
    if (!(caps & V4L2_CAP_STREAMING)) throw std::runtime_error("camera " + path_ + ": no streaming I/O");

    // The format: the one asked for, or the first of ours the camera offers.
    std::vector<std::uint32_t> offered;
    v4l2_fmtdesc d{};
    d.type = dev_->type;
    for (; xioctl(dev_->fd, VIDIOC_ENUM_FMT, &d) == 0; ++d.index) offered.push_back(d.pixelformat);
    const Wanted* pick = nullptr;
    for (const Wanted& w : kFormats) {
      const bool there = std::find(offered.begin(), offered.end(), w.pixfmt) != offered.end();
      if (format_ == w.name) {
        if (!there) RCLCPP_WARN(get_logger(), "%s does not list %s; asking for it anyway", path_.c_str(), w.name);
        pick = &w;
        break;
      }
      if (format_ == "auto" && there && !pick) pick = &w;
    }
    if (!pick) {
      std::string list;
      for (auto f : offered) list += " " + fourcc(f);
      throw std::runtime_error("camera " + path_ + ": no usable format (" + format_ + "); it offers" + list);
    }
    v4l2_format f{};
    f.type = dev_->type;
    if (dev_->mplane) {
      f.fmt.pix_mp.width = std::uint32_t(width_);
      f.fmt.pix_mp.height = std::uint32_t(height_);
      f.fmt.pix_mp.pixelformat = pick->pixfmt;
      f.fmt.pix_mp.field = V4L2_FIELD_NONE;
      f.fmt.pix_mp.num_planes = 1;
    } else {
      f.fmt.pix.width = std::uint32_t(width_);
      f.fmt.pix.height = std::uint32_t(height_);
      f.fmt.pix.pixelformat = pick->pixfmt;
      f.fmt.pix.field = V4L2_FIELD_NONE;
    }
    if (xioctl(dev_->fd, VIDIOC_S_FMT, &f) < 0) fail("setting the format");
    if (dev_->mplane) {
      if (f.fmt.pix_mp.num_planes != 1)
        throw std::runtime_error("camera " + path_ + ": " + fourcc(f.fmt.pix_mp.pixelformat) +
                                 " comes in several planes; ask for another format");
      width_ = int(f.fmt.pix_mp.width);
      height_ = int(f.fmt.pix_mp.height);
      pixfmt_ = f.fmt.pix_mp.pixelformat;
      bpl_ = int(f.fmt.pix_mp.plane_fmt[0].bytesperline);
    } else {
      width_ = int(f.fmt.pix.width);
      height_ = int(f.fmt.pix.height);
      pixfmt_ = f.fmt.pix.pixelformat;
      bpl_ = int(f.fmt.pix.bytesperline);
    }
    {
      // What the driver says of a YUV format's levels and matrix; its DEFAULTs resolved the
      // kernel's way (limited range unless the colour space is JPEG's; BT.709 for Rec. 709).
      const std::uint32_t cs = dev_->mplane ? f.fmt.pix_mp.colorspace : f.fmt.pix.colorspace;
      std::uint32_t q = dev_->mplane ? f.fmt.pix_mp.quantization : f.fmt.pix.quantization;
      std::uint32_t enc = dev_->mplane ? f.fmt.pix_mp.ycbcr_enc : f.fmt.pix.ycbcr_enc;
      if (q == V4L2_QUANTIZATION_DEFAULT) q = V4L2_MAP_QUANTIZATION_DEFAULT(false, cs, enc);
      if (enc == V4L2_YCBCR_ENC_DEFAULT) enc = V4L2_MAP_YCBCR_ENC_DEFAULT(cs);
      yuv_range_ = cs == V4L2_COLORSPACE_DEFAULT && q == V4L2_QUANTIZATION_LIM_RANGE ? rcdl::YuvRange::kAuto
                   : q == V4L2_QUANTIZATION_FULL_RANGE                               ? rcdl::YuvRange::kAsIs
                                                                                     : rcdl::YuvRange::kStudioToFull;
      yuv_matrix_ = enc == V4L2_YCBCR_ENC_709 ? rcdl::YuvMatrix::kBt709
                    : cs == V4L2_COLORSPACE_DEFAULT ? rcdl::YuvMatrix::kAuto
                                                    : rcdl::YuvMatrix::kBt601;
    }
    for (const Wanted& w : kFormats)
      if (w.pixfmt == pixfmt_) pixel_ = w.format;
    if (pixfmt_ != V4L2_PIX_FMT_MJPEG && pixfmt_ != V4L2_PIX_FMT_YUYV && pixel_ == rcdl::PixelFormat::Unknown)
      throw std::runtime_error("camera " + path_ + ": the driver chose " + fourcc(pixfmt_) + ", which is not usable here");
    if (fps_ > 0) {
      v4l2_streamparm p{};
      p.type = dev_->type;
      p.parm.capture.timeperframe.numerator = 1000;
      p.parm.capture.timeperframe.denominator = std::uint32_t(fps_ * 1000 + 0.5);
      xioctl(dev_->fd, VIDIOC_S_PARM, &p);  // (not every driver lets you: it keeps its own then)
    }

    v4l2_requestbuffers rb{};
    rb.count = std::uint32_t(nbuf_);
    rb.type = dev_->type;
    rb.memory = V4L2_MEMORY_MMAP;
    if (xioctl(dev_->fd, VIDIOC_REQBUFS, &rb) < 0 || rb.count < 2) fail("allocating capture buffers");
    int exported = 0;
    dev_->buffers.resize(rb.count);
    for (std::uint32_t i = 0; i < rb.count; ++i) {
      v4l2_buffer b{};
      v4l2_plane planes[VIDEO_MAX_PLANES]{};
      b.type = dev_->type;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (dev_->mplane) {
        b.m.planes = planes;
        b.length = 1;
      }
      if (xioctl(dev_->fd, VIDIOC_QUERYBUF, &b) < 0) fail("querying a capture buffer");
      auto& buf = dev_->buffers[i];
      buf.length = dev_->mplane ? planes[0].length : b.length;
      const off_t offset = off_t(dev_->mplane ? planes[0].m.mem_offset : b.m.offset);
      buf.map = ::mmap(nullptr, buf.length, PROT_READ, MAP_SHARED, dev_->fd, offset);
      if (buf.map == MAP_FAILED) {
        buf.map = nullptr;
        fail("mapping a capture buffer");
      }
      v4l2_exportbuffer e{};
      e.type = dev_->type;
      e.index = i;
      e.plane = 0;
      e.flags = O_RDONLY | O_CLOEXEC;
      if (xioctl(dev_->fd, VIDIOC_EXPBUF, &e) == 0) {
        buf.dmabuf = std::make_shared<rcdl::DmaBuf>(rcdl::DmaBuf::fromFd(e.fd, buf.length));
        ::close(e.fd);  // (fromFd keeps a duplicate)
        ++exported;
      }
    }
    zero_copy_ = pixel_ != rcdl::PixelFormat::Unknown && exported == int(rb.count);
    RCLCPP_INFO(get_logger(), "%s (%s): %dx%d %s, %u buffers; %s", path_.c_str(), reinterpret_cast<const char*>(cap.card),
                width_, height_, fourcc(pixfmt_).c_str(), rb.count,
                zero_copy_                          ? "the capture buffers are the frames (no copy)"
                : pixfmt_ == V4L2_PIX_FMT_MJPEG ? "decoded by the JPEG decoder into a dma-buf"
                                                    : "copied into a dma-buf per frame");
  }

  void startStream() {
    for (std::uint32_t i = 0; i < dev_->buffers.size(); ++i) {
      v4l2_buffer b{};
      v4l2_plane planes[VIDEO_MAX_PLANES]{};
      b.type = dev_->type;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (dev_->mplane) {
        b.m.planes = planes;
        b.length = 1;
      }
      if (xioctl(dev_->fd, VIDIOC_QBUF, &b) < 0) fail("queueing a capture buffer");
    }
    std::uint32_t type = dev_->type;
    if (xioctl(dev_->fd, VIDIOC_STREAMON, &type) < 0) fail("starting the stream");
    std::lock_guard<std::mutex> g(dev_->mu);
    dev_->streaming = true;
  }

  void run() {
    cpu_set_t all;  // (see video_source.cpp: capture is not a model node's work)
    CPU_ZERO(&all);
    for (int i = 0; i < CPU_SETSIZE; ++i) CPU_SET(i, &all);
    sched_setaffinity(0, sizeof all, &all);
    try {
      bool started = false;
      while (!stop_ && rclcpp::ok()) {
        if (wait_ && pub_->subscribers() == 0 && !started) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          continue;
        }
        if (!started) {
          startStream();
          started = true;
        }
        pollfd p{dev_->fd, POLLIN, 0};
        const int r = ::poll(&p, 1, 200);
        if (r < 0 && errno != EINTR) fail("waiting for a frame");
        if (r <= 0) continue;
        v4l2_buffer b{};
        v4l2_plane planes[VIDEO_MAX_PLANES]{};
        b.type = dev_->type;
        b.memory = V4L2_MEMORY_MMAP;
        if (dev_->mplane) {
          b.m.planes = planes;
          b.length = 1;
        }
        if (xioctl(dev_->fd, VIDIOC_DQBUF, &b) < 0) {
          if (errno == EAGAIN) continue;
          fail("taking a frame");
        }
        const std::size_t used = dev_->mplane ? planes[0].bytesused : b.bytesused;
        if (b.flags & V4L2_BUF_FLAG_ERROR || (wait_ && pub_->subscribers() == 0)) {
          dev_->queue(b.index);
          continue;
        }
        publish(b, used);
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
    RCLCPP_INFO(get_logger(), "%llu frames published", static_cast<unsigned long long>(count_));
  }

  void publish(const v4l2_buffer& b, std::size_t used) {
    // The capture time, on the ROS clock: the driver stamps on the monotonic clock.
    timespec mono{};
    clock_gettime(CLOCK_MONOTONIC, &mono);
    const double age = double(mono.tv_sec - b.timestamp.tv_sec) + (mono.tv_nsec / 1e3 - double(b.timestamp.tv_usec)) / 1e6;
    std_msgs::msg::Header hd;
    hd.stamp = (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) && age >= 0 && age < 1.0
                   ? this->now() - rclcpp::Duration::from_seconds(age)
                   : this->now();
    hd.frame_id = frame_id_;
    const std::uint32_t index = b.index;
    auto& buf = dev_->buffers[index];
    rcdl_transport::FramePtr frame;
    try {
      if (zero_copy_) {
        rcdl::ImageView v;
        v.width = width_;
        v.height = height_;
        v.format = pixel_;
        const int bpp = rcdl::bytesPerPixel(pixel_);
        v.wstride = bpp > 0 ? bpl_ / bpp : bpl_;
        v.hstride = height_;
        v.size = buf.length;
        v.yuv_range = yuv_range_;
        v.yuv_matrix = yuv_matrix_;
        // The frame keeps the device and the buffer; letting go of it gives the buffer back to the driver.
        std::shared_ptr<Device> dev = dev_;
        auto keep = std::shared_ptr<rcdl::DmaBuf>(buf.dmabuf.get(), [dev, index, hold = buf.dmabuf](rcdl::DmaBuf*) {
          dev->queue(index);
        });
        frame = rcdl_transport::makeFrame(hd, std::move(keep), v);
      } else if (pixfmt_ == V4L2_PIX_FMT_MJPEG) {
        if (!jpeg_) jpeg_ = std::make_unique<rcdl::JpegDecoder>(rcdl::PixelFormat::NV12);
        rcdl::VideoFrame out;
        const bool ok = jpeg_->decode(static_cast<const std::uint8_t*>(buf.map), used, out);
        dev_->queue(index);
        if (!ok) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "a JPEG frame did not decode");
          return;
        }
        frame = rcdl_transport::makeFrame(hd, std::move(out));
      } else {
        frame = copied(hd, buf, index);
        if (!frame) return;
      }
    } catch (...) {
      dev_->queue(index);
      throw;
    }
    pub_->publish(frame);
    ++count_;
  }

  // A frame the hardware cannot take as it is (YUYV), or one that could not be exported: into a buffer of ours.
  rcdl_transport::FramePtr copied(const std_msgs::msg::Header& hd, const Device::Buffer& buf, std::uint32_t index) {
    const bool yuyv = pixfmt_ == V4L2_PIX_FMT_YUYV;
    const rcdl::PixelFormat out = yuyv ? rcdl::PixelFormat::NV12 : pixel_;
    if (!pool_) pool_ = rcdl_transport::FramePool::create(width_, height_, out, 8);
    std::shared_ptr<rcdl::Image> img = pool_->acquire();
    if (!img) {
      dev_->queue(index);
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "every output buffer is held by a subscriber: frames skipped");
      return nullptr;
    }
    const rcdl::ImageView dst = img->view();
    const auto* src = static_cast<const std::uint8_t*>(buf.map);
    const std::size_t dpitch = std::size_t(rcdl::isPlanarYuv(out) ? dst.wstride : dst.wstride * rcdl::bytesPerPixel(out));
    std::uint8_t* const d0 = dst.bytePtr();
    img->syncStart(false, true);
    if (yuyv) {
      // Y Cb Y Cr -> a Y plane and an interleaved CbCr plane at half height (row pairs averaged).
      std::uint8_t* uv = d0 + dpitch * std::size_t(dst.hstride);
      for (int r = 0; r < height_; ++r) {
        const std::uint8_t* s = src + std::size_t(r) * std::size_t(bpl_);
        std::uint8_t* yr = d0 + std::size_t(r) * dpitch;
        for (int x = 0; x < width_; ++x) yr[x] = s[2 * x];
        if (r % 2) continue;
        const std::uint8_t* s2 = r + 1 < height_ ? s + bpl_ : s;
        std::uint8_t* c = uv + std::size_t(r / 2) * dpitch;
        for (int x = 0; x + 1 < width_; x += 2) {
          c[x] = std::uint8_t((s[2 * x + 1] + s2[2 * x + 1] + 1) / 2);
          c[x + 1] = std::uint8_t((s[2 * x + 3] + s2[2 * x + 3] + 1) / 2);
        }
      }
    } else {
      // The same format, row by row (the strides may differ): the luma or packed rows, then any chroma rows.
      const std::size_t row = rcdl::isPlanarYuv(out) ? std::size_t(width_) : std::size_t(width_ * rcdl::bytesPerPixel(out));
      for (int r = 0; r < height_; ++r)
        std::memcpy(d0 + std::size_t(r) * dpitch, src + std::size_t(r) * std::size_t(bpl_), row);
      if (rcdl::isPlanarYuv(out))
        for (int r = 0; r < height_ / 2; ++r)
          std::memcpy(d0 + (std::size_t(dst.hstride) + std::size_t(r)) * dpitch,
                      src + (std::size_t(height_) + std::size_t(r)) * std::size_t(bpl_), row);
    }
    img->syncEnd(false, true);
    dev_->queue(index);
    return rcdl_transport::FramePool::frame(hd, std::move(img), rcdl::YuvColorSpace(yuv_range_, yuv_matrix_));
  }

  std::string path_, format_, frame_id_;
  int width_ = 1280, height_ = 720, nbuf_ = 6, bpl_ = 0;
  double fps_ = 30.0;
  bool wait_ = true, zero_copy_ = false;
  std::uint32_t pixfmt_ = 0;
  rcdl::PixelFormat pixel_ = rcdl::PixelFormat::Unknown;  // the frames' (Unknown: converted)
  rcdl::YuvRange yuv_range_ = rcdl::YuvRange::kAuto;      // (what the driver says of them)
  rcdl::YuvMatrix yuv_matrix_ = rcdl::YuvMatrix::kAuto;
  std::shared_ptr<Device> dev_;
  std::unique_ptr<rcdl::JpegDecoder> jpeg_;
  std::shared_ptr<rcdl_transport::FramePool> pool_;
  std::unique_ptr<rcdl_transport::FramePublisher> pub_;
  std::atomic<bool> stop_{false};
  std::uint64_t count_ = 0;
  std::thread thread_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::Camera)

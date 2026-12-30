// SPDX-License-Identifier: Apache-2.0
#include "rcdl_transport/frame.hpp"

#include <linux/dma-buf.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace rcdl_transport {

FramePtr makeFrame(const std_msgs::msg::Header& header, rcdl::VideoFrame&& frame) {
  auto held = std::make_shared<rcdl::VideoFrame>(std::move(frame));
  auto f = std::make_shared<Frame>();
  f->header = header;
  f->view = held->view();
  f->view.data = nullptr;  // (the hardware path: map it when the CPU wants it, see Mapped)
  f->owner = std::move(held);
  return f;
}

FramePtr makeFrame(const std_msgs::msg::Header& header, std::shared_ptr<rcdl::DmaBuf> buffer, rcdl::ImageView view) {
  auto f = std::make_shared<Frame>();
  f->header = header;
  f->view = view;
  f->view.fd = buffer->fd();
  f->view.data = nullptr;
  if (!f->view.size) f->view.size = buffer->size();
  f->view.below4g = buffer->below4G();
  f->owner = std::move(buffer);
  return f;
}

FramePtr makeFrame(sensor_msgs::msg::Image::ConstSharedPtr image) {
  const rcdl::PixelFormat fmt = formatOf(image->encoding);
  if (fmt == rcdl::PixelFormat::Unknown || image->data.empty()) return nullptr;
  auto f = std::make_shared<Frame>();
  f->header = image->header;
  const int bpp = rcdl::bytesPerPixel(fmt);
  const int wstride = bpp > 0 ? int(image->step) / bpp : int(image->step);
  f->view = rcdl::hostView(const_cast<std::uint8_t*>(image->data.data()), int(image->width), int(image->height), fmt,
                           wstride, int(image->height));
  f->view.size = image->data.size();
  f->owner = std::const_pointer_cast<sensor_msgs::msg::Image>(image);
  return f;
}

Mapped::Mapped(FramePtr frame) : frame_(std::move(frame)) {
  const rcdl::ImageView& v = frame_->view;
  size_ = v.bytes();
  if (v.data) {
    data_ = v.bytePtr();
    return;
  }
  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, v.fd, 0);
  if (p == MAP_FAILED) throw std::runtime_error(std::string("rcdl_transport: mapping a frame: ") + std::strerror(errno));
  data_ = static_cast<const std::uint8_t*>(p);
  mapped_ = true;
  dma_buf_sync s{DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
  ::ioctl(v.fd, DMA_BUF_IOCTL_SYNC, &s);
}

Mapped::~Mapped() {
  if (!mapped_) return;
  dma_buf_sync s{DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
  ::ioctl(frame_->view.fd, DMA_BUF_IOCTL_SYNC, &s);
  ::munmap(const_cast<std::uint8_t*>(data_), size_);
}

std::string encodingOf(rcdl::PixelFormat f) {
  switch (f) {
    case rcdl::PixelFormat::BGR888: return "bgr8";
    case rcdl::PixelFormat::RGB888: return "rgb8";
    case rcdl::PixelFormat::BGRA8888: return "bgra8";
    case rcdl::PixelFormat::RGBA8888: return "rgba8";
    case rcdl::PixelFormat::GRAY8: return "mono8";
    case rcdl::PixelFormat::NV12: return "nv12";
    case rcdl::PixelFormat::NV21: return "nv21";
    default: return "";
  }
}

rcdl::PixelFormat formatOf(const std::string& e) {
  if (e == "bgr8") return rcdl::PixelFormat::BGR888;
  if (e == "rgb8") return rcdl::PixelFormat::RGB888;
  if (e == "bgra8") return rcdl::PixelFormat::BGRA8888;
  if (e == "rgba8") return rcdl::PixelFormat::RGBA8888;
  if (e == "mono8") return rcdl::PixelFormat::GRAY8;
  if (e == "nv12") return rcdl::PixelFormat::NV12;
  if (e == "nv21") return rcdl::PixelFormat::NV21;
  return rcdl::PixelFormat::Unknown;
}

rcdl::PixelFormat formatFromName(const std::string& name) {
  for (rcdl::PixelFormat f : {rcdl::PixelFormat::RGB888, rcdl::PixelFormat::BGR888, rcdl::PixelFormat::RGBA8888,
                              rcdl::PixelFormat::BGRA8888, rcdl::PixelFormat::GRAY8, rcdl::PixelFormat::NV12,
                              rcdl::PixelFormat::NV21, rcdl::PixelFormat::YUV420P})
    if (::strcasecmp(name.c_str(), rcdl::formatName(f)) == 0) return f;
  return rcdl::PixelFormat::Unknown;
}

void toImage(const FramePtr& frame, sensor_msgs::msg::Image& out) {
  const rcdl::ImageView& v = frame->view;
  const std::string enc = encodingOf(v.format);
  if (enc.empty()) throw std::runtime_error(std::string("rcdl_transport: no image encoding for ") + rcdl::formatName(v.format));
  Mapped m(frame);
  out.header = frame->header;
  out.width = std::uint32_t(v.width);
  out.height = std::uint32_t(v.height);
  out.encoding = enc;
  out.is_bigendian = 0;
  const int bpp = rcdl::bytesPerPixel(v.format);
  const std::size_t row = std::size_t(v.width) * (bpp > 0 ? bpp : 1), src_row = v.rowBytes();
  out.step = std::uint32_t(row);
  const bool yuv = rcdl::isPlanarYuv(v.format);
  const std::size_t rows = yuv ? std::size_t(v.height) + std::size_t(v.height) / 2 : std::size_t(v.height);
  out.data.resize(row * rows);
  std::uint8_t* d = out.data.data();
  for (int y = 0; y < v.height; ++y) std::memcpy(d + std::size_t(y) * row, m.data() + std::size_t(y) * src_row, row);
  if (yuv) {  // the interleaved chroma plane, after the luma plane's stride rows
    const std::uint8_t* uv = m.data() + v.uvOffset();
    for (int y = 0; y < v.height / 2; ++y)
      std::memcpy(d + (std::size_t(v.height) + y) * row, uv + std::size_t(y) * src_row, row);
  }
}

const std::string& hostId() {
  static const std::string id = [] {
    std::string s;
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    std::getline(f, s);
    if (s.empty()) {
      char name[256] = {};
      ::gethostname(name, sizeof name - 1);
      s = name;
    }
    return s;
  }();
  return id;
}

}  // namespace rcdl_transport

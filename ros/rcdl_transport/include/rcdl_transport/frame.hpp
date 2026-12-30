// SPDX-License-Identifier: Apache-2.0
//
// A frame as RCDL's ROS 2 nodes pass it: where its pixels are (a dma-buf, or
// host memory for a frame that came as a plain sensor_msgs/Image), what they
// look like, and whatever keeps them alive.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "rcdl/core/dma_buf.h"
#include "rcdl/media/video_frame.h"
#include "rcdl/preproc/image.h"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/header.hpp"

namespace rcdl_transport {

struct Frame {
  std_msgs::msg::Header header;
  /// The pixels: `view.fd` is a dma-buf every hardware unit can take (RGA, the
  /// NPU, the video codecs) and `view.data` may be null; a frame from a plain
  /// image message has `view.data` and no fd.
  rcdl::ImageView view;
  /// Keeps the buffer (and, for a decoder's frame, keeps the decoder from
  /// writing the next picture into it). The view is valid while this lives.
  std::shared_ptr<void> owner;
};
using FramePtr = std::shared_ptr<const Frame>;

/// A decoder's frame, moved in.
FramePtr makeFrame(const std_msgs::msg::Header& header, rcdl::VideoFrame&& frame);
/// A buffer of your own: `view` describes what is in it (its fd is set here).
FramePtr makeFrame(const std_msgs::msg::Header& header, std::shared_ptr<rcdl::DmaBuf> buffer, rcdl::ImageView view);
/// A plain image message as a frame (host memory; the message is kept).
/// Encodings: bgr8, rgb8, bgra8, rgba8, mono8, nv12, nv21. Null for another.
FramePtr makeFrame(sensor_msgs::msg::Image::ConstSharedPtr image);

/// The frame's bytes for the CPU to read, for as long as this object lives: a
/// dma-buf is mapped (and its cache synchronised) on construction.
class Mapped {
 public:
  explicit Mapped(FramePtr frame);
  ~Mapped();
  Mapped(const Mapped&) = delete;
  Mapped& operator=(const Mapped&) = delete;
  const std::uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  FramePtr frame_;
  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
  bool mapped_ = false;
};

/// The frame as a plain image message: its pixels copied, rows packed.
/// NV12 / NV21 keep their layout (height rows of luma, then the chroma rows).
void toImage(const FramePtr& frame, sensor_msgs::msg::Image& out);

/// sensor_msgs' encoding name of an RCDL pixel format ("" when it has none), and back.
std::string encodingOf(rcdl::PixelFormat format);
rcdl::PixelFormat formatOf(const std::string& encoding);
/// RCDL's own name of a pixel format (rcdl::formatName), parsed; in any case.
rcdl::PixelFormat formatFromName(const std::string& name);

/// What tells this machine (this boot of it) from another.
const std::string& hostId();

}  // namespace rcdl_transport

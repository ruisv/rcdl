#pragma once

// Internal: pictures the VPU cannot decode, decoded by FFmpeg's libavcodec. NOT installed.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "rcdl/core/dma_buf.h"
#include "rcdl/media/video_codec.h"
#include "rcdl/media/video_frame.h"

namespace rcdl::detail {

/// The software decoder there is for `codec` ("libdav1d", "vp9" ...); "" when there is none, or
/// the build has no FFmpeg.
std::string softDecoderName(VideoCodec codec);

/// VP8, VP9 and AV1, one access unit per feed(). It decodes in the thread that feeds; the pictures
/// are copied into dma-bufs in the layout the VPU writes: NV12, or its packed 10 bit (NV15).
/// One thread may feed while another receives.
class SoftDecoder {
 public:
  /// `first_index`: the number of its first picture (VideoFrame::index()).
  SoftDecoder(const VideoDecConfig& cfg, std::uint64_t first_index);
  ~SoftDecoder();

  bool feed(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us, int timeout_ms);
  bool receive(VideoFrame& out, int timeout_ms);
  void endOfStream();
  void reset();

  int width() const;
  int height() const;
  int horStride() const;
  int verStride() const;
  bool ended() const;
  DmaBuf::Heap poolHeap() const;  ///< where the frames come from: the configuration's, or System without it
  std::uint64_t frames() const;
  std::uint64_t dropped() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// The pictures' samples in the VPU's layouts. `width`, `height` in samples of that plane.
void packNv12Chroma(const std::uint8_t* u, const std::uint8_t* v, int width, std::uint8_t* uv);
/// Four 10 bit samples in five bytes, first sample in the lowest bits. `width` is rounded up to four.
void packNv15(const std::uint16_t* y, int width, std::uint8_t* out);

}  // namespace rcdl::detail

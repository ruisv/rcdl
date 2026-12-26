#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "rcdl/core/dma_buf.h"
#include "rcdl/preproc/image.h"

namespace rcdl {

namespace detail {
class FrameCopies;
}

/// One decoded frame, still living in the buffer the VPU wrote it into.
///
/// This is the type that makes "VPU -> RGA -> NPU with no memcpy" real. MPP
/// hands back an `MppFrame` wrapping an `MppBuffer`; that buffer is a dma-buf,
/// so `view()` carries its fd and RGA can letterbox straight out of it into the
/// NPU's input tensor. Nothing is copied on the way out of the decoder — which
/// is exactly why the frame must be RELEASED promptly: every frame held is one
/// buffer the decoder cannot reuse, and holding the whole group deadlocks the
/// decode loop. Destroy it, `reset()` it, or move it along.
///
/// Move-only, like every other buffer owner in RCDL. The destructor returns the
/// underlying MPP frame (and with it the buffer) to the decoder's pool.
///
/// Read-only as it comes: the decoder predicts the frames that follow from this very
/// buffer (H.264, H.265, VP8, VP9, AV1), so anything drawn into it shows up in them,
/// smeared along with the motion. Call `makeWritable()` before writing.
///
/// Cache discipline: the VPU wrote these pixels through an IOMMU without
/// touching the CPU caches. Reading them with the CPU therefore needs
/// `syncStart()` / `syncEnd()` around the access; handing the fd to RGA or the
/// NPU needs neither.
///
/// THREADING: a frame may be handed to another thread and released there, also while the decoder
/// is at work; one thread at a time uses it.
class VideoFrame {
 public:
  VideoFrame() = default;
  ~VideoFrame();

  VideoFrame(const VideoFrame&) = delete;
  VideoFrame& operator=(const VideoFrame&) = delete;
  VideoFrame(VideoFrame&& other) noexcept;
  VideoFrame& operator=(VideoFrame&& other) noexcept;

  bool valid() const noexcept { return handle_ != nullptr || copy_ != nullptr; }
  /// Descriptor for the preproc / media layers: fd, CPU pointer, strides,
  /// format. The CPU pointer may be null when the buffer was never mapped.
  const ImageView& view() const noexcept { return view_; }
  int fd() const noexcept { return view_.fd; }
  int width() const noexcept { return view_.width; }
  int height() const noexcept { return view_.height; }
  PixelFormat format() const noexcept { return view_.format; }
  /// Presentation timestamp in microseconds, as carried by the bitstream.
  std::uint64_t ptsUs() const noexcept { return pts_us_; }
  /// Display-order index assigned by the decoder, counting from 0.
  std::uint64_t index() const noexcept { return index_; }

  /// Map the buffer for CPU access and open a coherency window. Returns the
  /// mapped pointer. Pair with `endCpuRead()`.
  const std::uint8_t* beginCpuRead();
  void endCpuRead();

  /// Make the frame's pixels its own, to draw on: the first call copies them (with RGA, or
  /// the CPU where RGA cannot) into another dma-buf of the same layout and heap and gives the
  /// decoder's buffer back; later calls, and a JPEG picture, which nothing is predicted
  /// from, cost nothing. fd() and view() change: take them again afterwards.
  void makeWritable();

  /// Release the frame back to the decoder's pool now, before the destructor.
  void reset() noexcept;

  std::string describe() const;

  /// Adopt an MppFrame (as `void*`, so this header stays free of MPP's headers).
  /// Used by the decoder; not part of the public data path.
  /// `copies`: where makeWritable() takes its buffers; null when nothing else reads the frame's.
  static VideoFrame adopt(void* mpp_frame, const ImageView& view, std::uint64_t pts_us,
                          std::uint64_t index, std::shared_ptr<detail::FrameCopies> copies = nullptr);
  /// The same for a picture that software wrote into a dma-buf of ours.
  static VideoFrame adopt(std::shared_ptr<DmaBuf> buf, const ImageView& view, std::uint64_t pts_us,
                          std::uint64_t index);

 private:
  void* handle_ = nullptr;  ///< MppFrame, owned; null once the pixels are in copy_
  std::shared_ptr<detail::FrameCopies> copies_;
  std::shared_ptr<DmaBuf> copy_;
  ImageView view_;
  std::uint64_t pts_us_ = 0;
  std::uint64_t index_ = 0;
  bool cpu_window_ = false;
};

}  // namespace rcdl

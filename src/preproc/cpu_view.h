// Internal: an ImageView made readable (and writable) for the CPU, its cache kept right.
#pragma once

#include <sys/mman.h>

#include <cerrno>
#include <cstring>
#include <string>

#include "rcdl/core/dma_buf.h"
#include "rcdl/core/status.h"
#include "rcdl/preproc/image.h"
#include "rcdl/preproc/letterbox_cpu.h"
#include "../core/cache.h"

namespace rcdl::detail {

/// The CPU paths read and write through ImageView::data. A dma-buf given by its descriptor
/// alone (a decoded frame, a camera's buffer: the hardware path needs nothing more) is mapped
/// here for the one operation: RGA refuses some shapes (a 308-pixel-wide model input, a scale
/// outside its range), and `Auto` promises a CPU path for such a buffer too.
///
/// The cache is synchronised around the operation, also for a view that brings its own address:
/// whoever called with `Auto` cannot know that the CPU is about to read what hardware has just
/// written. The caller may have written the picture with the CPU as well and not ended that, so
/// what is in the cache goes to memory first and only then is the cache dropped. Host memory
/// (no fd) is left alone, and so is a buffer whose fd cannot be synchronised
/// (ImageView::no_fd_sync). A caller with many reads of one picture holds a CpuReads: one
/// synchronisation for all of them.
class CpuView {
 public:
  CpuView(const ImageView& v, bool write) : view_(v), write_(write) {
    if (v.fd < 0 || (v.data != nullptr && v.no_fd_sync)) return;
    if (v.data != nullptr) {
      if (!write && CpuReads::cover(v.fd)) return;
      try {  // (the address is good without it: an fd that knows no sync is no reason to fail)
        dmaBufSyncEnd(v.fd, /*read=*/false, /*write=*/true);
        dmaBufSyncStart(v.fd, /*read=*/true, write);
        synced_ = true;
      } catch (const Error&) {
      }
      return;
    }
    len_ = v.bytes();
    void* p = ::mmap(nullptr, len_, write ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, v.fd, 0);
    RCDL_REQUIRE(p != MAP_FAILED, ("mapping a dma-buf for the CPU path: " + std::string(std::strerror(errno)) +
                                   ": " + v.describe())
                                      .c_str());
    map_ = p;
    view_.data = p;
    try {
      dmaBufSyncStart(v.fd, true, write);
    } catch (...) {
      ::munmap(map_, len_);
      throw;
    }
    synced_ = true;
  }
  ~CpuView() {
    // An NPU input: its fd knows no sync, and hardware may write the next picture into it without a run
    // in between. What is still in the cache would then come down over that picture. (By address:
    // DMA_BUF_IOCTL_SYNC does nothing on this fd, and rknn_mem_sync() wants the context, unknown here.)
    if (write_ && view_.fd >= 0 && view_.no_fd_sync) {
      const std::size_t row = std::size_t(view_.width) * std::size_t(bytesPerPixel(view_.format));
      if (row > 0) writeOutCache(view_.data, row, std::size_t(view_.height), view_.rowBytes());
      else writeOutCache(view_.data, view_.bytes(), 1, 0);  // (planar)
    }
    if (synced_) {
      try {
        dmaBufSyncEnd(view_.fd, true, write_);
      } catch (...) {
      }
    }
    if (map_ != nullptr) ::munmap(map_, len_);
  }
  CpuView(const CpuView&) = delete;
  CpuView& operator=(const CpuView&) = delete;
  const ImageView& view() const noexcept { return view_; }

 private:
  ImageView view_;
  bool write_;
  bool synced_ = false;
  void* map_ = nullptr;
  std::size_t len_ = 0;
};

inline LetterboxInfo letterboxOnCpu(const ImageView& dst, const ImageView& src, std::uint8_t pad,
                                    YuvColorSpace yuv) {
  CpuView d(dst, true), s(src, false);
  return letterboxCpu(d.view(), s.view(), pad, yuv);
}

}  // namespace rcdl::detail

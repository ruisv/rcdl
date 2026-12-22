#pragma once

// Internal: the private copies of a decoder's frames (VideoFrame::makeWritable). NOT installed.

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "rcdl/core/dma_buf.h"

namespace rcdl {
namespace detail {

/// One decoder's buffers for frames that are written to. A buffer is handed out again once no
/// frame holds it and kRest others have been handed out after it: an encoder fed by fd reads the
/// buffer after the frame has let go of it, and has at most three such frames queued.
class FrameCopies {
 public:
  std::shared_ptr<DmaBuf> get(std::size_t bytes, DmaBuf::Heap heap) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (bytes != bytes_ || heap != heap_) {  // another picture size: the old buffers go with their frames
      slots_.clear();
      bytes_ = bytes;
      heap_ = heap;
    }
    ++turn_;
    for (Slot& s : slots_) {
      if (s.buf.use_count() == 1 && turn_ - s.last > kRest) {
        std::atomic_thread_fence(std::memory_order_acquire);  // (the last holder's writes)
        s.last = turn_;
        return s.buf;
      }
    }
    slots_.push_back({std::make_shared<DmaBuf>(DmaBuf::alloc(bytes, heap)), turn_});
    return slots_.back().buf;
  }

 private:
  static constexpr std::size_t kRest = 4;
  struct Slot {
    std::shared_ptr<DmaBuf> buf;
    std::size_t last;  ///< the turn it was handed out in
  };
  std::mutex mu_;
  std::vector<Slot> slots_;
  std::size_t bytes_ = 0;
  std::size_t turn_ = 0;
  DmaBuf::Heap heap_ = DmaBuf::Heap::System;
};

}  // namespace detail
}  // namespace rcdl

// SPDX-License-Identifier: Apache-2.0
//
// What is measured once for a dma-heap and then asked in front of every RGA2 job.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>

#include "rcdl/core/dma_buf.h"

namespace rcdl::detail {

/// One yes or no per heap, for the life of the process. An answer that is known is read without a lock;
/// the first thread to ask measures it, the others wait for that.
class HeapProbe {
 public:
  template <class Measure>
  bool operator()(DmaBuf::Heap heap, Measure measure) {
    std::atomic<char>& known = known_[static_cast<std::size_t>(heap)];
    if (const char v = known.load(std::memory_order_acquire); v != kUnknown) return v == kYes;
    std::lock_guard<std::mutex> lock(mu_);
    if (const char v = known.load(std::memory_order_relaxed); v != kUnknown) return v == kYes;
    const bool yes = measure();
    known.store(yes ? kYes : kNo, std::memory_order_release);
    return yes;
  }

 private:
  enum : char { kUnknown, kYes, kNo };
  static constexpr std::size_t kHeaps = static_cast<std::size_t>(DmaBuf::Heap::SystemUncachedDma32) + 1;  // (the last one)
  std::array<std::atomic<char>, kHeaps> known_{};
  std::mutex mu_;
};

}  // namespace rcdl::detail

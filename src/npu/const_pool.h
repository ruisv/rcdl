// SPDX-License-Identifier: Apache-2.0
//
// A layer's constants (weights, biases, PReLU slopes) as slices of shared NPU
// buffers. A transformer compiles to thousands of layers (Paraformer's
// encoder: 4500 NPU buffers when each held its own), and that many small
// mappings leave the NPU's address space too fragmented for a 4 MB one
// (rknpu_gem_get_pages: dma map fail). Slices come from 4 MB chunks, per
// device and core mask, 256-byte aligned; a chunk is freed with its last
// slice. A constant over 1 MB gets a buffer of its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "rcdl/npu/device.h"

namespace rcdl::npu::detail {

class ConstSlice {
 public:
  ConstSlice() = default;
  explicit operator bool() const { return bool(chunk_); }
  // (pointer-like, as the Buffer it stands in for: slice->dmaAddr())
  const ConstSlice* operator->() const { return this; }
  size_t size() const { return size_; }
  uint32_t dmaAddr() const { return chunk_->dmaAddr() + uint32_t(off_); }
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(chunk_->as<uint8_t>() + off_);
  }
  void syncToDevice() const { chunk_->syncToDevice(off_, size_); }

 private:
  friend ConstSlice constAlloc(const Device& dev, size_t bytes, uint32_t core_mask);
  std::shared_ptr<Buffer> chunk_;
  size_t off_ = 0, size_ = 0;
};

/// `bytes` of zeroed NPU memory for constants the CPU writes once.
ConstSlice constAlloc(const Device& dev, size_t bytes, uint32_t core_mask);

}  // namespace rcdl::npu::detail

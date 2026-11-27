// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: max pooling on the NPU's planar processing unit (PPU),
// reading its input from memory the way the vendor runtime runs the max
// pool of ResNet18. The tensors are int8 in the NPU's feature layout,
// [C/16][H][W][16]: what Conv2d writes and reads, so a pool chains with
// convolutions in one Program.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

namespace rcdl::npu {

struct Pool2dDesc {
  int in_h = 0, in_w = 0, channels = 0;
  int kernel_h = 2, kernel_w = 2;
  int stride = 2;
  int pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
  /// Quantization of the input, and of the output: a max keeps it.
  QuantParam quant;
  /// fp16 tensors ([C/8][H][W][8]) instead of int8.
  bool fp16 = false;
  int outH() const { return (in_h + pad_top + pad_bottom - kernel_h) / stride + 1; }
  int outW() const { return (in_w + pad_left + pad_right - kernel_w) / stride + 1; }
};

/// Max pooling. Padding takes no part in the maximum (ONNX MaxPool): every
/// window holds at least one real value.
class Pool2d {
 public:
  Pool2d(const Device& dev, const Pool2dDesc& desc, int core = 0);
  ~Pool2d();
  Pool2d(Pool2d&&) noexcept;
  Pool2d& operator=(Pool2d&&) noexcept;

  /// NHWC uint8 in ([in_h][in_w][channels]), NHWC uint8 out.
  void run(const uint8_t* input, uint8_t* output);
  /// Zero copy, as Conv2d: read from / write to NPU tensors in place.
  void bindInput(const Buffer* buffer, size_t offset = 0);
  void bindOutput(const Buffer* buffer, size_t offset = 0);
  void run();
  void readOutput(uint8_t* output) const;
  size_t inputBytes() const;
  size_t outputBytes() const;
  std::vector<TaskCommands> commands() const;
  const Pool2dDesc& desc() const;
  double lastNpuUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

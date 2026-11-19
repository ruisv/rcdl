// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: one quantized 2-D convolution, compiled to NPU register
// commands and run without librknnrt. Quantization is per-tensor uint8
// asymmetric (scale, zero point), bias int32 at scale input*weight — the
// TFLite convention.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/device.h"

namespace rcdl::npu {

struct QuantParam {
  float scale = 1.0f;
  int zero_point = 128;  // uint8 domain
};

struct Conv2dDesc {
  int in_h = 0, in_w = 0, in_c = 0;
  int out_c = 0;
  int kernel_h = 3, kernel_w = 3;
  int stride = 1;
  int pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
  bool depthwise = false;  // one filter per channel; out_c must equal in_c
  QuantParam input, weight, output;

  int outH() const { return (in_h + pad_top + pad_bottom - kernel_h) / stride + 1; }
  int outW() const { return (in_w + pad_left + pad_right - kernel_w) / stride + 1; }
};

/// The requantization programmed into the output converter:
///   q = clamp(((acc >> truncate) * scale) >> shift + offset, -128, 127) + 128
/// where acc = sum((x - x_zp) * (w - w_zp)) + bias.
struct Requant {
  uint32_t scale = 0;
  uint32_t shift = 0;
  int32_t offset = 0;
  uint32_t truncate = 0;
};

class Conv2d {
 public:
  /// `weights`: OHWI uint8, i.e. [out_c][kh][kw][in_c] ([1][kh][kw][c] when
  /// depthwise). `bias`: int32[out_c], may be null. Runs on NPU core `core`.
  Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights,
         const int32_t* bias, int core = 0);
  ~Conv2d();
  Conv2d(Conv2d&&) noexcept;
  Conv2d& operator=(Conv2d&&) noexcept;

  /// NHWC uint8 in, NHWC uint8 out ([outH][outW][out_c]).
  void run(const uint8_t* input, uint8_t* output);

  const Conv2dDesc& desc() const;
  const Requant& requant() const;
  int taskCount() const;
  /// Wall time of the last run()'s NPU submission (the blocking ioctl: arm,
  /// execute, interrupt), in microseconds. Excludes the layout conversion.
  double lastNpuUs() const;
  /// The register-command words of every task, for debugging.
  std::vector<uint64_t> regcmdWords() const;
  /// The output tensor exactly as the NPU left it ([C/16][H][W][16] int8).
  const Buffer& rawOutput() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

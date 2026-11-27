// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: DPU-only layers that read their inputs from memory.
//
//   Add       y = a + b (real values), optional ReLU: the residual of a block
//             whose addition follows an activation the convolution engine
//             applies in the same stage (YOLO's C2f bottleneck: SiLU, then +).
//   Upsample  nearest-neighbour x2, through the DPU read DMA's unpooling.
//
// Tensors are int8 in the NPU's feature layout, [C/16][H][W][16], like
// Conv2d's, and both layers chain with convolutions in one Program.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

namespace rcdl::npu {

struct AddDesc {
  int h = 0, w = 0, c = 0;
  QuantParam a, b, output;
  bool relu = false;
  // The float path: fp16 tensors ([C/8][H][W][8]), no quantization; and
  // with `mul`, a * b instead of a + b (fp16 only).
  bool fp16 = false;
  bool mul = false;
};

/// The arithmetic an Add is programmed with, per value (a, b uint8):
///   va = ((a - 128 + a_offset) * a_mul) >> a_shift        (round half up)
///   vb = ((b - 128 + b_offset) * b_mul) >> b_shift        (round half to even)
///   q  = clamp(((max?(va + vb)) * scale) >> shift + offset, -128, 127) + 128
struct AddRequant {
  int32_t a_offset = 0, b_offset = 0;
  uint32_t a_mul = 0, a_shift = 0, b_mul = 0, b_shift = 0;
  uint32_t scale = 0, shift = 0;
  int32_t offset = 0;
};

class Add {
 public:
  Add(const Device& dev, const AddDesc& desc, int core = 0);
  ~Add();
  Add(Add&&) noexcept;
  Add& operator=(Add&&) noexcept;

  /// NHWC uint8 in and out.
  void run(const uint8_t* a, const uint8_t* b, uint8_t* out);
  void bindA(const Buffer* buffer, size_t offset = 0);
  void bindB(const Buffer* buffer, size_t offset = 0);
  void bindOutput(const Buffer* buffer, size_t offset = 0);
  void run();
  void readOutput(uint8_t* out) const;
  /// Bytes each tensor occupies in the NPU layout.
  size_t tensorBytes() const;
  std::vector<TaskCommands> commands() const;
  const AddDesc& desc() const;
  const AddRequant& requant() const;
  double lastNpuUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

struct UpsampleDesc {
  int h = 0, w = 0, c = 0;  // the input; the output is 2h x 2w
  // fp16 tensors: the same bytes moved (a copy does not care what they hold),
  // in surfaces of 8 channels.
  bool fp16 = false;
};

class Upsample {
 public:
  Upsample(const Device& dev, const UpsampleDesc& desc, int core = 0);
  ~Upsample();
  Upsample(Upsample&&) noexcept;
  Upsample& operator=(Upsample&&) noexcept;

  void run(const uint8_t* in, uint8_t* out);  // NHWC uint8
  void bindInput(const Buffer* buffer, size_t offset = 0);
  void bindOutput(const Buffer* buffer, size_t offset = 0);
  void run();
  void readOutput(uint8_t* out) const;
  size_t inputBytes() const;
  size_t outputBytes() const;
  std::vector<TaskCommands> commands() const;
  const UpsampleDesc& desc() const;
  double lastNpuUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

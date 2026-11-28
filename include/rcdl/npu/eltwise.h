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
  // The float path: fp16 tensors ([C/8][H][W][8]), no quantization. With
  // `mul`, a * b instead of a + b (int8: (a - za) (b - zb) in the EW
  // multiplier, the output converter taking sa sb / so).
  bool fp16 = false;
  bool mul = false;
  // int8: max(a, b) instead of a + b, both in the one unit the sum takes
  // (the EW ALU's maximum; a channel maximum's tree, PP-LiteSeg's).
  bool max = false;
  bool bf16_out = false;  // fp16: the result written as bf16 (a square that may pass 65504)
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

/// A DPU-only operator configured register by register: the stages the
/// vendor runtime chains for LayerNorm (an int16 bit trick for 1/sqrt, its
/// Newton steps). One [C/8][H][W][8] tensor of 16-bit elements in, the
/// second (`operand`) through the element-wise DMA, one out. The values are
/// raw register words (see `src/npu/regs.h`); `data_format` carries the
/// precisions: 1 int16, 2 fp16, 3 bf16.
struct DpuOpDesc {
  int c = 0, h = 0, w = 0;
  uint32_t data_format = 0x48000002;  // DPU_DATA_FORMAT: fp16 in, out and processing
  uint32_t rdma_mode = 0x17849;       // DPU_RDMA FEATURE_MODE_CFG: fp16 from memory
  uint32_t bs_cfg = 0x53, bs_alu = 0, bs_mul = 0;  // BS stage (0x53: bypassed)
  uint32_t bn_cfg = 0x53, bn_alu = 0, bn_mul = 0;  // BN stage
  uint32_t ew_cfg = 0x383;                         // EW stage (0x383: bypassed)
  bool operand = false;                            // a second input tensor
  uint32_t erdma_size = 2;
  uint32_t out_scale = 0x10001;  // DPU_OUT_CVT_SCALE: fp32 -> 16 bits, scale 1
  uint32_t out_shift = 0;        // DPU_OUT_CVT_SHIFT
  uint32_t out_offset = 0;       // DPU_OUT_CVT_OFFSET
  uint32_t bs_ow_cfg = 0x2;      // DPU_BS_OW_CFG
  uint32_t brdma_cfg = 0, nrdma_cfg = 0;  // DPU_RDMA BRDMA / NRDMA_CFG
  uint32_t feature_mode = 0x1e5;  // DPU_FEATURE_MODE_CFG: from memory to memory
  // A reduction across the channels (the vendor runtime's softmax maximum):
  // DATA_CUBE_HEIGHT.MINMAX_CTL, its starting value (OFFSET_PEND), and every
  // surface written to the same place (one atom of output).
  uint32_t minmax = 0, offset_pend = 0;
  bool reduce = false;
  uint32_t erdma_cfg = 0;       // DPU_RDMA ERDMA_CFG as it is (0: the usual one)
  // int8 tensors ([C/16][H][W][16]) on the input or the output side (a
  // conversion between int8 and fp16); else 16-bit ([C/8][H][W][8]).
  bool int8_in = false, int8_out = false;
  bool packed_operand = false;  // the operand is one 16-bit value per pixel (a reduction's output)
  // BN's multiplier per channel (fp16 in memory; bn_cfg must leave the
  // multiplier on): a layer scale, a per-channel dequantization.
  std::vector<float> bn_mul_pc;
  // ... or from a tensor bound at run time (bindChannelOperand: C fp16
  // values in a row, a [1, C, 1, 1] NPU tensor's own layout): a squeeze-and-
  // excitation's gate.
  bool bn_mul_operand = false;
};

class DpuOp {
 public:
  DpuOp(const Device& dev, const DpuOpDesc& desc, int core = 0);
  ~DpuOp();
  DpuOp(DpuOp&&) noexcept;
  DpuOp& operator=(DpuOp&&) noexcept;

  void bindInput(const Buffer* buffer, size_t offset = 0);
  void bindOperand(const Buffer* buffer, size_t offset = 0);
  void bindChannelOperand(const Buffer* buffer, size_t offset = 0);
  void bindOutput(const Buffer* buffer, size_t offset = 0);
  void run();
  size_t tensorBytes() const;
  size_t outputBytes() const;  // tensorBytes(), or one atom's worth when reducing
  std::vector<TaskCommands> commands() const;
  const DpuOpDesc& desc() const;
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

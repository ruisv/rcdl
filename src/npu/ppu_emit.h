// SPDX-License-Identifier: Apache-2.0
//
// The PPU (pooling unit) register sequence, shared by Pool2d (input read
// from memory through PPU_RDMA) and a convolution with a fused max pool
// (input flying in from the DPU).
#pragma once

#include <cstdint>
#include <vector>

#include "regs.h"

namespace rcdl::npu::detail {

struct PpuJob {
  unsigned in_w = 0, in_h = 0, channels = 0;
  unsigned out_w = 0, out_h = 0;
  unsigned kernel_w = 0, kernel_h = 0, stride = 0;
  unsigned pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
  uint32_t in_addr = 0;  // read from memory when flying_in is false
  uint32_t out_addr = 0;
  bool flying_in = false;  // the input streams from the DPU of the same task
};

/// Appends the PPU (and, reading from memory, PPU_RDMA) registers of a max
/// pool. Addresses and strides are bytes; the low 4 bits of these registers
/// are not fields.
inline void emitPpu(std::vector<uint64_t>& r, const PpuJob& j) {
  using namespace regs;
  auto emit = [&](uint32_t reg, uint32_t value) {
    r.push_back((uint64_t(targetOf(reg) + 1) << 48) | (uint64_t(value) << 16) | reg);
  };
  constexpr unsigned kAtom = 16;
  const uint32_t pp = 0xe;  // POINTER_PP_MODE | EXECUTER_PP_EN | POINTER_PP_EN
  emit(REG_PPU_S_POINTER, pp);
  if (!j.flying_in) emit(REG_PPU_RDMA_RDMA_S_POINTER, pp);
  emit(REG_PPU_DATA_CUBE_IN_WIDTH, j.in_w - 1);
  emit(REG_PPU_DATA_CUBE_IN_HEIGHT, j.in_h - 1);
  emit(REG_PPU_DATA_CUBE_IN_CHANNEL, j.channels - 1);
  emit(REG_PPU_DATA_CUBE_OUT_WIDTH, j.out_w - 1);
  emit(REG_PPU_DATA_CUBE_OUT_HEIGHT, j.out_h - 1);
  emit(REG_PPU_DATA_CUBE_OUT_CHANNEL, j.channels - 1);
  // FLYING_MODE 1: the input comes from memory; 0: from the DPU. Max.
  emit(REG_PPU_OPERATION_MODE_CFG, PPU_OPERATION_MODE_CFG_FLYING_MODE(j.flying_in ? 0 : 1) |
                                       PPU_OPERATION_MODE_CFG_POOLING_METHOD(1));
  emit(REG_PPU_POOLING_KERNEL_CFG, PPU_POOLING_KERNEL_CFG_KERNEL_STRIDE_HEIGHT(j.stride - 1) |
                                       PPU_POOLING_KERNEL_CFG_KERNEL_STRIDE_WIDTH(j.stride - 1) |
                                       PPU_POOLING_KERNEL_CFG_KERNEL_HEIGHT(j.kernel_h - 1) |
                                       PPU_POOLING_KERNEL_CFG_KERNEL_WIDTH(j.kernel_w - 1));
  emit(REG_PPU_RECIP_KERNEL_WIDTH, 0);
  emit(REG_PPU_RECIP_KERNEL_HEIGHT, 0);
  emit(REG_PPU_POOLING_PADDING_CFG,
       PPU_POOLING_PADDING_CFG_PAD_TOP(j.pad_top) | PPU_POOLING_PADDING_CFG_PAD_LEFT(j.pad_left) |
           PPU_POOLING_PADDING_CFG_PAD_BOTTOM(j.pad_bottom) |
           PPU_POOLING_PADDING_CFG_PAD_RIGHT(j.pad_right));
  emit(REG_PPU_PADDING_VALUE_1_CFG, 0);
  emit(REG_PPU_PADDING_VALUE_2_CFG, 0);
  emit(REG_PPU_DST_BASE_ADDR, j.out_addr);
  emit(REG_PPU_DST_SURF_STRIDE, j.out_w * j.out_h * kAtom);
  // INDEX_ADD (the vendor runtime's value). DPU_FLYIN stays 0 even when the
  // input flies in from the DPU: setting it corrupts the result (measured).
  emit(REG_PPU_DATA_FORMAT, j.out_w * j.out_h * kAtom);
  emit(REG_PPU_MISC_CTRL, PPU_MISC_CTRL_BURST_LEN(3));
  if (!j.flying_in) {
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_WIDTH, j.in_w - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_HEIGHT, j.in_h - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_CHANNEL, j.channels - 1);
    emit(REG_PPU_RDMA_RDMA_SRC_BASE_ADDR, j.in_addr);
    emit(REG_PPU_RDMA_RDMA_SRC_LINE_STRIDE, j.in_w * kAtom);
    emit(REG_PPU_RDMA_RDMA_SRC_SURF_STRIDE, j.in_w * j.in_h * kAtom);
    emit(REG_PPU_RDMA_RDMA_DATA_FORMAT, PPU_RDMA_RDMA_DATA_FORMAT_IN_PRECISION(1));
  }
}

/// Only the padding the last window reaches (the vendor runtime gives
/// 112 -> 56 with k3 s2 a top/left pad of 1 and none below).
inline unsigned reachedPad(int in, int out, int kernel, int stride, int pad_before) {
  const int need = (out - 1) * stride + kernel - in - pad_before;
  return unsigned(need > 0 ? need : 0);
}

}  // namespace rcdl::npu::detail

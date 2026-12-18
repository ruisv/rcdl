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
  // A column slice of a wider tensor: the full rows' widths in pixels (0:
  // the same as in_w / out_w).
  unsigned src_line_px = 0, dst_line_px = 0;
  // The input's full height in rows when in_h is only those the windows
  // reach (0: the same as in_h): the surface stride.
  unsigned src_rows = 0;
  bool flying_in = false;  // the input streams from the DPU of the same task
  bool fp16 = false;       // fp16 data (PROC / IN precision 2, the vendor runtime's)
  bool rk3576 = false;     // RK3576 PPU: extra padding-value regs, data-format word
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
  // NOTCH_ADDR: output pixels skipped after each row (a column slice).
  const unsigned dst_line = j.dst_line_px ? j.dst_line_px : j.out_w;
  const unsigned src_line = j.src_line_px ? j.src_line_px : j.in_w;
  emit(REG_PPU_OPERATION_MODE_CFG, PPU_OPERATION_MODE_CFG_NOTCH_ADDR(dst_line - j.out_w) |
                                       PPU_OPERATION_MODE_CFG_FLYING_MODE(j.flying_in ? 0 : 1) |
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
  if (j.rk3576) {
    // RK3576 writes four padding-value words (all -128, the max-pool identity
    // in the signed int8 domain) and three zero words after PADDING_CFG.
    emit(0x6044, 0x0007ff80u);
    emit(0x6048, 0x0007ff80u);
    emit(0x604c, 0x0007ff80u);
    emit(0x6050, 0x0007ff80u);
    emit(0x6054, 0);
    emit(0x6058, 0);
    emit(0x605c, 0);
  } else {
    emit(REG_PPU_PADDING_VALUE_1_CFG, 0);
    emit(REG_PPU_PADDING_VALUE_2_CFG, 0);
  }
  emit(REG_PPU_DST_BASE_ADDR, j.out_addr);
  emit(REG_PPU_DST_SURF_STRIDE, dst_line * j.out_h * kAtom);
  // INDEX_ADD (the vendor runtime's value). DPU_FLYIN stays 0 even when the
  // input flies in from the DPU: setting it corrupts the result (measured).
  emit(REG_PPU_DATA_FORMAT, dst_line * j.out_h * kAtom | (j.fp16 ? PPU_DATA_FORMAT_PROC_PRECISION(2) : 0u));
  emit(REG_PPU_MISC_CTRL, j.rk3576 ? 0u : PPU_MISC_CTRL_BURST_LEN(3));
  if (!j.flying_in) {
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_WIDTH, j.in_w - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_HEIGHT, j.in_h - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_CHANNEL, j.channels - 1);
    emit(REG_PPU_RDMA_RDMA_SRC_BASE_ADDR, j.in_addr);
    emit(REG_PPU_RDMA_RDMA_SRC_LINE_STRIDE, src_line * kAtom);
    emit(REG_PPU_RDMA_RDMA_SRC_SURF_STRIDE, src_line * (j.src_rows ? j.src_rows : j.in_h) * kAtom);
    emit(REG_PPU_RDMA_RDMA_DATA_FORMAT,
         j.rk3576 ? (0x40u | (j.fp16 ? 2u : 0u))
                  : PPU_RDMA_RDMA_DATA_FORMAT_IN_PRECISION(j.fp16 ? 2 : 1));
  }
}

/// Output columns one PPU task can produce. With overlapping stride-1
/// windows the pooling unit hangs past a width that shrinks with the kernel
/// (measured: 5x5 works up to 16 output columns and fails from 17, 7x7 at
/// 12); the vendor runtime splits such a pool by width. Strides of 2 are
/// limited too, by no rule that the measurements make plain (fp16, RK3588S:
/// 5x5 passes 32 columns and hangs at 33; 3x3 passes 60 and hangs at 80;
/// 2x2 passes 64 and is wrong at 129; 4x4 passes 64, 7x7 32): 32, which
/// every kernel measured passes.
inline unsigned maxPoolTaskWidth(unsigned kernel_h, unsigned stride) {
  if (stride >= 2 && kernel_h == 3) return 60u;  // (measured: 3x3/2 passes 60, hangs at 80)
  return stride >= 2 ? 32u : 80u / kernel_h;
}

/// Only the padding the last window reaches (the vendor runtime gives
/// 112 -> 56 with k3 s2 a top/left pad of 1 and none below).
inline unsigned reachedPad(int in, int out, int kernel, int stride, int pad_before) {
  const int need = (out - 1) * stride + kernel - in - pad_before;
  return unsigned(need > 0 ? need : 0);
}

}  // namespace rcdl::npu::detail

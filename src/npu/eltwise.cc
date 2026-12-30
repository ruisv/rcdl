// SPDX-License-Identifier: Apache-2.0
//
// DPU-only layers (Add, Upsample). Mesa's rocket driver has neither; the
// register sequences follow the vendor runtime's tasks for YOLOv8n's C2f
// residual and its nearest-neighbour Resize, read back from its submissions,
// with RCDL's own requantization, and are checked against CPU references.
#include "rcdl/npu/eltwise.h"

#include "rcdl/npu/conv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <sstream>
#include <utility>

#include "rcdl/core/status.h"
#include "const_pool.h"
#include "half.h"
#include "regs.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

using namespace regs;

namespace {

constexpr unsigned kAtom = 16;

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu eltwise: " + msg); }

unsigned divUp(unsigned v, unsigned d) { return (v + d - 1) / d; }

/// A DPU task that reads from memory: every register the vendor runtime
/// writes for one, in its order (69 words, then the PC tail).
struct DpuJob {
  uint32_t data_format = 0;
  uint32_t dst = 0, dst_surf_stride = 0;  // pixels
  unsigned width = 0, height = 0;         // the DPU's cube
  uint32_t notch = 0;
  unsigned channels = 0, orig_channels = 0;
  uint32_t bs_cfg = 0x53, bs_alu = 0, bs_mul = 0, bs_ow_cfg = 0x2;
  uint32_t bn_cfg = 0x53, bn_alu = 0, bn_mul = 0;  // bypassed
  uint32_t feature_mode = 0x1e5;  // input from memory, output to memory
  uint32_t minmax = 0;            // DATA_CUBE_HEIGHT.MINMAX_CTL: a min / max across the surfaces
  uint32_t offset_pend = 0;       // ... and its starting value
  uint32_t ew_cfg = 0x383, ew_cvt_offset = 0, ew_cvt_scale = 1;
  uint32_t out_offset = 0, out_scale = 1, out_shift = 0;
  uint32_t surface_add = 0;  // pixels
  unsigned rdma_width = 0, rdma_height = 0, rdma_channels = 0;
  uint32_t src = 0, ew_base = 0, ew_surf_stride = 0;  // pixels
  bool erdma = false;
  uint32_t erdma_size = 1;  // the addend's element size code: 1 int8, 2 fp16
  uint32_t erdma_cfg = 0;   // ERDMA_CFG as it is (0: from erdma / erdma_size)
  uint32_t brdma_cfg = 0, nrdma_cfg = 0;  // BRDMA / NRDMA_CFG
  uint32_t bn_base = 0;                   // the BN operands per channel (NRDMA)
  uint32_t rdma_feature_mode = 0x7801, src_dma_cfg = 0;
  // A row band of a taller tensor: bytes the read DMAs skip after each
  // surface's band (the vendor runtime sets both to the rows left out).
  uint32_t surf_notch = 0;
  // RK3576 raw fields (used when `rk3576` is set).
  bool rk3576 = false;
  uint32_t rk_data_format = 0;
  uint32_t rk_channel_cfg = 0x0f00;
  uint32_t rk_bs_cfg = 0x53;
  uint32_t rk_4044 = 2;
  uint32_t rk_bs_ow = 0x00020000;
  uint32_t rk_bn_cfg = 0x903;
  uint32_t rk_ew_cfg = 0x010041c1;
  bool rk_relu = false;
  uint32_t rk_40b8 = 0;
  uint32_t rk_40c0 = 0x04440000;
  uint32_t rk_40c8 = 0, rk_40cc = 0;
  uint32_t rk_40d0 = 0x0040ffff;
  uint32_t rk_4024 = 0;  // full DATA_CUBE_HEIGHT word (reduce/minmax)
  uint32_t rk_table = 0;      // 0x5024 per-channel/scalar BS operand table
  uint32_t rk_brdma = 0;      // 0x501c
  uint32_t rk_erdma = 1;      // 0x5034
  uint32_t rk_rdma_mode = 0;  // 0x5044
  uint32_t rk_bias = 0;       // 0x5020
  uint32_t rk_nrdma = 0;      // 0x5028
  uint32_t rk_bn_pc = 0;      // 0x502c
  uint32_t rk_bn_table = 0;   // 0x5030
  unsigned rk_rdma_channels = 0;  // 0: use rdma_channels
};

void emitDpuJobRk3576(std::vector<uint64_t>& r, const DpuJob& j) {
  auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
    r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
  };
  const uint32_t TDPU = 0x1001, TRDMA = 0x2001;
  auto DPU = [&](uint32_t reg, uint32_t value) { raw(TDPU, reg, value); };
  auto RDMA = [&](uint32_t reg, uint32_t value) { raw(TRDMA, reg, value); };
  DPU(0x4004, 0x0e);
  RDMA(0x5004, 0x0e);
  DPU(0x400c, j.feature_mode & ~0x01ffffe0u);
  DPU(0x4010, j.rk_data_format);
  DPU(0x4014, j.offset_pend);
  DPU(0x4018, j.dst);
  DPU(0x401c, j.dst_surf_stride);
  DPU(0x4020, j.width - 1);
  DPU(0x4024, j.rk_4024 ? j.rk_4024 : (j.height - 1));
  DPU(0x4028, j.notch);
  DPU(0x402c, j.orig_channels - 1);  // (the lanes past them are written as 0)
  DPU(0x4030, ((j.orig_channels - 1) << 16) | j.rk_channel_cfg);
  DPU(0x4034, ((j.height - 1) << 16) | (j.width - 1));
  DPU(0x4038, j.rk_bs_cfg);
  DPU(0x403c, 0);
  DPU(0x4044, j.rk_4044);
  DPU(0x4048, 0x80000000u);
  DPU(0x404c, 0x7fffffffu);
  DPU(0x4050, j.rk_bs_ow);
  DPU(0x4058, 0x80000000u);
  DPU(0x405c, 0x7fffffffu);
  DPU(0x4060, j.rk_bn_cfg);
  DPU(0x406c, 0x80000000u);
  DPU(0x4070, 0x7fffffffu);
  DPU(0x4074, 0x80000000u);
  DPU(0x4078, 0x7fffffffu);
  DPU(0x407c, j.rk_ew_cfg);
  DPU(0x4080, j.ew_cvt_offset);
  DPU(0x4084, j.ew_cvt_scale);
  DPU(0x4088, j.rk_relu ? 0u : 0x80000000u);
  DPU(0x408c, 0x7fffffffu);
  DPU(0x4090, 0);
  DPU(0x4094, 0);
  DPU(0x409c, 0);
  DPU(0x40a4, j.rk_relu ? 0u : 0x80000000u);
  DPU(0x40a8, 0x7fffffffu);
  DPU(0x40ac, j.out_offset);
  DPU(0x40b0, j.out_scale);
  DPU(0x40b4, j.out_shift);
  DPU(0x40b8, j.rk_40b8);
  DPU(0x40bc, 0);
  DPU(0x40c0, j.rk_40c0);
  DPU(0x40c8, j.rk_40c8);
  DPU(0x40cc, j.rk_40cc);
  DPU(0x40d0, j.rk_40d0);
  for (uint32_t reg = 0x4100; reg <= 0x4120; reg += 4) DPU(reg, 0);
  DPU(0x4130, 0);
  for (uint32_t reg = 0x4140; reg <= 0x4154; reg += 4) DPU(reg, 0);
  DPU(0x4160, 0);
  DPU(0x4170, 0);
  DPU(0x4174, 0);
  for (uint32_t reg = 0x4184; reg <= 0x4194; reg += 4) DPU(reg, 0);
  RDMA(0x500c, j.rdma_width - 1);
  RDMA(0x5010, j.rdma_height - 1);
  RDMA(0x5014, (j.rk_rdma_channels ? j.rk_rdma_channels : j.rdma_channels) - 1);
  RDMA(0x5018, j.src);
  RDMA(0x501c, j.rk_brdma);
  RDMA(0x5020, j.rk_bias);
  RDMA(0x5024, j.rk_table);
  RDMA(0x5028, j.rk_nrdma);
  RDMA(0x502c, j.rk_bn_pc);
  RDMA(0x5030, j.rk_bn_table);
  RDMA(0x5034, j.rk_erdma);
  RDMA(0x5038, j.ew_base);
  RDMA(0x5040, j.ew_surf_stride);
  RDMA(0x5044, j.rk_rdma_mode);
  RDMA(0x5048, j.src_dma_cfg);
  RDMA(0x504c, j.surf_notch / 16);
  RDMA(0x5064, 0);
  RDMA(0x506c, j.erdma ? j.surf_notch / 16 : 0);
  RDMA(0x5078, 0);
  RDMA(0x507c, 0);
  r.push_back(0x0101000000000010ull);
  r.push_back(0x0101000000000014ull);
  r.push_back(0x0041000000000000ull);
  r.push_back((uint64_t(0x81) << 48) | (uint64_t(0x18) << 16) | REG_PC_OPERATION_ENABLE);
}

void emitDpuJob(std::vector<uint64_t>& r, const DpuJob& j) {
  if (j.rk3576) {
    emitDpuJobRk3576(r, j);
    return;
  }
  auto emit = [&](uint32_t reg, uint32_t value) {
    r.push_back((uint64_t(targetOf(reg) + 1) << 48) | (uint64_t(value) << 16) | reg);
  };
  emit(REG_DPU_S_POINTER, 0xe);
  emit(REG_DPU_RDMA_RDMA_S_POINTER, 0xe);
  emit(REG_DPU_FEATURE_MODE_CFG, j.feature_mode);
  emit(REG_DPU_DATA_FORMAT, j.data_format);
  emit(REG_DPU_OFFSET_PEND, j.offset_pend);
  emit(REG_DPU_DST_BASE_ADDR, j.dst);
  emit(REG_DPU_DST_SURF_STRIDE, DPU_DST_SURF_STRIDE_DST_SURF_STRIDE(j.dst_surf_stride));
  emit(REG_DPU_DATA_CUBE_WIDTH, j.width - 1);
  emit(REG_DPU_DATA_CUBE_HEIGHT, (j.height - 1) | DPU_DATA_CUBE_HEIGHT_MINMAX_CTL(j.minmax));
  emit(REG_DPU_DATA_CUBE_NOTCH_ADDR, j.notch);
  emit(REG_DPU_DATA_CUBE_CHANNEL, DPU_DATA_CUBE_CHANNEL_ORIG_CHANNEL(j.orig_channels - 1) |
                                      DPU_DATA_CUBE_CHANNEL_CHANNEL(j.channels - 1));
  emit(REG_DPU_BS_CFG, j.bs_cfg);
  emit(REG_DPU_BS_ALU_CFG, j.bs_alu);
  emit(REG_DPU_BS_MUL_CFG, j.bs_mul);
  emit(REG_DPU_BS_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_BS_OW_CFG, j.bs_ow_cfg);
  emit(REG_DPU_BS_OW_OP, 0);
  emit(REG_DPU_WDMA_SIZE_0, DPU_WDMA_SIZE_0_CHANNEL_WDMA(j.channels - 1));
  emit(REG_DPU_WDMA_SIZE_1,
       DPU_WDMA_SIZE_1_HEIGHT_WDMA(j.height - 1) | DPU_WDMA_SIZE_1_WIDTH_WDMA(j.width - 1));
  emit(REG_DPU_BN_CFG, j.bn_cfg);
  emit(REG_DPU_BN_ALU_CFG, j.bn_alu);
  emit(REG_DPU_BN_MUL_CFG, j.bn_mul);
  emit(REG_DPU_BN_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_EW_CFG, j.ew_cfg);
  emit(REG_DPU_EW_CVT_OFFSET_VALUE, j.ew_cvt_offset);
  emit(REG_DPU_EW_CVT_SCALE_VALUE, j.ew_cvt_scale);
  emit(REG_DPU_EW_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_OUT_CVT_OFFSET, j.out_offset);
  emit(REG_DPU_OUT_CVT_SCALE, j.out_scale);
  emit(REG_DPU_OUT_CVT_SHIFT, j.out_shift);
  for (uint32_t reg = REG_DPU_EW_OP_VALUE_0; reg <= REG_DPU_EW_OP_VALUE_7; reg += 4) emit(reg, 0);
  emit(REG_DPU_SURFACE_ADD, DPU_SURFACE_ADD_SURF_ADD(j.surface_add));
  r.push_back((uint64_t(TARGET_DPU + 1) << 48) | 0x40c4);
  for (uint32_t reg = REG_DPU_LUT_ACCESS_CFG; reg <= REG_DPU_LUT_LO_SLOPE_SHIFT; reg += 4) emit(reg, 0);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH, j.rdma_width - 1);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, j.rdma_height - 1);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, j.rdma_channels - 1);
  emit(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, j.src);
  emit(REG_DPU_RDMA_RDMA_BRDMA_CFG, j.brdma_cfg);
  emit(REG_DPU_RDMA_RDMA_BS_BASE_ADDR, 0);
  emit(REG_DPU_RDMA_RDMA_NRDMA_CFG, j.nrdma_cfg);
  emit(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, j.bn_base);
  emit(REG_DPU_RDMA_RDMA_ERDMA_CFG, j.erdma_cfg ? j.erdma_cfg
                                    : j.erdma ? DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_MODE(1) |
                                                  DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_SIZE(j.erdma_size)
                                              : DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DISABLE(1));
  emit(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, j.ew_base);
  emit(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, DPU_RDMA_RDMA_EW_SURF_STRIDE_EW_SURF_STRIDE(j.ew_surf_stride));
  emit(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, j.rdma_feature_mode);
  emit(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, j.src_dma_cfg);
  emit(REG_DPU_RDMA_RDMA_SURF_NOTCH, j.surf_notch);
  emit(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
  emit(REG_DPU_RDMA_RDMA_WEIGHT, 0x1010101);
  emit(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, j.erdma ? j.surf_notch : 0);
  emit(REG_PC_BASE_ADDRESS, 0);
  emit(REG_PC_REGISTER_AMOUNTS, 0);
  r.push_back(0x0041000000000000ull);
  r.push_back((uint64_t(0x81) << 48) | (uint64_t(0x18) << 16) | REG_PC_OPERATION_ENABLE);
}

TaskCommands dpuTask(std::vector<uint64_t>&& words) {
  TaskCommands t;
  t.words = std::move(words);
  t.enable_mask = 0x18u;  // DPU and DPU_RDMA
  t.int_mask = abi::kIntDpu;
  return t;
}

/// The largest shift (up to `max_shift`) that keeps round(f * 2^shift) in
/// 15 bits, and that multiplier.
void fit15(double f, unsigned max_shift, uint32_t& mul, uint32_t& shift) {
  int s = int(max_shift);
  while (s > 0 && std::llround(std::ldexp(f, s)) > 0x7fff) --s;
  const long long m = std::llround(std::ldexp(f, s));
  if (m > 0x7fff) fail("a scale ratio too large for a 16-bit multiplier");
  if (m < 1) fail("a scale ratio too small for a 16-bit multiplier");
  mul = uint32_t(m);
  shift = uint32_t(s);
}

void toNpu(const uint8_t* nhwc, int8_t* dst, unsigned h, unsigned w, unsigned c, int8_t pad) {
  for (unsigned g = 0; g < divUp(c, kAtom); ++g)
    for (unsigned y = 0; y < h; ++y)
      for (unsigned x = 0; x < w; ++x) {
        int8_t* o = dst + ((size_t(g) * h + y) * w + x) * kAtom;
        for (unsigned k = 0; k < kAtom; ++k) {
          const unsigned ch = g * kAtom + k;
          o[k] = ch < c ? int8_t(int(nhwc[(size_t(y) * w + x) * c + ch]) - 0x80) : pad;
        }
      }
}

void fromNpu(const int8_t* src, uint8_t* nhwc, unsigned h, unsigned w, unsigned c) {
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x)
      for (unsigned ch = 0; ch < c; ++ch)
        nhwc[(size_t(y) * w + x) * c + ch] =
            uint8_t(int(src[((size_t(ch / kAtom) * h + y) * w + x) * kAtom + ch % kAtom]) + 0x80);
}

struct Binding {
  const Buffer* buf = nullptr;
  size_t off = 0;
  // Unbound: the layer's own buffer, 0 until it has one (ownBuffers()).
  uint32_t addr(const std::unique_ptr<Buffer>& own) const {
    return buf ? uint32_t(buf->dmaAddr() + off) : own ? own->dmaAddr() : 0;
  }
};

void checkBind(const Buffer* buffer, size_t offset, size_t need, const char* what) {
  if (buffer && (offset > buffer->size() || buffer->size() - offset < need)) {
    std::ostringstream os;
    os << "bound " << what << " is smaller than the " << need << " bytes the layer touches";
    fail(os.str());
  }
}

double runTimed(const Device& dev, const detail::Chain& chain, int core) {
  const auto t0 = std::chrono::steady_clock::now();
  detail::runChain(dev, chain, core);
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

detail::Chain chainFor(const Device& dev, int core, const std::vector<TaskCommands>& tasks) {
  return core == kAllCores ? detail::buildSteps(dev, {tasks}) : detail::buildChain(dev, coreMaskOf(core, dev), tasks);
}

}  // namespace

// -------------------------------------------------------------------- Add --

struct Add::Impl {
  Device dev;
  AddDesc d;
  int core = 0;  // 0..2, or kAllCores
  uint32_t mask = 1;
  AddRequant rq;
  std::unique_ptr<Buffer> a, b, out;
  Binding ba, bb, bo;
  detail::Chain chain;
  double last_us = 0;
  detail::ConstSlice rk_table;
  uint32_t rk_table_addr = 0;
  explicit Impl(const Device& dv) : dev(dv) {}

  unsigned cpa() const { return d.fp16 ? 8u : kAtom; }  // channels per 16-byte atom
  size_t bytes() const { return size_t(divUp(unsigned(d.c), cpa())) * 16 * d.h * d.w; }

  // RK3576: the BS stage reads its scalar operands from a 64-byte table at
  // RDMA 0x5024 (16-byte slots: ALU offset, a duplicate, MUL operand, shift).
  void buildRk3576Table() {
    if (d.fp16) return;
    rk_table = detail::constAlloc(dev, 64, mask);
    uint8_t* t = rk_table.as<uint8_t>();
    std::memset(t, 0, 64);
    auto put32 = [&](size_t off, int32_t v) { std::memcpy(t + off, &v, 4); };
    put32(0x00, rq.a_offset);
    put32(0x10, rq.a_offset);
    put32(0x20, d.mul ? 0 : int32_t(rq.a_mul));
    const uint32_t sh = rq.a_shift & 0xffu;
    const uint16_t sw = uint16_t((sh << 8) | sh);
    std::memcpy(t + 0x30, &sw, 2);
    rk_table.syncToDevice();
    rk_table_addr = rk_table.dmaAddr();
  }

  // Fill the RK3576 raw fields of a DPU-only Add task from the same semantics.
  void applyRk3576(DpuJob& j) const {
    j.rk3576 = true;
    j.rk_channel_cfg = 0x0f00;
    j.rk_bn_cfg = 0x903;
    j.rk_relu = d.relu;
    j.rk_40b8 = 0;
    j.rk_40c0 = 0x04440000;
    j.rk_40c8 = j.rk_40cc = 0;
    j.rk_40d0 = 0x0040ffff;
    j.rk_rdma_channels = 0;
    if (d.fp16) {
      j.rk_data_format = (d.bf16_out ? 0x60000000u : 0x40000000u) | 2u;
      j.rk_bs_cfg = 0x53;
      j.rk_4044 = 2;
      j.rk_bs_ow = 0x00020000;
      j.rk_ew_cfg = d.mul ? 0x010f4194u : (d.max ? 0x0000c0c0u : 0x0002c0c0u);
      j.rk_table = 0;
      j.rk_brdma = 0;
      j.rk_erdma = 0x40000048u;
      j.rk_rdma_mode = 0x00010049u;
      j.out_scale = 0x10001u;
      j.out_offset = 0;
      j.out_shift = 0;
      j.ew_cvt_offset = 0;
      j.ew_cvt_scale = 1;
    } else {
      j.rk_data_format = 0;
      j.rk_bs_cfg = 0x00100012u;
      j.rk_4044 = d.mul ? 2u : 0u;
      j.rk_bs_ow = d.mul ? 0x00020000u : 0u;
      j.rk_ew_cfg = d.mul ? 0x810f4094u : (d.max ? 0x8000c0c0u : 0x8002c0c0u);
      j.rk_table = rk_table_addr;
      j.rk_brdma = d.mul ? 0x02u : 0x1au;
      j.rk_erdma = 0x40000044u;
      j.rk_rdma_mode = 0x9u;
      j.ew_cvt_offset = uint32_t(rq.b_offset) & 0xffffu;
      j.ew_cvt_scale = (rq.b_shift << 16) | (rq.b_mul & 0xffffu);
      j.out_offset = rq.offset;
      j.out_scale = (rq.scale & 0xffffu) | 0x10000u;
      j.out_shift = rq.shift;
    }
  }

  std::vector<TaskCommands> commands() const {
    // One task, or on all cores one row band per core. One row past the
    // DPU's 13-bit width (a 1-D sequence: Kokoro's 61441 positions): column
    // bands, each a slice of every surface, on the cores in turn.
    const unsigned parts = core == kAllCores ? dev.coreCount() : 1, H = unsigned(d.h), W = unsigned(d.w);
    std::vector<TaskCommands> tasks;
    if (H == 1 && W > kMaxBandW) {
      const unsigned n = std::max(parts, divUp(W, kMaxBandW));
      for (unsigned b = 0; b < n; ++b) {
        const unsigned x0 = W * b / n, x1 = W * (b + 1) / n;
        tasks.push_back(band(0, 1, x0, x1));
        tasks.back().core = int(b % parts);
      }
      return tasks;
    }
    for (unsigned b = 0; b < parts; ++b) {
      const unsigned r0 = H * b / parts, r1 = H * (b + 1) / parts;
      if (r1 == r0) continue;
      tasks.push_back(band(r0, r1, 0, W));
      tasks.back().core = int(b);
    }
    return tasks;
  }

  static constexpr unsigned kMaxBandW = 8191;  // (DPU_DATA_CUBE_WIDTH: 13 bits)

  /// Rows r0..r1 of columns x0..x1 (columns: of a one-row tensor only).
  TaskCommands band(unsigned r0, unsigned r1, unsigned x0, unsigned x1) const {
    const unsigned c16 = divUp(unsigned(d.c), cpa()) * cpa(), plane = unsigned(d.w * d.h);
    const unsigned bw = x1 - x0;  // the band's width
    const uint32_t skip = (r0 * unsigned(d.w) + x0) * 16;  // bytes to the band in each surface
    DpuJob j;
    if (d.fp16) {
      // The vendor runtime's fp16 add / multiply (DPU alone, both operands
      // from memory): every stage but EW bypassed, EW a + b (ALU, sum) or
      // a * b (multiplier) on fp32, the output back to fp16.
      j.data_format = DPU_DATA_FORMAT_OUT_PRECISION(d.bf16_out ? 3 : 2) | DPU_DATA_FORMAT_IN_PRECISION(2) |
                      DPU_DATA_FORMAT_PROC_PRECISION(2);
      j.ew_cfg = DPU_EW_CFG_EW_DATA_MODE(1) | DPU_EW_CFG_EDATA_SIZE(2) | DPU_EW_CFG_EW_LUT_BYPASS(1) |
                 DPU_EW_CFG_EW_OP_SRC(1) | (d.relu ? 0 : DPU_EW_CFG_EW_RELU_BYPASS(1)) |
                 (d.mul ? DPU_EW_CFG_EW_OP_TYPE(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) : DPU_EW_CFG_EW_ALU_ALGO(d.max ? 0 : 2));
      j.out_scale = DPU_OUT_CVT_SCALE_FP32TOFP16_EN(1) | DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(1);
      j.erdma_size = 2;
      j.rdma_feature_mode = 0x17849;  // fp16 in and processing, MRDMA fp16 -> fp32, from memory
      j.dst = bo.addr(out) + skip;
      j.dst_surf_stride = plane;
      j.width = bw;
      j.height = r1 - r0;
      j.channels = c16;
      j.orig_channels = unsigned(d.c);
      j.surface_add = plane;
      j.rdma_width = bw;
      j.rdma_height = r1 - r0;
      j.rdma_channels = c16;
      j.src = ba.addr(a) + skip;
      j.erdma = true;
      j.ew_base = bb.addr(b) + skip;
      j.ew_surf_stride = plane;
      j.surf_notch = (unsigned(d.h) * unsigned(d.w) - (r1 - r0) * bw) * 16;
      if (dev.isRk3576()) {
        applyRk3576(j);
        // (0x40b8: from the end of the band in one surface to its start in the next)
        j.rk_40b8 = plane - (r1 - r0) * bw;
      }
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      return dpuTask(std::move(w));
    }
    j.data_format = DPU_DATA_FORMAT_BS_MUL_SHIFT_VALUE_NEG(rq.a_shift);
    j.dst = bo.addr(out) + skip;
    j.dst_surf_stride = plane;
    j.width = bw;
    j.height = r1 - r0;
    j.channels = c16;
    j.orig_channels = unsigned(d.c);
    // BS: a + (128 - a_zp), times a's multiplier (register operands).
    j.bs_cfg = DPU_BS_CFG_BS_ALU_ALGO(2) | DPU_BS_CFG_BS_RELU_BYPASS(1);
    j.bs_alu = uint32_t(rq.a_offset);
    j.bs_mul = DPU_BS_MUL_CFG_BS_MUL_OPERAND(rq.a_mul) | DPU_BS_MUL_CFG_BS_MUL_SHIFT_VALUE(rq.a_shift);
    // EW: + b, converted (ERDMA), then the ReLU if asked.
    j.ew_cfg = DPU_EW_CFG_EW_CVT_TYPE(1) | DPU_EW_CFG_EW_DATA_MODE(1) | DPU_EW_CFG_EDATA_SIZE(1) |
               (d.mul ? DPU_EW_CFG_EW_OP_TYPE(1) : DPU_EW_CFG_EW_ALU_ALGO(d.max ? 0 : 2)) |
               (d.relu ? 0 : DPU_EW_CFG_EW_RELU_BYPASS(1)) |
               DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_SRC(1);
    j.ew_cvt_offset = uint32_t(rq.b_offset);
    j.ew_cvt_scale =
        DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SHIFT(rq.b_shift) | DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(rq.b_mul);
    j.out_offset = uint32_t(rq.offset);
    j.out_scale = rq.scale;
    j.out_shift = rq.shift;
    j.surface_add = plane;
    j.rdma_width = bw;
    j.rdma_height = r1 - r0;
    j.rdma_channels = c16;
    j.src = ba.addr(a) + skip;
    j.erdma = true;
    j.ew_base = bb.addr(b) + skip;
    j.ew_surf_stride = plane;
    j.surf_notch = (unsigned(d.h) * unsigned(d.w) - (r1 - r0) * bw) * kAtom;
    if (dev.isRk3576()) {
      applyRk3576(j);
      j.rk_40b8 = plane - (r1 - r0) * bw;
    }
    std::vector<uint64_t> w;
    emitDpuJob(w, j);
    return dpuTask(std::move(w));
  }

  bool dirty = true;  // the own chain, built at the next run (in a Model it is never used)
  void compile() { dirty = true; }
  void build() {
    chain = chainFor(dev, core, commands());
    dirty = false;
  }
};

Add::Add(const Device& dev, const AddDesc& desc, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.d = desc;
  const AddDesc& d = p.d;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core, dev);
  if (d.h <= 0 || d.w <= 0 || d.c <= 0) fail("empty shape");
  if (d.mul && d.max) fail("a multiply or a maximum, not both");
  if (d.fp16) {
    p.compile();
    return;
  }
  for (const QuantParam* q : {&d.a, &d.b, &d.output})
    if (q->zero_point < 0 || q->zero_point > 255 || !(q->scale > 0))
      fail("zero points must be 0..255 and scales positive");
  // Both inputs onto one unit: the larger scale over 2^14, so the larger
  // input's multiplier is 2^14 and the other's what the ratio gives. A
  // product takes each as its integers (a - za, b - zb) and the output
  // converter their scales' product.
  const double unit = std::max(d.a.scale, d.b.scale) / 16384.0;
  if (d.mul) {
    p.rq.a_mul = p.rq.b_mul = 1;
    p.rq.a_shift = p.rq.b_shift = 0;
  } else {
    fit15(d.a.scale / unit, 31, p.rq.a_mul, p.rq.a_shift);
    fit15(d.b.scale / unit, 63, p.rq.b_mul, p.rq.b_shift);
  }
  p.rq.a_offset = 0x80 - d.a.zero_point;
  p.rq.b_offset = 0x80 - d.b.zero_point;
  const double mo = d.mul ? double(d.a.scale) * d.b.scale / d.output.scale : unit / d.output.scale;
  int s = 14 - int(std::floor(std::log2(mo)));
  long long scale = std::llround(std::ldexp(mo, s));
  if (scale >= (1 << 15)) {
    --s;
    scale = std::llround(std::ldexp(mo, s));
  }
  if (s < 0 || s > 0xfff) fail("output converter shift out of range");
  p.rq.scale = uint32_t(scale);
  p.rq.shift = uint32_t(s);
  p.rq.offset = d.output.zero_point - 0x80;
  if (p.dev.isRk3576()) p.buildRk3576Table();
  p.compile();
}

Add::~Add() = default;
Add::Add(Add&&) noexcept = default;
Add& Add::operator=(Add&&) noexcept = default;

namespace {
template <class P>
void ownAll(P& p, std::initializer_list<std::pair<std::unique_ptr<Buffer>*, size_t>> bufs) {
  if (*bufs.begin()->first) return;
  for (const auto& [b, n] : bufs) {
    *b = std::make_unique<Buffer>(p.dev, n, Buffer::kCacheable, p.mask);
    (*b)->syncToDevice();  // no dirty zero lines over what the NPU writes
  }
  p.compile();
}
}  // namespace

void Add::run(const uint8_t* a, const uint8_t* b, uint8_t* out) {
  Impl& p = *p_;
  ownAll(p, {{&p.a, p.bytes()}, {&p.b, p.bytes()}, {&p.out, p.bytes()}});
  if (p.ba.buf || p.bb.buf) {
    p.ba = {};
    p.bb = {};
    p.compile();
  }
  toNpu(a, p.a->as<int8_t>(), p.d.h, p.d.w, p.d.c, int8_t(p.d.a.zero_point - 0x80));
  toNpu(b, p.b->as<int8_t>(), p.d.h, p.d.w, p.d.c, int8_t(p.d.b.zero_point - 0x80));
  p.a->syncToDevice();
  p.b->syncToDevice();
  run();
  readOutput(out);
}

void Add::bindA(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->bytes(), "input a");
  p_->ba = {buffer, buffer ? offset : 0};
  p_->compile();
}
void Add::bindB(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->bytes(), "input b");
  p_->bb = {buffer, buffer ? offset : 0};
  p_->compile();
}
void Add::bindOutput(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->bytes(), "output");
  p_->bo = {buffer, buffer ? offset : 0};
  p_->compile();
}

void Add::run() {
  Impl& p = *p_;
  if (!p.ba.buf || !p.bb.buf || !p.bo.buf) ownAll(p, {{&p.a, p.bytes()}, {&p.b, p.bytes()}, {&p.out, p.bytes()}});
  if (p.dirty) p.build();
  p.last_us = runTimed(p.dev, p.chain, p.core);
  (p.bo.buf ? *p.bo.buf : *p.out).syncFromDevice();
}

void Add::readOutput(uint8_t* out) const {
  const Impl& p = *p_;
  const Buffer& buf = p.bo.buf ? *p.bo.buf : *p.out;
  fromNpu(buf.as<const int8_t>() + p.bo.off, out, p.d.h, p.d.w, p.d.c);
}

size_t Add::tensorBytes() const { return p_->bytes(); }
std::vector<TaskCommands> Add::commands() const {
  Impl& p = const_cast<Impl&>(*p_);
  if (!p.ba.buf || !p.bb.buf || !p.bo.buf) ownAll(p, {{&p.a, p.bytes()}, {&p.b, p.bytes()}, {&p.out, p.bytes()}});
  return p_->commands();
}
const AddDesc& Add::desc() const { return p_->d; }
const AddRequant& Add::requant() const { return p_->rq; }
double Add::lastNpuUs() const { return p_->last_us; }

// ------------------------------------------------------------------ DpuOp --

struct DpuOp::Impl {
  Device dev;
  DpuOpDesc d;
  int core = 0;
  uint32_t mask = 1;
  std::unique_ptr<Buffer> a, b, out;
  Binding ba, bb, bo, bc;  // (bc: the per-channel operand, bn_mul_operand)
  detail::Chain chain;
  detail::ConstSlice pc;  // bn_mul_pc as fp16
  std::unique_ptr<Buffer> rkR0, rkR1, rkP;  // RK3576 reduce scratch
  detail::ConstSlice rkPad;                       // (and the limits of a last group's lanes)
  std::unique_ptr<Conv2d> rkFold[2][3];           // the 8 lanes' maxima (per core when kAllCores)
  unsigned rkReduceParts() const {
    return (core == kAllCores && d.w >= 2) ? unsigned(dev.coreCount()) : 1u;
  }
  std::unique_ptr<Buffer> rkIn;             // RK3576 int8->fp16: padded input
  detail::ConstSlice rkBnTab;  // RK3576 scalar BS/BN record (folded into BN)
  detail::ConstSlice rkBsTab;  // RK3576: the scalar beside a per-channel multiply (BS stage)
  uint32_t rkBnAddr = 0;
  bool rkBnScalar = false;
  bool rkAbs = false;  // RK3576's |a|: max(-a, a), a the operand too
  double last_us = 0;
  explicit Impl(const Device& dv) : dev(dv) {}

  bool rkReduce() const { return dev.isRk3576() && d.reduce && !d.int8_in && !d.int8_out; }
  /// The surfaces of 8 channels the maxima are taken of at a time.
  unsigned rkReduceBlock() const { return std::clamp(divUp(unsigned(d.c) / 8, 2u), 1u, 16u); }
  void allocRkReduceScratch() {
    if (!rkReduce() || d.h != 1) return;
    const size_t surf = size_t(d.w) * 16;
    const auto mk = [&](size_t bytes) {
      auto b = std::make_unique<Buffer>(dev, bytes, Buffer::kCacheable, mask);
      b->syncToDevice();
      return b;
    };
    // (a surface more than the maxima take: the folds' outputs are of 16 channels)
    rkR0 = mk(surf * (rkReduceBlock() + 1));
    rkR1 = mk(surf * (rkReduceBlock() + 1));
    if (d.c % 8 != 0) {
      rkP = mk(surf * 2);
      rkPad = detail::constAlloc(dev, surf, mask);
      uint16_t* v = rkPad.as<uint16_t>();
      for (size_t k = 0; k < size_t(d.w) * 8; ++k) v[k] = int(k % 8) < d.c % 8 ? 0x7bff : 0xfbff;
      rkPad.syncToDevice();
    }
    const unsigned nparts = rkReduceParts();
    const unsigned M = unsigned(d.w);
    for (unsigned p = 0; p < nparts; ++p) {
      const unsigned x0 = M * p / nparts, x1 = M * (p + 1) / nparts;
      const int c_core = core == kAllCores ? int(p) : core;
      for (int k = 0; k < 3; ++k) {
        Conv2dDesc f;
        f.in_h = 1, f.in_w = int(x1 - x0), f.in_c = f.out_c = 8, f.kernel_h = f.kernel_w = 1;
        f.fp16 = f.add = f.add_max = true;
        f.input = f.weight = f.output = f.addend = {1.f, 0};
        f.pack_rows = false;
        std::vector<uint16_t> w(64, 0);
        for (int c = 0; c < 8; ++c) w[size_t(c * 8 + (c ^ (4 >> k)))] = 0x3c00;  // channel c: the lane 4, 2 or 1 from it
        const std::vector<int32_t> none(8, 0);
        rkFold[p][k] = std::make_unique<Conv2d>(dev, f, reinterpret_cast<const uint8_t*>(w.data()), none.data(),
                                                c_core);
      }
    }
  }

  /// The larger (`min`: the smaller) of n surfaces' values at src and at opbase, to dst,
  /// over columns [x0, x0 + bw) of a row of M pixels.
  TaskCommands rkEwTask(uint32_t src, uint32_t opbase, uint32_t dst, unsigned n, unsigned x0, unsigned bw,
                        bool min = false) const {
    const unsigned M = unsigned(d.w);
    const uint32_t skip = x0 * 16;
    DpuJob j;
    j.rk3576 = true;
    j.dst = dst + skip;
    j.dst_surf_stride = M;
    j.width = bw;
    j.height = 1;
    j.channels = 8 * n;
    j.orig_channels = 8 * n;
    j.surface_add = M;
    j.rdma_width = bw;
    j.rdma_height = 1;
    j.rdma_channels = 8 * n;
    j.src = src + skip;
    j.erdma = true;
    j.erdma_size = 2;
    j.ew_base = opbase + skip;
    j.ew_surf_stride = M;
    j.surf_notch = (M - bw) * 16;
    j.feature_mode = 0x1e5;
    j.offset_pend = 0;
    j.out_scale = 0x10001;
    j.out_offset = 0;
    j.out_shift = 0;
    j.ew_cvt_offset = 0;
    j.ew_cvt_scale = 1;
    j.rk_data_format = 0x40000002;
    j.rk_channel_cfg = 0x0f00;
    j.rk_bs_cfg = 0x53;
    j.rk_4044 = 2;
    j.rk_bs_ow = 0x00020000;
    j.rk_bn_cfg = 0x903;
    j.rk_ew_cfg = min ? 0x0001c0c0 : 0x0000c0c0;
    j.rk_relu = false;
    j.rk_40b8 = M - bw;
    j.rk_40c0 = 0x04440000;
    j.rk_40c8 = 0;
    j.rk_40cc = 0;
    j.rk_40d0 = 0x0040ffff;
    j.rk_4024 = 0;
    j.rk_table = 0;
    j.rk_brdma = 0;
    j.rk_erdma = 0x40000048;
    j.rk_rdma_mode = 0x00010049;
    j.rk_rdma_channels = 0;
    std::vector<uint64_t> w;
    emitDpuJob(w, j);
    return dpuTask(std::move(w));
  }

  /// The RK3576's DPU has no maximum over the surfaces: they are compared with each other in
  /// the element-wise stage, a block at a time and then the block's halves (an odd middle one
  /// twice), and the last surface's 8 lanes with each other by three 1x1 convolutions that
  /// swap them, the unswapped ones the addend: all 8 lanes hold the maximum, one atom a pixel,
  /// which is a feature tensor of one channel for the convolution that subtracts it.
  /// A last group of fewer than 8 channels has zeros in its other lanes: brought down to the
  /// lowest value first, or a pixel whose channels are all negative came out 0.
  /// On kAllCores, the M pixels are split across both cores independently.
  std::vector<TaskCommands> rk3576ReduceCommands() const {
    const unsigned M = unsigned(d.w), full = unsigned(d.c) / 8, K = rkReduceBlock();
    const unsigned nparts = rkReduceParts();
    const uint32_t surf = M * 16, in = ba.addr(a);
    std::vector<TaskCommands> tasks;
    for (unsigned p = 0; p < nparts; ++p) {
      const unsigned x0 = M * p / nparts, x1 = M * (p + 1) / nparts, bw = x1 - x0;
      const size_t xoff = size_t(x0) * 16;
      const size_t start = tasks.size();
      const Buffer* at = nullptr;  // where the maxima are: in one of the scratch buffers, or still in the input
      const auto addr = [&] { return at ? uint32_t(at->dmaAddr()) : in; };
      const auto larger = [&](uint32_t other, unsigned n) {
        const Buffer* to = at == rkR0.get() ? rkR1.get() : rkR0.get();
        tasks.push_back(rkEwTask(addr(), other, uint32_t(to->dmaAddr()), n, x0, bw));
        at = to;
      };
      if (full > 1) {
        for (unsigned g = K; g < full; g += K) larger(in + std::min(g, full - K) * surf, K);
        for (unsigned n = K; n > 1; n = divUp(n, 2u)) larger(addr() + (n - divUp(n, 2u)) * surf, divUp(n, 2u));
      }
      if (d.c % 8 != 0) {
        tasks.push_back(rkEwTask(in + full * surf, rkPad.dmaAddr(), rkP->dmaAddr(), 1, x0, bw, true));
        if (full == 0)
          at = rkP.get();
        else
          larger(rkP->dmaAddr(), 1);
      }
      if (!at) larger(in, 1);  // (one group: a copy, with the surface the folds want after it)
      for (int k = 0; k < 3; ++k) {
        const bool last = k == 2;
        const Buffer* to = last ? bo.buf : at == rkR0.get() ? rkR1.get() : rkR0.get();
        rkFold[p][k]->bindInput(at, xoff);
        rkFold[p][k]->bindAddend(at, xoff);
        rkFold[p][k]->bindOutput(to, (last ? bo.off : 0) + xoff);
        for (TaskCommands& t : rkFold[p][k]->commands()) tasks.push_back(std::move(t));
        at = to;
      }
      for (size_t i = start; i < tasks.size(); ++i) {
        tasks[i].core = core == kAllCores ? int(p) : 0;
        tasks[i].share = kShareNone;
      }
    }
    return tasks;
  }

  unsigned inAtom() const { return d.int8_in ? 16u : 8u; }   // channels per 16-byte atom
  unsigned outAtom() const { return d.int8_out ? 16u : 8u; }
  // The channels it moves: a conversion between int8 and fp16 moves them in
  // whole int8 surfaces (16), so an fp16 side of 88 channels reads or writes
  // 96 (measured: a write past the tensor faulted the job).
  unsigned movedChannels() const { return divUp(unsigned(d.c), std::max(inAtom(), outAtom())) * std::max(inAtom(), outAtom()); }
  size_t bytes() const { return size_t(movedChannels() / inAtom()) * 16 * d.h * d.w; }
  // (a reduction writes whole 16-byte cells: the last one past the width too;
  // on an RK3576 one a pixel, rk3576ReduceCommands)
  size_t outBytes() const {
    if (rkReduce()) return size_t(d.w) * 16 * 2;
    return d.reduce ? size_t(2) * d.h * ((unsigned(d.w) + 7) / 8 * 8)
                    : size_t(movedChannels() / outAtom()) * 16 * d.h * d.w;
  }

  /// A reduction across channels, in tasks of at most 128 pixels (wider ones
  /// hang: the vendor runtime splits 196 into 128 + 68). Each writes one
  /// 16-bit value per pixel, packed, from a 16-byte aligned address (an
  /// unaligned one is rounded down: measured, 98 + 98 put the second half
  /// two pixels early): the tasks start at multiples of 128 pixels.
  std::vector<TaskCommands> reduceCommands() const {
    if (d.h != 1) fail("DpuOp: a reduction over one row of pixels");
    if (rkReduce()) return rk3576ReduceCommands();
    const unsigned W = unsigned(d.w), c8 = divUp(unsigned(d.c), 8u) * 8, n = divUp(W, 128u);
    std::vector<TaskCommands> tasks;
    for (unsigned k = 0; k < n; ++k) {
      const unsigned x0 = 128 * k, x1 = std::min(W, x0 + 128), P = x1 - x0;
      DpuJob j;
      j.data_format = d.data_format;
      j.bs_cfg = d.bs_cfg, j.bs_alu = d.bs_alu, j.bs_mul = d.bs_mul;
      j.bn_cfg = d.bn_cfg, j.bn_alu = d.bn_alu, j.bn_mul = d.bn_mul;
      j.ew_cfg = d.ew_cfg;
      j.out_scale = d.out_scale, j.out_shift = d.out_shift;
      j.rdma_feature_mode = d.rdma_mode;
      j.feature_mode = 0x020001e5u | ((P + 7) / 8) << 9;  // NONALIGN, SURF_LEN ceil(P / 8)
      j.minmax = d.minmax;
      j.offset_pend = d.offset_pend;
      j.dst = bo.addr(out) + x0 * 2;
      j.dst_surf_stride = 0;
      j.width = P;
      j.height = 1;
      j.channels = c8;
      j.orig_channels = unsigned(d.c);
      j.surface_add = 0;
      j.rdma_width = P;
      j.rdma_height = 1;
      j.rdma_channels = c8;
      j.src = ba.addr(a) + x0 * 16;
      j.surf_notch = (W - P) * 16;
      if (dev.isRk3576()) {
        j.rk3576 = true;
        j.rk_data_format = d.data_format & ~0x1c000000u;  // IN_PRECISION field (bits 26..28)
        j.rk_channel_cfg = 0x0f00;
        j.rk_bs_cfg = 0x53;
        j.rk_4044 = 2;
        j.rk_bs_ow = 0x00120000;
        j.rk_bn_cfg = 0x903;
        j.rk_ew_cfg = 0x010041c1;
        j.rk_relu = false;
        j.rk_40b8 = 0;
        j.rk_40c0 = 0x04440100;
        j.rk_40c8 = (P + 7) / 8;
        j.rk_40cc = 0;
        j.rk_40d0 = 0x0040ffff;
        j.rk_4024 = 0x00250000u;  // minmax=7 encoding observed for the vendor reduce
        j.rk_table = 0;
        j.rk_brdma = 0;
        j.rk_erdma = 1;
        j.rk_rdma_mode = d.rdma_mode & ~0x7800u;
        j.rk_rdma_channels = 0;
        if (j.dst_surf_stride == 0) j.dst_surf_stride = (P + 7) / 8;
      }
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      tasks.back().core = core == kAllCores ? int(k % unsigned(dev.coreCount())) : 0;
    }
    return tasks;
  }

  void buildRkTables() {
    if (!dev.isRk3576() || d.reduce) return;
    const uint32_t prec = d.data_format & 7u;  // 0 int8, 1 int16, 2 fp16, 3 bf16
    const bool isFloat = (prec == 2 || prec == 3);
    const bool bsBypass = (d.bs_cfg & 1u) != 0;
    const bool bsAlu = !bsBypass && !(d.bs_cfg & 0x2u);
    const bool bsMul = !bsBypass && !(d.bs_cfg & 0x10u);
    const bool bnBypass = (d.bn_cfg & 1u) != 0;
    const bool bnAlu = !bnBypass && !(d.bn_cfg & 0x2u);
    const bool bnMul = !bnBypass && !(d.bn_cfg & 0x10u);
    if (bool(pc) || d.bn_mul_operand) {
      // The BN stage takes the channels' factors; one number for all of them goes to the BS
      // stage, an fp16 operand from memory (what the vendor runtime does for x * constant).
      if (bsAlu || bnAlu || (bsMul && prec != 2)) fail("RK3576 backend: a per-channel multiply takes only an fp16 factor beside it");
      if (!bsMul) return;
      if ((d.bs_mul >> 8) & 0x3fu) fail("RK3576 backend: a per-channel multiply takes no shift beside it");
      rkBsTab = detail::constAlloc(dev, 64, this->mask);
      std::memset(rkBsTab.as<uint8_t>(), 0, 64);
      rkBsTab.as<uint16_t>()[0] = uint16_t(d.bs_mul >> 16);
      rkBsTab.syncToDevice();
      return;
    }
    const bool scalar = bsAlu || bsMul || bnAlu || bnMul;
    rkBnScalar = scalar;
    if (!scalar) return;
    uint16_t mulOp = prec == 2 ? 0x3c00u : (prec == 3 ? 0x3f80u : 0x0001u);
    uint8_t shift = 0;
    bool mulSet = false;
    if (bsMul) { mulOp = uint16_t(d.bs_mul >> 16); shift = uint8_t((d.bs_mul >> 8) & 0x3fu); mulSet = true; }
    if (bnMul) { mulOp = uint16_t(d.bn_mul >> 16); shift = uint8_t((d.bn_mul >> 8) & 0x3fu); mulSet = true; }
    uint32_t aluBits = 0;
    if (isFloat) {
      auto bitsToF = [](uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; };
      auto fToBits = [](float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; };
      const double abs_ = bsAlu ? double(bitsToF(d.bs_alu)) : 0.0;
      const double abn = bnAlu ? double(bitsToF(d.bn_alu)) : 0.0;
      double A;
      if (!mulSet) {
        A = -(abs_ + abn);
      } else {
        double m;
        if (prec == 2) m = double(fromHalf(mulOp));
        else { uint32_t u = uint32_t(mulOp) << 16; float f; std::memcpy(&f, &u, 4); m = double(f); }
        const double scale = std::ldexp(1.0, shift);
        A = -abs_ - (abn * (shift == 0 ? 1.0 : scale) / m);
      }
      aluBits = fToBits(float(A));
    } else {
      const int64_t abs_ = bsAlu ? int64_t(int32_t(d.bs_alu)) : 0;
      const int64_t abn = bnAlu ? int64_t(int32_t(d.bn_alu)) : 0;
      int64_t A;
      if (!mulSet) {
        A = -(abs_ + abn);
      } else {
        int64_t m = int64_t(int16_t(mulOp));
        if (m == 0) m = 1;
        const int64_t num = abn * (int64_t(1) << shift);
        A = -abs_ - (num / m);
      }
      aluBits = uint32_t(int32_t(A));
    }
    rkBnTab = detail::constAlloc(dev, 256, this->mask);
    uint8_t* t = rkBnTab.as<uint8_t>();
    std::memset(t, 0, 256);
    std::memcpy(t + 0x00, &aluBits, 4);
    std::memcpy(t + 0x10, &aluBits, 4);
    std::memcpy(t + 0x20, &mulOp, 2);
    const uint16_t sw = uint16_t((shift << 8) | shift);
    std::memcpy(t + 0x30, &sw, 2);
    rkBnTab.syncToDevice();
    rkBnAddr = rkBnTab.dmaAddr();
  }

  std::vector<TaskCommands> rk3576Commands() const {
    const unsigned parts = core == kAllCores ? dev.coreCount() : 1, H = unsigned(d.h);
    std::vector<TaskCommands> tasks;
    const bool i8inConv = d.int8_in && !d.int8_out;
    const bool i8outConv = d.int8_out && !d.int8_in;
    // Conversions work one 16-channel group per task: fp16 -> int8 turns its
    // two fp16 surfaces into one int8 surface; int8 -> fp16 turns its two
    // padded int8 surfaces into two fp16 ones (one task per group avoids the
    // wide multi-surface hangs measured at large planes).
    const unsigned convChunks = (i8inConv || i8outConv) ? divUp(unsigned(d.c), 16u) : 1u;
    for (unsigned p = 0; p < parts; ++p) {
      const unsigned r0 = H * p / parts, r1 = H * (p + 1) / parts;
      if (r1 == r0) continue;
      const unsigned ca = std::max(inAtom(), outAtom());
      const unsigned c8 = divUp(unsigned(d.c), ca) * ca, plane = unsigned(d.w * d.h);
      const uint32_t skip = r0 * unsigned(d.w) * 16;
      const size_t surfBytes = size_t(plane) * 16;
      for (unsigned g = 0; g < convChunks; ++g) {
      DpuJob j;
      j.rk3576 = true;
      j.feature_mode = d.feature_mode;
      j.data_format = d.data_format;
      j.rk_data_format = d.data_format & ~0x1c000000u;
      j.offset_pend = 0;
      j.dst = bo.addr(out) + skip;
      j.dst_surf_stride = plane;
      j.width = unsigned(d.w);
      j.height = r1 - r0;
      j.channels = c8;
      j.orig_channels = unsigned(d.c);
      j.rdma_width = unsigned(d.w);
      j.rdma_height = r1 - r0;
      j.rdma_channels = c8;
      j.src = ba.addr(a) + skip;
      j.ew_base = rkAbs ? j.src : d.operand ? bb.addr(b) + (d.packed_operand ? r0 * unsigned(d.w) * 2 : skip) : 0;
      j.ew_surf_stride = d.operand ? (d.packed_operand ? 0 : plane) : 0;
      j.erdma = d.operand || i8outConv;
      j.surf_notch = (unsigned(d.h) - (r1 - r0)) * unsigned(d.w) * 16;
      if (i8inConv) {
        // 16 input channels in the dense [C/16][H][W][16] layout: the RDMA
        // channel field 16 (channels - 1) reads the two halves itself and
        // the task writes exactly its two fp16 output surfaces.
        j.channels = 16;
        j.orig_channels = 16;
        j.rdma_channels = 16;
        j.rk_rdma_channels = 0;
        j.src = ba.addr(a) + skip + size_t(g) * surfBytes;
        j.dst = bo.addr(out) + skip + 2 * size_t(g) * surfBytes;
      } else if (i8outConv) {
        j.channels = 16;
        j.orig_channels = 16;
        j.rdma_channels = 16;
        j.src = ba.addr(a) + skip + 2 * size_t(g) * surfBytes;
        j.dst = bo.addr(out) + skip + size_t(g) * surfBytes;
        j.surf_notch += plane * 16;
        j.erdma = true;
        j.ew_base = j.src + surfBytes;
        j.ew_surf_stride = 2 * plane;
      }
      j.rk_channel_cfg = i8inConv ? 0x0710u : 0x0f00u;
      j.rk_bn_cfg = 0x903;
      j.rk_relu = false;
      // From the end of one output surface to the next: what the other core writes of it.
      j.rk_40b8 = plane - (r1 - r0) * unsigned(d.w);
      j.rk_40c0 = 0x04440000u;
      j.rk_40c8 = 0;
      j.rk_40cc = 0;
      j.rk_40d0 = 0x0040ffffu;
      j.rk_4024 = 0;
      // Precisions: codes 0 int8, 1 int16, 2 fp16, 3 bf16
      const uint32_t inP = (d.data_format >> 26) & 7u;
      // EW stage translation (RK3588 EW_CFG fields -> RK3576 encoding)
      const uint32_t ew = d.ew_cfg;
      const bool ew_bypass = (ew & 0x1u) != 0 || (ew & 0x2u) != 0;
      uint32_t rk_ew = 0x010041c1u;
      if (!ew_bypass) {
        if (ew & 0x4u)
          rk_ew = inP == 0 ? 0x810f4094u : 0x010f4194u;
        else {
          // (the same operations by the same numbers: 0 max, 1 min, 2 add, 4 minus, 7 floor, 8 ceil; 5, |a|
          // on an RK3588, gives a as it is, 3 and 6 are others: the constructor's)
          const uint32_t algo = (ew >> 16) & 0xfu;
          rk_ew = (inP == 0 ? 0x8000c0c0u : 0x0000c0c0u) | (algo << 16);
        }
      }
      j.rk_ew_cfg = rk_ew;
      j.rk_relu = ew_bypass ? false : ((ew & 0x200u) == 0u);
      j.rk_4044 = 2u;
      uint32_t default_ow = 0x20000u;
      // (a task moves 16 channels, two output surfaces, however many of them are the tensor's:
      // set for one, 24 channels hang in the second task)
      if (i8inConv) default_ow = 0x00021111u;
      j.rk_bs_ow = default_ow;
      // BS stage: bypassed on RK3576 (its scalar BS ops are folded into BN)
      j.rk_bs_cfg = 0x53u;
      j.rk_table = 0u;
      j.rk_brdma = 0u;
      j.rk_bias = 0u;
      // BN stage: scalar ALU/MUL via table (cfg 0x40, NRDMA mask 0x1a)
      const bool bnPc = bool(pc) || d.bn_mul_operand;
      if (bnPc) {
        j.rk_bn_cfg = 0xa02u;
        j.rk_nrdma = 0x400u;
        static const std::unique_ptr<Buffer> none;
        j.rk_bn_pc = d.bn_mul_operand ? bc.addr(none) : pc.dmaAddr();
        j.rk_bn_table = 0;
        if (rkBsTab) {
          j.rk_bs_cfg = 0x52u;
          j.rk_bs_ow = 0u;
          j.rk_table = rkBsTab.dmaAddr();
          j.rk_brdma = 0x8u;
        }
      } else if (rkBnScalar) {
        j.rk_bn_cfg = 0x40u;
        j.rk_nrdma = 0x1au;
        j.rk_bn_pc = 0;
        j.rk_bn_table = rkBnAddr;
      } else {
        j.rk_bn_cfg = 0x903u;
        j.rk_nrdma = 0u;
        j.rk_bn_pc = 0;
        j.rk_bn_table = 0;
      }
      // EW converter / output converter
      j.ew_cvt_offset = 0;
      j.ew_cvt_scale = 1;
      j.out_offset = d.out_offset;
      j.out_scale = d.out_scale;
      j.out_shift = d.out_shift;
      // RDMA
      j.rk_erdma = (j.erdma ? 0x40000048u : 1u) | (rkBsTab ? 0x40u : 0u);
      uint32_t default_rdm = d.rdma_mode & ~0x7800u;
      if (d.int8_in && !d.int8_out) default_rdm |= 8u;  // signed int8 input
      j.rk_rdma_mode = default_rdm;
      j.rk_40c0 = 0x04440000u;
      j.rk_4024 = 0;
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      tasks.back().core = int(p);
      }
    }
    return tasks;
  }

  std::vector<TaskCommands> commands() const {
    if (d.reduce) return reduceCommands();
    if (dev.isRk3576()) return rk3576Commands();
    const unsigned parts = core == kAllCores ? dev.coreCount() : 1, H = unsigned(d.h);
    std::vector<TaskCommands> tasks;
    for (unsigned p = 0; p < parts; ++p) {
      const unsigned r0 = H * p / parts, r1 = H * (p + 1) / parts;
      if (r1 == r0) continue;
      const unsigned ca = std::max(inAtom(), outAtom());
      const unsigned c8 = divUp(unsigned(d.c), ca) * ca, plane = unsigned(d.w * d.h);
      const uint32_t skip = r0 * unsigned(d.w) * 16;
      DpuJob j;
      j.data_format = d.data_format;
      j.bs_cfg = d.bs_cfg;
      j.bs_alu = d.bs_alu;
      j.bs_mul = d.bs_mul;
      j.bn_cfg = d.bn_cfg;
      j.bn_alu = d.bn_alu;
      j.bn_mul = d.bn_mul;
      j.ew_cfg = d.ew_cfg;
      j.out_scale = d.out_scale;
      j.out_shift = d.out_shift;
      j.out_offset = d.out_offset;
      j.bs_ow_cfg = d.bs_ow_cfg;
      j.brdma_cfg = d.brdma_cfg;
      j.nrdma_cfg = d.nrdma_cfg;
      if (pc || d.bn_mul_operand) {
        // BN multiplies by a value per channel, fp16 from memory (NRDMA; the
        // fp16 PReLU's slopes are read the same way)
        static const std::unique_ptr<Buffer> none;
        j.bn_base = d.bn_mul_operand ? bc.addr(none) : pc.dmaAddr();
        j.bn_mul |= DPU_BN_MUL_CFG_BN_MUL_SRC(1);
        if (!d.nrdma_cfg) j.nrdma_cfg = DPU_RDMA_RDMA_NRDMA_CFG_NRDMA_DATA_USE(4);  // (measured: 1, 2, 3 hang)
      }
      j.rdma_feature_mode = d.rdma_mode;
      j.feature_mode = d.feature_mode;
      j.minmax = d.minmax;
      j.offset_pend = d.offset_pend;
      j.dst = bo.addr(out) + (d.reduce ? r0 * unsigned(d.w) * 16 : skip);
      j.dst_surf_stride = d.reduce ? 0 : plane;
      j.width = unsigned(d.w);
      j.height = r1 - r0;
      j.channels = c8;
      j.orig_channels = unsigned(d.c);
      // int8 in, fp16 out: each 16-channel input surface is two output ones
      // (the vendor runtime's 0x40000000 conversion writes SURFACE_ADD 2x).
      j.surface_add = d.reduce ? 0 : d.int8_in && !d.int8_out ? 2 * plane : plane;
      j.rdma_width = unsigned(d.w);
      j.rdma_height = r1 - r0;
      j.rdma_channels = c8;
      j.src = ba.addr(a) + skip;
      j.erdma = d.operand;
      j.erdma_size = d.erdma_size;
      j.erdma_cfg = d.erdma_cfg;
      j.ew_base = d.operand ? bb.addr(b) + (d.packed_operand ? r0 * unsigned(d.w) * 2 : skip) : 0;
      j.ew_surf_stride = d.operand ? (d.packed_operand ? 0 : plane) : 0;
      j.surf_notch = (unsigned(d.h) - (r1 - r0)) * unsigned(d.w) * 16;
      // fp16 in, int8 out (FEATURE_MODE COMB_USE): each int8 surface is two
      // fp16 ones, the even read by MRDMA, the odd by ERDMA one surface on,
      // each stepping over the other's (SURF_NOTCH: one surface more), the
      // EW stage itself bypassed (the vendor runtime's conversion).
      if (d.int8_out && !d.int8_in) {
        j.surf_notch += plane * 16;
        j.erdma = true;
        j.erdma_size = 2;
        j.ew_base = ba.addr(a) + skip + plane * 16;
        j.ew_surf_stride = 2 * plane;
      }
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      tasks.back().core = int(p);
    }
    return tasks;
  }
  bool dirty = true;  // the own chain, built at the next run (in a Model it is never used)
  void compile() { dirty = true; }
  void build() {
    chain = chainFor(dev, core, commands());
    dirty = false;
  }
};

DpuOp::DpuOp(const Device& dev, const DpuOpDesc& desc, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.d = desc;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core, dev);
  if (desc.h <= 0 || desc.w <= 0 || desc.c <= 0) fail("empty shape");
  if (dev.isRk3576() && desc.operand && (desc.ew_cfg & 0x7u) == 0) {
    const uint32_t algo = (desc.ew_cfg >> 16) & 0xfu;
    if (algo == 5 && desc.bs_cfg == 0x53 && desc.bn_cfg == 0x53 && !desc.int8_in && !desc.int8_out) {
      p.rkAbs = true;
      p.d.bs_cfg = 0x42, p.d.bs_mul = 0xbc000000u;  // times -1
      p.d.ew_cfg &= ~0xf0000u;
    } else if (algo == 3 || algo == 5 || algo == 6 || algo > 8) {
      fail("RK3576: element-wise operation " + std::to_string(algo) + " has no counterpart there");
    }
  }
  if (desc.reduce && desc.h == 1 && desc.w > 0 && desc.c > 0) p.allocRkReduceScratch();
  if (!desc.bn_mul_pc.empty()) {
    if (desc.bn_mul_pc.size() != size_t(desc.c) || desc.int8_in || desc.int8_out || desc.reduce)
      fail("DpuOp: a per-channel multiply needs one value per channel, 16-bit tensors");
    const size_t n = divUp(unsigned(desc.c), 8u) * 8;
    p.pc = detail::constAlloc(dev, n * 2, p.mask);
    uint16_t* v = p.pc.as<uint16_t>();
    for (size_t k = 0; k < n; ++k) v[k] = k < desc.bn_mul_pc.size() ? toHalf(desc.bn_mul_pc[k]) : 0;
    p.pc.syncToDevice();
  }
  p.buildRkTables();
  p.compile();
}
DpuOp::~DpuOp() = default;
DpuOp::DpuOp(DpuOp&&) noexcept = default;
DpuOp& DpuOp::operator=(DpuOp&&) noexcept = default;

void DpuOp::bindInput(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->bytes(), "input");
  p_->ba = {buffer, buffer ? offset : 0};
  p_->compile();
}
void DpuOp::bindOperand(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->d.packed_operand ? size_t(2) * p_->d.h * p_->d.w : p_->bytes(), "operand");
  p_->bb = {buffer, buffer ? offset : 0};
  p_->compile();
}
void DpuOp::bindChannelOperand(const Buffer* buffer, size_t offset) {
  if (!p_->d.bn_mul_operand) fail("DpuOp: no per-channel operand to bind");
  checkBind(buffer, offset, size_t(divUp(unsigned(p_->d.c), 8u)) * 16, "channel operand");
  p_->bc = {buffer, buffer ? offset : 0};
  p_->compile();
}
void DpuOp::bindOutput(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->outBytes(), "output");
  p_->bo = {buffer, buffer ? offset : 0};
  p_->compile();
}
void DpuOp::run() {
  Impl& p = *p_;
  if (!p.ba.buf || (p.d.operand && !p.bb.buf) || (p.d.bn_mul_operand && !p.bc.buf) || !p.bo.buf)
    fail("DpuOp: bind its tensors before running it");
  if (p.dirty) p.build();
  p.last_us = runTimed(p.dev, p.chain, p.core);
  p.bo.buf->syncFromDevice();
}
size_t DpuOp::tensorBytes() const { return p_->bytes(); }
size_t DpuOp::outputBytes() const { return p_->outBytes(); }
std::vector<TaskCommands> DpuOp::commands() const { return p_->commands(); }
const DpuOpDesc& DpuOp::desc() const { return p_->d; }
double DpuOp::lastNpuUs() const { return p_->last_us; }

// --------------------------------------------------------------- Upsample --

struct Upsample::Impl {
  Device dev;
  UpsampleDesc d;
  int core = 0;  // 0..2, or kAllCores
  uint32_t mask = 1;
  std::unique_ptr<Buffer> in, out;
  Binding bi, bo;
  mutable std::unique_ptr<Conv2d> warm;
  mutable std::vector<TaskCommands> warmCmds;
  detail::Chain chain;
  double last_us = 0;
  explicit Impl(const Device& dv) : dev(dv) {}

  unsigned surfaces() const { return divUp(unsigned(d.c), d.fp16 ? 8u : kAtom); }
  size_t inBytes() const { return size_t(surfaces()) * kAtom * d.h * d.w; }
  size_t outBytes() const { return size_t(surfaces()) * kAtom * 4 * d.h * d.w; }

  // One task per 16-channel surface. The read DMA unpools 2x2 (each input
  // pixel to two columns and, as a second 16-byte half of the DPU's 16
  // int16 "channels", two rows); the DPU, in int16 precision, writes the
  // second half one row lower (surface stride = one output row) and skips a
  // row after each line (notch), so the two halves interleave into rows.
  std::vector<TaskCommands> commands() const {
    const unsigned W = unsigned(d.w), H = unsigned(d.h), OW = 2 * W, OH = 2 * H;
    std::vector<TaskCommands> tasks;
    for (unsigned s = 0; s < surfaces(); ++s) {
      DpuJob j;
      j.data_format = 0x04000000;  // IN_PRECISION 1: int16
      j.dst = bo.addr(out) + s * OW * OH * kAtom;
      j.dst_surf_stride = OW;
      j.width = OW;
      j.height = H;
      j.notch = DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_1(OW) | DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_0(OW);
      j.channels = j.orig_channels = 16;
      j.bs_ow_cfg = 0x126;
      j.surface_add = OW * OH;
      j.rdma_width = W;
      j.rdma_height = H;
      j.rdma_channels = 8;
      j.src = bi.addr(in) + s * W * H * kAtom;
      j.rdma_feature_mode = 0xf801;  // IN_PRECISION 1, burst 15, from memory
      // UNPOOLING_EN, kernel 2x2, stride 2x2 (fields hold n - 1).
      j.src_dma_cfg = DPU_RDMA_RDMA_SRC_DMA_CFG_UNPOOLING_EN(1) | DPU_RDMA_RDMA_SRC_DMA_CFG_KERNEL_STRIDE_HEIGHT(1) |
                      DPU_RDMA_RDMA_SRC_DMA_CFG_KERNEL_STRIDE_WIDTH(1) | DPU_RDMA_RDMA_SRC_DMA_CFG_KERNEL_HEIGHT(1) |
                      DPU_RDMA_RDMA_SRC_DMA_CFG_KERNEL_WIDTH(1);
      if (dev.isRk3576()) {
        j.rk3576 = true;
        j.rk_data_format = 0;
        j.rk_channel_cfg = 0x0700;
        j.rk_bs_cfg = 0x53;
        j.rk_4044 = 2;
        j.rk_bs_ow = 0x00020111;
        j.rk_bn_cfg = 0x903;
        j.rk_ew_cfg = 0x010041c1;
        j.rk_relu = false;
        j.rk_40b8 = OW;
        j.rk_40c0 = 0x04440000;
        j.rk_40c8 = j.rk_40cc = 0;
        j.rk_40d0 = 0x0040ffff;
        j.rk_table = 0;
        j.rk_brdma = 0;
        j.rk_erdma = 1;
        j.rk_rdma_mode = 0x00020009;
        j.rk_rdma_channels = 4;
        j.out_offset = 0;
        j.out_scale = 0x10001;
        j.out_shift = 0;
        j.ew_cvt_offset = 0;
        j.ew_cvt_scale = 1;
      }
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      // On all cores, the surfaces in three contiguous groups.
      if (core == kAllCores) tasks.back().core = int(s * unsigned(dev.coreCount()) / surfaces());
    }
    // RK3576: a conv task following an int16 DPU-only task writes the tail
    // bytes of each output surface wrong (and the first conv task after it
    // absorbs/clears that state). A tiny dummy conv after the real tasks
    // absorbs it so the next layer's convolution is exact.
    if (dev.isRk3576()) {
      if (!warm) {
        Conv2dDesc wd;
        wd.in_h = 2;
        wd.in_w = 16;
        wd.in_c = 16;
        wd.out_c = 16;
        wd.kernel_h = wd.kernel_w = 1;
        wd.stride = 1;
        wd.input = {1.0f, 128};
        wd.weight = {1.0f, 128};
        wd.output = {1.0f, 128};
        wd.pack_rows = false;
        const std::vector<uint8_t> ww(16 * 16, 128);
        warm = std::make_unique<Conv2d>(dev, wd, ww.data(), nullptr, core);
        warmCmds = warm->commands();
      }
      for (const TaskCommands& t : warmCmds) tasks.push_back(t);
    }
    return tasks;
  }

  bool dirty = true;  // the own chain, built at the next run (in a Model it is never used)
  void compile() { dirty = true; }
  void build() {
    chain = chainFor(dev, core, commands());
    dirty = false;
  }
};

Upsample::Upsample(const Device& dev, const UpsampleDesc& desc, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.d = desc;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core, dev);
  if (desc.h <= 0 || desc.w <= 0 || desc.c <= 0) fail("empty shape");
  p.compile();
}

Upsample::~Upsample() = default;
Upsample::Upsample(Upsample&&) noexcept = default;
Upsample& Upsample::operator=(Upsample&&) noexcept = default;

void Upsample::run(const uint8_t* in, uint8_t* out) {
  Impl& p = *p_;
  ownAll(p, {{&p.in, p.inBytes()}, {&p.out, p.outBytes()}});
  if (p.bi.buf) {
    p.bi = {};
    p.compile();
  }
  toNpu(in, p.in->as<int8_t>(), p.d.h, p.d.w, p.d.c, 0);
  p.in->syncToDevice();
  run();
  readOutput(out);
}

void Upsample::bindInput(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->inBytes(), "input");
  p_->bi = {buffer, buffer ? offset : 0};
  p_->compile();
}
void Upsample::bindOutput(const Buffer* buffer, size_t offset) {
  checkBind(buffer, offset, p_->outBytes(), "output");
  p_->bo = {buffer, buffer ? offset : 0};
  p_->compile();
}

void Upsample::run() {
  Impl& p = *p_;
  if (!p.bi.buf || !p.bo.buf) ownAll(p, {{&p.in, p.inBytes()}, {&p.out, p.outBytes()}});
  if (p.dirty) p.build();
  p.last_us = runTimed(p.dev, p.chain, p.core);
  (p.bo.buf ? *p.bo.buf : *p.out).syncFromDevice();
}

void Upsample::readOutput(uint8_t* out) const {
  const Impl& p = *p_;
  const Buffer& buf = p.bo.buf ? *p.bo.buf : *p.out;
  fromNpu(buf.as<const int8_t>() + p.bo.off, out, 2 * p.d.h, 2 * p.d.w, p.d.c);
}

size_t Upsample::inputBytes() const { return p_->inBytes(); }
size_t Upsample::outputBytes() const { return p_->outBytes(); }
std::vector<TaskCommands> Upsample::commands() const {
  Impl& p = const_cast<Impl&>(*p_);
  if (!p.bi.buf || !p.bo.buf) ownAll(p, {{&p.in, p.inBytes()}, {&p.out, p.outBytes()}});
  return p_->commands();
}
const UpsampleDesc& Upsample::desc() const { return p_->d; }
double Upsample::lastNpuUs() const { return p_->last_us; }

}  // namespace rcdl::npu

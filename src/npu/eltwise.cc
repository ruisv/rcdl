// SPDX-License-Identifier: Apache-2.0
//
// DPU-only layers (Add, Upsample). Mesa's rocket driver has neither; the
// register sequences follow the vendor runtime's tasks for YOLOv8n's C2f
// residual and its nearest-neighbour Resize, read back from its submissions,
// with RCDL's own requantization, and are checked against CPU references.
#include "rcdl/npu/eltwise.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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
};

void emitDpuJob(std::vector<uint64_t>& r, const DpuJob& j) {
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
  t.enable_mask = 0x18;  // DPU and DPU_RDMA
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
  return core == kAllCores ? detail::buildSteps(dev, {tasks}) : detail::buildChain(dev, coreMaskOf(core), tasks);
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
  explicit Impl(const Device& dv) : dev(dv) {}

  unsigned cpa() const { return d.fp16 ? 8u : kAtom; }  // channels per 16-byte atom
  size_t bytes() const { return size_t(divUp(unsigned(d.c), cpa())) * 16 * d.h * d.w; }

  std::vector<TaskCommands> commands() const {
    // One task, or on all cores one row band per core. One row past the
    // DPU's 13-bit width (a 1-D sequence: Kokoro's 61441 positions): column
    // bands, each a slice of every surface, on the cores in turn.
    const unsigned parts = core == kAllCores ? 3 : 1, H = unsigned(d.h), W = unsigned(d.w);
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
                 (d.mul ? DPU_EW_CFG_EW_OP_TYPE(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) : DPU_EW_CFG_EW_ALU_ALGO(2));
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
  if (core < 0 || core > kAllCores) fail("core must be 0, 1, 2 or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core);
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
  double last_us = 0;
  explicit Impl(const Device& dv) : dev(dv) {}

  unsigned inAtom() const { return d.int8_in ? 16u : 8u; }   // channels per 16-byte atom
  unsigned outAtom() const { return d.int8_out ? 16u : 8u; }
  // The channels it moves: a conversion between int8 and fp16 moves them in
  // whole int8 surfaces (16), so an fp16 side of 88 channels reads or writes
  // 96 (measured: a write past the tensor faulted the job).
  unsigned movedChannels() const { return divUp(unsigned(d.c), std::max(inAtom(), outAtom())) * std::max(inAtom(), outAtom()); }
  size_t bytes() const { return size_t(movedChannels() / inAtom()) * 16 * d.h * d.w; }
  // (a reduction writes whole 16-byte cells: the last one past the width too)
  size_t outBytes() const {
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
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      tasks.back().core = core == kAllCores ? int(k % 3) : 0;
    }
    return tasks;
  }

  std::vector<TaskCommands> commands() const {
    if (d.reduce) return reduceCommands();
    const unsigned parts = core == kAllCores ? 3 : 1, H = unsigned(d.h);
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
  if (core < 0 || core > kAllCores) fail("core must be 0, 1, 2 or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core);
  if (desc.h <= 0 || desc.w <= 0 || desc.c <= 0) fail("empty shape");
  if (!desc.bn_mul_pc.empty()) {
    if (desc.bn_mul_pc.size() != size_t(desc.c) || desc.int8_in || desc.int8_out || desc.reduce)
      fail("DpuOp: a per-channel multiply needs one value per channel, 16-bit tensors");
    const size_t n = divUp(unsigned(desc.c), 8u) * 8;
    p.pc = detail::constAlloc(dev, n * 2, p.mask);
    uint16_t* v = p.pc.as<uint16_t>();
    for (size_t k = 0; k < n; ++k) v[k] = k < desc.bn_mul_pc.size() ? toHalf(desc.bn_mul_pc[k]) : 0;
    p.pc.syncToDevice();
  }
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
      std::vector<uint64_t> w;
      emitDpuJob(w, j);
      tasks.push_back(dpuTask(std::move(w)));
      // On all cores, the surfaces in three contiguous groups.
      if (core == kAllCores) tasks.back().core = int(s * 3 / surfaces());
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
  if (core < 0 || core > kAllCores) fail("core must be 0, 1, 2 or kAllCores");
  p.core = core;
  p.mask = coreMaskOf(core);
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

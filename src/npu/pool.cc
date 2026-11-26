// SPDX-License-Identifier: Apache-2.0
//
// Max pooling on the PPU. Mesa's rocket driver has no PPU support; the
// register sequence is the one the vendor runtime writes for ResNet18's
// 3x3 stride-2 max pool (read back from its submissions and checked against
// a CPU reference on every output byte).
#include "rcdl/npu/pool.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>

#include "rcdl/core/status.h"
#include "regs.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

using namespace regs;

namespace {

constexpr unsigned kAtom = 16;  // int8 channels per feature atomic

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu pool: " + msg); }

unsigned divUp(unsigned v, unsigned d) { return (v + d - 1) / d; }

}  // namespace

struct Pool2d::Impl {
  Device dev;
  Pool2dDesc d;
  uint32_t core_mask = 1;
  unsigned surfaces = 0;   // channel groups of 16
  unsigned pad_bottom = 0, pad_right = 0;  // as far as the output reaches
  std::unique_ptr<Buffer> input, output, regcmd, taskbuf;
  const Buffer* in_buf = nullptr;
  size_t in_off = 0;
  const Buffer* out_buf = nullptr;
  size_t out_off = 0;
  double last_npu_us = 0;

  explicit Impl(const Device& device) : dev(device) {}

  size_t inputBytes() const { return size_t(surfaces) * kAtom * d.in_h * d.in_w; }
  size_t outputBytes() const { return size_t(surfaces) * kAtom * d.outH() * d.outW(); }
  uint32_t inAddr() const { return in_buf ? uint32_t(in_buf->dmaAddr() + in_off) : input->dmaAddr(); }
  uint32_t outAddr() const {
    return out_buf ? uint32_t(out_buf->dmaAddr() + out_off) : output->dmaAddr();
  }
  const Buffer& outBuffer() const { return out_buf ? *out_buf : *output; }

  std::vector<TaskCommands> commands() const {
    std::vector<uint64_t> r;
    auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
      r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
    };
    auto emit = [&](uint32_t reg, uint32_t value) { raw(targetOf(reg) + 1, reg, value); };
    const unsigned W = d.in_w, H = d.in_h, C = d.channels, OW = d.outW(), OH = d.outH();
    const uint32_t pp = 0xe;  // POINTER_PP_MODE | EXECUTER_PP_EN | POINTER_PP_EN
    emit(REG_PPU_S_POINTER, pp);
    emit(REG_PPU_RDMA_RDMA_S_POINTER, pp);
    emit(REG_PPU_DATA_CUBE_IN_WIDTH, W - 1);
    emit(REG_PPU_DATA_CUBE_IN_HEIGHT, H - 1);
    emit(REG_PPU_DATA_CUBE_IN_CHANNEL, C - 1);
    emit(REG_PPU_DATA_CUBE_OUT_WIDTH, OW - 1);
    emit(REG_PPU_DATA_CUBE_OUT_HEIGHT, OH - 1);
    emit(REG_PPU_DATA_CUBE_OUT_CHANNEL, C - 1);
    // Input from memory (PPU_RDMA, not flying in from the DPU), max.
    emit(REG_PPU_OPERATION_MODE_CFG,
         PPU_OPERATION_MODE_CFG_FLYING_MODE(1) | PPU_OPERATION_MODE_CFG_POOLING_METHOD(1));
    emit(REG_PPU_POOLING_KERNEL_CFG, PPU_POOLING_KERNEL_CFG_KERNEL_STRIDE_HEIGHT(d.stride - 1) |
                                         PPU_POOLING_KERNEL_CFG_KERNEL_STRIDE_WIDTH(d.stride - 1) |
                                         PPU_POOLING_KERNEL_CFG_KERNEL_HEIGHT(d.kernel_h - 1) |
                                         PPU_POOLING_KERNEL_CFG_KERNEL_WIDTH(d.kernel_w - 1));
    emit(REG_PPU_RECIP_KERNEL_WIDTH, 0);
    emit(REG_PPU_RECIP_KERNEL_HEIGHT, 0);
    emit(REG_PPU_POOLING_PADDING_CFG,
         PPU_POOLING_PADDING_CFG_PAD_TOP(d.pad_top) | PPU_POOLING_PADDING_CFG_PAD_LEFT(d.pad_left) |
             PPU_POOLING_PADDING_CFG_PAD_BOTTOM(pad_bottom) |
             PPU_POOLING_PADDING_CFG_PAD_RIGHT(pad_right));
    emit(REG_PPU_PADDING_VALUE_1_CFG, 0);
    emit(REG_PPU_PADDING_VALUE_2_CFG, 0);
    // Addresses and strides are bytes (16-byte aligned: the low 4 bits of
    // these registers are not fields).
    emit(REG_PPU_DST_BASE_ADDR, outAddr());
    emit(REG_PPU_DST_SURF_STRIDE, OW * OH * kAtom);
    emit(REG_PPU_DATA_FORMAT, OW * OH * kAtom);  // INDEX_ADD: the vendor runtime's value
    emit(REG_PPU_MISC_CTRL, PPU_MISC_CTRL_BURST_LEN(3));
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_WIDTH, W - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_HEIGHT, H - 1);
    emit(REG_PPU_RDMA_RDMA_CUBE_IN_CHANNEL, C - 1);
    emit(REG_PPU_RDMA_RDMA_SRC_BASE_ADDR, inAddr());
    emit(REG_PPU_RDMA_RDMA_SRC_LINE_STRIDE, W * kAtom);
    emit(REG_PPU_RDMA_RDMA_SRC_SURF_STRIDE, W * H * kAtom);
    emit(REG_PPU_RDMA_RDMA_DATA_FORMAT, PPU_RDMA_RDMA_DATA_FORMAT_IN_PRECISION(1));
    // PC tail; op_en for the PPU and its RDMA (0x60, as the vendor runtime).
    emit(REG_PC_BASE_ADDRESS, 0);
    emit(REG_PC_REGISTER_AMOUNTS, 0);
    r.push_back(0x0041000000000000ull);
    raw(0x81, REG_PC_OPERATION_ENABLE, 0x60);

    TaskCommands t;
    t.words = std::move(r);
    t.enable_mask = 0x60;
    t.int_mask = abi::kIntPpu;
    return {t};
  }

  void compile() {
    detail::Chain c = detail::buildChain(dev, core_mask, commands());
    regcmd = std::move(c.regcmd);
    taskbuf = std::move(c.taskbuf);
  }

  void submit() {
    const auto t0 = std::chrono::steady_clock::now();
    dev.submit(*taskbuf, 1, core_mask);
    last_npu_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    outBuffer().syncFromDevice();
  }
};

Pool2d::Pool2d(const Device& dev, const Pool2dDesc& desc, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.d = desc;
  const Pool2dDesc& d = p.d;
  if (core < 0 || core > 2) fail("core must be 0, 1 or 2");
  p.core_mask = 1u << core;
  if (d.in_h <= 0 || d.in_w <= 0 || d.channels <= 0) fail("empty shape");
  if (d.kernel_h < 1 || d.kernel_h > 16 || d.kernel_w < 1 || d.kernel_w > 16)
    fail("kernel must be 1..16");
  if (d.stride < 1 || d.stride > 16) fail("stride must be 1..16");
  if (d.pad_top < 0 || d.pad_left < 0 || d.pad_bottom < 0 || d.pad_right < 0 || d.pad_top > 7 ||
      d.pad_left > 7 || d.pad_bottom > 7 || d.pad_right > 7)
    fail("padding must be 0..7");
  if (d.pad_top >= d.kernel_h || d.pad_left >= d.kernel_w || d.pad_bottom >= d.kernel_h ||
      d.pad_right >= d.kernel_w)
    fail("padding must be smaller than the kernel (a window of padding only has no maximum)");
  if (d.outH() <= 0 || d.outW() <= 0) fail("kernel larger than the padded input");
  p.surfaces = divUp(unsigned(d.channels), kAtom);
  // Only the padding the last window reaches is programmed (the vendor
  // runtime gives 112 -> 56 with k3 s2 a top/left pad of 1 and none below).
  p.pad_bottom = unsigned(std::max(0, (d.outH() - 1) * d.stride + d.kernel_h - d.in_h - d.pad_top));
  p.pad_right = unsigned(std::max(0, (d.outW() - 1) * d.stride + d.kernel_w - d.in_w - d.pad_left));
  p.input = std::make_unique<Buffer>(dev, p.inputBytes(), Buffer::kCacheable, p.core_mask);
  p.output = std::make_unique<Buffer>(dev, p.outputBytes(), Buffer::kCacheable, p.core_mask);
  p.output->syncToDevice();  // no dirty zero lines over what the NPU writes (see Conv2d)
  p.compile();
}

Pool2d::~Pool2d() = default;
Pool2d::Pool2d(Pool2d&&) noexcept = default;
Pool2d& Pool2d::operator=(Pool2d&&) noexcept = default;

void Pool2d::run(const uint8_t* in, uint8_t* out) {
  Impl& p = *p_;
  const Pool2dDesc& d = p.d;
  if (p.in_buf) bindInput(nullptr);
  const unsigned H = d.in_h, W = d.in_w, C = d.channels;
  int8_t* dst = p.input->as<int8_t>();
  const int8_t pad = int8_t(d.quant.zero_point - 0x80);
  for (unsigned g = 0; g < p.surfaces; ++g)
    for (unsigned y = 0; y < H; ++y)
      for (unsigned x = 0; x < W; ++x) {
        const uint8_t* src = in + (size_t(y) * W + x) * C;
        int8_t* o = dst + ((size_t(g) * H + y) * W + x) * kAtom;
        for (unsigned c = 0; c < kAtom; ++c) {
          const unsigned ch = g * kAtom + c;
          o[c] = ch < C ? int8_t(int(src[ch]) - 0x80) : pad;
        }
      }
  p.input->syncToDevice();
  p.submit();
  readOutput(out);
}

void Pool2d::bindInput(const Buffer* buffer, size_t offset) {
  Impl& p = *p_;
  if (buffer && (offset > buffer->size() || buffer->size() - offset < p.inputBytes()))
    fail("bound input is smaller than the pool reads");
  p.in_buf = buffer;
  p.in_off = buffer ? offset : 0;
  p.compile();
}

void Pool2d::bindOutput(const Buffer* buffer, size_t offset) {
  Impl& p = *p_;
  if (buffer && (offset > buffer->size() || buffer->size() - offset < p.outputBytes()))
    fail("bound output is smaller than the pool writes");
  p.out_buf = buffer;
  p.out_off = buffer ? offset : 0;
  p.compile();
}

void Pool2d::run() { p_->submit(); }

void Pool2d::readOutput(uint8_t* out) const {
  const Impl& p = *p_;
  const Pool2dDesc& d = p.d;
  const int8_t* base = p.outBuffer().as<int8_t>();
  if (!base) fail("the output buffer has no CPU mapping");
  const int8_t* raw = base + p.out_off;
  const unsigned OH = d.outH(), OW = d.outW(), C = d.channels;
  for (unsigned y = 0; y < OH; ++y)
    for (unsigned x = 0; x < OW; ++x)
      for (unsigned c = 0; c < C; ++c)
        out[(size_t(y) * OW + x) * C + c] =
            uint8_t(int(raw[((size_t(c / kAtom) * OH + y) * OW + x) * kAtom + c % kAtom]) + 0x80);
}

size_t Pool2d::inputBytes() const { return p_->inputBytes(); }
size_t Pool2d::outputBytes() const { return p_->outputBytes(); }
std::vector<TaskCommands> Pool2d::commands() const { return p_->commands(); }
const Pool2dDesc& Pool2d::desc() const { return p_->d; }
double Pool2d::lastNpuUs() const { return p_->last_npu_us; }

}  // namespace rcdl::npu

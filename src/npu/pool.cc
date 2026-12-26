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

#include "ppu_emit.h"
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
  int core = 0;  // 0..2, or kAllCores
  uint32_t core_mask = 1;
  unsigned parts = 1;  // channel groups, one per core
  unsigned pad_bottom = 0;  // as far as the last window reaches
  unsigned surfaces = 0;   // channel groups of 16
  std::unique_ptr<Buffer> input, output;
  detail::Chain chain;
  bool dirty = true;  // the own chain needs (re)building: at the next run (see Conv2d::Impl::compiled)
  const Buffer* in_buf = nullptr;
  size_t in_off = 0;
  const Buffer* out_buf = nullptr;
  size_t out_off = 0;
  double last_npu_us = 0;

  explicit Impl(const Device& device) : dev(device) {}

  // Channels per 16-byte atom: 16 int8, 8 fp16. A surface is one atom per pixel.
  unsigned cpa() const { return d.fp16 ? 8u : kAtom; }
  size_t inputBytes() const { return size_t(surfaces) * kAtom * d.in_h * d.in_w; }
  size_t outputBytes() const { return size_t(surfaces) * kAtom * d.outH() * d.outW(); }
  // Unbound, the pool's own buffers, allocated when first needed (a Model
  // binds every tensor).
  uint32_t inAddr() const {
    return in_buf ? uint32_t(in_buf->dmaAddr() + in_off) : input ? input->dmaAddr() : 0;
  }
  uint32_t outAddr() const {
    return out_buf ? uint32_t(out_buf->dmaAddr() + out_off) : output ? output->dmaAddr() : 0;
  }
  void ownBuffers() {
    if (input) return;
    input = std::make_unique<Buffer>(dev, inputBytes(), Buffer::kCacheable, core_mask);
    output = std::make_unique<Buffer>(dev, outputBytes(), Buffer::kCacheable, core_mask);
    output->syncToDevice();  // no dirty zero lines over what the NPU writes (see Conv2d)
    compile();
  }
  const Buffer& outBuffer() const {
    if (!out_buf) const_cast<Impl*>(this)->ownBuffers();
    return out_buf ? *out_buf : *output;
  }

  std::vector<TaskCommands> commands() const {
    // Column slices of at most maxPoolTaskWidth() outputs, each reading the
    // input columns its windows cover, in the vendor runtime's way. On all
    // cores each core pools a contiguous group of the 16-channel surfaces,
    // at full height: row bands would be shorter than the unit handles (a
    // band of 4 input rows for a 3x3/2 pool hangs it, one of 6 rows under a
    // 7x7 window writes past the tensor; measured).
    const unsigned OW = unsigned(d.outW()), OH = unsigned(d.outH()), W = unsigned(d.in_w), H = unsigned(d.in_h);
    const unsigned s = unsigned(d.stride), kw = unsigned(d.kernel_w), pl = unsigned(d.pad_left);
    // Balanced slices (20 columns as 10 + 10, as the vendor runtime does): a
    // sliver of one or two columns hangs the unit.
    // Only the rows the windows reach, as with the columns: a row the last
    // window leaves out (5x5/2 over 80 rows uses 79) stays in the unit, and
    // the next pool of a later task hangs (measured: after 5x5/2 over 80x59,
    // 80x60, 60x80 or 40x80; not after 79x60 or 81x61, nor over 40 columns).
    const unsigned rows =
        unsigned(std::min(int(H), int((OH - 1) * s) - int(d.pad_top) + int(d.kernel_h)));
    const unsigned limit = std::min(OW, detail::maxPoolTaskWidth(unsigned(d.kernel_h), s));
    const unsigned n_slices = (OW + limit - 1) / limit;
    const unsigned slice = (OW + n_slices - 1) / n_slices;
    std::vector<TaskCommands> tasks;
    for (unsigned g = 0; g < parts; ++g) {
      const unsigned s0 = surfaces * g / parts, s1 = surfaces * (g + 1) / parts;
      if (s1 == s0) continue;
      const unsigned channels = std::min(unsigned(d.channels), s1 * cpa()) - s0 * cpa();
      for (unsigned o0 = 0; o0 < OW; o0 += slice) {
        const unsigned o1 = std::min(OW, o0 + slice);
        const int first = int(o0 * s) - int(pl);                    // first input column, maybe padding
        const int last = int((o1 - 1) * s) - int(pl) + int(kw) - 1;  // last one
        const unsigned i0 = unsigned(std::max(first, 0)), i1 = unsigned(std::min(last, int(W) - 1));
        std::vector<uint64_t> r;
        detail::PpuJob j;
        j.in_w = i1 - i0 + 1;
        j.in_h = rows;
        j.src_rows = H;
        j.channels = channels;
        j.fp16 = d.fp16;
        j.out_w = o1 - o0;
        j.out_h = OH;
        j.kernel_w = kw;
        j.kernel_h = unsigned(d.kernel_h);
        j.stride = s;
        j.pad_top = unsigned(d.pad_top);
        j.pad_left = unsigned(std::max(-first, 0));
        j.pad_bottom = pad_bottom;
        j.pad_right = unsigned(std::max(last - int(W) + 1, 0));
        j.in_addr = inAddr() + s0 * H * W * kAtom + i0 * kAtom;
        j.out_addr = outAddr() + s0 * OH * OW * kAtom + o0 * kAtom;
        j.src_line_px = W;
        j.dst_line_px = OW;
        j.rk3576 = dev.isRk3576();
        detail::emitPpu(r, j);
        // PC tail; op_en for the PPU and its RDMA (0x60, as the vendor runtime).
        auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
          r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
        };
        raw(targetOf(REG_PC_BASE_ADDRESS) + 1, REG_PC_BASE_ADDRESS, 0);
        raw(targetOf(REG_PC_REGISTER_AMOUNTS) + 1, REG_PC_REGISTER_AMOUNTS, 0);
        r.push_back(0x0041000000000000ull);
        raw(0x81, REG_PC_OPERATION_ENABLE, 0x60);
        TaskCommands t;
        t.words = std::move(r);
        t.enable_mask = 0x60;
        t.int_mask = abi::kIntPpu;
        t.core = int(g);
        tasks.push_back(std::move(t));
      }
    }
    return tasks;
  }

  void compile() { dirty = true; }
  void build() {
    chain = core == kAllCores ? detail::buildSteps(dev, {commands()}) : detail::buildChain(dev, core_mask, commands());
    dirty = false;
  }

  void submit() {
    if (dirty) build();
    const auto t0 = std::chrono::steady_clock::now();
    detail::runChain(dev, chain, core);
    last_npu_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    outBuffer().syncFromDevice();
  }
};

Pool2d::Pool2d(const Device& dev, const Pool2dDesc& desc, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.d = desc;
  const Pool2dDesc& d = p.d;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  p.core_mask = coreMaskOf(core, dev);
  p.parts = core == kAllCores ? unsigned(dev.coreCount()) : 1u;
  if (d.in_h <= 0 || d.in_w <= 0 || d.channels <= 0) fail("empty shape");
  if (d.kernel_h < 1 || d.kernel_h > 16 || d.kernel_w < 1 || d.kernel_w > 16)
    fail("kernel must be 1..16");
  if (d.stride < 1 || d.stride > 16) fail("stride must be 1..16");
  // (measured on an RK3588 and an RK3576: no end, or wrong values and the next pool wrong too)
  if (d.stride > d.kernel_h || d.stride > d.kernel_w)
    fail("a stride larger than the kernel, which the pooling unit does not do: pool at a smaller stride that divides it, "
         "then take every second (third, ...) value with a 1x1 depthwise convolution");
  if (d.pad_top < 0 || d.pad_left < 0 || d.pad_bottom < 0 || d.pad_right < 0 || d.pad_top > 7 ||
      d.pad_left > 7 || d.pad_bottom > 7 || d.pad_right > 7)
    fail("padding must be 0..7");
  if (d.pad_top >= d.kernel_h || d.pad_left >= d.kernel_w || d.pad_bottom >= d.kernel_h ||
      d.pad_right >= d.kernel_w)
    fail("padding must be smaller than the kernel (a window of padding only has no maximum)");
  if (d.outH() <= 0 || d.outW() <= 0) fail("kernel larger than the padded input");
  p.surfaces = divUp(unsigned(d.channels), p.cpa());
  // Only the padding the last window reaches is programmed (the vendor
  // runtime gives 112 -> 56 with k3 s2 a top/left pad of 1 and none below).
  p.pad_bottom = detail::reachedPad(d.in_h, d.outH(), d.kernel_h, d.stride, d.pad_top);
  p.compile();
}

Pool2d::~Pool2d() = default;
Pool2d::Pool2d(Pool2d&&) noexcept = default;
Pool2d& Pool2d::operator=(Pool2d&&) noexcept = default;

void Pool2d::run(const uint8_t* in, uint8_t* out) {
  Impl& p = *p_;
  const Pool2dDesc& d = p.d;
  p.ownBuffers();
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

void Pool2d::run() {
  if (!p_->in_buf || !p_->out_buf) p_->ownBuffers();
  p_->submit();
}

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
std::vector<TaskCommands> Pool2d::commands() const {
  if (!p_->in_buf || !p_->out_buf) const_cast<Impl&>(*p_).ownBuffers();
  return p_->commands();
}
const Pool2dDesc& Pool2d::desc() const { return p_->d; }
double Pool2d::lastNpuUs() const { return p_->last_npu_us; }

}  // namespace rcdl::npu

// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Convolution lowering for the RK3588 NPU. The convolution-buffer tiling,
// weight / bias packing and register-command sequence are ported from Mesa's
// rocket driver (src/gallium/drivers/rocket/rkt_{task,coefs,regcmd,ml}.c):
//
//   Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
//   SPDX-License-Identifier: MIT
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the "Software"),
//   to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense,
//   and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice (including the next
//   paragraph) shall be included in all copies or substantial portions of the
//   Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
//
// Changes from the Mesa code: width is the fast (innermost) spatial axis and
// height the slow one throughout (Mesa takes TFLite dims[1] as "width", which
// is only right for square tensors); submission goes through the vendor rknpu
// driver's task descriptors instead of the mainline rocket driver; weights too
// large for the convolution buffer are rejected instead of mis-tiled; the
// requantization multiplier is rounded rather than truncated-plus-one; the
// shape-specific workarounds Mesa carries for single MobileNet layers are not
// ported; no spare weight bank is reserved. Image (pixel) input, which reads
// interleaved 8-bit pixels and normalises them in the input converter, is
// RCDL's own, from the vendor runtime's register programming and measurement,
// as are non-square kernels with separate strides across and down, the
// splitting across the three cores, and the row packing of narrow layers.
#include "const_pool.h"
#include "rcdl/npu/conv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>

#include "rcdl/core/status.h"
#include "half.h"
#include "lut.h"
#include "ppu_emit.h"
#include "rcdl/npu/program.h"
#include "regs.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

using namespace regs;

namespace {

// Convolution buffer (CBUF): 12 banks x 256 entries x 128 bytes per core.
constexpr unsigned kCbufBanks = 12;

// CONV_CON3's ATROUS fields: a dilation of d written as d - 1, as NVDLA's
// x/y_dilation_ext (measured: d itself gets every dilated case wrong).
unsigned atrous(int d) { return unsigned(d - 1); }
constexpr unsigned kCbufEntriesPerBank = 256;
constexpr unsigned kCbufEntrySize = 32768 / kCbufEntriesPerBank;
constexpr unsigned kFeatureAtomic = 16;  // int8 channels per feature atomic (C2)
constexpr unsigned kWeightAtomic = 32;
constexpr unsigned kAtomicK = 16;

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu conv: " + msg); }

unsigned alignUp(unsigned v, unsigned a) { return (v + a - 1) / a * a; }
unsigned divUp(unsigned v, unsigned d) { return (v + d - 1) / d; }
int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

/// Bytes of one feature row in the NPU layout ([C/16][H][W][16]).
unsigned lineBytes(unsigned width) { return width * kAtomicK; }

struct Task {
  unsigned top_slice = 0, bottom_slice = 0;
  unsigned pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
  unsigned input_height = 0;  // rows of this task
  unsigned output_width = 0, output_height = 0;
  unsigned input_offset = 0, output_offset = 0;  // bytes into the I/O tensors
  unsigned input_banks = 0, weights_banks = 0;
  unsigned atomic_count = 0;
  int core = 0;               // split across all cores: the core that runs it
  bool first_on_core = true;  // that core's first task of the layer (loads the weights)
  bool reuse = false;         // later tasks of that core keep the weights in the buffer
  unsigned k0 = 0, kn = 0;    // a group of the kernels [k0, k0 + kn); kn 0: all of them
  // A band of columns (a row too wide for the buffer): input columns
  // [x0, x0 + xw), output columns from ox0. xw 0: the whole width.
  unsigned x0 = 0, xw = 0, ox0 = 0;
  unsigned oy0 = 0;  // its first output row
  unsigned set = 0;  // which of Requant::set_mul its BS stage reads
};

}  // namespace

struct Conv2d::Impl {
  Device dev;
  Conv2dDesc user;  // the convolution as asked for (desc())
  Conv2dDesc d;     // the one the NPU runs: `user`, or its row-packed equivalent
  unsigned pack_in = 1, pack_out = 1;  // tensor rows per NPU row of the input / output
  int core = 0;  // 0..2, or kAllCores
  uint32_t core_mask = 1;
  unsigned parts = 1;  // row bands, one per core
  int share = kShareNone;  // on all cores: what core 0 fetches for the others (TaskCommands::share)

  // Derived layout.
  unsigned in_c_aligned = 0;   // input channels padded to the feature atomic
  unsigned w_c = 0;            // weight channels per kernel position (in_c_aligned, or more)
  unsigned out_c_aligned = 0;  // output channels the DPU writes
  unsigned kernels = 0;        // weight kernels (1 when depthwise)
  std::vector<size_t> group_offset;  // byte offset of each group of 32 kernels in the weights
  Requant rq;
  std::vector<int64_t> corrected_bias;  // per output channel, before truncation
  std::vector<Task> tasks;

  // Pixel (image) input: bytes per pixel and pixels per row in memory.
  bool pix = false;
  bool pk = false;  // packed fp16 pixels (Conv2dDesc::packed_input): pix, one 2-byte element each
  unsigned pix_channels = 0, pix_stride = 0;
  unsigned pbpp() const { return pk ? 2u : pix_channels; }  // bytes per pixel
  PixelConvert pc;

  detail::ConstSlice weights, biases;  // (slices of shared buffers: const_pool.h)
  std::unique_ptr<Buffer> input, output, addend;
  detail::Chain chain;               // the layer on its own (table loads included)
  std::vector<uint32_t> task_words;  // regcmd words per task, incl. 4-word tail
  // The layer's own chain, built when it first runs on its own: in a Model
  // the program takes commands() and the chain (one more NPU buffer per
  // layer: thousands for a transformer) would never be used.
  bool compiled = false;

  // Addresses the register commands carry, re-pointed by the bind*() calls.
  enum Role { kInput, kOutput, kAddend };
  struct Patch {
    size_t byte_offset;  // of the command word in the regcmd buffer
    Role role;
    uint32_t extra;      // added to the role's base address
  };
  std::vector<Patch> patches;
  struct Binding {
    const Buffer* buffer = nullptr;  // nullptr = the convolution's own buffer
    size_t offset = 0;
  };
  Binding bound_in, bound_out, bound_add;
  double last_npu_us = 0;

  Impl(const Device& device) : dev(device) {}

  // The element: 1 byte (int8) or 2 (fp16). A 16-byte feature atom holds
  // fa() channels; the CORE writes wa() output channels at a time (two
  // surfaces), and the weights come in groups of wa() kernels.
  unsigned eb() const { return d.fp16 ? 2 : 1; }
  /// Conv2dDesc::int4: elements of 4 bits (32 channels a 16-byte atom), 64
  /// kernels a group, int16 out.
  bool i4() const { return !d.fp16 && d.int4; }
  unsigned ebits() const { return d.fp16 ? 16 : i4() ? 4 : 8; }
  size_t bytesOf(size_t n) const { return n * ebits() / 8; }  // n elements
  unsigned fa() const { return 128 / ebits(); }
  unsigned wa() const { return d.fp16 ? 16 : i4() ? 64 : 32; }
  /// int8 with Conv2dDesc::float_output: 4-byte outputs, 4 channels a
  /// 16-byte cell (the DPU writes 8 such surfaces per group of 32).
  bool f32out() const { return !d.fp16 && d.float_output; }
  unsigned oc2() const { return f32out() ? 4 : i4() ? 8 : fa(); }  // output channels per 16-byte cell
  unsigned oeb() const { return f32out() ? 4 : i4() ? 2 : eb(); }  // output element bytes
  /// The 16-bit format's precision code: 2 fp16, 3 bf16.
  unsigned prec() const { return d.bf16 ? 3u : 2u; }
  bool f16() const { return d.fp16; }
  bool preluOn() const { return d.fp16 && (!d.prelu.empty() || d.activation == Activation::kLeakyRelu); }
  /// int8 LeakyReLU in the BN stage's PReLU mode (the vendor runtime's
  /// way): a negative v becomes (v * round(alpha * 2^14) + 2^13) >> 14,
  /// exact where the lookup table interpolates and floors (measured; the
  /// shift is DATA_FORMAT's BN_MUL_SHIFT_VALUE_NEG, BN_MUL_CFG's stays 0).
  /// Not after a fused addition (BN runs before EW). RCDL_NPU_LEAKY_LUT=1
  /// takes the table instead.
  bool prelu8() const {
    static const bool lut = std::getenv("RCDL_NPU_LEAKY_LUT") != nullptr;
    return !d.fp16 && !lut && !d.add && d.activation == Activation::kLeakyRelu && d.act_alpha >= 0.f &&
           d.act_alpha < 1.f;
  }
  /// int8 PReLU, one slope per channel: the same BN-stage PReLU, its
  /// multipliers round(alpha * 2^14) as int16 read from memory (NRDMA, as
  /// the fp16 slopes), exact for slopes in [0, 1) (measured: a negative one
  /// or one past 1 is not what it multiplies by; the vendor runtime's
  /// Real-ESRGAN has negative slopes, a BN shift of 0 and a slope format not
  /// found yet). Not after a fused addition.
  bool prelu8pc() const { return !d.fp16 && !d.add && !d.prelu.empty(); }
  /// One of its slopes outside [0, 1): the BS stage takes the slope's 2^14
  /// off the negative values before BN multiplies them (Requant::slope_shift).
  bool preluSplit() const {
    return prelu8pc() && std::any_of(d.prelu.begin(), d.prelu.end(), [](float a) { return !(a >= 0.f && a < 1.f); });
  }
  detail::ConstSlice slopes;  // PReLU slopes, one per output channel (fp16; int8: int16 multipliers)

  bool perChannel() const { return !d.weight_scales.empty(); }
  int lut_id = -1;
  /// The table of an activation it runs through the lookup table. fp16:
  /// the output is the table's integers (fp16 holds them exactly up to
  /// 2048, to 11 bits past), in units of d.lut_out_step: the tensor's
  /// scale, which its readers undo (measured: OUT_CVT_SHIFT on fp16 is an
  /// integer shift, the fraction lost; OUT_PRECISION 5, the vendor's int16
  /// output, hangs this configuration).
  int lutFn() const {
    if ((d.fp16 && (preluOn() || d.activation == Activation::kRelu)) || prelu8() || prelu8pc()) return detail::kLutNone;
    if (lut_id < 0)
      const_cast<Impl*>(this)->lut_id =
          detail::lutIdFor(d.activation, d.act_alpha, d.act_beta, d.fp16 ? d.lut_out_step : 0.0, &d.lut_table);
    return lut_id;
  }
  /// The per-channel BS layout: per-channel weights, or a lookup table.
  bool pcMul() const { return perChannel() || (lutFn() != 0 && !d.fp16) || preluSplit() || regions(); }
  bool reluOn() const { return d.relu || d.activation == Activation::kRelu; }
  /// Weight zero point (uint8 domain) of output channel `oc`.
  int wzp(unsigned oc) const {
    return d.weight_zero_points.empty() || oc >= d.weight_zero_points.size() ? d.weight.zero_point
                                                                              : d.weight_zero_points[oc];
  }
  double wscale(unsigned oc) const {
    return perChannel() ? double(d.weight_scales[oc]) : double(d.weight.scale);
  }

  // Unbound, the convolution's own buffers, allocated when first needed
  // (ownBuffers()): in a Model every tensor is bound, and a 640x640 layer's
  // own pair would be tens of MB of NPU memory never used.
  uint32_t inputBase() const {
    return bound_in.buffer ? uint32_t(bound_in.buffer->dmaAddr() + bound_in.offset)
                           : input ? input->dmaAddr() : 0;
  }
  uint32_t outputBase() const {
    return bound_out.buffer ? uint32_t(bound_out.buffer->dmaAddr() + bound_out.offset)
                            : output ? output->dmaAddr() : 0;
  }
  void ownBuffers() {
    if (input) return;
    input = std::make_unique<Buffer>(dev, inputBytes() * 2, Buffer::kCacheable, core_mask);
    output = std::make_unique<Buffer>(dev, outputBytes() * 2, Buffer::kCacheable, core_mask);
    // The driver zeroes new memory through a cached kernel mapping and never
    // cleans it: without this, those dirty zero lines can be written back
    // over what the NPU stores, so the first run reads zeros.
    output->syncToDevice();
    if (d.add) {
      addend = std::make_unique<Buffer>(dev, convOutBytes(), Buffer::kCacheable, core_mask);
      addend->syncToDevice();
    }
    compiled = false;  // (rebuilt with every address word at the next run)
  }
  bool unbound() const { return !bound_in.buffer || !bound_out.buffer || (d.add && !bound_add.buffer); }
  uint32_t addendBase() const {
    if (bound_add.buffer) return uint32_t(bound_add.buffer->dmaAddr() + bound_add.offset);
    return addend ? addend->dmaAddr() : 0;
  }
  uint32_t baseOf(Role r) const {
    return r == kInput ? inputBase() : r == kOutput ? outputBase() : addendBase();
  }
  const Buffer& outputBuffer() const {
    if (!bound_out.buffer) const_cast<Impl*>(this)->ownBuffers();
    return bound_out.buffer ? *bound_out.buffer : *output;
  }
  bool fusedPool() const { return d.max_pool.enabled; }
  int poolH() const {
    const FusedMaxPool& m = d.max_pool;
    return (d.outH() + m.pad_top + m.pad_bottom - m.kernel) / m.stride + 1;
  }
  int poolW() const {
    const FusedMaxPool& m = d.max_pool;
    return (d.outW() + m.pad_left + m.pad_right - m.kernel) / m.stride + 1;
  }
  int finalH() const { return fusedPool() ? poolH() : user.outH(); }
  int finalW() const { return fusedPool() ? poolW() : user.outW(); }
  /// The convolution's own output in the NPU layout (an addend's size). A
  /// packed output is one 16-channel surface; otherwise the DPU writes
  /// whole groups of 32 channels.
  size_t convOutBytes() const {
    if (pack_out > 1) return size_t(kFeatureAtomic) * user.outH() * user.outW();
    return size_t(alignUp(out_c_aligned, oc2())) * oeb() * user.outH() * user.outW();
  }
  size_t outputBytes() const {
    if (!fusedPool()) return convOutBytes();
    return size_t(alignUp(out_c_aligned, oc2())) * oeb() * finalH() * finalW();
  }
  /// Input channels of `user` padded to the feature atomic (its memory layout).
  unsigned userInAligned() const {
    return alignUp(std::max<unsigned>(user.in_c, fa()), fa());
  }
  size_t inputBytes() const {
    // A depthwise convolution reads in_c_aligned channels, past the
    // tensor's own when its last group is padded (they meet zero weights).
    const unsigned c = d.depthwise ? std::max(userInAligned(), in_c_aligned) : userInAligned();
    return pix ? size_t(user.in_h) * pix_stride * pbpp() : bytesOf(size_t(c) * user.in_h * user.in_w);
  }

  // ---- row packing (Conv2dDesc::pack_rows) --------------------------------
  // A tensor of at most 16 channels is one channel surface, rows W * 16
  // bytes apart. Read with a line stride of P rows and a surface stride of
  // one row, it is a tensor of 16 * P channels and H / P rows: channel
  // 16 * j + c of packed row r is channel c of row P * r + j. With the input
  // packed by pi rows and the output by po, output row po * y' + i of the
  // convolution reads input rows (po * y' + i) * sy + dy - pt, which is
  // packed row y' * S + dy' - P' with S = po * sy / pi and
  //   dy = pi * (dy' - P') + j - i * sy + pt.
  // So packed kernel o' = 16 * i + o, channel c' = 16 * j + c, tap (dy', dx)
  // holds the original tap (dy, dx) where 0 <= dy < kh, and the weight zero
  // point (no contribution) elsewhere. Packed padding rows are padding rows
  // of the original: the pad value is the same.

  /// Sets `d` to the row-packed equivalent of `user`, and fills its weights
  /// (OHWI) and biases. False (d stays `user`) when packing does not apply.
  bool packRows(const uint8_t* w, const int32_t* b, std::vector<uint8_t>& pw, std::vector<int32_t>& pb) {
    const Conv2dDesc& u = user;
    if (!u.pack_rows || u.float_output || u.int4 || u.depthwise || u.add || u.max_pool.enabled || u.fp16 || u.deconv || !u.prelu.empty() ||
        u.dilation != 1 || u.dilationH() != 1 ||
        !u.row_scale.empty() || !u.col_scale.empty() || (u.in_c == 1 && !u.fp16))
      return false;  // (a PReLU's slopes are per output channel; factors per output row and column;
                     // one input channel is two, the constructor's)
    const int sy = u.strideH(), kh = u.kernel_h, kw = u.kernel_w, pt = u.pad_top;
    // The output decides: a narrow output halves the DPU's work, and a
    // narrow input packed with it keeps the convolution engine on 32
    // channels. An input packed on its own does not pay (measured, 16 -> 32
    // stride 2 with SiLU: the DPU's output is the bound either way).
    if (u.out_c > 16 || u.outH() % 2 != 0) return false;
    // An image whose rows are not whole 16-byte cells starts its row tasks
    // at aligned rows only (rowTasksOf): packed, with a top padding the
    // packed tasks' first rows can all be odd.
    if (u.pixels.enabled && (u.pixels.stride ? u.pixels.stride : u.in_w) * u.pixels.channels % 16 != 0 && pt % 2 != 0)
      return false;
    const int po = 2;
    const int pi = !u.pixels.enabled && u.in_c <= 16 && u.in_h % 2 == 0 ? 2 : 1;
    Conv2dDesc e = u;
    const int S = po * sy / pi, P = (pt + pi - 1) / pi;  // packed stride and top padding
    const int hi = floorDiv((po - 1) * sy + kh - 1 - pt, pi);
    const int KH = hi + P + 1;
    const int OH = u.outH() / po, H = u.in_h / pi;
    e.in_h = H;
    e.in_c = pi == 2 ? 32 : u.in_c;
    e.out_c = 32;
    e.kernel_h = KH;
    e.stride_h = S;
    e.pad_top = P;
    e.pad_bottom = std::max(0, (OH - 1) * S + KH - H - P);
    if (S > 7 || KH > 16 || P > 15 || e.pad_bottom > 15 || e.outH() != OH || e.outW() != u.outW()) return false;
    const int IC = u.in_c, OC = u.out_c, IC2 = e.in_c, OC2 = e.out_c;
    // Packed output channel o2 is channel o2 % 16 of row i = o2 / 16; past
    // out_c (fewer than 16 channels) a dead channel, computed like channel
    // 0 with no weights.
    auto live = [&](int o2) { return o2 % 16 < OC; };
    auto src = [&](int o2) { return live(o2) ? o2 % 16 : 0; };
    if (!u.weight_scales.empty()) {
      e.weight_scales.resize(size_t(OC2));
      for (int o2 = 0; o2 < OC2; ++o2) e.weight_scales[size_t(o2)] = u.weight_scales[size_t(src(o2))];
    }
    if (!u.weight_zero_points.empty()) {
      e.weight_zero_points.resize(size_t(OC2));
      for (int o2 = 0; o2 < OC2; ++o2) e.weight_zero_points[size_t(o2)] = u.weight_zero_points[size_t(src(o2))];
    }
    pw.assign(size_t(OC2) * KH * kw * IC2, 0);
    pb.assign(size_t(OC2), 0);
    for (int o2 = 0; o2 < OC2; ++o2) {
      const int i = o2 / 16, o = src(o2);
      const uint8_t zp = uint8_t(u.weight_zero_points.empty() ? u.weight.zero_point : u.weight_zero_points[size_t(o)]);
      if (live(o2) && b) pb[size_t(o2)] = b[o];
      for (int dy2 = 0; dy2 < KH; ++dy2)
        for (int dx = 0; dx < kw; ++dx)
          for (int c2 = 0; c2 < IC2; ++c2) {
            const int j = pi == 2 ? c2 / 16 : 0, c = pi == 2 ? c2 % 16 : c2;
            const int dy = pi * (dy2 - P) + j - i * sy + pt;
            const bool tap = live(o2) && c < IC && dy >= 0 && dy < kh;
            pw[((size_t(o2) * KH + dy2) * kw + dx) * IC2 + c2] =
                tap ? w[((size_t(o) * kh + dy) * kw + dx) * IC + c] : zp;
          }
    }
    d = e;
    pack_in = unsigned(pi);
    pack_out = unsigned(po);
    return true;
  }

  // ---- tiling (rkt_task.c) ----------------------------------------------
  unsigned entriesPerSlice(unsigned width = 0) const {
    // An image row sits in the convolution buffer one 16-byte cell per pixel
    // of the memory stride (what the vendor runtime budgets for 3/4 bytes).
    if (pix) return divUp(pix_stride * kFeatureAtomic, kCbufEntrySize);
    const unsigned w = width ? width : d.in_w;
    const unsigned atomics_per_entry = kCbufEntrySize / 16;  // 16-byte atoms
    const unsigned total = divUp(d.in_c, fa());
    const unsigned last = total % atomics_per_entry;
    const unsigned whole = (total / atomics_per_entry) * w;
    // A remainder of 3 or 7 atomics is padded (see data_entries in emitTask);
    // count a whole entry per pixel for it, as Mesa does for 3.
    const unsigned frac = (last == 3 || last == 7) ? w : divUp(last * w, atomics_per_entry);
    return whole + frac;
  }
  unsigned inputBanks(unsigned width = 0) const {
    return divUp(entriesPerSlice(width) * d.in_h, kCbufEntriesPerBank);
  }
  /// One input row of `width` pixels in CBUF_CON1's 64-byte units.
  unsigned rowEntries64(unsigned width) const {
    unsigned atomics = divUp(d.in_c, fa());
    if (atomics % 4 == 3) ++atomics;
    return divUp(width * atomics, 4);
  }
  /// Output column bands: a convolution buffer row holds 2048 64-byte
  /// entries at most (measured: an fp16 1x1 over 1024 channels 80 wide,
  /// 2560 entries a row, gets nearly every output wrong; 64 wide, 2048,
  /// is exact; the vendor runtime runs the 80 as two bands of 40).
  /// Narrower too where a task's rows (kh + stride of them) would not fit
  /// beside the weights (streamed: two groups of kernels): an fp16 3x3 384 ->
  /// 192 over 64 columns leaves 4 banks for 4 rows of 6; bands of 32 fit.
  unsigned columnBands() const {
    // (one row of packed fp16 pixels, a softmax's maxima read back: bands
    // too, each starting on a 16-byte cell, bandStart)
    if ((pix && !(pk && d.in_h == 1)) || pack_in > 1 || pack_out > 1) return 1;
    const unsigned wb = weightBanks(kernels), kgb = kernelGroupBanks();
    const unsigned need = unsigned(d.extentH() + d.strideH());
    auto fits = [&](unsigned xw) {
      bool reuse = wb < kCbufBanks;
      const auto rows = [&](unsigned banks) { return kCbufEntriesPerBank * banks / entriesPerSlice(xw); };
      if (reuse && inputBanks(xw) > kCbufBanks - wb && rows(kCbufBanks - wb) < need) reuse = false;
      const unsigned min_w = reuse ? wb : std::min(2 * kgb, std::max(kgb, kCbufBanks - 1));
      if (min_w >= kCbufBanks) return true;  // (rowTasksOf says why)
      return inputBanks(xw) <= kCbufBanks - min_w || rows(kCbufBanks - min_w) >= need;
    };
    unsigned n = 1;
    for (;;) {
      const unsigned ow = divUp(unsigned(d.outW()), n);
      const unsigned xw = std::min((ow - 1) * unsigned(d.stride) + unsigned(d.extentW()), unsigned(d.in_w));
      // (CNA_DATA_SIZE0/2: input and output widths of 11 bits)
      if ((rowEntries64(xw) <= 2048 && xw <= 0x7ffu && ow <= 0x7ffu && fits(xw)) || ow <= 1) return n;
      ++n;
    }
  }
  /// Banks the weights of `kn` kernels take.
  unsigned weightBanks(unsigned kn) const {
    unsigned bytes = unsigned(bytesOf(d.kernel_w * d.kernel_h * (d.depthwise ? alignUp(in_c_aligned, 64 / eb()) : w_c)));
    if (!d.depthwise) bytes *= kn;
    // Mesa adds a spare bank. The vendor runtime does not (a 3x3x16x16 stem
    // gets one weight bank and eleven data banks), and every probe shape is
    // exact without it; the spare bank only costs data rows per task.
    return std::max(1u, divUp(divUp(bytes, kCbufEntrySize), kCbufEntriesPerBank));
  }

  /// Banks one group of kWeightAtomic kernels takes: the least a streamed
  /// weight tensor must be given.
  unsigned kernelGroupBanks() const {
    const unsigned group = d.depthwise ? 1 : std::min<unsigned>(kernels, wa());
    const unsigned bytes =
        unsigned(bytesOf(d.kernel_w * d.kernel_h * (d.depthwise ? alignUp(in_c_aligned, 64 / eb()) : w_c))) * group;
    return std::max(1u, divUp(divUp(bytes, kCbufEntrySize), kCbufEntriesPerBank));
  }

  /// Fills in a task's sizes and offsets from its input rows and padding;
  /// `out_row` is its first output row.
  void finishTask(Task& t, unsigned out_row) const {
    const unsigned sx = d.stride, sy = d.strideH(), kh = d.extentH(), H = d.in_h;
    t.bottom_slice = std::min(t.bottom_slice, H - 1);
    t.input_height = t.bottom_slice - t.top_slice + 1;
    t.output_width = ((t.xw ? t.xw : d.in_w) + t.pad_left + t.pad_right - d.extentW()) / sx + 1;
    t.output_height = (t.input_height + t.pad_top + t.pad_bottom - kh) / sy + 1;
    t.atomic_count = t.output_width * t.output_height;
    // Packed rows start every pack_in / pack_out rows of the tensors.
    t.input_offset = pix ? pix_stride * pbpp() * t.top_slice + t.x0 * pbpp()
                         : lineBytes(d.in_w) * t.top_slice * pack_in + t.x0 * 16;
    t.output_offset = lineBytes(d.outW()) * out_row * pack_out + t.ox0 * 16;
    t.oy0 = out_row;
  }

  // ---- output factors per row and column (Desc::row_scale / col_scale) --
  bool regions() const { return !d.row_scale.empty() || !d.col_scale.empty(); }
  float rowScale(unsigned y) const { return d.row_scale.empty() ? 1.f : d.row_scale[y]; }
  float colScale(unsigned x) const { return d.col_scale.empty() ? 1.f : d.col_scale[x]; }
  /// The distinct products row_scale[y] * col_scale[x], in order met.
  std::vector<float> regionFactors() const {
    std::vector<float> f;
    for (unsigned y = 0; y < unsigned(d.outH()); ++y)
      for (unsigned x = 0; x < unsigned(d.outW()); ++x) {
        const float v = rowScale(y) * colScale(x);
        if (std::find(f.begin(), f.end(), v) == f.end()) f.push_back(v);
      }
    return f;
  }
  /// rowTasks() cut where a factor changes: column groups (within each, the
  /// bands the buffer needs), each task split at the rows a factor changes
  /// on, and given the set of its product.
  void regionTasks() {
    const unsigned OH = unsigned(d.outH()), OW = unsigned(d.outW()), sx = unsigned(d.stride),
                   sy = d.strideH(), kw = unsigned(d.extentW()), kh = d.extentH(), W = d.in_w, H = d.in_h;
    const std::vector<float> fs = regionFactors();
    std::vector<unsigned> cc = {0}, rc = {0};
    for (unsigned x = 1; x < OW; ++x)
      if (colScale(x) != colScale(x - 1)) cc.push_back(x);
    for (unsigned y = 1; y < OH; ++y)
      if (rowScale(y) != rowScale(y - 1)) rc.push_back(y);
    cc.push_back(OW);
    rc.push_back(OH);
    const unsigned need = columnBands();
    for (size_t g = 0; g + 1 < cc.size(); ++g) {
      const unsigned c0 = cc[g], c1 = cc[g + 1], bands = divUp(need * (c1 - c0), OW);
      for (unsigned b = 0; b < bands; ++b) {
        const unsigned o0 = c0 + (c1 - c0) * b / bands, o1 = c0 + (c1 - c0) * (b + 1) / bands;
        if (o1 == o0) continue;
        const int first = int(o0 * sx) - d.pad_left, last = int((o1 - 1) * sx) - d.pad_left + int(kw) - 1;
        const unsigned x0 = unsigned(std::max(first, 0)), x1 = unsigned(std::min(last, int(W) - 1));
        const int pl = std::max(-first, 0), pr = std::max(last - int(W) + 1, 0);
        bool first_task = true;
        for (const Task& t : rowTasksOf(kernels, x0, x1 - x0 + 1, o0, o1 - o0, pl, pr)) {
          const unsigned a0 = t.oy0, a1 = t.oy0 + t.output_height;
          for (size_t r = 0; r + 1 < rc.size(); ++r) {
            const unsigned a = std::max(a0, rc[r]), e = std::min(a1, rc[r + 1]);
            if (a >= e) continue;
            Task u = t;
            const int top = int(a * sy) - int(d.pad_top), bot = int((e - 1) * sy) - int(d.pad_top) + int(kh) - 1;
            u.top_slice = unsigned(std::max(top, 0));
            u.pad_top = unsigned(std::max(-top, 0));
            u.bottom_slice = unsigned(std::min(bot, int(H) - 1));
            u.pad_bottom = unsigned(std::max(bot - int(H) + 1, 0));
            u.first_on_core = first_task;
            if (!first_task && !t.reuse) u.first_on_core = true;  // (streamed weights: fetched again)
            first_task = false;
            finishTask(u, a);
            if (u.output_height != e - a) fail("a region task produced the wrong number of rows");
            u.set = unsigned(std::find(fs.begin(), fs.end(), rowScale(a) * colScale(o0)) - fs.begin());
            tasks.push_back(u);
          }
        }
      }
    }
  }

  /// The whole output in tasks of as many input rows as the convolution
  /// buffer holds beside the weights of `kn` kernels.
  /// The first output column of band b of n: packed pixels (2 bytes each)
  /// start a band on a 16-byte cell, every 8 columns.
  unsigned bandStart(unsigned b, unsigned n) const {
    const unsigned OW = unsigned(d.outW()), o = OW * b / n;
    return pk && b < n ? o / 8 * 8 : o;
  }

  std::vector<Task> rowTasks(unsigned kn) const {
    const unsigned bands = columnBands();
    if (bands == 1) return rowTasksOf(kn, 0, d.in_w, 0, unsigned(d.outW()), d.pad_left, d.pad_right);
    std::vector<Task> all;
    const unsigned sx = unsigned(d.stride), kw = unsigned(d.extentW()), W = d.in_w;
    for (unsigned b = 0; b < bands; ++b) {
      const unsigned o0 = bandStart(b, bands), o1 = bandStart(b + 1, bands);
      if (o1 == o0) continue;
      const int first = int(o0 * sx) - d.pad_left, last = int((o1 - 1) * sx) - d.pad_left + int(kw) - 1;
      const unsigned x0 = unsigned(std::max(first, 0)), x1 = unsigned(std::min(last, int(W) - 1));
      const int pl = std::max(-first, 0), pr = std::max(last - int(W) + 1, 0);
      for (Task t : rowTasksOf(kn, x0, x1 - x0 + 1, o0, o1 - o0, pl, pr)) all.push_back(t);
    }
    return all;
  }

  /// rowTasks() for one band of columns: input [x0, x0 + xw), its padding,
  /// output columns [ox0, ox0 + ow).
  std::vector<Task> rowTasksOf(unsigned kn, unsigned x0, unsigned xw, unsigned ox0, unsigned ow, int padl,
                               int padr) const {
    const bool band = xw != unsigned(d.in_w);
    const unsigned eps = entriesPerSlice(xw);
    const unsigned in_banks_needed = inputBanks(xw);
    const unsigned w_banks_needed = weightBanks(kn);
    // Weights that do not fit beside at least one data bank are streamed:
    // the convolution engine fetches them through the weight banks as it
    // consumes them (the vendor runtime gives a 2.36 MB 3x3x512x512 tensor
    // eleven banks, 352 KB). Streamed weights cannot be kept for the next
    // task of the same convolution.
    bool reuse = w_banks_needed < kCbufBanks;
    // Kept weights must leave room for a task's rows (kh + stride of them),
    // or they are streamed instead (fp16 3x3 stride 2 over 128 channels:
    // 9 banks of weights left 4 rows of a 5-row window).
    if (reuse && in_banks_needed > kCbufBanks - w_banks_needed &&
        kCbufEntriesPerBank * (kCbufBanks - w_banks_needed) / eps < unsigned(d.extentH() + d.strideH()))
      reuse = false;
    // Streamed, the weight banks hold two groups of kernels at least (the
    // engine fetches one while it uses the other: measured, a 1x1
    // 1792->896 given room for one group hangs; the vendor runtime gives it
    // four banks, two groups).
    const unsigned min_w = reuse ? w_banks_needed : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), kCbufBanks - 1));
    if (min_w >= kCbufBanks) {
      std::ostringstream os;
      os << "one group of " << wa() << " kernels needs " << min_w << " of " << kCbufBanks
         << " convolution-buffer banks";
      fail(os.str());
    }
    const unsigned avail_in = kCbufBanks - min_w;
    const unsigned avail_w = min_w;
    const unsigned kh = d.extentH(), s = d.strideH(), H = d.in_h;
    std::vector<Task> ts;

    if (in_banks_needed <= avail_in) {
      Task t;
      t.top_slice = 0;
      t.bottom_slice = H - 1;
      t.pad_top = d.pad_top;
      t.pad_bottom = d.pad_bottom;
      t.pad_left = unsigned(padl);
      t.pad_right = unsigned(padr);
      t.input_banks = in_banks_needed;
      t.weights_banks = kCbufBanks - in_banks_needed;
      ts.push_back(t);
    } else if (const unsigned row_bytes = pix ? pix_stride * pbpp() : 16; row_bytes % 16 != 0 && !fusedPool()) {
      // An image whose rows are not whole 16-byte cells (518 RGB pixels:
      // 1554 bytes): a task's input address must be 16-byte aligned, so the
      // tasks start at input rows that are multiples of 16 / gcd(bytes, 16),
      // each holding whole output rows (measured: a task from row 42 of a
      // 518-wide image read its rows shifted, cosine 0.85).
      const unsigned avail_slices = kCbufEntriesPerBank * avail_in / eps;
      const unsigned A = 16 / std::gcd(row_bytes, 16u), OH = unsigned(d.outH());
      const int pt = int(d.pad_top);
      unsigned o0 = 0;
      while (o0 < OH) {
        const int r0 = std::max(int(o0 * s) - pt, 0);
        unsigned o1 = 0;
        for (unsigned o = o0 + 1; o <= OH; ++o) {
          const int last = std::min(int((o - 1) * s) - pt + int(kh) - 1, int(H) - 1);
          if (last - r0 + 1 > int(avail_slices)) break;
          if (o == OH || (int(o * s) - pt >= 0 && (unsigned(int(o * s) - pt) % A) == 0)) o1 = o;
        }
        if (o1 == 0) {
          std::ostringstream os;
          os << "an image band from output row " << o0 << " does not fit the convolution buffer (" << avail_slices
             << " rows) up to a row a multiple of " << A << " apart (kernel " << kh << ", stride " << s << ", pad "
             << pt << ", " << H << " -> " << OH << " rows)";
          fail(os.str());
        }
        Task t;
        t.top_slice = unsigned(r0);
        t.bottom_slice = unsigned(std::min(int((o1 - 1) * s) - pt + int(kh) - 1, int(H) - 1));
        if (o0 == 0) t.pad_top = d.pad_top;
        if (o1 == OH) {
          t.bottom_slice = H - 1;
          t.pad_bottom = d.pad_bottom;
        }
        t.pad_left = unsigned(padl);
        t.pad_right = unsigned(padr);
        ts.push_back(t);
        o0 = o1;
      }
    } else {
      const unsigned avail_slices = kCbufEntriesPerBank * avail_in / eps;
      if (avail_slices < kh + s) fail("a single input row does not fit the convolution buffer");
      Task first;
      first.top_slice = 0;
      first.bottom_slice = avail_slices - 1;
      first.pad_top = d.pad_top;
      first.pad_left = unsigned(padl);
      first.pad_right = unsigned(padr);
      ts.push_back(first);
      // Each later task starts at the first input row the next output row
      // needs. Signed: with padding at least as tall as the kernel the first
      // output rows read padding only, and the start row is negative.
      for (int slice = int(kh) - int(d.pad_top) - 1; slice < int(H);) {
        const Task& prev = ts.back();
        while (slice <= int(prev.bottom_slice)) slice += int(s);
        if (slice > int(prev.bottom_slice)) slice -= int(s);
        Task t;
        t.top_slice = unsigned(std::min(slice, int(prev.bottom_slice)) - (int(kh) - 1) + int(s));
        t.bottom_slice = t.top_slice + avail_slices - 1;
        t.pad_left = unsigned(padl);
        t.pad_right = unsigned(padr);
        if (t.bottom_slice >= H - 1) {
          t.bottom_slice = H - 1;
          t.pad_bottom = d.pad_bottom;
          ts.push_back(t);
          break;
        }
        slice = int(t.top_slice + kh - 1);
        ts.push_back(t);
      }
      // (a last task of rows no output row ends in: the rows a stride past
      // the last window leaves, LPRNet's 4x10 pool of stride 4 over 18 rows)
      const Task& last = ts.back();
      if (last.top_slice >= H || last.bottom_slice >= H + d.pad_bottom ||
          last.top_slice + kh > H + d.pad_bottom)
        ts.pop_back();
    }

    unsigned rows_done = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
      Task& t = ts[i];
      if (t.input_banks == 0) {
        t.input_banks = avail_in;
        t.weights_banks = avail_w;
      }
      t.reuse = reuse && !band;  // a band's rows are other columns: reload
      t.first_on_core = i == 0;
      if (band || ow != unsigned(d.outW())) {  // (or the whole input's width for fewer output columns)
        t.x0 = x0;
        t.xw = xw;
        t.ox0 = ox0;
      }
      finishTask(t, rows_done);
      if (t.output_width != ow) fail("a column band produced the wrong number of columns");
      rows_done += t.output_height;
    }
    if (rows_done != unsigned(d.outH())) {
      std::ostringstream os;
      os << "tiling produced " << rows_done << " output rows, expected " << d.outH();
      fail(os.str());
    }
    return ts;
  }

  /// The most groups of output channels (wa() each) one task computes:
  /// fewer than 8192 channels (see splitTasks).
  unsigned maxTaskGroups() const { return 8192 / wa() - 1; }

  /// On all cores, whether to give each core a group of the kernels (all
  /// rows) rather than a band of the rows (all kernels). Each core reads
  /// the whole input in one, all the weights in the other; groups win when
  /// the weights are the larger (the last stages of a network), and when
  /// there are too few rows for three bands.
  bool kernelSplit() const {
    if (d.depthwise || pix || d.out_c < 3 * int(wa())) return false;
    const size_t w_bytes = size_t(d.kernel_w) * d.kernel_h * in_c_aligned * d.out_c;
    const size_t in_bytes = size_t(in_c_aligned) * d.in_h * d.in_w;
    return w_bytes > in_bytes || d.outH() < 3;
  }

  /// A transposed convolution (kernel == stride, no padding): input row i
  /// makes output rows [s i, s i + s), so a task is a run of whole input
  /// rows, each padded by k - 1 on top and left: the vendor runtime's way
  /// (its YOLOv8-seg proto, 64->64 2x2 over 80x80: DECONV in CONV_CON1,
  /// DECONV_*_STRIDE = s - 1 in CONV_CON3, conv strides 1, DATA_SIZE0 the
  /// input rows, DATA_SIZE2/3 and the DPU the output's, two tasks of 70
  /// and 10 input rows, each one PAD_CON0 = 0x11).
  void deconvTasks() {
    const unsigned s = unsigned(d.deconvH()), H = d.in_h, W = d.in_w;  // (s: the rows each input row makes)
    if (rowEntries64(W) > 2048) fail("deconvolution: a row too wide for the convolution buffer");
    const unsigned eps = entriesPerSlice();
    const unsigned in_banks_needed = inputBanks();
    const unsigned w_banks_needed = weightBanks(kernels);
    bool reuse = w_banks_needed < kCbufBanks;
    if (reuse && in_banks_needed > kCbufBanks - w_banks_needed &&
        kCbufEntriesPerBank * (kCbufBanks - w_banks_needed) / eps < 1)
      reuse = false;
    const unsigned min_w = reuse ? w_banks_needed : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), kCbufBanks - 1));
    if (min_w >= kCbufBanks) fail("deconvolution: one group of kernels does not fit the convolution buffer");
    const unsigned avail_in = kCbufBanks - min_w;
    const bool whole = in_banks_needed <= avail_in;
    const unsigned max_rows = whole ? H : kCbufEntriesPerBank * avail_in / eps;
    if (max_rows < 1) fail("deconvolution: a single input row does not fit the convolution buffer");
    const unsigned np = std::min(parts, H);
    for (unsigned b = 0; b < np; ++b) {
      const unsigned r0 = H * b / np, r1 = H * (b + 1) / np;
      const unsigned n = divUp(r1 - r0, max_rows);
      for (unsigned k = 0; k < n; ++k) {
        const unsigned a = r0 + (r1 - r0) * k / n, e = r0 + (r1 - r0) * (k + 1) / n;
        Task t;
        t.top_slice = a;
        t.bottom_slice = e - 1;
        t.input_height = e - a;
        t.pad_top = unsigned(d.kernel_h) - 1;
        t.pad_left = unsigned(d.kernel_w) - 1 - unsigned(d.pad_left);  // (a 1-D one's ConvTranspose padding)
        t.output_width = unsigned(d.outW());
        t.output_height = (e - a) * s;
        t.atomic_count = t.output_width * t.output_height;
        t.input_offset = lineBytes(W) * a;
        t.output_offset = lineBytes(d.outW()) * a * s;
        t.input_banks = whole ? in_banks_needed : avail_in;
        t.weights_banks = kCbufBanks - t.input_banks;
        t.reuse = reuse;
        t.core = int(b);
        t.first_on_core = k == 0;
        tasks.push_back(t);
      }
    }
    share = kShareNone;
  }

  void splitTasks() {
    if (d.deconv) return deconvTasks();
    if (regions()) {
      parts = 1;
      return regionTasks();
    }
    // An image row that is not a whole number of 16-byte cells cannot start
    // a band (the input address of a task must be 16-byte aligned).
    if (parts > 1 && pix && (pix_stride * pbpp()) % 16 != 0) parts = 1;
    // Column bands go through rowTasks(): by output channels on all cores,
    // or one core.
    const bool bands = columnBands() > 1;
    if (parts > 1 && bands && !(d.out_c >= 3 * int(wa()) && !d.depthwise)) {
      // Too few kernels to give each core a group of them (a depthwise
      // convolution: a softmax's exponentials over a row of 4096): the
      // column bands to the cores instead, band b on core b % 3, each its
      // own columns of input and output and its own weights.
      const std::vector<Task> rows = rowTasks(kernels);
      unsigned band = 0;
      for (size_t i = 0; i < rows.size(); ++i) {
        if (i > 0 && rows[i].x0 != rows[i - 1].x0) ++band;
        Task t = rows[i];
        t.core = int(band % parts);
        tasks.push_back(t);
      }
      if (band == 0) {  // (one band after all: one core)
        for (Task& t : tasks) t.core = 0;
        parts = 1;
      }
      share = kShareNone;
      return;
    }
    // A task computes fewer than 8192 output channels (aligned to the
    // groups the DPU writes): one of 8192 completes, but leaves the NPU in
    // a state where the next job hangs or computes wrong values, until a
    // reset (measured, one token through an fp16 1x1 1024 -> 8191 or 8192:
    // the next layer, any precision, hung; 1024 -> 8176 left nothing).
    // More channels than that go in runs of whole groups, one after another.
    const unsigned n32 = divUp(unsigned(d.out_c), wa());
    const bool chunked = !d.depthwise && n32 > maxTaskGroups();
    if (parts > 1 && (kernelSplit() || bands || chunked)) {
      // Core b computes kernels [k0, k0 + kn): a run of whole groups of 32
      // (the DPU writes 32 channels at a time, so groups never overlap).
      // Every group reads the same input rows (the tiling of the largest
      // group).
      unsigned kn_max = 0;
      for (unsigned b = 0; b < parts; ++b) {
        const unsigned g0 = n32 * b / parts, g1 = n32 * (b + 1) / parts;
        if (g1 == g0) continue;
        kn_max = std::max(kn_max, std::min(unsigned(d.out_c), std::min(g1, g0 + maxTaskGroups()) * wa()) - g0 * wa());
      }
      const std::vector<Task> rows = rowTasks(kn_max);
      for (unsigned b = 0; b < parts; ++b) {
        const unsigned g0 = n32 * b / parts, g1 = n32 * (b + 1) / parts;
        for (unsigned c0 = g0; c0 < g1; c0 += maxTaskGroups()) {
          const unsigned c1 = std::min(g1, c0 + maxTaskGroups());
          const unsigned k0 = c0 * wa(), kn = std::min(unsigned(d.out_c), c1 * wa()) - k0;
          for (Task t : rows) {
            t.k0 = k0;
            t.kn = kn;
            t.core = int(b);
            tasks.push_back(t);
          }
        }
      }
      // Each core fetches its own input. With core 0 fetching it for all
      // three (kShareInput, as the vendor runtime programs a split by output
      // channels), one job in about 2600 got one group of 32 (int8) or 16
      // (fp16) channels wrong on cores 1 or 2, a different one each time
      // (measured: a language model's linear layers over one token and 64,
      // fp16, int8 and float32 outputs, 21000 jobs; 0 in 21600 without
      // sharing). The input is small next to the weights here, and fetching
      // it three times costs nothing measurable (one token: within 2%, at
      // pinned clocks).
      share = kShareNone;
      return;
    }
    if (chunked) {
      for (unsigned c0 = 0; c0 < n32; c0 += maxTaskGroups()) {
        const unsigned c1 = std::min(n32, c0 + maxTaskGroups());
        const unsigned k0 = c0 * wa(), kn = std::min(unsigned(d.out_c), c1 * wa()) - k0;
        for (Task t : rowTasks(kn)) {
          t.k0 = k0;
          t.kn = kn;
          tasks.push_back(t);
        }
      }
      return;
    }
    if (parts > 1) {
      // Split across the cores: the output rows in `parts` balanced bands,
      // core b computing band b, each band in as many tasks as the
      // convolution buffer needs. A task reads the input rows its outputs'
      // windows cover, padding only where those reach past the input.
      const unsigned OH = unsigned(d.outH()), H = d.in_h, kh = d.extentH(), s = d.strideH();
      const unsigned eps = entriesPerSlice();
      const unsigned in_banks_needed = inputBanks();
      const unsigned w_banks_needed = weightBanks(kernels);
      bool reuse = w_banks_needed < kCbufBanks;
      if (reuse && in_banks_needed > kCbufBanks - w_banks_needed &&
          kCbufEntriesPerBank * (kCbufBanks - w_banks_needed) / eps < kh + s)
        reuse = false;
      const unsigned min_w = reuse ? w_banks_needed : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), kCbufBanks - 1));
      if (min_w >= kCbufBanks) fail("one group of kernels does not fit the convolution buffer");
      const unsigned avail_in = kCbufBanks - min_w;
      const bool whole = in_banks_needed <= avail_in;
      const unsigned max_slices = whole ? H : kCbufEntriesPerBank * avail_in / eps;
      if (!whole && max_slices < kh) fail("a single input row does not fit the convolution buffer");
      const unsigned max_out = whole ? OH : (max_slices - kh) / s + 1;
      // The same number of tasks in every band, so core 0 can fetch each
      // task's weights for all three (they are the same weights).
      unsigned n = 1;
      bool all_bands = true;
      for (unsigned b = 0; b < parts; ++b) {
        const unsigned o0 = OH * b / parts, o1 = OH * (b + 1) / parts;
        if (o1 == o0) all_bands = false;
        else n = std::max(n, divUp(o1 - o0, max_out));
      }
      for (unsigned b = 0; b < parts; ++b) {
        const unsigned o0 = OH * b / parts, o1 = OH * (b + 1) / parts;
        if (o1 == o0) continue;
        if (o1 - o0 < n) all_bands = false;
        const unsigned n_b = std::min(n, o1 - o0);
        for (unsigned k = 0; k < n_b; ++k) {
          const unsigned a = o0 + (o1 - o0) * k / n_b, e = o0 + (o1 - o0) * (k + 1) / n_b;
          const int first = int(a * s) - int(d.pad_top);
          const int last = int((e - 1) * s) - int(d.pad_top) + int(kh) - 1;
          Task t;
          t.top_slice = unsigned(std::max(first, 0));
          t.bottom_slice = unsigned(std::min(last, int(H) - 1));
          t.pad_top = unsigned(std::max(-first, 0));
          t.pad_bottom = unsigned(std::max(last - int(H) + 1, 0));
          t.pad_left = d.pad_left;
          t.pad_right = d.pad_right;
          t.input_banks = whole ? in_banks_needed : avail_in;
          t.weights_banks = kCbufBanks - t.input_banks;
          t.reuse = reuse;
          t.core = int(b);
          t.first_on_core = k == 0;
          finishTask(t, a);
          if (t.output_height != e - a) fail("a row band produced the wrong number of rows");
          tasks.push_back(t);
        }
      }
      // Streamed weights are not shared (measured: an fp16 1x1 2048->64 over
      // 30x30, 2 rows a task, gets thousands of outputs wrong, differently
      // every run, with core 0 fetching them for all three).
      share = all_bands && reuse ? kShareWeights : kShareNone;
      return;
    }
    tasks = rowTasks(kernels);
  }

  // ---- weights and biases (rkt_coefs.c) ----------------------------------
  /// Channels a depthwise convolution's last group of 64 bytes of weights
  /// stores: a quarter, a half or the whole group (int8: 16, 32 or 64
  /// channels; fp16: 8, 16 or 32), whichever first holds the real ones.
  static unsigned dwLastGroupPad(unsigned IC, unsigned eb = 1) {
    const unsigned G = 64 / eb;
    const unsigned r = IC % G ? IC % G : G;
    return r <= G / 4 ? G / 4 : r <= G / 2 ? G / 2 : G;
  }

  /// The order packWeights() writes an fp16 convolution's weights in: the
  /// OHWI index of each, -1 for a padding one.
  std::vector<int32_t> weightOrder16() const {
    if (!d.fp16) fail("weightOrder16: fp16 convolutions only");
    const unsigned kh = d.kernel_h, kw = d.kernel_w, IC = d.in_c;
    const unsigned oc_count = d.depthwise ? 1 : alignUp(d.out_c, 2);
    const unsigned groups = d.depthwise ? 64 / eb() : 32;
    const unsigned ic1_n = divUp(d.depthwise ? in_c_aligned : w_c, groups);
    const unsigned ic2_n = d.depthwise ? std::min(alignUp(in_c_aligned, groups), groups) : std::min(w_c, groups);
    const unsigned oc2_n = std::min(oc_count, wa());
    std::vector<int32_t> order;
    for (unsigned oc1 = 0; oc1 < divUp(oc_count, wa()); ++oc1)
      for (unsigned ic1 = 0; ic1 < ic1_n; ++ic1)
        for (unsigned y = 0; y < kh; ++y)
          for (unsigned x = 0; x < kw; ++x)
            for (unsigned oc2 = 0; oc2 < oc2_n; ++oc2)
              for (unsigned ic2 = 0; ic2 < ic2_n; ++ic2) {
                const unsigned oc = oc1 * wa() + oc2;
                const unsigned ic = ic1 * groups + ic2;
                if (d.out_c > 2 && oc >= alignUp(d.out_c, 2) && !d.depthwise) continue;
                if (!d.depthwise && oc >= unsigned(d.out_c)) {
                  order.push_back(-1);
                } else if (ic >= IC) {
                  const bool keep = d.depthwise ? ic2 < dwLastGroupPad(IC, eb()) || ic < (IC / groups) * groups
                                                : ic < w_c;
                  if (keep) order.push_back(-1);
                } else {
                  order.push_back(int32_t(((size_t(oc) * kh + y) * kw + x) * IC + ic));
                }
              }
    return order;
  }

  void packWeights(const uint8_t* w) {
    const unsigned kh = d.kernel_h, kw = d.kernel_w, IC = d.in_c;
    const unsigned oc_count = d.depthwise ? 1 : alignUp(d.out_c, 2);
    // Channels per group: 32 (64 when depthwise, int8); kernels per group wa().
    const unsigned groups = d.depthwise ? 64 / eb() : 32;
    const unsigned ic1_n = divUp(d.depthwise ? in_c_aligned : w_c, groups);
    const unsigned ic2_n = d.depthwise ? std::min(alignUp(in_c_aligned, groups), groups) : std::min(w_c, groups);
    const unsigned oc2_n = std::min(oc_count, wa());
    // What the loops below write at most (the first convolution allocated
    // twice this, as slack never needed: the convolution engine reads
    // WEIGHT_SIZE0's bytes; a language model's 1.5 GB of fp16 weights took
    // 3 GB of the NPU's 4 GB of addresses).
    const size_t size = bytesOf(size_t(oc_count) * kh * kw * ic1_n * ic2_n);
    // Repacked in place when it exists (updateWeights()): the compiled
    // commands point at this buffer.
    // (size(): the allocation, rounded up to whole pages.)
    if (!weights || weights->size() < size) weights = detail::constAlloc(dev, size, core_mask);
    int8_t* out = weights->as<int8_t>();
    uint16_t* out16 = weights->as<uint16_t>();
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w);
    size_t n = 0;
    const bool nib = i4();
    auto put = [&](int v8, uint16_t v16) {
      if (d.fp16) {
        out16[n++] = v16;
      } else if (nib) {  // two a byte, the lower channel in the low nibble
        uint8_t& b = reinterpret_cast<uint8_t&>(out[n / 2]);
        b = (n & 1) ? uint8_t((b & 0x0f) | ((v8 & 0xf) << 4)) : uint8_t(v8 & 0xf);
        ++n;
      } else {
        out[n++] = int8_t(v8);
      }
    };
    group_offset.clear();
    for (unsigned oc1 = 0; oc1 < divUp(oc_count, wa()); ++oc1) {
      group_offset.push_back(bytesOf(n));
      for (unsigned ic1 = 0; ic1 < ic1_n; ++ic1)
        for (unsigned y = 0; y < kh; ++y)
          for (unsigned x = 0; x < kw; ++x)
            for (unsigned oc2 = 0; oc2 < oc2_n; ++oc2)
              for (unsigned ic2 = 0; ic2 < ic2_n; ++ic2) {
                const unsigned oc = oc1 * wa() + oc2;
                const unsigned ic = ic1 * groups + ic2;
                if (d.out_c > 2 && oc >= alignUp(d.out_c, 2) && !d.depthwise) continue;
                if (!d.depthwise && oc >= unsigned(d.out_c)) {
                  put(0, 0);
                } else if (ic >= IC) {
                  // Padding channels hold the channel's zero point (no
                  // contribution; 0 in fp16), up to in_c_aligned: a regular
                  // convolution stores its last group of 32 to there (int8:
                  // whole, or its first 16 when the real count ends in the
                  // lower half). A depthwise one stores groups of 64 bytes
                  // and pads the last to 16, 32 or 64 channels, whichever
                  // first holds the real ones (measured: 40 or 48 channels
                  // stored as 48, or 88 as 128, give wrong outputs).
                  const bool keep = d.depthwise ? ic2 < dwLastGroupPad(IC, eb()) || ic < (IC / groups) * groups
                                                : ic < w_c;
                  if (keep) put(int(wzp(d.depthwise ? ic : oc)) - 0x80, 0);
                } else {
                  const size_t idx = ((size_t(oc) * kh + y) * kw + x) * IC + ic;
                  if (d.fp16) put(0, w16[idx]);
                  else put(int(w[idx]) - 0x80, 0);
                }
              }
    }
    if (bytesOf(n) > size) fail("weight packing overran its buffer");
    weights->syncToDevice();
  }

  void computeBiases(const uint8_t* w, const int32_t* bias) {
    if (d.fp16) {  // float32 bit patterns, as they are
      corrected_bias.assign(size_t(d.out_c), 0);
      for (int oc = 0; oc < d.out_c; ++oc) corrected_bias[size_t(oc)] = bias ? int64_t(uint32_t(bias[oc])) : 0;
      rq.truncate = 0;
      return;
    }
    const unsigned kh = d.kernel_h, kw = d.kernel_w, IC = d.in_c, OC = d.out_c;
    const int izp = d.input.zero_point;
    std::vector<int64_t>& corrected = corrected_bias;
    corrected.assign(OC, 0);
    int64_t worst = 0;
    for (unsigned oc = 0; oc < OC; ++oc) {
      // The NPU sees inputs as (x - 128); fold (x_zp - 128) * sum(w - w_zp) in.
      const int zp = wzp(oc);
      int64_t wsum = 0, wabs = 0;
      if (d.depthwise) {
        for (unsigned i = 0; i < kh * kw; ++i) {
          const int v = int(w[size_t(i) * IC + oc]) - zp;
          wsum += v;
          wabs += std::abs(v);
        }
      } else {
        const size_t base = size_t(oc) * kh * kw * IC;
        for (size_t i = 0; i < size_t(kh) * kw * IC; ++i) {
          const int v = int(w[base + i]) - zp;
          wsum += v;
          wabs += std::abs(v);
        }
      }
      const int64_t b = bias ? bias[oc] : 0;
      corrected[oc] = b - wsum * (izp - 0x80);
      worst = std::max(worst, wabs * 255 + std::abs(b));
    }
    // The accumulator reaches the DPU as 32 bits: shift it down if it could
    // overflow (CORE_CLIP_TRUNCATE), and the bias with it. A per-channel
    // multiplier can double it (up to 32767 / 2^14).
    if (pcMul()) worst *= 2;
    unsigned t = 0;
    while ((worst >> t) > 0x7fffffff) ++t;
    rq.truncate = t;
  }

  /// The bias / scale operands the DPU's BS stage reads. Per tensor: one
  /// int32 bias per channel. Per channel (the vendor runtime's layout), each
  /// group of 8 channels takes 64 bytes: 8 int32 biases, 8 int16 weight
  /// offsets (128 - w_zp, multiplied by the input sum: the weight zero point
  /// of that channel) and 8 int16 multipliers.
  void writeBiases() {
    const unsigned OC = d.out_c, t = rq.truncate;
    if (d.fp16) {
      biases = detail::constAlloc(dev, alignUp(out_c_aligned, 16) * sizeof(uint32_t), core_mask);
      uint32_t* out = biases->as<uint32_t>();
      for (unsigned oc = 0; oc < out_c_aligned; ++oc) out[oc] = oc < OC ? uint32_t(corrected_bias[oc]) : 0u;
      biases->syncToDevice();
      if (preluOn()) {
        slopes = detail::constAlloc(dev, alignUp(out_c_aligned, 16) * sizeof(uint16_t), core_mask);
        uint16_t* sl = slopes->as<uint16_t>();
        for (unsigned oc = 0; oc < out_c_aligned; ++oc)
          sl[oc] = toHalf(oc < OC ? (d.prelu.empty() ? d.act_alpha : d.prelu[oc]) : 0.f);
        slopes->syncToDevice();
      }
      return;
    }
    if (prelu8pc()) {
      slopes = detail::constAlloc(dev, alignUp(out_c_aligned, 16) * sizeof(int16_t), core_mask);
      int16_t* sl = slopes->as<int16_t>();
      for (unsigned oc = 0; oc < out_c_aligned; ++oc)
        sl[oc] = oc < OC ? int16_t(std::min(32767L, std::lround(std::ldexp(double(d.prelu[oc]), 14)))) : int16_t(0);
      slopes->syncToDevice();
    }
    auto b32 = [&](unsigned oc) {
      return oc < OC ? int32_t(corrected_bias[oc] / (int64_t(1) << t)) : 0;
    };
    if (!pcMul()) {
      biases = detail::constAlloc(dev, alignUp(out_c_aligned, 16) * sizeof(int32_t), core_mask);
      int32_t* out = biases->as<int32_t>();
      for (unsigned oc = 0; oc < out_c_aligned; ++oc) out[oc] = b32(oc);
    } else {
      // (one block of groups per multiplier set: Desc::row_scale / col_scale)
      const unsigned groups = divUp(out_c_aligned, 8);
      const size_t sets = std::max<size_t>(1, rq.set_mul.size());
      biases = detail::constAlloc(dev, size_t(groups) * 64 * sets, core_mask);
      auto* bytes = biases->as<uint8_t>();
      for (size_t k = 0; k < sets; ++k)
      for (unsigned g = 0; g < groups; ++g) {
        uint8_t* blk = bytes + (k * groups + g) * 64;
        const std::vector<uint32_t>& ms = rq.set_mul.empty() ? rq.mul : rq.set_mul[k];
        for (unsigned i = 0; i < 8; ++i) {
          const unsigned oc = g * 8 + i;
          const int32_t b = b32(oc);
          const int16_t ow = oc < OC ? int16_t(0x80 - wzp(oc)) : 0;
          const uint16_t mul = oc < OC ? uint16_t(ms[oc]) : 0;
          std::memcpy(blk + 4 * i, &b, 4);
          std::memcpy(blk + 32 + 2 * i, &ow, 2);
          std::memcpy(blk + 48 + 2 * i, &mul, 2);
        }
      }
    }
    biases->syncToDevice();
  }

  /// A lookup-table activation: the accumulator goes onto the table's input
  /// step through two 16-bit multipliers (BS per channel, BN shared, each
  /// shift 14, sized alike so both keep their bits), and the output
  /// converter maps the table's output step onto the output quantization.
  void computeLutRequant() {
    const detail::LutSpec& L = detail::lutSpec(lutFn());
    const unsigned OC = d.out_c;
    std::vector<double> mc(OC);
    double m = 0;
    for (unsigned oc = 0; oc < OC; ++oc) {
      mc[oc] = double(d.input.scale) * wscale(oc) / L.in_step * std::ldexp(1.0, int(rq.truncate));
      m = std::max(m, mc[oc]);
    }
    if (!(m > 0) || !std::isfinite(m)) fail("non-positive or non-finite requantization scale");
    // mul * bn / 2^(14 + bn_shift) reaches 32767^2 / 2^28 = 4 with the
    // shifts at 14: a larger multiplier takes a smaller BN shift.
    unsigned k = 0;
    while (m / double(1u << k) > 3.99 && k < 14) ++k;
    rq.bn_shift = 14 - k;
    const double total = std::ldexp(1.0, int(14 + rq.bn_shift));  // mul * bn / total = M
    double bn = std::min(32767.0, std::max(1.0, std::round(std::sqrt(m * total / 268435456.0) * 16384.0)));
    if (m * total / bn > 32767.0) bn = std::min(32767.0, std::ceil(m * total / 32767.0));
    rq.bn_mul = uint32_t(bn);
    rq.mul.resize(OC);
    for (unsigned oc = 0; oc < OC; ++oc)
      rq.mul[oc] = uint32_t(std::min<long long>(32767, std::llround(mc[oc] * total / bn)));
    const double mo = L.out_step * double(d.post_mul) / d.output.scale;
    int s = 14 - int(std::floor(std::log2(mo)));
    long long scale = std::llround(std::ldexp(mo, s));
    if (scale >= (1 << 15)) {
      --s;
      scale = std::llround(std::ldexp(mo, s));
    }
    if (s < 0 || s > 0xfff) fail("output converter shift out of range");
    rq.scale = uint32_t(scale);
    rq.shift = uint32_t(s);
    rq.offset = d.output.zero_point - 0x80 + int32_t(std::lround(double(d.post_add) / d.output.scale));
    rq.lut = lutFn();
  }

  void computeRequant() {
    if (d.fp16) {  // the float path converts fp32 -> fp16 at scale 1
      rq.lut = lutFn();
      return;
    }
    if (i4()) rq.truncate = 0;  // (the int16 sum saturates by itself: the caller keeps it in range)
    if (f32out() || i4()) {  // no requantization: the reader scales
      if (rq.truncate) fail("float_output: the accumulator could pass 32 bits");
      rq.scale = 1;
      rq.shift = 0;
      rq.offset = 0;
      return;
    }
    if (lutFn()) {
      computeLutRequant();
      return;
    }
    const unsigned OC = d.out_c;
    std::vector<double> mc(OC);
    double m = 0;
    for (unsigned oc = 0; oc < OC; ++oc) {
      mc[oc] = double(d.input.scale) * wscale(oc) / d.output.scale;
      m = std::max(m, mc[oc]);
    }
    if (preluSplit()) {
      computePreluSplitRequant(mc, m);
      return;
    }
    // Per channel: the shared converter takes the largest channel's
    // multiplier over 32767 / 2^14, so that channel's own is 32767 and the
    // others keep as many bits as they can. (Factors per row and column: the
    // largest product's.)
    const std::vector<float> fs = regions() ? regionFactors() : std::vector<float>{1.f};
    const double fmax = *std::max_element(fs.begin(), fs.end());
    if (!(fmax > 0) || !std::isfinite(fmax)) fail("row / column factors: positive and finite");
    if (perChannel() || regions()) m *= fmax * 16384.0 / 32767.0;
    if (!(m > 0) || !std::isfinite(m)) fail("non-positive or non-finite requantization scale");
    // scale in [2^14, 2^15): 15 significant bits.
    int s = 14 - int(std::floor(std::log2(m)));
    long long scale = std::llround(std::ldexp(m, s));
    if (scale >= (1 << 15)) {
      --s;
      scale = std::llround(std::ldexp(m, s));
    }
    if (perChannel() || regions()) {
      const double g = std::ldexp(double(scale), -s);  // the shared multiplier as programmed
      rq.set_factor = fs;
      rq.set_mul.assign(fs.size(), std::vector<uint32_t>(OC));
      for (size_t k = 0; k < fs.size(); ++k)
        for (unsigned oc = 0; oc < OC; ++oc)
          rq.set_mul[k][oc] = uint32_t(std::min<long long>(32767, std::llround(mc[oc] * fs[k] / g * 16384.0)));
      rq.mul = rq.set_mul[0];
    }
    s -= int(rq.truncate);
    if (s < 0 || s > 0xfff) fail("requantization shift out of range");
    rq.scale = uint32_t(scale);
    rq.shift = uint32_t(s);
    rq.offset = d.output.zero_point - 0x80;
    if (prelu8()) {
      rq.prelu_mul = uint32_t(std::lround(std::ldexp(double(d.act_alpha), 14)));
      rq.prelu_shift = 14;
    }
    if (d.add && !d.fp16) computeAddendConvert();
  }

  /// An int8 PReLU with a slope outside [0, 1) (Requant::slope_shift): the
  /// BS stage scales the accumulator up to 2^L units per output step (its
  /// multiplier per channel, shift bs_shift), a negative value 2^14 less,
  /// so BN's slope times it needs no shift; the output converter takes the
  /// 2^L off (scale 2^14, shift L + 14). L as large as the multiplier's 15
  /// bits and int32 for the value before the PReLU allow: a negative
  /// value's truncation by 2^14 costs at most |alpha| 2^(14 - L) steps.
  void computePreluSplitRequant(const std::vector<double>& mc, double m) {
    const unsigned OC = d.out_c;
    if (!(m > 0) || !std::isfinite(m)) fail("non-positive or non-finite requantization scale");
    const double mt = std::ldexp(m, int(rq.truncate));  // per (acc >> truncate)
    double neg = 1.0;
    for (float a : d.prelu) {
      if (!(a >= -2.f && a < 2.f)) fail("int8 PReLU: slopes in [-2, 2)");
      if (a < 0.f) neg = std::min(neg, double(-a));
    }
    // the largest |value| before the PReLU, in output steps
    double r = d.prelu_in_absmax > 0.f ? double(d.prelu_in_absmax) / d.output.scale : 128.0 / std::max(neg, 1.0 / 64);
    r = std::max(r, 128.0) * 2.0;  // (a calibrated range is not a bound)
    int L = std::min({int(std::floor(std::log2(32767.0 / mt))), int(std::floor(31.0 - std::log2(r))), 24});
    if (L < 15) fail("int8 PReLU: the value before it too wide for the split BS stage");
    int sp = int(std::floor(std::log2(32767.0 / std::ldexp(mt, L))));
    sp = std::max(0, std::min(sp, 31));
    rq.mul.resize(OC);
    for (unsigned oc = 0; oc < OC; ++oc)
      rq.mul[oc] = uint32_t(std::min<long long>(32767, std::llround(std::ldexp(mc[oc], int(rq.truncate) + L + sp))));
    rq.bs_shift = uint32_t(sp);
    rq.bs_neg_shift = uint32_t(sp + 14);
    rq.slope_shift = 0;
    rq.scale = 16384;
    rq.shift = uint32_t(L + 14);
    rq.offset = d.output.zero_point - 0x80;
  }

  /// The addend joins the BS stage's output, whose unit is what the output
  /// converter multiplies by: output_scale * scale / 2^shift. Its converter
  /// maps (a - zp) into that unit with a 16-bit scale and a 6-bit shift.
  void computeAddendConvert() {
    const double unit = double(d.output.scale) * std::ldexp(double(rq.scale), -int(rq.shift));
    const double f = double(d.addend.scale) / unit;
    int t = 63;
    while (t > 0 && std::llround(std::ldexp(f, t)) > 0x7fff) --t;
    const long long scale = std::llround(std::ldexp(f, t));
    if (scale > 0x7fff) fail("addend scale too large for the element-wise converter");
    if (scale < 1) fail("addend scale too small for the element-wise converter");
    rq.add_scale = uint32_t(scale);
    rq.add_shift = uint32_t(t);
    rq.add_offset = 0x80 - d.addend.zero_point;
  }

  // ---- pixel input conversion (CNA_CVT_CON*) ------------------------------
  // The converter computes ((x * scale) >> shift) + offset per channel, the
  // offset added after the shift: with k = 1 / (std * input_scale), the
  // quantized normalised value is x * k + (zp - 128 - mean * k). The scale is
  // a signed 16-bit field (the vendor runtime never exceeds 0x7fff), so the
  // shift is the largest that keeps it there.
  void computePixelConvert() {
    for (unsigned c = 0; c < 4; ++c) {
      if (c >= pix_channels) break;
      double k = 1.0, off = double(d.input.zero_point - 0x80);
      if (c < unsigned(d.in_c)) {
        if (!(d.pixels.std[c] > 0)) fail("pixel std must be positive");
        k = 1.0 / (double(d.pixels.std[c]) * d.input.scale);
        off -= double(d.pixels.mean[c]) * k;
      }
      int t = 31;
      while (t > 0 && std::llround(std::ldexp(k, t)) > 0x7fff) --t;
      const long long scale = std::llround(std::ldexp(k, t));
      if (scale < 1 || scale > 0x7fff) fail("pixel normalisation scale out of range");
      const long long o = std::llround(off);
      if (o < -32768 || o > 32767) fail("pixel normalisation offset out of range");
      pc.scale[c] = uint32_t(scale);
      pc.shift[c] = uint32_t(t);
      pc.offset[c] = int32_t(o);
    }
  }

  // ---- register commands (rkt_regcmd.c) -----------------------------------
  void emitTask(std::vector<uint64_t>& r, const Task& t) const {
    auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
      r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
    };
    auto emit = [&](uint32_t reg, uint32_t value) { raw(targetOf(reg) + 1, reg, value); };

    const unsigned W = d.in_w, H = d.in_h;
    // The feature DMA reads lines in groups of four, contiguous within a
    // group: LINE_STRIDE (16-byte units) is the stride from one group to
    // the next, and SURF_STRIDE the distance from the end of a surface's
    // first group to the next surface, so 4 lines short of the surface
    // (negative for inputs under 4 rows; the field is 28 bits, two's
    // complement: the vendor runtime writes 0x0ffffffd for a 1x1 input).
    // A packed input's lines are two rows apart: with GROUP_LINE_OFF the
    // DMA takes each line on its own, LINE_STRIDE becomes the line stride
    // and SURF_STRIDE counts from the end of the first line (the vendor
    // runtime's mode for a narrower window of a tensor). Its surfaces are
    // one row apart: SURF_STRIDE 0.
    // A column band reads lines of xw pixels W apart: per-line mode, its
    // surfaces from the end of the first line (the vendor runtime's).
    const bool band = t.xw != 0 && t.xw != W;
    const unsigned TW = band ? t.xw : W;
    const bool line_off = pack_in > 1 || band;
    const unsigned line_stride = band ? W : line_off ? W * pack_in : 4 * W;
    const uint32_t surf_stride =
        uint32_t(band ? int32_t(W * H) - int32_t(TW) : line_off ? 0 : int32_t(W * H) - int32_t(4 * W)) & 0x0fffffffu;
    // The DPU's output: a packed one writes its second 16-channel surface
    // one tensor row down, and skips that row after each line (the notch).
    const unsigned out_surf_stride = pack_out > 1 ? d.outW() : d.outW() * d.outH();
    // (output columns a band, or a task over the whole input's width, leaves to others)
    const unsigned col_skip = t.output_width < unsigned(d.outW()) ? unsigned(d.outW()) - t.output_width : 0;
    unsigned skip = col_skip;
    // A band of one output row has no next line to skip to: a 1-D
    // convolution over a long sequence (wav2vec2's 64000 columns) past the
    // 13-bit notch writes 0 there (probed: 1-D convolutions of 1 to 32
    // channels over 12000 to 30000 columns, with a residual, bit for bit
    // as the float reference in fp16).
    if (skip > 0x1fffu && t.output_height == 1) skip = 0;
    const uint32_t out_notch = pack_out > 1 ? DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_1(d.outW()) |
                                                  DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_0(d.outW())
                               : skip       ? DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_1(skip) |
                                                  DPU_DATA_CUBE_NOTCH_ADDR_NOTCH_ADDR_0(skip)
                                            : 0;
    // CBUF space one input row takes, in 4-atomic (64-byte) units. A pixel
    // whose feature-atomic count is 3 mod 4 is padded by one atomic (measured
    // on RK3588: 48, 112 and 176 channels need it, 80 and 96 must not have
    // it; Mesa's 40x40x40 special case is the same rule).
    unsigned atomics = divUp(d.in_c, fa());
    if (atomics % 4 == 3) ++atomics;
    // Pixel input: the whole task's pixels, one cell each (vendor runtime).
    const unsigned data_entries = pix ? t.input_height * pix_stride : divUp(TW * atomics, 4);
    // (the DPU's step from one group of output channels to the next: 2
    // surfaces of 16 int8 or 8 fp16 channels, or 8 of 4 float32 ones)
    const unsigned surfaces_per_row = out_surf_stride * (f32out() || i4() ? 8 : 2) * (d.depthwise ? 2 : 1);
    const uint32_t in_addr = inputBase() + t.input_offset;
    // With a fused pool the DPU does not write memory (OUTPUT_MODE 1); its
    // address register still holds a valid one.
    const uint32_t out_addr = outputBase() + (fusedPool() ? 0 : t.output_offset);
    const unsigned out_plane = d.outW() * d.outH();
    // A group of the kernels: its own count, its weights and biases, and its
    // channels' surfaces of the output and the addend.
    const unsigned kn = t.kn ? t.kn : unsigned(d.out_c);
    const unsigned t_kernels = t.kn ? alignUp(kn, 2) : kernels;
    const unsigned t_oc_aligned = t.kn ? alignUp(std::max(kn, wa()), wa()) : out_c_aligned;
    const uint32_t ch_off = t.k0 / oc2() * out_plane * 16;
    const uint32_t add_addr = d.add ? addendBase() + t.output_offset + ch_off : 0;

    uint32_t con0 = CNA_CBUF_CON0_WEIGHT_BANK(t.weights_banks) |
                    CNA_CBUF_CON0_DATA_BANK(t.input_banks);
    if (!t.first_on_core && t.reuse) con0 |= CNA_CBUF_CON0_WEIGHT_REUSE(1);
    emit(REG_CNA_CBUF_CON0, con0);
    emit(REG_CNA_DCOMP_REGNUM, 0);
    emit(REG_CNA_DCOMP_CTRL, 0);
    // Pixel input: ARGB_IN 10 = 3 bytes per pixel, 11 = 4 (8 would be 1).
    uint32_t con1 =
        pix ? CNA_CONV_CON1_NONALIGN_DMA(1) | CNA_CONV_CON1_GROUP_LINE_OFF(1) |
                  CNA_CONV_CON1_ARGB_IN(pk ? 8 : pix_channels == 4 ? 11 : 10)
            : d.depthwise ? CNA_CONV_CON1_CONV_MODE(3) : 0;
    if (line_off) con1 |= CNA_CONV_CON1_GROUP_LINE_OFF(1);
    if (f16()) con1 |= CNA_CONV_CON1_PROC_PRECISION(prec()) | CNA_CONV_CON1_IN_PRECISION(prec());
    if (i4()) con1 |= CNA_CONV_CON1_PROC_PRECISION(6) | CNA_CONV_CON1_IN_PRECISION(6);
    if (d.deconv) con1 |= CNA_CONV_CON1_DECONV(1);
    emit(REG_CNA_CONV_CON1, con1);
    emit(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(1) | DPU_S_POINTER_EXECUTER_PP_EN(1) |
                                DPU_S_POINTER_POINTER_PP_EN(1));
    emit(REG_DPU_RDMA_RDMA_S_POINTER, DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(1) |
                                          DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(1) |
                                          DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(1));
    emit(REG_CNA_CONV_CON1, con1);
    // FEATURE_GRAINS: the input rows the convolution buffer cycles through.
    // Mesa's 50 + stride + 1 holds for a task of up to 52 rows; a taller one
    // (a narrow 16-channel map fits 64 rows in a bank) wraps it, and the
    // first output rows read rows already overwritten, differently each run
    // (measured). The vendor runtime gives a task that fits its rows plus
    // the kernel's: input_height + kh + 1.
    emit(REG_CNA_CONV_CON2,
         CNA_CONV_CON2_FEATURE_GRAINS(pix ? t.input_height
                                          : std::min(1023u, std::max(unsigned(50 + d.strideH() + 1),
                                                                     t.input_height + unsigned(d.extentH()) + 1))));
    emit(REG_CNA_CONV_CON3,
         CNA_CONV_CON3_CONV_X_STRIDE(d.stride) | CNA_CONV_CON3_CONV_Y_STRIDE(d.strideH()) |
             (d.deconv ? CNA_CONV_CON3_DECONV_X_STRIDE(unsigned(d.deconv) - 1) |
                             CNA_CONV_CON3_DECONV_Y_STRIDE(unsigned(d.deconvH()) - 1)
                       : 0u) |
             (d.dilation > 1 || d.dilationH() > 1
                  ? CNA_CONV_CON3_ATROUS_X_DILATION(atrous(d.dilation)) | CNA_CONV_CON3_ATROUS_Y_DILATION(atrous(d.dilationH()))
                  : 0u));
    // Pixel input: the buffer width must be the memory stride (rows are
    // addressed by it); DMA_WIDTH below is the image width. (One row of
    // packed pixels in column bands: the band's width.)
    emit(REG_CNA_DATA_SIZE0, CNA_DATA_SIZE0_DATAIN_WIDTH(pix && !(pk && band) ? pix_stride : TW) |
                                 CNA_DATA_SIZE0_DATAIN_HEIGHT(t.input_height));
    emit(REG_CNA_DATA_SIZE1,
         CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL((i4() ? in_c_aligned : std::min(pix ? pix_channels : unsigned(d.in_c), 64u)) - 1) |
             CNA_DATA_SIZE1_DATAIN_CHANNEL(in_c_aligned));
    emit(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(t.output_width));
    emit(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(t.atomic_count));
    emit(REG_CNA_WEIGHT_SIZE0, uint32_t(bytesOf(d.kernel_w * d.kernel_h * w_c)) * t_kernels);
    emit(REG_CNA_WEIGHT_SIZE1, uint32_t(bytesOf(d.kernel_w * d.kernel_h * w_c)));
    emit(REG_CNA_WEIGHT_SIZE2, CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(d.kernel_w) |
                                   CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(d.kernel_h) |
                                   CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(t_kernels));
    emit(REG_CNA_CBUF_CON0, con0);
    emit(REG_CNA_CBUF_CON1, CNA_CBUF_CON1_DATA_ENTRIES(data_entries));
    if (pix && !pk) {
      // Unsigned 8-bit pixels through the converter; unused channels keep
      // scale 1 and no shift, as the vendor runtime leaves them.
      auto sc = [&](unsigned c) { return c < pix_channels ? pc.scale[c] : 1u; };
      auto sh = [&](unsigned c) { return c < pix_channels ? pc.shift[c] : 0u; };
      auto of = [&](unsigned c) {
        return c < pix_channels ? uint32_t(pc.offset[c]) & 0xffffu : 0u;
      };
      emit(REG_CNA_CVT_CON0, CNA_CVT_CON0_CVT_TRUNCATE_0(sh(0)) | CNA_CVT_CON0_CVT_TRUNCATE_1(sh(1)) |
                                 CNA_CVT_CON0_CVT_TRUNCATE_2(sh(2)) |
                                 CNA_CVT_CON0_CVT_TRUNCATE_3(sh(3)));
      emit(REG_CNA_CVT_CON1, CNA_CVT_CON1_CVT_SCALE0(sc(0)) | CNA_CVT_CON1_CVT_OFFSET0(of(0)));
      emit(REG_CNA_CVT_CON2, CNA_CVT_CON2_CVT_SCALE1(sc(1)) | CNA_CVT_CON2_CVT_OFFSET1(of(1)));
      emit(REG_CNA_CVT_CON3, CNA_CVT_CON3_CVT_SCALE2(sc(2)) | CNA_CVT_CON3_CVT_OFFSET2(of(2)));
      emit(REG_CNA_CVT_CON4, CNA_CVT_CON4_CVT_SCALE3(sc(3)) | CNA_CVT_CON4_CVT_OFFSET3(of(3)));
    } else {
      emit(REG_CNA_CVT_CON0,
           CNA_CVT_CON0_DATA_SIGN(1) | CNA_CVT_CON0_CVT_TYPE(1) | CNA_CVT_CON0_CVT_BYPASS(1));
      emit(REG_CNA_CVT_CON1, CNA_CVT_CON1_CVT_SCALE0(1));
      emit(REG_CNA_CVT_CON2, CNA_CVT_CON2_CVT_SCALE1(1));
      emit(REG_CNA_CVT_CON3, CNA_CVT_CON3_CVT_SCALE2(1));
      emit(REG_CNA_CVT_CON4, CNA_CVT_CON4_CVT_SCALE3(1));
    }
    emit(REG_CNA_FC_CON0, 0);
    emit(REG_CNA_FC_CON1, 0);
    emit(REG_CNA_PAD_CON0, CNA_PAD_CON0_PAD_LEFT(t.pad_left) | CNA_PAD_CON0_PAD_TOP(t.pad_top));
    emit(REG_CNA_FEATURE_DATA_ADDR, in_addr);
    emit(REG_CNA_FC_CON2, 0);
    emit(REG_CNA_DMA_CON0, CNA_DMA_CON0_WEIGHT_BURST_LEN(15) | CNA_DMA_CON0_DATA_BURST_LEN(15));
    // Pixel input: strides in pixels (the vendor runtime's values).
    emit(REG_CNA_DMA_CON1, CNA_DMA_CON1_LINE_STRIDE(pix ? pix_stride : line_stride));
    emit(REG_CNA_DMA_CON2, CNA_DMA_CON2_SURF_STRIDE(pix ? pix_stride * (H - 1) : surf_stride));
    emit(REG_CNA_FC_DATA_SIZE0,
         CNA_FC_DATA_SIZE0_DMA_WIDTH(TW) | CNA_FC_DATA_SIZE0_DMA_HEIGHT(t.input_height));
    emit(REG_CNA_FC_DATA_SIZE1, CNA_FC_DATA_SIZE1_DMA_CHANNEL(in_c_aligned));
    emit(REG_CNA_DCOMP_CTRL, 0);
    emit(REG_CNA_DCOMP_REGNUM, 0);
    emit(REG_CNA_DCOMP_ADDR0, weights->dmaAddr() + uint32_t(t.kn ? group_offset.at(t.k0 / wa()) : 0));
    const uint32_t dcomp_amounts[] = {
        REG_CNA_DCOMP_AMOUNT0,  REG_CNA_DCOMP_AMOUNT1,  REG_CNA_DCOMP_AMOUNT2,
        REG_CNA_DCOMP_AMOUNT3,  REG_CNA_DCOMP_AMOUNT4,  REG_CNA_DCOMP_AMOUNT5,
        REG_CNA_DCOMP_AMOUNT6,  REG_CNA_DCOMP_AMOUNT7,  REG_CNA_DCOMP_AMOUNT8,
        REG_CNA_DCOMP_AMOUNT9,  REG_CNA_DCOMP_AMOUNT10, REG_CNA_DCOMP_AMOUNT11,
        REG_CNA_DCOMP_AMOUNT12, REG_CNA_DCOMP_AMOUNT13, REG_CNA_DCOMP_AMOUNT14,
        REG_CNA_DCOMP_AMOUNT15};
    for (uint32_t reg : dcomp_amounts) emit(reg, 0);
    // Per-channel conversion enables: 4 bits per channel of the pixel.
    emit(REG_CNA_CVT_CON5, pix && !pk ? (pix_channels == 4 ? 0xffffu : 0xfffu) : 0u);
    // Padding value = the input zero point in the NPU's signed domain. For a
    // feature map it is replicated into both bytes of the low half-word, for
    // converted pixels it is the plain sign-extended value (what the blob
    // writes in each case).
    const uint32_t pb = uint32_t(d.input.zero_point - 0x80) & 0xff;
    emit(REG_CNA_PAD_CON1, f16() ? 0u
                         : pix ? uint32_t(int32_t(d.input.zero_point - 0x80))
                               : uint32_t(int32_t(int16_t((pb << 8) | pb))));

    // The float path: no quantized-data mode (QD_EN), precision 2.
    emit(REG_CORE_MISC_CFG, (f16() ? CORE_MISC_CFG_PROC_PRECISION(prec())
                             : i4()  ? CORE_MISC_CFG_PROC_PRECISION(6) | CORE_MISC_CFG_QD_EN(1)
                                     : CORE_MISC_CFG_QD_EN(1)) |
                                (d.depthwise ? CORE_MISC_CFG_DW_EN(1) : 0));
    emit(REG_CORE_DATAOUT_SIZE_0, CORE_DATAOUT_SIZE_0_DATAOUT_HEIGHT(t.output_height - 1) |
                                      CORE_DATAOUT_SIZE_0_DATAOUT_WIDTH(t.output_width - 1));
    emit(REG_CORE_DATAOUT_SIZE_1, CORE_DATAOUT_SIZE_1_DATAOUT_CHANNEL(t_oc_aligned - 1));
    emit(REG_CORE_CLIP_TRUNCATE, CORE_CLIP_TRUNCATE_CLIP_TRUNCATE(rq.truncate));
    raw(TARGET_CORE + 1, 0x3030, 0);

    const bool pc_mul = pcMul();
    const bool lut = lutFn() != 0;
    // OUTPUT_MODE is two enables (measured): bit 0 sends the output on the
    // fly to the PPU, bit 1 writes it to memory. Every vendor-runtime task
    // writes 2; a fused pool takes 1, and the convolution's output never
    // reaches memory (3 would write it as well; 0 sends it nowhere, and the
    // task never finishes).
    const unsigned out_mode = fusedPool() ? 1 : 2;
    emit(REG_DPU_FEATURE_MODE_CFG, DPU_FEATURE_MODE_CFG_BURST_LEN(15) |
                                       DPU_FEATURE_MODE_CFG_OUTPUT_MODE(out_mode) |
                                       (d.depthwise ? DPU_FEATURE_MODE_CFG_CONV_MODE(3) : 0));
    const bool f16lut = f16() && lut;
    emit(REG_DPU_DATA_FORMAT, f16() ? DPU_DATA_FORMAT_OUT_PRECISION(prec()) | DPU_DATA_FORMAT_IN_PRECISION(prec()) |
                                          DPU_DATA_FORMAT_PROC_PRECISION(prec())
                                    : (f32out() ? DPU_DATA_FORMAT_OUT_PRECISION(5) : 0) |
                                          (i4() ? DPU_DATA_FORMAT_OUT_PRECISION(1) | DPU_DATA_FORMAT_IN_PRECISION(6) |
                                                      DPU_DATA_FORMAT_PROC_PRECISION(6)
                                                : 0) |
                                          (pc_mul ? DPU_DATA_FORMAT_BS_MUL_SHIFT_VALUE_NEG(rq.bs_neg_shift) : 0) |
                                          (lut ? DPU_DATA_FORMAT_BN_MUL_SHIFT_VALUE_NEG(rq.bn_shift) : 0) |
                                          (prelu8() ? DPU_DATA_FORMAT_BN_MUL_SHIFT_VALUE_NEG(rq.prelu_shift) : 0) |
                                          (prelu8pc() ? DPU_DATA_FORMAT_BN_MUL_SHIFT_VALUE_NEG(rq.slope_shift) : 0));
    emit(REG_DPU_OFFSET_PEND, 0);
    emit(REG_DPU_DST_BASE_ADDR, out_addr + (fusedPool() ? 0 : ch_off));
    emit(REG_DPU_DST_SURF_STRIDE, DPU_DST_SURF_STRIDE_DST_SURF_STRIDE(out_surf_stride));
    emit(REG_DPU_DATA_CUBE_WIDTH, DPU_DATA_CUBE_WIDTH_WIDTH(t.output_width - 1));
    emit(REG_DPU_DATA_CUBE_HEIGHT, DPU_DATA_CUBE_HEIGHT_HEIGHT(t.output_height - 1));
    emit(REG_DPU_DATA_CUBE_NOTCH_ADDR, out_notch);
    emit(REG_DPU_DATA_CUBE_CHANNEL, DPU_DATA_CUBE_CHANNEL_ORIG_CHANNEL(kn - 1) |
                                        DPU_DATA_CUBE_CHANNEL_CHANNEL(t_oc_aligned - 1));
    // BS stage: + bias, then (per channel) * mul >> 14 and + (128 - w_zp)
    // times the input sum, all three read from the bias buffer.
    // ReLU here when nothing is added; after the addition (EW) otherwise.
    const bool bs_relu = reluOn() && !d.add;
    emit(REG_DPU_BS_CFG, DPU_BS_CFG_BS_ALU_ALGO(2) | DPU_BS_CFG_BS_ALU_SRC(1) |
                             (bs_relu ? 0 : DPU_BS_CFG_BS_RELU_BYPASS(1)) |
                             (pc_mul ? 0 : DPU_BS_CFG_BS_MUL_BYPASS(1)));
    emit(REG_DPU_BS_ALU_CFG, 0);
    emit(REG_DPU_BS_MUL_CFG,
         pc_mul ? DPU_BS_MUL_CFG_BS_MUL_SHIFT_VALUE(rq.bs_shift) | DPU_BS_MUL_CFG_BS_MUL_SRC(1) : 0);
    emit(REG_DPU_BS_RELUX_CMP_VALUE, 0);
    const unsigned ow = d.depthwise ? 3 : 1;
    // (float output: 8 surfaces per group of 32 channels, the size_e
    // fields one less; the weight-offset term is not used)
    if (f32out() || i4())
      emit(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(7) | DPU_BS_OW_CFG_SIZE_E_1(7) | DPU_BS_OW_CFG_SIZE_E_0(7) |
                                  DPU_BS_OW_CFG_OD_BYPASS(1));
    else
      emit(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(ow) | DPU_BS_OW_CFG_SIZE_E_1(ow) |
                                  DPU_BS_OW_CFG_SIZE_E_0(ow) | (pc_mul ? DPU_BS_OW_CFG_OW_SRC(1) : 0) |
                                  (f16() ? DPU_BS_OW_CFG_OD_BYPASS(1) : 0));
    emit(REG_DPU_BS_OW_OP,
         pc_mul || f16() || f32out() || i4() ? 0 : DPU_BS_OW_OP_OW_OP(uint32_t(0x80 - d.weight.zero_point) & 0xffff));
    emit(REG_DPU_WDMA_SIZE_0, DPU_WDMA_SIZE_0_CHANNEL_WDMA(t_oc_aligned - 1));
    emit(REG_DPU_WDMA_SIZE_1, DPU_WDMA_SIZE_1_HEIGHT_WDMA(t.output_height - 1) |
                                  DPU_WDMA_SIZE_1_WIDTH_WDMA(t.output_width - 1));
    // BN stage: off, or (lookup table) the shared multiplier onto the
    // table's input step (its ALU adds the register operand, 0).
    // Float path PReLU: BN multiplies the negative values only, by a slope
    // per channel read from memory (NRDMA; the vendor runtime's layout).
    emit(REG_DPU_BN_CFG, preluOn() || prelu8() || prelu8pc() ? DPU_BN_CFG_BN_RELU_BYPASS(1) | DPU_BN_CFG_BN_MUL_PRELU(1) |
                                                     DPU_BN_CFG_BN_ALU_BYPASS(1)
                         : lut ? DPU_BN_CFG_BN_ALU_ALGO(2) | DPU_BN_CFG_BN_RELU_BYPASS(1)  // (fp16: the vendor's)
                               : DPU_BN_CFG_BN_RELU_BYPASS(1) | DPU_BN_CFG_BN_MUL_BYPASS(1) |
                                     DPU_BN_CFG_BN_ALU_BYPASS(1) | DPU_BN_CFG_BN_BYPASS(1));
    // fp16 into the table: x * (1 / in_step) on fp32, the operand an fp16
    // (the vendor runtime's 0x6984 is 2824 for its own table range), and an
    // ALU operand of -0.0 as it writes.
    emit(REG_DPU_BN_ALU_CFG, f16lut ? 0x80000000u : 0u);
    emit(REG_DPU_BN_MUL_CFG,
         f16lut     ? DPU_BN_MUL_CFG_BN_MUL_OPERAND(toHalf(float(1.0 / detail::lutSpec(lutFn()).in_step)))
         : preluOn() || prelu8pc() ? DPU_BN_MUL_CFG_BN_MUL_SRC(1)
         : prelu8() ? DPU_BN_MUL_CFG_BN_MUL_OPERAND(rq.prelu_mul)
         : lut      ? DPU_BN_MUL_CFG_BN_MUL_OPERAND(rq.bn_mul) | DPU_BN_MUL_CFG_BN_MUL_SHIFT_VALUE(rq.bn_shift)
                    : 0);
    emit(REG_DPU_BN_RELUX_CMP_VALUE, 0);
    if (d.add && f16()) {
      // fp16: + (or *) the addend as it is, in fp16 (the vendor runtime's
      // fp16 ConvAdd and its LayerNorm's broadcast products: EW_CFG
      // 0x108202c0 / 0x108003c4, ERDMA data size 2).
      // (add_min: EW_ALU_ALGO 1, the minimum, exact in fp16; the ReLU after it)
      emit(REG_DPU_EW_CFG, (d.add_mul ? 0x108003c4u : d.add_min ? 0x108102c0u : 0x108202c0u) &
                               ~(reluOn() ? DPU_EW_CFG_EW_RELU_BYPASS(1) : 0u));
      emit(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
      emit(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
    } else if (d.add) {
      // EW stage: + the addend read from memory (ERDMA), converted into the
      // BS output's unit, then the ReLU (the vendor runtime's ConvAddRelu).
      emit(REG_DPU_EW_CFG, DPU_EW_CFG_EW_CVT_TYPE(1) | DPU_EW_CFG_EW_DATA_MODE(1) |
                               DPU_EW_CFG_EDATA_SIZE(1) | DPU_EW_CFG_EW_ALU_ALGO(2) |
                               (reluOn() ? 0 : DPU_EW_CFG_EW_RELU_BYPASS(1)) |
                               DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_SRC(1));
      emit(REG_DPU_EW_CVT_OFFSET_VALUE, uint32_t(rq.add_offset));
      emit(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SHIFT(rq.add_shift) |
                                           DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(rq.add_scale));
    } else if (lut) {
      // EW stage: the lookup table only (the vendor runtime's ConvExSwish).
      emit(REG_DPU_EW_CFG, DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) |
                               DPU_EW_CFG_EW_OP_BYPASS(1));
      emit(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
      emit(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
    } else {
      emit(REG_DPU_EW_CFG, DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) |
                               DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_BYPASS(1) |
                               DPU_EW_CFG_EW_BYPASS(1));
      emit(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
      emit(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
    }
    emit(REG_DPU_EW_RELUX_CMP_VALUE, 0);
    if (f16()) {  // fp32 -> fp16, scale 1 (through the table: its integers)
      emit(REG_DPU_OUT_CVT_OFFSET, 0);
      emit(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_FP32TOFP16_EN(1) | DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(1));
      emit(REG_DPU_OUT_CVT_SHIFT, 0);
    } else if (f32out() || i4()) {  // the accumulator as it is
      emit(REG_DPU_OUT_CVT_OFFSET, 0);
      emit(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(1));
      emit(REG_DPU_OUT_CVT_SHIFT, 0);
    } else {
      emit(REG_DPU_OUT_CVT_OFFSET, uint32_t(rq.offset));
      emit(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(rq.scale));
      emit(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(rq.shift));
    }
    const uint32_t ew_values[] = {REG_DPU_EW_OP_VALUE_0, REG_DPU_EW_OP_VALUE_1,
                                  REG_DPU_EW_OP_VALUE_2, REG_DPU_EW_OP_VALUE_3,
                                  REG_DPU_EW_OP_VALUE_4, REG_DPU_EW_OP_VALUE_5,
                                  REG_DPU_EW_OP_VALUE_6, REG_DPU_EW_OP_VALUE_7};
    for (uint32_t reg : ew_values) emit(reg, 0);
    emit(REG_DPU_SURFACE_ADD, DPU_SURFACE_ADD_SURF_ADD(surfaces_per_row));
    raw(TARGET_DPU + 1, 0x40c4, 0);
    const uint32_t lut_regs[] = {REG_DPU_LUT_ACCESS_CFG,     REG_DPU_LUT_ACCESS_DATA,
                                 REG_DPU_LUT_CFG,            REG_DPU_LUT_INFO,
                                 REG_DPU_LUT_LE_START,       REG_DPU_LUT_LE_END,
                                 REG_DPU_LUT_LO_START,       REG_DPU_LUT_LO_END,
                                 REG_DPU_LUT_LE_SLOPE_SCALE, REG_DPU_LUT_LE_SLOPE_SHIFT,
                                 REG_DPU_LUT_LO_SLOPE_SCALE, REG_DPU_LUT_LO_SLOPE_SHIFT};
    if (lut)
      detail::emitLutConfig(r, lutFn());
    else
      for (uint32_t reg : lut_regs) emit(reg, 0);
    emit(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH,
         DPU_RDMA_RDMA_DATA_CUBE_WIDTH_WIDTH(t.output_width - 1));
    // A column band's addend lines skip the other columns, as its output's.
    const unsigned add_skip = d.add ? skip : 0;
    emit(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, DPU_RDMA_RDMA_DATA_CUBE_HEIGHT_HEIGHT(t.output_height - 1) |
                                                 DPU_RDMA_RDMA_DATA_CUBE_HEIGHT_EW_LINE_NOTCH_ADDR(add_skip));
    emit(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL,
         DPU_RDMA_RDMA_DATA_CUBE_CHANNEL_CHANNEL(t_oc_aligned - 1));
    // The addend: read from its start by MRDMA and one surface on by ERDMA
    // (COMB_USE 5), as the vendor runtime and Mesa both program it.
    emit(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, add_addr);
    // Bias only (1), or bias + multiplier + weight offset (7).
    emit(REG_DPU_RDMA_RDMA_BRDMA_CFG, DPU_RDMA_RDMA_BRDMA_CFG_BRDMA_DATA_USE(pc_mul ? 7 : 1));
    emit(REG_DPU_RDMA_RDMA_BS_BASE_ADDR,
         biases->dmaAddr() + (pc_mul ? t.k0 / 8 * 64 + size_t(t.set) * divUp(out_c_aligned, 8) * 64 : t.k0 * 4));
    emit(REG_DPU_RDMA_RDMA_NRDMA_CFG, preluOn() || prelu8pc() ? DPU_RDMA_RDMA_NRDMA_CFG_NRDMA_DATA_USE(4) : 0);
    emit(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, preluOn() || prelu8pc() ? slopes->dmaAddr() + t.k0 * 2 : 0);
    // (the columns the band leaves, even where its line notch is 0: one row,
    // past the 13-bit field; else the addend's third surface on is read
    // that many columns early: Kokoro's frame mask times 128 channels)
    const unsigned notch = out_plane + d.outW() * (d.outH() - t.output_height) + (d.add ? col_skip : 0);
    if (d.add) {
      emit(REG_DPU_RDMA_RDMA_ERDMA_CFG, DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_MODE(1) |
                                            DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_SIZE(f16() ? 2 : 1));
      emit(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, add_addr + out_plane * kFeatureAtomic);
      emit(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, DPU_RDMA_RDMA_EW_SURF_STRIDE_EW_SURF_STRIDE(out_plane));
    } else {
      emit(REG_DPU_RDMA_RDMA_ERDMA_CFG, DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DISABLE(1));
      emit(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
      emit(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
    }
    emit(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG,
         DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(15) |
             (d.add ? DPU_RDMA_RDMA_FEATURE_MODE_CFG_COMB_USE(5)
                    : DPU_RDMA_RDMA_FEATURE_MODE_CFG_MRDMA_DISABLE(1)) |
             (d.depthwise ? DPU_RDMA_RDMA_FEATURE_MODE_CFG_CONV_MODE(3) : 0) |
             (f16() ? DPU_RDMA_RDMA_FEATURE_MODE_CFG_IN_PRECISION(prec()) | DPU_RDMA_RDMA_FEATURE_MODE_CFG_PROC_PRECISION(prec())
                    : 0));
    emit(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, DPU_RDMA_RDMA_SRC_DMA_CFG_LINE_NOTCH_ADDR(add_skip));
    emit(REG_DPU_RDMA_RDMA_SURF_NOTCH, d.add ? DPU_RDMA_RDMA_SURF_NOTCH_SURF_NOTCH_ADDR(notch) : 0);
    emit(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
    emit(REG_DPU_RDMA_RDMA_WEIGHT, DPU_RDMA_RDMA_WEIGHT_E_WEIGHT(1) |
                                       DPU_RDMA_RDMA_WEIGHT_N_WEIGHT(1) |
                                       DPU_RDMA_RDMA_WEIGHT_B_WEIGHT(1) |
                                       DPU_RDMA_RDMA_WEIGHT_M_WEIGHT(1));
    emit(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH,
         d.add ? DPU_RDMA_RDMA_EW_SURF_NOTCH_EW_SURF_NOTCH(notch) : 0);

    if (fusedPool()) {
      const FusedMaxPool& m = d.max_pool;
      detail::PpuJob j;
      j.in_w = d.outW();
      j.in_h = d.outH();
      j.channels = out_c_aligned;
      j.out_w = unsigned(poolW());
      j.out_h = unsigned(poolH());
      j.kernel_w = j.kernel_h = unsigned(m.kernel);
      j.stride = unsigned(m.stride);
      j.pad_top = unsigned(m.pad_top);
      j.pad_left = unsigned(m.pad_left);
      j.pad_bottom = detail::reachedPad(d.outH(), poolH(), m.kernel, m.stride, m.pad_top);
      j.pad_right = detail::reachedPad(d.outW(), poolW(), m.kernel, m.stride, m.pad_left);
      j.out_addr = outputBase();
      j.flying_in = true;
      detail::emitPpu(r, j);
    }

    // PC tail: next-task address and fetch amount (filled in when the task
    // is chained to another), the version word the TRM requires before
    // op_en, then op_en for every block.
    emit(REG_PC_BASE_ADDRESS, 0);
    emit(REG_PC_REGISTER_AMOUNTS, 0);
    r.push_back(0x0041000000000000ull);
    // 0x1d: op_en plus the per-block enables in bits 1..4 (CNA, CORE, DPU,
    // DPU_RDMA groups) -- the value Mesa writes for a convolution; a fused
    // pool adds the PPU's (0x20).
    raw(0x81, REG_PC_OPERATION_ENABLE,
        (14u << 1) | PC_OPERATION_ENABLE_OP_EN(1) | (fusedPool() ? 0x20u : 0u));
  }

  std::vector<TaskCommands> commands() const {
    std::vector<TaskCommands> out(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
      emitTask(out[i].words, tasks[i]);
      // A fused pool adds the PPU (0x20, not its RDMA) and finishes last.
      out[i].enable_mask = 0xd | (fusedPool() ? 0x20u : 0u);
      out[i].int_mask = fusedPool() ? abi::kIntPpu : abi::kIntDpu;
      out[i].lut = rq.lut;
      out[i].core = tasks[i].core;
      out[i].share = share;
      out[i].dpu_operand = d.add;
    }
    return out;
  }

  void compile() {
    compiled = true;
    const auto cmds = commands();
    chain = core == kAllCores ? detail::buildSteps(dev, {cmds}) : detail::buildChain(dev, core_mask, cmds);
    task_words.clear();
    patches.clear();
    size_t feature_words = 0;
    for (size_t i = 0; i < cmds.size(); ++i) {
      const auto& words = cmds[i].words;
      task_words.push_back(uint32_t(words.size()));
      for (size_t k = 0; k < words.size(); ++k) {
        const uint32_t reg = uint32_t(words[k] & 0xffff);
        const uint32_t value = uint32_t(words[k] >> 16);
        Role role;
        if (reg == REG_CNA_FEATURE_DATA_ADDR) {
          role = kInput;
          ++feature_words;
        } else if (reg == REG_DPU_DST_BASE_ADDR || (fusedPool() && reg == REG_PPU_DST_BASE_ADDR)) {
          // With a fused pool the DPU writes nothing, but its address must
          // still be a valid one: the pool's output, patched with it.
          role = kOutput;
        } else if (d.add && (reg == REG_DPU_RDMA_RDMA_SRC_BASE_ADDR || reg == REG_DPU_RDMA_RDMA_EW_BASE_ADDR)) {
          role = kAddend;
        } else {
          continue;
        }
        patches.push_back({chain.list_offset[i] + k * 8, role, value - baseOf(role)});
      }
    }
    if (feature_words != cmds.size()) fail("every task must set FEATURE_DATA_ADDR once");
  }

  /// Re-points every address word at the current bindings.
  void patchAddresses() {
    if (!compiled) return;
    auto* bytes = chain.regcmd->as<uint8_t>();
    for (const Patch& pt : patches) {
      uint64_t w;
      std::memcpy(&w, bytes + pt.byte_offset, 8);
      w = (w & ~(uint64_t(0xffffffffu) << 16)) | (uint64_t(baseOf(pt.role) + pt.extra) << 16);
      std::memcpy(bytes + pt.byte_offset, &w, 8);
    }
    chain.regcmd->syncToDevice();
  }

  void bind(Binding& b, const Buffer* buffer, size_t offset, size_t need, const char* what) {
    if (buffer && (offset > buffer->size() || buffer->size() - offset < need)) {
      std::ostringstream os;
      os << "bound " << what << " holds " << (buffer->size() > offset ? buffer->size() - offset : 0)
         << " bytes past the offset, the convolution needs " << need;
      fail(os.str());
    }
    if (buffer && buffer->domain() != dev.domain()) {
      std::ostringstream os;
      os << "bound " << what << " lives in NPU address space " << buffer->domain() << ", the convolution in "
         << dev.domain() << " (one Device for a program and its buffers)";
      fail(os.str());
    }
    b.buffer = buffer;
    b.offset = buffer ? offset : 0;
    patchAddresses();
  }

  void submit() {
    if (!compiled) compile();
    const auto t0 = std::chrono::steady_clock::now();
    detail::runChain(dev, chain, core);
    last_npu_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    outputBuffer().syncFromDevice();
  }
};

Conv2d::Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights,
               const int32_t* bias, int core)
    : Conv2d(dev, desc, weights, bias, core, nullptr) {}

Conv2d::Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights, const int32_t* bias,
               int core, const Conv2d& shared)
    : Conv2d(dev, desc, weights, bias, core, shared.p_.get()) {}

Conv2d::Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights,
               const int32_t* bias, int core, const Impl* shared)
    : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.user = p.d = desc;
  const Conv2dDesc& d = p.user;
  // DECONV mode writes an odd number of output channels wrong (measured:
  // 3 and 7 off, 4, 6, 8, 12, 16, 20 and 24 exact, fp16 and int8): one
  // more, its weights zero, into the padding of the same output atom (an
  // odd count and the even one after it never straddle a multiple of 8).
  std::vector<uint8_t> w_even;
  std::vector<int32_t> b_even;
  if (desc.deconv && (desc.out_c & 1) && !desc.depthwise && desc.out_c > 0 && weights) {
    Conv2dDesc& e = p.d;
    const size_t per = size_t(desc.kernel_h) * size_t(desc.kernel_w) * size_t(desc.in_c) * (desc.fp16 ? 2 : 1);
    const uint8_t zero =
        desc.fp16 ? 0 : uint8_t(desc.weight_zero_points.empty() ? desc.weight.zero_point : 128);
    w_even.assign(weights, weights + per * size_t(desc.out_c));
    w_even.resize(per * size_t(desc.out_c + 1), zero);
    b_even.assign(size_t(desc.out_c + 1), 0);
    if (bias) std::copy(bias, bias + desc.out_c, b_even.begin());
    ++e.out_c;
    if (!e.weight_scales.empty())
      e.weight_scales.push_back(*std::min_element(e.weight_scales.begin(), e.weight_scales.end()));
    if (!e.weight_zero_points.empty()) e.weight_zero_points.push_back(128);
    if (!e.prelu.empty()) e.prelu.push_back(0.f);
    weights = w_even.data();
    bias = b_even.data();
  }
  // int8, one input channel (OSNet x0.25's gates): two, the second's
  // weights the zero point. A one-channel tensor fills its 16-channel atom
  // all the same, so the second reads that atom's padding, times nothing.
  std::vector<uint8_t> w_two;
  if (!desc.fp16 && desc.in_c == 1 && !desc.depthwise && !desc.pixels.enabled && !desc.packed_input && weights) {
    Conv2dDesc& e = p.d;
    const size_t taps = size_t(e.kernel_h) * size_t(e.kernel_w), OC = size_t(e.out_c);
    w_two.resize(OC * taps * 2);
    for (size_t oc = 0; oc < OC; ++oc) {
      const uint8_t zero = uint8_t(e.weight_zero_points.empty() ? e.weight.zero_point : e.weight_zero_points[oc]);
      for (size_t t = 0; t < taps; ++t) {
        w_two[(oc * taps + t) * 2] = weights[oc * taps + t];
        w_two[(oc * taps + t) * 2 + 1] = zero;
      }
    }
    e.in_c = 2;
    weights = w_two.data();
  }
  if (core < 0 || core > kAllCores) fail("core must be 0, 1, 2 or kAllCores");
  p.core = core;
  p.core_mask = coreMaskOf(core);
  p.parts = core == kAllCores ? 3 : 1;
  if (d.in_h <= 0 || d.in_w <= 0 || d.in_c <= 0 || d.out_c <= 0) fail("empty shape");
  if (d.max_pool.enabled && core == kAllCores) fail("a fused max pool runs on one core");
  p.pix = d.pixels.enabled;
  if (d.packed_input) {
    if (!d.fp16 || d.in_c != 1 || d.depthwise || d.pixels.enabled || d.kernel_h != 1 || d.kernel_w != 1 || d.stride != 1 ||
        d.pad_top || d.pad_bottom || d.pad_left || d.pad_right)
      fail("packed_input: an fp16 1x1 convolution of one input channel");
    p.pix = p.pk = true;
    p.pix_channels = 1;
    p.pix_stride = unsigned(d.in_w);
  } else if (p.pix) {
    p.pix_channels = unsigned(d.pixels.channels ? d.pixels.channels : d.in_c);
    p.pix_stride = unsigned(d.pixels.stride ? d.pixels.stride : d.in_w);
    if (p.pix_channels != 3 && p.pix_channels != 4)
      fail("pixel input needs 3 or 4 bytes per pixel");
    if (unsigned(d.in_c) > p.pix_channels) fail("pixel input: in_c exceeds the bytes per pixel");
    if (p.pix_stride < unsigned(d.in_w)) fail("pixel input: stride shorter than the image width");
    if (d.depthwise) fail("pixel input feeds a regular convolution, not a depthwise one");
    // The NPU reads the bytes between the image width and the stride as
    // pixels (measured): a kernel window that reaches past the width would
    // see them instead of the padding value.
    const int last_col = (d.outW() - 1) * d.stride - d.pad_left + d.kernel_w - 1;
    if (p.pix_stride > unsigned(d.in_w) && last_col >= d.in_w)
      fail("pixel input: with right padding the rows must be exactly in_w pixels apart "
           "(the NPU reads the bytes past the width as pixels, not as padding)");
  } else if (p.d.in_c < 2 && !d.fp16) {
    fail("single-channel input: a depthwise or packed one is not supported");
  }
  if (d.kernel_h < 1 || d.kernel_w < 1 || d.kernel_h > 16 || d.kernel_w > 16) fail("kernel sides must be 1..16");
  if (d.dilation < 1 || d.dilationH() < 1 || d.dilation > 31 || d.dilationH() > 31) fail("dilations must be 1..31");
  if ((d.dilation > 1 || d.dilationH() > 1) && (d.deconv || p.pix || d.max_pool.enabled))
    fail("dilation: not with a transposed convolution, pixel or packed input, or a fused pool");
  if (d.add_mul && (!d.fp16 || !d.add)) fail("add_mul: an fp16 convolution with an addend");
  if (d.add_min && (!d.fp16 || !d.add || d.add_mul)) fail("add_min: an fp16 convolution with an addend, no product");
  if (d.bf16 && (!d.fp16 || d.add || d.activation != Activation::kNone || !d.prelu.empty()))
    fail("bf16: an fp16 convolution without an addend or activation");
  // (1-D, along one row: the kernel may pass the stride, with the
  // ConvTranspose's own padding left and right)
  const bool deconv_1d = d.deconv && d.deconvH() == 1 && d.kernel_h == 1;
  // (a stride of 1 along the row when the vertical one is 2 or more: a
  // pixel shuffle's second half, down the columns)
  // (strides of 2, 4 and 8 alone: the NPU takes any other for 1)
  const auto deconv_stride = [](int v) { return v == 1 || v == 2 || v == 4 || v == 8; };
  if (d.deconv && (!deconv_stride(d.deconv) || !deconv_stride(d.deconvH())))
    fail("deconvolution: strides of 2, 4 or 8 (or 1 along one axis)");
  if (d.deconv && (d.deconv < 1 || (d.deconv < 2 && d.deconvH() < 2) || d.deconv > 8 || d.deconvH() < 1 ||
                   d.deconvH() > 8 || d.kernel_h != d.deconvH() ||
                   (deconv_1d ? d.kernel_w < d.deconv || d.kernel_w > 16 || d.pad_left >= d.kernel_w ||
                                    d.pad_right >= d.kernel_w
                              : d.kernel_w != d.deconv || d.pad_left || d.pad_right) ||
                   d.stride != 1 || d.stride_h > 1 || d.pad_top || d.pad_bottom || d.depthwise || p.pix ||
                   d.max_pool.enabled))
    fail("deconvolution: kernel == stride (2..8; 1..8 vertically), no padding, a plain convolution otherwise");
  if (d.stride < 1 || d.stride > 7 || d.strideH() < 1 || d.strideH() > 7) fail("strides must be 1..7");
  if (d.depthwise && d.in_c != d.out_c) fail("depthwise needs out_c == in_c");
  // (a plain convolution splits into runs of fewer than 8192 channels: splitTasks)
  if ((d.depthwise || d.deconv || !d.row_scale.empty() || !d.col_scale.empty()) &&
      (d.out_c + (d.fp16 ? 15 : 31)) / (d.fp16 ? 16 : 32) * (d.fp16 ? 16 : 32) >= 8192)
    fail("a depthwise or transposed convolution, or one with row or column factors, of 8192 channels or more");
  if (d.outH() <= 0 || d.outW() <= 0) fail("kernel larger than the padded input");
  if (d.fp16) {
    if (d.max_pool.enabled || (p.pix && !p.pk)) fail("fp16: no fused pool or pixel input yet");
    if (d.add && d.activation != Activation::kNone && d.activation != Activation::kRelu)
      fail("fp16: an addend takes no lookup-table activation (both use the EW stage)");
    if (d.activation != Activation::kNone && d.activation != Activation::kRelu && d.activation != Activation::kLeakyRelu &&
        detail::lutIdFor(d.activation, d.act_alpha, d.act_beta, d.lut_out_step, &d.lut_table) == 0)
      fail("fp16: only ReLU, LeakyReLU or PReLU");
    if (!d.prelu.empty() && d.prelu.size() != size_t(d.out_c)) fail("fp16: one PReLU slope per output channel");
  }
  if (d.post_mul != 1.f || d.post_add != 0.f) {
    if (d.fp16 || p.lutFn() == 0 || !(d.post_mul > 0.f) || !std::isfinite(d.post_add))
      fail("post_mul / post_add: an int8 lookup-table activation, post_mul > 0");
  }
  if (!d.row_scale.empty() || !d.col_scale.empty()) {
    if (d.fp16 || d.add || d.deconv || !d.prelu.empty() || d.max_pool.enabled || p.pix || d.packed_input ||
        d.activation != Activation::kNone)
      fail("row / column factors: an int8 convolution without addend, activation, pool or image input");
    if ((!d.row_scale.empty() && d.row_scale.size() != size_t(d.outH())) ||
        (!d.col_scale.empty() && d.col_scale.size() != size_t(d.outW())))
      fail("row / column factors: one per output row / column");
  }
  if (d.int4 && (d.fp16 || d.float_output || d.kernel_h != 1 || d.kernel_w != 1 || d.stride != 1 || d.strideH() != 1 ||
                 d.pad_top || d.pad_bottom || d.pad_left || d.pad_right || d.add || d.relu ||
                 d.activation != Activation::kNone || !d.prelu.empty() || d.max_pool.enabled || d.pixels.enabled ||
                 d.packed_input || !d.row_scale.empty() || !d.col_scale.empty() || d.deconv || d.depthwise ||
                 !d.weight_scales.empty() || d.input.zero_point != 128 || d.weight.zero_point != 128 ||
                 d.post_mul != 1.f || d.post_add != 0.f))
    fail("int4: a symmetric 1x1 convolution (zero points 128), stride 1, no padding, nothing after it");
  if (d.float_output &&
      (d.fp16 || d.add || d.relu || d.activation != Activation::kNone || !d.prelu.empty() || d.max_pool.enabled ||
       d.pixels.enabled || d.packed_input || !d.row_scale.empty() || !d.col_scale.empty() || d.deconv ||
       !d.weight_scales.empty() || d.post_mul != 1.f || d.post_add != 0.f))
    fail("float_output: an int8 convolution with per-tensor weights and nothing after it");
  if (!d.fp16 && !d.prelu.empty()) {
    if (d.prelu.size() != size_t(d.out_c) || d.add) fail("int8 PReLU: one slope per output channel, no addend");
    for (float a : d.prelu)
      if (!(a >= -2.f && a < 2.f)) fail("int8 PReLU: slopes in [-2, 2)");
  }
  for (const QuantParam* q : {&d.input, &d.weight, &d.output})
    if (!d.fp16 && (q->zero_point < 0 || q->zero_point > 255 || !(q->scale > 0)))
      fail("zero points must be 0..255 and scales positive");
  if (!d.weight_scales.empty()) {
    if (d.weight_scales.size() != size_t(d.out_c)) fail("weight_scales needs one scale per output channel");
    for (float v : d.weight_scales)
      if (!(v > 0) || !std::isfinite(v)) fail("weight scales must be positive");
  }
  if (!d.weight_zero_points.empty()) {
    if (d.weight_zero_points.size() != size_t(d.out_c))
      fail("weight_zero_points needs one zero point per output channel");
    for (int v : d.weight_zero_points)
      if (v < 0 || v > 255) fail("weight zero points must be 0..255");
  }
  if (!weights) fail("weights are required");
  if (d.activation != Activation::kNone && d.activation != Activation::kRelu && (d.add || d.relu))
    fail("a lookup-table activation does not combine with add or relu");
  if (d.activation == Activation::kClip && (d.act_alpha < -8 || d.act_beta > 8 || d.act_alpha >= d.act_beta))
    fail("a clip activation needs -8 <= low < high <= 8");
  if (d.add && (d.addend.zero_point < 0 || d.addend.zero_point > 255 || !(d.addend.scale > 0)))
    fail("the addend's zero point must be 0..255 and its scale positive");

  // From here on the convolution the NPU runs (packed or not).
  std::vector<uint8_t> packed_w;
  std::vector<int32_t> packed_b;
  if (p.packRows(weights, bias, packed_w, packed_b)) {
    weights = packed_w.data();
    bias = packed_b.data();
  }
  const Conv2dDesc& n = p.d;
  p.in_c_aligned = alignUp(std::max<unsigned>(n.in_c, p.fa()), p.fa());
  // A depthwise convolution reads its channels in groups of 64, the last
  // one 16, 32 or 64 wide (Impl::dwLastGroupPad): 40 or 48 channels are read
  // as 64 (measured: told 48, the NPU gets every output wrong).
  if (n.depthwise) {
    const unsigned G = 64 / p.eb();
    p.in_c_aligned = unsigned(n.in_c) / G * G + (n.in_c % int(G) ? Impl::dwLastGroupPad(unsigned(n.in_c), p.eb()) : 0);
  }
  // fp16 weights: a kernel position of 3 atoms (mod 4) is stored as 4, the
  // 4th zero (the vendor runtime: 24 channels as 32; 24 or 56 stored as is
  // give wrong outputs).
  p.w_c = p.in_c_aligned;
  if (n.fp16 && !n.depthwise && (p.w_c / 8) % 4 == 3) p.w_c += 8;
  p.out_c_aligned = alignUp(std::max<unsigned>(n.out_c, p.wa()), p.wa());
  if (n.depthwise) {  // 64-byte groups: 64 int8 channels, 32 fp16
    if (unsigned(n.out_c) <= p.wa()) p.out_c_aligned *= 2;
    p.out_c_aligned = alignUp(p.out_c_aligned, 2 * p.wa());
  }
  p.kernels = n.depthwise ? 1 : alignUp(n.out_c, 2);

  if (d.max_pool.enabled) {
    const FusedMaxPool& m = d.max_pool;
    if (m.kernel < 1 || m.kernel > 8 || m.stride < 1 || m.stride > 8) fail("fused pool: kernel / stride 1..8");
    if (m.pad_top < 0 || m.pad_left < 0 || m.pad_bottom < 0 || m.pad_right < 0 || m.pad_top >= m.kernel ||
        m.pad_left >= m.kernel || m.pad_bottom >= m.kernel || m.pad_right >= m.kernel)
      fail("fused pool: padding must be 0 .. kernel - 1");
    if (p.poolH() <= 0 || p.poolW() <= 0) fail("fused pool: kernel larger than the padded output");
    if (unsigned(p.poolW()) > detail::maxPoolTaskWidth(unsigned(m.kernel), unsigned(m.stride)))
      fail("fused pool: too wide for one pooling task");
  }
  p.splitTasks();
  if (d.max_pool.enabled && p.tasks.size() != 1)
    fail("a fused max pool needs the convolution to fit in one task");
  if (shared) {
    // The packed weights depend on the channels, the kernel, the precision
    // and the cores' buffer, not on the input's size: the other
    // convolution's buffer serves this one as it is.
    const Conv2dDesc& o = shared->d;
    if (o.fp16 != n.fp16 || o.bf16 != n.bf16 || o.in_c != n.in_c || o.out_c != n.out_c ||
        o.kernel_h != n.kernel_h || o.kernel_w != n.kernel_w || o.depthwise != n.depthwise ||
        shared->w_c != p.w_c || shared->in_c_aligned != p.in_c_aligned || shared->core_mask != p.core_mask ||
        shared->pack_in != 1 || shared->pack_out != 1 || p.pack_in != 1 || p.pack_out != 1 || !shared->weights)
      fail("shared weights: the same channels, kernel, precision and cores, no row packing");
    p.weights = shared->weights;
    p.group_offset = shared->group_offset;
  } else {
    p.packWeights(weights);
  }
  p.computeBiases(weights, bias);
  p.computeRequant();
  p.writeBiases();
  if (p.pix && !p.pk) p.computePixelConvert();
}

Conv2d::~Conv2d() = default;
Conv2d::Conv2d(Conv2d&&) noexcept = default;
Conv2d& Conv2d::operator=(Conv2d&&) noexcept = default;

void Conv2d::run(const uint8_t* in, uint8_t* out) {
  Impl& p = *p_;
  const Conv2dDesc& d = p.user;
  p.ownBuffers();
  if (p.bound_in.buffer) bindInput(nullptr);
  const unsigned H = d.in_h, W = d.in_w, C = d.in_c;
  if (p.pix) {
    // The image goes in as it is: the NPU converts it.
    std::memcpy(p.input->data(), in, p.inputBytes());
  } else {
    // NHWC uint8 -> [C/16][H][W][16] int8 (x - 128); padding channels hold
    // the zero point so they contribute nothing.
    int8_t* dst = p.input->as<int8_t>();
    const int8_t pad = int8_t(d.input.zero_point - 0x80);
    for (unsigned g = 0; g < p.userInAligned() / kFeatureAtomic; ++g)
      for (unsigned y = 0; y < H; ++y)
        for (unsigned x = 0; x < W; ++x) {
          const uint8_t* src = in + (size_t(y) * W + x) * C;
          int8_t* o = dst + ((size_t(g) * H + y) * W + x) * kFeatureAtomic;
          for (unsigned c = 0; c < kFeatureAtomic; ++c) {
            const unsigned ch = g * kFeatureAtomic + c;
            o[c] = ch < C ? int8_t(int(src[ch]) - 0x80) : pad;
          }
        }
  }
  p.input->syncToDevice();
  p.submit();
  readOutput(out);
}

void Conv2d::updateWeights(const uint8_t* weights) {
  Impl& p = *p_;
  if (p.pack_in > 1 || p.pack_out > 1) fail("updateWeights on a row-packed convolution");
  p.packWeights(weights);
}

std::vector<int32_t> Conv2d::weightOrder16() const {
  if (p_->pack_in > 1 || p_->pack_out > 1) fail("weightOrder16 on a row-packed convolution");
  return p_->weightOrder16();
}

uint16_t* Conv2d::weights16() {
  if (!p_->d.fp16 || !p_->weights) fail("weights16: an fp16 convolution with its weights");
  return p_->weights->as<uint16_t>();
}

void Conv2d::syncWeights() { p_->weights->syncToDevice(); }

float* Conv2d::biasesF32() {
  if (!p_->d.fp16 || !p_->biases) fail("biasesF32: an fp16 convolution with its biases");
  return p_->biases->as<float>();
}

void Conv2d::syncBiases() { p_->biases->syncToDevice(); }

void Conv2d::bindInput(const Buffer* buffer, size_t offset) {
  p_->bind(p_->bound_in, buffer, offset, p_->inputBytes(), "input");
}

void Conv2d::bindOutput(const Buffer* buffer, size_t offset) {
  p_->bind(p_->bound_out, buffer, offset, p_->outputBytes(), "output");
}

void Conv2d::bindAddend(const Buffer* buffer, size_t offset) {
  if (!p_->d.add) fail("bindAddend on a convolution without add");
  p_->bind(p_->bound_add, buffer, offset, p_->convOutBytes(), "addend");
}

void Conv2d::setAddend(const uint8_t* a) {
  Impl& p = *p_;
  const Conv2dDesc& d = p.user;
  if (!d.add) fail("setAddend on a convolution without add");
  if (d.fp16) fail("setAddend: an fp16 convolution's addend is bound (bindAddend)");
  p.ownBuffers();
  const unsigned OH = d.outH(), OW = d.outW(), OC = d.out_c;
  int8_t* dst = p.addend->as<int8_t>();
  const unsigned surfaces = alignUp(p.out_c_aligned, kFeatureAtomic) / kFeatureAtomic;
  for (unsigned g = 0; g < surfaces; ++g)
    for (unsigned y = 0; y < OH; ++y)
      for (unsigned x = 0; x < OW; ++x) {
        int8_t* o = dst + ((size_t(g) * OH + y) * OW + x) * kFeatureAtomic;
        for (unsigned c = 0; c < kFeatureAtomic; ++c) {
          const unsigned ch = g * kFeatureAtomic + c;
          o[c] = ch < OC ? int8_t(int(a[(size_t(y) * OW + x) * OC + ch]) - 0x80)
                         : int8_t(d.addend.zero_point - 0x80);
        }
      }
  p.addend->syncToDevice();
  if (p.bound_add.buffer) bindAddend(nullptr);
}

size_t Conv2d::outputBytes() const { return p_->outputBytes(); }
size_t Conv2d::addendBytes() const { return p_->convOutBytes(); }
int Conv2d::outputHeight() const { return p_->finalH(); }
int Conv2d::outputWidth() const { return p_->finalW(); }

std::vector<TaskCommands> Conv2d::commands() const {
  if (p_->unbound()) const_cast<Impl&>(*p_).ownBuffers();  // what is not bound reads / writes its own
  return p_->commands();
}

void Conv2d::run() {
  if (p_->unbound()) p_->ownBuffers();
  p_->submit();
}

size_t Conv2d::inputBytes() const { return p_->inputBytes(); }

void Conv2d::readOutput(uint8_t* out) const {
  const Impl& p = *p_;
  const Conv2dDesc& d = p.user;
  if (p.f32out() || p.i4()) fail("readOutput: a float_output or int4 convolution's output is raw (rawOutput())");
  const int8_t* base = p.outputBuffer().as<int8_t>();
  if (!base) fail("the output buffer has no CPU mapping");
  const int8_t* raw = base + p.bound_out.offset;
  const unsigned OH = unsigned(p.finalH()), OW = unsigned(p.finalW()), OC = d.out_c;
  for (unsigned y = 0; y < OH; ++y)
    for (unsigned x = 0; x < OW; ++x) {
      uint8_t* o = out + (size_t(y) * OW + x) * OC;
      for (unsigned oc = 0; oc < OC; ++oc) {
        const unsigned g = oc / kFeatureAtomic, c = oc % kFeatureAtomic;
        o[oc] = uint8_t(int(raw[((size_t(g) * OH + y) * OW + x) * kFeatureAtomic + c]) + 0x80);
      }
    }
}

const Conv2dDesc& Conv2d::desc() const { return p_->user; }
const Conv2dDesc& Conv2d::npuDesc() const { return p_->d; }
int Conv2d::inputRowPack() const { return int(p_->pack_in); }
int Conv2d::outputRowPack() const { return int(p_->pack_out); }
const Requant& Conv2d::requant() const { return p_->rq; }
const PixelConvert& Conv2d::pixelConvert() const { return p_->pc; }
const LutTable& Conv2d::lutTable() const {
  static const LutTable none;
  return p_->lutFn() ? detail::lutSpec(p_->lutFn()) : none;
}
const Buffer& Conv2d::rawOutput() const { return p_->outputBuffer(); }
int Conv2d::taskCount() const { return int(p_->tasks.size()); }
double Conv2d::lastNpuUs() const { return p_->last_npu_us; }

std::vector<uint64_t> Conv2d::regcmdWords() const {
  std::vector<uint64_t> all;
  if (!p_->compiled) p_->compile();
  const auto* bytes = p_->chain.regcmd->as<const uint8_t>();
  for (size_t i = 0; i < p_->task_words.size(); ++i) {
    const auto* w = reinterpret_cast<const uint64_t*>(bytes + p_->chain.list_offset[i]);
    all.insert(all.end(), w, w + p_->task_words[i]);
  }
  return all;
}

}  // namespace rcdl::npu

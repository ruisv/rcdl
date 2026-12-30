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
#include "cbuf_ring.h"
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
#include "tiling.h"
#include "weight_pack.h"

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
  bool zero_bias_ = false;
  int64_t bias_worst_ = -1;  // max un-doubled worst value; -1 if not computed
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

  // RK3576: the NPU's compute registers differ from the RK3588 map (offsets,
  // field packing, extra registers). When set, the RK3576 paths in
  // packWeights / writeBiases / emitTask are used.
  bool rk3576 = false;
  std::unique_ptr<Buffer> pkIn;  // (RK3576: an image's copy with padded rows, rkPadRows)
  Impl(const Device& device) : dev(device), rk3576(device.isRk3576()) {}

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
  unsigned wa() const { return (d.fp16 ? 16 : i4() ? 64 : 32) / (rk_half ? 2 : 1); }
  /// The kernels come in whole units: two, or with int4 four, zeros after the
  /// last. A 64-byte entry holds 32 int4 channels of four kernels; with two in
  /// the last one an RK3588 got the group wrong past 32 input channels.
  unsigned kernelUnit() const { return i4() ? 4 : 2; }
  // RK3576: a group of kernels past the 3 banks weights can have (3x3 over 1024 int8
  // channels: 288 KB). A task of half a group, one output surface, needs room for that half
  // only: every task computes one, and the weights are packed in halves.
  bool rk_half = false;
  unsigned prelu_down = 0;  // RK3576: bits its int8 PReLU stage gives up (rk3576PreluDown)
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
    if (rk3576) return false;  // RK3576: LeakyReLU through the DPU lookup table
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
    // RK3588 splits slopes outside [0,1) across the BS stage; RK3576's DPU
    // PReLU takes signed Q14 slopes in the BN stage directly.
    return !rk3576 && prelu8pc() &&
           std::any_of(d.prelu.begin(), d.prelu.end(), [](float a) { return !(a >= 0.f && a < 1.f); });
  }
  detail::ConstSlice slopes;  // PReLU slopes, one per output channel (fp16; int8: int16 multipliers)
  detail::ConstSlice lut_bn;  // RK3576: BN/LUT parameter record read by the DPU_RDMA (0x5030)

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
    if (rkPadRows()) return pkIn ? pkIn->dmaAddr() : 0;
    return bound_in.buffer ? uint32_t(bound_in.buffer->dmaAddr() + bound_in.offset)
                           : input ? input->dmaAddr() : 0;
  }
  void preparePkIn() {
    if (!rkPadRows() || !pkIn) return;
    const Buffer* from = bound_in.buffer ? bound_in.buffer : input.get();
    if (!from) return;
    const size_t off = bound_in.buffer ? bound_in.offset : 0, row = size_t(pix_stride) * pbpp(), pitch = fcPitchBytes();
    from->syncFromDevice(off, row * size_t(user.in_h));
    const uint8_t* a = from->as<const uint8_t>() + off;
    uint8_t* b = pkIn->as<uint8_t>();
    for (int y = 0; y < user.in_h; ++y) std::memcpy(b + size_t(y) * pitch, a + size_t(y) * row, size_t(user.in_w) * pbpp());
    pkIn->syncToDevice();
  }
  /// RK3576 first-conv pixel input row pitch: rows are read in 16-byte units,
  /// so the internal input buffer holds each row padded to a multiple of 16
  /// bytes (the logical width is still programmed into the CNA).
  size_t fcPitchBytes() const {
    if (!rk3576 || !pix || pk) return 0;
    // The vendor's first-conv input buffer pads the row width to a multiple
    // of 16 pixels (not 16 bytes): 70 RGB pixels -> 80 pixels -> 240 bytes.
    return size_t(alignUp(unsigned(user.in_w), 16u)) * pbpp();
  }
  /// The image's rows are not at the pitch the hardware reads: the tasks read a copy
  /// whose rows are (preparePkIn).
  bool rkPadRows() const { return fcPitchBytes() != 0 && size_t(pix_stride) * pbpp() != fcPitchBytes(); }
  uint32_t outputBase() const {
    return bound_out.buffer ? uint32_t(bound_out.buffer->dmaAddr() + bound_out.offset)
                            : output ? output->dmaAddr() : 0;
  }
  void ownBuffers() {
    if (input) return;
    const size_t inBytes = inputBytes();
    input = std::make_unique<Buffer>(dev, inBytes * 2, Buffer::kCacheable, core_mask);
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
    if (rk3576 && d.fp16 && !pix) {
      const unsigned c = d.depthwise ? std::max(userInAligned(), in_c_aligned) : w_c;
      return bytesOf(size_t(c) * user.in_h * user.in_w);
    }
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
    if (rk3576) return false;
    if (!u.pack_rows || u.float_output || u.int4 || u.depthwise || u.add || u.max_pool.enabled || u.fp16 || u.deconv || !u.prelu.empty() ||
        u.dilation != 1 || u.dilationH() != 1 || u.signed_weights || u.weight_row_stride ||
        !u.row_scale.empty() || !u.col_scale.empty() || (u.in_c == 1 && !u.fp16))
      return false;  // (a PReLU's slopes are per output channel; factors per output row and column;
                     // one input channel is two, the constructor's)
    const int sy = u.strideH(), kh = u.kernel_h, kw = u.kernel_w, pt = u.pad_top;
    // The output decides: a narrow output halves the DPU's work, and a
    // narrow input packed with it keeps the convolution engine on 32
    // channels. An input packed on its own does not pay (measured, 16 -> 32
    // stride 2 with SiLU: the DPU's output is the bound either way).
    if (u.out_c > 16 || u.outH() % 2 != 0) return false;
    // A map past the 11-bit widths runs in column bands, and only unpacked
    // (columnBands): a detector's box decoding over 2100 or 8400 positions.
    if (u.in_w > 0x7ff || u.outW() > 0x7ff) return false;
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
  // RK3576: a core has 7 banks of 64 KB (448 KB of the 1 MB both cores share), at most
  // 5 of them for data (0x1018, as the vendor runtime sets it).
  unsigned cbufBanks() const { return rk3576 ? 7u : kCbufBanks; }
  unsigned cbufEpb() const { return rk3576 ? 512u : kCbufEntriesPerBank; }
  /// RK3576: the banks the weights get, always streamed. Two (beside 5 of data) hold two
  /// groups of kernels of up to a bank each; larger groups get three, as the vendor runtime
  /// gives them (measured: a 1x3 1090 -> 1024, 103 KB a group, hangs with two).
  unsigned rkWeightBanks() const {
    const unsigned b = kernelGroupBanks() == 1 ? 2u : std::max(3u, kernelGroupBanks());
    if (b > 3) {
      std::ostringstream os;
      os << "RK3576: one group of kernels needs " << b << " convolution-buffer banks of 64 KB, 3 at most";
      fail(os.str());
    }
    return b;
  }
  /// The most input rows one task may read (taskRowLimit, tiling.h).
  unsigned maxTaskRows() const { return detail::taskRowLimit(unsigned(d.extentH()), bool(pix), rk3576); }
  unsigned inputBanks(unsigned width = 0) const {
    return divUp(entriesPerSlice(width) * d.in_h, cbufEpb());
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
    const unsigned need = unsigned(d.extentH() + (rk3576 ? 0 : d.strideH()));
    // The longest row, in 64-byte entries: RK3576 fills its 5 banks with one (vendor).
    const unsigned max_row = rk3576 ? 5120u : 2048u;
    const unsigned banks = cbufBanks(), epb = cbufEpb();
    auto fits = [&](unsigned xw) {
      bool reuse = wb < banks;
      const auto rows = [&](unsigned b) { return epb * b / entriesPerSlice(xw); };
      if (reuse && inputBanks(xw) > banks - wb && rows(banks - wb) < need) reuse = false;
      const unsigned min_w = rk3576 ? rkWeightBanks() : reuse ? wb : std::min(2 * kgb, std::max(kgb, banks - 1));
      if (min_w >= banks) return true;  // (rowTasksOf says why)
      return inputBanks(xw) <= banks - min_w || rows(banks - min_w) >= need;
    };
    unsigned n = 1;
    for (;;) {
      const unsigned ow = divUp(unsigned(d.outW()), n);
      const unsigned xw = std::min((ow - 1) * unsigned(d.stride) + unsigned(d.extentW()), unsigned(d.in_w));
      // (CNA_DATA_SIZE0/2: input and output widths of 11 bits)
      if ((rowEntries64(xw) <= max_row && xw <= 0x7ffu && ow <= 0x7ffu && fits(xw)) || ow <= 1) return n;
      ++n;
    }
  }
  /// Banks the weights of `kn` kernels take, all of them (cbuf::heldBytes): what
  /// is kept for the next task overwrote its own beginning where one was missing
  /// (a 7x1 272 -> 205 in fp16 on three cores: 77 kernels fit 9 banks, the 78
  /// that are stored did not, and every row past the first task was wrong).
  unsigned weightBanks(unsigned kn) const {
    const size_t bytes = d.depthwise ? bytesOf(d.kernel_w * d.kernel_h * alignUp(in_c_aligned, 64 / eb()))
                                     : cbuf::heldBytes(ringWeights(), kn);
    // Mesa adds a spare bank. The vendor runtime does not (a 3x3x16x16 stem
    // gets one weight bank and eleven data banks), and every probe shape is
    // exact without it; the spare bank only costs data rows per task.
    return std::max(1u, divUp(divUp(unsigned(bytes), kCbufEntrySize), cbufEpb()));
  }

  /// Banks one group of kWeightAtomic kernels takes: the least a streamed
  /// weight tensor must be given.
  unsigned kernelGroupBanks() const {
    const unsigned group = d.depthwise ? 1 : std::min<unsigned>(kernels, wa());
    const unsigned bytes =
        unsigned(bytesOf(d.kernel_w * d.kernel_h * (d.depthwise ? alignUp(in_c_aligned, 64 / eb()) : w_c))) * group;
    return std::max(1u, divUp(divUp(bytes, kCbufEntrySize), cbufEpb()));
  }

  /// RK3576: whether the kernels must go in halves of a group: a group is past
  /// the 3 weight banks (192 KB), or a layer's only one is, as they hold it.
  bool needsHalfGroups() const {
    return kernelGroupBanks() > 3 || (kernels < wa() && !cbuf::groupFits(ringWeights(), kernels));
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
        // (half groups go one to a task, as in splitTasks)
        const unsigned step = rk_half ? wa() : kernels;
        for (unsigned k0 = 0; k0 < kernels; k0 += step) {
          const unsigned kn = rk_half ? std::min(unsigned(d.out_c) - k0, step) : kernels;
          bool first_task = true;
          for (const Task& t : rowTasksOf(kn, x0, x1 - x0 + 1, o0, o1 - o0, pl, pr)) {
            const unsigned a0 = t.oy0, a1 = t.oy0 + t.output_height;
            for (size_t r = 0; r + 1 < rc.size(); ++r) {
              const unsigned a = std::max(a0, rc[r]), e = std::min(a1, rc[r + 1]);
              if (a >= e) continue;
              Task u = t;
              if (rk_half) u.k0 = k0, u.kn = kn;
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
    const unsigned banks = cbufBanks(), epb = cbufEpb();
    const unsigned in_banks_needed = inputBanks(xw);
    const unsigned w_banks_needed = weightBanks(kn);
    // Weights that do not fit beside at least one data bank are streamed:
    // the convolution engine fetches them through the weight banks as it
    // consumes them (the vendor runtime gives a 2.36 MB 3x3x512x512 tensor
    // eleven banks, 352 KB). Streamed weights cannot be kept for the next
    // task of the same convolution.
    bool reuse = !rk3576 && w_banks_needed < banks;
    // Kept weights must leave room for a task's rows (kh + stride of them),
    // or they are streamed instead (fp16 3x3 stride 2 over 128 channels:
    // 9 banks of weights left 4 rows of a 5-row window).
    if (reuse && in_banks_needed > banks - w_banks_needed &&
        epb * (banks - w_banks_needed) / eps < unsigned(d.extentH() + d.strideH()))
      reuse = false;
    // Streamed, the weight banks hold two groups of kernels at least (the
    // engine fetches one while it uses the other: measured, a 1x1
    // 1792->896 given room for one group hangs; the vendor runtime gives it
    // four banks, two groups).
    const unsigned min_w = rk3576  ? rkWeightBanks()
                             : reuse ? w_banks_needed
                                     : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), banks - 1));
    if (min_w >= banks) {
      std::ostringstream os;
      os << "one group of " << wa() << " kernels needs " << min_w << " of " << banks
         << " convolution-buffer banks";
      fail(os.str());
    }
    const unsigned avail_in = banks - min_w;
    const unsigned avail_w = min_w;
    const unsigned kh = d.extentH(), s = d.strideH(), H = d.in_h;
    std::vector<Task> ts;

    if (in_banks_needed <= avail_in && H <= maxTaskRows()) {
      Task t;
      t.top_slice = 0;
      t.bottom_slice = H - 1;
      t.pad_top = d.pad_top;
      t.pad_bottom = d.pad_bottom;
      t.pad_left = unsigned(padl);
      t.pad_right = unsigned(padr);
      t.input_banks = in_banks_needed;
      t.weights_banks = banks - in_banks_needed;
      ts.push_back(t);
    } else if (const unsigned row_bytes = pix ? pix_stride * pbpp() : 16; row_bytes % 16 != 0 && !fusedPool()) {
      // An image whose rows are not whole 16-byte cells (518 RGB pixels:
      // 1554 bytes): a task's input address must be 16-byte aligned, so the
      // tasks start at input rows that are multiples of 16 / gcd(bytes, 16),
      // each holding whole output rows (measured: a task from row 42 of a
      // 518-wide image read its rows shifted, cosine 0.85).
      const unsigned avail_slices = std::min(epb * avail_in / eps, maxTaskRows());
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
      const unsigned avail_slices = std::min(epb * avail_in / eps, maxTaskRows());
      if (avail_slices < (rk3576 ? kh : kh + s)) fail("a single input row does not fit the convolution buffer");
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
  unsigned maxTaskGroups() const { return rk_half ? 1u : 8192 / wa() - 1; }

  /// On all cores, whether to give each core a group of the kernels (all
  /// rows) rather than a band of the rows (all kernels). Each core reads
  /// the whole input in one, all the weights in the other; groups win when
  /// the weights are the larger (the last stages of a network), and when
  /// there are too few rows for three bands.
  bool kernelSplit() const {
    if (d.depthwise || pix || d.out_c < int(parts) * int(wa())) return false;
    const size_t w_bytes = size_t(d.kernel_w) * d.kernel_h * in_c_aligned * d.out_c;
    const size_t in_bytes = size_t(in_c_aligned) * d.in_h * d.in_w;
    // On RK3576, duplicating a huge fp16 input across 2 cores for only 2 kernel groups (32 ch)
    // is input-bandwidth-bound and slower than 1 core (measured: 1x1024 1024->32 fp16: 0.86x).
    if (rk3576 && d.fp16 && d.out_c < 3 * int(wa()) && in_bytes > 4 * w_bytes) return false;
    const int rows = d.keep_channel_split && user.in_h == 1 ? user.outH() : d.outH();
    return w_bytes > in_bytes || rows < int(parts);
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
    if (rowEntries64(W) > (rk3576 ? 5120u : 2048u)) fail("deconvolution: a row too wide for the convolution buffer");
    const unsigned eps = entriesPerSlice();
    const unsigned in_banks_needed = inputBanks();
    const unsigned w_banks_needed = weightBanks(kernels);
    const unsigned cbuf_banks = cbufBanks(), cbuf_epb = cbufEpb();
    bool reuse = !rk3576 && w_banks_needed < cbuf_banks;
    if (reuse && in_banks_needed > cbuf_banks - w_banks_needed &&
        cbuf_epb * (cbuf_banks - w_banks_needed) / eps < 1)
      reuse = false;
    const unsigned min_w = rk3576  ? rkWeightBanks()
                             : reuse ? w_banks_needed
                                     : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), cbuf_banks - 1));
    if (min_w >= cbuf_banks) fail("deconvolution: one group of kernels does not fit the convolution buffer");
    const unsigned avail_in = cbuf_banks - min_w;
    const bool whole = in_banks_needed <= avail_in;
    const unsigned max_rows = std::min(whole ? H : cbuf_epb * avail_in / eps, maxTaskRows());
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
        t.weights_banks = cbuf_banks - t.input_banks;
        t.reuse = reuse;
        t.core = int(b);
        t.first_on_core = k == 0;
        // (as splitTasks: half groups go one to a task)
        const unsigned groups = divUp(unsigned(d.out_c), wa());
        if (d.depthwise || groups <= maxTaskGroups()) {
          tasks.push_back(t);
          continue;
        }
        for (unsigned g = 0; g < groups; g += maxTaskGroups()) {
          t.k0 = g * wa();
          t.kn = std::min(unsigned(d.out_c), (g + maxTaskGroups()) * wa()) - t.k0;
          tasks.push_back(t);
          t.first_on_core = false;
        }
      }
    }
    share = kShareNone;
  }

  // ---- token rows (RCDL_NPU_FOLD_ROWS) -------------------------------------
  // A linear layer over M tokens is a 1x1 convolution over one row of M
  // pixels. A row of the convolution buffer holds 2048 64-byte entries, so
  // a long one is cut into column bands, and every band streams the weights
  // again. The same memory is h rows of w pixels ([C/atom][h * w][atom] has
  // no padding between rows): of those, a task takes as many as fit all the
  // data banks, and weights that fit beside them are kept between tasks.
  /// Sets d's input to the h x w with the fewest weight fetches, then the
  /// fewest tasks, then the widest rows. Leaves d alone where none is better.
  void foldRow() {
    // 0: off. 1, the default: for a convolution spread over several cores,
    // which share the DRAM's bandwidth: no measured model loses. 2 ("all"): on
    // one core too, where some models lose a little, and the layers' sizes do
    // not tell which. The output was the same bits in all three for every
    // model tested, core by core (two cores may round a last fp16 bit apart).
    static const int mode = [] {
      const char* e = std::getenv("RCDL_NPU_FOLD_ROWS");
      if (!e || !*e) return 1;
      return std::strcmp(e, "0") == 0 ? 0 : std::strcmp(e, "all") == 0 ? 2 : 1;
    }();
    // (RK3576: its row limit is not what cuts a row, and its weights are always streamed)
    if (mode == 0 || (mode == 1 && parts < 2) || rk3576) return;
    if (d.in_h != 1 || d.in_w < 2 || d.kernel_h != 1 || d.kernel_w != 1 || d.stride != 1 || d.strideH() != 1 ||
        d.pad_top || d.pad_bottom || d.pad_left || d.pad_right || d.deconv || d.depthwise || d.int4 ||
        pix || pack_in > 1 || pack_out > 1 || regions() || d.max_pool.enabled || d.float_output)
      return;
    const int M = d.in_w;
    const auto cost = [&] {  // {weight fetches, tasks}
      const std::vector<Task> ts = rowTasks(kernels);
      unsigned f = 0;
      for (const Task& t : ts) f += (t.first_on_core || !t.reuse) ? 1u : 0u;
      return std::make_pair(f, unsigned(ts.size()));
    };
    auto best = cost();
    if (best.second < 2) return;
    int bw = M;
    // The data buffer is read in 64-byte entries, four pixels: a narrower row
    // leaves part of each unused, and one core then loses more time than the
    // weights take. Cores that share the DRAM's bandwidth still gain.
    for (int w = std::min(M / 2, 2047); w >= (parts > 1 ? 1 : 4); --w) {
      if (M % w != 0 || unsigned(M / w) > maxTaskRows()) continue;
      d.in_h = M / w;
      d.in_w = w;
      if (columnBands() > 1) continue;
      const auto c = cost();
      if (c < best) {
        best = c;
        bw = w;
      }
    }
    d.in_h = M / bw;
    d.in_w = bw;
  }

  /// The weights as cbuf_ring.h counts them.
  cbuf::Weights ringWeights() const {
    return {size_t(d.kernel_w) * d.kernel_h, w_c, ebits(), wa(), !rk3576 ? kernelUnit() : d.fp16 ? 1u : f32out() ? 32u : 2u};
  }
  /// Whether the weights can be more than their banks hold (an image's
  /// convolution has 3 or 4 channels and small groups).
  bool ringed() const { return !d.depthwise && !(pix && !pk); }
  /// ... then a task computes as many kernels as the rule in cbuf_ring.h allows,
  /// and the ones past them get a task of their own.
  void cutForBuffer() {
    std::vector<Task> cut;
    if (rk3576 && d.depthwise && !d.fp16) {
      const unsigned C = in_c_aligned, n = cbuf::depthwiseChannels(size_t(d.kernel_w) * d.kernel_h, C);
      if (n == C) return;
      for (Task t : tasks)
        for (t.k0 = 0; t.k0 < unsigned(d.out_c); t.k0 += n) {
          t.kn = std::min(unsigned(d.out_c) - t.k0, n);
          cut.push_back(t);
        }
      tasks = std::move(cut);
      return;
    }
    if (!ringed()) return;
    for (Task t : tasks) {
      const unsigned k0 = t.k0, end = k0 + (t.kn ? t.kn : unsigned(d.out_c));
      for (unsigned k = k0; k < end;) {
        const unsigned n = rk3576    ? cbuf::taskKernels(ringWeights(), end - k)
                           : t.reuse ? end - k  // (kept: weightBanks() has room for them all)
                                     : cbuf::streamedKernels(ringWeights(), end - k, kCbufEntrySize * cbufEpb(), t.weights_banks);
        if (n < end - k0) t.k0 = k, t.kn = n;
        cut.push_back(t);
        k += n;
      }
    }
    tasks = std::move(cut);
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
    // A task computes fewer than 8192 output channels (aligned to the
    // groups the DPU writes): one of 8192 completes, but leaves the NPU in
    // a state where the next job hangs or computes wrong values, until a
    // reset (measured, one token through an fp16 1x1 1024 -> 8191 or 8192:
    // the next layer, any precision, hung; 1024 -> 8176 left nothing).
    // More channels than that go in runs of whole groups, one after another;
    // half groups (rk_half) go one to a task, here too: a band of columns
    // with both halves in its task hangs (measured: a 9x1 688 -> 31).
    const unsigned n32 = divUp(unsigned(d.out_c), wa());
    const bool chunked = !d.depthwise && n32 > maxTaskGroups();
    if (parts > 1 && bands && !chunked && !(d.out_c >= int(parts) * int(wa()) && !d.depthwise)) {
      // Too few kernels to give each core a group of them (a depthwise
      // convolution: a softmax's exponentials over a row of 4096): the
      // column bands to the cores instead, band b on core b % parts, each its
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
      const unsigned banks = cbufBanks(), epb = cbufEpb();
      const unsigned in_banks_needed = inputBanks();
      const unsigned w_banks_needed = weightBanks(kernels);
      bool reuse = !rk3576 && w_banks_needed < banks;
      if (reuse && in_banks_needed > banks - w_banks_needed &&
          epb * (banks - w_banks_needed) / eps < kh + s)
        reuse = false;
      const unsigned min_w = rk3576  ? rkWeightBanks()
                             : reuse ? w_banks_needed
                                     : std::min(2 * kernelGroupBanks(), std::max(kernelGroupBanks(), banks - 1));
      if (min_w >= banks) fail("one group of kernels does not fit the convolution buffer");
      const unsigned avail_in = banks - min_w;
      const bool whole = in_banks_needed <= avail_in;
      const bool one = whole && H <= maxTaskRows();  // (a core's rows in one task)
      const unsigned max_slices = one ? H : std::min(whole ? H : epb * avail_in / eps, maxTaskRows());
      if (!one && max_slices < kh) fail("a single input row does not fit the convolution buffer");
      const unsigned max_out = one ? OH : (max_slices - kh) / s + 1;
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
          t.weights_banks = banks - t.input_banks;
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
      // Nor on an RK3576 (6 banks of data for each core and 4 of weights core 0 fetches, as the
      // vendor runtime does it: no faster on 21 models, 9 of them no longer the same every run).
      // Keeping them from one task to the next (0x1038 bit 31) gains nothing there either, and
      // changed the results of 5 models of 7.
      share = (!dev.isRk3576() && all_bands && reuse) ? kShareWeights : kShareNone;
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
    if (rk3576) return rk3576Order16();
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
                  if (ic < w_c) order.push_back(-1);  // (as wide as the others)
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

  // ---- RK3576 ---------------------------------------------------------------
  /// The same for RK3576: [16 kernels][32 channels][y][x][kernel][channel], every group cut to
  /// what there is of it (an odd kernel is not paired); a depthwise convolution's [32
  /// channels][y][x][channel], padded to whole atoms.
  std::vector<int32_t> rk3576Order16() const {
    const unsigned taps = unsigned(d.kernel_h) * unsigned(d.kernel_w), IC = d.in_c, OC = d.out_c;
    const unsigned width = d.depthwise ? in_c_aligned : w_c;
    std::vector<int32_t> order;
    order.reserve(size_t(d.depthwise ? 1 : OC) * width * taps);
    for (unsigned o0 = 0; o0 < (d.depthwise ? 1u : OC); o0 += wa())
      for (unsigned c0 = 0; c0 < width; c0 += 32)
        for (unsigned t = 0; t < taps; ++t)
          for (unsigned o = o0; o < std::min(o0 + wa(), d.depthwise ? 1u : OC); ++o)
            for (unsigned c = c0; c < std::min(c0 + 32, width); ++c)
              order.push_back(c < IC ? int32_t((size_t(o) * taps + t) * IC + c) : -1);
    return order;
  }

  bool rk3576Supported() const {
    if (d.int4) return false;
    if (d.float_output && (d.depthwise || d.weight.zero_point != 128)) return false;
    if (d.fp16) {
      if (pix) return false;  // pixel / packed input not implemented yet
      if (d.activation != Activation::kNone && d.activation != Activation::kRelu &&
          d.activation != Activation::kLeakyRelu && lutFn() == 0)
        return false;
    } else {
      if (d.add && lutFn() != 0) return false;
      if (d.activation != Activation::kNone && d.activation != Activation::kRelu &&
          d.activation != Activation::kTable && lutFn() == 0)
        return false;
    }
    if (tasks.empty()) return false;
    for (const Task& t : tasks) {
      // (column bands handled by the RK3576 emitter)
      if (t.kn != 0 && (t.k0 % wa() != 0 || t.kn == 0 || t.k0 >= unsigned(d.out_c))) return false;
    }
    return true;
  }

  /// RK3576 image input: whether the CNA takes the pixels 16 at a time (0x100c bit 2), as the
  /// vendor runtime does for widths whole in 16 on both sides and strides 1 and 2. In that
  /// mode the output rows come out whole multiples of 16 only (measured: 113 wide, 112
  /// written a row). Otherwise a pixel at a time, with its own weight layout and paddings.
  bool rkPixels16() const { return pix && !pk && d.in_w % 16 == 0 && d.outW() % 16 == 0 && d.stride <= 2; }

  // RK3576 1x1 (pointwise) weights: oc-major, ic-contiguous, 32x32 tiles
  // [oc/32][ic/32][oc%32][ic%32] with cut tiles; stored value w - 0x80.
  void rk3576PackWeights(const uint8_t* w) {
    if (!rk3576Supported()) fail("RK3576 backend: convolution shape/feature not supported yet");
    const unsigned IC = d.in_c, OC = d.out_c, kh = d.kernel_h, kw = d.kernel_w;
    if (d.fp16) {
      if (d.weight_row_stride) fail("RK3576 backend: fp16 weight_row_stride not supported");
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w);
      const std::vector<int32_t> order = rk3576Order16();
      if (!weights || weights->size() < order.size() * 2) weights = detail::constAlloc(dev, order.size() * 2, core_mask);
      uint16_t* out = weights->as<uint16_t>();
      for (size_t i = 0; i < order.size(); ++i) out[i] = order[i] < 0 ? uint16_t(0) : w16[order[i]];
      group_offset.clear();
      weights->syncToDevice();
      return;
    }
    if (pix && !pk) {
      // RK3576 first conv (ARGB pixel input), two layout/mode families:
      //  * width a multiple of 16 pixels (0x100c bit 2 set): per (ky, oc) a
      //    unit of ALIGN(kw * 4, 16) bytes, ky-major then oc, kx then [R,G,B,pad].
      //  * unaligned width (0x100c bit 2 clear): tap-major kh*kw*OC*4 bytes,
      //    [ky][kx][oc][R,G,B,pad] (verified on hardware at 70x50).
      // Kernels whole in 16, the missing ones zero, as the vendor runtime packs them (measured:
      // with 12, two of the output channels come out as garbage).
      const unsigned OCp = alignUp(OC, 16u);
      const unsigned lanes = std::min(IC, 4u);
      // Output channels are laid out in groups of 32 (the last group shorter
      // when OC is not a multiple of 32); both modes below were verified at
      // OC=16, 48 and 64.
      auto groupOf = [&](unsigned oc, unsigned& gw, unsigned& local) {
        const unsigned g = oc / 32u;
        const unsigned rem = OCp - g * 32u;
        gw = std::min(32u, rem);
        local = oc - g * 32u;
        return g;
      };
      if (!rkPixels16()) {
        // Unaligned width: [ocg][ky][kx][oc_in_group][R,G,B,pad]
        const size_t size = size_t(kh) * kw * OCp * 4;
        if (!weights || weights->size() < size) weights = detail::constAlloc(dev, size, core_mask);
        uint8_t* out = reinterpret_cast<uint8_t*>(weights->as<int8_t>());
        for (unsigned oc = 0; oc < OCp; ++oc) {
          unsigned gw, local;
          const unsigned g = groupOf(oc, gw, local);
          const size_t gbase = size_t(g) * 32u * kh * kw * 4u;
          const int8_t pad = int8_t(wzp(oc) - 0x80);
          for (unsigned ky = 0; ky < kh; ++ky)
            for (unsigned kx = 0; kx < kw; ++kx) {
              uint8_t* u = out + gbase + (((size_t(ky) * kw + kx) * gw + local) * 4);
              std::memset(u, uint8_t(pad), 4);
              for (unsigned ic = 0; ic < (oc < OC ? lanes : 0u); ++ic)
                u[ic] = uint8_t(int(w[((size_t(oc) * kh + ky) * kw + kx) * IC + ic]) - 0x80);
            }
        }
      } else {
        // Aligned width: [ocg][ky][oc_in_group] unit of ALIGN(kw*4,16) bytes,
        // [kx][R,G,B,pad] inside the unit. A full 32-channel group has the
        // group base at ocg * kh * 32 units; the last short group keeps the
        // full groups' base offset and its own ky stride (measured OC48).
        const unsigned unit = alignUp(kw * 4u, 16u);
        const size_t size = size_t(kh) * OCp * unit;
        if (!weights || weights->size() < size) weights = detail::constAlloc(dev, size, core_mask);
        uint8_t* out = reinterpret_cast<uint8_t*>(weights->as<int8_t>());
        for (unsigned oc = 0; oc < OCp; ++oc) {
          unsigned gw, local;
          const unsigned g = groupOf(oc, gw, local);
          const size_t gbase = size_t(g) * 32u * kh * unit;
          const int8_t pad = int8_t(wzp(oc) - 0x80);
          for (unsigned ky = 0; ky < kh; ++ky) {
            uint8_t* u = out + gbase + (size_t(ky) * gw + local) * unit;
            std::memset(u, uint8_t(pad), unit);
            for (unsigned kx = 0; kx < kw; ++kx)
              for (unsigned ic = 0; ic < (oc < OC ? lanes : 0u); ++ic)
                u[kx * 4 + ic] = uint8_t(int(w[((size_t(oc) * kh + ky) * kw + kx) * IC + ic]) - 0x80);
          }
        }
      }
      weights->syncToDevice();
      return;
    }
    if (d.depthwise) {
      // RK3576 depthwise: channel groups of up to 64, each group tap-major,
      // each tap a block of channel pairs: [w0-0x80, w1-0x80, 0x80-zp0, 0x80-zp1].
      const unsigned npos = kh * kw;
      size_t total = 0;
      for (unsigned c0 = 0; c0 < IC; c0 += 64) {
        const unsigned gsz = alignUp(std::min(64u, IC - c0), 16u);
        total += size_t(npos) * divUp(gsz, 2u) * 4u;
      }
      if (!weights || weights->size() < total) weights = detail::constAlloc(dev, total, core_mask);
      uint8_t* out = reinterpret_cast<uint8_t*>(weights->as<int8_t>());
      std::memset(out, 0, total);
      size_t base = 0;
      for (unsigned c0 = 0; c0 < IC; c0 += 64) {
        const unsigned gsz = alignUp(std::min(64u, IC - c0), 16u);
        const unsigned block = divUp(gsz, 2u) * 4u;
        for (unsigned ky = 0; ky < kh; ++ky)
          for (unsigned kx = 0; kx < kw; ++kx) {
            const unsigned pos = ky * kw + kx;
            uint8_t* blk = out + base + size_t(pos) * block;
            unsigned n = 0;
            for (unsigned g = 0; g < divUp(gsz, 2u); ++g) {
              for (unsigned si = 0; si < 2; ++si) {
                const unsigned c = c0 + g * 2 + si;
                const int zp = c < IC ? wzp(c) : d.weight.zero_point;
                blk[n++] = c < IC ? uint8_t(int(w[size_t(pos) * IC + c]) - 0x80) : uint8_t(zp - 0x80);
              }
              for (unsigned si = 0; si < 2; ++si) {
                const unsigned c = c0 + g * 2 + si;
                const int zp = c < IC ? wzp(c) : d.weight.zero_point;
                blk[n++] = uint8_t(0x80 - zp);
              }
            }
          }
        base += size_t(npos) * block;
      }
      group_offset.clear();
      weights->syncToDevice();
      return;
    }
    const unsigned ic_base = std::max(IC, 16u);
    const unsigned ic_n = alignUp(ic_base, 16u);          // pointwise: ALIGN(ic, 16)
    const unsigned oc_n = alignUp(OC, f32out() ? 32u : 2u);
    group_offset.clear();
    // [kernel group][32 channels][y][x][kernel][channel], every group cut to what there is of
    // it: the channels padded to an atom, the kernels to a pair; stored as w - 0x80.
    const size_t size = size_t(oc_n) * ic_n * kh * kw;
    if (!weights || weights->size() < size) weights = detail::constAlloc(dev, size, core_mask);
    if (oc_n == OC || ic_n % 32u == 0u || ic_n <= 32u) {
      weight_pack::Spec s;
      s.fp16 = false;
      s.signed_int8 = d.signed_weights;
      s.kh = kh;
      s.kw = kw;
      s.in_c = IC;
      s.out_c = OC;
      s.w_c = ic_n;
      s.wa = wa();
      s.groups = 32u;
      s.ic1_n = divUp(ic_n, 32u);
      s.ic2_n = std::min(ic_n, 32u);
      s.oc_count = oc_n;
      s.oc2_n = std::min(oc_n, wa());
      s.row_stride = d.weight_row_stride;
      s.default_wzp = d.weight.zero_point;
      s.wzp_per_oc = d.weight_zero_points.empty() ? nullptr : d.weight_zero_points.data();
      s.wzp_count = d.weight_zero_points.size();
      s.out_capacity = size;
      const size_t written = weight_pack::packRegular(s, w, weights->as<uint8_t>(), group_offset);
      if (written != size) fail("RK3576 weight packing overran its buffer");
      group_offset.clear();
      weights->syncToDevice();
      return;
    }
    const size_t row_stride = d.weight_row_stride ? d.weight_row_stride : size_t(kh) * kw * IC;
    int8_t* out = weights->as<int8_t>();
    size_t n = 0;
    for (unsigned o0 = 0; o0 < oc_n; o0 += wa())
      for (unsigned c0 = 0; c0 < ic_n; c0 += 32)
        for (unsigned t = 0; t < kh * kw; ++t)
          for (unsigned oc = o0; oc < std::min(o0 + wa(), oc_n); ++oc)
            for (unsigned ic = c0; ic < std::min(c0 + 32, ic_n); ++ic) {
              const int v = oc >= OC ? 0
                            : (ic < IC ? (d.signed_weights ? int(int8_t(w[size_t(oc) * row_stride + size_t(t) * IC + ic]))
                                                           : int(w[size_t(oc) * row_stride + size_t(t) * IC + ic]) - 0x80)
                                       : wzp(oc) - 0x80);
              out[n++] = int8_t(v);
            }
    if (n != size) fail("RK3576 weight packing overran its buffer");
    weights->syncToDevice();
  }

  // RK3576 SDP "bias" surface at 0x5020:
  //   [A/B/C record table: 64 B per 8 output channels (A int32 x8, B int16 x8, C int16 x8)]
  //   [fp16 weight-scale table: ALIGN(oc, 8) entries]
  //   [0x5024 operand: 0x1004, then zeros]
  // plus a zeroed tail so the DPU_RDMA's read stays inside the buffer.
  void rk3576WriteBiases() {
    const unsigned OC = d.out_c;
    if (d.fp16) {
      // fp32 biases at 0x5020; depthwise also names a zeroed second buffer at
      // 0x5024, 32-channel aligned past the biases.
      const size_t second_off = d.depthwise ? size_t(alignUp(OC, 32u)) * 4u : 0u;
      const size_t total = std::max<size_t>(size_t(alignUp(OC, 16u)) * 4u + 0x100u,
                                            second_off + 0x100u);
      biases = detail::constAlloc(dev, total, core_mask);
      uint8_t* b8 = biases->as<uint8_t>();
      std::memset(b8, 0, total);
      for (unsigned oc = 0; oc < OC; ++oc) {
        const uint32_t bits = uint32_t(corrected_bias[oc]);
        std::memcpy(b8 + size_t(oc) * 4, &bits, 4);
      }
      if (preluOn()) {
        const size_t sl_bytes = size_t(std::max<size_t>(512, alignUp(out_c_aligned, 16) * 2));
        slopes = detail::constAlloc(dev, sl_bytes, core_mask);
        uint16_t* sl = slopes->as<uint16_t>();
        for (unsigned oc = 0; oc < out_c_aligned; ++oc)
          sl[oc] = toHalf(oc < OC ? (d.prelu.empty() ? d.act_alpha : d.prelu[oc]) : 0.f);
        slopes->syncToDevice();
      }
      rq.lut = lutFn();
      biases->syncToDevice();
      return;
    }
    if (f32out()) {  // the task reads none (rk3576EmitTask)
      for (unsigned oc = 0; oc < OC; ++oc)
        if (corrected_bias[oc]) fail("float_output on an RK3576: no bias, and an input zero point of 128");
      biases = detail::constAlloc(dev, 64, core_mask);
      return;
    }
    // depthwise: 48-byte records [8 x int32 A | 8 x int16 C] padded to
    // out_c_aligned channels, then a 64-byte aligned fp16 weight-scale table.
    const unsigned dw_table_unit = d.depthwise ? (out_c_aligned / 8) * 48 : 0;
    const unsigned reg_table_unit = d.depthwise ? 0 : divUp(OC, 8) * 64;
    const unsigned sets = std::max<unsigned>(1u, unsigned(rq.set_factor.size()));
    // Each row/column-factor multiplier set gets its own A/B/C table; keep
    // the set stride 64-byte aligned (the hardware base address alignment).
    const unsigned set_stride = alignUp(d.depthwise ? dw_table_unit : reg_table_unit, 64u);
    const unsigned total_tables = sets * set_stride;
    const unsigned dw_fp16_bytes = d.depthwise ? alignUp(OC * 2, 64u) : 0;
    const size_t total = size_t(total_tables) + dw_fp16_bytes + 0x100;
    biases = detail::constAlloc(dev, total, core_mask);
    uint8_t* b8 = biases->as<uint8_t>();
    std::memset(b8, 0, total);
    if (prelu8pc()) {
      // Per-channel PReLU slopes, signed Q14, one int16 per output channel.
      // (512 bytes so a channel-chunk task's shifted base still stays mapped.)
      const size_t sl_bytes = std::max<size_t>(512, alignUp(out_c_aligned, 16) * sizeof(int16_t));
      slopes = detail::constAlloc(dev, sl_bytes, core_mask);
      std::memset(slopes->as<uint8_t>(), 0, sl_bytes);
      int16_t* sl = slopes->as<int16_t>();
      for (unsigned oc = 0; oc < out_c_aligned; ++oc)
        sl[oc] = oc < OC ? int16_t(std::max(-32768L, std::min(32767L, std::lround(std::ldexp(double(d.prelu[oc]), 14)))))
                         : int16_t(0);
      slopes->syncToDevice();
      // The DPU_RDMA's PReLU parameter record (0x5030): its first word holds
      // the positive and negative branch shift offsets (one byte each), 12
      // neutralising the +12 fixed-point bits the PReLU stage adds.
      const size_t ptab_bytes = 0x480;
      lut_bn = detail::constAlloc(dev, ptab_bytes, core_mask);
      uint8_t* tb = lut_bn->as<uint8_t>();
      std::memset(tb, 0, ptab_bytes);
      tb[0] = 0x0c;
      tb[1] = 0x0c;
      lut_bn->syncToDevice();
    }
    for (unsigned k = 0; k < sets; ++k) {
      uint8_t* set_base = b8 + size_t(k) * set_stride;
      for (unsigned oc = 0; oc < OC; ++oc) {
        const unsigned g = oc / 8, i = oc % 8;
        uint8_t* blk = d.depthwise ? set_base + size_t(g) * 48 : set_base + size_t(g) * 64;
        const int32_t av = int32_t(corrected_bias[oc]);  // (int32: packWeights checked)
        // The channel's multiplier in Q14 (the second operand, 0x0E0E, holds the shifts).
        const int16_t cv = int16_t(!rq.set_mul.empty() ? rq.set_mul[k][oc] : !rq.mul.empty() ? rq.mul[oc] : 16384u);
        std::memcpy(blk + 4 * i, &av, 4);
        if (d.depthwise) {
          std::memcpy(blk + 32 + 2 * i, &cv, 2);
        } else {
          const int16_t bv = int16_t(0x80 - wzp(oc));
          std::memcpy(blk + 32 + 2 * i, &bv, 2);
          std::memcpy(blk + 48 + 2 * i, &cv, 2);
        }
      }
      if (!d.depthwise && OC % 8) {  // carry the last real record across the rest of its group
        const unsigned last = OC - 1, lg = last / 8, li = last % 8;
        uint8_t* src = set_base + size_t(lg) * 64;
        for (unsigned oc = OC; oc < alignUp(OC, 8); ++oc) {
          if (oc / 8 != lg) break;
          const unsigned i = oc % 8;
          uint8_t* dst = set_base + size_t(lg) * 64;
          std::memcpy(dst + 4 * i, src + 4 * li, 4);
          std::memcpy(dst + 32 + 2 * i, src + 32 + 2 * li, 2);
          std::memcpy(dst + 48 + 2 * i, src + 48 + 2 * li, 2);
        }
      }
    }
    if (d.depthwise) {
      uint16_t* sc16 = reinterpret_cast<uint16_t*>(b8 + total_tables);
      for (unsigned oc = 0; oc < OC; ++oc) sc16[oc] = toHalf(float(wscale(oc)));
    }
    // second SDP operand (0x5024 target): 0x0E0E, as the vendor runtime
    // writes (selects the Q14 per-channel BS multiply); zeros after it.
    uint32_t* op2 = reinterpret_cast<uint32_t*>(b8 + total_tables + dw_fp16_bytes);
    // (PReLU: the shift of the positive and of the negative values, 2 and 16)
    op2[0] = prelu8pc() ? 0x1002u + prelu_down * 0x0101u : 0x0E0Eu;
    biases->syncToDevice();
  }

  /// RK3576: the pixels between two of the addend's lines in a band `cols` wide (0x507c; a
  /// band of one row has no next line).
  unsigned rk3576AddSkip(unsigned cols, unsigned rows) const {
    const unsigned skip = d.add && rows > 1 ? unsigned(d.outW()) - cols : 0u;
    if (skip > 0x1fffu) fail("RK3576: an addend in bands more than 8191 columns apart");
    return skip;
  }

  /// 0x1014: the stride (x in bits 0..2, y in 3..5), a deconvolution's stride - 1 (x in
  /// 8..10, y in 11..13; measured 0x0909 for 2x2, 0x1b09 for 4x4) and the dilation - 1
  /// (x from bit 16, y from bit 21).
  uint32_t rk3576Strides() const {
    uint32_t v = (uint32_t(d.strideH()) << 3) | uint32_t(d.stride);
    if (d.deconv) v |= (uint32_t((d.deconvH() - 1) & 7) << 11) | (uint32_t((d.deconv - 1) & 7) << 8);
    return v | (uint32_t(d.dilation - 1) << 16) | (uint32_t(d.dilationH() - 1) << 21);
  }
  /// How much of an input of `in` cells (`before` padding ahead of it) `out` windows of
  /// `k` every `s_` reach, and the padding they need after it.
  static void rk3576Reach(unsigned out, unsigned s_, unsigned k, unsigned before, unsigned in, unsigned& used,
                          unsigned& after) {
    const int need = int((out - 1u) * s_ + k) - int(before);
    used = unsigned(std::max(1, std::min(need, int(in))));
    after = unsigned(std::max(0, need - int(in)));
  }

  // RK3576 fp16 register list (measured on hardware for 1x1, 3x3, depthwise
  // and non-square convolutions).
  void rk3576EmitFp16Task(std::vector<uint64_t>& r, const Task& t) const {
    auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
      r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
    };
    const uint32_t TCNA = 0x201, TCORE = 0x801, TDPU = 0x1001, TRDMA = 0x2001;
    auto CNA = [&](uint32_t reg, uint32_t val) { raw(TCNA, reg, val); };
    auto CORE = [&](uint32_t reg, uint32_t val) { raw(TCORE, reg, val); };
    auto DPU = [&](uint32_t reg, uint32_t val) { raw(TDPU, reg, val); };
    auto RDMA = [&](uint32_t reg, uint32_t val) { raw(TRDMA, reg, val); };

    const bool dw = d.depthwise;
    const unsigned prec = d.bf16 ? 3u : 2u;
    const unsigned inw = d.in_w, inh = d.in_h, ow = d.outW(), oh = d.outH();
    const unsigned IC = d.in_c, OC = d.out_c, kh = d.kernel_h, kw = d.kernel_w;
    const unsigned sx = d.stride, sy = d.strideH();
    const unsigned kt = kh * kw;
    const unsigned task_oc = t.kn ? t.kn : OC;
    const unsigned full_oh = oh, full_inh = inh;
    const unsigned win_orows = t.output_height, win_irows = t.input_height;
    const unsigned TW = t.xw ? t.xw : inw;
    const unsigned ow_t = t.output_width ? t.output_width : ow;
    // Only what the windows reach (see rk3576EmitTask).
    unsigned UW = TW, UH = win_irows, pr_used = t.pad_right, pb_used = t.pad_bottom;
    if (!d.deconv) {
      rk3576Reach(ow_t, sx, unsigned(d.extentW()), t.pad_left, TW, UW, pr_used);
      rk3576Reach(win_orows, sy, unsigned(d.extentH()), t.pad_top, win_irows, UH, pb_used);
    }
    const bool band = UW != inw;  // (a row of the input is longer than what is read of it)
    const unsigned atom_ch = dw ? in_c_aligned : w_c;  // channels the CNA reads
    const unsigned total_atomics = atom_ch / 8u;
    const unsigned last_atomics = total_atomics % 4u;
    const unsigned surf = (total_atomics / 4u) * UW + (last_atomics == 3u ? UW : divUp(last_atomics * UW, 4u));
    const uint32_t pad_reg = d.deconv
                                 ? (uint32_t(kw - 1u) << 24) | (uint32_t(kh - 1u) << 16) |
                                       (uint32_t(t.pad_left) << 8) | uint32_t(t.pad_top)
                                 : (uint32_t(pr_used) << 24) | (uint32_t(pb_used) << 16) |
                                       (uint32_t(t.pad_left) << 8) | uint32_t(t.pad_top);
    const bool split_pair = (surf * UH > 4096u);
    const size_t w_off = t.k0 ? size_t(t.k0) * kt * w_c * 2u : 0u;
    const uint32_t feature_addr = uint32_t(inputBase() + t.input_offset);
    const uint32_t weight_addr = weights.dmaAddr() + uint32_t(w_off);
    const uint32_t ch_off = t.k0 ? uint32_t(t.k0) * uint32_t(ow * full_oh) * 2u : 0u;
    const uint32_t output_addr =
        uint32_t(outputBase() + (fusedPool() ? 0 : t.output_offset + ch_off));
    const uint32_t bias_addr = biases.dmaAddr();
    const uint32_t task_bias_addr = bias_addr + (dw ? 0u : uint32_t(t.k0) * 4u);
    const uint32_t task_bias2_addr = dw ? bias_addr + uint32_t(alignUp(OC, 32u) * 4u) : 0u;
    const uint32_t wbytes_per_kernel = uint32_t(kt * (dw ? in_c_aligned : w_c) * 2u);
    const uint32_t wbytes_total = dw ? wbytes_per_kernel : uint32_t(task_oc) * wbytes_per_kernel;
    const uint32_t k_word = ((kw - 1u) << 8) | (kh - 1u);
    const uint32_t dsurf = uint32_t(ow * full_oh);

    // RK3576: the two cores share the CBUF. Core 1 takes window 1 (banks
    // 7..13, data base 0x1c00, size 0x1000) so concurrent tasks do not
    // collide.
    const bool win1 = t.core == 1 || core == 1;  // (a layer built for core 1 alone, too)
    const uint32_t winBank = win1 ? 7u : 0u;
    const uint32_t winD = winBank * 0x400u;
    const uint32_t winEnd = win1 ? (0x100u | 14u) : 7u;

    CNA(0x1004, 0x0000000e);
    CORE(0x3004, 0x0000000e);
    CNA(0x1038, winEnd);
    DPU(0x4004, 0x0000000e);
    RDMA(0x5004, 0x0000000e);

    // CNA
    CNA(0x100c, 0x00200000u | (prec << 7) | (prec << 4) | (band ? 0x20000000u : 0u) | (dw ? 1u : 0u));
    CNA(0x1010, 0x00000fff);
    CNA(0x1014, rk3576Strides());
    CNA(0x1018, (split_pair ? 0x40000505u : 0x40000404u) + winBank);
    CNA(0x101c, wbytes_total);
    CNA(0x1020, wbytes_per_kernel);
    CNA(0x1024, (k_word << 16) | (dw ? 0u : (task_oc - 1u)));
    CNA(0x1028, ((surf * UH) << 16) | (IC - 1u));
    CNA(0x102c, ((UW - 1u) << 16) | (UH - 1u));
    CNA(0x1030, ((dw ? wbytes_per_kernel / 16u : wbytes_per_kernel) << 16) | (ow_t - 1u));
    CNA(0x1034, ow_t * win_orows - 1u);
    CNA(0x1038, winEnd);
    CNA(0x103c, (surf << 16) | winD);
    CNA(0x1040, (((winD + 0x1000u) << 16) | winD) + (split_pair ? 0x04000000u : 0u));
    raw(0x0401u, 0x2810u, 0x00000000u);
    raw(0x0401u, 0x2814u, 0x00000000u);
    raw(0x0401u, 0x2818u, winD << 16);
    raw(0x0401u, 0x281cu, 0x00000000u);
    raw(0x0401u, 0x2820u, winBank * 8u);
    CNA(0x1044, (UW << 16) | surf);
    CNA(0x1048, 0x0000000b);
    CNA(0x104c, 0x00010001);
    CNA(0x1050, 0x00010001);
    for (uint32_t reg : {0x1054u, 0x1058u, 0x105cu, 0x1060u, 0x1064u, 0x1068u, 0x106cu, 0x1070u, 0x1074u})
      CNA(reg, 0x00000000u);
    CNA(0x1078, ((UW - 1u) << 16) | (UH - 1u));
    CNA(0x107c, IC - 1u);
    CNA(0x1080, pad_reg);
    CNA(0x1084, 0x00000000u);
    CNA(0x1088, feature_addr);
    CNA(0x108c, 0x000f000fu);
    CNA(0x1090, band ? inw : inw * 4u);
    CNA(0x1094, inw * full_inh);
    CNA(0x1098, (UW * UH + 3u) & ~3u);
    CNA(0x109c, 0x00000000u);
    CNA(0x1100, 0x00000000u);
    CNA(0x1104, 0x00000000u);
    CNA(0x1110, weight_addr);
    CNA(0x1140, 0x00000000u);
    CNA(0x1144, 0x00000000u);
    CNA(0x118c, ((UW - 1u) << 16) | (UW - 1u));

    // CORE
    CORE(0x3018, 0x10000000u | (prec << 8) | (dw ? 0x0au : 0u));
    CORE(0x301c, ((win_orows - 1u) << 16) | (ow_t - 1u));
    CORE(0x3020, task_oc - 1u);
    CORE(0x3024, 0x00000000u);

    // DPU
    DPU(0x400c, 0x40000004u | (dw ? 0x08u : 0u));
    DPU(0x4010, (prec << 29) | prec);
    DPU(0x4014, 0x00000000u);
    DPU(0x4018, output_addr);
    DPU(0x401c, dsurf);
    DPU(0x4020, ow_t - 1u);
    DPU(0x4024, win_orows - 1u);
    DPU(0x4028, ow - ow_t);
    DPU(0x402c, task_oc - 1u);
    DPU(0x4030, ((task_oc - 1u) << 16) | (dw ? 0x0310u : 0x0710u));
    DPU(0x4034, ((win_orows - 1u) << 16) | (ow_t - 1u));
    DPU(0x4038, 0x00100092u);
    DPU(0x403c, 0x00000000u);
    DPU(0x4044, dw ? 0x00000000u : 0x00000002u);
    DPU(0x4048, 0x80000000u);
    DPU(0x404c, 0x7fffffffu);
    uint32_t ow_cfg;
    if (dw)
      ow_cfg = 0x00023033u | (((alignUp(task_oc, 8u) / 8u - 1u) & 3u) << 8);
    else
      ow_cfg = 0x00021011u | (((divUp(task_oc, 8u) & 1u) == 0u) ? 0x100u : 0u);
    DPU(0x4050, ow_cfg);
    DPU(0x4058, 0x80000000u);
    DPU(0x405c, 0x7fffffffu);
    const bool add_on = d.add;
    const bool lut_on = lutFn() != 0;
    const bool bn_relu = reluOn() && !preluOn() && !add_on;
    DPU(0x4060, lut_on ? 0x00000020u
                       : (preluOn() ? 0x00000e02u : (reluOn() && !add_on ? 0x00000902u : 0x00000903u)));
    DPU(0x406c, bn_relu ? 0u : 0x80000000u);
    DPU(0x4070, 0x7fffffffu);
    DPU(0x4074, bn_relu ? 0u : 0x80000000u);
    DPU(0x4078, 0x7fffffffu);
    const uint32_t ew_cfg = add_on   ? (d.add_mul ? 0x010f4194u : (d.add_min ? 0x0001c0c0u : d.add_max ? 0x0000c0c0u : 0x0002c0c0u))
                            : lut_on ? 0x01004140u
                                     : 0x010041c1u;
    DPU(0x407c, ew_cfg);
    DPU(0x4080, 0x00000000u);
    DPU(0x4084, 0x00000001u);
    const bool ew_relu = add_on && reluOn();
    DPU(0x4088, ew_relu ? 0u : 0x80000000u);
    DPU(0x408c, 0x7fffffffu);
    DPU(0x4090, 0x00000000u);
    DPU(0x4094, 0x00000000u);
    DPU(0x409c, 0x00000000u);
    DPU(0x40a4, ew_relu ? 0u : 0x80000000u);
    DPU(0x40a8, 0x7fffffffu);
    DPU(0x40ac, 0x00000000u);
    DPU(0x40b0, 0x00010001u);
    DPU(0x40b4, 0x00000000u);
    const unsigned chunk_advance = (win_orows - 1u) * ow + ow_t;
    DPU(0x40b8, (dw ? 4u : 2u) * dsurf - chunk_advance);
    DPU(0x40bc, 0x00000000u);
    DPU(0x40c0, 0x04440100u);
    DPU(0x40c8, 0x00000000u);
    DPU(0x40cc, 0x00000000u);
    DPU(0x40d0, 0x0040ffffu);
    if (lut_on) {
      const detail::LutSpec& L = detail::lutSpec(lutFn());
      const uint32_t le0 = uint32_t(uint16_t(int16_t(L.le[0])));
      const uint32_t loEnd = uint32_t(uint16_t(int16_t(L.lo[512])));
      const uint32_t scLe = L.le_uflow_scale, scLo = L.lo_oflow_scale;
      const uint32_t shLe = L.le_uflow_shift, shLo = L.lo_oflow_shift;
      const uint32_t sLo = scLe & 0xffffu, sHi = scLo & 0xffffu;
      const uint32_t sc0w = (sHi << 16) | sHi, sc1w = (sHi << 16) | sHi;
      const uint32_t shword = shLo ? ((shLo & 0xffu) * 0x01010101u) : 0u;
      DPU(0x4100, 0);
      DPU(0x4104, 0);
      DPU(0x4108, 0x02000006u);
      DPU(0x410c, 0x00050500u);
      for (uint32_t reg = 0x4110; reg <= 0x411cu; reg += 4) DPU(reg, 0xffffc000u);
      DPU(0x4120, 0);
      DPU(0x4130, 0);
      for (uint32_t reg = 0x4140; reg <= 0x414cu; reg += 4) DPU(reg, 0x00004000u);
      DPU(0x4150, 0);
      DPU(0x4154, sLo << 16);
      DPU(0x4160, shLe ? ((shLe & 0xffu) * 0x01010101u) : 0u);
      DPU(0x4170, sc0w);
      DPU(0x4174, sc1w);
      DPU(0x4184, shword);
      DPU(0x4188, le0 << 16);
      DPU(0x418c, (le0 << 16) | le0);
      DPU(0x4190, loEnd << 16);
      DPU(0x4194, (loEnd << 16) | loEnd);
    } else {
      for (uint32_t reg = 0x4100; reg <= 0x4120; reg += 4) DPU(reg, 0);
      DPU(0x4130, 0);
      for (uint32_t reg = 0x4140; reg <= 0x4154; reg += 4) DPU(reg, 0);
      DPU(0x4160, 0);
      DPU(0x4170, 0);
      DPU(0x4174, 0);
      for (uint32_t reg = 0x4184; reg <= 0x4194; reg += 4) DPU(reg, 0);
    }

    // DPU_RDMA
    RDMA(0x500c, ow_t - 1u);
    RDMA(0x5010, win_orows - 1u);
    RDMA(0x5014, task_oc - 1u);
    RDMA(0x5018, 0x00000000u);
    RDMA(0x501c, dw ? 0x00000110u : 0x00000100u);
    RDMA(0x5020, task_bias_addr);
    RDMA(0x5024, task_bias2_addr);
    RDMA(0x5028, preluOn() ? 0x00000400u : (lut_on && lut_bn ? 0x0000001au : 0x00000000u));
    RDMA(0x502c, preluOn() && slopes ? (slopes->dmaAddr() + uint32_t(t.k0) * 2u) : 0x00000000u);
    RDMA(0x5030, lut_on && lut_bn ? lut_bn->dmaAddr() : 0x00000000u);
    const unsigned out_plane = ow * full_oh;
    // The addend: from line to line past the columns outside the band, from surface to
    // surface past those once more and the rows outside the task.
    const unsigned add_skip = rk3576AddSkip(ow_t, win_orows);
    const unsigned add_notch = out_plane + ow * (full_oh - win_orows) + (d.add ? ow - ow_t : 0u);
    RDMA(0x5034, add_on ? 0x50000048u : (dw ? 0x00000041u : 0x00000001u));
    RDMA(0x5038, add_on ? uint32_t(addendBase() + t.output_offset + ch_off) : 0x00000000u);
    RDMA(0x5040, add_on ? out_plane : 0x00000000u);
    RDMA(0x5044, 0x40000010u | (prec << 15) | (prec << 5) | (add_on ? 0x8u : (dw ? 0x2u : 0u)));
    RDMA(0x5048, 0x00000000u);
    RDMA(0x504c, add_on ? add_notch : 0x00000000u);
    RDMA(0x5064, 0x00000000u);
    RDMA(0x506c, add_on ? add_notch : 0x00000000u);
    RDMA(0x5078, 0x00000000u);
    RDMA(0x507c, add_skip);

    r.push_back(0x0101000000000010ULL);
    r.push_back(0x0101000000000014ULL);
    r.push_back(0x0041000000000000ULL);
    r.push_back(0x00810000001d0008ULL);
  }

  // RK3576 register command list for the basic int8 1x1 convolution (non-depthwise,
  // stride 1, no padding, single task). Offsets/values follow the RK3576 register
  // map measured on this hardware (matches Mesa rocket's rkt_regcmd.c,
  // fill_regcmd_rk3576_normal).
  void rk3576EmitTask(std::vector<uint64_t>& r, const Task& t) const {
    if (!rk3576Supported()) fail("RK3576 backend: convolution shape/feature not supported yet");
    if (d.fp16) { rk3576EmitFp16Task(r, t); return; }
    if (rq.truncate != 0) fail("RK3576 backend: accumulator truncation not supported");
    auto raw = [&](uint32_t target, uint32_t reg, uint32_t value) {
      r.push_back((uint64_t(target) << 48) | (uint64_t(value) << 16) | reg);
    };
    const uint32_t TCNA = 0x201, TCORE = 0x801, TDPU = 0x1001, TRDMA = 0x2001;
    auto CNA = [&](uint32_t reg, uint32_t val) { raw(TCNA, reg, val); };
    auto CORE = [&](uint32_t reg, uint32_t val) { raw(TCORE, reg, val); };
    auto DPU = [&](uint32_t reg, uint32_t val) { raw(TDPU, reg, val); };
    auto RDMA = [&](uint32_t reg, uint32_t val) { raw(TRDMA, reg, val); };

    const bool dw = d.depthwise;
    // float_output: the accumulator out as float32, 8 surfaces of 4 channels a group of 32 (the
    // vendor runtime's int8 matmul has the same task with int32, precision 4). The BS stage is
    // off and nothing is read from memory, so no bias and no weight zero point: with a bias
    // read there the task never ends (measured, six settings of it).
    const bool f32 = f32out();
    const unsigned inw = d.in_w, inh = d.in_h, ow = d.outW(), oh = d.outH();
    const unsigned IC = d.in_c, OC = d.out_c, kh = d.kernel_h, kw = d.kernel_w;
    const unsigned sx = d.stride, sy = d.strideH();
    // (a depthwise task of some of the channels reads only those)
    const unsigned ic_pad = alignUp(std::max(dw && t.kn ? t.kn : IC, 16u), 16u);
    // A channel-chunk task computes t.kn output channels starting at t.k0
    // (multiples of 32, the 32-channel group atom of the weight packing).
    // (float_output: whole groups of 32, or the task never ends: measured, 7800 channels)
    const unsigned task_oc = f32 ? alignUp(t.kn ? t.kn : OC, 32u) : t.kn ? alignUp(t.kn, 2u) : OC;
    const unsigned oc_pad = alignUp(task_oc, pix && !pk ? 16u : 2u);
    const unsigned full_oh = oh, full_inh = inh;
    const unsigned win_orows = t.output_height, win_irows = t.input_height;
    // Column-band tasks: input columns [x0, x0+xw) (full width if xw 0) and
    // output columns from ox0, output_width wide. TW/ow_t collapse to the
    // layer's in_w/outW() for an ordinary full-width task.
    const unsigned TW = t.xw ? t.xw : inw;
    const unsigned ow_t = t.output_width ? t.output_width : ow;
    const unsigned atomics_per_unit = 4;
    const bool fc = pix && !pk;  // RK3576 first conv (ARGB pixel input)
    const bool fc_n16 = rkPixels16();
    const unsigned fc_wpad = fc ? alignUp(inw, 16u) : inw;
    const unsigned fc_unit = fc_n16 ? alignUp(kw * 4u, 16u) : kw * 4u;
    const unsigned fc_row_units = fc ? divUp(fc_wpad * pbpp(), 16u) : 0;
    const unsigned fc_span = (ow - 1u) * sx + kw - 1u;
    const unsigned fc_surf = fc_n16 ? 1u + (fc_span >> 4) : fc_wpad / 16u;
    const unsigned total_atomics = divUp(ic_pad, kFeatureAtomic);
    const unsigned last_atomics = total_atomics % atomics_per_unit;
    // Only the columns and rows the task's windows reach, and padding only where they
    // pass the input, as the vendor runtime programs it: what a strided window leaves out
    // (the last column of 56 for a 1x1/2, the right padding of a 3x3/2) stays in the
    // buffer and the next task of the chain takes it for its own data.
    unsigned UW = TW, UH = win_irows, pr_used = t.pad_right, pb_used = t.pad_bottom;
    if (!fc && !d.deconv) {
      rk3576Reach(ow_t, sx, unsigned(d.extentW()), t.pad_left, TW, UW, pr_used);
      rk3576Reach(win_orows, sy, unsigned(d.extentH()), t.pad_top, win_irows, UH, pb_used);
    }
    const bool line_off = !fc && UW != inw;  // (a row of the input is longer than what is read of it)
    const unsigned surf = fc ? fc_surf
                             : (total_atomics / atomics_per_unit) * UW +
                                   (last_atomics == 3 ? UW : divUp(last_atomics * UW, atomics_per_unit));
    const unsigned wbpk = fc ? (2u * kh * fc_unit) : (dw ? (kh * kw * ic_pad / 8u) : (ic_pad * kh * kw * 2u));
    const unsigned k_word = ((kw - 1u) << 8) | (kh - 1u);
    const uint32_t pad_reg = d.deconv
                                 ? (uint32_t(kw - 1) << 24) | (uint32_t(kh - 1) << 16) |
                                       (uint32_t(t.pad_left) << 8) | uint32_t(t.pad_top)
                                 : (uint32_t(pr_used) << 24) | (uint32_t(pb_used) << 16) |
                                       (uint32_t(t.pad_left) << 8) | uint32_t(t.pad_top);
    uint32_t pad_reg_use = pad_reg;
    uint32_t pad_val = uint32_t(int32_t(d.input.zero_point) - 0x80);
    if (fc) {
      auto effPad = [](unsigned base, unsigned winOut, unsigned s_, unsigned k_, unsigned inSize, unsigned nearPad) {
        const int excess = int((winOut - 1u) * s_) - int(nearPad) + int(k_) - int(inSize);
        const unsigned e = excess > 0 ? unsigned(excess) : 0u;
        return std::min(base, e);
      };
      const unsigned pr = effPad(t.pad_right, ow, sx, kw, inw, t.pad_left);
      const unsigned pb = effPad(t.pad_bottom, win_orows, sy, kh, win_irows, t.pad_top);
      pad_reg_use = (pr << 24) | (pb << 16) | (uint32_t(t.pad_left) << 8) | uint32_t(t.pad_top);
      // A padded pixel reads as the input zero point (in the signed domain): a byte a lane
      // in the 16-pixel mode, one number otherwise.
      if (fc_n16) {
        const uint32_t pv = pad_val & 0xffu;
        pad_val = 0;
        for (unsigned c = 0; c < std::min(pix_channels, 4u); ++c) pad_val |= pv << (8 * c);
      }
    }
    const size_t fc_pitch = fc ? size_t(fc_row_units) * 16u : 0;
    const uint32_t feature_addr =
        uint32_t(inputBase() + (fc ? size_t(t.top_slice) * fc_pitch + size_t(t.x0) * pbpp() : t.input_offset) +
                 (dw ? size_t(t.k0) * inw * full_inh : 0));
    const size_t w_off = dw ? size_t(t.k0) * kh * kw * 2  // (each beside its zero point)
                         : t.k0
                             ? (kh == 1 && kw == 1
                                    ? size_t(t.k0) * alignUp(std::max(IC, 16u), 16u)
                                    : size_t(t.k0) * ic_pad * kh * kw)
                             : 0;
    const uint32_t weight_addr = weights.dmaAddr() + uint32_t(w_off);
    const uint32_t ch_off = t.k0 ? uint32_t(t.k0) * uint32_t(ow * full_oh) * oeb() : 0u;
    const uint32_t output_addr =
        uint32_t(outputBase() + (fusedPool() ? 0 : t.output_offset + ch_off));
    const uint32_t bias_addr = biases.dmaAddr();
    const unsigned sets = std::max<unsigned>(1u, unsigned(rq.set_factor.size()));
    const unsigned set_unit = dw ? (out_c_aligned / 8) * 48 : divUp(OC, 8) * 64;
    const unsigned set_stride = alignUp(set_unit, 64u);
    const unsigned total_tables = sets * set_stride;
    const unsigned dw_fp16_bytes = dw ? alignUp(OC * 2, 64u) : 0;
    const uint32_t task_bias_addr =
        bias_addr + uint32_t(t.set) * set_stride + t.k0 / 8u * (dw ? 48u : 64u);
    const bool lut = lutFn() != 0;
    const uint32_t sptr = lut ? 0x00000030u : 0x0000000eu;

    // RK3576: the two cores share the CBUF. Core 1 takes window 1 (banks
    // 7..13, data base 0x1c00, size 0x1000) so concurrent tasks do not
    // collide.
    const bool win1 = t.core == 1 || core == 1;  // (a layer built for core 1 alone, too)
    const uint32_t winBank = win1 ? 7u : 0u;
    const uint32_t winD = winBank * 0x400u;
    const uint32_t winEnd = win1 ? (0x100u | 14u) : 7u;

    // Arm S_POINTER for all four units at the start of every task.
    CNA(0x1004, sptr);
    CORE(0x3004, sptr);
    CNA(0x1038, winEnd);
    DPU(0x4004, sptr);
    if (!f32) RDMA(0x5004, sptr);

    // CNA
    CNA(0x100c, fc ? (0x20000000u | (uint32_t(pix_channels == 4 ? 11 : 10) << 12) | (fc_n16 ? 0x6u : 0x2u))
                   : ((dw ? 0x00000001u : 0x00000000u) | (line_off ? 0x20000000u : 0u)));
    CNA(0x1010, 0x00000fff);
    CNA(0x1014, rk3576Strides());
    // The banks: 4 of data and 3 of weights, or 5 and 2 when the window passes 256 KB
    // (surf * UH counts 64-byte units). Every task loads its own rows and weights: bit 31
    // of 0x1018 and 0x1038 would keep the task before's.
    const bool split_pair = surf * UH > 4096u;
    CNA(0x1018, (split_pair ? 0x40000505u : 0x40000404u) + winBank);
    CNA(0x101c, fc ? (kh * oc_pad * fc_unit)
                   : (dw ? (ic_pad * kh * kw * 2u) : (ic_pad * oc_pad * kh * kw)));
    CNA(0x1020, fc ? (kh * fc_unit) : (ic_pad * kh * kw));
    CNA(0x1024, (k_word << 16) | (dw ? 1u : (oc_pad - 1)));
    CNA(0x1028, ((surf * UH) << 16) |
                    (fc ? (fc_n16 ? (4u * kw - 1u) : (pix_channels - 1u)) : (ic_pad - 1)));
    CNA(0x102c, fc ? (((TW - 1) << 16) | (win_irows - 1))
                   : (((UW - 1) << 16) | (UH - 1)));
    CNA(0x1030, (wbpk << 16) | (ow_t - 1));
    CNA(0x1034, ow_t * win_orows - 1);
    CNA(0x1038, winEnd);
    CNA(0x103c, (surf << 16) | winD);
    CNA(0x1040, (((winD + 0x1000u) << 16) | winD) + (split_pair ? 0x04000000u : 0u));
    raw(0x0401u, 0x2810u, 0x00000000u);
    raw(0x0401u, 0x2814u, 0x00000000u);
    raw(0x0401u, 0x2818u, winD << 16);
    raw(0x0401u, 0x281cu, 0x00000000u);
    raw(0x0401u, 0x2820u, winBank * 8u);
    CNA(0x1044, fc ? (fc_n16 ? ((inw << 16) | surf) : ((fc_wpad << 16) | fc_wpad))
                   : ((UW << 16) | surf));
    if (fc) {
      // Pixel converter: per-lane shift word at 0x1048 (6-bit fields at
      // 4/10/16/22), scales packed two per word at 0x104c/0x1050, 32-bit
      // signed offsets at 0x1054..0x1060, lane mask at 0x1064. (Matches the
      // vendor first-conv capture and Mesa's fill_first_regcmd_rk3576_firstconv.)
      auto sh = [&](unsigned c) { return c < pix_channels ? (pc.shift[c] & 0x3fu) : 0u; };
      auto sc = [&](unsigned c) { return c < pix_channels ? (pc.scale[c] & 0xffffu) : 1u; };
      auto of = [&](unsigned c) { return c < pix_channels ? uint32_t(int32_t(pc.offset[c])) : 0u; };
      const uint32_t cvt0 = (sh(0) << 4) | (sh(1) << 10) | (sh(2) << 16) | (sh(3) << 22);
      const uint32_t lanes = std::min(unsigned(IC), 4u);
      const uint32_t nib = (1u << lanes) - 1u;
      uint32_t mask = 0;
      if (fc_n16)
        for (unsigned kx = 0; kx < kw; ++kx) mask |= nib << (4 * kx);
      else
        mask = nib;
      CNA(0x1048, cvt0);
      CNA(0x104c, (sc(1) << 16) | sc(0));
      CNA(0x1050, (sc(3) << 16) | sc(2));
      CNA(0x1054, of(0));
      CNA(0x1058, of(1));
      CNA(0x105c, of(2));
      CNA(0x1060, of(3));
      CNA(0x1064, mask);
      CNA(0x1068, 0);
      CNA(0x106c, 0);
      // 0x1070: what the rows are padded with. In the 16-pixel mode, raw pixel bytes that
      // still go through the converter: for each lane the level that comes out nearest the
      // zero point. Otherwise the same number as 0x1084.
      uint32_t pad_raw = pad_val;
      if (fc_n16) {
        pad_raw = 0;
        for (unsigned c = 0; c < std::min(unsigned(d.in_c), 4u); ++c) {
          int best = 0, far = 1 << 30;
          for (int p = 0; p < 256; ++p) {
            const int64_t v = int64_t(p) * int64_t(pc.scale[c]);
            const int q = int((v + (pc.shift[c] ? int64_t(1) << (pc.shift[c] - 1) : 0)) >> pc.shift[c]) + int(int32_t(pc.offset[c]));
            const int off = std::abs(q - (d.input.zero_point - 0x80));
            if (off < far) { far = off; best = p; }
          }
          pad_raw |= uint32_t(best) << (8 * c);
        }
      }
      CNA(0x1070, pad_raw);
      CNA(0x1074, 0);
      CNA(0x1078, ((fc_row_units - 1u) << 16) | (UH - 1u));
      CNA(0x107c, pix_channels - 1u);
      CNA(0x1080, pad_reg_use);
      CNA(0x1084, pad_val);
      CNA(0x1088, feature_addr);
      CNA(0x108c, 0x000f000fu);
      CNA(0x1090, fc_row_units);
      CNA(0x1094, fc_row_units * full_inh);
      CNA(0x1098, fc_row_units * UH);
    } else {
      CNA(0x1048, 0x0000000b);
      CNA(0x104c, 0x00010001);
      CNA(0x1050, 0x00010001);
      for (uint32_t reg : {0x1054u, 0x1058u, 0x105cu, 0x1060u, 0x1064u, 0x1068u, 0x106cu, 0x1070u, 0x1074u})
        CNA(reg, 0x00000000u);
      CNA(0x1078, ((UW - 1) << 16) | (UH - 1));
      CNA(0x107c, ic_pad - 1);
      CNA(0x1080, pad_reg_use);
      CNA(0x1084, pad_val);
      CNA(0x1088, feature_addr);
      CNA(0x108c, 0x000f000fu);
      CNA(0x1090, line_off ? inw : inw * 4);
      CNA(0x1094, inw * full_inh);
      CNA(0x1098, (UW * UH + 3) & ~3u);
    }
    CNA(0x109c, 0x00000000u);
    CNA(0x1100, 0x00000000u);
    CNA(0x1104, 0x00000000u);
    CNA(0x1110, weight_addr);
    CNA(0x1140, 0x00000000u);
    CNA(0x1144, 0x00000000u);
    CNA(0x118c, fc ? (((fc_surf - 1u) << 16) | ((inw - 1u) >> 4))
                   : (((UW - 1) << 16) | (UW - 1)));

    // CORE
    CORE(0x3018, fc ? 0x10000081u : (0x10000000u | (dw ? 0x0au : f32 ? 0u : 0x01u)));
    CORE(0x301c, ((win_orows - 1) << 16) | (ow_t - 1));
    CORE(0x3020, task_oc - 1);
    CORE(0x3024, 0x00000000u);

    // DPU
    DPU(0x400c, (fusedPool() ? 0x40000002u : 0x40000004u) | (dw ? 0x08u : 0u));
    DPU(0x4010, f32 ? 5u << 29 : 0x00000000u);
    DPU(0x4014, 0x00000000u);
    DPU(0x4018, output_addr);
    DPU(0x401c, ow * full_oh);
    DPU(0x4020, ow_t - 1);
    DPU(0x4024, win_orows - 1);
    DPU(0x4028, ow - ow_t);
    DPU(0x402c, task_oc - 1);
    DPU(0x4030, ((task_oc - 1) << 16) | (dw ? 0x0310u : f32 ? 0x0110u : 0x0710u));
    DPU(0x4034, ((win_orows - 1) << 16) | (ow_t - 1));
    DPU(0x4038, f32 ? 0x00020041u : dw ? 0x00100092u : 0x00120080u);
    DPU(0x403c, 0x00000000u);
    DPU(0x4044, dw || f32 ? 0x00000000u : 0x00000001u);
    DPU(0x4048, 0x80000000u);
    DPU(0x404c, 0x7fffffffu);
    const uint32_t ow_cfg = f32  ? 0x00027777u
                            : dw ? (0x00013033u | (((divUp(task_oc, 16u) - 1u) & 3u) << 8))
                               : ((divUp(task_oc, kFeatureAtomic) & 1u) == 0 ? 0x80011111u : 0x80011011u);
    DPU(0x4050, ow_cfg);
    DPU(0x4058, 0x80000000u);
    DPU(0x405c, 0x7fffffffu);
    const bool lut_bn_on = lut;
    // Fused add: the EW stage reads the addend (EREAD) and adds it into the
    // BS output unit; ReLU (when fused) is the EW stage's min clamp
    // (0x4088/0x40a4=0), not the BS clamp at 0x406c/0x4074 (measured from
    // the vendor Conv+Conv+Add / +Relu captures: 0x407c=0x8002c0c0, EW
    // converter at 0x4080/0x4084, RDMA 0x5034=0x50000044, EW base/stride/
    // notch at 0x5038/0x5040/0x504c+0x506c).
    if (prelu8pc())
      DPU(0x4060, 0x00000602u);
    else if (d.add)
      DPU(0x4060, 0x00000903u);
    else
      DPU(0x4060, lut_bn_on ? 0x00000020u : (reluOn() ? 0x00000902u : 0x00000903u));
    const bool bs_relu = reluOn() && !d.add;
    DPU(0x406c, bs_relu ? 0x00000000u : 0x80000000u);
    DPU(0x4070, 0x7fffffffu);
    DPU(0x4074, bs_relu ? 0x00000000u : 0x80000000u);
    DPU(0x4078, 0x7fffffffu);
    DPU(0x407c, d.add ? 0x8002c0c0u : (lut_bn_on ? 0x01004140u : 0x010041c1u));
    DPU(0x4080, d.add ? uint32_t(rq.add_offset) : 0x00000000u);
    DPU(0x4084, d.add ? (((rq.add_shift & 0x3fu) << 16) | (rq.add_scale & 0xffffu)) : 0x00000001u);
    DPU(0x4088, (d.add && reluOn()) ? 0x00000000u : 0x80000000u);
    DPU(0x408c, 0x7fffffffu);
    DPU(0x4090, 0x00000000u);
    DPU(0x4094, 0x00000000u);
    DPU(0x409c, 0x00000000u);
    DPU(0x40a4, (d.add && reluOn()) ? 0x00000000u : 0x80000000u);
    DPU(0x40a8, 0x7fffffffu);
    DPU(0x40ac, uint32_t(rq.offset));
    DPU(0x40b0, rq.scale);
    DPU(0x40b4, rq.shift);
    // Output pointer advance over the task's rows: each of the first
    // win_orows-1 lines ends with the band's horizontal skip (ow - ow_t),
    // the last line ends after ow_t cells; full width reduces to
    // win_orows * ow.
    const unsigned chunk_advance = (win_orows - 1u) * ow + ow_t;
    DPU(0x40b8, (f32 ? 8u : dw ? 4u : 2u) * (ow * full_oh) - chunk_advance);
    DPU(0x40bc, 0x00000000u);
    DPU(0x40c0, 0x04440100u);
    DPU(0x40c8, 0x00000000u);
    DPU(0x40cc, 0x00000000u);
    DPU(0x40d0, 0x0040ffffu);
    if (lut) {
      const detail::LutSpec& L = detail::lutSpec(lutFn());
      const uint32_t le0 = uint32_t(uint16_t(int16_t(L.le[0])));
      const uint32_t loEnd = uint32_t(uint16_t(int16_t(L.lo[512])));
      const uint32_t scLe = L.le_uflow_scale, scLo = L.lo_oflow_scale;
      const uint32_t shLe = L.le_uflow_shift, shLo = L.lo_oflow_shift;
      // RK3576 slope registers:
      //   overflow (LO table, x > +8): 0x4170/0x4174 (16-bit scale in the high
      //   half) and 0x4184 (four 8-bit shifts); measured with SiLU/HardSwish.
      //   underflow (LE table, x < -8): 0x4154 bits 31:16 (scale) and 0x4160
      //   (four 8-bit shifts); measured with LeakyReLU (scale Q14 0x666 in
      //   0x4154, shift 13 in 0x4160 reproduces slope 0.1).
      const uint32_t sLo = scLe & 0xffffu, sHi = scLo & 0xffffu;
      const uint32_t sc0w = (sHi << 16) | sHi, sc1w = (sHi << 16) | sHi;
      const uint32_t shHi = shLo;
      const uint32_t shword = shHi ? ((shHi & 0xffu) * 0x01010101u) : 0u;
      DPU(0x4100, 0);
      DPU(0x4104, 0);
      DPU(0x4108, 0x02000006u);
      DPU(0x410c, 0x00050500u);
      for (uint32_t reg = 0x4110; reg <= 0x411cu; reg += 4) DPU(reg, 0xffffc000u);
      DPU(0x4120, 0);
      DPU(0x4130, 0);
      for (uint32_t reg = 0x4140; reg <= 0x414cu; reg += 4) DPU(reg, 0x00004000u);
      DPU(0x4150, 0);
      DPU(0x4154, sLo << 16);
      DPU(0x4160, shLe ? ((shLe & 0xffu) * 0x01010101u) : 0u);
      DPU(0x4170, sc0w);
      DPU(0x4174, sc1w);
      DPU(0x4184, shword);
      DPU(0x4188, le0 << 16);
      DPU(0x418c, (le0 << 16) | le0);
      DPU(0x4190, loEnd << 16);
      DPU(0x4194, (loEnd << 16) | loEnd);
    } else {
      for (uint32_t reg = 0x4100; reg <= 0x4120; reg += 4) DPU(reg, 0);
      DPU(0x4130, 0);
      for (uint32_t reg = 0x4140; reg <= 0x4154; reg += 4) DPU(reg, 0);
      for (uint32_t reg : {0x4160u, 0x4170u, 0x4174u, 0x4184u, 0x4188u, 0x418cu, 0x4190u, 0x4194u})
        DPU(reg, 0);
    }

    if (!f32) {  // DPU_RDMA
      RDMA(0x500c, ow_t - 1);
      RDMA(0x5010, win_orows - 1);
      RDMA(0x5014, task_oc - 1);
      RDMA(0x5018, 0x00000000u);
      RDMA(0x501c, dw ? 0x00000510u : 0x00000710u);
      RDMA(0x5020, task_bias_addr);
      RDMA(0x5024, bias_addr + total_tables + dw_fp16_bytes);
      RDMA(0x5028, prelu8pc() ? 0x00000410u : (lut_bn_on ? 0x0000001au : 0x00000000u));
      RDMA(0x502c, prelu8pc() && slopes ? (slopes->dmaAddr() + t.k0 * 2u) : 0x00000000u);
      RDMA(0x5030, prelu8pc() && lut_bn ? lut_bn->dmaAddr()
                       : (lut_bn_on && lut_bn ? lut_bn->dmaAddr() : 0x00000000u));
      const unsigned out_plane = ow * full_oh;
      // The addend: from line to line past the columns outside the band, from surface to
      // surface past those once more and the rows outside the task.
      const unsigned add_skip = rk3576AddSkip(ow_t, win_orows);
      const unsigned add_notch = out_plane + ow * (full_oh - win_orows) + (d.add ? ow - ow_t : 0u);
      RDMA(0x5034, d.add ? 0x50000044u : 0x00000041u);
      RDMA(0x5038, d.add ? uint32_t(addendBase() + t.output_offset + ch_off) : 0x00000000u);
      RDMA(0x5040, d.add ? out_plane : 0x00000000u);
      RDMA(0x5044, d.add ? 0x40000018u : (dw ? 0x40000012u : 0x40000010u));
      RDMA(0x5048, 0x00000000u);
      RDMA(0x504c, d.add ? add_notch : 0x00000000u);
      RDMA(0x5064, 0x00000000u);
      RDMA(0x506c, d.add ? add_notch : 0x00000000u);
      RDMA(0x5078, 0x00000000u);
      RDMA(0x507c, add_skip);
    }

    if (fusedPool()) {
      const FusedMaxPool& m = d.max_pool;
      detail::PpuJob j;
      j.in_w = ow;
      j.in_h = oh;
      j.channels = out_c_aligned;
      j.out_w = unsigned(poolW());
      j.out_h = unsigned(poolH());
      j.kernel_w = j.kernel_h = unsigned(m.kernel);
      j.stride = unsigned(m.stride);
      j.pad_top = unsigned(m.pad_top);
      j.pad_left = unsigned(m.pad_left);
      j.pad_bottom = detail::reachedPad(oh, poolH(), m.kernel, m.stride, m.pad_top);
      j.pad_right = detail::reachedPad(ow, poolW(), m.kernel, m.stride, m.pad_left);
      j.out_addr = outputBase();
      j.flying_in = true;
      j.rk3576 = true;
      detail::emitPpu(r, j);
    }

    // PC trailer: next-task pointer/amount (0 for a single task), SYNC, broadcast OP_EN.
    r.push_back(0x0101000000000010ULL);  // PC_BASE_ADDRESS = 0
    r.push_back(0x0101000000000014ULL);  // PC_REGISTER_AMOUNTS = 0
    r.push_back(0x0041000000000000ULL);  // SYNC
    r.push_back((uint64_t(0x81) << 48) | (uint64_t(fusedPool() ? 0x3du : f32 ? 0xdu : 0x1du) << 16) |
                REG_PC_OPERATION_ENABLE);  // broadcast OP_EN = 0x1d (+ PPU 0x20 when fused)
  }

  void packWeights(const uint8_t* w) {
    if (rk3576) {
      rk3576PackWeights(w);
      return;
    }
    const unsigned kh = d.kernel_h, kw = d.kernel_w, IC = d.in_c;
    const unsigned oc_count = d.depthwise ? 1 : alignUp(d.out_c, kernelUnit());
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
    const bool nib = i4();
    if (!d.depthwise && (!nib || (kh == 1 && kw == 1 && groups == 32 && ic2_n == 32 && IC == w_c && IC % 32 == 0))) {
      weight_pack::Spec s;
      s.fp16 = d.fp16;
      s.signed_int8 = d.signed_weights;
      s.kh = kh;
      s.kw = kw;
      s.in_c = IC;
      s.out_c = unsigned(d.out_c);
      s.w_c = w_c;
      s.wa = wa();
      s.groups = groups;
      s.ic1_n = ic1_n;
      s.ic2_n = ic2_n;
      s.oc_count = oc_count;
      s.oc2_n = oc2_n;
      s.row_stride = d.weight_row_stride;
      s.default_wzp = d.weight.zero_point;
      s.wzp_per_oc = d.weight_zero_points.empty() ? nullptr : d.weight_zero_points.data();
      s.wzp_count = d.weight_zero_points.size();
      s.out_capacity = size;
      const size_t written = nib ? weight_pack::packInt4(s, w, weights->as<uint8_t>(), group_offset)
                                 : weight_pack::packRegular(s, w, weights->as<uint8_t>(), group_offset);
      if (written > size) fail("weight packing overran its buffer");
      weights->syncToDevice();
      return;
    }
    int8_t* out = weights->as<int8_t>();
    uint16_t* out16 = weights->as<uint16_t>();
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w);
    size_t n = 0;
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
                if (d.out_c > 2 && oc >= oc_count && !d.depthwise) continue;
                if (!d.depthwise && oc >= unsigned(d.out_c)) {
                  if (ic < w_c) put(0, 0);  // (the kernel that makes the count even, as wide as the others)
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
                  const size_t stride = d.weight_row_stride ? d.weight_row_stride : size_t(kh) * kw * IC;
                  const size_t idx = size_t(oc) * stride + (size_t(y) * kw + x) * IC + ic;
                  if (d.fp16) put(0, w16[idx]);
                  else put(d.signed_weights ? int(int8_t(w[idx])) : int(w[idx]) - 0x80, 0);
                }
              }
    }
    if (bytesOf(n) > size) fail("weight packing overran its buffer");
    weights->syncToDevice();
  }

  void computeBiases(const uint8_t* w, const int32_t* bias, const Impl* shared = nullptr) {
    zero_bias_ = !bias;
    bias_worst_ = -1;
    if (d.fp16) {  // float32 bit patterns, as they are
      corrected_bias.assign(size_t(d.out_c), 0);
      for (int oc = 0; oc < d.out_c; ++oc) corrected_bias[size_t(oc)] = bias ? int64_t(uint32_t(bias[oc])) : 0;
      rq.truncate = 0;
      return;
    }
    const unsigned kh = d.kernel_h, kw = d.kernel_w, IC = d.in_c, OC = d.out_c;
    const int izp = d.input.zero_point;
    // Reuse parent's bias correction and worst-case bound for shared weights when
    // no bias is provided and quantization zero points match.
    if (shared && !shared->d.fp16 && !bias && shared->zero_bias_ && shared->bias_worst_ >= 0 &&
        shared->d.signed_weights == d.signed_weights &&
        shared->d.input.zero_point == izp && shared->d.weight.zero_point == d.weight.zero_point &&
        shared->d.weight_zero_points == d.weight_zero_points) {
      corrected_bias = shared->corrected_bias;
      bias_worst_ = shared->bias_worst_;
      int64_t worst = bias_worst_;
      if (pcMul()) worst *= 2;
      unsigned t = 0;
      while ((worst >> t) > 0x7fffffff) ++t;
      if (rk3576 && t != 0) fail("RK3576 backend: the accumulator could pass 32 bits");
      rq.truncate = t;
      return;
    }
    // When izp == 128, bias == nullptr and float_output or int4 is enabled, corrected_bias
    // is identically 0; skip the weight scan whenever the worst-case bound proves
    // the 32-bit accumulator cannot overflow.
    if (izp == 0x80 && !bias && (f32out() || i4())) {
      const uint64_t taps = uint64_t(kh) * uint64_t(kw) * (d.depthwise ? 1ULL : uint64_t(IC));
      const uint64_t max_w = i4() ? 8ULL
                                  : ((d.weight_zero_points.empty() && d.weight.zero_point == 0x80) ? 128ULL : 255ULL);
      const uint64_t max_x = i4() ? 8ULL : 255ULL;
      const uint64_t factor = max_w * max_x * (pcMul() ? 2ULL : 1ULL);
      if (taps <= 0x7fffffffULL / factor) {
        corrected_bias.assign(OC, 0);
        bias_worst_ = int64_t(taps * max_w * max_x);
        rq.truncate = 0;
        return;
      }
    }
    const size_t row_stride = d.weight_row_stride ? d.weight_row_stride : size_t(kh) * kw * IC;
    std::vector<int64_t>& corrected = corrected_bias;
    corrected.assign(OC, 0);
    int64_t worst = 0;
    for (unsigned oc = 0; oc < OC; ++oc) {
      // The NPU sees inputs as (x - 128); fold (x_zp - 128) * sum(w - w_zp) in.
      const int zp = wzp(oc);
      int64_t wsum = 0, wabs = 0;
      if (d.depthwise) {
        for (unsigned i = 0; i < kh * kw; ++i) {
          const uint8_t raw = w[size_t(i) * IC + oc];
          const int v = d.signed_weights ? int(int8_t(raw)) : int(raw) - zp;
          wsum += v;
          wabs += std::abs(v);
        }
      } else {
        const size_t base = size_t(oc) * row_stride;
        const size_t n = size_t(kh) * kw * IC;
        for (size_t i = 0; i < n; ++i) {
          const uint8_t raw = w[base + i];
          const int v = d.signed_weights ? int(int8_t(raw)) : int(raw) - zp;
          wsum += v;
          wabs += std::abs(v);
        }
      }
      const int64_t b = bias ? bias[oc] : 0;
      corrected[oc] = b - wsum * (izp - 0x80);
      worst = std::max(worst, wabs * 255 + std::abs(b));
    }
    bias_worst_ = worst;
    // The accumulator reaches the DPU as 32 bits: shift it down if it could
    // overflow (CORE_CLIP_TRUNCATE), and the bias with it. A per-channel
    // multiplier can double it (up to 32767 / 2^14).
    if (pcMul()) worst *= 2;
    unsigned t = 0;
    while ((worst >> t) > 0x7fffffff) ++t;
    if (rk3576 && t != 0) fail("RK3576 backend: the accumulator could pass 32 bits");
    rq.truncate = t;
  }

  /// The bias / scale operands the DPU's BS stage reads. Per tensor: one
  /// int32 bias per channel. Per channel (the vendor runtime's layout), each
  /// group of 8 channels takes 64 bytes: 8 int32 biases, 8 int16 weight
  /// offsets (128 - w_zp, multiplied by the input sum: the weight zero point
  /// of that channel) and 8 int16 multipliers.
  void writeBiases() {
    if (rk3576) { rk3576WriteBiases(); return; }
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
    if (rk3576) {
      const double maxw = perChannel() ? *std::max_element(d.weight_scales.begin(), d.weight_scales.end())
                                       : double(d.weight.scale);
      const double M = double(d.input.scale) * (perChannel() ? maxw : double(d.weight.scale)) / L.in_step *
                       std::ldexp(1.0, int(rq.truncate));
      if (!(M > 0) || !std::isfinite(M)) fail("non-positive or non-finite requantization scale");
      int sb = 14 - int(std::floor(std::log2(M)));
      long long bm = std::llround(std::ldexp(M, sb));
      if (bm >= (1 << 15)) { --sb; bm = std::llround(std::ldexp(M, sb)); }
      if (bm < 1) fail("LUT BN multiplier too small");
      rq.bn_mul = uint32_t(std::min<long long>(32767, bm));
      rq.bn_shift = uint32_t(std::max(0, sb));
      rq.mul.assign(OC, 16384);
      if (perChannel())
        for (unsigned oc = 0; oc < OC; ++oc)
          rq.mul[oc] = uint32_t(std::min<long long>(32767, std::llround(16384.0 * double(d.weight_scales[oc]) / maxw)));
      rq.set_mul.clear();
      rq.bs_shift = rq.bs_neg_shift = 14;
      const double mo = L.out_step * double(d.post_mul) / d.output.scale;
      int s = 14 - int(std::floor(std::log2(mo)));
      long long scale = std::llround(std::ldexp(mo, s));
      if (scale >= (1 << 15)) { --s; scale = std::llround(std::ldexp(mo, s)); }
      if (s < 0 || s > 0xfff) fail("output converter shift out of range");
      rq.scale = uint32_t(scale);
      rq.shift = uint32_t(s);
      rq.offset = d.output.zero_point - 0x80 + int32_t(std::lround(double(d.post_add) / d.output.scale));
      rq.lut = lutFn();
      return;
    }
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
    if (rk3576 && prelu8pc()) {
      prelu_down = rk3576PreluDown(s, scale);
      s -= int(prelu_down);
    }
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

  /// RK3576, int8 PReLU: its stage works in 2^-12 of an accumulator step, 32
  /// bits wide (measured: values past 2^31 there come out wrong). How many of
  /// the 12 bits to give up so that the largest value fits: the accumulator's
  /// bound, or twice the calibrated range before the PReLU where that is
  /// less; but no more than cost a negative value 1/16 of an output step
  /// (its low 2 bits, and these, are dropped before the slope).
  unsigned rk3576PreluDown(int shift, long long scale) const {
    const double per_step = std::ldexp(1.0, shift) / double(scale);  // accumulator steps in one of the output
    double most = double(bias_worst_ < 0 ? 0 : bias_worst_) * (perChannel() || regions() ? 2.0 : 1.0);
    if (d.prelu_in_absmax > 0.f) most = std::min(most, 2.0 * double(d.prelu_in_absmax) / d.output.scale * per_step);
    unsigned t = 0;
    while (t < 12 && std::ldexp(most, 12 - int(t)) >= 2147483648.0 && std::ldexp(1.0, int(t) + 3) * 16.0 <= per_step) ++t;
    return t;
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
    if (rk3576) { rk3576EmitTask(r, t); return; }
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
    const unsigned t_kernels = t.kn ? alignUp(kn, kernelUnit()) : kernels;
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
    // the kernel's: input_height + kh + 1. Its limit: tiling.h.
    emit(REG_CNA_CONV_CON2,
         CNA_CONV_CON2_FEATURE_GRAINS(pix ? t.input_height
                                          : detail::featureGrains(t.input_height, unsigned(d.extentH()), unsigned(d.strideH()))));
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
      out[i].enable_mask = (rk3576 && !f32out() ? 0x1du : 0xdu) | (fusedPool() ? 0x20u : 0u);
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
        if ((!rk3576 && reg == REG_CNA_FEATURE_DATA_ADDR) || (rk3576 && reg == 0x1088)) {
          role = kInput;
          ++feature_words;
        } else if ((!rk3576 && reg == REG_DPU_DST_BASE_ADDR) || (rk3576 && reg == 0x4018) ||
                   (fusedPool() && reg == REG_PPU_DST_BASE_ADDR)) {
          // With a fused pool the DPU writes nothing, but its address must
          // still be a valid one: the pool's output, patched with it.
          role = kOutput;
        } else if (d.add && ((!rk3576 && reg == REG_DPU_RDMA_RDMA_SRC_BASE_ADDR) || reg == REG_DPU_RDMA_RDMA_EW_BASE_ADDR)) {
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
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  p.core_mask = coreMaskOf(core, dev);
  p.parts = core == kAllCores ? unsigned(dev.coreCount()) : 1u;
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
  if (d.add_max && (!d.fp16 || !d.add || d.add_mul || d.add_min || !dev.isRk3576()))
    fail("add_max: an fp16 convolution with an addend, on an RK3576");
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
  if (d.signed_weights &&
      (d.fp16 || d.weight.zero_point != 0x80 || !d.weight_zero_points.empty() || d.deconv ||
       d.in_c == 1 || d.pixels.enabled || d.packed_input))
    fail("signed_weights: an int8/int4 convolution with zero point 128, no per-channel zero points, deconv or pixel input");
  if (d.weight_row_stride &&
      (d.depthwise || d.deconv || d.kernel_h != 1 || d.kernel_w != 1 || d.pixels.enabled ||
       d.packed_input || d.in_c == 1 || d.weight_row_stride < size_t(d.in_c)))
    fail("weight_row_stride: a 1x1 non-depthwise convolution with stride >= in_c");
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

  if (p.rk3576 && d.fp16 && d.packed_input) {
    // (a reduction writes a whole atom a pixel there, DpuOp: a feature input of one channel)
    p.pix = false;
    p.pk = false;
    p.pix_channels = 0;
    p.pix_stride = 0;
    p.d.packed_input = false;
  }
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
    // (RK3576, fp16: only to whole atoms, as the vendor runtime packs 24 and 52 channels)
    if (p.rk3576 && n.fp16) p.in_c_aligned = alignUp(unsigned(n.in_c), p.fa());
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
  p.kernels = n.depthwise ? 1 : alignUp(unsigned(n.out_c), p.kernelUnit());
  if (p.rkPadRows())
    p.pkIn = std::make_unique<Buffer>(p.dev, size_t(p.user.in_h) * p.fcPitchBytes(), Buffer::kCacheable, p.core_mask);

  if (d.max_pool.enabled) {
    const FusedMaxPool& m = d.max_pool;
    if (m.kernel < 1 || m.kernel > 8 || m.stride < 1 || m.stride > 8) fail("fused pool: kernel / stride 1..8");
    if (m.pad_top < 0 || m.pad_left < 0 || m.pad_bottom < 0 || m.pad_right < 0 || m.pad_top >= m.kernel ||
        m.pad_left >= m.kernel || m.pad_bottom >= m.kernel || m.pad_right >= m.kernel)
      fail("fused pool: padding must be 0 .. kernel - 1");
    if (p.poolH() <= 0 || p.poolW() <= 0) fail("fused pool: kernel larger than the padded output");
    if (unsigned(p.poolW()) > detail::maxPoolTaskWidth(unsigned(m.kernel), unsigned(m.stride)))
      fail("fused pool: too wide for one pooling task");
    if (m.stride > m.kernel) fail("fused pool: a stride at most as large as the kernel (Pool2d)");
    // The pool is an operator of its own where the pooling unit does not take
    // the output stage's data right (measured): after a depthwise convolution
    // (wrong values on an RK3588; no end or wrong values on an RK3576), after
    // an addend with a lookup table (wrong values; no end), and on an RK3576
    // with an odd number of 16-channel surfaces (no end).
    if (d.depthwise) fail("fused pool: not after a depthwise convolution");
    if (d.add && d.activation != Activation::kNone && d.activation != Activation::kRelu)
      fail("fused pool: not after an addend with a lookup-table activation");
    if (p.rk3576 && divUp(unsigned(n.out_c), 16u) % 2 != 0)
      fail("fused pool: on an RK3576 after an even number of 16-channel groups only");
  }
  if (p.rk3576 && p.ringed() && p.needsHalfGroups()) p.rk_half = true;
  if (p.rk_half && d.float_output)
    fail("float_output on an RK3576: at most 6144 input channels (its kernels go 32 at a time): split the layer");
  if (p.rk3576 && p.ringed() && !cbuf::groupFits(p.ringWeights(), std::min(p.kernels, p.wa())))
    fail("RK3576: the weights of " + std::to_string(std::min(p.kernels, p.wa())) + " kernels need more than the 192 KB of convolution buffer there are: split the layer by its input channels into two and add their outputs");
  p.foldRow();
  p.splitTasks();
  p.cutForBuffer();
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
  p.computeBiases(weights, bias, shared);
  p.computeRequant();
  p.writeBiases();
  if (p.rk3576 && p.lutFn() != 0) {
    p.lut_bn = detail::constAlloc(p.dev, 256, p.core_mask);
    uint8_t* b = p.lut_bn->as<uint8_t>();
    std::memset(b, 0, 256);
    uint32_t* w = reinterpret_cast<uint32_t*>(b);
    if (p.d.fp16) {
      const detail::LutSpec& L = detail::lutSpec(p.lutFn());
      const uint16_t h = toHalf(float(1.0 / L.in_step));
      std::memcpy(b + 0x20, &h, 2);
    } else {
      w[32 / 4] = p.rq.bn_mul;
      const uint32_t sh = p.rq.bn_shift & 0xffu;
      w[48 / 4] = (sh << 8) | sh;
    }
    p.lut_bn->syncToDevice();
  }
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
  p.preparePkIn();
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
  p_->preparePkIn();
  p_->submit();
}
bool Conv2d::needsPrepare() const { return p_->rkPadRows(); }
void Conv2d::prepare() { p_->preparePkIn(); }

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

// SPDX-License-Identifier: Apache-2.0
//
// Open-NPU layer probe: max pooling on the PPU, the DPU-only Add and
// Upsample, convolutions with the max pool fused into their task (the pool
// takes the DPU's output on the fly), and layers chained in one Program with every tensor left in NPU memory,
// each checked byte for byte against a CPU reference of the arithmetic the
// layers are programmed with.
// Exit status 0 = everything matched.
//
//   npu_layer_probe [--core N] [--iters N]     (--core 3: every layer split across all three cores)
//
// The chain is a small ResNet: a 7x7 stride-2 first layer that reads RGB
// pixels, a 3x3 stride-2 max pool, a basic block (conv + ReLU, conv + the
// block's input + ReLU) and a downsampling block whose 1x1 stride-2 shortcut
// carries the addition, the way the vendor runtime fuses it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/eltwise.h"
#include "rcdl/npu/pool.h"
#include "rcdl/npu/program.h"

using namespace rcdl::npu;

namespace {

uint8_t clampQ(int64_t v) { return uint8_t(std::min<int64_t>(127, std::max<int64_t>(-128, v)) + 128); }

int64_t shiftRound(int64_t v, unsigned s) { return s ? (v + (int64_t(1) << (s - 1))) >> s : v; }
int64_t shiftEven(int64_t v, unsigned s) {
  if (!s) return v;
  int64_t q = v >> s;
  const int64_t rem = v - (q << s), half = int64_t(1) << (s - 1);
  if (rem > half || (rem == half && (q & 1))) ++q;
  return q;
}

// ---------------------------------------------------------------- pooling --

struct PoolCase {
  const char* name;
  int h, w, c, k, s, pad;
};

const PoolCase kPools[] = {
    {"resnet_maxpool", 112, 112, 64, 3, 2, 1},
    {"k2_s2", 56, 56, 64, 2, 2, 0},
    {"k3_s1_p1_c40", 20, 20, 40, 3, 1, 1},
    {"k3_s2_p1_nonsquare", 30, 44, 32, 3, 2, 1},
    {"k3_s2_odd", 15, 15, 16, 3, 2, 1},
    {"sppf_k5_c128", 20, 20, 128, 5, 1, 2},
    {"k5_c16_w20", 20, 20, 16, 5, 1, 2},
    {"k5_c128_w12", 20, 12, 128, 5, 1, 2},
    {"k5_c16_w12", 20, 12, 16, 5, 1, 2},
    {"k3_c128_w20", 20, 20, 128, 3, 1, 1},
    {"k5_p0_c16", 20, 20, 16, 5, 1, 0},
    {"k4_p1_c16", 20, 20, 16, 4, 1, 1},
    {"k5p2_w13", 8, 13, 16, 5, 1, 2},
    {"k5p2_w14", 8, 14, 16, 5, 1, 2},
    {"k5p2_w15", 8, 15, 16, 5, 1, 2},
    {"k5p2_w16", 8, 16, 16, 5, 1, 2},
    {"k5p2_w17", 8, 17, 16, 5, 1, 2},
    {"k5p2_w18", 8, 18, 16, 5, 1, 2},
    {"k5p1_w20", 8, 20, 16, 5, 1, 1},
    {"k5p2_w40", 8, 40, 16, 5, 1, 2},
    {"k5p2_s2_w40", 8, 40, 16, 5, 2, 2},
    {"k3p1_w200", 8, 200, 16, 3, 1, 1},
    {"k7p3_w12", 8, 12, 16, 7, 1, 3},
};

std::vector<uint8_t> refPool(const Pool2dDesc& d, const std::vector<uint8_t>& in, bool pad_counts) {
  const int OH = d.outH(), OW = d.outW(), C = d.channels;
  std::vector<uint8_t> out(size_t(OH) * OW * C);
  for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox)
      for (int c = 0; c < C; ++c) {
        int m = -1;
        for (int ky = 0; ky < d.kernel_h; ++ky)
          for (int kx = 0; kx < d.kernel_w; ++kx) {
            const int y = oy * d.stride - d.pad_top + ky, x = ox * d.stride - d.pad_left + kx;
            if (y < 0 || y >= d.in_h || x < 0 || x >= d.in_w) {
              if (pad_counts) m = std::max(m, 128);  // the register's 0, in the signed domain
              continue;
            }
            m = std::max(m, int(in[(size_t(y) * d.in_w + x) * C + c]));
          }
        out[(size_t(oy) * OW + ox) * C + c] = uint8_t(m);
      }
  return out;
}

bool runPool(const Device& dev, const PoolCase& pc, int core, int iters) {
  Pool2dDesc d;
  d.in_h = pc.h;
  d.in_w = pc.w;
  d.channels = pc.c;
  d.kernel_h = d.kernel_w = pc.k;
  d.stride = pc.s;
  d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = pc.pad;
  d.quant = {0.05f, 0};
  std::mt19937 rng(pc.h * 31 + pc.c);
  std::vector<uint8_t> in(size_t(pc.h) * pc.w * pc.c);
  // Mostly small values, as after a ReLU: windows on the border that hold
  // only values below the padding register's 0 show how padding counts.
  for (auto& v : in) v = uint8_t(rng() % 160);
  Pool2d pool(dev, d, core);
  std::vector<uint8_t> out(size_t(d.outH()) * d.outW() * pc.c), out2(out.size());
  pool.run(in.data(), out.data());
  pool.run(in.data(), out2.data());
  const auto ignore = refPool(d, in, false), counts = refPool(d, in, true);
  size_t mis_ignore = 0, mis_counts = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    mis_ignore += out[i] != ignore[i];
    mis_counts += out[i] != counts[i];
  }
  double us = 0;
  for (int i = 0; i < iters; ++i) {
    pool.run();
    us += pool.lastNpuUs();
  }
  const bool pass = mis_ignore == 0 && out == out2;
  std::printf("pool %-20s %3dx%-3d c%-3d k%d s%d p%d -> %dx%d  padding ignored: %zu differ, padding as 0: "
              "%zu differ  %s%s",
              pc.name, pc.h, pc.w, pc.c, pc.k, pc.s, pc.pad, d.outH(), d.outW(), mis_ignore, mis_counts,
              out == out2 ? "" : "NONDETERMINISTIC ", pass ? "PASS" : "FAIL");
  if (iters) std::printf("  npu %.0f us", us / iters);
  std::printf("\n");
  return pass;
}

// ------------------------------------------------------------------ chain --

/// A convolution with its weights, as the reference needs them.
struct Layer {
  Conv2dDesc d;
  std::vector<uint8_t> w;
  std::vector<int32_t> b;
  bool rk3576 = false;
  std::unique_ptr<Conv2d> conv;
};

int wzpOf(const Conv2dDesc& d, int oc) {
  return d.weight_zero_points.empty() ? d.weight.zero_point : d.weight_zero_points[oc];
}

/// Raw accumulators sum((x - x_zp) * (w - w_zp)) + bias, NHWC.
/// With `pc` (a pixel-input layer's converter), horizontal padding is the
/// converted padded raw pixel the hardware reads at 0x1070 (the round(mean)
/// image value), which can land one step off the zero point; vertical padding
/// is the signed zero-point byte.
std::vector<int64_t> accumulate(const Conv2dDesc& d, const std::vector<uint8_t>& x,
                                const std::vector<uint8_t>& w, const std::vector<int32_t>& b,
                                const PixelConvert* pc = nullptr) {
  const int OH = d.outH(), OW = d.outW(), OC = d.out_c, C = d.in_c, K = d.kernel_h;
  std::vector<int> hpad;
  if (pc && d.pixels.enabled) {
    hpad.resize(size_t(C));
    for (int c = 0; c < C; ++c) {
      const int raw = std::min(255, std::max(0, int(std::floor(double(d.pixels.mean[c]) + 0.5))));
      hpad[size_t(c)] = clampQ(shiftRound(int64_t(raw) * int64_t(pc->scale[c]), pc->shift[c]) + pc->offset[c]);
    }
  }
  std::vector<int64_t> acc(size_t(OH) * OW * OC);
  for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox)
      for (int oc = 0; oc < OC; ++oc) {
        const int wzp = wzpOf(d, oc);
        int64_t s = b[oc];
        for (int ky = 0; ky < K; ++ky) {
          const int iy = oy * d.stride - d.pad_top + ky;
          if (iy < 0 || iy >= d.in_h) continue;  // vertical pad: signed zero-point byte
          for (int kx = 0; kx < K; ++kx) {
            const int ix = ox * d.stride - d.pad_left + kx;
            const bool xpad = ix < 0 || ix >= d.in_w;
            if (xpad && hpad.empty()) continue;
            const uint8_t* px = xpad ? nullptr : &x[(size_t(iy) * d.in_w + ix) * C];
            const uint8_t* wk = &w[((size_t(oc) * K + ky) * K + kx) * C];
            for (int ic = 0; ic < C; ++ic) {
              const int xv = px ? px[ic] : hpad[size_t(ic)];
              s += int64_t(xv - d.input.zero_point) * (wk[ic] - wzp);
            }
          }
        }
        acc[(size_t(oy) * OW + ox) * OC + oc] = s;
      }
  return acc;
}

/// The layer's output from its accumulators, in the hardware's arithmetic.
std::vector<uint8_t> finish(const Layer& L, const std::vector<int64_t>& acc, const std::vector<uint8_t>* addend) {
  const Requant& rq = L.conv->requant();
  const int OC = L.d.out_c;
  std::vector<uint8_t> out(acc.size());
  for (size_t i = 0; i < acc.size(); ++i) {
    int64_t v = acc[i] >> rq.truncate;
    if (L.rk3576 && rq.lift_out != 0) {
      // RK3576 output stage: the per-channel BS stage lifts the accumulator
      // (scaled by the channel's multiplier), the output converter clamps the
      // requantized value at 0, then the lowered offset is added.
      const size_t oc = i % size_t(OC);
      int64_t lift_acc = rq.lift_acc;
      if (!rq.lift_acc_ch.empty()) lift_acc = rq.lift_acc_ch[oc];
      v += lift_acc;
      if (!rq.mul.empty()) v = shiftRound(v * int64_t(rq.mul[oc]), rq.bs_shift);
      int64_t q = shiftRound(v * int64_t(rq.scale), rq.shift);
      if (q < 0) q = 0;
      if (L.d.relu && q < rq.lift_out) q = rq.lift_out;
      out[i] = clampQ(q + rq.offset - rq.lift_out);
      continue;
    }
    if (!rq.mul.empty()) v = shiftRound(v * int64_t(rq.mul[i % OC]), 14);
    if (addend)
      v += shiftEven((int64_t((*addend)[i]) - 128 + rq.add_offset) * int64_t(rq.add_scale), rq.add_shift);
    if (L.d.relu) v = std::max<int64_t>(v, 0);
    out[i] = clampQ(shiftRound(v * int64_t(rq.scale), rq.shift) + rq.offset);
  }
  return out;
}

/// Per-channel symmetric int8 weights (what ONNX QDQ export produces), and
/// an output scale that keeps most values inside the uint8 range.
void makeLayer(const Device& dev, Layer& L, std::mt19937& rng, const std::vector<uint8_t>& x_q, int core) {
  Conv2dDesc& d = L.d;
  const size_t n = size_t(d.out_c) * d.kernel_h * d.kernel_w * d.in_c;
  L.w.resize(n);
  std::uniform_int_distribution<int> wd(128 - 50, 128 + 50);
  for (auto& v : L.w) v = uint8_t(wd(rng));
  d.weight = {0.01f, 128};
  d.weight_scales.resize(d.out_c);
  std::uniform_real_distribution<float> sd(0.5f, 1.5f);
  for (auto& v : d.weight_scales) v = 0.01f * sd(rng);
  std::vector<int32_t> zero(d.out_c, 0);
  // Accumulator spread, in real units, with the mean channel scale.
  const auto acc = accumulate(d, x_q, L.w, zero);
  double sq = 0;
  for (int64_t a : acc) sq += double(a) * double(a);
  const double sigma = std::sqrt(sq / double(acc.size())) * d.input.scale * 0.01;
  L.b.resize(d.out_c);
  std::uniform_int_distribution<int> bd(-int(sigma / (d.input.scale * 0.01)), int(sigma / (d.input.scale * 0.01)));
  for (auto& v : L.b) v = bd(rng);
  // ReLU outputs use the whole range from 0 up; the others are centred. A
  // sum spans the addend's range as well.
  double spread = sigma;
  if (d.add) spread = std::sqrt(sigma * sigma + std::pow(80.0 * d.addend.scale, 2));
  d.output = d.relu ? rcdl::npu::QuantParam{float(3.0 * spread / 255.0), 0}
                    : rcdl::npu::QuantParam{float(3.0 * spread / 127.0), 128};
  L.rk3576 = dev.isRk3576();
  L.conv = std::make_unique<Conv2d>(dev, d, L.w.data(), L.b.data(), core);
}

// ------------------------------------------------------- add / upsample --

struct AddCase {
  const char* name;
  int h, w, c;
  float sa, sb, so;
  int za, zb, zo;
  bool relu;
  bool max = false;  // max(a, b) instead of a + b (AddDesc::max)
  bool mul = false;  // a * b (AddDesc::mul, int8)
};

const AddCase kAdds[] = {
    {"c2f_residual", 40, 40, 16, 0.05f, 0.08f, 0.1f, 4, 2, 4, false},
    {"relu_c64", 20, 20, 64, 0.03f, 0.02f, 0.04f, 128, 120, 0, true},
    {"big_c16", 160, 160, 16, 0.07f, 0.05f, 0.09f, 10, 3, 8, false},
    {"ratio_100", 16, 24, 32, 0.002f, 0.2f, 0.2f, 128, 128, 128, false},
    // max(a, b): a channel maximum's tree (PP-LiteSeg's fusion blocks)
    {"max_c64", 20, 20, 64, 0.03f, 0.02f, 0.04f, 128, 120, 100, false, true},
    {"max_same_q", 16, 16, 16, 0.05f, 0.05f, 0.05f, 110, 110, 110, false, true},
    // a * b: a fusion block's x * attention
    {"mul_c64", 20, 20, 64, 0.03f, 1.0f / 255, 0.02f, 128, 0, 120, false, false, true},
    {"mul_c16_wide", 64, 64, 16, 0.05f, 0.04f, 0.1f, 100, 140, 128, false, false, true},
};

bool runAdd(const Device& dev, const AddCase& ac, int core, int iters) {
  AddDesc d;
  d.h = ac.h;
  d.w = ac.w;
  d.c = ac.c;
  d.a = {ac.sa, ac.za};
  d.b = {ac.sb, ac.zb};
  d.output = {ac.so, ac.zo};
  d.relu = ac.relu;
  d.max = ac.max;
  d.mul = ac.mul;
  Add add(dev, d, core);
  const AddRequant& rq = add.requant();
  std::mt19937 rng(ac.h + ac.c);
  const size_t n = size_t(ac.h) * ac.w * ac.c;
  std::vector<uint8_t> a(n), b(n), out(n);
  for (auto& v : a) v = uint8_t(rng() & 0xff);
  for (auto& v : b) v = uint8_t(rng() & 0xff);
  add.run(a.data(), b.data(), out.data());
  // a: half up; b: floor, half up, half to even.
  size_t mis[3] = {0, 0, 0}, worst = 0;
  for (size_t i = 0; i < n; ++i) {
    const int64_t va = shiftRound((int64_t(a[i]) - 128 + rq.a_offset) * int64_t(rq.a_mul), rq.a_shift);
    const int64_t pb = (int64_t(b[i]) - 128 + rq.b_offset) * int64_t(rq.b_mul);
    const int64_t vbs[3] = {pb >> rq.b_shift, shiftRound(pb, rq.b_shift), shiftEven(pb, rq.b_shift)};
    for (int k = 0; k < 3; ++k) {
      int64_t v = ac.mul ? va * vbs[k] : ac.max ? std::max(va, vbs[k]) : va + vbs[k];
      if (ac.relu) v = std::max<int64_t>(v, 0);
      mis[k] += out[i] != clampQ(shiftEven(v * int64_t(rq.scale), rq.shift) + rq.offset);  // OUT_CVT: half to even
    }
    const double ya = (double(a[i]) - ac.za) * ac.sa, yb = (double(b[i]) - ac.zb) * ac.sb;
    double y = ac.mul ? ya * yb : ac.max ? std::max(ya, yb) : ya + yb;
    if (ac.relu) y = std::max(y, 0.0);
    const uint8_t fr = clampQ(std::llround(y / ac.so) + ac.zo - 128);
    worst = std::max<size_t>(worst, size_t(std::abs(int(out[i]) - int(fr))));
  }
  double us = 0;
  for (int i = 0; i < iters; ++i) {
    add.run();
    us += add.lastNpuUs();
  }
  const bool pass = (mis[0] == 0 || mis[1] == 0 || mis[2] == 0) && worst <= 1;
  std::printf("add %-14s %3dx%-3d c%-3d  b floor %zu, half up %zu, half even %zu / %zu differ  |npu-float|<=%zu  %s",
              ac.name, ac.h, ac.w, ac.c, mis[0], mis[1], mis[2], n, worst, pass ? "PASS" : "FAIL");
  if (iters) std::printf("  npu %.0f us", us / iters);
  std::printf("\n");
  return pass;
}

struct UpCase {
  const char* name;
  int h, w, c;
};

const UpCase kUps[] = {
    {"yolo_20_256", 20, 20, 256},
    {"nonsquare_16", 6, 10, 16},
    {"c40_15", 15, 15, 40},
};

bool runUp(const Device& dev, const UpCase& uc, int core, int iters) {
  UpsampleDesc d;
  d.h = uc.h;
  d.w = uc.w;
  d.c = uc.c;
  Upsample up(dev, d, core);
  std::mt19937 rng(uc.h * 3 + uc.c);
  std::vector<uint8_t> in(size_t(uc.h) * uc.w * uc.c), out(size_t(4) * in.size());
  for (auto& v : in) v = uint8_t(rng() & 0xff);
  up.run(in.data(), out.data());
  size_t mis = 0;
  for (int y = 0; y < 2 * uc.h; ++y)
    for (int x = 0; x < 2 * uc.w; ++x)
      for (int c = 0; c < uc.c; ++c)
        mis += out[(size_t(y) * 2 * uc.w + x) * uc.c + c] != in[(size_t(y / 2) * uc.w + x / 2) * uc.c + c];
  double us = 0;
  for (int i = 0; i < iters; ++i) {
    up.run();
    us += up.lastNpuUs();
  }
  std::printf("upsample %-12s %3dx%-3d c%-3d -> %dx%d  %zu / %zu differ  %s", uc.name, uc.h, uc.w, uc.c, 2 * uc.h,
              2 * uc.w, mis, out.size(), mis ? "FAIL" : "PASS");
  if (iters) std::printf("  npu %.0f us", us / iters);
  std::printf("\n");
  return mis == 0;
}

// A convolution with its max pool fused into the same task: the pool reads
// the DPU's output on the fly.
struct FuseCase {
  const char* name;
  int h, w, c, oc, k, pad, pk, ps, pp;
};

const FuseCase kFuses[] = {
    {"s2d_stem+maxpool", 113, 113, 12, 64, 4, 1, 3, 2, 1},
    {"3x3_relu+pool2", 32, 32, 16, 32, 3, 1, 2, 2, 0},
    {"3x3+pool3s2_odd", 30, 30, 32, 64, 3, 1, 3, 2, 1},
};

bool runFused(const Device& dev, const FuseCase& fc, int core, int iters) {
  std::mt19937 rng(fc.h * 7 + fc.oc);
  Layer L;
  Conv2dDesc& d = L.d;
  d.in_h = fc.h;
  d.in_w = fc.w;
  d.in_c = fc.c;
  d.out_c = fc.oc;
  d.kernel_h = d.kernel_w = fc.k;
  d.stride = 1;
  d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = fc.pad;
  d.input = {0.03f, 110};
  d.relu = true;
  std::vector<uint8_t> x(size_t(fc.h) * fc.w * fc.c);
  for (auto& v : x) v = uint8_t(rng() & 0xff);
  // The reference layer without the pool, then the pool on its output.
  makeLayer(dev, L, rng, x, core);
  const auto r_conv = finish(L, accumulate(d, x, L.w, L.b), nullptr);
  Pool2dDesc pd;
  pd.in_h = d.outH();
  pd.in_w = d.outW();
  pd.channels = d.out_c;
  pd.kernel_h = pd.kernel_w = fc.pk;
  pd.stride = fc.ps;
  pd.pad_top = pd.pad_bottom = pd.pad_left = pd.pad_right = fc.pp;
  const auto ref = refPool(pd, r_conv, false);

  Conv2dDesc fd = d;
  fd.max_pool.enabled = true;
  fd.max_pool.kernel = fc.pk;
  fd.max_pool.stride = fc.ps;
  fd.max_pool.pad_top = fd.max_pool.pad_bottom = fd.max_pool.pad_left = fd.max_pool.pad_right = fc.pp;
  Conv2d fused(dev, fd, L.w.data(), L.b.data(), core);
  std::vector<uint8_t> out(ref.size()), out2(ref.size());
  fused.run(x.data(), out.data());
  fused.run(x.data(), out2.data());
  size_t mis = 0;
  for (size_t i = 0; i < out.size(); ++i) mis += out[i] != ref[i];
  // Again as the second task of a submission, after an unrelated
  // convolution: the PC then fetches the fused task's odd-length list
  // itself, by the amount the previous task's tail gives.
  size_t mis_chained = 0;
  {
    Program after(dev, core);
    after.append(L.conv->commands());
    after.append(fused.commands());
    after.run();
    fused.rawOutput().syncFromDevice();
    std::vector<uint8_t> o3(ref.size());
    fused.readOutput(o3.data());
    for (size_t i = 0; i < o3.size(); ++i) mis_chained += o3[i] != ref[i];
  }
  double us_f = 0, us_s = 0;
  if (iters) {
    // Against the same two layers run back to back, the pool reading memory.
    Pool2d pool(dev, pd, core);
    auto t = std::make_unique<Buffer>(dev, L.conv->outputBytes(), Buffer::kCacheable, coreMaskOf(core, dev));
    t->syncToDevice();
    L.conv->bindOutput(t.get());
    pool.bindInput(t.get());
    Program two(dev, core);
    two.append(L.conv->commands());
    two.append(pool.commands());
    for (int i = 0; i < iters; ++i) {
      fused.run();
      us_f += fused.lastNpuUs();
      two.run();
      us_s += two.lastNpuUs();
    }
  }
  const bool pass = mis == 0 && mis_chained == 0 && out == out2;
  std::printf("fused %-18s %3dx%-3d c%-3d->%-3d k%d + pool k%d s%d p%d -> %dx%d  %zu / %zu differ, %zu as a "
              "second task  %s%s",
              fc.name, fc.h, fc.w, fc.c, fc.oc, fc.k, fc.pk, fc.ps, fc.pp, fused.outputHeight(), fused.outputWidth(),
              mis, out.size(), mis_chained, out == out2 ? "" : "NONDETERMINISTIC ", pass ? "PASS" : "FAIL");
  if (iters) std::printf("  npu fused %.0f us, conv + pool %.0f us", us_f / iters, us_s / iters);
  std::printf("\n");
  return pass;
}

// A lookup-table layer after a layer without one: the table load lands in
// the middle of the submission. The chained result must equal the layer
// run on its own.
bool runLutChain(const Device& dev, int core) {
  // Chains of layers whose activations need different tables (or none):
  // every table load but the first lands in the middle of the submission.
  // Each layer's chained output must equal the layer run on its own.
  struct Spec {
    int h, c, oc, act;  // act: 0 none, 2 sigmoid, 3 SiLU
  };
  const std::vector<std::pair<const char*, std::vector<Spec>>> chains = {
      {"none -> SiLU", {{32, 16, 32, 0}, {32, 32, 32, 3}}},
      {"none -> SiLU (row tasks)", {{96, 16, 32, 0}, {96, 32, 64, 3}}},
      {"SiLU -> sigmoid", {{32, 16, 32, 3}, {32, 32, 80, 2}}},
      {"SiLU -> sigmoid -> SiLU", {{32, 16, 32, 3}, {32, 32, 32, 2}, {32, 32, 32, 3}}},
      {"SiLU rows -> sigmoid -> SiLU rows", {{96, 16, 32, 3}, {96, 32, 32, 2}, {96, 32, 64, 3}}},
  };
  std::mt19937 rng(77);
  bool pass = true;
  for (const auto& [name, specs] : chains) {
    std::vector<std::unique_ptr<Layer>> ls;
    std::vector<std::vector<uint8_t>> alone;
    std::vector<uint8_t> x(size_t(specs[0].h) * specs[0].h * specs[0].c);
    for (auto& v : x) v = uint8_t(rng() & 0xff);
    std::vector<uint8_t> cur = x;
    QuantParam q = {0.03f, 110};
    for (const Spec& sp : specs) {
      auto L = std::make_unique<Layer>();
      L->d.in_h = L->d.in_w = sp.h;
      L->d.in_c = sp.c;
      L->d.out_c = sp.oc;
      L->d.pad_top = L->d.pad_bottom = L->d.pad_left = L->d.pad_right = 1;
      L->d.input = q;
      makeLayer(dev, *L, rng, cur, core);
      Conv2dDesc d = L->d;
      d.activation = sp.act == 3 ? Activation::kSilu : sp.act == 2 ? Activation::kSigmoid : Activation::kNone;
      if (sp.act == 2) d.output = {1.0f / 255.0f, 0};
      L->d = d;
      L->conv = std::make_unique<Conv2d>(dev, d, L->w.data(), L->b.data(), core);
      std::vector<uint8_t> out(size_t(sp.h) * sp.h * sp.oc);
      L->conv->run(cur.data(), out.data());
      alone.push_back(out);
      cur = out;
      q = d.output;
      ls.push_back(std::move(L));
    }
    std::vector<std::unique_ptr<Buffer>> ts;
    std::vector<uint8_t> scratch(size_t(specs[0].h) * specs[0].h * specs[0].oc);
    ls[0]->conv->run(x.data(), scratch.data());  // leaves x in the first layer's own input buffer
    Program prog(dev, core);
    for (size_t i = 0; i < ls.size(); ++i) {
      ts.push_back(std::make_unique<Buffer>(dev, ls[i]->conv->outputBytes(), Buffer::kCacheable, coreMaskOf(core, dev)));
      ts.back()->syncToDevice();
      if (i) ls[i]->conv->bindInput(ts[i - 1].get());
      ls[i]->conv->bindOutput(ts[i].get());
      prog.append(ls[i]->conv->commands());
    }
    prog.run();
    size_t mis = 0, total = 0;
    std::string per;
    for (size_t i = 0; i < ls.size(); ++i) {
      ts[i]->syncFromDevice();
      std::vector<uint8_t> got(alone[i].size());
      ls[i]->conv->readOutput(got.data());
      size_t m = 0;
      for (size_t k = 0; k < got.size(); ++k) m += got[k] != alone[i][k];
      mis += m;
      total += got.size();
      per += " " + std::to_string(m);
    }
    std::printf("lut chain %-34s %2d tasks: differ from each layer alone:%s  %s\n", name, prog.taskCount(),
                per.c_str(), mis ? "FAIL" : "PASS");
    pass &= mis == 0;
  }
  return pass;
}

// The cores' barrier (TaskCommands::share) that lets a whole network run as
// one job of the three cores. `seq` gives each core's
// tasks, cores separated by '|': A = a 40x40x64 3x3 convolution (one task),
// B = a tiny convolution, C = a 1x1 convolution reading A's output (checked
// against the CPU); a trailing 's' sets the bit. With `must` the reads must
// all be exact; otherwise the line only reports (a control without a
// barrier, whose reads are expected to come too early). A marked task
// shares its weights (kShareWeights): every core's marked tasks here are of
// the same convolution, as sharing needs.
bool runBarrier(const Device& dev, const std::string& seq, bool must) {
  std::mt19937 rng(5);
  Layer A, C, Bl;
  A.d.in_h = A.d.in_w = 40;
  A.d.in_c = 64;
  A.d.out_c = 64;
  A.d.pad_top = A.d.pad_bottom = A.d.pad_left = A.d.pad_right = 1;
  A.d.input = {0.03f, 110};
  std::vector<uint8_t> x(size_t(40) * 40 * 64);
  for (auto& v : x) v = uint8_t(rng() & 0xff);
  makeLayer(dev, A, rng, x, 0);
  const auto r_a = finish(A, accumulate(A.d, x, A.w, A.b), nullptr);
  C.d.in_h = C.d.in_w = 40;
  C.d.in_c = 64;
  C.d.out_c = 64;
  C.d.kernel_h = C.d.kernel_w = 1;
  C.d.input = A.d.output;
  makeLayer(dev, C, rng, r_a, 0);
  const auto r_c = finish(C, accumulate(C.d, r_a, C.w, C.b), nullptr);
  Bl.d.in_h = 1;
  Bl.d.in_w = 1;
  Bl.d.in_c = 16;
  Bl.d.out_c = 32;
  Bl.d.kernel_h = Bl.d.kernel_w = 1;
  Bl.d.input = {0.03f, 110};
  std::vector<uint8_t> xb(16, 100);
  makeLayer(dev, Bl, rng, xb, 0);
  auto t_a = std::make_unique<Buffer>(dev, A.conv->outputBytes(), Buffer::kCacheable, 7);
  auto t_c = std::make_unique<Buffer>(dev, C.conv->outputBytes(), Buffer::kCacheable, 7);
  std::vector<uint8_t> scratch(r_a.size());
  A.conv->run(x.data(), scratch.data());  // x into A's own input buffer
  A.conv->bindOutput(t_a.get());
  C.conv->bindInput(t_a.get());
  C.conv->bindOutput(t_c.get());
  // C split across the cores (bands c0, c1, c2: weights shared), reading t_a.
  auto C3 = std::make_unique<Conv2d>(dev, C.d, C.w.data(), C.b.data(), kAllCores);
  auto t_c3 = std::make_unique<Buffer>(dev, C3->outputBytes(), Buffer::kCacheable, 7);
  C3->bindInput(t_a.get());
  C3->bindOutput(t_c3.get());
  bool has_c3 = false;
  std::vector<TaskCommands> step;
  bool has_c = false;
  int core = 0;
  std::string tok;
  auto flush = [&]() {
    if (tok.empty()) return;
    std::vector<TaskCommands> ts;
    if (tok[0] == 'c') {  // band n of C split across the cores
      const int bnd = tok[1] - '0';
      for (auto& t : C3->commands())
        if (t.core == bnd) ts.push_back(t);
      has_c3 = true;
    } else {
      ts = tok[0] == 'A' ? A.conv->commands() : tok[0] == 'C' ? C.conv->commands() : Bl.conv->commands();
    }
    const bool sy = tok.back() == 's';
    if (tok[0] == 'C') has_c = true;
    for (auto& t : ts) {
      t.core = core;
      t.share = sy ? kShareWeights : kShareNone;
      step.push_back(t);
    }
    tok.clear();
  };
  for (char ch : seq) {
    if (ch == ',') flush();
    else if (ch == '|') {
      flush();
      ++core;
    } else tok += ch;
  }
  flush();
  // One step as one job, the bits exactly as given.
  const detail::Chain chain = detail::buildSteps(dev, {step});
  int bad = 0, ok = 0, bad3 = 0;
  std::string err;
  for (int run = 0; run < 5; ++run) {
    std::memset(t_a->data(), 0x11, t_a->size());
    std::memset(t_c->data(), 0x22, t_c->size());
    std::memset(t_c3->data(), 0x22, t_c3->size());
    t_a->syncToDevice();
    t_c->syncToDevice();
    t_c3->syncToDevice();
    try {
      detail::runChain(dev, chain, kAllCores);
    } catch (const std::exception& e) {
      err = e.what();
      break;
    }
    ++ok;
    if (has_c3) {
      t_c3->syncFromDevice();
      std::vector<uint8_t> got(r_c.size());
      C3->readOutput(got.data());
      size_t mis = 0;
      for (size_t i = 0; i < got.size(); ++i) mis += got[i] != r_c[i];
      bad3 += mis != 0;
    }
    if (has_c) {
      t_c->syncFromDevice();
      std::vector<uint8_t> got(r_c.size());
      C.conv->readOutput(got.data());
      size_t mis = 0;
      for (size_t i = 0; i < got.size(); ++i) mis += got[i] != r_c[i];
      bad += mis != 0;
    }
  }
  const bool pass = err.empty() && (!must || (bad == 0 && bad3 == 0));
  std::printf("barrier %-16s %s  %s\n", seq.c_str(),
              !err.empty() ? "HANG (timed out)"
                           : (std::to_string(has_c3 ? bad3 : bad) + " of " + std::to_string(ok) + " runs read A too early")
                                 .c_str(),
              must ? (pass ? "PASS" : "FAIL") : "(control, no barrier)");
  return pass;
}

// Weight sharing (TaskCommands::share): a convolution split by rows on all
// cores, cores 1 and 2 pointed at all-zero weights, must still be exact --
// their weights are the ones core 0 fetches.
bool runShare(const Device& dev) {
  std::mt19937 rng(9);
  Layer L;
  L.d.in_h = L.d.in_w = 40;
  L.d.in_c = 64;
  L.d.out_c = 64;
  L.d.pad_top = L.d.pad_bottom = L.d.pad_left = L.d.pad_right = 1;
  L.d.input = {0.03f, 110};
  std::vector<uint8_t> x(size_t(40) * 40 * 64);
  for (auto& v : x) v = uint8_t(rng() & 0xff);
  makeLayer(dev, L, rng, x, kAllCores);
  const auto ref = finish(L, accumulate(L.d, x, L.w, L.b), nullptr);
  std::vector<uint8_t> out(ref.size());
  L.conv->run(x.data(), out.data());  // also leaves x in its input buffer
  auto zero_w = std::make_unique<Buffer>(dev, 1 << 20, Buffer::kCacheable, 7);
  std::memset(zero_w->data(), 0, zero_w->size());  // int8 0 = uint8 128: zero weights (zero point 128)
  zero_w->syncToDevice();
  auto t_out = std::make_unique<Buffer>(dev, L.conv->outputBytes(), Buffer::kCacheable, 7);
  L.conv->bindOutput(t_out.get());
  auto cmds = L.conv->commands();
  for (auto& t : cmds) {
    for (uint64_t& w : t.words) {
      if ((w >> 48) == 0x0201 && (w & 0xffff) == 0x1110 && t.core != 0)
        w = (w & ~(uint64_t(0xffffffff) << 16)) | (uint64_t(zero_w->dmaAddr()) << 16);  // DCOMP_ADDR0
    }
    if (t.share != kShareWeights) throw rcdl::Error(-1, "the convolution's tasks do not share their weights");
  }
  const detail::Chain chain = detail::buildSteps(dev, {cmds});
  std::memset(t_out->data(), 0x33, t_out->size());
  t_out->syncToDevice();
  std::string err;
  try {
    detail::runChain(dev, chain, kAllCores);
  } catch (const std::exception& e) {
    err = e.what();
  }
  t_out->syncFromDevice();
  L.conv->readOutput(out.data());
  // Rows by core: the band split of 40 output rows.
  size_t mis[3] = {0, 0, 0};
  for (size_t i = 0; i < out.size(); ++i) {
    const int row = int(i / (40 * 64));
    const int core = row < 13 ? 0 : row < 26 ? 1 : 2;
    mis[core] += out[i] != ref[i];
  }
  const bool pass = err.empty() && mis[0] + mis[1] + mis[2] == 0;
  std::printf("share weights: cores 1 and 2 on zero weights, rows of core 0/1/2 wrong: %zu %zu %zu  %s%s\n", mis[0],
              mis[1], mis[2], err.empty() ? "" : "HANG ", pass ? "PASS" : "FAIL");
  return pass;
}

// Input sharing: a convolution split by output channels on all cores, cores 1
// and 2 pointed at a garbage input, must still be exact. (The hardware's
// mechanism: the runtime itself no longer shares the input of such a split,
// as about one job in 2600 then gets a group of channels wrong; see
// splitTasks() in src/npu/conv.cc. This case marks the tasks shared itself.)
bool runShareIn(const Device& dev) {
  std::mt19937 rng(10);
  Layer L;
  L.d.in_h = L.d.in_w = 14;
  L.d.in_c = 256;
  L.d.out_c = 256;
  L.d.pad_top = L.d.pad_bottom = L.d.pad_left = L.d.pad_right = 1;
  L.d.input = {0.03f, 110};
  std::vector<uint8_t> x(size_t(14) * 14 * 256);
  for (auto& v : x) v = uint8_t(rng() & 0xff);
  makeLayer(dev, L, rng, x, kAllCores);
  const auto ref = finish(L, accumulate(L.d, x, L.w, L.b), nullptr);
  std::vector<uint8_t> out(ref.size());
  L.conv->run(x.data(), out.data());
  auto zero_in = std::make_unique<Buffer>(dev, L.conv->inputBytes(), Buffer::kCacheable, 7);
  std::memset(zero_in->data(), 0x11, zero_in->size());
  zero_in->syncToDevice();
  auto t_out = std::make_unique<Buffer>(dev, L.conv->outputBytes(), Buffer::kCacheable, 7);
  L.conv->bindOutput(t_out.get());
  auto cmds = L.conv->commands();
  for (auto& t : cmds) {
    t.share = kShareInput;
    for (uint64_t& w : t.words)
      if ((w >> 48) == 0x0201 && (w & 0xffff) == 0x1070 && t.core != 0)
        w = (w & ~(uint64_t(0xffffffff) << 16)) | (uint64_t(zero_in->dmaAddr()) << 16);  // FEATURE_DATA_ADDR
  }
  const detail::Chain chain = detail::buildSteps(dev, {cmds});
  std::memset(t_out->data(), 0x33, t_out->size());
  t_out->syncToDevice();
  std::string err;
  try {
    detail::runChain(dev, chain, kAllCores);
  } catch (const std::exception& e) {
    err = e.what();
  }
  t_out->syncFromDevice();
  L.conv->readOutput(out.data());
  size_t mis[3] = {0, 0, 0};
  for (size_t i = 0; i < out.size(); ++i) {
    const int ch = int(i % 256);
    mis[ch < 64 ? 0 : ch < 160 ? 1 : 2] += out[i] != ref[i];
  }
  const bool pass = err.empty() && mis[0] + mis[1] + mis[2] == 0;
  std::printf("share input: cores 1 and 2 on a garbage input, channels of core 0/1/2 wrong: %zu %zu %zu  %s%s\n",
              mis[0], mis[1], mis[2], err.empty() ? "" : "HANG ", pass ? "PASS" : "FAIL");
  return pass;
}

bool runChain(const Device& dev, int core, int iters) {
  std::mt19937 rng(2024);
  const int H = 64, W = 64;
  // Image in, normalised by the NPU (ImageNet mean / std).
  std::vector<uint8_t> img(size_t(H) * W * 3);
  for (auto& v : img) v = uint8_t(rng() & 0xff);
  const float mean[3] = {123.675f, 116.28f, 103.53f}, stdv[3] = {58.395f, 57.12f, 57.375f};

  Layer stem;
  stem.d.in_h = H;
  stem.d.in_w = W;
  stem.d.in_c = 3;
  stem.d.out_c = 32;
  stem.d.kernel_h = stem.d.kernel_w = 7;
  stem.d.stride = 2;
  stem.d.pad_top = stem.d.pad_bottom = stem.d.pad_left = stem.d.pad_right = 3;
  stem.d.relu = true;
  stem.d.pixels.enabled = true;
  stem.d.pixels.channels = 3;
  for (int c = 0; c < 3; ++c) {
    stem.d.pixels.mean[c] = mean[c];
    stem.d.pixels.std[c] = stdv[c];
  }
  const float lo = -2.2f, hi = 2.7f;
  stem.d.input = {(hi - lo) / 255.f, int(std::lround(-lo / ((hi - lo) / 255.f)))};
  // What the NPU's input converter makes of the pixels (round half up).
  std::vector<uint8_t> img_q(img.size());
  {
    // A throwaway layer gives the programmed conversion.
    Conv2dDesc probe = stem.d;
    probe.weight_scales.clear();
    std::vector<uint8_t> w(size_t(probe.out_c) * 49 * 3, 128);
    Conv2d tmp(dev, probe, w.data(), nullptr, core);
    const PixelConvert& pc = tmp.pixelConvert();
    for (size_t i = 0; i < img.size(); ++i) {
      const int c = int(i % 3);
      img_q[i] = clampQ(shiftRound(int64_t(img[i]) * pc.scale[c], pc.shift[c]) + pc.offset[c]);
    }
  }
  makeLayer(dev, stem, rng, img_q, core);

  Pool2dDesc pd;
  pd.in_h = stem.d.outH();
  pd.in_w = stem.d.outW();
  pd.channels = stem.d.out_c;
  pd.kernel_h = pd.kernel_w = 3;
  pd.stride = 2;
  pd.pad_top = pd.pad_bottom = pd.pad_left = pd.pad_right = 1;
  pd.quant = stem.d.output;
  Pool2d pool(dev, pd, core);

  auto convDesc = [](int h, int w, int c, int oc, int k, int s, const QuantParam& in, bool relu) {
    Conv2dDesc d;
    d.in_h = h;
    d.in_w = w;
    d.in_c = c;
    d.out_c = oc;
    d.kernel_h = d.kernel_w = k;
    d.stride = s;
    d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = k / 2;
    d.input = in;
    d.relu = relu;
    return d;
  };

  // CPU reference, layer by layer, building each NPU layer as we go.
  const auto r_stem = finish(stem, accumulate(stem.d, img_q, stem.w, stem.b, &stem.conv->pixelConvert()), nullptr);
  const auto r_pool = refPool(pd, r_stem, false);
  const int h1 = pd.outH(), w1 = pd.outW(), c1 = pd.channels;

  Layer a1, a2;  // basic block: a2 adds the pool output
  a1.d = convDesc(h1, w1, c1, c1, 3, 1, pd.quant, true);
  makeLayer(dev, a1, rng, r_pool, core);
  const auto r_a1 = finish(a1, accumulate(a1.d, r_pool, a1.w, a1.b), nullptr);
  a2.d = convDesc(h1, w1, c1, c1, 3, 1, a1.d.output, true);
  a2.d.add = true;
  a2.d.addend = pd.quant;
  makeLayer(dev, a2, rng, r_a1, core);
  const auto r_a2 = finish(a2, accumulate(a2.d, r_a1, a2.w, a2.b), &r_pool);

  Layer b1, b2, sc;  // downsampling block: the 1x1 shortcut adds b2's output
  const int c2 = 2 * c1;
  b1.d = convDesc(h1, w1, c1, c2, 3, 2, a2.d.output, true);
  makeLayer(dev, b1, rng, r_a2, core);
  const auto r_b1 = finish(b1, accumulate(b1.d, r_a2, b1.w, b1.b), nullptr);
  b2.d = convDesc(b1.d.outH(), b1.d.outW(), c2, c2, 3, 1, b1.d.output, false);
  makeLayer(dev, b2, rng, r_b1, core);
  const auto r_b2 = finish(b2, accumulate(b2.d, r_b1, b2.w, b2.b), nullptr);
  sc.d = convDesc(h1, w1, c1, c2, 1, 2, a2.d.output, true);
  sc.d.pad_top = sc.d.pad_bottom = sc.d.pad_left = sc.d.pad_right = 0;
  sc.d.add = true;
  sc.d.addend = b2.d.output;
  makeLayer(dev, sc, rng, r_a2, core);
  const auto r_out = finish(sc, accumulate(sc.d, r_a2, sc.w, sc.b), &r_b2);

  // NPU tensors between the layers, and the bindings.
  auto tensor = [&](size_t bytes) {
    auto b = std::make_unique<Buffer>(dev, bytes, Buffer::kCacheable, coreMaskOf(core, dev));
    b->syncToDevice();
    return b;
  };
  auto t_img = tensor(img.size());
  auto t_stem = tensor(stem.conv->outputBytes());
  auto t_pool = tensor(pool.outputBytes());
  auto t_a1 = tensor(a1.conv->outputBytes());
  auto t_a2 = tensor(a2.conv->outputBytes());
  auto t_b1 = tensor(b1.conv->outputBytes());
  auto t_b2 = tensor(b2.conv->outputBytes());
  auto t_out = tensor(sc.conv->outputBytes());
  std::memcpy(t_img->data(), img.data(), img.size());
  t_img->syncToDevice();
  stem.conv->bindInput(t_img.get());
  stem.conv->bindOutput(t_stem.get());
  pool.bindInput(t_stem.get());
  pool.bindOutput(t_pool.get());
  a1.conv->bindInput(t_pool.get());
  a1.conv->bindOutput(t_a1.get());
  a2.conv->bindInput(t_a1.get());
  a2.conv->bindAddend(t_pool.get());
  a2.conv->bindOutput(t_a2.get());
  b1.conv->bindInput(t_a2.get());
  b1.conv->bindOutput(t_b1.get());
  b2.conv->bindInput(t_b1.get());
  b2.conv->bindOutput(t_b2.get());
  sc.conv->bindInput(t_a2.get());
  sc.conv->bindAddend(t_b2.get());
  sc.conv->bindOutput(t_out.get());

  Program prog(dev, core);
  prog.append(stem.conv->commands());
  prog.append(pool.commands());
  prog.append(a1.conv->commands());
  prog.append(a2.conv->commands());
  prog.append(b1.conv->commands());
  prog.append(b2.conv->commands());
  prog.append(sc.conv->commands());
  prog.compile();

  std::vector<uint8_t> out(r_out.size()), out2(out.size());
  prog.run();
  t_out->syncFromDevice();
  sc.conv->readOutput(out.data());
  prog.run();
  t_out->syncFromDevice();
  sc.conv->readOutput(out2.data());
  size_t mis = 0;
  for (size_t i = 0; i < out.size(); ++i) mis += out[i] != r_out[i];
  // Where it went wrong, layer by layer.
  struct Check {
    const char* name;
    const Buffer* t;
    int h, w, c;
    const std::vector<uint8_t>* ref;
    bool relu;
  };
  const Check checks[] = {
      {"stem", t_stem.get(), stem.d.outH(), stem.d.outW(), stem.d.out_c, &r_stem, true},
      {"maxpool", t_pool.get(), pd.outH(), pd.outW(), pd.channels, &r_pool, true},
      {"block1.conv1", t_a1.get(), a1.d.outH(), a1.d.outW(), a1.d.out_c, &r_a1, true},
      {"block1.conv2+add", t_a2.get(), a2.d.outH(), a2.d.outW(), a2.d.out_c, &r_a2, true},
      {"block2.conv1", t_b1.get(), b1.d.outH(), b1.d.outW(), b1.d.out_c, &r_b1, true},
      {"block2.conv2", t_b2.get(), b2.d.outH(), b2.d.outW(), b2.d.out_c, &r_b2, false},
      {"block2.shortcut+add", t_out.get(), sc.d.outH(), sc.d.outW(), sc.d.out_c, &r_out, true},
  };
  for (const Check& c : checks) {
    c.t->syncFromDevice();
    const int8_t* raw = c.t->as<const int8_t>();
    size_t bad = 0, sat = 0;
    for (int y = 0; y < c.h; ++y)
      for (int x = 0; x < c.w; ++x)
        for (int ch = 0; ch < c.c; ++ch) {
          const uint8_t v = uint8_t(int(raw[((size_t(ch / 16) * c.h + y) * c.w + x) * 16 + ch % 16]) + 0x80);
          const uint8_t r = (*c.ref)[(size_t(y) * c.w + x) * c.c + ch];
          bad += v != r;
          sat += r == 255 || (!c.relu && r == 0);  // a ReLU's zeros are not clipping
        }
    std::printf("  %-20s %3dx%-3d c%-3d  %zu / %zu differ  (clipped %.1f%%)\n", c.name, c.h, c.w, c.c, bad,
                size_t(c.h) * c.w * c.c, 100.0 * double(sat) / double(size_t(c.h) * c.w * c.c));
  }
  double us = 0;
  for (int i = 0; i < iters; ++i) {
    prog.run();
    us += prog.lastNpuUs();
  }
  const bool pass = mis == 0 && out == out2;
  std::printf("chain: %d layers, %d tasks, one submission: %zu / %zu output bytes differ  %s%s", 7,
              prog.taskCount(), mis, out.size(), out == out2 ? "" : "NONDETERMINISTIC ", pass ? "PASS" : "FAIL");
  if (iters) std::printf("  npu %.0f us", us / iters);
  std::printf("\n");
  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  int core = 0, iters = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) core = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "usage: %s [--core N] [--iters N]\n", argv[0]);
      return 2;
    }
  }
  try {
    Device dev = Device::open();
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int failed = 0, ran = 0;
    const char* only = std::getenv("PROBE_CASE");
    for (const PoolCase& pc : kPools) {
      if (only && std::strcmp(only, pc.name)) continue;
      ++ran;
      try {
        if (!runPool(dev, pc, core, iters)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("pool %-20s ERROR %s\n", pc.name, e.what());
      }
    }
    if (std::getenv("PROBE_POOL_ONLY")) {
      std::printf("pools: %d/%d passed\n", ran - failed, ran);
      return failed ? 1 : 0;
    }
    for (const AddCase& ac : kAdds) {
      if (only && std::strcmp(only, ac.name)) continue;
      ++ran;
      try {
        if (!runAdd(dev, ac, core, iters)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("add %-14s ERROR %s\n", ac.name, e.what());
      }
    }
    for (const UpCase& uc : kUps) {
      if (only && std::strcmp(only, uc.name)) continue;
      ++ran;
      try {
        if (!runUp(dev, uc, core, iters)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("upsample %-12s ERROR %s\n", uc.name, e.what());
      }
    }
    for (const FuseCase& fc : kFuses) {
      if (only && std::strcmp(only, fc.name)) continue;
      if (core == kAllCores) {
        std::printf("fused %-18s skipped: a fused pool runs on one core\n", fc.name);
        continue;
      }
      ++ran;
      try {
        if (!runFused(dev, fc, core, iters)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("fused %-18s ERROR %s\n", fc.name, e.what());
      }
    }
    if (core == kAllCores && dev.isRk3576()) {
      // The RK3576 runtime runs all-core steps as queued jobs and its
      // convolution tasks fetch their own weights (no shared-task barrier).
      std::printf("share / barrier tests skipped on RK3576 (two-core queued jobs, no shared-task barrier)\n");
    } else if (core == kAllCores) {
      // Core 0 fetches the shared operand for all three cores.
      for (int which : {kShareWeights, kShareInput}) {
        ++ran;
        try {
          if (!(which == kShareWeights ? runShare(dev) : runShareIn(dev))) ++failed;
        } catch (const std::exception& e) {
          ++failed;
          std::printf("share ERROR %s\n", e.what());
        }
      }
      // Shared tasks as a barrier: core 1 then reads what core 0 computed
      // (C after a shared tiny convolution B; C's bands, weights shared,
      // reading A's output from core 0 and from core 1); and the control.
      for (const char* seq : {"A,Bs|Bs,C|Bs", "A,c0s|c1s|c2s", "c0s|A,c1s|c2s"}) {
        ++ran;
        try {
          if (!runBarrier(dev, seq, true)) ++failed;
        } catch (const std::exception& e) {
          ++failed;
          std::printf("barrier %-16s ERROR %s\n", seq, e.what());
        }
      }
      try {
        runBarrier(dev, "A,B|B,C|B", false);
      } catch (const std::exception& e) {
        std::printf("barrier control ERROR %s\n", e.what());
      }
    }
    ++ran;
    try {
      if (!runLutChain(dev, core)) ++failed;
    } catch (const std::exception& e) {
      ++failed;
      std::printf("lut chain ERROR %s\n", e.what());
    }
    ++ran;
    try {
      if (!runChain(dev, core, iters)) ++failed;
    } catch (const std::exception& e) {
      ++failed;
      std::printf("chain ERROR %s\n", e.what());
    }
    std::printf("%d/%d passed\n", ran - failed, ran);
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

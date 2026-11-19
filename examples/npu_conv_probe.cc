// SPDX-License-Identifier: Apache-2.0
//
// Open-NPU convolution probe: runs quantized convolutions on the NPU through
// rcdl::npu (no librknnrt) and compares every output value with CPU
// references. Exit status 0 = every case matched.
//
//   npu_conv_probe [--device /dev/dri/renderDN] [--core 0|1|2] [--iters N]
//                  [--case NAME] [--dump-regcmd]
//
// References, per output value:
//   hw-floor  the programmed requantization, product shifted down (floor)
//   hw-round  the same with round-half-up
//   float     round(acc * in_scale * w_scale / out_scale) + zero point
// A case passes when the NPU equals one of the two hw references everywhere,
// is within 1 of the float reference, and gives the same bytes twice.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"

using rcdl::npu::Conv2d;
using rcdl::npu::Conv2dDesc;
using rcdl::npu::Device;

namespace {

struct Case {
  const char* name;
  int h, w, c, oc, k, stride, pad;
  bool depthwise;
  int izp, wzp, ozp;
  bool identity = false;  // w = I (1x1), bias 0, scales 1: output == input
};

const Case kCases[] = {
    {"identity_1x1", 8, 8, 16, 32, 1, 1, 0, false, 128, 128, 128, true},
    {"3x3_s1_sym", 32, 32, 16, 32, 3, 1, 1, false, 128, 128, 128},
    {"3x3_s1_asym", 32, 32, 16, 32, 3, 1, 1, false, 100, 140, 90},
    {"nonsquare", 24, 40, 32, 64, 3, 1, 1, false, 110, 120, 70},
    {"3x3_s2", 64, 64, 16, 32, 3, 2, 1, false, 100, 140, 90},
    {"1x1", 40, 40, 64, 64, 1, 1, 0, false, 120, 130, 100},
    {"odd_channels", 20, 20, 48, 40, 3, 1, 1, false, 90, 125, 110},
    {"ic48", 20, 20, 48, 32, 3, 1, 1, false, 90, 125, 110},
    {"oc40", 20, 20, 32, 40, 3, 1, 1, false, 90, 125, 110},
    {"oc48", 20, 20, 32, 48, 3, 1, 1, false, 90, 125, 110},
    {"oc24", 20, 20, 32, 24, 3, 1, 1, false, 90, 125, 110},
    {"ic80", 20, 20, 80, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic96", 20, 20, 96, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic112", 20, 20, 112, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic176", 20, 20, 176, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic24_1x1", 40, 40, 24, 32, 1, 1, 0, false, 90, 125, 110},
    {"ic48_1x1", 40, 40, 48, 32, 1, 1, 0, false, 90, 125, 110},
    {"rgb_stem", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 60},
    {"depthwise", 32, 32, 32, 32, 3, 1, 1, true, 100, 140, 90},
    {"split_rows", 80, 80, 64, 64, 3, 1, 1, false, 100, 140, 90},
    {"yolo_stem_640", 640, 640, 3, 16, 3, 2, 1, false, 0, 128, 60},
};

std::vector<int64_t> accumulate(const Conv2dDesc& d, const std::vector<uint8_t>& in,
                                const std::vector<uint8_t>& w, const std::vector<int32_t>& b) {
  const int OH = d.outH(), OW = d.outW(), OC = d.out_c, C = d.in_c, K = d.kernel_h;
  const int izp = d.input.zero_point, wzp = d.weight.zero_point;
  std::vector<int64_t> acc(size_t(OH) * OW * OC);
  for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox)
      for (int oc = 0; oc < OC; ++oc) {
        int64_t s = b[oc];
        for (int ky = 0; ky < K; ++ky) {
          const int iy = oy * d.stride - d.pad_top + ky;
          if (iy < 0 || iy >= d.in_h) continue;
          for (int kx = 0; kx < K; ++kx) {
            const int ix = ox * d.stride - d.pad_left + kx;
            if (ix < 0 || ix >= d.in_w) continue;
            const uint8_t* px = &in[(size_t(iy) * d.in_w + ix) * C];
            if (d.depthwise) {
              s += int64_t(px[oc] - izp) * (w[(size_t(ky) * K + kx) * C + oc] - wzp);
            } else {
              const uint8_t* wk = &w[((size_t(oc) * K + ky) * K + kx) * C];
              for (int ic = 0; ic < C; ++ic) s += int64_t(px[ic] - izp) * (wk[ic] - wzp);
            }
          }
        }
        acc[(size_t(oy) * OW + ox) * OC + oc] = s;
      }
  return acc;
}

uint8_t clampQ(int64_t v) { return uint8_t(std::min<int64_t>(127, std::max<int64_t>(-128, v)) + 128); }

bool runCase(const Device& dev, const Case& cs, int core, int iters, bool dump, bool diag) {
  Conv2dDesc d;
  d.in_h = cs.h;
  d.in_w = cs.w;
  d.in_c = cs.c;
  d.out_c = cs.depthwise ? cs.c : cs.oc;
  d.kernel_h = d.kernel_w = cs.k;
  d.stride = cs.stride;
  d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = cs.pad;
  d.depthwise = cs.depthwise;
  d.input = {0.05f, cs.izp};
  d.weight = {0.01f, cs.wzp};

  std::mt19937 rng(0x5eed ^ (cs.h * 131 + cs.c * 7 + cs.oc));
  std::uniform_int_distribution<int> u8(0, 255);
  std::vector<uint8_t> in(size_t(cs.h) * cs.w * cs.c);
  for (auto& v : in) v = uint8_t(u8(rng));
  const size_t wcount = cs.depthwise ? size_t(cs.k) * cs.k * cs.c : size_t(d.out_c) * cs.k * cs.k * cs.c;
  std::vector<uint8_t> w(wcount);
  std::uniform_int_distribution<int> wd(std::max(0, cs.wzp - 60), std::min(255, cs.wzp + 60));
  for (auto& v : w) v = uint8_t(wd(rng));
  std::vector<int32_t> bias(d.out_c, 0);
  std::vector<int32_t> zero_bias(d.out_c, 0);
  if (cs.identity) {
    for (int oc = 0; oc < d.out_c; ++oc)
      for (int ic = 0; ic < cs.c; ++ic) w[size_t(oc) * cs.c + ic] = uint8_t(cs.wzp + (oc == ic));
  }

  // Pick the bias spread and output scale from the accumulator statistics so
  // the outputs use most of the uint8 range.
  auto acc0 = accumulate(d, in, w, zero_bias);
  double mean = 0, sq = 0;
  for (int64_t a : acc0) mean += double(a);
  mean /= double(acc0.size());
  for (int64_t a : acc0) sq += (double(a) - mean) * (double(a) - mean);
  const double sigma = std::sqrt(sq / double(acc0.size())) + 1.0;
  std::uniform_int_distribution<int> bd(-int(sigma), int(sigma));
  if (cs.identity) {
    d.input.scale = d.weight.scale = 1.0f;
    d.output = {1.0f, cs.ozp};
  } else {
    for (auto& v : bias) v = bd(rng);
    d.output = {float(3.5 * sigma * d.input.scale * d.weight.scale / 127.0), cs.ozp};
  }

  auto acc = accumulate(d, in, w, bias);

  Conv2d conv(dev, d, w.data(), bias.data(), core);
  const auto& rq = conv.requant();
  if (dump) {
    auto words = conv.regcmdWords();
    std::printf("  regcmd (%zu words):\n", words.size());
    for (uint64_t x : words)
      std::printf("    %04x %04x %08x\n", unsigned(x >> 48), unsigned(x & 0xffff),
                  unsigned((x >> 16) & 0xffffffff));
  }

  const size_t n_out = size_t(d.outH()) * d.outW() * d.out_c;
  std::vector<uint8_t> out(n_out), out2(n_out);
  conv.run(in.data(), out.data());
  conv.run(in.data(), out2.data());
  const bool deterministic = out == out2;

  const double m = double(d.input.scale) * d.weight.scale / d.output.scale;
  size_t mis_floor = 0, mis_round = 0, worst_float = 0, first_bad = SIZE_MAX;
  for (size_t i = 0; i < n_out; ++i) {
    const int64_t a = acc[i] >> rq.truncate;
    const int64_t prod = a * int64_t(rq.scale);
    const uint8_t hf = clampQ((prod >> rq.shift) + rq.offset);
    const uint8_t hr =
        clampQ(((prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift) + rq.offset);
    const uint8_t fr = clampQ(std::llround(double(acc[i]) * m) + d.output.zero_point - 128);
    if (out[i] != hf) ++mis_floor;
    if (out[i] != hr) {
      ++mis_round;
      if (first_bad == SIZE_MAX) first_bad = i;
    }
    worst_float = std::max<size_t>(worst_float, size_t(std::abs(int(out[i]) - int(fr))));
  }
  size_t saturated = 0;
  for (uint8_t v : out) saturated += (v == 0 || v == 255);

  double wall_us = 0, npu_us = 0, npu_min = 1e30;
  if (iters > 0) {
    std::vector<uint8_t> tmp(n_out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      conv.run(in.data(), tmp.data());
      npu_us += conv.lastNpuUs();
      npu_min = std::min(npu_min, conv.lastNpuUs());
    }
    wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
              iters;
    npu_us /= iters;
  }

  const bool exact = mis_floor == 0 || mis_round == 0;
  const bool pass = exact && worst_float <= 1 && deterministic;
  std::printf(
      "%-14s %4dx%-4d c%-3d->%-3d k%d s%d p%d%s  tasks %-3d  rq %u>>%u%+d t%u  "
      "mismatch floor %zu round %zu / %zu  |npu-float|<=%zu  sat %.1f%%  %s%s",
      cs.name, cs.h, cs.w, cs.c, d.out_c, cs.k, cs.stride, cs.pad, cs.depthwise ? " dw" : "",
      conv.taskCount(), rq.scale, rq.shift, rq.offset, rq.truncate, mis_floor, mis_round, n_out,
      worst_float, 100.0 * double(saturated) / double(n_out), deterministic ? "" : "NONDETERMINISTIC ",
      pass ? "PASS" : "FAIL");
  if (iters > 0) std::printf("  npu %.0f us (min %.0f), run %.0f us", npu_us, npu_min, wall_us);
  std::printf("\n");
  if (!pass && diag) {
    // Where do the NPU values agree with the reference? Per 16-channel group
    // and per output row; plus how many were never written (zeroed memory
    // reads back as 128) and whether the second run differed.
    const int OH = d.outH(), OW = d.outW(), OC = d.out_c;
    std::vector<size_t> g_ok((OC + 15) / 16), g_n((OC + 15) / 16), r_ok(OH), r_n(OH);
    size_t untouched = 0, differ = 0;
    for (int y = 0; y < OH; ++y)
      for (int x = 0; x < OW; ++x)
        for (int oc = 0; oc < OC; ++oc) {
          const size_t i = (size_t(y) * OW + x) * OC + oc;
          const int64_t prod = (acc[i] >> rq.truncate) * int64_t(rq.scale);
          const uint8_t hr = clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset);
          const bool ok = std::abs(int(out[i]) - int(hr)) <= 1;
          g_ok[oc / 16] += ok; ++g_n[oc / 16];
          r_ok[y] += ok; ++r_n[y];
          untouched += out[i] == 128;
          differ += out[i] != out2[i];
        }
    std::printf("  within 1 of hw-round by channel group:");
    for (size_t g = 0; g < g_ok.size(); ++g) std::printf(" %zu%%", 100 * g_ok[g] / g_n[g]);
    std::printf("\n  by output row:");
    for (int y = 0; y < OH; ++y) std::printf(" %zu", 100 * r_ok[y] / r_n[y]);
    std::printf("\n  values == 128: %zu / %zu, run1 != run2: %zu\n", untouched, n_out, differ);
    std::printf("  y=0 x=0..3 oc=0..7 npu/ref:");
    for (int x = 0; x < 4; ++x)
      for (int oc = 0; oc < 8; ++oc) {
        const size_t i = size_t(x) * OC + oc;
        const int64_t prod = (acc[i] >> rq.truncate) * int64_t(rq.scale);
        std::printf(" %u/%u", out[i], clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset));
      }
    std::printf("\n");
    const auto& rawbuf = conv.rawOutput();
    rawbuf.syncFromDevice();
    const auto* raw = rawbuf.as<const int8_t>();
    const size_t surf = size_t(OH) * OW * 16;
    std::printf("  raw output, pixel (0,0), groups 0..%d (+128):", (OC + 15) / 16 - 1);
    for (int g = 0; g < (OC + 15) / 16; ++g)
      for (int c = 0; c < 16; ++c) std::printf(" %d", raw[g * surf + c] + 128);
    std::printf("\n  input pixel (0,0):");
    for (int c = 0; c < std::min(cs.c, 16); ++c) std::printf(" %u", in[c]);
    size_t nz = 0, last_nz = 0;
    for (size_t i = 0; i < rawbuf.size(); ++i)
      if (raw[i] != 0) { ++nz; last_nz = i; }
    std::printf("\n  raw buffer: %zu bytes, %zu non-zero, last non-zero at %zu (surface %zu bytes)\n",
                rawbuf.size(), nz, last_nz, surf);
  }
  if (!pass && first_bad != SIZE_MAX) {
    const size_t px = first_bad / d.out_c, oc = first_bad % d.out_c;
    std::printf("  first mismatch at y=%zu x=%zu oc=%zu: npu %u, acc %lld\n", px / d.outW(),
                px % d.outW(), oc, out[first_bad], (long long)acc[first_bad]);
  }
  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  std::string device_path, only;
  int core = 0, iters = 0;
  bool dump = false, diag = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--device") device_path = next();
    else if (a == "--core") core = std::atoi(next().c_str());
    else if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--case") only = next();
    else if (a == "--dump-regcmd") dump = true;
    else if (a == "--diag") diag = true;
    else {
      std::fprintf(stderr, "usage: %s [--device PATH] [--core N] [--iters N] [--case NAME] [--dump-regcmd]\n",
                   argv[0]);
      return 2;
    }
  }
  try {
    Device dev = Device::open(device_path);
    const uint32_t v = dev.driverVersion();
    std::printf("npu: %s, rknpu driver %u.%u.%u, iommu %s, core %d\n", dev.path().c_str(), v / 10000,
                (v / 100) % 100, v % 100, dev.iommu() ? "on" : "off", core);
    int failed = 0, ran = 0;
    for (const Case& cs : kCases) {
      if (!only.empty() && only != cs.name) continue;
      ++ran;
      try {
        if (!runCase(dev, cs, core, iters, dump, diag)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("%-14s ERROR %s\n", cs.name, e.what());
      }
    }
    std::printf("%d/%d passed\n", ran - failed, ran);
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

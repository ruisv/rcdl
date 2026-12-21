// SPDX-License-Identifier: Apache-2.0
//
// int8 <-> fp16 on the DPU alone, the bridge between an int8 network and the
// fp16 operators it hands a LayerNorm, an attention or its residual stream
// to, and the per-channel multiply that stream's sums take:
//
//   int8 -> fp16:  y = q - zp            int8 processing, the BS ALU adding
//                                        128 - zp (an int32) to the stored q - 128
//   fp16 -> int8:  q = round(x / s) + zp BS * (1 / s), BN + (zp - 128); two
//                                        fp16 surfaces combined into one int8
//   x * m[c] + e:  fp16, BN's multiplier per channel from memory (constant,
//                  or a tensor bound at run time), EW's sum
//
//   npu_cvt_probe [--core N] [--c C --h H --w W]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/eltwise.h"

using namespace rcdl::npu;

namespace {

uint32_t f32bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t opt(int argc, char** argv, const char* name, uint32_t dflt) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == name) return uint32_t(std::strtoul(argv[i + 1], nullptr, 0));
  return dflt;
}

// int8 [C/16][H][W][16] (q - 128) -> fp16 [C/8][H][W][8] (q - zp).
bool toHalfCase(const Device& dev, int C, int H, int W, int core, int zp) {
  DpuOpDesc d;
  d.c = C, d.h = H, d.w = W;
  d.int8_in = true;
  d.data_format = 0x40000000;  // fp16 out, int8 in and processing
  d.rdma_mode = 0x7801;
  d.bs_ow_cfg = 0x126;
  d.bs_cfg = 0x20050;  // ALU add (an int32 operand), the multiplier bypassed
  d.bs_alu = uint32_t(int32_t(128 - zp));
  DpuOp op(dev, d, core);
  Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  std::mt19937 rng(C + H * W);
  std::uniform_int_distribution<int> u8(0, 255);
  const size_t HW = size_t(H) * W;
  std::vector<int> q(size_t(C) * HW);
  int8_t* ip = in.as<int8_t>();
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) ip[(size_t(c / 16) * HW + k) * 16 + c % 16] = int8_t((q[c * HW + k] = u8(rng)) - 128);
  in.syncToDevice();
  out.syncToDevice();
  op.bindInput(&in);
  op.bindOutput(&out);
  op.run();
  const uint16_t* o = out.as<const uint16_t>();
  int bad = 0;
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) bad += fromHalf(o[(size_t(c / 8) * HW + k) * 8 + c % 8]) != float(q[c * HW + k] - zp);
  std::printf("int8 -> fp16  C %4d %3dx%-4d zp %3d: %d off  %s\n", C, H, W, zp, bad, bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16 -> int8: q = round(x / s) + zp, within one step of exact rounding.
bool toInt8Case(const Device& dev, int C, int H, int W, int core) {
  const int zp = 131;
  const float s = 0.05f;
  DpuOpDesc d;
  d.c = C, d.h = H, d.w = W;
  d.int8_out = true;
  d.data_format = 0x08000002;   // int8 out, fp16 in and processing
  d.rdma_mode = 0x17b49;
  d.feature_mode = 0x800001e5;  // COMB_USE: two fp16 surfaces into one int8 one
  d.bs_cfg = 0x42;              // multiplier only: * (1 / s)
  d.bs_mul = uint32_t(toHalf(1.f / s)) << 16;
  d.bn_cfg = 0x20050;           // ALU only: + (zp - 128), an fp32 operand
  d.bn_alu = f32bits(float(zp - 128));
  DpuOp op(dev, d, core);
  Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  std::mt19937 rng(7 + C);
  std::normal_distribution<float> nd(0.f, 3.f);
  const size_t HW = size_t(H) * W;
  std::vector<float> x(size_t(C) * HW);
  uint16_t* ip = in.as<uint16_t>();
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) x[c * HW + k] = fromHalf(ip[(size_t(c / 8) * HW + k) * 8 + c % 8] = toHalf(nd(rng)));
  in.syncToDevice();
  out.syncToDevice();
  op.bindInput(&in);
  op.bindOutput(&out);
  op.run();
  const int8_t* o = out.as<const int8_t>();
  int bad = 0, off1 = 0;
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) {
      const int want = std::min(255, std::max(0, int(std::lround(x[c * HW + k] / s)) + zp));
      const int got = int(o[(size_t(c / 16) * HW + k) * 16 + c % 16]) + 128;
      bad += std::abs(got - want) > 1;
      off1 += std::abs(got - want) == 1;
    }
  std::printf("fp16 -> int8  C %4d %3dx%-4d: %d off by more than 1, %d by 1  %s\n", C, H, W, bad, off1,
              bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16: y = x * m[c] + e, m constant (bn_mul_pc) or a tensor bound at run
// time (bn_mul_operand: a squeeze-and-excitation's gate, C fp16 in a row); without `add` the
// product alone.
bool perChannelCase(const Device& dev, int C, int H, int W, int core, bool bound, bool add) {
  DpuOpDesc d;
  d.c = C, d.h = H, d.w = W;
  d.bn_cfg = 0x42;  // multiplier only
  d.ew_cfg = add ? 0x108202c0 : 0x383;
  d.operand = add;
  std::mt19937 rng(11 + C);
  std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> m;
  for (int c = 0; c < C; ++c) m.push_back(fromHalf(toHalf(nd(rng) * 0.2f)));
  if (bound)
    d.bn_mul_operand = true;
  else
    d.bn_mul_pc = m;
  DpuOp op(dev, d, core);
  Buffer mb(dev, size_t((C + 7) / 8) * 16 + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  for (int c = 0; c < C; ++c) mb.as<uint16_t>()[c] = toHalf(m[size_t(c)]);
  mb.syncToDevice();
  if (bound) op.bindChannelOperand(&mb);
  Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  Buffer e(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  const size_t HW = size_t(H) * W;
  uint16_t *xp = in.as<uint16_t>(), *ep = e.as<uint16_t>();
  std::vector<float> want(size_t(C) * HW);
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) {
      const size_t at = (size_t(c / 8) * HW + k) * 8 + c % 8;
      const float x = fromHalf(xp[at] = toHalf(nd(rng))), v = fromHalf(ep[at] = toHalf(nd(rng)));
      want[c * HW + k] = x * m[size_t(c)] + (add ? v : 0.f);
    }
  in.syncToDevice();
  e.syncToDevice();
  out.syncToDevice();
  op.bindInput(&in);
  if (add) op.bindOperand(&e);
  op.bindOutput(&out);
  op.run();
  const uint16_t* o = out.as<const uint16_t>();
  int bad = 0;
  for (int c = 0; c < C; ++c)
    for (size_t k = 0; k < HW; ++k) {
      const float got = fromHalf(o[(size_t(c / 8) * HW + k) * 8 + c % 8]), w = want[c * HW + k];
      bad += std::fabs(got - w) > 2e-3f * (1.f + std::fabs(w));
    }
  std::printf("x * m[c]%s  C %4d %3dx%-4d %s: %d off  %s\n", add ? " + e" : "    ", C, H, W, bound ? "bound" : "const", bad,
              bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16, the element-wise stage: each operation by its number, and the lanes past the last channel
// left at 0 (one with a NaN in it, 1 / 0 say, spoils every output of a convolution that reads it).
bool elementwiseCase(const Device& dev, int algo, const char* name, int C, int W, int core) {
  DpuOpDesc d;
  d.c = C, d.h = 1, d.w = W;
  d.ew_cfg = 0x108002c0u | uint32_t(algo) << 16;
  d.operand = true;
  DpuOp op(dev, d, core);
  const uint32_t mask = coreMaskOf(core, dev);
  Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, mask), e(dev, op.tensorBytes() + 4096, Buffer::kCacheable, mask);
  Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, mask);
  std::mt19937 rng(7 + algo);
  std::normal_distribution<float> nd(0.f, 3.f);
  const int G = (C + 7) / 8;
  for (int k = 0; k < G * W * 8; ++k) in.as<uint16_t>()[k] = toHalf(nd(rng)), e.as<uint16_t>()[k] = toHalf(nd(rng)), out.as<uint16_t>()[k] = 0x7e00;
  for (Buffer* b : {&in, &e, &out}) b->syncToDevice();
  op.bindInput(&in), op.bindOperand(&e), op.bindOutput(&out);
  op.run();
  int bad = 0;
  for (int g = 0; g < G; ++g)
    for (int x = 0; x < W; ++x)
      for (int l = 0; l < 8; ++l) {
        const size_t at = (size_t(g) * W + x) * 8 + l;
        const float a = fromHalf(in.as<uint16_t>()[at]), b = fromHalf(e.as<uint16_t>()[at]), got = fromHalf(out.as<uint16_t>()[at]);
        const float want = g * 8 + l >= C ? 0.f : algo == 0 ? std::fmax(a, b) : algo == 1 ? std::fmin(a, b) : algo == 2 ? a + b : algo == 4 ? a - b
                           : algo == 5 ? std::fabs(a) : algo == 7 ? std::floor(a) : std::ceil(a);
        bad += !(std::fabs(got - want) <= 1e-3f * (1.f + std::fabs(want)));
      }
  std::printf("%-6s         C %4d   1x%-4d: %d off  %s\n", name, C, W, bad, bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16 a + b over one row wider than a task takes: column bands.
bool longSumCase(const Device& dev, int C, int W, int core) {
  AddDesc d;
  d.c = C, d.h = 1, d.w = W, d.fp16 = true;
  d.a = d.b = d.output = {1.f, 0};
  Add op(dev, d, core);
  const uint32_t mask = coreMaskOf(core, dev);
  Buffer a(dev, op.tensorBytes(), Buffer::kCacheable, mask), b(dev, op.tensorBytes(), Buffer::kCacheable, mask), o(dev, op.tensorBytes(), Buffer::kCacheable, mask);
  const size_t n = size_t(C) * size_t(W);
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 3.f);
  for (size_t k = 0; k < n; ++k) a.as<uint16_t>()[k] = toHalf(nd(rng)), b.as<uint16_t>()[k] = toHalf(nd(rng)), o.as<uint16_t>()[k] = 0x7e00;
  for (Buffer* q : {&a, &b, &o}) q->syncToDevice();
  op.bindA(&a), op.bindB(&b);
  op.bindOutput(&o);
  op.run();
  o.syncFromDevice();
  size_t bad = 0;
  for (size_t k = 0; k < n; ++k) {
    const float want = fromHalf(a.as<uint16_t>()[k]) + fromHalf(b.as<uint16_t>()[k]);
    bad += !(std::fabs(fromHalf(o.as<uint16_t>()[k]) - want) <= 1e-3f * (1.f + std::fabs(want)));
  }
  std::printf("a + b, bands   C %4d   1x%-5d: %zu off  %s\n", C, W, bad, bad ? "FAIL" : "PASS");
  return bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
  const int core = int(opt(argc, argv, "--core", 0));
  try {
    Device dev = Device::open();
    int ok = 0, n = 0;
    const int gc = int(opt(argc, argv, "--c", 0)), gh = int(opt(argc, argv, "--h", 1)), gw = int(opt(argc, argv, "--w", 1));
    std::vector<std::array<int, 3>> shapes = {{48, 1, 196}, {384, 1, 1370}, {64, 8, 8}, {13, 5, 7}, {24, 15, 15}, {8, 16, 16}};
    if (gc) shapes = {{gc, gh, gw}};
    for (auto [C, H, W] : shapes) {
      for (int zp : {128, 131, 3}) {
        ++n;
        try {
          ok += toHalfCase(dev, C, H, W, core, zp);
        } catch (const std::exception& e) {
          std::printf("int8 -> fp16  C %d ERROR %s\n", C, e.what());
        }
      }
      ++n;
      try {
        ok += toInt8Case(dev, C, H, W, core);
      } catch (const std::exception& e) {
        std::printf("fp16 -> int8  C %d ERROR %s\n", C, e.what());
      }
      for (int form = 0; form < 4; ++form) {
        ++n;
        try {
          ok += perChannelCase(dev, C, H, W, core, form & 1, form < 2);
        } catch (const std::exception& e) {
          std::printf("x * m[c]  C %d ERROR %s\n", C, e.what());
        }
      }
    }
    if (!gc) {
      static const std::pair<int, const char*> kOps[] = {{0, "max"}, {1, "min"}, {2, "a + b"}, {4, "a - b"}, {5, "|a|"}, {7, "floor"}, {8, "ceil"}};
      for (const auto& [algo, name] : kOps)
        for (int C : {1, 13, 64}) {
          ++n;
          try {
            ok += elementwiseCase(dev, algo, name, C, 50, core);
          } catch (const std::exception& e) {
            std::printf("%s C %d ERROR %s\n", name, C, e.what());
          }
        }
      ++n;
      try {
        ok += longSumCase(dev, 64, 20000, core);
      } catch (const std::exception& e) {
        std::printf("a + b, bands ERROR %s\n", e.what());
      }
    }
    std::printf("%d/%d passed\n", ok, n);
    return ok == n ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

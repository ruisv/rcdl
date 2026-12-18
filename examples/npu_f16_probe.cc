// SPDX-License-Identifier: Apache-2.0
//
// The open NPU backend's float path: fp16 convolutions against a CPU
// reference (inputs and weights rounded to fp16, accumulated in double),
// on one core or all three.
//
//   npu_f16_probe [--core N] [--case NAME] [--dump-regcmd]
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/eltwise.h"
#include "rcdl/npu/pool.h"
#include "rcdl/npu/program.h"

using namespace rcdl::npu;

namespace {

struct Case {
  const char* name;
  int h, w, c, oc, kh, kw, stride, pad;
  bool depthwise = false;
  int act = 0;  // 0 none, 1 relu, 2 leaky 0.1, 3 prelu; lookup table: 4 SiLU, 5 sigmoid, 6 GELU, 7 HardSwish
  int deconv = 0;  // a transposed convolution of this stride (kh == kw == it, stride 1, pad 0)
  int add = 0;     // an addend tensor: 1 added, 2 multiplied (EW)
  int deconv_h = 0;  // its vertical stride when it differs (a 1-D one: 1, kh 1)
};

const Case kCases[] = {
    {"rgb_3_64", 128, 128, 3, 64, 3, 3, 1, 1, false, 3},
    {"deconv2_256_64", 32, 32, 256, 64, 2, 2, 1, 0, false, 0, 2},
    {"add_3x3_64_48", 20, 24, 64, 48, 3, 3, 1, 1, false, 0, 0, 1},
    {"band_3x3_384_192", 48, 64, 384, 192, 3, 3, 1, 1},
    {"band_6x6s2_192_128", 48, 64, 192, 128, 6, 6, 2, 2},
    {"add_relu_1x1_96", 16, 16, 96, 96, 1, 1, 1, 0, false, 1, 0, 1},
    {"mul_1x1_8_768", 1, 196, 8, 768, 1, 1, 1, 0, false, 0, 0, 2},
    {"mul_1x1_32_40", 12, 30, 32, 40, 1, 1, 1, 0, false, 0, 0, 2},
    {"deconv2_64_32_gelu", 64, 64, 64, 32, 2, 2, 1, 0, false, 6, 2},
    {"deconv4_96_48", 22, 22, 96, 48, 4, 4, 1, 0, false, 1, 4},
    // a pixel shuffle's shape (Real-ESRGAN's x4 tail: 48 -> 3, 128 -> 512)
    {"deconv4_48_3", 128, 128, 48, 3, 4, 4, 1, 0, false, 0, 4},
    {"deconv4_48_3_small", 16, 16, 48, 3, 4, 4, 1, 0, false, 0, 4},
    {"deconv4_48_16", 16, 16, 48, 16, 4, 4, 1, 0, false, 0, 4},
    {"deconv4_48_8", 16, 16, 48, 8, 4, 4, 1, 0, false, 0, 4},
    {"deconv4_48_12", 16, 16, 48, 12, 4, 4, 1, 0, false, 0, 4},
    {"deconv2_48_3", 16, 16, 48, 3, 2, 2, 1, 0, false, 0, 2},
    // a pixel shuffle in two: along the row (1 x 4), then down the columns (4 x 1)
    {"deconv1x4_48_12", 16, 32, 48, 12, 1, 4, 1, 0, false, 0, 4, 0, 1},
    {"deconv4x1_12_3", 16, 64, 12, 3, 4, 1, 1, 0, false, 0, 1, 0, 4},
    {"deconv4x1_12_4", 16, 64, 12, 4, 4, 1, 1, 0, false, 0, 1, 0, 4},
    // 1-D along the width (Matcha's upsampling: a phase interleave)
    {"deconv1x4_64_40", 3, 50, 64, 40, 1, 4, 1, 0, false, 0, 4, 0, 1},
    // ConvTranspose1d kernel 4, stride 2, padding 1 as it is (Matcha's upsampler)
    {"deconv1x4s2p1_256", 1, 256, 256, 256, 1, 4, 1, 1, false, 0, 2, 0, 1},
    {"deconv1x4s2p1_40_24", 1, 37, 40, 24, 1, 4, 1, 1, false, 1, 2, 0, 1},
    {"c64_64_prelu", 64, 64, 64, 64, 3, 3, 1, 1, false, 3},
    {"c64_48", 32, 32, 64, 48, 3, 3, 1, 1},
    {"c13_20", 17, 23, 13, 20, 3, 3, 1, 1, false, 1},
    {"c40_100_s2", 40, 40, 40, 100, 3, 3, 2, 1, false, 2},
    {"c1x1_256_512", 20, 20, 256, 512, 1, 1, 1, 0},
    {"c1x1_1024_2048", 8, 8, 1024, 2048, 1, 1, 1, 0},
    {"c7x7_s2", 112, 112, 3, 64, 7, 7, 2, 3, false, 1},
    {"c3x3_512_512", 14, 14, 512, 512, 3, 3, 1, 1, false, 1},
    {"dw3_64", 32, 32, 64, 64, 3, 3, 1, 1, true},
    {"dw3_40", 32, 32, 40, 40, 3, 3, 1, 1, true},
    {"dw5_96_s2", 30, 30, 96, 96, 5, 5, 2, 2, true, 1},
    {"c1_1x1", 16, 16, 1, 16, 3, 3, 1, 1},
    {"c24_48_s2", 64, 64, 24, 48, 3, 3, 2, 1},
    {"c24_48_s2_big", 512, 512, 24, 48, 3, 3, 2, 1},
    {"c48_96_s1", 32, 32, 48, 96, 3, 3, 1, 1},
    {"c24_48_s1", 32, 32, 24, 48, 3, 3, 1, 1},
    {"c20_32_s1", 32, 32, 20, 32, 3, 3, 1, 1},
    {"c24_1x1", 32, 32, 24, 32, 1, 1, 1, 0},
    {"c56_64_s1", 32, 32, 56, 64, 3, 3, 1, 1},
    {"c24_16_s1", 32, 32, 24, 16, 3, 3, 1, 1},
    {"c32_48_s1", 32, 32, 32, 48, 3, 3, 1, 1},
    {"c1x1_1024_512_6x80", 6, 80, 1024, 512, 1, 1, 1, 0},
    {"c1x1_512_1024_6x80", 6, 80, 512, 1024, 1, 1, 1, 0},
    {"c1x1_1024_512_8x80", 8, 80, 1024, 512, 1, 1, 1, 0},
    {"c1x1_1024_512_6x64", 6, 64, 1024, 512, 1, 1, 1, 0},
    {"c1x1_768_512_6x80", 6, 80, 768, 512, 1, 1, 1, 0},
    {"lut_silu", 16, 16, 32, 64, 3, 3, 1, 1, false, 4},
    {"lut_sigmoid", 16, 16, 32, 64, 3, 3, 1, 1, false, 5},
    {"lut_gelu", 16, 16, 32, 64, 3, 3, 1, 1, false, 6},
    {"lut_hswish", 16, 16, 32, 64, 3, 3, 1, 1, false, 7},
    // Linear layers over a token sequence: 1 row of M tokens, K -> N.
    {"lin_512_2048_x400", 1, 400, 512, 2048, 1, 1, 1, 0},
    {"lin_2048_512_x400", 1, 400, 2048, 512, 1, 1, 1, 0},
    {"lin_384_1152_x197", 1, 197, 384, 1152, 1, 1, 1, 0},
    {"lin_768_3072_x196", 1, 196, 768, 3072, 1, 1, 1, 0},
    {"lin_384_384_x1370", 1, 1370, 384, 384, 1, 1, 1, 0},
    {"lin_80_256_x512", 1, 512, 80, 256, 1, 1, 1, 0},
    {"lin_128_133_x133", 1, 133, 128, 133, 1, 1, 1, 0},
    {"lin_128_134_x133", 1, 133, 128, 134, 1, 1, 1, 0},
    {"lin_128_133_x128", 1, 128, 128, 133, 1, 1, 1, 0},
    {"lin_128_32_x133", 1, 133, 128, 32, 1, 1, 1, 0},
    {"c1x1_2048_64_30x30", 30, 30, 2048, 64, 1, 1, 1, 0},
    // One token (a language model's decode step): a 1x1 input, K -> N.
    {"m1_1024_16", 1, 1, 1024, 16, 1, 1, 1, 0},
    {"m1_1024_1024", 1, 1, 1024, 1024, 1, 1, 1, 0},
    {"m1_1024_3584", 1, 1, 1024, 3584, 1, 1, 1, 0},
    {"m1_1024_8192", 1, 1, 1024, 8192, 1, 1, 1, 0},
    {"m1_2048_16", 1, 1, 2048, 16, 1, 1, 1, 0},
    {"m1_2048_1024", 1, 1, 2048, 1024, 1, 1, 1, 0},
    {"m1_2048_3584", 1, 1, 2048, 3584, 1, 1, 1, 0},
    {"m1_2048_8192", 1, 1, 2048, 8192, 1, 1, 1, 0},
    {"m1_3584_16", 1, 1, 3584, 16, 1, 1, 1, 0},
    {"m1_3584_1024", 1, 1, 3584, 1024, 1, 1, 1, 0},
    {"m1_3584_3584", 1, 1, 3584, 3584, 1, 1, 1, 0},
    {"m1_3584_8192", 1, 1, 3584, 8192, 1, 1, 1, 0},
    {"m1_1024_8224", 1, 1, 1024, 8224, 1, 1, 1, 0},  // (GDN's in_proj, merged)
    {"m1_1024_7168", 1, 1, 1024, 7168, 1, 1, 1, 0},  // (MLP gate | up)
    {"m1_1024_8191", 1, 1, 1024, 8191, 1, 1, 1, 0},  // (a block of the vocabulary head)
};

// fp16 a + b and a * b of two tensors, on the DPU alone.
struct EwCase {
  const char* name;
  int h, w, c;
  bool mul, relu, max = false;
};
const EwCase kEwCases[] = {
    {"ew_add_32x32x64", 32, 32, 64, false, false}, {"ew_mul_32x32x64", 32, 32, 64, true, false},
    {"ew_add_relu", 20, 20, 48, false, true},      {"ew_mul_c13", 17, 23, 13, true, false},
    {"ew_add_1x400x512", 1, 400, 512, false, false},  {"ew_add_1x1x8192", 1, 1, 8192, false, false},
    {"ew_add_1x2x8192", 1, 2, 8192, false, false},
    {"ew_max_32x32x64", 32, 32, 64, false, false, true},
    {"ew_max_c13", 17, 23, 13, false, false, true},
};

int runEw(const Device& dev, const EwCase& cs, int ncore) {
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.f, 2.f);
  AddDesc d;
  d.h = cs.h;
  d.w = cs.w;
  d.c = cs.c;
  d.fp16 = true;
  d.mul = cs.mul;
  d.max = cs.max;
  d.relu = cs.relu;
  Add op(dev, d, ncore);
  const size_t bytes = op.tensorBytes(), HW = size_t(cs.h) * cs.w;
  Buffer a(dev, bytes, Buffer::kCacheable, coreMaskOf(ncore, dev)), b(dev, bytes, Buffer::kCacheable, coreMaskOf(ncore, dev)),
      y(dev, bytes, Buffer::kCacheable, coreMaskOf(ncore, dev));
  std::vector<float> fa(HW * cs.c), fb(HW * cs.c);
  uint16_t *pa = a.as<uint16_t>(), *pb = b.as<uint16_t>();
  std::fill(pa, pa + bytes / 2, uint16_t(0));
  std::fill(pb, pb + bytes / 2, uint16_t(0));
  for (int c = 0; c < cs.c; ++c)
    for (size_t k = 0; k < HW; ++k) {
      const size_t at = (size_t(c / 8) * HW + k) * 8 + c % 8;
      fa[c * HW + k] = fromHalf(pa[at] = toHalf(nd(rng)));
      fb[c * HW + k] = fromHalf(pb[at] = toHalf(nd(rng)));
    }
  a.syncToDevice();
  b.syncToDevice();
  y.syncToDevice();
  op.bindA(&a);
  op.bindB(&b);
  op.bindOutput(&y);
  op.run();
  y.syncFromDevice();
  const uint16_t* py = y.as<const uint16_t>();
  int bad = 0;
  double worst = 0;
  for (int c = 0; c < cs.c; ++c)
    for (size_t k = 0; k < HW; ++k) {
      double r = cs.mul ? double(fa[c * HW + k]) * fb[c * HW + k]
                        : cs.max ? std::max(double(fa[c * HW + k]), double(fb[c * HW + k]))
                                 : double(fa[c * HW + k]) + fb[c * HW + k];
      if (cs.relu) r = std::max(r, 0.0);
      const double got = fromHalf(py[(size_t(c / 8) * HW + k) * 8 + c % 8]);
      const double err = std::fabs(got - r);
      worst = std::max(worst, err);
      bad += err > 1e-3 * std::max(1.0, std::fabs(r)) + 1e-3;
    }
  std::printf("%-18s %3dx%-4d c%-4d %s%s  max|err| %.3g  %d off  %s\n", cs.name, cs.h, cs.w, cs.c,
              cs.mul ? "mul" : cs.max ? "max" : "add", cs.relu ? "+relu" : "", worst, bad, bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16 max pooling on the PPU.
struct PoolCase {
  const char* name;
  int h, w, c, k, stride, pad;
};
const PoolCase kPoolCases[] = {{"pool3s2_32x32x48", 32, 32, 48, 3, 2, 1}, {"pool5s1_20x20x64", 20, 20, 64, 5, 1, 2},
                               {"pool2s2_c13", 16, 24, 13, 2, 2, 0}};

int runPool(const Device& dev, const PoolCase& cs, int ncore) {
  std::mt19937 rng(91);
  std::normal_distribution<float> nd(0.f, 2.f);
  Pool2dDesc d;
  d.in_h = cs.h;
  d.in_w = cs.w;
  d.channels = cs.c;
  d.kernel_h = d.kernel_w = cs.k;
  d.stride = cs.stride;
  d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = cs.pad;
  d.fp16 = true;
  Pool2d op(dev, d, ncore);
  const size_t HW = size_t(cs.h) * cs.w, OH = size_t(d.outH()), OW = size_t(d.outW());
  Buffer in(dev, op.inputBytes(), Buffer::kCacheable, coreMaskOf(ncore, dev));
  Buffer out(dev, op.outputBytes(), Buffer::kCacheable, coreMaskOf(ncore, dev));
  uint16_t* pi = in.as<uint16_t>();
  std::fill(pi, pi + op.inputBytes() / 2, uint16_t(0));
  std::vector<float> x(HW * cs.c);
  for (int c = 0; c < cs.c; ++c)
    for (size_t k = 0; k < HW; ++k) x[c * HW + k] = fromHalf(pi[(size_t(c / 8) * HW + k) * 8 + c % 8] = toHalf(nd(rng)));
  in.syncToDevice();
  out.syncToDevice();
  op.bindInput(&in);
  op.bindOutput(&out);
  op.run();
  out.syncFromDevice();
  const uint16_t* po = out.as<const uint16_t>();
  int bad = 0;
  for (int c = 0; c < cs.c; ++c)
    for (size_t oy = 0; oy < OH; ++oy)
      for (size_t ox = 0; ox < OW; ++ox) {
        float m = -1e30f;
        for (int i = 0; i < cs.k; ++i)
          for (int j = 0; j < cs.k; ++j) {
            const int iy = int(oy) * cs.stride - cs.pad + i, ix = int(ox) * cs.stride - cs.pad + j;
            if (iy >= 0 && iy < cs.h && ix >= 0 && ix < cs.w) m = std::max(m, x[c * HW + size_t(iy) * cs.w + ix]);
          }
        bad += fromHalf(po[(size_t(c / 8) * OH * OW + oy * OW + ox) * 8 + c % 8]) != m;
      }
  std::printf("%-18s %3dx%-4d c%-4d k%d s%d p%d  %d off  %s\n", cs.name, cs.h, cs.w, cs.c, cs.k, cs.stride, cs.pad, bad,
              bad ? "FAIL" : "PASS");
  return bad == 0;
}

// fp16 nearest 2x upsampling (the same bytes the int8 one moves).
int runUp(const Device& dev, int h, int w, int c, int ncore) {
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 2.f);
  UpsampleDesc d;
  d.h = h;
  d.w = w;
  d.c = c;
  d.fp16 = true;
  Upsample op(dev, d, ncore);
  Buffer in(dev, op.inputBytes(), Buffer::kCacheable, coreMaskOf(ncore, dev));
  Buffer out(dev, op.outputBytes(), Buffer::kCacheable, coreMaskOf(ncore, dev));
  uint16_t* pi = in.as<uint16_t>();
  for (size_t k = 0; k < op.inputBytes() / 2; ++k) pi[k] = toHalf(nd(rng));
  in.syncToDevice();
  out.syncToDevice();
  op.bindInput(&in);
  op.bindOutput(&out);
  op.run();
  out.syncFromDevice();
  const uint16_t* po = out.as<const uint16_t>();
  const size_t HW = size_t(h) * w, OW = size_t(2 * w), OHW = 4 * HW;
  int bad = 0;
  for (int g = 0; g < (c + 7) / 8; ++g)
    for (size_t y = 0; y < size_t(2 * h); ++y)
      for (size_t x = 0; x < OW; ++x)
        for (int k = 0; k < 8; ++k)
          bad += po[(g * OHW + y * OW + x) * 8 + k] != pi[(g * HW + (y / 2) * w + x / 2) * 8 + k];
  std::printf("up2x_%dx%dx%-8d  %d off  %s\n", h, w, c, bad, bad ? "FAIL" : "PASS");
  return bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
  int core = 0;
  std::string only;
  bool nan_slack = false;  // fill memory past the tensor with NaN: does the NPU read it?
  bool dump = false;       // print each task's register-command words
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) core = std::atoi(argv[++i]);
    else if (a == "--case" && i + 1 < argc) only = argv[++i];
    else if (a == "--nan") nan_slack = true;
    else if (a == "--dump-regcmd") dump = true;
  }
  const int ncore = core == 3 ? kAllCores : core;
  Device dev = Device::open();
  int passed = 0, total = 0;
  if (only.empty() || only == "up2x") {
    for (auto [h, w, c] : {std::array<int, 3>{16, 16, 24}, std::array<int, 3>{20, 20, 128}}) {
      ++total;
      try {
        passed += runUp(dev, h, w, c, ncore);
      } catch (const std::exception& e) {
        std::printf("up2x ERROR %s\n", e.what());
      }
    }
  }
  for (const PoolCase& cs : kPoolCases) {
    if (!only.empty() && only != cs.name) continue;
    ++total;
    try {
      passed += runPool(dev, cs, ncore);
    } catch (const std::exception& e) {
      std::printf("%-18s ERROR %s\n", cs.name, e.what());
    }
  }
  for (const EwCase& cs : kEwCases) {
    if (!only.empty() && only != cs.name) continue;
    ++total;
    try {
      passed += runEw(dev, cs, ncore);
    } catch (const std::exception& e) {
      std::printf("%-18s ERROR %s\n", cs.name, e.what());
    }
  }
  for (const Case& cs : kCases) {
    if (!only.empty() && only != cs.name) continue;
    ++total;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    Conv2dDesc d;
    d.fp16 = true;
    d.in_h = cs.h;
    d.in_w = cs.w;
    d.in_c = cs.c;
    d.out_c = cs.depthwise ? cs.c : cs.oc;
    d.kernel_h = cs.kh;
    d.kernel_w = cs.kw;
    d.stride = cs.stride;
    d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = cs.pad;
    if (cs.deconv) d.pad_top = d.pad_bottom = 0;  // (a 1-D one's padding is along the row)
    d.depthwise = cs.depthwise;
    d.deconv = cs.deconv;
    d.deconv_h = cs.deconv_h;
    d.add = cs.add != 0;
    d.add_mul = cs.add == 2;
    if (cs.act == 1) d.relu = true;
    if (cs.act == 2) {
      d.activation = Activation::kLeakyRelu;
      d.act_alpha = 0.1f;
    }
    if (cs.act >= 4) {
      const Activation acts[] = {Activation::kSilu, Activation::kSigmoid, Activation::kGelu, Activation::kHardSwish};
      d.activation = acts[cs.act - 4];
    }
    const int O = d.out_c, I = cs.depthwise ? 1 : cs.c;
    const size_t wn = size_t(O) * cs.kh * cs.kw * I;
    std::vector<uint16_t> w(wn);
    std::vector<float> wf(wn);
    const float wsc = 1.0f / std::sqrt(float(cs.kh * cs.kw * I));
    for (size_t k = 0; k < wn; ++k) {
      w[k] = toHalf(nd(rng) * wsc);
      wf[k] = fromHalf(w[k]);
    }
    std::vector<float> bias(static_cast<size_t>(O));
    for (float& b : bias) b = nd(rng) * 0.5f;
    if (cs.act == 3) {
      d.prelu.resize(size_t(O));
      for (float& s : d.prelu) s = fromHalf(toHalf(nd(rng) * 0.3f));
    }
    try {
      Conv2d conv(dev, d, reinterpret_cast<const uint8_t*>(w.data()), reinterpret_cast<const int32_t*>(bias.data()),
                  ncore);
      if (dump) {
        std::printf("  regcmd:\n");
        for (uint64_t x : conv.regcmdWords()) std::printf("    %016llx\n", (unsigned long long)x);
      }
      const int H = cs.h, W = cs.w, C = cs.c, OH = d.outH(), OW = d.outW();
      const int C8 = (C + 7) / 8 * 8;
      std::vector<float> x(size_t(H) * W * C);
      for (float& v : x) v = fromHalf(toHalf(nd(rng)));
      Buffer in(dev, std::max(conv.inputBytes(), size_t(C8) * H * W * 2) + 4096, Buffer::kCacheable, coreMaskOf(ncore, dev));
      Buffer out(dev, conv.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(ncore, dev));
      uint16_t* ip = in.as<uint16_t>();
      std::fill(ip, ip + in.size() / 2, uint16_t(nan_slack ? 0x7e00 : 0));
      // Padding channels of the last atom are part of the tensor: zero.
      for (size_t k = 0; k < size_t((C + 7) / 8) * 8 * H * W; ++k) ip[k] = 0;
      for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
          for (int xx = 0; xx < W; ++xx)
            ip[((size_t(c / 8) * H + y) * W + xx) * 8 + c % 8] = toHalf(x[(size_t(y) * W + xx) * C + c]);
      in.syncToDevice();
      out.syncToDevice();
      conv.bindInput(&in);
      conv.bindOutput(&out);
      // The addend: random values in the output's layout ([C/8][OH][OW][8]).
      std::unique_ptr<Buffer> addb;
      std::vector<float> av;
      if (cs.add) {
        addb = std::make_unique<Buffer>(dev, conv.addendBytes() + 4096, Buffer::kCacheable, coreMaskOf(ncore, dev));
        uint16_t* ap = addb->as<uint16_t>();
        av.resize(conv.addendBytes() / 2);
        for (size_t k = 0; k < av.size(); ++k) av[k] = fromHalf(ap[k] = toHalf(nd(rng)));
        addb->syncToDevice();
        conv.bindAddend(addb.get());
      }
      conv.run();
      out.syncFromDevice();
      const uint16_t* op = out.as<const uint16_t>();
      double worst = 0, worst_ref = 0;
      int bad = 0;
      for (int o = 0; o < O; ++o)
        for (int y = 0; y < OH; ++y)
          for (int xx = 0; xx < OW; ++xx) {
            double acc = bias[size_t(o)];
            // Transposed: the convolution over the input with zeros between
            // pixels, padded by k - 1.
            auto at = [&](int o2, int k, int K, int s) {
              if (!cs.deconv) return o2 * cs.stride - cs.pad + k;
              const int z = o2 - (K - 1 - (K > 1 && cs.deconv_h == 1 ? cs.pad : 0)) + k;
              return z < 0 || z % s ? -1 : z / s;
            };
            for (int i = 0; i < cs.kh; ++i)
              for (int j = 0; j < cs.kw; ++j) {
                const int iy = at(y, i, cs.kh, cs.deconv_h ? cs.deconv_h : cs.deconv), ix = at(xx, j, cs.kw, cs.deconv);
                if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                if (cs.depthwise) {
                  acc += double(x[(size_t(iy) * W + ix) * C + o]) * wf[(size_t(i) * cs.kw + j) * C + o];
                } else {
                  const float* xp = &x[(size_t(iy) * W + ix) * C];
                  const float* wp = &wf[((size_t(o) * cs.kh + i) * cs.kw + j) * I];
                  for (int c = 0; c < C; ++c) acc += double(xp[c]) * wp[c];
                }
              }
            if (cs.add) {
              const double a = av[((size_t(o / 8) * OH + y) * OW + xx) * 8 + o % 8];
              acc = cs.add == 2 ? acc * a : acc + a;
            }
            if (cs.act == 1) acc = std::max(acc, 0.0);
            if (cs.act == 2 && acc < 0) acc *= 0.1;
            if (cs.act == 3 && acc < 0) acc *= d.prelu[size_t(o)];
            if (cs.act == 4) acc = acc / (1.0 + std::exp(-acc));
            if (cs.act == 5) acc = 1.0 / (1.0 + std::exp(-acc));
            if (cs.act == 6) acc = 0.5 * acc * (1.0 + std::erf(acc / std::sqrt(2.0)));
            if (cs.act == 7) acc = acc * std::min(1.0, std::max(0.0, acc / 6.0 + 0.5));
            const uint16_t raw16 = op[((size_t(o / 8) * OH + y) * OW + xx) * 8 + o % 8];
            // Through the lookup table the output holds the table's integers:
            // in units of its output step.
            const double got = cs.act >= 4 ? double(fromHalf(raw16)) * conv.lutTable().out_step : fromHalf(raw16);
            const double err = std::fabs(got - acc);
            static int shown = 0;
            if (std::getenv("RCDL_F16DIAG") && shown < 12 && o < 2) {
              ++shown;
              double pre = bias[size_t(o)];
              for (int i = 0; i < cs.kh; ++i)
                for (int j = 0; j < cs.kw; ++j) {
                  const int iy = y * cs.stride - cs.pad + i, ix = xx * cs.stride - cs.pad + j;
                  if (iy < 0 || iy >= H || ix < 0 || ix >= W || cs.depthwise) continue;
                  const float* xp = &x[(size_t(iy) * W + ix) * C];
                  const float* wp = &wf[((size_t(o) * cs.kh + i) * cs.kw + j) * I];
                  for (int c = 0; c < C; ++c) pre += double(xp[c]) * wp[c];
                }
              std::printf("  pre %9.4f  want %9.4f  got %9.4f (0x%04x)\n", pre, acc, got, raw16);
            }
            const double tol = 2e-3 * std::max(1.0, std::fabs(acc)) + 1e-2;
            if (err > tol) ++bad;
            if (err > worst) {
              worst = err;
              worst_ref = acc;
            }
          }
      const bool ok = bad == 0;
      passed += ok;
      std::printf("%-16s %3dx%-3d c%-4d->%-4d k%dx%d s%d p%d%s act%d  tasks %d  max|err| %.4g (at %.4g)  %d off  %s\n",
                  cs.name, H, W, C, O, cs.kh, cs.kw, cs.stride, cs.pad, cs.depthwise ? " dw" : "", cs.act,
                  conv.taskCount(), worst, worst_ref, bad, ok ? "PASS" : "FAIL");
    } catch (const std::exception& e) {
      std::printf("%-16s ERROR %s\n", cs.name, e.what());
    }
  }
  std::printf("%d/%d passed\n", passed, total);
  return passed == total ? 0 : 1;
}

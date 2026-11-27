// SPDX-License-Identifier: Apache-2.0
//
// The open NPU backend's float path: fp16 convolutions against a CPU
// reference (inputs and weights rounded to fp16, accumulated in double),
// on one core or all three.
//
//   npu_f16_probe [--core N] [--case NAME]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

using namespace rcdl::npu;

namespace {

struct Case {
  const char* name;
  int h, w, c, oc, kh, kw, stride, pad;
  bool depthwise = false;
  int act = 0;  // 0 none, 1 relu, 2 leaky 0.1, 3 prelu
};

const Case kCases[] = {
    {"rgb_3_64", 128, 128, 3, 64, 3, 3, 1, 1, false, 3},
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
    {"c1x1_2048_64_30x30", 30, 30, 2048, 64, 1, 1, 1, 0},
};

}  // namespace

int main(int argc, char** argv) {
  int core = 0;
  std::string only;
  bool nan_slack = false;  // fill memory past the tensor with NaN: does the NPU read it?
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) core = std::atoi(argv[++i]);
    else if (a == "--case" && i + 1 < argc) only = argv[++i];
    else if (a == "--nan") nan_slack = true;
  }
  const int ncore = core == 3 ? kAllCores : core;
  Device dev = Device::open();
  int passed = 0, total = 0;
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
    d.depthwise = cs.depthwise;
    if (cs.act == 1) d.relu = true;
    if (cs.act == 2) {
      d.activation = Activation::kLeakyRelu;
      d.act_alpha = 0.1f;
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
      const int H = cs.h, W = cs.w, C = cs.c, OH = d.outH(), OW = d.outW();
      const int C8 = (C + 7) / 8 * 8;
      std::vector<float> x(size_t(H) * W * C);
      for (float& v : x) v = fromHalf(toHalf(nd(rng)));
      Buffer in(dev, std::max(conv.inputBytes(), size_t(C8) * H * W * 2) + 4096, Buffer::kCacheable, coreMaskOf(ncore));
      Buffer out(dev, conv.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(ncore));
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
      conv.run();
      out.syncFromDevice();
      const uint16_t* op = out.as<const uint16_t>();
      double worst = 0, worst_ref = 0;
      int bad = 0;
      for (int o = 0; o < O; ++o)
        for (int y = 0; y < OH; ++y)
          for (int xx = 0; xx < OW; ++xx) {
            double acc = bias[size_t(o)];
            for (int i = 0; i < cs.kh; ++i)
              for (int j = 0; j < cs.kw; ++j) {
                const int iy = y * cs.stride - cs.pad + i, ix = xx * cs.stride - cs.pad + j;
                if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                if (cs.depthwise) {
                  acc += double(x[(size_t(iy) * W + ix) * C + o]) * wf[(size_t(i) * cs.kw + j) * C + o];
                } else {
                  const float* xp = &x[(size_t(iy) * W + ix) * C];
                  const float* wp = &wf[((size_t(o) * cs.kh + i) * cs.kw + j) * I];
                  for (int c = 0; c < C; ++c) acc += double(xp[c]) * wp[c];
                }
              }
            if (cs.act == 1) acc = std::max(acc, 0.0);
            if (cs.act == 2 && acc < 0) acc *= 0.1;
            if (cs.act == 3 && acc < 0) acc *= d.prelu[size_t(o)];
            const double got = fromHalf(op[((size_t(o / 8) * OH + y) * OW + xx) * 8 + o % 8]);
            const double err = std::fabs(got - acc);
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

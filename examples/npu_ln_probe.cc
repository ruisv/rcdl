// SPDX-License-Identifier: Apache-2.0
//
// LayerNorm on the NPU, stage by stage, against the CPU: the vendor
// runtime's recipe (its fp16 SigLIP's "exNorm") rebuilt from RCDL's layers.
//
//   -mean   1x1 convolution K -> 1, weights -1/K                    (fp16)
//   d       1x1 convolution 1 -> K, weights 1, + x (EW)             (fp16)
//   d^2     DPU: d * d, written as bf16 (fp16 would overflow)
//   v       1x1 convolution K -> 8 over d^2, weights 1, bias K*eps  (bf16)
//   y0      DPU: int16 bit trick on v's bf16 bits, 0x5f37 - (i >> 1)
//   y       three Newton steps y (1.5 - 0.5 v y^2), DPU only
//   out     1x1 convolution 1 -> K over y, weights sqrt(K), * d (EW)
//
// so out = (x - mean) * sqrt(K) / sqrt(sum d^2 + K eps) = (x - mean) / sqrt(var + eps).
//
//   npu_ln_probe [--core N] [--case NAME]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/eltwise.h"
#include "../src/npu/half.h"

using namespace rcdl::npu;

namespace {

uint16_t toBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
float fromBf16(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Case {
  const char* name;
  int K, M;
  float mean, spread;  // the inputs: mean + spread * N(0, 1), per token a scale in [0.1, 10]
};
const Case kCases[] = {{"siglip_768x196", 768, 196, 0.5f, 2.f}, {"k512x400", 512, 400, -3.f, 1.f},
                       {"k384x50", 384, 50, 20.f, 30.f},     {"k64x1500", 64, 1500, 0.f, 0.05f},
                       {"k256x7", 256, 7, 1.f, 1.f}};

struct T {  // a 16-bit tensor [C/8][1][M][8]
  Buffer buf;
  int c, m;
  T(const Device& dev, int c_, int m_, int core)
      : buf(dev, size_t((c_ + 7) / 8) * 16 * m_ + 4096, Buffer::kCacheable, coreMaskOf(core, dev)), c(c_), m(m_) {}
  uint16_t* p() { return buf.as<uint16_t>(); }
  uint16_t& at(int ch, int k) { return p()[(size_t(ch / 8) * m + k) * 8 + ch % 8]; }
};

double relErr(double got, double want) { return std::fabs(got - want) / std::max(1e-6, std::fabs(want)); }

// wide: the squares, their sum and the first Newton step in bf16 (any range,
// the vendor runtime's); otherwise all in fp16 (inputs under 100), the mean
// of squares taken times s = 4^k, 0x59ba the fp16 constant.
int runCase(const Device& dev, const Case& cs, int core, bool wide) {
  const int K = cs.K, M = cs.M;
  const float eps = 1e-6f;
  std::mt19937 rng(7 + K + M);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(std::log(0.1f), std::log(10.f));
  T X(dev, K, M, core), D(dev, K, M, core), S(dev, K, M, core), O(dev, K, M, core);
  std::vector<float> x(size_t(K) * M);
  for (int k = 0; k < M; ++k) {
    const float s = std::exp(ud(rng));
    for (int c = 0; c < K; ++c) x[size_t(k) * K + c] = fromHalf(X.at(c, k) = toHalf(cs.mean + cs.spread * s * nd(rng)));
  }
  X.buf.syncToDevice();

  auto conv = [&](int ic, int oc, float w, bool bf16, std::vector<float> bias, bool add, bool mul) {
    Conv2dDesc d;
    d.fp16 = true;
    d.bf16 = bf16;
    d.in_h = 1;
    d.in_w = M;
    d.in_c = ic;
    d.out_c = oc;
    d.kernel_h = d.kernel_w = 1;
    d.add = add;
    d.add_mul = mul;
    std::vector<uint16_t> wv(size_t(ic) * oc, bf16 ? toBf16(w) : toHalf(w));
    bias.resize(size_t(oc), 0.f);
    return Conv2d(dev, d, reinterpret_cast<const uint8_t*>(wv.data()), reinterpret_cast<const int32_t*>(bias.data()),
                  core);
  };
  Conv2d cmean = conv(K, 1, -1.f / float(K), false, {}, false, false);
  Conv2d cd = conv(1, K, 1.f, false, {}, true, false);
  // All 8 channels of v's atom are the sum: the Newton steps run on the
  // whole atom, and a padding channel of 0 would become 0x5f37 (1e19), then
  // inf, then (times the broadcast's zero weight) NaN.
  double amax = 0;
  for (float v : x) amax = std::max(amax, double(std::fabs(v)));
  const double sc = wide ? 1.0 : std::pow(4.0, std::floor(std::log(8192.0 / (4.0 * std::max(amax, 1e-3) * std::max(amax, 1e-3))) / std::log(4.0)));
  Conv2d cv = wide ? conv(K, 8, 1.f, true, std::vector<float>(8, float(K) * eps), false, false)
                   : conv(K, 8, float(sc / K), false, std::vector<float>(8, float(eps * sc)), false, false);
  Conv2d cout = conv(1, K, float(wide ? std::sqrt(double(K)) : std::sqrt(sc)), false, {}, true, true);
  Buffer NM(dev, cmean.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  Buffer V(dev, cv.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
  T Y0(dev, 8, M, core), Y1(dev, 8, M, core), Y2(dev, 8, M, core), Y(dev, 8, M, core), T1(dev, 8, M, core),
      T2(dev, 8, M, core);
  T* ys[4] = {&Y0, &Y1, &Y2, &Y};
  for (Buffer* b : {&NM, &V, &D.buf, &S.buf, &O.buf, &Y0.buf, &Y1.buf, &Y2.buf, &Y.buf, &T1.buf, &T2.buf})
    b->syncToDevice();

  cmean.bindInput(&X.buf);
  cmean.bindOutput(&NM);
  cd.bindInput(&NM);
  cd.bindAddend(&X.buf);
  cd.bindOutput(&D.buf);
  DpuOpDesc sq;
  sq.c = K, sq.h = 1, sq.w = M;
  sq.data_format = wide ? 0x68000002 : 0x48000002;  // bf16 out (wide), fp16 in and processing
  sq.ew_cfg = 0x108003c4;       // * the operand
  sq.operand = true;
  DpuOp osq(dev, sq, core);
  osq.bindInput(&D.buf);
  osq.bindOperand(&D.buf);
  osq.bindOutput(&S.buf);
  cv.bindInput(&S.buf);
  cv.bindOutput(&V);
  DpuOpDesc mg;
  mg.c = 8, mg.h = 1, mg.w = M;
  mg.data_format = 0x24000011;  // int16 in, out and processing; BS shift 1
  mg.rdma_mode = 0xf821;
  mg.bs_cfg = 0x42, mg.bs_mul = 0xffff0100;  // * -1, >> 1
  mg.bn_cfg = 0x20050, mg.bn_alu = wide ? 0x5f37 : 0x59ba;  // + the constant
  mg.out_scale = 1;
  DpuOp omg(dev, mg, core);
  omg.bindInput(&V);
  omg.bindOutput(&Y0.buf);
  // Newton: t1 = -0.5 v * y, t2 = t1 * y, y' = (t2 + 1.5) * y.
  auto step = [&](bool bf16y, int which) {
    bf16y = bf16y && wide;
    DpuOpDesc s;
    s.c = 8, s.h = 1, s.w = M;
    s.operand = true;
    s.ew_cfg = 0x108003c4;
    s.data_format = bf16y ? 0x4c000003 : 0x48000002;
    if (which == 0) {
      s.rdma_mode = wide ? 0x1f869 : 0x17849;  // v: bf16 (wide) or fp16 from memory
      s.bs_cfg = 0x42;
      s.bs_mul = bf16y ? 0xbf000000 : 0xb8000000;  // -0.5 (bf16 / fp16)
    } else if (which == 2) {
      s.bs_cfg = 0x20050, s.bs_alu = 0x3fc00000;  // + 1.5 (fp32)
    }
    return DpuOp(dev, s, core);
  };
  std::vector<DpuOp> newton;
  for (int it = 0; it < 3; ++it)
    for (int w = 0; w < 3; ++w) newton.push_back(step(it == 0, w));
  for (int it = 0; it < 3; ++it) {
    T& yin = *ys[it];
    T& yout = *ys[it + 1];
    newton[size_t(it * 3)].bindInput(&V);
    newton[size_t(it * 3)].bindOperand(&yin.buf);
    newton[size_t(it * 3)].bindOutput(&T1.buf);
    newton[size_t(it * 3 + 1)].bindInput(&T1.buf);
    newton[size_t(it * 3 + 1)].bindOperand(&yin.buf);
    newton[size_t(it * 3 + 1)].bindOutput(&T2.buf);
    newton[size_t(it * 3 + 2)].bindInput(&T2.buf);
    newton[size_t(it * 3 + 2)].bindOperand(&yin.buf);
    newton[size_t(it * 3 + 2)].bindOutput(&yout.buf);
  }
  cout.bindInput(&Y.buf);
  cout.bindAddend(&D.buf);
  cout.bindOutput(&O.buf);

  cmean.run();
  cd.run();
  osq.run();
  cv.run();
  omg.run();
  std::vector<double> yerr(3, 0.0);
  for (int it = 0; it < 3; ++it) {
    for (int w = 0; w < 3; ++w) newton[size_t(it * 3 + w)].run();
    T& yo = *ys[it + 1];
    yo.buf.syncFromDevice();
    V.syncFromDevice();
    const uint16_t* vv = V.as<const uint16_t>();
    for (int k = 0; k < M; ++k)
      yerr[size_t(it)] = std::max(yerr[size_t(it)], relErr(fromHalf(yo.at(0, k)), 1.0 / std::sqrt(double(wide ? fromBf16(vv[k * 8]) : fromHalf(vv[k * 8])))));
  }
  cout.run();
  for (Buffer* b : {&NM, &V, &D.buf, &S.buf, &O.buf, &Y0.buf}) b->syncFromDevice();
  if (std::getenv("LN_TIME")) {
    std::printf("  us: mean %.0f (%d tasks)  d %.0f  sq %.0f  var %.0f (%d tasks)  magic %.0f  newton", cmean.lastNpuUs(),
                cmean.taskCount(), cd.lastNpuUs(), osq.lastNpuUs(), cv.lastNpuUs(), cv.taskCount(), omg.lastNpuUs());
    for (auto& o : newton) std::printf(" %.0f", o.lastNpuUs());
    std::printf("  out %.0f\n", cout.lastNpuUs());
  }

  // Stage by stage, each against what the previous NPU stage produced.
  double e_mean = 0, e_d = 0, e_s = 0, e_v = 0, e_y0 = 0, e_out = 0, e_ln = 0, cos_n = 0, cos_a = 0, cos_b = 0;
  const uint16_t* nm = NM.as<const uint16_t>();
  const uint16_t* vv = V.as<const uint16_t>();
  for (int k = 0; k < M; ++k) {
    double m = 0, q = 0;
    for (int c = 0; c < K; ++c) m += x[size_t(k) * K + c];
    m /= K;
    for (int c = 0; c < K; ++c) q += (x[size_t(k) * K + c] - m) * (x[size_t(k) * K + c] - m);
    q /= K;
    e_mean = std::max(e_mean, std::fabs(fromHalf(nm[k * 8]) + m) / (std::sqrt(q) + 1e-6));
    double ss = 0;
    for (int c = 0; c < K; ++c) {
      const double dn = fromHalf(D.at(c, k));
      e_d = std::max(e_d, std::fabs(dn - (x[size_t(k) * K + c] + fromHalf(nm[k * 8]))) / (std::sqrt(q) + 1e-6));
      const double sv = wide ? fromBf16(S.at(c, k)) : fromHalf(S.at(c, k));
      e_s = std::max(e_s, relErr(sv, dn * dn) * (dn * dn > 1e-30));
      ss += sv;
    }
    const double vk = wide ? fromBf16(vv[k * 8]) : fromHalf(vv[k * 8]);
    e_v = std::max(e_v, relErr(vk, wide ? ss + K * double(eps) : (ss / K + eps) * sc));
    e_y0 = std::max(e_y0, relErr(wide ? fromBf16(Y0.at(0, k)) : fromHalf(Y0.at(0, k)), 1.0 / std::sqrt(vk)));
    const double r = 1.0 / std::sqrt(q + eps);
    for (int c = 0; c < K; ++c) {
      const double want = (x[size_t(k) * K + c] - m) * r, got = fromHalf(O.at(c, k));
      const double expect = fromHalf(D.at(c, k)) * (wide ? std::sqrt(double(K)) : std::sqrt(sc)) * fromHalf(Y.at(0, k));
      e_out = std::max(e_out, std::fabs(got - expect) / (std::fabs(expect) + 1e-3));
      if (std::getenv("LN_DIAG") && k < 2 && c < 3)
        std::printf("  k %d c %d: d %g y %g expect %g got %g (0x%04x) want %g\n", k, c, fromHalf(D.at(c, k)),
                    fromHalf(Y.at(0, k)), expect, got, O.at(c, k), want);
      e_ln = std::max(e_ln, std::fabs(got - want));
      cos_n += got * want, cos_a += got * got, cos_b += want * want;
    }
  }
  const double cs_ = cos_n / std::sqrt(cos_a * cos_b + 1e-300);
  const bool ok = cs_ > 0.99999 && e_ln < 0.05;
  std::printf("%-16s %s K %4d M %4d | -mean %.1e  d %.1e  d^2 %.1e  v %.1e  y0 %.3f  y %.1e %.1e %.1e  out %.1e | "
              "LN max|err| %.4f cos %.7f  %s\n",
              cs.name, wide ? "bf16" : "fp16", K, M, e_mean, e_d, e_s, e_v, e_y0, yerr[0], yerr[1], yerr[2], e_out, e_ln, cs_,
              ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  int core = 0;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) core = std::atoi(argv[++i]);
    else if (a == "--case" && i + 1 < argc) only = argv[++i];
  }
  try {
    Device dev = Device::open();
    int ran = 0, passed = 0;
    for (const Case& cs : kCases) {
      if (!only.empty() && only != cs.name) continue;
      for (bool wide : {true, false}) {
        // fp16 sums: inputs whose squares fit (|x| under 100)
        if (!wide && std::fabs(cs.mean) + 4 * cs.spread * 10 > 100) continue;
        ++ran;
        try {
          passed += runCase(dev, cs, core, wide);
        } catch (const std::exception& e) {
          std::printf("%-16s ERROR %s\n", cs.name, e.what());
        }
      }
    }
    std::printf("%d/%d passed\n", passed, ran);
    return passed == ran ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

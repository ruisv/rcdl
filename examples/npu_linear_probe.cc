// SPDX-License-Identifier: Apache-2.0
//
// Linear layers over a few tokens (a language model's decode step, M = 1,
// and short prefill blocks), fp16 and int8, run in a given order in one
// process and each checked against a CPU reference: layers of different
// precisions and shapes leave the NPU in different states, and a layer has
// to be right whatever ran before it.
//
//   npu_linear_probe [--core N] [--repeat R] [--time] [--dump] STEP...
//
// A STEP is PREC:K:N[:M]: f (fp16), i (int8 weights per output channel,
// symmetric, and a symmetric input, int8 out) or w (the same int8 product
// with the accumulator out as float32, Conv2dDesc::float_output: checked bit
// for bit against the integer sum) or q (int4 weights per output channel and
// int4 inputs, Conv2dDesc::int4, the int16 sum bit for bit: K up to 512 keeps
// it from saturating), K inputs, N outputs, M tokens (1).
// The layer of a given step is built once and reused when it comes again.
// --time also reports each layer's NPU time (median of R runs) and the
// bytes of weights it reads per second. --dump prints each layer's register
// commands instead of running it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

using namespace rcdl::npu;

namespace {

struct Layer {
  bool fp16 = true;
  bool f32 = false;            // int8 in, float32 accumulator out
  bool i4 = false;             // int4 in, int16 sum out
  std::vector<int64_t> iacc;   // its exact integer sums, [M][N]
  int K = 0, N = 0, M = 1;
  std::unique_ptr<Conv2d> conv;
  std::unique_ptr<Buffer> in, out;
  std::vector<double> ref;      // the expected output, real values, [M][N]
  std::vector<double> mag;      // sum |x_k w_k| per output: the scale of its accumulation
  std::vector<float> wscale;    // int8: per output channel
  float in_scale = 0, out_scale = 0;
};

// The NPU layout of an [M][C] token tensor: [C/atom][M][atom].
size_t at(int m, int c, int M, int atom) { return (size_t(c / atom) * M + m) * atom + c % atom; }

std::unique_ptr<Layer> build(const Device& dev, bool fp16, bool f32, bool i4, int K, int N, int M, int core,
                             std::mt19937& rng) {
  auto L = std::make_unique<Layer>();
  L->fp16 = fp16;
  L->f32 = f32;
  L->i4 = i4;
  L->K = K;
  L->N = N;
  L->M = M;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(size_t(M) * K), w(size_t(N) * K);
  for (float& v : x) v = nd(rng);
  const float ws = 1.f / std::sqrt(float(K));
  for (float& v : w) v = nd(rng) * ws;

  Conv2dDesc d;
  d.in_h = 1;
  d.in_w = M;
  d.in_c = K;
  d.out_c = N;
  d.kernel_h = d.kernel_w = 1;
  d.fp16 = fp16;
  std::vector<double> xr(x.begin(), x.end()), wr(w.begin(), w.end());
  if (fp16) {
    std::vector<uint16_t> wh(w.size());
    for (size_t k = 0; k < w.size(); ++k) wr[k] = fromHalf(wh[k] = toHalf(w[k]));
    std::vector<float> bias(size_t(N), 0.f);
    L->conv = std::make_unique<Conv2d>(dev, d, reinterpret_cast<const uint8_t*>(wh.data()),
                                       reinterpret_cast<const int32_t*>(bias.data()), core);
  } else {
    // Symmetric: zero points 128 in the uint8 domain.
    float xmax = 0;
    for (float v : x) xmax = std::max(xmax, std::fabs(v));
    const float qmax = i4 ? 7.f : 127.f;
    L->in_scale = xmax / qmax;
    L->out_scale = 4.f / 127.f;
    d.input = {L->in_scale, 128};
    d.output = {L->out_scale, 128};
    d.weight = {1.f, 128};
    L->wscale.resize(size_t(N));
    std::vector<uint8_t> wq(w.size());
    for (int n = 0; n < N; ++n) {
      float m = 0;
      for (int k = 0; k < K; ++k) m = std::max(m, std::fabs(w[size_t(n) * K + k]));
      const float s = m / qmax;
      L->wscale[size_t(n)] = s;
      for (int k = 0; k < K; ++k) {
        const int q = int(std::lround(w[size_t(n) * K + k] / s));
        wq[size_t(n) * K + k] = uint8_t(std::clamp(q, -int(qmax), int(qmax)) + 128);
        wr[size_t(n) * K + k] = double(q) * s;
      }
    }
    if (i4)
      d.int4 = true;
    else if (f32)
      d.float_output = true;  // (the scales are the reader's)
    else
      d.weight_scales = L->wscale;
    for (size_t k = 0; k < x.size(); ++k) {
      const int q = std::clamp(int(std::lround(x[k] / L->in_scale)), i4 ? -8 : -127, int(qmax));
      xr[k] = double(q) * L->in_scale;
    }
    L->conv = std::make_unique<Conv2d>(dev, d, wq.data(), nullptr, core);
  }
  const uint32_t mask = coreMaskOf(core, dev);
  L->in = std::make_unique<Buffer>(dev, L->conv->inputBytes() + 4096, Buffer::kCacheable, mask);
  // (int4: the NPU reads past the tensor; a mapped guard after the output)
  L->out = std::make_unique<Buffer>(dev, L->conv->outputBytes() + (i4 ? 256 * 1024 : 4096), Buffer::kCacheable, mask);
  const int atom = fp16 ? 8 : i4 ? 32 : 16;
  if (fp16) {
    uint16_t* p = L->in->as<uint16_t>();
    std::fill(p, p + L->in->size() / 2, uint16_t(0));
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) p[at(m, k, M, atom)] = toHalf(float(xr[size_t(m) * K + k]));
    for (size_t k = 0; k < xr.size(); ++k) xr[k] = fromHalf(toHalf(float(xr[k])));
  } else if (i4) {  // two a byte, the lower channel in the low nibble
    uint8_t* p = L->in->as<uint8_t>();
    std::fill(p, p + L->in->size(), uint8_t(0));
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) {
        const size_t e = at(m, k, M, atom);
        const int v = int(std::lround(xr[size_t(m) * K + k] / L->in_scale)) & 0xf;
        p[e / 2] = uint8_t(e & 1 ? (p[e / 2] & 0x0f) | (v << 4) : (p[e / 2] & 0xf0) | v);
      }
  } else {
    int8_t* p = L->in->as<int8_t>();
    std::fill(p, p + L->in->size(), int8_t(0));
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k)
        p[at(m, k, M, atom)] = int8_t(std::lround(xr[size_t(m) * K + k] / L->in_scale));
  }
  L->in->syncToDevice();
  L->out->syncToDevice();
  L->conv->bindInput(L->in.get());
  L->conv->bindOutput(L->out.get());
  L->ref.assign(size_t(M) * N, 0.0);
  L->mag.assign(size_t(M) * N, 0.0);
  if (f32 || i4) {
    L->iacc.assign(size_t(M) * N, 0);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        int64_t acc = 0;
        for (int k = 0; k < K; ++k)
          acc += std::lround(xr[size_t(m) * K + k] / L->in_scale) *
                 int64_t(std::lround(wr[size_t(n) * K + k] / L->wscale[size_t(n)]));
        L->iacc[size_t(m) * N + n] = acc;
      }
  }
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0, a = 0;
      for (int k = 0; k < K; ++k) {
        const double t = xr[size_t(m) * K + k] * wr[size_t(n) * K + k];
        acc += t;
        a += std::fabs(t);
      }
      L->ref[size_t(m) * N + n] = acc;
      L->mag[size_t(m) * N + n] = a;
    }
  return L;
}

// fp16: the distance in units in the last place between the NPU's value
// and the exact result rounded to fp16 (adjacent fp16 bit patterns of one
// sign are one apart).
int ulps(uint16_t a, uint16_t b) {
  auto key = [](uint16_t h) { return h & 0x8000 ? -int(h & 0x7fff) : int(h); };
  return std::abs(key(a) - key(b));
}

// Off values: fp16 more than one unit in the last place from the exact
// result (rounded to fp16) plus one float32 rounding at the magnitude of
// its terms (2^-24 sum |x_k w_k|: the NPU accumulates in float32, so an
// output that nearly cancels to 0 can be a few of its own, tiny, units
// off); int8 more than one output step from the float result (rounded,
// saturated). *worst: the largest distance in units (fp16: in the last
// place); *over1: fp16 values more than one unit off at all.
int check(Layer& L, double* worst, int* over1) {
  L.out->syncFromDevice();
  int bad = 0;
  *worst = 0;
  const int atom = L.fp16 ? 8 : 16;
  for (int m = 0; m < L.M; ++m)
    for (int n = 0; n < L.N; ++n) {
      const double r = L.ref[size_t(m) * L.N + n];
      double got, err;
      if (L.fp16) {
        const uint16_t h = L.out->as<const uint16_t>()[at(m, n, L.M, atom)];
        got = fromHalf(h);
        err = std::isnan(got) ? 1e9 : ulps(h, toHalf(float(r)));
        const uint16_t e = toHalf(float(r));
        const double unit = std::fabs(double(fromHalf(uint16_t(e + 1))) - fromHalf(e));
        const bool off = !(std::fabs(got - r) <= unit + std::ldexp(L.mag[size_t(m) * L.N + n], -24));
        *over1 += err > 1;
        bad += off;
        static int shown = 0;
        if (err > 1 && std::getenv("RCDL_LINEAR_SHOW") && shown++ < 8)
          std::printf("  [%d][%d] exact %.8g npu %.8g (%g ulp, terms %.3g)\n", m, n, r, got, err,
                      L.mag[size_t(m) * L.N + n]);
      } else if (L.i4) {
        // Bit for bit: the integer sum as int16.
        got = L.out->as<const int16_t>()[at(m, n, L.M, 8)];
        err = std::fabs(got - double(L.iacc[size_t(m) * L.N + n]));
        bad += err != 0;
        static int shown4 = 0;
        if (err != 0 && std::getenv("RCDL_LINEAR_SHOW") && shown4++ < 8)
          std::printf("  [%d][%d] int %lld npu %g\n", m, n, (long long)L.iacc[size_t(m) * L.N + n], got);
      } else if (L.f32) {
        // Bit for bit: the integer sum, as float32 (exact below 2^24).
        got = L.out->as<const float>()[at(m, n, L.M, 4)];
        const double want = double(float(L.iacc[size_t(m) * L.N + n]));
        err = std::isnan(got) ? 1e9 : std::fabs(got - want);
        bad += err != 0;
        static int shown = 0;
        if (err != 0 && std::getenv("RCDL_LINEAR_SHOW") && shown++ < 8)
          std::printf("  [%d][%d] int %lld npu %.9g\n", m, n, (long long)L.iacc[size_t(m) * L.N + n], got);
      } else {
        const int q = L.out->as<const int8_t>()[at(m, n, L.M, atom)];
        const double want = std::clamp(double(std::lround(r / L.out_scale)), -128.0, 127.0);
        err = std::fabs(q - want);
        bad += err > 1;
      }
      *worst = std::max(*worst, err);
    }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  int core = 0, repeat = 1;
  bool timing = false, dump = false;
  std::vector<std::string> steps;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) core = std::atoi(argv[++i]);
    else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
    else if (a == "--time") timing = true;
    else if (a == "--dump") dump = true;
    else steps.push_back(a);
  }
  if (steps.empty()) {
    std::fprintf(stderr, "usage: %s [--core N] [--repeat R] [--time] PREC:K:N[:M]...\n", argv[0]);
    return 2;
  }
  const int ncore = core == 3 ? kAllCores : core;
  Device dev = Device::open();
  std::mt19937 rng(2026);
  std::map<std::string, std::unique_ptr<Layer>> layers;
  int fails = 0, runs = 0;
  for (const std::string& s : steps) {
    char p = 0;
    int K = 0, N = 0, M = 1;
    if (std::sscanf(s.c_str(), "%c:%d:%d:%d", &p, &K, &N, &M) < 3 || (p != 'f' && p != 'i' && p != 'w' && p != 'q')) {
      std::fprintf(stderr, "bad step %s\n", s.c_str());
      return 2;
    }
    const std::string key = std::string(1, p) + ":" + std::to_string(K) + ":" + std::to_string(N) + ":" + std::to_string(M);
    try {
      auto& L = layers[key];
      if (!L) L = build(dev, p == 'f', p == 'w', p == 'q', K, N, M, ncore, rng);
      if (dump) {
        std::printf("%s\n", key.c_str());
        const auto words = L->conv->regcmdWords();
        for (uint64_t x : words) std::printf("    %016llx\n", (unsigned long long)x);
        continue;
      }
      std::vector<double> us;
      int bad = 0, over1 = 0;
      double worst = 0;
      for (int r = 0; r < repeat; ++r) {
        L->conv->run();
        us.push_back(L->conv->lastNpuUs());
        double w = 0;
        int o1 = 0;
        const int b = check(*L, &w, &o1);
        bad = std::max(bad, b);
        over1 = std::max(over1, o1);
        worst = std::max(worst, w);
      }
      ++runs;
      fails += bad != 0;
      std::sort(us.begin(), us.end());
      const double med = us[us.size() / 2];
      const double bytes = double(K) * N * (p == 'f' ? 2 : p == 'q' ? 0.5 : 1);
      std::printf("%-16s tasks %d  max %s %.4g", key.c_str(), L->conv->taskCount(),
                  p == 'f' ? "ulp" : p == 'w' || p == 'q' ? "abs" : "step", worst);
      if (p == 'f') std::printf(" (%d over 1)", over1);
      std::printf("  %d off  %s", bad, bad ? "FAIL" : "PASS");
      if (timing) std::printf("  npu %.1f us (min %.1f)  %.1f GB/s", med, us.front(), bytes / med / 1e3);
      std::printf("\n");
    } catch (const std::exception& e) {
      ++runs;
      ++fails;
      std::printf("%-16s ERROR %s\n", key.c_str(), e.what());
    }
  }
  std::printf("%d/%d passed\n", runs - fails, runs);
  return fails ? 1 : 0;
}

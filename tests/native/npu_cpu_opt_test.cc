// Native unit tests for src/npu/cpu_opt.h and src/npu/layout.h: the fused kernels give the unfused
// steps' results bit for bit, and the NEON loops the scalar ones'. Compiles on an x86_64 host (scalar
// fallback) and on aarch64 (NEON).
#include "cpu_opt.h"
#include "layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rcdl::npu;

namespace {

int failures = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++failures;
  }
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

// Activations with a few large outliers, as transformer rows have.
std::vector<float> rows(std::mt19937& rng, size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  for (size_t k = 0; k < n / 64 + 1; ++k) v[rng() % n] *= 30.f;
  return v;
}

// The unfused chain's factor, step by step as the CPU kernels compute it: Pow(x, 2) in float,
// ReduceMean in order in double, Add(eps), Sqrt and Div(num, .) in float.
std::vector<float> chainFactor(const std::vector<float>& x, size_t M, size_t D, float eps, float num) {
  std::vector<float> sq(M * D), mean(M), f(M);
  for (size_t i = 0; i < M * D; ++i) sq[i] = x[i] * x[i];
  for (size_t m = 0; m < M; ++m) {
    double s = 0.0;
    for (size_t j = 0; j < D; ++j) s += double(sq[m * D + j]);
    s /= double(D);
    mean[m] = float(s);
  }
  for (size_t m = 0; m < M; ++m) {
    const float a = mean[m] + eps;
    const float q = std::sqrt(a);
    f[m] = num / q;
  }
  return f;
}

bool same(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

void testRmsScaleAndNorm() {
  std::mt19937 rng(42);
  for (size_t D : {1, 3, 7, 16, 64, 1024, 1029, 1152}) {
    for (size_t M : {1, 7, 8, 13, 37}) {
      for (float num : {1.f, 2.f}) {
        const float eps = 1e-6f;
        const std::vector<float> x = rows(rng, M * D, 1.f + float(D % 5)), w = rows(rng, D, 1.f);
        const std::vector<float> f = chainFactor(x, M, D, eps, num);
        std::vector<float> r(M);
        cpu_opt::rmsScaleRows(x.data(), r.data(), D, 0, M, eps, num);
        check(same(f.data(), r.data(), M * sizeof(float)), "rmsScaleRows: the unfused chain's factors");

        std::vector<float> ref(M * D), y(M * D);  // Mul(x, factor), then Mul(., w)
        for (size_t m = 0; m < M; ++m)
          for (size_t j = 0; j < D; ++j) {
            const float t = x[m * D + j] * f[m];
            ref[m * D + j] = t * w[j];
          }
        cpu_opt::rmsNormRows(x.data(), w.data(), y.data(), D, 0, M, eps, num);
        check(same(ref.data(), y.data(), M * D * sizeof(float)), "rmsNormRows: the unfused chain's rows");
        std::vector<float> ip = x;
        cpu_opt::rmsNormRows(ip.data(), w.data(), ip.data(), D, 0, M, eps, num);
        check(same(ref.data(), ip.data(), M * D * sizeof(float)), "rmsNormRows in place");
        // a range of rows only, as parallelFor hands them out
        std::vector<float> part(M * D, 0.f);
        cpu_opt::rmsNormRows(x.data(), w.data(), part.data(), D, M / 3, M, eps, num);
        check(same(ref.data() + (M / 3) * D, part.data() + (M / 3) * D, (M - M / 3) * D * sizeof(float)),
              "rmsNormRows over a range of rows");
      }
    }
  }
}

void testRmsNormToNpuF16() {
  std::mt19937 rng(99);
  const float eps = 1e-5f;
  for (size_t C : {1, 8, 13, 64, 1024, 1152}) {
    for (size_t HW : {1, 7, 19, 40}) {
      const size_t G = (C + 7) / 8;
      const std::vector<float> x = rows(rng, HW * C, 2.f), w = rows(rng, C, 1.f);
      const std::vector<float> f = chainFactor(x, HW, C, eps, 1.f);
      for (float inv_s : {1.f, 0.5f, 0.3f}) {
        // the unfused norm's rows, then CpuToNpu: x 1 / scale, fp16, [C/8][HW][8] with zero padding
        std::vector<uint16_t> ref(G * HW * 8, 0), got(G * HW * 8, 0xbeef);
        for (size_t m = 0; m < HW; ++m)
          for (size_t c = 0; c < C; ++c) {
            const float t = x[m * C + c] * f[m];
            const float y = t * w[c];
            ref[((c / 8) * HW + m) * 8 + c % 8] = toHalf(y * inv_s);
          }
        cpu_opt::rmsNormToNpuF16Rows(x.data(), w.data(), got.data(), HW, C, 0, HW, eps, 1.f, inv_s);
        check(same(ref.data(), got.data(), ref.size() * sizeof(uint16_t)), "rmsNormToNpuF16Rows: the unfused chain's fp16");
      }
    }
  }
}

void testBinaryOps() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(0.5f, 4.f);
  for (int64_t n : {1, 3, 4, 15, 16, 17, 64, 257}) {
    std::vector<float> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      a[static_cast<size_t>(i)] = dist(rng);
      b[static_cast<size_t>(i)] = dist(rng);
    }
    std::vector<float> got(static_cast<size_t>(n)), ref(static_cast<size_t>(n));

    cpu_opt::vecBinary<cpu_opt::BinOp::kAdd>(a.data(), b.data(), got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] + b[static_cast<size_t>(i)];
    check(maxAbsDiff(ref, got) == 0.f, "vecBinary kAdd");

    cpu_opt::vecBinary<cpu_opt::BinOp::kMul>(a.data(), b.data(), got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] * b[static_cast<size_t>(i)];
    check(maxAbsDiff(ref, got) == 0.f, "vecBinary kMul");

    cpu_opt::vecBinary<cpu_opt::BinOp::kSub>(a.data(), b.data(), got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] - b[static_cast<size_t>(i)];
    check(maxAbsDiff(ref, got) == 0.f, "vecBinary kSub");

    cpu_opt::vecBinary<cpu_opt::BinOp::kDiv>(a.data(), b.data(), got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] / b[static_cast<size_t>(i)];
    check(maxAbsDiff(ref, got) == 0.f, "vecBinary kDiv");

    cpu_opt::vecBinaryScalarR<cpu_opt::BinOp::kMul>(a.data(), 2.25f, got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] * 2.25f;
    check(maxAbsDiff(ref, got) == 0.f, "vecBinaryScalarR kMul");

    cpu_opt::vecBinaryScalarL<cpu_opt::BinOp::kSub>(3.5f, b.data(), got.data(), n);
    for (int64_t i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = 3.5f - b[static_cast<size_t>(i)];
    check(maxAbsDiff(ref, got) == 0.f, "vecBinaryScalarL kSub");
  }
}

void testRowsLayoutRoundtrip() {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  for (size_t C : {1, 7, 8, 16, 64, 1024}) {
    const size_t HW = 19;
    const size_t G = (C + 7) / 8;
    std::vector<float> x(HW * C), y(HW * C, 0.f);
    for (float& v : x) v = dist(rng);
    for (float s : {1.f, 0.25f}) {
      std::vector<uint16_t> buf(G * HW * 8, 0xbeef);
      layout::rowsFloatToHalf(x.data(), buf.data(), HW, C, 0, HW, 1.f / s);
      layout::rowsHalfToFloat(buf.data(), y.data(), HW, C, 0, HW, s);
      // Compare against scalar fp16 roundtrip.
      float max_d = 0.f;
      for (size_t i = 0; i < HW * C; ++i) {
        const float expected = fromHalf(toHalf(x[i] / s)) * s;
        max_d = std::max(max_d, std::fabs(y[i] - expected));
      }
      check(max_d == 0.f, "rowsFloatToHalf/rowsHalfToFloat bit-exact");
    }
  }
}

void testRowsHalfToFloatBinOp() {
  std::mt19937 rng(888);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  for (size_t C : {1, 8, 13, 64, 1024}) {
    const size_t HW = 19;
    const size_t G = (C + 7) / 8;
    std::vector<float> x(HW * C), a(HW * C);
    for (float& v : x) v = dist(rng);
    for (float& v : a) v = dist(rng);
    for (float s : {1.f, 0.5f}) {
      std::vector<uint16_t> buf(G * HW * 8, 0);
      layout::rowsFloatToHalf(x.data(), buf.data(), HW, C, 0, HW, 1.f / s);
      std::vector<float> y_add(HW * C), y_mul(HW * C), y_ip = a;
      cpu_opt::rowsHalfToFloatBinOp<cpu_opt::BinOp::kAdd>(buf.data(), a.data(), y_add.data(), HW, C, 0, HW, s);
      cpu_opt::rowsHalfToFloatBinOp<cpu_opt::BinOp::kMul>(buf.data(), a.data(), y_mul.data(), HW, C, 0, HW, s);
      cpu_opt::rowsHalfToFloatBinOp<cpu_opt::BinOp::kAdd>(buf.data(), y_ip.data(), y_ip.data(), HW, C, 0, HW, s);
      std::vector<float> ref_add(HW * C), ref_mul(HW * C);
      for (size_t i = 0; i < HW * C; ++i) {
        const float v = fromHalf(toHalf(x[i] / s)) * s;
        ref_add[i] = a[i] + v;
        ref_mul[i] = a[i] * v;
      }
      check(maxAbsDiff(ref_add, y_add) == 0.f, "rowsHalfToFloatBinOp kAdd bit-exact");
      check(maxAbsDiff(ref_mul, y_mul) == 0.f, "rowsHalfToFloatBinOp kMul bit-exact");
      check(maxAbsDiff(ref_add, y_ip) == 0.f, "rowsHalfToFloatBinOp kAdd in-place bit-exact");
    }
  }
}

void testTransposeSwap2D() {
  const int64_t A = 37, B = 16, D = 64;
  std::vector<float> x(static_cast<size_t>(A * B * D));
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(i % 997) * 0.1f;
  std::vector<float> got(x.size(), 0.f), ref(x.size(), 0.f);
  cpu_opt::transposeSwap2DBlocks(x.data(), got.data(), A, B, D, 0, B);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t a = 0; a < A; ++a)
      for (int64_t d = 0; d < D; ++d)
        ref[static_cast<size_t>((b * A + a) * D + d)] = x[static_cast<size_t>((a * B + b) * D + d)];
  check(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "transposeSwap2DBlocks bit-exact");
}

// A group normalisation's sums, eight groups side by side: the values of the plain loop over each group.
void testGroupStats() {
  std::mt19937 r(5);
  bool ok = true;
  for (int t = 0; t < 600; ++t) {
    const int64_t cg = 1 + int64_t(r() % 4), S = 1 + int64_t(r() % 70), len = cg * S, n = 1 + int64_t(r() % 8);
    const int64_t groups = t % 2 ? cpu_opt::kStatGroups : n;
    std::normal_distribution<float> g(t % 5 == 1 ? 1e4f : 0.f, t % 5 == 2 ? 1e-20f : 3.f);
    std::vector<float> x(size_t(groups * len)), m(static_cast<size_t>(S));
    for (float& f : x) f = t % 5 == 3 && r() % 40 == 0 ? 1e30f : g(r);
    for (float& f : m) f = r() % 4 ? 1.f : (r() % 2 ? 0.f : 0.37f);
    const float* M = r() % 2 ? m.data() : nullptr;
    const double count = t % 50 == 0 ? 0.0 : double(len);
    double s[cpu_opt::kStatGroups], v[cpu_opt::kStatGroups];
    cpu_opt::groupStats(x.data(), groups, cg, S, M, count, s, v);
    for (int64_t i = 0; i < groups; ++i) {
      double a = 0, b = 0;
      const float* p = x.data() + i * len;
      for (int64_t c = 0; c < cg; ++c)
        for (int64_t k = 0; k < S; ++k) a = std::fma(double(p[c * S + k]), double(M ? M[k] : 1.f), a);
      const double mean = count > 0 ? a / count : 0.0;
      for (int64_t c = 0; c < cg; ++c)
        for (int64_t k = 0; k < S; ++k) {
          const double d = (double(p[c * S + k]) - mean) * (M ? M[k] : 1.f);
          b = std::fma(d, d, b);
        }
      ok = ok && same(&a, &s[i], sizeof a) && same(&b, &v[i], sizeof b);
    }
  }
  check(ok, "groupStats bit-exact");
}

}  // namespace

int main() {
  testRmsScaleAndNorm();
  testRmsNormToNpuF16();
  testBinaryOps();
  testRowsLayoutRoundtrip();
  testRowsHalfToFloatBinOp();
  testTransposeSwap2D();
  testGroupStats();
  if (failures == 0) {
    std::printf("npu_cpu_opt_test: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "npu_cpu_opt_test: %d FAILED\n", failures);
  return 1;
}

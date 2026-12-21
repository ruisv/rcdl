// Native unit tests for src/npu/cpu_opt.h and src/npu/layout.h (NEON fast paths vs scalar reference).
// Compiles cleanly on both x86_64 host (scalar fallback) and aarch64 RK3588 (ARM NEON).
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

void testRmsScaleAndNorm() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-3.f, 3.f);
  const float eps = 1e-6f;
  for (size_t D : {1, 7, 16, 64, 1024, 1029}) {
    const size_t M = 13;
    std::vector<float> x(M * D), w(D);
    for (float& v : x) v = dist(rng);
    for (float& v : w) v = dist(rng);

    std::vector<float> r_ref(M), r_got(M);
    cpu_opt::rmsScaleRowsScalar(x.data(), r_ref.data(), D, 0, M, eps, 1.f);
    cpu_opt::rmsScaleRows(x.data(), r_got.data(), D, 0, M, eps, 1.f);
    check(maxAbsDiff(r_ref, r_got) <= 1e-5f, "rmsScaleRows parity");

    std::vector<float> y_ref(M * D), y_got(M * D);
    cpu_opt::rmsNormRowsScalar(x.data(), w.data(), y_ref.data(), D, 0, M, eps, 1.f);
    cpu_opt::rmsNormRows(x.data(), w.data(), y_got.data(), D, 0, M, eps, 1.f);
    check(maxAbsDiff(y_ref, y_got) <= 1e-5f, "rmsNormRows parity");

    // In-place safety check (y == x).
    std::vector<float> x_ip = x;
    cpu_opt::rmsNormRows(x_ip.data(), w.data(), x_ip.data(), D, 0, M, eps, 1.f);
    check(maxAbsDiff(y_ref, x_ip) <= 1e-5f, "rmsNormRows in-place parity");
  }
}

void testRmsNormToNpuF16() {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  const float eps = 1e-5f;
  for (size_t C : {1, 8, 13, 64, 1024}) {
    const size_t HW = 19;
    const size_t G = (C + 7) / 8;
    std::vector<float> x(HW * C), w(C);
    for (float& v : x) v = dist(rng);
    for (float& v : w) v = dist(rng);
    for (float inv_s : {1.f, 0.5f}) {
      std::vector<uint16_t> ref(G * HW * 8, 0xbeef), got(G * HW * 8, 0xbeef);
      cpu_opt::rmsNormToNpuF16RowsScalar(x.data(), w.data(), ref.data(), HW, C, 0, HW, eps, 1.f, inv_s);
      cpu_opt::rmsNormToNpuF16Rows(x.data(), w.data(), got.data(), HW, C, 0, HW, eps, 1.f, inv_s);
      float max_d = 0.f;
      for (size_t i = 0; i < ref.size(); ++i)
        max_d = std::max(max_d, std::fabs(fromHalf(ref[i]) - fromHalf(got[i])));
      check(max_d <= 1e-3f, "rmsNormToNpuF16Rows parity");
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
    check(maxAbsDiff(ref, got) <= 1e-6f, "vecBinary kDiv");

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

}  // namespace

int main() {
  testRmsScaleAndNorm();
  testRmsNormToNpuF16();
  testBinaryOps();
  testRowsLayoutRoundtrip();
  testRowsHalfToFloatBinOp();
  testTransposeSwap2D();
  if (failures == 0) {
    std::printf("npu_cpu_opt_test: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "npu_cpu_opt_test: %d FAILED\n", failures);
  return 1;
}

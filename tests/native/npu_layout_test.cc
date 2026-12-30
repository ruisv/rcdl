// Host unit test of the CPU operators' block-wise kernels: src/npu/layout.h's conversions between
// planes and atoms, src/npu/transpose.h and src/npu/gemm.h give what one element at a time gives,
// to the bit, for sizes whole in their blocks and not.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "gemm.h"
#include "layout.h"
#include "transpose.h"
#include "vexp.h"

using namespace rcdl::npu;

static int bad = 0;
template <typename T>
static void same(const char* what, const std::vector<T>& a, const std::vector<T>& b, size_t n1, size_t n2) {
  if (a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) return;
  ++bad;
  std::printf("%s (%zu, %zu): differs\n", what, n1, n2);
}

/// Infinity in a table's output (integers times its step) is its last value on the CPU, in real values infinity.
static void tableEnds() {
  const float inf = std::numeric_limits<float>::infinity();
  for (const float s : {1.f / 4096, 0.3f, 1.f})
    for (const size_t HW : {size_t(5), size_t(16)}) {
      const size_t C = 24;
      std::vector<uint16_t> h(HW * C);
      std::vector<float> rows(HW * C), want(HW * C), planes(HW * 8), wp(HW * 8);
      for (size_t g = 0; g < C / 8; ++g)
        for (size_t m = 0; m < HW; ++m)
          for (size_t j = 0; j < 8; ++j) {
            const uint16_t v = (m + j) % 4 == 0 ? 0x7c00 : (m + j) % 4 == 1 ? 0xfc00 : (m + j) % 4 == 2 ? 0x7bff : toHalf(-3.f);
            h[(g * HW + m) * 8 + j] = v;
            const float end = s == 1.f ? inf : 65504.f * s;
            const float w = v == 0x7c00 ? end : v == 0xfc00 ? -end : fromHalf(v) * s;
            want[m * C + g * 8 + j] = w;
            if (g == 0) wp[j * HW + m] = w;
          }
      layout::rowsHalfToFloat(h.data(), rows.data(), HW, C, 0, HW, s);
      layout::halfToFloat(h.data(), planes.data(), HW, 8, 0, HW, s);
      same("rowsHalfToFloat, infinite", rows, want, HW, C);
      same("halfToFloat, infinite", planes, wp, HW, 8);
    }
}

int main() {
  tableEnds();
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 20.f);
  for (size_t HW : {1u, 15u, 16u, 100u, 256u, 271u, 1024u, 1500u})
    for (int n : {1, 5, 8, 13, 16}) {
      const size_t cut = HW / 3;  // (two calls, as two threads make)
      std::vector<int8_t> q(HW * 16);
      for (int8_t& v : q) v = int8_t(rng());
      std::vector<float> s(16), z(16), got(HW * 16, -1.f), want(HW * 16, -1.f), got2 = got, want2 = got;
      for (int j = 0; j < 16; ++j) s[size_t(j)] = 0.01f * float(j + 1), z[size_t(j)] = float(j - 7);
      for (size_t k = 0; k < HW; ++k)
        for (int j = 0; j < n; ++j) {
          want[size_t(j) * HW + k] = float(int(q[k * 16 + size_t(j)]) - 5) * 0.037f;
          want2[size_t(j) * HW + k] = (float(int(q[k * 16 + size_t(j)])) - z[size_t(j)]) * s[size_t(j)];
        }
      for (auto [a, b] : {std::pair{size_t(0), cut}, {cut, HW}}) {
        layout::int8ToFloat(q.data(), got.data(), HW, n, a, b, 0.037f, 5);
        layout::int8ToFloatPc(q.data(), got2.data(), HW, n, a, b, s.data(), z.data());
      }
      same("int8ToFloat", got, want, HW, size_t(n));
      same("int8ToFloatPc", got2, want2, HW, size_t(n));
      std::vector<float> x(HW * 16);
      for (float& v : x) v = nd(rng);
      std::vector<int8_t> i8(HW * 16), w8(HW * 16);
      for (size_t k = 0; k < HW; ++k)
        for (int j = 0; j < 16; ++j)
          w8[k * 16 + size_t(j)] = j < n ? layout::quant8(x[size_t(j) * HW + k] * 3.1f, 120) : int8_t(120 - 128);
      layout::floatToInt8(x.data(), i8.data(), HW, n, 0, cut, 3.1f, 120);
      layout::floatToInt8(x.data(), i8.data(), HW, n, cut, HW, 3.1f, 120);
      same("floatToInt8", i8, w8, HW, size_t(n));
      if (n > 8) continue;
      std::vector<uint16_t> h(HW * 8), wh(HW * 8);
      for (size_t k = 0; k < HW; ++k)
        for (int j = 0; j < 8; ++j) wh[k * 8 + size_t(j)] = j < n ? toHalf(x[size_t(j) * HW + k] / 0.3f) : uint16_t(0);
      layout::floatToHalf(x.data(), h.data(), HW, n, 0, cut, 0.3f);
      layout::floatToHalf(x.data(), h.data(), HW, n, cut, HW, 0.3f);
      same("floatToHalf", h, wh, HW, size_t(n));
      std::vector<float> f(HW * 8, -1.f), wf(HW * 8, -1.f);
      for (size_t k = 0; k < HW; ++k)
        for (int j = 0; j < n; ++j) wf[size_t(j) * HW + k] = fromHalf(h[k * 8 + size_t(j)]) * 0.3f;
      layout::halfToFloat(h.data(), f.data(), HW, n, 0, cut, 0.3f);
      layout::halfToFloat(h.data(), f.data(), HW, n, cut, HW, 0.3f);
      same("halfToFloat", f, wf, HW, size_t(n));
    }
  for (size_t HW : {1u, 5u, 16u, 37u, 171u})
    for (size_t C : {3u, 8u, 16u, 20u, 40u, 77u, 512u})
      for (float f : {1.f, 0.21f}) {
        const size_t A = (C + 7) / 8 * 8, cut = HW / 2;
        std::vector<float> x(HW * C), got(HW * C), want(HW * C);
        for (float& v : x) v = nd(rng);
        std::vector<uint16_t> h(HW * A), wh(HW * A);
        for (size_t m = 0; m < HW; ++m)
          for (size_t c = 0; c < A; ++c) wh[(c / 8 * HW + m) * 8 + c % 8] = c < C ? toHalf(x[m * C + c] * f) : uint16_t(0);
        layout::rowsFloatToHalf(x.data(), h.data(), HW, C, 0, cut, f);
        layout::rowsFloatToHalf(x.data(), h.data(), HW, C, cut, HW, f);
        same("rowsFloatToHalf", h, wh, HW, C);
        for (size_t m = 0; m < HW; ++m)
          for (size_t c = 0; c < C; ++c) want[m * C + c] = f == 1.f ? fromHalf(h[(c / 8 * HW + m) * 8 + c % 8]) : fromHalf(h[(c / 8 * HW + m) * 8 + c % 8]) * f;
        layout::rowsHalfToFloat(h.data(), got.data(), HW, C, 0, cut, f);
        layout::rowsHalfToFloat(h.data(), got.data(), HW, C, cut, HW, f);
        same("rowsHalfToFloat", got, want, HW, C);
      }
  for (const auto& [K, L] : {std::pair<int64_t, int64_t>{16, 16}, {40, 64}, {64, 40}, {100, 33}, {577, 64}, {128, 1024}}) {
    // X [3][L][K] -> Y [3][K][L]
    std::vector<float> x(size_t(3 * K * L)), got(x.size()), want(x.size());
    for (float& v : x) v = nd(rng);
    for (int64_t o = 0; o < 3; ++o)
      for (int64_t i = 0; i < K; ++i)
        for (int64_t j = 0; j < L; ++j) want[size_t((o * K + i) * L + j)] = x[size_t((o * L + j) * K + i)];
    BlockedTranspose t;
    if (!t.init({3, K, L}, {K * L, 1, K})) std::printf("transpose refused\n"), ++bad;
    t.run(x.data(), got.data(), 0, t.units() / 2);
    t.run(x.data(), got.data(), t.units() / 2, t.units());
    same("transpose", got, want, size_t(K), size_t(L));
  }
  {
    // exp in runs: the library's own, to one unit in the last place (none on glibc 2.28 and later)
    std::vector<float> x, got;
    for (float v = -120.f; v < 95.f; v += 0.0137f) x.push_back(v);
    for (float v : {0.f, -0.f, -INFINITY, INFINITY, -1e9f, -104.f, -103.9f, -87.f, 87.f, 1e-30f}) x.push_back(v);
    std::shuffle(x.begin(), x.end(), rng);
    got.resize(x.size());
    expRun(x.data(), 0.f, got.data(), int64_t(x.size()));
    for (size_t i = 0; i < x.size(); ++i) {
      const float want = std::exp(x[i]);
      if (got[i] != want && got[i] != std::nextafterf(want, 0.f) && got[i] != std::nextafterf(want, INFINITY)) {
        ++bad;
        std::printf("exp(%a): %a, want %a\n", x[i], got[i], want);
      }
    }
    if (maxRun(x.data(), int64_t(x.size())) != INFINITY) ++bad, std::printf("maxRun\n");
  }
  for (const auto& [M, N, K] : {std::array<int64_t, 3>{8, 12, 1}, {16, 24, 300}, {13, 31, 256}, {5, 100, 513}, {30, 13, 40}})
    for (bool from_zero : {true, false}) {
      const int64_t ldc = N + 3, P = (N + gemm::kCols - 1) / gemm::kCols;
      std::vector<float> A(size_t(M * K)), B(size_t(K * N)), C(size_t(M * ldc)), pb(size_t(P * gemm::kCols * gemm::kDepth)), pa(size_t(gemm::kRows * gemm::kDepth));
      for (auto* v : {&A, &B, &C})
        for (float& f : *v) f = nd(rng);
      std::vector<float> want = C;
      for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
          float c = from_zero ? 0.f : C[size_t(i * ldc + j)];
          for (int64_t k = 0; k < K; ++k) c = std::fmaf(A[size_t(i * K + k)], B[size_t(k * N + j)], c);
          want[size_t(i * ldc + j)] = c;
        }
      for (int64_t k0 = 0; k0 < K; k0 += gemm::kDepth) {
        const int64_t kn = std::min(gemm::kDepth, K - k0);
        for (int64_t p = 0; p < P; ++p) gemm::packB(B.data(), N, N, p, k0, kn, pb.data() + p * gemm::kCols * kn);
        for (int64_t i = 0; i < M; i += gemm::kRows) {
          const int64_t m = std::min(gemm::kRows, M - i);
          gemm::packA(A.data(), K, i, m, k0, kn, pa.data());
          gemm::strip(m, N, kn, pa.data(), pb.data(), C.data() + i * ldc, ldc, from_zero && k0 == 0);
        }
      }
      same("gemm", C, want, size_t(M), size_t(N));
    }
  return bad != 0;
}

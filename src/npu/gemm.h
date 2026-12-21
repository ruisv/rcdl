// C = A B for the CPU operators, in packed panels: both factors are copied into runs a few
// cache lines wide and a tile of 8 x 12 results stays in registers. Reading B in place has its
// rows a multiple of a cache way apart when their length is a power of two (256 x 64 by
// 64 x 4096: 44 ms on an RK3576's four A72s, 32 KB of two ways, against 4 ms on an RK3588's A76s).
//
// Every result is the sum over k in order, each step one fused multiply-add from zero (or from
// what C holds): what the plain loops compute, to the bit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu::gemm {

constexpr int64_t kRows = 8, kCols = 12, kDepth = 256;

/// Columns [12 p, 12 p + 12) of rows [k0, k0 + K) of B, row after row; zeros past column N.
inline void packB(const float* B, int64_t ldb, int64_t N, int64_t p, int64_t k0, int64_t K, float* out) {
  const int64_t j0 = p * kCols, n = std::min(kCols, N - j0);
  const float* b = B + k0 * ldb + j0;
  if (n == kCols) {
    for (int64_t k = 0; k < K; ++k, b += ldb, out += kCols) std::memcpy(out, b, kCols * sizeof(float));
    return;
  }
  for (int64_t k = 0; k < K; ++k, b += ldb, out += kCols) {
    std::memcpy(out, b, size_t(n) * sizeof(float));
    std::fill(out + n, out + kCols, 0.f);
  }
}

/// Rows [i0, i0 + m), m <= 8, of columns [k0, k0 + K) of A, column after column; zeros for the rows past m.
inline void packA(const float* A, int64_t lda, int64_t i0, int64_t m, int64_t k0, int64_t K, float* out) {
  if (m < kRows) std::memset(out, 0, size_t(K * kRows) * sizeof(float));
  for (int64_t i = 0; i < m; ++i) {
    const float* a = A + (i0 + i) * lda + k0;
    for (int64_t k = 0; k < K; ++k) out[k * kRows + i] = a[k];
  }
}

#if defined(__aarch64__)
/// The tile C[8][12] (+)= a b over K steps; `from_zero`: C is not read.
inline void tile(int64_t K, const float* a, const float* b, float* C, int64_t ldc, bool from_zero) {
#define RCDL_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define RCDL_DECL(i) \
  float32x4_t c##i##0 = vdupq_n_f32(0.f), c##i##1 = c##i##0, c##i##2 = c##i##0;
#define RCDL_LOAD(i) \
  c##i##0 = vld1q_f32(C + i * ldc), c##i##1 = vld1q_f32(C + i * ldc + 4), c##i##2 = vld1q_f32(C + i * ldc + 8);
#define RCDL_STORE(i) \
  vst1q_f32(C + i * ldc, c##i##0), vst1q_f32(C + i * ldc + 4, c##i##1), vst1q_f32(C + i * ldc + 8, c##i##2);
#define RCDL_STEP(i, av, lane)                 \
  c##i##0 = vfmaq_laneq_f32(c##i##0, b0, av, lane); \
  c##i##1 = vfmaq_laneq_f32(c##i##1, b1, av, lane); \
  c##i##2 = vfmaq_laneq_f32(c##i##2, b2, av, lane);
  RCDL_ROWS(RCDL_DECL)
  if (!from_zero) { RCDL_ROWS(RCDL_LOAD) }
  for (int64_t k = 0; k < K; ++k, a += kRows, b += kCols) {
    const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8);
    const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4);
    __builtin_prefetch(b + 96);
    RCDL_STEP(0, a0, 0) RCDL_STEP(1, a0, 1) RCDL_STEP(2, a0, 2) RCDL_STEP(3, a0, 3)
    RCDL_STEP(4, a1, 0) RCDL_STEP(5, a1, 1) RCDL_STEP(6, a1, 2) RCDL_STEP(7, a1, 3)
  }
  RCDL_ROWS(RCDL_STORE)
#undef RCDL_ROWS
#undef RCDL_DECL
#undef RCDL_LOAD
#undef RCDL_STORE
#undef RCDL_STEP
}
#else
inline void tile(int64_t K, const float* a, const float* b, float* C, int64_t ldc, bool from_zero) {
  for (int64_t i = 0; i < kRows; ++i)
    for (int64_t j = 0; j < kCols; ++j) {
      float c = from_zero ? 0.f : C[i * ldc + j];
      for (int64_t k = 0; k < K; ++k) c = __builtin_fmaf(a[k * kRows + i], b[k * kCols + j], c);
      C[i * ldc + j] = c;
    }
}
#endif

/// One strip of m rows of A (packed, `a`) by every column of B (packed, panel after panel).
inline void strip(int64_t m, int64_t N, int64_t K, const float* a, const float* b, float* C, int64_t ldc, bool from_zero) {
  for (int64_t j = 0; j < N; j += kCols, b += K * kCols) {
    const int64_t n = std::min(kCols, N - j);
    if (m == kRows && n == kCols) {
      tile(K, a, b, C + j, ldc, from_zero);
      continue;
    }
    float t[kRows * kCols] = {};
    if (!from_zero)
      for (int64_t i = 0; i < m; ++i) std::memcpy(t + i * kCols, C + i * ldc + j, size_t(n) * sizeof(float));
    tile(K, a, b, t, kCols, from_zero);
    for (int64_t i = 0; i < m; ++i) std::memcpy(C + i * ldc + j, t + i * kCols, size_t(n) * sizeof(float));
  }
}

}  // namespace rcdl::npu::gemm

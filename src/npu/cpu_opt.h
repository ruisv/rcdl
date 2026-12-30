// SPDX-License-Identifier: Apache-2.0
//
// Internal NEON-accelerated (with portable scalar fallback) CPU kernels for
// the open NPU runtime: fused RMSNorm / RmsScale / RmsNorm->NPU-fp16,
// elementwise binary vector ops, and tiled outer-axis transpose.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "half.h"
#include "layout.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu::cpu_opt {

// ---- RMSNorm ------------------------------------------------------------------
//
// The arithmetic of the unfused chain, step for step: Pow(x, 2) squares in float, ReduceMean adds
// the squares in order in double and divides by D, Add(eps), Sqrt and Div(num, .) work in float; the
// norm then multiplies by the factor and by the weight, and CpuToNpu by 1 / scale before the fp16
// conversion. So a fused model computes what the unfused one does, bit for bit.

/// num / sqrt(mean_j(row[j]^2) + eps), as the unfused chain computes it.
inline float invRmsScalar(const float* row, size_t D, float eps, float num) {
  double s = 0.0;
  for (size_t j = 0; j < D; ++j) s += double(row[j] * row[j]);
  return num / std::sqrt(float(s / double(D)) + eps);
}

/// invRmsScalar() of rows m0 .. m1 of x (D floats each) into f[0 .. m1 - m0). Eight rows at a time,
/// two to a register: each row's sum still runs in order, which keeps the factors the scalar ones.
inline void invRmsRows(const float* x, size_t D, size_t m0, size_t m1, float eps, float num, float* f) {
  size_t m = m0;
#if defined(__aarch64__)
  for (; m + 8 <= m1; m += 8) {
    const float* p = x + m * D;
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;  // rows (0, 1), (2, 3), (4, 5), (6, 7)
    size_t j = 0;
    for (; j + 4 <= D; j += 4) {
      // Rows a and b's squares interleaved, [a0 b0 a1 b1] [a2 b2 a3 b3], added a column at a time.
      auto add = [&](float64x2_t& acc, const float* a, const float* b) {
        const float32x4_t qa = vmulq_f32(vld1q_f32(a + j), vld1q_f32(a + j));
        const float32x4_t qb = vmulq_f32(vld1q_f32(b + j), vld1q_f32(b + j));
        const float32x4_t lo = vzip1q_f32(qa, qb), hi = vzip2q_f32(qa, qb);
        acc = vaddq_f64(acc, vcvt_f64_f32(vget_low_f32(lo)));
        acc = vaddq_f64(acc, vcvt_high_f64_f32(lo));
        acc = vaddq_f64(acc, vcvt_f64_f32(vget_low_f32(hi)));
        acc = vaddq_f64(acc, vcvt_high_f64_f32(hi));
      };
      add(s0, p, p + D);
      add(s1, p + 2 * D, p + 3 * D);
      add(s2, p + 4 * D, p + 5 * D);
      add(s3, p + 6 * D, p + 7 * D);
    }
    double t[8] = {vgetq_lane_f64(s0, 0), vgetq_lane_f64(s0, 1), vgetq_lane_f64(s1, 0), vgetq_lane_f64(s1, 1),
                   vgetq_lane_f64(s2, 0), vgetq_lane_f64(s2, 1), vgetq_lane_f64(s3, 0), vgetq_lane_f64(s3, 1)};
    for (; j < D; ++j)
      for (size_t k = 0; k < 8; ++k) t[k] += double(p[k * D + j] * p[k * D + j]);
    for (size_t k = 0; k < 8; ++k) f[m - m0 + k] = num / std::sqrt(float(t[k] / double(D)) + eps);
  }
#endif
  for (; m < m1; ++m) f[m - m0] = invRmsScalar(x + m * D, D, eps, num);
}

/// r[m] = num / sqrt(mean_j(x[m, j]^2) + eps) for m in [m0, m1), each row of length D.
inline void rmsScaleRows(const float* x, float* r, size_t D, size_t m0, size_t m1, float eps, float num = 1.f) {
  invRmsRows(x, D, m0, m1, eps, num, r + m0);
}

/// y[m, j] = x[m, j] * (num / sqrt(mean_j(x[m, j]^2) + eps)) * w[j] for m in [m0, m1).
/// Safe when y == x (a block's factors are found before its rows are written).
inline void rmsNormRows(const float* x, const float* w, float* y, size_t D, size_t m0, size_t m1, float eps,
                        float num = 1.f) {
  float sc[8];
  for (size_t mb = m0; mb < m1; mb += 8) {
    const size_t me = std::min(m1, mb + 8);
    invRmsRows(x, D, mb, me, eps, num, sc);
    for (size_t m = mb; m < me; ++m) {
      const float* xr = x + m * D;
      float* yr = y + m * D;
      const float r = sc[m - mb];
      size_t j = 0;
#if defined(__aarch64__)
      const float32x4_t rv = vdupq_n_f32(r);
      for (; j + 4 <= D; j += 4) vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), rv), vld1q_f32(w + j)));
#endif
      for (; j < D; ++j) yr[j] = xr[j] * r * w[j];
    }
  }
}

/// The norm of rows m0 .. m1 straight into the NPU's fp16 rows layout [C/8][HW][8] (C == D):
/// dst[(g * HW + m) * 8 + k] = toHalf(x[m, c] * r[m] * w[c] * inv_scale), c = g * 8 + k, the channels
/// past C zero. Eight rows a block: each group of 8 channels is written as 8 consecutive atoms (two
/// whole cache lines), and only 8 strided rows of x are live in L1D.
inline void rmsNormToNpuF16Rows(const float* x, const float* w, uint16_t* dst, size_t HW, size_t C, size_t m0,
                                size_t m1, float eps, float num, float inv_scale) {
  const bool unit = inv_scale == 1.f;
  const size_t G = (C + 7) / 8;
  float sc[8];
  for (size_t mb = m0; mb < m1; mb += 8) {
    const size_t me = std::min(m1, mb + 8);
    invRmsRows(x, C, mb, me, eps, num, sc);
    for (size_t g = 0; g < G; ++g) {
      const size_t n = std::min<size_t>(8, C - g * 8);
      uint16_t* dg = dst + g * HW * 8;
#if defined(__aarch64__)
      if (n == 8) {
        const float32x4_t w0 = vld1q_f32(w + g * 8), w1 = vld1q_f32(w + g * 8 + 4);
        const float32x4_t iv = vdupq_n_f32(inv_scale);
        for (size_t m = mb; m < me; ++m) {
          const float* xr = x + m * C + g * 8;
          const float32x4_t rv = vdupq_n_f32(sc[m - mb]);
          float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xr), rv), w0);
          float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xr + 4), rv), w1);
          if (!unit) {
            y0 = vmulq_f32(y0, iv);
            y1 = vmulq_f32(y1, iv);
          }
          vst1q_u16(dg + m * 8, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(y0)), vreinterpret_u16_f16(vcvt_f16_f32(y1))));
        }
        continue;
      }
#endif
      for (size_t m = mb; m < me; ++m) {
        const float* xr = x + m * C + g * 8;
        uint16_t* d = dg + m * 8;
        for (size_t k = 0; k < n; ++k) d[k] = toHalf(xr[k] * sc[m - mb] * w[g * 8 + k] * inv_scale);
        for (size_t k = n; k < 8; ++k) d[k] = 0;
      }
    }
  }
}

// ---- Elementwise binary NEON kernels ----------------------------------------

enum class BinOp { kAdd, kSub, kMul, kDiv };

template <BinOp Op>
inline void vecBinary(const float* a, const float* b, float* o, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  for (; i + 16 <= n; i += 16) {
    const float32x4_t a0 = vld1q_f32(a + i), b0 = vld1q_f32(b + i);
    const float32x4_t a1 = vld1q_f32(a + i + 4), b1 = vld1q_f32(b + i + 4);
    const float32x4_t a2 = vld1q_f32(a + i + 8), b2 = vld1q_f32(b + i + 8);
    const float32x4_t a3 = vld1q_f32(a + i + 12), b3 = vld1q_f32(b + i + 12);
    if constexpr (Op == BinOp::kAdd) {
      vst1q_f32(o + i, vaddq_f32(a0, b0));
      vst1q_f32(o + i + 4, vaddq_f32(a1, b1));
      vst1q_f32(o + i + 8, vaddq_f32(a2, b2));
      vst1q_f32(o + i + 12, vaddq_f32(a3, b3));
    } else if constexpr (Op == BinOp::kSub) {
      vst1q_f32(o + i, vsubq_f32(a0, b0));
      vst1q_f32(o + i + 4, vsubq_f32(a1, b1));
      vst1q_f32(o + i + 8, vsubq_f32(a2, b2));
      vst1q_f32(o + i + 12, vsubq_f32(a3, b3));
    } else if constexpr (Op == BinOp::kMul) {
      vst1q_f32(o + i, vmulq_f32(a0, b0));
      vst1q_f32(o + i + 4, vmulq_f32(a1, b1));
      vst1q_f32(o + i + 8, vmulq_f32(a2, b2));
      vst1q_f32(o + i + 12, vmulq_f32(a3, b3));
    } else {
      vst1q_f32(o + i, vdivq_f32(a0, b0));
      vst1q_f32(o + i + 4, vdivq_f32(a1, b1));
      vst1q_f32(o + i + 8, vdivq_f32(a2, b2));
      vst1q_f32(o + i + 12, vdivq_f32(a3, b3));
    }
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t av = vld1q_f32(a + i), bv = vld1q_f32(b + i);
    if constexpr (Op == BinOp::kAdd) vst1q_f32(o + i, vaddq_f32(av, bv));
    else if constexpr (Op == BinOp::kSub) vst1q_f32(o + i, vsubq_f32(av, bv));
    else if constexpr (Op == BinOp::kMul) vst1q_f32(o + i, vmulq_f32(av, bv));
    else vst1q_f32(o + i, vdivq_f32(av, bv));
  }
#endif
  for (; i < n; ++i) {
    if constexpr (Op == BinOp::kAdd) o[i] = a[i] + b[i];
    else if constexpr (Op == BinOp::kSub) o[i] = a[i] - b[i];
    else if constexpr (Op == BinOp::kMul) o[i] = a[i] * b[i];
    else o[i] = a[i] / b[i];
  }
}

template <BinOp Op>
inline void vecBinaryScalarR(const float* a, float bv, float* o, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  const float32x4_t b4 = vdupq_n_f32(bv);
  for (; i + 16 <= n; i += 16) {
    const float32x4_t a0 = vld1q_f32(a + i), a1 = vld1q_f32(a + i + 4);
    const float32x4_t a2 = vld1q_f32(a + i + 8), a3 = vld1q_f32(a + i + 12);
    if constexpr (Op == BinOp::kAdd) {
      vst1q_f32(o + i, vaddq_f32(a0, b4));
      vst1q_f32(o + i + 4, vaddq_f32(a1, b4));
      vst1q_f32(o + i + 8, vaddq_f32(a2, b4));
      vst1q_f32(o + i + 12, vaddq_f32(a3, b4));
    } else if constexpr (Op == BinOp::kSub) {
      vst1q_f32(o + i, vsubq_f32(a0, b4));
      vst1q_f32(o + i + 4, vsubq_f32(a1, b4));
      vst1q_f32(o + i + 8, vsubq_f32(a2, b4));
      vst1q_f32(o + i + 12, vsubq_f32(a3, b4));
    } else if constexpr (Op == BinOp::kMul) {
      vst1q_f32(o + i, vmulq_f32(a0, b4));
      vst1q_f32(o + i + 4, vmulq_f32(a1, b4));
      vst1q_f32(o + i + 8, vmulq_f32(a2, b4));
      vst1q_f32(o + i + 12, vmulq_f32(a3, b4));
    } else {
      vst1q_f32(o + i, vdivq_f32(a0, b4));
      vst1q_f32(o + i + 4, vdivq_f32(a1, b4));
      vst1q_f32(o + i + 8, vdivq_f32(a2, b4));
      vst1q_f32(o + i + 12, vdivq_f32(a3, b4));
    }
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t av = vld1q_f32(a + i);
    if constexpr (Op == BinOp::kAdd) vst1q_f32(o + i, vaddq_f32(av, b4));
    else if constexpr (Op == BinOp::kSub) vst1q_f32(o + i, vsubq_f32(av, b4));
    else if constexpr (Op == BinOp::kMul) vst1q_f32(o + i, vmulq_f32(av, b4));
    else vst1q_f32(o + i, vdivq_f32(av, b4));
  }
#endif
  for (; i < n; ++i) {
    if constexpr (Op == BinOp::kAdd) o[i] = a[i] + bv;
    else if constexpr (Op == BinOp::kSub) o[i] = a[i] - bv;
    else if constexpr (Op == BinOp::kMul) o[i] = a[i] * bv;
    else o[i] = a[i] / bv;
  }
}

template <BinOp Op>
inline void vecBinaryScalarL(float av, const float* b, float* o, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  const float32x4_t a4 = vdupq_n_f32(av);
  for (; i + 16 <= n; i += 16) {
    const float32x4_t b0 = vld1q_f32(b + i), b1 = vld1q_f32(b + i + 4);
    const float32x4_t b2 = vld1q_f32(b + i + 8), b3 = vld1q_f32(b + i + 12);
    if constexpr (Op == BinOp::kAdd) {
      vst1q_f32(o + i, vaddq_f32(a4, b0));
      vst1q_f32(o + i + 4, vaddq_f32(a4, b1));
      vst1q_f32(o + i + 8, vaddq_f32(a4, b2));
      vst1q_f32(o + i + 12, vaddq_f32(a4, b3));
    } else if constexpr (Op == BinOp::kSub) {
      vst1q_f32(o + i, vsubq_f32(a4, b0));
      vst1q_f32(o + i + 4, vsubq_f32(a4, b1));
      vst1q_f32(o + i + 8, vsubq_f32(a4, b2));
      vst1q_f32(o + i + 12, vsubq_f32(a4, b3));
    } else if constexpr (Op == BinOp::kMul) {
      vst1q_f32(o + i, vmulq_f32(a4, b0));
      vst1q_f32(o + i + 4, vmulq_f32(a4, b1));
      vst1q_f32(o + i + 8, vmulq_f32(a4, b2));
      vst1q_f32(o + i + 12, vmulq_f32(a4, b3));
    } else {
      vst1q_f32(o + i, vdivq_f32(a4, b0));
      vst1q_f32(o + i + 4, vdivq_f32(a4, b1));
      vst1q_f32(o + i + 8, vdivq_f32(a4, b2));
      vst1q_f32(o + i + 12, vdivq_f32(a4, b3));
    }
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t bv = vld1q_f32(b + i);
    if constexpr (Op == BinOp::kAdd) vst1q_f32(o + i, vaddq_f32(a4, bv));
    else if constexpr (Op == BinOp::kSub) vst1q_f32(o + i, vsubq_f32(a4, bv));
    else if constexpr (Op == BinOp::kMul) vst1q_f32(o + i, vmulq_f32(a4, bv));
    else vst1q_f32(o + i, vdivq_f32(a4, bv));
  }
#endif
  for (; i < n; ++i) {
    if constexpr (Op == BinOp::kAdd) o[i] = av + b[i];
    else if constexpr (Op == BinOp::kSub) o[i] = av - b[i];
    else if constexpr (Op == BinOp::kMul) o[i] = av * b[i];
    else o[i] = av / b[i];
  }
}

/// Fused NpuToCpu(rows, f16) + elementwise Add/Mul with a same-shape CPU tensor:
/// Y[m, c] = A[m, c] (+ or *) (fromHalf(src[(c/8)*HW + m, c%8]) * s)
/// Safe when Y == A (in-place). Reads NPU buffer sequentially per channel group.
template <BinOp Op>
inline void rowsHalfToFloatBinOp(const uint16_t* src, const float* A, float* Y, size_t HW, size_t C, size_t m0,
                                 size_t m1, float s) {
  static_assert(Op == BinOp::kAdd || Op == BinOp::kMul, "only commutative Add/Mul supported");
  const bool unit = s == 1.f;
  const float end = layout::tableEnd(s);
  size_t g0 = 0;
#if defined(__aarch64__)
  const float32x4_t end4 = vdupq_n_f32(end);
  const auto put = [&](const uint16_t* p, const float* a, float* y) {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p));
    float32x4_t f0, f1;
    if (unit) f0 = vcvt_f32_f16(vget_low_f16(h)), f1 = vcvt_f32_f16(vget_high_f16(h));
    else f0 = layout::scaledHalf(vget_low_f16(h), s, end4), f1 = layout::scaledHalf(vget_high_f16(h), s, end4);
    if constexpr (Op == BinOp::kAdd) f0 = vaddq_f32(vld1q_f32(a), f0), f1 = vaddq_f32(vld1q_f32(a + 4), f1);
    else f0 = vmulq_f32(vld1q_f32(a), f0), f1 = vmulq_f32(vld1q_f32(a + 4), f1);
    vst1q_f32(y, f0);
    vst1q_f32(y + 4, f1);
  };
  // (two groups fill a cache line of each row, four rows at once: layout::rowsHalfToFloat)
  g0 = C / 16 * 2;
  for (size_t m = m0; m < m1; m += 4)
    for (size_t g = 0; g < g0; g += 2) {
      const uint16_t *p = src + (g * HW + m) * 8, *q = p + HW * 8;
      __builtin_prefetch(p + 64);
      __builtin_prefetch(q + 64);
      for (size_t i = 0; i < std::min<size_t>(4, m1 - m); ++i) {
        const size_t at = (m + i) * C + g * 8;
        put(p + i * 8, A + at, Y + at);
        put(q + i * 8, A + at + 8, Y + at + 8);
      }
    }
#endif
  for (size_t g = g0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const uint16_t* p = src + (g * HW + m) * 8;
      const float* am = A + m * C + g * 8;
      float* ym = Y + m * C + g * 8;
#if defined(__aarch64__)
      if (n == 8) {
        put(p, am, ym);
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) {
        const float v = unit ? fromHalf(p[j]) : layout::scaledHalf(p[j], s, end);
        if constexpr (Op == BinOp::kAdd) ym[j] = am[j] + v;
        else ym[j] = am[j] * v;
      }
    }
  }
}

// ---- Tiled [outer, A, B, D] -> [outer, B, A, D] transpose -------------------

/// Copies slices of contiguous D floats for b in [b0, b1), tiling over A to
/// avoid 4 KB set aliasing on strided reads/writes (e.g. [640, 16, 64] <-> [16, 640, 64]).
inline void transposeSwap2DBlocks(const float* X, float* Y, int64_t A, int64_t B, int64_t D, int64_t b0, int64_t b1) {
  const size_t bytes = size_t(D) * sizeof(float);
  constexpr int64_t kTileA = 16;
  for (int64_t a0 = 0; a0 < A; a0 += kTileA) {
    const int64_t a1 = std::min(A, a0 + kTileA);
    for (int64_t b = b0; b < b1; ++b) {
      float* yrow = Y + (b * A + a0) * D;
      const float* xcol = X + (a0 * B + b) * D;
      const int64_t xstep = B * D;
      for (int64_t a = a0; a < a1; ++a, yrow += D, xcol += xstep) std::memcpy(yrow, xcol, bytes);
    }
  }
}

// ---- group normalisation --------------------------------------------------------
//
// The sums behind a group normalisation, up to kStatGroups groups at once:
// s = sum(x m), v = sum(((x - s / count) m)^2), each group's terms added in
// the order of the plain loop, so the values are the same bit for bit. One
// group alone waits for its last addition before the next; side by side the
// groups fill that time. (fma written out: the same values at every
// optimisation level.)
inline constexpr int64_t kStatGroups = 8;
inline void groupStats(const float* X, int64_t groups, int64_t cg, int64_t S, const float* M, double count, double* s, double* v) {
  const int64_t len = cg * S;
#if defined(__aarch64__)
  if (groups == kStatGroups) {
    const auto pass = [&](const float64x2_t* mean, double* out) {  // mean: none for the first sum
      float64x2_t t[4] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)};
      const auto add = [&](int i, float32x2_t f, float64x2_t m) {
        const float64x2_t x = vcvt_f64_f32(f);
        if (!mean) {
          t[i] = vfmaq_f64(t[i], x, m);
        } else {
          float64x2_t d = vsubq_f64(x, mean[i]);
          if (M) d = vmulq_f64(d, m);
          t[i] = vfmaq_f64(t[i], d, d);
        }
      };
      for (int64_t c = 0; c < cg; ++c) {
        int64_t k = 0;
        for (; k + 4 <= S; k += 4) {
          float32x4_t lo[4], hi[4];  // [j]: groups 2 j and 2 j + 1, positions k, k + 1 and k + 2, k + 3
          for (int j = 0; j < 4; ++j) {
            const float32x4_t p = vld1q_f32(X + 2 * j * len + c * S + k), q = vld1q_f32(X + (2 * j + 1) * len + c * S + k);
            lo[j] = vzip1q_f32(p, q);
            hi[j] = vzip2q_f32(p, q);
          }
          const auto m = [&](int i) { return vdupq_n_f64(M ? double(M[k + i]) : 1.0); };
          const float64x2_t m0 = m(0), m1 = m(1), m2 = m(2), m3 = m(3);
          for (int j = 0; j < 4; ++j) add(j, vget_low_f32(lo[j]), m0);
          for (int j = 0; j < 4; ++j) add(j, vget_high_f32(lo[j]), m1);
          for (int j = 0; j < 4; ++j) add(j, vget_low_f32(hi[j]), m2);
          for (int j = 0; j < 4; ++j) add(j, vget_high_f32(hi[j]), m3);
        }
        for (; k < S; ++k)
          for (int j = 0; j < 4; ++j) {
            const float pair[2] = {X[2 * j * len + c * S + k], X[(2 * j + 1) * len + c * S + k]};
            add(j, vld1_f32(pair), vdupq_n_f64(M ? double(M[k]) : 1.0));
          }
      }
      for (int j = 0; j < 4; ++j) vst1q_f64(out + 2 * j, t[j]);
    };
    pass(nullptr, s);
    float64x2_t mean[4];
    for (int j = 0; j < 4; ++j) mean[j] = count > 0 ? vdivq_f64(vld1q_f64(s + 2 * j), vdupq_n_f64(count)) : vdupq_n_f64(0);
    pass(mean, v);
    return;
  }
#endif
  for (int64_t g = 0; g < groups; ++g) {
    const float* p = X + g * len;
    double sum = 0, var = 0;
    for (int64_t c = 0; c < cg; ++c)
      for (int64_t k = 0; k < S; ++k) sum = std::fma(double(p[c * S + k]), double(M ? M[k] : 1.f), sum);
    const double mean = count > 0 ? sum / count : 0.0;
    for (int64_t c = 0; c < cg; ++c)
      for (int64_t k = 0; k < S; ++k) {
        const double d = (double(p[c * S + k]) - mean) * (M ? M[k] : 1.f);
        var = std::fma(d, d, var);
      }
    s[g] = sum;
    v[g] = var;
  }
}

}  // namespace rcdl::npu::cpu_opt

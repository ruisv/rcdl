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
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu::cpu_opt {

// ---- Scalar reference implementations ---------------------------------------

/// r[m] = num / sqrt(mean_j(x[m, j]^2) + eps) for m in [m0, m1), each row of length D.
inline void rmsScaleRowsScalar(const float* x, float* r, size_t D, size_t m0, size_t m1, float eps, float num = 1.f) {
  const double invD = 1.0 / double(D);
  for (size_t m = m0; m < m1; ++m) {
    const float* row = x + m * D;
    double s = 0.0;
    for (size_t j = 0; j < D; ++j) s += double(row[j]) * double(row[j]);
    r[m] = num / std::sqrt(float(s * invD) + eps);
  }
}

/// y[m, j] = x[m, j] * (num / sqrt(mean_j(x[m, j]^2) + eps)) * w[j] for m in [m0, m1).
/// Safe when y == x (in-place per row).
inline void rmsNormRowsScalar(const float* x, const float* w, float* y, size_t D, size_t m0, size_t m1, float eps,
                              float num = 1.f) {
  const double invD = 1.0 / double(D);
  for (size_t m = m0; m < m1; ++m) {
    const float* xr = x + m * D;
    float* yr = y + m * D;
    double s = 0.0;
    for (size_t j = 0; j < D; ++j) s += double(xr[j]) * double(xr[j]);
    const float sc = num / std::sqrt(float(s * invD) + eps);
    for (size_t j = 0; j < D; ++j) yr[j] = xr[j] * sc * w[j];
  }
}

/// Fused RMSNorm directly into NPU fp16 rows layout [C/8][HW][8]:
/// dst[(g * HW + m) * 8 + k] = toHalf((x[m, g*8+k] * sc * w[g*8+k]) * inv_scale)
/// for m in [m0, m1), where HW is total rows and C == D.
inline void rmsNormToNpuF16RowsScalar(const float* x, const float* w, uint16_t* dst, size_t HW, size_t C, size_t m0,
                                      size_t m1, float eps, float num, float inv_scale) {
  const double invC = 1.0 / double(C);
  for (size_t m = m0; m < m1; ++m) {
    const float* xr = x + m * C;
    double s = 0.0;
    for (size_t j = 0; j < C; ++j) s += double(xr[j]) * double(xr[j]);
    const float sc = (num / std::sqrt(float(s * invC) + eps)) * inv_scale;
    for (size_t g = 0; g * 8 < C; ++g) {
      const size_t n = std::min<size_t>(8, C - g * 8);
      uint16_t* d = dst + (g * HW + m) * 8;
      for (size_t k = 0; k < n; ++k) d[k] = toHalf(xr[g * 8 + k] * sc * w[g * 8 + k]);
      for (size_t k = n; k < 8; ++k) d[k] = 0;
    }
  }
}

// ---- Active (AArch64 NEON + portable scalar fallback) -----------------------

inline float rowInvRms(const float* row, size_t D, float eps, float num) {
#if defined(__aarch64__)
  // Square in float32 first (matching Pow(x, 2) -> ReduceMean) and accumulate in double.
  float64x2_t s0 = vdupq_n_f64(0.0);
  float64x2_t s1 = vdupq_n_f64(0.0);
  float64x2_t s2 = vdupq_n_f64(0.0);
  float64x2_t s3 = vdupq_n_f64(0.0);
  size_t j = 0;
  for (; j + 8 <= D; j += 8) {
    const float32x4_t v0 = vld1q_f32(row + j);
    const float32x4_t v1 = vld1q_f32(row + j + 4);
    const float32x4_t q0 = vmulq_f32(v0, v0);
    const float32x4_t q1 = vmulq_f32(v1, v1);
    s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(q0)));
    s1 = vaddq_f64(s1, vcvt_high_f64_f32(q0));
    s2 = vaddq_f64(s2, vcvt_f64_f32(vget_low_f32(q1)));
    s3 = vaddq_f64(s3, vcvt_high_f64_f32(q1));
  }
  double s = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
  for (; j < D; ++j) s += double(row[j] * row[j]);
  return num / std::sqrt(float(s / double(D)) + eps);
#else
  double s = 0.0;
  for (size_t j = 0; j < D; ++j) s += double(row[j] * row[j]);
  return num / std::sqrt(float(s / double(D)) + eps);
#endif
}

inline void rmsScaleRows(const float* x, float* r, size_t D, size_t m0, size_t m1, float eps, float num = 1.f) {
  for (size_t m = m0; m < m1; ++m) r[m] = rowInvRms(x + m * D, D, eps, num);
}

inline void rmsNormRows(const float* x, const float* w, float* y, size_t D, size_t m0, size_t m1, float eps,
                        float num = 1.f) {
#if defined(__aarch64__)
  for (size_t m = m0; m < m1; ++m) {
    const float* xr = x + m * D;
    float* yr = y + m * D;
    const float sc = rowInvRms(xr, D, eps, num);
    const float32x4_t sv = vdupq_n_f32(sc);
    size_t j = 0;
    for (; j + 16 <= D; j += 16) {
      vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), sv), vld1q_f32(w + j)));
      vst1q_f32(yr + j + 4, vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 4), sv), vld1q_f32(w + j + 4)));
      vst1q_f32(yr + j + 8, vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 8), sv), vld1q_f32(w + j + 8)));
      vst1q_f32(yr + j + 12, vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 12), sv), vld1q_f32(w + j + 12)));
    }
    for (; j + 4 <= D; j += 4)
      vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), sv), vld1q_f32(w + j)));
    for (; j < D; ++j) yr[j] = xr[j] * sc * w[j];
  }
#else
  rmsNormRowsScalar(x, w, y, D, m0, m1, eps, num);
#endif
}

inline void rmsNormToNpuF16Rows(const float* x, const float* w, uint16_t* dst, size_t HW, size_t C, size_t m0,
                                size_t m1, float eps, float num, float inv_scale) {
#if defined(__aarch64__)
  // Tile rows in groups of 4 so 4 x 16B = 64B full cache-line writes to NPU
  // and only 4 strided rows of X are live in L1D (avoiding 4 KB set aliasing).
  float sc_buf[4];
  for (size_t mb = m0; mb < m1; mb += 4) {
    const size_t me = std::min(m1, mb + 4);
    for (size_t m = mb; m < me; ++m) sc_buf[m - mb] = rowInvRms(x + m * C, C, eps, num) * inv_scale;
    const size_t G = (C + 7) / 8;
    for (size_t g = 0; g < G; ++g) {
      const size_t n = std::min<size_t>(8, C - g * 8);
      if (n == 8) {
        const float32x4_t w0 = vld1q_f32(w + g * 8);
        const float32x4_t w1 = vld1q_f32(w + g * 8 + 4);
        uint16_t* dg = dst + g * HW * 8;
        for (size_t m = mb; m < me; ++m) {
          const float* xr = x + m * C + g * 8;
          const float32x4_t sv = vdupq_n_f32(sc_buf[m - mb]);
          const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xr), sv), w0);
          const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xr + 4), sv), w1);
          vst1q_u16(dg + m * 8, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(y0)),
                                             vreinterpret_u16_f16(vcvt_f16_f32(y1))));
        }
      } else {
        uint16_t* dg = dst + g * HW * 8;
        for (size_t m = mb; m < me; ++m) {
          const float* xr = x + m * C + g * 8;
          const float sc = sc_buf[m - mb];
          uint16_t* d = dg + m * 8;
          for (size_t k = 0; k < n; ++k) d[k] = toHalf(xr[k] * sc * w[g * 8 + k]);
          for (size_t k = n; k < 8; ++k) d[k] = 0;
        }
      }
    }
  }
#else
  rmsNormToNpuF16RowsScalar(x, w, dst, HW, C, m0, m1, eps, num, inv_scale);
#endif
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
  for (size_t g = 0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const uint16_t* p = src + (g * HW + m) * 8;
      const float* am = A + m * C + g * 8;
      float* ym = Y + m * C + g * 8;
#if defined(__aarch64__)
      if (n == 8) {
        const uint16x8_t h = vld1q_u16(p);
        float32x4_t f0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        float32x4_t f1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
        if (!unit) {
          f0 = vmulq_n_f32(f0, s);
          f1 = vmulq_n_f32(f1, s);
        }
        const float32x4_t a0 = vld1q_f32(am), a1 = vld1q_f32(am + 4);
        if constexpr (Op == BinOp::kAdd) {
          vst1q_f32(ym, vaddq_f32(a0, f0));
          vst1q_f32(ym + 4, vaddq_f32(a1, f1));
        } else {
          vst1q_f32(ym, vmulq_f32(a0, f0));
          vst1q_f32(ym + 4, vmulq_f32(a1, f1));
        }
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) {
        const float v = unit ? fromHalf(p[j]) : fromHalf(p[j]) * s;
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

}  // namespace rcdl::npu::cpu_opt

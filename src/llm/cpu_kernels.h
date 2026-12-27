/// Internal CPU kernels (ARM NEON fast paths + portable scalar reference) for the LLM runtime.
///
/// The NEON paths give the scalar code's results bit for bit, and the scalar code is the engine's
/// arithmetic as GCC compiled it before these kernels (-O3, GNU C++: a product feeding a sum is fused).
/// Where that fusing happened the scalar code says so with std::fma, so the results do not depend on
/// the compiler's choices.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rcdl::llm::cpu {

// ---- Portable scalar reference implementations --------------------------------

/// 1 / sqrt(mean(x^2) + eps), sum accumulated in double.
inline float rmsFactorScalar(const float* x, int n, float eps) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += double(x[i]) * double(x[i]);
  return 1.f / std::sqrt(float(s / n) + eps);
}

inline void rmsnormScalar(const float* x, const float* g, float* y, int n, float eps) {
  const float r = rmsFactorScalar(x, n, eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * r * g[i];
}

/// Unnormalised Walsh-Hadamard transform in place (Sylvester order, n a power of 2).
inline void fwhtScalar(float* x, int n) {
  for (int h = 1; h < n; h *= 2)
    for (int i = 0; i < n; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        const float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
}

/// x -> x diag(s) H_n / sqrt(n), in place.
inline void rotateScalar(float* x, const float* s, int n) {
  for (int i = 0; i < n; ++i) x[i] *= s[i];
  fwhtScalar(x, n);
  const float k = 1.f / std::sqrt(float(n));
  for (int i = 0; i < n; ++i) x[i] *= k;
}

/// x -> x kron(O, diag(s) H_b / sqrt(b)): down-projection input rotation.
inline void rotateDownScalar(float* x, float* u, const float* s_down, const float* o_down, int dm, int dblock) {
  for (int i = 0; i < dm; ++i) rotateScalar(x + size_t(i) * dblock, s_down, dblock);
  std::memcpy(u, x, size_t(dm) * size_t(dblock) * sizeof(float));
  for (int j = 0; j < dm; ++j) {
    float* o = x + size_t(j) * dblock;
    std::fill(o, o + dblock, 0.f);
    for (int i = 0; i < dm; ++i) {
      const float a = o_down[size_t(i) * dm + j];
      const float* ui = u + size_t(i) * dblock;
      for (int c = 0; c < dblock; ++c) o[c] = std::fma(a, ui[c], o[c]);
    }
  }
}

/// Sandwich norm into rotated residual stream: h += (rmsnorm(x) * g) * diag(s0) H_n / sqrt(n).
/// Overwrites x.
inline void addNormedRotatedScalar(float* h, float* x, const float* g, const float* s0, int n, float eps) {
  const float r = rmsFactorScalar(x, n, eps);
  for (int i = 0; i < n; ++i) x[i] = x[i] * r * g[i];
  rotateScalar(x, s0, n);
  for (int i = 0; i < n; ++i) h[i] += x[i];
}

/// Sandwich norm into unrotated residual stream: h += rmsnorm(x) * g.
inline void addNormedPlainScalar(float* h, const float* x, const float* g, int n, float eps) {
  const float r = rmsFactorScalar(x, n, eps);
  for (int i = 0; i < n; ++i) h[i] = std::fma(x[i] * r, g[i], h[i]);
}

/// One rotary pair turned by the angle with cosine c and sine s: (a, b) -> (a c - b s, b c + a s),
/// the first product of each fused and the second rounded.
inline void ropePair(float& a, float& b, float c, float s) {
  const float x = std::fma(a, c, -(b * s)), y = std::fma(b, c, a * s);
  a = x;
  b = y;
}

/// Apply 1D RoPE to pairs (x[i], x[i + R]) for i in [0, active) using precomputed cos/sin.
inline void applyRopeContiguousScalar(float* x, const float* cp, const float* sp, int R, int active) {
  for (int i = 0; i < active; ++i) ropePair(x[i], x[i + R], cp[i], sp[i]);
}

// ---- Active (NEON-accelerated on ARM, scalar fallback elsewhere) --------------

inline float rmsFactor(const float* x, int n, float eps) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  // The squares four at a time (exact in double), their sum in order as the scalar loop adds them: a
  // double sum in another order can round the float factor differently (about one row in five million).
  double s = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v = vld1q_f32(x + i);
    const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v)), hi = vcvt_high_f64_f32(v);
    const float64x2_t p0 = vmulq_f64(lo, lo), p1 = vmulq_f64(hi, hi);
    s += vgetq_lane_f64(p0, 0);
    s += vgetq_lane_f64(p0, 1);
    s += vgetq_lane_f64(p1, 0);
    s += vgetq_lane_f64(p1, 1);
  }
  for (; i < n; ++i) s += double(x[i]) * double(x[i]);
  return 1.f / std::sqrt(float(s / n) + eps);
#else
  return rmsFactorScalar(x, n, eps);
#endif
}

inline void rmsnorm(const float* x, const float* g, float* y, int n, float eps) {
#if defined(__ARM_NEON)
  const float r = rmsFactor(x, n, eps);
  const float32x4_t rv = vdupq_n_f32(r);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t x0 = vld1q_f32(x + i);
    const float32x4_t x1 = vld1q_f32(x + i + 4);
    const float32x4_t g0 = vld1q_f32(g + i);
    const float32x4_t g1 = vld1q_f32(g + i + 4);
    vst1q_f32(y + i, vmulq_f32(vmulq_f32(x0, rv), g0));
    vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(x1, rv), g1));
  }
  for (; i + 4 <= n; i += 4)
    vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), rv), vld1q_f32(g + i)));
  for (; i < n; ++i) y[i] = x[i] * r * g[i];
#else
  rmsnormScalar(x, g, y, n, eps);
#endif
}

inline void fwht(float* x, int n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  if (n < 8) {
    fwhtScalar(x, n);
    return;
  }
  // Fused stages h = 1, 2, 4 in registers over 8-float chunks (bit-exact with scalar).
  for (int i = 0; i < n; i += 8) {
    const float32x4_t a = vld1q_f32(x + i);      // [x0, x1, x2, x3]
    const float32x4_t b = vld1q_f32(x + i + 4);  // [x4, x5, x6, x7]

    // h = 1: pairs (0,1), (2,3), (4,5), (6,7)
    const float32x4_t e = vuzp1q_f32(a, b);  // [x0, x2, x4, x6]
    const float32x4_t o = vuzp2q_f32(a, b);  // [x1, x3, x5, x7]
    const float32x4_t s1 = vaddq_f32(e, o);  // [y0, y2, y4, y6]
    const float32x4_t d1 = vsubq_f32(e, o);  // [y1, y3, y5, y7]

    // h = 2: pairs (y0,y2), (y1,y3), (y4,y6), (y5,y7)
    const float32x4_t p = vtrn1q_f32(s1, d1);  // [y0, y1, y4, y5]
    const float32x4_t q = vtrn2q_f32(s1, d1);  // [y2, y3, y6, y7]
    const float32x4_t s2 = vaddq_f32(p, q);    // [z0, z1, z4, z5]
    const float32x4_t d2 = vsubq_f32(p, q);    // [z2, z3, z6, z7]

    // h = 4: pairs (z0..z3, z4..z7)
    const float32x4_t lo = vcombine_f32(vget_low_f32(s2), vget_low_f32(d2));
    const float32x4_t hi = vcombine_f32(vget_high_f32(s2), vget_high_f32(d2));
    vst1q_f32(x + i, vaddq_f32(lo, hi));
    vst1q_f32(x + i + 4, vsubq_f32(lo, hi));
  }
  // Stages h >= 8: each h is a multiple of 8.
  for (int h = 8; h < n; h *= 2) {
    for (int i = 0; i < n; i += 2 * h) {
      float* p0 = x + i;
      float* p1 = x + i + h;
      for (int j = 0; j < h; j += 8) {
        const float32x4_t a0 = vld1q_f32(p0 + j);
        const float32x4_t b0 = vld1q_f32(p1 + j);
        const float32x4_t a1 = vld1q_f32(p0 + j + 4);
        const float32x4_t b1 = vld1q_f32(p1 + j + 4);
        vst1q_f32(p0 + j, vaddq_f32(a0, b0));
        vst1q_f32(p1 + j, vsubq_f32(a0, b0));
        vst1q_f32(p0 + j + 4, vaddq_f32(a1, b1));
        vst1q_f32(p1 + j + 4, vsubq_f32(a1, b1));
      }
    }
  }
#else
  fwhtScalar(x, n);
#endif
}

inline void rotate(float* x, const float* s, int n) {
  const int b = n & -n;
  if (b != n) {  // block-diagonal Walsh-Hadamard (a width that is not a power of 2)
    for (int i = 0; i < n; i += b) rotateScalar(x + i, s + i, b);
    return;
  }
#if defined(__ARM_NEON)
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(s + i)));
    vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vld1q_f32(s + i + 4)));
  }
  for (; i < n; ++i) x[i] *= s[i];
  fwht(x, n);
  const float k = 1.f / std::sqrt(float(n));
  const float32x4_t kv = vdupq_n_f32(k);
  i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), kv));
    vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), kv));
  }
  for (; i < n; ++i) x[i] *= k;
#else
  rotateScalar(x, s, n);
#endif
}

inline void rotateDown(float* x, float* u, const float* s_down, const float* o_down, int dm, int dblock) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  for (int i = 0; i < dm; ++i) rotate(x + size_t(i) * dblock, s_down, dblock);
  std::memcpy(u, x, size_t(dm) * size_t(dblock) * sizeof(float));

  // Register-tiled block-mixing GEMM: 4 output blocks x 16 floats = 16 accumulators.
  int j = 0;
  for (; j + 4 <= dm; j += 4) {
    float* o0 = x + size_t(j + 0) * dblock;
    float* o1 = x + size_t(j + 1) * dblock;
    float* o2 = x + size_t(j + 2) * dblock;
    float* o3 = x + size_t(j + 3) * dblock;
    int c = 0;
    for (; c + 16 <= dblock; c += 16) {
      float32x4_t a00 = vdupq_n_f32(0.f), a01 = vdupq_n_f32(0.f), a02 = vdupq_n_f32(0.f), a03 = vdupq_n_f32(0.f);
      float32x4_t a10 = vdupq_n_f32(0.f), a11 = vdupq_n_f32(0.f), a12 = vdupq_n_f32(0.f), a13 = vdupq_n_f32(0.f);
      float32x4_t a20 = vdupq_n_f32(0.f), a21 = vdupq_n_f32(0.f), a22 = vdupq_n_f32(0.f), a23 = vdupq_n_f32(0.f);
      float32x4_t a30 = vdupq_n_f32(0.f), a31 = vdupq_n_f32(0.f), a32 = vdupq_n_f32(0.f), a33 = vdupq_n_f32(0.f);
      for (int i = 0; i < dm; ++i) {
        const float* ui = u + size_t(i) * dblock + c;
        const float32x4_t u0 = vld1q_f32(ui);
        const float32x4_t u1 = vld1q_f32(ui + 4);
        const float32x4_t u2 = vld1q_f32(ui + 8);
        const float32x4_t u3 = vld1q_f32(ui + 12);
        const float* od = o_down + size_t(i) * dm + j;
        const float w0 = od[0], w1 = od[1], w2 = od[2], w3 = od[3];
        a00 = vfmaq_n_f32(a00, u0, w0);
        a01 = vfmaq_n_f32(a01, u1, w0);
        a02 = vfmaq_n_f32(a02, u2, w0);
        a03 = vfmaq_n_f32(a03, u3, w0);
        a10 = vfmaq_n_f32(a10, u0, w1);
        a11 = vfmaq_n_f32(a11, u1, w1);
        a12 = vfmaq_n_f32(a12, u2, w1);
        a13 = vfmaq_n_f32(a13, u3, w1);
        a20 = vfmaq_n_f32(a20, u0, w2);
        a21 = vfmaq_n_f32(a21, u1, w2);
        a22 = vfmaq_n_f32(a22, u2, w2);
        a23 = vfmaq_n_f32(a23, u3, w2);
        a30 = vfmaq_n_f32(a30, u0, w3);
        a31 = vfmaq_n_f32(a31, u1, w3);
        a32 = vfmaq_n_f32(a32, u2, w3);
        a33 = vfmaq_n_f32(a33, u3, w3);
      }
      vst1q_f32(o0 + c, a00);
      vst1q_f32(o0 + c + 4, a01);
      vst1q_f32(o0 + c + 8, a02);
      vst1q_f32(o0 + c + 12, a03);
      vst1q_f32(o1 + c, a10);
      vst1q_f32(o1 + c + 4, a11);
      vst1q_f32(o1 + c + 8, a12);
      vst1q_f32(o1 + c + 12, a13);
      vst1q_f32(o2 + c, a20);
      vst1q_f32(o2 + c + 4, a21);
      vst1q_f32(o2 + c + 8, a22);
      vst1q_f32(o2 + c + 12, a23);
      vst1q_f32(o3 + c, a30);
      vst1q_f32(o3 + c + 4, a31);
      vst1q_f32(o3 + c + 8, a32);
      vst1q_f32(o3 + c + 12, a33);
    }
    for (; c < dblock; ++c) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int i = 0; i < dm; ++i) {
        const float uv = u[size_t(i) * dblock + c];
        const float* od = o_down + size_t(i) * dm + j;
        s0 = std::fma(od[0], uv, s0);
        s1 = std::fma(od[1], uv, s1);
        s2 = std::fma(od[2], uv, s2);
        s3 = std::fma(od[3], uv, s3);
      }
      o0[c] = s0;
      o1[c] = s1;
      o2[c] = s2;
      o3[c] = s3;
    }
  }
  // Remaining 1..3 output blocks (e.g. 3 when dm == 15).
  for (; j < dm; ++j) {
    float* o = x + size_t(j) * dblock;
    int c = 0;
    for (; c + 16 <= dblock; c += 16) {
      float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
      for (int i = 0; i < dm; ++i) {
        const float* ui = u + size_t(i) * dblock + c;
        const float w = o_down[size_t(i) * dm + j];
        a0 = vfmaq_n_f32(a0, vld1q_f32(ui), w);
        a1 = vfmaq_n_f32(a1, vld1q_f32(ui + 4), w);
        a2 = vfmaq_n_f32(a2, vld1q_f32(ui + 8), w);
        a3 = vfmaq_n_f32(a3, vld1q_f32(ui + 12), w);
      }
      vst1q_f32(o + c, a0);
      vst1q_f32(o + c + 4, a1);
      vst1q_f32(o + c + 8, a2);
      vst1q_f32(o + c + 12, a3);
    }
    for (; c < dblock; ++c) {
      float s = 0.f;
      for (int i = 0; i < dm; ++i) s = std::fma(o_down[size_t(i) * dm + j], u[size_t(i) * dblock + c], s);
      o[c] = s;
    }
  }
#else
  rotateDownScalar(x, u, s_down, o_down, dm, dblock);
#endif
}

inline void addNormedRotated(float* h, float* x, const float* g, const float* s0, int n, float eps) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  const float r = rmsFactor(x, n, eps);
  const float32x4_t rv = vdupq_n_f32(r);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), rv), vld1q_f32(g + i));
    const float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), rv), vld1q_f32(g + i + 4));
    vst1q_f32(x + i, vmulq_f32(x0, vld1q_f32(s0 + i)));
    vst1q_f32(x + i + 4, vmulq_f32(x1, vld1q_f32(s0 + i + 4)));
  }
  for (; i < n; ++i) x[i] = x[i] * r * g[i] * s0[i];
  fwht(x, n);
  // x / sqrt(n) rounded on its own, then added, in two passes as rotate() and the sum do (one
  // fused multiply-add would round once and move the residual stream's last bits).
  const float k = 1.f / std::sqrt(float(n));
  const float32x4_t kv = vdupq_n_f32(k);
  i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), kv));
    vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), kv));
  }
  for (; i < n; ++i) x[i] *= k;
  i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vld1q_f32(x + i)));
    vst1q_f32(h + i + 4, vaddq_f32(vld1q_f32(h + i + 4), vld1q_f32(x + i + 4)));
  }
  for (; i < n; ++i) h[i] += x[i];
#else
  addNormedRotatedScalar(h, x, g, s0, n, eps);
#endif
}

inline void addNormedPlain(float* h, const float* x, const float* g, int n, float eps) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  const float r = rmsFactor(x, n, eps);
  const float32x4_t rv = vdupq_n_f32(r);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t m0 = vmulq_f32(vld1q_f32(x + i), rv);
    const float32x4_t m1 = vmulq_f32(vld1q_f32(x + i + 4), rv);
    vst1q_f32(h + i, vfmaq_f32(vld1q_f32(h + i), m0, vld1q_f32(g + i)));
    vst1q_f32(h + i + 4, vfmaq_f32(vld1q_f32(h + i + 4), m1, vld1q_f32(g + i + 4)));
  }
  for (; i < n; ++i) h[i] = std::fma(x[i] * r, g[i], h[i]);
#else
  addNormedPlainScalar(h, x, g, n, eps);
#endif
}

inline void applyRopeContiguous(float* x, const float* cp, const float* sp, int R, int active) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  int i = 0;
  for (; i + 4 <= active; i += 4) {
    const float32x4_t a = vld1q_f32(x + i);
    const float32x4_t b = vld1q_f32(x + i + R);
    const float32x4_t c = vld1q_f32(cp + i);
    const float32x4_t s = vld1q_f32(sp + i);
    // ropePair()'s arithmetic: a*c - b*s and b*c + a*s, the first product fused, the second rounded.
    vst1q_f32(x + i, vfmaq_f32(vnegq_f32(vmulq_f32(b, s)), a, c));
    vst1q_f32(x + i + R, vfmaq_f32(vmulq_f32(a, s), b, c));
  }
  for (; i < active; ++i) ropePair(x[i], x[i + R], cp[i], sp[i]);
#else
  applyRopeContiguousScalar(x, cp, sp, R, active);
#endif
}

}  // namespace rcdl::llm::cpu

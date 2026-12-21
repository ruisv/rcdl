// SPDX-License-Identifier: Apache-2.0
//
// Between the CPU's float planes ([C][HW]) and the NPU's channel layout
// ([C/A][HW][A], A = 16 int8 or 8 fp16): one group of A channels, pixels
// [k0, k1). NEON transposes a block of A pixels at a time; the arithmetic is
// the scalar tail's, so the values are the same bit for bit.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "half.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu::layout {

#if defined(__aarch64__)
// Rows to columns: log2(n) rounds of interleaving the two halves.
inline void transpose16(int8x16_t r[16]) {
  int8x16_t t[16];
  for (int round = 0; round < 4; ++round) {
    for (int i = 0; i < 8; ++i) t[2 * i] = vzip1q_s8(r[i], r[i + 8]), t[2 * i + 1] = vzip2q_s8(r[i], r[i + 8]);
    for (int i = 0; i < 16; ++i) r[i] = t[i];
  }
}
inline void transpose8(uint16x8_t r[8]) {
  uint16x8_t t[8];
  for (int round = 0; round < 3; ++round) {
    for (int i = 0; i < 4; ++i) t[2 * i] = vzip1q_u16(r[i], r[i + 4]), t[2 * i + 1] = vzip2q_u16(r[i], r[i + 4]);
    for (int i = 0; i < 8; ++i) r[i] = t[i];
  }
}
#endif

/// clamp(rint(v) + zp, 0, 255) - 128, a tie to even; a value past int32
/// saturates (a plain conversion and sum wrapped it to the other end).
inline int8_t quant8(float v, int zp) {
#if defined(__aarch64__)
  const int64_t q = int64_t(vcvtns_s32_f32(v)) + zp;
#else
  const double r = std::rint(double(v));
  const int64_t q = (r != r ? 0 : int64_t(std::min(2147483647.0, std::max(-2147483648.0, r)))) + zp;
#endif
  return int8_t(std::min<int64_t>(255, std::max<int64_t>(0, q)) - 128);
}

/// y = (q - zp) * s, `zp` in the stored int8's domain; n of the 16 channels.
inline void int8ToFloat(const int8_t* src, float* dst, size_t HW, int n, size_t k0, size_t k1, float s, int zp) {
  size_t k = k0;
#if defined(__aarch64__)
  const int32x4_t z = vdupq_n_s32(zp);
  for (; k + 16 <= k1; k += 16) {
    int8x16_t r[16];
    for (int i = 0; i < 16; ++i) r[i] = vld1q_s8(src + (k + size_t(i)) * 16);
    transpose16(r);
    for (int j = 0; j < n; ++j) {
      float* d = dst + size_t(j) * HW + k;
      const int16x8_t h[2] = {vmovl_s8(vget_low_s8(r[j])), vmovl_s8(vget_high_s8(r[j]))};
      for (int i = 0; i < 2; ++i) {
        vst1q_f32(d + 8 * i, vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_low_s16(h[i])), z)), s));
        vst1q_f32(d + 8 * i + 4, vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_high_s16(h[i])), z)), s));
      }
    }
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < n; ++j) dst[size_t(j) * HW + k] = float(int(src[k * 16 + size_t(j)]) - zp) * s;
}

/// int8ToFloat() with a scale and a zero point per channel of the group.
inline void int8ToFloatPc(const int8_t* src, float* dst, size_t HW, int n, size_t k0, size_t k1, const float* s,
                          const float* zp) {
  size_t k = k0;
#if defined(__aarch64__)
  for (; k + 16 <= k1; k += 16) {
    int8x16_t r[16];
    for (int i = 0; i < 16; ++i) r[i] = vld1q_s8(src + (k + size_t(i)) * 16);
    transpose16(r);
    for (int j = 0; j < n; ++j) {
      float* d = dst + size_t(j) * HW + k;
      const int16x8_t h[2] = {vmovl_s8(vget_low_s8(r[j])), vmovl_s8(vget_high_s8(r[j]))};
      for (int i = 0; i < 2; ++i) {
        vst1q_f32(d + 8 * i, vmulq_n_f32(vsubq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h[i]))), vdupq_n_f32(zp[j])), s[j]));
        vst1q_f32(d + 8 * i + 4, vmulq_n_f32(vsubq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h[i]))), vdupq_n_f32(zp[j])), s[j]));
      }
    }
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < n; ++j) dst[size_t(j) * HW + k] = (float(int(src[k * 16 + size_t(j)])) - zp[j]) * s[j];
}

/// q = clamp(rint(x * inv) + zp, 0, 255) - 128; channels from n on get zp - 128.
inline void floatToInt8(const float* src, int8_t* dst, size_t HW, int n, size_t k0, size_t k1, float inv, int zp) {
  size_t k = k0;
#if defined(__aarch64__)
  const int32x4_t z = vdupq_n_s32(zp - 128);
  for (; k + 16 <= k1; k += 16) {
    int8x16_t r[16];
    for (int j = 0; j < 16; ++j) {
      if (j >= n) {
        r[j] = vdupq_n_s8(int8_t(zp - 128));
        continue;
      }
      const float* x = src + size_t(j) * HW + k;
      int16x4_t h[4];
      for (int i = 0; i < 4; ++i)
        h[i] = vqmovn_s32(vqaddq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 4 * i), inv)), z));
      r[j] = vcombine_s8(vqmovn_s16(vcombine_s16(h[0], h[1])), vqmovn_s16(vcombine_s16(h[2], h[3])));
    }
    transpose16(r);
    for (int i = 0; i < 16; ++i) vst1q_s8(dst + (k + size_t(i)) * 16, r[i]);
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < 16; ++j)
      dst[k * 16 + size_t(j)] =
          j >= n ? int8_t(zp - 128) : quant8(src[size_t(j) * HW + k] * inv, zp);
}

/// y = half * s; n of the 8 channels.
inline void halfToFloat(const uint16_t* src, float* dst, size_t HW, int n, size_t k0, size_t k1, float s) {
  size_t k = k0;
#if defined(__aarch64__)
  for (; k + 8 <= k1; k += 8) {
    uint16x8_t r[8];
    for (int i = 0; i < 8; ++i) r[i] = vld1q_u16(src + (k + size_t(i)) * 8);
    transpose8(r);
    for (int j = 0; j < n; ++j) {
      float* d = dst + size_t(j) * HW + k;
      vst1q_f32(d, vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r[j]))), s));
      vst1q_f32(d + 4, vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r[j]))), s));
    }
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < n; ++j) dst[size_t(j) * HW + k] = fromHalf(src[k * 8 + size_t(j)]) * s;
}

/// half = x / s; channels from n on get 0.
inline void floatToHalf(const float* src, uint16_t* dst, size_t HW, int n, size_t k0, size_t k1, float s) {
  size_t k = k0;
#if defined(__aarch64__)
  const float32x4_t d4 = vdupq_n_f32(s);
  for (; k + 8 <= k1; k += 8) {
    uint16x8_t r[8];
    for (int j = 0; j < 8; ++j) {
      const float* x = src + size_t(j) * HW + k;
      r[j] = j >= n ? vdupq_n_u16(0)
                    : vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdivq_f32(vld1q_f32(x), d4))),
                                   vreinterpret_u16_f16(vcvt_f16_f32(vdivq_f32(vld1q_f32(x + 4), d4))));
    }
    transpose8(r);
    for (int i = 0; i < 8; ++i) vst1q_u16(dst + (k + size_t(i)) * 8, r[i]);
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < 8; ++j)
      dst[k * 8 + size_t(j)] = j < n ? toHalf(src[size_t(j) * HW + k] / s) : uint16_t(0);
}

// The rows layout ([HW][C] on the CPU, the NPU's [C/A][HW][A]): tokens
// [m0, m1), a group of channels at a time, so a block of tokens reads each
// group's atoms contiguously and writes its rows at one offset.
inline void rowsHalfToFloat(const uint16_t* src, float* Y, size_t HW, size_t C, size_t m0, size_t m1, float s) {
  const bool unit = s == 1.f;
  for (size_t g = 0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const uint16_t* a = src + (g * HW + m) * 8;
      float* d = Y + m * C + g * 8;
#if defined(__aarch64__)
      if (n == 8) {
        const uint16x8_t h = vld1q_u16(a);
        if (unit) {
          vst1q_f32(d, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
          vst1q_f32(d + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
        } else {
          vst1q_f32(d, vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))), s));
          vst1q_f32(d + 4, vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))), s));
        }
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) d[j] = unit ? fromHalf(a[j]) : fromHalf(a[j]) * s;
    }
  }
}

/// y = (q - zp) * s, `zp` in the stored int8's domain.
inline void rowsInt8ToFloat(const int8_t* src, float* Y, size_t HW, size_t C, size_t m0, size_t m1, float s, int zp) {
  for (size_t g = 0; g * 16 < C; ++g) {
    const size_t n = std::min<size_t>(16, C - g * 16);
    for (size_t m = m0; m < m1; ++m) {
      const int8_t* a = src + (g * HW + m) * 16;
      float* d = Y + m * C + g * 16;
#if defined(__aarch64__)
      if (n == 16) {
        const int32x4_t z = vdupq_n_s32(zp);
        const int8x16_t q = vld1q_s8(a);
        const int16x8_t h[2] = {vmovl_s8(vget_low_s8(q)), vmovl_s8(vget_high_s8(q))};
        for (int i = 0; i < 2; ++i) {
          vst1q_f32(d + 8 * i, vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_low_s16(h[i])), z)), s));
          vst1q_f32(d + 8 * i + 4, vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_high_s16(h[i])), z)), s));
        }
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) d[j] = float(int(a[j]) - zp) * s;
    }
  }
}

inline void rowsFloatToHalf(const float* X, uint16_t* dst, size_t HW, size_t C, size_t m0, size_t m1, float inv) {
#if defined(__aarch64__)
  const bool unit = inv == 1.f;
  size_t m = m0;
  for (; m + 4 <= m1; m += 4) {
    const float* x0 = X + (m + 0) * C;
    const float* x1 = X + (m + 1) * C;
    const float* x2 = X + (m + 2) * C;
    const float* x3 = X + (m + 3) * C;
    for (size_t g = 0; g * 8 < C; ++g) {
      const size_t n = std::min<size_t>(8, C - g * 8);
      uint16_t* d = dst + (g * HW + m) * 8;
      if (n == 8) {
        const size_t o = g * 8;
        if (unit) {
          vst1q_u16(d, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x0 + o))),
                                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x0 + o + 4)))));
          vst1q_u16(d + 8, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x1 + o))),
                                        vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x1 + o + 4)))));
          vst1q_u16(d + 16, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x2 + o))),
                                         vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x2 + o + 4)))));
          vst1q_u16(d + 24, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x3 + o))),
                                         vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x3 + o + 4)))));
        } else {
          vst1q_u16(d, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x0 + o), inv))),
                                    vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x0 + o + 4), inv)))));
          vst1q_u16(d + 8, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x1 + o), inv))),
                                        vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x1 + o + 4), inv)))));
          vst1q_u16(d + 16, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x2 + o), inv))),
                                         vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x2 + o + 4), inv)))));
          vst1q_u16(d + 24, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x3 + o), inv))),
                                         vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x3 + o + 4), inv)))));
        }
        continue;
      }
      for (size_t r = 0; r < 4; ++r) {
        const float* xr = X + (m + r) * C + g * 8;
        for (size_t j = 0; j < n; ++j) d[r * 8 + j] = toHalf(xr[j] * inv);
        for (size_t j = n; j < 8; ++j) d[r * 8 + j] = 0;
      }
    }
  }
  for (; m < m1; ++m) {
    const float* xm = X + m * C;
    for (size_t g = 0; g * 8 < C; ++g) {
      const size_t n = std::min<size_t>(8, C - g * 8);
      uint16_t* d = dst + (g * HW + m) * 8;
      if (n == 8) {
        if (unit) {
          vst1q_u16(d, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(xm + g * 8))),
                                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(xm + g * 8 + 4)))));
        } else {
          vst1q_u16(d, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(xm + g * 8), inv))),
                                    vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(xm + g * 8 + 4), inv)))));
        }
        continue;
      }
      for (size_t j = 0; j < n; ++j) d[j] = toHalf(xm[g * 8 + j] * inv);
      for (size_t j = n; j < 8; ++j) d[j] = 0;
    }
  }
#else
  for (size_t g = 0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const float* x = X + m * C + g * 8;
      uint16_t* d = dst + (g * HW + m) * 8;
      for (size_t j = 0; j < n; ++j) d[j] = toHalf(x[j] * inv);
      for (size_t j = n; j < 8; ++j) d[j] = 0;
    }
  }
#endif
}

inline void rowsFloatToInt8(const float* X, int8_t* dst, size_t HW, size_t C, size_t m0, size_t m1, float inv, int zp) {
  for (size_t g = 0; g * 16 < C; ++g) {
    const size_t n = std::min<size_t>(16, C - g * 16);
    for (size_t m = m0; m < m1; ++m) {
      const float* x = X + m * C + g * 16;
      int8_t* d = dst + (g * HW + m) * 16;
#if defined(__aarch64__)
      if (n == 16) {
        const int32x4_t z = vdupq_n_s32(zp - 128);
        int16x4_t h[4];
        for (int i = 0; i < 4; ++i)
          h[i] = vqmovn_s32(vqaddq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 4 * i), inv)), z));
        vst1q_s8(d, vcombine_s8(vqmovn_s16(vcombine_s16(h[0], h[1])), vqmovn_s16(vcombine_s16(h[2], h[3]))));
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) d[j] = quant8(x[j] * inv, zp);
      for (size_t j = n; j < 16; ++j) d[j] = int8_t(zp - 128);
    }
  }
}

}  // namespace rcdl::npu::layout

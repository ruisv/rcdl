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
#include <cstring>
#include <limits>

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

// A tensor out of a lookup table is integers times the table's step `s`, and the NPU writes what
// passes 65504 of them as infinity. Its own convolutions read that as a number again; on the CPU
// it would be infinite, and NaN one operator later. So the table's last value holds there. A
// tensor in real values (s = 1) keeps the infinities it has.
inline float tableEnd(float s) { return s == 1.f ? std::numeric_limits<float>::infinity() : 65504.f * s; }
inline float scaledHalf(uint16_t h, float s, float end) {
  const float v = fromHalf(h) * s;
  return v > end ? end : v < -end ? -end : v;
}
#if defined(__aarch64__)
inline float32x4_t scaledHalf(float16x4_t h, float s, float32x4_t end) {
  return vmaxq_f32(vminq_f32(vmulq_n_f32(vcvt_f32_f16(h), s), end), vnegq_f32(end));
}
#endif

// The conversions of a channel group between its pixels' atoms and planes go through a block on
// the stack: kStage pixels of one plane at a time, then of the next. Straight across, every
// 16 pixels touch 16 (or 8) planes far apart, more streams than a core's prefetcher follows
// (float to int8, 32 x 308 x 308: 9.0 ms on an RK3576, 2.5 staged; on an RK3588 2.5 and 0.95).
constexpr size_t kStage = 256;

#if defined(__aarch64__)
/// 16 stored int8 as floats: f(float32x4_t of int32 as it is) for each four.
template <typename F>
inline void widen16(int8x16_t q, float* d, const F& f) {
  const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
  vst1q_f32(d, f(vmovl_s16(vget_low_s16(lo))));
  vst1q_f32(d + 4, f(vmovl_s16(vget_high_s16(lo))));
  vst1q_f32(d + 8, f(vmovl_s16(vget_low_s16(hi))));
  vst1q_f32(d + 12, f(vmovl_s16(vget_high_s16(hi))));
}

/// Pixels [k, k + 16 nb) of a group's atoms as 16 runs of int8.
inline void stageInt8(const int8_t* src, size_t k, size_t nb, int8_t t[16][kStage]) {
  for (size_t b = 0; b < nb; ++b) {
    int8x16_t r[16];
    for (size_t i = 0; i < 16; ++i) r[i] = vld1q_s8(src + (k + b * 16 + i) * 16);
    transpose16(r);
    for (size_t j = 0; j < 16; ++j) vst1q_s8(t[j] + b * 16, r[j]);
  }
}
#endif

/// y = (q - zp) * s, `zp` in the stored int8's domain; n of the 16 channels.
inline void int8ToFloat(const int8_t* src, float* dst, size_t HW, int n, size_t k0, size_t k1, float s, int zp) {
  size_t k = k0;
#if defined(__aarch64__)
  const int32x4_t z = vdupq_n_s32(zp);
  alignas(64) int8_t t[16][kStage];
  while (k + 16 <= k1) {
    const size_t nb = std::min(kStage, k1 - k) / 16;
    stageInt8(src, k, nb, t);
    for (int j = 0; j < n; ++j)
      for (size_t b = 0; b < nb; ++b)
        widen16(vld1q_s8(t[j] + b * 16), dst + size_t(j) * HW + k + b * 16,
                [&](int32x4_t q) { return vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(q, z)), s); });
    k += nb * 16;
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
  alignas(64) int8_t t[16][kStage];
  while (k + 16 <= k1) {
    const size_t nb = std::min(kStage, k1 - k) / 16;
    stageInt8(src, k, nb, t);
    for (int j = 0; j < n; ++j) {
      const float32x4_t z = vdupq_n_f32(zp[j]);
      for (size_t b = 0; b < nb; ++b)
        widen16(vld1q_s8(t[j] + b * 16), dst + size_t(j) * HW + k + b * 16,
                [&](int32x4_t q) { return vmulq_n_f32(vsubq_f32(vcvtq_f32_s32(q), z), s[j]); });
    }
    k += nb * 16;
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
  alignas(64) int8_t t[16][kStage];
  for (int j = n; j < 16; ++j) std::memset(t[j], zp - 128, kStage);
  while (k + 16 <= k1) {
    const size_t nb = std::min(kStage, k1 - k) / 16;
    for (int j = 0; j < n; ++j) {
      const float* x = src + size_t(j) * HW + k;
      for (size_t b = 0; b < nb; ++b, x += 16) {
        int16x4_t h[4];
        for (int i = 0; i < 4; ++i)
          h[i] = vqmovn_s32(vqaddq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 4 * i), inv)), z));
        vst1q_s8(t[j] + b * 16, vcombine_s8(vqmovn_s16(vcombine_s16(h[0], h[1])), vqmovn_s16(vcombine_s16(h[2], h[3]))));
      }
    }
    for (size_t b = 0; b < nb; ++b) {
      int8x16_t r[16];
      for (size_t j = 0; j < 16; ++j) r[j] = vld1q_s8(t[j] + b * 16);
      transpose16(r);
      for (size_t i = 0; i < 16; ++i) vst1q_s8(dst + (k + b * 16 + i) * 16, r[i]);
    }
    k += nb * 16;
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < 16; ++j)
      dst[k * 16 + size_t(j)] =
          j >= n ? int8_t(zp - 128) : quant8(src[size_t(j) * HW + k] * inv, zp);
}

/// y = half * s (tableEnd()); n of the 8 channels.
inline void halfToFloat(const uint16_t* src, float* dst, size_t HW, int n, size_t k0, size_t k1, float s) {
  size_t k = k0;
  const float end = tableEnd(s);
#if defined(__aarch64__)
  const float32x4_t end4 = vdupq_n_f32(end);
  alignas(64) uint16_t t[8][kStage];
  while (k + 8 <= k1) {
    const size_t nb = std::min(kStage, k1 - k) / 8;
    for (size_t b = 0; b < nb; ++b) {
      uint16x8_t r[8];
      for (size_t i = 0; i < 8; ++i) r[i] = vld1q_u16(src + (k + b * 8 + i) * 8);
      transpose8(r);
      for (int j = 0; j < 8; ++j) vst1q_u16(t[j] + b * 8, r[j]);
    }
    for (int j = 0; j < n; ++j) {
      float* d = dst + size_t(j) * HW + k;
      for (size_t b = 0; b < nb; ++b, d += 8) {
        const uint16x8_t h = vld1q_u16(t[j] + b * 8);
        vst1q_f32(d, scaledHalf(vreinterpret_f16_u16(vget_low_u16(h)), s, end4));
        vst1q_f32(d + 4, scaledHalf(vreinterpret_f16_u16(vget_high_u16(h)), s, end4));
      }
    }
    k += nb * 8;
  }
#endif
  for (; k < k1; ++k)
    for (int j = 0; j < n; ++j) dst[size_t(j) * HW + k] = scaledHalf(src[k * 8 + size_t(j)], s, end);
}

/// half = x / s; channels from n on get 0.
inline void floatToHalf(const float* src, uint16_t* dst, size_t HW, int n, size_t k0, size_t k1, float s) {
  size_t k = k0;
#if defined(__aarch64__)
  const float32x4_t d4 = vdupq_n_f32(s);
  alignas(64) uint16_t t[8][kStage];
  for (int j = n; j < 8; ++j) std::memset(t[j], 0, sizeof(t[j]));
  while (k + 8 <= k1) {
    const size_t nb = std::min(kStage, k1 - k) / 8;
    for (int j = 0; j < n; ++j) {
      const float* x = src + size_t(j) * HW + k;
      for (size_t b = 0; b < nb; ++b, x += 8)
        vst1q_u16(t[j] + b * 8, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdivq_f32(vld1q_f32(x), d4))),
                                             vreinterpret_u16_f16(vcvt_f16_f32(vdivq_f32(vld1q_f32(x + 4), d4)))));
    }
    for (size_t b = 0; b < nb; ++b) {
      uint16x8_t r[8];
      for (int j = 0; j < 8; ++j) r[j] = vld1q_u16(t[j] + b * 8);
      transpose8(r);
      for (size_t i = 0; i < 8; ++i) vst1q_u16(dst + (k + b * 8 + i) * 8, r[i]);
    }
    k += nb * 8;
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
  const float end = tableEnd(s);
  size_t g0 = 0;
#if defined(__aarch64__)
  const float32x4_t end4 = vdupq_n_f32(end);
  const auto put = [&](const uint16_t* a, float* d) {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(a));
    vst1q_f32(d, unit ? vcvt_f32_f16(vget_low_f16(h)) : scaledHalf(vget_low_f16(h), s, end4));
    vst1q_f32(d + 4, unit ? vcvt_f32_f16(vget_high_f16(h)) : scaledHalf(vget_high_f16(h), s, end4));
  };
  // Two groups at once fill a cache line of each row, and four rows at once stay within two ways
  // of a small cache (one group and 32 rows: 1.8 ms for 4096 x 256 on an RK3576, 1.1 so).
  g0 = C / 16 * 2;
  for (size_t m = m0; m < m1; m += 4)
    for (size_t g = 0; g < g0; g += 2) {
      const uint16_t *a = src + (g * HW + m) * 8, *b = a + HW * 8;
      __builtin_prefetch(a + 64);
      __builtin_prefetch(b + 64);
      for (size_t i = 0; i < std::min<size_t>(4, m1 - m); ++i) {
        float* d = Y + (m + i) * C + g * 8;
        put(a + i * 8, d);
        put(b + i * 8, d + 8);
      }
    }
#endif
  for (size_t g = g0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const uint16_t* a = src + (g * HW + m) * 8;
      float* d = Y + m * C + g * 8;
#if defined(__aarch64__)
      if (n == 8) {
        put(a, d);
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) d[j] = unit ? fromHalf(a[j]) : scaledHalf(a[j], s, end);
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
  size_t g0 = 0;
#if defined(__aarch64__)
  const bool unit = inv == 1.f;
  const auto half = [&](const float* x) {
    const float32x4_t a = vld1q_f32(x), b = vld1q_f32(x + 4);
    return vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(unit ? a : vmulq_n_f32(a, inv))),
                        vreinterpret_u16_f16(vcvt_f16_f32(unit ? b : vmulq_n_f32(b, inv))));
  };
  // (as rowsHalfToFloat: a line of each row read once, 16 rows on the stack before they go out)
  g0 = C / 16 * 2;
  alignas(64) uint16_t t[2][16 * 8];
  for (size_t m = m0; m < m1; m += 16) {
    const size_t n = std::min<size_t>(16, m1 - m);
    for (size_t g = 0; g < g0; g += 2) {
      for (size_t i = 0; i < n; ++i) {
        const float* x = X + (m + i) * C + g * 8;
        __builtin_prefetch(x + 64);
        vst1q_u16(t[0] + i * 8, half(x));
        vst1q_u16(t[1] + i * 8, half(x + 8));
      }
      for (size_t h = 0; h < 2; ++h) std::memcpy(dst + ((g + h) * HW + m) * 8, t[h], n * 16);
    }
  }
#endif
  for (size_t g = g0; g * 8 < C; ++g) {
    const size_t n = std::min<size_t>(8, C - g * 8);
    for (size_t m = m0; m < m1; ++m) {
      const float* x = X + m * C + g * 8;
      uint16_t* d = dst + (g * HW + m) * 8;
#if defined(__aarch64__)
      if (n == 8) {
        vst1q_u16(d, half(x));
        continue;
      }
#endif
      for (size_t j = 0; j < n; ++j) d[j] = toHalf(x[j] * inv);
      for (size_t j = n; j < 8; ++j) d[j] = 0;
    }
  }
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

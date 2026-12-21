// exp() of four floats at a time, the values of the C library's expf: its method (the reduction
// to 32nds of a power of two and a cubic, in double; ARM's optimized routines, which glibc has
// taken since 2.28) in two lanes of double, the steps fused that its scalar build fuses.
// Compared with glibc's on an RK3576 over every float: no difference.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu {

#if defined(__aarch64__)
namespace detail {
/// 2^(i / 32) less i in the exponent's units of 1 / 32: the bits of k / 32 are then added whole.
inline const uint64_t* expTable() {
  static const struct T {
    uint64_t v[32];
    T() {
      for (int i = 0; i < 32; ++i) {
        const double d = double(std::exp2(static_cast<long double>(i) / 32));
        std::memcpy(&v[i], &d, 8);
        v[i] -= uint64_t(i) << 47;
      }
    }
  } t;
  return t.v;
}
inline float64x2_t exp2lanes(float64x2_t x, const uint64_t* tab) {
  const float64x2_t inv = vdupq_n_f64(0x1.71547652b82fep+0 * 32);
  float64x2_t p = vmulq_f64(inv, x);
  asm("" : "+w"(p));  // (the library's build rounds here: the compiler must not fuse it with the next)
  const float64x2_t kd = vrndaq_f64(p), r = vsubq_f64(p, kd);
  const int64x2_t ki = vcvtq_s64_f64(kd);
  const uint64_t k0 = uint64_t(vgetq_lane_s64(ki, 0)), k1 = uint64_t(vgetq_lane_s64(ki, 1));
  const uint64x2_t t = vcombine_u64(vcreate_u64(tab[k0 % 32] + (k0 << 47)), vcreate_u64(tab[k1 % 32] + (k1 << 47)));
  const float64x2_t z = vfmaq_f64(vdupq_n_f64(0x1.ebfce50fac4f3p-3 / 32 / 32), vdupq_n_f64(0x1.c6af84b912394p-5 / 32 / 32 / 32), r);
  const float64x2_t y = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(0x1.62e42ff0c52d6p-1 / 32), r);
  return vmulq_f64(vfmaq_f64(y, z, vmulq_f64(r, r)), vreinterpretq_f64_u64(t));
}
}  // namespace detail

/// exp of each; `tab` from detail::expTable().
inline float32x4_t vexpf(float32x4_t x, const uint64_t* tab) {
  // Below -104 it is 0 (an attention's mask: -inf, or -1e9); others past +-87, where the result
  // or a step on the way leaves the normal range, and NaN, go one at a time to the library.
  const uint32x4_t none = vcltq_f32(x, vdupq_n_f32(-104.f));
  if (vminvq_u32(none) != 0) return vdupq_n_f32(0.f);
  if (vminvq_u32(vorrq_u32(none, vcleq_f32(vabsq_f32(x), vdupq_n_f32(87.f)))) == 0) {
    float v[4];
    vst1q_f32(v, x);
    for (float& f : v) f = std::exp(f);
    return vld1q_f32(v);
  }
  const float32x4_t in = vbslq_f32(none, vdupq_n_f32(0.f), x);
  const float32x4_t y = vcvt_high_f32_f64(vcvt_f32_f64(detail::exp2lanes(vcvt_f64_f32(vget_low_f32(in)), tab)),
                                          detail::exp2lanes(vcvt_high_f64_f32(in), tab));
  return vbslq_f32(none, vdupq_n_f32(0.f), y);
}
#endif

/// o[i] = exp(x[i] - m).
inline void expRun(const float* x, float m, float* o, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  const uint64_t* tab = detail::expTable();
  const float32x4_t mv = vdupq_n_f32(m);
  for (; i + 4 <= n; i += 4) vst1q_f32(o + i, vexpf(vsubq_f32(vld1q_f32(x + i), mv), tab));
#endif
  for (; i < n; ++i) o[i] = std::exp(x[i] - m);
}

/// 1 / (1 + exp(-x)).
inline void sigmoidRun(const float* x, float* o, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  const uint64_t* tab = detail::expTable();
  const float32x4_t one = vdupq_n_f32(1.f);
  for (; i + 4 <= n; i += 4) vst1q_f32(o + i, vdivq_f32(one, vaddq_f32(one, vexpf(vnegq_f32(vld1q_f32(x + i)), tab))));
#endif
  for (; i < n; ++i) o[i] = 1.f / (1.f + std::exp(-x[i]));
}

/// The largest of x[0 .. n), NaNs passed over; -inf for none.
inline float maxRun(const float* x, int64_t n) {
  float m = -INFINITY;
  int64_t i = 0;
#if defined(__aarch64__)
  float32x4_t v = vdupq_n_f32(m), w = v;
  for (; i + 8 <= n; i += 8) v = vmaxnmq_f32(v, vld1q_f32(x + i)), w = vmaxnmq_f32(w, vld1q_f32(x + i + 4));
  m = vmaxnmvq_f32(vmaxnmq_f32(v, w));
#endif
  for (; i < n; ++i)
    if (x[i] > m) m = x[i];
  return m;
}

}  // namespace rcdl::npu

// SPDX-License-Identifier: Apache-2.0
//
// A transposition whose last output axis is not the input's last, by blocks
// of 16 x 16: the plain loop reads one element per cache line and page
// (EdgeSAM's [4096][256]: 7.9 ms for a megabyte).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu {

/// Y[..., i (axis k), ..., j (last)] = X[...]: the axes k and last of the
/// output are the input's stride-1 axis and one of stride `sl`. `st` is the
/// input stride of each output axis, `out` the output shape.
struct BlockedTranspose {
  std::vector<int64_t> out, st, yst;
  int k = -1, last = -1;
  int64_t nk = 0, nl = 0, outer = 1;

  /// False when the transposition is not of this kind (the last output axis
  /// is the input's last, or one of the two has fewer than 16 elements).
  bool init(const std::vector<int64_t>& out_shape, const std::vector<int64_t>& in_strides) {
    out = out_shape;
    st = in_strides;
    last = int(out.size()) - 1;
    if (last < 1) return false;
    yst.assign(out.size(), 1);
    for (int d = last - 1; d >= 0; --d) yst[size_t(d)] = yst[size_t(d) + 1] * out[size_t(d) + 1];
    for (int d = 0; d < last; ++d)
      if (st[size_t(d)] == 1 && out[size_t(d)] > 1) k = d;
    if (k < 0 || st[size_t(last)] <= 1) return false;
    nk = out[size_t(k)];
    nl = out[size_t(last)];
    if (nk < 16 || nl < 16) return false;
    outer = 1;
    for (int d = 0; d < last; ++d)
      if (d != k) outer *= out[size_t(d)];
    return true;
  }
  /// Units of work: each is 16 rows of axis k in one outer block.
  int64_t units() const { return outer * ((nk + 15) / 16); }
  int64_t unitElements() const { return 16 * nl; }

  void run(const float* X, float* Y, int64_t a, int64_t e) const {
    const int64_t nb = (nk + 15) / 16, sl = st[size_t(last)], sk = yst[size_t(k)];
    for (int64_t u = a; u < e; ++u) {
      int64_t o = u / nb, xo = 0, yo = 0;
      for (int d = last - 1; d >= 0; --d) {
        if (d == k) continue;
        const int64_t n = out[size_t(d)], i = o % n;
        o /= n;
        xo += i * st[size_t(d)];
        yo += i * yst[size_t(d)];
      }
      const int64_t i0 = (u % nb) * 16, i1 = std::min(nk, i0 + 16);
      for (int64_t j0 = 0; j0 < nl; j0 += 16) {
        const int64_t j1 = std::min(nl, j0 + 16);
        int64_t i = i0;
#if defined(__aarch64__)
        for (; i + 4 <= i1; i += 4) {
          int64_t j = j0;
          for (; j + 4 <= j1; j += 4) {
            // X rows j..j+3 (sl apart), elements i..i+3: the 4 x 4 transpose
            const float* x = X + xo + i + j * sl;
            const float32x4_t r0 = vld1q_f32(x), r1 = vld1q_f32(x + sl), r2 = vld1q_f32(x + 2 * sl), r3 = vld1q_f32(x + 3 * sl);
            const float32x4x2_t t0 = vtrnq_f32(r0, r1), t1 = vtrnq_f32(r2, r3);
            float* y = Y + yo + i * sk + j;
            vst1q_f32(y, vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])));
            vst1q_f32(y + sk, vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])));
            vst1q_f32(y + 2 * sk, vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])));
            vst1q_f32(y + 3 * sk, vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1])));
          }
          for (; j < j1; ++j)
            for (int64_t q = 0; q < 4; ++q) Y[yo + (i + q) * sk + j] = X[xo + i + q + j * sl];
        }
#endif
        for (; i < i1; ++i)
          for (int64_t j = j0; j < j1; ++j) Y[yo + i * sk + j] = X[xo + i + j * sl];
      }
    }
  }
};

}  // namespace rcdl::npu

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
      int64_t j0 = 0;
#if defined(__aarch64__)
      // 16 rows of X, a line of each read once: rows a multiple of a cache way apart (an image's
      // planes: [64][128 x 128]) push each other out between one 4 x 4 block and the next.
      for (; i1 - i0 == 16 && j0 + 16 <= nl; j0 += 16) {
        alignas(64) float t[16][16];
        for (int64_t j = 0; j < 16; ++j) {
          const float* x = X + xo + i0 + (j0 + j) * sl;
          __builtin_prefetch(x + 16);
          for (int64_t q = 0; q < 16; q += 4) vst1q_f32(t[j] + q, vld1q_f32(x + q));
        }
        for (int64_t i = 0; i < 16; i += 4) {
          float32x4_t c[4][4];
          for (int64_t j = 0; j < 4; ++j) {
            const float32x4x2_t t0 = vtrnq_f32(vld1q_f32(t[4 * j] + i), vld1q_f32(t[4 * j + 1] + i));
            const float32x4x2_t t1 = vtrnq_f32(vld1q_f32(t[4 * j + 2] + i), vld1q_f32(t[4 * j + 3] + i));
            c[0][j] = vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0]));
            c[1][j] = vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1]));
            c[2][j] = vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0]));
            c[3][j] = vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]));
          }
          for (int64_t r = 0; r < 4; ++r) {
            float* y = Y + yo + (i0 + i + r) * sk + j0;
            for (int64_t j = 0; j < 4; ++j) vst1q_f32(y + 4 * j, c[r][j]);
          }
        }
      }
#endif
      for (; j0 < nl; j0 += 16) {
        const int64_t j1 = std::min(nl, j0 + 16);
        for (int64_t i = i0; i < i1; ++i)
          for (int64_t j = j0; j < j1; ++j) Y[yo + i * sk + j] = X[xo + i + j * sl];
      }
    }
  }
};

}  // namespace rcdl::npu

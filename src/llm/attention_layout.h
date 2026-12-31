// SPDX-License-Identifier: Apache-2.0
//
// The two ends of a prompt block's attention on the NPU. D is a multiple
// of 16. Each tensor on the device groups its channels by eight.
#pragma once

#include <arm_neon.h>

#include <algorithm>
#include <cstddef>

namespace rcdl::llm::cpu {

/// One KV head's query vectors from [row][head][D] to [D/8][M][8].
/// `q` points to its first head in row zero. Clear unused rows of a short block.
inline void packQueries(const float* q, int rows, int heads, int group, int dim, int M, float scale, float16_t* dst) {
  for (int d = 0; d < dim; d += 8) {
    float16_t* out = dst + size_t(d) * M;
    for (int t = 0; t < rows; ++t) {
      for (int g = 0; g < group; ++g, out += 8) {
        const float* p = q + (size_t(t) * heads + g) * dim + d;
        const float32x4_t lo = vmulq_n_f32(vld1q_f32(p), scale), hi = vmulq_n_f32(vld1q_f32(p + 4), scale);
        vst1q_f16(out, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
      }
    }
    std::fill(out, dst + size_t(d + 8) * M, float16_t(0));
  }
}

/// Sum 16 channels of each query into the worker's [2][count][8]
/// scratch tile. The source is [chunk][D/8][M][8], already at the
/// first query and first group of eight. Start with the first partial
/// (including signed zero), then add in chunk order.
inline void sumValues(const float16_t* src, int M, int dim, int chunks, int count, float* sums) {
  for (int c = 0; c < chunks; ++c) {
    for (int g = 0; g < 2; ++g) {
      const float16_t* p = src + (size_t(c) * dim + g * 8) * M;
      float* dst = sums + g * count * 8;
      for (int j = 0; j < count * 8; j += 8) {
        const float16x8_t h = vld1q_f16(p + j);
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(h)), hi = vcvt_high_f32_f16(h);
        if (c) {
          lo = vaddq_f32(vld1q_f32(dst + j), lo);
          hi = vaddq_f32(vld1q_f32(dst + j + 4), hi);
        }
        vst1q_f32(dst + j, lo);
        vst1q_f32(dst + j + 4, hi);
      }
    }
  }
}

/// Normalise one row of the tile, then apply a per-channel or a per-head gate.
inline void storeValues(const float* sums, int count, int row, float inv, const float* gates, float head, float* out) {
  for (int g = 0; g < 2; ++g) {
    const float* x = sums + (g * count + row) * 8;
    float32x4_t a = vmulq_n_f32(vld1q_f32(x), inv), b = vmulq_n_f32(vld1q_f32(x + 4), inv);
    if (gates) {
      a = vmulq_f32(a, vld1q_f32(gates + g * 8));
      b = vmulq_f32(b, vld1q_f32(gates + g * 8 + 4));
    } else if (head != 1.f) {
      a = vmulq_n_f32(a, head);
      b = vmulq_n_f32(b, head);
    }
    vst1q_f32(out + g * 8, a);
    vst1q_f32(out + g * 8 + 4, b);
  }
}

}  // namespace rcdl::llm::cpu

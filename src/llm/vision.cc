// SPDX-License-Identifier: Apache-2.0
#include "rcdl/llm/vision.h"

#include "../npu/cpu_ops.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rcdl::llm {

void visionGatedConv(const float* bx, const float* c, const float* taps, int gh, int gw, int channels,
                     float* z) {
  if (gh <= 0 || gw <= 0 || gh % 2 || gw % 2 || channels <= 0)
    throw std::invalid_argument("visionGatedConv: a grid of even sides (" + std::to_string(gh) + " x " +
                                std::to_string(gw) + ") and channels");
  const int n = gh * gw, bw = gw / 2, C = channels;
  // Each patch's nine neighbours' rows (-1 past the grid's edge), from its row in merge-block order.
  std::vector<int32_t> nb(size_t(n) * 9);
  for (int i = 0; i < n; ++i) {
    const int b = i / 4, q = i % 4;
    const int r = (b / bw) * 2 + q / 2, col = (b % bw) * 2 + q % 2;
    for (int t = 0; t < 9; ++t) {
      const int rr = r + t / 3 - 1, cc = col + t % 3 - 1;
      nb[size_t(i) * 9 + size_t(t)] =
          rr < 0 || rr >= gh || cc < 0 || cc >= gw ? -1 : ((rr / 2) * bw + cc / 2) * 4 + (rr % 2) * 2 + cc % 2;
    }
  }
  // Rows split between the threads, channels in blocks whose rows stay in the core's cache.
  constexpr int kBlock = 256;
  auto work = [&](int i0, int i1) {
    float acc[kBlock];
    for (int c0 = 0; c0 < C; c0 += kBlock) {
      const int cn = std::min(kBlock, C - c0);
      for (int i = i0; i < i1; ++i) {
        std::fill(acc, acc + cn, 0.f);
        for (int t = 0; t < 9; ++t) {
          const int32_t j = nb[size_t(i) * 9 + size_t(t)];
          if (j < 0) continue;
          const float* x = bx + size_t(j) * size_t(C) + size_t(c0);
          const float* w = taps + size_t(t) * size_t(C) + size_t(c0);
          for (int k = 0; k < cn; ++k) acc[k] += w[k] * x[k];
        }
        const float* g = c + size_t(i) * size_t(C) + size_t(c0);
        float* out = z + size_t(i) * size_t(C) + size_t(c0);
        for (int k = 0; k < cn; ++k) out[k] = g[k] * acc[k];
      }
    }
  };
  // (the NPU runtime's CPU workers: on the fast cores, their clock kept up between the NPU's pieces)
  rcdl::npu::cpu::parallelFor(n, [&](int64_t b, int64_t e) { work(int(b), int(e)); }, 32);
}

}  // namespace rcdl::llm

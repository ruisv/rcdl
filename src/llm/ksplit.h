// SPDX-License-Identifier: Apache-2.0
//
// K-dimension splitting plan for wide linear layers (e.g. mlp.down with K=7680
// or K=3584) so each NPU Conv2d slice fits beside double-buffered 32-kernel
// weight groups in the 12-bank CBUF without falling back to narrow columnBands.
#pragma once

#include <algorithm>

namespace rcdl::llm {

struct KSplitPlan {
  int kb = 0;  // slice width along K (0 when unsplit)
  int nb = 1;  // number of slices (1 when unsplit)

  int sliceOffset(int b) const { return nb > 1 ? b * kb : 0; }
  int sliceWidth(int b, int K) const { return nb > 1 ? std::min(kb, K - b * kb) : K; }
};

inline KSplitPlan planKSplit(int K, bool split, int max_k = 2048) {
  if (!split || K <= max_k || K % 16 != 0) return {};
  const int ks = (K + max_k - 1) / max_k;
  const int align = K % 32 == 0 ? 32 : 16;
  const int kb = ((K / align + ks - 1) / ks) * align;
  return {kb, (K + kb - 1) / kb};
}

}  // namespace rcdl::llm

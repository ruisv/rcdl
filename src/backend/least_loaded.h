// SPDX-License-Identifier: Apache-2.0
//
// Which context of a pool to take next when it has more contexts than the chip has NPU cores.
#pragma once

#include <cstddef>
#include <vector>

namespace rcdl::detail {

/// Of the contexts with free[i] != 0, the one on the core where the fewest others are at work, the
/// first of these; -1: none is free. Context i is on core i % cores; with cores <= 1 the first free one.
inline int leastLoaded(const std::vector<char>& free, int cores) {
  if (cores < 1) cores = 1;
  int best = -1, best_busy = 0;
  for (int i = 0; i < int(free.size()); ++i) {
    if (!free[std::size_t(i)]) continue;
    int busy = 0;
    if (cores > 1)
      for (int k = i % cores; k < int(free.size()); k += cores) busy += !free[std::size_t(k)];
    if (best < 0 || busy < best_busy) best = i, best_busy = busy;
    if (busy == 0) break;
  }
  return best;
}

}  // namespace rcdl::detail

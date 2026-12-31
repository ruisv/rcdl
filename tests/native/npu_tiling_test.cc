// Host unit test of src/npu/tiling.h: a task never reads more rows than FEATURE_GRAINS can hold.
#include <cstdio>

#include "tiling.h"

using namespace rcdl::npu::detail;

static int bad = 0;
static void expect(const char* what, unsigned got, unsigned want) {
  if (got == want) return;
  ++bad;
  std::printf("%s: got %u, expected %u\n", what, got, want);
}

int main() {
  expect("kernel 1", taskRowLimit(1, false, false), 1021);
  expect("kernel 3", taskRowLimit(3, false, false), 1019);
  expect("an image: its own check", taskRowLimit(3, true, false), 2047);
  expect("RK3576", taskRowLimit(3, false, true), 2047);
  expect("a short task", featureGrains(10, 3, 2), 53);
  expect("a tall task", featureGrains(100, 3, 1), 104);
  for (unsigned kh = 1; kh <= 1100; ++kh) {
    const unsigned most = taskRowLimit(kh, false, false);
    if (most < 1) ++bad;
    if (kh + 2 > kFeatureGrainsMax) continue;
    for (unsigned sy = 1; sy <= 7; ++sy)
      for (unsigned rows = 1; rows <= most; ++rows)
        if (featureGrains(rows, kh, sy) < rows + kh + 1) ++bad;
    if (featureGrains(most + 1, kh, 1) >= most + 1 + kh + 1) ++bad;  // (and not one row less than fits)
  }
  if (bad) std::printf("npu_tiling_test: %d wrong\n", bad);
  return bad != 0;
}

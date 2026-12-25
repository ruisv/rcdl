// SPDX-License-Identifier: Apache-2.0
//
// Limits on how a convolution is cut into tasks. No driver, no hardware: tests/native/npu_tiling_test.cc.
#pragma once

#include <algorithm>

namespace rcdl::npu::detail {

/// FEATURE_GRAINS, 10 bits: the input rows the convolution buffer cycles
/// through. We give a task its rows + the kernel's + 1, as the vendor
/// runtime does. That is more than the RK3588 needs. Measured with the
/// register capped below that, layers of up to 2047 rows: the first output
/// rows are wrong, differently each run, while register x entries (128
/// bytes) a row also stays under about 256, one bank of the buffer (1 entry
/// a row: wrong at 150, right at 256; 2 entries: wrong at 100, right at
/// 150). A row has an entry at least, so tasks past the register's end were
/// right with 1023 too (198 such layers, 5 runs each). taskRowLimit() keeps
/// them under it all the same: what was measured is no promise of the
/// hardware.
constexpr unsigned kFeatureGrainsMax = 1023;

/// The register's value for a task of `rows` input rows under a kernel of
/// `kh` rows (dilation included) and stride `sy`.
constexpr unsigned featureGrains(unsigned rows, unsigned kh, unsigned sy) {
  return std::min(kFeatureGrainsMax, std::max(50 + sy + 1, rows + kh + 1));
}

/// The most input rows one task may read. An image's register is its rows,
/// checked where it is written. RK3576: only the height's 2047. The value we write there at the
/// same address, 0xfff, does not matter: with 0xf in its place (this field 0)
/// layers of 52 to 2047 rows were right too (426 layers).
constexpr unsigned taskRowLimit(unsigned kh, bool image, bool rk3576) {
  constexpr unsigned kHeightMax = 2047;  // (the height registers' 11 bits)
  if (image || rk3576) return kHeightMax;
  return kh + 2 <= kFeatureGrainsMax ? kFeatureGrainsMax - kh - 1 : 1;
}

}  // namespace rcdl::npu::detail

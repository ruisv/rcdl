// The bitrates an MPP encoder is given. Internal.
#pragma once

#include <algorithm>
#include <cstdint>

namespace rcdl::detail {

struct BitrateBounds {
  int target = 0, max = 0, min = 0;  ///< bits a second
  bool ok = false;                   ///< MPP takes them
};

/// MPP wants each of the three above 1024 and below 100 * 2^20. With one outside it logs a line, puts
/// its default of 2 Mbit/s in place of all three and reports success.
constexpr std::int64_t kMppBpsMin = 1024 + 1;
constexpr std::int64_t kMppBpsMax = 100 * (std::int64_t{1} << 20) - 1;

/// The target and the corridor around it: 1/16 more, and 1/16 less (`constant`: CBR) or down to 1/16 of
/// it. The corridor gives way to MPP's limits; for a target outside them there is no answer (`ok` false).
inline BitrateBounds bitrateBounds(int kbps, bool constant) noexcept {
  const std::int64_t target = std::int64_t{kbps} * 1000;  // (int overflows at 126 Mbit/s, times 17)
  BitrateBounds b;
  b.ok = target >= kMppBpsMin && target <= kMppBpsMax;
  if (!b.ok) return b;
  b.target = static_cast<int>(target);
  b.max = static_cast<int>(std::min(target * 17 / 16, kMppBpsMax));
  b.min = static_cast<int>(std::max(target * (constant ? 15 : 1) / 16, kMppBpsMin));
  return b;
}

}  // namespace rcdl::detail

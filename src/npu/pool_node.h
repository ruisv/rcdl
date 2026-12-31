// SPDX-License-Identifier: Apache-2.0
//
// The numbers of a model file's NpuPool, and which part of the chip runs it.
#pragma once

#include <algorithm>
#include <string>

#include "mpack.h"
#include "rcdl/core/status.h"

namespace rcdl::npu {

struct PoolNode {
  int k, stride, top, bottom, left, right;

  /// Whether the pooling unit takes it. With a window past 8 or a stride larger
  /// than the window it never ends or gives wrong values (measured), and its
  /// registers hold a padding to 7. The CPU runs the others.
  bool unit() const { return k <= 8 && stride <= k && std::max({top, bottom, left, right}) <= 7; }
};

/// Reads them. What no file can mean is refused: nothing else, since a window
/// or a stride the unit has no registers for is the CPU's.
inline PoolNode poolOf(const mpack::Value& v) {
  const auto within = [](int64_t i, int64_t lo, const char* what) {
    if (i < lo || i > 65535) throw Error(-1, "RCDL npu model: NpuPool: " + std::string(what) + ": " + std::to_string(i) + " is out of range");
    return int(i);
  };
  const auto pads = v["pads"].ints();
  if (pads.size() != 4) throw Error(-1, "RCDL npu model: NpuPool: " + std::to_string(pads.size()) + " pads, not 4");
  return {within(v["k"].asInt(), 1, "k"),       within(v["stride"].asInt(), 1, "stride"), within(pads[0], -65535, "pads"),
          within(pads[1], -65535, "pads"), within(pads[2], -65535, "pads"),          within(pads[3], -65535, "pads")};
}

}  // namespace rcdl::npu

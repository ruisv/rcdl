// SPDX-License-Identifier: Apache-2.0
//
// How many kernels of a convolution one task of an RK3576 can compute, by the
// way their weights pass through the convolution buffer. No other header, so
// that a test can check it anywhere (tests/native/npu_cbuf_ring_test.cc).
#pragma once

#include <algorithm>
#include <cstddef>

namespace rcdl::npu::cbuf {

/// The weights of a convolution (not a depthwise one).
struct Weights {
  size_t positions = 1;  // kernel height x width
  unsigned channels = 0;  // input channels as stored
  unsigned bytes = 1;     // of a weight
  unsigned group = 32;    // kernels the NPU computes together
  unsigned unit = 1;      // the count of kernels is rounded up to this
};

constexpr size_t kBank = 65536;     // bytes
constexpr size_t kWeightBanks = 3;  // beside 4 of data; 2 beside 5, for groups of up to one bank

inline unsigned stored(const Weights& w, unsigned kernels) { return (kernels + w.unit - 1) / w.unit * w.unit; }

/// The bytes the NPU is told that `kernels` kernels have.
inline size_t toldBytes(const Weights& w, unsigned kernels) {
  return w.positions * w.channels * w.bytes * stored(w, kernels);
}

/// ... and those they take in the buffer: 32 input channels of a group at one
/// kernel position in whole 64-byte entries. Of whole groups both are the same.
inline size_t heldBytes(const Weights& w, unsigned kernels) {
  kernels = stored(w, kernels);
  const unsigned part = kernels % w.group;
  size_t row = size_t(w.channels) * w.bytes * (kernels - part);
  for (unsigned c = 0; part && c < w.channels; c += 32)
    row += (size_t(std::min(w.channels - c, 32u)) * part * w.bytes + 63) / 64 * 64;
  return row * w.positions;
}

/// How many of `kernels` kernels, the first of them the first of a group, one
/// task can compute. Their weights pass through the banks as a ring, a bank at
/// a time. So a group that touches a bank more than there are, where it lies,
/// never is in the buffer as a whole, and the NPU waits for ever (measured:
/// groups of 152, 168, 176 and 184 KB; none of 144, 160 or 192, which never
/// touch 4 banks). And the NPU ends the fetch by the size it is told: where
/// that ends within a bank and what the buffer holds passes it, the rest goes
/// into the bank the group being computed is read from, whose channels come out
/// wrong, differently each run (measured with 2, 3, 4 and 6 banks of weights).
inline unsigned taskKernels(const Weights& w, unsigned kernels) {
  size_t at = 0;
  for (unsigned k = 0; k < kernels; k += w.group) {
    const size_t end = at + heldBytes(w, std::min(kernels - k, w.group));
    if (k && (end - 1) / kBank - at / kBank >= kWeightBanks) return k;
    at = end;
  }
  const size_t told = (toldBytes(w, kernels) + kBank - 1) / kBank;
  const bool spills = told > 1 && at > told * kBank;
  return spills && kernels > w.group ? (kernels - 1) / w.group * w.group : kernels;
}

/// Whether a group of `kernels` kernels fits the buffer at all.
inline bool groupFits(const Weights& w, unsigned kernels) { return heldBytes(w, kernels) <= kWeightBanks * kBank; }

}  // namespace rcdl::npu::cbuf

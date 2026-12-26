// SPDX-License-Identifier: Apache-2.0
//
// The weights of a convolution in the NPU's convolution buffer. One rule, for
// the RK3588 (12 banks of 32 KB) and the RK3576 (7 of 64 KB a core):
//
//   Weights that are kept for the next task fit their banks completely.
//   Weights that are streamed through them are told to be what they take, and no
//   group of kernels touches more banks than there are.
//
// What they take counts the kernels that make an odd count whole, and the last
// group in whole 64-byte entries where it is not full. No other header, so that
// a test can check it anywhere (tests/native/npu_cbuf_ring_test.cc).
#pragma once

#include <algorithm>
#include <cstddef>

namespace rcdl::npu::cbuf {

/// The weights of a convolution (not a depthwise one).
struct Weights {
  size_t positions = 1;  // kernel height x width
  unsigned channels = 0;  // input channels as stored
  unsigned bits = 8;      // of a weight
  unsigned group = 32;    // kernels the NPU computes together
  unsigned unit = 1;      // the count of kernels is rounded up to this
};

constexpr size_t kBank = 65536;     // RK3576: bytes
constexpr size_t kWeightBanks = 3;  // RK3576: beside 4 of data; 2 beside 5, for groups of up to one bank

inline unsigned stored(const Weights& w, unsigned kernels) { return (kernels + w.unit - 1) / w.unit * w.unit; }

/// The bytes the NPU is told that `kernels` kernels have.
inline size_t toldBytes(const Weights& w, unsigned kernels) {
  return w.positions * w.channels * w.bits * stored(w, kernels) / 8;
}

/// ... and those they take in the buffer: 32 input channels of a group at one
/// kernel position in whole 64-byte entries. Of whole groups both are the same.
inline size_t heldBytes(const Weights& w, unsigned kernels) {
  kernels = stored(w, kernels);
  const unsigned part = kernels % w.group;
  size_t row = size_t(w.channels) * w.bits * (kernels - part) / 8;
  for (unsigned c = 0; part && c < w.channels; c += 32)
    row += (size_t(std::min(w.channels - c, 32u)) * part * w.bits / 8 + 63) / 64 * 64;
  return row * w.positions;
}

/// How many of `kernels` kernels, the first of them the first of a group, one
/// task can stream through `banks` banks of `bank` bytes; the ones past them get
/// a task of their own. The banks are a ring that is filled a bank at a time:
/// - A group that touches a bank more than there are, where it lies, never is in
///   the buffer as a whole, and the NPU waits for ever (measured: on an RK3576
///   groups of 152, 168, 176 and 184 KB with 3 banks, none of 144, 160 or 192,
///   which never touch 4; on an RK3588 one of 340 KB with 11).
/// - What a last group takes more than is told goes into a bank that a group
///   before it is still read from: that one's channels come out wrong,
///   differently each run (measured on an RK3576, most of all with the told size
///   just past a multiple of all the banks).
inline unsigned streamedKernels(const Weights& w, unsigned kernels, size_t bank, size_t banks) {
  size_t at = 0;
  for (unsigned k = 0; k < kernels; k += w.group) {
    const size_t end = at + heldBytes(w, std::min(kernels - k, w.group));
    if (k && (end - 1) / bank - at / bank >= banks) return k;
    at = end;
  }
  return kernels > w.group && at > banks * bank && at != toldBytes(w, kernels) ? (kernels - 1) / w.group * w.group : kernels;
}

/// ... on an RK3576, in whichever banks it gives them.
inline unsigned taskKernels(const Weights& w, unsigned kernels) {
  const bool small = toldBytes(w, std::min(kernels, w.group)) <= kBank;
  return streamedKernels(w, kernels, kBank, small ? kWeightBanks - 1 : kWeightBanks);
}

/// RK3576: whether a group of `kernels` kernels fits the buffer at all.
inline bool groupFits(const Weights& w, unsigned kernels) { return heldBytes(w, kernels) <= kWeightBanks * kBank; }

/// RK3576: how many of `channels` channels of an int8 depthwise convolution one
/// task computes. Each weight is stored with its zero point, two bytes, and a
/// task needs all of its weights at once. One past the banks and the NPU waits
/// for ever (measured: 7x7 over 2016 channels, 8x8 over 1552, 14x14 over 512).
/// Channels go in groups of 64, and what is missing in the last one takes room
/// too: 7x7 over 2000 ended, with wrong values. So a task has whole groups.
/// 0 past 1536 positions; Conv2d's constructor refuses kernels beyond 16x16
/// before it asks (there 384 channels fit).
inline unsigned depthwiseChannels(size_t positions, unsigned channels) {
  const unsigned group = 64, most = unsigned(kWeightBanks * kBank / (2 * positions * group)) * group;
  return std::min(channels, most);
}

}  // namespace rcdl::npu::cbuf

// SPDX-License-Identifier: Apache-2.0
#pragma once
/// Tensors that share an NPU buffer: a Concat's inputs lie in its output, a
/// Split's outputs in its input. Of any two operators that write into one
/// buffer, the later has to own every byte it writes. An RK3588 does not see to
/// that: its convolutions write their channels in whole groups (16 in fp16, 32 in
/// int8, depthwise ones twice that), into the tensor behind their own when the
/// count does not fill them. .rnpu files made by rcdl up to 0.13.0 can hold
/// orders that break the rule; the loader makes them right (Model).
#include <cstddef>
#include <vector>

namespace rcdl::npu::shared {

/// One operator's write into a buffer, in bytes from the buffer's start.
struct Write {
  int tensor = -1, root = -1;
  size_t begin = 0, own = 0, end = 0;  // the tensor lies in [begin, own); [begin, end) is written
};

/// Whether the later of two writes puts something over the earlier's tensor.
inline bool spillsOver(const Write& later, const Write& earlier) {
  return later.root == earlier.root && later.tensor != earlier.tensor && later.own <= earlier.begin && earlier.begin < later.end;
}
/// Whether two tensors are written to one place: no order makes that right.
inline bool samePlace(const Write& a, const Write& b) {
  return a.root == b.root && a.tensor != b.tensor && a.begin < b.own && b.begin < a.own;
}

/// Which of `writes` (in the order they run) cannot go where their tensor lies:
/// they need a buffer of their own, and the tensor's bytes copied from there.
/// `clash`: a pair written to one place, if there is one (else both null).
inline std::vector<size_t> apart(const std::vector<Write>& writes, const Write* clash[2]) {
  std::vector<size_t> out;
  clash[0] = clash[1] = nullptr;
  for (size_t i = 0; i < writes.size(); ++i)
    for (size_t j = 0; j < i; ++j) {
      if (samePlace(writes[i], writes[j])) {
        clash[0] = &writes[j];
        clash[1] = &writes[i];
      } else if (spillsOver(writes[i], writes[j]) && (out.empty() || out.back() != i)) {
        out.push_back(i);
      }
    }
  return out;
}

}  // namespace rcdl::npu::shared

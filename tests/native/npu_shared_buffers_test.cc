// SPDX-License-Identifier: Apache-2.0
//
// Writes into a buffer that several tensors share (src/npu/shared_buffers.h):
// played through as they run, every tensor ends with its own values when the
// tensors apart() names are written elsewhere and copied to their place.
#include "shared_buffers.h"

#include <algorithm>
#include <cstdio>
#include <random>

using namespace rcdl::npu::shared;

namespace {

/// The buffer after the writes: whose value each byte holds. False if a tensor lost one.
bool right(const std::vector<Write>& writes, const std::vector<size_t>& moved) {
  std::vector<int> bytes(4096, -1);
  for (size_t k = 0; k < writes.size(); ++k) {
    const Write& w = writes[k];
    const bool copied = std::count(moved.begin(), moved.end(), k) != 0;
    std::fill(bytes.begin() + long(w.begin), bytes.begin() + long(copied ? w.own : w.end), -2);  // what is past it: zeros
    std::fill(bytes.begin() + long(w.begin), bytes.begin() + long(w.own), w.tensor);
  }
  for (const Write& w : writes)
    if (!std::all_of(bytes.begin() + long(w.begin), bytes.begin() + long(w.own), [&](int v) { return v == w.tensor; })) return false;
  return true;
}

}  // namespace

int main() {
  std::mt19937 rng(1);
  const auto pick = [&](int n) { return int(rng() % unsigned(n)); };
  int failures = 0, broken = 0, moves = 0, needless = 0;
  for (int round = 0; round < 20000; ++round) {
    std::vector<Write> writes;
    size_t at = 0;
    const int parts = 2 + pick(5);
    for (int t = 0; t < parts; ++t) {  // a Concat: parts of 16-byte atoms, one behind the other
      Write w;
      w.tensor = t + 1;
      w.root = 0;
      w.begin = at;
      w.own = at += size_t(1 + pick(9)) * 16;
      const size_t group = size_t(16) << pick(3);
      w.end = w.begin + (w.own - w.begin + group - 1) / group * group;
      writes.push_back(w);
    }
    std::shuffle(writes.begin(), writes.end(), rng);
    const Write* clash[2];
    const std::vector<size_t> moved = apart(writes, clash);
    const bool was = right(writes, {});
    failures += clash[0] != nullptr || !right(writes, moved);
    broken += !was;
    moves += int(moved.size());
    needless += was && !moved.empty();
  }
  // A tensor over another's place, and the same bytes of another buffer.
  std::vector<Write> two(2);
  two[0] = {1, 0, 0, 64, 64};
  two[1] = {2, 0, 32, 96, 96};
  const Write* clash[2];
  apart(two, clash);
  failures += clash[0] != &two[0] || clash[1] != &two[1];
  two[1].root = 5;
  failures += !apart(two, clash).empty() || clash[0] != nullptr;
  std::printf("20000 Concats, %d wrong as they lie, %d writes moved, %d Concats without need; %d failures\n", broken, moves, needless, failures);
  return failures || !broken || needless ? 1 : 0;
}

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

/// A buffer in which tensors are written, joined, cut and read at random, over each other too. A file holds
/// where they lie and who writes and reads, not what is joined of what; the content of each is kept here.
struct Random {
  std::vector<Write> tensors, writes;
  std::vector<Read> reads;
  bool missing = false;  // a read of bytes never written
  bool sound = true;     // whatever is written is joined into something, or a part of it is, as in a file

  /// Whether a read takes other values than its tensor's own, when the writes `moved` are made
  /// elsewhere and copied. Without `rounding` nothing is written past a tensor.
  bool wrong(const std::vector<size_t>& moved, bool rounding) const {
    std::vector<int> bytes(64, -1);
    size_t done = 0;
    for (size_t r = 0; r < reads.size(); ++r) {
      for (; done < reads[r].after; ++done) {
        const Write& w = writes[done];
        if (rounding && !std::count(moved.begin(), moved.end(), done))
          std::fill(bytes.begin() + long(w.own / 16), bytes.begin() + long(w.end / 16), -3);
        std::fill(bytes.begin() + long(w.begin / 16), bytes.begin() + long(w.own / 16), w.tensor);
      }
      const std::vector<int>& own = content[size_t(reads[r].what.tensor)];
      for (size_t k = 0; k < own.size(); ++k)
        if (own[k] != -2 && bytes[reads[r].what.begin / 16 + k] != own[k]) return true;
    }
    return false;
  }

  std::vector<std::vector<int>> content;  // of each tensor: whose values

  explicit Random(std::mt19937& rng) {
    const auto pick = [&](int n) { return int(rng() % unsigned(n)); };
    constexpr int kAtoms = 12;
    std::vector<int> bytes(kAtoms, -1);         // the writer whose values lie there
    std::vector<int> part_of;                   // the tensor each was cut from
    std::vector<char> joined;                   // whether something is joined of it or of its parts
    const auto tensor = [&](int b, std::vector<int> what) {
      const size_t from = size_t(b) * 16, to = from + what.size() * 16;
      tensors.push_back({int(tensors.size()), -1, from, to, to});
      content.push_back(std::move(what));
      part_of.push_back(-1);
      joined.push_back(0);
    };
    for (int step = 6 + pick(12); step > 0; --step) {
      const int what = pick(4), n = int(tensors.size());
      if (what == 0 || n == 0) {
        const int b = pick(kAtoms), len = 1 + pick(std::min(6, kAtoms - b)), id = n;
        tensor(b, std::vector<int>(size_t(len), pick(12) ? id : -2));
        if (content.back()[0] == -2) continue;  // (one that nobody writes: a part left out)
        std::fill_n(bytes.begin() + b, len, id);
        writes.push_back(tensors.back());
        const size_t group = size_t(16) << pick(3);
        writes.back().end = tensors.back().begin + (size_t(len) * 16 + group - 1) / group * group;
      } else if (what == 1) {  // a part of another
        const int t = pick(n), len = int(content[size_t(t)].size()), b = pick(len), m = 1 + pick(len - b);
        const auto& c = content[size_t(t)];
        tensor(int(tensors[size_t(t)].begin / 16) + b, std::vector<int>(c.begin() + b, c.begin() + b + m));
        part_of.back() = t;
      } else if (what == 2) {  // some joined end to end
        int t = pick(n);
        const int b = int(tensors[size_t(t)].begin / 16);
        std::vector<int> all, of;
        for (int parts = 0; t >= 0 && parts < 4; ++parts) {
          of.push_back(t);
          all.insert(all.end(), content[size_t(t)].begin(), content[size_t(t)].end());
          std::vector<int> next;
          for (const Write& u : tensors)
            if (u.begin == size_t(b) * 16 + all.size() * 16) next.push_back(u.tensor);
          t = next.empty() ? -1 : next[size_t(pick(int(next.size())))];
        }
        if (of.size() < 2) continue;
        for (int u : of)
          for (; u >= 0; u = part_of[size_t(u)]) joined[size_t(u)] = 1;
        tensor(b, all);
      } else {
        const int t = pick(n), b = int(tensors[size_t(t)].begin / 16);
        reads.push_back({tensors[size_t(t)], writes.size()});
        for (size_t k = 0; k < content[size_t(t)].size(); ++k) {
          missing |= bytes[size_t(b) + k] == -1;
        }
      }
    }
    for (const Write& w : writes) sound &= joined[size_t(w.tensor)] != 0;
  }
};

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
    const std::vector<size_t> moved = apart(writes, {}, writes, clash);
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
  apart(two, {{two[0], 2}}, two, clash);
  failures += clash[0] != &two[0] || clash[1] != &two[1];
  apart(two, {{two[0], 1}, {two[1], 2}}, two, clash);  // (the first is read before the second is written)
  failures += clash[0] != nullptr;
  two[1].same = {{32, 48}, {48, 64}};  // (what it writes there is what lies there)
  apart(two, {{two[0], 2}}, two, clash);
  failures += clash[0] != nullptr;
  two[1].same = {{32, 48}};
  apart(two, {{two[0], 2}}, two, clash);
  failures += clash[0] == nullptr;
  two[1].root = 5;
  failures += !apart(two, {{two[0], 2}}, two, clash).empty() || clash[0] != nullptr;

  // Everything read wrong is found; what is refused without need is little.
  int wrong = 0, refused = 0, accepted = 0, missing = 0, rounded = 0;
  for (int round = 0; round < 1000000; ++round) {
    const Random m(rng);
    if (!m.sound) continue;
    const std::vector<size_t> moved = apart(m.writes, m.reads, m.tensors, clash);
    const bool hole = unwritten(m.writes, m.reads) != nullptr, bad = m.wrong({}, false);
    failures += hole != m.missing || (!hole && !clash[0] && m.wrong(moved, true));
    rounded += !hole && !clash[0] && m.wrong({}, true);
    missing += m.missing;
    if (m.missing) continue;
    bool same = false;
    for (size_t i = 0; i < m.writes.size(); ++i)
      for (size_t j = 0; j < i; ++j) same |= samePlace(m.writes[i], m.writes[j]);
    wrong += bad;
    refused += !bad && clash[0];
    accepted += same && !bad && !clash[0];
  }
  std::printf("random buffers: %d with a part missing, %d wrong, all found, %d made right; of the right ones with two tensors "
              "in one place %d accepted, %d refused\n", missing, wrong, rounded, accepted, refused);
  failures += !wrong || !accepted || !missing || !rounded;
  std::printf("20000 Concats, %d wrong as they lie, %d writes moved, %d Concats without need; %d failures\n", broken, moves, needless, failures);
  return failures || !broken || needless ? 1 : 0;
}

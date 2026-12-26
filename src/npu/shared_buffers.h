// SPDX-License-Identifier: Apache-2.0
#pragma once
/// Tensors that share an NPU buffer: a Concat's inputs lie in its output, a
/// Split's outputs in its input. Of any two operators that write into one
/// buffer, the later has to own every byte it writes. An RK3588 does not see to
/// that: its convolutions write their channels in whole groups (16 in fp16, 32 in
/// int8, depthwise ones twice that), into the tensor behind their own when the
/// count does not fill them. .rnpu files made by rcdl up to 0.13.0 can hold
/// orders that break the rule; the loader makes them right (Model).
#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace rcdl::npu::shared {

/// One operator's write into a buffer, in bytes from the buffer's start.
struct Write {
  int tensor = -1, root = -1;
  size_t begin = 0, own = 0, end = 0;  // the tensor lies in [begin, own); [begin, end) is written
  std::vector<std::pair<size_t, size_t>> same = {};  // bytes that this write only puts back as they were
};

/// Whether the later of two writes puts something over the earlier's tensor.
inline bool spillsOver(const Write& later, const Write& earlier) {
  return later.root == earlier.root && later.tensor != earlier.tensor && later.own < earlier.own && earlier.begin < later.end &&
         later.own < later.end;
}
/// Whether two tensors are written to one place: right only when nothing takes the earlier one afterwards.
inline bool samePlace(const Write& a, const Write& b) {
  return a.root == b.root && a.tensor != b.tensor && a.begin < b.own && b.begin < a.own;
}

/// A tensor as it is read (its own bytes), after the first `after` writes.
struct Read {
  Write what;
  size_t after = 0;
};

/// Whether `t` can be joined end to end of others of `tensors` (sorted by where they begin), at least one of which is in `with`.
inline bool joinedOf(const Write& t, const std::vector<Write>& tensors, const std::set<int>& with) {
  std::map<size_t, int> reached = {{t.begin, 1}};  // where joined tensors end: 1 without such a tensor, 2 with one
  for (const Write& u : tensors) {
    const auto at = reached.find(u.begin);
    if (u.tensor == t.tensor || u.root != t.root || at == reached.end() || u.begin >= u.own || u.own > t.own ||
        (u.begin == t.begin && u.own == t.own))
      continue;
    reached[u.own] |= with.count(u.tensor) ? 2 : at->second;
  }
  const auto at = reached.find(t.own);
  return at != reached.end() && (at->second & 2);
}

/// Whether something may take `earlier`'s values, where `later` has written over them. A file does not
/// say what a tensor that no operator writes is made of: it is part of another tensor, or tensors joined
/// end to end. So it may hold those values if it lies in a tensor that does, or can be put together with
/// one. But what is written into another's buffer lies there because a joined tensor takes it, or a part
/// of it: the only one that can is made of the later values. `tensors`: all of them; `reads`: those after
/// `later`; `known`: what was read before it, so no part of it.
inline bool takenAfter(const Write& earlier, const Write& later, const std::vector<Write>& tensors, const std::set<int>& written,
                       const std::vector<Write>& reads, const std::set<int>& known) {
  size_t from = std::max(earlier.begin, later.begin), to = std::min(earlier.own, later.own);
  for (bool more = true; more;) {
    more = false;
    for (const auto& [b, e] : later.same)
      if (b <= from && from < e && from < to) {
        from = e;
        more = true;
      }
  }
  if (from >= to) return false;
  std::vector<Write> near;
  for (const Write& t : tensors)
    if (t.root == earlier.root) near.push_back(t);
  std::sort(near.begin(), near.end(), [](const Write& a, const Write& b) { return a.begin < b.begin; });
  const auto touches = [&](const Write& t) { return t.root == earlier.root && t.begin < to && from < t.own; };
  int takes_later = -1;
  if (later.tensor != later.root && std::none_of(near.begin(), near.end(), [&](const Write& t) {
        return !written.count(t.tensor) && !known.count(t.tensor) && later.begin <= t.begin && t.own <= later.own;
      })) {
    std::vector<int> can;
    for (const Write& t : near)
      if (!written.count(t.tensor) && joinedOf(t, near, {later.tensor})) can.push_back(t.tensor);
    if (can.size() == 1) takes_later = can[0];
  }
  std::set<int> holds = {earlier.tensor};
  for (bool more = true; more;) {
    more = false;
    for (const Write& t : near) {
      if (holds.count(t.tensor) || written.count(t.tensor) || !touches(t)) continue;
      if (t.tensor == takes_later) continue;
      std::set<int> with;
      for (const Write& u : near)
        if (holds.count(u.tensor) && touches(u)) with.insert(u.tensor);
      const bool part = std::any_of(near.begin(), near.end(), [&](const Write& u) {
        return with.count(u.tensor) && u.begin <= t.begin && t.own <= u.own;
      });
      if (part || joinedOf(t, near, with)) more = holds.insert(t.tensor).second || more;
    }
  }
  return std::any_of(reads.begin(), reads.end(), [&](const Write& t) { return holds.count(t.tensor) && touches(t); });
}

/// Which of `writes` (in the order they run) cannot go where their tensor lies:
/// they need a buffer of their own, and the tensor's bytes copied from there.
/// `clash`: a pair written to one place of which the earlier may be needed
/// afterwards, if there is one (else both null).
inline std::vector<size_t> apart(const std::vector<Write>& writes, const std::vector<Read>& reads, const std::vector<Write>& tensors,
                                 const Write* clash[2]) {
  std::vector<size_t> out;
  std::set<int> written;
  for (const Write& w : writes) written.insert(w.tensor);
  clash[0] = clash[1] = nullptr;
  for (size_t i = 0; i < writes.size(); ++i)
    for (size_t j = 0; j < i; ++j) {
      if (samePlace(writes[i], writes[j])) {
        std::vector<Write> after;
        std::set<int> known;
        for (const Read& r : reads)
          if (r.after > i) after.push_back(r.what);
          else known.insert(r.what.tensor);
        if (takenAfter(writes[j], writes[i], tensors, written, after, known)) {
          clash[0] = &writes[j];
          clash[1] = &writes[i];
        }
      }
      if (spillsOver(writes[i], writes[j]) && (out.empty() || out.back() != i)) {
        out.push_back(i);
      }
    }
  return out;
}

/// The first of `reads` that takes bytes nothing has written yet, or null.
inline const Read* unwritten(const std::vector<Write>& writes, const std::vector<Read>& reads) {
  for (const Read& r : reads) {
    size_t at = r.what.begin;
    for (bool more = true; more && at < r.what.own;) {
      more = false;
      for (size_t k = 0; k < r.after && k < writes.size(); ++k)
        if (writes[k].root == r.what.root && writes[k].begin <= at && at < writes[k].own) {
          at = writes[k].own;
          more = true;
        }
    }
    if (at < r.what.own) return &r;
  }
  return nullptr;
}

}  // namespace rcdl::npu::shared

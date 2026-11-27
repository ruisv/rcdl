// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/program.h"

#include <chrono>
#include <cstring>

#include "lut.h"
#include "rcdl/core/status.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

namespace detail {

namespace {

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

/// A DPU-only task that writes table `fn` (kLutNone: none, a no-op).
TaskCommands auxTask(int fn, const Buffer& scratch) {
  TaskCommands t;
  t.words = lutUploadWords(fn, scratch.dmaAddr());
  t.enable_mask = 0x18;
  t.int_mask = abi::kIntDpu;
  return t;
}

/// One core's list: the tasks, a table load before every task that needs
/// a table other than the one the core holds (`loaded`, updated). Anywhere
/// in a chain is fine: a submission runs one task at a time
/// (Device::submit, lut.h). `given` receives each task's position.
std::vector<TaskCommands> withLoads(const std::vector<const TaskCommands*>& tasks, int& loaded,
                                    const Buffer& scratch, std::vector<size_t>& given) {
  std::vector<TaskCommands> out;
  for (const TaskCommands* t : tasks) {
    if (t->lut != 0 && t->lut != loaded) {
      out.push_back(auxTask(t->lut, scratch));
      loaded = t->lut;
    }
    given.push_back(out.size());
    out.push_back(*t);
  }
  return out;
}

/// Lays the chains out back to back in one command buffer and one
/// descriptor array (a chain must not span two command buffers: one that
/// does leaves the NPU unusable after it). Each chain is closed: its last
/// task's tail fetches nothing. Returns each chain's first descriptor and
/// each task's byte offset.
void layout(const Device& dev, uint32_t mask, const std::vector<std::vector<TaskCommands>>& chains, Chain& c,
            std::vector<uint32_t>& first, std::vector<std::vector<size_t>>& offsets) {
  size_t total = 0, n = 0;
  for (const auto& chain : chains)
    for (const TaskCommands& t : chain) {
      if (t.words.size() < 5) throw Error(-1, "RCDL npu: a task needs commands and its 4-word tail");
      total += alignUp(t.words.size() * 8, 64);
      ++n;
    }
  if (n == 0) throw Error(-1, "RCDL npu: a chain needs at least one task");
  c.regcmd = std::make_unique<Buffer>(dev, total, Buffer::kCacheable, mask);
  c.taskbuf = std::make_unique<Buffer>(dev, n * sizeof(abi::Task), Buffer::kCacheable | Buffer::kKernelMapping,
                                       mask);
  auto* bytes = c.regcmd->as<uint8_t>();
  auto* descs = c.taskbuf->as<abi::Task>();
  size_t off = 0, d = 0;
  for (const auto& chain : chains) {
    first.push_back(uint32_t(d));
    offsets.emplace_back();
    for (size_t i = 0; i < chain.size(); ++i, ++d) {
      std::vector<uint64_t> words = chain[i].words;
      const size_t sz = words.size();
      if (chain[i].sync) {
        bool found = false;
        for (uint64_t& w : words)
          if ((w >> 48) == 0x0201 && (w & 0xffff) == 0x1010) {
            w |= uint64_t(0x20000000u) << 16;
            found = true;
          }
        if (!found) throw Error(-1, "RCDL npu: a synchronising task must be a convolution");
      }
      const size_t next_off = off + alignUp(sz * 8, 64);
      if (i + 1 < chain.size()) {
        // The tail's first two words are PC_BASE_ADDRESS and
        // PC_REGISTER_AMOUNTS with zero values: point them at the next list
        // (address, then how many register pairs to fetch from it).
        words[sz - 4] |= uint64_t(c.regcmd->dmaAddr() + next_off) << 16;
        // The amount the driver programs for a first task: register pairs
        // past the first, the 4-word tail included, ceil((n + 4) / 2) - 1
        // for n register words. Rounding n / 2 down instead loses the tail
        // of an odd-length list (a convolution with a fused pool has 145
        // words) and the PC never reaches that task's operation enable.
        const size_t n_next = chain[i + 1].words.size() - 4;
        const size_t next_fetch = (n_next + 4 + 1) / 2 - 1;
        words[sz - 3] |= uint64_t(next_fetch) << 16;
      }
      std::memcpy(bytes + off, words.data(), sz * 8);
      abi::Task& t = descs[d];
      std::memset(&t, 0, sizeof(t));
      t.op_idx = 1;
      t.enable_mask = chain[i].enable_mask;
      t.int_mask = chain[i].int_mask;
      t.int_clear = abi::kIntClearAll;
      t.regcfg_amount = uint32_t(sz - 4);
      t.regcmd_addr = c.regcmd->dmaAddr() + off;
      offsets.back().push_back(off);
      off = next_off;
    }
  }
  c.count = unsigned(n);
  c.regcmd->syncToDevice();
  c.taskbuf->syncToDevice();
}

}  // namespace

Chain buildChain(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& given) {
  if (given.empty()) throw Error(-1, "RCDL npu: a chain needs at least one task");
  Chain c;
  c.scratch.push_back(std::make_unique<Buffer>(dev, 4096, Buffer::kCacheable, core_mask));
  c.scratch[0]->syncToDevice();
  std::vector<const TaskCommands*> ptrs;
  for (const TaskCommands& t : given) ptrs.push_back(&t);
  int loaded = 0;
  std::vector<size_t> given_index;
  std::vector<std::vector<TaskCommands>> chains{withLoads(ptrs, loaded, *c.scratch[0], given_index)};
  std::vector<uint32_t> first;
  std::vector<std::vector<size_t>> offsets;
  layout(dev, core_mask, chains, c, first, offsets);
  for (size_t i : given_index) c.list_offset.push_back(offsets[0][i]);
  return c;
}

Chain buildSteps(const Device& dev, const std::vector<std::vector<TaskCommands>>& steps) {
  if (steps.empty()) throw Error(-1, "RCDL npu: a program needs at least one step");
  Chain c;
  for (int core = 0; core < 3; ++core) {
    c.scratch.push_back(std::make_unique<Buffer>(dev, 4096, Buffer::kCacheable, 7));
    c.scratch.back()->syncToDevice();
  }
  // Each core starts a run with no table it can count on (an idle NPU
  // loses its tables), then holds the last one it loaded.
  int loaded[3] = {0, 0, 0};
  std::vector<std::vector<TaskCommands>> chains;
  // Where each given task landed: (chain, position), in the given order.
  std::vector<std::pair<size_t, size_t>> where;
  for (const auto& step : steps) {
    std::vector<const TaskCommands*> per[3];
    for (const TaskCommands& t : step) {
      if (t.core < 0 || t.core > 2) throw Error(-1, "RCDL npu: a task's core must be 0, 1 or 2");
      per[t.core].push_back(&t);
    }
    std::vector<std::pair<size_t, size_t>> pos[3];
    for (int core = 0; core < 3; ++core) {
      std::vector<size_t> given;
      std::vector<TaskCommands> chain = withLoads(per[core], loaded[core], *c.scratch[size_t(core)], given);
      if (chain.empty()) chain.push_back(auxTask(kLutNone, *c.scratch[size_t(core)]));
      for (size_t g : given) pos[core].push_back({chains.size(), g});
      chains.push_back(std::move(chain));
    }
    size_t next[3] = {0, 0, 0};
    for (const TaskCommands& t : step) where.push_back(pos[t.core][next[t.core]++]);
  }
  std::vector<uint32_t> first;
  std::vector<std::vector<size_t>> offsets;
  layout(dev, 7, chains, c, first, offsets);
  for (size_t s = 0; s < steps.size(); ++s) {
    Chain::Job j;
    for (int core = 0; core < 3; ++core) {
      const size_t k = s * 3 + size_t(core);
      j.start[core] = first[k];
      j.count[core] = uint32_t(chains[k].size());
    }
    c.jobs.push_back(j);
  }
  for (const auto& [chain, i] : where) c.list_offset.push_back(offsets[chain][i]);
  return c;
}

int64_t runChain(const Device& dev, const Chain& c, int core) {
  if (core != kAllCores) return dev.submit(*c.taskbuf, c.count, coreMaskOf(core));
  int64_t hw = 0;
  for (size_t k = 0; k < c.jobs.size(); ++k) {
    const bool last = k + 1 == c.jobs.size();
    hw = dev.submitAllCores(*c.taskbuf, c.jobs[k].start, c.jobs[k].count, last);
  }
  return hw;
}

}  // namespace detail

struct Program::Impl {
  Device dev;
  int core = 0;
  std::vector<std::vector<TaskCommands>> steps;  // one per append() on all cores; one in all on one
  detail::Chain chain;
  bool compiled = false;
  double last_npu_us = 0, last_hw_us = 0;
  explicit Impl(const Device& d) : dev(d) {}
};

Program::Program(const Device& dev, int core) : p_(std::make_unique<Impl>(dev)) {
  if (core < 0 || core > kAllCores) throw Error(-1, "RCDL npu: core must be 0, 1, 2 or kAllCores");
  p_->core = core;
}

Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

void Program::append(const std::vector<TaskCommands>& tasks) {
  if (p_->core == kAllCores || p_->steps.empty()) p_->steps.emplace_back();
  p_->steps.back().insert(p_->steps.back().end(), tasks.begin(), tasks.end());
  p_->compiled = false;
}

void Program::compile() {
  if (p_->steps.empty()) throw Error(-1, "RCDL npu: an empty program");
  p_->chain = p_->core == kAllCores ? detail::buildSteps(p_->dev, p_->steps)
                                    : detail::buildChain(p_->dev, coreMaskOf(p_->core), p_->steps[0]);
  p_->compiled = true;
}

void Program::run() {
  if (!p_->compiled) compile();
  const auto t0 = std::chrono::steady_clock::now();
  p_->last_hw_us = double(detail::runChain(p_->dev, p_->chain, p_->core)) / 1000.0;
  p_->last_npu_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

int Program::taskCount() const {
  if (p_->compiled) return int(p_->chain.count);
  size_t n = 0;
  for (const auto& s : p_->steps) n += s.size();
  return int(n);
}
double Program::lastNpuUs() const { return p_->last_npu_us; }
double Program::lastHwUs() const { return p_->last_hw_us; }

}  // namespace rcdl::npu

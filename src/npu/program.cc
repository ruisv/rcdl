// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/program.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

#include "lut.h"
#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "regs.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

namespace detail {

namespace {

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

/// A DPU-only task that writes table `fn` (kLutNone: none, a no-op).
TaskCommands auxTask(int fn, const Buffer& scratch, bool rk3576) {
  TaskCommands t;
  t.words = lutUploadWords(fn, scratch.dmaAddr(), rk3576);
  t.enable_mask = 0x18;
  t.int_mask = abi::kIntDpu;
  return t;
}

/// A barrier: the same tiny convolution (one 16-channel pixel, 1x1) on
/// each core, its weights shared, in buffers of its own.
std::vector<TaskCommands> barrierTasks(const Device& dev, Chain& c, std::vector<TaskCommands>& made) {
  // The same three tasks for every barrier of the chain: built once (each
  // Conv2d has buffers of its own, 135 KB of NPU addresses apiece: a new
  // set per step took RF-DETR's 1200 steps past the 4 GB the NPU reaches).
  if (!made.empty()) return made;
  Conv2dDesc d;
  d.in_h = d.in_w = 1;
  d.in_c = d.out_c = 16;
  d.kernel_h = d.kernel_w = 1;
  d.input = d.weight = d.output = {1.0f, 128};
  d.pack_rows = false;  // the same plain task on every core
  const std::vector<uint8_t> w(16 * 16, 128);
  std::vector<TaskCommands> out;
  for (int core = 0; core < dev.coreCount(); ++core) {
    auto conv = std::make_shared<Conv2d>(dev, d, w.data(), nullptr, 0);
    TaskCommands t = conv->commands().at(0);
    c.keep.push_back(conv);
    t.core = core;
    t.share = kShareBarrier;
    out.push_back(std::move(t));
  }
  made = out;
  return out;
}

/// Whether every core runs shared tasks in the step, and nothing else.
bool sharedStep(const Device& dev, const std::vector<TaskCommands>& step) {
  const int nc = dev.coreCount();
  bool core_has[3] = {false, false, false};
  for (const TaskCommands& t : step) {
    if (t.share == kShareNone || t.dpu_operand) return false;
    if (t.core < 0 || t.core >= nc) return false;
    core_has[t.core] = true;
  }
  for (int c = 0; c < nc; ++c)
    if (!core_has[c]) return false;
  return true;
}

/// One core's list: the tasks, a table load before every task that needs
/// a table other than the one the core holds (`loaded`, updated). Anywhere
/// in a chain is fine: a submission runs one task at a time
/// (Device::submit, lut.h). `given` receives each task's position.
std::vector<TaskCommands> withLoads(const Device& dev, const std::vector<const TaskCommands*>& tasks, int& loaded,
                                    const Buffer& scratch, std::vector<size_t>& given) {
  std::vector<TaskCommands> out;
  for (const TaskCommands* t : tasks) {
    if (t->lut != 0 && t->lut != loaded) {
      out.push_back(auxTask(t->lut, scratch, dev.isRk3576()));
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
  c.regcmd = std::make_unique<Buffer>(Buffer::small(dev, total, mask));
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
      if (chain[i].share != kShareNone) {
        bool found = false;
        const bool rk3576 = dev.isRk3576();
        const uint32_t reg = rk3576 ? 0x1014 : 0x1010;
        const uint32_t bits = rk3576 ? 0x10000000u : chain[i].share == kShareInput ? 0x50000000u : 0x20000000u;
        for (uint64_t& w : words) {
          if ((w >> 48) != 0x0201) continue;
          if ((w & 0xffff) == reg) {
            w |= uint64_t(bits) << 16;
            found = true;
          }
          // (RK3576: a barrier's weights and input are the ones in the buffer, on both cores)
          if (rk3576 && chain[i].share == kShareBarrier && (w & 0xffff) == 0x1038) w |= uint64_t(0xc0000000u) << 16;
        }
        if (!found) throw Error(-1, "RCDL npu: a shared task must be a convolution");
        if (rk3576) words[sz - 1] |= uint64_t(0x01000000u) << 16;  // (the operation enable's, the vendor runtime's)
      }
      if (dev.isRk3576() && sz < 1000) {
        // Jobs run without the driver's ping-pong mode (Device::submit), so every unit
        // stays on one register group: S_POINTER 0x30 clears both pointers, as the vendor
        // runtime writes it in such jobs. With 0xe, the pair of groups, the last pixels of
        // a task sometimes came out with the next task's parameters. (A table load, the
        // one long list, keeps 0xe, as the vendor's does.)
        for (uint64_t& w : words) {
          const uint32_t reg = uint32_t(w & 0xffff);
          if ((reg == 0x1004 || reg == 0x3004 || reg == 0x4004 || reg == 0x5004 || reg == 0x6004 || reg == 0x7004) && (w >> 48) != 0x0101)
            w = (w & 0xffff00000000ffffull) | (uint64_t(0x30) << 16);
        }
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
  c.scratch.push_back(std::make_unique<Buffer>(Buffer::small(dev, 4096, core_mask)));
  c.scratch[0]->syncToDevice();
  std::vector<const TaskCommands*> ptrs;
  for (const TaskCommands& t : given) ptrs.push_back(&t);
  int loaded = 0;
  std::vector<size_t> given_index;
  std::vector<std::vector<TaskCommands>> chains{withLoads(dev, ptrs, loaded, *c.scratch[0], given_index)};
  std::vector<uint32_t> first;
  std::vector<std::vector<size_t>> offsets;
  layout(dev, core_mask, chains, c, first, offsets);
  for (size_t i : given_index) c.list_offset.push_back(offsets[0][i]);
  return c;
}

Chain buildSteps(const Device& dev, const std::vector<std::vector<TaskCommands>>& steps, bool one_job) {
  if (steps.empty()) throw Error(-1, "RCDL npu: a program needs at least one step");
  const int nc = dev.coreCount();
  const uint32_t all_mask = coreMaskOf(kAllCores, dev);
  Chain c;
  for (int core = 0; core < nc; ++core) {
    c.scratch.push_back(std::make_unique<Buffer>(Buffer::small(dev, 4096, all_mask)));
    c.scratch.back()->syncToDevice();
  }
  // Each core starts a run with no table it can count on (an idle NPU
  // loses its tables), then holds the last one it loaded.
  int loaded[3] = {0, 0, 0};
  std::vector<std::vector<TaskCommands>> chains;
  // Where each given task landed: (chain, position), in the given order.
  std::vector<std::pair<size_t, size_t>> where;
  std::vector<TaskCommands> barrier_tasks;  // (built at the first barrier)
  for (size_t si = 0; si < steps.size(); ++si) {
    const auto& step = steps[si];
    std::vector<std::vector<const TaskCommands*>> per;
    per.resize(size_t(nc));
    for (const TaskCommands& t : step) {
      if (t.core < 0 || t.core >= nc)
        throw Error(-1, "RCDL npu: a task's core must be 0 .. " + std::to_string(nc - 1));
      per[size_t(t.core)].push_back(&t);
    }
    // In one job, a step that is not shared convolutions on every core
    // waits behind a barrier for what the cores did before (the first step
    // has nothing before it).
    std::vector<TaskCommands> barrier;
    if (one_job && si > 0 && !sharedStep(dev, step)) barrier = barrierTasks(dev, c, barrier_tasks);
    std::vector<std::vector<std::pair<size_t, size_t>>> pos;
    pos.resize(size_t(nc));
    for (int core = 0; core < nc; ++core) {
      std::vector<size_t> given;
      std::vector<TaskCommands> chain;
      if (!barrier.empty()) chain.push_back(barrier[size_t(core)]);
      std::vector<TaskCommands> rest = withLoads(dev, per[size_t(core)], loaded[core], *c.scratch[size_t(core)], given);
      for (size_t& g : given) g += chain.size();
      chain.insert(chain.end(), rest.begin(), rest.end());
      if (chain.empty() && !one_job) chain.push_back(auxTask(kLutNone, *c.scratch[size_t(core)], dev.isRk3576()));
      for (size_t g : given) pos[size_t(core)].push_back({chains.size(), g});
      chains.push_back(std::move(chain));
    }
    size_t next[3] = {0, 0, 0};
    for (const TaskCommands& t : step) where.push_back(pos[size_t(t.core)][next[t.core]++]);
  }
  if (one_job) {
    // One chain per core: the steps back to back.
    std::vector<std::vector<TaskCommands>> joined;
    joined.resize(size_t(nc));
    std::vector<size_t> base(chains.size());
    for (size_t k = 0; k < chains.size(); ++k) {
      auto& j = joined[k % size_t(nc)];
      base[k] = j.size();
      j.insert(j.end(), chains[k].begin(), chains[k].end());
    }
    for (int core = 0; core < nc; ++core) {
      if (joined[size_t(core)].empty()) joined[size_t(core)].push_back(auxTask(kLutNone, *c.scratch[size_t(core)], dev.isRk3576()));
      if (joined[size_t(core)].size() > 4095) throw Error(-1, "RCDL npu: more than 4095 tasks on one core in a job");
    }
    std::vector<uint32_t> first;
    std::vector<std::vector<size_t>> offsets;
    layout(dev, all_mask, joined, c, first, offsets);
    Chain::Job j{};
    for (int core = 0; core < nc; ++core) {
      j.start[core] = first[size_t(core)];
      j.count[core] = uint32_t(joined[size_t(core)].size());
    }
    c.jobs.push_back(j);
    for (const auto& [chain, i] : where) c.list_offset.push_back(offsets[chain % size_t(nc)][base[chain] + i]);
    return c;
  }
  std::vector<uint32_t> first;
  std::vector<std::vector<size_t>> offsets;
  layout(dev, all_mask, chains, c, first, offsets);
  for (size_t s = 0; s < steps.size(); ++s) {
    Chain::Job j{};
    for (int core = 0; core < nc; ++core) {
      const size_t k = s * size_t(nc) + size_t(core);
      j.start[core] = first[k];
      j.count[core] = uint32_t(chains[k].size());
    }
    c.jobs.push_back(j);
  }
  for (const auto& [chain, i] : where) c.list_offset.push_back(offsets[chain][i]);
  return c;
}

int64_t runChain(const Device& dev, const Chain& c, int core) {
  if (core != kAllCores) return dev.submit(*c.taskbuf, c.count, coreMaskOf(core, dev));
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
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    throw Error(-1, "RCDL npu: core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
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
  static const bool steps = std::getenv("RCDL_NPU_STEPS") != nullptr;
  p_->chain = p_->core == kAllCores ? detail::buildSteps(p_->dev, p_->steps, !steps)
                                    : detail::buildChain(p_->dev, coreMaskOf(p_->core, p_->dev), p_->steps[0]);
  p_->compiled = true;
}

namespace {
/// Whether the register word `w` has a convolution read its input in [from, from + bytes).
bool readsAt(const Device& dev, uint64_t w, uint32_t from, size_t bytes) {
  const uint32_t reg = dev.isRk3576() ? 0x1088 : regs::REG_CNA_FEATURE_DATA_ADDR, at = uint32_t(w >> 16);
  return uint32_t(w & 0xffff) == reg && at >= from && at - from < bytes;
}
}  // namespace

int Program::readsInput(const Device& dev, const std::vector<TaskCommands>& tasks, uint32_t from, size_t bytes) {
  int n = 0;
  for (const TaskCommands& t : tasks)
    for (uint64_t w : t.words) n += readsAt(dev, w, from, bytes);
  return n;
}

int Program::readsInput(uint32_t from, size_t bytes) const {
  int n = 0;
  for (const auto& step : p_->steps) n += readsInput(p_->dev, step, from, bytes);
  return n;
}

int Program::moveInput(uint32_t from, size_t bytes, uint32_t to) {
  int moved = 0;
  size_t task = 0;
  for (auto& step : p_->steps)
    for (TaskCommands& t : step) {
      for (size_t k = 0; k < t.words.size(); ++k) {
        uint64_t& w = t.words[k];
        if (!readsAt(p_->dev, w, from, bytes)) continue;
        const uint32_t at = uint32_t(w >> 16);
        w = (w & ~(uint64_t(0xffffffffu) << 16)) | (uint64_t(to + (at - from)) << 16);
        if (p_->compiled) std::memcpy(p_->chain.regcmd->as<uint8_t>() + p_->chain.list_offset[task] + k * 8, &w, 8);
        ++moved;
      }
      ++task;
    }
  if (moved > 0 && p_->compiled) p_->chain.regcmd->syncToDevice();
  return moved;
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

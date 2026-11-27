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
}  // namespace

Chain buildChain(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& given) {
  if (given.empty()) throw Error(-1, "RCDL npu: a chain needs at least one task");
  Chain c;
  // A table load before every task that needs a table other than the one
  // the previous load left in the DPU. Anywhere in the chain is fine: a
  // submission runs one task at a time (Device::submit, lut.h).
  bool any_lut = false;
  for (const TaskCommands& t : given) any_lut |= t.lut != 0;
  if (any_lut) {
    c.scratch = std::make_unique<Buffer>(dev, 4096, Buffer::kCacheable, core_mask);
    c.scratch->syncToDevice();
  }
  std::vector<TaskCommands> tasks;
  std::vector<size_t> given_index;  // position of each given task in `tasks`
  int loaded = 0;
  for (const TaskCommands& t : given) {
    if (t.lut != 0 && t.lut != loaded) {
      TaskCommands load;
      load.words = lutUploadWords(t.lut, c.scratch->dmaAddr());
      load.enable_mask = 0x18;
      load.int_mask = abi::kIntDpu;
      tasks.push_back(std::move(load));
      loaded = t.lut;
    }
    given_index.push_back(tasks.size());
    tasks.push_back(t);
  }
  const size_t n = tasks.size();
  size_t total = 0;
  for (const TaskCommands& t : tasks) {
    if (t.words.size() < 5) throw Error(-1, "RCDL npu: a task needs commands and its 4-word tail");
    total += alignUp(t.words.size() * 8, 64);
  }
  c.regcmd = std::make_unique<Buffer>(dev, total, Buffer::kCacheable, core_mask);
  c.taskbuf = std::make_unique<Buffer>(dev, n * sizeof(abi::Task),
                                       Buffer::kCacheable | Buffer::kKernelMapping, core_mask);
  auto* bytes = c.regcmd->as<uint8_t>();
  auto* descs = c.taskbuf->as<abi::Task>();
  std::vector<size_t> offsets;
  size_t off = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint64_t> words = tasks[i].words;
    const size_t sz = words.size();
    const size_t next_off = off + alignUp(sz * 8, 64);
    if (i + 1 < n) {
      // The tail's first two words are PC_BASE_ADDRESS and
      // PC_REGISTER_AMOUNTS with zero values: point them at the next list
      // (address, then how many register pairs to fetch from it).
      words[sz - 4] |= uint64_t(c.regcmd->dmaAddr() + next_off) << 16;
      // The amount the driver programs for a first task: register pairs
      // past the first, the 4-word tail included, ceil((n + 4) / 2) - 1 for
      // n register words. Rounding n / 2 down instead loses the tail of an
      // odd-length list (a convolution with a fused pool has 145 words) and
      // the PC never reaches that task's operation enable.
      const size_t n_next = tasks[i + 1].words.size() - 4;
      const size_t next_fetch = (n_next + 4 + 1) / 2 - 1;
      words[sz - 3] |= uint64_t(next_fetch) << 16;
    }
    std::memcpy(bytes + off, words.data(), sz * 8);
    abi::Task& t = descs[i];
    std::memset(&t, 0, sizeof(t));
    t.op_idx = 1;
    t.enable_mask = tasks[i].enable_mask;
    t.int_mask = tasks[i].int_mask;
    t.int_clear = abi::kIntClearAll;
    t.regcfg_amount = uint32_t(sz - 4);
    t.regcmd_addr = c.regcmd->dmaAddr() + off;
    offsets.push_back(off);
    off = next_off;
  }
  for (size_t i : given_index) c.list_offset.push_back(offsets[i]);
  c.count = unsigned(n);
  c.regcmd->syncToDevice();
  c.taskbuf->syncToDevice();
  return c;
}

}  // namespace detail

struct Program::Impl {
  Device dev;
  uint32_t core_mask = 1;
  std::vector<TaskCommands> tasks;
  detail::Chain chain;
  bool compiled = false;
  double last_npu_us = 0, last_hw_us = 0;
  explicit Impl(const Device& d) : dev(d) {}
};

Program::Program(const Device& dev, int core) : p_(std::make_unique<Impl>(dev)) {
  if (core < 0 || core > 2) throw Error(-1, "RCDL npu: core must be 0, 1 or 2");
  p_->core_mask = 1u << core;
}

Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

void Program::append(const std::vector<TaskCommands>& tasks) {
  p_->tasks.insert(p_->tasks.end(), tasks.begin(), tasks.end());
  p_->compiled = false;
}

void Program::compile() {
  p_->chain = detail::buildChain(p_->dev, p_->core_mask, p_->tasks);
  p_->compiled = true;
}

void Program::run() {
  if (!p_->compiled) compile();
  const auto t0 = std::chrono::steady_clock::now();
  p_->last_hw_us = double(p_->dev.submit(*p_->chain.taskbuf, p_->chain.count, p_->core_mask)) / 1000.0;
  p_->last_npu_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

int Program::taskCount() const { return p_->compiled ? int(p_->chain.count) : int(p_->tasks.size()); }
double Program::lastNpuUs() const { return p_->last_npu_us; }
double Program::lastHwUs() const { return p_->last_hw_us; }

}  // namespace rcdl::npu

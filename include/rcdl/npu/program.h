// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: several layers in one NPU submission. Each layer
// (Conv2d, Pool2d) produces its tasks' register commands for the tensors it
// is bound to; a Program chains them, the way the vendor runtime runs a
// whole network as one job, so the NPU goes from one layer to the next
// without coming back to the CPU.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/device.h"

namespace rcdl::npu {

/// The `core` argument of a layer, Program or Network that splits every
/// layer across all NPU cores (each core takes a band of the output rows)
/// instead of running on one (3 cores on an RK3588, 2 on an RK3576).
inline constexpr int kAllCores = 3;

/// The core mask a layer built for `core` (0 .. coreCount()-1, or kAllCores)
/// uses on `dev`.
inline uint32_t coreMaskOf(int core, const Device& dev) {
  return core == kAllCores ? (dev.isRk3576() ? 3u : 7u) : 1u << core;
}

/// TaskCommands::share.
enum : int { kShareNone = 0, kShareWeights = 1, kShareInput = 2 };

/// One NPU task: its register-command words, ending in the 4-word PC tail
/// (next-task address, fetch amount, version word, operation enable), and
/// the hardware blocks it runs and waits for.
struct TaskCommands {
  std::vector<uint64_t> words;
  uint32_t enable_mask = 0;
  uint32_t int_mask = 0;
  /// The DPU lookup table the task needs loaded (0: none). A chain loads it
  /// with a task of its own before the first task that needs it.
  int lut = 0;
  /// The core that runs the task when its layer is split across all cores
  /// (0 .. coreCount()-1; ignored on one core).
  int core = 0;
  /// A convolution task whose operand core 0 fetches for all three cores
  /// (CNA_CONV_CON2 bits 28..30, measured): kShareWeights (0x20) gives
  /// cores 1 and 2 core 0's weights, kShareInput (0x50) its input. The
  /// cores' k-th shared tasks of a job run together: none goes past it
  /// before every core has reached its own, its input reads included -- a
  /// barrier. Every core must reach the same number of shared tasks, each
  /// needing exactly the operand core 0 fetches (one that waits for more
  /// hangs the job). The vendor runtime shares the weights of a convolution
  /// split by rows and the input of one split by output channels.
  int share = 0;
  /// The task's DPU reads an operand from memory (a fused addend). Its read
  /// DMA does not wait at a shared task's barrier (measured: a core read
  /// addend rows another core had not yet written), so in one job such a
  /// task waits behind a barrier of its own.
  bool dpu_operand = false;
  /// On RK3576, a task that must not be chained behind the tasks before it:
  /// it starts a new submission of its own (the ones before must finish
  /// first). Used by the multi-stage reductions, whose later tasks read
  /// scratch memory the earlier ones write (DPU-only chains did not order
  /// those writes reliably).
  bool fence = false;
};

class Program {
 public:
  /// Runs on NPU core `core`, every task in one submission; or, with
  /// kAllCores, on every core: each append() is one job of all the cores, run
  /// once every core has finished the one before. Every layer appended must
  /// have been built for the same `core`.
  Program(const Device& dev, int core = 0);
  ~Program();
  Program(Program&&) noexcept;
  Program& operator=(Program&&) noexcept;

  /// Appends a layer's tasks (Conv2d::commands(), Pool2d::commands()). The
  /// addresses are those of the layer's bindings at the time of the call.
  void append(const std::vector<TaskCommands>& tasks);
  /// Builds the chained command buffer; run() calls it on first use.
  void compile();
  /// Every task, in order; returns when the last is done.
  void run();

  int taskCount() const;
  /// Wall time of the last run(), in microseconds.
  double lastNpuUs() const;
  /// The driver's own time for it (commit to completion, without the ioctl
  /// round trip), in microseconds; on all cores, that of the last job only.
  double lastHwUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

namespace detail {
/// A chained command buffer: every list copied 64-byte aligned, each PC tail
/// but the last of its chain pointing at the next list, and the task
/// descriptors. One chain on one core, or one per core per job.
struct Chain {
  std::unique_ptr<Buffer> regcmd, taskbuf;
  std::vector<std::unique_ptr<Buffer>> scratch;  // what table-loading and no-op tasks read and write
  std::vector<size_t> list_offset;  // byte offset of each given task's list in regcmd
  unsigned count = 0;               // descriptors, table loads and no-ops included
  struct Job {
    uint32_t start[3], count[3];  // per core: descriptors [start, start + count)
  };
  std::vector<Job> jobs;  // all cores: the jobs, in order; empty on one core
  std::vector<std::shared_ptr<void>> keep;  // what the chain's own tasks use (barrier convolutions)
};
/// One core: the tasks as one chain.
Chain buildChain(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& tasks);
/// One core: the tasks split into separate chains (and so separate submissions,
/// each with buffers of its own) at TaskCommands::fence tasks.
std::vector<Chain> buildChains(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& tasks);
/// All cores: core c runs each step's tasks whose `core` is c. With
/// `one_job`, every step in one job: a step of shared convolutions
/// (TaskCommands::share) on every core waits for the step before by
/// itself, any other step behind a barrier of its own (a tiny shared
/// convolution on each core). Otherwise one job per step, each started by
/// the driver once all three cores are free (a core with nothing to do
/// runs a no-op). list_offset follows the steps' tasks in order.
Chain buildSteps(const Device& dev, const std::vector<std::vector<TaskCommands>>& steps, bool one_job = false);
/// Submits a chain built for `core` (0..2 or kAllCores); returns the
/// driver's hardware time in nanoseconds.
int64_t runChain(const Device& dev, const Chain& chain, int core);
}  // namespace detail

}  // namespace rcdl::npu

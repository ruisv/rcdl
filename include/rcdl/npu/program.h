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
/// layer across all three NPU cores (each core takes a band of the output
/// rows) instead of running on one.
inline constexpr int kAllCores = 3;

/// The core mask a layer built for `core` (0, 1, 2 or kAllCores) uses.
inline uint32_t coreMaskOf(int core) { return core == kAllCores ? 7u : 1u << core; }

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
  /// The core that runs the task when its layer is split across all three
  /// (0, 1 or 2; ignored on one core).
  int core = 0;
  /// A convolution task that synchronises the three cores in a job
  /// (CNA_CONV_CON2 bit 29, which the vendor runtime sets on every
  /// convolution of a job spanning many layers). Measured: once a core has
  /// finished its k-th such task, its next task waits until every core has
  /// finished its own k-th; each core must reach the same number of them;
  /// and core 0 must be the last to finish -- when it finishes first, the
  /// others never resume. Program does not use it (it cannot promise core 0
  /// finishes last); npu_layer_probe checks the behaviour.
  bool sync = false;
};

class Program {
 public:
  /// Runs on NPU core `core` (0, 1 or 2), every task in one submission; or,
  /// with kAllCores, on all three: each append() is one job of the three
  /// cores, run once every core has finished the one before. Every layer
  /// appended must have been built for the same `core`.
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
  std::vector<Job> jobs;  // all cores: one per step; empty on one core
};
/// One core: the tasks as one chain.
Chain buildChain(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& tasks);
/// All three cores: one job per step, core c running the step's tasks whose
/// `core` is c (a no-op when it has none). list_offset follows the steps'
/// tasks in order.
Chain buildSteps(const Device& dev, const std::vector<std::vector<TaskCommands>>& steps);
/// Submits a chain built for `core` (0..2 or kAllCores); returns the
/// driver's hardware time in nanoseconds.
int64_t runChain(const Device& dev, const Chain& chain, int core);
}  // namespace detail

}  // namespace rcdl::npu

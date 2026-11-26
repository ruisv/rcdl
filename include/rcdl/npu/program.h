// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: several layers in one NPU submission. Each layer
// (Conv2d, Pool2d) produces its tasks' register commands for the tensors it
// is bound to; a Program chains them, the way the vendor runtime runs a
// whole network as one job, so the NPU goes from one layer to the next
// without coming back to the CPU. A lookup table loads reliably only as a
// submission's first task, so a Program starts a new submission wherever
// the table its layers need changes.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/device.h"

namespace rcdl::npu {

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
};

class Program {
 public:
  /// Runs on NPU core `core` (0, 1 or 2); every layer appended must have
  /// been built for the same core.
  Program(const Device& dev, int core = 0);
  ~Program();
  Program(Program&&) noexcept;
  Program& operator=(Program&&) noexcept;

  /// Appends a layer's tasks (Conv2d::commands(), Pool2d::commands()). The
  /// addresses are those of the layer's bindings at the time of the call.
  void append(const std::vector<TaskCommands>& tasks);
  /// Builds the chained command buffer; run() calls it on first use.
  void compile();
  /// Every task, in order; returns when the last is done. One submission,
  /// or one per lookup table where the tasks need more than one (a table
  /// loads only as a submission's first task).
  void run();

  int taskCount() const;
  int submissionCount() const;
  /// Wall time of the last run()'s submission, in microseconds.
  double lastNpuUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

namespace detail {
/// A chained command buffer: every list copied 64-byte aligned, each PC tail
/// but the last pointing at the next list, and the task descriptors.
struct Chain {
  std::unique_ptr<Buffer> regcmd, taskbuf;
  std::unique_ptr<Buffer> scratch;  // what the table-loading tasks read and write
  std::vector<size_t> list_offset;  // byte offset of each given task's list in regcmd
  unsigned count = 0;               // tasks in the chain, table loads included
};
Chain buildChain(const Device& dev, uint32_t core_mask, const std::vector<TaskCommands>& tasks);
}  // namespace detail

}  // namespace rcdl::npu

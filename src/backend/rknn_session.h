#pragma once

// The librknnrt path of an Engine: an .rknn model's context and the dma-buf
// each of its inputs and outputs is bound to. Nothing here names a Rockchip
// type: rknn_session.cc implements it with rknn_api.h (RCDL_WITH_RKNN), and
// a build without that header gets rknn_session_none.cc, which refuses to
// load an .rknn model and says why.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/backend/engine.h"

namespace rcdl::detail {

/// Refuses an NpuCore this board's chip does not have, and says how many it has.
void requireCores(NpuCore core);

class RknnSession {
 public:
  /// Load an .rknn image and bind one buffer per input and output, filling
  /// `in` and `out` (the model's attributes, the caller's, the buffers).
  /// `path`: the file it came from, empty for a model given as bytes.
  RknnSession(const void* model, std::size_t size, const std::string& path, const EngineOptions& opts,
              std::vector<EngineTensor>& in, std::vector<EngineTensor>& out);
  /// A second context on `from`'s weights with its own buffers. `from` may go first.
  RknnSession(const RknnSession& from, NpuCore core, const std::vector<int>& float_inputs,
              std::vector<EngineTensor>& in, std::vector<EngineTensor>& out);
  ~RknnSession();
  RknnSession(const RknnSession&) = delete;
  RknnSession& operator=(const RknnSession&) = delete;

  std::uint64_t handle() const noexcept;
  /// Engine::swapInput(): `t` gets the other buffer.
  bool swapInput(int i, EngineTensor& t);
  /// The CPU has filled input `i` (Engine::setInput()).
  void inputWritten(int i);
  /// Input `i`'s dma-buf goes to the caller, for hardware to write.
  void inputHandedOut(int i);
  void run();
  long lastRunMicros() const;
  std::string perfDetail() const;
  std::string sdkVersion() const;
  std::string driverVersion() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Register RCDL's CPU kernels on a librknnrt context (backend/custom_ops.cc).
int registerCustomOpsOn(std::uint64_t ctx);

/// Whether this build has the .rknn path (rknn_session.cc rather than _none).
bool rknnBuilt() noexcept;

}  // namespace rcdl::detail

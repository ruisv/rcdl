#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/backend/tensor.h"

namespace rcdl {

/// Which NPU core(s) a context runs on. RK3588 has three cores; RK3576 two;
/// RK356x one (where only Auto / Core0 are meaningful). Combined masks split a
/// single inference across cores (helps large models); one context per core
/// run concurrently maximises throughput for small models. (The values are
/// librknnrt's core masks.)
enum class NpuCore : int {
  Auto = 0,
  Core0 = 1,
  Core1 = 2,
  Core2 = 4,
  Core01 = 3,
  Core012 = 7,
  All = 0xffff,
};

/// How many NPU cores this board's chip has: 3 on an RK3588, 2 on an RK3576, 1
/// on an RK356x (from the device tree; 3 when it cannot be read). An RK3588 whose
/// third core is off (RK3583) has 2.
int npuCoreCount() noexcept;

namespace detail {
class RknnSession;  // the librknnrt path of an Engine (src/backend/rknn_session.h)

/// One input or output of an Engine (internal).
struct EngineTensor {
  TensorInfo attr;  ///< the model's side, as queried
  TensorInfo io;    ///< what the caller writes or reads (its type and layout)
  std::size_t packed_bytes = 0;
  void* virt = nullptr;    ///< librknnrt: the device buffer
  std::size_t dev_bytes = 0;
  int fd = -1;
};
}  // namespace detail

/// Loads a compiled model and runs NPU inference.
///
/// An `.rnpu` model (RCDL's own compiler, scripts/rnpu) runs on the open
/// NPU backend (rcdl::npu::Model); an `.rknn` one through Rockchip's
/// librknnrt, loaded when the first one is opened (a build without
/// rknn_api.h, RCDL_WITH_RKNN off, has no `.rknn` path at all). Both behind
/// the same interface and the same TensorInfo: an `.rnpu` takes its inputs
/// as an `.rknn` takes them and gives its outputs FLOAT32 NCHW. With
/// RCDL_OPEN_NPU=1 in the environment an `.rknn` path whose sibling `.rnpu`
/// exists loads that instead, which runs any program (or the test suite) on
/// the open backend unchanged.
///
/// Tensor buffers (one per input/output, dma-buf backed) are allocated once at
/// construction from the model's tensor attributes and bound to the model —
/// the "zero-copy" path — then reused every infer():
/// no per-frame allocation, no per-frame copy inside the runtime. The runtime
/// handles cache coherency of these buffers around a run.
///
/// Inputs are presented to the runtime as UINT8 NHWC for quantized models
/// (image bytes; mean/std normalisation is folded into the model by the
/// toolkit) and FLOAT32 for float models. Outputs stay in the model's own
/// encoding (INT8 affine / FP16 / FP32); outputAsFloat() dequantizes.
struct EngineOptions {
  NpuCore core = NpuCore::Auto;
  /// librknnrt's rknn_init flags, for an `.rknn` model (RKNN_FLAG_*: 8,
  /// COLLECT_PERF_MASK, enables perfDetail()). The open backend ignores them.
  std::uint32_t init_flags = 0;

  /// Input indices to present as FLOAT32 even though the model quantized them.
  ///
  /// The default (image bytes for a quantized input) is right for every model
  /// fed by a camera, and wrong for a model whose input is a computed MAP: the
  /// u8 path can only express the non-negative half of the tensor's affine
  /// range, so half of a mean-zero input clips to the zero point and nothing
  /// reports it. XFeat is the case in this repo — its input is an InstanceNorm
  /// output, roughly ±3 — and any two-frame or feature-space model is the same.
  /// Task heads that need it check inputType() and say so rather than running.
  std::vector<int> float_inputs;

  /// Register RCDL's CPU kernels for operators librknnrt does not implement
  /// (backend/custom_ops.h; an `.rknn` model only). On by default:
  /// registering a type the model does not use costs nothing, and a model
  /// that DOES use one fails at rknn_run
  /// without it. Turn it off only to prove that is what happened.
  bool custom_ops = true;
};

/// THREADING: one thread at a time uses an Engine, and that counts the task objects and pipelines
/// bound to it as well (a Detector reads the Engine's outputs). To run a model from several threads,
/// give each a dup() of its own; dup() itself may be called while another thread is in infer().
class Engine {
 public:
  using Options = EngineOptions;

  /// Load an `.rnpu` or `.rknn` file.
  explicit Engine(const std::string& path, const Options& opts = Options());
  /// Load an `.rknn` image from memory.
  Engine(const void* model_data, std::size_t model_size, const Options& opts = Options());
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  /// A second context for this model (an `.rknn`: sharing its weights; an
  /// `.rnpu`: the file loaded again), with its own I/O buffers,
  /// optionally pinned to another core. On the RK3576 an `.rknn` file is read again too, and
  /// must not have changed since it was loaded (Error). The usual way to run
  /// one model on all three RK3588 cores concurrently.
  /// Other threads may be in infer() meanwhile: where librknnrt needs it, one waits for the other.
  std::unique_ptr<Engine> dup(NpuCore core = NpuCore::Auto) const;

  const std::string& path() const noexcept { return path_; }
  NpuCore core() const noexcept { return core_; }
  /// The core the open backend runs the model on: 0, 1 or 2, or 3 for all
  /// three; -1 with librknnrt, which picks one for every run. With Auto it is
  /// the core with the fewest engines of this process, so several engines
  /// spread over the NPU instead of queueing on one core.
  int assignedCore() const noexcept;

  int numInputs() const noexcept { return static_cast<int>(inputs_.size()); }
  int numOutputs() const noexcept { return static_cast<int>(outputs_.size()); }

  /// Model-side tensor attributes. Every index below is range-checked
  /// (throws rcdl::Error).
  const TensorInfo& inputAttr(int i) const;
  const TensorInfo& outputAttr(int i) const;

  std::vector<int> inputShape(int i) const;   ///< dims in the model's fmt (NHWC for quantized image inputs)
  std::vector<int> outputShape(int i) const;
  std::string inputName(int i) const;
  std::string outputName(int i) const;
  TensorType inputType(int i) const;    ///< the type the CALLER provides (Uint8 / Float32)
  TensorType outputType(int i) const;   ///< the model's output encoding
  TensorFormat inputFormat(int i) const;

  /// Allocated byte size of input[i]'s device buffer (with stride).
  std::size_t inputBytes(int i) const;
  /// Byte size of input[i] as a PACKED row-major array in inputType(i).
  std::size_t inputPackedBytes(int i) const;
  /// Row stride in elements along W for NHWC inputs (== width when unpadded).
  int inputWidthStride(int i) const;

  /// Copy `bytes` of host data into input[i]'s device buffer.
  /// `bytes` must be inputPackedBytes(i) (packed rows are scattered into the
  /// strided layout) or inputBytes(i) (already in device layout). Anything else
  /// throws rather than silently copying a prefix.
  void setInput(int i, const void* data, std::size_t bytes);
  /// Direct writable view of input[i]'s device buffer (device layout, i.e. honor
  /// inputWidthStride). For hardware producers (RGA) and hand-rolled preproc.
  void* inputData(int i);
  /// The dma-buf fd backing input[i] — hand it to RGA / MPP to write the tensor
  /// directly. -1 if the runtime did not expose one. For hardware only: DMA_BUF_IOCTL_SYNC does
  /// nothing on it (see dmaBufSyncStart()), so the CPU must not read, or change a part of, what
  /// other hardware wrote there. Before hardware writes a buffer the CPU has filled, use
  /// setInput() or a preproc function for the CPU's part, or run infer() in between: what your own
  /// code wrote through inputData() is still in the cache, and may come down over the hardware's
  /// picture.
  int inputFd(int i) const;
  /// Change input[i]'s device buffer for a second one, and back the next time: the next
  /// picture can be written while infer() reads the other. inputData() and inputFd() tell the
  /// one that the next infer() reads, so ask for both beforehand, and during infer() write only to
  /// the one not in use. Never setInput() during infer(): it changes the picture being read. The
  /// second buffer is made by the first call. False, and nothing changes, when the model does not
  /// read this input in place or there is no memory for a second buffer, and for an .rknn on the
  /// RK3576. Not while infer() runs.
  bool swapInput(int i);

  /// Run one inference (blocking). Outputs are valid until the next infer().
  void infer();
  /// The same as infer(): neither librknnrt nor RCDL's own runtime can run in the background, so this
  /// returns when the outputs are there, and throws what infer() would. wait() has nothing to wait for
  /// and returns at once. To keep working during a run, call infer() in a thread of its own; to run
  /// several at a time, dup() the Engine.
  void inferAsync();
  void wait(int timeout_ms = 0);

  /// Raw output buffer after infer(), in the model's encoding + NCHW layout.
  const void* outputData(int i) const;
  std::size_t outputBytes(int i) const;         ///< allocated (with stride)
  std::size_t outputPackedBytes(int i) const;   ///< n_elems * element size
  /// The dma-buf fd backing output[i], for other hardware to read after infer(); -1 when there is
  /// none (.rnpu). The CPU reads outputData(): DMA_BUF_IOCTL_SYNC does nothing on this fd.
  int outputFd(int i) const;
  /// Dequantize / convert output[i] into float32 (n_elems values).
  void outputAsFloat(int i, float* dst, std::size_t n_floats) const;
  std::vector<float> outputAsFloat(int i) const;

  /// NPU time of the last infer() in microseconds, or -1.
  long lastRunMicros() const;
  /// Per-layer report (an `.rknn` model: with COLLECT_PERF_MASK in Options::init_flags).
  std::string perfDetail() const;

  /// The runtime's version and the NPU driver's ("2.3.2 ..." / "0.9.8"; the
  /// open backend: "rcdl open npu").
  std::string sdkVersion() const;
  std::string driverVersion() const;

  /// librknnrt's context (rknn_context) of an `.rknn` model; 0 on the open backend. On the RK3576
  /// it is made with RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE, and infer() / wait() sync the outputs
  /// themselves: after an rknn_run() of your own there, call rknn_mem_sync() on them, TO_DEVICE and
  /// then FROM_DEVICE. Do not give it to rknn_dup_context(): the flag is not passed on. Use dup().
  std::uint64_t handle() const noexcept;

  /// Whether this build has the `.rknn` path (built with Rockchip's
  /// rknn_api.h, RCDL_WITH_RKNN). Without it an `.rknn` model is refused.
  static bool rknnSupported() noexcept;

 private:
  using Tensor = detail::EngineTensor;
  struct Dup {};
  Engine(Dup, const Engine& from, NpuCore core);
  void initRknn(const void* model_data, std::size_t model_size, const Options& opts);
  void checkInput(int i) const;
  void checkOutput(int i) const;

  struct Open;  // the open NPU backend, for an .rnpu model
  void initOpen(const std::string& path);

  std::unique_ptr<Open> open_;
  std::unique_ptr<detail::RknnSession> rk_;
  std::string path_;
  NpuCore core_ = NpuCore::Auto;
  std::vector<int> float_inputs_;  ///< see EngineOptions::float_inputs
  std::vector<Tensor> inputs_;
  std::vector<Tensor> outputs_;
};

}  // namespace rcdl

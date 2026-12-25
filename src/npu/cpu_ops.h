// SPDX-License-Identifier: Apache-2.0
//
// The CPU half of the open NPU backend: float32 kernels for the ONNX
// operators the NPU does not run, with the attributes scripts/rnpu/lower.py
// resolves at compile time (every shape is static, so no kernel infers one).
#pragma once

#include <cstdint>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include "mpack.h"

namespace rcdl::npu::cpu {

using Shape = std::vector<int64_t>;

/// Whole cache lines: a store that fills a line needs no read of it first, and a tensor 16 bytes
/// off (where a std::vector's large block starts) has every line written in two halves (int8 to
/// float of 80 x 80 x 80 values: 783 us against 374 on an RK3576's A72s).
template <typename T>
struct LineAllocator {
  using value_type = T;
  static constexpr std::align_val_t kLine{64};
  LineAllocator() = default;
  template <typename U>
  LineAllocator(const LineAllocator<U>&) {}
  T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), kLine)); }
  void deallocate(T* p, size_t) { ::operator delete(p, kLine); }
  template <typename U>
  bool operator==(const LineAllocator<U>&) const { return true; }
  template <typename U>
  bool operator!=(const LineAllocator<U>&) const { return false; }
};
using Floats = std::vector<float, LineAllocator<float>>;

/// A CPU tensor: float32 values (integers and booleans too: they are exact
/// in it), row-major in `shape`. A raw model input (`raw` set) holds the
/// caller's bytes until Preprocess reads them.
struct Tensor {
  Shape shape;
  Floats data;               // its values, held here ...
  float* ext = nullptr;      // ... or where they live instead (the model's arena, its file)
  std::vector<uint8_t> raw;  // a model input as fed: u8, or float32 bytes
  const uint8_t* raw_ext = nullptr;  // ... or where it lives instead (an NPU buffer)
  bool raw_f32 = false;
  float* ptr() { return ext ? ext : data.data(); }
  const float* ptr() const { return ext ? ext : data.data(); }
  const uint8_t* rawData() const { return raw_ext ? raw_ext : raw.data(); }
  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    return n;
  }
};

using Kernel = std::function<void()>;

/// The most elements a tensor of a model file may have (8 GB of floats), and
/// the largest size, stride or padding: a product of two fits 64 bits.
constexpr int64_t kMaxElements = (int64_t(1) << 31) - 1;

/// The kernel for runtime node `node` reading `in` (nullptr where an
/// optional input is omitted) and writing `out`, every attribute resolved.
/// Throws rcdl::Error for an operator or attribute it does not support, and
/// for one that would leave its tensors (check()).
Kernel build(const mpack::Value& node, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out);

/// Throws rcdl::Error unless the node's shapes and attributes keep its kernel
/// inside the tensors `in` and `out` (cpu_check.cc). Indices the model itself
/// computes are checked by the kernels that use them.
void check(const mpack::Value& node, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out);

/// Those of cpu_index.cc, or nullptr: gathers, scatters, TopK and the less
/// common arithmetic.
Kernel buildIndex(const std::string& op, const mpack::Value& node, const std::vector<Tensor*>& in,
                  const std::vector<Tensor*>& out);

/// Worker threads the heavy kernels (MatMul, Gemm, Conv) split across;
/// default 4.
void setThreads(int n);

/// The scheduler's minimum utilization (uclamp_min, 0..1024) for a thread
/// (tid 0: the calling one); false where the kernel or the permissions do
/// not allow it. Under schedutil a thread that waits for the NPU between
/// CPU operators runs those at a lowered clock, and the scheduler puts it on
/// the slow cores (measured: the Paraformer encoder, 200 NPU layers among
/// its CPU operators, takes 6.7 s under schedutil, 2.6 s with its CPU work
/// pinned to the fast cores, 1.3 s under the performance governor).
bool setUtilMin(int util_min, int tid = 0);

/// The util_min for the run of a model (RCDL_NPU_UCLAMP; default 0, off:
/// with the work on the fast cores it measured no better, and erratic).
/// The worker threads keep it.
int runUtilMin();

/// The CPUs of the largest capacity (the A76s of an RK3588), from
/// /sys/devices/system/cpu/cpu*/cpu_capacity; empty where all are alike, it
/// cannot be read, or RCDL_NPU_BIG_CORES=0.
const std::vector<int>& bigCores();

/// Pins thread `tid` (0: the calling one) to `cpus`; false on failure.
bool pinThread(const std::vector<int>& cpus, int tid = 0);

/// Idle worker threads spin (on) or sleep (off): Model::run() turns it on
/// for the run unless RCDL_NPU_SPIN=0 (spinWanted()).
void setSpin(bool on);
bool spinWanted();

/// Keeps the CPU that takes the NPU's interrupts out of its deep idle state
/// while one of these exists (RCDL_NPU_KEEP_AWAKE=1, off otherwise): a thread
/// of idle priority spins there, asleep between runs. An interrupt that finds
/// that CPU asleep is served tens of microseconds late, and a model in many
/// NPU segments waits for one after each: OSNet's 25 took 3.8 ms instead of
/// 2.8 (RK3588S, performance governor).
class KeepAwake {
 public:
  KeepAwake();
  ~KeepAwake();
  KeepAwake(const KeepAwake&) = delete;
  KeepAwake& operator=(const KeepAwake&) = delete;

 private:
  bool on_ = false;
};

/// Runs fn(begin, end) over [0, n) in chunks on the worker threads.
void parallelFor(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t min_chunk = 1);

/// C[M][N] (+)= A[M][K] * B[K][N], row-major with leading dimensions.
void sgemm(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
           int64_t ldc, bool accumulate);

}  // namespace rcdl::npu::cpu

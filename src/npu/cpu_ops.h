// SPDX-License-Identifier: Apache-2.0
//
// The CPU half of the open NPU backend: float32 kernels for the ONNX
// operators the NPU does not run, with the attributes scripts/rnpu/lower.py
// resolves at compile time (every shape is static, so no kernel infers one).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "mpack.h"

namespace rcdl::npu::cpu {

using Shape = std::vector<int64_t>;

/// A CPU tensor: float32 values (integers and booleans too: they are exact
/// in it), row-major in `shape`. A raw model input (`raw` set) holds the
/// caller's bytes until Preprocess reads them.
struct Tensor {
  Shape shape;
  std::vector<float> data;   // its values, held here ...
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

/// The kernel for runtime node `node` reading `in` (nullptr where an
/// optional input is omitted) and writing `out`, every attribute resolved.
/// Throws rcdl::Error for an operator or attribute it does not support.
Kernel build(const mpack::Value& node, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out);

/// Worker threads the heavy kernels (MatMul, Gemm, Conv) split across;
/// default 4.
void setThreads(int n);

/// Runs fn(begin, end) over [0, n) in chunks on the worker threads.
void parallelFor(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t min_chunk = 1);

/// C[M][N] (+)= A[M][K] * B[K][N], row-major with leading dimensions.
void sgemm(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
           int64_t ldc, bool accumulate);

}  // namespace rcdl::npu::cpu

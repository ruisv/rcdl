// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: a whole model compiled from ONNX by scripts/rnpu
// (.rnpu, format 3), run without librknnrt. The heavy operators run on the
// NPU (int8 or fp16, as compiled), the rest on the CPU in float32, every
// shape static. The input contract is the one rknn-toolkit2 gives a
// converted model, so a compiled model is a drop-in for its .rknn: an image
// input is fed NHWC, u8 or float32, normalised inside the model; outputs
// come back as float32 in the ONNX model's shapes.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/npu/device.h"

namespace rcdl::npu {

struct ModelTensorInfo {
  std::string name;
  std::vector<int64_t> shape;  // as fed / as returned (an image input: NHWC)
  bool u8 = false;             // an input fed as uint8 (else float32)
};

class Model {
 public:
  /// Loads an .rnpu file; its NPU work runs on core `core` (0..2), or with
  /// kAllCores on all three.
  Model(const Device& dev, const std::string& path, int core = 0);
  ~Model();
  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;

  int inputCount() const;
  const ModelTensorInfo& inputInfo(int i) const;
  int outputCount() const;
  const ModelTensorInfo& outputInfo(int i) const;

  /// Copies input `i`: exactly the bytes of inputInfo(i).shape in its type.
  void setInput(int i, const void* data, size_t bytes);
  void run();
  /// Output `i` of the last run, float32 in outputInfo(i).shape.
  const float* outputData(int i) const;
  std::vector<float> output(int i) const;

  /// Wall time of the last run, and the NPU submissions' share of it, us.
  double lastRunUs() const;
  double lastNpuUs() const;
  /// Each step of the last run (an NPU segment or a CPU operator) and its
  /// wall time, one per line, the slowest first; `top` lines at most.
  std::string profile(int top = 30) const;
  /// "npu: 42 nodes in 3 segments, cpu: 17 nodes (Softmax 2, ...)".
  std::string summary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

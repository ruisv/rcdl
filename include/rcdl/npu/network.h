// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: a whole quantized network, compiled offline by
// scripts/npu_compile.py from a QDQ ONNX model, run as one NPU submission
// without librknnrt. Every tensor stays in NPU memory; the first layer reads
// RGB pixels and normalises them itself, so an image RGA wrote can be bound
// in place.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/npu/device.h"

namespace rcdl::npu {

class Network {
 public:
  /// Loads an .rnpu file and builds every layer for NPU core `core`. With
  /// `fuse`, a max pool that alone reads a convolution's output runs in that
  /// convolution's task (on the output as it leaves the DPU) whenever the
  /// convolution fits in one task.
  Network(const Device& dev, const std::string& path, int core = 0, bool fuse = true);
  ~Network();
  Network(Network&&) noexcept;
  Network& operator=(Network&&) noexcept;

  int inputHeight() const;
  int inputWidth() const;
  /// Copies an RGB888 image ([inputHeight][inputWidth][3]) into the input
  /// tensor and runs the network.
  void run(const uint8_t* rgb);
  /// Zero copy: the network reads its image from `buffer` at `offset`
  /// (RGB888, rows inputWidth * 3 bytes apart), e.g. what RGA wrote into an
  /// imported dma-buf. nullptr goes back to the own input tensor.
  void bindInput(const Buffer* buffer, size_t offset = 0);
  /// Runs on the bound input.
  void run();

  /// The last run's output, dequantized: one value per channel of the last
  /// layer (the logits of a classifier).
  std::vector<float> output() const;

  int layerCount() const;
  /// "conv 7x7/2 3->64 224x224 pixels relu", "maxpool 3x3/2 64 112x112", ...
  std::string describeLayer(int i) const;
  /// Mean NPU time of each layer over `iters` runs, every layer submitted
  /// on its own (the sum exceeds a whole-network run by the per-submission
  /// overhead). For finding where the time goes.
  std::vector<double> profileLayers(int iters);
  int taskCount() const;
  /// Wall time of the last run's submission, in microseconds.
  double lastNpuUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

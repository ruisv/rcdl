// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: a whole quantized network, compiled offline by
// scripts/npu_compile.py from a QDQ ONNX model, run as one NPU submission
// without librknnrt. Every tensor stays in NPU memory; the first layer reads
// RGB pixels and normalises them itself, so an image RGA wrote can be bound
// in place.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"

namespace rcdl::npu {

class Network {
 public:
  /// Loads an .rnpu file and builds every layer for NPU core `core`, or with
  /// kAllCores for all three: each layer split across the cores (bands of
  /// rows, or groups of output channels or surfaces), the whole network one
  /// job of the three cores that keep in step among themselves
  /// (TaskCommands::share).
  /// With `fuse`, a max pool that alone reads a convolution's output runs in
  /// that convolution's task (on the output as it leaves the DPU) whenever
  /// the convolution fits in one task on one core. With `pack_rows`, the
  /// convolutions with a narrow output pack two rows into 32 channels
  /// (Conv2dDesc::pack_rows); false keeps every layer plain, for comparison.
  Network(const Device& dev, const std::string& path, int core = 0, bool fuse = true, bool pack_rows = true);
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

  /// The network's outputs (a classifier has one; YOLOv8 nine).
  int outputCount() const;
  /// {channels, height, width} of output `i`.
  std::array<int, 3> outputShape(int i) const;
  QuantParam outputQuant(int i) const;
  /// Output `i` of the last run, NCHW: as quantized (uint8), or dequantized.
  std::vector<uint8_t> outputRaw(int i) const;
  std::vector<float> output(int i = 0) const;

  /// Every tensor of the last run, for debugging a compiled model against
  /// a reference (scripts/npu_compile.py --names gives each one's name and
  /// quantization): uint8 NCHW as stored.
  int tensorCount() const;
  std::vector<uint8_t> tensorRaw(int t) const;

  int layerCount() const;
  /// "conv 7x7/2 3->64 224x224 pixels relu", "maxpool 3x3/2 64 112x112", ...
  std::string describeLayer(int i) const;
  /// Mean NPU time of each layer over `iters` runs, every layer submitted
  /// on its own (the sum exceeds a whole-network run by the per-submission
  /// overhead). For finding where the time goes; -1 for a layer whose
  /// submission fails.
  std::vector<double> profileLayers(int iters);
  /// What each layer adds to the chained network: the driver's time for
  /// layers 0..i in one submission, minus that for layers 0..i-1 (medians
  /// of `iters` runs each; wall time on all cores). The first entry includes the submission's own
  /// cost. Unlike profileLayers(), no layer pays for a submission or a
  /// table load of its own.
  std::vector<double> profileChain(int iters);
  int taskCount() const;
  /// Wall time of the last run's submission, in microseconds.
  double lastNpuUs() const;
  /// The driver's time for it, without the ioctl round trip.
  double lastHwUs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

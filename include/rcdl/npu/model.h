// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: a whole model compiled from ONNX by scripts/rnpu
// (.rnpu, formats 3 and 4), run without librknnrt. The heavy operators run on the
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
  bool nhwc = false;           // an image input fed NHWC (else as the model declares it)
};

class Model {
 public:
  /// Loads an .rnpu file; its NPU work runs on core `core` (0..2), or with
  /// kAllCores on all three (each NPU operator split across them). With
  /// `fuse_pools`, a max pool that alone reads a convolution's output runs
  /// in that convolution's task, on the output as it leaves the DPU; with
  /// `pack_rows`, narrow convolutions pack two rows into 32 channels
  /// (Conv2dDesc::pack_rows). Both off: every operator as compiled.
  Model(const Device& dev, const std::string& path, int core = 0, bool fuse_pools = true, bool pack_rows = true);
  ~Model();
  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;

  int inputCount() const;
  const ModelTensorInfo& inputInfo(int i) const;
  int outputCount() const;
  const ModelTensorInfo& outputInfo(int i) const;

  /// Copies input `i`: exactly the bytes of inputInfo(i).shape in its type.
  void setInput(int i, const void* data, size_t bytes);
  /// Where input `i` lives, to write it in place (RGA, a decoder): the
  /// bytes setInput() would copy, in that layout. run() makes what was
  /// written there visible to the NPU.
  void* inputPointer(int i);
  /// A dma-buf of input `i` when it lives in NPU memory (an image the first
  /// convolution reads itself), else -1. The caller owns the descriptor.
  int inputFd(int i);
  /// Changes the buffer of input `i` for a second one, and back the next time: one can be
  /// written while run() reads the other. False, and nothing changes, when the input is
  /// not an image that only convolutions of the NPU read. Not while run() runs.
  bool swapInput(int i);
  void run();
  /// Output `i` of the last run, float32 in outputInfo(i).shape.
  const float* outputData(int i) const;
  std::vector<float> output(int i) const;

  /// Raw I/O (added by the orb_sift project): setRawIO(true, true) makes
  /// run() skip the CpuToNpu / NpuToCpu conversion steps of the model I/O.
  /// rawInput() then points at the NPU input tensor to fill in place before
  /// run(); rawOutput() syncs and points at an NPU output tensor after run()
  /// (fp16 layout [C/8][H][W][8]; int8: [C/16][H][W][16], the value is
  /// stored*scale).
  void setRawIO(bool rawIn, bool rawOut);
  struct RawOutput {
    const void* data = nullptr;
    int C = 0, H = 0, W = 0;
    bool f16 = true;
    float scale = 1.f;
  };
  bool rawOutput(int i, RawOutput* out) const;

  /// Raw access to an NPU input after setRawIO(true, ...): the pointer to the
  /// NPU tensor itself (fp16 [C/8][H][W][8]); write it before run().
  struct RawInput {
    void* data = nullptr;
    int C = 0, H = 0, W = 0;
    bool f16 = true;
  };
  bool rawInput(int i, RawInput* out) const;

  /// Wall time of the last run, and the NPU submissions' share of it, us.
  double lastRunUs() const;
  double lastNpuUs() const;
  /// Each step (an NPU segment or a CPU operator) and its wall time, the
  /// median of the last 32 runs at most, one per line, the slowest first;
  /// `top` lines at most.
  std::string profile(int top = 30) const;
  /// Where an NPU segment's time goes: each operator's part, as the median of
  /// `iters` runs of the segment's first k operators less that of k - 1, in
  /// order, one per line. Takes a model that has run (its tensors hold data);
  /// `segment` counts the NPU segments as profile() names them.
  std::string profileSegment(int segment, int iters = 15) const;
  /// "npu: 42 ops in 3 segments, cpu: 17 nodes (Softmax 2, ...)".
  std::string summary() const;
  /// NPU memory of the buffers the model's tensors are planned into, bytes
  /// (not its weights or command buffers).
  size_t npuBytes() const;
  /// CPU memory the intermediate CPU tensors share (the arena), bytes.
  size_t cpuArenaBytes() const;
  /// Whether any tensor on the NPU is int8 (an int8 build, not fp16).
  bool quantized() const;
  /// Debugging: every tensor of the last run as float32 .npy files in
  /// `dir` (NPU tensors dequantized, NCHW), named after the ONNX tensors.
  /// run() does this by itself when RCDL_NPU_DUMP names a directory.
  void dumpTensors(const std::string& dir) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu

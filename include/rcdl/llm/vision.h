// SPDX-License-Identifier: Apache-2.0
//
// Vision encoders for the language models (rcdl.llm.vision in Python):
//
//  * VisionEncoder: a model directory's vision tower in C++ — Qwen3.5's ViT
//    (the "file" + "tables" kind model.json's "vision" block describes). It
//    prepares a RGB image into the tower's inputs (patches, position table,
//    rotary cos / sin, attention mask), runs the .rnpu encoder on the NPU
//    through rcdl::Engine and returns the rows the language model takes in
//    place of the image marker. A caller feeds them with Model::feedMixed.
//  * visionGatedConv: LFM3-VL's gated depthwise convolution (CPU step between
//    its NPU pieces; the Python package runs the LFM3-VL tower around it).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rcdl::llm {

/// LFM3-VL's gated depthwise convolution, between two of its encoder's NPU pieces:
/// z = c * conv(bx), with conv a 3 x 3 depthwise convolution (zero padding, no bias) over an
/// image's gh x gw patch grid. A row is a patch, in merge-block order (the grid's 2 x 2 blocks
/// row by row, each block's four patches row by row), its channels contiguous: bx, c and z are
/// [gh * gw][channels]; taps is [9][channels], the kernel row by row. gh and gw are even. Runs on
/// the fast cores.
void visionGatedConv(const float* bx, const float* c, const float* taps, int gh, int gw, int channels,
                     float* z);

/// A model directory's vision encoder (model.json's "vision" block). Currently Qwen3.5's ViT;
/// the multi-piece LFM3-VL and PaddleOCR-VL towers are refused with a clear message.
/// One thread at a time: it runs one encoder.
class VisionEncoder {
 public:
  /// Loads `model_dir`'s vision encoder (the .npz tables and model.json; the .rnpu encoder is
  /// opened on the first embed()). `npu_core`: -1 all cores, or 0..2 one core.
  static VisionEncoder load(const std::string& model_dir, int npu_core = -1);
  VisionEncoder(VisionEncoder&&) noexcept;
  VisionEncoder& operator=(VisionEncoder&&) noexcept;
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// Token id the image stands for in the tokenized prompt; its rows replace every occurrence.
  int imageToken() const;
  /// The prompt text markers an image is written as in the chat template.
  const std::string& placeholder() const;
  /// An image's prepared size (smart_resize: sides a multiple of factor(), aspect ratio kept,
  /// min_pixels <= H * W <= max_pixels and at most `patches` patches).
  void targetSize(int height, int width, int* out_height, int* out_width) const;
  /// Sides of a prepared image are multiples of this (32 for Qwen3.5: patch 16 x merge 2).
  int factor() const;
  /// Rows a prepared image takes in the prompt. Throws for sides that are no multiple of
  /// factor() and for an image past the encoder's patches.
  int tokens(int height, int width) const;
  /// The language model's input rows for a prepared RGB888 image (height x width x 3, sides
  /// multiples of factor()): [tokens(height, width), hidden] float32, row-major.
  std::vector<float> embed(const std::uint8_t* rgb, int height, int width) const;
  /// Returns the embedding rows and writes the additional image rows in layer order.
  /// Each inner vector has the same shape as the returned embedding.
  std::vector<float> embedWithDeepStack(const std::uint8_t* rgb, int height, int width,
                                        std::vector<std::vector<float>>& layers) const;
  /// The rotary positions of the rows in the language model's input, [tokens, 3] int32
  /// (temporal, height, width), starting at `start` (what Model::feedMixed takes).
  std::vector<int32_t> positions(int height, int width, int start) const;

  struct Impl;

 private:
  explicit VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

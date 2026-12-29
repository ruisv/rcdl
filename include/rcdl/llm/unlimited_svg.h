// SPDX-License-Identifier: Apache-2.0
//
// baidu/Unlimited-SVG: image -> SVG generation. The model is a 12-layer DeepSeek-V2-style
// MoE text decoder (standard MHA, 64 routed experts top-6 + 2 shared, dense first layer)
// conditioned on DeepEncoder's visual tokens (SAM ViT-B + CLIP ViT-L/14, linear projector).
// The visual towers run over a 1024x1024 image prepared with Pillow's pad + bicubic resize:
// when the model directory carries vision_npu assets and an RK3588 NPU is available, the
// SAM pre/post graphs, full CLIP blocks and projector run in float16 on the NPU and the CPU
// keeps SAM attention/neck/patch extraction; otherwise the towers run in float32 on the CPU.
// With text_npu assets, the text prefill attention/shared/dense projections also run in float16
// on the NPU (address space 1); routing, routed experts, attention/RoPE, decode int8 GEMV and
// lm_head stay on the CPU.
#pragma once

#include <functional>
#include <memory>
#include <string>

namespace rcdl::llm {

/// True when `model_dir`'s model.json has an "unlimited_svg" block.
bool isUnlimitedSvgModel(const std::string& model_dir);

class UnlimitedSvgGenerator {
 public:
  /// Loads a converted Unlimited-SVG directory (model.json, text.safetensors,
  /// vision.safetensors, tokenizer).
  static UnlimitedSvgGenerator load(const std::string& model_dir, int threads = 4);

  UnlimitedSvgGenerator(UnlimitedSvgGenerator&&) noexcept;
  UnlimitedSvgGenerator& operator=(UnlimitedSvgGenerator&&) noexcept;
  ~UnlimitedSvgGenerator();
  UnlimitedSvgGenerator(const UnlimitedSvgGenerator&) = delete;
  UnlimitedSvgGenerator& operator=(const UnlimitedSvgGenerator&) = delete;

  /// Generates SVG text for one image with a greedy decoder. `prompt` is the text prompt
  /// (e.g. "SVG:" or "<image> SVG:"; an <image> marker is inserted when missing).
  /// `max_new_tokens`: a positive count or -1 to stop at EOS or `max_context`.
  /// `max_context` includes the prompt and up to 32768 tokens in total.
  /// One generation at a time per instance. `on_text`, when given, receives
  /// decoded text pieces as tokens are generated. Returns the full generated text.
  std::string generate(const std::string& image_path, const std::string& prompt, int max_new_tokens,
                       int max_context = 8192,
                       const std::function<void(const std::string&)>& on_text = {});

  /// True when the loaded model directory's vision_npu assets were opened and the
  /// vision linears/MLP/projector run on the NPU (the CPU keeps attention/neck/text).
  /// False for the CPU-only vision path (no vision_npu assets, no NPU, or
  /// RCDL_UNLIMITED_SVG_CPU=1).
  bool usingNpuVision() const;

  /// True when the loaded model directory's text_npu assets were opened and the text
  /// prefill projections/shared/dense graphs run on the NPU (the CPU keeps routed experts,
  /// attention/RoPE, decode and lm_head). False for the CPU text path.
  bool usingNpuText() const;

  struct Impl;

 private:
  explicit UnlimitedSvgGenerator(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

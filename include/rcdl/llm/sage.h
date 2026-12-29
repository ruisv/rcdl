// SPDX-License-Identifier: Apache-2.0
//
// Sage-Decision-1.5 models (Qwen3.5-based structured decisions): a state and named questions
// (choice / yes-no / score) in, calibrated probabilities out, all in one prompt and one forward
// pass over the NPU.
//
// The prompt holds the state and schema once and ends with an assistant JSON skeleton whose
// every field is the model's <decision> marker. The full-attention layers read the prompt
// without a causal mask (the Gated DeltaNet layers stay causal); the answer symbol's logits
// are read at the position before each marker (Model::encode with state -2, then
// Model::tokenLogits). A request may carry images (base64 strings, data URIs or image file
// paths in "images"): when the model folder has a vision encoder (model.json "vision"), every
// image is encoded once and its rows stand in place of its <|image_pad|> token.
#pragma once

#include <memory>
#include <string>

#include "rcdl/llm/model.h"

namespace rcdl::llm {

/// True when `model_dir`'s model.json has a Sage-Decision-1.5 "decision" block.
bool isSageDecisionModel(const std::string& model_dir);

class SageDecider {
 public:
  /// Loads a converted Sage-Decision model directory (model.json with a "decision" block of
  /// format "sage-decision-1.5", weights, tokenizer, optional vision encoder).
  static SageDecider load(const std::string& model_dir, const LoadOptions& options = LoadOptions());

  SageDecider(SageDecider&&) noexcept;
  SageDecider& operator=(SageDecider&&) noexcept;
  ~SageDecider();
  SageDecider(const SageDecider&) = delete;
  SageDecider& operator=(const SageDecider&) = delete;

  /// One decision request (JSON text: state, questions, optional images) -> response JSON text
  /// (answers, usage, timing, calibration, model, backend, attention_mode), in the format of
  /// Sage-Decision-1.5's DecisionEngine. Throws rcdl::Error on a request the model cannot
  /// answer. One call at a time: it runs the one model inside.
  std::string decide(const std::string& request_json);

  struct Impl;

 private:
  explicit SageDecider(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

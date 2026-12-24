// SPDX-License-Identifier: Apache-2.0
//
// StartLux-Decision models (Qwen3.5-based typed decisions): a state and named questions
// (choice / yes-no / score) in, probability answers out. Each question is one prompt — the
// state, the question and lettered options — and its answer is read from the option letters'
// logits right after the prompt (Model::encode + Model::tokenLogits), not generated.
//
// Instant models (0.8B / 2B) read their prompt with bidirectional attention in the global
// attention layers (Model::encode's state -2); AutoThink models read it causally and, when the
// first read-out is unsure, write a thought and read the letters again after it. The prompt
// format, read-out and answer shapes are those of StartLuxLabs/StartLux-Decision's
// /v1/systemone API (systemone request JSON -> response JSON). Text states only: the converted
// model directories carry no vision encoder.
#pragma once

#include <memory>
#include <string>

#include "rcdl/llm/model.h"

namespace rcdl::llm {

class StartLuxDecider {
 public:
  /// Loads a converted StartLux-Decision model directory (model.json with a "decision" block,
  /// decision_config.json, weights, tokenizer).
  static StartLuxDecider load(const std::string& model_dir, const LoadOptions& options = LoadOptions());

  StartLuxDecider(StartLuxDecider&&) noexcept;
  StartLuxDecider& operator=(StartLuxDecider&&) noexcept;
  ~StartLuxDecider();
  StartLuxDecider(const StartLuxDecider&) = delete;
  StartLuxDecider& operator=(const StartLuxDecider&) = delete;

  /// One /v1/systemone request (JSON text: state, questions, optional allow_none, none_check,
  /// think_mode, gate, think_budget, mix) -> response JSON text (answers, usage, model).
  /// Throws std::runtime_error on a request the model cannot answer.
  std::string decide(const std::string& request_json) const;

  struct Impl;

 private:
  explicit StartLuxDecider(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

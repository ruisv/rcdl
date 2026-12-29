// SPDX-License-Identifier: Apache-2.0
//
// Qwen-Audio-3.1-Jev-Tiny models: a Qwen3.5 text backbone, an audio encoder (Whisper log-mel
// front end, conv downsampling, five Qwen3 attention/MLP layers, a 4x linear adaptor) and three
// linear decision heads (choice / noul / score). A request supplies one or two audio clips and a
// typed question; the audio rows stand in place of <|audio_start|>..<|audio_end|> tokens and the
// decision heads are read at <decide>. Supports the SDK's simple request schema and the packed
// Transformers decision-pipeline request schema.
#pragma once

#include <memory>
#include <string>

#include "rcdl/llm/model.h"

namespace rcdl::llm {

/// True when `model_dir`'s model.json has a Qwen-Audio-Jev "audio" block.
bool isJevDecisionModel(const std::string& model_dir);

class JevDecider {
 public:
  /// Loads a converted Qwen-Audio-3.1-Jev-Tiny directory (model.json with an "audio" block,
  /// weights.safetensors, audio.safetensors, tokenizer).
  static JevDecider load(const std::string& model_dir, const LoadOptions& options = LoadOptions());

  JevDecider(JevDecider&&) noexcept;
  JevDecider& operator=(JevDecider&&) noexcept;
  ~JevDecider();
  JevDecider(const JevDecider&) = delete;
  JevDecider& operator=(const JevDecider&) = delete;

  /// One request (JSON text) -> response JSON text. Two request shapes are accepted:
  ///  * the SDK's simple request (task, question, criteria, audio path(s), optional question_id,
  ///    audio_roles, score_values) -> {"model": ..., "answers": {qid: answer}};
  ///  * the Transformers decision pipeline's request (state, assets, questions) -> an answers
  ///    object keyed by question name.
  /// Relative audio paths resolve against `base_dir` ("" = the current directory). Throws
  /// rcdl::Error on a request the model cannot answer. One call at a time.
  std::string decide(const std::string& request_json, const std::string& base_dir = "");

  struct Impl;

 private:
  explicit JevDecider(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

// SPDX-License-Identifier: Apache-2.0
//
// A language model on the open NPU backend. The model is a directory made by
// `python -m rcdl.llm.convert` from a Hugging Face checkpoint (model.json,
// weights.safetensors and the tokenizer files). Every linear layer runs on
// the NPU, on all three cores; the recurrent and attention parts, the norms
// and the residual stream run on the CPU in float32. The first family is
// Qwen3.5's hybrid of Gated DeltaNet and gated attention layers.
//
// The model works on token ids: tokenizing and the chat template are the
// caller's (the Python package rcdl.llm does both).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rcdl::llm {

class Sampler;

struct LoadOptions {
  /// Tokens the context (the attention layers' key / value cache) holds.
  int max_context = 4096;
  /// Tokens per NPU pass when a prompt is fed: the linear layers read their
  /// weights once per block of this many tokens.
  int prefill_chunk = 64;
  /// CPU worker threads (the recurrent and attention heads), the caller's
  /// thread included.
  int threads = 4;
  /// Pin the workers to the big cores (4, 5, 6, 7 on RK3588).
  bool pin_threads = true;
  /// Also build the vocabulary head for a block of tokens: feedAll(), the
  /// logits after every token (perplexity). Costs NPU memory for a block of
  /// logits (vocab x prefill_chunk x 2 bytes).
  bool all_logits = false;
  /// Load the model's multi-token-prediction layer, when it has one, for
  /// speculative decoding (speculativeStep()): about 20 MB of weights more.
  bool speculative = true;
};

struct ModelInfo {
  std::string arch, precision;
  int vocab = 0, hidden = 0, layers = 0;
  int max_context = 0, prefill_chunk = 0;
  /// Token ids that end a reply (the model's own end-of-turn and end-of-text).
  std::vector<int> stop_ids;
  /// Weight bytes the NPU reads for one decoded token.
  size_t decode_weight_bytes = 0;
  /// The multi-token-prediction layer is loaded: speculativeStep() works.
  bool speculative = false;
};

/// Where the time went since load() or resetTiming().
struct Timing {
  int decode_tokens = 0, prefill_tokens = 0;
  double decode_ms = 0, prefill_ms = 0;  // wall time inside feed() / feedAll()
  double npu_ms = 0;                     // NPU submissions (wall, blocking)
  double gdn_ms = 0, attention_ms = 0;   // CPU heads
  double io_ms = 0;  // NPU inputs and outputs: conversion, quantization, cache maintenance
  int npu_submissions = 0;
  int spec_steps = 0, spec_accepted = 0;  // speculative steps, and the ones whose draft was taken
};

class Model {
 public:
  /// Loads `dir` (a converted model directory).
  static Model load(const std::string& dir, const LoadOptions& options = {});
  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;
  ~Model();

  const ModelInfo& info() const;

  /// Empties the context.
  void reset();
  /// Tokens in the context.
  int position() const;

  /// Appends `n` tokens to the context (a block of prefill_chunk at a time,
  /// or one token: decoding) and returns the logits that follow the last
  /// (info().vocab floats, valid until the next call).
  const float* feed(const int32_t* ids, int n);
  /// Appends `n` tokens and writes the logits after every one of them,
  /// [n][vocab] floats. Needs LoadOptions::all_logits.
  void feedAll(const int32_t* ids, int n, float* logits);
  /// The logits after the last token fed (as feed() returned them).
  const float* logits() const;

  /// Speculative decoding with the model's multi-token-prediction layer
  /// (info().speculative). `cur` is the token sampled after the context, not
  /// fed yet. One step drafts the token after it, runs cur and the draft
  /// through the model together, and lets `sampler` pick the token after cur
  /// from the model's own logits; when that is the draft, it picks the one
  /// after the draft too. The tokens it picked go to out (1 or 2) and the
  /// count is returned; all but the last are now in the context. The tokens
  /// are distributed exactly as feeding cur alone and sampling would give
  /// (the draft only decides how many come out of one step); greedy, the
  /// same tokens. feed() the prompt first.
  int speculativeStep(int32_t cur, Sampler& sampler, int32_t* out);

  /// Keep the residual stream after every layer for the tokens of the next
  /// feed() / feedAll() calls (testing against a reference implementation):
  /// layerOutputs() is [layers][tokens][hidden], appended per call, and
  /// cleared by captureLayers(true).
  void captureLayers(bool on);
  const std::vector<float>& layerOutputs() const;
  int capturedTokens() const;

  Timing timing() const;
  void resetTiming();

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

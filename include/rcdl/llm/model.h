// SPDX-License-Identifier: Apache-2.0
//
// A language model on the open NPU backend. The model is a directory made by
// `python -m rcdl.llm.convert` from a Hugging Face checkpoint (model.json,
// weights.safetensors and the tokenizer files). Every linear layer runs on
// the NPU, on all its cores; the recurrent and attention parts, the norms
// and the residual stream run on the CPU in float32. The families: Qwen3.5's
// hybrid of Gated DeltaNet and gated attention layers, dense Qwen3, and
// LFM3's short convolution, sliding-window and global attention layers.
//
// The model works on token ids: tokenizing and the chat template are the
// caller's (the Python package rcdl.llm does both).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rcdl::llm {

class Sampler;
struct TokenLogprobs;

struct LoadOptions {
  /// Tokens the context (the attention layers' key / value cache) holds.
  int max_context = 8192;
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
  /// The NPU cores it runs on: -1 all of them (each linear layer split across
  /// them, the fastest alone), or one (0, 1, 2; an RK3576 has 0 and 1), leaving the others to other
  /// models. A step of the language model is about a hundred short NPU jobs:
  /// sharing a core with another model's long jobs, each waits behind them.
  int npu_core = -1;
  /// Prompt blocks over a long context (from about 1024 tokens) compute their
  /// attention's matrix products on the NPU in float16 (the softmax stays on
  /// the CPU): several times faster for long prompts, at the cost of a copy
  /// of the key / value cache in the NPU's layout (14 KiB per token of context
  /// used). Off: every attention on the CPU, as a token at a time.
  bool npu_attention = true;
  /// A prompt of more than one block runs two blocks at once, a layer apart,
  /// so that the CPU's work on one overlaps the NPU's on the other: the same
  /// results, faster for long prompts, for a second block's NPU buffers. Off:
  /// one block at a time.
  bool overlap = true;
  /// The layers from this index on keep their weights in a second NPU address
  /// space (the NPU addresses 4 GB at a time, and the driver switches between
  /// such spaces from one job to the next): for a model whose weights do not
  /// fit one. 0: one address space. The same results either way. Needs an NPU
  /// driver that creates address spaces on demand.
  int address_space_split = 0;
  /// One model over two boards, each with the model directory. The front
  /// board runs the first layers; this one the rest, the head and everything
  /// else (sampling, the draft layer, saved contexts), and asks the front
  /// board, over TCP, for each block's rows after its layers. `front` is the
  /// front board's "host:port", where a Model loaded with `front_layers`
  /// runs serveFront(). The same results as on one board. A prompt's blocks
  /// are in flight on both boards at once (about twice as fast for a long
  /// prompt, with `overlap` on); a generated token passes through one board,
  /// then the other. Each board holds only its own layers' weights.
  std::string front;
  /// This board is a front board: it loads the first `front_layers` layers
  /// only (no head) and serves them with serveFront(). Its max_context must
  /// be at least the other board's, its prefill_chunk the same, and
  /// `speculative` on for the other to decode speculatively.
  int front_layers = 0;
  /// Sequences (independent contexts) held at once, 1 to 4: decodeBatch()
  /// takes a token of each through the model in one pass, which reads the
  /// weights once for all of them. Each more costs a context's memory (the
  /// key / value cache of max_context positions and the recurrent states:
  /// about 180 MB for Qwen3.5-0.8B at 8192). Not over two boards.
  int sequences = 1;
  /// Build the full vocabulary head on the NPU. When false, its weights
  /// (about 262 MB for d1-2B) and the MTP layer are left out: encode() and
  /// tokenLogits() give the same results, while feed(), feedAll(),
  /// decodeBatch() and speculativeStep() fail before anything runs.
  bool load_head = true;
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
  /// The layers this board runs, [first_layer, last_layer): all of them, the
  /// first ones (a front board) or the rest (behind a front board).
  int first_layer = 0, last_layer = 0;
  /// Sequences held at once (LoadOptions::sequences).
  int sequences = 1;
};

/// Where the time went since load() or resetTiming().
struct Timing {
  int decode_tokens = 0, prefill_tokens = 0;
  double decode_ms = 0, prefill_ms = 0;  // wall time inside feed() / feedAll()
  double npu_ms = 0;                     // NPU submissions (wall, blocking)
  double npu_hw_ms = 0;                  // diagnostic: the jobs' reported hardware elapse inside npu_ms (the rest is driver/ioctl latency)
  double gdn_ms = 0, attention_ms = 0;   // CPU heads (gdn_ms: the Gated DeltaNet's, or the short convolution's)
  double io_ms = 0;  // NPU inputs and outputs: conversion, quantization, cache maintenance, and in W8 models
                     // the norms, rotations and the MLP's activation done in the same pass over the rows
  double io_sync_ms = 0;  // the cache maintenance ioctls inside io_ms (the rest is NEON compute)
  double io_in_ms = 0;    // diagnostic: the input norm + quantization of the block's first put
  double io_out_ms = 0;   // diagnostic: out_proj's output, residual, post norm and requantization
  double io_ffn_ms = 0;   // diagnostic: gate_up's SwiGLU, the rotation and requantization
  double io_down_ms = 0;  // diagnostic: down's output and the residual
  double io_ffn_gate_ms = 0;  // diagnostic: gate_up's SwiGLU alone
  double io_ffn_rot_ms = 0;   // diagnostic: rotateDown alone
  double io_ffn_q_ms = 0;     // diagnostic: mid's requantization alone
  double front_ms = 0;    // waiting for the front board's rows of single blocks (LoadOptions::front)
  int npu_submissions = 0;
  int spec_steps = 0, spec_accepted = 0;  // speculative steps, and the ones whose draft was taken
};

/// THREADING: one thread at a time uses a Model; its worker threads are its own.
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
  /// Like feed(), with a cancellation check before starting and after each
  /// prefill_chunk (including the last, possibly short, block). The check
  /// runs on the calling thread, even with overlap enabled. It must be quick
  /// and must not call the model. For cancellation from another thread use
  /// e.g. a lambda that reads an atomic flag.
  ///
  /// On true, discards any overlapping work and returns nullptr without
  /// starting another block. Only the current sequence is emptied, including
  /// the context it had before the call. position() and ropePosition() are
  /// zero, logits() are zero and lastHidden() is empty. Saved states and
  /// other sequences remain usable. A throwing check leaves the same state
  /// and propagates its exception. Requires a single board.
  const float* feedCancellable(const int32_t* ids, int n, const std::function<bool()>& cancelled);
  /// Appends `n` tokens and writes the logits after every one of them,
  /// [n][vocab] floats. Needs LoadOptions::all_logits.
  void feedAll(const int32_t* ids, int n, float* logits);
  /// The logits after the last token fed (as feed() returned them).
  const float* logits() const;

  /// Several sequences (LoadOptions::sequences): everything above (feed,
  /// speculativeStep, logits, save / restore, reset, position) works on the
  /// current one; use() makes sequence `i` current (its context as it was
  /// left: switching moves no data).
  void use(int i);
  /// The current sequence.
  int current() const;
  /// The position (tokens held) of sequence `i`.
  int position(int i) const;
  /// One token into each of `n` different sequences (tokens[r] into seqs[r]),
  /// all through the model at once, without speculation; the logits after
  /// each into logits[r * vocab ...]. Each sequence's logits() and position
  /// move on as feed() would have moved them. The tokens' results are the
  /// ones feeding them one at a time gives.
  void decodeBatch(const int32_t* tokens, const int* seqs, int n, float* logits);
  /// log p(id) under those logits (their log-softmax, over the whole vocabulary) and the
  /// top_n most likely tokens with theirs, most likely first (equal logits: the lower id).
  TokenLogprobs logprobs(int id, int top_n) const;

  /// Appends `n` positions whose input rows are given instead of token ids:
  /// an image's rows from the model's vision encoder, [n][hidden] floats in
  /// the checkpoint's own basis, at the rotary positions pos3 ([n][3]:
  /// temporal, height, width). Text fed after them continues at the largest
  /// of those positions plus one. `placeholder` is the image token id (what
  /// the draft layer sees at these positions). `deepstack` optionally holds
  /// [num_deepstack][n][hidden] floats (in the checkpoint's basis) added to
  /// the hidden states after layers 0 .. num_deepstack - 1 (Qwen3-VL).
  /// Returns the logits after the last row.
  const float* feedEmbeddings(const float* rows, const int32_t* pos3, int n, int32_t placeholder);
  const float* feedEmbeddingsDeepStack(const float* rows, const int32_t* pos3, int n, int32_t placeholder,
                                       const float* deepstack, int num_deepstack);
  /// Tokens and given rows in one prompt: ids[i] < 0 takes the next row of
  /// `rows` (as feedEmbeddings() takes them), the others their token; every
  /// position at its rotary position pos3 ([n][3]). The same as feeding the
  /// runs one call each, in fewer blocks. Returns the logits after the last.
  const float* feedMixed(const int32_t* ids, int n, const float* rows, const int32_t* pos3, int32_t placeholder);

  /// As feedMixed, with additional image rows in [layers, negative IDs, hidden] order.
  const float* feedMixedDeepStack(const int32_t* ids, int n, const float* rows, const int32_t* pos3, int32_t placeholder,
                                  const float* deepstack, int num_deepstack);

  /// As feedMixedDeepStack, with feedCancellable's checks and reset on cancellation.
  const float* feedMixedCancellable(const int32_t* ids, int n, const float* rows, const int32_t* pos3,
                                    int32_t placeholder, const std::function<bool()>& cancelled,
                                    const float* deepstack = nullptr, int num_deepstack = 0);

  /// Internal, as are the three calls after it: a session over a sliding window (video).
  /// They throw for a model with sliding-window, short-convolution or looped layers, with its
  /// draft layer loaded, with several sequences or over two boards. Deletes the token range
  /// [deleteStart, deleteStart + deleteLen) from the attention layers' key /
  /// value cache: the remaining keys and values shift left, cached keys are
  /// re-rotated by -posDelta (the mRoPE advance over the deleted range), the
  /// rotary positions of the remaining tokens move down by posDelta, and the
  /// context shrinks by deleteLen. The Gated DeltaNet layers keep their
  /// recurrent / convolution states unchanged (a lossy summary of the full
  /// history, the reference eviction policy).
  void deleteKVRange(int32_t deleteStart, int32_t deleteLen, int32_t posDelta);

  /// The Gated DeltaNet layers' live convolution and recurrent states, saved
  /// and put back around a read-only prefill (a decision tail) so the tail's
  /// mutation does not leak into the next frame; the attention cache is left
  /// as it is (the next feed overwrites the tail's positions).
  std::vector<float> saveRecurrent() const;
  void restoreRecurrent(const std::vector<float>& state);

  /// Moves the position counter back to newPos (a read-only prefill's tokens
  /// are dropped so the context ends where it did before; the rotary delta is
  /// kept, so text continues where it would have: drop no image this way).
  void truncatePosition(int32_t newPos);
  /// The rotary position the next token takes (its index, unless an image
  /// came before it).
  int ropePosition() const;

  /// A whole sequence at once, each layer over all of it before the next
  /// (one-pass decisions): `n` token ids, each negative one standing for
  /// the next row of `rows` (an image's, [hidden] floats in the checkpoint's
  /// own basis). `state` -1: causal attention, feed()'s arithmetic.
  /// `state` -2: StartLux Instant's prompt-bidirectional attention — every
  /// position sees the whole sequence in the global attention layers;
  /// convolution and sliding-window layers stay causal. Else d1's "set" mask
  /// on the global attention layers: the positions before `state` see every
  /// position, a later one the state's and those of its own question
  /// (`group`: one number per position, -1 in the state, each question's
  /// positions in one run); convolution and sliding-window layers stay
  /// causal. Writes the final norm's output (the head's input, in the
  /// residual rotation's basis on a rotated w8 model) at the positions
  /// want[0..n_want) to out ([n_want][hidden]). Position i takes the rotary
  /// position (i, i, i). Empties the context, before and after.
  void encode(const int32_t* ids, int n, const float* rows, int state, const int32_t* group,
              const int32_t* want, int n_want, float* out);
  /// The same with every position's rotary position in `pos3` ([n][3]:
  /// temporal, height, width), for an image's rows and the text around them;
  /// nullptr: as above.
  void encode(const int32_t* ids, int n, const float* rows, int state, const int32_t* group,
              const int32_t* want, int n_want, float* out, const int32_t* pos3);
  /// The vocabulary head's logits of `tokens` for `n` rows of encode()'s
  /// output, out [n][n_tokens]: each token's row of the head (the embedding
  /// table) dotted with each row, in float32.
  void tokenLogits(const float* hidden, int n, const int32_t* tokens, int n_tokens, float* out) const;
  /// The final norm's output (the head's input, as encode() gives it) after the
  /// last position feed() took; empty before any.
  const std::vector<float>& lastHidden() const;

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

  /// The context as it stands (the recurrent and convolution states, the
  /// attention keys and values, the multi-token-prediction layer's, the last
  /// logits). restore() returns the model to it, so a prefix several
  /// conversations share (a system prompt, an earlier turn) is fed once: a
  /// recurrent state cannot be cut back to an earlier position, only saved.
  class State {
   public:
    State();
    ~State();
    int position() const;  ///< tokens in the context it holds
    size_t bytes() const;  ///< memory it takes
    struct Data;
    std::unique_ptr<Data> d;
  };
  std::shared_ptr<const State> save() const;
  void restore(const State& state);

  /// A front board's loop (LoadOptions::front_layers): listens on host:port
  /// ("0.0.0.0": every address) and runs its layers for the board that
  /// connects, one at a time. Does not return. The connection is neither
  /// authenticated nor encrypted: for a network you trust.
  [[noreturn]] void serveFront(const std::string& host, int port);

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

/// log p(id) under `logits` (vocab floats: their log-softmax) and the top_n most likely tokens
/// with theirs, most likely first (equal logits: the lower id). Model::logprobs on any row of
/// logits, such as one of decodeBatch's.
TokenLogprobs logprobs(const float* logits, int vocab, int id, int top_n);

}  // namespace rcdl::llm

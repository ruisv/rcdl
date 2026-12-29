// SPDX-License-Identifier: Apache-2.0
//
// The tokenizer of a converted language model: text <-> token ids, from the
// Hugging Face `tokenizer.json` that `rcdl.llm.convert` copies into the model
// directory. The model itself works on token ids (model.h); this is the C++
// counterpart of the Python package's `tokenizers` use, so a caller on the
// board needs no Python:
//
//   auto tok = rcdl::llm::Tokenizer::loadModel(model_dir);
//   std::vector<int> ids = tok.encode("Hello");   // no special tokens added
//   std::string text = tok.decode(ids);           // every id, special tokens too
//
// Supported pipelines (those of the model families RCDL converts): byte-level
// BPE (Qwen3.5, Qwen3, LFM3, MiniCPM-style regex + ByteLevel) and byte-fallback
// BPE with a Metaspace or Replace normalizer (PaddleOCR-VL's ERNIE tokenizer,
// Nanbeige). Normalizers: NFC, Replace, Sequence. Pre-tokenizers: the GPT-style,
// Spark and DeepSeek Split regexes, \p{N} splits, ByteLevel, Metaspace, Sequence. Decoders: ByteLevel,
// Replace, ByteFallback, Fuse, Strip, Sequence. Added tokens (special or not)
// are matched in the input as Hugging Face's tokenizer does. What is not in this
// list is refused when the tokenizer is loaded (rcdl::Error). The post-processor
// is not applied (encode() is `encode(text, add_special_tokens=False)`, what
// rcdl.llm.Model.encode uses).
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace rcdl::llm {

class Tokenizer {
 public:
  /// Loads a Hugging Face `tokenizer.json` at `path`.
  static Tokenizer load(const std::string& path);
  /// Loads the tokenizer a converted model directory names (model.json's
  /// `tokenizer.file`, usually `tokenizer.json`).
  static Tokenizer loadModel(const std::string& model_dir);

  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  /// Text -> token ids: the model's vocabulary, added tokens split out first,
  /// no special tokens added (add_special_tokens=False).
  std::vector<int> encode(const std::string& text) const;

  /// Token ids -> text. With skip_special_tokens, added tokens flagged special
  /// are left out (as Hugging Face's decode); rcdl.llm.Model.decode passes
  /// false, so stop markers decode to their literal text.
  std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const;

  /// Ids 0 .. size()-1 cover the vocabulary and the added tokens.
  int size() const;
  /// The id of a token (vocabulary or added), or -1.
  int tokenToId(const std::string& token) const;
  /// The text of a token id, or "" when the id has none.
  std::string idToToken(int id) const;

  struct Impl;

 private:
  explicit Tokenizer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::llm

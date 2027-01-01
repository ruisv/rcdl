#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rcdl/tasks/detection.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// GroundingDINO: text-conditioned (phrase-grounding) detection
// ===========================================================================
//
// GroundingDINO answers a fixed set of queries (900 for the tiny/base builds).
// Each query carries a box (cx, cy, w, h normalised to the input) and one logit
// per TEXT TOKEN of the prompt — not per class. A phrase scores as the largest
// token probability inside its token span, so the "class" of a detection is a
// phrase of the prompt, and the vocabulary is whatever the prompt named.
//
// THE TEXT TOWER RUNS ON THE HOST. The prompt goes through BERT once, at
// export time, and the image side (Swin backbone, feature enhancer, decoder and
// heads) is exported with its text features, token mask, position ids and text
// self-attention mask folded in as constants. The board therefore sees an
// image-only model: one stretched RGB input, two outputs — `logits [1, Q, L]`
// (pre-sigmoid token similarities) and `boxes [1, Q, 4]` — and no token ids. A
// different prompt is a different export (a new `.rnpu`), exactly as YOLOE's
// vocabulary is a conversion-time parameter.
//
// The runs of tokens each phrase occupies are not recoverable from the model
// file — they depend on the BERT WordPiece tokenization of the prompt — so
// they travel in a sidecar written by the exporter, `<model>.prompt.txt`:
//
//     # <begin> <end> <label>       (token indices in the L-token sequence,
//     2 3 person                    end exclusive; see GroundingDinoPrompt)
//     5 6 bus
//
// The decoder takes each phrase's score as the largest probability among its
// tokens that reach `text_thresh`, and keeps the phrase on a query when that
// score reaches `box_thresh`. There is no NMS: nothing overlaps by
// construction (a DETR-family decoder, as DetrDetector).
//
// Like RF-DETR, GroundingDINO is trained on images stretched to its square
// input (800x800), so a normalised box scales straight back to the source
// image and the detector stretches rather than letterboxes.

/// The token range [begin, end) of one prompt phrase in the L-token sequence.
struct PhraseSpan {
  int begin = 0;
  int end = 0;
};

/// The prompt a GroundingDINO build was exported with: its phrases and the
/// token span each occupies.
struct GroundingDinoPrompt {
  std::vector<std::string> labels;
  std::vector<PhraseSpan> spans;
  /// Optional sidecar header: the caption's non-padding token count (the
  /// `attention_mask` sum the exporter baked into the text tower). 0 when the
  /// sidecar predates the header. A detector checks it against the model's
  /// valid-token pattern at postprocess, so a prompt from another build with
  /// a different caption length is refused instead of silently mislabelled.
  int tokens = 0;
  /// Optional FNV-1a digest of the "<begin> <end> <label>\n" lines, written
  /// by the exporter as "# digest: 0x...". Catches an edited or truncated
  /// sidecar even when its token count still fits.
  std::uint64_t digest = 0;
  bool has_digest = false;

  /// Load `<model>.prompt.txt`: one phrase per line, `<begin> <end> <label>`;
  /// blank lines and `#` comments are ignored, the label runs to the end of
  /// the line (phrases may contain spaces). The recognised comment headers
  /// "# tokens: N" and "# digest: 0x..." are checked: a bad header, a digest
  /// that does not match the phrases, a negative or empty span, or a file
  /// with no phrases throws Error(-1).
  static GroundingDinoPrompt fromFile(const std::string& path);

  /// Build from a phrase list and its token spans.
  static GroundingDinoPrompt fromList(std::vector<std::string> labels, std::vector<PhraseSpan> spans);

  std::size_t size() const { return labels.size(); }
  bool empty() const { return labels.empty(); }

  /// Label of phrase `id`, or "?" when out of range — never throws.
  const std::string& label(int id) const;

  /// Throw unless every span is non-empty and lies inside [0, tokens], and
  /// labels and spans have the same length. A sidecar from another build (or
  /// another prompt) names the wrong tokens silently otherwise.
  void requireWithin(int tokens) const;
};

struct GroundingDinoConfig {
  /// Phrase score (largest token probability in the span) a detection needs.
  float box_thresh = 0.35f;
  /// Token probability floor: tokens below it do not contribute to a phrase.
  float text_thresh = 0.25f;
  int max_dets = 300;
  bool apply_sigmoid = true;  ///< the head emits logits (GroundingDINO does)
};

/// Decode `queries` boxes [Q, 4] (cx, cy, w, h in 0..1 of the model input) and
/// token logits [Q, tokens]: each (query, phrase) pair whose best token
/// probability reaches both thresholds is a detection with class_id = phrase
/// index, highest first, at most `max_dets`; boxes in pixels of an
/// `img_w` x `img_h` image stretched onto the model input (clamped to it).
/// Spans are clamped to [0, tokens) (a phrase entirely outside is skipped).
/// Pure.
std::vector<Detection> decodeGroundingDino(const float* boxes, const float* logits, int queries, int tokens,
                                           const GroundingDinoPrompt& prompt, const GroundingDinoConfig& cfg,
                                           float img_w, float img_h);

/// Engine-bound decoder: finds the [1, Q, 4] boxes and the [1, Q, L] logits
/// among the outputs. The prompt must match the build (see requireWithin):
/// a span past L throws rather than decoding the wrong tokens.
class GroundingDinoDetector {
 public:
  GroundingDinoDetector(Engine& engine, GroundingDinoPrompt prompt,
                        GroundingDinoConfig cfg = GroundingDinoConfig());

  /// Detections for a `src_w` x `src_h` image the caller stretched onto the
  /// model input and ran.
  std::vector<Detection> postprocess(int src_w, int src_h) const;

  int numQueries() const noexcept { return queries_; }
  int numTokens() const noexcept { return tokens_; }
  const GroundingDinoPrompt& prompt() const noexcept { return prompt_; }
  const GroundingDinoConfig& config() const noexcept { return cfg_; }

 private:
  Engine& engine_;
  GroundingDinoPrompt prompt_;
  GroundingDinoConfig cfg_;
  int boxes_out_ = -1, logits_out_ = -1, queries_ = 0, tokens_ = 0;
};

}  // namespace rcdl

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rcdl/preproc/fbank.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Speech recognition (Paraformer: non-autoregressive, CIF)
// ===========================================================================
//
// 16 kHz PCM in, text out, in one forward pass per utterance — no decoding
// loop, which is why it belongs in this library rather than next to the LLMs.
// The model is split into three compiled stages with a CPU step in the middle:
//
//   PCM -> fbank -> LFR -> CMVN -> [encoder] -> [predictor] -> CIF -> [decoder] -> argmax
//
// The predictor emits one weight ("alpha") per encoder frame; CIF
// (continuous integrate-and-fire) accumulates them and emits one acoustic
// embedding every time the running sum crosses 1. That count IS the number of
// output tokens, which is what lets the decoder run once, in parallel, instead
// of token by token.
//
// Input is ONE utterance, at most the encoder's fixed length (24 s for the
// registered build). Longer audio is truncated and flagged; split it with a VAD
// first. Sample rate must be 16 kHz — there is no resampler here.

/// CIF parameters.
struct CifConfig {
  /// The running sum fires at this value. 1.0 for every Paraformer.
  float threshold = 1.0f;
  /// Weight added at the first frame past the end of speech so the last token
  /// can fire (predictor_conf.tail_threshold; 0.45 for paraformer-large). Set
  /// 0 to disable.
  ///
  /// It has to be applied HERE, at the true end of speech. A fixed-shape
  /// predictor graph only knows its padded length, so it adds the tail at the
  /// end of the padding; masking the padding then deletes it, and any utterance
  /// whose last token needed the tail to fire loses it. On a fixed-shape
  /// Paraformer build that alone took the short-utterance CER from 2.7% to 3.9%.
  float tail_threshold = 0.45f;
  /// Decoder token capacity; fires beyond it are dropped.
  int max_tokens = 100;
};

/// Continuous integrate-and-fire over the first `valid_frames` of a predictor
/// output.
///
/// `alphas` is [frames], `hidden` is [frames, dim] (row-major). Frames at and
/// beyond `valid_frames` are padding: their weights are ignored, and the
/// configured tail weight is placed at frame `valid_frames` (with a zero hidden
/// state), which therefore must be < frames when the tail is enabled.
/// Negative weights are clamped to 0.
///
/// Fills `embeds` with [cfg.max_tokens, dim] (rows past the count are zero) and
/// returns the number of tokens fired, capped at max_tokens. Pure; numpy-testable.
int cifIntegrate(const float* alphas, const float* hidden, int frames, int dim,
                 int valid_frames, const CifConfig& cfg, std::vector<float>& embeds);

/// Load a token list: either a JSON array of strings (FunASR `tokens.json`) or
/// plain text with one token per line. Order is the model's class order.
std::vector<std::string> loadTokenList(const std::string& path);

/// Row-wise argmax of `rows` rows of `vocab` logits.
std::vector<int> argmaxTokens(const float* logits, int rows, int vocab);

/// Join token pieces into text: special tokens (`<...>`) are dropped, a trailing
/// `@@` glues a word piece to the next one, and a space is put between two
/// consecutive Latin words. CJK characters are joined without spaces.
std::string tokensToText(const std::vector<int>& ids, const std::vector<std::string>& vocab);

/// One transcription.
struct AsrResult {
  std::string text;
  std::vector<int> token_ids;  ///< every argmax id, special tokens included
  int feature_frames = 0;      ///< LFR frames the utterance produced (before truncation)
  bool truncated = false;      ///< true if the audio was longer than the encoder window
};

/// Paraformer front end + CIF settings. The defaults match FunASR
/// paraformer-large (80 mel bins, LFR 7/6).
struct ParaformerConfig {
  FbankConfig fbank;
  int lfr_m = 7;
  int lfr_n = 6;
  CifConfig cif;
};

/// Engine-bound three-stage Paraformer.
///
/// The stages are told apart by shape, not by index, so the wiring does not
/// depend on the order the compiler happened to emit:
///   encoder   in [1,T,F]                 -> out [1,T,D]
///   predictor in [1,T,D]                 -> out [1,T+1] alphas, [1,T+1,D] hidden
///   decoder   in [1,T,D] context, [1] token count, [1,1,D] bias, [1,N,D] acoustic
///             -> out [1,N,V] logits
/// T (encoder frames), F (= num_mel_bins * lfr_m), D, N and V are all read from
/// the Engines and cross-checked.
///
/// The decoder's bias input is the contextual (hotword) slot. It is fed zeros:
/// a fixed-shape build has a single slot, and on it zeros transcribe the same
/// as the model's own "no hotword" embedding.
///
/// A fixed window costs the same for a one-second command as for its whole
/// length. addWindow() adds the same model built for a shorter window (fewer
/// frames T and tokens N); each utterance then runs on the smallest window it
/// fits, and again on the next larger one when it fires all of that window's
/// tokens (it may have more to say).
class ParaformerAsr {
 public:
  ParaformerAsr(Engine& encoder, Engine& predictor, Engine& decoder,
                std::vector<std::string> vocab, Cmvn cmvn, ParaformerConfig cfg = {});

  /// The same model built for another window (export_paraformer.py --frames /
  /// --tokens): checked against the first one's feature, hidden and vocabulary
  /// sizes. The Engines must outlive this object.
  void addWindow(Engine& encoder, Engine& predictor, Engine& decoder);
  /// Every window's encoder frames, smallest first.
  std::vector<int> windows() const;

  /// One mono 16 kHz utterance (float samples in [-1, 1]) to text.
  AsrResult transcribe(const float* pcm, std::size_t samples);

  /// Same, starting from front-end output: `feats` is [frames, featureDim()]
  /// LFR features with CMVN applied. For feeding features computed elsewhere.
  AsrResult transcribeFeatures(const float* feats, int frames);

  /// Run the front end only: PCM -> [frames, featureDim()] normalised features.
  int features(const float* pcm, std::size_t samples, std::vector<float>& out);

  int maxFrames() const noexcept { return frames_; }    ///< largest encoder window, LFR frames
  float maxSeconds() const noexcept;                     ///< same, in seconds of audio
  int featureDim() const noexcept { return feat_dim_; }
  int maxTokens() const noexcept { return max_tokens_; }  ///< the largest window's tokens
  int vocabSize() const noexcept { return static_cast<int>(vocab_.size()); }
  const ParaformerConfig& config() const noexcept { return cfg_; }
  /// The encoder frames of the window the last transcription ran on.
  int lastWindow() const noexcept { return last_window_; }

 private:
  struct Window {
    Engine* enc;
    Engine* pred;
    Engine* dec;
    int frames = 0, max_tokens = 0;
    int pred_alpha = 0, pred_hidden = 0;
    int dec_ctx = 0, dec_count = 0, dec_bias = 0, dec_acoustic = 0;
  };
  Window bind(Engine& encoder, Engine& predictor, Engine& decoder, bool first);
  AsrResult run(const Window& w, const float* feats, int frames);

  std::vector<Window> windows_;  // smallest first; the constructor's is the largest
  std::vector<std::string> vocab_;
  Cmvn cmvn_;
  ParaformerConfig cfg_;
  Fbank fbank_;

  int frames_ = 0, feat_dim_ = 0, hid_dim_ = 0, max_tokens_ = 0;
  int user_max_tokens_ = 0;  // cfg.cif.max_tokens as given
  int last_window_ = 0;

  std::vector<float> fb_, lfr_, x_, ctx_, embeds_, alphas_, hidden_, bias_;
  std::vector<float> stage_;
};

// ===========================================================================
// Speech recognition (SenseVoice-Small: encoder only, CTC)
// ===========================================================================
//
// Multilingual (zh, en, yue, ja, ko) with language identification, emotion
// and audio-event tags, in one forward pass and no decoder:
//
//   PCM -> fbank -> LFR -> CMVN -> [encoder + CTC head] -> argmax per row -> collapse
//
// The model's output has four rows before the audio's: the language, the
// emotion, the audio event and whether the text is normalised (punctuation,
// numbers), as tokens like "<|zh|>", "<|NEUTRAL|>", "<|Speech|>",
// "<|withitn|>". The rest are the frames', CTC-decoded.
//
// The build has a fixed window (166 LFR rows, about 10 s for the registered
// one); a longer recording is truncated and flagged: split it with a VAD.

/// CTC greedy decoding of per-row argmax ids: repeats collapsed, then `blank`
/// dropped. Pure; numpy-testable.
std::vector<int> ctcCollapse(const std::vector<int>& ids, int blank = 0);

/// SentencePiece pieces to text: "\u2581" (a word's start) becomes a space,
/// byte-fallback pieces (<0x41>) become their byte, other special tokens
/// (<...>) are dropped, the result is trimmed.
std::string sentencePieceText(const std::vector<int>& ids, const std::vector<std::string>& vocab);

/// One SenseVoice transcription.
struct SenseVoiceResult {
  std::string text;
  std::string language;          ///< "zh", "en", "yue", "ja", "ko", "nospeech" (the model's choice)
  std::string emotion;           ///< "NEUTRAL", "HAPPY", "SAD", "ANGRY", ... as the model names them
  std::string event;             ///< "Speech", "BGM", "Laughter", "Applause", ...
  std::vector<int> token_ids;    ///< the collapsed ids, tags included
  int feature_frames = 0;        ///< LFR rows the recording produced (before truncation)
  bool truncated = false;        ///< longer than the window
};

/// Moves the leading "<|...|>" tags of `ids` into `out` (language, emotion,
/// event; the normalisation tag is dropped) and returns the ids after them.
/// Pure; numpy-testable.
std::vector<int> senseVoiceTags(const std::vector<int>& ids, const std::vector<std::string>& vocab,
                                SenseVoiceResult& out);

/// SenseVoice front end (FunASR: 80 mel bins, LFR 7/6, input scaled as 16-bit samples).
struct SenseVoiceConfig {
  FbankConfig fbank;
  int lfr_m = 7;
  int lfr_n = 6;
};

/// Engine-bound SenseVoice-Small. Its inputs are told apart by name and shape:
/// the features [1, T, 560], "language" [1] and "text_norm" [1] (the length
/// is compiled in: --fix-input x_length=T). Output: [1, T + 4, V] logits.
class SenseVoiceAsr {
 public:
  SenseVoiceAsr(Engine& model, std::vector<std::string> vocab, Cmvn cmvn, SenseVoiceConfig cfg = {});

  /// One mono 16 kHz recording (float samples in [-1, 1]) to text.
  /// `language`: "auto", "zh", "en", "yue", "ja" or "ko"; `itn`: punctuation
  /// and written-form numbers.
  SenseVoiceResult transcribe(const float* pcm, std::size_t samples, const std::string& language = "auto",
                              bool itn = true);

  /// Same, from [frames, featureDim()] LFR features with CMVN applied.
  SenseVoiceResult transcribeFeatures(const float* feats, int frames, const std::string& language = "auto",
                                      bool itn = true);

  /// The front end only: PCM -> [frames, featureDim()] normalised features.
  int features(const float* pcm, std::size_t samples, std::vector<float>& out);

  int maxFrames() const noexcept { return frames_; }
  float maxSeconds() const noexcept;
  int featureDim() const noexcept { return feat_dim_; }
  int vocabSize() const noexcept { return static_cast<int>(vocab_.size()); }

 private:
  Engine& model_;
  std::vector<std::string> vocab_;
  Cmvn cmvn_;
  SenseVoiceConfig cfg_;
  Fbank fbank_;
  int frames_ = 0, feat_dim_ = 0, in_feats_ = -1, in_lang_ = -1, in_norm_ = -1;
  std::vector<float> fb_, lfr_, x_, stage_;
};

// ===========================================================================
// Moonshine (English speech recognition, encoder-decoder)
// ===========================================================================
//
// Moonshine v2 streaming small (MIT): raw 16 kHz samples in, no features.
// Two fixed-shape builds:
//
//   encoder : audio [1, N] (N samples, a fixed window, zero padded) ->
//             cross_k, cross_v [layers, heads, T, d] (the decoder's
//             cross-attention keys and values, one row per 20 ms)
//   decoder : one step: token, pos [1], self_mask [1,1,1,L], self_k,
//             self_v [layers, heads, L, d] (the tokens so far), cross_mask
//             [1,1,1,T], cross_k, cross_v -> logits [1, V], new_k, new_v
//             [layers, heads, 1, d] (the step's own row of the cache)
//
// Greedy decoding from <s> to </s>, at most L tokens and 6.5 a second of
// audio plus a few (the model's own limit, against a loop). The cross mask
// hides the window's padding; a recording longer than the window is cut
// into windows at the quietest 20 ms of each window's last 2 s, each
// transcribed on its own (a VAD's segments are better still).

/// Where to end the first window of a recording longer than `window`
/// samples: the start of its quietest `frame` (sum of squares) among the
/// last `search` samples of the window, so a cut falls in a pause rather
/// than a word. `samples` when it fits. Pure.
std::size_t quietCut(const float* pcm, std::size_t samples, std::size_t window, std::size_t search = 32000,
                     std::size_t frame = 320);

struct MoonshineConfig {
  int bos = 1;
  int eos = 2;
  float tokens_per_second = 6.5f;
};

class MoonshineAsr {
 public:
  MoonshineAsr(Engine& encoder, Engine& decoder, std::vector<std::string> vocab, MoonshineConfig cfg = {});

  /// One mono 16 kHz recording (float samples in [-1, 1]) to text.
  std::string transcribe(const float* pcm, std::size_t samples);
  /// The token ids of one window (no <s> / </s>).
  std::vector<int> decodeWindow(const float* pcm, std::size_t samples);

  float windowSeconds() const noexcept { return static_cast<float>(window_) / 16000.0f; }
  int maxTokens() const noexcept { return lmax_; }

 private:
  Engine& enc_;
  Engine& dec_;
  std::vector<std::string> vocab_;
  MoonshineConfig cfg_;
  int window_ = 0, frames_ = 0, layers_ = 0, heads_ = 0, dim_ = 0, lmax_ = 0, vocab_size_ = 0;
  int in_token_ = -1, in_pos_ = -1, in_self_mask_ = -1, in_self_k_ = -1, in_self_v_ = -1, in_cross_mask_ = -1,
      in_cross_k_ = -1, in_cross_v_ = -1, out_logits_ = -1, out_k_ = -1, out_v_ = -1;
  std::vector<float> audio_, sk_, sv_, mask_, cmask_, one_, stage_;
};

}  // namespace rcdl

#pragma once

#include <cstddef>
#include <vector>

#include "rcdl/preproc/fbank.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Speaker embedding (CAM++, 3D-Speaker)
// ===========================================================================
//
// 16 kHz PCM in, a unit-length voice embedding out: two recordings of one
// speaker give embeddings whose dot product (cosine) is high, of two speakers
// low. What a "same speaker" threshold is depends on the model and the audio
// (about 0.3 to 0.5 for CAM++ on clean speech); calibrate it on your own data.
//
//   PCM -> fbank (80 bins) -> minus the recording's mean per bin -> [CAM++] -> L2
//
// The build has a fixed window (300 frames, 3 s, for the registered one). A
// shorter recording is repeated to fill it; a longer one is cut into windows
// half a window apart, each embedded, and the unit embeddings averaged.

/// Subtract each of `dim` columns' mean over `frames` rows, in place (the
/// 3D-Speaker export's "global-mean" feature normalisation). Pure.
void meanNormalizeFrames(float* feats, int frames, int dim);

/// Start rows of windows of `window` rows `hop` apart covering `frames` rows,
/// the last ending at the last row. {0} when frames <= window. Pure.
std::vector<int> windowStarts(int frames, int window, int hop);

/// Front end of the 3D-Speaker exports: samples in [-1, 1], a Povey window.
struct SpeakerConfig {
  FbankConfig fbank = [] {
    FbankConfig f;
    f.input_scale = 1.0f;
    f.window = "povey";
    return f;
  }();
  /// Windows of a long recording are this many frames apart (0: half a window).
  int hop_frames = 0;
};

/// Engine-bound speaker embedder: the model takes [1, T, 80] features and
/// gives [1, D] (D = 192 or 512 for CAM++).
class SpeakerEmbedder {
 public:
  explicit SpeakerEmbedder(Engine& model, SpeakerConfig cfg = {});

  /// A mono 16 kHz recording (float samples in [-1, 1]) to a unit embedding.
  std::vector<float> embed(const float* pcm, std::size_t samples);

  /// The front end only: PCM -> [frames, 80] mean-normalised features (a
  /// short recording already repeated to the window).
  int features(const float* pcm, std::size_t samples, std::vector<float>& out);

  int dim() const noexcept { return dim_; }
  int windowFrames() const noexcept { return frames_; }
  float windowSeconds() const noexcept;

 private:
  Engine& model_;
  SpeakerConfig cfg_;
  Fbank fbank_;
  int frames_ = 0, bins_ = 0, dim_ = 0;
  std::vector<float> pcm_, fb_, x_, stage_;
};

}  // namespace rcdl

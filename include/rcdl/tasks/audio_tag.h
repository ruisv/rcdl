#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.
namespace detail {
class Fft;
}

// ===========================================================================
// Audio event tagging (EfficientAT, AudioSet's 527 classes)
// ===========================================================================
//
// What is in a recording: speech, music, a dog, a siren, glass breaking ...
// as independent probabilities over AudioSet's 527 classes (several can be
// present at once).
//
//   PCM (16 kHz, upsampled to 32 kHz) -> pre-emphasis -> STFT -> 128 mel bins
//     -> log -> (x + 4.5) / 5 -> [EfficientAT] -> sigmoid probabilities
//
// The registered build takes 10 s (1000 frames). A shorter recording is
// padded with silence; a longer one is cut into 10 s windows 5 s apart and
// each class keeps its highest probability.

/// Upsample by 2 (16 -> 32 kHz): zeros between the samples, then a
/// windowed-sinc low-pass at the input's Nyquist (`taps` per output phase).
/// Pure.
std::vector<float> upsample2x(const float* pcm, std::size_t samples, int taps = 32);

/// The front end of EfficientAT (its AugmentMelSTFT in eval mode).
struct AudioMelConfig {
  int sample_rate = 32000;
  int n_fft = 1024;
  int win_length = 800;   ///< a symmetric Hann window, centred in n_fft
  int hop = 320;
  int n_mels = 128;
  float fmin = 0.0f;
  float fmax = 15000.0f;  ///< sr / 2 - 1000, the model's training value
  float preemphasis = 0.97f;
};

/// Log-mel spectrogram as EfficientAT computes it: pre-emphasis over the whole
/// signal, a centred (reflect-padded) STFT, power, Kaldi mel banks,
/// (log(mel + 1e-5) + 4.5) / 5. Output [n_mels, frames] row-major, frames =
/// 1 + (samples - 1) / hop.
class AudioMel {
 public:
  explicit AudioMel(AudioMelConfig cfg = {});
  ~AudioMel();
  int compute(const float* pcm, std::size_t samples, std::vector<float>& out);
  const AudioMelConfig& config() const noexcept { return cfg_; }

 private:
  AudioMelConfig cfg_;
  std::shared_ptr<const detail::Fft> fft_;
  std::vector<double> window_;                 ///< n_fft, the Hann window zero-padded
  std::vector<std::vector<float>> banks_;      ///< n_mels x (n_fft / 2) weights
};

/// AudioSet's class names, in index order, from its class_labels_indices.csv
/// (index,mid,display_name; quoted names may hold commas).
std::vector<std::string> loadAudioSetLabels(const std::string& path);

struct AudioTagConfig {
  AudioMelConfig mel;
  int hop_seconds = 5;  ///< windows of a long recording start this far apart
};

/// One tag.
struct AudioTag {
  int index = 0;
  float probability = 0.0f;
};

/// Engine-bound tagger: the model takes [1, 1, n_mels, T] and gives [1, C]
/// probabilities.
class AudioTagger {
 public:
  explicit AudioTagger(Engine& model, AudioTagConfig cfg = {});

  /// Every class's probability for a mono recording at `sample_rate` (16000
  /// or 32000; float samples in [-1, 1]).
  std::vector<float> probabilities(const float* pcm, std::size_t samples, int sample_rate = 16000);

  /// The `k` most probable classes.
  std::vector<AudioTag> top(const float* pcm, std::size_t samples, int k = 5, int sample_rate = 16000);

  int numClasses() const noexcept { return classes_; }
  int windowFrames() const noexcept { return frames_; }
  float windowSeconds() const noexcept;

 private:
  Engine& model_;
  AudioTagConfig cfg_;
  AudioMel mel_;
  int frames_ = 0, classes_ = 0;
  std::vector<float> up_, spec_, x_, stage_;
};

}  // namespace rcdl

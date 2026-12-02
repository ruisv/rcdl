#include "rcdl/tasks/speaker.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "SpeakerEmbedder";
}

void meanNormalizeFrames(float* feats, int frames, int dim) {
  if (frames <= 0 || dim <= 0) return;
  std::vector<double> mean(static_cast<std::size_t>(dim), 0.0);
  for (int t = 0; t < frames; ++t)
    for (int d = 0; d < dim; ++d) mean[static_cast<std::size_t>(d)] += feats[static_cast<std::size_t>(t) * dim + d];
  for (double& m : mean) m /= frames;
  for (int t = 0; t < frames; ++t)
    for (int d = 0; d < dim; ++d)
      feats[static_cast<std::size_t>(t) * dim + d] -= static_cast<float>(mean[static_cast<std::size_t>(d)]);
}

std::vector<int> windowStarts(int frames, int window, int hop) {
  if (frames <= window || window <= 0) return {0};
  hop = std::max(1, hop);
  std::vector<int> s;
  for (int a = 0; a + window < frames; a += hop) s.push_back(a);
  s.push_back(frames - window);  // (the last window ends on the last row)
  return s;
}

SpeakerEmbedder::SpeakerEmbedder(Engine& model, SpeakerConfig cfg)
    : model_(model), cfg_(std::move(cfg)), fbank_(cfg_.fbank) {
  const std::string who = std::string("RCDL ") + kWho + ": ";
  if (model_.numInputs() != 1) throw Error(-1, who + "the model must take one input");
  const std::vector<int> s = detail::logicalInputShape(model_, 0);
  if (s.size() != 3 || s[0] != 1 || s[2] != cfg_.fbank.num_mel_bins) {
    throw Error(-1, who + "input must be [1, T, " + std::to_string(cfg_.fbank.num_mel_bins) + "], got " +
                        detail::shapeStr(s));
  }
  frames_ = s[1];
  bins_ = s[2];
  const std::vector<int> o = detail::logicalOutputShape(model_, 0);
  if (o.size() != 2 || o[0] != 1) throw Error(-1, who + "output must be [1, D], got " + detail::shapeStr(o));
  dim_ = o[1];
}

float SpeakerEmbedder::windowSeconds() const noexcept {
  return (cfg_.fbank.frame_length_ms + static_cast<float>(frames_ - 1) * cfg_.fbank.frame_shift_ms) / 1000.0f;
}

int SpeakerEmbedder::features(const float* pcm, std::size_t samples, std::vector<float>& out) {
  if (samples == 0 || pcm == nullptr) {
    out.clear();
    return 0;
  }
  // A recording shorter than the window: repeated until it fills it (padding
  // would add silence to the statistics the model pools).
  const std::size_t need =
      static_cast<std::size_t>(fbank_.frameLength()) + static_cast<std::size_t>(frames_ - 1) * fbank_.frameShift();
  const float* src = pcm;
  std::size_t n = samples;
  if (samples < need) {
    pcm_.resize(need);
    for (std::size_t k = 0; k < need; ++k) pcm_[k] = pcm[k % samples];
    src = pcm_.data();
    n = need;
  }
  const int frames = fbank_.compute(src, n, out);
  meanNormalizeFrames(out.data(), frames, bins_);
  return frames;
}

std::vector<float> SpeakerEmbedder::embed(const float* pcm, std::size_t samples) {
  const int frames = features(pcm, samples, fb_);
  std::vector<float> sum(static_cast<std::size_t>(dim_), 0.0f);
  if (frames <= 0) return sum;
  const int hop = cfg_.hop_frames > 0 ? cfg_.hop_frames : std::max(1, frames_ / 2);
  for (int a : windowStarts(frames, frames_, hop)) {
    x_.assign(fb_.begin() + static_cast<std::ptrdiff_t>(a) * bins_,
              fb_.begin() + static_cast<std::ptrdiff_t>(std::min(frames, a + frames_)) * bins_);
    x_.resize(static_cast<std::size_t>(frames_) * bins_, 0.0f);
    detail::setInputFloat(model_, 0, x_.data(), x_.size(), stage_, kWho);
    model_.infer();
    std::vector<int> shape;
    std::vector<float> scratch;
    const float* e = detail::outputFloat(model_, 0, scratch, shape);
    double nn = 0.0;
    for (int d = 0; d < dim_; ++d) nn += double(e[d]) * e[d];
    const float inv = nn > 0.0 ? static_cast<float>(1.0 / std::sqrt(nn)) : 0.0f;
    for (int d = 0; d < dim_; ++d) sum[static_cast<std::size_t>(d)] += e[d] * inv;
  }
  double nn = 0.0;
  for (float v : sum) nn += double(v) * v;
  const float inv = nn > 0.0 ? static_cast<float>(1.0 / std::sqrt(nn)) : 0.0f;
  for (float& v : sum) v *= inv;
  return sum;
}

}  // namespace rcdl

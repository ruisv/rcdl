#include "rcdl/tasks/audio_tag.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>

#include "../preproc/fft.h"
#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "AudioTagger";
double melScale(double f) { return 1127.0 * std::log(1.0 + f / 700.0); }
}  // namespace

std::vector<float> upsample2x(const float* pcm, std::size_t samples, int taps) {
  std::vector<float> out(samples * 2, 0.0f);
  if (samples == 0) return out;
  taps = std::max(2, taps);
  const int half = taps / 2;
  // The odd phase: output 2m + 1 is sum over i of x[m - i] h(2i + 1) and
  // x[m + 1 + i] h(2i + 1), h(d) = sinc(d / 2) * Hann(d / taps), normalised to
  // unit gain at 0 Hz; the even phase is the input itself (sinc's zeros).
  std::vector<double> h(static_cast<std::size_t>(half));
  double sum = 0.0;
  for (int i = 0; i < half; ++i) {
    const double d = 2.0 * i + 1.0, z = M_PI * d / 2.0;
    h[static_cast<std::size_t>(i)] = std::sin(z) / z * 0.5 * (1.0 + std::cos(M_PI * d / taps));
    sum += 2.0 * h[static_cast<std::size_t>(i)];
  }
  for (double& v : h) v /= sum;
  const long n = static_cast<long>(samples);
  auto at = [&](long k) { return k < 0 || k >= n ? 0.0f : pcm[k]; };
  for (long m = 0; m < n; ++m) {
    out[static_cast<std::size_t>(2 * m)] = pcm[m];
    double acc = 0.0;
    for (int i = 0; i < half; ++i) acc += h[static_cast<std::size_t>(i)] * (double(at(m - i)) + double(at(m + 1 + i)));
    out[static_cast<std::size_t>(2 * m + 1)] = static_cast<float>(acc);
  }
  return out;
}

AudioMel::AudioMel(AudioMelConfig cfg) : cfg_(cfg) {
  if ((cfg_.n_fft & (cfg_.n_fft - 1)) != 0 || cfg_.win_length > cfg_.n_fft || cfg_.hop <= 0 || cfg_.n_mels <= 0)
    throw Error(-1, "RCDL AudioMel: n_fft a power of two, win_length <= n_fft, hop and n_mels > 0");
  fft_ = std::make_shared<detail::Fft>(cfg_.n_fft);
  window_.assign(static_cast<std::size_t>(cfg_.n_fft), 0.0);
  const int off = (cfg_.n_fft - cfg_.win_length) / 2;  // (torch.stft centres a shorter window)
  for (int k = 0; k < cfg_.win_length; ++k)
    window_[static_cast<std::size_t>(off + k)] = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / (cfg_.win_length - 1));
  // Kaldi mel banks (torchaudio.compliance.kaldi.get_mel_banks, no VTLN) over
  // the n_fft / 2 bins below Nyquist; Nyquist's own bin gets no weight.
  const int nb = cfg_.n_fft / 2;
  const double bw = double(cfg_.sample_rate) / cfg_.n_fft;
  const double lo = melScale(cfg_.fmin), hi = melScale(cfg_.fmax), delta = (hi - lo) / (cfg_.n_mels + 1);
  banks_.assign(static_cast<std::size_t>(cfg_.n_mels), std::vector<float>(static_cast<std::size_t>(nb), 0.0f));
  for (int b = 0; b < cfg_.n_mels; ++b) {
    const double left = lo + b * delta, centre = left + delta, right = centre + delta;
    for (int k = 0; k < nb; ++k) {
      const double mel = melScale(bw * k);
      const double w = std::max(0.0, std::min((mel - left) / (centre - left), (right - mel) / (right - centre)));
      banks_[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] = static_cast<float>(w);
    }
  }
}

AudioMel::~AudioMel() = default;

int AudioMel::compute(const float* pcm, std::size_t samples, std::vector<float>& out) {
  out.clear();
  if (samples < 2) return 0;
  // Pre-emphasis over the whole signal (a 2-tap convolution: one sample fewer).
  const long L = static_cast<long>(samples) - 1;
  std::vector<double> y(static_cast<std::size_t>(L));
  for (long t = 0; t < L; ++t) y[static_cast<std::size_t>(t)] = double(pcm[t + 1]) - double(cfg_.preemphasis) * pcm[t];
  const int N = cfg_.n_fft, P = N / 2, nb = N / 2;
  if (L <= P) throw Error(-1, "RCDL AudioMel: the recording is shorter than half an FFT");
  const int frames = 1 + static_cast<int>(L / cfg_.hop);
  auto padded = [&](long i) {  // reflect padding by n_fft / 2 (torch.stft center=True)
    i -= P;
    if (i < 0) i = -i;
    if (i >= L) i = 2 * (L - 1) - i;
    return y[static_cast<std::size_t>(i)];
  };
  out.assign(static_cast<std::size_t>(cfg_.n_mels) * frames, 0.0f);
  std::vector<double> re(static_cast<std::size_t>(N)), im(static_cast<std::size_t>(N));
  std::vector<double> power(static_cast<std::size_t>(nb));
  for (int f = 0; f < frames; ++f) {
    const long s = static_cast<long>(f) * cfg_.hop;
    for (int k = 0; k < N; ++k) {
      re[static_cast<std::size_t>(fft_->bitrev(k))] = padded(s + k) * window_[static_cast<std::size_t>(k)];
      im[static_cast<std::size_t>(fft_->bitrev(k))] = 0.0;
    }
    fft_->transform(re.data(), im.data());
    for (int k = 0; k < nb; ++k) power[static_cast<std::size_t>(k)] = re[k] * re[k] + im[k] * im[k];
    for (int b = 0; b < cfg_.n_mels; ++b) {
      const std::vector<float>& w = banks_[static_cast<std::size_t>(b)];
      double acc = 0.0;
      for (int k = 0; k < nb; ++k) acc += w[static_cast<std::size_t>(k)] * power[static_cast<std::size_t>(k)];
      out[static_cast<std::size_t>(b) * frames + f] = static_cast<float>((std::log(acc + 1e-5) + 4.5) / 5.0);
    }
  }
  return frames;
}

std::vector<std::string> loadAudioSetLabels(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw Error(-1, "RCDL loadAudioSetLabels: cannot open " + path);
  std::vector<std::string> out;
  std::string line;
  bool header = true;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (header) {  // index,mid,display_name
      header = false;
      if (line.rfind("index", 0) == 0) continue;
    }
    // the third field, quoted or not
    std::size_t c1 = line.find(','), c2 = c1 == std::string::npos ? c1 : line.find(',', c1 + 1);
    if (c2 == std::string::npos) throw Error(-1, "RCDL loadAudioSetLabels: bad line in " + path + ": " + line);
    std::string name = line.substr(c2 + 1);
    if (name.size() >= 2 && name.front() == '"' && name.back() == '"') name = name.substr(1, name.size() - 2);
    out.push_back(name);
  }
  if (out.empty()) throw Error(-1, "RCDL loadAudioSetLabels: no labels in " + path);
  return out;
}

AudioTagger::AudioTagger(Engine& model, AudioTagConfig cfg) : model_(model), cfg_(cfg), mel_(cfg.mel) {
  const std::string who = std::string("RCDL ") + kWho + ": ";
  if (model_.numInputs() != 1) throw Error(-1, who + "the model must take one input");
  const std::vector<int> s = detail::logicalInputShape(model_, 0);
  if (s.size() != 4 || s[0] != 1 || s[1] != 1 || s[2] != cfg_.mel.n_mels)
    throw Error(-1, who + "input must be [1, 1, " + std::to_string(cfg_.mel.n_mels) + ", T], got " +
                        detail::shapeStr(s));
  frames_ = s[3];
  const std::vector<int> o = detail::logicalOutputShape(model_, 0);
  if (o.size() != 2 || o[0] != 1) throw Error(-1, who + "output must be [1, C], got " + detail::shapeStr(o));
  classes_ = o[1];
}

float AudioTagger::windowSeconds() const noexcept {
  return static_cast<float>(frames_) * cfg_.mel.hop / cfg_.mel.sample_rate;
}

std::vector<float> AudioTagger::probabilities(const float* pcm, std::size_t samples, int sample_rate) {
  const float* src = pcm;
  std::size_t n = samples;
  if (sample_rate == cfg_.mel.sample_rate / 2) {
    up_ = upsample2x(pcm, samples);
    src = up_.data();
    n = up_.size();
  } else if (sample_rate != cfg_.mel.sample_rate) {
    throw Error(-1, std::string("RCDL ") + kWho + ": audio must be at " + std::to_string(cfg_.mel.sample_rate) +
                        " or " + std::to_string(cfg_.mel.sample_rate / 2) + " Hz");
  }
  const std::size_t W = static_cast<std::size_t>(frames_) * cfg_.mel.hop;  // 10 s: exactly frames_ frames
  const std::size_t hop = static_cast<std::size_t>(cfg_.hop_seconds) * cfg_.mel.sample_rate;
  std::vector<std::size_t> starts{0};
  if (n > W) {
    starts.clear();
    for (std::size_t a = 0; a + W < n; a += std::max<std::size_t>(1, hop)) starts.push_back(a);
    starts.push_back(n - W);
  }
  std::vector<float> best(static_cast<std::size_t>(classes_), 0.0f), seg(W, 0.0f);
  for (std::size_t a : starts) {
    std::fill(seg.begin(), seg.end(), 0.0f);
    std::copy_n(src + a, std::min(W, n - a), seg.data());  // (a short recording: padded with silence)
    const int frames = mel_.compute(seg.data(), W, spec_);
    x_.assign(static_cast<std::size_t>(cfg_.mel.n_mels) * frames_, 0.0f);
    for (int b = 0; b < cfg_.mel.n_mels; ++b)
      std::copy_n(spec_.data() + static_cast<std::size_t>(b) * frames, std::min(frames, frames_),
                  x_.data() + static_cast<std::size_t>(b) * frames_);
    detail::setInputFloat(model_, 0, x_.data(), x_.size(), stage_, kWho);
    model_.infer();
    std::vector<int> shape;
    std::vector<float> scratch;
    const float* p = detail::outputFloat(model_, 0, scratch, shape);
    for (int c = 0; c < classes_; ++c) best[static_cast<std::size_t>(c)] = std::max(best[static_cast<std::size_t>(c)], p[c]);
  }
  return best;
}

std::vector<AudioTag> AudioTagger::top(const float* pcm, std::size_t samples, int k, int sample_rate) {
  const std::vector<float> p = probabilities(pcm, samples, sample_rate);
  std::vector<int> idx(p.size());
  std::iota(idx.begin(), idx.end(), 0);
  k = std::max(0, std::min(k, static_cast<int>(p.size())));
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return p[static_cast<std::size_t>(a)] > p[static_cast<std::size_t>(b)]; });
  std::vector<AudioTag> out;
  for (int i = 0; i < k; ++i) out.push_back({idx[static_cast<std::size_t>(i)], p[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])]});
  return out;
}

}  // namespace rcdl

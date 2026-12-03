#include "rcdl/tasks/kokoro.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "rcdl/tasks/asr.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "KokoroAcoustic";
constexpr int kNfft = 20, kHop = 5, kBins = kNfft / 2 + 1, kUp = 300, kHarmonics = 9;
constexpr double kPi = 3.14159265358979323846;
constexpr int kSampleRate = 24000;

int need(int i, const char* what) {
  if (i < 0) throw Error(-1, std::string("RCDL ") + kWho + ": the build has no tensor named " + what);
  return i;
}

double hann(int k) { return 0.5 - 0.5 * std::cos(2 * kPi * k / kNfft); }

/// UTF-8 code points.
std::vector<std::uint32_t> codepoints(const std::string& s) {
  std::vector<std::uint32_t> out;
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    std::uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += static_cast<std::size_t>(n);
  }
  return out;
}
}  // namespace

std::vector<int> kokoroFrames(const float* dur, int tokens, float speed) {
  if (speed <= 0) throw Error(-1, "RCDL kokoroFrames: speed must be positive");
  std::vector<int> n(static_cast<std::size_t>(std::max(tokens, 0)));
  for (int k = 0; k < tokens; ++k)  // (nearbyint: ties to even under the default rounding, as torch.round)
    n[static_cast<std::size_t>(k)] = std::max(1, static_cast<int>(std::nearbyint(dur[k] / speed)));
  return n;
}

std::vector<float> kokoroHarmonicSource(const float* f0, int n, const float* w, float b, std::uint32_t seed) {
  const std::size_t S = static_cast<std::size_t>(n) * kUp;
  std::vector<double> acc(S, 0.0);
  std::vector<double> phase(static_cast<std::size_t>(n));
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss(0.f, 1.f);
  for (int h = 0; h < kHarmonics; ++h) {
    // the phase per half frame: the cumulative sum of each value's cycles per sample
    double sum = 0;
    for (int i = 0; i < n; ++i) {
      const double r = std::fmod(static_cast<double>(f0[i] * static_cast<float>(h + 1)) / kSampleRate, 1.0);
      sum += r;
      phase[static_cast<std::size_t>(i)] = sum * 2 * kPi;
    }
    // linear to the sample rate (pixel centres, as F.interpolate), times the 300 samples a value
    for (std::size_t s = 0; s < S; ++s) {
      double src = (static_cast<double>(s) + 0.5) / kUp - 0.5;
      if (src < 0) src = 0;
      int i0 = static_cast<int>(src);
      if (i0 > n - 1) i0 = n - 1;
      const int i1 = std::min(i0 + 1, n - 1);
      const double fr = src - i0;
      const double p = (phase[static_cast<std::size_t>(i0)] * (1 - fr) + phase[static_cast<std::size_t>(i1)] * fr) * kUp;
      const bool voiced = f0[s / kUp] > 10.f;
      double v = voiced ? 0.1 * std::sin(std::fmod(p, 2 * kPi)) : 0.0;
      if (seed) v += (voiced ? 0.003 : 0.1 / 3) * gauss(rng);
      acc[s] += static_cast<double>(w[h]) * v;
    }
  }
  std::vector<float> out(S);
  for (std::size_t s = 0; s < S; ++s) out[s] = static_cast<float>(std::tanh(acc[s] + b));
  return out;
}

void kokoroStft(const float* x, int n, std::vector<float>& out, int& frames) {
  if (n < kNfft / 2 + 1) throw Error(-1, "RCDL kokoroStft: a signal of at least 11 samples");
  const int pad = kNfft / 2;
  auto at = [&](int i) {  // reflected past each end
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    return static_cast<double>(x[i]);
  };
  frames = 1 + n / kHop;
  out.assign(static_cast<std::size_t>(2 * kBins) * frames, 0.f);
  double cs[kBins][kNfft], sn[kBins][kNfft], win[kNfft];
  for (int t = 0; t < kNfft; ++t) win[t] = hann(t);
  for (int k = 0; k < kBins; ++k)
    for (int t = 0; t < kNfft; ++t) {
      cs[k][t] = std::cos(2 * kPi * k * t / kNfft);
      sn[k][t] = std::sin(2 * kPi * k * t / kNfft);
    }
  for (int f = 0; f < frames; ++f) {
    double seg[kNfft];
    for (int t = 0; t < kNfft; ++t) seg[t] = at(f * kHop + t - pad) * win[t];
    for (int k = 0; k < kBins; ++k) {
      double re = 0, im = 0;
      for (int t = 0; t < kNfft; ++t) {
        re += seg[t] * cs[k][t];
        im -= seg[t] * sn[k][t];
      }
      out[static_cast<std::size_t>(k) * frames + f] = static_cast<float>(std::sqrt(re * re + im * im));
      out[static_cast<std::size_t>(kBins + k) * frames + f] = static_cast<float>(std::atan2(im, re));
    }
  }
}

std::vector<float> kokoroIstft(const float* x, int frames, int stride) {
  if (frames < 2) return {};
  const int L = kNfft + kHop * (frames - 1);
  std::vector<double> y(static_cast<std::size_t>(L), 0.0), env(static_cast<std::size_t>(L), 0.0);
  double win[kNfft], ct[kBins][kNfft], st[kBins][kNfft];
  for (int t = 0; t < kNfft; ++t) win[t] = hann(t);
  for (int k = 0; k < kBins; ++k)
    for (int t = 0; t < kNfft; ++t) {
      ct[k][t] = std::cos(2 * kPi * k * t / kNfft);
      st[k][t] = std::sin(2 * kPi * k * t / kNfft);
    }
  for (int f = 0; f < frames; ++f) {
    double re[kBins], im[kBins];
    for (int k = 0; k < kBins; ++k) {
      const double m = std::exp(static_cast<double>(x[static_cast<std::size_t>(k) * stride + f]));
      const double ph = std::sin(static_cast<double>(x[static_cast<std::size_t>(kBins + k) * stride + f]));
      re[k] = m * std::cos(ph);
      im[k] = m * std::sin(ph);
    }
    // the real inverse DFT of the half spectrum (DC's and Nyquist's imaginary parts ignored, as irfft)
    for (int t = 0; t < kNfft; ++t) {
      double v = re[0] + re[kBins - 1] * ((t & 1) ? -1 : 1);
      for (int k = 1; k < kBins - 1; ++k) v += 2 * (re[k] * ct[k][t] - im[k] * st[k][t]);
      v /= kNfft;
      y[static_cast<std::size_t>(f * kHop + t)] += v * win[t];
      env[static_cast<std::size_t>(f * kHop + t)] += win[t] * win[t];
    }
  }
  const int pad = kNfft / 2, n = kHop * (frames - 1);
  std::vector<float> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double e = env[static_cast<std::size_t>(i + pad)];
    out[static_cast<std::size_t>(i)] = static_cast<float>(e > 1e-11 ? y[static_cast<std::size_t>(i + pad)] / e : 0.0);
  }
  return out;
}

KokoroVocab::KokoroVocab(const std::string& tokens_json) {
  const std::vector<std::string> t = loadTokenList(tokens_json);
  for (std::size_t i = 0; i < t.size(); ++i) {
    if (t[i].empty()) continue;
    const std::vector<std::uint32_t> cp = codepoints(t[i]);
    if (cp.size() == 1) id_[cp[0]] = static_cast<int>(i);
  }
  if (id_.empty()) throw Error(-1, "RCDL KokoroVocab: no symbols in " + tokens_json);
}

std::vector<int> KokoroVocab::ids(const std::string& phonemes, int* symbols) const {
  const std::vector<std::uint32_t> cp = codepoints(phonemes);
  if (symbols) *symbols = static_cast<int>(cp.size());
  std::vector<int> out;
  for (std::uint32_t c : cp) {
    const auto it = id_.find(c);
    if (it != id_.end()) out.push_back(it->second);
  }
  return out;
}

KokoroAcoustic::Pair KokoroAcoustic::pair(Engine& f0n, Engine& decoder) const {
  using detail::inputIndex;
  using detail::outputIndex;
  Pair p{&f0n, &decoder};
  p.f_en = need(inputIndex(f0n, "en"), "en (f0n)");
  p.f_frames = need(inputIndex(f0n, "frames"), "frames (f0n)");
  p.f_style = need(inputIndex(f0n, "style"), "style (f0n)");
  p.f_f0 = need(outputIndex(f0n, "f0"), "f0 (f0n)");
  p.f_n = need(outputIndex(f0n, "n"), "n (f0n)");
  p.d_asr = need(inputIndex(decoder, "asr"), "asr (decoder)");
  p.d_f0 = need(inputIndex(decoder, "f0"), "f0 (decoder)");
  p.d_n = need(inputIndex(decoder, "n"), "n (decoder)");
  p.d_style = need(inputIndex(decoder, "style"), "style (decoder)");
  p.d_har = need(inputIndex(decoder, "har"), "har (decoder)");
  p.d_frames = need(inputIndex(decoder, "frames"), "frames (decoder)");
  p.d_x = need(outputIndex(decoder, "x"), "x (decoder)");
  const std::vector<int> en = detail::logicalInputShape(f0n, p.f_en);
  const std::vector<int> har = detail::logicalInputShape(decoder, p.d_har);
  const std::vector<int> asr = detail::logicalInputShape(decoder, p.d_asr);
  if (en.size() != 3 || en[1] != 640 || asr.size() != 3 || asr[1] != 512 || har.size() != 3 || har[1] != 2 * kBins)
    throw Error(-1, std::string("RCDL ") + kWho + ": not Kokoro's f0n and decoder builds (en " + detail::shapeStr(en) +
                        ", har " + detail::shapeStr(har) + ")");
  p.T = en[2];
  if (asr[2] != p.T || har[2] != 120 * p.T + 1)
    throw Error(-1, std::string("RCDL ") + kWho + ": the f0n and decoder builds are for different lengths");
  return p;
}

KokoroAcoustic::KokoroAcoustic(Engine& text, Engine& f0n, Engine& decoder, const std::string& source_npy)
    : text_(text) {
  using detail::inputIndex;
  using detail::outputIndex;
  t_ids_ = need(inputIndex(text_, "ids"), "ids (text)");
  t_tok_ = need(inputIndex(text_, "tokens"), "tokens (text)");
  t_style_ = need(inputIndex(text_, "style"), "style (text)");
  t_dur_ = need(outputIndex(text_, "dur"), "dur (text)");
  t_d_ = need(outputIndex(text_, "d"), "d (text)");
  t_ten_ = need(outputIndex(text_, "t_en"), "t_en (text)");
  const std::vector<int> ids = detail::logicalInputShape(text_, t_ids_);
  if (ids.size() != 2) throw Error(-1, std::string("RCDL ") + kWho + ": not Kokoro's text build (ids " + detail::shapeStr(ids) + ")");
  L_ = ids[1];
  pairs_.push_back(pair(f0n, decoder));
  int rows = 0, cols = 0;
  const std::vector<float> src = detail::loadNpy2d(source_npy, rows, cols, kWho);
  if (rows * cols != kHarmonics + 1) throw Error(-1, std::string("RCDL ") + kWho + ": " + source_npy + " holds 10 values");
  std::copy(src.begin(), src.begin() + kHarmonics, src_w_);
  src_b_ = src[kHarmonics];
}

void KokoroAcoustic::addLength(Engine& f0n, Engine& decoder) {
  pairs_.push_back(pair(f0n, decoder));
  std::stable_sort(pairs_.begin(), pairs_.end(), [](const Pair& a, const Pair& b) { return a.T < b.T; });
}

int KokoroAcoustic::maxFrames() const noexcept { return pairs_.empty() ? 0 : pairs_.back().T; }

KokoroResult KokoroAcoustic::synthesize(const int* ids, int n, const float* style, const KokoroConfig& cfg) {
  KokoroResult r;
  if (n < 0) n = 0;
  if (n > L_ - 2) {
    n = L_ - 2;
    r.truncated = true;
  }
  const int tokens = n + 2;
  std::vector<float> idf(static_cast<std::size_t>(L_), 0.f);
  for (int k = 0; k < n; ++k) idf[static_cast<std::size_t>(k + 1)] = static_cast<float>(ids[k]);
  const float tok = static_cast<float>(tokens);
  detail::setInputFloat(text_, t_ids_, idf.data(), idf.size(), stage_, kWho);
  detail::setInputFloat(text_, t_tok_, &tok, 1, stage_, kWho);
  detail::setInputFloat(text_, t_style_, style + 128, 128, stage_, kWho);
  text_.infer();
  std::vector<int> shape;
  const float* dur = detail::outputFloat(text_, t_dur_, stage_, shape);
  r.durations = kokoroFrames(dur, tokens, cfg.speed);
  const float* dp = detail::outputFloat(text_, t_d_, d_, shape);  // [1, L, 640]
  std::vector<float> d(dp, dp + static_cast<std::size_t>(L_) * 640);
  const float* tp = detail::outputFloat(text_, t_ten_, ten_, shape);  // [1, 512, L]
  std::vector<float> ten(tp, tp + static_cast<std::size_t>(512) * L_);

  // frames: each token's d and t_en repeated over its frames, on the shortest pair that holds them
  std::vector<int> tok_of;
  for (int k = 0; k < tokens; ++k)
    for (int j = 0; j < r.durations[static_cast<std::size_t>(k)]; ++j) tok_of.push_back(k);
  const Pair* pp = &pairs_.back();
  for (const Pair& p : pairs_)
    if (p.T >= static_cast<int>(tok_of.size())) {
      pp = &p;
      break;
    }
  const Pair& P = *pp;
  const int T = P.T;
  if (static_cast<int>(tok_of.size()) > T) {
    tok_of.resize(static_cast<std::size_t>(T));
    r.truncated = true;
  }
  const int F = static_cast<int>(tok_of.size());
  en_.assign(static_cast<std::size_t>(640) * T, 0.f);
  asr_.assign(static_cast<std::size_t>(512) * T, 0.f);
  for (int f = 0; f < F; ++f) {
    const int k = tok_of[static_cast<std::size_t>(f)];
    for (int c = 0; c < 640; ++c) en_[static_cast<std::size_t>(c) * T + f] = d[static_cast<std::size_t>(k) * 640 + c];
    for (int c = 0; c < 512; ++c) asr_[static_cast<std::size_t>(c) * T + f] = ten[static_cast<std::size_t>(c) * L_ + k];
  }
  const float fr = static_cast<float>(F);
  Engine& f0n = *P.f0n;
  Engine& dec = *P.dec;
  detail::setInputFloat(f0n, P.f_en, en_.data(), en_.size(), stage_, kWho);
  detail::setInputFloat(f0n, P.f_frames, &fr, 1, stage_, kWho);
  detail::setInputFloat(f0n, P.f_style, style + 128, 128, stage_, kWho);
  f0n.infer();
  const float* f0p = detail::outputFloat(f0n, P.f_f0, f0_, shape);
  std::vector<float> f0(f0p, f0p + static_cast<std::size_t>(2) * T);
  const float* np_ = detail::outputFloat(f0n, P.f_n, nn_, shape);
  std::vector<float> nn(np_, np_ + static_cast<std::size_t>(2) * T);
  for (std::size_t i = static_cast<std::size_t>(2 * F); i < f0.size(); ++i) f0[i] = nn[i] = 0.f;

  // the harmonic source of the pitch and its STFT, padded to 120 T + 1 frames
  const std::vector<float> src = kokoroHarmonicSource(f0.data(), 2 * F, src_w_, src_b_, cfg.seed);
  std::vector<float> spec;
  int frames = 0;
  kokoroStft(src.data(), static_cast<int>(src.size()), spec, frames);  // 120 F + 1
  const int HT = 120 * T + 1;
  har_.assign(static_cast<std::size_t>(2 * kBins) * HT, 0.f);
  for (int k = 0; k < 2 * kBins; ++k)
    std::memcpy(&har_[static_cast<std::size_t>(k) * HT], &spec[static_cast<std::size_t>(k) * frames],
                static_cast<std::size_t>(std::min(frames, HT)) * sizeof(float));
  detail::setInputFloat(dec, P.d_asr, asr_.data(), asr_.size(), stage_, kWho);
  detail::setInputFloat(dec, P.d_f0, f0.data(), f0.size(), stage_, kWho);
  detail::setInputFloat(dec, P.d_n, nn.data(), nn.size(), stage_, kWho);
  detail::setInputFloat(dec, P.d_style, style, 128, stage_, kWho);
  detail::setInputFloat(dec, P.d_har, har_.data(), har_.size(), stage_, kWho);
  detail::setInputFloat(dec, P.d_frames, &fr, 1, stage_, kWho);
  dec.infer();
  const float* xp = detail::outputFloat(dec, P.d_x, x_, shape);  // [1, 22, 120 T + 1]
  r.pcm = kokoroIstft(xp, 120 * F + 1, HT);
  return r;
}

KokoroTts::KokoroTts(KokoroFrontend frontend, KokoroAcoustic& acoustic, const std::string& tokens_json,
                     const std::string& voice)
    : fe_(std::move(frontend)), am_(acoustic), vocab_(tokens_json) {
  setVoice(voice);
}

void KokoroTts::setVoice(const std::string& voice) {
  int cols = 0;
  voice_ = detail::loadNpy2d(voice, rows_, cols, "KokoroTts");
  if (cols != 256) throw Error(-1, "RCDL KokoroTts: a voice is [rows, 256], " + voice + " is not");
}

KokoroResult KokoroTts::speak(const std::string& phonemes, const KokoroConfig& cfg) {
  int symbols = 0;
  const std::vector<int> ids = vocab_.ids(phonemes, &symbols);
  const int row = std::max(0, std::min(symbols, rows_) - 1);
  return am_.synthesize(ids.data(), static_cast<int>(ids.size()), &voice_[static_cast<std::size_t>(row) * 256], cfg);
}

KokoroTtsResult KokoroTts::synthesize(const std::string& text, const KokoroConfig& cfg) {
  KokoroTtsResult out;
  std::vector<std::string> todo = fe_.chunks(text, am_.maxTokens() - 2);
  std::reverse(todo.begin(), todo.end());
  while (!todo.empty()) {
    const std::string ph = todo.back();
    todo.pop_back();
    KokoroResult r = speak(ph, cfg);
    int frames = 0;
    for (int d : r.durations) frames += d;
    const std::u32string u = [&] {
      std::u32string t;
      for (std::uint32_t c : codepoints(ph)) t.push_back(static_cast<char32_t>(c));
      return t;
    }();
    if (frames > am_.maxFrames() && u.size() > 2) {
      // past the frames the build holds: the halves, cut at the word nearest the middle
      std::size_t mid = u.size() / 2, at = mid;
      for (std::size_t d = 0; d < mid; ++d) {
        if (u[mid + d] == U'/' || u[mid + d] == U' ' || u[mid + d] == U',') { at = mid + d + 1; break; }
        if (u[mid - d] == U'/' || u[mid - d] == U' ' || u[mid - d] == U',') { at = mid - d + 1; break; }
      }
      auto enc = [](const std::u32string& t) {
        std::string s;
        for (char32_t c : t) {
          if (c < 0x80) s += static_cast<char>(c);
          else if (c < 0x800) s += static_cast<char>(0xC0 | (c >> 6)), s += static_cast<char>(0x80 | (c & 0x3F));
          else s += static_cast<char>(0xE0 | (c >> 12)), s += static_cast<char>(0x80 | ((c >> 6) & 0x3F)),
               s += static_cast<char>(0x80 | (c & 0x3F));
        }
        return s;
      };
      todo.push_back(enc(u.substr(at)));
      todo.push_back(enc(u.substr(0, at)));
      continue;
    }
    out.truncated = out.truncated || r.truncated;
    out.pcm.insert(out.pcm.end(), r.pcm.begin(), r.pcm.end());
    ++out.chunks;
  }
  return out;
}

}  // namespace rcdl

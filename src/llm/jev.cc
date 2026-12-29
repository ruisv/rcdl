// SPDX-License-Identifier: Apache-2.0
//
// Qwen-Audio-3.1-Jev-Tiny, C++: Whisper log-mel front end, audio encoder and adaptor on the CPU
// (float32, rcdl's own sgemm/NEON kernels), the Qwen3.5 text backbone on the NPU via Model::encode
// with the audio rows standing in for <|audio_start|>..<|audio_end|>, and the three decision
// heads (choice / noul / score) read at <decide>. Request and response JSON follow the SDK's
// protocol.py / modeling_jev_decision.py.
#include "rcdl/llm/jev.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../npu/cpu_ops.h"
#include "cpu_kernels.h"
#include "json.h"
#include "json_text.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/image.h"
#include "rcdl/llm/tokenizer.h"
#include "weights.h"

namespace rcdl::llm {
namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(-1, "RCDL jev: " + what); }

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

using json::Value;

Value jstr(std::string s) {
  Value v;
  v.type = Value::kString;
  v.str = std::move(s);
  return v;
}
Value jnum(double x, bool is_int = false) {
  Value v;
  v.type = Value::kNumber;
  v.num = x;
  v.is_int = is_int;
  return v;
}
Value jobj() {
  Value v;
  v.type = Value::kObject;
  return v;
}
Value jarr() {
  Value v;
  v.type = Value::kArray;
  return v;
}

Value parse_json(const std::string& text, const std::string& what) {
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    fail(what + ": " + e.what());
  }
}

std::vector<std::pair<std::string, const Value*>> object_entries(const Value& v) {
  std::vector<std::pair<std::string, const Value*>> out;
  for (const auto& kv : v.obj) {
    bool found = false;
    for (auto& e : out) {
      if (e.first == kv.first) {
        e.second = &kv.second;
        found = true;
        break;
      }
    }
    if (!found) out.emplace_back(kv.first, &kv.second);
  }
  return out;
}

bool values_equal(const Value& a, const Value& b) {
  if (a.type != b.type) return false;
  switch (a.type) {
    case Value::kNull: return true;
    case Value::kBool: return a.b == b.b;
    case Value::kNumber: return a.num == b.num;
    case Value::kString: return a.str == b.str;
    case Value::kArray: {
      if (a.arr.size() != b.arr.size()) return false;
      for (size_t i = 0; i < a.arr.size(); ++i)
        if (!values_equal(a.arr[i], b.arr[i])) return false;
      return true;
    }
    case Value::kObject: {
      const auto ea = object_entries(a), eb = object_entries(b);
      if (ea.size() != eb.size()) return false;
      for (const auto& kv : ea) {
        const Value* other = b.find(kv.first);
        if (!other || !values_equal(*kv.second, *other)) return false;
      }
      return true;
    }
  }
  return false;
}

bool ordered_entries_equal(const Value& a, const Value& b) {
  if (a.type != Value::kObject || b.type != Value::kObject) return values_equal(a, b);
  const auto ea = object_entries(a), eb = object_entries(b);
  if (ea.size() != eb.size()) return false;
  for (size_t i = 0; i < ea.size(); ++i)
    if (ea[i].first != eb[i].first || !values_equal(*ea[i].second, *eb[i].second)) return false;
  return true;
}

bool nonempty_trimmed(const std::string& s) { return !json_text::strip(s).empty(); }

std::string join_keys(const std::vector<std::string>& keys) {
  std::string o;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i) o += ", ";
    o += keys[i];
  }
  return o;
}

std::string expand_path(const std::string& p, const std::string& base_dir) {
  std::string s = p;
  if (!s.empty() && s[0] == '~' && (s.size() == 1 || s[1] == '/')) {
    const char* home = std::getenv("HOME");
    if (home) s = std::string(home) + s.substr(1);
  }
  if (!s.empty() && s[0] == '/') return s;
  if (base_dir.empty()) return s;
  return base_dir + "/" + s;
}

bool regular_nonempty(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  return S_ISREG(st.st_mode) && st.st_size > 0;
}

// ── audio decoding: FFmpeg to mono 16 kHz float32 ─────────────────────────────────────

uint16_t le16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

std::optional<size_t> wav_samples(const uint8_t* d, size_t n) {
  if (n < 12 || std::memcmp(d, "RIFF", 4) != 0 || std::memcmp(d + 8, "WAVE", 4) != 0) return std::nullopt;
  size_t pos = 12;
  uint32_t channels = 0, rate = 0, bits = 0;
  uint64_t data_bytes = 0;
  bool fmt = false, data = false;
  while (pos + 8 <= n) {
    const uint8_t* id = d + pos;
    const uint32_t sz = le32(d + pos + 4);
    const size_t body = pos + 8;
    if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16 && body + 16 <= n) {
      const auto format = le16(d + body);
      // Compressed audio does not have a constant number of bytes per sample.
      if (format != 1 && format != 3 && format != 0xfffe) return std::nullopt;
      channels = le16(d + body + 2);
      rate = le32(d + body + 4);
      bits = le16(d + body + 14);
      fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0) {
      data_bytes = sz;
      data = true;
    }
    const size_t next = body + size_t(sz) + (sz & 1u);
    if (next <= pos) break;
    pos = next;
  }
  if (!fmt || !data || channels == 0 || rate == 0 || bits == 0 || (bits % 8) != 0) return std::nullopt;
  const uint64_t block = uint64_t(channels) * uint64_t(bits / 8);
  if (block == 0) return std::nullopt;
  // Do not round a whole hop down by converting via fractional seconds.
  return size_t((data_bytes / block) * 16000 / rate);
}

std::vector<float> run_ffmpeg(const std::string& input, const std::vector<uint8_t>* bytes,
                              std::optional<size_t> keep, size_t max_samples) {
  std::string path = input;
  struct Temporary {
    std::string path;
    ~Temporary() { if (!path.empty()) ::unlink(path.c_str()); }
  } tmp;
  if (bytes) {
    char tmpl[] = "/tmp/rcdl-jev-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) fail("cannot create a temporary audio file");
    tmp.path = tmpl;
    size_t off = 0;
    while (off < bytes->size()) {
      const ssize_t w = ::write(fd, bytes->data() + off, bytes->size() - off);
      if (w <= 0) {
        if (w < 0 && errno == EINTR) continue;
        ::close(fd);
        fail("cannot write a temporary audio file");
      }
      off += size_t(w);
    }
    ::close(fd);
    path = tmp.path;
  }
  // Paths and inline data are both local files. Only the output is a pipe.
  // Apply the whitelist to the input, including URLs a demuxer may discover.
  std::vector<std::string> args = {"ffmpeg", "-nostdin", "-threads", "1", "-protocol_whitelist", "file",
                                   "-i", "file:" + path, "-map", "0:a:0", "-f", "f32le",
                                   "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"};
  // The model can own worker threads. Allocate before fork, never in the child.
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  int pipefd[2];
  if (::pipe(pipefd) != 0) fail("cannot make a pipe for FFmpeg");
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    fail("cannot start FFmpeg");
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    if (pipefd[1] != STDOUT_FILENO) {
      if (::dup2(pipefd[1], STDOUT_FILENO) < 0) ::_exit(126);
      ::close(pipefd[1]);
    }
    const int dn = ::open("/dev/null", O_RDWR);
    if (dn >= 0) {
      ::dup2(dn, STDIN_FILENO);
      ::dup2(dn, STDERR_FILENO);
      if (dn > STDERR_FILENO) ::close(dn);
    }
    ::execvp("ffmpeg", argv.data());
    ::execv("/usr/bin/ffmpeg", argv.data());
    ::_exit(127);
  }
  ::close(pipefd[1]);
  std::vector<uint8_t> raw;
  uint8_t buf[65536];
  bool too_long = false, read_error = false;
  for (;;) {
    const ssize_t r = ::read(pipefd[0], buf, sizeof buf);
    if (r > 0) {
      if (size_t(r) > max_samples * sizeof(float) - raw.size()) {
        too_long = true;
        break;
      }
      raw.insert(raw.end(), buf, buf + r);
      continue;
    }
    if (r == 0) break;
    if (errno == EINTR) continue;
    read_error = true;
    break;
  }
  ::close(pipefd[0]);
  int status = 0;
  pid_t w = 0;
  do {
    w = ::waitpid(pid, &status, 0);
  } while (w < 0 && errno == EINTR);
  if (too_long) fail("Audio exceeds the model context");
  if (read_error || raw.size() % sizeof(float) != 0 || w < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
    fail("Audio decoding failed; check the audio file and FFmpeg installation");
  const size_t samples = raw.size() / sizeof(float);
  std::vector<float> out(samples);
  if (samples) std::memcpy(out.data(), raw.data(), samples * sizeof(float));
  if (keep && out.size() > *keep) out.resize(*keep);
  for (float sample : out)
    if (!std::isfinite(sample)) fail("non-finite decoded audio sample");
  if (out.empty()) fail("FFmpeg did not decode any audio samples");
  return out;
}

std::vector<float> decode_audio(const std::string& path, const std::vector<uint8_t>* bytes, size_t max_samples) {
  if (bytes) {
    if (bytes->empty()) fail("audio asset is empty");
    return run_ffmpeg("", bytes, wav_samples(bytes->data(), bytes->size()), max_samples);
  }
  if (path.find('\0') != std::string::npos || path.find("://") != std::string::npos)
    fail("Audio must be a local file path");
  if (!regular_nonempty(path)) fail("Local audio file is missing or empty: " + path);
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open audio file " + path);
  // Read the common RIFF header without making a second copy of the recording.
  uint8_t head[65536];
  f.read(reinterpret_cast<char*>(head), sizeof head);
  return run_ffmpeg(path, nullptr, wav_samples(head, size_t(f.gcount())), max_samples);
}

// ── audio model: Whisper mel, conv downsampling, Qwen3 blocks, adaptor, heads ──────────

struct AudioNet {
  int mel_bins = 0, n_fft = 0, hop = 0;
  int conv_dim = 0, encoder_dim = 0, heads = 0, kv_heads = 0, head_dim = 0;
  int n_layers = 0, intermediate = 0, block_size = 0, downsample = 0, ffn = 0;
  int window = 0, hidden = 0;
  float eps = 1e-6f;
  double rope_theta = 1e6;
  const float* mel_filters = nullptr;
  const float *conv1w = nullptr, *conv1b = nullptr, *conv2w = nullptr, *conv2b = nullptr, *norm = nullptr;
  struct LayerW {
    const float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *qw = nullptr, *kw = nullptr, *vw = nullptr, *ow = nullptr;
    const float *gate = nullptr, *up = nullptr, *down = nullptr;
  };
  std::vector<LayerW> layers;
  const float *l1w = nullptr, *l1b = nullptr, *l2w = nullptr, *l2b = nullptr;
  const float *choice_w = nullptr, *choice_b = nullptr;
  const float *noul_w = nullptr, *noul_b = nullptr;
  const float *score_w = nullptr, *score_b = nullptr;

  static void linear(const float* x, int M, int K, int N, const float* W, const float* bias, float* y) {
    rcdl::npu::cpu::sgemm(M, N, K, x, K, W, N, y, N, false);
    if (bias)
      for (int t = 0; t < M; ++t) {
        float* row = y + size_t(t) * size_t(N);
        for (int j = 0; j < N; ++j) row[j] += bias[j];
      }
  }

  static float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }
  static float silu(float x) { return x / (1.0f + std::exp(-x)); }

  void rms_rows(const float* x, int M, int K, const float* g, float* y) const {
    for (int t = 0; t < M; ++t) rcdl::llm::cpu::rmsnorm(x + size_t(t) * size_t(K), g, y + size_t(t) * size_t(K), K, eps);
  }

  std::vector<float> features(const std::vector<float>& pcm) const {
    const int T = int(pcm.size()) / hop;
    if (int(pcm.size()) <= n_fft / 2 || T <= 0) fail("audio is too short (more than 200 samples at 16 kHz are needed)");
    const int bins = n_fft / 2 + 1;
    const int src_n = int(pcm.size());
    // Every frame's windowed samples for one STFT; the real DFT in double keeps rounding out of
    // the log-mel features (torch.stft's pocketfft is within ~1e-5 of it).
    std::vector<double> ct(size_t(bins) * size_t(n_fft)), st(size_t(bins) * size_t(n_fft));
    for (int k = 0; k < bins; ++k)
      for (int n = 0; n < n_fft; ++n) {
        const double ang = 2.0 * M_PI * double(k) * double(n) / double(n_fft);
        ct[size_t(k) * n_fft + n] = std::cos(ang);
        st[size_t(k) * n_fft + n] = std::sin(ang);
      }
    std::vector<double> win(n_fft);
    for (int n = 0; n < n_fft; ++n) win[n] = 0.5 - 0.5 * std::cos(2.0 * M_PI * double(n) / double(n_fft));
    std::vector<float> out(size_t(T) * size_t(mel_bins));
    auto reflect = [&](int i) {
      if (i < 0) i = -i;
      if (i >= src_n) i = 2 * (src_n - 1) - i;
      if (i < 0) i = 0;
      if (i >= src_n) i = src_n - 1;
      return i;
    };
    rcdl::npu::cpu::parallelFor(T, [&](int64_t b, int64_t e) {
      std::vector<double> frame(static_cast<size_t>(n_fft)), power(static_cast<size_t>(bins));
      for (int t = int(b); t < int(e); ++t) {
        const int base = t * hop - n_fft / 2;
        for (int n = 0; n < n_fft; ++n) frame[n] = double(pcm[size_t(reflect(base + n))]) * win[n];
        for (int k = 0; k < bins; ++k) {
          const double* cp = &ct[size_t(k) * n_fft];
          const double* sp = &st[size_t(k) * n_fft];
          double re = 0.0, im = 0.0;
          for (int n = 0; n < n_fft; ++n) {
            re += frame[n] * cp[n];
            im += frame[n] * sp[n];
          }
          power[k] = re * re + im * im;
        }
        float* o = out.data() + size_t(t) * size_t(mel_bins);
        for (int m = 0; m < mel_bins; ++m) {
          const float* mf = mel_filters + size_t(m) * size_t(bins);
          double acc = 0.0;
          for (int k = 0; k < bins; ++k) acc += double(mf[k]) * power[k];
          if (acc < 1e-10) acc = 1e-10;
          o[m] = float(std::log10(acc));
        }
      }
    }, 2);
    float mx = out[0];
    for (const float v : out) mx = std::max(mx, v);
    const float floor_v = mx - 8.0f;
    for (float& v : out) v = (std::max(v, floor_v) + 4.0f) / 4.0f;
    return out;
  }

  std::vector<float> encode_window(const float* feats, int frames) const {
    const int M = mel_bins, C = conv_dim, E = encoder_dim;
    const int qd = heads * head_dim, kd = kv_heads * head_dim;
    // conv1: stride 2, kernel 3, padding 1
    const int L1 = (frames + 1) / 2;
    std::vector<float> col1(size_t(L1) * size_t(M * 3), 0.0f);
    for (int t = 0; t < L1; ++t) {
      float* row = col1.data() + size_t(t) * size_t(M * 3);
      for (int k = 0; k < 3; ++k) {
        const int idx = 2 * t - 1 + k;
        if (idx < 0 || idx >= frames) continue;
        const float* xr = feats + size_t(idx) * size_t(M);
        for (int c = 0; c < M; ++c) row[size_t(c) * 3 + k] = xr[c];
      }
    }
    std::vector<float> y1(size_t(L1) * size_t(C));
    linear(col1.data(), L1, M * 3, C, conv1w, conv1b, y1.data());
    for (float& v : y1) v = gelu(v);
    // conv2
    const int L2 = (L1 + 1) / 2;
    std::vector<float> col2(size_t(L2) * size_t(C * 3), 0.0f);
    for (int t = 0; t < L2; ++t) {
      float* row = col2.data() + size_t(t) * size_t(C * 3);
      for (int k = 0; k < 3; ++k) {
        const int idx = 2 * t - 1 + k;
        if (idx < 0 || idx >= L1) continue;
        const float* xr = y1.data() + size_t(idx) * size_t(C);
        for (int c = 0; c < C; ++c) row[size_t(c) * 3 + k] = xr[c];
      }
    }
    const int T = L2;
    std::vector<float> x(size_t(T) * size_t(E));
    linear(col2.data(), T, C * 3, E, conv2w, conv2b, x.data());
    for (float& v : x) v = gelu(v);

    // RoPE cos/sin shared by every layer ([T][head_dim / 2]).
    const int half = head_dim / 2;
    std::vector<float> cosv(size_t(T) * size_t(half)), sinv(size_t(T) * size_t(half));
    for (int j = 0; j < half; ++j) {
      const float inv = 1.0f / std::pow(float(rope_theta), float(2 * j) / float(head_dim));
      for (int t = 0; t < T; ++t) {
        const float ang = float(t) * inv;
        cosv[size_t(t) * half + j] = std::cos(ang);
        sinv[size_t(t) * half + j] = std::sin(ang);
      }
    }
    auto apply_rope = [&](std::vector<float>& v, int nheads) {
      for (int t = 0; t < T; ++t)
        for (int h = 0; h < nheads; ++h) {
          float* p = v.data() + (size_t(t) * size_t(nheads) + size_t(h)) * size_t(head_dim);
          const float* cp = cosv.data() + size_t(t) * size_t(half);
          const float* sp = sinv.data() + size_t(t) * size_t(half);
          for (int j = 0; j < half; ++j) {
            const float a = p[j], b = p[size_t(j) + half];
            p[j] = a * cp[j] - b * sp[j];
            p[size_t(j) + half] = b * cp[j] + a * sp[j];
          }
        }
    };
    const int n_rep = heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));

    std::vector<float> xn(size_t(T) * size_t(E));
    for (int li = 0; li < n_layers; ++li) {
      const LayerW& L = layers[size_t(li)];
      rms_rows(x.data(), T, E, L.in_norm, xn.data());
      std::vector<float> q(size_t(T) * size_t(qd)), k(size_t(T) * size_t(kd)), v(size_t(T) * size_t(kd));
      linear(xn.data(), T, E, qd, L.qw, nullptr, q.data());
      linear(xn.data(), T, E, kd, L.kw, nullptr, k.data());
      linear(xn.data(), T, E, kd, L.vw, nullptr, v.data());
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h)
          rcdl::llm::cpu::rmsnorm(q.data() + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim), L.q_norm,
                                  q.data() + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim), head_dim, eps);
        for (int h = 0; h < kv_heads; ++h)
          rcdl::llm::cpu::rmsnorm(k.data() + (size_t(t) * size_t(kv_heads) + size_t(h)) * size_t(head_dim),
                                  L.k_norm,
                                  k.data() + (size_t(t) * size_t(kv_heads) + size_t(h)) * size_t(head_dim),
                                  head_dim, eps);
      }
      apply_rope(q, heads);
      apply_rope(k, kv_heads);

      std::vector<float> mix(size_t(T) * size_t(qd));
      rcdl::npu::cpu::parallelFor(int64_t(T) * heads, [&](int64_t b, int64_t e) {
        for (int64_t task = b; task < e; ++task) {
          const int t = int(task / heads), h = int(task % heads);
          const int kvh = h / n_rep;
          const int end = std::min(T, (t / block_size + 1) * block_size);
          const float* qp = q.data() + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim);
          std::vector<float> scores(static_cast<size_t>(end));
          double mx = -std::numeric_limits<double>::infinity();
          for (int j = 0; j < end; ++j) {
            const float* kp = k.data() + (size_t(j) * size_t(kv_heads) + size_t(kvh)) * size_t(head_dim);
            double acc = 0.0;
            for (int d = 0; d < head_dim; ++d) acc += double(qp[d]) * double(kp[d]);
            const double s = acc * scale;
            scores[j] = float(s);
            if (s > mx) mx = s;
          }
          double sum = 0.0;
          std::vector<double> w(static_cast<size_t>(end));
          for (int j = 0; j < end; ++j) {
            w[j] = std::exp(double(scores[j]) - mx);
            sum += w[j];
          }
          float* outp = mix.data() + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim);
          std::fill(outp, outp + head_dim, 0.0f);
          for (int j = 0; j < end; ++j) {
            const double wj = w[j] / sum;
            const float* vp = v.data() + (size_t(j) * size_t(kv_heads) + size_t(kvh)) * size_t(head_dim);
            for (int d = 0; d < head_dim; ++d) outp[d] += float(wj * double(vp[d]));
          }
        }
      }, 1);

      std::vector<float> o(size_t(T) * size_t(E));
      linear(mix.data(), T, qd, E, L.ow, nullptr, o.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

      rms_rows(x.data(), T, E, L.post_norm, xn.data());
      std::vector<float> gate(size_t(T) * size_t(intermediate)), up(size_t(T) * size_t(intermediate));
      linear(xn.data(), T, E, intermediate, L.gate, nullptr, gate.data());
      linear(xn.data(), T, E, intermediate, L.up, nullptr, up.data());
      for (size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
      std::vector<float> down(size_t(T) * size_t(E));
      linear(gate.data(), T, intermediate, E, L.down, nullptr, down.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }
    std::vector<float> xf(size_t(T) * size_t(E));
    rms_rows(x.data(), T, E, norm, xf.data());
    const int chunks = (T + downsample - 1) / downsample;
    std::vector<float> flat(size_t(chunks) * size_t(downsample) * size_t(E), 0.0f);
    std::copy(xf.begin(), xf.end(), flat.begin());
    std::vector<float> a(size_t(chunks) * size_t(ffn));
    linear(flat.data(), chunks, downsample * E, ffn, l1w, l1b, a.data());
    for (float& v : a) v = v > 0.0f ? v : 0.0f;
    std::vector<float> out(size_t(chunks) * size_t(hidden));
    linear(a.data(), chunks, ffn, hidden, l2w, l2b, out.data());
    return out;
  }

  std::vector<float> embed(const std::vector<float>& pcm) const {
    const std::vector<float> feats = features(pcm);
    const int frames = int(feats.size() / size_t(mel_bins));
    std::vector<float> rows;
    for (int start = 0; start < frames; start += window) {
      const int n = std::min(window, frames - start);
      const std::vector<float> chunk = encode_window(feats.data() + size_t(start) * size_t(mel_bins), n);
      rows.insert(rows.end(), chunk.begin(), chunk.end());
    }
    return rows;
  }
};

// ── JSON values for the requests (validation and normalization) ────────────────────────

Value default_noul_criteria() {
  Value v = jobj();
  v.obj.emplace_back("true", jstr("The proposition in the question is true."));
  v.obj.emplace_back("false", jstr("The proposition in the question is false."));
  return v;
}

bool is_noul_numeric(const Value& v) {
  return v.type == Value::kArray && v.arr.size() == 2 && v.arr[0].type == Value::kNumber &&
         v.arr[1].type == Value::kNumber && v.arr[0].num == 0.0 && v.arr[1].num == 1.0;
}

Value normalize_choice(const Value& v) {
  std::vector<std::pair<std::string, Value>> pairs;
  if (v.type == Value::kArray) {
    if (v.arr.empty()) fail("Choice criteria must contain 2–64 options");
    const bool strings = v.arr[0].type == Value::kString;
    for (const Value& el : v.arr) {
      if (strings) {
        if (el.type != Value::kString)
          fail("Choice arrays must contain names or records with name and description");
        pairs.emplace_back(el.str, jstr(el.str));
      } else {
        if (el.type != Value::kObject)
          fail("Choice arrays must contain names or records with name and description");
        const auto keys = object_entries(el);
        if (keys.size() != 2 || !el.find("name") || !el.find("description"))
          fail("Choice arrays must contain names or records with name and description");
        const Value& name = *el.find("name");
        if (name.type != Value::kString) fail("Choice arrays must contain names or records with name and description");
        pairs.emplace_back(name.str, *el.find("description"));
      }
    }
    std::unordered_set<std::string> seen;
    for (const auto& p : pairs)
      if (!seen.insert(p.first).second) fail("Choice option names must be distinct");
  } else if (v.type == Value::kObject) {
    for (const auto& kv : object_entries(v)) pairs.emplace_back(kv.first, *kv.second);
  } else {
    fail("Choice criteria must contain 2–64 options");
  }
  if (pairs.size() < 2 || pairs.size() > 64) fail("Choice criteria must contain 2–64 options");
  Value out = jobj();
  for (const auto& p : pairs) {
    if (!nonempty_trimmed(p.first))
      fail("Choice criteria must map nonempty option names to descriptions or null");
    const Value& d = p.second;
    if (d.type != Value::kNull && !(d.type == Value::kString && nonempty_trimmed(d.str)))
      fail("Choice criteria must map nonempty option names to descriptions or null");
    out.obj.emplace_back(p.first, d);
  }
  return out;
}

Value normalize_choice_pipeline(const Value& v) {
  if (v.type != Value::kObject) fail("Choice criteria must be an object");
  return normalize_choice(v);
}

Value normalize_noul(const Value& v) {
  if (v.type != Value::kObject) fail("Noul criteria must be [0,1] or a true/false description object");
  const auto entries = object_entries(v);
  if (entries.size() != 2) fail("Noul criteria must be a true/false description object");
  bool have_t = false, have_f = false;
  Value out = jobj();
  for (const auto& kv : entries) {
    if (kv.first == "true") have_t = true;
    else if (kv.first == "false") have_f = true;
    else fail("Noul criteria must be a true/false description object");
    if (kv.second->type != Value::kString || !nonempty_trimmed(kv.second->str))
      fail("Noul criteria must map nonempty option names to descriptions or null");
    out.obj.emplace_back(kv.first, *kv.second);
  }
  if (!have_t || !have_f) fail("Noul criteria must be a true/false description object");
  return out;
}

Value normalize_score(const Value& v) {
  if (v.type != Value::kArray || v.arr.size() < 2 || v.arr.size() > 10)
    fail("Score criteria must contain 2–10 ordered level descriptions");
  Value out = jarr();
  std::unordered_set<std::string> seen;
  for (const Value& el : v.arr) {
    if (el.type != Value::kString || !nonempty_trimmed(el.str))
      fail("Score levels must be distinct nonempty strings, ordered low to high");
    if (!seen.insert(el.str).second) fail("Score levels must be distinct nonempty strings, ordered low to high");
    out.arr.push_back(el);
  }
  return out;
}

}  // namespace

struct JevDecider::Impl {
  std::string dir, model_name, system_prompt;
  int hidden = 0;
  int choice_rows = 0, score_rows = 0;
  std::string decision_token, audio_start_token, audio_end_token, streaming_token = "<decide_streaming>";
  int decision_id = -1, audio_start_id = -1, audio_end_id = -1;
  std::vector<int> user_prefix_ids;
  mutable Model model_;
  Tokenizer tok_;
  std::unique_ptr<WeightFile> weights_;
  AudioNet net_;

  Impl(std::unique_ptr<Model> model, Tokenizer tok, std::unique_ptr<WeightFile> wf)
      : model_(std::move(*model)), tok_(std::move(tok)), weights_(std::move(wf)) {}

  // ── request helpers ──
  using Attachments = std::vector<std::vector<float>>;

  void add_audio(Attachments& audios, const std::string& path, const std::vector<uint8_t>* bytes = nullptr) const {
    // Even without the prompt, each clip needs two boundary tokens and at least
    // one row per four convolution steps times the adaptor downsample rate.
    int remaining = std::min(2048, model_.info().max_context) - 2;
    for (const auto& a : audios) remaining -= 2 + int(a.size() / size_t(hidden));
    if (remaining <= 0) fail("Audio exceeds the model context");
    const int64_t step = int64_t(net_.downsample) * 4;
    const auto samples = (remaining * step + 1) * net_.hop - 1;
    const auto limit = size_t(std::min<int64_t>(samples, std::numeric_limits<int>::max() / 2));
    const std::vector<float> pcm = decode_audio(path, bytes, limit);
    // Every window pads its own final group. Check before the STFT and attention.
    const int64_t frames = pcm.size() / size_t(net_.hop);
    const auto count = [step](int64_t n) { return (n + step - 1) / step; };
    const auto rows = frames / net_.window * count(net_.window) + count(frames % net_.window);
    if (rows > remaining) fail("Audio exceeds the model context");
    auto result = net_.embed(pcm);
    if (result.empty() || result.size() != size_t(rows) * size_t(hidden))
      fail("the audio encoder returned invalid rows");
    for (float x : result)
      if (!std::isfinite(x)) fail("non-finite audio embedding");
    audios.push_back(std::move(result));
  }

  void check_head(const std::string& kind, int count) const {
    if ((kind == "choice" && count > choice_rows) || (kind == "score" && count > score_rows))
      fail("question has too many options for the model's decision head");
  }

  std::vector<int32_t> build_prompt(const Value& payload, const std::vector<std::vector<float>>& audios,
                                    std::vector<float>* rows_out) const {
    const std::string text = json_text::dumpJson(payload, true);
    const std::string reserved = streaming_token.empty() ? std::string("<decide_streaming>") : streaming_token;
    if (text.find(decision_token) != std::string::npos || text.find(reserved) != std::string::npos)
      fail("Request text cannot contain reserved decision tokens");
    const std::string system = system_prompt + "\n\n" + text;
    const std::vector<int> prefix = tok_.encode("<|im_start|>system\n" + system + "<|im_end|>\n");
    std::vector<int32_t> ids(prefix.begin(), prefix.end());
    ids.insert(ids.end(), user_prefix_ids.begin(), user_prefix_ids.end());
    rows_out->clear();
    for (const auto& rows : audios) {
      if (rows.empty() || rows.size() % size_t(hidden) != 0) fail("audio rows do not match the language model's width");
      const int count = int(rows.size() / size_t(hidden));
      ids.push_back(audio_start_id);
      for (int i = 0; i < count; ++i) ids.push_back(-1);
      rows_out->insert(rows_out->end(), rows.begin(), rows.end());
      ids.push_back(audio_end_id);
    }
    ids.push_back(decision_id);
    if (ids.size() > 2048)
      fail("The question and audio exceed the 2,048-token context");
    return ids;
  }

  std::vector<double> predict(const std::vector<int32_t>& ids, const std::vector<float>& rows,
                              const std::string& kind, int count) const {
    if (ids.empty()) fail("empty prompt");
    if (ids.size() > 2048) fail("The question and audio exceed the 2,048-token context");
    if (int(ids.size()) > model_.info().max_context)
      fail("prompt is longer than the model context");
    int neg = 0;
    for (int32_t id : ids)
      if (id < 0) ++neg;
    if (rows.size() != size_t(neg) * size_t(hidden))
      fail("audio rows do not match the number of audio placeholders");
    std::vector<float> hidden_vec(static_cast<size_t>(hidden));
    const int32_t want = int32_t(ids.size() - 1);
    model_.encode(ids.data(), int(ids.size()), rows.empty() ? nullptr : rows.data(), -1, nullptr, &want, 1,
                  hidden_vec.data());
    if (kind == "noul") {
      double acc = double(net_.noul_b[0]);
      for (int k = 0; k < hidden; ++k) acc += double(hidden_vec[size_t(k)]) * double(net_.noul_w[size_t(k)]);
      if (!std::isfinite(acc)) fail("non-finite noul logit");
      const double p = 1.0 / (1.0 + std::exp(-acc));
      return {p};
    }
    const bool is_choice = kind == "choice";
    const float* w = is_choice ? net_.choice_w : net_.score_w;
    const float* b = is_choice ? net_.choice_b : net_.score_b;
    const int stride = is_choice ? choice_rows : score_rows;
    if (count < 1 || count > stride) fail("question has too many options");
    std::vector<double> logits(static_cast<size_t>(count));
    for (int r = 0; r < count; ++r) {
      double acc = b ? double(b[r]) : 0.0;
      for (int k = 0; k < hidden; ++k) acc += double(hidden_vec[size_t(k)]) * double(w[size_t(k) * size_t(stride) + size_t(r)]);
      if (!std::isfinite(acc)) fail("non-finite decision logit");
      logits[size_t(r)] = acc;
    }
    double mx = logits[0];
    for (double v : logits) mx = std::max(mx, v);
    std::vector<double> p(static_cast<size_t>(count));
    double sum = 0.0;
    for (int r = 0; r < count; ++r) {
      p[size_t(r)] = std::exp(logits[size_t(r)] - mx);
      sum += p[size_t(r)];
    }
    for (double& v : p) v /= sum;
    return p;
  }

  static Value make_choice_answer(const std::vector<std::string>& names, const std::vector<double>& p) {
    size_t best = 0;
    for (size_t i = 1; i < p.size(); ++i)
      if (p[i] > p[best]) best = i;
    Value ans = jobj();
    ans.obj.emplace_back("type", jstr("choice"));
    ans.obj.emplace_back("choice", jstr(names[best]));
    Value probs = jobj();
    for (size_t i = 0; i < names.size(); ++i) probs.obj.emplace_back(names[i], jnum(p[i]));
    ans.obj.emplace_back("probabilities", std::move(probs));
    return ans;
  }

  static Value make_score_answer(const std::vector<std::string>& levels, const std::vector<double>& p,
                                 const Value* score_values) {
    double score = 0.0;
    size_t best = 0;
    for (size_t i = 0; i < p.size(); ++i) {
      score += double(i) * p[i];
      if (p[i] > p[best]) best = i;
    }
    Value ans = jobj();
    ans.obj.emplace_back("type", jstr("score"));
    ans.obj.emplace_back("score", jnum(score));
    Value legend = jobj(), probs = jobj();
    for (size_t i = 0; i < levels.size(); ++i) {
      legend.obj.emplace_back(std::to_string(i), jstr(levels[i]));
      probs.obj.emplace_back(std::to_string(i), jnum(p[i]));
    }
    ans.obj.emplace_back("legend", std::move(legend));
    ans.obj.emplace_back("probabilities", std::move(probs));
    if (score_values) {
      double mapped = 0.0;
      for (size_t i = 0; i < p.size(); ++i) mapped += score_values->arr[i].num * p[i];
      if (!std::isfinite(mapped)) fail("non-finite mapped score");
      ans.obj.emplace_back("mapped_score", jnum(mapped));
      Value mapping = jobj();
      Value values = jobj();
      for (size_t i = 0; i < p.size(); ++i) values.obj.emplace_back(std::to_string(i), score_values->arr[i]);
      mapping.obj.emplace_back("values", std::move(values));
      mapping.obj.emplace_back("formula", jstr("mapped_score = sum(probabilities[i] * values[i])"));
      ans.obj.emplace_back("score_mapping", std::move(mapping));
    }
    return ans;
  }

  std::string decide_simple(const Value& req, const std::string& base_dir) {
    static const std::unordered_set<std::string> allowed = {
        "task", "type", "question", "instructions", "criteria", "range", "audio", "audio_roles", "question_id",
        "score_values", "streaming", "pad_final_chunk"};
    std::vector<std::string> extra;
    for (const auto& kv : req.obj)
      if (!allowed.count(kv.first)) extra.push_back(kv.first);
    if (!extra.empty()) fail("Unknown request fields: " + join_keys(extra));
    const Value* tv = req.find("task");
    const Value* tyv = req.find("type");
    if (tv && tyv && !values_equal(*tv, *tyv)) fail("Conflicting 'task' and 'type'");
    const Value* taskv = tv ? tv : tyv;
    if (!taskv || taskv->type != Value::kString ||
        (taskv->str != "choice" && taskv->str != "noul" && taskv->str != "score"))
      fail("Task must be choice, noul, or score");
    const std::string task = taskv->str;

    const Value* qv = req.find("question");
    const Value* iv = req.find("instructions");
    if (qv && iv && !values_equal(*qv, *iv)) fail("Conflicting 'question' and 'instructions'");
    const Value* questionv = qv ? qv : iv;
    if (!questionv || questionv->type != Value::kString || !nonempty_trimmed(questionv->str))
      fail("Question must be nonempty");
    const std::string question = questionv->str;

    std::string qid = "q1";
    if (const Value* qidv = req.find("question_id")) {
      if (qidv->type != Value::kString || !nonempty_trimmed(qidv->str))
        fail("Question ID must be nonempty");
      qid = qidv->str;
    }

    const Value* c1 = req.find("criteria");
    const Value* c2 = req.find("range");
    Value prompt_criteria;
    std::vector<std::string> option_names, score_levels;
    int count = 1;
    if (task == "choice") {
      if (c1 && c2) {
        Value a = normalize_choice(*c1), b = normalize_choice(*c2);
        if (!ordered_entries_equal(a, b)) fail("Conflicting 'criteria' and 'range'");
        prompt_criteria = std::move(a);
      } else if (c1 || c2) {
        prompt_criteria = normalize_choice(c1 ? *c1 : *c2);
      } else {
        fail("Choice criteria must contain 2–64 options");
      }
      for (const auto& kv : prompt_criteria.obj) option_names.push_back(kv.first);
      count = int(option_names.size());
    } else if (task == "noul") {
      if (c1 && c2 && !values_equal(*c1, *c2)) fail("Conflicting 'criteria' and 'range'");
      const Value* c = c1 ? c1 : c2;
      if (!c || is_noul_numeric(*c)) {
        prompt_criteria = default_noul_criteria();
      } else {
        prompt_criteria = normalize_noul(*c);
      }
      count = 1;
    } else {  // score
      if (c1 && c2 && !values_equal(*c1, *c2)) fail("Conflicting 'criteria' and 'range'");
      const Value* c = c1 ? c1 : c2;
      if (!c) fail("Score criteria must contain 2–10 ordered level descriptions");
      prompt_criteria = normalize_score(*c);
      for (size_t i = 0; i < prompt_criteria.arr.size(); ++i) {
        score_levels.push_back(prompt_criteria.arr[i].str);
        option_names.push_back(std::to_string(i));
      }
      count = int(score_levels.size());
    }

    check_head(task, count);
    // audio paths and roles
    const Value* av = req.find("audio");
    std::vector<std::string> audio_paths;
    if (av) {
      if (av->type == Value::kString) {
        audio_paths.push_back(av->str);
      } else if (av->type == Value::kArray) {
        for (const Value& el : av->arr) {
          if (el.type != Value::kString) fail("Audio path must be nonempty");
          audio_paths.push_back(el.str);
        }
      } else {
        fail("audio must be a local file path or a list of 1–2 local file paths");
      }
    } else {
      fail("audio must be a local file path or a list of 1–2 local file paths");
    }
    if (audio_paths.empty() || audio_paths.size() > 2)
      fail("audio must be a local file path or a list of 1–2 local file paths");
    for (const std::string& p : audio_paths) {
      if (!nonempty_trimmed(p)) fail("Audio path must be nonempty");
      if (p.find("://") != std::string::npos) fail("Audio must be a local file path");
    }
    std::vector<std::string> roles(audio_paths.size(), "input");
    if (const Value* rv = req.find("audio_roles"); rv && rv->type != Value::kNull) {
      if (rv->type != Value::kArray) fail("audio_roles must be a list");
      if (rv->arr.size() != audio_paths.size()) fail("Audio roles must match the attachment count");
      for (size_t i = 0; i < rv->arr.size(); ++i) {
        const Value& r = rv->arr[i];
        if (r.type != Value::kString || (r.str != "input" && r.str != "reference" && r.str != "comparison"))
          fail("Audio roles must match the attachment count");
        roles[i] = r.str;
      }
    }

    // score_values
    Value score_values;
    const Value* sv = nullptr;
    if (const Value* v = req.find("score_values")) {
      if (task != "score" || v->type != Value::kArray || v->arr.size() != size_t(count))
        fail("score_values requires one numerical value per Score level");
      Value out = jarr();
      double prev = -std::numeric_limits<double>::infinity();
      for (const Value& el : v->arr) {
        if (el.type != Value::kNumber || !std::isfinite(el.num) || el.num <= prev)
          fail("score_values must be finite numbers in strictly increasing order");
        prev = el.num;
        out.arr.push_back(el);
      }
      score_values = std::move(out);
      sv = &score_values;
    }

    if (const Value* st = req.find("streaming")) {
      if (st->type != Value::kBool) fail("streaming must be a boolean");
      if (st->b) fail("streaming is not supported by rcdl-cli --decide; send a non-streaming request");
    }
    if (const Value* pad = req.find("pad_final_chunk")) {
      if (pad->type != Value::kBool || (pad->b && !req.find("streaming")))
        fail("pad_final_chunk must be a boolean and requires streaming");
      if (pad->b) fail("pad_final_chunk must be a boolean and requires streaming");
    }

    Attachments per_audio;
    for (const auto& p : audio_paths) add_audio(per_audio, expand_path(p, base_dir));

    Value state = jobj(), audio_arr = jarr();
    for (size_t i = 0; i < audio_paths.size(); ++i) {
      Value e = jobj();
      e.obj.emplace_back("id", jstr("audio_" + std::to_string(i)));
      e.obj.emplace_back("role", jstr(roles[i]));
      audio_arr.arr.push_back(std::move(e));
    }
    state.obj.emplace_back("audio", std::move(audio_arr));
    Value q = jobj();
    q.obj.emplace_back("type", jstr(task));
    q.obj.emplace_back("instructions", jstr(question));
    q.obj.emplace_back("criteria", prompt_criteria);
    Value questions = jobj();
    questions.obj.emplace_back(qid, std::move(q));
    Value payload = jobj();
    payload.obj.emplace_back("state", std::move(state));
    payload.obj.emplace_back("model", jstr("qwen-audio-jev"));
    payload.obj.emplace_back("questions", std::move(questions));

    std::vector<float> rows;
    const std::vector<int32_t> ids = build_prompt(payload, per_audio, &rows);
    const std::vector<double> p = predict(ids, rows, task, count);
    Value ans;
    if (task == "noul") {
      ans = jobj();
      ans.obj.emplace_back("type", jstr("noul"));
      ans.obj.emplace_back("noul", jnum(p[0]));
    } else if (task == "choice") {
      ans = make_choice_answer(option_names, p);
    } else {
      ans = make_score_answer(score_levels, p, sv);
    }
    Value answers = jobj();
    answers.obj.emplace_back(qid, std::move(ans));
    Value resp = jobj();
    resp.obj.emplace_back("model", jstr(model_name));
    resp.obj.emplace_back("answers", std::move(answers));
    return json_text::dumpJson(resp);
  }

  struct PipeQuestion {
    std::string name, kind, instructions;
    Value criteria;
    int count = 1;
  };

  std::string decide_pipeline(const Value& req, const std::string& base_dir) {
    static const std::unordered_set<std::string> allowed = {"state", "assets", "questions", "model"};
    std::vector<std::string> extra;
    for (const auto& kv : req.obj)
      if (!allowed.count(kv.first)) extra.push_back(kv.first);
    if (!extra.empty()) fail("Unknown request fields: " + join_keys(extra));
    const Value* statev = req.find("state");
    if (!statev || statev->type != Value::kObject) fail("Pass a decision request with state, assets and questions");
    const auto se = object_entries(*statev);
    if (se.size() != 1 || se[0].first != "audio" || se[0].second->type != Value::kArray)
      fail("state.audio must list one or two audio attachments in order");
    const Value& entries = *se[0].second;
    if (entries.arr.size() < 1 || entries.arr.size() > 2)
      fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
    std::vector<std::string> ids_state, roles;
    for (size_t i = 0; i < entries.arr.size(); ++i) {
      const Value& e = entries.arr[i];
      if (e.type != Value::kObject) fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
      const auto keys = object_entries(e);
      const Value* idv = e.find("id");
      const Value* rolev = e.find("role");
      if (keys.size() != 2 || !idv || !rolev || idv->type != Value::kString || rolev->type != Value::kString ||
          idv->str != "audio_" + std::to_string(i) ||
          (rolev->str != "input" && rolev->str != "reference" && rolev->str != "comparison"))
        fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
      ids_state.push_back(idv->str);
      roles.push_back(rolev->str);
    }
    const Value* assetsv = req.find("assets");
    if (!assetsv || assetsv->type != Value::kObject) fail("Pass a decision request with state, assets and questions");
    const auto ae = object_entries(*assetsv);
    if (ae.size() != ids_state.size()) fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
    for (const auto& kv : ae) {
      if (std::find(ids_state.begin(), ids_state.end(), kv.first) == ids_state.end())
        fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
    }
    const Value* questionsv = req.find("questions");
    if (!questionsv || questionsv->type != Value::kObject || object_entries(*questionsv).empty())
      fail("questions must map at least one nonempty question ID to a typed question");
    std::vector<PipeQuestion> pqs;
    for (const auto& kv : object_entries(*questionsv)) {
      if (!nonempty_trimmed(kv.first)) fail("Question names must be nonempty strings.");
      const Value& item = *kv.second;
      if (item.type != Value::kObject) fail("Each audio question needs a nonempty string instruction");
      for (const auto& f : item.obj)
        if (f.first != "type" && f.first != "instructions" && f.first != "criteria")
          fail("Use 2–64 named Choice options, true/false Noul criteria, or 2–10 ordered Score levels");
      const Value* typev = item.find("type");
      const Value* instrv = item.find("instructions");
      const Value* critv = item.find("criteria");
      if (!typev || typev->type != Value::kString ||
          (typev->str != "choice" && typev->str != "noul" && typev->str != "score"))
        fail("Question type must be choice, score, or noul.");
      if (!instrv || instrv->type != Value::kString || !nonempty_trimmed(instrv->str))
        fail("Each audio question needs a nonempty string instruction");
      PipeQuestion pq;
      pq.name = kv.first;
      pq.kind = typev->str;
      pq.instructions = instrv->str;
      if (pq.kind == "choice") {
        if (!critv) fail("Choice criteria must be an object.");
        pq.criteria = normalize_choice_pipeline(*critv);
        pq.count = int(pq.criteria.obj.size());
      } else if (pq.kind == "noul") {
        if (!critv || critv->type == Value::kNull) pq.criteria = default_noul_criteria();
        else pq.criteria = normalize_noul(*critv);
        pq.count = 1;
      } else {
        if (!critv) fail("Score criteria must contain 2–10 ordered level descriptions");
        pq.criteria = normalize_score(*critv);
        pq.count = int(pq.criteria.arr.size());
      }
      check_head(pq.kind, pq.count);
      pqs.push_back(std::move(pq));
    }

    Attachments per_audio;
    per_audio.reserve(ids_state.size());
    for (const std::string& id : ids_state) {
      const Value* assetv = assetsv->find(id);
      if (!assetv) fail("Match audio_0 and optional audio_1 to assets, with input/reference/comparison roles");
      if (assetv->type == Value::kString) {
        if (assetv->str.empty()) fail("Audio path must be nonempty");
        if (assetv->str.rfind("http://", 0) == 0 || assetv->str.rfind("https://", 0) == 0)
          fail("URL audio assets are not supported; use a local file path or inline base64");
        add_audio(per_audio, expand_path(assetv->str, base_dir));
      } else if (assetv->type == Value::kObject) {
        const Value* typev = assetv->find("type");
        const Value* datav = assetv->find("data_base64");
        if (!typev || typev->type != Value::kString || typev->str != "audio" || !datav || datav->type != Value::kString)
          fail("An inline audio asset needs type='audio' and data_base64");
        std::vector<uint8_t> bytes;
        try {
          bytes = decodeBase64(datav->str);
        } catch (const std::exception& e) {
          fail(std::string("audio asset base64: ") + e.what());
        }
        add_audio(per_audio, "", &bytes);
      } else {
        fail("An audio asset must be a local file path or an inline base64 object");
      }
    }

    Value results = jobj();
    for (const PipeQuestion& pq : pqs) {
      Value state = jobj(), audio_arr = jarr();
      for (size_t i = 0; i < ids_state.size(); ++i) {
        Value e = jobj();
        e.obj.emplace_back("id", jstr(ids_state[i]));
        e.obj.emplace_back("role", jstr(roles[i]));
        audio_arr.arr.push_back(std::move(e));
      }
      state.obj.emplace_back("audio", std::move(audio_arr));
      Value q = jobj();
      q.obj.emplace_back("type", jstr(pq.kind));
      q.obj.emplace_back("instructions", jstr(pq.instructions));
      q.obj.emplace_back("criteria", pq.criteria);
      Value questions = jobj();
      questions.obj.emplace_back(pq.name, std::move(q));
      Value payload = jobj();
      payload.obj.emplace_back("state", std::move(state));
      payload.obj.emplace_back("model", jstr("qwen-audio-jev"));
      payload.obj.emplace_back("questions", std::move(questions));
      std::vector<float> rows;
      const std::vector<int32_t> ids = build_prompt(payload, per_audio, &rows);
      const std::vector<double> p = predict(ids, rows, pq.kind, pq.count);
      Value ans;
      if (pq.kind == "noul") {
        ans = jobj();
        ans.obj.emplace_back("type", jstr("noul"));
        ans.obj.emplace_back("noul", jnum(p[0]));
      } else if (pq.kind == "choice") {
        std::vector<std::string> names;
        for (const auto& kv : pq.criteria.obj) names.push_back(kv.first);
        size_t best = 0;
        for (size_t i = 1; i < p.size(); ++i)
          if (p[i] > p[best]) best = i;
        const size_t n = p.size();
        const double conf = n > 1 ? std::max(0.0, (p[best] - 1.0 / double(n)) / (1.0 - 1.0 / double(n))) : 1.0;
        ans = jobj();
        ans.obj.emplace_back("type", jstr("choice"));
        ans.obj.emplace_back("choice", jstr(names[best]));
        ans.obj.emplace_back("confidence", jnum(conf));
        Value probs = jobj();
        for (size_t i = 0; i < names.size(); ++i) probs.obj.emplace_back(names[i], jnum(p[i]));
        ans.obj.emplace_back("probabilities", std::move(probs));
      } else {
        const size_t n = p.size();
        double score = 0.0, distance = 0.0, uniform_distance = 0.0;
        size_t best = 0;
        for (size_t i = 0; i < n; ++i) {
          score += double(i) * p[i];
          if (p[i] > p[best]) best = i;
        }
        for (size_t i = 0; i < n; ++i) distance += p[i] * double(i > best ? i - best : best - i);
        for (size_t l = 0; l < n; ++l)
          uniform_distance += std::fabs(double(l) - double(n - 1) / 2.0) / double(n);
        const double conf = n > 1 ? std::max(0.0, 1.0 - distance / uniform_distance) : 1.0;
        Value legend = jobj(), probs = jobj();
        for (size_t i = 0; i < n; ++i) {
          legend.obj.emplace_back(std::to_string(i), jstr(pq.criteria.arr[i].str));
          probs.obj.emplace_back(std::to_string(i), jnum(p[i]));
        }
        ans = jobj();
        ans.obj.emplace_back("type", jstr("score"));
        ans.obj.emplace_back("score", jnum(score));
        ans.obj.emplace_back("legend", std::move(legend));
        ans.obj.emplace_back("confidence", jnum(conf));
        ans.obj.emplace_back("probabilities", std::move(probs));
      }
      results.obj.emplace_back(pq.name, std::move(ans));
    }
    return json_text::dumpJson(results);
  }

  std::string decide(const std::string& request_json, const std::string& base_dir) {
    const Value req = parse_json(request_json, "request");
    if (req.type != Value::kObject) fail("A request must be a JSON object");
    if (req.find("state")) return decide_pipeline(req, base_dir);
    return decide_simple(req, base_dir);
  }
};

bool isJevDecisionModel(const std::string& model_dir) {
  try {
    const Value m = json::parse(read_file(model_dir + "/model.json"));
    const Value* audio = m.find("audio");
    if (!audio || audio->type != Value::kObject) return false;
    const Value* fmt = audio->find("format");
    return fmt && fmt->type == Value::kString && fmt->str == "qwen-audio-jev-tiny";
  } catch (...) {
    return false;
  }
}

JevDecider::JevDecider(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
JevDecider::JevDecider(JevDecider&&) noexcept = default;
JevDecider& JevDecider::operator=(JevDecider&&) noexcept = default;
JevDecider::~JevDecider() = default;

JevDecider JevDecider::load(const std::string& model_dir, const LoadOptions& options) {
  const Value m = parse_json(read_file(model_dir + "/model.json"), model_dir + "/model.json");
  const Value* audio = m.find("audio");
  if (!audio || audio->type != Value::kObject)
    fail(model_dir + ": model.json has no \"audio\" block (not a converted Qwen-Audio-Jev model)");
  const Value* fmt = audio->find("format");
  if (!fmt || fmt->type != Value::kString || fmt->str != "qwen-audio-jev-tiny")
    fail(model_dir + ": model.json's audio block is not Qwen-Audio-Jev");
  auto field_str = [&](const Value& obj, const char* key, const std::string& def = "") -> std::string {
    const Value* v = obj.find(key);
    if (!v) {
      if (!def.empty()) return def;
      fail(std::string("model.json: audio.") + key + " missing");
    }
    if (v->type != Value::kString) fail(std::string("model.json: audio.") + key + " must be a string");
    return v->str;
  };
  auto field_int = [&](const Value& obj, const char* key) -> int {
    const Value* v = obj.find(key);
    if (!v || v->type != Value::kNumber || v->num != std::floor(v->num) || v->num < 0 || v->num > 1e9)
      fail(std::string("model.json: audio.") + key + " must be a non-negative integer");
    return int(v->num);
  };
  auto field_num = [&](const Value& obj, const char* key) -> double {
    const Value* v = obj.find(key);
    if (!v || v->type != Value::kNumber || !std::isfinite(v->num))
      fail(std::string("model.json: audio.") + key + " must be a number");
    return v->num;
  };

  LoadOptions lo = options;
  lo.load_head = false;  // only encode()'s hidden state at <decide> is read
  rcdl::npu::cpu::setThreads(std::max(1, lo.threads));
  auto model = std::make_unique<Model>(Model::load(model_dir, lo));
  Tokenizer tok = Tokenizer::loadModel(model_dir);
  auto wf = std::make_unique<WeightFile>(model_dir + "/" + field_str(*audio, "weights", "audio.safetensors"));
  auto impl = std::make_unique<Impl>(std::move(model), std::move(tok), std::move(wf));
  impl->dir = model_dir;
  impl->hidden = impl->model_.info().hidden;
  impl->model_name = field_str(*audio, "model", "qwen-audio-3.1-jev-tiny");
  impl->system_prompt = field_str(*audio, "system_prompt",
                                  "You are an audio decision model. Base each answer on the supplied audio.");
  impl->decision_token = field_str(*audio, "decision_token", "<decide>");
  impl->audio_start_token = field_str(*audio, "audio_start_token", "<|audio_start|>");
  impl->audio_end_token = field_str(*audio, "audio_end_token", "<|audio_end|>");
  if (const Value* v = audio->find("streaming_token"); v && v->type == Value::kString) impl->streaming_token = v->str;
  impl->decision_id = field_int(*audio, "decision_token_id");
  impl->audio_start_id = field_int(*audio, "audio_start_id");
  impl->audio_end_id = field_int(*audio, "audio_end_id");
  auto check_token = [&](const std::string& tokstr, int expected, const char* what) {
    const int got = impl->tok_.tokenToId(tokstr);
    if (expected >= impl->model_.info().vocab || got != expected)
      fail(std::string("tokenizer: ") + what + " " + tokstr + " is token " + std::to_string(got) +
           ", model.json says " + std::to_string(expected));
  };
  check_token(impl->decision_token, impl->decision_id, "decision token");
  check_token(impl->audio_start_token, impl->audio_start_id, "audio start token");
  check_token(impl->audio_end_token, impl->audio_end_id, "audio end token");
  if (impl->decision_id == impl->audio_start_id || impl->decision_id == impl->audio_end_id ||
      impl->audio_start_id == impl->audio_end_id)
    fail("model.json: audio boundary and decision tokens must be distinct");
  impl->user_prefix_ids = impl->tok_.encode("<|im_start|>user\n");

  AudioNet& net = impl->net_;
  net.mel_bins = field_int(*audio, "mel_bins");
  net.n_fft = field_int(*audio, "n_fft");
  net.hop = field_int(*audio, "hop_length");
  const int sample_rate = field_int(*audio, "sample_rate");
  if (sample_rate != 16000 || net.n_fft != 400 || net.hop != 160 || net.mel_bins != 128)
    fail("only Qwen-Audio-Jev-Tiny's 16 kHz, 400-point FFT, 160-hop, 128-mel front end is supported");
  net.encoder_dim = field_int(*audio, "encoder_dim");
  net.conv_dim = field_int(*audio, "conv_dim");
  net.heads = field_int(*audio, "attention_heads");
  net.kv_heads = field_int(*audio, "kv_heads");
  net.head_dim = field_int(*audio, "head_dim");
  net.n_layers = field_int(*audio, "layers");
  net.intermediate = field_int(*audio, "intermediate");
  net.block_size = field_int(*audio, "block_causal_size");
  net.downsample = field_int(*audio, "adaptor_downsample_rate");
  net.ffn = field_int(*audio, "adaptor_ffn_dim");
  net.window = field_int(*audio, "window_size");
  net.eps = float(field_num(*audio, "rms_norm_eps"));
  net.rope_theta = field_num(*audio, "rope_theta");
  net.hidden = impl->hidden;
  impl->choice_rows = field_int(*audio, "max_choice_options");
  impl->score_rows = field_int(*audio, "max_score_levels");
  if (net.encoder_dim <= 0 || net.conv_dim <= 0 || net.heads <= 0 || net.kv_heads <= 0 || net.head_dim <= 0 ||
      net.heads % net.kv_heads != 0 || net.head_dim % 2 != 0 || net.n_layers <= 0 || net.intermediate <= 0 ||
      net.block_size <= 0 || net.downsample <= 0 || net.ffn <= 0 || net.window <= 0 || impl->hidden <= 0 ||
      impl->choice_rows <= 0 || impl->score_rows <= 0 || !std::isfinite(net.eps) || net.eps <= 0.0f ||
      !std::isfinite(float(net.rope_theta)) || float(net.rope_theta) <= 0.0f ||
      net.conv_dim > std::numeric_limits<int>::max() / 3 ||
      net.heads > std::numeric_limits<int>::max() / net.head_dim ||
      net.downsample > std::numeric_limits<int>::max() / net.encoder_dim)
    fail("model.json: audio block has invalid dimensions");

  // The decision heads are stored in the residual basis the engine's finalNorm uses.
  bool rotated_model = false;
  if (const Value* cfg = m.find("config")) {
    if (const Value* q = cfg->find("quant")) {
      if (const Value* r = q->find("rotation"); r && r->type == Value::kBool) rotated_model = r->b;
    }
  }
  const std::string basis = field_str(*audio, "head_basis", "native");
  if (basis != (rotated_model ? "rotated" : "native"))
    fail("model.json: audio.head_basis is \"" + basis + "\" but the text model's residual rotation is " +
         (rotated_model ? "on" : "off"));

  const WeightFile& w = *impl->weights_;
  auto f32 = [&](const std::string& name, std::vector<int64_t> shape) -> const float* {
    return w.get(name, "F32", shape).as<float>();
  };
  const int64_t M = net.mel_bins, E = net.encoder_dim, C = net.conv_dim, I = net.intermediate;
  const int64_t qd = int64_t(net.heads) * net.head_dim, kd = int64_t(net.kv_heads) * net.head_dim;
  const int64_t D = net.head_dim, H = impl->hidden;
  net.mel_filters = f32("mel_filters", {M, 201});
  net.conv1w = f32("conv1.wt", {M * 3, C});
  net.conv1b = f32("conv1.bias", {C});
  net.conv2w = f32("conv2.wt", {C * 3, E});
  net.conv2b = f32("conv2.bias", {E});
  for (int i = 0; i < net.n_layers; ++i) {
    const std::string p = "l" + std::to_string(i) + ".";
    AudioNet::LayerW& L = net.layers.emplace_back();
    L.in_norm = f32(p + "in_norm", {E});
    L.post_norm = f32(p + "post_norm", {E});
    L.q_norm = f32(p + "q_norm", {D});
    L.k_norm = f32(p + "k_norm", {D});
    L.qw = f32(p + "q.wt", {E, qd});
    L.kw = f32(p + "k.wt", {E, kd});
    L.vw = f32(p + "v.wt", {E, kd});
    L.ow = f32(p + "o.wt", {qd, E});
    L.gate = f32(p + "gate.wt", {E, I});
    L.up = f32(p + "up.wt", {E, I});
    L.down = f32(p + "down.wt", {I, E});
  }
  net.norm = f32("norm", {E});
  net.l1w = f32("adaptor.l1.wt", {E * net.downsample, net.ffn});
  net.l1b = f32("adaptor.l1.bias", {net.ffn});
  net.l2w = f32("adaptor.l2.wt", {net.ffn, H});
  net.l2b = f32("adaptor.l2.bias", {H});
  net.choice_w = f32("head.choice.wt", {H, impl->choice_rows});
  net.choice_b = f32("head.choice.bias", {impl->choice_rows});
  net.noul_w = f32("head.noul.wt", {H, 1});
  net.noul_b = f32("head.noul.bias", {1});
  net.score_w = f32("head.score.wt", {H, impl->score_rows});
  net.score_b = f32("head.score.bias", {impl->score_rows});
  return JevDecider(std::move(impl));
}

std::string JevDecider::decide(const std::string& request_json, const std::string& base_dir) {
  return p_->decide(request_json, base_dir);
}

}  // namespace rcdl::llm

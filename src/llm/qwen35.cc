// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.5 (text): 24 layers of [Gated DeltaNet x 3, gated attention] on the
// open NPU backend. Every linear layer is a 1x1 fp16 convolution on all three
// NPU cores (the token's K channels as one pixel, or a block of tokens as a
// row of pixels); each has two sets of commands over one copy of its weights,
// one for a single token and one for a block of LoadOptions::prefill_chunk.
// The CPU does the rest in float32: the norms and the residual stream, the
// Gated DeltaNet's causal convolution and its delta-rule state (16 heads of
// 128 x 128 per layer), the attention over a float16 key / value cache, and
// the SwiGLU product. A layer is four NPU submissions: the input projection,
// the output projection, the MLP's gate and up projection, its down
// projection, with the CPU work between them.
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

#include "json.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"
#include "weights.h"

namespace rcdl::llm {
namespace {

using npu::Buffer;
using npu::Conv2d;
using npu::Conv2dDesc;
using npu::Program;
using Clock = std::chrono::steady_clock;
using half = __fp16;

double msSince(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

[[noreturn]] void fail(const std::string& what) { throw Error(-1, "RCDL llm: " + what); }

// ---- worker threads --------------------------------------------------------

bool pinTo(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

/// fn(i, worker) for i in [0, count), spread over the workers and the calling
/// thread. Idle workers spin briefly (a token's CPU sections come a few
/// hundred microseconds apart), then sleep.
class Pool {
 public:
  Pool(int n, int first_cpu) : n_(std::max(1, n)) {
    for (int i = 1; i < n_; ++i)
      th_.emplace_back([this, i, first_cpu] {
        if (first_cpu >= 0) pinTo(first_cpu + i);
        int seen = 0;
        for (;;) {
          int g, spins = 0;
          while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 4000) {
              std::this_thread::yield();
              continue;
            }
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
          }
          seen = g;
          if (stop_.load()) return;
          work(i);
          done_.fetch_add(1, std::memory_order_acq_rel);
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      gen_.fetch_add(1);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void run(int count, const std::function<void(int, int)>& fn) {
    if (n_ == 1 || count <= 1) {
      for (int i = 0; i < count; ++i) fn(i, 0);
      return;
    }
    fn_ = &fn;
    count_ = count;
    next_.store(0);
    done_.store(0);
    {
      std::lock_guard<std::mutex> lk(m_);
      gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_all();
    work(0);
    while (done_.load(std::memory_order_acquire) != n_ - 1) std::this_thread::yield();
  }

 private:
  void work(int w) {
    for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;) (*fn_)(i, w);
  }
  int n_;
  std::vector<std::thread> th_;
  std::atomic<int> gen_{0}, done_{0}, next_{0};
  std::atomic<bool> stop_{false};
  std::mutex m_;
  std::condition_variable cv_;
  const std::function<void(int, int)>* fn_ = nullptr;
  int count_ = 0;
};

// ---- float32 kernels ---------------------------------------------------------

/// sum a[i] * b[i], float16 b (n a multiple of 16), four NEON accumulators.
inline float dotF16(const float* a, const half* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
  for (int i = 0; i < n; i += 16) {
    const float16x8_t b0 = vld1q_f16(b + i), b1 = vld1q_f16(b + i + 8);
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(b0)));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(b0));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vcvt_f32_f16(vget_low_f16(b1)));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vcvt_high_f32_f16(b1));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/// o[i] += c * b[i], float16 b (n a multiple of 8).
inline void axpyF16(float* o, float c, const half* b, int n) {
  const float32x4_t cv = vdupq_n_f32(c);
  for (int i = 0; i < n; i += 8) {
    const float16x8_t bv = vld1q_f16(b + i);
    vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), cv, vcvt_f32_f16(vget_low_f16(bv))));
    vst1q_f32(o + i + 4, vfmaq_f32(vld1q_f32(o + i + 4), cv, vcvt_high_f32_f16(bv)));
  }
}

/// sum a[i] * b[i] (n a multiple of 8).
inline float dotF32(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
  for (int i = 0; i < n; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  return vaddvq_f32(vaddq_f32(s0, s1));
}

inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

/// 1 / sqrt(mean(x^2) + eps), the sum in double.
inline float rmsFactor(const float* x, int n, float eps) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
  return 1.f / std::sqrt(float(s / n) + eps);
}

inline void rmsnorm(const float* x, const float* g, float* y, int n, float eps) {
  const float r = rmsFactor(x, n, eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * r * g[i];
}

/// Rows of K floats (ld apart) -> the NPU's fp16 layout of a row of M pixels,
/// [K/8][M][8]; rows past `rows` are zero.
void toNpu(const float* x, int ld, int rows, int M, int K, half* dst) {
  if (M == 1) {
    for (int c = 0; c < K; ++c) dst[c] = half(x[c]);
    return;
  }
  for (int g = 0; g < K / 8; ++g)
    for (int t = 0; t < M; ++t) {
      half* o = dst + (size_t(g) * M + t) * 8;
      if (t < rows) {
        const float* s = x + size_t(t) * ld + g * 8;
        for (int c = 0; c < 8; ++c) o[c] = half(s[c]);
      } else {
        for (int c = 0; c < 8; ++c) o[c] = half(0.f);
      }
    }
}

void fromNpu(const half* src, int M, int rows, int N, float* y, int ld) {
  if (M == 1) {
    for (int c = 0; c < N; ++c) y[c] = float(src[c]);
    return;
  }
  for (int g = 0; g < N / 8; ++g)
    for (int t = 0; t < rows; ++t) {
      const half* s = src + (size_t(g) * M + t) * 8;
      float* o = y + size_t(t) * ld + g * 8;
      for (int c = 0; c < 8; ++c) o[c] = float(s[c]);
    }
}

/// Rows of K floats -> int8 per row (symmetric, scale = max|x| / 127, round
/// half to even) in the NPU's int8 layout, [K/16][M][16]; the scales to `xs`.
void toNpu8(const float* x, int ld, int rows, int M, int K, int8_t* dst, float* xs) {
  for (int t = 0; t < M; ++t) {
    if (t >= rows) {
      for (int g = 0; g < K / 16; ++g) std::memset(dst + (size_t(g) * M + t) * 16, 0, 16);
      xs[t] = 0.f;
      continue;
    }
    const float* s = x + size_t(t) * ld;
    float m = 0.f;
    for (int c = 0; c < K; ++c) m = std::max(m, std::fabs(s[c]));
    const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
    xs[t] = sc;
    for (int g = 0; g < K / 16; ++g) {
      int8_t* o = dst + (size_t(g) * M + t) * 16;
      for (int c = 0; c < 16; ++c)
        o[c] = int8_t(std::clamp(std::nearbyint(s[g * 16 + c] * inv), -127.f, 127.f));
    }
  }
}

/// The NPU's float32 accumulators, [N/4][M][4], times the row's input scale
/// and the channel's weight scale.
void fromNpu32(const float* src, int M, int rows, int N, const float* xs, const float* ws, float* y, int ld) {
  for (int g = 0; g < N / 4; ++g)
    for (int t = 0; t < rows; ++t) {
      const float* a = src + (size_t(g) * M + t) * 4;
      float* o = y + size_t(t) * ld + g * 4;
      for (int c = 0; c < 4; ++c) o[c] = a[c] * xs[t] * ws[g * 4 + c];
    }
}

/// The unnormalised Walsh-Hadamard transform in place (Sylvester order, n a
/// power of 2): x -> x H, the converter's fwht().
void fwht(float* x, int n) {
  for (int h = 1; h < n; h *= 2)
    for (int i = 0; i < n; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        const float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
}

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

// ---- the model ---------------------------------------------------------------

struct Model::Impl {
  // The NPU command sets: one token, two (a speculative step: the token and
  // its draft), a block of LoadOptions::prefill_chunk. One set of weights.
  enum { kOne = 0, kTwo = 1, kBlock = 2, kPasses = 3 };
  struct Lin {
    std::unique_ptr<Conv2d> conv[kPasses];
    int K = 0, N = 0;
    const float* ws = nullptr;  // w8: the weight scale of each output channel
  };
  // The NPU buffers of one pass shape.
  struct Pass {
    int M = 0;
    bool used = false;
    std::unique_ptr<Buffer> x, proj, mix, o, gu, mid, d, logits, xcat;
    std::vector<float> xs;  // w8: the scale of each row of the input last written
  };
  struct Layer {
    bool attn = false;
    const float *in_norm = nullptr, *post_norm = nullptr;
    Lin in_proj, out_proj, gate_up, down;
    std::unique_ptr<Program> prog[kPasses][4];
    // Gated DeltaNet: two copies of the state, `cur` the live one (a
    // speculative step writes its first token's state to the other, kept
    // when its draft is rejected).
    const float *conv_w = nullptr, *neg_a = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
    std::vector<float> conv_state[2], state[2];
    int cur = 0;
    // attention
    const float *q_norm = nullptr, *k_norm = nullptr;
    std::vector<half> kc, vc;  // [context][kv heads][head dim]
  };

  explicit Impl(const npu::Device& d) : dev(d) {}

  ModelInfo info;
  LoadOptions opt;
  npu::Device dev;
  std::unique_ptr<WeightFile> wf;

  int H = 0, I = 0, V = 0, NL = 0;
  float eps = 1e-6f;
  int gHeads = 0, gDim = 0, convK = 0, gQkv = 0, gProj = 0;  // Gated DeltaNet
  int aHeads = 0, aKv = 0, aDim = 0, rotDim = 0, aProj = 0;  // attention
  std::vector<float> inv_freq;
  const half* embed = nullptr;
  const int8_t* embed8 = nullptr;  // w8: the table as int8 rows,
  const float* embed_s = nullptr;  // and their scales
  const float* final_norm = nullptr;
  // w8: int8 weights per output channel and int8 inputs per token; with the
  // rotations, the residual stream lives in a rotated basis (the converter
  // folded it into the weights) and three layers' inputs are rotated online.
  bool w8 = false, rotated = false;
  const float *s_out = nullptr, *s_o = nullptr, *s_down = nullptr, *o_down = nullptr;
  int dblock = 0, dm = 0;
  size_t ieb() const { return w8 ? 1 : 2; }  // NPU input element bytes
  size_t oeb() const { return w8 ? 4 : 2; }  // NPU output element bytes

  std::vector<Layer> layers;
  Pass pass[kPasses];
  std::vector<std::unique_ptr<Conv2d>> head[kPasses];
  std::unique_ptr<Program> head_prog[kPasses];
  int head_block = 0;

  // The multi-token-prediction layer: from a position's hidden state (after
  // the final norm) and the token after it, a draft of the token after that.
  // Its pairs run as the context grows (its own key / value cache); a row
  // whose next token is not known yet waits in mtp_h.
  bool mtp = false;
  Lin mtp_fc;
  std::unique_ptr<Program> mtp_fc_prog[kPasses];
  Layer mtp_layer;
  const float *mtp_ne = nullptr, *mtp_nh = nullptr, *mtp_final = nullptr;
  int mtp_pos = 0;
  std::vector<float> mtp_h;     // waiting rows, [n][H]
  std::vector<int32_t> mtp_t;   // the next tokens of all but the last waiting row
  std::vector<float> hfin;      // the last block's rows after the final norm, [C][H]
  std::vector<float> hm, xcat;  // the layer's residual stream and fc input, [C][H] and [C][2H]
  std::vector<float> logits2;   // a speculative step's two rows of logits
  // The draft's own head over a subset of the vocabulary (model.json
  // "draft_vocab"): the subset's rows of the table, so a draft reads a few
  // MB instead of the whole head. Empty: the full head.
  std::vector<int32_t> draft_ids;
  std::vector<uint8_t> draft_w;  // its rows, as the NPU convolution was built from them
  std::vector<float> draft_s;    // w8: their scales
  std::unique_ptr<Conv2d> draft_head;
  std::unique_ptr<Program> draft_prog;
  std::unique_ptr<Buffer> draft_out;

  std::unique_ptr<Pool> pool;
  int first_cpu = -1;
  int pos = 0;

  // float32 scratch, a block of rows each
  std::vector<float> h, xn, proj, mix, tmp, gu, mid, logits, q, tmp_down;
  std::vector<std::vector<float>> scores;  // per worker: attention scores over a span, for a group of heads
  static constexpr int kAttnSpan = 512;    // positions per attention task
  struct AttnTask {
    int t, kvh, j0, j1;
  };
  std::vector<AttnTask> attn_tasks;
  std::vector<float> attn_part;  // per task and head: D partial outputs, the span's max and sum

  bool capture = false;
  std::vector<std::vector<float>> cap;  // per layer: [tokens][H]
  mutable std::vector<float> cap_flat;
  int cap_tokens = 0;

  Timing tm;

  void runProg(Program& p) {
    const auto a = Clock::now();
    p.run();
    tm.npu_ms += msSince(a);
    ++tm.npu_submissions;
  }

  std::unique_ptr<Buffer> npuBuffer(size_t bytes) {
    auto b = std::make_unique<Buffer>(dev, bytes + 64, Buffer::kCacheable, 7u);
    std::memset(b->data(), 0, b->size());
    b->syncToDevice();
    return b;
  }

  /// The NPU's 1x1 convolution for a [N][K] weight matrix: fp16, or int8
  /// (stored with zero point 128) with the float32 accumulator out.
  static Conv2dDesc linearDesc(int K, int N, int M, bool int8) {
    Conv2dDesc d;
    d.in_h = 1;
    d.in_w = M;
    d.in_c = K;
    d.out_c = N;
    d.kernel_h = d.kernel_w = 1;
    d.fp16 = !int8;
    if (int8) {
      d.input = d.weight = d.output = npu::QuantParam{1.f, 128};
      d.float_output = true;
    }
    return d;
  }
  static std::vector<uint8_t> offset128(const uint8_t* q, size_t n) {
    std::vector<uint8_t> u(n);
    for (size_t i = 0; i < n; ++i) u[i] = uint8_t(int(int8_t(q[i])) + 128);
    return u;
  }

  Lin linear(const std::string& name, int K, int N) {
    const Tensor& t = wf->get(name, w8 ? "I8" : "F16", {N, K});
    Lin L;
    L.K = K;
    L.N = N;
    std::vector<uint8_t> u;
    const uint8_t* w = t.data;
    if (w8) {
      L.ws = f32(name + ".scale", {N});
      u = offset128(t.data, t.bytes);
      w = u.data();
    }
    L.conv[kOne] = std::make_unique<Conv2d>(dev, linearDesc(K, N, 1, w8), w, nullptr, npu::kAllCores);
    for (int k = kTwo; k < kPasses; ++k)
      if (pass[k].used)
        L.conv[k] = std::make_unique<Conv2d>(dev, linearDesc(K, N, pass[k].M, w8), w, nullptr, npu::kAllCores,
                                             *L.conv[kOne]);
    return L;
  }

  const float* f32(const std::string& name, std::vector<int64_t> shape) {
    return wf->get(name, "F32", shape).as<float>();
  }

  void loadAttention(Layer& L, const std::string& p) {
    L.attn = true;
    L.in_norm = f32(p + "in_norm", {H});
    L.post_norm = f32(p + "post_norm", {H});
    L.in_proj = linear(p + "qkv", H, aProj);
    L.out_proj = linear(p + "o_proj", aHeads * aDim, H);
    L.q_norm = f32(p + "q_norm", {aDim});
    L.k_norm = f32(p + "k_norm", {aDim});
    L.kc.assign(size_t(opt.max_context) * aKv * aDim, half(0.f));
    L.vc.assign(L.kc.size(), half(0.f));
    L.gate_up = linear(p + "gate_up", H, 2 * I);
    L.down = linear(p + "down", I, H);
  }

  /// Binds a layer's four linear layers to a pass's buffers and builds their programs.
  void bindLayer(Layer& L, int k) {
    Pass& P = pass[k];
    const size_t M = size_t(P.M), ie = ieb(), oe = oeb();
    struct {
      Lin* lin;
      Buffer *in, *out;
    } st[4] = {{&L.in_proj, P.x.get(), P.proj.get()},
               {&L.out_proj, P.mix.get(), P.o.get()},
               {&L.gate_up, P.x.get(), P.gu.get()},
               {&L.down, P.mid.get(), P.d.get()}};
    for (int s = 0; s < 4; ++s) {
      Conv2d& cv = *st[s].lin->conv[k];
      if (cv.inputBytes() != M * size_t(st[s].lin->K) * ie || cv.outputBytes() != M * size_t(st[s].lin->N) * oe)
        fail("unexpected NPU tensor layout for a linear layer");
      cv.bindInput(st[s].in);
      cv.bindOutput(st[s].out);
      L.prog[k][s] = std::make_unique<Program>(dev, npu::kAllCores);
      L.prog[k][s]->append(cv.commands());
    }
  }

  void load(const std::string& dir) {
    const json::Value m = json::parse(readFile(dir + "/model.json"));
    if (m.at("format").string() != "rcdl-llm") fail(dir + "/model.json: not an rcdl language model");
    if (m.at("version").integer() != 1) fail("model format version " + std::to_string(m.at("version").integer()) +
                                             " (this build reads 1): convert the model again");
    info.arch = m.at("arch").string();
    info.precision = m.at("precision").string();
    if (info.arch != "qwen35_hybrid") fail("architecture " + info.arch + " is not supported");
    if (info.precision != "fp16" && info.precision != "w8") fail("precision " + info.precision + " is not supported");
    w8 = info.precision == "w8";
    const json::Value& c = m.at("config");
    H = c.at("hidden").integer();
    I = c.at("intermediate").integer();
    V = c.at("vocab").integer();
    NL = c.at("layers").integer();
    eps = float(c.at("rms_eps").number());
    const json::Value& g = c.at("gdn");
    gHeads = g.at("v_heads").integer();
    gDim = g.at("v_dim").integer();
    convK = g.at("conv_kernel").integer();
    if (g.at("k_heads").integer() != gHeads || g.at("k_dim").integer() != gDim)
      fail("Gated DeltaNet with different key and value heads is not supported yet");
    gQkv = 3 * gHeads * gDim;
    gProj = gQkv + gHeads * gDim + 2 * gHeads;
    const json::Value& a = c.at("attention");
    aHeads = a.at("heads").integer();
    aKv = a.at("kv_heads").integer();
    aDim = a.at("head_dim").integer();
    rotDim = a.at("rotary_dim").integer();
    aProj = 2 * aHeads * aDim + 2 * aKv * aDim;
    const double theta = a.at("rope_theta").number();
    for (int i = 0; i < rotDim / 2; ++i) inv_freq.push_back(float(1.0 / std::pow(theta, 2.0 * i / rotDim)));
    if (H % 8 || I % 8 || gHeads * gDim % 8 || aHeads * aDim % 8) fail("channel counts must be multiples of 8");
    if (aHeads % aKv || aHeads / aKv > 16) fail("attention: query heads must be a multiple (up to 16) of key heads");
    if (aDim % 16 || aDim > 512 || gDim % 8 || gDim > 256) fail("head sizes: attention a multiple of 16 up to 512, "
                                                                 "Gated DeltaNet a multiple of 8 up to 256");
    for (const json::Value& s : m.at("tokenizer").at("stop_ids").arr) info.stop_ids.push_back(s.integer());
    mtp = opt.speculative && c.find("mtp") != nullptr;
    info.vocab = V;
    info.hidden = H;
    info.layers = NL;
    info.max_context = opt.max_context;
    info.prefill_chunk = opt.prefill_chunk;
    info.speculative = mtp;

    wf = std::make_unique<WeightFile>(dir + "/weights.safetensors");
    pass[kOne].M = 1;
    pass[kTwo].M = 2;
    pass[kBlock].M = opt.prefill_chunk;
    pass[kOne].used = pass[kBlock].used = true;
    pass[kTwo].used = mtp;
    const Tensor& e = wf->get("embed", w8 ? "I8" : "F16", {V, H});
    if (w8) {
      embed8 = e.as<int8_t>();
      embed_s = f32("embed.scale", {V});
      const json::Value* q = c.find("quant");
      rotated = q && q->find("rotation") && q->at("rotation").b;
      if (rotated) {
        if (H & (H - 1) || (gHeads * gDim) & (gHeads * gDim - 1) || (aHeads * aDim) & (aHeads * aDim - 1))
          fail("rotations need power-of-2 widths");
        dm = q->at("down_blocks")[0].integer();
        dblock = q->at("down_blocks")[1].integer();
        if (dm * dblock != I || dblock & (dblock - 1)) fail("bad down-projection rotation blocks");
        s_out = f32("rot.s_out", {gHeads * gDim});
        s_o = f32("rot.s_o", {aHeads * aDim});
        s_down = f32("rot.s_down", {dblock});
        o_down = f32("rot.o_down", {dm, dm});
      }
    } else {
      embed = e.as<half>();
    }
    final_norm = f32("final_norm", {H});

    const json::Value& types = c.at("layer_types");
    if (int(types.size()) != NL) fail("layer_types does not match the layer count");
    layers.resize(size_t(NL));
    size_t bytes = 0;
    for (int l = 0; l < NL; ++l) {
      Layer& L = layers[size_t(l)];
      const std::string p = "l" + std::to_string(l) + ".";
      if (types[size_t(l)].string() == "attention") {
        loadAttention(L, p);
      } else {
        L.in_norm = f32(p + "in_norm", {H});
        L.post_norm = f32(p + "post_norm", {H});
        L.in_proj = linear(p + "in_proj", H, gProj);
        L.out_proj = linear(p + "out_proj", gHeads * gDim, H);
        L.conv_w = f32(p + "conv", {gQkv, convK});
        L.neg_a = f32(p + "neg_a", {gHeads});
        L.dt_bias = f32(p + "dt_bias", {gHeads});
        L.gnorm = f32(p + "gnorm", {gDim});
        for (int b = 0; b < 2; ++b) {
          L.conv_state[b].assign(size_t(gQkv) * (convK - 1), 0.f);
          L.state[b].assign(size_t(gHeads) * gDim * gDim, 0.f);
        }
        L.gate_up = linear(p + "gate_up", H, 2 * I);
        L.down = linear(p + "down", I, H);
      }
      for (const Lin* x : {&L.in_proj, &L.out_proj, &L.gate_up, &L.down}) bytes += size_t(x->K) * x->N * ieb();
    }
    if (mtp) {
      mtp_ne = f32("mtp.norm_e", {H});
      mtp_nh = f32("mtp.norm_h", {H});
      mtp_final = f32("mtp.final_norm", {H});
      mtp_fc = linear("mtp.fc", 2 * H, H);
      loadAttention(mtp_layer, "mtp.");
      if (const json::Value* dv = m.find("draft_vocab")) {
        std::istringstream is(readFile(dir + "/" + dv->at("file").string()));
        for (long id; is >> id;) {
          if (id < 0 || id >= V) fail("draft vocabulary: id out of range");
          draft_ids.push_back(int32_t(id));
        }
        if (draft_ids.empty() || draft_ids.size() % 32) fail("draft vocabulary: a multiple of 32 ids");
      }
    }
    // The vocabulary head (the embedding table, tied) in blocks that fit a
    // task's channel limit three cores at a time and keep each weight buffer
    // a few tens of MB.
    head_block = 0;
    for (int b = 8; b <= 64 && !head_block; ++b)
      if (V % b == 0 && (V / b) % 16 == 0) head_block = V / b;
    if (!head_block) fail("vocabulary size " + std::to_string(V) + ": no block split");
    const bool head_on[kPasses] = {true, mtp, opt.all_logits};
    for (int b = 0; b < V / head_block; ++b) {
      const size_t wb = size_t(head_block) * H * ieb();
      std::vector<uint8_t> u;
      const uint8_t* w = e.data + size_t(b) * wb;
      if (w8) {
        u = offset128(w, wb);
        w = u.data();
      }
      head[kOne].push_back(std::make_unique<Conv2d>(dev, linearDesc(H, head_block, 1, w8), w, nullptr, npu::kAllCores));
      for (int k = kTwo; k < kPasses; ++k)
        if (head_on[k])
          head[k].push_back(std::make_unique<Conv2d>(dev, linearDesc(H, head_block, pass[k].M, w8), w, nullptr,
                                                     npu::kAllCores, *head[kOne][size_t(b)]));
    }
    info.decode_weight_bytes = bytes + e.bytes;
    if (!draft_ids.empty()) {
      const size_t K = draft_ids.size(), rb = size_t(H) * ieb();
      draft_w.resize(K * rb);
      for (size_t i = 0; i < K; ++i) std::memcpy(&draft_w[i * rb], e.data + size_t(draft_ids[i]) * rb, rb);
      if (w8) {
        draft_w = offset128(draft_w.data(), draft_w.size());
        for (int32_t id : draft_ids) draft_s.push_back(embed_s[id]);
      }
      draft_head = std::make_unique<Conv2d>(dev, linearDesc(H, int(K), 1, w8), draft_w.data(), nullptr, npu::kAllCores);
      draft_out = npuBuffer(K * oeb());
    }

    // Buffers, bindings, programs.
    for (int k = 0; k < kPasses; ++k) {
      Pass& P = pass[k];
      if (!P.used) continue;
      const size_t M = size_t(P.M), ie = ieb(), oe = oeb();
      P.x = npuBuffer(M * size_t(std::max(H, I)) * ie);
      P.proj = npuBuffer(M * size_t(std::max(gProj, aProj)) * oe);
      P.mix = npuBuffer(M * size_t(std::max(gHeads * gDim, aHeads * aDim)) * ie);
      P.o = npuBuffer(M * size_t(H) * oe);
      P.gu = npuBuffer(M * size_t(2 * I) * oe);
      P.mid = npuBuffer(M * size_t(I) * ie);
      P.d = npuBuffer(M * size_t(H) * oe);
      P.xs.assign(M, 1.f);
      if (head_on[k]) P.logits = npuBuffer(M * size_t(V) * oe);
      for (Layer& L : layers) bindLayer(L, k);
      if (mtp) {
        bindLayer(mtp_layer, k);
        P.xcat = npuBuffer(M * size_t(2 * H) * ie);
        Conv2d& cv = *mtp_fc.conv[k];
        cv.bindInput(P.xcat.get());
        cv.bindOutput(P.o.get());
        mtp_fc_prog[k] = std::make_unique<Program>(dev, npu::kAllCores);
        mtp_fc_prog[k]->append(cv.commands());
      }
      if (P.logits) {
        std::vector<npu::TaskCommands> all;
        for (size_t b = 0; b < head[k].size(); ++b) {
          Conv2d& cv = *head[k][b];
          cv.bindInput(P.x.get());
          cv.bindOutput(P.logits.get(), b * size_t(head_block) * M * oe);
          for (const npu::TaskCommands& t : cv.commands()) all.push_back(t);
        }
        head_prog[k] = std::make_unique<Program>(dev, npu::kAllCores);
        head_prog[k]->append(all);
      }
    }

    if (draft_head) {
      draft_head->bindInput(pass[kOne].x.get());
      draft_head->bindOutput(draft_out.get());
      draft_prog = std::make_unique<Program>(dev, npu::kAllCores);
      draft_prog->append(draft_head->commands());
    }

    // CPU side.
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    first_cpu = opt.pin_threads && ncpu >= 8 ? int(ncpu) - 4 : -1;  // RK3588: cores 4..7 are the big ones
    const int threads = std::max(1, std::min(opt.threads, first_cpu >= 0 ? 4 : int(ncpu)));
    pool = std::make_unique<Pool>(threads, first_cpu);
    const size_t C = size_t(pass[kBlock].M);
    h.assign(C * H, 0.f);
    xn.assign(C * H, 0.f);
    proj.assign(C * std::max(gProj, aProj), 0.f);
    mix.assign(C * std::max(gHeads * gDim, aHeads * aDim), 0.f);
    tmp.assign(C * H, 0.f);
    gu.assign(C * 2 * I, 0.f);
    mid.assign(C * I, 0.f);
    q.assign(C * aHeads * aDim, 0.f);
    tmp_down.assign(size_t(I), 0.f);
    logits.assign(size_t(V), 0.f);
    scores.assign(size_t(threads), std::vector<float>(size_t(kAttnSpan) * size_t(aHeads / aKv)));
    cap.resize(size_t(NL));
    if (mtp) {
      hfin.assign(C * H, 0.f);
      hm.assign(C * H, 0.f);
      xcat.assign(C * 2 * H, 0.f);
      logits2.assign(2 * size_t(V), 0.f);
    }
  }

  // ---- Gated DeltaNet: one head, one token --------------------------------
  /// Reads the state copy `from` and writes copy `to` (the same one: in place).
  void gdnStep(Layer& L, const float* pr, float* out, int hd, int from, int to) {
    const int D = gDim;
    float qv[256], kv[256], vv[256];  // (head dims up to 256)
    float* dst[3] = {qv, kv, vv};
    const int K1 = convK - 1;
    for (int part = 0; part < 3; ++part)
      for (int i = 0; i < D; ++i) {
        const int c = part * gHeads * D + hd * D + i;
        const float* si = &L.conv_state[from][size_t(c) * K1];
        float* so = &L.conv_state[to][size_t(c) * K1];
        const float* w = &L.conv_w[size_t(c) * convK];
        const float x = pr[c];
        float y = w[K1] * x;
        for (int j = 0; j < K1; ++j) y += w[j] * si[j];
        for (int j = 0; j + 1 < K1; ++j) so[j] = si[j + 1];
        so[K1 - 1] = x;
        dst[part][i] = silu(y);
      }
    const float nq = dotF32(qv, qv, D), nk = dotF32(kv, kv, D);
    const float sq = 1.f / std::sqrt(nq + 1e-6f) / std::sqrt(float(D)), sk = 1.f / std::sqrt(nk + 1e-6f);
    for (int i = 0; i < D; ++i) qv[i] *= sq, kv[i] *= sk;
    const float a = pr[gQkv + gHeads * D + hd] + L.dt_bias[hd], b = pr[gQkv + gHeads * D + gHeads + hd];
    const float sp = a > 20.f ? a : std::log1p(std::exp(a));
    const float decay = std::exp(L.neg_a[hd] * sp), beta = sigmoid(b);
    // S' = decay S + k (beta (v - decay k^T S))^T; the output q^T S' =
    // decay q^T S + (q . k) delta, from the same read of S.
    const float* S = &L.state[from][size_t(hd) * D * D];
    float* So = &L.state[to][size_t(hd) * D * D];
    float kS[256], qS[256];
    std::fill(kS, kS + D, 0.f);
    std::fill(qS, qS + D, 0.f);
    for (int i = 0; i < D; ++i) {
      const float* row = S + size_t(i) * D;
      const float32x4_t ki = vdupq_n_f32(kv[i]), qi = vdupq_n_f32(qv[i]);
      for (int j = 0; j < D; j += 4) {
        const float32x4_t r = vld1q_f32(row + j);
        vst1q_f32(kS + j, vfmaq_f32(vld1q_f32(kS + j), ki, r));
        vst1q_f32(qS + j, vfmaq_f32(vld1q_f32(qS + j), qi, r));
      }
    }
    const float qk = dotF32(qv, kv, D);
    float delta[256], o[256];
    for (int j = 0; j < D; ++j) {
      delta[j] = beta * (vv[j] - decay * kS[j]);
      o[j] = decay * qS[j] + qk * delta[j];
    }
    const float32x4_t dv = vdupq_n_f32(decay);
    for (int i = 0; i < D; ++i) {
      const float* row = S + size_t(i) * D;
      float* rowo = So + size_t(i) * D;
      const float32x4_t ki = vdupq_n_f32(kv[i]);
      for (int j = 0; j < D; j += 4)
        vst1q_f32(rowo + j, vfmaq_f32(vmulq_f32(vld1q_f32(row + j), dv), ki, vld1q_f32(delta + j)));
    }
    const float r = rmsFactor(o, D, eps);
    const float* z = pr + gQkv + hd * D;
    for (int j = 0; j < D; ++j) out[hd * D + j] = o[j] * r * L.gnorm[j] * silu(z[j]);
  }

  // ---- attention: norms, RoPE, cache, then each (head, token) --------------
  void rope(float* x, int p) const {
    const int R = rotDim / 2;
    for (int i = 0; i < R; ++i) {
      const float f = float(p) * inv_freq[size_t(i)];
      const float c = std::cos(f), s = std::sin(f), a = x[i], b = x[i + R];
      x[i] = a * c - b * s;
      x[i + R] = b * c + a * s;
    }
  }

  void attention(Layer& L, int rows, int pos0) {
    const int P = aProj, D = aDim, QH = aHeads * D;
    for (int t = 0; t < rows; ++t) {
      const float* pr = &proj[size_t(t) * P];
      for (int hh = 0; hh < aHeads; ++hh) {
        float* qq = &q[(size_t(t) * aHeads + hh) * D];
        rmsnorm(pr + hh * D, L.q_norm, qq, D, eps);
        rope(qq, pos0 + t);
      }
      for (int kvh = 0; kvh < aKv; ++kvh) {
        float k[512];
        rmsnorm(pr + 2 * QH + kvh * D, L.k_norm, k, D, eps);
        rope(k, pos0 + t);
        half* kd = &L.kc[(size_t(pos0 + t) * aKv + kvh) * D];
        half* vd = &L.vc[(size_t(pos0 + t) * aKv + kvh) * D];
        const float* v = pr + 2 * QH + aKv * D + kvh * D;
        for (int i = 0; i < D; ++i) kd[i] = half(k[i]), vd[i] = half(v[i]);
      }
    }
    // Each task: one row, one key / value head and the query heads that
    // share it, over one span of kAttnSpan positions (a decode step over a
    // long context splits into several spans). The key and value rows are
    // read once for the whole group. The spans' partial softmaxes merge in
    // order; a span depends only on the positions, so a token gives the same
    // result fed alone or in a block.
    const float scale = 1.f / std::sqrt(float(D));
    const int group = aHeads / aKv;
    attn_tasks.clear();
    for (int t = 0; t < rows; ++t) {
      const int n = pos0 + t + 1;
      for (int kvh = 0; kvh < aKv; ++kvh)
        for (int j0 = 0; j0 < n; j0 += kAttnSpan) attn_tasks.push_back({t, kvh, j0, std::min(n, j0 + kAttnSpan)});
    }
    const size_t PS = size_t(group) * (D + 2);  // per task: for each head, D outputs, max, sum
    if (attn_part.size() < attn_tasks.size() * PS) attn_part.resize(attn_tasks.size() * PS);
    pool->run(int(attn_tasks.size()), [&](int task, int w) {
      const AttnTask& a = attn_tasks[size_t(task)];
      const int len = a.j1 - a.j0;
      float* sc = scores[size_t(w)].data();  // [group][len]
      const float* qg = &q[(size_t(a.t) * aHeads + size_t(a.kvh) * group) * D];
      float mx[16];
      for (int g = 0; g < group; ++g) mx[g] = -1e30f;
      for (int j = 0; j < len; ++j) {
        const half* k = &L.kc[(size_t(a.j0 + j) * aKv + a.kvh) * D];
        for (int g = 0; g < group; ++g) {
          const float v = dotF16(qg + size_t(g) * D, k, D) * scale;
          sc[size_t(g) * len + j] = v;
          mx[g] = std::max(mx[g], v);
        }
      }
      float* part = &attn_part[size_t(task) * PS];
      for (int g = 0; g < group; ++g) {
        float* p = sc + size_t(g) * len;
        double sum = 0;
        for (int j = 0; j < len; ++j) sum += (p[j] = std::exp(p[j] - mx[g]));
        part[size_t(g) * (D + 2) + D] = mx[g];
        part[size_t(g) * (D + 2) + D + 1] = float(sum);
        std::fill(part + size_t(g) * (D + 2), part + size_t(g) * (D + 2) + D, 0.f);
      }
      for (int j = 0; j < len; ++j) {
        const half* v = &L.vc[(size_t(a.j0 + j) * aKv + a.kvh) * D];
        for (int g = 0; g < group; ++g) axpyF16(part + size_t(g) * (D + 2), sc[size_t(g) * len + j], v, D);
      }
    });
    // Merge the spans of each (row, head), then the output gate.
    size_t ti = 0;
    for (int t = 0; t < rows; ++t) {
      const int n = pos0 + t + 1, spans = (n + kAttnSpan - 1) / kAttnSpan;
      for (int kvh = 0; kvh < aKv; ++kvh, ti += size_t(spans))
        for (int g = 0; g < group; ++g) {
          float m = -1e30f;
          for (int s = 0; s < spans; ++s) m = std::max(m, attn_part[(ti + s) * PS + size_t(g) * (D + 2) + D]);
          float o[512] = {};
          double sum = 0;
          for (int s = 0; s < spans; ++s) {
            const float* pp = &attn_part[(ti + s) * PS + size_t(g) * (D + 2)];
            const float f = std::exp(pp[D] - m);
            sum += double(pp[D + 1]) * f;
            for (int i = 0; i < D; ++i) o[i] += pp[i] * f;
          }
          const int hh = kvh * group + g;
          const float inv = float(1.0 / sum);
          const float* gate = &proj[size_t(t) * P + QH + hh * D];
          float* out = &mix[size_t(t) * QH + hh * D];
          for (int i = 0; i < D; ++i) out[i] = o[i] * inv * sigmoid(gate[i]);
        }
    }
  }

  // ---- NPU inputs and outputs of either precision ----------------------------
  /// `rows` rows of K floats (ld apart) into an NPU input buffer: fp16, or
  /// int8 with a scale per row (kept in P.xs for the output).
  void put(Pass& P, Buffer& b, const float* src, int ld, int rows, int K) {
    const auto t0 = Clock::now();
    putRaw(P, b, src, ld, rows, K);
    tm.io_ms += msSince(t0);
  }
  void get(Pass& P, Buffer& b, int rows, int N, const float* ws, float* dst, int ld) {
    const auto t0 = Clock::now();
    getRaw(P, b, rows, N, ws, dst, ld);
    tm.io_ms += msSince(t0);
  }
  void putRaw(Pass& P, Buffer& b, const float* src, int ld, int rows, int K) {
    if (w8)
      toNpu8(src, ld, rows, P.M, K, b.as<int8_t>(), P.xs.data());
    else
      toNpu(src, ld, rows, P.M, K, b.as<half>());
    b.syncToDevice(0, size_t(P.M) * K * ieb());
  }
  /// The NPU's output of a linear layer (`ws`: its weight scales, w8) as floats.
  void getRaw(Pass& P, Buffer& b, int rows, int N, const float* ws, float* dst, int ld) {
    b.syncFromDevice(0, size_t(P.M) * N * oeb());
    if (w8)
      fromNpu32(b.as<const float>(), P.M, rows, N, P.xs.data(), ws, dst, ld);
    else
      fromNpu(b.as<const half>(), P.M, rows, N, dst, ld);
  }
  /// x -> x R for R = diag(s) H_n / sqrt(n), in place.
  static void rotate(float* x, const float* s, int n) {
    for (int i = 0; i < n; ++i) x[i] *= s[i];
    fwht(x, n);
    const float k = 1.f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) x[i] *= k;
  }
  /// x -> x kron(O, diag(s) H_b / sqrt(b)): the down projection's input.
  void rotateDown(float* x, float* u) const {
    for (int i = 0; i < dm; ++i) rotate(x + size_t(i) * dblock, s_down, dblock);
    std::copy(x, x + size_t(dm) * dblock, u);
    for (int j = 0; j < dm; ++j) {
      float* o = x + size_t(j) * dblock;
      std::fill(o, o + dblock, 0.f);
      for (int i = 0; i < dm; ++i) {
        const float a = o_down[i * dm + j];
        const float* ui = u + size_t(i) * dblock;
        for (int c = 0; c < dblock; ++c) o[c] += a * ui[c];
      }
    }
  }
  /// A final norm, x / rms(x) times its factor g; in the rotated basis the
  /// factor acts as Q^T diag(g) Q, a transform on each side.
  void finalNorm(const float* x, float* y, const float* g) const {
    if (!rotated) {
      rmsnorm(x, g, y, H, eps);
      return;
    }
    const float r = rmsFactor(x, H, eps);
    for (int i = 0; i < H; ++i) y[i] = x[i] * r;
    fwht(y, H);
    for (int i = 0; i < H; ++i) y[i] *= g[i];
    fwht(y, H);
    const float k = 1.f / float(H);
    for (int i = 0; i < H; ++i) y[i] *= k;
  }

  void embedRow(int id, float* o) const {
    if (id < 0 || id >= V) fail("token id " + std::to_string(id) + " out of range");
    if (w8) {
      const int8_t* e = embed8 + size_t(id) * H;
      const float sc = embed_s[id];
      for (int i = 0; i < H; ++i) o[i] = float(e[i]) * sc;
    } else {
      const half* e = embed + size_t(id) * H;
      for (int i = 0; i < H; ++i) o[i] = float(e[i]);
    }
  }

  // ---- one layer over `rows` rows of the residual stream hr ----------------
  /// `spec`: a speculative step's two rows; the Gated DeltaNet writes the
  /// state after the first to the spare copy (and the second's to the live one).
  void layerForward(Layer& L, int k, int rows, int pos0, float* hr, bool spec) {
    Pass& P = pass[k];
    const int PN = L.attn ? aProj : gProj, MX = L.attn ? aHeads * aDim : gHeads * gDim;
    for (int t = 0; t < rows; ++t) rmsnorm(&hr[size_t(t) * H], L.in_norm, &xn[size_t(t) * H], H, eps);
    put(P, *P.x, xn.data(), H, rows, H);
    runProg(*L.prog[k][0]);
    get(P, *P.proj, rows, PN, L.in_proj.ws, proj.data(), PN);
    const auto c0 = Clock::now();
    if (L.attn) {
      attention(L, rows, pos0);
      tm.attention_ms += msSince(c0);
    } else {
      const int cur = L.cur, alt = 1 - cur;
      pool->run(gHeads, [&](int hd, int) {
        for (int t = 0; t < rows; ++t) {
          const int from = spec && t == 1 ? alt : cur, to = spec && t == 0 ? alt : cur;
          gdnStep(L, &proj[size_t(t) * PN], &mix[size_t(t) * MX], hd, from, to);
        }
      });
      tm.gdn_ms += msSince(c0);
    }
    if (rotated)
      for (int t = 0; t < rows; ++t) rotate(&mix[size_t(t) * MX], L.attn ? s_o : s_out, MX);
    put(P, *P.mix, mix.data(), MX, rows, MX);
    runProg(*L.prog[k][1]);
    get(P, *P.o, rows, H, L.out_proj.ws, tmp.data(), H);
    for (size_t i = 0; i < size_t(rows) * H; ++i) hr[i] += tmp[i];
    for (int t = 0; t < rows; ++t) rmsnorm(&hr[size_t(t) * H], L.post_norm, &xn[size_t(t) * H], H, eps);
    put(P, *P.x, xn.data(), H, rows, H);
    runProg(*L.prog[k][2]);
    get(P, *P.gu, rows, 2 * I, L.gate_up.ws, gu.data(), 2 * I);
    for (int t = 0; t < rows; ++t) {
      const float* g = &gu[size_t(t) * 2 * I];
      float* o = &mid[size_t(t) * I];
      for (int i = 0; i < I; ++i) o[i] = silu(g[i]) * g[I + i];
      if (rotated) rotateDown(o, tmp_down.data());
    }
    put(P, *P.mid, mid.data(), I, rows, I);
    runProg(*L.prog[k][3]);
    get(P, *P.d, rows, H, L.down.ws, tmp.data(), H);
    for (size_t i = 0; i < size_t(rows) * H; ++i) hr[i] += tmp[i];
  }

  int passFor(int rows) const { return rows == 1 ? kOne : rows == 2 && pass[kTwo].used ? kTwo : kBlock; }

  // ---- one block of rows through the main model ------------------------------
  /// Logits: every row into all_logits (a block), both rows into logits2
  /// (spec), or the last row into logits.
  void block(const int32_t* ids, int rows, float* all_logits, bool spec) {
    const int k = spec ? kTwo : passFor(rows);
    for (int t = 0; t < rows; ++t) embedRow(ids[t], &h[size_t(t) * H]);
    for (int l = 0; l < NL; ++l) {
      layerForward(layers[size_t(l)], k, rows, pos, h.data(), spec);
      if (capture) cap[size_t(l)].insert(cap[size_t(l)].end(), h.begin(), h.begin() + size_t(rows) * H);
    }
    if (capture) cap_tokens += rows;
    pos += rows;
    const bool every = (all_logits && k == kBlock) || spec;
    // After the final norm: the head's input, and (mtp) the next layer's.
    for (int t = mtp || every ? 0 : rows - 1; t < rows; ++t)
      finalNorm(&h[size_t(t) * H], mtp ? &hfin[size_t(t) * H] : &xn[size_t(t) * H], final_norm);
    const float* fin = mtp ? hfin.data() : xn.data();
    if (every) {
      Pass& P = pass[k];
      put(P, *P.x, fin, H, rows, H);
      runProg(*head_prog[k]);
      float* out = spec ? logits2.data() : all_logits;
      get(P, *P.logits, rows, V, embed_s, out, V);
      std::copy(out + size_t(rows - 1) * V, out + size_t(rows) * V, logits.begin());
      return;
    }
    Pass& P0 = pass[kOne];
    put(P0, *P0.x, fin + size_t(rows - 1) * H, H, 1, H);
    runProg(*head_prog[kOne]);
    get(P0, *P0.logits, 1, V, embed_s, logits.data(), V);
    if (all_logits) std::copy(logits.begin(), logits.end(), all_logits);
  }

  // ---- the multi-token-prediction layer --------------------------------------
  /// `n` pairs (hidden row after the final norm, the token after it) through
  /// the layer at positions mtp_pos..; with `draft`, the argmax of the last
  /// row's logits.
  int mtpRun(const float* hrows, const int32_t* toks, int n, bool draft) {
    const int C = pass[kBlock].M;
    int out = -1;
    for (int done = 0; done < n;) {
      const int rows = std::min(C, n - done), k = passFor(rows);
      for (int t = 0; t < rows; ++t) {
        float* x = &xcat[size_t(t) * 2 * H];
        embedRow(toks[done + t], tmp.data());
        rmsnorm(tmp.data(), mtp_ne, x, H, eps);
        rmsnorm(hrows + size_t(done + t) * H, mtp_nh, x + H, H, eps);
      }
      Pass& P = pass[k];
      put(P, *P.xcat, xcat.data(), 2 * H, rows, 2 * H);
      runProg(*mtp_fc_prog[k]);
      get(P, *P.o, rows, H, mtp_fc.ws, hm.data(), H);
      layerForward(mtp_layer, k, rows, mtp_pos, hm.data(), false);
      mtp_pos += rows;
      done += rows;
      if (draft && done == n) {
        finalNorm(&hm[size_t(rows - 1) * H], xn.data(), mtp_final);
        Pass& P0 = pass[kOne];
        put(P0, *P0.x, xn.data(), H, 1, H);
        if (draft_prog) {
          const int K = int(draft_ids.size());
          runProg(*draft_prog);
          get(P0, *draft_out, 1, K, draft_s.data(), tmp_logits(), K);
          out = draft_ids[size_t(std::max_element(tmp_logits(), tmp_logits() + K) - tmp_logits())];
        } else {
          runProg(*head_prog[kOne]);
          get(P0, *P0.logits, 1, V, embed_s, tmp_logits(), V);
          out = int(std::max_element(tmp_logits(), tmp_logits() + V) - tmp_logits());
        }
      }
    }
    return out;
  }
  std::vector<float> draft_logits;
  float* tmp_logits() {
    if (draft_logits.size() != size_t(V)) draft_logits.assign(size_t(V), 0.f);
    return draft_logits.data();
  }

  /// After a block of `rows` fed tokens (ids), the pairs it completes: the
  /// waiting row with ids[0], the block's rows but its last with the next
  /// id; its last row waits for the next token.
  void mtpAfterBlock(const int32_t* ids, int rows) {
    std::vector<float> hr;
    std::vector<int32_t> tk;
    if (!mtp_h.empty()) {
      hr = mtp_h;
      tk = mtp_t;
      tk.push_back(ids[0]);
    }
    for (int t = 0; t + 1 < rows; ++t) {
      hr.insert(hr.end(), &hfin[size_t(t) * H], &hfin[size_t(t + 1) * H]);
      tk.push_back(ids[t + 1]);
    }
    if (!tk.empty()) mtpRun(hr.data(), tk.data(), int(tk.size()), false);
    mtp_h.assign(&hfin[size_t(rows - 1) * H], &hfin[size_t(rows) * H]);
    mtp_t.clear();
  }

  void feed(const int32_t* ids, int n, float* all_logits) {
    if (n <= 0) fail("feed: no tokens");
    if (pos + n > opt.max_context)
      fail("context full: " + std::to_string(pos) + " + " + std::to_string(n) + " tokens past max_context " +
           std::to_string(opt.max_context));
    if (all_logits && !opt.all_logits) fail("feedAll needs LoadOptions::all_logits");
    // The caller's thread does its share of the CPU work on a big core.
    cpu_set_t saved;
    const bool pinned = first_cpu >= 0 && pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) == 0 &&
                        pinTo(first_cpu);
    const auto t0 = Clock::now();
    const int C = pass[kBlock].M;
    for (int done = 0; done < n;) {
      const int rows = std::min(C, n - done);
      block(ids + done, rows, all_logits ? all_logits + size_t(done) * V : nullptr, false);
      if (mtp) mtpAfterBlock(ids + done, rows);
      done += rows;
    }
    const double t = msSince(t0);
    if (n == 1) {
      tm.decode_ms += t;
      ++tm.decode_tokens;
    } else {
      tm.prefill_ms += t;
      tm.prefill_tokens += n;
    }
    if (pinned) pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
  }

  /// One speculative step after `cur` (sampled, not fed yet): the draft of
  /// the token after it, then cur and the draft through the model together;
  /// the sampler picks the token after cur, and when that is the draft, the
  /// one after the draft as well. Writes the new tokens to out (1 or 2;
  /// the last is not fed yet).
  int specStep(int32_t cur, Sampler& s, int32_t* out) {
    if (!mtp) fail("speculative decoding: the model has no MTP layer (or it was not loaded)");
    if (mtp_h.empty()) fail("speculative decoding: feed the prompt first");
    if (pos + 2 > opt.max_context) fail("context full");
    cpu_set_t saved;
    const bool pinned = first_cpu >= 0 && pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) == 0 &&
                        pinTo(first_cpu);
    const auto t0 = Clock::now();
    std::vector<int32_t> tk = mtp_t;
    tk.push_back(cur);
    const int32_t d = mtpRun(mtp_h.data(), tk.data(), int(tk.size()), true);
    const int32_t two[2] = {cur, d};
    block(two, 2, nullptr, true);
    const float* l0 = logits2.data();
    const float* l1 = logits2.data() + V;
    const int32_t x1 = s.pick([l0](int i) { return l0[i]; }, V);
    if (x1 >= 0) s.record(x1);
    int n;
    if (x1 == d) {
      const int32_t x2 = s.pick([l1](int i) { return l1[i]; }, V);
      if (x2 >= 0) s.record(x2);
      out[0] = d;
      out[1] = x2;
      n = 2;
      mtp_h.assign(hfin.begin(), hfin.begin() + 2 * size_t(H));
      mtp_t.assign(1, d);
      std::copy(l1, l1 + V, logits.begin());
      ++tm.spec_accepted;
    } else {
      // The draft was wrong: back to the state after cur.
      pos -= 1;
      for (Layer& L : layers)
        if (!L.attn) L.cur = 1 - L.cur;
      out[0] = x1;
      n = 1;
      mtp_h.assign(hfin.begin(), hfin.begin() + size_t(H));
      mtp_t.clear();
      std::copy(l0, l0 + V, logits.begin());
    }
    ++tm.spec_steps;
    tm.decode_ms += msSince(t0);
    tm.decode_tokens += n;
    if (pinned) pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
    return n;
  }

  void reset() {
    pos = 0;
    mtp_pos = 0;
    mtp_h.clear();
    mtp_t.clear();
    for (Layer& L : layers)
      for (int b = 0; b < 2; ++b) {
        std::fill(L.conv_state[b].begin(), L.conv_state[b].end(), 0.f);
        std::fill(L.state[b].begin(), L.state[b].end(), 0.f);
      }
  }
};

Model::Model(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Model Model::load(const std::string& dir, const LoadOptions& options) {
  if (options.max_context < 1) fail("max_context must be positive");
  if (options.prefill_chunk < 3 || options.prefill_chunk > 512) fail("prefill_chunk must be 3..512");
  auto p = std::make_unique<Impl>(npu::Device::open());
  p->opt = options;
  p->load(dir);
  return Model(std::move(p));
}

const ModelInfo& Model::info() const { return p_->info; }
void Model::reset() { p_->reset(); }
int Model::position() const { return p_->pos; }

const float* Model::feed(const int32_t* ids, int n) {
  p_->feed(ids, n, nullptr);
  return p_->logits.data();
}

void Model::feedAll(const int32_t* ids, int n, float* logits) {
  if (!logits) fail("feedAll: no output");
  p_->feed(ids, n, logits);
}

int Model::speculativeStep(int32_t cur, Sampler& sampler, int32_t* out) { return p_->specStep(cur, sampler, out); }
const float* Model::logits() const { return p_->logits.data(); }

void Model::captureLayers(bool on) {
  p_->capture = on;
  if (on) {
    for (auto& c : p_->cap) c.clear();
    p_->cap_tokens = 0;
  }
}

const std::vector<float>& Model::layerOutputs() const {
  p_->cap_flat.clear();
  for (const auto& c : p_->cap) p_->cap_flat.insert(p_->cap_flat.end(), c.begin(), c.end());
  return p_->cap_flat;
}

int Model::capturedTokens() const { return p_->cap_tokens; }
Timing Model::timing() const { return p_->tm; }
void Model::resetTiming() { p_->tm = Timing(); }

}  // namespace rcdl::llm

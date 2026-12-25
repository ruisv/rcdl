// SPDX-License-Identifier: Apache-2.0
//
// The decode step of a hybrid language model (Qwen3.5-0.8B's shapes: 24
// layers, 18 Gated DeltaNet and 6 gated attention, hidden 1024, MLP 3584,
// vocabulary 248320) on the open NPU backend with random weights: how long
// a token takes, where the time goes, and how close the weight stream comes
// to the DDR's bandwidth. Every linear layer runs on the NPU, all three
// cores, each core a third of the output channels; the recurrent and
// attention parts run on the CPU in float32, as a real engine would run
// them (the numbers they produce mean nothing: the weights are random).
//
//   llm_decode_bench [--prec fp16|w8] [--mode chain|split] [--tokens N]
//                    [--warmup N] [--ctx N] [--threads N] [--layers N]
//                    [--no-head]
//
// --mode chain: two NPU submissions a layer, the input projection, then the
//   output projection and the whole MLP chained (residual additions and the
//   SwiGLU product fused into the convolutions; the norm in between is not
//   modelled). split: four a layer, the CPU between every two linear layers
//   (what an fp32 norm and a per-token int8 scale for every input need).
// --prec w8: int8 weights per output channel and an int8 input per token
//   (its scale computed on the CPU where the CPU hands the NPU its input).
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

#if defined(__ANDROID__)
// RCDL-Android: bionic has no pthread_{get,set}affinity_np; on bionic pthread_t is the tid.
static inline int pthread_getaffinity_np(pthread_t th, size_t sz, cpu_set_t* set) {
  return sched_getaffinity(static_cast<pid_t>(th), sz, set);
}
static inline int pthread_setaffinity_np(pthread_t th, size_t sz, const cpu_set_t* set) {
  return sched_setaffinity(static_cast<pid_t>(th), sz, set);
}
#endif

using namespace rcdl::npu;
using Clock = std::chrono::steady_clock;

namespace {

// Qwen3.5-0.8B (text).
constexpr int kHidden = 1024, kMlp = 3584, kVocab = 248320;
constexpr int kGdnHeads = 16, kGdnDim = 128, kGdnQkv = 3 * kGdnHeads * kGdnDim;  // 6144
constexpr int kGdnProj = kGdnQkv + kGdnHeads * kGdnDim + 2 * kGdnHeads;       // 8224: qkv | z | a | b
constexpr int kAttnHeads = 8, kKvHeads = 2, kAttnDim = 256;
constexpr int kAttnProj = 2 * kAttnHeads * kAttnDim + 2 * kKvHeads * kAttnDim;  // 5120: q | gate | k | v
constexpr int kConvK = 4;

double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint64_t next() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}
float uniform() { return float(next() >> 40) / float(1 << 24) * 2.f - 1.f; }  // [-1, 1)

// ---- a small pool of CPU workers on the big cores --------------------------

void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

class Pool {
 public:
  explicit Pool(int n) : n_(n) {
    for (int i = 1; i < n; ++i)
      th_.emplace_back([this, i] {
        pin(4 + i);
        int seen = 0;
        for (;;) {
          int g;
          while ((g = gen_.load(std::memory_order_acquire)) == seen) std::this_thread::yield();
          seen = g;
          if (stop_) return;
          work(i);
          done_.fetch_add(1, std::memory_order_acq_rel);
        }
      });
  }
  ~Pool() {
    stop_ = true;
    gen_.fetch_add(1);
    for (auto& t : th_) t.join();
  }
  /// fn(i) for i in [0, count), spread over the workers; returns when all are done.
  void run(int count, const std::function<void(int)>& fn) {
    fn_ = &fn;
    count_ = count;
    done_.store(0);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    work(0);
    while (done_.load(std::memory_order_acquire) != n_ - 1) std::this_thread::yield();
  }

 private:
  void work(int w) {
    for (int i = w; i < count_; i += n_) (*fn_)(i);
  }
  int n_;
  std::vector<std::thread> th_;
  std::atomic<int> gen_{0}, done_{0};
  const std::function<void(int)>* fn_ = nullptr;
  int count_ = 0;
  bool stop_ = false;
};

// ---- CPU kernels (float32) --------------------------------------------------

float silu(float x) { return x / (1.f + std::exp(-x)); }

void rmsnorm(const float* x, const float* w, float* y, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
  const float r = 1.f / std::sqrt(float(s / n) + 1e-6f);
  for (int i = 0; i < n; ++i) y[i] = x[i] * r * (1.f + w[i]);
}

/// One token's activation for the NPU: fp16, or int8 with its own scale
/// (maxabs / 127, the per-token dynamic quantization). Returns the scale.
float toNpu(const float* x, Buffer& b, int n, bool fp16) {
  if (fp16) {
    __fp16* p = b.as<__fp16>();
    for (int i = 0; i < n; ++i) p[i] = __fp16(x[i]);
    b.syncToDevice(0, size_t(n) * 2);
    return 1.f;
  }
  float m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  const float s = m > 0 ? m / 127.f : 1.f, inv = 1.f / s;
  int8_t* p = b.as<int8_t>();
  for (int i = 0; i < n; ++i) p[i] = int8_t(std::lround(std::clamp(x[i] * inv, -127.f, 127.f)));
  b.syncToDevice(0, size_t(n));
  return s;
}

void fromNpu(const Buffer& b, float* x, int n, bool fp16, float scale) {
  b.syncFromDevice(0, size_t(n) * (fp16 ? 2 : 1));
  if (fp16) {
    const __fp16* p = b.as<const __fp16>();
    for (int i = 0; i < n; ++i) x[i] = float(p[i]);
  } else {
    const int8_t* p = b.as<const int8_t>();
    for (int i = 0; i < n; ++i) x[i] = float(p[i]) * scale;
  }
}

struct GdnState {
  std::vector<float> conv_w, conv_state;  // [6144][4], [6144][3]
  std::vector<float> state;               // [16][128 k][128 v]
  std::vector<float> a_log, dt_bias, norm_w;
  GdnState() : conv_w(size_t(kGdnQkv) * kConvK), conv_state(size_t(kGdnQkv) * (kConvK - 1), 0.f),
               state(size_t(kGdnHeads) * kGdnDim * kGdnDim, 0.f), a_log(kGdnHeads), dt_bias(kGdnHeads),
               norm_w(kGdnDim) {
    for (float& v : conv_w) v = uniform() * 0.5f;
    for (float& v : a_log) v = uniform();
    for (float& v : dt_bias) v = uniform();
    for (float& v : norm_w) v = 1.f + 0.1f * uniform();
  }
};

/// One head of a Gated DeltaNet decode step: the causal convolution of its
/// q, k and v channels (state rolled), SiLU, L2-normalised q and k, the
/// decay and write strength, the delta-rule update of its 128 x 128 state
/// in place, the readout, and the gated RMSNorm.
void gdnHead(GdnState& L, const float* proj, float* out, int h) {
  float q[kGdnDim], k[kGdnDim], v[kGdnDim];
  float* dst[3] = {q, k, v};
  for (int part = 0; part < 3; ++part)
    for (int i = 0; i < kGdnDim; ++i) {
      const int c = part * kGdnHeads * kGdnDim + h * kGdnDim + i;
      float* st = &L.conv_state[size_t(c) * (kConvK - 1)];
      const float* w = &L.conv_w[size_t(c) * kConvK];
      const float x = proj[c];
      const float y = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * x;
      st[0] = st[1];
      st[1] = st[2];
      st[2] = x;
      dst[part][i] = silu(y);
    }
  float nq = 0, nk = 0;
  for (int i = 0; i < kGdnDim; ++i) nq += q[i] * q[i], nk += k[i] * k[i];
  const float sq = 1.f / (std::sqrt(nq + 1e-6f) * std::sqrt(float(kGdnDim))), sk = 1.f / std::sqrt(nk + 1e-6f);
  for (int i = 0; i < kGdnDim; ++i) q[i] *= sq, k[i] *= sk;
  const float a = proj[kGdnQkv + kGdnHeads * kGdnDim + h], b = proj[kGdnQkv + kGdnHeads * kGdnDim + kGdnHeads + h];
  const float sp = a + L.dt_bias[size_t(h)] > 20.f ? a + L.dt_bias[size_t(h)] : std::log1p(std::exp(a + L.dt_bias[size_t(h)]));
  const float decay = std::exp(-std::exp(L.a_log[size_t(h)]) * sp), beta = 1.f / (1.f + std::exp(-b));
  // One pass reads the state for k^T S and q^T S; the second writes
  // S' = decay S + k (beta (v - decay k^T S))^T, and q^T S' follows from
  // the first pass: decay q^T S + (q . k) delta.
  float* S = &L.state[size_t(h) * kGdnDim * kGdnDim];
  float kS[kGdnDim] = {}, qS[kGdnDim] = {};
  for (int i = 0; i < kGdnDim; ++i) {
    const float* row = S + size_t(i) * kGdnDim;
    for (int j = 0; j < kGdnDim; ++j) kS[j] += k[i] * row[j], qS[j] += q[i] * row[j];
  }
  float qk = 0;
  for (int i = 0; i < kGdnDim; ++i) qk += q[i] * k[i];
  float delta[kGdnDim], o[kGdnDim];
  for (int j = 0; j < kGdnDim; ++j) {
    delta[j] = beta * (v[j] - decay * kS[j]);
    o[j] = decay * qS[j] + qk * delta[j];
  }
  for (int i = 0; i < kGdnDim; ++i) {
    float* row = S + size_t(i) * kGdnDim;
    for (int j = 0; j < kGdnDim; ++j) row[j] = decay * row[j] + k[i] * delta[j];
  }
  float s2 = 0;
  for (int j = 0; j < kGdnDim; ++j) s2 += o[j] * o[j];
  const float r = 1.f / std::sqrt(s2 / kGdnDim + 1e-6f);
  const float* z = proj + kGdnQkv + h * kGdnDim;
  for (int j = 0; j < kGdnDim; ++j) out[h * kGdnDim + j] = o[j] * r * L.norm_w[size_t(j)] * silu(z[j]);
}

struct AttnState {
  std::vector<__fp16> kc, vc;  // [ctx][2][256]
  std::vector<float> qn, kn;   // per-head norm weights
  int len = 0;
  AttnState(int ctx) : kc(size_t(ctx) * kKvHeads * kAttnDim), vc(kc.size()), qn(kAttnDim), kn(kAttnDim) {
    for (size_t i = 0; i < kc.size(); ++i) kc[i] = __fp16(uniform()), vc[i] = __fp16(uniform());
    for (float& v : qn) v = 0.1f * uniform();
    for (float& v : kn) v = 0.1f * uniform();
  }
};

void rope(float* x, int pos) {  // the first 64 of 256 dimensions, rotate-half, theta 1e7
  constexpr int R = 64;
  for (int i = 0; i < R / 2; ++i) {
    const float f = float(pos) * std::pow(1e7f, -2.f * float(i) / R);
    const float c = std::cos(f), s = std::sin(f), a = x[i], b = x[i + R / 2];
    x[i] = a * c - b * s;
    x[i + R / 2] = b * c + a * s;
  }
}

/// One query head of a gated attention decode step over the cache.
void attnHead(AttnState& L, const float* proj, float* out, int h, int ctx) {
  float q[kAttnDim];
  rmsnorm(proj + h * kAttnDim, L.qn.data(), q, kAttnDim);
  rope(q, L.len);
  const int kv = h / (kAttnHeads / kKvHeads);
  std::vector<float> p(static_cast<size_t>(ctx));
  float m = -1e30f;
  for (int t = 0; t < ctx; ++t) {
    const __fp16* kt = &L.kc[(size_t(t) * kKvHeads + kv) * kAttnDim];
    float s = 0;
    for (int i = 0; i < kAttnDim; ++i) s += q[i] * float(kt[i]);
    p[size_t(t)] = s * (1.f / 16.f);
    m = std::max(m, p[size_t(t)]);
  }
  float sum = 0;
  for (int t = 0; t < ctx; ++t) sum += (p[size_t(t)] = std::exp(p[size_t(t)] - m));
  float o[kAttnDim] = {};
  for (int t = 0; t < ctx; ++t) {
    const __fp16* vt = &L.vc[(size_t(t) * kKvHeads + kv) * kAttnDim];
    const float w = p[size_t(t)] / sum;
    for (int i = 0; i < kAttnDim; ++i) o[i] += w * float(vt[i]);
  }
  const float* gate = proj + kAttnHeads * kAttnDim + h * kAttnDim;
  for (int i = 0; i < kAttnDim; ++i) out[h * kAttnDim + i] = o[i] / (1.f + std::exp(-gate[i]));
}

// ---- NPU linear layers ------------------------------------------------------

struct Linear {
  std::unique_ptr<Conv2d> conv;
  size_t bytes = 0;  // weight bytes read per token
};

/// A K -> N linear layer of random weights on all three cores, reading `in`
/// and writing `out` (one token: the NPU layout is the plain vector). Fused:
/// act SiLU, or an addend `add` (added, or multiplied with `mul`, fp16).
Linear linear(const Device& dev, bool fp16, int K, int N, Buffer& in, Buffer& out, bool act_silu = false,
              Buffer* add = nullptr, bool mul = false) {
  Conv2dDesc d;
  d.in_h = 1;
  d.in_w = 1;
  d.in_c = K;
  d.out_c = N;
  d.kernel_h = d.kernel_w = 1;
  d.fp16 = fp16;
  if (act_silu) d.activation = Activation::kSilu;
  if (add) {
    d.add = true;
    d.add_mul = fp16 && mul;
  }
  Linear L;
  const size_t n = size_t(K) * N;
  const float ws = 1.f / std::sqrt(float(K));
  if (fp16) {
    std::vector<uint16_t> w(n);
    uint16_t table[256];
    for (int i = 0; i < 256; ++i) table[i] = toHalf((float(i) - 127.5f) / 73.6f * ws);  // ~N(0, ws)-ish spread
    for (size_t i = 0; i < n; i += 8) {
      uint64_t r = next();
      for (size_t j = 0; j < 8 && i + j < n; ++j, r >>= 8) w[i + j] = table[r & 255];
    }
    std::vector<float> bias(size_t(N), 0.f);
    L.conv = std::make_unique<Conv2d>(dev, d, reinterpret_cast<const uint8_t*>(w.data()),
                                      reinterpret_cast<const int32_t*>(bias.data()), kAllCores);
    L.bytes = n * 2;
  } else {
    d.input = {4.f / 127.f, 128};
    d.output = {4.f / 127.f, 128};
    d.weight = {1.f, 128};
    d.weight_scales.assign(size_t(N), ws * 3.f / 127.f);
    if (add) d.addend = {4.f / 127.f, 128};
    std::vector<uint8_t> w(n);
    for (size_t i = 0; i < n; i += 8) {
      uint64_t r = next();
      for (size_t j = 0; j < 8 && i + j < n; ++j, r >>= 8) w[i + j] = uint8_t(std::clamp(int(r & 255), 1, 255));
    }
    L.conv = std::make_unique<Conv2d>(dev, d, w.data(), nullptr, kAllCores);
    L.bytes = n;
  }
  L.conv->bindInput(&in);
  L.conv->bindOutput(&out);
  if (add) L.conv->bindAddend(add);
  return L;
}

std::unique_ptr<Buffer> act(const Device& dev, int channels) {
  auto b = std::make_unique<Buffer>(dev, size_t(channels + 64) * 4 + 4096, Buffer::kCacheable, 7u);
  std::memset(b->data(), 0, b->size());
  b->syncToDevice();
  return b;
}

struct Seg {
  std::unique_ptr<Program> prog;
  std::vector<double> t;  // per token, microseconds (wall)
  std::vector<double> hw;
};

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  bool fp16 = true, chain = true, head = true;
  int tokens = 32, warmup = 4, ctx = 512, threads = 4, layers = 24;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--prec") fp16 = val() != "w8";
    else if (a == "--mode") chain = val() != "split";
    else if (a == "--tokens") tokens = std::atoi(val().c_str());
    else if (a == "--warmup") warmup = std::atoi(val().c_str());
    else if (a == "--ctx") ctx = std::atoi(val().c_str());
    else if (a == "--threads") threads = std::atoi(val().c_str());
    else if (a == "--layers") layers = std::atoi(val().c_str());
    else if (a == "--no-head") head = false;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  pin(4);
  Device dev = Device::open();
  const auto t_build = Clock::now();

  // Activation buffers, shared by every layer (one token at a time).
  auto x_in = act(dev, kHidden), proj = act(dev, kGdnProj), mix = act(dev, 2 * kHidden), resid = act(dev, kHidden),
       resid2 = act(dev, kHidden), gate = act(dev, kMlp), gu = act(dev, 2 * kMlp), hmid = act(dev, kMlp),
       logits = act(dev, kVocab);

  struct Layer {
    bool attn = false;
    Linear in_proj, out_proj, gate, up, down, gate_up;
    Seg A, B, B2, B3;
    std::unique_ptr<GdnState> gdn;
    std::unique_ptr<AttnState> att;
  };
  std::vector<Layer> L(static_cast<size_t>(layers));
  size_t weight_bytes = 0;
  for (int l = 0; l < layers; ++l) {
    Layer& y = L[size_t(l)];
    y.attn = l % 4 == 3;
    const int P = y.attn ? kAttnProj : kGdnProj;
    y.in_proj = linear(dev, fp16, kHidden, P, *x_in, *proj);
    y.A.prog = std::make_unique<Program>(dev, kAllCores);
    y.A.prog->append(y.in_proj.conv->commands());
    weight_bytes += y.in_proj.bytes;
    if (chain) {
      y.out_proj = linear(dev, fp16, 2 * kHidden, kHidden, *mix, *resid2, false, resid.get());
      y.gate = linear(dev, fp16, kHidden, kMlp, *resid2, *gate, true);
      y.up = linear(dev, fp16, kHidden, kMlp, *resid2, *hmid, false, gate.get(), true);
      y.down = linear(dev, fp16, kMlp, kHidden, *hmid, *resid, false, resid2.get());
      y.B.prog = std::make_unique<Program>(dev, kAllCores);
      for (Linear* x : {&y.out_proj, &y.gate, &y.up, &y.down}) {
        y.B.prog->append(x->conv->commands());
        weight_bytes += x->bytes;
      }
    } else {
      y.out_proj = linear(dev, fp16, 2 * kHidden, kHidden, *mix, *resid2);
      y.gate_up = linear(dev, fp16, kHidden, 2 * kMlp, *x_in, *gu);
      y.down = linear(dev, fp16, kMlp, kHidden, *hmid, *resid2);
      for (auto [s, x] : {std::pair{&y.B, &y.out_proj}, std::pair{&y.B2, &y.gate_up}, std::pair{&y.B3, &y.down}}) {
        s->prog = std::make_unique<Program>(dev, kAllCores);
        s->prog->append(x->conv->commands());
        weight_bytes += x->bytes;
      }
    }
    if (y.attn) y.att = std::make_unique<AttnState>(ctx);
    else y.gdn = std::make_unique<GdnState>();
    std::fprintf(stderr, "\rbuilt layer %d/%d", l + 1, layers);
  }
  // The vocabulary head in 8 blocks of 31040 outputs (one submission): a
  // convolution's weights are one buffer, and 254 M weights in one would
  // take a 512 MB (int8) or 1 GB (fp16) range of the NPU's 4 GB.
  constexpr int kHeadBlocks = 8, kHeadBlock = kVocab / kHeadBlocks;
  std::vector<Linear> lm;
  size_t lm_bytes = 0;
  Seg H;
  if (head) {
    H.prog = std::make_unique<Program>(dev, kAllCores);
    std::vector<TaskCommands> all;  // (one step: the blocks are independent)
    for (int b = 0; b < kHeadBlocks; ++b) {
      lm.push_back(linear(dev, fp16, kHidden, kHeadBlock, *x_in, *logits));
      lm.back().conv->bindOutput(logits.get(), size_t(b) * kHeadBlock * (fp16 ? 2 : 1));
      for (const TaskCommands& t : lm.back().conv->commands()) all.push_back(t);
      lm_bytes += lm.back().bytes;
    }
    H.prog->append(all);
    weight_bytes += lm_bytes;
  }
  std::fprintf(stderr, "\rbuilt %d layers%s in %.1f s, %.1f MB of weights\n", layers, head ? " + head" : "",
               us(t_build, Clock::now()) / 1e6, weight_bytes / 1e6);

  Pool pool(threads);
  std::vector<float> h(kHidden), xn(kHidden), pr(kGdnProj), o(2 * kHidden), g(2 * kMlp), mid(kMlp),
      tmp(kHidden), lg(kVocab);
  std::vector<float> norm_w(kHidden, 0.f);
  for (float& v : h) v = uniform();
  std::vector<double> t_tok, t_cpu, t_npu, t_gdn, t_attn, t_head;
  const float s_out = 4.f / 127.f;

  auto runSeg = [&](Seg& s, double& npu) {
    const auto a = Clock::now();
    s.prog->run();
    const double t = us(a, Clock::now());
    npu += t;
    s.t.push_back(t);
    s.hw.push_back(s.prog->lastHwUs());
  };

  for (int tok = 0; tok < warmup + tokens; ++tok) {
    const bool rec = tok >= warmup;
    double npu = 0, gdn = 0, attn = 0, hd = 0;
    const auto t0 = Clock::now();
    for (int l = 0; l < layers; ++l) {
      Layer& y = L[size_t(l)];
      // The residual stream into the layer's input norm and projection.
      if (chain && l > 0) fromNpu(*resid, h.data(), kHidden, fp16, s_out);
      rmsnorm(h.data(), norm_w.data(), xn.data(), kHidden);
      toNpu(xn.data(), *x_in, kHidden, fp16);
      if (chain && l == 0) toNpu(h.data(), *resid, kHidden, fp16);  // (the residual the out projection adds to)
      runSeg(y.A, npu);
      const int P = y.attn ? kAttnProj : kGdnProj;
      fromNpu(*proj, pr.data(), P, fp16, s_out);
      const auto c0 = Clock::now();
      if (y.attn) {
        AttnState& S = *y.att;
        // (over the whole cache, `ctx` positions, whatever the token's index)
        pool.run(kAttnHeads, [&](int hh) { attnHead(S, pr.data(), o.data(), hh, ctx); });
        ++S.len;
        attn += us(c0, Clock::now());
      } else {
        GdnState& S = *y.gdn;
        pool.run(kGdnHeads, [&](int hh) { gdnHead(S, pr.data(), o.data(), hh); });
        gdn += us(c0, Clock::now());
      }
      toNpu(o.data(), *mix, 2 * kHidden, fp16);
      if (chain) {
        runSeg(y.B, npu);
      } else {
        runSeg(y.B, npu);
        fromNpu(*resid2, tmp.data(), kHidden, fp16, s_out);
        for (int i = 0; i < kHidden; ++i) h[size_t(i)] += tmp[size_t(i)];
        rmsnorm(h.data(), norm_w.data(), xn.data(), kHidden);
        toNpu(xn.data(), *x_in, kHidden, fp16);
        runSeg(y.B2, npu);
        fromNpu(*gu, g.data(), 2 * kMlp, fp16, s_out);
        for (int i = 0; i < kMlp; ++i) mid[size_t(i)] = silu(g[size_t(i)]) * g[size_t(kMlp + i)];
        toNpu(mid.data(), *hmid, kMlp, fp16);
        runSeg(y.B3, npu);
        fromNpu(*resid2, tmp.data(), kHidden, fp16, s_out);
        for (int i = 0; i < kHidden; ++i) h[size_t(i)] += tmp[size_t(i)];
      }
    }
    if (head) {
      if (chain) fromNpu(*resid, h.data(), kHidden, fp16, s_out);
      rmsnorm(h.data(), norm_w.data(), xn.data(), kHidden);
      toNpu(xn.data(), *x_in, kHidden, fp16);
      runSeg(H, npu);
      const auto c0 = Clock::now();
      logits->syncFromDevice(0, size_t(kVocab) * (fp16 ? 2 : 1));
      int best = 0;
      if (fp16) {
        const __fp16* p = logits->as<const __fp16>();
        for (int i = 1; i < kVocab; ++i) best = p[i] > p[best] ? i : best;
      } else {
        const int8_t* p = logits->as<const int8_t>();
        for (int i = 1; i < kVocab; ++i) best = p[i] > p[best] ? i : best;
      }
      hd = us(c0, Clock::now());
      h[size_t(best % kHidden)] += 1e-3f;  // (the next token's embedding, notionally)
    }
    const double total = us(t0, Clock::now());
    if (rec) {
      t_tok.push_back(total);
      t_npu.push_back(npu);
      t_cpu.push_back(total - npu);
      t_gdn.push_back(gdn);
      t_attn.push_back(attn);
      t_head.push_back(hd);
    }
  }

  const double tok = median(t_tok);
  int segs = 0;
  double seg_sum = 0, seg_hw = 0;
  std::printf("%s %s, %d layers%s, ctx %d, %d threads, %d tokens after %d\n", fp16 ? "fp16" : "w8",
              chain ? "chain" : "split", layers, head ? " + head" : "", ctx, threads, tokens, warmup);
  auto line = [&](const char* name, std::vector<Seg*> ss, size_t bytes) {
    std::vector<double> all, hw;
    for (Seg* s : ss)
      for (size_t i = size_t(s->t.size()) - size_t(tokens); i < s->t.size(); ++i) all.push_back(s->t[i]), hw.push_back(s->hw[i]);
    if (all.empty()) return;
    const double m = median(all), mh = median(hw);
    segs += int(ss.size());
    seg_sum += m * double(ss.size());
    seg_hw += mh * double(ss.size());
    std::printf("  %-24s x%-3zu median %8.1f us (driver %8.1f)  %6.1f GB/s\n", name, ss.size(), m, mh,
                bytes ? double(bytes) / double(ss.size()) / m / 1e3 : 0.0);
  };
  std::vector<Seg*> gA, aA, gB, aB, gB2, gB3;
  size_t bgA = 0, baA = 0, bB = 0, bB2 = 0, bB3 = 0;
  for (Layer& y : L) {
    (y.attn ? aA : gA).push_back(&y.A);
    (y.attn ? baA : bgA) += y.in_proj.bytes;
    gB.push_back(&y.B);
    bB += chain ? y.out_proj.bytes + y.gate.bytes + y.up.bytes + y.down.bytes : y.out_proj.bytes;
    if (!chain) {
      gB2.push_back(&y.B2);
      gB3.push_back(&y.B3);
      bB2 += y.gate_up.bytes;
      bB3 += y.down.bytes;
    }
  }
  line("GDN in_proj 1024->8224", gA, bgA);
  line("attn qkv 1024->5120", aA, baA);
  line(chain ? "out_proj + MLP" : "out_proj 2048->1024", gB, bB);
  if (!chain) {
    line("gate|up 1024->7168", gB2, bB2);
    line("down 3584->1024", gB3, bB3);
  }
  if (head) line("lm_head 1024->248320", {&H}, lm_bytes);
  std::printf("  NPU submissions per token %d: %.2f ms wall, %.2f ms in the driver\n", segs, seg_sum / 1e3,
              seg_hw / 1e3);
  std::printf("  CPU: GDN %.2f ms, attention %.2f ms, head argmax %.2f ms, everything off the NPU %.2f ms\n",
              median(t_gdn) / 1e3, median(t_attn) / 1e3, median(t_head) / 1e3, median(t_cpu) / 1e3);
  std::printf("  token: median %.2f ms (min %.2f) = %.2f tok/s; %.1f MB of weights -> %.1f GB/s effective\n",
              tok / 1e3, *std::min_element(t_tok.begin(), t_tok.end()) / 1e3, 1e6 / tok, weight_bytes / 1e6,
              double(weight_bytes) / tok / 1e3);
  return 0;
}

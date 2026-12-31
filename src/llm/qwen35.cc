// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.5 (text): 24 layers of [Gated DeltaNet x 3, gated attention] on the
// open NPU backend. Every linear layer is a 1x1 fp16 convolution on all the
// NPU cores (the token's K channels as one pixel, or a block of tokens as a
// row of pixels); each has two sets of commands over one copy of its weights,
// one for a single token and one for a block of LoadOptions::prefill_chunk.
// The CPU does the rest in float32: the norms and the residual stream, the
// Gated DeltaNet's causal convolution and its delta-rule state (16 heads of
// 128 x 128 per layer), the attention over a float16 key / value cache, and
// the SwiGLU product. A layer is four NPU submissions: the input projection,
// the output projection, the MLP's gate and up projection, its down
// projection, with the CPU work between them.
//
// The same engine runs dense Qwen3 (attention layers only) and LiquidAI's
// LFM3: short gated convolution layers (B x through a causal depthwise
// convolution, times C) beside global and sliding-window attention layers
// with a sigmoid gate per head, a rotary table per layer type, and each
// block's output normed again before it joins the residual stream.
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(__ANDROID__)
// RCDL-Android: bionic has no pthread_{get,set}affinity_np; on bionic pthread_t is the tid.
static inline int pthread_getaffinity_np(pthread_t th, size_t sz, cpu_set_t* set) {
  return sched_getaffinity(static_cast<pid_t>(th), sz, set);
}
static inline int pthread_setaffinity_np(pthread_t th, size_t sz, const cpu_set_t* set) {
  return sched_setaffinity(static_cast<pid_t>(th), sz, set);
}
#endif

#include "../npu/cpu_ops.h"
#include "attention_layout.h"
#include "cpu_kernels.h"
#include "json.h"
#include "ksplit.h"
#include "link.h"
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

/// Floats on whole cache lines (the working buffers: 16 bytes off one, as a large std::vector
/// starts, the Gated DeltaNet's recurrence takes 1.4 times as long on an RK3576's A72 cores).
using LineVec = npu::cpu::Floats;

// ---- worker threads --------------------------------------------------------

bool pinTo(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

/// The calling thread on `cpu` (below 0: where it is) while this lives; its own CPUs again after,
/// also when an error leaves the scope: the thread is the caller's, and what it starts inherits them.
class CallerPin {
 public:
  explicit CallerPin(int cpu)
      : pinned_(cpu >= 0 && pthread_getaffinity_np(pthread_self(), sizeof(saved_), &saved_) == 0 && pinTo(cpu)) {}
  ~CallerPin() {
    if (pinned_) pthread_setaffinity_np(pthread_self(), sizeof(saved_), &saved_);
  }
  CallerPin(const CallerPin&) = delete;
  CallerPin& operator=(const CallerPin&) = delete;

 private:
  cpu_set_t saved_;
  bool pinned_;
};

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

// ---- attention over a span of keys ---------------------------------------------
//
// The key / value cache is kept in tiles of 16: keys transposed, [j/16][d][16], so that a
// vector's lanes run over keys; values [d/16][j][16]. A span's scores and weighted values are
// small matrix products over tiles of 4 query vectors x 16 keys (or 16 dims), each output a
// sequential sum over d (or j) in a fixed order. So a query vector gets the same bits however
// many others share its tile, and whether the tiles are read as float16 directly (a decode step)
// or first converted to float32 once for many query vectors (a prompt block): fp16 -> fp32 is
// exact.

/// e^x, float32 (x at or below about 88): 2^n p(r), r in [-ln2/2, ln2/2], p a degree-6
/// polynomial (relative error about 2e-7). Below -87.3, e^-87.3.
inline float32x4_t vexpq(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.f));
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.f / 720);
  p = vfmaq_f32(vdupq_n_f32(1.f / 120), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f / 24), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f / 6), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

/// e^x for results stored as float16: a degree-4 polynomial (relative error about 4e-5, well
/// inside float16's 2.4e-4 rounding).
inline float32x4_t vexpq16(float32x4_t x) {
  x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.f / 24);
  p = vfmaq_f32(vdupq_n_f32(1.f / 6), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

/// silu(x) = x / (1 + e^-x) and sigmoid(x) = 1 / (1 + e^-x), four at a time (vexpq's precision).
/// The cheaper degree-4 exponential was tried and reverted: its 4e-5 relative error drifts the
/// coordinate tokens (the LM head's argmax flips neighbours over ~50 layers), changing 89/130
/// COCO benchmark responses.
inline float32x4_t vsiluq(float32x4_t x) { return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(x)))); }
/// gelu(x) = x * 0.5 * (1 + erf(x / sqrt(2))) (the exact erf activation of Spark's MLP).
inline float gelu_f(float x) { return 0.5f * x * (1.f + std::erff(x * 0.7071067811865475244f)); }
inline float32x4_t vgeluq(float32x4_t x) {
  alignas(16) float v[4];
  vst1q_f32(v, x);
  for (int i = 0; i < 4; ++i) v[i] = gelu_f(v[i]);
  return vld1q_f32(v);
}
/// One row of the MLP's gated product, out[i] = act(gate[i]) up[i], act gelu or silu. Functions of their
/// own on plain pointers, the activation chosen outside the loop: erff's call beside vsiluq, or the
/// caller's captures, would cost register spills and reloads for each four values.
template <bool Gelu>
inline float32x4_t vmlpact(float32x4_t x) {
  if constexpr (Gelu)
    return vgeluq(x);
  else
    return vsiluq(x);
}
/// From the W8 accumulators as the NPU wrote them ([channel / 4][M][4], gate then up; acc at the row):
/// each times xs and its channel's weight scale.
template <bool Gelu>
[[gnu::noinline]] void mlpGateW8(const float* acc, size_t M, float xs, const float* ws, int I, float* out) {
  const size_t step = M * 4;
  const float *g = acc, *u = acc + size_t(I / 4) * step, *wu = ws + I;
  for (int i = 0; i < I; i += 4, g += step, u += step) {
    const float32x4_t gv = vmulq_f32(vmulq_n_f32(vld1q_f32(g), xs), vld1q_f32(ws + i));
    const float32x4_t uv = vmulq_f32(vmulq_n_f32(vld1q_f32(u), xs), vld1q_f32(wu + i));
    vst1q_f32(out + i, vmulq_f32(vmlpact<Gelu>(gv), uv));
  }
}
/// mlpGateW8 over rows t0 .. t1 of a block (their scales in xs), 16 channels of every row before the next.
template <bool Gelu>
[[gnu::noinline]] void mlpGateW8Rows(const float* acc, size_t M, const float* xs, const float* ws, int I, int t0, int t1,
                                     float* out) {
  const float* wu = ws + I;
  int i = 0;
  for (; i + 16 <= I; i += 16) {
    const float *pg = acc + size_t(i / 4) * M * 4, *pu = acc + size_t((I + i) / 4) * M * 4;
    for (int t = t0; t < t1; ++t) {
      float* o = out + size_t(t) * size_t(I) + i;
      for (int j = 0; j < 4; ++j) {
        const size_t at = (size_t(j) * M + size_t(t)) * 4;
        const float32x4_t gv = vmulq_f32(vmulq_n_f32(vld1q_f32(pg + at), xs[t]), vld1q_f32(ws + i + 4 * j));
        const float32x4_t uv = vmulq_f32(vmulq_n_f32(vld1q_f32(pu + at), xs[t]), vld1q_f32(wu + i + 4 * j));
        vst1q_f32(o + 4 * j, vmulq_f32(vmlpact<Gelu>(gv), uv));
      }
    }
  }
  for (; i < I; i += 4)
    for (int t = t0; t < t1; ++t) {
      const float32x4_t gv =
          vmulq_f32(vmulq_n_f32(vld1q_f32(acc + (size_t(i / 4) * M + size_t(t)) * 4), xs[t]), vld1q_f32(ws + i));
      const float32x4_t uv =
          vmulq_f32(vmulq_n_f32(vld1q_f32(acc + (size_t((I + i) / 4) * M + size_t(t)) * 4), xs[t]), vld1q_f32(wu + i));
      vst1q_f32(out + size_t(t) * size_t(I) + i, vmulq_f32(vmlpact<Gelu>(gv), uv));
    }
}
/// From the fp16 output as the NPU wrote it ([channel / 8][M][8]).
template <bool Gelu>
[[gnu::noinline]] void mlpGateF16(const half* acc, size_t M, int I, float* out) {
  const size_t step = M * 8;
  const half *g = acc, *u = acc + size_t(I / 8) * step;
  for (int i = 0; i < I; i += 8, g += step, u += step) {
    const float16x8_t gh = vld1q_f16(g), uh = vld1q_f16(u);
    vst1q_f32(out + i, vmulq_f32(vmlpact<Gelu>(vcvt_f32_f16(vget_low_f16(gh))), vcvt_f32_f16(vget_low_f16(uh))));
    vst1q_f32(out + i + 4, vmulq_f32(vmlpact<Gelu>(vcvt_high_f32_f16(gh)), vcvt_high_f32_f16(uh)));
  }
}
/// From gate and up already in float, one after the other.
template <bool Gelu>
[[gnu::noinline]] void mlpGateF32(const float* gu, int I, float* out) {
  for (int i = 0; i < I; i += 4)
    vst1q_f32(out + i, vmulq_f32(vmlpact<Gelu>(vld1q_f32(gu + i)), vld1q_f32(gu + I + i)));
}
inline float32x4_t vsigmoidq(float32x4_t x) {
  return vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(x))));
}
/// dst[i] = silu(src[i]) (n a multiple of 4).
inline void siluN(const float* src, float* dst, int n) {
  for (int i = 0; i < n; i += 4) vst1q_f32(dst + i, vsiluq(vld1q_f32(src + i)));
}
/// dst[i] = sigmoid(src[i]) (n a multiple of 4).
inline void sigmoidN(const float* src, float* dst, int n) {
  for (int i = 0; i < n; i += 4) vst1q_f32(dst + i, vsigmoidq(vld1q_f32(src + i)));
}

/// The 16 lanes of a key row, or of a value row's 16 dims, as float32 (from float16 or float32).
inline void lanes16(const half* p, float32x4_t& c0, float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
  const float16x8_t a = vld1q_f16(p), b = vld1q_f16(p + 8);
  c0 = vcvt_f32_f16(vget_low_f16(a)), c1 = vcvt_high_f32_f16(a), c2 = vcvt_f32_f16(vget_low_f16(b)),
  c3 = vcvt_high_f32_f16(b);
}
inline void lanes16(const float* p, float32x4_t& c0, float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
  c0 = vld1q_f32(p), c1 = vld1q_f32(p + 4), c2 = vld1q_f32(p + 8), c3 = vld1q_f32(p + 12);
}

/// Scores of 4 query vectors (q, `D` apart) against the 16 keys of a key tile kt ([D][16]):
/// s[m][0..15] (`lds` apart), each a sequential sum over d. (qkTile, pvTile and spanSoftmax are
/// always inlined: with three attention paths calling them, GCC stopped inlining qkTile, and a
/// decode step's attention over 16K positions took 8% longer.)
template <class T>
[[gnu::always_inline]] inline void qkTile(const float* q, int D, const T* kt, float* s, size_t lds) {
  float32x4_t a[4][4];
  for (int m = 0; m < 4; ++m)
    for (int u = 0; u < 4; ++u) a[m][u] = vdupq_n_f32(0.f);
  for (int d = 0; d < D; d += 4) {
    float32x4_t qv[4];
    for (int m = 0; m < 4; ++m) qv[m] = vld1q_f32(q + size_t(m) * D + d);
#define RCDL_QK_STEP(L)                                       \
  {                                                           \
    float32x4_t c0, c1, c2, c3;                               \
    lanes16(kt + size_t(d + L) * 16, c0, c1, c2, c3);         \
    for (int m = 0; m < 4; ++m) {                             \
      a[m][0] = vfmaq_laneq_f32(a[m][0], c0, qv[m], L);       \
      a[m][1] = vfmaq_laneq_f32(a[m][1], c1, qv[m], L);       \
      a[m][2] = vfmaq_laneq_f32(a[m][2], c2, qv[m], L);       \
      a[m][3] = vfmaq_laneq_f32(a[m][3], c3, qv[m], L);       \
    }                                                         \
  }
    RCDL_QK_STEP(0) RCDL_QK_STEP(1) RCDL_QK_STEP(2) RCDL_QK_STEP(3)
#undef RCDL_QK_STEP
  }
  for (int m = 0; m < 4; ++m)
    for (int u = 0; u < 4; ++u) vst1q_f32(s + size_t(m) * lds + 4 * u, a[m][u]);
}

/// o[m][0..15] = sum over j < jn of p[j][m] * vt[j][0..15] for 4 query vectors (p [jn][4], vt a
/// value tile's 16 dims over the span), each a sequential sum over j; o rows `ldo` apart.
template <class T>
[[gnu::always_inline]] inline void pvTile(const float* p, const T* vt, int jn, float* o, size_t ldo) {
  float32x4_t a[4][4];
  for (int m = 0; m < 4; ++m)
    for (int u = 0; u < 4; ++u) a[m][u] = vdupq_n_f32(0.f);
  for (int j = 0; j < jn; ++j) {
    float32x4_t c0, c1, c2, c3;
    lanes16(vt + size_t(j) * 16, c0, c1, c2, c3);
    const float32x4_t pv = vld1q_f32(p + size_t(j) * 4);
#define RCDL_PV_ROW(M)                                \
  a[M][0] = vfmaq_laneq_f32(a[M][0], c0, pv, M);      \
  a[M][1] = vfmaq_laneq_f32(a[M][1], c1, pv, M);      \
  a[M][2] = vfmaq_laneq_f32(a[M][2], c2, pv, M);      \
  a[M][3] = vfmaq_laneq_f32(a[M][3], c3, pv, M);
    RCDL_PV_ROW(0) RCDL_PV_ROW(1) RCDL_PV_ROW(2) RCDL_PV_ROW(3)
#undef RCDL_PV_ROW
  }
  for (int m = 0; m < 4; ++m)
    for (int u = 0; u < 4; ++u) vst1q_f32(o + size_t(m) * ldo + 4 * u, a[m][u]);
}

/// The softmax numerators of one query vector's scores over a span: s[j] * scale for j < n (the
/// keys it sees), the rest out; their max, and e^(x - max) into p[j * 4] for j < jn (0 past n).
/// Returns the sum of p, accumulated in 4 lanes over j in order.
[[gnu::always_inline]] inline float spanSoftmax(const float* s, int n, int jn, float scale, float* p, float& mx) {
  const float32x4_t sc = vdupq_n_f32(scale), ninf = vdupq_n_f32(-INFINITY), step = {0.f, 1.f, 2.f, 3.f};
  const float32x4_t nv = vdupq_n_f32(float(n));
  float32x4_t m4 = ninf;
  for (int j = 0; j < jn; j += 4) {
    const uint32x4_t live = vcltq_f32(vaddq_f32(vdupq_n_f32(float(j)), step), nv);
    m4 = vmaxq_f32(m4, vbslq_f32(live, vmulq_f32(vld1q_f32(s + j), sc), ninf));
  }
  mx = vmaxvq_f32(m4);
  const float32x4_t mv = vdupq_n_f32(mx);
  float32x4_t sum = vdupq_n_f32(0.f);
  for (int j = 0; j < jn; j += 4) {
    const uint32x4_t live = vcltq_f32(vaddq_f32(vdupq_n_f32(float(j)), step), nv);
    const float32x4_t e = vbslq_f32(live, vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv)), vdupq_n_f32(0.f));
    sum = vaddq_f32(sum, e);
    p[size_t(j) * 4] = vgetq_lane_f32(e, 0);
    p[size_t(j + 1) * 4] = vgetq_lane_f32(e, 1);
    p[size_t(j + 2) * 4] = vgetq_lane_f32(e, 2);
    p[size_t(j + 3) * 4] = vgetq_lane_f32(e, 3);
  }
  return vaddvq_f32(sum);
}

/// spanSoftmax for the keys [a, b) of a span of jn (a sliding window's): s[j] * scale for those,
/// the rest out; their max, e^(x - max) into p[j * 4] for j < jn (0 outside), and the sum.
inline float windowSoftmax(const float* s, int a, int b, int jn, float scale, float* p, float& mx) {
  const float32x4_t sc = vdupq_n_f32(scale), ninf = vdupq_n_f32(-INFINITY), step = {0.f, 1.f, 2.f, 3.f};
  const float32x4_t av = vdupq_n_f32(float(a)), bv = vdupq_n_f32(float(b));
  float32x4_t m4 = ninf;
  for (int j = 0; j < jn; j += 4) {
    const float32x4_t jj = vaddq_f32(vdupq_n_f32(float(j)), step);
    const uint32x4_t live = vandq_u32(vcgeq_f32(jj, av), vcltq_f32(jj, bv));
    m4 = vmaxq_f32(m4, vbslq_f32(live, vmulq_f32(vld1q_f32(s + j), sc), ninf));
  }
  mx = vmaxvq_f32(m4);
  const float32x4_t mv = vdupq_n_f32(mx);
  float32x4_t sum = vdupq_n_f32(0.f);
  for (int j = 0; j < jn; j += 4) {
    const float32x4_t jj = vaddq_f32(vdupq_n_f32(float(j)), step);
    const uint32x4_t live = vandq_u32(vcgeq_f32(jj, av), vcltq_f32(jj, bv));
    const float32x4_t e = vbslq_f32(live, vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv)), vdupq_n_f32(0.f));
    sum = vaddq_f32(sum, e);
    p[size_t(j) * 4] = vgetq_lane_f32(e, 0);
    p[size_t(j + 1) * 4] = vgetq_lane_f32(e, 1);
    p[size_t(j + 2) * 4] = vgetq_lane_f32(e, 2);
    p[size_t(j + 3) * 4] = vgetq_lane_f32(e, 3);
  }
  return vaddvq_f32(sum);
}

/// spanSoftmax for the keys [0, end) but [lo, hi) (d1's set mask, keys from position 0): s[j] *
/// scale for those, the rest out; their max, e^(x - max) into p[j * 4] for j < jn (0 outside), and
/// the sum. When skip0 < skip1 (both multiples of 16 strictly inside [lo, hi)), `s` and `p` hold
/// only the compacted active tiles [0, skip0) and [skip1, jn), skipping [skip0, skip1) bit-exactly.
inline float maskedSoftmaxCompact(const float* s, int end, int lo, int hi, int skip0, int skip1, int jn, float scale,
                                  float* p) {
  const float32x4_t sc = vdupq_n_f32(scale), ninf = vdupq_n_f32(-INFINITY), step = {0.f, 1.f, 2.f, 3.f};
  const float32x4_t ev = vdupq_n_f32(float(end)), lv = vdupq_n_f32(float(lo)), hv = vdupq_n_f32(float(hi));
  const float32x4_t zero = vdupq_n_f32(0.f);
  auto live = [&](int j) {
    const float32x4_t jj = vaddq_f32(vdupq_n_f32(float(j)), step);
    return vandq_u32(vcltq_f32(jj, ev), vmvnq_u32(vandq_u32(vcgeq_f32(jj, lv), vcltq_f32(jj, hv))));
  };
  float32x4_t m4 = ninf;
  if (lo >= end) {  // state row: contiguous [0, end), no hole
    const int end4 = end & ~3;
    for (int j = 0; j < end4; j += 4) m4 = vmaxq_f32(m4, vmulq_f32(vld1q_f32(s + j), sc));
    for (int j = end4; j < jn; j += 4) {
      const uint32x4_t lv_e = vcltq_f32(vaddq_f32(vdupq_n_f32(float(j)), step), ev);
      m4 = vmaxq_f32(m4, vbslq_f32(lv_e, vmulq_f32(vld1q_f32(s + j), sc), ninf));
    }
    const float32x4_t mv = vdupq_n_f32(vmaxvq_f32(m4));
    float32x4_t sum = zero;
    for (int j = 0; j < end4; j += 4) {
      const float32x4_t e = vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv));
      sum = vaddq_f32(sum, e);
      p[size_t(j) * 4] = vgetq_lane_f32(e, 0);
      p[size_t(j + 1) * 4] = vgetq_lane_f32(e, 1);
      p[size_t(j + 2) * 4] = vgetq_lane_f32(e, 2);
      p[size_t(j + 3) * 4] = vgetq_lane_f32(e, 3);
    }
    for (int j = end4; j < jn; j += 4) {
      const uint32x4_t lv_e = vcltq_f32(vaddq_f32(vdupq_n_f32(float(j)), step), ev);
      const float32x4_t e = vbslq_f32(lv_e, vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv)), zero);
      sum = vaddq_f32(sum, e);
      p[size_t(j) * 4] = vgetq_lane_f32(e, 0);
      p[size_t(j + 1) * 4] = vgetq_lane_f32(e, 1);
      p[size_t(j + 2) * 4] = vgetq_lane_f32(e, 2);
      p[size_t(j + 3) * 4] = vgetq_lane_f32(e, 3);
    }
    return vaddvq_f32(sum);
  }
  const int lo4 = lo & ~3;
  const int seg0_end = skip0 < skip1 ? skip0 : jn;
  const int hi4 = std::min(jn, (hi + 3) & ~3);
  const int end4 = end & ~3;
  // Pass 1: max
  for (int j = 0; j < std::min(lo4, seg0_end); j += 4) m4 = vmaxq_f32(m4, vmulq_f32(vld1q_f32(s + j), sc));
  for (int j = std::min(lo4, seg0_end); j < seg0_end; j += 4)
    m4 = vmaxq_f32(m4, vbslq_f32(live(j), vmulq_f32(vld1q_f32(s + j), sc), ninf));
  if (skip0 < skip1) {
    const int d_off = skip0 - skip1;
    const int mid0 = std::max(skip1, hi4);
    const int mid1 = std::max(mid0, end4);
    for (int j = skip1; j < mid0; j += 4)
      m4 = vmaxq_f32(m4, vbslq_f32(live(j), vmulq_f32(vld1q_f32(s + j + d_off), sc), ninf));
    for (int j = mid0; j < mid1; j += 4) m4 = vmaxq_f32(m4, vmulq_f32(vld1q_f32(s + j + d_off), sc));
    for (int j = mid1; j < jn; j += 4)
      m4 = vmaxq_f32(m4, vbslq_f32(live(j), vmulq_f32(vld1q_f32(s + j + d_off), sc), ninf));
  }
  const float32x4_t mv = vdupq_n_f32(vmaxvq_f32(m4));
  float32x4_t sum = zero;
  auto emit = [&](int c, float32x4_t e) {
    sum = vaddq_f32(sum, e);
    p[size_t(c) * 4] = vgetq_lane_f32(e, 0);
    p[size_t(c + 1) * 4] = vgetq_lane_f32(e, 1);
    p[size_t(c + 2) * 4] = vgetq_lane_f32(e, 2);
    p[size_t(c + 3) * 4] = vgetq_lane_f32(e, 3);
  };
  // Pass 2: exp + sum
  for (int j = 0; j < std::min(lo4, seg0_end); j += 4)
    emit(j, vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv)));
  for (int j = std::min(lo4, seg0_end); j < seg0_end; j += 4)
    emit(j, vbslq_f32(live(j), vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j), sc), mv)), zero));
  if (skip0 < skip1) {
    const int d_off = skip0 - skip1;
    const int mid0 = std::max(skip1, hi4);
    const int mid1 = std::max(mid0, end4);
    for (int j = skip1; j < mid0; j += 4)
      emit(j + d_off, vbslq_f32(live(j), vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j + d_off), sc), mv)), zero));
    for (int j = mid0; j < mid1; j += 4)
      emit(j + d_off, vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j + d_off), sc), mv)));
    for (int j = mid1; j < jn; j += 4)
      emit(j + d_off, vbslq_f32(live(j), vexpq(vsubq_f32(vmulq_f32(vld1q_f32(s + j + d_off), sc), mv)), zero));
  }
  return vaddvq_f32(sum);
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
inline float rmsFactor(const float* x, int n, float eps) { return cpu::rmsFactor(x, n, eps); }

inline void rmsnorm(const float* x, const float* g, float* y, int n, float eps) { cpu::rmsnorm(x, g, y, n, eps); }

/// Rows of K floats (ld apart) -> the NPU's fp16 layout of a row of M pixels,
/// [K/8][M][8]; rows past `rows` are zero. Pixels t0..t1 of them (all: t1 < 0).
void toNpu(const float* x, int ld, int rows, int M, int K, half* dst, int t0 = 0, int t1 = -1) {
  if (M == 1) {
    for (int c = 0; c < K; ++c) dst[c] = half(x[c]);
    return;
  }
  if (t1 < 0) t1 = M;
  for (int g = 0; g < K / 8; ++g)
    for (int t = t0; t < t1; ++t) {
      half* o = dst + (size_t(g) * M + t) * 8;
      if (t < rows) {
        const float* s = x + size_t(t) * ld + g * 8;
        vst1q_f16(o, vcombine_f16(vcvt_f16_f32(vld1q_f32(s)), vcvt_f16_f32(vld1q_f32(s + 4))));
      } else {
        vst1q_f16(o, vdupq_n_f16(0));
      }
    }
}

void fromNpu(const half* src, int M, int rows, int N, float* y, int ld, int t0 = 0, int t1 = -1) {
  if (M == 1) {
    for (int c = 0; c < N; ++c) y[c] = float(src[c]);
    return;
  }
  if (t1 < 0) t1 = rows;
  for (int g = 0; g < N / 8; ++g)
    for (int t = t0; t < t1; ++t) {
      const float16x8_t h = vld1q_f16(src + (size_t(g) * M + t) * 8);
      float* o = y + size_t(t) * ld + g * 8;
      vst1q_f32(o, vcvt_f32_f16(vget_low_f16(h)));
      vst1q_f32(o + 4, vcvt_high_f32_f16(h));
    }
}

/// Single-row fallback for toNpu8 (used when M < 4, decode M=1/2, and unaligned/tail rows).
inline void toNpu8Row(const float* x, int ld, int rows, int M, int K, int8_t* dst, float* xs, int t) {
  if (t >= rows) {
    for (int g = 0; g < K / 16; ++g) std::memset(dst + (size_t(g) * M + t) * 16, 0, 16);
    xs[t] = 0.f;
    return;
  }
  const float* s = x + size_t(t) * ld;
  float32x4_t m4 = vdupq_n_f32(0.f);
  for (int c = 0; c < K; c += 4) m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(s + c)));
  const float m = vmaxvq_f32(m4);
  const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
  xs[t] = sc;
  // clamp, then round to nearest even (vcvtnq, as nearbyint): the same as rounding first
  const float32x4_t iv = vdupq_n_f32(inv), lim = vdupq_n_f32(127.f), nlim = vdupq_n_f32(-127.f);
  for (int g = 0; g < K / 16; ++g) {
    const float* sg = s + g * 16;
    int32x4_t q[4];
    for (int u = 0; u < 4; ++u)
      q[u] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sg + 4 * u), iv), nlim), lim));
    const int16x8_t h0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
    const int16x8_t h1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
    vst1q_s8(dst + (size_t(g) * M + t) * 16, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
  }
}

/// Rows of K floats -> int8 per row (symmetric, scale = max|x| / 127, round
/// half to even) in the NPU's int8 layout, [K/16][M][16]; the scales to `xs`.
/// Pixels t0..t1 (all: t1 < 0). Tiles 4 aligned rows into full 64B cache-line writes.
void toNpu8(const float* x, int ld, int rows, int M, int K, int8_t* dst, float* xs, int t0 = 0, int t1 = -1) {
  if (t1 < 0) t1 = M;
  if (M < 4 || t1 - t0 < 4) {
    for (int t = t0; t < t1; ++t) toNpu8Row(x, ld, rows, M, K, dst, xs, t);
    return;
  }
  int t = t0;
  while (t < t1 && (t & 3) != 0) toNpu8Row(x, ld, rows, M, K, dst, xs, t++);
  const float32x4_t lim = vdupq_n_f32(127.f), nlim = vdupq_n_f32(-127.f);
  const int ng = K / 16;
  for (; t + 4 <= t1; t += 4) {
    if (t >= rows) {
      xs[t] = xs[t + 1] = xs[t + 2] = xs[t + 3] = 0.f;
      for (int g = 0; g < ng; ++g) std::memset(dst + (size_t(g) * M + t) * 16, 0, 64);
      continue;
    }
    if (t + 4 <= rows) {
      float32x4_t iv[4];
      const float* sr[4];
      for (int r = 0; r < 4; ++r) {
        const float* s = x + size_t(t + r) * ld;
        sr[r] = s;
        float32x4_t m4 = vdupq_n_f32(0.f);
        for (int c = 0; c < K; c += 4) m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(s + c)));
        const float m = vmaxvq_f32(m4);
        const float sc = m > 0.f ? m / 127.f : 1.f;
        xs[t + r] = sc;
        iv[r] = vdupq_n_f32(1.f / sc);
      }
      for (int g = 0; g < ng; ++g) {
        int8x16_t out[4];
        for (int r = 0; r < 4; ++r) {
          const float* sg = sr[r] + g * 16;
          int32x4_t q[4];
          for (int u = 0; u < 4; ++u)
            q[u] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sg + 4 * u), iv[r]), nlim), lim));
          const int16x8_t h0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
          const int16x8_t h1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
          out[r] = vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
        }
        int8_t* o = dst + (size_t(g) * M + t) * 16;
        vst1q_s8(o, out[0]);
        vst1q_s8(o + 16, out[1]);
        vst1q_s8(o + 32, out[2]);
        vst1q_s8(o + 48, out[3]);
      }
    } else {
      const int live = rows - t;
      float32x4_t iv[4];
      const float* sr[4] = {};
      for (int r = 0; r < live; ++r) {
        const float* s = x + size_t(t + r) * ld;
        sr[r] = s;
        float32x4_t m4 = vdupq_n_f32(0.f);
        for (int c = 0; c < K; c += 4) m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(s + c)));
        const float m = vmaxvq_f32(m4);
        const float sc = m > 0.f ? m / 127.f : 1.f;
        xs[t + r] = sc;
        iv[r] = vdupq_n_f32(1.f / sc);
      }
      for (int r = live; r < 4; ++r) xs[t + r] = 0.f;
      const int8x16_t z = vdupq_n_s8(0);
      for (int g = 0; g < ng; ++g) {
        int8_t* o = dst + (size_t(g) * M + t) * 16;
        for (int r = 0; r < live; ++r) {
          const float* sg = sr[r] + g * 16;
          int32x4_t q[4];
          for (int u = 0; u < 4; ++u)
            q[u] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sg + 4 * u), iv[r]), nlim), lim));
          const int16x8_t h0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
          const int16x8_t h1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
          vst1q_s8(o + r * 16, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
        }
        for (int r = live; r < 4; ++r) vst1q_s8(o + r * 16, z);
      }
    }
  }
  for (; t < t1; ++t) toNpu8Row(x, ld, rows, M, K, dst, xs, t);
}

inline void zeroNpu8Tail(int8_t* dst, float* xs, int rows, int M, int K) {
  const int live_pad = std::min(M, (rows + 3) & ~3);
  if (live_pad < M) {
    for (int t = live_pad; t < M; ++t) xs[t] = 0.f;
    const int ng = K / 16;
    const size_t bytes = size_t(M - live_pad) * 16;
    for (int g = 0; g < ng; ++g) std::memset(dst + (size_t(g) * M + live_pad) * 16, 0, bytes);
  }
}

/// Rows of K floats -> int8 per row on 119 levels (scale max|x| / 119, so
/// that each splits into two int4 halves, x = 16 hi + lo, both in -8..7), in
/// the NPU's int4 layout of 2M rows, [K/32][2M][32] nibbles (row 2t the high
/// half, 2t+1 the low one); also the plain int8 layout when q8 is given (an
/// int8 layer reading the same input). The scales to xs. Rows t0..t1 (all: t1 < 0).
void toNpu4(const float* x, int ld, int rows, int M, int K, uint8_t* dst, int8_t* q8, float* xs, int t0 = 0,
            int t1 = -1) {
  if (t1 < 0) t1 = M;
  const int W = 2 * M;
  const float32x4_t lim = vdupq_n_f32(119.f), nlim = vdupq_n_f32(-119.f);
  const int8x16_t eight = vdupq_n_s8(8);
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  for (int t = t0; t < t1; ++t) {
    if (t >= rows) {
      for (int g = 0; g < K / 32; ++g) std::memset(dst + (size_t(g) * W + 2 * size_t(t)) * 16, 0, 32);
      if (q8)
        for (int g = 0; g < K / 16; ++g) std::memset(q8 + (size_t(g) * M + size_t(t)) * 16, 0, 16);
      xs[t] = 0.f;
      continue;
    }
    const float* s = x + size_t(t) * ld;
    float32x4_t m4 = vdupq_n_f32(0.f);
    for (int c = 0; c < K; c += 4) m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(s + c)));
    const float m = vmaxvq_f32(m4);
    const float sc = m > 0.f ? m / 119.f : 1.f, inv = 1.f / sc;
    xs[t] = sc;
    const float32x4_t iv = vdupq_n_f32(inv);
    auto quant16 = [&](const float* sg) {
      int32x4_t q[4];
      for (int u = 0; u < 4; ++u)
        q[u] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sg + 4 * u), iv), nlim), lim));
      const int16x8_t h0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
      const int16x8_t h1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
      return vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
    };
    auto pack32 = [&](int8x16_t a, int8x16_t b) {
      const uint8x16_t ua = vandq_u8(vreinterpretq_u8_s8(a), mask0f);
      const uint8x16_t ub = vandq_u8(vreinterpretq_u8_s8(b), mask0f);
      return vorrq_u8(vuzp1q_u8(ua, ub), vshlq_n_u8(vuzp2q_u8(ua, ub), 4));
    };
    for (int g = 0; g < K / 32; ++g) {
      const float* sg = s + g * 32;
      const int8x16_t qa = quant16(sg), qb = quant16(sg + 16);
      const int8x16_t ha = vshrq_n_s8(vaddq_s8(qa, eight), 4);
      const int8x16_t hb = vshrq_n_s8(vaddq_s8(qb, eight), 4);
      const int8x16_t la = vsubq_s8(qa, vshlq_n_s8(ha, 4));
      const int8x16_t lb = vsubq_s8(qb, vshlq_n_s8(hb, 4));
      uint8_t* out = dst + (size_t(g) * W + 2 * size_t(t)) * 16;
      vst1q_u8(out, pack32(ha, hb));
      vst1q_u8(out + 16, pack32(la, lb));
      if (q8) {
        vst1q_s8(q8 + (size_t(2 * g) * M + size_t(t)) * 16, qa);
        vst1q_s8(q8 + (size_t(2 * g + 1) * M + size_t(t)) * 16, qb);
      }
    }
  }
}

/// Unpack [nb][N/4][M][4] float32 accumulators into [rows][ld] (or add into y when Add=true).
/// Uses g4-outer x t4-inner tiling for contiguous 64B reads and writes; for nb > 1, stages
/// 16x16 accumulators in L1 slice-by-slice to avoid 512KB/1MB-stride L1D set conflicts.
/// Falls back to the original single-row loop when M < 4 or t1 - t0 < 4.
template <bool Add = false>
inline void fromNpu32Tile(const float* src, int M, int N, int nb, const float* xs, const float* ws, float* y, int ld,
                          int t0, int t1) {
  auto store4 = [](float* p, float32x4_t v) {
    if constexpr (Add) {
      // Materialize rounded (a * xs) * ws before adding to the residual stream so -O3 cannot
      // contract vmulq_f32 + vaddq_f32 into fmla (preserves bit-exactness with hr[i] += tmp[i]).
      __asm__("" : "+w"(v));
      vst1q_f32(p, vaddq_f32(vld1q_f32(p), v));
    } else {
      vst1q_f32(p, v);
    }
  };
  const int ng = N / 4;
  const size_t stride = size_t(M) * size_t(N);
  auto singleRange = [&](int a, int b) {
    if (a >= b) return;
    for (int g = 0; g < ng; ++g) {
      const float32x4_t w = vld1q_f32(ws + g * 4);
      const size_t off = size_t(g) * size_t(M) * 4;
      for (int t = a; t < b; ++t) {
        float32x4_t acc = vld1q_f32(src + off + size_t(t) * 4);
        for (int bl = 1; bl < nb; ++bl)
          acc = vaddq_f32(acc, vld1q_f32(src + size_t(bl) * stride + off + size_t(t) * 4));
        store4(y + size_t(t) * ld + g * 4, vmulq_f32(vmulq_n_f32(acc, xs[t]), w));
      }
    }
  };
  if (M < 4 || t1 - t0 < 4) {
    singleRange(t0, t1);
    return;
  }
  int th = t0;
  while (th < t1 && (th & 3) != 0) ++th;
  const int te = th + ((t1 - th) & ~3);
  if (th == te) {
    singleRange(t0, t1);
    return;
  }
  singleRange(t0, th);
  int g = 0;
  if (nb == 1) {
    for (; g + 4 <= ng; g += 4) {
      const float32x4_t w0 = vld1q_f32(ws + g * 4);
      const float32x4_t w1 = vld1q_f32(ws + g * 4 + 4);
      const float32x4_t w2 = vld1q_f32(ws + g * 4 + 8);
      const float32x4_t w3 = vld1q_f32(ws + g * 4 + 12);
      const int c = g * 4;
      const float* p0 = src + size_t(g) * size_t(M) * 4;
      const float* p1 = p0 + size_t(M) * 4;
      const float* p2 = p1 + size_t(M) * 4;
      const float* p3 = p2 + size_t(M) * 4;
      for (int t = th; t < te; t += 4) {
        const size_t to = size_t(t) * 4;
        const float32x4_t x0 = vdupq_n_f32(xs[t]);
        const float32x4_t x1 = vdupq_n_f32(xs[t + 1]);
        const float32x4_t x2 = vdupq_n_f32(xs[t + 2]);
        const float32x4_t x3 = vdupq_n_f32(xs[t + 3]);
        float* y0 = y + size_t(t) * ld + c;
        float* y1 = y0 + ld;
        float* y2 = y1 + ld;
        float* y3 = y2 + ld;
        const float32x4_t a00 = vld1q_f32(p0 + to), a01 = vld1q_f32(p0 + to + 4), a02 = vld1q_f32(p0 + to + 8),
                          a03 = vld1q_f32(p0 + to + 12);
        const float32x4_t a10 = vld1q_f32(p1 + to), a11 = vld1q_f32(p1 + to + 4), a12 = vld1q_f32(p1 + to + 8),
                          a13 = vld1q_f32(p1 + to + 12);
        const float32x4_t a20 = vld1q_f32(p2 + to), a21 = vld1q_f32(p2 + to + 4), a22 = vld1q_f32(p2 + to + 8),
                          a23 = vld1q_f32(p2 + to + 12);
        const float32x4_t a30 = vld1q_f32(p3 + to), a31 = vld1q_f32(p3 + to + 4), a32 = vld1q_f32(p3 + to + 8),
                          a33 = vld1q_f32(p3 + to + 12);
        store4(y0, vmulq_f32(vmulq_f32(a00, x0), w0));
        store4(y0 + 4, vmulq_f32(vmulq_f32(a10, x0), w1));
        store4(y0 + 8, vmulq_f32(vmulq_f32(a20, x0), w2));
        store4(y0 + 12, vmulq_f32(vmulq_f32(a30, x0), w3));
        store4(y1, vmulq_f32(vmulq_f32(a01, x1), w0));
        store4(y1 + 4, vmulq_f32(vmulq_f32(a11, x1), w1));
        store4(y1 + 8, vmulq_f32(vmulq_f32(a21, x1), w2));
        store4(y1 + 12, vmulq_f32(vmulq_f32(a31, x1), w3));
        store4(y2, vmulq_f32(vmulq_f32(a02, x2), w0));
        store4(y2 + 4, vmulq_f32(vmulq_f32(a12, x2), w1));
        store4(y2 + 8, vmulq_f32(vmulq_f32(a22, x2), w2));
        store4(y2 + 12, vmulq_f32(vmulq_f32(a32, x2), w3));
        store4(y3, vmulq_f32(vmulq_f32(a03, x3), w0));
        store4(y3 + 4, vmulq_f32(vmulq_f32(a13, x3), w1));
        store4(y3 + 8, vmulq_f32(vmulq_f32(a23, x3), w2));
        store4(y3 + 12, vmulq_f32(vmulq_f32(a33, x3), w3));
      }
    }
  } else {
    alignas(64) float acc_buf[16][16];
    for (; g + 4 <= ng; g += 4) {
      const float32x4_t w0 = vld1q_f32(ws + g * 4);
      const float32x4_t w1 = vld1q_f32(ws + g * 4 + 4);
      const float32x4_t w2 = vld1q_f32(ws + g * 4 + 8);
      const float32x4_t w3 = vld1q_f32(ws + g * 4 + 12);
      const int c = g * 4;
      for (int tb = th; tb < te; tb += 16) {
        const int tc = std::min(16, te - tb);
        for (int bl = 0; bl < nb; ++bl) {
          const float* base = src + size_t(bl) * stride + size_t(g) * size_t(M) * 4 + size_t(tb) * 4;
          const float* p0 = base;
          const float* p1 = p0 + size_t(M) * 4;
          const float* p2 = p1 + size_t(M) * 4;
          const float* p3 = p2 + size_t(M) * 4;
          if (bl == 0) {
            for (int r = 0; r < tc; ++r) {
              const size_t ro = size_t(r) * 4;
              vst1q_f32(acc_buf[r], vld1q_f32(p0 + ro));
              vst1q_f32(acc_buf[r] + 4, vld1q_f32(p1 + ro));
              vst1q_f32(acc_buf[r] + 8, vld1q_f32(p2 + ro));
              vst1q_f32(acc_buf[r] + 12, vld1q_f32(p3 + ro));
            }
          } else {
            for (int r = 0; r < tc; ++r) {
              const size_t ro = size_t(r) * 4;
              vst1q_f32(acc_buf[r], vaddq_f32(vld1q_f32(acc_buf[r]), vld1q_f32(p0 + ro)));
              vst1q_f32(acc_buf[r] + 4, vaddq_f32(vld1q_f32(acc_buf[r] + 4), vld1q_f32(p1 + ro)));
              vst1q_f32(acc_buf[r] + 8, vaddq_f32(vld1q_f32(acc_buf[r] + 8), vld1q_f32(p2 + ro)));
              vst1q_f32(acc_buf[r] + 12, vaddq_f32(vld1q_f32(acc_buf[r] + 12), vld1q_f32(p3 + ro)));
            }
          }
        }
        for (int r = 0; r < tc; ++r) {
          const float32x4_t xv = vdupq_n_f32(xs[tb + r]);
          float* yr = y + size_t(tb + r) * ld + c;
          store4(yr, vmulq_f32(vmulq_f32(vld1q_f32(acc_buf[r]), xv), w0));
          store4(yr + 4, vmulq_f32(vmulq_f32(vld1q_f32(acc_buf[r] + 4), xv), w1));
          store4(yr + 8, vmulq_f32(vmulq_f32(vld1q_f32(acc_buf[r] + 8), xv), w2));
          store4(yr + 12, vmulq_f32(vmulq_f32(vld1q_f32(acc_buf[r] + 12), xv), w3));
        }
      }
    }
  }
  for (; g < ng; ++g) {
    const float32x4_t w = vld1q_f32(ws + g * 4);
    const size_t off = size_t(g) * size_t(M) * 4;
    for (int t = th; t < te; ++t) {
      float32x4_t acc = vld1q_f32(src + off + size_t(t) * 4);
      for (int bl = 1; bl < nb; ++bl)
        acc = vaddq_f32(acc, vld1q_f32(src + size_t(bl) * stride + off + size_t(t) * 4));
      store4(y + size_t(t) * ld + g * 4, vmulq_f32(vmulq_n_f32(acc, xs[t]), w));
    }
  }
  singleRange(te, t1);
}

/// Same arithmetic as cpu::addNormedRotated/addNormedPlain using a precomputed rms factor r.
inline void addNormedWithRms(float* h, float* x, const float* g, const float* s0, int n, float r, bool rotated) {
  const float32x4_t rv = vdupq_n_f32(r);
  if (rotated) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), rv), vld1q_f32(g + i));
      const float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), rv), vld1q_f32(g + i + 4));
      vst1q_f32(x + i, vmulq_f32(x0, vld1q_f32(s0 + i)));
      vst1q_f32(x + i + 4, vmulq_f32(x1, vld1q_f32(s0 + i + 4)));
    }
    for (; i < n; ++i) x[i] = x[i] * r * g[i] * s0[i];
    cpu::fwht(x, n);
    const float k = 1.f / std::sqrt(float(n));
    const float32x4_t kv = vdupq_n_f32(k);
    for (i = 0; i + 8 <= n; i += 8) {
      vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), kv));
      vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), kv));
    }
    for (; i < n; ++i) x[i] *= k;
    for (i = 0; i + 8 <= n; i += 8) {
      vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vld1q_f32(x + i)));
      vst1q_f32(h + i + 4, vaddq_f32(vld1q_f32(h + i + 4), vld1q_f32(x + i + 4)));
    }
    for (; i < n; ++i) h[i] += x[i];
  } else {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      vst1q_f32(h + i, vfmaq_f32(vld1q_f32(h + i), vmulq_f32(vld1q_f32(x + i), rv), vld1q_f32(g + i)));
      vst1q_f32(h + i + 4, vfmaq_f32(vld1q_f32(h + i + 4), vmulq_f32(vld1q_f32(x + i + 4), rv), vld1q_f32(g + i + 4)));
    }
    for (; i < n; ++i) h[i] = std::fma(x[i] * r, g[i], h[i]);
  }
}

/// Unpack rows [tb, tb + tc) (tc <= 4) into a contiguous L1/L2 buffer while accumulating the
/// exact scalar-order double sum of squares so sandwich_norm skips the rmsFactor pass.
inline void unpack4WithSumSq(const float* src, int M, int N, int nb, const float* xs, const float* ws, float* buf,
                             int tb, int tc, double ss[4]) {
  const int ng = N / 4;
  const size_t stride = size_t(M) * size_t(N);
  ss[0] = ss[1] = ss[2] = ss[3] = 0.0;
  auto acc_sq = [](double& s, float32x4_t v) {
    const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v)), hi = vcvt_high_f64_f32(v);
    const float64x2_t p0 = vmulq_f64(lo, lo), p1 = vmulq_f64(hi, hi);
    s += vgetq_lane_f64(p0, 0);
    s += vgetq_lane_f64(p0, 1);
    s += vgetq_lane_f64(p1, 0);
    s += vgetq_lane_f64(p1, 1);
  };
  if (nb == 1 && tc == 4) {
    const float32x4_t x0 = vdupq_n_f32(xs[tb]), x1 = vdupq_n_f32(xs[tb + 1]);
    const float32x4_t x2 = vdupq_n_f32(xs[tb + 2]), x3 = vdupq_n_f32(xs[tb + 3]);
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int g = 0; g < ng; ++g) {
      const float32x4_t w = vld1q_f32(ws + g * 4);
      const float* p = src + (size_t(g) * size_t(M) + size_t(tb)) * 4;
      const float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(p), x0), w);
      const float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(p + 4), x1), w);
      const float32x4_t v2 = vmulq_f32(vmulq_f32(vld1q_f32(p + 8), x2), w);
      const float32x4_t v3 = vmulq_f32(vmulq_f32(vld1q_f32(p + 12), x3), w);
      const int c = g * 4;
      vst1q_f32(buf + c, v0);
      vst1q_f32(buf + size_t(N) + c, v1);
      vst1q_f32(buf + size_t(2) * N + c, v2);
      vst1q_f32(buf + size_t(3) * N + c, v3);
      acc_sq(s0, v0);
      acc_sq(s1, v1);
      acc_sq(s2, v2);
      acc_sq(s3, v3);
    }
    ss[0] = s0;
    ss[1] = s1;
    ss[2] = s2;
    ss[3] = s3;
    return;
  }
  for (int bl = 0; bl < nb; ++bl) {
    const float* bsrc = src + size_t(bl) * stride + size_t(tb) * 4;
    if (bl == 0) {
      for (int g = 0; g < ng; ++g) {
        const float* p = bsrc + size_t(g) * size_t(M) * 4;
        const int c = g * 4;
        for (int r = 0; r < tc; ++r) vst1q_f32(buf + size_t(r) * N + c, vld1q_f32(p + size_t(r) * 4));
      }
    } else {
      for (int g = 0; g < ng; ++g) {
        const float* p = bsrc + size_t(g) * size_t(M) * 4;
        const int c = g * 4;
        for (int r = 0; r < tc; ++r) {
          float* dst = buf + size_t(r) * N + c;
          vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), vld1q_f32(p + size_t(r) * 4)));
        }
      }
    }
  }
  for (int r = 0; r < tc; ++r) {
    float* row = buf + size_t(r) * N;
    const float32x4_t xv = vdupq_n_f32(xs[tb + r]);
    double s = 0;
    for (int g = 0; g < ng; ++g) {
      const int c = g * 4;
      const float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(row + c), xv), vld1q_f32(ws + c));
      vst1q_f32(row + c, v);
      acc_sq(s, v);
    }
    ss[r] = s;
  }
}

/// The NPU's float32 accumulators, [N/4][M][4], times the row's input scale
/// and the channel's weight scale. Rows t0..t1 (all: t1 < 0).
void fromNpu32(const float* src, int M, int rows, int N, const float* xs, const float* ws, float* y, int ld,
               int t0 = 0, int t1 = -1) {
  if (t1 < 0) t1 = rows;
  fromNpu32Tile(src, M, N, 1, xs, ws, y, ld, t0, t1);
}

/// The unnormalised Walsh-Hadamard transform in place (Sylvester order, n a
/// power of 2): x -> x H, the converter's fwht().
inline void fwht(float* x, int n) { cpu::fwht(x, n); }

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

// ---- the model ---------------------------------------------------------------

// A model over two boards: the front board runs the first layers (LoadOptions::front_layers,
// Model::serveFront), the other one the rest and the head (LoadOptions::front) and asks it for
// each block's rows after those layers. Little-endian structs over one TCP connection; every
// command but kDrop is answered by a status (0, or 1 and a message), a block's rows after it.
namespace wire {
constexpr uint64_t kMagic = 0x314d4c4c4c444352ull;  // "RCDLLLM1"
constexpr uint32_t kVersion = 1;
enum : uint32_t { kFeed = 1, kPrompt, kReset, kSave, kRestore, kDrop, kReject };
enum : uint32_t { kSpec = 1, kEmb = 2 };
struct Hello {
  uint64_t magic;
  uint32_t version;
  int32_t hidden, layers, chunk, max_context;
  uint64_t model;  // the model directory's fingerprint
};
struct HelloReply {
  uint32_t status;
  int32_t front_layers;
};
struct Cmd {
  uint32_t op, flags;
  int32_t rows, pos0, rope_delta, n;
  uint64_t id;
};
}  // namespace wire

/// The saved contexts the front board holds for this one, by id: the ones no longer wanted,
/// to be dropped with the next command.
struct FrontStates {
  std::mutex mu;
  std::vector<std::pair<int, uint64_t>> drops;  // (connection, id)
};

struct Model::State::Data {
  // The front board's part of this context: its id there, and the connection it was saved over.
  uint64_t front_id = 0;
  int front_epoch = 0;
  std::shared_ptr<FrontStates> front_owner;
  ~Data() {
    if (front_owner && front_id) {
      std::lock_guard<std::mutex> g(front_owner->mu);
      front_owner->drops.emplace_back(front_epoch, front_id);
    }
  }
  int vocab = 0, layers = 0, pos = 0, mtp_pos = 0, rope_delta = 0;
  std::vector<int32_t> rpos;
  std::vector<float> mtp_h, logits, f;  // f: the Gated DeltaNet layers' convolution and recurrent states
  std::vector<int32_t> mtp_t;
  std::vector<half> kv;                 // the attention layers' keys and values, position by position
};

struct Model::Impl {
  using CancelCheck = std::function<bool()>;
  // The NPU command sets: one token, two (a speculative step: the token and
  // its draft), a block of LoadOptions::prefill_chunk. One set of weights.
  // kTail16/32/48: smaller passes sharing kOne's weights for short prompt tail blocks.
  // kBlock2: a second set of a block's NPU buffers and programs, for the prompt's other block in
  // flight (feedOverlap).
  // kFour: a row of each sequence at once (decodeBatch), M = LoadOptions::sequences.
  enum { kOne = 0, kTwo = 1, kTail16 = 2, kTail32 = 3, kTail48 = 4, kBlock = 5, kBlock2 = 6, kFour = 7, kPasses = 8 };
  struct Lin {
    std::shared_ptr<Conv2d> conv[kPasses];
    int K = 0, N = 0;
    const float* ws = nullptr;  // w8: the weight scale of each output channel
    // w4: int4 weights, the input channels in blocks of kb (each block's sum
    // provably within int16 for its weights and int4 halves), one int4
    // convolution a block reading the token's two halves as two rows.
    // Not w4, nb > 1: a wide int8 layer split along K into nb slices of kb
    // input channels (planKSplit), their partial sums added up in getOut.
    bool w4 = false;
    int kb = 0, nb = 0;
    std::vector<std::shared_ptr<Conv2d>> blk[kPasses];
  };
  // The NPU buffers of one pass shape.
  struct Pass {
    int M = 0;
    bool used = false;
    std::unique_ptr<Buffer> x, proj, mix, o, gu, mid, d, logits, xcat;
    std::unique_ptr<Buffer> x4, mix4, mid4, ab;  // w4: int4 inputs (two rows a token); the a/b gates' output
    std::unique_ptr<Buffer> out16;  // w4: an int4 layer's block sums, [nb][N/8][2M][8] int16 (one at a time)
    std::vector<float> xs;  // w8: the scale of each row of the input last written
  };
  struct Layer {
    bool attn = false;
    // A short gated convolution layer (LFM3): in_proj's rows B | C | x, (B x) through a causal
    // depthwise convolution without activation, times C, then out_proj. Its state is the last
    // inputs of the convolution, in conv_state as a Gated DeltaNet layer keeps its own.
    bool sconv = false;
    int dom = 0;  // the NPU address space its weights and programs live in (LoadOptions::address_space_split)
    const float *in_norm = nullptr, *post_norm = nullptr;
    // The sandwich norms (LFM3): the mixer's and the MLP's outputs normed again before they join
    // the residual stream (null: added as they are).
    const float *sand_op = nullptr, *sand_ffn = nullptr;
    Lin in_proj, out_proj, gate_up, down;
    Lin ab;  // w4: int8 rows beside the int4 rest of in_proj (Gated DeltaNet: the a and b gates; LFM3: the head gates)
    std::shared_ptr<Program> prog[kPasses][4];
    // Gated DeltaNet: two copies of the state, `cur` the live one (a
    // speculative step writes its first token's state to the other, kept
    // when its draft is rejected).
    const float *neg_a = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
    std::vector<float> conv_wt;            // the causal convolution's taps, [tap][channel]
    LineVec conv_state[2], state[2];  // conv_state [tap][channel]: the last inputs, oldest first
    int cur = 0;
    // attention
    const float *q_norm = nullptr, *k_norm = nullptr;
    // In tiles of 16 positions (see qkTile / pvTile): keys [kv head][j/16][dim][16], values
    // [kv head][dim/16][j][16], j over ctx_pad positions.
    std::vector<half> kc, vc;
    int attn_index = -1;  // its slot in attn_npu (none: every attention of it on the CPU)
    int window = 0;       // a sliding window: a position sees itself and the window - 1 before it (0: all)
    // A sliding window's cache: a ring of `ring` positions, each written to two slots (p % ring and
    // p % ring + ring), so that a window's keys are always one run of slots (rkAt / rvAt); kc / vc
    // hold 2 ring slots. 0: the whole context, at its position (kAt / vAt).
    int ring = 0;
    int rope = 0;  // its rotary table (ropes)
  };
  // A rotary table: the angle of pair i (i, i + dim / 2) is position x inv_freq[i]; pairs whose
  // frequency is 0 stay as they are (cos 1, sin 0). sel: which of a position's three rotary
  // numbers each pair turns by (Qwen3.5's multimodal RoPE; all the first for text).
  struct Rope {
    int dim = 0;
    int active = 0;   // leading pairs with non-zero inv_freq (pairs >= active stay unchanged)
    int lut_len = 0;  // precomputed positions [0, lut_len)
    std::vector<float> inv_freq;
    std::vector<float> cos_lut;  // [lut_len, active]
    std::vector<float> sin_lut;  // [lut_len, active]
    std::vector<uint8_t> sel;
  };

  explicit Impl(const npu::Device& d) : dev(d) {}

  ModelInfo info;
  LoadOptions opt;
  int ncore = npu::kAllCores;  // the NPU cores it runs on: one (0, 1, 2) or all three
  npu::Device dev;
  // A second NPU address space, for the layers from opt.address_space_split on: their weights,
  // programs and a set of pass buffers of their own (pass1). bdev: where load() is allocating.
  std::unique_ptr<npu::Device> dev1;
  const npu::Device* bdev = &dev;
  std::unique_ptr<WeightFile> wf;

  int H = 0, I = 0, V = 0, NL = 0;
  int physLayers = 0, loops = 1;  // physical layers and their passes (Nanbeige's looped layers)
  // The layers this board runs, [L0, L1) of the model's NL: `layers` holds those. All of them,
  // or the first ones (the front board: no head), or the rest (behind a front board).
  int L0 = 0, L1 = 0;
  bool two_rows = false;  // the two-row pass (a speculative step) is built
  uint64_t model_id = 0;  // model.json's fingerprint
  std::unique_ptr<Link> front;  // the front board, when the first layers run there
  int front_epoch = 0;          // connections made so far
  std::shared_ptr<FrontStates> front_states = std::make_shared<FrontStates>();
  uint64_t front_next_id = 1;
  std::vector<char> front_msg;
  std::map<uint64_t, std::shared_ptr<Model::State>> served;  // the front board: contexts saved for the other
  float eps = 1e-6f;
  int gHeads = 0, gDim = 0, convK = 0, gQkv = 0, gProj = 0;  // Gated DeltaNet (gHeads: value heads)
  int gKHeads = 0;  // its key heads: each serves gHeads / gKHeads value heads
  int aHeads = 0, aKv = 0, aDim = 0, aProj = 0;  // attention
  bool gated = true;  // attention: an output gate (q_proj's second half per head)
  // attention: a sigmoid gate per head instead (LFM3), its rows after the values in the merged
  // projection, gate_rows of them (the heads, padded to whole NPU output groups)
  bool head_gate = false;
  int gate_rows = 0;
  bool mlp_gelu = false;  // the MLP's gate activation: gelu (Spark) or silu (the others)
  int scK = 0;  // the short convolution layers' taps (LFM3)
  // Rotary tables (each attention layer names one), and the rotary positions: three per
  // position (temporal, height, width; one number for text).
  std::vector<Rope> ropes;
  std::vector<int32_t> rpos;  // [max_context][3]
  int rope_delta = 0;         // text's rotary position minus its index (past an image)
  const float* s0 = nullptr;  // the residual rotation's signs (an image's rows are rotated in)
  const half* embed = nullptr;
  const int8_t* embed8 = nullptr;  // w8: the table as int8 rows,
  const float* embed_s = nullptr;  // and their scales
  // The vocabulary head: the embedding table (tied), or a table of its own (PaddleOCR-VL's ERNIE),
  // in the same form (fp16 rows, or int8 rows and their scales; rotated like the embedding).
  const uint8_t* head_w = nullptr;
  size_t head_bytes = 0;
  const float* head_s = nullptr;
  bool head_tied = true;
  bool qk_norm = true;  // attention: an RMSNorm on each query and key head (Qwen3 / 3.5, LFM3; not ERNIE)
  const float* final_norm = nullptr;
  // w8: int8 weights per output channel and int8 inputs per token; with the
  // rotations, the residual stream lives in a rotated basis (the converter
  // folded it into the weights) and three layers' inputs are rotated online.
  bool w8 = false, w4 = false, rotated = false;
  const float *s_out = nullptr, *s_o = nullptr, *s_down = nullptr, *o_down = nullptr;
  int dblock = 0, dm = 0;
  // The residual rotation: Q = diag(s0) H / sqrt(H) for a power-of-2 width,
  // else kron(O_r, diag(s0) H_b / sqrt(b)) (rm x rblock = H).
  const float* o_res = nullptr;
  int rm = 1, rblock = 0;
  mutable std::vector<float> fn_u;  // finalNorm's scratch
  /// The widest input projection's output and the widest mixer output (out_proj's input) of a
  /// row, over the layer kinds the model has.
  int projWidth() const { return std::max({gProj, aProj, scK ? 3 * H : 0}); }
  int mixWidth() const { return std::max({gHeads * gDim, aHeads * aDim, scK ? H : 0}); }
  size_t ieb() const { return w8 ? 1 : 2; }  // NPU input element bytes
  size_t oeb() const { return w8 ? 4 : 2; }  // NPU output element bytes

  std::vector<Layer> layers;
  Pass pass[kPasses];
  Pass pass1[kPasses];  // the layer buffers again, in the second address space
  Pass& passOf(const Layer& L, int k) { return L.dom ? pass1[k] : pass[k]; }
  std::vector<std::unique_ptr<Conv2d>> head[kPasses];
  std::unique_ptr<Program> head_prog[kPasses];
  int head_block = 0, head_blocks = 0;  // the vocabulary head's blocks: rows each (the last fewer), count
  static constexpr size_t kDraftBlock = 8192;  // rows of the draft head per NPU convolution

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
  std::vector<std::unique_ptr<Conv2d>> draft_head;  // in blocks of rows (a big model leaves no room
  std::unique_ptr<Program> draft_prog;              // in the NPU's addresses for one 160 MB range)
  std::unique_ptr<Buffer> draft_out;

  std::unique_ptr<Pool> pool;
  int first_cpu = -1;
  int pos = 0;

  // float32 scratch, a block of rows each
  LineVec h, xn, proj, mix, tmp, gu, mid, logits, q, tmp_down, io_buf4;
  LineVec h2;  // feedOverlap: the other block's residual stream
  static constexpr int kAttnSpan = 512;    // positions per attention task
  static constexpr int kAttnRows = 16;     // rows of a prompt block per attention task
  int ctx_pad = 0;                         // max_context rounded up to 16: the cache's positions
  // Global attention merges fixed-size spans. Local attention needs the entire
  // window, rounded out to key tiles, in one pass. Keep its row stride separate.
  int local_span = kAttnSpan;
  /// Per worker: scores [vectors][span], softmax numerators [vectors/4][span][4], query
  /// vectors [vectors][dim] (vectors: a task's query vectors, at most kAttnRows x the group,
  /// rounded up to 4), and a key tile and a value tile in float32.
  struct AttnScratch {
    LineVec s, p, q, kt, vt;
    std::vector<int> valid, jn;  // per query vector: the span's keys it sees, and that rounded up to 16
  };
  std::vector<size_t> attn_base;  // per (row, kv head): where its spans' partials start in attn_part
  std::vector<AttnScratch> attn_ws;
  /// Per worker, a Gated DeltaNet task's tokens: queries, keys [rows][dim], values [value head][rows][dim],
  /// outputs [rows][dim], decays and betas [value head][rows], q . k [rows].
  struct GdnScratch {
    LineVec q, k, v, o, decay, beta, qk;
  };
  std::vector<GdnScratch> gdn_ws;

  // ---- attention on the NPU, for prompt blocks over a long context --------------
  // A copy of each attention layer's keys and values as the weights of float16
  // matrix products: scores = queries x keys^T in chunks of kSChunk keys, and the
  // weighted values in chunks of kPChunk keys (larger ones split into many more NPU
  // tasks), summed on the CPU. Between them the CPU masks, takes each row's softmax
  // numerators and writes them, float16, where the scores were. Decode steps stay on
  // the CPU; the copies catch up from the cache tiles when a block needs them.
  static constexpr int kSChunk = 2048, kPChunk = 512, kPGroup = 8;
  static constexpr int kNpuAttnFrom = 1024;  // context length (of a block's last row) from which a block uses it
  struct AttnNpu {
    std::vector<std::unique_ptr<Conv2d>> s[16], p[16];  // per kv head: the chunks' products
    std::vector<std::unique_ptr<Program>> sprog;         // [k - 1]: score chunks 0..k-1, every kv head
    std::vector<std::unique_ptr<Program>> pprog;         // [g * kPGroup + k - 1]: value chunks g*G .. g*G+k-1
    int synced = 0;  // positions [0, synced) are in the copies
  };
  std::vector<AttnNpu> attn_npu;
  int n_attn = 0, npu_m = 0;  // attention layers (with the MTP layer's); query vectors per kv head in a block
  std::vector<std::unique_ptr<Buffer>> qbuf, sbuf, obuf;  // per kv head: queries, scores / numerators, value sums
  std::vector<int32_t> inv_s, inv_p;  // [key][dim] / [dim][key] -> the weight's place in a chunk's NPU layout
  LineVec attn_inv;        // per KV head and query: reciprocal of the numerators' sum
  LineVec attn_pmax, attn_gmax;  // the softmax's parts
  std::vector<int> attn_valid;        // per query vector of a block: the keys it sees
  struct AttnTask {
    int t, kvh, j0, j1;
  };
  std::vector<AttnTask> attn_tasks;
  LineVec attn_part;  // per task and head: D partial outputs, the span's max and sum

  bool capture = false;
  std::vector<std::vector<float>> cap;  // per layer: [tokens][H]
  mutable std::vector<float> cap_flat;
  int cap_tokens = 0;

  Timing tm;
  // per-worker accumulators for the io_ffn sub-timings (merged on the calling thread afterwards)
  double fdiag[16][3] = {};  // [worker][gate, rot, q]

  void runProg(Program& p) {
    const auto a = Clock::now();
    if (lane_cpu && !lane_hold) {  // (feedOverlap: the other block's CPU work goes on meanwhile)
      lane_cpu->unlock();
      p.run();
      lane_cpu->lock();
    } else {
      p.run();
    }
    const double wall = msSince(a);
    const double hw = p.lastHwUs() / 1000.0;
    tm.npu_ms += wall;
    tm.npu_hw_ms += hw;
    ++tm.npu_submissions;
    if (npu_trace)  // RCDL_NPU_TRACE=1: one line per submission (wall vs hardware)
      fprintf(stderr, "PROG wall_us=%.0f hw_us=%.0f tasks=%d\n", wall * 1000.0,
              hw * 1000.0, p.taskCount());
  }
  const bool npu_trace = std::getenv("RCDL_NPU_TRACE") != nullptr;
  /// feedOverlap: this thread's hold of the CPU lock (null outside it), and whether to keep it
  /// across NPU runs (attention and the MTP layer share state between the two blocks).
  static inline thread_local std::unique_lock<std::mutex>* lane_cpu = nullptr;
  static inline thread_local bool lane_hold = false;
  struct HoldCpu {
    bool was;
    HoldCpu() : was(lane_hold) { lane_hold = true; }
    ~HoldCpu() { lane_hold = was; }
  };

  std::unique_ptr<Buffer> npuBuffer(size_t bytes) {
    auto b = std::make_unique<Buffer>(*bdev, bytes + 64, Buffer::kCacheable, npu::coreMaskOf(npu::kAllCores, *bdev));
    std::memset(b->data(), 0, b->size());
    b->syncToDevice();
    return b;
  }

  /// The NPU's 1x1 convolution for a [N][K] weight matrix: fp16, or int8
  /// (stored with zero point 128) with the float32 accumulator out.
  static Conv2dDesc linearDesc(int K, int N, int M, bool int8, size_t row_stride = 0) {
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
      d.signed_weights = true;
      d.weight_row_stride = row_stride;
    }
    return d;
  }

  Lin linear(const std::string& name, int K, int N, bool split = false) {
    const Tensor& t = wf->get(name, w8 ? "I8" : "F16", {N, K});
    Lin L;
    L.K = K;
    L.N = N;
    if (w8) L.ws = f32(name + ".scale", {N});
    // Wide input projections (e.g. LFM3 mlp.down with K = 7680) exceed the NPU's 12-bank
    // CBUF beside streamed 32-kernel weight groups, forcing columnBands() into tiny 4-token
    // bands and re-streaming the weights up to 16x per prompt block. Splitting K into <= 2048
    // slices keeps each slice at 1 column band (shared weights across passes, summed on CPU).
    // int8 only: its slices write float32 accumulators, summed exactly (the same bits as one
    // convolution); an fp16 slice would write its partial sums rounded to fp16.
    const KSplitPlan ks_plan = planKSplit(K, split && w8);
    if (ks_plan.nb > 1) {
      L.kb = ks_plan.kb;
      L.nb = ks_plan.nb;
      for (int b = 0; b < L.nb; ++b) {
        const int k0 = ks_plan.sliceOffset(b), kn = ks_plan.sliceWidth(b, K);
        const uint8_t* slice = t.data + size_t(k0);
        L.blk[kOne].push_back(
            std::make_shared<Conv2d>(*bdev, linearDesc(kn, N, 1, w8, size_t(K)), slice, nullptr, ncore));
        for (int k = kTwo; k < kPasses; ++k)
          if (pass[k].used)
            L.blk[k].push_back(std::make_shared<Conv2d>(*bdev, linearDesc(kn, N, pass[k].M, w8, size_t(K)), slice,
                                                        nullptr, ncore, *L.blk[kOne][size_t(b)]));
      }
      return L;
    }
    const uint8_t* w = t.data;
    L.conv[kOne] = std::make_shared<Conv2d>(*bdev, linearDesc(K, N, 1, w8), w, nullptr, ncore);
    for (int k = kTwo; k < kPasses; ++k)
      if (pass[k].used)
        L.conv[k] = std::make_shared<Conv2d>(*bdev, linearDesc(K, N, pass[k].M, w8), w, nullptr, ncore,
                                             *L.conv[kOne]);
    return L;
  }

  /// w4: int4 weights (int8 storage, -7..7) in blocks of input channels whose
  /// int16 sums cannot overflow: per row, sum |w| times 8 (the largest half)
  /// within 32767.
  Lin linear4(const std::string& name, int K, int N) {
    if (K <= 0 || K % 32 != 0) fail(name + ": int4 input width must be a positive multiple of 32");
    const Tensor& t = wf->get(name, "I8", {N, K});
    Lin L;
    L.K = K;
    L.N = N;
    L.w4 = true;
    L.ws = f32(name + ".scale", {N});
    const int8_t* q = t.as<int8_t>();
    auto absSum = [](const int8_t* p, int len) {
      int k = 0;
      uint32_t total = 0;
      // Each |q| <= 8, so 16-bit lane sums stay well below 65535 for up to 65536 elements.
      while (k < len) {
        const int end = std::min(len, k + 4096);
        uint16x8_t acc = vdupq_n_u16(0);
        for (; k + 16 <= end; k += 16) acc = vpadalq_u8(acc, vreinterpretq_u8_s8(vabsq_s8(vld1q_s8(p + k))));
        total += vaddlvq_u16(acc);
        for (; k < end; ++k) total += uint32_t(std::abs(int(p[k])));
      }
      return int(total);
    };
    const unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = (size_t(N) * size_t(K) >= size_t(1 << 20) && hw > 1) ? int(std::min(hw, 8u)) : 1;
    // Finish the still unassigned ranges locally if the OS cannot start another thread.
    const auto parallel = [nthreads](auto& task) {
      std::vector<std::thread> workers;
      workers.reserve(size_t(nthreads - 1));
      int next = 1;
      try {
        for (; next < nthreads; ++next) workers.emplace_back(task, next);
      } catch (...) {
        for (auto& worker : workers) worker.join();
        for (; next < nthreads; ++next) task(next);
        task(0);
        return;
      }
      task(0);
      for (auto& worker : workers) worker.join();
    };
    // Lower bound on nb from the worst full-row |w| sum (avoids scanning nb = 1, 2, ...).
    int max_row = 0;
    {
      std::vector<int> partial(size_t(nthreads), 0);
      auto scan = [&](int tid) {
        const int r0 = N * tid / nthreads, r1 = N * (tid + 1) / nthreads;
        int mx = 0;
        for (int n = r0; n < r1; ++n) mx = std::max(mx, absSum(q + size_t(n) * K, K));
        partial[size_t(tid)] = mx;
      };
      parallel(scan);
      for (int v : partial) max_row = std::max(max_row, v);
    }
    for (L.nb = std::max(1, (max_row * 8 + 32766) / 32767);; ++L.nb) {
      L.kb = (K / 32 + L.nb - 1) / L.nb * 32;
      if (L.nb == 1 && max_row * 8 <= 32767) break;
      std::atomic<bool> ok{true};
      auto check = [&](int tid) {
        const int r0 = N * tid / nthreads, r1 = N * (tid + 1) / nthreads;
        for (int n = r0; n < r1 && ok.load(std::memory_order_relaxed); ++n) {
          const int8_t* row = q + size_t(n) * K;
          for (int k0 = 0; k0 < K; k0 += L.kb) {
            if (absSum(row + k0, std::min(K - k0, L.kb)) * 8 > 32767) {
              ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        }
      };
      parallel(check);
      if (ok.load()) break;
      if (L.kb <= 32) fail(name + ": int4 weights too large for an int16 sum");
    }
    L.nb = (K + L.kb - 1) / L.kb;
    for (int b = 0; b < L.nb; ++b) {
      const int k0 = b * L.kb, kn = std::min(L.kb, K - k0);
      const uint8_t* slice = t.data + size_t(k0);
      for (int k = 0; k < kPasses; ++k) {
        if (!pass[k].used) continue;
        Conv2dDesc d = linearDesc(kn, N, 2 * pass[k].M, true, size_t(K));
        d.float_output = false;
        d.int4 = true;
        L.blk[k].push_back(k == kOne ? std::make_shared<Conv2d>(*bdev, d, slice, nullptr, ncore)
                                     : std::make_shared<Conv2d>(*bdev, d, slice, nullptr, ncore,
                                                                *L.blk[kOne][size_t(b)]));
      }
    }
    return L;
  }
  /// A body layer's linear layer: int4 in a w4 model, else linear().
  Lin body(const std::string& name, int K, int N, bool split = false) {
    return w4 ? linear4(name, K, N) : linear(name, K, N, split);
  }

  const float* f32(const std::string& name, std::vector<int64_t> shape) {
    return wf->get(name, "F32", shape).as<float>();
  }

  void loadAttention(Layer& L, const std::string& p, bool main, int window = 0, int rope = 0) {
    L.attn = true;
    L.window = window;
    L.rope = rope;
    L.in_norm = f32(p + "in_norm", {H});
    L.post_norm = f32(p + "post_norm", {H});
    auto lin = [&](const std::string& n, int K, int N, bool split = false) {
      return main ? body(n, K, N, split) : linear(n, K, N, split);
    };
    if (main && w4 && head_gate) {  // w4: q | k | v in int4, the per-head gates' rows in int8 beside them
      L.in_proj = linear4(p + "qkv", H, aProj - gate_rows);
      L.ab = linear(p + "qkv_gate", H, gate_rows);
    } else {
      L.in_proj = lin(p + "qkv", H, aProj);
    }
    L.out_proj = lin(p + "o_proj", aHeads * aDim, H);
    if (qk_norm) {
      L.q_norm = f32(p + "q_norm", {aDim});
      L.k_norm = f32(p + "k_norm", {aDim});
    }
    if (!window) L.attn_index = n_attn++;  // (a sliding window's few keys stay on the CPU)
    ctx_pad = (opt.max_context + 15) / 16 * 16;
    // A row at p reads the key tiles from (p - window + 1) / 16 * 16 (>= p - window - 14) while the
    // newest key written is its block's last row (< p + rows): the ring holds every position in
    // between, rows up to a prompt block.
    if (window) {
      // A batch of B rows sees at most W+B-1 keys. The first key may lie
      // 15 positions into a tile, so round W+B+14 up to a multiple of 16.
      const auto slots = [window](int batch) {
        return (int64_t(window) + batch + 14 + 15) / 16 * 16;
      };
      const int64_t ring = slots(std::max(opt.prefill_chunk, 4));
      if (ring > std::numeric_limits<int>::max() / 2) fail("sliding-window cache too large");
      L.ring = int(ring);
      local_span = std::max(local_span, int(std::min(ring, slots(kAttnRows))));
    }
    L.kc.assign(size_t(window ? 2 * L.ring : ctx_pad) * aKv * aDim, half(0.f));
    L.vc.assign(L.kc.size(), half(0.f));
    L.gate_up = lin(p + "gate_up", H, 2 * I);
    L.down = lin(p + "down", I, H, true);
  }

  /// A short gated convolution layer: in_proj H -> 3H (B, C, x), the taps [channel][tap] stored
  /// here as [tap][channel], out_proj H -> H.
  void loadConv(Layer& L, const std::string& p) {
    L.sconv = true;
    L.in_norm = f32(p + "in_norm", {H});
    L.post_norm = f32(p + "post_norm", {H});
    L.in_proj = body(p + "in_proj", H, 3 * H);
    L.out_proj = body(p + "out_proj", H, H);
    const float* cw = f32(p + "conv", {H, scK});
    L.conv_wt.resize(size_t(H) * scK);
    for (int c = 0; c < H; ++c)
      for (int j = 0; j < scK; ++j) L.conv_wt[size_t(j) * H + c] = cw[size_t(c) * scK + j];
    for (int b = 0; b < 2; ++b) L.conv_state[b].assign(size_t(H) * (scK - 1), 0.f);
    L.gate_up = body(p + "gate_up", H, 2 * I);
    L.down = body(p + "down", I, H, true);
  }

  /// Binds a layer's four linear layers to a pass's buffers and builds their programs.
  void bindLayer(Layer& L, int k) {
    Pass& P = passOf(L, k);
    const size_t M = size_t(P.M), ie = ieb(), oe = oeb();
    struct {
      Lin* lin;
      Buffer *in, *out;
    } st[4] = {{&L.in_proj, P.x.get(), P.proj.get()},
               {&L.out_proj, P.mix.get(), P.o.get()},
               {&L.gate_up, P.x.get(), P.gu.get()},
               {&L.down, P.mid.get(), P.d.get()}};
    Buffer* in4[4] = {P.x4.get(), P.mix4.get(), P.x4.get(), P.mid4.get()};
    for (int s = 0; s < 4; ++s) {
      Lin& lin = *st[s].lin;
      L.prog[k][s] = std::make_shared<Program>(L.dom ? *dev1 : dev, ncore);
      if (lin.w4) {  // every block (and the a/b gates beside them) in one job
        const size_t W = 2 * M;

        std::vector<npu::TaskCommands> all;
        for (int b = 0; b < lin.nb; ++b) {
          Conv2d& cv = *lin.blk[k][size_t(b)];
          cv.bindInput(in4[s], size_t(b) * lin.kb / 32 * W * 16);
          cv.bindOutput(P.out16.get(), size_t(b) * lin.N * W * 2);
          for (const npu::TaskCommands& t : cv.commands()) all.push_back(t);
        }
        if (s == 0 && L.ab.N) {
          Conv2d& cv = *L.ab.conv[k];
          cv.bindInput(P.x.get());
          cv.bindOutput(P.ab.get());
          for (const npu::TaskCommands& t : cv.commands()) all.push_back(t);
        }
        L.prog[k][s]->append(all);
        continue;
      }
      if (lin.nb > 1) {
        std::vector<npu::TaskCommands> all;
        for (int b = 0; b < lin.nb; ++b) {
          Conv2d& cv = *lin.blk[k][size_t(b)];
          const int k0 = b * lin.kb, kn = std::min(lin.kb, lin.K - k0);
          if (cv.inputBytes() != M * size_t(kn) * ie || cv.outputBytes() != M * size_t(lin.N) * oe)
            fail("unexpected NPU tensor layout for a split linear layer");
          cv.bindInput(st[s].in, size_t(k0) * M * ie);
          cv.bindOutput(st[s].out, size_t(b) * M * size_t(lin.N) * oe);
          for (const npu::TaskCommands& t : cv.commands()) all.push_back(t);
        }
        L.prog[k][s]->append(all);
        continue;
      }
      Conv2d& cv = *lin.conv[k];
      if (cv.inputBytes() != M * size_t(lin.K) * ie || cv.outputBytes() != M * size_t(lin.N) * oe)
        fail("unexpected NPU tensor layout for a linear layer");
      cv.bindInput(st[s].in);
      cv.bindOutput(st[s].out);
      L.prog[k][s]->append(cv.commands());
    }
  }

  void load(const std::string& dir) {
    const json::Value m = json::parse(readFile(dir + "/model.json"));
    if (m.at("format").string() != "rcdl-llm") fail(dir + "/model.json: not an rcdl language model");
    // 2: the same format with looped layers or another MLP activation in it ("loops", "mlp_act"),
    // which an engine that reads 1 only would leave out without a word.
    // 3: Qwen3-VL uses additional visual rows after early decoder layers.
    // Older engines must reject the folder instead of ignoring these rows.
    const int version = m.at("version").integer();
    if (version != 1 && version != 2 && version != 3)
      fail("model format version " + std::to_string(version) + " (this build reads versions 1 to 3): convert the model again");
    info.arch = m.at("arch").string();
    if (version == 3 && info.arch != "qwen3_dense") fail("model format version 3 requires a dense Qwen3 model");
    info.precision = m.at("precision").string();
    if (info.arch != "qwen35_hybrid" && info.arch != "qwen3_dense" && info.arch != "lfm3_hybrid")
      fail("architecture " + info.arch + " is not supported");
    if (info.precision != "fp16" && info.precision != "w8" && info.precision != "w4")
      fail("precision " + info.precision + " is not supported");
    w4 = info.precision == "w4";
    if (w4 && dev.isRk3576()) fail("a w4 model runs on the RK3588 only (no int4 convolutions on the RK3576): use w8");
    w8 = info.precision == "w8" || w4;  // (w4: the embedding, head, a/b gates and MTP layer int8)
    if (info.arch == "lfm3_hybrid") {
      if (!opt.front.empty() || opt.front_layers) fail("LFM3: one board so far");
    }
    const json::Value& c = m.at("config");
    H = c.at("hidden").integer();
    I = c.at("intermediate").integer();
    V = c.at("vocab").integer();
    physLayers = c.at("layers").integer();
    loops = 1;
    if (const json::Value* lv = c.find("loops")) {
      if (lv->type != json::Value::kNumber || lv->integer() < 1 || lv->integer() > 4)
        fail("loops: 1 to 4 passes over the layers expected");
      loops = lv->integer();
    }
    NL = physLayers * loops;
    if (loops > 1 && c.find("mtp") != nullptr) fail("looped layers with a draft layer: not supported");
    if (loops > 1 && (!opt.front.empty() || opt.front_layers)) fail("looped layers: one board");
    if (loops > 1) opt.overlap = false;  // (the norm between passes is a barrier)
    eps = float(c.at("rms_eps").number());
    if (const json::Value* g = c.find("gdn")) {  // (none: a dense model)
      gHeads = g->at("v_heads").integer();
      gKHeads = g->at("k_heads").integer();
      gDim = g->at("v_dim").integer();
      convK = g->at("conv_kernel").integer();
      if (convK < 2 || convK > 9) fail("Gated DeltaNet: a causal convolution of 2 to 9 taps");
      if (gKHeads < 1 || gHeads % gKHeads || g->at("k_dim").integer() != gDim)
        fail("Gated DeltaNet: value heads must be a multiple of key heads, of the same size");
      gQkv = (2 * gKHeads + gHeads) * gDim;
      gProj = gQkv + gHeads * gDim + 2 * gHeads;
    }
    const json::Value& a = c.at("attention");
    aHeads = a.at("heads").integer();
    aKv = a.at("kv_heads").integer();
    aDim = a.at("head_dim").integer();
    const json::Value* og = a.find("output_gate");
    gated = !og || og->b;
    if (const json::Value* qn = a.find("qk_norm")) qk_norm = qn->b;
    const json::Value* hg = a.find("head_gate");
    head_gate = hg && hg->b;
    if (gated && head_gate) fail("attention: an output gate per channel or per head, not both");
    gate_rows = head_gate ? (aHeads + 31) / 32 * 32 : 0;
    aProj = (gated ? 2 : 1) * aHeads * aDim + 2 * aKv * aDim + gate_rows;
    // Rotary tables: Qwen's one (rope_theta, rotary_dim, maybe the multimodal sections), or one per
    // attention layer type (LFM3: "rope": {type: {theta, rotary_dim, freqs}}, the frequencies of the
    // whole rotary width's progression, the first `freqs` turning and the rest 0).
    auto table = [&](double theta, int dim, int freqs) {
      if (dim < 2 || dim > aDim || dim % 2 || freqs < 0 || freqs > dim / 2) fail("attention: bad rotary table");
      Rope r;
      r.dim = dim;
      r.active = freqs;
      for (int i = 0; i < dim / 2; ++i)
        r.inv_freq.push_back(i < freqs ? float(1.0 / std::pow(theta, 2.0 * i / dim)) : 0.f);
      r.sel.assign(size_t(dim / 2), 0);
      r.lut_len = std::min(opt.max_context, 8192);
      if (r.active > 0 && r.lut_len > 0) {
        r.cos_lut.resize(size_t(r.lut_len) * size_t(r.active));
        r.sin_lut.resize(size_t(r.lut_len) * size_t(r.active));
        for (int p = 0; p < r.lut_len; ++p) {
          float* cp = &r.cos_lut[size_t(p) * size_t(r.active)];
          float* sp = &r.sin_lut[size_t(p) * size_t(r.active)];
          for (int i = 0; i < r.active; ++i) {
            const float f = float(p) * r.inv_freq[size_t(i)];
            cp[i] = std::cos(f);
            sp[i] = std::sin(f);
          }
        }
      }
      return r;
    };
    std::map<std::string, int> rope_of;  // layer type -> its table
    if (const json::Value* rt = a.find("rope")) {
      for (const char* kind : {"attention", "sliding_attention"})
        if (const json::Value* r = rt->find(kind)) {
          rope_of[kind] = int(ropes.size());
          ropes.push_back(table(r->at("theta").number(), r->at("rotary_dim").integer(), r->at("freqs").integer()));
        }
    } else {
      const int dim = a.at("rotary_dim").integer();
      ropes.push_back(table(a.at("rope_theta").number(), dim, dim / 2));
      rope_of["attention"] = 0;
      if (const json::Value* ms = a.find("mrope_section"); ms && ms->arr.size() == 3) {
        const json::Value* il = a.find("mrope_interleaved");
        const int s0 = (*ms)[0].integer(), s1 = (*ms)[1].integer(), s2 = (*ms)[2].integer();
        if (il && il->b) {
          // interleaved (Qwen3.5): frequency i turns by the height for i = 1, 4, 7, .. below
          // 3 x section[1], by the width for i = 2, 5, .. below 3 x section[2]
          for (int i = 0; i < dim / 2; ++i)
            ropes[0].sel[size_t(i)] = i % 3 == 1 && i < 3 * s1 ? 1 : i % 3 == 2 && i < 3 * s2 ? 2 : 0;
        } else {
          // contiguous (ERNIE, as Qwen2-VL): the first section[0] frequencies turn by the temporal
          // position, the next section[1] by the height, the last section[2] by the width
          if (s0 < 0 || s1 < 0 || s2 < 0 || s0 + s1 + s2 != dim / 2)
            fail("multimodal RoPE: contiguous sections must add up to the rotary pairs");
          for (int i = 0; i < dim / 2; ++i) ropes[0].sel[size_t(i)] = i < s0 ? 0 : i < s0 + s1 ? 1 : 2;
        }
      }
    }
    int window = 0;
    if (const json::Value* sw = a.find("sliding_window")) window = sw->integer();
    if (const json::Value* sc = c.find("conv")) {
      scK = sc->at("kernel").integer();
      if (scK < 2 || scK > 9) fail("short convolution: 2 to 9 taps");
      if (H % 64) fail("short convolution: a hidden size that is a multiple of 64");
    }
    const json::Value* sn = c.find("sandwich_norm");
    const bool sandwich = sn && sn->b;
    if (const json::Value* ma = c.find("mlp_act")) {
      if (ma->type != json::Value::kString) fail("mlp_act must be a string");
      if (ma->str == "gelu") mlp_gelu = true;
      else if (ma->str != "silu") fail("mlp_act: silu or gelu");
    }
    rpos.assign(size_t(opt.max_context) * 3, 0);
    if (H % 8 || I % 8 || gHeads * gDim % 8 || aHeads * aDim % 8) fail("channel counts must be multiples of 8");
    if (aHeads % aKv || aHeads / aKv > 16) fail("attention: query heads must be a multiple (up to 16) of key heads");
    if (aDim % 16 || aDim > 512 || gDim % 8 || gDim > 256) fail("head sizes: attention a multiple of 16 up to 512, "
                                                                 "Gated DeltaNet a multiple of 8 up to 256");
    for (const json::Value& s : m.at("tokenizer").at("stop_ids").arr) info.stop_ids.push_back(s.integer());
    L0 = 0;
    L1 = NL;
    model_id = 1469598103934665603ull;
    {  // the weights' SHA-256 as the converter recorded it (a manifest without one: the manifest)
      std::string key = readFile(dir + "/model.json");
      if (const json::Value* f = m.find("files"))
        if (const json::Value* w = f->find("weights.safetensors")) key = info.precision + w->string();
      for (unsigned char ch : key) model_id = (model_id ^ ch) * 1099511628211ull;
    }
    if (opt.front_layers) {
      if (!opt.front.empty()) fail("front and front_layers: a board is the front one or has one, not both");
      if (opt.front_layers < 1 || opt.front_layers >= NL)
        fail("front_layers: 1 to " + std::to_string(NL - 1) + " of the model's " + std::to_string(NL) + " layers");
      L1 = opt.front_layers;
    }
    if (!opt.front.empty()) frontConnect();  // (L0: the layers the front board runs)
    two_rows = opt.speculative && opt.load_head && c.find("mtp") != nullptr;
    mtp = two_rows && L1 == NL;
    info.vocab = V;
    info.hidden = H;
    info.layers = NL;
    info.max_context = opt.max_context;
    info.prefill_chunk = opt.prefill_chunk;
    info.speculative = mtp;
    info.sequences = opt.sequences;

    if (opt.npu_core < -1 || opt.npu_core >= dev.coreCount())
      fail("npu_core: -1 (all of them) or 0 to " + std::to_string(dev.coreCount() - 1));
    ncore = opt.npu_core < 0 ? npu::kAllCores : opt.npu_core;
    wf = std::make_unique<WeightFile>(dir + "/weights.safetensors");
    pass[kOne].M = 1;
    pass[kTwo].M = 2;
    pass[kTail16].M = 16;
    pass[kTail32].M = 32;
    pass[kTail48].M = 48;
    pass[kBlock].M = pass[kBlock2].M = opt.prefill_chunk;
    pass[kOne].used = pass[kBlock].used = true;
    pass[kTwo].used = two_rows;
    // (+ 1: the MTP layer runs one row less than a whole first block, on that block's lane. That must not
    // take a tail pass, which the other lane's short last block may be using at the same time.)
    pass[kTail16].used = opt.prefill_chunk > pass[kTail16].M + 1;
    pass[kTail32].used = opt.prefill_chunk > pass[kTail32].M + 1;
    pass[kTail48].used = opt.prefill_chunk > pass[kTail48].M + 1;
    pass[kBlock2].used = opt.overlap;
    if (opt.sequences < 1 || opt.sequences > 4) fail("sequences: 1 to 4");
    if (opt.sequences > 1 && (!opt.front.empty() || opt.front_layers)) fail("sequences: not over two boards");
    pass[kFour].M = std::max(2, opt.sequences);
    pass[kFour].used = opt.sequences > 1;
    const Tensor& e = wf->get("embed", w8 ? "I8" : "F16", {V, H});
    if (w8) {
      embed8 = e.as<int8_t>();
      embed_s = f32("embed.scale", {V});
      const json::Value* q = c.find("quant");
      rotated = q && q->find("rotation") && q->at("rotation").b;
      if (rotated) {
        rblock = H;
        if (const json::Value* rb = q->find("residual_blocks"); rb && rb->arr.size() == 2) {
          rm = (*rb)[0].integer();
          rblock = (*rb)[1].integer();
        }
        if (rm * rblock != H || rblock & (rblock - 1))
          fail("rotations need power-of-2 widths (the residual one in blocks)");
        if (sandwich && rm != 1) fail("sandwich norms with a residual rotation in blocks: not handled");
        if (rm > 1) o_res = f32("rot.o0", {rm, rm});
        s0 = f32("rot.s0", {rblock});
        fn_u.assign(size_t(H), 0.f);
        dm = q->at("down_blocks")[0].integer();
        dblock = q->at("down_blocks")[1].integer();
        if (dm * dblock != I || dblock & (dblock - 1)) fail("bad down-projection rotation blocks");
        if (gHeads || scK) s_out = f32("rot.s_out", {gHeads ? gHeads * gDim : H});  // (LFM3: conv's out_proj)
        s_o = f32("rot.s_o", {aHeads * aDim});
        s_down = f32("rot.s_down", {dblock});
        o_down = f32("rot.o_down", {dm, dm});
      }
    } else {
      embed = e.as<half>();
    }
    head_w = e.data;
    head_bytes = e.bytes;
    head_s = embed_s;
    if (const json::Value* te = c.find("tie_embeddings"); te && !te->b) {
      head_tied = false;
      const Tensor& hd = wf->get("head", w8 ? "I8" : "F16", {V, H});
      head_w = hd.data;
      head_bytes = hd.bytes;
      if (w8) head_s = f32("head.scale", {V});
    }
    final_norm = f32("final_norm", {H});

    const json::Value& types = c.at("layer_types");
    if (int(types.size()) != physLayers) fail("layer_types does not match the layer count");
    layers.resize(size_t(L1 - L0));
    size_t bytes = 0;
    if (opt.address_space_split < 0 || opt.address_space_split >= (loops > 1 ? physLayers : NL))
      fail("address_space_split: a layer index");
    if (opt.address_space_split > 0) dev1 = std::make_unique<npu::Device>(npu::Device::open(dev.path(), 1));
    const int loadEnd = loops > 1 ? physLayers : L1;
    for (int l = L0; l < loadEnd; ++l) {
      Layer& L = layers[size_t(l - L0)];
      L.dom = dev1 && l >= opt.address_space_split;
      bdev = L.dom ? dev1.get() : &dev;
      const std::string p = "l" + std::to_string(l) + ".";
      const std::string& ty = types[size_t(l % physLayers)].string();
      if (ty == "attention" || ty == "sliding_attention") {
        const auto r = rope_of.find(ty);
        if (r == rope_of.end()) fail("layer " + std::to_string(l) + ": no rotary table for " + ty);
        if (ty == "sliding_attention" && window < 1) fail("sliding_attention layers without a sliding_window");
        loadAttention(L, p, true, ty == "sliding_attention" ? window : 0, r->second);
      } else if (ty == "conv") {
        if (!scK) fail("layer " + std::to_string(l) + ": a convolution layer, but no conv.kernel");
        loadConv(L, p);
      } else {
        if (!gHeads || ty != "gdn") fail("layer " + std::to_string(l) + ": unknown type");
        L.in_norm = f32(p + "in_norm", {H});
        L.post_norm = f32(p + "post_norm", {H});
        if (w4) {
          L.in_proj = linear4(p + "in_proj", H, gProj - 2 * gHeads);
          L.ab = linear(p + "in_proj_ab", H, 2 * gHeads);
        } else {
          L.in_proj = linear(p + "in_proj", H, gProj);
        }
        L.out_proj = body(p + "out_proj", gHeads * gDim, H);
        {
          const float* cw = f32(p + "conv", {gQkv, convK});
          L.conv_wt.resize(size_t(gQkv) * convK);
          for (int c = 0; c < gQkv; ++c)
            for (int j = 0; j < convK; ++j) L.conv_wt[size_t(j) * gQkv + c] = cw[size_t(c) * convK + j];
        }
        L.neg_a = f32(p + "neg_a", {gHeads});
        L.dt_bias = f32(p + "dt_bias", {gHeads});
        L.gnorm = f32(p + "gnorm", {gDim});
        for (int b = 0; b < 2; ++b) {
          L.conv_state[b].assign(size_t(gQkv) * (convK - 1), 0.f);
          L.state[b].assign(size_t(gHeads) * gDim * gDim, 0.f);
        }
        L.gate_up = body(p + "gate_up", H, 2 * I);
        L.down = body(p + "down", I, H, true);
      }
      if (sandwich) {
        L.sand_op = f32(p + "sand_op", {H});
        L.sand_ffn = f32(p + "sand_ffn", {H});
      }
      for (const Lin* x : {&L.in_proj, &L.out_proj, &L.gate_up, &L.down, &L.ab})
        bytes += x->w4 ? size_t(x->K) * x->N / 2 : size_t(x->K) * x->N * ieb();
    }
    if (loops > 1) {  // logical layers: the physical layers one after another, `loops` times; shared weights
      for (int q = 1; q < loops; ++q)
        for (int i = 0; i < physLayers; ++i) {
          Layer& src = layers[size_t(i)];
          Layer& dst = layers[size_t(q * physLayers + i)];
          dst = src;
          for (int k = 0; k < kPasses; ++k)
            for (int s4 = 0; s4 < 4; ++s4) dst.prog[k][s4].reset();
          if (src.attn && !src.window) dst.attn_index = n_attn++;
        }
    }
    bdev = &dev;
    if (mtp) {
      mtp_ne = f32("mtp.norm_e", {H});
      mtp_nh = f32("mtp.norm_h", {H});
      mtp_final = f32("mtp.final_norm", {H});
      mtp_fc = linear("mtp.fc", 2 * H, H);
      loadAttention(mtp_layer, "mtp.", false);
      if (const json::Value* dv = m.find("draft_vocab")) {
        std::istringstream is(readFile(dir + "/" + dv->at("file").string()));
        for (long id; is >> id;) {
          if (id < 0 || id >= V) fail("draft vocabulary: id out of range");
          draft_ids.push_back(int32_t(id));
        }
        if (draft_ids.empty() || draft_ids.size() % 32) fail("draft vocabulary: a multiple of 32 ids");
      }
    }
    // The vocabulary head (the embedding table, tied) in 8 blocks, each a few
    // tens of MB of weights. Every block but the last is a whole number of the
    // NPU's output groups (32 channels in int8, 16 in float16): the NPU writes
    // whole groups, so a block ending inside one would write over the first
    // channels of the next. The last block may: the buffer has room after it.
    const int align = w8 ? 32 : 16;
    head_block = (V + 8 * align - 1) / (8 * align) * align;
    head_blocks = (V + head_block - 1) / head_block;
    const bool has_head = opt.load_head && L1 == NL;  // (the front board and load_head=false have none)
    const bool head_on[kPasses] = {
        has_head,
        has_head && mtp,
        has_head && opt.all_logits,
        has_head && opt.all_logits,
        has_head && opt.all_logits,
        has_head && opt.all_logits,
        has_head && opt.all_logits && opt.overlap,
        has_head && opt.sequences > 1,
    };
    for (int b = 0; has_head && b < head_blocks; ++b) {
      const int n = std::min(head_block, V - b * head_block);
      const uint8_t* w = head_w + size_t(b) * head_block * H * ieb();
      head[kOne].push_back(std::make_unique<Conv2d>(dev, linearDesc(H, n, 1, w8), w, nullptr, ncore));
      for (int k = kTwo; k < kPasses; ++k)
        if (pass[k].used && head_on[k])
          head[k].push_back(std::make_unique<Conv2d>(dev, linearDesc(H, n, pass[k].M, w8), w, nullptr, ncore,
                                                     *head[kOne][size_t(b)]));
    }
    info.decode_weight_bytes = bytes + (has_head ? head_bytes : 0);
    info.first_layer = L0;
    info.last_layer = L1;
    if (!draft_ids.empty()) {
      const size_t K = draft_ids.size(), rb = size_t(H) * ieb();
      draft_w.resize(K * rb);
      for (size_t i = 0; i < K; ++i) std::memcpy(&draft_w[i * rb], head_w + size_t(draft_ids[i]) * rb, rb);
      if (w8) {
        for (int32_t id : draft_ids) draft_s.push_back(head_s[id]);
      }
      for (size_t r0 = 0; r0 < K; r0 += kDraftBlock) {
        const int n = int(std::min(K - r0, kDraftBlock));
        draft_head.push_back(
            std::make_unique<Conv2d>(dev, linearDesc(H, n, 1, w8), &draft_w[r0 * rb], nullptr, ncore));
      }
      draft_out = npuBuffer(K * oeb());
    }

    // Buffers, bindings, programs.
    for (int k = 0; k < kPasses; ++k) {
      Pass& P = pass[k];
      if (!P.used) continue;
      const size_t M = size_t(P.M), ie = ieb(), oe = oeb();
      for (Pass* Q : {&P, dev1 ? &pass1[k] : nullptr}) {  // the layers' buffers, per address space
        if (!Q) continue;
        Pass& P = *Q;
        bdev = Q == &pass1[k] ? dev1.get() : &dev;
        P.M = int(M);
        P.used = true;
        P.x = npuBuffer(M * size_t(std::max(H, I)) * ie);
        P.proj = npuBuffer(M * size_t(projWidth()) * oe);
        P.mix = npuBuffer(M * size_t(mixWidth()) * ie);
        P.o = npuBuffer(M * size_t(H) * oe);
        P.gu = npuBuffer(M * size_t(2 * I) * oe);
        P.mid = npuBuffer(M * size_t(I) * ie);
        int down_ks = 1;
        for (const Layer& L : layers)
          if (!L.down.w4 && L.down.nb > 1) down_ks = std::max(down_ks, L.down.nb);
        if (mtp && !mtp_layer.down.w4 && mtp_layer.down.nb > 1) down_ks = std::max(down_ks, mtp_layer.down.nb);
        P.d = npuBuffer(size_t(down_ks) * M * size_t(H) * oe);
        P.xs.assign(M, 1.f);
        if (w4) {  // (int4: the NPU reads past a tensor; mapped guards after them)
          P.x4 = npuBuffer(M * size_t(std::max(H, I)) + 256 * 1024);
          P.mix4 = npuBuffer(M * size_t(mixWidth()) + 256 * 1024);
          P.mid4 = npuBuffer(M * size_t(I) + 256 * 1024);
          // the int8 layer beside an int4 in_proj: a Gated DeltaNet's a / b gates, or the per-head gates
          if (const int ab = gHeads ? 2 * gHeads : head_gate ? gate_rows : 0) P.ab = npuBuffer(M * size_t(ab) * 4);
          size_t most = 0;  // (the layers run one after another: one output buffer serves them all)
          for (const Layer& L : layers)
            for (const Lin* x : {&L.in_proj, &L.out_proj, &L.gate_up, &L.down})
              if (x->w4) most = std::max(most, size_t(x->nb) * x->N * 2 * M * 2);
          P.out16 = npuBuffer(most + 256 * 1024);
        }
      }
      bdev = &dev;
      if (head_on[k]) P.logits = npuBuffer(M * (size_t(V) + 32) * oe);  // (+32: the last block's whole group)
      for (Layer& L : layers) bindLayer(L, k);
      if (mtp) {
        bindLayer(mtp_layer, k);
        P.xcat = npuBuffer(M * size_t(2 * H) * ie);
        Conv2d& cv = *mtp_fc.conv[k];
        cv.bindInput(P.xcat.get());
        cv.bindOutput(P.o.get());
        mtp_fc_prog[k] = std::make_unique<Program>(dev, ncore);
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
        head_prog[k] = std::make_unique<Program>(dev, ncore);
        head_prog[k]->append(all);
      }
    }

    if (!draft_head.empty()) {
      draft_prog = std::make_unique<Program>(dev, ncore);
      std::vector<npu::TaskCommands> all;
      for (size_t b = 0; b < draft_head.size(); ++b) {
        draft_head[b]->bindInput(pass[kOne].x.get());
        draft_head[b]->bindOutput(draft_out.get(), b * kDraftBlock * oeb());
        for (const npu::TaskCommands& t : draft_head[b]->commands()) all.push_back(t);
      }
      draft_prog->append(all);
    }

    // CPU side.
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    first_cpu = opt.pin_threads && ncpu >= 8 ? int(ncpu) - 4 : -1;  // RK3588: cores 4..7 are the big ones
    const int threads = std::max(1, std::min(opt.threads, first_cpu >= 0 ? 4 : int(ncpu)));
    pool = std::make_unique<Pool>(threads, first_cpu);
    const size_t C = size_t(pass[kBlock].M);
    h.assign(C * H, 0.f);
    if (opt.overlap) h2.assign(C * H, 0.f);
    xn.assign(C * H, 0.f);
    proj.assign(C * size_t(projWidth()), 0.f);
    mix.assign(C * size_t(mixWidth()), 0.f);
    tmp.assign(C * H, 0.f);
    gu.assign(C * 2 * I, 0.f);
    mid.assign(C * I, 0.f);
    q.assign(C * aHeads * aDim, 0.f);
    tmp_down.assign(size_t(threads) * I, 0.f);  // (one per worker: rotateDown's scratch)
    io_buf4.assign(size_t(threads) * 4 * size_t(H), 0.f);  // (4-row L1/L2 buffer for fused sandwich_norm)
    logits.assign(size_t(V), 0.f);
    if (gHeads) {
      const size_t R = size_t(gHeads / gKHeads), D = size_t(gDim);
      gdn_ws.resize(size_t(threads));
      for (GdnScratch& g : gdn_ws) {
        g.q.assign(C * D, 0.f), g.k.assign(C * D, 0.f), g.o.assign(C * D, 0.f);
        g.v.assign(R * C * D, 0.f), g.decay.assign(R * C, 0.f), g.beta.assign(R * C, 0.f), g.qk.assign(C, 0.f);
      }
    }
    {
      const size_t nv = size_t(kAttnRows * (aHeads / aKv) + 3) / 4 * 4;
      attn_ws.resize(size_t(threads));
      for (AttnScratch& w : attn_ws) {
        w.s.assign(nv * local_span, 0.f);
        w.p.assign(nv * local_span, 0.f);
        w.q.assign(nv * size_t(aDim), 0.f);
        w.kt.assign(size_t(aDim) * 16, 0.f);
        w.vt.assign(size_t(local_span) * 16, 0.f);
        w.valid.assign(nv, 0);
        w.jn.assign(nv, 0);
      }
    }
    if (opt.npu_attention && aKv <= 16 && opt.max_context > kNpuAttnFrom) {
      attn_npu.resize(size_t(n_attn));
      npu_m = C * (aHeads / aKv);
      const size_t sk = size_t((ctx_pad + kSChunk - 1) / kSChunk) * kSChunk;  // keys the score chunks cover
      for (int kvh = 0; kvh < aKv; ++kvh) {
        qbuf.push_back(npuBuffer(size_t(npu_m) * aDim * 2));
        sbuf.push_back(npuBuffer(sk * npu_m * 2));
        obuf.push_back(npuBuffer(size_t(ctx_pad + kPChunk - 1) / kPChunk * aDim * npu_m * 2));
      }
      attn_inv.assign(size_t(aKv) * npu_m, 0.f);
      attn_pmax.assign(size_t(aKv) * 2 * threads * npu_m, 0.f);
      attn_gmax.assign(size_t(aKv) * npu_m, 0.f);
      attn_valid.assign(size_t(npu_m), 0);
    }
    cap.resize(size_t(NL));
    if (mtp) {
      hfin.assign(C * H, 0.f);
      hm.assign(C * H, 0.f);
      xcat.assign(C * 2 * H, 0.f);
      logits2.assign(2 * size_t(V), 0.f);
    }
    initSeqs();
  }

  // ---- several sequences -------------------------------------------------------------
  // The current sequence's context lives in the members (pos, rpos, the layers' states and
  // caches, the MTP layer's, logits): everything single-sequence works on it unchanged. The
  // others wait in `seqs`, the current one's slot there empty; use() swaps the vectors (no
  // copy). decodeBatch() swaps each row's sequence in for the parts that read its context.
  struct SeqLayer {
    LineVec conv_state[2], state[2];
    int cur = 0;
    std::vector<half> kc, vc;
  };
  struct Seq {
    int pos = 0, mtp_pos = 0, rope_delta = 0;
    std::vector<int32_t> rpos, mtp_t;
    std::vector<float> mtp_h;
    LineVec logits;
    std::vector<SeqLayer> layers;
    SeqLayer mtp;
  };
  std::vector<Seq> seqs;
  int live = 0;

  static void swapLayer(Layer& L, SeqLayer& x) {
    for (int b = 0; b < 2; ++b) {
      L.conv_state[b].swap(x.conv_state[b]);
      L.state[b].swap(x.state[b]);
    }
    std::swap(L.cur, x.cur);
    L.kc.swap(x.kc);
    L.vc.swap(x.vc);
  }
  void swapTop(Seq& x) {
    std::swap(pos, x.pos);
    std::swap(mtp_pos, x.mtp_pos);
    std::swap(rope_delta, x.rope_delta);
    rpos.swap(x.rpos);
    mtp_t.swap(x.mtp_t);
    mtp_h.swap(x.mtp_h);
    logits.swap(x.logits);
  }
  void swapAll(Seq& x) {
    swapTop(x);
    for (size_t l = 0; l < layers.size(); ++l) swapLayer(layers[l], x.layers[l]);
    if (mtp) swapLayer(mtp_layer, x.mtp);
  }
  void initSeqs() {
    seqs.assign(size_t(opt.sequences), Seq());
    for (Seq& x : seqs) x.layers.resize(layers.size());  // (the current one's slot: empty vectors)
    auto shape = [](const Layer& L, SeqLayer& x) {
      for (int b = 0; b < 2; ++b) {
        x.conv_state[b].assign(L.conv_state[b].size(), 0.f);
        x.state[b].assign(L.state[b].size(), 0.f);
      }
      x.kc.assign(L.kc.size(), half(0.f));
      x.vc.assign(L.vc.size(), half(0.f));
    };
    for (int i = 1; i < opt.sequences; ++i) {
      Seq& x = seqs[size_t(i)];
      x.rpos.assign(rpos.size(), 0);
      x.logits.assign(logits.size(), 0.f);
      for (size_t l = 0; l < layers.size(); ++l) shape(layers[l], x.layers[l]);
      if (mtp) shape(mtp_layer, x.mtp);
    }
    live = 0;
  }
  void use(int i) {
    if (i < 0 || i >= opt.sequences)
      fail("use: sequence " + std::to_string(i) + " of " + std::to_string(opt.sequences));
    if (i == live) return;
    swapAll(seqs[size_t(live)]);  // the current one into its slot (the members get that slot's empty vectors)
    swapAll(seqs[size_t(i)]);     // and sequence i out of its
    live = i;
    for (AttnNpu& A : attn_npu) A.synced = 0;  // (its NPU copies hold another context's keys)
  }
  int positionOf(int i) const {
    if (i < 0 || i >= opt.sequences) fail("position: no sequence " + std::to_string(i));
    return i == live ? pos : seqs[size_t(i)].pos;
  }

  /// A row of each of `n` sequences through the model at once: the NPU's linear layers on all
  /// the rows (pass kFour), each row's recurrence and attention on its own sequence's context.
  void decodeBatch(const int32_t* toks, const int* sq, int n, float* out) {
    if (n < 1 || n > opt.sequences)
      fail("decodeBatch: 1 to " + std::to_string(opt.sequences) + " rows, not " + std::to_string(n));
    if (L1 != NL || !opt.front.empty()) fail("decodeBatch: not over two boards");
    needHead();
    for (int r = 0; r < n; ++r) {
      if (sq[r] < 0 || sq[r] >= opt.sequences) fail("decodeBatch: no sequence " + std::to_string(sq[r]));
      for (int u = 0; u < r; ++u)
        if (sq[u] == sq[r]) fail("decodeBatch: sequence " + std::to_string(sq[r]) + " twice");
      if (toks[r] < 0 || toks[r] >= V) fail("decodeBatch: token id outside the vocabulary");
      if (positionOf(sq[r]) + 1 > opt.max_context) fail("context full");
    }
    const CallerPin pin(first_cpu);
    const auto t0 = Clock::now();
    auto other = [&](int r) -> Seq* { return sq[r] == live ? nullptr : &seqs[size_t(sq[r])]; };
    int prow[4];
    for (int r = 0; r < n; ++r) {
      Seq* x = other(r);
      if (x) swapTop(*x);
      setRpos(1, pos, nullptr);
      prow[r] = pos;
      if (x) swapTop(*x);
      embedRow(toks[r], &h[size_t(r) * H]);
    }
    const int k = n == 1 ? kOne : kFour;
    for (int l = L0; l < L1; ++l) {
      if (isLoopBoundary(l)) loopNormRows(h.data(), n);
      layerForward(layers[size_t(l - L0)], k, n, 0, h.data(), false, sq, prow);
    }
    for (int r = 0; r < n; ++r) finalNorm(&h[size_t(r) * H], &xn[size_t(r) * H], final_norm);
    Pass& P = pass[k];
    put(P, *P.x, xn.data(), H, n, H);
    runProg(*head_prog[k]);
    get(P, *P.logits, n, V, head_s, out, V);
    for (int r = 0; r < n; ++r) {
      Seq* x = other(r);
      if (x) swapTop(*x);
      ++pos;
      std::copy(out + size_t(r) * V, out + size_t(r + 1) * V, logits.begin());
      if (x) swapTop(*x);
    }
    tm.decode_ms += msSince(t0);
    tm.decode_tokens += n;
  }
  /// decodeBatch's recurrences and attention: row by row, each with its own sequence's states,
  /// caches and positions swapped in.
  void batchMixer(Layer& L, int rows, const int* sq, const int* prow) {
    const size_t li = size_t(&L - layers.data());
    for (int r = 0; r < rows; ++r) {
      SeqLayer* x = sq[r] == live ? nullptr : &seqs[size_t(sq[r])].layers[li];
      std::vector<int32_t>* rp = sq[r] == live ? nullptr : &seqs[size_t(sq[r])].rpos;
      if (x) {
        swapLayer(L, *x);
        rpos.swap(*rp);
      }
      if (L.attn) {
        HoldCpu hold;
        attention(L, 1, prow[r], r);
      } else if (L.sconv) {
        shortConv(L, 1, false, r);
      } else {
        pool->run(gKHeads, [&](int kh, int w) { gdnHead(L, kh, 1, false, w, r); });
      }
      if (x) {
        swapLayer(L, *x);
        rpos.swap(*rp);
      }
    }
  }

  // ---- short gated convolution (LFM3) -------------------------------------------------
  /// `rows` tokens through a short convolution layer, channels c0 .. c0+n-1 (n a multiple of 4):
  /// B x into the causal depthwise convolution (no activation), times C, into mix. The state
  /// copies as convChannels has them (a speculative step's first token writes the spare one, the
  /// second reads it). Every token's sums run in one order: a block and a token at a time give
  /// the same bits.
  void shortConvChannels(Layer& L, int rows, bool spec, int c0, int n, int r0) {
    const int K1 = scK - 1;
    const size_t Hs = size_t(H), PN = 3 * Hs;
    const float* w = L.conv_wt.data();
    for (int t = 0; t < rows; ++t) {
      const int from = spec && t == 1 ? 1 - L.cur : L.cur, to = spec && t == 0 ? 1 - L.cur : L.cur;
      const float* sf = L.conv_state[from].data();
      float* st = L.conv_state[to].data();
      const float* pr = &proj[size_t(r0 + t) * PN];  // B | C | x
      float* out = &mix[size_t(r0 + t) * Hs];
      for (int i = 0; i < n; i += 4) {
        const size_t c = size_t(c0 + i);
        const float32x4_t bx = vmulq_f32(vld1q_f32(pr + c), vld1q_f32(pr + 2 * Hs + c));
        float32x4_t y = vmulq_f32(vld1q_f32(w + size_t(K1) * Hs + c), bx);
        float32x4_t sv[8];
        for (int j = 0; j < K1; ++j) sv[j] = vld1q_f32(sf + size_t(j) * Hs + c);
        for (int j = 0; j < K1; ++j) y = vfmaq_f32(y, vld1q_f32(w + size_t(j) * Hs + c), sv[j]);
        for (int j = 0; j + 1 < K1; ++j) vst1q_f32(st + size_t(j) * Hs + c, sv[j + 1]);
        vst1q_f32(st + size_t(K1 - 1) * Hs + c, bx);
        vst1q_f32(out + c, vmulq_f32(vld1q_f32(pr + Hs + c), y));
      }
    }
  }
  /// A short convolution layer's mixer on the threads, its channels in 16 independent ranges.
  void shortConv(Layer& L, int rows, bool spec, int r0 = 0) {
    const int per = H / 16;
    pool->run(16, [&](int b, int) { shortConvChannels(L, rows, spec, b * per, per, r0); });
  }

  // ---- Gated DeltaNet ------------------------------------------------------------
  /// The causal convolution of channels c0 .. c0+n-1 for one token (`pr`: its projections),
  /// state copy `from` -> `to` (the same one: in place), then silu, into dst. Four channels at a
  /// time over the [tap][channel] layouts.
  void convChannels(Layer& L, const float* pr, int c0, int n, int from, int to, float* dst) const {
    const int K1 = convK - 1;
    const size_t Q = size_t(gQkv);
    const float* sf = L.conv_state[from].data();
    float* st = L.conv_state[to].data();
    const float* w = L.conv_wt.data();
    for (int i = 0; i < n; i += 4) {
      const size_t c = size_t(c0 + i);
      const float32x4_t x = vld1q_f32(pr + c);
      float32x4_t y = vmulq_f32(vld1q_f32(w + size_t(K1) * Q + c), x);
      float32x4_t sv[8];
      for (int j = 0; j < K1; ++j) sv[j] = vld1q_f32(sf + size_t(j) * Q + c);
      for (int j = 0; j < K1; ++j) y = vfmaq_f32(y, vld1q_f32(w + size_t(j) * Q + c), sv[j]);
      for (int j = 0; j + 1 < K1; ++j) vst1q_f32(st + size_t(j) * Q + c, sv[j + 1]);
      vst1q_f32(st + size_t(K1 - 1) * Q + c, x);
      vst1q_f32(dst + i, vsiluq(y));
    }
  }

  /// The row sums k^T S and q^T S of a state (D x D, rows over the key dims), 16 columns at a
  /// time, each sum adding row after row.
  static void stateSums(const float* S, int D, const float* k, const float* q, float* kS, float* qS) {
    for (int j = 0; j < D; j += 16) {
      float32x4_t a[4], b[4];
      for (int u = 0; u < 4; ++u) a[u] = b[u] = vdupq_n_f32(0.f);
      for (int i = 0; i < D; ++i) {
        const float* r = S + size_t(i) * D + j;
        const float32x4_t ki = vdupq_n_f32(k[i]), qi = vdupq_n_f32(q[i]);
        for (int u = 0; u < 4; ++u) {
          const float32x4_t x = vld1q_f32(r + 4 * u);
          a[u] = vfmaq_f32(a[u], ki, x);
          b[u] = vfmaq_f32(b[u], qi, x);
        }
      }
      for (int u = 0; u < 4; ++u) vst1q_f32(kS + j + 4 * u, a[u]), vst1q_f32(qS + j + 4 * u, b[u]);
    }
  }
  /// So = decay Si + k delta^T; with kn / qn, also the next token's sums from So, in the same pass.
  static void stateUpdate(const float* Si, float* So, int D, const float* k, const float* delta, float decay,
                          const float* kn, const float* qn, float* kS, float* qS) {
    const float32x4_t dv = vdupq_n_f32(decay);
    if (!kn) {
      for (int i = 0; i < D; ++i) {
        const float* ri = Si + size_t(i) * D;
        float* ro = So + size_t(i) * D;
        const float32x4_t ki = vdupq_n_f32(k[i]);
        for (int j = 0; j < D; j += 4) vst1q_f32(ro + j, vfmaq_f32(vmulq_f32(vld1q_f32(ri + j), dv), ki, vld1q_f32(delta + j)));
      }
      return;
    }
    for (int j = 0; j < D; j += 16) {
      float32x4_t a[4], b[4], dl[4];
      for (int u = 0; u < 4; ++u) a[u] = b[u] = vdupq_n_f32(0.f), dl[u] = vld1q_f32(delta + j + 4 * u);
      for (int i = 0; i < D; ++i) {
        const float* ri = Si + size_t(i) * D + j;
        float* ro = So + size_t(i) * D + j;
        const float32x4_t ki = vdupq_n_f32(k[i]), kni = vdupq_n_f32(kn[i]), qni = vdupq_n_f32(qn[i]);
        for (int u = 0; u < 4; ++u) {
          const float32x4_t x = vfmaq_f32(vmulq_f32(vld1q_f32(ri + 4 * u), dv), ki, dl[u]);
          vst1q_f32(ro + 4 * u, x);
          a[u] = vfmaq_f32(a[u], kni, x);
          b[u] = vfmaq_f32(b[u], qni, x);
        }
      }
      for (int u = 0; u < 4; ++u) vst1q_f32(kS + j + 4 * u, a[u]), vst1q_f32(qS + j + 4 * u, b[u]);
    }
  }

  /// `rows` tokens through key head kh and the value heads it serves: the causal convolution of
  /// their channels and the norms, then each value head's recurrence over the tokens, then the
  /// gated output norm into mix. A token's state update and the next token's row sums share one
  /// pass over the state; every sum runs in the same order however many tokens come at once, so
  /// a block and a token at a time give the same bits. With `spec` (two tokens): the first reads
  /// the live copies and writes the spare ones, the second reads those and writes the live ones.
  /// A task owns its channels and states, so the key heads run in parallel.
  void gdnHead(Layer& L, int kh, int rows, bool spec, int w, int r0 = 0) {
    // (r0: the rows' first row in proj and mix, for one sequence's row of a decodeBatch)
    const int D = gDim, R = gHeads / gKHeads, PN = gProj, MX = gHeads * gDim;
    const int cur = L.cur, alt = 1 - cur;
    GdnScratch& g = gdn_ws[size_t(w)];
    auto fromOf = [&](int t) { return spec && t == 1 ? alt : cur; };
    auto toOf = [&](int t) { return spec && t == 0 ? alt : cur; };
    for (int t = 0; t < rows; ++t) {
      const float* pr = &proj[size_t(r0 + t) * PN];
      float* qv = &g.q[size_t(t) * D];
      float* kv = &g.k[size_t(t) * D];
      convChannels(L, pr, kh * D, D, fromOf(t), toOf(t), qv);
      convChannels(L, pr, gKHeads * D + kh * D, D, fromOf(t), toOf(t), kv);
      const float nq = dotF32(qv, qv, D), nk = dotF32(kv, kv, D);
      const float sq = 1.f / std::sqrt(nq + 1e-6f) / std::sqrt(float(D)), sk = 1.f / std::sqrt(nk + 1e-6f);
      const float32x4_t sqv = vdupq_n_f32(sq), skv = vdupq_n_f32(sk);
      for (int i = 0; i < D; i += 4)
        vst1q_f32(qv + i, vmulq_f32(vld1q_f32(qv + i), sqv)), vst1q_f32(kv + i, vmulq_f32(vld1q_f32(kv + i), skv));
      g.qk[size_t(t)] = dotF32(qv, kv, D);
      for (int r = 0; r < R; ++r) {
        const int hd = kh * R + r;
        convChannels(L, pr, 2 * gKHeads * D + hd * D, D, fromOf(t), toOf(t), &g.v[(size_t(r) * rows + t) * D]);
        const float a = pr[gQkv + gHeads * D + hd] + L.dt_bias[hd], b = pr[gQkv + gHeads * D + gHeads + hd];
        const float sp = a > 20.f ? a : std::log1p(std::exp(a));
        g.decay[size_t(r) * rows + t] = std::exp(L.neg_a[hd] * sp);
        g.beta[size_t(r) * rows + t] = sigmoid(b);
      }
    }
    for (int r = 0; r < R; ++r) {
      const int hd = kh * R + r;
      float kS[256], qS[256], delta[256];
      stateSums(&L.state[cur][size_t(hd) * D * D], D, &g.k[0], &g.q[0], kS, qS);
      for (int t = 0; t < rows; ++t) {
        // S' = decay S + k (beta (v - decay k^T S))^T; the output q^T S' = decay q^T S + (q . k) delta
        const float decay = g.decay[size_t(r) * rows + t], beta = g.beta[size_t(r) * rows + t], qk = g.qk[size_t(t)];
        const float* vv = &g.v[(size_t(r) * rows + t) * D];
        float* o = &g.o[size_t(t) * D];
        const float32x4_t bv = vdupq_n_f32(beta), dv = vdupq_n_f32(decay), qkv = vdupq_n_f32(qk);
        for (int j = 0; j < D; j += 4) {
          const float32x4_t dl = vmulq_f32(bv, vsubq_f32(vld1q_f32(vv + j), vmulq_f32(dv, vld1q_f32(kS + j))));
          vst1q_f32(delta + j, dl);
          vst1q_f32(o + j, vaddq_f32(vmulq_f32(dv, vld1q_f32(qS + j)), vmulq_f32(qkv, dl)));
        }
        const bool next = t + 1 < rows;
        stateUpdate(&L.state[fromOf(t)][size_t(hd) * D * D], &L.state[toOf(t)][size_t(hd) * D * D], D,
                    &g.k[size_t(t) * D], delta, decay, next ? &g.k[size_t(t + 1) * D] : nullptr,
                    next ? &g.q[size_t(t + 1) * D] : nullptr, kS, qS);
      }
      for (int t = 0; t < rows; ++t) {
        const float* o = &g.o[size_t(t) * D];
        const float rf = rmsFactor(o, D, eps);
        const float* z = &proj[size_t(r0 + t) * PN + gQkv + size_t(hd) * D];
        float sz[256];
        siluN(z, sz, D);
        float* out = &mix[size_t(r0 + t) * MX + size_t(hd) * D];
        const float32x4_t rv = vdupq_n_f32(rf);
        for (int j = 0; j < D; j += 4)
          vst1q_f32(out + j, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(o + j), rv), vld1q_f32(L.gnorm + j)), vld1q_f32(sz + j)));
      }
    }
  }

  // ---- attention: norms, RoPE, cache, then each (head, token) --------------
  void rope(float* x, const int32_t* p3, const Rope& rt) const {
    const int R = rt.dim / 2, active = rt.active;
    if (active == 0) return;
    if (p3[0] == p3[1] && p3[0] == p3[2]) {
      const int p = p3[0];
      if (p >= 0 && p < rt.lut_len) {
        const size_t off = size_t(p) * size_t(active);
        cpu::applyRopeContiguous(x, rt.cos_lut.data() + off, rt.sin_lut.data() + off, R, active);
        return;
      }
    }
    for (int i = 0; i < active; ++i) {
      const int p = p3[rt.sel[size_t(i)]];
      float c, s;
      if (p >= 0 && p < rt.lut_len) {
        const size_t idx = size_t(p) * size_t(active) + size_t(i);
        c = rt.cos_lut[idx];
        s = rt.sin_lut[idx];
      } else {
        const float f = float(p) * rt.inv_freq[size_t(i)];
        c = std::cos(f);
        s = std::sin(f);
      }
      cpu::ropePair(x[i], x[i + R], c, s);
    }
  }

  /// The cache tile offsets: key (j, kv head, dim) and value (j, kv head, dim).
  size_t kAt(int j, int kvh, int d) const {
    return ((size_t(kvh) * (ctx_pad / 16) + size_t(j / 16)) * aDim + size_t(d)) * 16 + size_t(j % 16);
  }
  size_t vAt(int j, int kvh, int d) const {
    return ((size_t(kvh) * (aDim / 16) + size_t(d / 16)) * ctx_pad + size_t(j)) * 16 + size_t(d % 16);
  }
  /// A sliding window's ring (Layer::ring): the same layouts over its 2 ring slots, at slot s.
  size_t rkAt(const Layer& L, int s, int kvh, int d) const {
    return ((size_t(kvh) * (2 * L.ring / 16) + size_t(s / 16)) * aDim + size_t(d)) * 16 + size_t(s % 16);
  }
  size_t rvAt(const Layer& L, int s, int kvh, int d) const {
    return ((size_t(kvh) * (aDim / 16) + size_t(d / 16)) * 2 * L.ring + size_t(s)) * 16 + size_t(d % 16);
  }

  // ---- attention on the NPU ----------------------------------------------------
  /// Chunk c of kv head `kvh`'s score products (made on first use, with the layout tables).
  Conv2d& npuScores(AttnNpu& A, int kvh, int c) {
    auto& v = A.s[kvh];
    if (v.size() <= size_t(c)) v.resize(size_t(c) + 1);
    if (!v[size_t(c)]) {
      const std::vector<uint16_t> zero(size_t(kSChunk) * aDim, 0);
      v[size_t(c)] = std::make_unique<Conv2d>(dev, linearDesc(aDim, kSChunk, npu_m, false),
                                              reinterpret_cast<const uint8_t*>(zero.data()), nullptr, ncore);
      Conv2d& cv = *v[size_t(c)];
      cv.bindInput(qbuf[size_t(kvh)].get());
      cv.bindOutput(sbuf[size_t(kvh)].get(), size_t(c) * kSChunk * npu_m * 2);
      if (inv_s.empty()) inv_s = invert(cv.weightOrder16(), size_t(kSChunk) * aDim);
    }
    return *v[size_t(c)];
  }
  /// Chunk c of kv head `kvh`'s weighted-value products.
  Conv2d& npuValues(AttnNpu& A, int kvh, int c) {
    auto& v = A.p[kvh];
    if (v.size() <= size_t(c)) v.resize(size_t(c) + 1);
    if (!v[size_t(c)]) {
      const std::vector<uint16_t> zero(size_t(aDim) * kPChunk, 0);
      // P x V can fold into enough rows to split by query instead of output
      // channel. A different core's fp16 rounding can change the next token.
      Conv2dDesc d = linearDesc(kPChunk, aDim, npu_m, false);
      d.keep_channel_split = true;
      v[size_t(c)] = std::make_unique<Conv2d>(dev, d, reinterpret_cast<const uint8_t*>(zero.data()), nullptr, ncore);
      Conv2d& cv = *v[size_t(c)];
      cv.bindInput(sbuf[size_t(kvh)].get(), size_t(c) * kPChunk * npu_m * 2);
      cv.bindOutput(obuf[size_t(kvh)].get(), size_t(c) * aDim * npu_m * 2);
      if (inv_p.empty()) inv_p = invert(cv.weightOrder16(), size_t(aDim) * kPChunk);
    }
    return *v[size_t(c)];
  }
  static std::vector<int32_t> invert(const std::vector<int32_t>& order, size_t n) {
    std::vector<int32_t> inv(n, -1);
    for (size_t i = 0; i < order.size(); ++i)
      if (order[i] >= 0) inv[size_t(order[i])] = int32_t(i);
    for (int32_t x : inv)
      if (x < 0) fail("NPU attention: a weight with no place in the layout");
    return inv;
  }
  /// The score chunks 0..k-1 of every kv head, one submission.
  Program& npuScoreProg(AttnNpu& A, int k) {
    if (A.sprog.size() < size_t(k)) A.sprog.resize(size_t(k));
    auto& pr = A.sprog[size_t(k) - 1];
    if (!pr) {
      pr = std::make_unique<Program>(dev, ncore);
      for (int kvh = 0; kvh < aKv; ++kvh)
        for (int c = 0; c < k; ++c) pr->append(npuScores(A, kvh, c).commands());
    }
    return *pr;
  }
  /// The value chunks g*kPGroup .. g*kPGroup+k-1 of every kv head, one submission.
  Program& npuValueProg(AttnNpu& A, int g, int k) {
    const size_t i = size_t(g) * kPGroup + size_t(k) - 1;
    if (A.pprog.size() <= i) A.pprog.resize(i + 1);
    auto& pr = A.pprog[i];
    if (!pr) {
      pr = std::make_unique<Program>(dev, ncore);
      for (int kvh = 0; kvh < aKv; ++kvh)
        for (int c = g * kPGroup; c < g * kPGroup + k; ++c) pr->append(npuValues(A, kvh, c).commands());
    }
    return *pr;
  }
  /// Brings the copies up to position n from the cache tiles, then flushes the chunks written.
  void npuCatchUp(Layer& L, AttnNpu& A, int n) {
    const int D = aDim, j0 = A.synced;
    if (j0 >= n) return;
    // tasks: (kv head, value chunk) -- each also writes its keys into their score chunk
    const int c0 = j0 / kPChunk, c1 = (n - 1) / kPChunk;
    for (int kvh = 0; kvh < aKv; ++kvh)
      for (int c = c0; c <= c1; ++c) npuValues(A, kvh, c), npuScores(A, kvh, c * kPChunk / kSChunk);
    const int nc = c1 - c0 + 1;
    pool->run(aKv * nc, [&](int task, int) {
      const int kvh = task / nc, c = c0 + task % nc;
      const int a = std::max(j0, c * kPChunk), b = std::min(n, (c + 1) * kPChunk);
      uint16_t* kw = npuScores(A, kvh, a / kSChunk).weights16();
      uint16_t* vw = npuValues(A, kvh, c).weights16();
      const uint16_t* kc = reinterpret_cast<const uint16_t*>(L.kc.data());
      const uint16_t* vc = reinterpret_cast<const uint16_t*>(L.vc.data());
      for (int j = a; j < b; ++j) {
        const int32_t* is = &inv_s[size_t(j % kSChunk) * D];
        const size_t kj = kAt(j, kvh, 0);
        for (int d = 0; d < D; ++d) kw[is[d]] = kc[kj + size_t(d) * 16];
        for (int d = 0; d < D; ++d) vw[inv_p[size_t(d) * kPChunk + size_t(j % kPChunk)]] = vc[vAt(j, kvh, d)];
      }
    });
    for (int kvh = 0; kvh < aKv; ++kvh) {
      for (int c = j0 / kSChunk; c <= (n - 1) / kSChunk; ++c) npuScores(A, kvh, c).syncWeights();
      for (int c = c0; c <= c1; ++c) npuValues(A, kvh, c).syncWeights();
    }
    A.synced = n;
  }

  /// A prompt block's attention on the NPU (rows pos0 .. pos0+rows-1, their keys and values
  /// already in the cache): the output, gated, into mix.
  void attentionNpu(Layer& L, int rows, int pos0) {
    AttnNpu& A = attn_npu[size_t(L.attn_index)];
    const int D = aDim, M = npu_m, group = aHeads / aKv, P = aProj, QH = aHeads * D, n = pos0 + rows;
    const int kS = (n + kSChunk - 1) / kSChunk, kP = (n + kPChunk - 1) / kPChunk;
    const float scale = 1.f / std::sqrt(float(D));
    const double npu0 = tm.npu_ms;  // (the caller times all of it as attention: the NPU's share is the NPU's)
    npuCatchUp(L, A, n);
    // queries x scale, float16, [D/8][M][8]; the vectors past the block's rows zero
    for (int kvh = 0; kvh < aKv; ++kvh) {
      half* qb = qbuf[size_t(kvh)]->as<half>();
      cpu::packQueries(q.data() + size_t(kvh) * group * D, rows, aHeads, group, D, M, scale, qb);
      qbuf[size_t(kvh)]->syncToDevice(0, size_t(M) * D * 2);
    }
    runProg(npuScoreProg(A, kS));
    // per query vector: mask the keys past its row, the max, the numerators (float16, in place
    // of the scores, zero up to the last value chunk's end) and their sum
    const int kn = kP * kPChunk, ng = kn / 8;  // keys the value products read, in groups of 8
    for (int kvh = 0; kvh < aKv; ++kvh) sbuf[size_t(kvh)]->syncFromDevice(0, size_t(kn) * M * 2);
    // tasks: (kv head, a range of key groups), each streaming its [8 keys][M][8] blocks; two passes
    // (the maxima, then the numerators and their sums), each vector's parts combined between them
    const int nr = std::min(ng, 2 * pool->size()), per_r = (ng + nr - 1) / nr;
    int* valid = attn_valid.data();
    for (int m = 0; m < M; ++m) valid[m] = m / group < rows ? pos0 + m / group + 1 : 0;
    float* pmax = attn_pmax.data();  // [kv head][range][M]
    pool->run(aKv * nr, [&](int task, int) {
      const int kvh = task / nr, r = task % nr;
      const half* sb = sbuf[size_t(kvh)]->as<const half>();
      float* mx = pmax + (size_t(kvh) * nr + r) * M;
      for (int m = 0; m < M; ++m) mx[m] = -INFINITY;
      const float32x4_t step = {0.f, 1.f, 2.f, 3.f}, ninf = vdupq_n_f32(-INFINITY);
      for (int jg = r * per_r; jg < std::min(ng, (r + 1) * per_r); ++jg) {
        const half* blk = sb + size_t(jg) * M * 8;
        for (int m = 0; m < M; ++m) {
          const int lim = valid[m] - jg * 8;
          if (lim <= 0) continue;
          const float16x8_t h = vld1q_f16(blk + size_t(m) * 8);
          float32x4_t lo = vcvt_f32_f16(vget_low_f16(h)), hi = vcvt_high_f32_f16(h);
          if (lim < 8) {
            const float32x4_t lv = vdupq_n_f32(float(lim));
            lo = vbslq_f32(vcltq_f32(step, lv), lo, ninf);
            hi = vbslq_f32(vcltq_f32(vaddq_f32(step, vdupq_n_f32(4.f)), lv), hi, ninf);
          }
          mx[m] = std::max(mx[m], vmaxvq_f32(vmaxq_f32(lo, hi)));
        }
      }
    });
    float* gmax = attn_gmax.data();  // [kv head][M]
    for (int kvh = 0; kvh < aKv; ++kvh)
      for (int m = 0; m < M; ++m) {
        float x = -INFINITY;
        for (int r = 0; r < nr; ++r) x = std::max(x, pmax[(size_t(kvh) * nr + r) * M + m]);
        gmax[size_t(kvh) * M + m] = x;
      }
    float* psum = attn_pmax.data();  // (reused) [kv head][range][M]
    pool->run(aKv * nr, [&](int task, int) {
      const int kvh = task / nr, r = task % nr;
      half* sb = sbuf[size_t(kvh)]->as<half>();
      float* sm = psum + (size_t(kvh) * nr + r) * M;
      const float* gm = gmax + size_t(kvh) * M;
      for (int m = 0; m < M; ++m) sm[m] = 0.f;
      const float32x4_t step = {0.f, 1.f, 2.f, 3.f}, zero = vdupq_n_f32(0.f);
      for (int jg = r * per_r; jg < std::min(ng, (r + 1) * per_r); ++jg) {
        half* blk = sb + size_t(jg) * M * 8;
        for (int m = 0; m < M; ++m) {
          half* x = blk + size_t(m) * 8;
          const int lim = valid[m] - jg * 8;
          if (lim <= 0) {
            std::memset(x, 0, 16);
            continue;
          }
          const float16x8_t h = vld1q_f16(x);
          const float32x4_t mv = vdupq_n_f32(gm[m]);
          float32x4_t lo = vexpq16(vsubq_f32(vcvt_f32_f16(vget_low_f16(h)), mv));
          float32x4_t hi = vexpq16(vsubq_f32(vcvt_high_f32_f16(h), mv));
          if (lim < 8) {
            const float32x4_t lv = vdupq_n_f32(float(lim));
            lo = vbslq_f32(vcltq_f32(step, lv), lo, zero);
            hi = vbslq_f32(vcltq_f32(vaddq_f32(step, vdupq_n_f32(4.f)), lv), hi, zero);
          }
          const float16x8_t e = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
          vst1q_f16(x, e);
          // the sum of the values as stored
          sm[m] += vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(e)), vcvt_high_f32_f16(e)));
        }
      }
    });
    const int used = rows * group;
    float* head_gates = head_gate ? gmax : nullptr;  // the maxima are no longer needed
    for (int kvh = 0; kvh < aKv; ++kvh)
      for (int m = 0; m < used; ++m) {
        float x = 0.f;
        for (int r = 0; r < nr; ++r) x += psum[(size_t(kvh) * nr + r) * M + m];
        attn_inv[size_t(kvh) * M + size_t(m)] = 1.f / x;
        if (head_gates) head_gates[size_t(kvh) * M + m] = headGate(m / group, kvh * group + m % group);
      }
    for (int kvh = 0; kvh < aKv; ++kvh) sbuf[size_t(kvh)]->syncToDevice(0, size_t(kn) * M * 2);
    for (int g = 0; g * kPGroup < kP; ++g) runProg(npuValueProg(A, g, std::min(kPGroup, kP - g * kPGroup)));
    for (int kvh = 0; kvh < aKv; ++kvh) obuf[size_t(kvh)]->syncFromDevice(0, size_t(kP) * D * M * 2);
    // A task owns 16 dimensions for one KV head. The CPU attention's
    // per-worker value tile holds at least kAttnSpan queries of that width.
    const int ndg = D / 16;
    pool->run(aKv * ndg, [&](int task, int w) {
      const int kvh = task / ndg, d = task % ndg * 16;
      const half* ob = obuf[size_t(kvh)]->as<const half>() + size_t(d) * M;
      float* sums = attn_ws[size_t(w)].vt.data();
      for (int m0 = 0; m0 < used; m0 += kAttnSpan) {
        const int count = std::min(kAttnSpan, used - m0);
        cpu::sumValues(ob + size_t(m0) * 8, M, D, kP, count, sums);
        for (int i = 0; i < count; ++i) {
          const int m = m0 + i, t = m / group, hh = kvh * group + m % group;
          const size_t at = size_t(kvh) * M + m, col = size_t(hh) * D + d;
          float sg[16];
          if (gated) sigmoidN(&proj[size_t(t) * P + QH + col], sg, 16);
          cpu::storeValues(sums, count, i, attn_inv[at], gated ? sg : nullptr, head_gates ? head_gates[at] : 1.f,
                           &mix[size_t(t) * QH + col]);
        }
      }
    });
    tm.attention_ms -= tm.npu_ms - npu0;
  }

  /// Row r's gate for head hh, a per-head output gate (LFM3): sigmoid of its gate row.
  float headGate(int r, int hh) const {
    return sigmoid(proj[size_t(r) * aProj + size_t((gated ? 2 : 1) * aHeads * aDim + 2 * aKv * aDim + hh)]);
  }

  /// A sliding-window layer's attention, rows pos0 .. pos0+rows-1 (their keys and values already in
  /// the cache): batched up to kAttnRows rows per task so each key/value tile converts fp16 -> fp32
  /// once across the batch, with kvh-major scheduling for L2/L3 residency. Every query vector's sums
  /// run in the same order as a single row, so a token gives the same bits fed alone or in a block.
  void attentionLocal(Layer& L, int rows, int pos0, int r0) {
    const int D = aDim, QH = aHeads * D, group = aHeads / aKv, W = L.window;
    const float scale = 1.f / std::sqrt(float(D));
    const int max_span = std::min(L.ring, local_span);
    const int max_br = std::min(kAttnRows, max_span - W - 14);
    if (max_br < 1) fail("sliding-window attention scratch too small");
    const int nb = (rows + max_br - 1) / max_br;
    auto runBatch = [&](int kvh, int bi, int w) {
      const int tb = bi * max_br, br = std::min(max_br, rows - tb);
      const int nv = br * group, nv4 = (nv + 3) / 4 * 4;
      const int p_first = pos0 + tb, p_last = p_first + br - 1;
      const int lo_min = std::max(0, p_first - W + 1);
      const int j0 = lo_min / 16 * 16, j1 = (p_last / 16 + 1) * 16, jn_all = j1 - j0;
      const int s0 = j0 % L.ring;
      AttnScratch& ws = attn_ws[size_t(w)];
      int row_lo[kAttnRows], row_end[kAttnRows], row_j0[kAttnRows], row_j1[kAttnRows];
      for (int r = 0; r < br; ++r) {
        const int p = p_first + r;
        row_lo[r] = std::max(0, p - W + 1) - j0;
        row_end[r] = p - j0 + 1;
        row_j0[r] = row_lo[r] / 16 * 16;
        row_j1[r] = ((p / 16 + 1) * 16) - j0;
        std::memcpy(&ws.q[size_t(r) * group * D], &q[(size_t(tb + r) * aHeads + size_t(kvh) * group) * D],
                    sizeof(float) * size_t(group) * D);
      }
      if (nv < nv4) std::fill(&ws.q[size_t(nv) * D], &ws.q[size_t(nv4) * D], 0.f);
      const bool conv_once = nv4 > 4;
      const half* kt_base = &L.kc[rkAt(L, s0, kvh, 0)];
      // Compute active [g_j0, g_j1) per group of 4 vectors
      int g_j0[kAttnRows * 4], g_j1[kAttnRows * 4];
      for (int m = 0; m < nv4; m += 4) {
        int a = jn_all, b = 0;
        for (int u = 0; u < 4 && m + u < nv; ++u) {
          const int r = (m + u) / group;
          a = std::min(a, row_j0[r]);
          b = std::max(b, row_j1[r]);
        }
        g_j0[m / 4] = a;
        g_j1[m / 4] = b;
      }
      for (int j = 0; j < jn_all; j += 16) {
        const half* kt16 = kt_base + size_t(j / 16) * D * 16;
        if (conv_once) {
          for (int i = 0; i < D * 16; i += 8) {
            const float16x8_t x = vld1q_f16(kt16 + i);
            vst1q_f32(&ws.kt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
            vst1q_f32(&ws.kt[size_t(i) + 4], vcvt_high_f32_f16(x));
          }
        }
        for (int m = 0; m < nv4; m += 4) {
          if (j < g_j0[m / 4] || j >= g_j1[m / 4]) continue;
          float* sm = &ws.s[size_t(m) * local_span + size_t(j)];
          if (conv_once)
            qkTile(&ws.q[size_t(m) * D], D, ws.kt.data(), sm, local_span);
          else
            qkTile(&ws.q[size_t(m) * D], D, kt16, sm, local_span);
        }
      }
      float sum[kAttnRows * 16];
      float hg_cache[kAttnRows * 16];
      for (int m = 0; m < nv4; ++m) {
        float* pm = &ws.p[size_t(m / 4) * local_span * 4 + size_t(m % 4)];
        const int ga = g_j0[m / 4], gb = g_j1[m / 4];
        if (m < nv) {
          const int r = m / group, rj0 = row_j0[r], rj1 = row_j1[r];
          for (int j = ga; j < rj0; ++j) pm[size_t(j) * 4] = 0.f;
          float mx;
          sum[m] = windowSoftmax(&ws.s[size_t(m) * local_span + size_t(rj0)], row_lo[r] - rj0, row_end[r] - rj0,
                                 rj1 - rj0, scale, pm + size_t(rj0) * 4, mx);
          for (int j = rj1; j < gb; ++j) pm[size_t(j) * 4] = 0.f;
          if (!gated) {
            const int hh = kvh * group + (m % group);
            hg_cache[m] = head_gate ? headGate(r0 + tb + r, hh) : 1.f;
          }
        } else {
          for (int j = ga; j < gb; ++j) pm[size_t(j) * 4] = 0.f;
        }
      }
      float o[4 * 16];
      for (int d = 0; d < D; d += 16) {
        const half* vt16 = &L.vc[rvAt(L, s0, kvh, d)];
        if (conv_once) {
          for (int i = 0; i < jn_all * 16; i += 8) {
            const float16x8_t x = vld1q_f16(vt16 + i);
            vst1q_f32(&ws.vt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
            vst1q_f32(&ws.vt[size_t(i) + 4], vcvt_high_f32_f16(x));
          }
        }
        for (int m = 0; m < nv4; m += 4) {
          const int ga = g_j0[m / 4], gb = g_j1[m / 4];
          const float* pg = &ws.p[size_t(m / 4) * local_span * 4 + size_t(ga) * 4];
          if (conv_once)
            pvTile(pg, ws.vt.data() + size_t(ga) * 16, gb - ga, o, 16);
          else
            pvTile(pg, vt16 + size_t(ga) * 16, gb - ga, o, 16);
          for (int u = 0; u < 4 && m + u < nv; ++u) {
            const int r = (m + u) / group, hh = kvh * group + (m + u) % group;
            const float inv = 1.f / sum[m + u];
            float* out = &mix[size_t(r0 + tb + r) * QH + size_t(hh) * D + d];
            if (gated) {
              float sg[16];
              sigmoidN(&proj[size_t(r0 + tb + r) * aProj + QH + size_t(hh) * D + d], sg, 16);
              for (int i = 0; i < 16; ++i) out[i] = o[u * 16 + i] * inv * sg[i];
            } else {
              const float hg = hg_cache[m + u];
              for (int i = 0; i < 16; ++i) out[i] = o[u * 16 + i] * inv * hg;
            }
          }
        }
      }
    };
    if (aKv >= pool->size()) {
      pool->run(aKv, [&](int kvh, int w) {
        for (int bi = 0; bi < nb; ++bi) runBatch(kvh, bi, w);
      });
    } else {
      pool->run(aKv * nb, [&](int task, int w) { runBatch(task / nb, task % nb, w); });
    }
  }

  void attention(Layer& L, int rows, int pos0, int r0 = 0) {
    // (r0: the rows' first row in proj and mix, for one sequence's row of a decodeBatch)
    attentionKV(L, rows, pos0, r0);
    if (L.window) {
      attentionLocal(L, rows, pos0, r0);
      return;
    }
    attentionGlobal(L, rows, pos0, r0);
  }
  /// The rows' queries (normed, rotated: into q_dst, default q) and their keys and values into the
  /// cache; when gate_dst is given, also saves only the output-gate slice (head_gate or gated).
  /// When need_q is given, skips Q norm/RoPE and gate copy for positions where need_q[p] == 0.
  void attentionKV(Layer& L, int rows, int pos0, int r0, float* q_dst = nullptr, float* gate_dst = nullptr,
                   const uint8_t* need_q = nullptr) {
    const int P = aProj, D = aDim, QH = aHeads * D, KO = gated ? 2 * QH : QH;  // KO: the keys' offset
    const int gate_off = (gated ? 2 : 1) * QH + 2 * aKv * D;
    float* qout = q_dst ? q_dst : q.data();
    const Rope& rt = ropes[size_t(L.rope)];
    forRows(rows, [&](int t0, int t1, int) {
      for (int t = t0; t < t1; ++t) {
        const float* pr = &proj[size_t(r0 + t) * P];
        const int32_t* p3 = &rpos[size_t(pos0 + t) * 3];
        if (!need_q || need_q[pos0 + t]) {
          for (int hh = 0; hh < aHeads; ++hh) {
            float* qq = &qout[(size_t(t) * aHeads + hh) * D];
            if (L.q_norm)
              rmsnorm(pr + hh * D, L.q_norm, qq, D, eps);
            else
              std::memcpy(qq, pr + hh * D, size_t(D) * sizeof(float));
            rope(qq, p3, rt);
          }
          if (gate_dst) {
            if (gated)
              std::memcpy(gate_dst + size_t(t) * QH, pr + QH, size_t(QH) * sizeof(float));
            else if (head_gate)
              std::memcpy(gate_dst + size_t(t) * aHeads, pr + gate_off, size_t(aHeads) * sizeof(float));
          }
        }
        for (int kvh = 0; kvh < aKv; ++kvh) {
          float k[512];
          if (L.k_norm)
            rmsnorm(pr + KO + kvh * D, L.k_norm, k, D, eps);
          else
            std::memcpy(k, pr + KO + kvh * D, size_t(D) * sizeof(float));
          rope(k, p3, rt);
          const float* v = pr + KO + aKv * D + kvh * D;
          if (L.ring) {  // both of its slots
            const int s = (pos0 + t) % L.ring;
            for (const int sl : {s, s + L.ring}) {
              half* kd = &L.kc[rkAt(L, sl, kvh, 0)];
              for (int i = 0; i < D; ++i) kd[size_t(i) * 16] = half(k[i]);
              for (int b = 0; b < D; b += 16) {
                half* vd = &L.vc[rvAt(L, sl, kvh, b)];
                vst1q_f16(vd, vcombine_f16(vcvt_f16_f32(vld1q_f32(v + b)), vcvt_f16_f32(vld1q_f32(v + b + 4))));
                vst1q_f16(vd + 8,
                          vcombine_f16(vcvt_f16_f32(vld1q_f32(v + b + 8)), vcvt_f16_f32(vld1q_f32(v + b + 12))));
              }
            }
            continue;
          }
          half* kd = &L.kc[kAt(pos0 + t, kvh, 0)];  // dim d at kd[d * 16]
          for (int i = 0; i < D; ++i) kd[size_t(i) * 16] = half(k[i]);
          for (int b = 0; b < D; b += 16) {
            half* vd = &L.vc[vAt(pos0 + t, kvh, b)];
            vst1q_f16(vd, vcombine_f16(vcvt_f16_f32(vld1q_f32(v + b)), vcvt_f16_f32(vld1q_f32(v + b + 4))));
            vst1q_f16(vd + 8, vcombine_f16(vcvt_f16_f32(vld1q_f32(v + b + 8)), vcvt_f16_f32(vld1q_f32(v + b + 12))));
          }
        }
      }
    });
  }
  /// A global layer's attention over the cache, causal (the rows' keys and values written).
  void attentionGlobal(Layer& L, int rows, int pos0, int r0) {
    const int P = aProj, D = aDim, QH = aHeads * D;
    if (!attn_npu.empty() && L.attn_index >= 0) {
      AttnNpu& A = attn_npu[size_t(L.attn_index)];
      A.synced = std::min(A.synced, pos0);  // these positions were just (re)written
      if (rows > 2 && pos0 + rows >= kNpuAttnFrom) {
        attentionNpu(L, rows, pos0);
        return;
      }
    }
    // A row's query vectors (the query heads of one key / value head) against the keys, one span
    // of kAttnSpan positions at a time; the spans' partial softmaxes merge in order below. A span
    // depends only on the positions, and every query vector's sums run in one order (qkTile,
    // pvTile), so a token gives the same result fed alone or in a block. A decode step (one or
    // two rows) reads the float16 tiles directly; a prompt block converts each tile to float32
    // once for up to kAttnRows rows.
    const float scale = 1.f / std::sqrt(float(D));
    const int group = aHeads / aKv;
    const size_t PS = size_t(group) * (D + 2);  // per (row, head, span): for each head, D outputs, max, sum
    // where (row, kv head, span 0)'s partial goes: rows in order, then kv heads, then spans
    std::vector<size_t>& base = attn_base;
    base.resize(size_t(rows) * aKv);
    size_t total = 0;
    for (int t = 0; t < rows; ++t) {
      const int spans = (pos0 + t + 1 + kAttnSpan - 1) / kAttnSpan;
      for (int kvh = 0; kvh < aKv; ++kvh, total += size_t(spans)) base[size_t(t) * aKv + kvh] = total;
    }
    if (attn_part.size() < total * PS) attn_part.resize(total * PS);
    const bool block = rows > 2;
    attn_tasks.clear();
    if (block) {
      const int n_all = pos0 + rows;
      for (int kvh = 0; kvh < aKv; ++kvh)
        for (int j0 = 0; j0 < n_all; j0 += kAttnSpan)
          for (int t0 = std::max(0, j0 - pos0); t0 < rows; t0 += kAttnRows)
            attn_tasks.push_back({t0, kvh, j0, std::min(rows, t0 + kAttnRows)});
    } else {
      for (int t = 0; t < rows; ++t)
        for (int kvh = 0; kvh < aKv; ++kvh)
          for (int j0 = 0; j0 < pos0 + t + 1; j0 += kAttnSpan) attn_tasks.push_back({t, kvh, j0, t + 1});
    }
    pool->run(int(attn_tasks.size()), [&](int task, int w) {
      const AttnTask& a = attn_tasks[size_t(task)];  // rows t..j1-1 (j1: the end row), span from j0
      AttnScratch& ws = attn_ws[size_t(w)];
      const int nrow = a.j1 - a.t, nv = nrow * group, nv4 = (nv + 3) / 4 * 4;
      // query vectors of the rows, [vector][D], padded to a multiple of 4 with zeros; how many of
      // the span's keys each sees, and its padded length
      int* valid = ws.valid.data();
      int* jn = ws.jn.data();
      for (int r = 0; r < nrow; ++r) {
        const int t = a.t + r;
        std::memcpy(&ws.q[size_t(r) * group * D], &q[(size_t(t) * aHeads + size_t(a.kvh) * group) * D],
                    sizeof(float) * size_t(group) * D);
        const int n = std::min(kAttnSpan, pos0 + t + 1 - a.j0);
        for (int g = 0; g < group; ++g) valid[r * group + g] = n, jn[r * group + g] = (n + 15) / 16 * 16;
      }
      for (int m = nv; m < nv4; ++m) {
        std::fill(&ws.q[size_t(m) * D], &ws.q[size_t(m + 1) * D], 0.f);
        valid[m] = valid[nv - 1], jn[m] = jn[nv - 1];
      }
      int jmax = 0;
      for (int m = 0; m < nv4; ++m) jmax = std::max(jmax, jn[m]);
      const half* kh = &L.kc[kAt(a.j0, a.kvh, 0)];  // the span's key tiles, [jmax/16][D][16]
      const size_t ldv = size_t(ctx_pad) * 16;      // from one value tile (16 dims) to the next
      const half* vh = &L.vc[vAt(a.j0, a.kvh, 0)];
      // scores: tile by tile of 16 keys, for every group of 4 vectors that sees into the tile
      for (int j = 0; j < jmax; j += 16) {
        const half* kt16 = kh + size_t(j / 16) * D * 16;
        if (block) {
          for (int i = 0; i < D * 16; i += 8) {
            const float16x8_t x = vld1q_f16(kt16 + i);
            vst1q_f32(&ws.kt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
            vst1q_f32(&ws.kt[size_t(i) + 4], vcvt_high_f32_f16(x));
          }
        }
        for (int m = 0; m < nv4; m += 4) {
          if (std::max(std::max(jn[m], jn[m + 1]), std::max(jn[m + 2], jn[m + 3])) <= j) continue;
          float* sm = &ws.s[size_t(m) * kAttnSpan + size_t(j)];
          if (block)
            qkTile(&ws.q[size_t(m) * D], D, ws.kt.data(), sm, kAttnSpan);
          else
            qkTile(&ws.q[size_t(m) * D], D, kt16, sm, kAttnSpan);
        }
      }
      // softmax numerators, [vector/4][j][4]; each vector's max and sum into its partial
      for (int m = 0; m < nv; ++m) {
        float mx;
        float* pm = &ws.p[size_t(m / 4) * kAttnSpan * 4 + size_t(m % 4)];
        const int jg = std::max(std::max(jn[m & ~3], jn[(m & ~3) + 1]), std::max(jn[(m & ~3) + 2], jn[(m & ~3) + 3]));
        const float sum = spanSoftmax(&ws.s[size_t(m) * kAttnSpan], valid[m], jn[m], scale, pm, mx);
        for (int j = jn[m]; j < jg; ++j) pm[size_t(j) * 4] = 0.f;
        const int t = a.t + m / group, g = m % group;
        float* part = &attn_part[(base[size_t(t) * aKv + a.kvh] + size_t(a.j0 / kAttnSpan)) * PS + size_t(g) * (D + 2)];
        part[D] = mx;
        part[D + 1] = sum;
      }
      for (int m = nv; m < nv4; ++m) {  // the padding vectors: no weight
        float* pm = &ws.p[size_t(m / 4) * kAttnSpan * 4 + size_t(m % 4)];
        for (int j = 0; j < jmax; ++j) pm[size_t(j) * 4] = 0.f;
      }
      // weighted values: value tile by tile of 16 dims, for every group of 4 vectors
      float o[4 * 16];
      for (int d = 0; d < D; d += 16) {
        const half* vt16 = vh + size_t(d / 16) * ldv;
        if (block) {
          for (int i = 0; i < jmax * 16; i += 8) {
            const float16x8_t x = vld1q_f16(vt16 + i);
            vst1q_f32(&ws.vt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
            vst1q_f32(&ws.vt[size_t(i) + 4], vcvt_high_f32_f16(x));
          }
        }
        for (int m = 0; m < nv4; m += 4) {
          const int jg = std::max(std::max(jn[m], jn[m + 1]), std::max(jn[m + 2], jn[m + 3]));
          const float* pg = &ws.p[size_t(m / 4) * kAttnSpan * 4];
          float* og = o;
          if (block)
            pvTile(pg, ws.vt.data(), jg, og, 16);
          else
            pvTile(pg, vt16, jg, og, 16);
          for (int u = 0; u < 4 && m + u < nv; ++u) {
            const int t = a.t + (m + u) / group, g = (m + u) % group;
            float* part = &attn_part[(base[size_t(t) * aKv + a.kvh] + size_t(a.j0 / kAttnSpan)) * PS + size_t(g) * (D + 2)];
            std::memcpy(part + d, og + size_t(u) * 16, sizeof(float) * 16);
          }
        }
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
          float* out = &mix[size_t(r0 + t) * QH + hh * D];
          if (gated) {
            const float* gate = &proj[size_t(r0 + t) * P + QH + hh * D];
            float sg[512];
          sigmoidN(gate, sg, D);
          for (int i = 0; i < D; ++i) out[i] = o[i] * inv * sg[i];
          } else if (head_gate) {
            const float hg = headGate(r0 + t, hh);
            for (int i = 0; i < D; ++i) out[i] = o[i] * inv * hg;
          } else {
            for (int i = 0; i < D; ++i) out[i] = o[i] * inv;
          }
        }
    }
  }

  // ---- d1: a whole sequence through each layer before the next ---------------------
  /// encode()'s per-worker scratch: scores [vectors][keys], numerators [vectors/4][keys][4],
  /// query vectors [vectors][dim], plus float32 key/value tiles converted once per same-mask batch.
  struct EncScratch {
    LineVec s, p, q, kt, vt;
  };
  std::vector<EncScratch> enc_ws;
  LineVec enc_q, enc_gate;  // every position's queries (normed, rotated) and output-gate slice
  int encGateStride() const { return gated ? aHeads * aDim : head_gate ? aHeads : 0; }
  std::vector<float> last_h;           // the final norm's output after the last position fed
  // feedMixed: per position from emb_from_base, whether its row is the one given (else its token's embedding)
  const uint8_t* emb_from = nullptr;
  int emb_from_base = 0;
  // DeepStack (Qwen3-VL): optional [ds_num][ds_rows][H] floats in the checkpoint's basis, added to
  // the residual stream after layers 0 .. ds_num - 1 at visual positions. ds_map maps prompt
  // positions relative to ds_base to rows of ds_data (-1: text); null means direct index (all visual).
  const float* ds_data = nullptr;
  const int32_t* ds_map = nullptr;
  int ds_num = 0, ds_rows = 0, ds_base = 0;
  float* ds_rot = nullptr;

  struct DeepStackGuard {
    Impl& m;
    DeepStackGuard(Impl& m, const float* data, const int32_t* map, int num, int rows, int base, float* rot) : m(m) {
      m.ds_data = data;
      m.ds_map = map;
      m.ds_num = num;
      m.ds_rows = rows;
      m.ds_base = base;
      m.ds_rot = rot;
    }
    ~DeepStackGuard() {
      m.ds_data = nullptr;
      m.ds_map = nullptr;
      m.ds_num = m.ds_rows = m.ds_base = 0;
      m.ds_rot = nullptr;
    }
  };

  void validateDeepStack(const float* deepstack, int num_deepstack) const {
    if (num_deepstack < 0) fail("deepstack: negative layer count");
    if (!num_deepstack) return;
    if (!deepstack) fail("deepstack: null pointer with non-zero layer count");
    if (num_deepstack > NL) fail("deepstack: more layers than the model has");
    if (!opt.front.empty()) fail("deepstack: every layer on this board");
  }

  /// Adds layer l's DeepStack visual features to visual positions in hr (called under lane_cpu).
  void addDeepStack(int l, int pos0, int rows, float* hr) const {
    const float* layer_ds = ds_data + size_t(l) * size_t(ds_rows) * size_t(H);
    for (int t = 0; t < rows; ++t) {
      const int idx = pos0 + t - ds_base;
      const int slot = ds_map ? ds_map[idx] : idx;
      if (slot < 0) continue;
      const float* src = layer_ds + size_t(slot) * size_t(H);
      float* dst = hr + size_t(t) * size_t(H);
      if (rotated) {
        std::copy(src, src + H, ds_rot);
        rotateResidual(ds_rot);
        for (int c = 0; c < H; ++c) dst[c] += ds_rot[c];
      } else {
        for (int c = 0; c < H; ++c) dst[c] += src[c];
      }
    }
  }

  /// Model::feedMixed: one prompt of tokens and given rows (an image's), in blocks as feed() takes a
  /// prompt, each row as feeding it alone gives.
  void feedMixed(const int32_t* ids, int n, const float* rows, const int32_t* pos3, int32_t placeholder,
                 const float* deepstack = nullptr, int num_deepstack = 0, const CancelCheck* cancel = nullptr) {
    if (n <= 0) fail("feedMixed: no positions");
    if (!opt.front.empty()) fail("feedMixed: every layer on this board (feedEmbeddings across two)");
    if (rotated && !s0) fail("feedMixed: the model's residual rotation signs are missing (convert it again)");
    validateDeepStack(deepstack, num_deepstack);
    std::vector<int32_t> tok(static_cast<size_t>(n));
    std::vector<float> emb(size_t(n) * H, 0.f);
    std::vector<uint8_t> from(size_t(n), 0);
    std::vector<int32_t> map;
    if (num_deepstack > 0) map.assign(static_cast<size_t>(n), -1);
    int top = 0, given = 0;
    for (int i = 0; i < n; ++i) {
      tok[size_t(i)] = ids[i] < 0 ? placeholder : ids[i];  // (the draft layer's view of an image row)
      if (ids[i] < 0) {
        std::copy(rows + size_t(given) * H, rows + size_t(given + 1) * H, emb.begin() + long(i) * H);
        from[size_t(i)] = 1;
        if (num_deepstack > 0) map[size_t(i)] = given;
        ++given;
      }
    }
    for (int i = 0; i < 3 * n; ++i) top = std::max(top, pos3[i]);
    std::vector<float> rot_buf;
    if (num_deepstack > 0 && given > 0 && rotated) rot_buf.resize(size_t(H));
    emb_from = from.data();
    emb_from_base = pos;
    try {
      DeepStackGuard ds(*this, num_deepstack > 0 && given > 0 ? deepstack : nullptr, map.empty() ? nullptr : map.data(),
                        num_deepstack > 0 && given > 0 ? num_deepstack : 0, given, pos,
                        rot_buf.empty() ? nullptr : rot_buf.data());
      feed(tok.data(), n, nullptr, emb.data(), pos3, cancel);
    } catch (...) {
      emb_from = nullptr;
      throw;
    }
    emb_from = nullptr;
    rope_delta = top + 1 - pos;  // the next position after the largest given
  }

  /// A global layer's attention under d1's set mask for `rows` query positions (either contiguous
  /// pos0 .. pos0+rows-1 when row_pos == nullptr, or arbitrary sorted positions row_pos[0..rows-1]).
  /// Reads queries directly from enc_q and output gates from enc_gate, writes mix[0..rows*QH).
  /// Groups consecutive same-mask rows into batches of up to 64 query vectors so each fp16 key/value
  /// tile converts to fp32 once per batch, skips the masked-out [state, qlo) tiles, and dispatches
  /// kvh-major for L2/L3 residency. Bit-exact with the per-row scalar/fp16 reference.
  void attentionMasked(Layer& L, int rows, int pos0, int n, int state, const int32_t* qlo, const int32_t* qhi,
                       const int32_t* row_pos = nullptr) {
    // (On the CPU at any length: the NPU's float16 scores and numerators, which a long causal prompt
    // takes, cost a state row reading thousands of keys both ways up to 1% of its output.)
    const int D = aDim, QH = aHeads * D, group = aHeads / aKv;
    const int max_br = std::max(1, 64 / group);
    const int nv_max = ((max_br * group + 3) / 4) * 4;
    const int npad = (n + 15) / 16 * 16;
    const float scale = 1.f / std::sqrt(float(D));
    const int gstride = encGateStride();
    auto posOf = [&](int t) { return row_pos ? row_pos[t] : pos0 + t; };
    // state == -2: StartLux's prompt-bidirectional attention (every position sees the whole
    // sequence); state >= 0: d1's set mask (a state position sees all, a question its state
    // and itself).
    auto seesAll = [&](int p) { return state == -2 || p < state; };
    struct Batch {
      int t0, br, end, lo, hi, skip0, skip1, jn, j_eff;
    };
    Batch batches[512];
    int nb = 0;
    for (int t = 0; t < rows;) {
      const int p0 = posOf(t);
      const bool is_st = seesAll(p0);
      const int end = is_st ? n : qhi[p0], lo = is_st ? n : state, hi = is_st ? n : qlo[p0];
      int e = t + 1;
      while (e < rows && e - t < max_br) {
        const int pe = posOf(e);
        if (is_st ? !seesAll(pe) : (seesAll(pe) || qlo[pe] != hi)) break;
        ++e;
      }
      const int jn = (end + 15) / 16 * 16;
      const int s0 = (lo + 15) / 16 * 16, s1 = hi / 16 * 16;
      const int skip0 = s0 < s1 ? s0 : jn, skip1 = s0 < s1 ? s1 : jn;
      batches[nb++] = {t, e - t, end, lo, hi, skip0, skip1, jn, skip0 + (jn - skip1)};
      t = e;
    }
    if (enc_ws.size() < size_t(pool->size())) enc_ws.resize(size_t(pool->size()));
    for (EncScratch& ws : enc_ws) {
      if (ws.s.size() < size_t(nv_max) * npad) ws.s.resize(size_t(nv_max) * npad), ws.p.resize(size_t(nv_max) * npad);
      if (ws.q.size() < size_t(nv_max) * D) ws.q.resize(size_t(nv_max) * D);
      if (ws.kt.size() < size_t(D) * 16) ws.kt.resize(size_t(D) * 16);
      if (ws.vt.size() < size_t(npad) * 16) ws.vt.resize(size_t(npad) * 16);
    }
    auto runBatch = [&](int kvh, int bi, int w) {
      const Batch& B = batches[bi];
      const int nv = B.br * group, nv4 = (nv + 3) / 4 * 4;
      const int jeff = B.j_eff;
      EncScratch& ws = enc_ws[size_t(w)];
      for (int r = 0; r < B.br; ++r) {
        const int p = posOf(B.t0 + r);
        std::memcpy(&ws.q[size_t(r) * group * D], &enc_q[(size_t(p) * aHeads + size_t(kvh) * group) * D],
                    sizeof(float) * size_t(group) * D);
      }
      if (nv < nv4) std::fill(&ws.q[size_t(nv) * D], &ws.q[size_t(nv4) * D], 0.f);
      const bool conv_once = nv4 > 4;
      auto doQkRange = [&](int j_start, int j_end, int c_start) {
        for (int j = j_start, c = c_start; j < j_end; j += 16, c += 16) {
          const half* kt16 = &L.kc[kAt(j, kvh, 0)];
          if (conv_once) {
            for (int i = 0; i < D * 16; i += 8) {
              const float16x8_t x = vld1q_f16(kt16 + i);
              vst1q_f32(&ws.kt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
              vst1q_f32(&ws.kt[size_t(i) + 4], vcvt_high_f32_f16(x));
            }
            for (int m = 0; m < nv4; m += 4)
              qkTile(&ws.q[size_t(m) * D], D, ws.kt.data(), &ws.s[size_t(m) * jeff + size_t(c)], size_t(jeff));
          } else {
            for (int m = 0; m < nv4; m += 4)
              qkTile(&ws.q[size_t(m) * D], D, kt16, &ws.s[size_t(m) * jeff + size_t(c)], size_t(jeff));
          }
        }
      };
      doQkRange(0, B.skip0, 0);
      if (B.skip1 < B.jn) doQkRange(B.skip1, B.jn, B.skip0);
      float sum[64];
      float hg_cache[64];
      for (int m = 0; m < nv4; ++m) {
        float* pm = &ws.p[size_t(m / 4) * jeff * 4 + size_t(m % 4)];
        if (m < nv) {
          sum[m] = maskedSoftmaxCompact(&ws.s[size_t(m) * jeff], B.end, B.lo, B.hi, B.skip0, B.skip1, B.jn, scale, pm);
          if (!gated) {
            const int r = m / group, hh = kvh * group + (m % group), p = posOf(B.t0 + r);
            hg_cache[m] = head_gate ? sigmoid(enc_gate[size_t(p) * gstride + size_t(hh)]) : 1.f;
          }
        } else {
          for (int j = 0; j < jeff; ++j) pm[size_t(j) * 4] = 0.f;  // the padding vectors: no weight
        }
      }
      float o[4 * 16];
      const bool has_skip = B.skip0 < B.skip1;
      for (int d = 0; d < D; d += 16) {
        const half* vt16 = &L.vc[vAt(0, kvh, d)];  // dims d .. d+15 over the keys, [j][16]
        if (conv_once || has_skip) {
          for (int i = 0; i < B.skip0 * 16; i += 8) {
            const float16x8_t x = vld1q_f16(vt16 + i);
            vst1q_f32(&ws.vt[size_t(i)], vcvt_f32_f16(vget_low_f16(x)));
            vst1q_f32(&ws.vt[size_t(i) + 4], vcvt_high_f32_f16(x));
          }
          if (has_skip) {
            const half* vt_hi = vt16 + size_t(B.skip1) * 16;
            float* dst_hi = &ws.vt[size_t(B.skip0) * 16];
            for (int i = 0; i < (B.jn - B.skip1) * 16; i += 8) {
              const float16x8_t x = vld1q_f16(vt_hi + i);
              vst1q_f32(dst_hi + i, vcvt_f32_f16(vget_low_f16(x)));
              vst1q_f32(dst_hi + i + 4, vcvt_high_f32_f16(x));
            }
          }
        }
        for (int m = 0; m < nv4; m += 4) {
          if (conv_once || has_skip)
            pvTile(&ws.p[size_t(m / 4) * jeff * 4], ws.vt.data(), jeff, o, 16);
          else
            pvTile(&ws.p[size_t(m / 4) * jeff * 4], vt16, jeff, o, 16);
          for (int u = 0; u < 4 && m + u < nv; ++u) {
            const int r = (m + u) / group, hh = kvh * group + (m + u) % group;
            const int t = B.t0 + r, p = posOf(t);
            const float inv = 1.f / sum[m + u];
            float* out = &mix[size_t(t) * QH + size_t(hh) * D + d];
            if (gated) {
              float sg[16];
              sigmoidN(&enc_gate[size_t(p) * gstride + size_t(hh) * D + d], sg, 16);
              for (int i = 0; i < 16; ++i) out[i] = o[u * 16 + i] * inv * sg[i];
            } else {
              const float hg = hg_cache[m + u];
              for (int i = 0; i < 16; ++i) out[i] = o[u * 16 + i] * inv * hg;
            }
          }
        }
      }
    };
    if (aKv >= pool->size()) {
      pool->run(aKv, [&](int kvh, int w) {
        for (int bi = 0; bi < nb; ++bi) runBatch(kvh, bi, w);
      });
    } else {
      pool->run(aKv * nb, [&](int task, int w) { runBatch(task / nb, task % nb, w); });
    }
  }

  /// Reverse-dependency pruning plan for encode()'s tail layers (NL-2 global attention + NL-1 sconv):
  /// only rows in `w_last` (unique want) are read by finalNorm, and sconv at `t` only reads [t-(scK-1), t].
  struct EncodePrune {
    bool last_sconv = false;  // prune Layer NL-1 (sconv) to u_last (in/conv) and w_last (out/MLP)
    bool prev_glob = false;   // prune Layer NL-2 (global set-attn) Pass 2 (attn/out/MLP) to u_last
    std::vector<int32_t> w_last, u_last;
    std::vector<uint8_t> need_u;  // [n]: 1 iff position is in u_last
  };

  EncodePrune planEncodePrune(int n, int state, const int32_t* want, int n_want) const {
    EncodePrune pr;
    if (L0 != 0 || L1 != NL || NL < 1 || n_want <= 0) return pr;
    pr.w_last.assign(want, want + n_want);
    std::sort(pr.w_last.begin(), pr.w_last.end());
    pr.w_last.erase(std::unique(pr.w_last.begin(), pr.w_last.end()), pr.w_last.end());
    if (int(pr.w_last.size()) >= n) return pr;
    if (!layers[size_t(NL - 1)].sconv) return pr;
    pr.last_sconv = true;
    pr.need_u.assign(size_t(n), 0);
    for (int32_t t : pr.w_last) {
      const int a = std::max(0, int(t) - (scK - 1));
      for (int p = a; p <= t; ++p) pr.need_u[size_t(p)] = 1;
    }
    pr.u_last.reserve(size_t(n));
    for (int p = 0; p < n; ++p)
      if (pr.need_u[size_t(p)]) pr.u_last.push_back(int32_t(p));
    if (NL >= 2 && (state >= 0 || state == -2) && layers[size_t(NL - 2)].attn && !layers[size_t(NL - 2)].window &&
        int(pr.u_last.size()) < n) {
      pr.prev_glob = true;
    }
    return pr;
  }

  /// Compacted Pass 2 of Layer NL-2 (global set-attention) over only u_last rows.
  void encodePrunedPrevGlobal(float* hs, int n, int state, const int32_t* qlo, const int32_t* qhi,
                              const EncodePrune& pr) {
    Layer& L = layers[size_t(NL - 2)];
    const int C = pass[kBlock].M, nu = int(pr.u_last.size());
    for (int i0 = 0; i0 < nu; i0 += C) {
      const int rows = std::min(C, nu - i0), k = passFor(rows);
      const int32_t* pos = pr.u_last.data() + i0;
      const auto c0 = Clock::now();
      {
        HoldCpu hold;
        attentionMasked(L, rows, 0, n, state, qlo, qhi, pos);
      }
      tm.attention_ms += msSince(c0);
      for (int t = 0; t < rows; ++t)
        std::memcpy(&h[size_t(t) * H], hs + size_t(pos[t]) * H, size_t(H) * sizeof(float));
      layerOut(L, k, rows, h.data());
      for (int t = 0; t < rows; ++t)
        std::memcpy(hs + size_t(pos[t]) * H, &h[size_t(t) * H], size_t(H) * sizeof(float));
    }
  }

  /// Compacted Layer NL-1 (sconv): in_proj + shortConv on u_last, out_proj + MLP on w_last.
  void encodePrunedLastSconv(float* hs, const EncodePrune& pr) {
    Layer& L = layers[size_t(NL - 1)];
    const int C = pass[kBlock].M, nu = int(pr.u_last.size()), nw = int(pr.w_last.size());
    std::vector<float> compact_mix(size_t(nw) * H);
    int w_cursor = 0, prev_u = -2;
    for (int i0 = 0; i0 < nu; i0 += C) {
      const int rows = std::min(C, nu - i0), k = passFor(rows);
      const int32_t* up = pr.u_last.data() + i0;
      for (int t = 0; t < rows; ++t)
        std::memcpy(&h[size_t(t) * H], hs + size_t(up[t]) * H, size_t(H) * sizeof(float));
      layerIn(L, k, rows, h.data());
      const auto c0 = Clock::now();
      for (int t = 0; t < rows;) {
        if (up[t] != prev_u + 1) std::fill(L.conv_state[L.cur].begin(), L.conv_state[L.cur].end(), 0.f);
        int e = t + 1;
        while (e < rows && up[e] == up[e - 1] + 1) ++e;
        shortConv(L, e - t, false, t);
        prev_u = up[e - 1];
        t = e;
      }
      tm.gdn_ms += msSince(c0);
      for (int t = 0; t < rows && w_cursor < nw; ++t) {
        if (up[t] == pr.w_last[size_t(w_cursor)]) {
          std::memcpy(&compact_mix[size_t(w_cursor) * H], &mix[size_t(t) * H], size_t(H) * sizeof(float));
          ++w_cursor;
        }
      }
    }
    for (int j0 = 0; j0 < nw; j0 += C) {
      const int rows = std::min(C, nw - j0), k = passFor(rows);
      const int32_t* wp = pr.w_last.data() + j0;
      std::memcpy(mix.data(), &compact_mix[size_t(j0) * H], size_t(rows) * H * sizeof(float));
      for (int t = 0; t < rows; ++t)
        std::memcpy(&h[size_t(t) * H], hs + size_t(wp[t]) * H, size_t(H) * sizeof(float));
      layerOut(L, k, rows, h.data());
      for (int t = 0; t < rows; ++t)
        std::memcpy(hs + size_t(wp[t]) * H, &h[size_t(t) * H], size_t(H) * sizeof(float));
    }
  }

  /// Model::encode: every position's residual stream (its token's embedding, or the next given row),
  /// then layer by layer every block of positions (layerForward: feed()'s arithmetic for a block);
  /// under the set mask (state >= 0) or StartLux's bidirectional prompt mask (state == -2) a global
  /// attention layer's keys and values for every position first, then its attention
  /// (attentionMasked) and the rest of it. The final norm of the wanted positions into out. The
  /// context is emptied before and after.
  void encode(const int32_t* ids, int n, const float* emb, int state, const int32_t* group, const int32_t* want,
              int n_want, float* out, const int32_t* pos3) {
    if (n <= 0) fail("encode: no tokens");
    if (L0 != 0 || L1 != NL || !opt.front.empty()) fail("encode: every layer on this board");
    if (n > opt.max_context)
      fail("encode: " + std::to_string(n) + " tokens past max_context " + std::to_string(opt.max_context));
    if (state > n) fail("encode: a state past the sequence");
    // state -2: StartLux's bidirectional prompt attention on the global attention layers (every
    // position sees every position), linear and sliding-window layers causal, as in state -1.
    std::vector<int32_t> qlo, qhi;  // each question position's question: [start, end)
    if (state >= 0) {
      qlo.assign(size_t(n), 0), qhi.assign(size_t(n), 0);
      for (int p = state; p < n;) {
        int e = p;
        while (e < n && group[e] == group[p]) ++e;
        for (int i = p; i < e; ++i) qlo[size_t(i)] = p, qhi[size_t(i)] = e;
        p = e;
      }
      for (int p = 0; p < state; ++p)
        if (group[p] >= 0) fail("encode: a question number in the state (the state takes -1)");
      for (int p = state; p < n; ++p) {
        if (group[p] < 0) fail("encode: every position after the state in a question (its number, 0 or more)");
        if (p > state && group[p] != group[p - 1] && std::find(group + state, group + p, group[p]) != group + p)
          fail("encode: each question's positions in one run");
      }
    }
    for (int i = 0; i < n_want; ++i)
      if (want[i] < 0 || want[i] >= n) fail("encode: a wanted position past the sequence");
    const CallerPin pin(first_cpu);
    const auto t0 = Clock::now();
    reset();
    for (AttnNpu& A : attn_npu) A.synced = 0;  // (the caches are rewritten)
    std::vector<float> hs(size_t(n) * H);
    for (int i = 0, e = 0; i < n; ++i) {
      float* x = &hs[size_t(i) * H];
      if (ids[i] >= 0) {
        embedRow(ids[i], x);
      } else {
        if (!emb) fail("encode: a negative id with no row given for it");
        std::copy(emb + size_t(e) * H, emb + size_t(e + 1) * H, x);
        ++e;
        if (rotated) rotateResidual(x);
      }
      int32_t* r = &rpos[size_t(i) * 3];
      if (pos3) {
        r[0] = pos3[size_t(i) * 3 + 0];
        r[1] = pos3[size_t(i) * 3 + 1];
        r[2] = pos3[size_t(i) * 3 + 2];
      } else {
        r[0] = r[1] = r[2] = i;
      }
    }
    if (n_want == 0) return;  // (nothing to compute; the ids are checked all the same)
    const EncodePrune pr = planEncodePrune(n, state, want, n_want);
    try {
      if (opt.overlap && n > pass[kBlock].M)
        encodeLanes(hs.data(), n, state, qlo.data(), qhi.data(), pr);
      else
        encodeLayers(hs.data(), n, state, qlo.data(), qhi.data(), pr);
    } catch (...) {
      reset();
      for (AttnNpu& A : attn_npu) A.synced = 0;
      throw;
    }
    for (int i = 0; i < n_want; ++i) finalNorm(&hs[size_t(want[i]) * H], out + size_t(i) * H, final_norm);
    reset();
    for (AttnNpu& A : attn_npu) A.synced = 0;
    tm.prefill_ms += msSince(t0);
    tm.prefill_tokens += n;
  }

  /// encode's layers one block after another (LoadOptions::overlap off, or one block).
  void encodeLayers(float* hs, int n, int state, const int32_t* qlo, const int32_t* qhi, const EncodePrune& pr) {
    const int C = pass[kBlock].M, QH = aHeads * aDim, gstride = encGateStride();
    const bool masked = state >= 0 || state == -2;
    const int loop_end = pr.last_sconv ? NL - 1 : L1;
    for (int l = L0; l < loop_end; ++l) {
      if (isLoopBoundary(l)) loopNormRows(hs, n);
      Layer& L = layers[size_t(l)];
      if (!masked || !L.attn || L.window) {
        for (int p0 = 0; p0 < n; p0 += C) {
          const int rows = std::min(C, n - p0);
          layerForward(L, passFor(rows), rows, p0, hs + size_t(p0) * H, false);
        }
        continue;
      }
      if (enc_q.size() < size_t(n) * QH) enc_q.resize(size_t(n) * QH);
      if (gstride && enc_gate.size() < size_t(n) * gstride) enc_gate.resize(size_t(n) * gstride);
      const bool prune_this = pr.prev_glob && l == NL - 2;
      const uint8_t* need_q = prune_this ? pr.need_u.data() : nullptr;
      for (int p0 = 0; p0 < n; p0 += C) {
        const int rows = std::min(C, n - p0);
        layerIn(L, passFor(rows), rows, hs + size_t(p0) * H);
        attentionKV(L, rows, p0, 0, &enc_q[size_t(p0) * QH], gstride ? &enc_gate[size_t(p0) * gstride] : nullptr,
                    need_q);
      }
      if (prune_this) {
        encodePrunedPrevGlobal(hs, n, state, qlo, qhi, pr);
        continue;
      }
      for (int p0 = 0; p0 < n; p0 += C) {
        const int rows = std::min(C, n - p0), k = passFor(rows);
        const auto c0 = Clock::now();
        {
          HoldCpu hold;
          attentionMasked(L, rows, p0, n, state, qlo, qhi);
        }
        tm.attention_ms += msSince(c0);
        layerOut(L, k, rows, hs + size_t(p0) * H);
      }
    }
    if (pr.last_sconv) encodePrunedLastSconv(hs, pr);
  }
  /// encode's layers over two lanes of blocks, the even ones and the odd ones, as feedOverlap
  /// runs a prompt: the CPU's work on one block goes on while the NPU runs the other's. Each
  /// lane takes its blocks layer by layer. Within a layer a block's mixer waits for the block
  /// before it (the causal state: the convolution's inputs, the ring, the keys and values); under
  /// the set mask a global layer's attention waits for every block's keys and values. Every
  /// block's arithmetic is encodeLayers', so the results are the same. Shared scratch (proj, q,
  /// mix, ...) never holds a block's values across a wait or an NPU run, which let the other
  /// lane in: those wait in the lane's own NPU buffers (kBlock, kBlock2), in hs, or in enc_q and
  /// enc_gate (each position its own place).
  void encodeLanes(float* hs, int n, int state, const int32_t* qlo, const int32_t* qhi, const EncodePrune& pr) {
    const int C = pass[kBlock].M, nb = (n + C - 1) / C, QH = aHeads * aDim, gstride = encGateStride();
    const bool masked = state >= 0 || state == -2;
    if (masked) {
      if (enc_q.size() < size_t(n) * QH) enc_q.resize(size_t(n) * QH);
      if (gstride && enc_gate.size() < size_t(n) * gstride) enc_gate.resize(size_t(n) * gstride);
    }
    const int loop_end = pr.last_sconv ? NL - 1 : L1;
    std::vector<int> mixed(size_t(nb), -1);   // per block: the last layer whose mixer has run on it
    std::vector<int> kv_in(size_t(NL), 0);    // per layer (set mask): blocks whose keys and values are in
    std::mutex mu;
    std::condition_variable cv;
    std::exception_ptr err;
    auto lane = [&](int which) {
      std::unique_lock<std::mutex> cpu(mu);
      lane_cpu = &cpu;
      try {
        for (int l = L0; l < loop_end && !err; ++l) {
          Layer& L = layers[size_t(l)];
          const bool set = masked && L.attn && !L.window;
          const bool prune_this = pr.prev_glob && l == NL - 2;
          const uint8_t* need_q = prune_this ? pr.need_u.data() : nullptr;
          for (int b = which; b < nb && !err; b += 2) {
            const int p0 = b * C, rows = std::min(C, n - p0);
            const int k = lanePass(rows, which);
            float* hr = hs + size_t(p0) * H;
            if (set) {  // its queries, keys and values (the attention waits for every block's)
              layerIn(L, k, rows, hr);
              attentionKV(L, rows, p0, 0, &enc_q[size_t(p0) * QH], gstride ? &enc_gate[size_t(p0) * gstride] : nullptr,
                          need_q);
              ++kv_in[size_t(l)];
              cv.notify_all();
              continue;
            }
            layerInRun(L, k, rows, hr);
            cv.wait(cpu, [&] { return err || b == 0 || mixed[size_t(b - 1)] >= l; });
            if (err) break;
            layerInGet(L, k, rows);
            mixer(L, rows, p0, false);
            mixed[size_t(b)] = l;
            cv.notify_all();
            layerOut(L, k, rows, hr);
          }
          if (!set || prune_this || err) continue;
          cv.wait(cpu, [&] { return err || kv_in[size_t(l)] == nb; });
          for (int b = which; b < nb && !err; b += 2) {
            const int p0 = b * C, rows = std::min(C, n - p0);
            const int k = lanePass(rows, which);
            const auto c0 = Clock::now();
            {
              HoldCpu hold;
              attentionMasked(L, rows, p0, n, state, qlo, qhi);
            }
            tm.attention_ms += msSince(c0);
            layerOut(L, k, rows, hs + size_t(p0) * H);
          }
        }
      } catch (...) {
        if (!err) err = std::current_exception();
        cv.notify_all();
      }
      lane_cpu = nullptr;
    };
    std::thread other([&] {
      pinLane1();
      lane(1);
    });
    lane(0);
    other.join();
    if (err) std::rethrow_exception(err);
    if (pr.prev_glob) encodePrunedPrevGlobal(hs, n, state, qlo, qhi, pr);
    if (pr.last_sconv) encodePrunedLastSconv(hs, pr);
  }

  void tokenLogits(const float* hidden, int n, const int32_t* tokens, int n_tokens, float* out) const {
    if (n <= 0 || n_tokens <= 0) return;
    for (int j = 0; j < n_tokens; ++j)
      if (tokens[j] < 0 || tokens[j] >= V) fail("token id " + std::to_string(tokens[j]) + " out of range");
    const int nt = pool ? pool->size() : 1;
    if (nt <= 1 || n_tokens < 64 || int64_t(n) * int64_t(n_tokens) < 2048) {
      std::vector<float> e(static_cast<size_t>(H));
      for (int j = 0; j < n_tokens; ++j) {
        headRow(tokens[j], e.data());
        for (int i = 0; i < n; ++i) out[size_t(i) * n_tokens + size_t(j)] = dotF32(e.data(), hidden + size_t(i) * H, H);
      }
      return;
    }
    const CallerPin pin(first_cpu);
    const int per = ((n_tokens + nt - 1) / nt + 15) / 16 * 16;  // 64-byte aligned column slices
    std::vector<float> es(static_cast<size_t>(nt) * size_t(H));
    pool->run(nt, [&](int b, int w) {
      const int j0 = b * per, j1 = std::min(n_tokens, j0 + per);
      if (j0 >= j1) return;
      float* e = es.data() + size_t(w) * size_t(H);
      for (int j = j0; j < j1; ++j) {
        headRow(tokens[j], e);
        for (int i = 0; i < n; ++i) out[size_t(i) * n_tokens + size_t(j)] = dotF32(e, hidden + size_t(i) * H, H);
      }
    });
  }

  // ---- NPU inputs and outputs of either precision ----------------------------
  /// Cache maintenance on the shared NPU memory, timed separately (io_sync_ms):
  /// the ioctls are proportional to the bytes, unlike the conversions around them.
  void syncTo(Buffer& b, size_t bytes) {
    const auto t0 = Clock::now();
    b.syncToDevice(0, bytes);
    tm.io_sync_ms += msSince(t0);
  }
  void syncFrom(Buffer& b, size_t bytes) {
    const auto t0 = Clock::now();
    b.syncFromDevice(0, bytes);
    tm.io_sync_ms += msSince(t0);
  }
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
    forRows(P.M, [&](int t0, int t1, int) {
      if (w8)
        toNpu8(src, ld, rows, P.M, K, b.as<int8_t>(), P.xs.data(), t0, t1);
      else
        toNpu(src, ld, rows, P.M, K, b.as<half>(), t0, t1);
    });
    syncTo(b, size_t(P.M) * K * ieb());
  }
  /// The NPU's output of a linear layer (`ws`: its weight scales, w8) as floats.
  void getRaw(Pass& P, Buffer& b, int rows, int N, const float* ws, float* dst, int ld) {
    syncFrom(b, size_t(P.M) * N * oeb());
    forRows(rows, [&](int t0, int t1, int) {
      if (w8)
        fromNpu32(b.as<const float>(), P.M, rows, N, P.xs.data(), ws, dst, ld, t0, t1);
      else
        fromNpu(b.as<const half>(), P.M, rows, N, dst, ld, t0, t1);
    });
  }
  /// The input of linear layer L: int4 halves (and, also8, the same values as
  /// int8 for an int8 layer beside it) for w4, else put().
  void putIn(Pass& P, const Lin& L, Buffer& b8, Buffer* b4, const float* src, int ld, int rows, int K, bool also8) {
    if (!L.w4) {
      put(P, b8, src, ld, rows, K);
      return;
    }
    const auto t0 = Clock::now();
    forRows(P.M, [&](int r0, int r1, int) {
      toNpu4(src, ld, rows, P.M, K, b4->as<uint8_t>(), also8 ? b8.as<int8_t>() : nullptr, P.xs.data(), r0, r1);
    });
    syncTo(*b4, size_t(K) * P.M);
    if (also8) syncTo(b8, size_t(K) * P.M);
    tm.io_ms += msSince(t0);
  }
  /// Linear layer L's output as floats: an int4 layer's block sums of both
  /// halves (16 hi + lo) times the scales; then the a/b gates' rows (ab).
  void getOut(Pass& P, const Lin& L, Buffer& b, int rows, float* dst, int ld, const Lin* ab) {
    if (!L.w4) {
      if (L.nb > 1) {  // (an int8 layer split along K: its slices' float32 accumulators added up)
        const auto t0 = Clock::now();
        const size_t stride = size_t(P.M) * size_t(L.N);
        const int nb = L.nb;
        syncFrom(b, size_t(nb) * stride * oeb());
        forRows(rows, [&](int t0, int t1, int) {
          fromNpu32Tile(b.as<const float>(), P.M, L.N, nb, P.xs.data(), L.ws, dst, ld, t0, t1);
        });
        tm.io_ms += msSince(t0);
        return;
      }
      get(P, b, rows, L.N, L.ws, dst, ld);
      return;
    }
    const auto t0 = Clock::now();
    const size_t W = 2 * size_t(P.M), N = size_t(L.N);
    Buffer& o = *P.out16;
    syncFrom(o, size_t(L.nb) * N * W * 2);
    const int16_t* base = o.as<const int16_t>();
    forRows(rows, [&](int r0, int r1, int) {
      for (int t = r0; t < r1; ++t) {
        float* y = dst + size_t(t) * ld;
        const float sx = P.xs[size_t(t)];
        const float32x4_t sv = vdupq_n_f32(sx);
        for (size_t g = 0; g < N / 8; ++g) {  // 8 channels: 16 hi + lo over the blocks, as int32
          const size_t i = (g * W + 2 * size_t(t)) * 8;
          int32x4_t a0 = vdupq_n_s32(0), a1 = a0;
          for (int bl = 0; bl < L.nb; ++bl) {
            const int16_t* ob = base + size_t(bl) * N * W + i;
            const int16x8_t hi = vld1q_s16(ob), lo = vld1q_s16(ob + 8);
            a0 = vmlal_n_s16(vaddw_s16(a0, vget_low_s16(lo)), vget_low_s16(hi), 16);
            a1 = vmlal_n_s16(vaddw_s16(a1, vget_high_s16(lo)), vget_high_s16(hi), 16);
          }
          vst1q_f32(y + g * 8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(a0), sv), vld1q_f32(L.ws + g * 8)));
          vst1q_f32(y + g * 8 + 4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(a1), sv), vld1q_f32(L.ws + g * 8 + 4)));
        }
      }
    });
    tm.io_ms += msSince(t0);
    if (ab) get(P, *P.ab, rows, ab->N, ab->ws, dst + N, ld);
  }

  /// x -> x R for R = diag(s) H_n / sqrt(n), in place.
  static void rotate(float* x, const float* s, int n) { cpu::rotate(x, s, n); }
  /// x -> x kron(O, diag(s) H_b / sqrt(b)): the down projection's input.
  void rotateDown(float* x, float* u) const { cpu::rotateDown(x, u, s_down, o_down, dm, dblock); }
  /// A final norm, x / rms(x) times its factor g; in the rotated basis the
  /// factor acts as Q^T diag(g) Q, a transform on each side.
  void finalNorm(const float* x, float* y, const float* g) const {
    if (!rotated) {
      rmsnorm(x, g, y, H, eps);
      return;
    }
    const float r = rmsFactor(x, H, eps);
    for (int i = 0; i < H; ++i) y[i] = x[i] * r;
    if (rm == 1) {
      fwht(y, H);
      for (int i = 0; i < H; ++i) y[i] *= g[i];
      fwht(y, H);
      const float k = 1.f / float(H);
      for (int i = 0; i < H; ++i) y[i] *= k;
      return;
    }
    // Q = kron(O, diag(s) H_b / sqrt(b)): the signs cancel; per block a
    // transform, the blocks mixed by O, the factor, mixed back by O^T, a
    // transform again (u: scratch).
    const int b = rblock;
    const float k = 1.f / float(b);
    for (int i = 0; i < rm; ++i) fwht(y + size_t(i) * b, b);
    float* u = fn_u.data();
    for (int i = 0; i < rm; ++i) {  // u_i = (sum_j O[i][j] y_j) g_i
      float* ui = u + size_t(i) * b;
      std::fill(ui, ui + b, 0.f);
      for (int j = 0; j < rm; ++j) {
        const float a = o_res[i * rm + j];
        const float* yj = y + size_t(j) * b;
        for (int c = 0; c < b; ++c) ui[c] += a * yj[c];
      }
      for (int c = 0; c < b; ++c) ui[c] *= g[size_t(i) * b + c];
    }
    for (int j = 0; j < rm; ++j) {  // y_j = H_b (sum_i O[i][j] u_i) / b
      float* yj = y + size_t(j) * b;
      std::fill(yj, yj + b, 0.f);
      for (int i = 0; i < rm; ++i) {
        const float a = o_res[i * rm + j];
        const float* ui = u + size_t(i) * b;
        for (int c = 0; c < b; ++c) yj[c] += a * ui[c];
      }
      fwht(yj, b);
      for (int c = 0; c < b; ++c) yj[c] *= k;
    }
  }

  /// Whether logical layer `l` starts a new pass over the physical layers (looped models).
  bool isLoopBoundary(int l) const { return loops > 1 && l > 0 && l % physLayers == 0; }
  /// The final norm applied between two passes over looped layers: each row of hr in place.
  void loopNormRows(float* hr, int rows) const {
    if (loops <= 1) return;
    std::vector<float> tmp(static_cast<size_t>(H));
    for (int t = 0; t < rows; ++t) {
      float* row = hr + size_t(t) * H;
      finalNorm(row, tmp.data(), final_norm);
      std::memcpy(row, tmp.data(), size_t(H) * sizeof(float));
    }
  }

  /// The vocabulary head's row for a token (the embedding's when the two are tied).
  void headRow(int id, float* o) const {
    if (head_tied) {
      embedRow(id, o);
      return;
    }
    if (id < 0 || id >= V) fail("token id " + std::to_string(id) + " out of range");
    if (w8) {
      const int8_t* e = reinterpret_cast<const int8_t*>(head_w) + size_t(id) * H;
      const float sc = head_s[id];
      for (int i = 0; i < H; ++i) o[i] = float(e[i]) * sc;
    } else {
      const half* e = reinterpret_cast<const half*>(head_w) + size_t(id) * H;
      for (int i = 0; i < H; ++i) o[i] = float(e[i]);
    }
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
  void layerForward(Layer& L, int k, int rows, int pos0, float* hr, bool spec, const int* sq = nullptr,
                    const int* prow = nullptr) {
    layerIn(L, k, rows, hr);
    if (sq) {  // decodeBatch: each row its own sequence's
      const auto c0 = Clock::now();
      batchMixer(L, rows, sq, prow);
      (L.attn ? tm.attention_ms : tm.gdn_ms) += msSince(c0);
    } else {
      mixer(L, rows, pos0, spec);
    }
    layerOut(L, k, rows, hr);
  }
  /// A layer's mixer over the rows layerIn left in proj (into mix): attention, the short
  /// convolution or the Gated DeltaNet.
  void mixer(Layer& L, int rows, int pos0, bool spec) {
    const auto c0 = Clock::now();
    if (L.attn) {
      HoldCpu hold;  // (its scratch and the NPU attention buffers are shared)
      attention(L, rows, pos0);
      tm.attention_ms += msSince(c0);
    } else if (L.sconv) {
      shortConv(L, rows, spec);
      tm.gdn_ms += msSince(c0);
    } else {
      pool->run(gKHeads, [&](int kh, int w) { gdnHead(L, kh, rows, spec, w); });
      tm.gdn_ms += msSince(c0);
    }
  }
  /// A layer's first part over `rows` rows of hr: the norm and the input projection (into proj).
  void layerIn(Layer& L, int k, int rows, const float* hr) {
    layerInRun(L, k, rows, hr);
    layerInGet(L, k, rows);
  }
  /// layerIn up to the input projection's NPU run; its output waits in the pass's buffer.
  void layerInRun(Layer& L, int k, int rows, const float* hr) {
    Pass& P = passOf(L, k);
    if (w8 && !L.in_proj.w4 && P.M >= 4 && rows >= 4) {
      const auto a0 = Clock::now();
      int8_t* xdst = P.x->as<int8_t>();
      const int live_pad = std::min(P.M, (rows + 3) & ~3);
      forRows(rows, [&](int t0, int t1, int) {
        for (int t = t0; t < t1; ++t) rmsnorm(&hr[size_t(t) * H], L.in_norm, &xn[size_t(t) * H], H, eps);
        const int q1 = (t1 == rows && rows < live_pad) ? live_pad : t1;
        toNpu8(xn.data(), H, rows, P.M, H, xdst, P.xs.data(), t0, q1);
      });
      zeroNpu8Tail(xdst, P.xs.data(), rows, P.M, H);
      syncTo(*P.x, size_t(P.M) * H * ieb());
      const double seg = msSince(a0);
      tm.io_in_ms += seg;
      tm.io_ms += seg;  // (includes fused in_norm on the same pass)
      runProg(*L.prog[k][0]);
      return;
    }
    forRows(rows, [&](int t0, int t1, int) {
      for (int t = t0; t < t1; ++t) rmsnorm(&hr[size_t(t) * H], L.in_norm, &xn[size_t(t) * H], H, eps);
    });
    putIn(P, L.in_proj, *P.x, P.x4.get(), xn.data(), H, rows, H, L.ab.N > 0);
    runProg(*L.prog[k][0]);
  }
  /// The rest of layerIn: the input projection's output into proj.
  void layerInGet(Layer& L, int k, int rows) {
    Pass& P = passOf(L, k);
    const int PN = L.attn ? aProj : L.sconv ? 3 * H : gProj;
    getOut(P, L.in_proj, *P.proj, rows, proj.data(), PN, L.ab.N ? &L.ab : nullptr);
  }
  /// A layer's last part, after its mixer wrote mix: the output projection into the stream, the MLP.
  void layerOut(Layer& L, int k, int rows, float* hr) {
    Pass& P = passOf(L, k);
    const int MX = L.attn ? aHeads * aDim : L.sconv ? H : gHeads * gDim;
    if (w8 && !L.out_proj.w4 && P.M >= 4 && rows >= 4) {
      const auto a0 = Clock::now();
      int8_t* md = P.mix->as<int8_t>();
      const int live_pad = std::min(P.M, (rows + 3) & ~3);
      forRows(rows, [&](int t0, int t1, int) {
        if (rotated)
          for (int t = t0; t < t1; ++t) rotate(&mix[size_t(t) * MX], L.attn ? s_o : s_out, MX);
        const int q1 = (t1 == rows && rows < live_pad) ? live_pad : t1;
        toNpu8(mix.data(), MX, rows, P.M, MX, md, P.xs.data(), t0, q1);
      });
      zeroNpu8Tail(md, P.xs.data(), rows, P.M, MX);
      syncTo(*P.mix, size_t(P.M) * MX * ieb());
      { const double seg = msSince(a0); tm.io_out_ms += seg; tm.io_ms += seg; }  // (includes fused output rotation on the same pass)
    } else {
      if (rotated)
        forRows(rows, [&](int t0, int t1, int) {
          for (int t = t0; t < t1; ++t) rotate(&mix[size_t(t) * MX], L.attn ? s_o : s_out, MX);
        });
      putIn(P, L.out_proj, *P.mix, P.mix4.get(), mix.data(), MX, rows, MX, false);
    }
    runProg(*L.prog[k][1]);
    if (w8 && !L.out_proj.w4 && !L.gate_up.w4 && P.M >= 4 && rows >= 4) {
      const auto a0 = Clock::now();
      const int onb = std::max(1, L.out_proj.nb);
      syncFrom(*P.o, size_t(onb) * size_t(P.M) * size_t(H) * oeb());
      const float* osrc = P.o->as<const float>();
      int8_t* xdst = P.x->as<int8_t>();
      const int live_pad = std::min(P.M, (rows + 3) & ~3);
      forRows(rows, [&](int t0, int t1, int w) {
        if (L.sand_op) {
          float* b4 = io_buf4.data() + size_t(w) * 4 * size_t(H);
          for (int tb = t0; tb < t1; tb += 4) {
            const int tc = std::min(4, t1 - tb);
            double ss[4];
            unpack4WithSumSq(osrc, P.M, H, onb, P.xs.data(), L.out_proj.ws, b4, tb, tc, ss);
            for (int r = 0; r < tc; ++r) {
              const float rf = 1.f / std::sqrt(float(ss[r] / H) + eps);
              addNormedWithRms(&hr[size_t(tb + r) * H], b4 + size_t(r) * H, L.sand_op, s0, H, rf, rotated);
              rmsnorm(&hr[size_t(tb + r) * H], L.post_norm, &xn[size_t(tb + r) * H], H, eps);
            }
            const int q1 = (tb + tc == rows && rows < live_pad) ? live_pad : tb + tc;
            toNpu8(xn.data(), H, rows, P.M, H, xdst, P.xs.data(), tb, q1);
          }
        } else {
          fromNpu32Tile<true>(osrc, P.M, H, onb, P.xs.data(), L.out_proj.ws, hr, H, t0, t1);
          for (int t = t0; t < t1; ++t) rmsnorm(&hr[size_t(t) * H], L.post_norm, &xn[size_t(t) * H], H, eps);
          const int q1 = (t1 == rows && rows < live_pad) ? live_pad : t1;
          toNpu8(xn.data(), H, rows, P.M, H, xdst, P.xs.data(), t0, q1);
        }
      });
      zeroNpu8Tail(xdst, P.xs.data(), rows, P.M, H);
      syncTo(*P.x, size_t(P.M) * H * ieb());
      { const double seg = msSince(a0); tm.io_out_ms += seg; tm.io_ms += seg; }  // (includes fused residual/sandwich_norm + post_norm on the same pass)
    } else {
      getOut(P, L.out_proj, *P.o, rows, tmp.data(), H, nullptr);
      forRows(rows, [&](int t0, int t1, int) {
        if (L.sand_op) {
          for (int t = t0; t < t1; ++t) addNormed(&hr[size_t(t) * H], &tmp[size_t(t) * H], L.sand_op);
        } else {
          for (size_t i = size_t(t0) * H; i < size_t(t1) * H; ++i) hr[i] += tmp[i];
        }
        for (int t = t0; t < t1; ++t) rmsnorm(&hr[size_t(t) * H], L.post_norm, &xn[size_t(t) * H], H, eps);
      });
      putIn(P, L.gate_up, *P.x, P.x4.get(), xn.data(), H, rows, H, false);
    }
    runProg(*L.prog[k][2]);
    const bool gelu = mlp_gelu;
    if (!L.gate_up.w4 && !L.down.w4) {
      // gate_up's output read row by row where the NPU wrote it, then SwiGLU, the rotation and the
      // down projection's input at once: the arithmetic of converting it first, without the round
      // trip through memory
      const auto c1 = Clock::now();
      syncFrom(*P.gu, size_t(P.M) * 2 * I * oeb());
      if (w8 && P.M >= 4 && rows >= 4) {
        const float* acc = P.gu->as<const float>();
        int8_t* mdst = P.mid->as<int8_t>();
        const int live_pad = std::min(P.M, (rows + 3) & ~3);
        forRows(rows, [&](int t0, int t1, int w) {
          // Pass 1: i+=16 outer, t inner so all cores stream P.gu sequentially and write full 64B lines to mid.
          const auto g0 = Clock::now();
          (gelu ? mlpGateW8Rows<true> : mlpGateW8Rows<false>)(acc, size_t(P.M), P.xs.data(), L.gate_up.ws, I, t0, t1,
                                                              mid.data());
          fdiag[w][0] += msSince(g0);
          // Pass 2: 4-row chunks keep mid[tb..tb+3] hot in L2 between rotateDown and 64B-aligned toNpu8.
          for (int tb = t0; tb < t1; tb += 4) {
            const int te = std::min(t1, tb + 4);
            if (rotated) {
              const auto rr = Clock::now();
              for (int t = tb; t < te; ++t) rotateDown(&mid[size_t(t) * I], tmp_down.data() + size_t(w) * I);
              fdiag[w][1] += msSince(rr);
            }
            const auto qq = Clock::now();
            const int q1 = (te == rows && rows < live_pad) ? live_pad : te;
            toNpu8(mid.data(), I, rows, P.M, I, mdst, P.xs.data(), tb, q1);
            fdiag[w][2] += msSince(qq);
          }
        });
        for (auto& row : fdiag) {
          tm.io_ffn_gate_ms += std::exchange(row[0], 0.);
          tm.io_ffn_rot_ms += std::exchange(row[1], 0.);
          tm.io_ffn_q_ms += std::exchange(row[2], 0.);
        }
        zeroNpu8Tail(mdst, P.xs.data(), rows, P.M, I);
      } else {
        forRows(P.M, [&](int t0, int t1, int w) {
          for (int t = t0; t < t1; ++t) {
            float* o = &mid[size_t(t) * I];
            if (t < rows) {
              if (w8) {
                const float* acc = P.gu->as<const float>() + size_t(t) * 4;
                (gelu ? mlpGateW8<true> : mlpGateW8<false>)(acc, size_t(P.M), P.xs[size_t(t)], L.gate_up.ws, I, o);
              } else {
                const half* acc = P.gu->as<const half>() + size_t(t) * 8;
                (gelu ? mlpGateF16<true> : mlpGateF16<false>)(acc, size_t(P.M), I, o);
              }
              if (rotated) rotateDown(o, tmp_down.data() + size_t(w) * I);
            }
            if (w8)
              toNpu8(mid.data(), I, rows, P.M, I, P.mid->as<int8_t>(), P.xs.data(), t, t + 1);
            else
              toNpu(mid.data(), I, rows, P.M, I, P.mid->as<half>(), t, t + 1);
          }
        });
      }
      syncTo(*P.mid, size_t(P.M) * I * ieb());
      { const double seg = msSince(c1); tm.io_ffn_ms += seg; tm.io_ms += seg; }
    } else if (L.gate_up.w4 && L.down.w4 && !gelu) {
      // w4 fused row path: unpack gate_up's int16 block sums, SwiGLU, rotateDown and pack down's
      // int4 input row by row in L1/L2 cache, avoiding DRAM round trips through gu and mid.
      const auto c1 = Clock::now();
      const size_t W = 2 * size_t(P.M), N = size_t(L.gate_up.N), ng = size_t(I) / 8;
      const int nb = L.gate_up.nb;
      syncFrom(*P.out16, size_t(nb) * N * W * 2);
      const int16_t* base = P.out16->as<const int16_t>();
      forRows(P.M, [&](int t0, int t1, int w) {
        for (int t = t0; t < t1; ++t) {
          if (t < rows) {
            float* o = &mid[size_t(t) * I];
            const float32x4_t sv = vdupq_n_f32(P.xs[size_t(t)]);
            for (size_t g = 0; g < ng; ++g) {
              const size_t ig = (g * W + 2 * size_t(t)) * 8;
              const size_t iu = ((g + ng) * W + 2 * size_t(t)) * 8;
              int32x4_t g0 = vdupq_n_s32(0), g1 = g0, u0 = g0, u1 = g0;
              for (int bl = 0; bl < nb; ++bl) {
                const int16_t* ob = base + size_t(bl) * N * W;
                const int16x8_t gh = vld1q_s16(ob + ig), gl = vld1q_s16(ob + ig + 8);
                g0 = vmlal_n_s16(vaddw_s16(g0, vget_low_s16(gl)), vget_low_s16(gh), 16);
                g1 = vmlal_n_s16(vaddw_s16(g1, vget_high_s16(gl)), vget_high_s16(gh), 16);
                const int16x8_t uh = vld1q_s16(ob + iu), ul = vld1q_s16(ob + iu + 8);
                u0 = vmlal_n_s16(vaddw_s16(u0, vget_low_s16(ul)), vget_low_s16(uh), 16);
                u1 = vmlal_n_s16(vaddw_s16(u1, vget_high_s16(ul)), vget_high_s16(uh), 16);
              }
              const float32x4_t gv0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g0), sv), vld1q_f32(L.gate_up.ws + g * 8));
              const float32x4_t gv1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g1), sv), vld1q_f32(L.gate_up.ws + g * 8 + 4));
              const float32x4_t uv0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u0), sv), vld1q_f32(L.gate_up.ws + I + g * 8));
              const float32x4_t uv1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u1), sv), vld1q_f32(L.gate_up.ws + I + g * 8 + 4));
              vst1q_f32(o + g * 8, vmulq_f32(vsiluq(gv0), uv0));
              vst1q_f32(o + g * 8 + 4, vmulq_f32(vsiluq(gv1), uv1));
            }
            if (rotated) rotateDown(o, tmp_down.data() + size_t(w) * I);
          }
          toNpu4(mid.data(), I, rows, P.M, I, P.mid4->as<uint8_t>(), nullptr, P.xs.data(), t, t + 1);
        }
      });
      syncTo(*P.mid4, size_t(I) * P.M);
      tm.io_ms += msSince(c1);
    } else {
      getOut(P, L.gate_up, *P.gu, rows, gu.data(), 2 * I, nullptr);
      forRows(rows, [&](int t0, int t1, int w) {
        for (int t = t0; t < t1; ++t) {
          float* o = &mid[size_t(t) * I];
          (gelu ? mlpGateF32<true> : mlpGateF32<false>)(&gu[size_t(t) * 2 * I], I, o);
          if (rotated) rotateDown(o, tmp_down.data() + size_t(w) * I);
        }
      });
      putIn(P, L.down, *P.mid, P.mid4.get(), mid.data(), I, rows, I, false);
    }
    runProg(*L.prog[k][3]);
    if (w8 && !L.down.w4 && P.M >= 4 && rows >= 4) {
      const auto a0 = Clock::now();
      const int dnb = std::max(1, L.down.nb);
      syncFrom(*P.d, size_t(dnb) * size_t(P.M) * size_t(H) * oeb());
      const float* dsrc = P.d->as<const float>();
      forRows(rows, [&](int t0, int t1, int w) {
        if (L.sand_ffn) {
          float* b4 = io_buf4.data() + size_t(w) * 4 * size_t(H);
          for (int tb = t0; tb < t1; tb += 4) {
            const int tc = std::min(4, t1 - tb);
            double ss[4];
            unpack4WithSumSq(dsrc, P.M, H, dnb, P.xs.data(), L.down.ws, b4, tb, tc, ss);
            for (int r = 0; r < tc; ++r) {
              const float rf = 1.f / std::sqrt(float(ss[r] / H) + eps);
              addNormedWithRms(&hr[size_t(tb + r) * H], b4 + size_t(r) * H, L.sand_ffn, s0, H, rf, rotated);
            }
          }
        } else {
          fromNpu32Tile<true>(dsrc, P.M, H, dnb, P.xs.data(), L.down.ws, hr, H, t0, t1);
        }
      });
      { const double seg = msSince(a0); tm.io_down_ms += seg; tm.io_ms += seg; }  // (includes fused residual/sandwich_norm on the same pass)
    } else {
      getOut(P, L.down, *P.d, rows, tmp.data(), H, nullptr);
      forRows(rows, [&](int t0, int t1, int) {
        if (L.sand_ffn) {
          for (int t = t0; t < t1; ++t) addNormed(&hr[size_t(t) * H], &tmp[size_t(t) * H], L.sand_ffn);
        } else {
          for (size_t i = size_t(t0) * H; i < size_t(t1) * H; ++i) hr[i] += tmp[i];
        }
      });
    }
  }
  /// A sandwich norm: h += rmsnorm(x) g (a block's output normed before it joins the stream). With
  /// the rotations x comes in the original basis (its layer's weights are not rotated on the output
  /// side: the norm needs that basis) and its normed form joins the stream's, (rmsnorm(x) g) Q; x is
  /// overwritten then.
  void addNormed(float* h, float* x, const float* g) const {
    if (rotated)
      cpu::addNormedRotated(h, x, g, s0, H, eps);
    else
      cpu::addNormedPlain(h, x, g, H, eps);
  }

  /// fn(t0, t1, worker) over rows 0..rows in ranges, on the threads when there are
  /// enough rows (a prompt's block); every row's arithmetic is the same either way.
  template <class F>
  void forRows(int rows, F&& fn) {
    const int n = pool->size();
    if (rows < 8 || n == 1) {
      fn(0, rows, 0);
      return;
    }
    if (rows >= 4 * n) {
      // Align thread ranges to 4-row (64B) boundaries to eliminate false sharing on NPU layouts
      // (not with fewer rows: some workers would get none).
      const int blocks = (rows + 3) / 4;
      const int q = blocks / n, rem = blocks % n;
      pool->run(n, [&](int i, int w) {
        const int b0 = i * q + std::min(i, rem);
        const int b1 = b0 + q + (i < rem ? 1 : 0);
        const int t0 = b0 * 4, t1 = std::min(rows, b1 * 4);
        if (t0 < t1) fn(t0, t1, w);
      });
      return;
    }
    const int per = (rows + n - 1) / n;
    pool->run(n, [&](int i, int w) {
      const int t0 = i * per, t1 = std::min(rows, t0 + per);
      if (t0 < t1) fn(t0, t1, w);
    });
  }

  /// Said before any layer runs: a failure at the head would leave the recurrent state ahead of
  /// the position.
  void needHead() const {
    if (!opt.load_head) fail("the model was loaded without its vocabulary head (load_head=false): encode() only");
  }

  void pinLane1() const {
    if (first_cpu < 0) return;
    // lane(0) and lane(1) never enter pool->run() concurrently (both hold lane_cpu), and Pool pins
    // workers 1..n-1 to first_cpu+1 .. first_cpu+n-1. Pinning lane(1) to first_cpu+1 when n == 4
    // collides with worker 1 while leaving first_cpu idle (measured +14..74% slower on Qwen3.5 and
    // +5..35% slower on d1). Use an unused big core when n < 4, and worker 0's slot (first_cpu)
    // when all 4 big cores are in use.
    const int n = pool ? pool->size() : 1;
    pinTo(n < 4 ? first_cpu + n : first_cpu);
  }
  int tailPassFor(int rows) const {
    if (pass[kTail16].used && rows <= pass[kTail16].M) return kTail16;
    if (pass[kTail32].used && rows <= pass[kTail32].M) return kTail32;
    if (pass[kTail48].used && rows <= pass[kTail48].M) return kTail48;
    return -1;
  }
  int passFor(int rows) const {
    if (rows == 1) return kOne;
    if (rows == 2 && pass[kTwo].used) return kTwo;
    const int tp = tailPassFor(rows);
    return tp >= 0 ? tp : kBlock;
  }
  /// A block's pass on one of two lanes (feedOverlap, encodeLanes): the odd lane's blocks use kBlock2,
  /// since the even lane's block may be using kBlock's buffers on the NPU at the same time -- a short last
  /// block too, unless a smaller pass (kOne, kTwo, or a tail pass) takes it. (A two-row block on the odd lane
  /// once took kBlock when there is no two-row pass, without speculative decoding or an MTP layer: prompts of
  /// 66, 194, 322 ... tokens came out wrong.)
  int lanePass(int rows, int which) const {
    if (rows == 1) return kOne;
    if (rows == 2 && pass[kTwo].used) return kTwo;
    const int tp = tailPassFor(rows);
    return tp >= 0 ? tp : which ? kBlock2 : kBlock;
  }

  // ---- one block of rows through the main model ------------------------------
  /// Logits: every row into all_logits (a block), both rows into logits2
  /// (spec), or the last row into logits.
  /// x -> x Q, the residual rotation (an input row from outside the model).
  void rotateResidual(float* x) const {
    if (rm == 1) {
      rotate(x, s0, H);
      return;
    }
    for (int i = 0; i < rm; ++i) rotate(x + size_t(i) * rblock, s0, rblock);
    float* u = fn_u.data();
    std::copy(x, x + H, u);
    for (int j = 0; j < rm; ++j) {
      float* o = x + size_t(j) * rblock;
      std::fill(o, o + rblock, 0.f);
      for (int i = 0; i < rm; ++i) {
        const float a = o_res[i * rm + j];
        const float* ui = u + size_t(i) * rblock;
        for (int c = 0; c < rblock; ++c) o[c] += a * ui[c];
      }
    }
  }

  /// `rows` positions through the model: token ids, or (emb) rows given in
  /// the model's input space at the rotary positions pos3 ([rows][3]).
  /// A block's rows into the residual stream hr: their embeddings (or the given rows), and
  /// their rotary positions from pos0.
  /// The rotary positions of a block's rows.
  void setRpos(int rows, int pos0, const int32_t* pos3) {
    for (int t = 0; t < rows; ++t) {
      int32_t* r = &rpos[size_t(pos0 + t) * 3];
      if (pos3) {
        std::copy(pos3 + size_t(t) * 3, pos3 + size_t(t) * 3 + 3, r);
      } else {
        r[0] = r[1] = r[2] = pos0 + t + rope_delta;
      }
    }
  }
  void embedBlock(const int32_t* ids, int rows, int pos0, const float* emb, const int32_t* pos3, float* hr) {
    setRpos(rows, pos0, pos3);
    for (int t = 0; t < rows; ++t) {
      float* x = &hr[size_t(t) * H];
      if (emb && (!emb_from || emb_from[pos0 + t - emb_from_base])) {
        std::copy(emb + size_t(t) * H, emb + size_t(t + 1) * H, x);
        if (rotated) rotateResidual(x);
      } else {
        embedRow(ids[t], x);
      }
    }
  }
  /// After a block's layers: the final norm (of every row when the MTP layer or all_logits needs
  /// them, else the last), then the head: every row's logits into all_logits (a block) or
  /// logits2 (spec), else the last row's into logits -- unless `want` is false (a prompt's
  /// block before its last: nobody reads them).
  void finishBlock(int rows, int k, const float* hr, float* all_logits, bool spec, bool want) {
    const bool every = (all_logits && k != kOne) || spec;
    for (int t = mtp || every ? 0 : rows - 1; t < rows; ++t)
      finalNorm(&hr[size_t(t) * H], mtp ? &hfin[size_t(t) * H] : &xn[size_t(t) * H], final_norm);
    const float* fin = mtp ? hfin.data() : xn.data();
    last_h.assign(fin + size_t(rows - 1) * H, fin + size_t(rows) * H);
    if (every) {
      Pass& P = pass[k];
      put(P, *P.x, fin, H, rows, H);
      runProg(*head_prog[k]);
      float* out = spec ? logits2.data() : all_logits;
      get(P, *P.logits, rows, V, head_s, out, V);
      std::copy(out + size_t(rows - 1) * V, out + size_t(rows) * V, logits.begin());
      return;
    }
    if (!want) return;
    Pass& P0 = pass[kOne];
    put(P0, *P0.x, fin + size_t(rows - 1) * H, H, 1, H);
    runProg(*head_prog[kOne]);
    get(P0, *P0.logits, 1, V, head_s, logits.data(), V);
    if (all_logits) std::copy(logits.begin(), logits.end(), all_logits);
  }
  void block(const int32_t* ids, int rows, float* all_logits, bool spec, const float* emb = nullptr,
             const int32_t* pos3 = nullptr, bool want = true) {
    const int k = spec ? kTwo : passFor(rows);
    if (!opt.front.empty()) {  // (a lost connection fails there: never these layers on the embeddings)
      frontFeed(ids, rows, pos, emb, pos3, spec, h.data());
      setRpos(rows, pos, pos3);
    } else {
      embedBlock(ids, rows, pos, emb, pos3, h.data());
    }
    for (int l = L0; l < L1; ++l) {
      if (isLoopBoundary(l)) loopNormRows(h.data(), rows);
      layerForward(layers[size_t(l - L0)], k, rows, pos, h.data(), spec);
      if (ds_data && l < ds_num) addDeepStack(l, pos, rows, h.data());
      if (capture) cap[size_t(l)].insert(cap[size_t(l)].end(), h.begin(), h.begin() + size_t(rows) * H);
    }
    if (capture) cap_tokens += rows;
    pos += rows;
    finishBlock(rows, k, h.data(), all_logits, spec, want);
  }

  /// A prompt of several blocks with two blocks in flight, a layer apart: even blocks on the
  /// caller's thread, odd ones on a helper. The CPU work of both runs under one lock, which a
  /// thread lets go while its NPU programs run (runProg), so one block's CPU work (the
  /// recurrences, attention, norms, the NPU's inputs and outputs) overlaps the other's NPU work.
  /// Block b's layer l waits for block b-1's layer l (the recurrent states and the caches are
  /// written in order), its end (final norm, head, the MTP layer) for block b-1's end. Every
  /// block computes what it would one at a time: the same bits.
  ///
  /// Over two boards the same holds across them. Behind a front board, a block starts from
  /// the rows that board sends (it was given the whole prompt, and sends each block as its
  /// layers finish it); on the front board (`out`), a block ends by being sent.
  void feedOverlap(const int32_t* ids, int n, float* all_logits, const float* emb, const int32_t* pos3,
                   Link* out = nullptr, const CancelCheck* cancel = nullptr) {
    const int C = pass[kBlock].M, nb = (n + C - 1) / C, pos_start = pos;
    std::vector<int> done(size_t(nb), 0);  // per block: its layers done, L1 + 1 once it has ended
    std::mutex mu;
    std::condition_variable cv;
    std::exception_ptr err;
    // Run even the helper's checks on the caller (Python callbacks can be expensive on a
    // new thread). Under mu, at most one is pending: a block cannot finish until the preceding
    // block's end is visible. Check it on the caller's next layer, before it can finish too.
    bool check_pending = false;
    std::vector<float> arrived;  // behind a front board: its rows of every block,
    std::vector<char> got;       // and which blocks have come
    std::thread reader;
    const bool behind = !opt.front.empty();  // (a lost connection fails in frontPrompt)
    if (behind) {
      arrived.resize(size_t(n) * H);
      got.assign(size_t(nb), 0);
      frontPrompt(ids, n, pos_start, emb, pos3);
      front_keep = true;
      reader = std::thread([&] {
        try {
          for (int b = 0; b < nb; ++b) {
            frontRows(&arrived[size_t(b) * C * H], std::min(C, n - b * C));
            {
              std::lock_guard<std::mutex> g(mu);
              got[size_t(b)] = 1;
            }
            cv.notify_all();
          }
        } catch (...) {
          std::lock_guard<std::mutex> g(mu);
          if (!err) err = std::current_exception();
          cv.notify_all();
        }
      });
    }
    auto lane = [&](int which) {
      std::unique_lock<std::mutex> cpu(mu);
      lane_cpu = &cpu;
      try {
        for (int b = which; b < nb && !err; b += 2) {
          const int d0 = b * C, rows = std::min(C, n - d0), pos0 = pos_start + d0;
          const int k = lanePass(rows, which);
          float* hr = which ? h2.data() : h.data();
          const int32_t* p3 = pos3 ? pos3 + size_t(d0) * 3 : nullptr;
          if (behind) {
            cv.wait(cpu, [&] { return err || got[size_t(b)]; });
            if (err) break;
            std::copy(&arrived[size_t(d0) * H], &arrived[size_t(d0 + rows) * H], hr);
            setRpos(rows, pos0, p3);
          } else {
            embedBlock(ids + d0, rows, pos0, emb ? emb + size_t(d0) * H : nullptr, p3, hr);
          }
          for (int l = L0; l <= L1; ++l) {
            cv.wait(cpu, [&] { return err || b == 0 || done[size_t(b - 1)] > l; });
            if (err) break;
            if (!which && check_pending) {
              check_pending = false;
              if ((*cancel)()) throw Cancelled{};
            }
            if (l < L1) {
              layerForward(layers[size_t(l - L0)], k, rows, pos0, hr, false);
              if (ds_data && l < ds_num) addDeepStack(l, pos0, rows, hr);
            } else if (out) {
              std::vector<char> msg(4 + size_t(rows) * H * 4, 0);  // status 0, the rows
              std::memcpy(msg.data() + 4, hr, size_t(rows) * H * 4);
              cpu.unlock();  // (the other block's work goes on while this one is sent)
              try {
                out->write(msg.data(), msg.size());
              } catch (...) {
                cpu.lock();
                throw;
              }
              cpu.lock();
            } else {
              HoldCpu hold;  // (the head's and the MTP layer's buffers are shared)
              finishBlock(rows, k, hr, all_logits ? all_logits + size_t(d0) * V : nullptr, false,
                          b == nb - 1 || all_logits);
              if (mtp) mtpAfterBlock(ids + d0, rows, k == kBlock2 ? kBlock2 : kBlock);
              if (cancel) {
                if (which) check_pending = true;
                else if ((*cancel)()) throw Cancelled{};
              }
            }
            done[size_t(b)] = l + 1;
            cv.notify_all();
          }
        }
      } catch (...) {
        if (!err) err = std::current_exception();
        cv.notify_all();
      }
      lane_cpu = nullptr;
    };
    std::thread other([&] {
      pinLane1();
      lane(1);
    });
    lane(0);
    other.join();
    if (reader.joinable()) {
      if (err && front) front->shutdown();  // (its read would wait for blocks nobody will use)
      reader.join();
      front_keep = false;
    }
    if (err) {
      if (front) front.reset();  // the two boards are out of step: reset() connects again
      std::rethrow_exception(err);
    }
    if (check_pending && (*cancel)()) throw Cancelled{};  // the helper finished the last block
    pos = pos_start + n;
  }

  // ---- over two boards -------------------------------------------------------------
  bool front_keep = false;  // a prompt's reader thread is using the connection: it is dropped after it
  [[noreturn]] void frontLost(const std::string& why) {
    if (!front_keep) front.reset();
    fail("the front board (" + opt.front + "): " + why + "; reset() connects to it again");
  }
  /// Connects to the front board and learns which layers it runs.
  void frontConnect() {
    auto link = std::make_unique<Link>();
    wire::HelloReply r;
    std::string refused;
    try {
      link->connect(opt.front, 120);
      wire::Hello hi{wire::kMagic, wire::kVersion, H, NL, opt.prefill_chunk, opt.max_context, model_id};
      link->write(&hi, sizeof hi);
      link->read(&r, sizeof r);
      if (r.status) {  // (a refusal: the status, the message's length, the message)
        refused.assign(std::min<uint32_t>(uint32_t(r.front_layers), 4096), ' ');
        link->read(&refused[0], refused.size());
      }
    } catch (const LinkError& e) {
      fail("the front board (" + opt.front + ") cannot be reached: " + e.what());
    }
    if (r.status) fail("the front board (" + opt.front + ") refused: " + refused);
    if (r.front_layers < 1 || r.front_layers >= NL) fail("the front board reports a bad layer count");
    if (front_epoch && r.front_layers != L0) fail("the front board now runs a different number of layers");
    L0 = r.front_layers;
    front = std::move(link);
    ++front_epoch;
  }
  void frontNeed() {
    if (!front) fail("the connection to the front board (" + opt.front + ") was lost; reset() connects to it again");
  }
  /// A command to the front board (after the drops of saved contexts no longer wanted).
  void frontSend(uint32_t op, uint32_t flags, int rows, int pos0, int n, uint64_t id, const void* a = nullptr,
                 size_t na = 0, const void* b = nullptr, size_t nb = 0, const void* c = nullptr, size_t nc = 0) {
    frontNeed();
    front_msg.clear();
    auto add = [&](const void* p, size_t len) {
      const char* q = static_cast<const char*>(p);
      front_msg.insert(front_msg.end(), q, q + len);
    };
    {
      std::lock_guard<std::mutex> g(front_states->mu);
      for (const auto& d : front_states->drops)
        if (d.first == front_epoch) {
          const wire::Cmd drop{wire::kDrop, 0, 0, 0, 0, 0, d.second};
          add(&drop, sizeof drop);
        }
      front_states->drops.clear();
    }
    const wire::Cmd cmd{op, flags, rows, pos0, rope_delta, n, id};
    add(&cmd, sizeof cmd);
    if (na) add(a, na);
    if (nb) add(b, nb);
    if (nc) add(c, nc);
    try {
      front->write(front_msg.data(), front_msg.size());
    } catch (const LinkError& e) {
      frontLost(e.what());
    }
  }
  /// The front board's answer: nothing more when it is 0, else its message, thrown.
  void frontStatus() {
    uint32_t st = 0, len = 0;
    std::string msg;
    try {
      front->read(&st, 4);
      if (!st) return;
      front->read(&len, 4);
      msg.assign(std::min<uint32_t>(len, 4096), ' ');
      front->read(&msg[0], msg.size());
    } catch (const LinkError& e) {
      frontLost(e.what());
    }
    if (!front_keep) front.reset();  // (it refused: the two contexts no longer agree)
    fail("the front board (" + opt.front + "): " + msg);
  }
  void frontRows(float* hr, int rows) {
    frontStatus();
    try {
      front->read(hr, size_t(rows) * H * 4);
    } catch (const LinkError& e) {
      frontLost(e.what());
    }
  }
  /// One block through the front board's layers: its rows into hr.
  void frontFeed(const int32_t* ids, int rows, int pos0, const float* emb, const int32_t* pos3, bool spec, float* hr) {
    const auto a = Clock::now();
    const uint32_t flags = (spec ? wire::kSpec : 0u) | (emb ? wire::kEmb : 0u);
    frontSend(wire::kFeed, flags, rows, pos0, rows, 0, ids, size_t(rows) * 4, emb, emb ? size_t(rows) * H * 4 : 0,
              emb ? pos3 : nullptr, emb ? size_t(rows) * 12 : 0);
    frontRows(hr, rows);
    tm.front_ms += msSince(a);
  }
  /// A whole prompt to the front board: it answers block by block (frontRows).
  void frontPrompt(const int32_t* ids, int n, int pos0, const float* emb, const int32_t* pos3) {
    frontSend(wire::kPrompt, emb ? wire::kEmb : 0u, 0, pos0, n, 0, ids, size_t(n) * 4, emb,
              emb ? size_t(n) * H * 4 : 0, emb ? pos3 : nullptr, emb ? size_t(n) * 12 : 0);
  }
  void frontSimple(uint32_t op, uint64_t id = 0) {
    const auto a = Clock::now();
    frontSend(op, 0, 0, pos, 0, id);
    frontStatus();
    tm.front_ms += msSince(a);
  }

  /// The front board's loop: one other board at a time, its commands until it leaves.
  [[noreturn]] void serveFront(const std::string& host, int port) {
    if (L1 == NL) fail("serveFront: load the model with LoadOptions::front_layers");
    const int lfd = Link::listenOn(host, port);
    const struct Listening {  // (an error leaves this function: the port is free again)
      int fd;
      ~Listening() { ::close(fd); }
    } listening{lfd};
    const CallerPin pin(first_cpu);
    for (;;) {
      Link c;
      c.accept(lfd);
      // The board to serve is one that has said who it is: a connection that says nothing, or
      // something else, is dropped, and the next one waits those few seconds, not refused.
      try {
        if (!greet(c)) continue;
      } catch (const std::exception&) {
        continue;
      }
      // While that board is served, any other that connects is told so at once.
      std::atomic<bool> busy{true};
      std::thread others([&] {
        while (busy) {
          pollfd pf{lfd, POLLIN, 0};
          if (::poll(&pf, 1, 100) <= 0 || !busy) continue;
          try {
            Link x;
            x.accept(lfd);
            x.setReadTimeout(2);  // (one that says nothing must not keep this thread from ending)
            wire::Hello hi;
            x.read(&hi, sizeof hi);
            sendStatus(x, "this front board is serving another board");
          } catch (const std::exception&) {
          }
        }
      });
      try {
        serveOne(c);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "rcdl llm front: %s\n", e.what());
      }
      busy = false;
      others.join();
      if (std::getenv("RCDL_LLM_FRONT_TIMING"))
        std::fprintf(stderr, "rcdl llm front: %d single blocks in %.1f ms (NPU %.1f ms / %d, GDN %.1f, attention %.1f, in/out %.1f)\n",
                     tm.decode_tokens, tm.decode_ms, tm.npu_ms, tm.npu_submissions, tm.gdn_ms, tm.attention_ms, tm.io_ms);
      tm = Timing();
      served.clear();
      reset();
    }
  }
  static void sendStatus(Link& c, const std::string& error) {
    std::vector<char> m(8 + error.size());
    const uint32_t st = 1, len = uint32_t(error.size());
    std::memcpy(m.data(), &st, 4);
    std::memcpy(m.data() + 4, &len, 4);
    std::memcpy(m.data() + 8, error.data(), error.size());
    c.write(m.data(), m.size());
  }
  /// The other board's introduction: true once it is accepted (it was told this board's layers).
  bool greet(Link& c) {
    wire::Hello hi;
    c.setReadTimeout(3);  // (a connection that says nothing does not hold the front board)
    c.read(&hi, sizeof hi);
    c.setReadTimeout(0);  // (its commands come whenever it has work)
    std::string no;
    if (hi.magic != wire::kMagic || hi.version != wire::kVersion) no = "another protocol version: update RCDL on both boards";
    else if (hi.model != model_id || hi.hidden != H || hi.layers != NL) no = "a different model directory";
    else if (hi.chunk != opt.prefill_chunk) no = "prefill_chunk differs (" + std::to_string(opt.prefill_chunk) + " here)";
    else if (hi.max_context > opt.max_context) no = "max_context is " + std::to_string(opt.max_context) + " here, less than asked";
    if (!no.empty()) {
      sendStatus(c, no);
      return false;
    }
    const wire::HelloReply ok{0, L1};
    c.write(&ok, sizeof ok);
    return true;
  }
  void serveOne(Link& c) {
    std::vector<int32_t> ids, p3;
    std::vector<float> rows_in;
    std::vector<char> msg;
    for (;;) {
      wire::Cmd cmd;
      if (!c.readOrEnd(&cmd, sizeof cmd)) return;
      const int n = cmd.op == wire::kFeed ? cmd.rows : cmd.op == wire::kPrompt ? cmd.n : 0;
      if (n < 0 || n > opt.max_context) throw LinkError("a malformed command");
      const bool emb = cmd.flags & wire::kEmb;
      if (n) {  // (read whole before anything can fail: the stream stays in step)
        ids.resize(size_t(n));
        c.read(ids.data(), size_t(n) * 4);
        if (emb) {
          rows_in.resize(size_t(n) * H);
          p3.resize(size_t(n) * 3);
          c.read(rows_in.data(), rows_in.size() * 4);
          c.read(p3.data(), p3.size() * 4);
        }
      }
      if (cmd.op == wire::kDrop) {
        served.erase(cmd.id);
        continue;
      }
      try {
        const float* e = emb ? rows_in.data() : nullptr;
        const int32_t* q = emb ? p3.data() : nullptr;
        switch (cmd.op) {
          case wire::kFeed: {
            const bool spec = cmd.flags & wire::kSpec;
            if (cmd.pos0 != pos) fail("out of step: position " + std::to_string(pos) + " here, " + std::to_string(cmd.pos0) + " asked");
            if (n < 1 || n > pass[kBlock].M || pos + n > opt.max_context) fail("a block of " + std::to_string(n) + " rows does not fit");
            if (spec && (n != 2 || !pass[kTwo].used)) fail("speculative steps need the front board loaded with speculative on");
            rope_delta = cmd.rope_delta;
            const int k = spec ? kTwo : passFor(n);
            const auto t0 = Clock::now();
            embedBlock(ids.data(), n, pos, e, q, h.data());
            for (int l = L0; l < L1; ++l) {
              if (isLoopBoundary(l)) loopNormRows(h.data(), n);
              layerForward(layers[size_t(l - L0)], k, n, pos, h.data(), spec);
            }
            pos += n;
            msg.assign(4 + size_t(n) * H * 4, 0);
            std::memcpy(msg.data() + 4, h.data(), size_t(n) * H * 4);
            c.write(msg.data(), msg.size());
            tm.decode_ms += msSince(t0);
            ++tm.decode_tokens;
            break;
          }
          case wire::kPrompt: {
            if (cmd.pos0 != pos) fail("out of step: position " + std::to_string(pos) + " here, " + std::to_string(cmd.pos0) + " asked");
            if (n < 1 || pos + n > opt.max_context) fail("a prompt of " + std::to_string(n) + " tokens does not fit");
            rope_delta = cmd.rope_delta;
            const int C = pass[kBlock].M;
            if (opt.overlap && n > C) {
              feedOverlap(ids.data(), n, nullptr, e, q, &c);
            } else {
              for (int d0 = 0; d0 < n; d0 += C) {
                const int rows = std::min(C, n - d0), k = passFor(rows);
                embedBlock(ids.data() + d0, rows, pos, e ? e + size_t(d0) * H : nullptr, q ? q + size_t(d0) * 3 : nullptr, h.data());
                for (int l = L0; l < L1; ++l) {
                  if (isLoopBoundary(l)) loopNormRows(h.data(), rows);
                  layerForward(layers[size_t(l - L0)], k, rows, pos, h.data(), false);
                }
                pos += rows;
                msg.assign(4 + size_t(rows) * H * 4, 0);
                std::memcpy(msg.data() + 4, h.data(), size_t(rows) * H * 4);
                c.write(msg.data(), msg.size());
              }
            }
            break;
          }
          case wire::kReset:
            reset();
            sendOk(c);
            break;
          case wire::kSave: {
            auto st = std::make_shared<Model::State>();
            st->d->vocab = V;
            st->d->layers = NL;
            save(*st->d);
            served[cmd.id] = std::move(st);
            sendOk(c);
            break;
          }
          case wire::kRestore: {
            const auto it = served.find(cmd.id);
            if (it == served.end()) fail("no such saved context");
            restore(*it->second->d);
            sendOk(c);
            break;
          }
          case wire::kReject:  // a speculative step's draft was wrong: back to the state after its first token
            pos -= 1;
            for (Layer& L : layers)
              if (!L.attn) L.cur = 1 - L.cur;
            sendOk(c);
            break;
          default:
            throw LinkError("an unknown command");
        }
      } catch (const LinkError&) {
        throw;
      } catch (const std::exception& ex) {
        sendStatus(c, ex.what());
      }
    }
  }
  static void sendOk(Link& c) {
    const uint32_t st = 0;
    c.write(&st, 4);
  }

  // ---- the multi-token-prediction layer --------------------------------------
  /// `n` pairs (hidden row after the final norm, the token after it) through
  /// the layer at positions mtp_pos..; with `draft`, the argmax of the last
  /// row's logits.
  int mtpRun(const float* hrows, const int32_t* toks, int n, bool draft, int kb = kBlock) {
    const int C = pass[kBlock].M;
    int out = -1;
    for (int done = 0; done < n;) {
      const int rows = std::min(C, n - done);
      int k = rows > 2 ? kb : passFor(rows);
      if (const int tp = tailPassFor(rows); rows > 2 && tp >= 0) k = tp;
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
          get(P0, *P0.logits, 1, V, head_s, tmp_logits(), V);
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
  void mtpAfterBlock(const int32_t* ids, int rows, int kb = kBlock) {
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
    if (!tk.empty()) mtpRun(hr.data(), tk.data(), int(tk.size()), false, kb);
    mtp_h.assign(&hfin[size_t(rows - 1) * H], &hfin[size_t(rows) * H]);
    mtp_t.clear();
  }

  struct Cancelled {};

  template <class Feed>
  const float* cancellable(const CancelCheck& cancelled, Feed run) {
    if (!opt.front.empty() || opt.front_layers) fail("cancellable prefill needs every layer on this board");
    auto discard = [&] {
      reset();
      for (AttnNpu& a : attn_npu) a.synced = 0;
      last_h.clear();
      std::fill(logits.begin(), logits.end(), 0.f);
    };
    try {
      if (cancelled && cancelled()) throw Cancelled{};
      run(cancelled ? &cancelled : nullptr);
      return logits.data();
    } catch (const Cancelled&) {
      discard();
      return nullptr;
    } catch (...) {
      discard();
      throw;
    }
  }

  void feed(const int32_t* ids, int n, float* all_logits, const float* emb = nullptr, const int32_t* pos3 = nullptr,
            const CancelCheck* cancel = nullptr) {
    if (n <= 0) fail("feed: no tokens");
    needHead();
    if (L1 != NL) fail("this board runs the model's first layers for another one (serveFront()), not the model");
    if (pos + n > opt.max_context)
      fail("context full: " + std::to_string(pos) + " + " + std::to_string(n) + " tokens past max_context " +
           std::to_string(opt.max_context));
    if (all_logits && !opt.all_logits) fail("feedAll needs LoadOptions::all_logits");
    // The caller's thread does its share of the CPU work on a big core.
    const CallerPin pin(first_cpu);
    const auto t0 = Clock::now();
    const int C = pass[kBlock].M;
    if (opt.overlap && !capture && n > C) {
      feedOverlap(ids, n, all_logits, emb, pos3, nullptr, cancel);
    } else {
      for (int done = 0; done < n;) {
        const int rows = std::min(C, n - done);
        block(ids + done, rows, all_logits ? all_logits + size_t(done) * V : nullptr, false,
              emb ? emb + size_t(done) * H : nullptr, pos3 ? pos3 + size_t(done) * 3 : nullptr,
              done + rows == n || all_logits);
        if (mtp) mtpAfterBlock(ids + done, rows);
        if (cancel && (*cancel)()) throw Cancelled{};
        done += rows;
      }
    }
    const double t = msSince(t0);
    if (n == 1) {
      tm.decode_ms += t;
      ++tm.decode_tokens;
    } else {
      tm.prefill_ms += t;
      tm.prefill_tokens += n;
    }
  }

  /// One speculative step after `cur` (sampled, not fed yet): the draft of
  /// the token after it, then cur and the draft through the model together;
  /// the sampler picks the token after cur, and when that is the draft, the
  /// one after the draft as well. Writes the new tokens to out (1 or 2;
  /// the last is not fed yet).
  int specStep(int32_t cur, Sampler& s, int32_t* out) {
    needHead();
    if (!mtp) fail("speculative decoding: the model has no MTP layer (or it was not loaded)");
    if (mtp_h.empty()) fail("speculative decoding: feed the prompt first");
    if (pos + 2 > opt.max_context) fail("context full");
    const CallerPin pin(first_cpu);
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
      if (front) frontSimple(wire::kReject);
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
    return n;
  }

  /// The context's state: the live copy of each Gated DeltaNet layer's
  /// states, the keys and values of the positions so far, the MTP layer's.
  void save(Model::State::Data& s) const {
    s.pos = pos;
    s.mtp_pos = mtp_pos;
    s.rope_delta = rope_delta;
    s.rpos.assign(rpos.begin(), rpos.begin() + long(pos) * 3);
    s.mtp_h = mtp_h;
    s.mtp_t = mtp_t;
    s.logits.assign(logits.begin(), logits.begin() + V);
    s.f.clear();
    s.kv.clear();
    auto keep = [&](const Layer& L, int n) {
      if (L.ring) {  // a sliding window's ring, as it is
        s.kv.insert(s.kv.end(), L.kc.begin(), L.kc.end());
        s.kv.insert(s.kv.end(), L.vc.begin(), L.vc.end());
      } else if (L.attn) {  // the key tiles of the first n positions, and each value tile's first n rows
        const size_t ke = size_t((n + 15) / 16) * 16 * aDim;
        for (int kvh = 0; kvh < aKv; ++kvh) {
          const long k0 = long(kAt(0, kvh, 0));
          s.kv.insert(s.kv.end(), L.kc.begin() + k0, L.kc.begin() + k0 + long(ke));
        }
        for (int kvh = 0; kvh < aKv; ++kvh)
          for (int d = 0; d < aDim; d += 16) {
            const long v0 = long(vAt(0, kvh, d));
            s.kv.insert(s.kv.end(), L.vc.begin() + v0, L.vc.begin() + v0 + long(n) * 16);
          }
      } else {
        s.f.insert(s.f.end(), L.conv_state[L.cur].begin(), L.conv_state[L.cur].end());
        s.f.insert(s.f.end(), L.state[L.cur].begin(), L.state[L.cur].end());
      }
    };
    for (const Layer& L : layers) keep(L, pos);
    if (mtp) keep(mtp_layer, mtp_pos);
  }
  /// The front board saves its layers' part under an id this context keeps.
  void frontSave(Model::State::Data& s) {
    if (!front) return;
    const uint64_t id = front_next_id++;
    frontSimple(wire::kSave, id);
    s.front_id = id;
    s.front_epoch = front_epoch;
    s.front_owner = front_states;
  }
  void restore(const Model::State::Data& s) {
    for (AttnNpu& A : attn_npu) A.synced = 0;  // the cache is another context's now
    if (s.vocab != V || s.layers != NL || s.pos > opt.max_context) fail("restore: a state of another model");
    {  // the sizes save() gives this model (a sliding window's ring depends on prefill_chunk), before any copy
      size_t nf = 0, nkv = 0;
      auto need = [&](const Layer& L, int n) {
        if (L.ring)
          nkv += L.kc.size() + L.vc.size();
        else if (L.attn)
          nkv += size_t(aKv) * aDim * (size_t((n + 15) / 16) * 16 + size_t(n));
        else
          nf += L.conv_state[0].size() + L.state[0].size();
      };
      for (const Layer& L : layers) need(L, s.pos);
      if (mtp) need(mtp_layer, s.mtp_pos);
      if (nf != s.f.size() || nkv != s.kv.size()) fail("restore: a state of another model");
    }
    if (!opt.front.empty()) {
      frontNeed();
      if (!s.front_id || s.front_epoch != front_epoch)
        fail("restore: this context was saved before the connection to the front board was lost");
      frontSimple(wire::kRestore, s.front_id);
    }
    pos = s.pos;
    mtp_pos = s.mtp_pos;
    rope_delta = s.rope_delta;
    std::copy(s.rpos.begin(), s.rpos.end(), rpos.begin());
    mtp_h = s.mtp_h;
    mtp_t = s.mtp_t;
    std::copy(s.logits.begin(), s.logits.end(), logits.begin());
    size_t f = 0, kv = 0;
    auto put = [&](Layer& L, int n) {
      if (L.ring) {
        std::copy(s.kv.begin() + long(kv), s.kv.begin() + long(kv + L.kc.size()), L.kc.begin());
        kv += L.kc.size();
        std::copy(s.kv.begin() + long(kv), s.kv.begin() + long(kv + L.vc.size()), L.vc.begin());
        kv += L.vc.size();
      } else if (L.attn) {  // as save() laid them out
        const size_t ke = size_t((n + 15) / 16) * 16 * aDim;
        for (int kvh = 0; kvh < aKv; ++kvh, kv += ke)
          std::copy(s.kv.begin() + long(kv), s.kv.begin() + long(kv + ke), L.kc.begin() + long(kAt(0, kvh, 0)));
        for (int kvh = 0; kvh < aKv; ++kvh)
          for (int d = 0; d < aDim; d += 16, kv += size_t(n) * 16)
            std::copy(s.kv.begin() + long(kv), s.kv.begin() + long(kv + size_t(n) * 16), L.vc.begin() + long(vAt(0, kvh, d)));
      } else {
        L.cur = 0;
        for (LineVec* v : {&L.conv_state[0], &L.state[0]}) {
          std::copy(s.f.begin() + long(f), s.f.begin() + long(f + v->size()), v->begin());
          f += v->size();
        }
      }
    };
    for (Layer& L : layers) put(L, pos);
    if (mtp) put(mtp_layer, mtp_pos);
    if (f != s.f.size() || kv != s.kv.size()) fail("restore: a state of another model");
  }

  // ---- streaming sessions -----------------------------------------------------------
  /// Rotates x by `delta` positions (the inverse of rope()'s rotation when negative): every
  /// pair turns by delta * inv_freq[i], whichever of the three position numbers it reads.
  void ropeDelta(float* x, const Rope& rt, int delta) const {
    const int R = rt.dim / 2;
    for (int i = 0; i < rt.active; ++i) {
      const float f = float(delta) * rt.inv_freq[size_t(i)];
      const float c = std::cos(f), s = std::sin(f), a = x[i], b = x[i + R];
      x[i] = a * c - b * s;
      x[i + R] = a * s + b * c;
    }
  }
  /// The streaming calls know global attention and Gated DeltaNet layers on this board, one
  /// context, and no draft layer (its cache would be left behind).
  void streamingModel(const char* call) const {
    const char* why = nullptr;
    if (!opt.front.empty() || opt.front_layers || L1 != NL) why = "every layer on this board";
    else if (opt.sequences > 1) why = "one sequence";
    else if (loops > 1) why = "layers that run once";
    else if (mtp) why = "no draft layer (LoadOptions::speculative = false)";
    for (const Layer& L : layers)
      if (L.ring || L.sconv) why = "no sliding window and no short convolution";
    if (why) fail(std::string(call) + " needs " + why);
  }
  /// Model::deleteKVRange: shifts the attention layers' caches and rewrites their keys'
  /// rotation; Gated DeltaNet states stay (full-history memory).
  void deleteKVRange(int deleteStart, int deleteLen, int posDelta) {
    streamingModel("deleteKVRange");
    if (deleteStart < 0 || deleteStart > pos || deleteLen <= 0 || deleteLen > pos)
      fail("deleteKVRange: a range outside the context");
    const int deleteEnd = deleteStart + deleteLen;
    if (deleteEnd > pos)
      fail("deleteKVRange: range [" + std::to_string(deleteStart) + ", " + std::to_string(deleteEnd) +
           ") outside the context (" + std::to_string(pos) + " tokens)");
    if (posDelta < 0) fail("deleteKVRange: negative position delta");
    for (Layer& L : layers) {
      if (!L.attn || L.ring) continue;
      const Rope& rt = ropes[size_t(L.rope)];
      std::vector<float> kt(static_cast<size_t>(aDim));
      for (int kvh = 0; kvh < aKv; ++kvh) {
        for (int j = deleteEnd; j < pos; ++j) {
          const int jn = j - deleteLen;
          for (int d = 0; d < aDim; ++d) kt[size_t(d)] = float(L.kc[kAt(j, kvh, d)]);
          if (posDelta != 0) ropeDelta(kt.data(), rt, -posDelta);
          for (int d = 0; d < aDim; ++d) L.kc[kAt(jn, kvh, d)] = half(kt[size_t(d)]);
          for (int d = 0; d < aDim; d += 16)
            std::memcpy(&L.vc[vAt(jn, kvh, d)], &L.vc[vAt(j, kvh, d)], 16 * sizeof(half));
        }
      }
      if (L.attn_index >= 0 && L.attn_index < int(attn_npu.size()))
        attn_npu[size_t(L.attn_index)].synced = std::min(attn_npu[size_t(L.attn_index)].synced, deleteStart);
    }
    for (int j = deleteEnd; j < pos; ++j) {
      const int32_t* src = &rpos[size_t(j) * 3];
      int32_t* dst = &rpos[size_t(j - deleteLen) * 3];
      dst[0] = src[0] - posDelta, dst[1] = src[1] - posDelta, dst[2] = src[2] - posDelta;
    }
    pos -= deleteLen;
    rope_delta += deleteLen - posDelta;  // the next text rotary position minus its index
  }
  std::vector<float> saveRecurrent() const {
    streamingModel("saveRecurrent");
    std::vector<float> s;
    for (const Layer& L : layers) {
      if (L.attn) continue;
      s.insert(s.end(), L.conv_state[size_t(L.cur)].begin(), L.conv_state[size_t(L.cur)].end());
      s.insert(s.end(), L.state[size_t(L.cur)].begin(), L.state[size_t(L.cur)].end());
    }
    return s;
  }
  void restoreRecurrent(const std::vector<float>& s) {
    streamingModel("restoreRecurrent");
    size_t want = 0;  // (checked before anything is written)
    for (const Layer& L : layers)
      if (!L.attn) want += L.conv_state[size_t(L.cur)].size() + L.state[size_t(L.cur)].size();
    if (s.size() != want) fail("restoreRecurrent: state of another shape");
    size_t off = 0;
    for (Layer& L : layers) {
      if (L.attn || L.sconv) continue;
      LineVec& cv = L.conv_state[size_t(L.cur)];
      LineVec& st = L.state[size_t(L.cur)];
      std::copy(s.begin() + long(off), s.begin() + long(off + cv.size()), cv.begin());
      off += cv.size();
      std::copy(s.begin() + long(off), s.begin() + long(off + st.size()), st.begin());
      off += st.size();
    }
  }
  void truncatePosition(int newPos) {
    streamingModel("truncatePosition");
    if (newPos < 0 || newPos > pos)
      fail("truncatePosition: " + std::to_string(newPos) + " outside [0, " + std::to_string(pos) + "]");
    pos = newPos;  // rope_delta stays: text continues at the rotary position it would have
  }

  void reset() {
    if (!opt.front.empty()) {
      bool ok = false;
      if (front) {
        try {
          frontSimple(wire::kReset);
          ok = true;
        } catch (const Error&) {  // (a connection gone stale: connect again below)
        }
      }
      if (!ok) frontConnect();  // (a new connection starts from an empty context there)
    }
    pos = 0;
    mtp_pos = 0;
    rope_delta = 0;
    mtp_h.clear();
    mtp_t.clear();
    for (Layer& L : layers) {
      L.cur = 0;
      for (int b = 0; b < 2; ++b) {
        std::fill(L.conv_state[b].begin(), L.conv_state[b].end(), 0.f);
        std::fill(L.state[b].begin(), L.state[b].end(), 0.f);
      }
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

Model::State::State() : d(std::make_unique<Data>()) {}
Model::State::~State() = default;
int Model::State::position() const { return d->pos; }
size_t Model::State::bytes() const {
  return (d->mtp_h.size() + d->logits.size() + d->f.size()) * 4 + (d->mtp_t.size() + d->rpos.size()) * 4 +
         d->kv.size() * 2;
}
std::shared_ptr<const Model::State> Model::save() const {
  auto s = std::make_shared<State>();
  s->d->vocab = p_->V;
  s->d->layers = p_->NL;
  p_->save(*s->d);
  p_->frontSave(*s->d);
  return s;
}
void Model::restore(const State& state) { p_->restore(*state.d); }
int Model::position() const { return p_->pos; }

const float* Model::feed(const int32_t* ids, int n) {
  p_->feed(ids, n, nullptr);
  return p_->logits.data();
}

const float* Model::feedCancellable(const int32_t* ids, int n, const std::function<bool()>& cancelled) {
  return p_->cancellable(cancelled, [&](const auto* check) { p_->feed(ids, n, nullptr, nullptr, nullptr, check); });
}

void Model::feedAll(const int32_t* ids, int n, float* logits) {
  if (!logits) fail("feedAll: no output");
  p_->feed(ids, n, logits);
}

int Model::speculativeStep(int32_t cur, Sampler& sampler, int32_t* out) { return p_->specStep(cur, sampler, out); }
const float* Model::logits() const { return p_->logits.data(); }

void Model::use(int i) { p_->use(i); }
int Model::current() const { return p_->live; }
int Model::position(int i) const { return p_->positionOf(i); }
void Model::decodeBatch(const int32_t* tokens, const int* seqs, int n, float* logits) {
  p_->decodeBatch(tokens, seqs, n, logits);
}

TokenLogprobs Model::logprobs(int id, int top_n) const { return llm::logprobs(p_->logits.data(), info().vocab, id, top_n); }

TokenLogprobs logprobs(const float* l, int n, int id, int top_n) {
  if (id < 0 || id >= n) fail("logprobs: token id outside the vocabulary");
  const int n4 = n & ~3;
  float32x4_t m4 = vdupq_n_f32(-INFINITY);
  for (int i = 0; i < n4; i += 4) m4 = vmaxq_f32(m4, vld1q_f32(l + i));
  float mx = vmaxvq_f32(m4);
  for (int i = n4; i < n; ++i) mx = std::max(mx, l[i]);
  // e^(x - max) four at a time (vexpq: relative error about 2e-7), summed in float over blocks
  // of 1024 and the blocks in double.
  const float32x4_t vm = vdupq_n_f32(mx);
  double se = 0.0;
  for (int i = 0; i < n4;) {
    const int e = std::min(n4, i + 1024);
    float32x4_t acc = vdupq_n_f32(0.f);
    for (; i < e; i += 4) acc = vaddq_f32(acc, vexpq(vsubq_f32(vld1q_f32(l + i), vm)));
    se += double(vaddvq_f32(acc));
  }
  for (int i = n4; i < n; ++i) se += std::exp(double(l[i]) - mx);
  const double logZ = double(mx) + std::log(se);
  TokenLogprobs out;
  out.id = id;
  out.logprob = float(double(l[id]) - logZ);
  const int k = std::min(std::max(top_n, 0), n);
  if (k > 0) {
    // The k largest in one sequential scan with a bounded min-heap.
    using Entry = std::pair<float, int>;
    auto better = [](const Entry& a, const Entry& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::vector<Entry> heap;
    heap.reserve(size_t(k));
    for (int i = 0; i < n; ++i) {
      if (int(heap.size()) < k) {
        heap.push_back({l[i], i});
        std::push_heap(heap.begin(), heap.end(), better);
      } else if (l[i] > heap.front().first) {
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = {l[i], i};
        std::push_heap(heap.begin(), heap.end(), better);
      }
    }
    std::sort(heap.begin(), heap.end(), better);
    for (const Entry& x : heap) out.top.emplace_back(x.second, float(double(x.first) - logZ));
  }
  return out;
}

const float* Model::feedEmbeddings(const float* rows, const int32_t* pos3, int n, int32_t placeholder) {
  return feedEmbeddingsDeepStack(rows, pos3, n, placeholder, nullptr, 0);
}

const float* Model::feedEmbeddingsDeepStack(const float* rows, const int32_t* pos3, int n, int32_t placeholder,
                                   const float* deepstack, int num_deepstack) {
  Impl& m = *p_;
  if (n <= 0) fail("feedEmbeddings: no rows");
  if (m.rotated && !m.s0) fail("feedEmbeddings: the model's residual rotation signs are missing (convert it again)");
  m.validateDeepStack(deepstack, num_deepstack);
  int top = 0;
  for (int i = 0; i < 3 * n; ++i) top = std::max(top, pos3[i]);
  const std::vector<int32_t> ids(size_t(n), placeholder);  // (the draft layer's view of these positions)
  std::vector<float> rot_buf;
  if (num_deepstack > 0 && m.rotated) rot_buf.resize(size_t(m.H));
  Impl::DeepStackGuard ds(m, num_deepstack > 0 ? deepstack : nullptr, nullptr, num_deepstack, n, m.pos,
                          rot_buf.empty() ? nullptr : rot_buf.data());
  m.feed(ids.data(), n, nullptr, rows, pos3);
  m.rope_delta = top + 1 - m.pos;  // text continues after the largest position
  return m.logits.data();
}
int Model::ropePosition() const { return p_->pos + p_->rope_delta; }

void Model::encode(const int32_t* ids, int n, const float* rows, int state, const int32_t* group,
                   const int32_t* want, int n_want, float* out) {
  p_->encode(ids, n, rows, state, group, want, n_want, out, nullptr);
}
void Model::encode(const int32_t* ids, int n, const float* rows, int state, const int32_t* group,
                   const int32_t* want, int n_want, float* out, const int32_t* pos3) {
  p_->encode(ids, n, rows, state, group, want, n_want, out, pos3);
}
void Model::tokenLogits(const float* hidden, int n, const int32_t* tokens, int n_tokens, float* out) const {
  p_->tokenLogits(hidden, n, tokens, n_tokens, out);
}
const std::vector<float>& Model::lastHidden() const { return p_->last_h; }
const float* Model::feedMixed(const int32_t* ids, int n, const float* rows, const int32_t* pos3, int32_t placeholder) {
  return feedMixedDeepStack(ids, n, rows, pos3, placeholder, nullptr, 0);
}

const float* Model::feedMixedDeepStack(const int32_t* ids, int n, const float* rows, const int32_t* pos3, int32_t placeholder,
                              const float* deepstack, int num_deepstack) {
  p_->feedMixed(ids, n, rows, pos3, placeholder, deepstack, num_deepstack);
  return p_->logits.data();
}

const float* Model::feedMixedCancellable(const int32_t* ids, int n, const float* rows, const int32_t* pos3,
                                         int32_t placeholder, const std::function<bool()>& cancelled,
                                         const float* deepstack, int num_deepstack) {
  return p_->cancellable(cancelled, [&](const auto* check) {
    p_->feedMixed(ids, n, rows, pos3, placeholder, deepstack, num_deepstack, check);
  });
}

void Model::deleteKVRange(int32_t deleteStart, int32_t deleteLen, int32_t posDelta) {
  p_->deleteKVRange(deleteStart, deleteLen, posDelta);
}
std::vector<float> Model::saveRecurrent() const { return p_->saveRecurrent(); }
void Model::restoreRecurrent(const std::vector<float>& state) { p_->restoreRecurrent(state); }
void Model::truncatePosition(int32_t newPos) { p_->truncatePosition(newPos); }

void Model::serveFront(const std::string& host, int port) { p_->serveFront(host, port); }

void Model::captureLayers(bool on) {
  if (on && (p_->L0 != 0 || p_->L1 != p_->NL)) fail("captureLayers: every layer on this board");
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

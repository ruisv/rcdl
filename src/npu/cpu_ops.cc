// SPDX-License-Identifier: Apache-2.0
#include "../core/soc.h"
#include "cpu_ops.h"
#include "gemm.h"
#include "cpu_opt.h"
#include "transpose.h"
#include "vexp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "rcdl/core/status.h"

namespace rcdl::npu::cpu {

// --- scheduling hints ---------------------------------------------------------

bool setUtilMin(int util_min, int tid) {
#if defined(__linux__) && defined(SYS_sched_setattr)
  struct {
    uint32_t size, policy;
    uint64_t flags;
    int32_t nice;
    uint32_t priority;
    uint64_t runtime, deadline, period;
    uint32_t util_min, util_max;
  } a{};
  a.size = sizeof(a);
  a.flags = 0x08 /* KEEP_POLICY */ | 0x10 /* KEEP_PARAMS */ | 0x20 /* UTIL_CLAMP_MIN */;
  a.util_min = uint32_t(std::min(1024, std::max(0, util_min)));
  return syscall(SYS_sched_setattr, tid, &a, 0) == 0;
#else
  (void)util_min;
  (void)tid;
  return false;
#endif
}

const std::vector<int>& bigCores() {
  static const std::vector<int> big = [] {
    std::vector<int> out;
    const char* e = std::getenv("RCDL_NPU_BIG_CORES");
    if (e && std::string(e) == "0") return out;
    std::vector<std::pair<int, int>> caps;
    for (int c = 0; c < 64; ++c) {
      FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity").c_str(), "r");
      if (!f) break;
      int v = 0;
      if (std::fscanf(f, "%d", &v) == 1) caps.emplace_back(c, v);
      std::fclose(f);
    }
    int hi = 0, lo = 1 << 30;
    for (auto [c, v] : caps) hi = std::max(hi, v), lo = std::min(lo, v);
    if (caps.empty() || hi == lo) return out;
    // The fast cores: within a quarter of the fastest. Their clusters need
    // not report the same capacity (an RK3588S boots with 1024, 1024, 1002,
    // 1002; taking only the 1024s put five spinning threads on two cores).
    for (auto [c, v] : caps)
      if (4 * v >= 3 * hi) out.push_back(c);
    return out;
  }();
  return big;
}

bool pinThread(const std::vector<int>& cpus, int tid) {
#if defined(__linux__)
  if (cpus.empty()) return false;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c : cpus) CPU_SET(c, &set);
  return sched_setaffinity(tid, sizeof(set), &set) == 0;
#else
  (void)cpus;
  (void)tid;
  return false;
#endif
}

int runUtilMin() {
  static const int v = [] {
    const char* e = std::getenv("RCDL_NPU_UCLAMP");
    return e ? std::atoi(e) : 0;
  }();
  return v;
}

namespace {

[[noreturn]] void fail(const std::string& m) { throw Error(-1, "RCDL npu cpu: " + m); }

using mpack::Value;

// --- a small thread pool ----------------------------------------------------

class Pool {
 public:
  void resize(int n) {
    stop();
    want_ = std::max(1, n);
  }
  void run(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t min_chunk) {
    // Four chunks a worker: they claim them as they finish, so a core that
    // runs slow (an A55, or an A76 the governor has not clocked up yet)
    // takes fewer (PP-LiteSeg's 3 x 3 average pool over 128 planes: one
    // chunk a worker, 7.5 ms, the slowest worker's).
    const int64_t chunks =
        std::min<int64_t>(int64_t(want_) * 4, std::max<int64_t>(1, n / std::max<int64_t>(1, min_chunk)));
    if (want_ <= 1) {
      fn(0, n);
      return;
    }
    if (chunks <= 1) {
      fn(0, n);
      return;
    }
    // One job at a time: a caller that finds the pool busy runs its own
    // inline (another thread's engine: the asynchronous video pipeline's
    // stages each convert their tensors here, and a second job posted over
    // the first crashed the workers; or a job started from inside a chunk).
    // (The flag first: try_lock on a mutex this thread already holds, from a
    // chunk the caller itself runs, is undefined.)
    static thread_local bool posting = false;
    if (posting) {
      fn(0, n);
      return;
    }
    std::unique_lock<std::mutex> job(job_m_, std::try_to_lock);
    if (!job.owns_lock()) {
      fn(0, n);
      return;
    }
    struct Posting {
      bool& f;
      explicit Posting(bool& flag) : f(flag) { f = true; }
      ~Posting() { f = false; }
    } guard(posting);
    start();
    std::unique_lock<std::mutex> lk(m_);
    fn_ = &fn;
    n_ = n;
    chunks_ = chunks;
    next_ = 0;
    done_ = 0;
    const uint64_t gen = ++gen_;
    gen_a_.store(gen_, std::memory_order_release);
    cv_.notify_all();
    lk.unlock();
    work(gen);
    lk.lock();
    done_cv_.wait(lk, [&] { return done_ == chunks_; });
    fn_ = nullptr;
  }
  ~Pool() { stop(); }

  /// While on, idle workers spin instead of sleeping: their cores stay busy
  /// while the caller waits for the NPU, so schedutil keeps the clock up
  /// for the CPU operators in between, and a job starts without a wake-up.
  void setSpin(bool on) {
    if (on) start();
    spin_.store(on, std::memory_order_release);
    if (!on) {
      std::lock_guard<std::mutex> lk(m_);
      cv_.notify_all();
    }
  }

 private:
  /// Chunks of job `gen` until none is left. A chunk is claimed under the
  /// lock, for that job only: a worker woken for one job that gets here
  /// after the next has been posted (measured: it once claimed a chunk of
  /// the next job with the last one's counters and counted it done, the
  /// caller returned while other workers still ran its kernel, and they
  /// crashed in what it had freed) finds the generation changed and leaves.
  /// The job's chunks all done is what lets the caller return, so a claimed
  /// chunk's function outlives it.
  void work(uint64_t gen) {
    for (;;) {
      int64_t c, n, chunks;
      const std::function<void(int64_t, int64_t)>* fn;
      {
        std::lock_guard<std::mutex> lk(m_);
        if (gen_ != gen || fn_ == nullptr || next_ >= chunks_) return;
        c = next_++;
        n = n_, chunks = chunks_, fn = fn_;
      }
      (*fn)(n * c / chunks, n * (c + 1) / chunks);
      std::lock_guard<std::mutex> lk(m_);
      if (++done_ == chunks_) done_cv_.notify_all();
    }
  }
  void start() {
    // Two contexts may begin their first run at once, each on its own thread.
    std::lock_guard<std::mutex> once(start_m_);
    if (!threads_.empty() || want_ <= 1) return;
    quit_ = false;
    quit_a_.store(false, std::memory_order_release);
    for (int k = 0; k + 1 < want_; ++k)
      threads_.emplace_back([this] {
        // They only run kernels: the fast cores, the clock kept up.
        pinThread(bigCores());
        if (runUtilMin() > 0) setUtilMin(runUtilMin());
        uint64_t seen = 0;
        for (;;) {
          while (spin_.load(std::memory_order_acquire) && gen_a_.load(std::memory_order_acquire) == seen &&
                 !quit_a_.load(std::memory_order_acquire)) {
#if defined(__aarch64__)
            asm volatile("yield");
#endif
          }
          std::unique_lock<std::mutex> lk(m_);
          cv_.wait(lk, [&] { return quit_ || gen_ != seen || spin_.load(std::memory_order_acquire); });
          if (quit_) return;
          if (gen_ == seen) continue;  // woken to spin
          seen = gen_;
          lk.unlock();
          work(seen);
        }
      });
  }
  void stop() {
    std::lock_guard<std::mutex> once(start_m_);
    {
      std::lock_guard<std::mutex> lk(m_);
      quit_ = true;
      quit_a_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
  }
  int want_ = 4;
  std::vector<std::thread> threads_;
  std::mutex start_m_;  // (threads_: taken before m_)
  std::mutex m_;
  std::mutex job_m_;  // (held by the caller whose job the pool runs)
  std::condition_variable cv_, done_cv_;
  const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
  int64_t n_ = 0, chunks_ = 0;
  int64_t next_ = 0;  // (under m_)
  int64_t done_ = 0;
  uint64_t gen_ = 0;
  bool quit_ = false;
  std::atomic<uint64_t> gen_a_{0};  // gen_, for the spinning workers
  std::atomic<bool> spin_{false}, quit_a_{false};
};

// After fork() the parent's workers no longer exist in the child. A lock
// they held can never be acquired there, and even joining them at exit()
// can crash. Forget the inherited pool without locking or allocating in
// the child hook. Each process still joins its own workers on normal exit.
struct PoolOwner {
  std::atomic<Pool*> current{nullptr};
  ~PoolOwner() { delete current.load(std::memory_order_relaxed); }
};
PoolOwner owner;
static_assert(std::atomic<Pool*>::is_always_lock_free);

// Registered when the library is loaded, before any thread can use it. What
// a run reads only once (the CPUs' capacities, the settings) may be half
// read by another thread at the fork, and the child would wait for ever for
// a thread that it does not have: the parent finishes these reads first.
const int fork_error = pthread_atfork([] { bigCores(), runUtilMin(), spinWanted(); }, nullptr,
                                      [] { owner.current.store(nullptr, std::memory_order_relaxed); });

Pool& pool() {
  Pool* p = owner.current.load(std::memory_order_acquire);
  if (p) return *p;
  if (fork_error) fail("cannot register the CPU pool's fork handler");
  // Several callers can start together, including in the child. A losing
  // candidate has not started any threads yet.
  auto candidate = std::make_unique<Pool>();
  if (owner.current.compare_exchange_strong(p, candidate.get())) p = candidate.release();
  return *p;
}

// --- shapes -----------------------------------------------------------------

int64_t numel(const Shape& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

Shape stridesOf(const Shape& s) {
  Shape st(s.size(), 1);
  for (int k = int(s.size()) - 2; k >= 0; --k) st[size_t(k)] = st[size_t(k) + 1] * s[size_t(k) + 1];
  return st;
}

/// Strides of `in` read as broadcast to `out`'s rank and shape.
Shape bcastStrides(const Shape& in, const Shape& out) {
  Shape s(out.size(), 0);
  int64_t st = 1;
  for (int k = int(in.size()) - 1, j = int(out.size()) - 1; k >= 0 && j >= 0; --k, --j) {
    s[size_t(j)] = in[size_t(k)] == 1 ? 0 : st;
    st *= in[size_t(k)];
  }
  return s;
}

/// Calls f(dst_index, src offsets...) over every element of `out`, with
/// each operand's broadcast strides, the innermost axis as a run.
template <size_t N, typename F>
void forEachBroadcast(const Shape& out, const std::array<Shape, N>& strides, F f) {
  const size_t r = out.size();
  if (r == 0) {
    std::array<int64_t, N> off{};
    f(int64_t(0), off, int64_t(1), std::array<int64_t, N>{});
    return;
  }
  const int64_t inner = out[r - 1];
  std::array<int64_t, N> inner_st{};
  for (size_t k = 0; k < N; ++k) inner_st[k] = strides[k][r - 1];
  const int64_t outer = numel(out) / std::max<int64_t>(1, inner);
  std::vector<int64_t> idx(r, 0);
  std::array<int64_t, N> off{};
  for (int64_t o = 0; o < outer; ++o) {
    f(o * inner, off, inner, inner_st);
    for (int d = int(r) - 2; d >= 0; --d) {
      if (++idx[size_t(d)] < out[size_t(d)]) {
        for (size_t k = 0; k < N; ++k) off[k] += strides[k][size_t(d)];
        break;
      }
      for (size_t k = 0; k < N; ++k) off[k] -= strides[k][size_t(d)] * (out[size_t(d)] - 1);
      idx[size_t(d)] = 0;
    }
  }
}

/// forEachBroadcast() over output rows [o0, o1) only (rows of the last
/// axis), its offsets worked out from o0: a chunk of a parallelFor.
template <size_t N, typename F>
void forEachBroadcastRows(const Shape& out, const std::array<Shape, N>& strides, int64_t o0, int64_t o1, F f) {
  const size_t r = out.size();
  if (r == 0) {
    if (o0 == 0 && o1 > 0) f(int64_t(0), std::array<int64_t, N>{}, int64_t(1), std::array<int64_t, N>{});
    return;
  }
  const int64_t inner = out[r - 1];
  std::array<int64_t, N> inner_st{};
  for (size_t k = 0; k < N; ++k) inner_st[k] = strides[k][r - 1];
  std::vector<int64_t> idx(r, 0);
  std::array<int64_t, N> off{};
  int64_t rem = o0;
  for (int d = int(r) - 2; d >= 0; --d) {
    idx[size_t(d)] = rem % out[size_t(d)];
    rem /= out[size_t(d)];
    for (size_t k = 0; k < N; ++k) off[k] += idx[size_t(d)] * strides[k][size_t(d)];
  }
  for (int64_t o = o0; o < o1; ++o) {
    f(o * inner, off, inner, inner_st);
    for (int d = int(r) - 2; d >= 0; --d) {
      if (++idx[size_t(d)] < out[size_t(d)]) {
        for (size_t k = 0; k < N; ++k) off[k] += strides[k][size_t(d)];
        break;
      }
      for (size_t k = 0; k < N; ++k) off[k] -= strides[k][size_t(d)] * (out[size_t(d)] - 1);
      idx[size_t(d)] = 0;
    }
  }
}

template <typename F>
Kernel unary(Tensor* x, Tensor* y, F f) {
  return [x, y, f] {
    const float* a = x->ptr();
    float* o = y->ptr();
    parallelFor(int64_t(y->numel()), [&](int64_t b, int64_t e) {
      for (int64_t i = b; i < e; ++i) o[i] = f(a[i]);
    }, 32768);
  };
}

/// unary() for a kernel that takes a run of values.
template <typename F>
Kernel runs(Tensor* x, Tensor* y, F f) {
  return [x, y, f] {
    const float* a = x->ptr();
    float* o = y->ptr();
    parallelFor(int64_t(y->numel()), [&](int64_t b, int64_t e) { f(a + b, o + b, e - b); }, 8192);
  };
}

template <typename F>
Kernel binary(Tensor* a, Tensor* b, Tensor* y, F f) {
  const Shape out = y->shape;
  const std::array<Shape, 2> st{bcastStrides(a->shape, out), bcastStrides(b->shape, out)};
  const bool same = a->numel() == y->numel() && b->numel() == y->numel();
  return [a, b, y, f, out, st, same] {
    const float* A = a->ptr();
    const float* B = b->ptr();
    float* O = y->ptr();
    if (same) {
      parallelFor(int64_t(y->numel()), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) O[i] = f(A[i], B[i]);
      }, 32768);
      return;
    }
    const int64_t inner = out.empty() ? 1 : std::max<int64_t>(1, out.back());
    const int64_t rows = int64_t(y->numel()) / inner;
    parallelFor(rows, [&](int64_t r0, int64_t r1) {
    forEachBroadcastRows<2>(out, st, r0, r1, [&](int64_t dst, const std::array<int64_t, 2>& off, int64_t n,
                                                 const std::array<int64_t, 2>& is) {
      const float* pa = A + off[0];
      const float* pb = B + off[1];
      float* po = O + dst;
      if (is[0] == 1 && is[1] == 1) {
        for (int64_t j = 0; j < n; ++j) po[j] = f(pa[j], pb[j]);
      } else if (is[0] == 1 && is[1] == 0) {
        const float bv = *pb;
        for (int64_t j = 0; j < n; ++j) po[j] = f(pa[j], bv);
      } else if (is[0] == 0 && is[1] == 1) {
        const float av = *pa;
        for (int64_t j = 0; j < n; ++j) po[j] = f(av, pb[j]);
      } else {
        for (int64_t j = 0; j < n; ++j) po[j] = f(pa[j * is[0]], pb[j * is[1]]);
      }
    });
    }, std::max<int64_t>(1, 32768 / inner));
  };
}

float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

// --- GEMM -------------------------------------------------------------------

void gemmBlock(int64_t m0, int64_t m1, int64_t N, int64_t K, const float* __restrict A, int64_t lda,
               const float* __restrict B, int64_t ldb, float* __restrict C, int64_t ldc, bool acc) {
  constexpr int64_t KB = 256, NB = 512;
  for (int64_t i = m0; i < m1; ++i)
    if (!acc) std::memset(C + i * ldc, 0, size_t(N) * sizeof(float));
  for (int64_t n0 = 0; n0 < N; n0 += NB) {
    const int64_t n1 = std::min(N, n0 + NB);
    for (int64_t k0 = 0; k0 < K; k0 += KB) {
      const int64_t k1 = std::min(K, k0 + KB);
      int64_t i = m0;
      for (; i + 4 <= m1; i += 4) {
        float* __restrict c0 = C + i * ldc;
        float* __restrict c1 = c0 + ldc;
        float* __restrict c2 = c1 + ldc;
        float* __restrict c3 = c2 + ldc;
        for (int64_t k = k0; k < k1; ++k) {
          const float a0 = A[i * lda + k], a1 = A[(i + 1) * lda + k], a2 = A[(i + 2) * lda + k],
                      a3 = A[(i + 3) * lda + k];
          const float* __restrict b = B + k * ldb;
          for (int64_t j = n0; j < n1; ++j) {
            const float bv = b[j];
            c0[j] += a0 * bv;
            c1[j] += a1 * bv;
            c2[j] += a2 * bv;
            c3[j] += a3 * bv;
          }
        }
      }
      for (; i < m1; ++i) {
        float* __restrict c = C + i * ldc;
        for (int64_t k = k0; k < k1; ++k) {
          const float a = A[i * lda + k];
          const float* __restrict b = B + k * ldb;
          for (int64_t j = n0; j < n1; ++j) c[j] += a * b[j];
        }
      }
    }
  }
}

}  // namespace

void setThreads(int n) { pool().resize(n); }

void setSpin(bool on) { pool().setSpin(on); }

bool spinWanted() {
  static const bool v = [] {
    const char* e = std::getenv("RCDL_NPU_SPIN");
    return !(e && std::string(e) == "0");
  }();
  return v;
}

namespace {

/// The CPU that takes the NPU's interrupts: the busiest one of the lines
/// of /proc/interrupts that name it, 0 where that cannot be read.
int npuInterruptCpu() {
#if defined(__linux__)
  std::FILE* f = std::fopen("/proc/interrupts", "re");
  if (!f) return 0;
  char line[4096];
  long long best = -1;
  int cpu = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (!std::strstr(line, ".npu")) continue;
    const char* q = std::strchr(line, ':');
    if (!q) continue;
    ++q;
    for (int c = 0; c < 64; ++c) {
      char* e = nullptr;
      const long long v = std::strtoll(q, &e, 10);
      if (e == q) break;
      if (v > best) best = v, cpu = c;
      q = e;
    }
  }
  std::fclose(f);
  return cpu;
#else
  return 0;
#endif
}

/// The thread KeepAwake keeps: parked until a run begins, spinning while one
/// goes on and for a short while after (a run right behind it needs no wake).
struct AwakeThread {
  std::atomic<int> active{0};
  std::mutex m;
  std::condition_variable cv;

  AwakeThread() {
    std::thread([this] {
      const int cpu = npuInterruptCpu();
      pinThread({cpu});
#if defined(__linux__)
      sched_param sp{};
      sched_setscheduler(0, SCHED_IDLE, &sp);
#endif
      for (;;) {
        {
          std::unique_lock<std::mutex> lk(m);
          cv.wait(lk, [this] { return active.load(std::memory_order_relaxed) > 0; });
        }
        auto until = std::chrono::steady_clock::now();
        for (;;) {
          for (int i = 0; i < 64; ++i) {
#if defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
          }
          const auto now = std::chrono::steady_clock::now();
          if (active.load(std::memory_order_relaxed) > 0) until = now + std::chrono::milliseconds(2);
          else if (now >= until) break;
        }
      }
    }).detach();
  }
  void enter() {
    if (active.fetch_add(1, std::memory_order_relaxed) == 0) {
      { std::lock_guard<std::mutex> lk(m); }
      cv.notify_one();
    }
  }
  void leave() { active.fetch_sub(1, std::memory_order_relaxed); }
};

AwakeThread& awake() {
  static AwakeThread* t = new AwakeThread();  // (as long as the process: the thread may outlive any static)
  return *t;
}

}  // namespace

KeepAwake::KeepAwake() {
  static const bool wanted = [] {
    const char* e = std::getenv("RCDL_NPU_KEEP_AWAKE");
    return e && std::string(e) != "0" && *e;
  }();
  if (wanted) {
    awake().enter();
    on_ = true;
  }
}

KeepAwake::~KeepAwake() {
  if (on_) awake().leave();
}

void parallelFor(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t min_chunk) {
  pool().run(n, fn, min_chunk);
}

void sgemm(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
           int64_t ldc, bool accumulate) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0) {
    if (!accumulate)
      for (int64_t i = 0; i < M; ++i) std::memset(C + i * ldc, 0, size_t(N) * sizeof(float));
    return;
  }
  const int64_t work = M * N * K;
  if (M < 4 || N < gemm::kCols || work < (1 << 14)) {
    // A row or two, or small: split over columns when there is enough of it.
    if (work >= (1 << 18) && N >= 64) {
      parallelFor(N, [&](int64_t b, int64_t e) {
        gemmBlock(0, M, e - b, K, A, lda, B + b, ldb, C + b, ldc, accumulate);
      }, 32);
      return;
    }
    gemmBlock(0, M, N, K, A, lda, B, ldb, C, ldc, accumulate);
    return;
  }
  const int64_t P = (N + gemm::kCols - 1) / gemm::kCols, S = (M + gemm::kRows - 1) / gemm::kRows;
  static thread_local Floats packed;
  const size_t need = size_t(P * gemm::kCols * std::min(K, gemm::kDepth));
  if (packed.size() < need) packed.resize(need);
  float* const pb = packed.data();
  const bool wide = work >= (1 << 18);
  for (int64_t k0 = 0; k0 < K; k0 += gemm::kDepth) {
    const int64_t kn = std::min(gemm::kDepth, K - k0);
    const bool from_zero = k0 == 0 && !accumulate;
    const auto columns = [&](int64_t b, int64_t e) {
      for (int64_t p = b; p < e; ++p) gemm::packB(B, ldb, N, p, k0, kn, pb + p * gemm::kCols * kn);
    };
    // A strip of rows by some of the panels: by strips, or by panels when the rows are few.
    const auto part = [&](int64_t s0, int64_t s1, int64_t p0, int64_t p1) {
      alignas(64) float pa[size_t(gemm::kRows * gemm::kDepth)];
      for (int64_t s = s0; s < s1; ++s) {
        const int64_t i = s * gemm::kRows, j = p0 * gemm::kCols;
        gemm::packA(A, lda, i, std::min(gemm::kRows, M - i), k0, kn, pa);
        gemm::strip(std::min(gemm::kRows, M - i), std::min(N, p1 * gemm::kCols) - j, kn, pa, pb + j * kn, C + i * ldc + j, ldc, from_zero);
      }
    };
    if (!wide) {
      columns(0, P);
      part(0, S, 0, P);
    } else if (S >= 8) {
      parallelFor(P, columns, 8);
      parallelFor(S, [&](int64_t b, int64_t e) { part(b, e, 0, P); }, 1);
    } else {
      parallelFor(P, [&](int64_t b, int64_t e) {
        columns(b, e);
        part(0, S, b, e);
      }, 4);
    }
  }
}

namespace {

// --- operators ----------------------------------------------------------------

Kernel buildUnary(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  if (op == "Relu") return unary(x, y, [](float v) { return v > 0 ? v : 0.f; });
  if (op == "Sigmoid") return runs(x, y, sigmoidRun);
  if (op == "Tanh") return unary(x, y, [](float v) { return std::tanh(v); });
  if (op == "Exp") return runs(x, y, [](const float* a, float* o, int64_t n) { expRun(a, 0.f, o, n); });
  if (op == "Log") return unary(x, y, [](float v) { return std::log(v); });
  if (op == "Sqrt") return unary(x, y, [](float v) { return std::sqrt(v); });
  if (op == "Abs") return unary(x, y, [](float v) { return std::fabs(v); });
  if (op == "Neg") return unary(x, y, [](float v) { return -v; });
  if (op == "Erf") return unary(x, y, [](float v) { return std::erf(v); });
  if (op == "Sin") return unary(x, y, [](float v) { return std::sin(v); });
  if (op == "Cos") return unary(x, y, [](float v) { return std::cos(v); });
  if (op == "Tan") return unary(x, y, [](float v) { return std::tan(v); });
  if (op == "Atan") return unary(x, y, [](float v) { return std::atan(v); });
  if (op == "Asin") return unary(x, y, [](float v) { return std::asin(v); });
  if (op == "Acos") return unary(x, y, [](float v) { return std::acos(v); });
  if (op == "Sinh") return unary(x, y, [](float v) { return std::sinh(v); });
  if (op == "Cosh") return unary(x, y, [](float v) { return std::cosh(v); });
  if (op == "Floor") return unary(x, y, [](float v) { return std::floor(v); });
  if (op == "Ceil") return unary(x, y, [](float v) { return std::ceil(v); });
  if (op == "Round") return unary(x, y, [](float v) { return std::nearbyint(v); });
  if (op == "Reciprocal") return unary(x, y, [](float v) { return 1.f / v; });
  if (op == "Sign") return unary(x, y, [](float v) { return float((v > 0) - (v < 0)); });
  if (op == "Not") return unary(x, y, [](float v) { return v != 0 ? 0.f : 1.f; });
  if (op == "IsNaN") return unary(x, y, [](float v) { return std::isnan(v) ? 1.f : 0.f; });
  if (op == "IsInf") {
    const bool pos = n.getInt("positive", 1) != 0, neg = n.getInt("negative", 1) != 0;
    return unary(x, y, [pos, neg](float v) { return std::isinf(v) && (v > 0 ? pos : neg) ? 1.f : 0.f; });
  }
  if (op == "Softplus")
    return unary(x, y, [](float v) { return v > 20 ? v : std::log1p(std::exp(v)); });
  if (op == "Softsign") return unary(x, y, [](float v) { return v / (1.f + std::fabs(v)); });
  if (op == "Mish")
    return unary(x, y, [](float v) { return v * std::tanh(v > 20 ? v : std::log1p(std::exp(v))); });
  if (op == "HardSwish")
    return unary(x, y, [](float v) { return v * std::min(1.f, std::max(0.f, v / 6.f + 0.5f)); });
  if (op == "Identity" || op == "Reshape") {
    Kernel copy = unary(x, y, [](float v) { return v; });
    return [=] {  // (the model may have put both in one block)
      if (x->ptr() != y->ptr()) copy();
    };
  }
  if (op == "LeakyRelu") {
    const float a = float(n["alpha"].asFloat());
    return unary(x, y, [a](float v) { return v >= 0 ? v : v * a; });
  }
  if (op == "Elu") {
    const float a = float(n["alpha"].asFloat());
    return unary(x, y, [a](float v) { return v >= 0 ? v : a * (std::exp(v) - 1.f); });
  }
  if (op == "Celu") {
    const float a = float(n["alpha"].asFloat());
    return unary(x, y, [a](float v) { return std::max(0.f, v) + std::min(0.f, a * (std::exp(v / a) - 1.f)); });
  }
  if (op == "ThresholdedRelu") {
    const float a = float(n["alpha"].asFloat());
    return unary(x, y, [a](float v) { return v > a ? v : 0.f; });
  }
  if (op == "Selu") {
    const float a = float(n["alpha"].asFloat()), g = float(n["gamma"].asFloat());
    return unary(x, y, [a, g](float v) { return v > 0 ? g * v : g * (a * std::exp(v) - a); });
  }
  if (op == "HardSigmoid") {
    const float a = float(n["alpha"].asFloat()), b = float(n["beta"].asFloat());
    return unary(x, y, [a, b](float v) { return std::min(1.f, std::max(0.f, a * v + b)); });
  }
  if (op == "Gelu") {
    if (n["tanh"].asInt())
      return unary(x, y, [](float v) {
        return 0.5f * v * (1.f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
      });
    return unary(x, y, [](float v) { return 0.5f * v * (1.f + std::erf(v * 0.7071067811865476f)); });
  }
  if (op == "Clip") {
    const float lo = float(n["min"].asFloat()), hi = float(n["max"].asFloat());
    return unary(x, y, [lo, hi](float v) { return std::min(hi, std::max(lo, v)); });
  }
  if (op == "Cast") {
    const std::string to = n["to"].asStr();
    if (to == "int") return unary(x, y, [](float v) { return std::trunc(v); });
    if (to == "bool") return unary(x, y, [](float v) { return v != 0 ? 1.f : 0.f; });
    Kernel copy = unary(x, y, [](float v) { return v; });
    return [=] {  // (one float width to another: in one block, as a Reshape)
      if (x->ptr() != y->ptr()) copy();
    };
  }
  return nullptr;
}

template <cpu_opt::BinOp Op>
Kernel binaryFast(Tensor* a, Tensor* b, Tensor* y) {
  const Shape out = y->shape;
  const std::array<Shape, 2> st{bcastStrides(a->shape, out), bcastStrides(b->shape, out)};
  const bool same = a->numel() == y->numel() && b->numel() == y->numel();
  return [a, b, y, out, st, same] {
    const float* A = a->ptr();
    const float* B = b->ptr();
    float* O = y->ptr();
    if (same) {
      parallelFor(int64_t(y->numel()), [&](int64_t b0, int64_t e0) {
        cpu_opt::vecBinary<Op>(A + b0, B + b0, O + b0, e0 - b0);
      }, 32768);
      return;
    }
    const int64_t inner = out.empty() ? 1 : std::max<int64_t>(1, out.back());
    const int64_t rows = int64_t(y->numel()) / inner;
    parallelFor(rows, [&](int64_t r0, int64_t r1) {
      forEachBroadcastRows<2>(out, st, r0, r1, [&](int64_t dst, const std::array<int64_t, 2>& off, int64_t n,
                                                   const std::array<int64_t, 2>& is) {
        const float* pa = A + off[0];
        const float* pb = B + off[1];
        float* po = O + dst;
        if (is[0] == 1 && is[1] == 1) {
          cpu_opt::vecBinary<Op>(pa, pb, po, n);
        } else if (is[0] == 1 && is[1] == 0) {
          cpu_opt::vecBinaryScalarR<Op>(pa, *pb, po, n);
        } else if (is[0] == 0 && is[1] == 1) {
          cpu_opt::vecBinaryScalarL<Op>(*pa, pb, po, n);
        } else {
          for (int64_t j = 0; j < n; ++j) {
            const float u = pa[j * is[0]], v = pb[j * is[1]];
            if constexpr (Op == cpu_opt::BinOp::kAdd) po[j] = u + v;
            else if constexpr (Op == cpu_opt::BinOp::kSub) po[j] = u - v;
            else if constexpr (Op == cpu_opt::BinOp::kMul) po[j] = u * v;
            else po[j] = u / v;
          }
        }
      });
    }, std::max<int64_t>(1, 32768 / inner));
  };
}

Kernel buildBinary(const std::string& op, const Value& n, Tensor* a, Tensor* b, Tensor* y) {
  if (op == "Add" || op == "Sum") return binaryFast<cpu_opt::BinOp::kAdd>(a, b, y);
  if (op == "Sub") return binaryFast<cpu_opt::BinOp::kSub>(a, b, y);
  if (op == "Mul") return binaryFast<cpu_opt::BinOp::kMul>(a, b, y);
  if (op == "Div" && n.getInt("integer", 0))  // (ONNX truncates)
    return binary(a, b, y, [](float u, float v) { return std::trunc(u / v); });
  if (op == "Div") return binaryFast<cpu_opt::BinOp::kDiv>(a, b, y);
  if (op == "Mean") return binary(a, b, y, [](float u, float v) { return 0.5f * (u + v); });
  if (op == "Pow")
    return binary(a, b, y, [](float u, float v) {
      if (v == 2.f) return u * u;
      if (v == 0.5f) return std::sqrt(u);
      if (v == 1.f) return u;
      if (v == 3.f) return u * u * u;
      return std::pow(u, v);
    });
  if (op == "Max") return binary(a, b, y, [](float u, float v) { return std::max(u, v); });
  if (op == "Min") return binary(a, b, y, [](float u, float v) { return std::min(u, v); });
  if (op == "Equal") return binary(a, b, y, [](float u, float v) { return u == v ? 1.f : 0.f; });
  if (op == "Greater") return binary(a, b, y, [](float u, float v) { return u > v ? 1.f : 0.f; });
  if (op == "Less") return binary(a, b, y, [](float u, float v) { return u < v ? 1.f : 0.f; });
  if (op == "GreaterOrEqual") return binary(a, b, y, [](float u, float v) { return u >= v ? 1.f : 0.f; });
  if (op == "LessOrEqual") return binary(a, b, y, [](float u, float v) { return u <= v ? 1.f : 0.f; });
  if (op == "And") return binary(a, b, y, [](float u, float v) { return (u != 0 && v != 0) ? 1.f : 0.f; });
  if (op == "Or") return binary(a, b, y, [](float u, float v) { return (u != 0 || v != 0) ? 1.f : 0.f; });
  if (op == "Xor") return binary(a, b, y, [](float u, float v) { return ((u != 0) != (v != 0)) ? 1.f : 0.f; });
  if (op == "PRelu") return binary(a, b, y, [](float u, float v) { return u >= 0 ? u : u * v; });
  if (op == "Mod") {
    if (n.getInt("fmod", 0)) return binary(a, b, y, [](float u, float v) { return std::fmod(u, v); });
    return binary(a, b, y, [](float u, float v) {
      float r = std::fmod(u, v);
      if (r != 0 && ((r < 0) != (v < 0))) r += v;
      return r;
    });
  }
  return nullptr;
}

Kernel buildWhere(Tensor* c, Tensor* a, Tensor* b, Tensor* y) {
  const Shape out = y->shape;
  const std::array<Shape, 3> st{bcastStrides(c->shape, out), bcastStrides(a->shape, out), bcastStrides(b->shape, out)};
  return [=] {
    const float *C = c->ptr(), *A = a->ptr(), *B = b->ptr();
    float* O = y->ptr();
    const int64_t inner = out.empty() ? 1 : std::max<int64_t>(1, out.back());
    parallelFor(int64_t(y->numel()) / inner, [&](int64_t r0, int64_t r1) {
      forEachBroadcastRows<3>(out, st, r0, r1, [&](int64_t dst, const std::array<int64_t, 3>& off, int64_t n,
                                                   const std::array<int64_t, 3>& is) {
        const float *pc = C + off[0], *pa = A + off[1], *pb = B + off[2];
        float* o = O + dst;
        // (a loop for each kind the compiler turns into vectors: a scalar or a run)
        if (is[0] == 1 && is[1] == 1 && is[2] == 1)
          for (int64_t j = 0; j < n; ++j) o[j] = pc[j] != 0 ? pa[j] : pb[j];
        else if (is[0] == 1 && is[1] == 0 && is[2] == 1)
          for (int64_t j = 0; j < n; ++j) o[j] = pc[j] != 0 ? *pa : pb[j];
        else if (is[0] == 1 && is[1] == 1 && is[2] == 0)
          for (int64_t j = 0; j < n; ++j) o[j] = pc[j] != 0 ? pa[j] : *pb;
        else
          for (int64_t j = 0; j < n; ++j) o[j] = pc[j * is[0]] != 0 ? pa[j * is[1]] : pb[j * is[2]];
      });
    }, std::max<int64_t>(1, 32768 / inner));
  };
}

Kernel buildReduce(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  const Shape in = x->shape;
  std::vector<bool> red(in.size(), false);
  for (int64_t a : n["axes"].ints()) red[size_t(a)] = true;
  // Output strides over the input's rank, 0 on reduced axes.
  Shape kept;
  for (size_t d = 0; d < in.size(); ++d) kept.push_back(red[d] ? 1 : in[d]);
  const Shape ost = bcastStrides(kept, in);
  int64_t count = 1;
  for (size_t d = 0; d < in.size(); ++d)
    if (red[d]) count *= in[d];
  enum { kSum, kMean, kMax, kMin, kProd, kL2, kL1, kSumSq, kLse } kind;
  if (op == "ReduceSum") kind = kSum;
  else if (op == "ReduceMean") kind = kMean;
  else if (op == "ReduceMax") kind = kMax;
  else if (op == "ReduceMin") kind = kMin;
  else if (op == "ReduceProd") kind = kProd;
  else if (op == "ReduceL2") kind = kL2;
  else if (op == "ReduceL1") kind = kL1;
  else if (op == "ReduceSumSquare") kind = kSumSq;
  else kind = kLse;
  // The axes as runs: kept runs and reduced runs in turn. [kept] [reduced]
  // [kept] reduces block by block, each output in the input's own order, on
  // all cores; another pattern, and the ones with a second pass, go serially.
  std::vector<std::pair<bool, int64_t>> runs;
  for (size_t d = 0; d < in.size(); ++d) {
    if (in[d] == 1) continue;
    if (!runs.empty() && runs.back().first == red[d]) runs.back().second *= in[d];
    else runs.push_back({red[d], in[d]});
  }
  int64_t K0 = 1, R = 1, K1 = 1;
  bool blocks = kind != kLse && !runs.empty() && runs.size() <= 3;
  if (blocks) {
    size_t i = 0;
    if (!runs[i].first) K0 = runs[i++].second;
    if (i < runs.size() && runs[i].first) R = runs[i++].second;
    if (i < runs.size() && !runs[i].first) K1 = runs[i++].second;
    blocks = i == runs.size();
  }
  if (blocks && y->numel() == size_t(K0 * K1) && x->numel() == size_t(K0 * R * K1))
    return [=] {
      const float* X = x->ptr();
      float* Y = y->ptr();
      const double init = kind == kMax ? -std::numeric_limits<double>::infinity()
                          : kind == kMin ? std::numeric_limits<double>::infinity()
                          : kind == kProd ? 1.0
                                          : 0.0;
      // Units: a block of at most 1024 of the trailing outputs of one K0.
      const int64_t B = std::min<int64_t>(K1, 1024), nb = (K1 + B - 1) / B;
      parallelFor(K0 * nb, [&](int64_t a, int64_t e) {
        std::vector<double> acc(static_cast<size_t>(B));
        for (int64_t u = a; u < e; ++u) {
          const int64_t k0 = u / nb, i0 = (u % nb) * B, i1 = std::min(K1, i0 + B), m = i1 - i0;
          std::fill(acc.begin(), acc.begin() + m, init);
          const float* base = X + k0 * R * K1 + i0;
          if (K1 == 1) {  // a trailing reduction: one run of values
            double s = init;
            for (int64_t r = 0; r < R; ++r) {
              const double v = base[r];
              switch (kind) {
                case kSum: case kMean: s += v; break;
                case kMax: s = std::max(s, v); break;
                case kMin: s = std::min(s, v); break;
                case kProd: s *= v; break;
                case kL2: case kSumSq: s += v * v; break;
                case kL1: s += std::fabs(v); break;
                case kLse: break;
              }
            }
            acc[0] = s;
          } else {
            for (int64_t r = 0; r < R; ++r) {
              const float* p = base + r * K1;
              switch (kind) {
                case kSum: case kMean: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] += double(p[j]); break;
                case kMax: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] = std::max(acc[size_t(j)], double(p[j])); break;
                case kMin: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] = std::min(acc[size_t(j)], double(p[j])); break;
                case kProd: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] *= double(p[j]); break;
                case kL2: case kSumSq: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] += double(p[j]) * double(p[j]); break;
                case kL1: for (int64_t j = 0; j < m; ++j) acc[size_t(j)] += std::fabs(double(p[j])); break;
                case kLse: break;
              }
            }
          }
          for (int64_t j = 0; j < m; ++j) {
            double v = acc[size_t(j)];
            if (kind == kMean) v /= double(count);
            else if (kind == kL2) v = std::sqrt(v);
            Y[k0 * K1 + i0 + j] = float(v);
          }
        }
      }, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, B * R)));
    };
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const size_t no = y->numel();
    std::vector<double> acc(no);
    const double init = kind == kMax ? -std::numeric_limits<double>::infinity()
                        : kind == kMin ? std::numeric_limits<double>::infinity()
                        : kind == kProd ? 1.0
                                        : 0.0;
    std::fill(acc.begin(), acc.end(), init);
    std::vector<double> mx;
    if (kind == kLse) {
      mx.assign(no, -std::numeric_limits<double>::infinity());
      forEachBroadcast<1>(in, {ost}, [&](int64_t src, const std::array<int64_t, 1>& off, int64_t m,
                                          const std::array<int64_t, 1>& is) {
        for (int64_t j = 0; j < m; ++j) mx[size_t(off[0] + j * is[0])] = std::max<double>(mx[size_t(off[0] + j * is[0])], X[src + j]);
      });
    }
    forEachBroadcast<1>(in, {ost}, [&](int64_t src, const std::array<int64_t, 1>& off, int64_t m,
                                        const std::array<int64_t, 1>& is) {
      for (int64_t j = 0; j < m; ++j) {
        const double v = X[src + j];
        double& a = acc[size_t(off[0] + j * is[0])];
        switch (kind) {
          case kSum: case kMean: a += v; break;
          case kMax: a = std::max(a, v); break;
          case kMin: a = std::min(a, v); break;
          case kProd: a *= v; break;
          case kL2: case kSumSq: a += v * v; break;
          case kL1: a += std::fabs(v); break;
          case kLse: a += std::exp(v - mx[size_t(off[0] + j * is[0])]); break;
        }
      }
    });
    for (size_t k = 0; k < no; ++k) {
      double v = acc[k];
      if (kind == kMean) v /= double(count);
      else if (kind == kL2) v = std::sqrt(v);
      else if (kind == kLse) v = std::log(v) + mx[k];
      Y[k] = float(v);
    }
  };
}

/// outer x axis x inner decomposition around `axis` (or, legacy, flattened
/// from `axis` on).
void around(const Shape& s, int64_t axis, bool flatten, int64_t& outer, int64_t& len, int64_t& inner) {
  outer = 1;
  len = 1;
  inner = 1;
  for (int64_t d = 0; d < int64_t(s.size()); ++d) {
    if (d < axis) outer *= s[size_t(d)];
    else if (d == axis || flatten) len *= s[size_t(d)];
    else inner *= s[size_t(d)];
  }
}

Kernel buildSoftmax(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  int64_t outer, len, inner;
  around(x->shape, n["axis"].asInt(), n.getInt("flatten", 0) != 0, outer, len, inner);
  const int kind = op == "Softmax" ? 0 : op == "LogSoftmax" ? 1 : 2;
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    // (every line over the axis is a unit of work: NeuFlow's upsampling
    // softmax has all its 196608 lines in one outer block)
    parallelFor(outer * inner, [&](int64_t b, int64_t e) {
      std::vector<float> tmp(static_cast<size_t>(len));
      for (int64_t u = b; u < e; ++u) {
        const int64_t o = u / inner, i = u % inner;
        const float* p = X + o * len * inner + i;
        float* q = Y + o * len * inner + i;
        if (kind == 0 && inner == 1) {  // (the same values: vexp.h)
          expRun(p, maxRun(p, len), tmp.data(), len);
          double s = 0;
          for (int64_t k = 0; k < len; ++k) s += tmp[size_t(k)];
          const float r = float(1.0 / s);
          for (int64_t k = 0; k < len; ++k) q[k] = tmp[size_t(k)] * r;
          continue;
        }
        float m = -std::numeric_limits<float>::infinity();
        int64_t am = 0;
        for (int64_t k = 0; k < len; ++k)
          if (p[k * inner] > m) {
            m = p[k * inner];
            am = k;
          }
        if (kind == 2) {
          for (int64_t k = 0; k < len; ++k) q[k * inner] = k == am ? 1.f : 0.f;
          continue;
        }
        double s = 0;
        for (int64_t k = 0; k < len; ++k) {
          tmp[size_t(k)] = std::exp(p[k * inner] - m);
          s += tmp[size_t(k)];
        }
        if (kind == 0) {
          const float r = float(1.0 / s);
          for (int64_t k = 0; k < len; ++k) q[k * inner] = tmp[size_t(k)] * r;
        } else {
          const float ls = float(std::log(s));
          for (int64_t k = 0; k < len; ++k) q[k * inner] = p[k * inner] - m - ls;
        }
      }
    }, inner == 1 ? 8 : std::max<int64_t>(8, 2048 / len));
  };
}

Kernel buildArg(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  int64_t outer, len, inner;
  around(x->shape, n["axis"].asInt(), false, outer, len, inner);
  const bool mx = op == "ArgMax", last = n.getInt("last", 0) != 0;
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t i = 0; i < inner; ++i) {
        const float* p = X + o * len * inner + i;
        int64_t best = 0;
        for (int64_t k = 1; k < len; ++k) {
          const float v = p[k * inner], bv = p[best * inner];
          if (mx ? (v > bv || (last && v == bv)) : (v < bv || (last && v == bv))) best = k;
        }
        Y[o * inner + i] = float(best);
      }
  };
}

Kernel buildLayerNorm(const Value& n, Tensor* x, Tensor* sc, Tensor* bi, Tensor* y) {
  const int64_t axis = n["axis"].asInt();
  int64_t outer = 1, inner = 1;
  for (int64_t d = 0; d < int64_t(x->shape.size()); ++d) (d < axis ? outer : inner) *= x->shape[size_t(d)];
  const float eps = float(n["epsilon"].asFloat());
  if (sc && int64_t(sc->numel()) != inner && sc->numel() != 1) fail("LayerNormalization: scale shape");
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const float* S = sc ? sc->ptr() : nullptr;
    const float* B = bi ? bi->ptr() : nullptr;
    const bool s1 = sc && sc->numel() == 1, b1 = bi && bi->numel() == 1;
    parallelFor(outer, [&](int64_t b, int64_t e) {
      for (int64_t o = b; o < e; ++o) {
        const float* p = X + o * inner;
        float* q = Y + o * inner;
        double m = 0, v = 0;
        for (int64_t k = 0; k < inner; ++k) m += p[k];
        m /= double(inner);
        for (int64_t k = 0; k < inner; ++k) v += (p[k] - m) * (p[k] - m);
        v /= double(inner);
        const float r = float(1.0 / std::sqrt(v + eps)), mf = float(m);
        for (int64_t k = 0; k < inner; ++k) {
          float t = (p[k] - mf) * r;
          if (S) t *= S[s1 ? 0 : k];
          if (B) t += B[b1 ? 0 : k];
          q[k] = t;
        }
      }
    }, 4);
  };
}

Kernel buildInstanceNorm(const Value& n, Tensor* x, Tensor* sc, Tensor* bi, Tensor* y) {
  const int64_t N = x->shape[0], C = x->shape[1], S = int64_t(x->numel()) / (N * C);
  const float eps = float(n["epsilon"].asFloat());
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (int64_t nc = 0; nc < N * C; ++nc) {
      const int64_t c = nc % C;
      const float* p = X + nc * S;
      float* q = Y + nc * S;
      double m = 0, v = 0;
      for (int64_t k = 0; k < S; ++k) m += p[k];
      m /= double(S);
      for (int64_t k = 0; k < S; ++k) v += (p[k] - m) * (p[k] - m);
      v /= double(S);
      const float r = float(1.0 / std::sqrt(v + eps)) * sc->ptr()[size_t(c)], b = bi->ptr()[size_t(c)];
      const float mf = float(m);
      for (int64_t k = 0; k < S; ++k) q[k] = (p[k] - mf) * r + b;
    }
  };
}

// A group normalisation's per-channel affine, x A_c + B_c (Matcha's decoder:
// its masked GroupNorm, the scale and shift then done on the NPU). For x
// [1, C, S...] in `groups` groups, over each group's channels and positions:
// mean = sum(x m) / cnt, var = sum(((x - mean) m)^2) / cnt, m one value per
// position (none: 1) and cnt given (none: the group's size); then
// A_c = gamma_c / sqrt(var + eps), B_c = beta_c - mean A_c. y: A then B.
/// A group normalisation's statistics into the depthwise convolution's
/// per-channel scale A and shift B (y holds A then B); gt and bt, when
/// given, a scale and shift per channel that follow it, made at run time
/// (Kokoro's AdaIN: 1 + gamma and beta from the style vector).
Kernel buildGroupNormCoef(const Value& n, Tensor* x, Tensor* m, Tensor* cnt, Tensor* gt, Tensor* bt, Tensor* y) {
  const int64_t C = x->shape.size() > 1 ? x->shape[1] : 1, S = int64_t(x->numel()) / std::max<int64_t>(1, C);
  const int64_t G = n["groups"].asInt();
  const float eps = float(n["epsilon"].asFloat());
  const std::vector<float> gamma = n["gamma"].floats(), beta = n["beta"].floats();
  if (G <= 0 || C % G != 0 || int64_t(gamma.size()) != C || int64_t(beta.size()) != C)
    fail("GroupNormCoef: groups, gamma and beta must fit the channels");
  if (m && int64_t(m->numel()) != S) fail("GroupNormCoef: one mask value per position");
  if (int64_t(y->numel()) != 2 * C) fail("GroupNormCoef: the output holds A and B");
  if ((gt && int64_t(gt->numel()) != C) || (bt && int64_t(bt->numel()) != C))
    fail("GroupNormCoef: one run-time scale and shift per channel");
  return [=] {
    const float* X = x->ptr();
    const float* M = m ? m->ptr() : nullptr;
    float* Y = y->ptr();
    const int64_t cg = C / G;
    const double count = cnt ? double(cnt->ptr()[0]) : double(cg * S);
    // Groups side by side: measured faster on the RK3588's A76 only. The
    // RK3576's A72 gains little in short groups and loses a third in long
    // ones (Kokoro's decoder: 128 -> 190 ms), so there one after the other.
    static const int64_t together = rcdl::detail::soc() == rcdl::detail::Soc::Rk3588 ? cpu_opt::kStatGroups : 1;
    parallelFor(G, [&](int64_t a, int64_t e) {
      double sums[cpu_opt::kStatGroups], vars[cpu_opt::kStatGroups];
      for (int64_t gi = a; gi < e; ++gi) {
        const int64_t at = (gi - a) % together;
        if (at == 0) cpu_opt::groupStats(X + gi * cg * S, std::min(together, e - gi), cg, S, M, count, sums, vars);
        const double mean = count > 0 ? sums[at] / count : 0.0, v = vars[at];
        const double inv = 1.0 / std::sqrt((count > 0 ? v / count : 0.0) + eps);
        for (int64_t c = gi * cg; c < (gi + 1) * cg; ++c) {
          double A = double(gamma[size_t(c)]) * inv, B = double(beta[size_t(c)]) - mean * A;
          if (gt) A *= double(gt->ptr()[c]), B *= double(gt->ptr()[c]);
          if (bt) B += double(bt->ptr()[c]);
          Y[c] = float(A);
          Y[C + c] = float(B);
        }
      }
    }, 1);
  };
}

Kernel buildBatchNorm(const Value& n, const std::vector<Tensor*>& in, Tensor* y) {
  Tensor *x = in[0], *sc = in[1], *bi = in[2], *mu = in[3], *var = in[4];
  const int64_t N = x->shape[0], C = x->shape.size() > 1 ? x->shape[1] : 1;
  const int64_t S = int64_t(x->numel()) / std::max<int64_t>(1, N * C);
  const float eps = float(n["epsilon"].asFloat());
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (int64_t nc = 0; nc < N * C; ++nc) {
      const size_t c = size_t(nc % C);
      const float k = sc->ptr()[c] / std::sqrt(var->ptr()[c] + eps);
      const float b = bi->ptr()[c] - mu->ptr()[c] * k;
      for (int64_t s = 0; s < S; ++s) Y[nc * S + s] = X[nc * S + s] * k + b;
    }
  };
}

Kernel buildLpNorm(const Value& n, Tensor* x, Tensor* y) {
  int64_t outer, len, inner;
  around(x->shape, n["axis"].asInt(), false, outer, len, inner);
  const int p = int(n.getInt("p", 2));
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t i = 0; i < inner; ++i) {
        double s = 0;
        for (int64_t k = 0; k < len; ++k) {
          const float v = X[(o * len + k) * inner + i];
          s += p == 1 ? std::fabs(v) : double(v) * v;
        }
        const double d = p == 1 ? s : std::sqrt(s);
        for (int64_t k = 0; k < len; ++k)
          Y[(o * len + k) * inner + i] = d > 0 ? float(X[(o * len + k) * inner + i] / d) : 0.f;
      }
  };
}

Kernel buildMatMul(const Value& n, Tensor* a, Tensor* b, Tensor* y) {
  Shape sa = a->shape, sb = b->shape;
  const bool a1 = sa.size() == 1, b1 = sb.size() == 1;
  if (a1) sa.insert(sa.begin(), 1);
  if (b1) sb.push_back(1);
  const int64_t M = sa[sa.size() - 2], K = sa.back(), N = sb.back();
  if (sb[sb.size() - 2] != K) fail("MatMul: inner dimensions differ");
  // Constant [K, N] weights an fp16 build marks, against a few rows in all:
  // read in fp16 ([N][K], made here, at load), half the memory traffic of a
  // layer that only streams them (a decoder's one token: Moonshine's 512 ->
  // 32768 logits, 64 MB of fp32 a step).
  const int64_t rows = numel(sa) / std::max<int64_t>(K, 1);
  if (n.getInt("w16", 0) != 0 && sb.size() == 2 && !b1 && rows <= 16) {
    auto b16 = std::make_shared<std::vector<__fp16>>(size_t(N * K));
    const float* B = b->ptr();
    __fp16* h = b16->data();
    parallelFor(N, [&](int64_t j0, int64_t j1) {
      for (int64_t j = j0; j < j1; ++j)
        for (int64_t k = 0; k < K; ++k) h[j * K + k] = __fp16(B[k * N + j]);
    }, 16);
    return [=] {
      const float* A = a->ptr();
      float* Y = y->ptr();
      const __fp16* H = b16->data();
      parallelFor(N, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
          const __fp16* bj = H + j * K;
          for (int64_t i = 0; i < rows; ++i) {
            const float* ai = A + i * K;
            int64_t k = 0;
            float acc = 0;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
            for (; k + 8 <= K; k += 8) {
              const float16x8_t w = vld1q_f16(bj + k);
              s0 = vfmaq_f32(s0, vld1q_f32(ai + k), vcvt_f32_f16(vget_low_f16(w)));
              s1 = vfmaq_f32(s1, vld1q_f32(ai + k + 4), vcvt_high_f32_f16(w));
            }
            acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
            for (; k < K; ++k) acc += ai[k] * float(bj[k]);
            Y[i * N + j] = acc;
          }
        }
      }, 16);
    };
  }
  Shape ba(sa.begin(), sa.end() - 2), bb(sb.begin(), sb.end() - 2);
  const size_t r = std::max(ba.size(), bb.size());
  Shape bo(r, 1);
  for (size_t k = 0; k < r; ++k) {
    const int64_t da = k + ba.size() >= r ? ba[k + ba.size() - r] : 1;
    const int64_t db = k + bb.size() >= r ? bb[k + bb.size() - r] : 1;
    bo[k] = std::max(da, db);
  }
  const Shape sta = bcastStrides(ba, bo), stb = bcastStrides(bb, bo);
  const int64_t batches = numel(bo);
  return [=] {
    const float* A = a->ptr();
    const float* B = b->ptr();
    float* Y = y->ptr();
    std::vector<int64_t> idx(r, 0);
    for (int64_t t = 0; t < batches; ++t) {
      int64_t oa = 0, ob = 0, rem = t;
      for (int k = int(r) - 1; k >= 0; --k) {
        const int64_t i = rem % bo[size_t(k)];
        rem /= bo[size_t(k)];
        oa += i * sta[size_t(k)];
        ob += i * stb[size_t(k)];
      }
      sgemm(M, N, K, A + oa * M * K, K, B + ob * K * N, N, Y + t * M * N, N, false);
    }
  };
}

Kernel buildGemm(const Value& n, Tensor* a, Tensor* b, Tensor* c, Tensor* y) {
  const bool ta = n["transA"].asInt() != 0, tb = n["transB"].asInt() != 0;
  const float alpha = float(n["alpha"].asFloat()), beta = float(n["beta"].asFloat());
  const int64_t M = ta ? a->shape[1] : a->shape[0], K = ta ? a->shape[0] : a->shape[1];
  const int64_t N = tb ? b->shape[0] : b->shape[1];
  const Shape cst = c ? bcastStrides(c->shape, {M, N}) : Shape{};
  // Constant weights an fp16 build marks: read in fp16 ([N][K], made here,
  // at load), half the memory traffic of a layer that only streams them
  // (ArcFace's 25088 -> 512: 51 MB of fp32 a run).
  const bool w16 = n.getInt("w16", 0) != 0 && M <= 16;
  std::shared_ptr<std::vector<__fp16>> b16;
  if (w16) {
    b16 = std::make_shared<std::vector<__fp16>>(size_t(N * K));
    const float* B = b->ptr();
    __fp16* h = b16->data();
    parallelFor(N, [&](int64_t j0, int64_t j1) {
      for (int64_t j = j0; j < j1; ++j)
        for (int64_t k = 0; k < K; ++k) h[j * K + k] = __fp16(tb ? B[j * K + k] : B[k * N + j]);
    }, 16);
  }
  return [=] {
    std::vector<float> at, bt;
    const float* A = a->ptr();
    const float* B = b->ptr();
    if (ta) {
      at.resize(size_t(M * K));
      for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k) at[size_t(i * K + k)] = A[k * M + i];
      A = at.data();
    }
    float* Y = y->ptr();
    if (w16) {
      const __fp16* H = b16->data();
      parallelFor(N, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
          const __fp16* bj = H + j * K;
          for (int64_t i = 0; i < M; ++i) {
            const float* ai = A + i * K;
            int64_t k = 0;
            float acc = 0;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
            for (; k + 8 <= K; k += 8) {
              const float16x8_t w = vld1q_f16(bj + k);
              s0 = vfmaq_f32(s0, vld1q_f32(ai + k), vcvt_f32_f16(vget_low_f16(w)));
              s1 = vfmaq_f32(s1, vld1q_f32(ai + k + 4), vcvt_high_f32_f16(w));
            }
            acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
            for (; k < K; ++k) acc += ai[k] * float(bj[k]);
            Y[i * N + j] = acc;
          }
        }
      }, 16);
    } else if (tb && M <= 16) {
      // A few rows against B [N][K]: dot products of contiguous rows, over N
      // on the threads (a fully connected layer: ArcFace's 25088 -> 512 took
      // 322 ms through a strided transpose, this a few).
      parallelFor(N, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
          const float* bj = B + j * K;
          for (int64_t i = 0; i < M; ++i) {
            const float* ai = A + i * K;
            float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
              acc0 += ai[k] * bj[k];
              acc1 += ai[k + 1] * bj[k + 1];
              acc2 += ai[k + 2] * bj[k + 2];
              acc3 += ai[k + 3] * bj[k + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; k < K; ++k) acc += ai[k] * bj[k];
            Y[i * N + j] = acc;
          }
        }
      }, 16);
    } else {
      if (tb) {
        // Blocked: 32 x 32 tiles keep both sides in cache.
        bt.resize(size_t(K * N));
        for (int64_t j0 = 0; j0 < N; j0 += 32)
          for (int64_t k0 = 0; k0 < K; k0 += 32)
            for (int64_t j = j0; j < std::min(N, j0 + 32); ++j)
              for (int64_t k = k0; k < std::min(K, k0 + 32); ++k) bt[size_t(k * N + j)] = B[j * K + k];
        B = bt.data();
      }
      sgemm(M, N, K, A, K, B, N, Y, N, false);
    }
    for (int64_t i = 0; i < M; ++i)
      for (int64_t j = 0; j < N; ++j) {
        float v = alpha * Y[i * N + j];
        if (c) v += beta * c->ptr()[size_t(i * cst[0] + j * cst[1])];
        Y[i * N + j] = v;
      }
  };
}

struct Win {
  int64_t kh, kw, sh, sw, pt, pl, pb, pr, dh, dw;
};

Win winOf(const Value& n) {
  const auto k = n["kernel"].ints(), s = n["strides"].ints(), p = n["pads"].ints(), d = n["dilations"].ints();
  return {k[0], k[1], s[0], s[1], p[0], p[1], p[2], p[3], d[0], d[1]};
}

/// NC[H]W as N, C, H, W (a 1-D tensor's H is 1).
void nchw(const Shape& s, int64_t& N, int64_t& C, int64_t& H, int64_t& W) {
  N = s[0];
  C = s[1];
  H = s.size() == 4 ? s[2] : 1;
  W = s.back();
}

Kernel buildConv(const Value& n, Tensor* x, Tensor* w, Tensor* b, Tensor* y) {
  const Win k = winOf(n);
  const int64_t G = n["group"].asInt();
  int64_t N, C, H, W, N2, O, OH, OW;
  nchw(x->shape, N, C, H, W);
  nchw(y->shape, N2, O, OH, OW);
  const int64_t Cg = C / G, Og = O / G, KK = Cg * k.kh * k.kw;
  return [=] {
    const float* X = x->ptr();
    const float* Wt = w->ptr();
    float* Y = y->ptr();
    const int64_t P = OH * OW;
    if (Cg == 1 && Og == 1) {  // depthwise
      parallelFor(N * C, [&](int64_t bb, int64_t ee) {
        for (int64_t nc = bb; nc < ee; ++nc) {
          const int64_t c = nc % C;
          const float* xp = X + nc * H * W;
          const float* wp = Wt + c * k.kh * k.kw;
          float* yp = Y + nc * P;
          const float bias = b ? b->ptr()[size_t(c)] : 0.f;
          for (int64_t oy = 0; oy < OH; ++oy)
            for (int64_t ox = 0; ox < OW; ++ox) {
              float s = bias;
              for (int64_t i = 0; i < k.kh; ++i) {
                const int64_t iy = oy * k.sh - k.pt + i * k.dh;
                if (iy < 0 || iy >= H) continue;
                for (int64_t j = 0; j < k.kw; ++j) {
                  const int64_t ix = ox * k.sw - k.pl + j * k.dw;
                  if (ix < 0 || ix >= W) continue;
                  s += xp[iy * W + ix] * wp[i * k.kw + j];
                }
              }
              yp[oy * OW + ox] = s;
            }
        }
      }, 1);
      return;
    }
    std::vector<float> col(size_t(KK * P));
    for (int64_t nb = 0; nb < N; ++nb)
      for (int64_t g = 0; g < G; ++g) {
        const float* xg = X + (nb * C + g * Cg) * H * W;
        const bool direct = k.kh == 1 && k.kw == 1 && k.sh == 1 && k.sw == 1 && k.pt == 0 && k.pl == 0 &&
                            k.pb == 0 && k.pr == 0;
        const float* colp = xg;
        if (!direct) {
          parallelFor(KK, [&](int64_t bb, int64_t ee) {
            for (int64_t r = bb; r < ee; ++r) {
              const int64_t c = r / (k.kh * k.kw), i = r / k.kw % k.kh, j = r % k.kw;
              float* cp = col.data() + r * P;
              const float* xp = xg + c * H * W;
              for (int64_t oy = 0; oy < OH; ++oy) {
                const int64_t iy = oy * k.sh - k.pt + i * k.dh;
                float* row = cp + oy * OW;
                if (iy < 0 || iy >= H) {
                  std::fill(row, row + OW, 0.f);
                  continue;
                }
                for (int64_t ox = 0; ox < OW; ++ox) {
                  const int64_t ix = ox * k.sw - k.pl + j * k.dw;
                  row[ox] = ix < 0 || ix >= W ? 0.f : xp[iy * W + ix];
                }
              }
            }
          }, 1);
          colp = col.data();
        }
        float* yg = Y + (nb * O + g * Og) * P;
        sgemm(Og, P, KK, Wt + g * Og * KK, KK, colp, P, yg, P, false);
        if (b)
          for (int64_t o = 0; o < Og; ++o) {
            const float bv = b->ptr()[size_t(g * Og + o)];
            float* yp = yg + o * P;
            for (int64_t q = 0; q < P; ++q) yp[q] += bv;
          }
      }
  };
}

Kernel buildConvTranspose(const Value& n, Tensor* x, Tensor* w, Tensor* b, Tensor* y) {
  const Win k = winOf(n);
  const int64_t G = n["group"].asInt();
  int64_t N, C, H, W, N2, O, OH, OW;
  nchw(x->shape, N, C, H, W);
  nchw(y->shape, N2, O, OH, OW);
  const int64_t Cg = C / G, Og = O / G, KK = Og * k.kh * k.kw, P = H * W;
  return [=] {
    const float* X = x->ptr();
    const float* Wt = w->ptr();  // [C][Og][kh][kw]
    float* Y = y->ptr();
    std::fill(y->ptr(), y->ptr() + y->numel(), 0.f);
    std::vector<float> wt(size_t(KK * Cg)), col(size_t(KK * P));
    for (int64_t g = 0; g < G; ++g) {
      // wt[KK][Cg] = W[g*Cg + c][r]^T
      for (int64_t c = 0; c < Cg; ++c)
        for (int64_t r = 0; r < KK; ++r) wt[size_t(r * Cg + c)] = Wt[(g * Cg + c) * KK + r];
      for (int64_t nb = 0; nb < N; ++nb) {
        sgemm(KK, P, Cg, wt.data(), Cg, X + (nb * C + g * Cg) * P, P, col.data(), P, false);
        float* yg = Y + (nb * O + g * Og) * OH * OW;
        for (int64_t r = 0; r < KK; ++r) {
          const int64_t o = r / (k.kh * k.kw), i = r / k.kw % k.kh, j = r % k.kw;
          const float* cp = col.data() + r * P;
          float* yp = yg + o * OH * OW;
          for (int64_t iy = 0; iy < H; ++iy) {
            const int64_t oy = iy * k.sh - k.pt + i * k.dh;
            if (oy < 0 || oy >= OH) continue;
            for (int64_t ix = 0; ix < W; ++ix) {
              const int64_t ox = ix * k.sw - k.pl + j * k.dw;
              if (ox >= 0 && ox < OW) yp[oy * OW + ox] += cp[iy * W + ix];
            }
          }
        }
      }
    }
    if (b)
      for (int64_t nb = 0; nb < N; ++nb)
        for (int64_t o = 0; o < O; ++o) {
          float* yp = Y + (nb * O + o) * OH * OW;
          for (int64_t q = 0; q < OH * OW; ++q) yp[q] += b->ptr()[size_t(o)];
        }
  };
}

Kernel buildPool(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  const Win k = winOf(n);
  const bool incl = n.getInt("count_include_pad", 0) != 0;
  const int kind = op == "MaxPool" ? 0 : op == "AveragePool" ? 1 : 2;
  const int lp = int(n.getInt("p", 2));
  int64_t N, C, H, W, N2, C2, OH, OW;
  nchw(x->shape, N, C, H, W);
  nchw(y->shape, N2, C2, OH, OW);
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    parallelFor(N * C, [&](int64_t bb, int64_t ee) {
      for (int64_t nc = bb; nc < ee; ++nc) {
        const float* xp = X + nc * H * W;
        float* yp = Y + nc * OH * OW;
        for (int64_t oy = 0; oy < OH; ++oy)
          for (int64_t ox = 0; ox < OW; ++ox) {
            const int64_t y0 = oy * k.sh - k.pt, x0 = ox * k.sw - k.pl;
            if (kind != 2 && y0 >= 0 && x0 >= 0 && y0 + (k.kh - 1) * k.dh < H && x0 + (k.kw - 1) * k.dw < W) {
              // a window inside the map: no checks
              float m = -std::numeric_limits<float>::infinity();
              double s = 0;
              for (int64_t i = 0; i < k.kh; ++i) {
                const float* r = xp + (y0 + i * k.dh) * W + x0;
                for (int64_t j = 0; j < k.kw; ++j) {
                  const float v = r[j * k.dw];
                  m = std::max(m, v);
                  s += v;
                }
              }
              yp[oy * OW + ox] = kind == 0 ? m : float(s / double(k.kh * k.kw));
              continue;
            }
            float m = -std::numeric_limits<float>::infinity();
            double s = 0;
            int64_t cnt = 0;
            for (int64_t i = 0; i < k.kh; ++i) {
              const int64_t iy = oy * k.sh - k.pt + i * k.dh;
              for (int64_t j = 0; j < k.kw; ++j) {
                const int64_t ix = ox * k.sw - k.pl + j * k.dw;
                const bool inside = iy >= 0 && iy < H && ix >= 0 && ix < W;
                if (incl && kind == 1) {
                  // Padding counts, but only up to the padded extent.
                  if (iy < -k.pt || iy >= H + k.pb || ix < -k.pl || ix >= W + k.pr) continue;
                  ++cnt;
                  if (inside) s += xp[iy * W + ix];
                  continue;
                }
                if (!inside) continue;
                const float v = xp[iy * W + ix];
                m = std::max(m, v);
                s += kind == 2 ? std::pow(std::fabs(double(v)), lp) : v;
                ++cnt;
              }
            }
            yp[oy * OW + ox] = kind == 0 ? m : kind == 1 ? float(cnt ? s / double(cnt) : 0.0)
                                                         : float(std::pow(s, 1.0 / lp));
          }
      }
    }, 1);
  };
}

Kernel buildGlobalPool(const std::string& op, Tensor* x, Tensor* y) {
  const int64_t NC = x->shape[0] * x->shape[1], S = int64_t(x->numel()) / std::max<int64_t>(1, NC);
  const bool mx = op == "GlobalMaxPool";
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    parallelFor(NC, [&](int64_t a, int64_t e) {
      for (int64_t k = a; k < e; ++k) {
        double s = 0;
        float m = -std::numeric_limits<float>::infinity();
        for (int64_t q = 0; q < S; ++q) {
          s += X[k * S + q];
          m = std::max(m, X[k * S + q]);
        }
        Y[k] = mx ? m : float(s / double(S));
      }
    }, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, S)));
  };
}

Kernel buildConcat(const Value& n, const std::vector<Tensor*>& in, Tensor* y) {
  const int64_t axis = n["axis"].asInt();
  int64_t outer = 1;
  for (int64_t d = 0; d < axis; ++d) outer *= y->shape[size_t(d)];
  std::vector<int64_t> blk;
  for (Tensor* t : in) blk.push_back(outer ? int64_t(t->numel()) / std::max<int64_t>(1, outer) : 0);
  int64_t oblk = std::accumulate(blk.begin(), blk.end(), int64_t(0));
  if (outer * oblk > int64_t(y->numel())) {
    // A part with more outer rows than the output gives its leading ones (cpu_check.cc: leading()).
    oblk = 0;
    for (size_t k = 0; k < in.size(); ++k) {
      blk[k] = 1;
      for (size_t d = size_t(axis); d < in[k]->shape.size(); ++d) blk[k] *= in[k]->shape[d];
      oblk += blk[k];
    }
  }
  return [=] {
    float* Y = y->ptr();
    // Outer rows on all cores; a short block (NeuFlow's coordinates: one
    // value each, 248K rows) copied by a loop rather than a call per row.
    parallelFor(outer, [&](int64_t a, int64_t e) {
      int64_t at = 0;
      for (size_t k = 0; k < in.size(); ++k) {
        const float* X = in[k]->ptr();
        const int64_t b = blk[k];
        if (b < 16) {
          for (int64_t o = a; o < e; ++o)
            for (int64_t j = 0; j < b; ++j) Y[o * oblk + at + j] = X[o * b + j];
        } else {
          for (int64_t o = a; o < e; ++o) std::memcpy(Y + o * oblk + at, X + o * b, size_t(b) * sizeof(float));
        }
        at += b;
      }
    }, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, oblk)));
  };
}

Kernel buildSplit(const Value& n, Tensor* x, const std::vector<Tensor*>& out) {
  const int64_t axis = n["axis"].asInt();
  int64_t outer = 1;
  for (int64_t d = 0; d < axis; ++d) outer *= x->shape[size_t(d)];
  const int64_t iblk = int64_t(x->numel()) / std::max<int64_t>(1, outer);
  return [=] {
    const float* X = x->ptr();
    parallelFor(outer, [&](int64_t a, int64_t e) {
      int64_t at = 0;
      for (Tensor* t : out) {
        if (!t) continue;
        const int64_t b = int64_t(t->numel()) / std::max<int64_t>(1, outer);
        float* Y = t->ptr();
        if (b < 16) {
          for (int64_t o = a; o < e; ++o)
            for (int64_t j = 0; j < b; ++j) Y[o * b + j] = X[o * iblk + at + j];
        } else {
          for (int64_t o = a; o < e; ++o) std::memcpy(Y + o * b, X + o * iblk + at, size_t(b) * sizeof(float));
        }
        at += b;
      }
    }, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, iblk)));
  };
}

/// Copies with an affine input index per output axis: in = base +
/// sum(idx[d] * st[d]).
Kernel strided(Tensor* x, Tensor* y, int64_t base, const Shape& st) {
  const Shape out = y->shape;
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const int64_t inner = out.empty() ? 1 : out.back(), rows = numel(out) / std::max<int64_t>(1, inner);
    parallelFor(rows, [&](int64_t a, int64_t e) {
      forEachBroadcastRows<1>(out, {st}, a, e, [&](int64_t dst, const std::array<int64_t, 1>& off, int64_t m,
                                                  const std::array<int64_t, 1>& is) {
        const float* p = X + base + off[0];
        if (is[0] == 1) std::memcpy(Y + dst, p, size_t(m) * sizeof(float));
        else
          for (int64_t j = 0; j < m; ++j) Y[dst + j] = p[j * is[0]];
      });
    }, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, inner)));
  };
}

Kernel buildSlice(const Value& n, Tensor* x, Tensor* y) {
  const auto starts = n["starts"].ints(), steps = n["steps"].ints();
  const Shape ist = stridesOf(x->shape);
  Shape st(ist.size());
  int64_t base = 0;
  for (size_t d = 0; d < ist.size(); ++d) {
    base += starts[d] * ist[d];
    st[d] = y->shape[d] > 1 ? steps[d] * ist[d] : 0;  // (one element: its step may be anything)
  }
  return strided(x, y, base, st);
}

Kernel buildTranspose(const Value& n, Tensor* x, Tensor* y) {
  const auto perm = n["perm"].ints();
  const Shape ist = stridesOf(x->shape);
  Shape st(perm.size());
  for (size_t d = 0; d < perm.size(); ++d) st[d] = ist[size_t(perm[d])];
  BlockedTranspose t;
  if (t.init(y->shape, st))
    return [=] {
      const float* X = x->ptr();
      float* Y = y->ptr();
      parallelFor(t.units(), [&](int64_t a, int64_t e) { t.run(X, Y, a, e); },
                  std::max<int64_t>(1, 8192 / t.unitElements()));
    };
  // Fast path: swap two adjacent axes while keeping the trailing axis(es) contiguous,
  // e.g. [outer..., A, B, D...] -> [outer..., B, A, D...] (attention head transposes).
  const size_t r = perm.size();
  if (r >= 3 && perm[r - 1] == int64_t(r - 1)) {
    size_t swap_at = r;
    bool ok = true;
    for (size_t d = 0; d + 1 < r; ++d) {
      if (perm[d] == int64_t(d)) continue;
      if (swap_at == r && d + 2 < r && perm[d] == int64_t(d + 1) && perm[d + 1] == int64_t(d)) {
        swap_at = d;
        ++d;
      } else {
        ok = false;
        break;
      }
    }
    if (ok && swap_at < r) {
      int64_t outer = 1, D = 1;
      for (size_t d = 0; d < swap_at; ++d) outer *= x->shape[d];
      const int64_t A = x->shape[swap_at], B = x->shape[swap_at + 1];
      for (size_t d = swap_at + 2; d < r; ++d) D *= x->shape[d];
      if (A > 1 && B > 1 && D >= 8) {
        return [=] {
          const float* X = x->ptr();
          float* Y = y->ptr();
          if (outer == 1) {
            parallelFor(B, [&](int64_t b0, int64_t b1) {
              cpu_opt::transposeSwap2DBlocks(X, Y, A, B, D, b0, b1);
            }, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, A * D)));
          } else {
            const int64_t stride = A * B * D;
            parallelFor(outer, [&](int64_t o0, int64_t o1) {
              for (int64_t o = o0; o < o1; ++o)
                cpu_opt::transposeSwap2DBlocks(X + o * stride, Y + o * stride, A, B, D, 0, B);
            }, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, stride)));
          }
        };
      }
    }
  }
  return strided(x, y, 0, st);
}

Kernel buildExpand(Tensor* x, Tensor* y) { return strided(x, y, 0, bcastStrides(x->shape, y->shape)); }

Kernel buildTile(Tensor* x, Tensor* y) {
  const Shape in = x->shape, out = y->shape, ist = stridesOf(in);
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const size_t r = out.size();
    std::vector<int64_t> idx(r, 0);
    const size_t total = y->numel();
    for (size_t q = 0; q < total; ++q) {
      int64_t off = 0;
      for (size_t d = 0; d < r; ++d) off += (idx[d] % in[d]) * ist[d];
      Y[q] = X[off];
      for (int d = int(r) - 1; d >= 0; --d) {
        if (++idx[size_t(d)] < out[size_t(d)]) break;
        idx[size_t(d)] = 0;
      }
    }
  };
}

Kernel buildGather(const Value& n, Tensor* x, Tensor* ind, Tensor* y) {
  const int64_t axis = n["axis"].asInt();
  int64_t outer = 1, inner = 1;
  for (int64_t d = 0; d < int64_t(x->shape.size()); ++d) {
    if (d < axis) outer *= x->shape[size_t(d)];
    if (d > axis) inner *= x->shape[size_t(d)];
  }
  const int64_t dim = x->shape[size_t(axis)];
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const size_t ni = ind->numel();
    for (int64_t o = 0; o < outer; ++o)
      for (size_t k = 0; k < ni; ++k) {
        int64_t i = int64_t(ind->ptr()[k]);
        if (i < 0) i += dim;
        if (i < 0 || i >= dim) fail("Gather: index out of range");
        std::memcpy(Y + (o * int64_t(ni) + int64_t(k)) * inner, X + (o * dim + i) * inner, size_t(inner) * sizeof(float));
      }
  };
}

Kernel buildGatherElements(const Value& n, Tensor* x, Tensor* ind, Tensor* y) {
  const int64_t axis = n["axis"].asInt();
  const Shape ist = stridesOf(x->shape), ost = stridesOf(y->shape);
  const int64_t dim = x->shape[size_t(axis)];
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const size_t total = y->numel(), r = ost.size();
    for (size_t q = 0; q < total; ++q) {
      int64_t rem = int64_t(q), off = 0;
      for (size_t d = 0; d < r; ++d) {
        const int64_t i = rem / ost[d];
        rem %= ost[d];
        if (int64_t(d) == axis) {
          int64_t v = int64_t(ind->ptr()[q]);
          if (v < 0) v += dim;
          if (v < 0 || v >= dim) fail("GatherElements: index out of range");
          off += v * ist[d];
        } else {
          off += i * ist[d];
        }
      }
      Y[q] = X[off];
    }
  };
}

Kernel buildPad(const Value& n, Tensor* x, Tensor* y) {
  const auto pads = n["pads"].ints();
  const std::string mode = n["mode"].asStr();
  const float val = float(n["value"].asFloat());
  const Shape in = x->shape, out = y->shape, ist = stridesOf(in);
  const size_t r = in.size();
  // Where each output index of an axis reads, in elements of the input; -1: outside (constant).
  std::vector<std::vector<int64_t>> from(r);
  for (size_t d = 0; d < r; ++d)
    for (int64_t o = 0; o < out[d]; ++o) {
      int64_t i = o - pads[d];
      const int64_t D = in[d];
      if (i < 0 || i >= D) {
        if (mode == "constant") {
          from[d].push_back(-1);
          continue;
        }
        if (mode == "edge") i = std::min(std::max<int64_t>(i, 0), D - 1);
        else if (mode == "reflect") {
          if (D == 1) i = 0;
          else {
            const int64_t per = 2 * (D - 1);
            i = ((i % per) + per) % per;
            if (i >= D) i = per - i;
          }
        } else {  // wrap: what a negative pad cuts off is not repeated
          const int64_t lo = std::min(D - 1, std::max<int64_t>(0, -pads[d])), hi = std::min(D, out[d] - pads[d]);
          const int64_t kept = std::max<int64_t>(1, hi - lo);
          i = lo + (((i - lo) % kept) + kept) % kept;
        }
      }
      from[d].push_back(i * ist[d]);
    }
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    if (r == 0) {
      Y[0] = X[0];
      return;
    }
    const int64_t inner = out[r - 1], rows = int64_t(y->numel()) / std::max<int64_t>(1, inner);
    // (the last axis: ends worked out one by one about the input's own run)
    const int64_t lo = std::min(inner, std::max<int64_t>(0, pads[r - 1])), hi = std::max(lo, std::min(inner, pads[r - 1] + in[r - 1]));
    parallelFor(rows, [&](int64_t a, int64_t e) {
      for (int64_t row = a; row < e; ++row) {
        float* o = Y + row * inner;
        int64_t off = 0, rem = row;
        bool outside = false;
        for (size_t d = r - 1; d-- > 0;) {
          const int64_t f = from[d][size_t(rem % out[d])];
          rem /= out[d];
          outside = outside || f < 0;
          off += f;
        }
        if (outside) {
          std::fill(o, o + inner, val);
          continue;
        }
        const auto end = [&](int64_t k) {
          const int64_t f = from[r - 1][size_t(k)];
          return f < 0 ? val : X[off + f];
        };
        for (int64_t k = 0; k < lo; ++k) o[k] = end(k);
        if (hi > lo) std::memcpy(o + lo, X + off + (lo - pads[r - 1]), size_t(hi - lo) * sizeof(float));
        for (int64_t k = hi; k < inner; ++k) o[k] = end(k);
      }
    }, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, inner)));
  };
}

/// Resize coordinate transform: output coordinate -> input coordinate.
float srcCoord(const std::string& ctm, float xo, float scale, int64_t len_in, int64_t len_out) {
  if (ctm == "half_pixel") return (xo + 0.5f) / scale - 0.5f;
  if (ctm == "pytorch_half_pixel") return len_out > 1 ? (xo + 0.5f) / scale - 0.5f : 0.f;
  if (ctm == "align_corners") return len_out == 1 ? 0.f : xo * float(len_in - 1) / float(len_out - 1);
  if (ctm == "asymmetric") return xo / scale;
  if (ctm == "tf_half_pixel_for_nn") return (xo + 0.5f) / scale;
  if (ctm == "half_pixel_symmetric") {
    const float adj = float(len_out) / (scale * float(len_in));
    const float center = float(len_in) / 2.f;
    const float off = center * (1.f - adj);
    return off + (xo + 0.5f) / scale - 0.5f;
  }
  fail("Resize: coordinate_transformation_mode " + ctm);
}

struct Taps {
  std::vector<int64_t> idx;  // per output position: n taps
  std::vector<float> w;
  int n = 1;
};

Taps resizeTaps(const std::string& mode, const std::string& ctm, const std::string& nearest, float cubic_a,
                bool exclude, float scale, int64_t in, int64_t out) {
  Taps t;
  t.n = mode == "nearest" ? 1 : mode == "linear" ? 2 : 4;
  for (int64_t o = 0; o < out; ++o) {
    const float x = srcCoord(ctm, float(o), scale, in, out);
    if (mode == "nearest") {
      float r;
      if (nearest == "floor") r = std::floor(x);
      else if (nearest == "ceil") r = std::ceil(x);
      else if (nearest == "round_prefer_ceil") r = std::floor(x + 0.5f);
      else r = (x - std::floor(x) == 0.5f) ? std::floor(x) : std::round(x);  // round_prefer_floor
      t.idx.push_back(std::min<int64_t>(std::max<int64_t>(int64_t(r), 0), in - 1));
      t.w.push_back(1.f);
    } else if (mode == "linear") {
      const float xc = std::min(std::max(x, 0.f), float(in - 1));
      const int64_t x0 = std::min<int64_t>(std::max<int64_t>(int64_t(std::floor(xc)), 0), in - 1);
      const int64_t x1 = std::min(x0 + 1, in - 1);
      const float f = xc - float(x0);
      t.idx.push_back(x0);
      t.idx.push_back(x1);
      t.w.push_back(1.f - f);
      t.w.push_back(f);
    } else {  // cubic
      const int64_t x0 = int64_t(std::floor(x));
      const float f = x - float(x0);
      auto coef = [cubic_a](float d) {
        d = std::fabs(d);
        if (d <= 1) return ((cubic_a + 2) * d - (cubic_a + 3)) * d * d + 1;
        if (d < 2) return ((cubic_a * d - 5 * cubic_a) * d + 8 * cubic_a) * d - 4 * cubic_a;
        return 0.f;
      };
      float ws[4], sum = 0;
      int64_t is[4];
      for (int k = 0; k < 4; ++k) {
        const int64_t i = x0 - 1 + k;
        ws[k] = coef(float(k - 1) - f);
        if (exclude && (i < 0 || i >= in)) ws[k] = 0;
        is[k] = std::min<int64_t>(std::max<int64_t>(i, 0), in - 1);
        sum += ws[k];
      }
      for (int k = 0; k < 4; ++k) {
        t.idx.push_back(is[k]);
        t.w.push_back(exclude && sum != 0 ? ws[k] / sum : ws[k]);
      }
    }
  }
  return t;
}

Kernel buildResize(const Value& n, Tensor* x, Tensor* y) {
  const auto scales = n["scales"].floats();
  const Shape in = x->shape, out = y->shape;
  const size_t r = in.size();
  // Only the last two axes may scale.
  for (size_t d = 0; d + 2 < r; ++d)
    if (in[d] != out[d]) fail("Resize: only the last two axes may change size");
  const std::string mode = n["mode"].asStr(), ctm = n["ctm"].asStr(), nearest = n["nearest"].asStr();
  const float a = float(n["cubic_a"].asFloat());
  const bool excl = n["exclude_outside"].asInt() != 0;
  const int64_t H = r >= 2 ? in[r - 2] : 1, W = in[r - 1], OH = r >= 2 ? out[r - 2] : 1, OW = out[r - 1];
  const Taps ty = resizeTaps(mode, ctm, nearest, a, excl, r >= 2 ? scales[r - 2] : 1.f, H, OH);
  const Taps tx = resizeTaps(mode, ctm, nearest, a, excl, scales[r - 1], W, OW);
  const int64_t planes = int64_t(x->numel()) / std::max<int64_t>(1, H * W);
  bool one_tap = ty.n == 1 && tx.n == 1;
  for (size_t k = 0; one_tap && k < ty.w.size(); ++k) one_tap = ty.w[k] == 1.f;
  for (size_t k = 0; one_tap && k < tx.w.size(); ++k) one_tap = tx.w[k] == 1.f;
  if (!one_tap) {
    // Separable: every input row interpolated along x once (H x OW per
    // plane), then each output row from its taps of those; both passes by
    // rows on all cores (PP-LiteSeg's x8 of 19 planes, 12 -> 1.5 ms).
    auto tmp = std::make_shared<std::vector<float>>(size_t(planes * H * OW));
    return [=] {
      const float* X = x->ptr();
      float* Y = y->ptr();
      float* T = tmp->data();
      parallelFor(planes * H, [&](int64_t bb, int64_t ee) {
        for (int64_t r = bb; r < ee; ++r) {
          const float* row = X + r * W;
          float* t = T + r * OW;
          for (int64_t ox = 0; ox < OW; ++ox) {
            float s = 0;
            for (int j = 0; j < tx.n; ++j) s += row[tx.idx[size_t(ox * tx.n + j)]] * tx.w[size_t(ox * tx.n + j)];
            t[ox] = s;
          }
        }
      }, 4);
      parallelFor(planes * OH, [&](int64_t bb, int64_t ee) {
        for (int64_t r = bb; r < ee; ++r) {
          const int64_t p = r / OH, oy = r % OH;
          float* q = Y + r * OW;
          const float* tp = T + p * H * OW;
          for (int64_t ox = 0; ox < OW; ++ox) q[ox] = 0.f;
          for (int i = 0; i < ty.n; ++i) {
            const float wy = ty.w[size_t(oy * ty.n + i)];
            const float* t = tp + ty.idx[size_t(oy * ty.n + i)] * OW;
            for (int64_t ox = 0; ox < OW; ++ox) q[ox] += t[ox] * wy;
          }
        }
      }, 4);
    };
  }
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    parallelFor(planes, [&](int64_t bb, int64_t ee) {
      for (int64_t p = bb; p < ee; ++p) {
        const float* xp = X + p * H * W;
        float* yp = Y + p * OH * OW;
        for (int64_t oy = 0; oy < OH; ++oy) {
          float* q = yp + oy * OW;
          if (one_tap) {  // nearest: a gather of one row
            const float* row = xp + ty.idx[size_t(oy)] * W;
            if (oy > 0 && ty.idx[size_t(oy)] == ty.idx[size_t(oy - 1)]) {
              std::memcpy(q, q - OW, size_t(OW) * sizeof(float));
              continue;
            }
            for (int64_t ox = 0; ox < OW; ++ox) q[ox] = row[tx.idx[size_t(ox)]];
            continue;
          }
          for (int64_t ox = 0; ox < OW; ++ox) {
            float s = 0;
            for (int i = 0; i < ty.n; ++i) {
              const float* row = xp + ty.idx[size_t(oy * ty.n + i)] * W;
              float t = 0;
              for (int j = 0; j < tx.n; ++j) t += row[tx.idx[size_t(ox * tx.n + j)]] * tx.w[size_t(ox * tx.n + j)];
              s += t * ty.w[size_t(oy * ty.n + i)];
            }
            q[ox] = s;
          }
        }
      }
    }, 1);
  };
}

Kernel buildDepthSpace(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  const int64_t b = n["blocksize"].asInt();
  const bool crd = n.getStr("mode", "DCR") == "CRD";
  const bool d2s = op == "DepthToSpace";
  const Shape in = x->shape, out = y->shape;
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    if (d2s) {
      const int64_t N = in[0], C = in[1], H = in[2], W = in[3], Co = C / (b * b);
      for (int64_t nn = 0; nn < N; ++nn)
        for (int64_t c = 0; c < Co; ++c)
          for (int64_t yy = 0; yy < H * b; ++yy)
            for (int64_t xx = 0; xx < W * b; ++xx) {
              const int64_t i = yy % b, j = xx % b;
              const int64_t ci = crd ? c * b * b + i * b + j : (i * b + j) * Co + c;
              Y[((nn * Co + c) * H * b + yy) * W * b + xx] = X[((nn * C + ci) * H + yy / b) * W + xx / b];
            }
    } else {
      const int64_t N = in[0], C = in[1], H = in[2], W = in[3];
      for (int64_t nn = 0; nn < N; ++nn)
        for (int64_t c = 0; c < C; ++c)
          for (int64_t yy = 0; yy < H; ++yy)
            for (int64_t xx = 0; xx < W; ++xx) {
              const int64_t i = yy % b, j = xx % b;
              const int64_t co = crd ? c * b * b + i * b + j : (i * b + j) * C + c;
              Y[((nn * C * b * b + co) * (H / b) + yy / b) * (W / b) + xx / b] = X[((nn * C + c) * H + yy) * W + xx];
            }
    }
  };
}

Kernel buildCumSum(const Value& n, Tensor* x, Tensor* y) {
  int64_t outer, len, inner;
  around(x->shape, n["axis"].asInt(), false, outer, len, inner);
  const bool ex = n["exclusive"].asInt() != 0, rev = n["reverse"].asInt() != 0;
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t i = 0; i < inner; ++i) {
        double s = 0;
        for (int64_t q = 0; q < len; ++q) {
          const int64_t k = rev ? len - 1 - q : q;
          const int64_t at = (o * len + k) * inner + i;
          if (ex) {
            Y[at] = float(s);
            s += X[at];
          } else {
            s += X[at];
            Y[at] = float(s);
          }
        }
      }
  };
}

Kernel buildTrilu(const Value& n, Tensor* x, Tensor* y) {
  const bool upper = n["upper"].asInt() != 0;
  const int64_t k = n["k"].asInt();
  const int64_t R = x->shape[x->shape.size() - 2], C = x->shape.back();
  const int64_t mats = int64_t(x->numel()) / std::max<int64_t>(1, R * C);
  return [=] {
    for (int64_t m = 0; m < mats; ++m)
      for (int64_t i = 0; i < R; ++i)
        for (int64_t j = 0; j < C; ++j) {
          const bool keep = upper ? j - i >= k : j - i <= k;
          y->ptr()[size_t((m * R + i) * C + j)] = keep ? x->ptr()[size_t((m * R + i) * C + j)] : 0.f;
        }
  };
}

Kernel buildGridSample(const Value& n, Tensor* x, Tensor* grid, Tensor* y) {
  const std::string mode = n["mode"].asStr(), pad = n["padding"].asStr();
  const bool ac = n["align_corners"].asInt() != 0;
  if (x->shape.size() != 4) fail("GridSample: 4-D only");
  const int64_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
  const int64_t OH = y->shape[2], OW = y->shape[3];
  const bool nearest = mode == "nearest";
  if (!nearest && mode != "bilinear" && mode != "linear") fail("GridSample: mode " + mode);
  return [=] {
    const float* X = x->ptr();
    const float* G = grid->ptr();
    float* Y = y->ptr();
    auto unnorm = [ac](float v, int64_t len) {
      return ac ? (v + 1.f) / 2.f * float(len - 1) : ((v + 1.f) * float(len) - 1.f) / 2.f;
    };
    auto reflect = [](float v, float lo, float hi) {
      const float span = hi - lo;
      if (span <= 0) return lo;
      float d = std::fabs(v - lo);
      const float flips = std::floor(d / span);
      d -= flips * span;
      return (int64_t(flips) % 2 == 0) ? lo + d : hi - d;
    };
    parallelFor(N * OH, [&](int64_t bb, int64_t ee) {
      for (int64_t q = bb; q < ee; ++q) {
        const int64_t nn = q / OH, oy = q % OH;
        for (int64_t ox = 0; ox < OW; ++ox) {
          const float* gp = G + ((nn * OH + oy) * OW + ox) * 2;
          float fx = unnorm(gp[0], W), fy = unnorm(gp[1], H);
          if (pad == "border") {
            fx = std::min(std::max(fx, 0.f), float(W - 1));
            fy = std::min(std::max(fy, 0.f), float(H - 1));
          } else if (pad == "reflection") {
            fx = ac ? reflect(fx, 0.f, float(W - 1)) : reflect(fx, -0.5f, float(W) - 0.5f);
            fy = ac ? reflect(fy, 0.f, float(H - 1)) : reflect(fy, -0.5f, float(H) - 0.5f);
            fx = std::min(std::max(fx, 0.f), float(W - 1));
            fy = std::min(std::max(fy, 0.f), float(H - 1));
          }
          const int64_t HW = H * W, ostride = OH * OW;
          if (nearest) {
            const int64_t ix = int64_t(std::nearbyint(fx)), iy = int64_t(std::nearbyint(fy));
            const bool ok = iy >= 0 && iy < H && ix >= 0 && ix < W;
            const float* xp = X + nn * C * HW + (ok ? iy * W + ix : 0);
            float* yp = Y + (nn * C * OH + oy) * OW + ox;
            for (int64_t c = 0; c < C; ++c, xp += HW, yp += ostride) *yp = ok ? *xp : 0.f;
            continue;
          }
          const int64_t x0 = int64_t(std::floor(fx)), y0 = int64_t(std::floor(fy));
          const float ax = fx - float(x0), ay = fy - float(y0);
          const float ux = 1 - ax, uy = 1 - ay;
          const bool inX0 = x0 >= 0 && x0 < W, inX1 = x0 + 1 >= 0 && x0 + 1 < W;
          const bool inY0 = y0 >= 0 && y0 < H, inY1 = y0 + 1 >= 0 && y0 + 1 < H;
          float* yp = Y + (nn * C * OH + oy) * OW + ox;
          if (inX0 && inX1 && inY0 && inY1) {
            // Interior: the offsets and the four weights are the same for
            // every channel, so hoist them out of the channel loop. The sum
            // keeps the reference expression's order (to the rounding a
            // fused multiply-add can make).
            const int64_t at = y0 * W + x0;
            const float* xp = X + nn * C * HW + at;
            for (int64_t c = 0; c < C; ++c, xp += HW, yp += ostride) {
              *yp = *xp * ux * uy + xp[1] * ax * uy + xp[W] * ux * ay + xp[W + 1] * ax * ay;
            }
            continue;
          }
          const float* xp = X + nn * C * HW;
          for (int64_t c = 0; c < C; ++c, xp += HW, yp += ostride) {
            auto at = [&](int64_t yy, int64_t xx, bool in) {
              return in ? xp[yy * W + xx] : 0.f;
            };
            *yp = at(y0, x0, inY0 && inX0) * ux * uy + at(y0, x0 + 1, inY0 && inX1) * ax * uy +
                  at(y0 + 1, x0, inY1 && inX0) * ux * ay + at(y0 + 1, x0 + 1, inY1 && inX1) * ax * ay;
          }
        }
      }
    }, 1);
  };
}

enum class Act { Sigmoid, Tanh, Relu };

Act rnnAct(const std::string& a) {
  if (a == "Sigmoid") return Act::Sigmoid;
  if (a == "Tanh") return Act::Tanh;
  if (a == "Relu") return Act::Relu;
  fail("RNN activation " + a);
}

inline float actf(Act a, float v) {
  if (a == Act::Sigmoid) return sigmoidf(v);
  if (a == Act::Tanh) return std::tanh(v);
  return v > 0 ? v : 0.f;
}

inline float dotf(const float* __restrict a, const float* __restrict b, int64_t n) {
  int64_t k = 0;
  float acc = 0;
#if defined(__aarch64__)
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f), s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
  for (; k + 16 <= n; k += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
    s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8), vld1q_f32(b + k + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
  }
  for (; k + 4 <= n; k += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
  acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
  for (; k < n; ++k) acc += a[k] * b[k];
  return acc;
}

/// LSTM / GRU / RNN, as the standard defines them (layout 0: [steps, batch,
/// features]). The input's part of every gate at every step is one matrix
/// product a direction (its weights transposed here, at load); the steps then
/// only add the recurrence. sequence_lens, when given, is each sequence's
/// length from its start: a reverse direction starts at its last step, and
/// Y is zero past it (as ONNX Runtime and torch's packed sequences have it).
Kernel buildRnn(const std::string& op, const Value& n, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out) {
  const int64_t Hs = n["hidden"].asInt();
  const std::string dir = n["direction"].asStr();
  const bool lbr = n.getInt("linear_before_reset", 0) != 0;
  if (n.getInt("layout", 0) != 0) fail(op + ": layout 1");
  std::vector<std::string> names;
  for (const Value& v : n["activations"].list) names.push_back(v.asStr());
  const int ndir = dir == "bidirectional" ? 2 : 1;
  const bool lstm = op == "LSTM", gru = op == "GRU";
  const int gates = lstm ? 4 : gru ? 3 : 1;
  const int per = lstm ? 3 : gru ? 2 : 1;  // activations a direction
  if (names.empty())
    for (int d = 0; d < ndir; ++d) {
      if (lstm) names.insert(names.end(), {"Sigmoid", "Tanh", "Tanh"});
      else if (gru) names.insert(names.end(), {"Sigmoid", "Tanh"});
      else names.push_back("Tanh");
    }
  if (int(names.size()) != ndir * per) fail(op + ": activations");
  std::vector<Act> acts;
  for (const std::string& a : names) acts.push_back(rnnAct(a));
  Tensor *X = in[0], *Wt = in[1], *R = in[2];
  Tensor* B = in.size() > 3 ? in[3] : nullptr;
  Tensor* L = in.size() > 4 ? in[4] : nullptr;
  Tensor* h0 = in.size() > 5 ? in[5] : nullptr;
  Tensor* c0 = in.size() > 6 ? in[6] : nullptr;
  Tensor* peep = lstm && in.size() > 7 ? in[7] : nullptr;  // [directions, 3 Hs]: i, o, f
  Tensor* Y = out.size() > 0 ? out[0] : nullptr;
  Tensor* Yh = out.size() > 1 ? out[1] : nullptr;
  Tensor* Yc = out.size() > 2 ? out[2] : nullptr;
  const int64_t T = X->shape[0], Bn = X->shape[1], I = X->shape[2], GH = gates * Hs;
  auto wt = std::make_shared<std::vector<float>>(size_t(ndir * I * GH));
  {
    const float* w = Wt->ptr();
    float* o = wt->data();
    for (int64_t d = 0; d < ndir; ++d)
      for (int64_t q = 0; q < GH; ++q)
        for (int64_t i = 0; i < I; ++i) o[(d * I + i) * GH + q] = w[(d * GH + q) * I + i];
  }
  return [=] {
    const size_t hs = static_cast<size_t>(Hs);
    const float* lens = L ? L->ptr() : nullptr;
    // (the input's part only for the steps some sequence reaches)
    int64_t Tmax = lens ? 0 : T;
    for (int64_t b = 0; lens && b < Bn; ++b)
      Tmax = std::max<int64_t>(Tmax, std::max<int64_t>(0, std::min<int64_t>(T, int64_t(std::lround(lens[b])))));
    std::vector<float> gxs(static_cast<size_t>(ndir * std::max<int64_t>(Tmax, 1) * Bn * GH));
    const size_t per_dir = static_cast<size_t>(std::max<int64_t>(Tmax, 1) * Bn * GH);
    for (int d = 0; d < ndir; ++d) {
      float* gx = gxs.data() + d * per_dir;
      sgemm(Tmax * Bn, GH, I, X->ptr(), I, wt->data() + d * I * GH, GH, gx, GH, false);
      const float* wb = B ? B->ptr() + d * 2 * GH : nullptr;
      if (wb)
        for (int64_t row = 0; row < Tmax * Bn; ++row)
          for (int64_t q = 0; q < GH; ++q) gx[row * GH + q] += wb[q];
    }
    // The steps: both directions at once on two threads (each its rows
    // alone), or one direction's rows over the threads.
    const bool two = ndir == 2;
    auto direction = [&](int d) {
      const bool rev = dir == "reverse" || d == 1;
      const float* gx = gxs.data() + d * per_dir;
      const float* r = R->ptr() + d * GH * Hs;
      const float* wb = B ? B->ptr() + d * 2 * GH : nullptr;
      const float* rb = wb ? wb + GH : nullptr;
      const float* pp = peep ? peep->ptr() + d * 3 * Hs : nullptr;
      const Act* A = &acts[size_t(d * per)];
      std::vector<float> h(hs), c(hs), rg(static_cast<size_t>(GH)), rh(hs);
      // The recurrence's rows q0..q1 against v (h, or r . h for GRU's third gate), its bias added.
      auto recur = [&](int64_t q0, int64_t q1, const float* v) {
        auto rows = [&](int64_t a, int64_t e) {
          for (int64_t q = a; q < e; ++q) rg[size_t(q)] = dotf(r + q * Hs, v, Hs) + (rb ? rb[q] : 0.f);
        };
        if (!two && (q1 - q0) * Hs >= (1 << 16)) parallelFor(q1 - q0, [&](int64_t a, int64_t e) { rows(q0 + a, q0 + e); }, 64);
        else rows(q0, q1);
      };
      for (int64_t b = 0; b < Bn; ++b) {
        int64_t len = T;
        if (lens) len = std::max<int64_t>(0, std::min<int64_t>(T, int64_t(std::lround(lens[b]))));
        for (int64_t k = 0; k < Hs; ++k) {
          h[size_t(k)] = h0 ? h0->ptr()[size_t((d * Bn + b) * Hs + k)] : 0.f;
          c[size_t(k)] = c0 ? c0->ptr()[size_t((d * Bn + b) * Hs + k)] : 0.f;
        }
        for (int64_t s = 0; s < len; ++s) {
          const int64_t t = rev ? len - 1 - s : s;
          const float* gt = &gx[size_t((t * Bn + b) * GH)];
          if (lstm) {  // gate order i, o, f, c
            recur(0, GH, h.data());
            for (int64_t i = 0; i < Hs; ++i) {
              float& cv = c[size_t(i)];
              const float it = actf(A[0], gt[i] + rg[size_t(i)] + (pp ? pp[i] * cv : 0.f));
              const float ft = actf(A[0], gt[2 * Hs + i] + rg[size_t(2 * Hs + i)] + (pp ? pp[2 * Hs + i] * cv : 0.f));
              const float ct = actf(A[1], gt[3 * Hs + i] + rg[size_t(3 * Hs + i)]);
              cv = ft * cv + it * ct;
              const float ot = actf(A[0], gt[Hs + i] + rg[size_t(Hs + i)] + (pp ? pp[Hs + i] * cv : 0.f));
              h[size_t(i)] = ot * actf(A[2], cv);
            }
          } else if (gru) {  // z, r, h
            if (lbr) {
              recur(0, GH, h.data());
            } else {
              recur(0, 2 * Hs, h.data());
              for (int64_t i = 0; i < Hs; ++i) rh[size_t(i)] = actf(A[0], gt[Hs + i] + rg[size_t(Hs + i)]) * h[size_t(i)];
              recur(2 * Hs, GH, rh.data());
            }
            for (int64_t i = 0; i < Hs; ++i) {
              const float zt = actf(A[0], gt[i] + rg[size_t(i)]);
              const float ht = lbr ? actf(A[1], gt[2 * Hs + i] + actf(A[0], gt[Hs + i] + rg[size_t(Hs + i)]) * rg[size_t(2 * Hs + i)])
                                   : actf(A[1], gt[2 * Hs + i] + rg[size_t(2 * Hs + i)]);
              h[size_t(i)] = (1 - zt) * ht + zt * h[size_t(i)];
            }
          } else {
            recur(0, GH, h.data());
            for (int64_t i = 0; i < Hs; ++i) h[size_t(i)] = actf(A[0], gt[i] + rg[size_t(i)]);
          }
          if (Y) std::memcpy(Y->ptr() + ((t * ndir + d) * Bn + b) * Hs, h.data(), size_t(Hs) * sizeof(float));
        }
        if (Y)
          for (int64_t t = len; t < T; ++t) std::memset(Y->ptr() + ((t * ndir + d) * Bn + b) * Hs, 0, size_t(Hs) * sizeof(float));
        if (Yh) std::memcpy(Yh->ptr() + (d * Bn + b) * Hs, h.data(), size_t(Hs) * sizeof(float));
        if (Yc && lstm) std::memcpy(Yc->ptr() + (d * Bn + b) * Hs, c.data(), size_t(Hs) * sizeof(float));
      }
    };
    if (two) parallelFor(2, [&](int64_t a, int64_t e) { for (int64_t d = a; d < e; ++d) direction(int(d)); }, 1);
    else direction(0);
  };
}

/// QuantizeLinear / DequantizeLinear: the scale and zero point as the standard
/// spreads them (one, one per index of an axis, or one per block of it).
Kernel buildQuant(const std::string& op, const Value& n, Tensor* x, Tensor* sc, Tensor* zp, Tensor* y) {
  const int64_t rank = int64_t(x->shape.size()), axis = n.getInt("axis", 1), block = n.getInt("block", 0);
  const float lo = float(n.getFloat("lo", 0)), hi = float(n.getFloat("hi", 255));
  const bool q = op == "QuantizeLinear";
  int64_t inner = 1, len = 1;
  const bool one = sc->numel() == 1;
  if (!one) {
    if (axis < 0 || axis >= rank) fail(op + ": axis");
    len = x->shape[size_t(axis)];
    for (int64_t k = axis + 1; k < rank; ++k) inner *= x->shape[size_t(k)];
  }
  const int64_t sinner = block ? inner : 1, sl = one ? 1 : block ? sc->shape[size_t(axis)] : len;
  if (!one && !block && int64_t(sc->numel()) != len) fail(op + ": one scale per index of the axis");
  return [=] {
    const float *X = x->ptr(), *S = sc->ptr(), *Z = zp ? zp->ptr() : nullptr;
    float* Y = y->ptr();
    parallelFor(int64_t(x->numel()), [&](int64_t a, int64_t e) {
      for (int64_t k = a; k < e; ++k) {
        int64_t at = 0;
        if (!one) {
          const int64_t i = (k / inner) % len, o = k / (inner * len);
          at = block ? (o * sl + i / block) * sinner + k % inner : i;
        }
        const float z = Z ? Z[at] : 0.f;
        Y[k] = q ? std::min(hi, std::max(lo, std::nearbyint(X[k] / S[at]) + z)) : (X[k] - z) * S[at];
      }
    }, 16384);
  };
}

Kernel buildPreprocess(const Value& n, Tensor* x, Tensor* y) {
  const auto mean = n["mean"].floats(), stdv = n["std"].floats();
  const int64_t N = x->shape[0], H = x->shape[1], W = x->shape[2], C = x->shape[3];
  std::vector<float> inv(static_cast<size_t>(C));
  for (int64_t c = 0; c < C; ++c) inv[size_t(c)] = 1.f / stdv[size_t(c)];
  const int64_t HW = H * W;
  auto image = [=](int64_t nn) {  // one of the batch
    float* Y = y->ptr() + nn * C * HW;
    // Many channels (an embedding fed as it is): blocks of 16 pixels by 16
    // channels, a plane per channel otherwise strides a row of them per value
    // (EdgeSAM's 64 x 64 x 256 took 8.6 ms, on one core).
    if (C > 4) {
      const bool f32 = x->raw_f32;
      const float* Xf = f32 ? reinterpret_cast<const float*>(x->rawData()) + nn * HW * C : nullptr;
      const uint8_t* Xu = f32 ? nullptr : x->rawData() + nn * HW * C;
      parallelFor((HW + 15) / 16, [&](int64_t a, int64_t e) {
        for (int64_t b = a; b < e; ++b) {
          const int64_t p0 = b * 16, p1 = std::min(HW, p0 + 16);
          for (int64_t c0 = 0; c0 < C; c0 += 16)
            for (int64_t c = c0; c < std::min(C, c0 + 16); ++c) {
              const float m = mean[size_t(c)], k = inv[size_t(c)];
              float* o = Y + c * HW;
              if (f32) for (int64_t p = p0; p < p1; ++p) o[p] = (Xf[p * C + c] - m) * k;
              else for (int64_t p = p0; p < p1; ++p) o[p] = (float(Xu[p * C + c]) - m) * k;
            }
        }
      }, std::max<int64_t>(1, 8192 / (16 * C)));
      return;
    }
    // In bands of pixels on the worker threads: one plane per channel.
    if (x->raw_f32) {
      const float* X = reinterpret_cast<const float*>(x->rawData()) + nn * HW * C;
      parallelFor(HW, [&](int64_t a, int64_t e) {
        for (int64_t c = 0; c < C; ++c) {
          const float m = mean[size_t(c)], k = inv[size_t(c)];
          float* o = Y + c * HW;
          for (int64_t p = a; p < e; ++p) o[p] = (X[p * C + c] - m) * k;
        }
      }, 16384);
    } else {
      const uint8_t* X = x->rawData() + nn * HW * C;
      parallelFor(HW, [&](int64_t a, int64_t e) {
        for (int64_t c = 0; c < C; ++c) {
          const float m = mean[size_t(c)], k = inv[size_t(c)];
          float* o = Y + c * HW;
          for (int64_t p = a; p < e; ++p) o[p] = (float(X[p * C + c]) - m) * k;
        }
      }, 16384);
    }
  };
  return [=] {
    for (int64_t nn = 0; nn < N; ++nn) image(nn);
  };
}

}  // namespace

Kernel build(const Value& n, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out) {
  check(n, in, out);
  const std::string op = n["op"].asStr();
  auto I = [&](size_t k) -> Tensor* { return k < in.size() ? in[k] : nullptr; };
  Tensor* y = out.empty() ? nullptr : out[0];
  Kernel k;
  if (op == "Preprocess") return buildPreprocess(n, I(0), y);
  if ((k = buildUnary(op, n, I(0), y))) return k;
  if (in.size() >= 2 && (k = buildBinary(op, n, I(0), I(1), y))) return k;
  if (op == "Where") return buildWhere(I(0), I(1), I(2), y);
  if (op.rfind("Reduce", 0) == 0) return buildReduce(op, n, I(0), y);
  if (op == "ArgMax" || op == "ArgMin") return buildArg(op, n, I(0), y);
  if (op == "Softmax" || op == "LogSoftmax" || op == "Hardmax") return buildSoftmax(op, n, I(0), y);
  if (op == "LayerNormalization") return buildLayerNorm(n, I(0), I(1), I(2), y);
  if (op == "InstanceNormalization") return buildInstanceNorm(n, I(0), I(1), I(2), y);
  if (op == "GroupNormCoef") return buildGroupNormCoef(n, I(0), I(1), I(2), I(3), I(4), y);
  if (op == "BatchNormalization") return buildBatchNorm(n, in, y);
  if (op == "LpNormalization") return buildLpNorm(n, I(0), y);
  if (op == "MatMul") return buildMatMul(n, I(0), I(1), y);
  if (op == "Gemm") return buildGemm(n, I(0), I(1), I(2), y);
  if (op == "Conv") return buildConv(n, I(0), I(1), I(2), y);
  if (op == "ConvTranspose") return buildConvTranspose(n, I(0), I(1), I(2), y);
  if (op == "MaxPool" || op == "AveragePool" || op == "LpPool") return buildPool(op, n, I(0), y);
  if (op == "GlobalAveragePool" || op == "GlobalMaxPool") return buildGlobalPool(op, I(0), y);
  if (op == "Concat") return buildConcat(n, in, y);
  if (op == "Split") return buildSplit(n, I(0), out);
  if (op == "Slice") return buildSlice(n, I(0), y);
  if (op == "Transpose") return buildTranspose(n, I(0), y);
  if (op == "Expand") return buildExpand(I(0), y);
  if (op == "Tile") return buildTile(I(0), y);
  if (op == "Gather") return buildGather(n, I(0), I(1), y);
  if (op == "GatherElements") return buildGatherElements(n, I(0), I(1), y);
  if (op == "Pad") return buildPad(n, I(0), y);
  if (op == "Resize") return buildResize(n, I(0), y);
  if (op == "QuantizeLinear" || op == "DequantizeLinear") return buildQuant(op, n, I(0), I(1), I(2), y);
  if (op == "DepthToSpace" || op == "SpaceToDepth") return buildDepthSpace(op, n, I(0), y);
  if (op == "CumSum") return buildCumSum(n, I(0), y);
  if (op == "Trilu") return buildTrilu(n, I(0), y);
  if (op == "GridSample") return buildGridSample(n, I(0), I(1), y);
  if (op == "LSTM" || op == "GRU" || op == "RNN") return buildRnn(op, n, in, out);
  if ((k = buildIndex(op, n, in, out))) return k;
  fail("operator " + op + " is not supported");
}

}  // namespace rcdl::npu::cpu

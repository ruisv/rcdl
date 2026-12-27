// The parts of rcdl::npu the language-model engine uses (src/llm/qwen35.cc), computed on the CPU:
// 1x1 convolutions, fp16 and int8 with the float32 accumulator, in the NPU's own tensor layouts.
// With it the whole engine runs without an NPU, so a test can compare two ways through it bit by bit
// (tests/test_llm_engine_host.py). No int4 (w4 models), and no claim about the NPU's own rounding.
#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

/// The rows of int8 input with a value other than zero, and the runs they were in, since the last call: a
/// block of n rows has at most n in each run, whatever the buffers held before.
static std::atomic<long> g_rows{0}, g_runs{0};
void npuOnCpuRows(long* rows, long* runs) { *rows = g_rows.exchange(0), *runs = g_runs.exchange(0); }

namespace rcdl::npu {

namespace detail {
struct Fd {};
}  // namespace detail

Device Device::open(const std::string&, int domain) {
  Device d;
  d.fd_ = std::make_shared<detail::Fd>();
  d.path_ = "cpu";
  d.iommu_ = true;
  d.rk3576_ = std::getenv("RCDL_TEST_RK3576") != nullptr;
  d.domain_ = domain;
  return d;
}

Buffer::Buffer(const Device& dev, size_t size, uint32_t flags, uint32_t) : fd_(dev.fd_), flags_(flags), size_(size) {
  map_ = std::aligned_alloc(64, (size + 63) / 64 * 64);
  if (!map_) throw std::bad_alloc();
}
Buffer::~Buffer() { release(); }
void Buffer::release() noexcept {
  std::free(map_);
  map_ = nullptr;
}
void Buffer::syncToDevice(size_t, size_t) const {}
void Buffer::syncFromDevice(size_t, size_t) const {}

namespace {
std::mutex g_mu;
std::map<uint64_t, std::function<void()>> g_tasks;  // a task's one command word -> what it computes
uint64_t g_next = 1;

struct Weights {
  std::vector<uint16_t> f16;  // [N][K]
  std::vector<int8_t> i8;
};
}  // namespace

struct Conv2d::Impl {
  Conv2dDesc d;
  std::shared_ptr<Weights> w;
  const Buffer *in = nullptr, *out = nullptr;
  size_t in_at = 0, out_at = 0;
  std::vector<int32_t> order;
};

Conv2d::Conv2d(const Device&, const Conv2dDesc& d, const uint8_t* weights, const int32_t*, int) : p_(new Impl) {
  if (d.int4 || d.kernel_h != 1 || d.kernel_w != 1 || d.in_h != 1 || (!d.fp16 && !(d.float_output && d.signed_weights)))
    throw std::invalid_argument("npu_on_cpu: a convolution the engine's fp16 and w8 models do not have");
  p_->d = d;
  p_->w = std::make_shared<Weights>();
  const size_t K = size_t(d.in_c), N = size_t(d.out_c), row = d.weight_row_stride ? d.weight_row_stride : K;
  if (d.fp16) {
    const auto* s = reinterpret_cast<const uint16_t*>(weights);
    p_->w->f16.assign(s, s + N * K);
  } else {
    p_->w->i8.resize(N * K);
    for (size_t n = 0; n < N; ++n) std::memcpy(&p_->w->i8[n * K], weights + n * row, K);
  }
}
Conv2d::Conv2d(const Device&, const Conv2dDesc& d, const uint8_t*, const int32_t*, int, const Conv2d& shared)
    : p_(new Impl) {
  p_->d = d;
  p_->w = shared.p_->w;
}
Conv2d::~Conv2d() = default;

void Conv2d::bindInput(const Buffer* b, size_t at) { p_->in = b, p_->in_at = at; }
void Conv2d::bindOutput(const Buffer* b, size_t at) { p_->out = b, p_->out_at = at; }
// (whole groups of channels, as on the NPU: the engine refuses a layer that does not fill its last one)
size_t Conv2d::inputBytes() const {
  const size_t c = size_t(p_->d.in_c), w = size_t(p_->d.in_w);
  return p_->d.fp16 ? (c + 7) / 8 * 8 * w * 2 : (c + 15) / 16 * 16 * w;
}
size_t Conv2d::outputBytes() const {
  const size_t c = size_t(p_->d.out_c), w = size_t(p_->d.in_w);
  return p_->d.fp16 ? (c + 7) / 8 * 8 * w * 2 : (c + 3) / 4 * 4 * w * 4;
}
std::vector<int32_t> Conv2d::weightOrder16() const {
  std::vector<int32_t> o(p_->w->f16.size());
  for (size_t i = 0; i < o.size(); ++i) o[i] = int32_t(i);
  return o;
}
uint16_t* Conv2d::weights16() { return p_->w->f16.data(); }
void Conv2d::syncWeights() {}

std::vector<TaskCommands> Conv2d::commands() const {
  const auto w = p_->w;
  const size_t K = size_t(p_->d.in_c), N = size_t(p_->d.out_c), M = size_t(p_->d.in_w);
  const uint8_t* src = p_->in->as<uint8_t>() + p_->in_at;
  uint8_t* dst = p_->out->as<uint8_t>() + p_->out_at;
  std::function<void()> f;
  if (p_->d.fp16) {
    f = [=] {  // [K/8][M][8] -> [N/8][M][8]
      std::vector<float> x(K);
      for (size_t t = 0; t < M; ++t) {
        for (size_t k = 0; k < K; ++k) x[k] = float(reinterpret_cast<const __fp16*>(src)[(k / 8 * M + t) * 8 + k % 8]);
        for (size_t n = 0; n < N; ++n) {
          const auto* wn = reinterpret_cast<const __fp16*>(&w->f16[n * K]);
          float s = 0;
          for (size_t k = 0; k < K; ++k) s += x[k] * float(wn[k]);
          reinterpret_cast<__fp16*>(dst)[(n / 8 * M + t) * 8 + n % 8] = __fp16(s);
        }
      }
    };
  } else {
    f = [=] {  // [K/16][M][16] -> float32 [N/4][M][4]
      std::vector<int8_t> x(K);
      for (size_t t = 0; t < M; ++t) {
        for (size_t k = 0; k < K; ++k) x[k] = reinterpret_cast<const int8_t*>(src)[(k / 16 * M + t) * 16 + k % 16];
        g_rows += std::any_of(x.begin(), x.end(), [](int8_t v) { return v != 0; });
        for (size_t n = 0; n < N; ++n) {
          const int8_t* wn = &w->i8[n * K];
          int32_t s = 0;
          for (size_t k = 0; k < K; ++k) s += int32_t(x[k]) * wn[k];
          reinterpret_cast<float*>(dst)[(n / 4 * M + t) * 4 + n % 4] = float(s);
        }
      }
      ++g_runs;
    };
  }
  std::lock_guard<std::mutex> lk(g_mu);
  TaskCommands c;
  c.words = {g_next};
  g_tasks.emplace(g_next++, std::move(f));
  return {c};
}

struct Program::Impl {
  std::vector<std::function<void()>> tasks;
};
Program::Program(const Device&, int) : p_(new Impl) {}
Program::~Program() = default;
void Program::append(const std::vector<TaskCommands>& tasks) {
  std::lock_guard<std::mutex> lk(g_mu);
  for (const TaskCommands& t : tasks) p_->tasks.push_back(g_tasks.at(t.words.at(0)));
}
void Program::compile() {}
void Program::run() {
  for (const auto& f : p_->tasks) f();
}

}  // namespace rcdl::npu

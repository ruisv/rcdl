// Qwen-Audio-Jev request/prompt/answer tests without an NPU: tests/test_llm_jev.py builds a tiny
// converted folder and compares the driver's responses, prompts (their token ids) and audio
// placeholder counts with a small Python reference. The text model is a stub that gives every
// wanted row the same known hidden vector (0.25 * (k + 1)); the CPU sgemm/parallelFor used by the
// audio net are plain sequential loops here.
//
//   jev_driver MODEL_DIR [BASE_DIR] < requests (one line each)
//     -> "OK <response>\tIDS <ids>\tROWS <n>" or "ERR <message>"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "../../src/llm/jev.cc"  // (its helpers and JevDecider too)

namespace rcdl::npu::cpu {
void setThreads(int) {}
void parallelFor(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t) {
  if (n > 0) fn(0, n);
}
void sgemm(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
           int64_t ldc, bool accumulate) {
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      float s = accumulate ? C[i * ldc + j] : 0.f;
      for (int64_t k = 0; k < K; ++k) s += A[i * lda + k] * B[k * ldb + j];
      C[i * ldc + j] = s;
    }
}
}  // namespace rcdl::npu::cpu

namespace rcdl::llm {

static std::vector<int32_t> g_ids;
static std::vector<float> g_rows;
static constexpr int kHidden = 64;

struct Model::Impl {
  ModelInfo info;
};
Model::Model(std::unique_ptr<Impl> p) : p_(std::move(p)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;
Model Model::load(const std::string&, const LoadOptions&) {
  auto p = std::make_unique<Impl>();
  p->info.vocab = 4096;
  p->info.hidden = kHidden;
  p->info.max_context = 8192;
  return Model(std::move(p));
}
const ModelInfo& Model::info() const { return p_->info; }
void Model::encode(const int32_t* ids, int n, const float* rows, int state, const int32_t* group,
                   const int32_t* want, int n_want, float* out) {
  encode(ids, n, rows, state, group, want, n_want, out, nullptr);
}
void Model::encode(const int32_t* ids, int n, const float* rows, int state, const int32_t*, const int32_t* want,
                   int n_want, float* out, const int32_t*) {
  if (state != -1 || n < 1 || n_want != 1 || want[0] != n - 1 || ids[n - 1] != 258)
    throw Error(-1, "expected the final decision marker with causal attention");
  g_ids.assign(ids, ids + n);
  int neg = 0;
  for (int i = 0; i < n; ++i)
    if (ids[i] < 0) ++neg;
  g_rows.clear();
  if (rows && neg > 0) g_rows.assign(rows, rows + size_t(neg) * kHidden);
  for (int j = 0; j < n_want; ++j)
    for (int h = 0; h < kHidden; ++h) out[size_t(j) * kHidden + h] = 0.25f * float(h + 1);
}
void Model::reset() {}
void Model::resetTiming() {}
[[noreturn]] void none() { throw Error(-1, "not in this test"); }
const float* Model::feed(const int32_t*, int) { none(); }
const float* Model::feedMixed(const int32_t*, int, const float*, const int32_t*, int32_t) { none(); }

}  // namespace rcdl::llm

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  try {
    auto d = rcdl::llm::JevDecider::load(argv[1]);
    const std::string base = argc > 2 ? argv[2] : "";
    const bool dump = argc > 3 && std::string(argv[3]) == "--dump-rows";
    for (std::string line; std::getline(std::cin, line);) {
      rcdl::llm::g_ids.clear();
      rcdl::llm::g_rows.clear();
      try {
        const std::string answer = d.decide(line, base);
        std::cout << "OK " << answer << "\tIDS";
        for (int32_t x : rcdl::llm::g_ids) std::cout << " " << x;
        std::cout << "\tROWS " << (rcdl::llm::g_rows.size() / rcdl::llm::kHidden);
        if (dump) {
          std::cout << "\tDATA" << std::setprecision(9);
          for (float x : rcdl::llm::g_rows) std::cout << " " << x;
        }
        std::cout << "\n";
      } catch (const rcdl::Error& e) {
        std::string why = e.what();
        std::replace(why.begin(), why.end(), '\n', ' ');
        std::cout << "ERR " << why << "\n";
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}

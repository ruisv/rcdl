// SageDecider without a model: tests/test_llm_sage.py compares its prompts, marker positions
// and answers with a small Python reference of Sage-Decision-1.5's inference.py. The model here
// gives row j (the j-th field's marker read-out) the hidden value j + 1 and candidate i the logit
// (j + 1) / 2 + i / 4; there is no vision encoder unless MODEL_DIR/vision exists (not used here).
//
//   sage_driver MODEL_DIR < requests (a line each) > "OK <response>\tIDS ...\tWANT ..." or "ERR ..."
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "../../src/llm/sage.cc"  // (its helpers too)

namespace rcdl::llm {

static std::vector<int32_t> g_ids;
static bool g_wide = false;
static std::vector<int32_t> g_want;
static constexpr int kHidden = 4;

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
  p->info.max_context = 1 << 20;
  return Model(std::move(p));
}
const ModelInfo& Model::info() const { return p_->info; }
void Model::encode(const int32_t* ids, int n, const float*, int state, const int32_t*, const int32_t* want, int n_want,
                   float* out, const int32_t*) {
  if (state != -2) throw Error(-1, "expected noncausal full attention");
  g_ids.assign(ids, ids + n);
  g_want.assign(want, want + n_want);
  for (int j = 0; j < n_want; ++j)
    for (int h = 0; h < kHidden; ++h) out[j * kHidden + h] = float(j + 1);
}
void Model::tokenLogits(const float* hidden, int n, const int32_t*, int n_tokens, float* out) const {
  for (int r = 0; r < n; ++r)
    for (int i = 0; i < n_tokens; ++i) out[r * n_tokens + i] = hidden[r * kHidden] * 0.5f + float(i) * (g_wide ? 120.0f : 0.25f);
}
void Model::reset() {}
void Model::resetTiming() {}
[[noreturn]] void none() { throw Error(-1, "not in this test"); }
const float* Model::feed(const int32_t*, int) { none(); }
const float* Model::feedMixed(const int32_t*, int, const float*, const int32_t*, int32_t) { none(); }

struct VisionEncoder::Impl {};
VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
VisionEncoder::VisionEncoder(VisionEncoder&&) noexcept = default;
VisionEncoder& VisionEncoder::operator=(VisionEncoder&&) noexcept = default;
VisionEncoder::~VisionEncoder() = default;
VisionEncoder VisionEncoder::load(const std::string&, int) { none(); }
int VisionEncoder::imageToken() const { none(); }
const std::string& VisionEncoder::placeholder() const { none(); }
void VisionEncoder::targetSize(int, int, int*, int*) const { none(); }
int VisionEncoder::factor() const { none(); }
int VisionEncoder::tokens(int, int) const { none(); }
std::vector<float> VisionEncoder::embed(const std::uint8_t*, int, int) const { none(); }
std::vector<int32_t> VisionEncoder::positions(int, int, int) const { none(); }

}  // namespace rcdl::llm

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[2]) == "--wide") rcdl::llm::g_wide = true;
  else if (argc != 2) return 2;
  try {
    auto d = rcdl::llm::SageDecider::load(argv[1]);
    for (std::string line; std::getline(std::cin, line);) {
      rcdl::llm::g_ids.clear();
      rcdl::llm::g_want.clear();
      try {
        const std::string answer = d.decide(line);
        std::cout << "OK " << answer << "\tIDS";
        for (int32_t x : rcdl::llm::g_ids) std::cout << " " << x;
        std::cout << "\tWANT";
        for (int32_t x : rcdl::llm::g_want) std::cout << " " << x;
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

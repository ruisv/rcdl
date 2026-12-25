// StartLuxDecider without a model: tests/test_llm_startlux.py compares its answers with the
// reference package's. The model here gives letter i, after a prompt with CRC-32 c, the logit
// ((c >> i) & 15) / 4, and there is no vision encoder.
//
//   startlux_driver MODEL_DIR < requests (a line each) > "OK <response>" or "ERR <reason>" lines
#include <cstdint>
#include <iostream>

#include "../../src/llm/startlux.cc"  // (its helpers too)

namespace rcdl::llm {

struct Model::Impl {
  ModelInfo info;
  uint32_t crc = 0;
};
Model::Model(std::unique_ptr<Impl> impl) : p_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;
Model Model::load(const std::string&, const LoadOptions&) {
  auto p = std::make_unique<Impl>();
  p->info.vocab = p->info.hidden = 256;
  p->info.max_context = 1 << 20;
  return Model(std::move(p));
}
const ModelInfo& Model::info() const { return p_->info; }
void Model::encode(const int32_t* ids, int n, const float*, int, const int32_t*, const int32_t*, int, float*,
                   const int32_t*) {
  uint32_t c = ~0u;
  for (int i = 0; i < n; ++i) {
    c ^= uint32_t(ids[i]);
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (c & 1 ? 0xEDB88320u : 0);
  }
  p_->crc = ~c;
}
void Model::tokenLogits(const float*, int, const int32_t*, int n_tokens, float* out) const {
  for (int i = 0; i < n_tokens; ++i) out[i] = float((p_->crc >> i) & 15) / 4;
}
[[noreturn]] void none() { throw Error(-1, "not in this test"); }
const float* Model::feed(const int32_t*, int) { none(); }
const float* Model::feedMixed(const int32_t*, int, const float*, const int32_t*, int32_t) { none(); }
void Model::reset() { none(); }
void Model::resetTiming() { none(); }

struct VisionEncoder::Impl {};
VisionEncoder::VisionEncoder(VisionEncoder&&) noexcept = default;
VisionEncoder& VisionEncoder::operator=(VisionEncoder&&) noexcept = default;
VisionEncoder::~VisionEncoder() = default;
VisionEncoder VisionEncoder::load(const std::string&, int) { none(); }
int VisionEncoder::imageToken() const { none(); }
const std::string& VisionEncoder::placeholder() const { none(); }
void VisionEncoder::targetSize(int, int, int*, int*) const { none(); }
int VisionEncoder::tokens(int, int) const { none(); }
std::vector<float> VisionEncoder::embed(const std::uint8_t*, int, int) const { none(); }
std::vector<int32_t> VisionEncoder::positions(int, int, int) const { none(); }

}  // namespace rcdl::llm

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    auto d = rcdl::llm::StartLuxDecider::load(argv[1]);
    for (std::string line; std::getline(std::cin, line);) {
      try {
        const std::string answer = d.decide(line);
        std::cout << "OK " << answer << "\n";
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
}

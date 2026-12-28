// VisionEncoder with an engine that writes down what it is given (tests/test_llm_vision.py).
//   vision_driver MODEL_DIR HEIGHT WIDTH RGB OUT   the image's size before it is prepared, its pixels after
// Prints the prepared size and the rows; OUT: the encoder's five inputs, then the rows' positions, float32.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "rcdl/backend/engine.h"
#include "rcdl/llm/vision.h"

namespace {
std::vector<float> g_fed;
size_t g_capacity = 0;
}  // namespace

namespace rcdl {
namespace detail {
class RknnSession {};
}  // namespace detail
struct Engine::Open {};
Engine::Engine(const std::string&, const Options&) : inputs_(5), outputs_(1) {}
Engine::~Engine() = default;
void Engine::setInput(int, const void* data, std::size_t bytes) {
  const auto* x = static_cast<const float*>(data);
  g_fed.insert(g_fed.end(), x, x + bytes / 4);
  g_capacity = bytes / 4;  // (the last one is the mask: a number per patch)
}
void Engine::infer() {}
std::string Engine::outputName(int) const { return "embeds"; }
std::vector<float> Engine::outputAsFloat(int) const { return std::vector<float>(g_capacity / 4 * 8); }
}  // namespace rcdl

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  const auto v = rcdl::llm::VisionEncoder::load(argv[1]);
  int h = 0, w = 0;
  v.targetSize(std::atoi(argv[2]), std::atoi(argv[3]), &h, &w);
  std::ifstream f(argv[4], std::ios::binary);
  const std::vector<char> rgb((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (rgb.size() != size_t(h) * size_t(w) * 3) {
    std::fprintf(stderr, "%d x %d is not the size of the %zu bytes given\n", h, w, rgb.size());
    return 1;
  }
  const auto rows = v.embed(reinterpret_cast<const unsigned char*>(rgb.data()), h, w);
  if (rows.size() != size_t(v.tokens(h, w)) * 8) return 1;
  for (const int32_t p : v.positions(h, w, 5)) g_fed.push_back(float(p));
  std::ofstream(argv[5], std::ios::binary)
      .write(reinterpret_cast<const char*>(g_fed.data()), std::streamsize(g_fed.size() * 4));
  std::printf("%d %d %d\n", h, w, v.tokens(h, w));
}

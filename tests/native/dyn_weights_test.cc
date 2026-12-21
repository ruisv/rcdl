// Host unit test of src/npu/dyn_weights.h: the pieces of an index table fill the weights as the
// table read element by element does, for the orders the NPUs read (kernels in groups, channels in
// groups of 32, padding), for keys and for values, with and without a scale.
#include <cstdio>
#include <random>
#include <vector>

#include "dyn_weights.h"

using namespace rcdl::npu;
using namespace rcdl::npu::detail;

// Weight (kernel o, channel c) of an NPU tensor [chans/8][tokens][8]: keys have the tokens as
// kernels, values as channels.
static std::vector<int32_t> table(int kernels, int chans, int group, bool pairs, bool values, int atom) {
  std::vector<int32_t> at;
  const int tokens = values ? chans : kernels, pad = (chans + 7) / 8 * 8;
  const auto one = [&](int o, int c) {
    const int tok = values ? c : o, ch = values ? o : c;
    at.push_back(o >= kernels || c >= chans ? -1 : ch / atom * tokens * atom + tok * atom + ch % atom);
  };
  for (int o0 = 0; o0 < kernels; o0 += group)
    for (int c0 = 0; c0 < pad; c0 += 32)
      for (int o = o0; o < std::min(o0 + group, pairs ? (kernels + 1) / 2 * 2 : kernels); ++o)
        for (int c = c0; c < std::min(c0 + 32, pad); ++c) one(o, c);
  return at;
}

int main() {
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 3.f);
  int bad = 0, crossed = 0, copied = 0;
  for (const auto& [k, c] : {std::pair{196, 64}, {64, 196}, {577, 64}, {64, 577}, {5, 24}, {17, 40}, {33, 8}, {100, 77}})
    for (int mode = 0; mode < 8; ++mode) {
      const bool values = mode & 1, pairs = mode & 2;
      const float s = mode & 4 ? 0.125f * 1.3f : 1.f;
      for (int atom : {8, 16}) {
        std::vector<int32_t> at = table(k, c, 16, pairs, values, atom);
        if (mode == 6) at.resize(at.size() - 3);  // (a table that is not whole in 8)
        size_t most = 0;
        for (int32_t a : at) most = std::max(most, size_t(std::max(a, 0)) + 1);
        std::vector<uint16_t> got(at.size(), 0x1234), want(at.size()), h(most);
        std::vector<int8_t> q(most);
        for (uint16_t& b : h) b = toHalf(nd(rng));
        for (int8_t& b : q) b = int8_t(rng());
        for (size_t i = 0; i < at.size(); ++i)
          want[i] = at[i] < 0  ? 0
                    : atom == 8 ? (s == 1.f ? h[size_t(at[i])] : toHalf(fromHalf(h[size_t(at[i])]) * s))
                                : toHalf(float(int(q[size_t(at[i])]) - 7) * 0.043f * s);
        const auto p = weightPieces(at, atom);
        // (in two parts, as two threads would)
        for (auto [a, e] : {std::pair{size_t(0), p.size() / 2}, {p.size() / 2, p.size()}}) {
          if (atom == 8) fillWeights(p.data() + a, e - a, at.data(), HalfSource{h.data(), s}, got.data());
          else fillWeights(p.data() + a, e - a, at.data(), Int8Source{q.data(), 0.043f, s, 7}, got.data());
        }
        for (const auto& x : p) crossed += x.kind == WeightPiece::kCross, copied += x.kind == WeightPiece::kCopy;
        if (got != want) {
          ++bad;
          std::printf("%d kernels of %d, mode %d, atoms of %d: differs\n", k, c, mode, atom);
        }
      }
    }
  if (!crossed || !copied) std::printf("no blocks found: %d crossed, %d copied\n", crossed, copied), ++bad;
  return bad != 0;
}

// GridSample on the CPU (src/npu/cpu_ops.cc): the kernel's results are the
// reference formula's to rounding, for every mode, padding and
// align_corners, over grids that are interior, on the border and far
// outside the image (and for 1-pixel sides, where a 2x2 neighbourhood does
// not exist).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cpu_ops.h"
#include "mpack.h"

namespace cpu = rcdl::npu::cpu;
using rcdl::npu::mpack::Value;

namespace {

int failures = 0;

Value S(const std::string& s) {
  Value v;
  v.kind = Value::kStr;
  v.s = s;
  return v;
}
Value I(int64_t i) {
  Value v;
  v.kind = Value::kInt;
  v.i = i;
  return v;
}

// The reference of cpu_ops.cc's buildGridSample (the expression every
// element was computed by before the channel loops were rewritten).
std::vector<float> reference(const std::vector<float>& X, const std::vector<int64_t>& xs, const std::vector<float>& G,
                             const std::vector<int64_t>& ys, bool nearest, const char* pad, bool ac) {
  const int64_t N = xs[0], C = xs[1], H = xs[2], W = xs[3], OH = ys[2], OW = ys[3];
  std::vector<float> Y(size_t(N * C * OH * OW));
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
  for (int64_t nn = 0; nn < N; ++nn)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t gi = ((nn * OH + oy) * OW + ox) * 2;
        float fx = unnorm(G[size_t(gi)], W), fy = unnorm(G[size_t(gi + 1)], H);
        const std::string p = pad;
        if (p == "border") {
          fx = std::min(std::max(fx, 0.f), float(W - 1));
          fy = std::min(std::max(fy, 0.f), float(H - 1));
        } else if (p == "reflection") {
          fx = ac ? reflect(fx, 0.f, float(W - 1)) : reflect(fx, -0.5f, float(W) - 0.5f);
          fy = ac ? reflect(fy, 0.f, float(H - 1)) : reflect(fy, -0.5f, float(H) - 0.5f);
          fx = std::min(std::max(fx, 0.f), float(W - 1));
          fy = std::min(std::max(fy, 0.f), float(H - 1));
        }
        for (int64_t c = 0; c < C; ++c) {
          const float* xp = X.data() + (nn * C + c) * H * W;
          auto at = [&](int64_t yy, int64_t xx) {
            return (yy < 0 || yy >= H || xx < 0 || xx >= W) ? 0.f : xp[yy * W + xx];
          };
          float v;
          if (nearest) {
            v = at(int64_t(std::nearbyint(fy)), int64_t(std::nearbyint(fx)));
          } else {
            const int64_t x0 = int64_t(std::floor(fx)), y0 = int64_t(std::floor(fy));
            const float ax = fx - float(x0), ay = fy - float(y0);
            v = at(y0, x0) * (1 - ax) * (1 - ay) + at(y0, x0 + 1) * ax * (1 - ay) + at(y0 + 1, x0) * (1 - ax) * ay +
                at(y0 + 1, x0 + 1) * ax * ay;
          }
          Y[size_t(((nn * C + c) * OH + oy) * OW + ox)] = v;
        }
      }
  return Y;
}

int64_t made = 0;
float worst_d = 0.f;

void run(const char* name, const std::vector<int64_t>& xs, const std::vector<int64_t>& ys, const char* mode,
         const char* pad, bool ac, const std::vector<float>& G, const std::vector<float>& X) {
  ++made;
  Value v;
  v.kind = Value::kMap;
  v.map = {{"op", S("GridSample")}, {"mode", S(mode)}, {"padding", S(pad)}, {"align_corners", I(ac ? 1 : 0)}};
  cpu::Tensor x, g, y;
  x.shape = xs, x.data.assign(X.begin(), X.end());
  g.shape = {ys[0], ys[2], ys[3], 2}, g.data.assign(G.begin(), G.end());
  y.shape = ys, y.data.assign(size_t(ys[0] * ys[1] * ys[2] * ys[3]), 12345.f);
  try {
    cpu::build(v, {&x, &g}, {&y})();
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s %s/%s/ac=%d: %s\n", name, mode, pad, int(ac), e.what());
    return;
  }
  const std::vector<float> want = reference(X, xs, G, ys, std::string(mode) == "nearest", pad, ac);
  float worst = 0.f;
  for (size_t k = 0; k < want.size(); ++k) {
    const float d = std::fabs(y.data[k] - want[k]);
    worst = std::max(worst, d);
    // Bilinear sums of four terms: a few ulp of the terms' size (the kernel
    // hoists the weights out of the channel loop; FMA contraction can pair
    // the products differently from the reference loop, a rounding apart).
    if (d > 16.f * 1.1920929e-7f * std::max(1.f, std::fabs(want[k]))) {
      ++failures;
      std::printf("FAIL %s %s/%s/ac=%d at %zu: got %.9g want %.9g\n", name, mode, pad, int(ac), k, y.data[k], want[k]);
      break;
    }
  }
  worst_d = std::max(worst_d, worst);
}

void grids(const char* name, std::vector<int64_t> xs, int64_t oh, int64_t ow, uint32_t seed) {
  const int64_t N = xs[0], C = xs[1], H = xs[2], W = xs[3];
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> img(-3.f, 3.f);
  std::uniform_real_distribution<float> grid(-1.6f, 1.6f);
  std::vector<float> X(size_t(N * C * H * W));
  for (float& f : X) f = img(rng);
  std::vector<int64_t> ys = {N, C, oh, ow};
  std::vector<float> G(size_t(N * oh * ow * 2));
  for (float& f : G) f = grid(rng);
  // Points on the unit square's border and corners, at pixel centres, half a
  // pixel outside, and well outside.
  const float probes[] = {-1.f, -0.999f, -0.5f, 0.f, 0.001f, 0.5f, 0.999f, 1.f, 1.2f, -2.5f, 3.7f};
  int64_t p = 0;
  for (int64_t k = 0; k < int64_t(sizeof(probes) / sizeof(probes[0])); ++k)
    for (int64_t j = 0; j < 11 && p + 1 < int64_t(G.size()); ++j, p += 2) {
      G[size_t(p)] = probes[k];
      G[size_t(p + 1)] = probes[j];
    }
  for (const char* mode : {"bilinear", "nearest"})
    for (const char* pad : {"zeros", "border", "reflection"})
      for (bool ac : {false, true}) run(name, xs, ys, mode, pad, ac, G, X);
}

}  // namespace

int main() {
  grids("2x5x4x7", {2, 5, 4, 7}, 3, 6, 11);
  grids("1x3x8x8", {1, 3, 8, 8}, 4, 5, 12);
  // Sides of one pixel: no 2x2 neighbourhood exists; every tap but one is out.
  grids("1x3x1x1", {1, 3, 1, 1}, 2, 3, 13);
  grids("1x2x1x4", {1, 2, 1, 4}, 2, 2, 14);
  grids("2x1x5x1", {2, 1, 5, 1}, 3, 2, 15);
  grids("1x2x2x2", {1, 2, 2, 2}, 2, 2, 16);
  if (failures) {
    std::printf("%d failures of %lld cases\n", failures, (long long)made);
    return 1;
  }
  std::printf("%lld GridSample cases match the reference (worst difference %.3g)\n", (long long)made, worst_d);
  return 0;
}

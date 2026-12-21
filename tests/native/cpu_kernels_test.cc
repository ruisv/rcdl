// Native unit tests for src/llm/cpu_kernels.h: the NEON fast paths give the scalar reference's
// results bit for bit (the scalar code is the engine's arithmetic before the kernels). Compiles on
// an x86_64 host (scalar fallback) and on aarch64 (NEON).
#include "cpu_kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace rcdl::llm::cpu;

namespace {

int failures = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++failures;
  }
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void testFwht() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
  for (int n : {1, 2, 4, 8, 16, 64, 512, 2048}) {
    std::vector<float> ref(static_cast<size_t>(n));
    for (float& v : ref) v = dist(rng);
    std::vector<float> orig = ref;
    std::vector<float> got = ref;
    fwhtScalar(ref.data(), n);
    fwht(got.data(), n);
    // Fused h=1,2,4 + h>=8 NEON butterfly uses identical add/sub pairs -> bit-exact.
    check(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "fwht bit-exact parity");
    // Involution check: fwht(fwht(x)) == n * x.
    fwht(got.data(), n);
    float inv_err = 0.f;
    for (int i = 0; i < n; ++i)
      inv_err = std::max(inv_err, std::fabs(got[static_cast<size_t>(i)] / float(n) - orig[static_cast<size_t>(i)]));
    check(inv_err <= 1e-4f, "fwht involution");
  }
}

void testRotate() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  for (int n : {4, 8, 512, 2048}) {
    std::vector<float> x_ref(static_cast<size_t>(n));
    std::vector<float> s(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      x_ref[static_cast<size_t>(i)] = dist(rng);
      s[static_cast<size_t>(i)] = (rng() & 1u) ? 1.f : -1.f;
    }
    std::vector<float> x_got = x_ref;
    rotateScalar(x_ref.data(), s.data(), n);
    rotate(x_got.data(), s.data(), n);
    check(same(x_ref, x_got), "rotate bit-exact parity");
  }
}

void testRotateDown() {
  std::mt19937 rng(456);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  struct Case {
    int dm, dblock;
  };
  for (Case c : std::vector<Case>{{1, 8}, {4, 16}, {5, 32}, {7, 512}, {15, 512}}) {
    const size_t total = static_cast<size_t>(c.dm) * static_cast<size_t>(c.dblock);
    std::vector<float> x_ref(total), s_down(static_cast<size_t>(c.dblock));
    std::vector<float> o_down(static_cast<size_t>(c.dm) * static_cast<size_t>(c.dm));
    for (float& v : x_ref) v = dist(rng);
    for (float& v : s_down) v = (rng() & 1u) ? 1.f : -1.f;
    for (float& v : o_down) v = dist(rng) * 0.25f;

    std::vector<float> x_got = x_ref;
    std::vector<float> u_ref(total), u_got(total);
    rotateDownScalar(x_ref.data(), u_ref.data(), s_down.data(), o_down.data(), c.dm, c.dblock);
    rotateDown(x_got.data(), u_got.data(), s_down.data(), o_down.data(), c.dm, c.dblock);
    check(same(x_ref, x_got), "rotateDown bit-exact parity");
  }
}

void testRmsNorm() {
  std::mt19937 rng(789);
  std::uniform_real_distribution<float> dist(-4.f, 4.f);
  const float eps = 1e-5f;
  for (int n : {1, 7, 16, 64, 128, 1024, 2048}) {
    std::vector<float> x(static_cast<size_t>(n)), g(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      x[static_cast<size_t>(i)] = dist(rng);
      g[static_cast<size_t>(i)] = dist(rng);
    }
    const float r_ref = rmsFactorScalar(x.data(), n, eps);
    const float r_got = rmsFactor(x.data(), n, eps);
    check(std::memcmp(&r_ref, &r_got, sizeof(float)) == 0, "rmsFactor bit-exact parity");

    std::vector<float> y_ref(static_cast<size_t>(n)), y_got(static_cast<size_t>(n));
    rmsnormScalar(x.data(), g.data(), y_ref.data(), n, eps);
    rmsnorm(x.data(), g.data(), y_got.data(), n, eps);
    check(same(y_ref, y_got), "rmsnorm bit-exact parity");
  }

  // Double-precision accumulation check: 16 * (1e19)^2 = 1.6e39 overflows float32 sum,
  // while mean = 1e38 fits float32 cleanly.
  std::vector<float> big(16, 1e19f);
  const float rb = rmsFactor(big.data(), 16, eps);
  check(std::isfinite(rb) && std::fabs(rb - 1e-19f) <= 1e-24f, "rmsFactor double precision no-overflow");
}

void testAddNormed() {
  std::mt19937 rng(1011);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  const float eps = 1e-5f;
  for (int n : {8, 128, 2048}) {
    std::vector<float> h_ref(static_cast<size_t>(n)), x_ref(static_cast<size_t>(n));
    std::vector<float> g(static_cast<size_t>(n)), s0(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      h_ref[static_cast<size_t>(i)] = dist(rng);
      x_ref[static_cast<size_t>(i)] = dist(rng);
      g[static_cast<size_t>(i)] = dist(rng);
      s0[static_cast<size_t>(i)] = (rng() & 1u) ? 1.f : -1.f;
    }
    std::vector<float> h_got = h_ref, x_got = x_ref;
    addNormedRotatedScalar(h_ref.data(), x_ref.data(), g.data(), s0.data(), n, eps);
    addNormedRotated(h_got.data(), x_got.data(), g.data(), s0.data(), n, eps);
    check(same(h_ref, h_got) && same(x_ref, x_got), "addNormedRotated bit-exact parity");

    std::vector<float> hp_ref = h_ref, hp_got = h_ref;
    addNormedPlainScalar(hp_ref.data(), x_ref.data(), g.data(), n, eps);
    addNormedPlain(hp_got.data(), x_ref.data(), g.data(), n, eps);
    check(same(hp_ref, hp_got), "addNormedPlain bit-exact parity");
  }
}

void testRopeContiguous() {
  std::mt19937 rng(1213);
  std::uniform_real_distribution<float> dist(-3.f, 3.f);
  struct Case {
    int R, active;
  };
  for (Case c : std::vector<Case>{{64, 32}, {64, 64}, {32, 32}, {16, 7}}) {
    const size_t dim = static_cast<size_t>(2 * c.R);
    std::vector<float> x_ref(dim), cp(static_cast<size_t>(c.active)), sp(static_cast<size_t>(c.active));
    for (float& v : x_ref) v = dist(rng);
    for (int i = 0; i < c.active; ++i) {
      const float ang = dist(rng);
      cp[static_cast<size_t>(i)] = std::cos(ang);
      sp[static_cast<size_t>(i)] = std::sin(ang);
    }
    std::vector<float> x_orig = x_ref;
    std::vector<float> x_got = x_ref;
    applyRopeContiguousScalar(x_ref.data(), cp.data(), sp.data(), c.R, c.active);
    applyRopeContiguous(x_got.data(), cp.data(), sp.data(), c.R, c.active);
    check(same(x_ref, x_got), "applyRopeContiguous bit-exact parity");
    // Verify inactive tail [active, R) and [R + active, 2R) is completely untouched.
    for (int i = c.active; i < c.R; ++i) {
      check(x_got[static_cast<size_t>(i)] == x_orig[static_cast<size_t>(i)], "rope inactive lo untouched");
      check(x_got[static_cast<size_t>(i + c.R)] == x_orig[static_cast<size_t>(i + c.R)], "rope inactive hi untouched");
    }
  }
}

}  // namespace

int main() {
  testFwht();
  testRotate();
  testRotateDown();
  testRmsNorm();
  testAddNormed();
  testRopeContiguous();
  if (failures == 0) {
    std::printf("cpu_kernels_test: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "cpu_kernels_test: %d FAILED\n", failures);
  return 1;
}

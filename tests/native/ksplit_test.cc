// SPDX-License-Identifier: Apache-2.0
//
// Host-runnable unit test for P1-1 mlp.down K-split planning (src/llm/ksplit.h)
// and split-layout partial-sum accumulation math (w8 int8->f32 and fp16->f32).
//
//   c++ -std=c++17 -O2 -I src/llm tests/native/ksplit_test.cc -o ksplit_test && ./ksplit_test
#include "ksplit.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                           \
      ++failures;                                                                           \
    }                                                                                       \
  } while (0)

static void testPlanEdgeCases() {
  using rcdl::llm::KSplitPlan;
  using rcdl::llm::planKSplit;

  // split=false never splits, regardless of K.
  for (int K : {16, 1024, 2048, 3584, 7680, 14336}) {
    const KSplitPlan p = planKSplit(K, false);
    CHECK(p.nb == 1 && p.kb == 0);
    CHECK(p.sliceOffset(0) == 0 && p.sliceWidth(0, K) == K);
  }

  // K <= 2048 stays unsplit even with split=true.
  for (int K : {16, 64, 512, 1024, 2032, 2048}) {
    const KSplitPlan p = planKSplit(K, true);
    CHECK(p.nb == 1 && p.kb == 0);
    CHECK(p.sliceWidth(0, K) == K);
  }

  // Exact known model widths: Qwen3.5-0.8B (I=3584) and d1-2B / LFM3 (I=7680).
  {
    const KSplitPlan p = planKSplit(3584, true);
    CHECK(p.nb == 2 && p.kb == 1792);
    CHECK(p.sliceOffset(0) == 0 && p.sliceWidth(0, 3584) == 1792);
    CHECK(p.sliceOffset(1) == 1792 && p.sliceWidth(1, 3584) == 1792);
  }
  {
    const KSplitPlan p = planKSplit(7680, true);
    CHECK(p.nb == 4 && p.kb == 1920);
    for (int b = 0; b < 4; ++b) {
      CHECK(p.sliceOffset(b) == b * 1920);
      CHECK(p.sliceWidth(b, 7680) == 1920);
    }
  }

  // Non-multiple-of-16 stays unsplit (cannot align to 16-channel int8 NPU atoms).
  for (int K : {2056, 2060, 3000, 7688}) {
    const KSplitPlan p = planKSplit(K, true);
    CHECK(p.nb == 1 && p.kb == 0);
  }

  // General invariant check over even and uneven multiples of 16 and 32.
  const int widths[] = {2064, 2080, 3072, 3584, 3600, 4096, 4112, 4128, 5120, 6144, 7680, 7696, 8192, 11008, 14336};
  for (int K : widths) {
    const KSplitPlan p = planKSplit(K, true);
    CHECK(p.nb >= 2);
    CHECK(p.kb > 0 && p.kb <= 2048);
    CHECK(p.kb % (K % 32 == 0 ? 32 : 16) == 0);
    int sum = 0;
    for (int b = 0; b < p.nb; ++b) {
      const int off = p.sliceOffset(b);
      const int kn = p.sliceWidth(b, K);
      CHECK(off == sum);
      CHECK(kn >= 16 && kn <= 2048);
      CHECK(kn % 16 == 0);
      sum += kn;
    }
    CHECK(sum == K);
  }
}

// Deterministic pseudo-random helper (no <random> platform variance).
static uint32_t lcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

// Verify w8 K-split layout slicing ([K/16][M][16] int8) and partial f32 accumulator
// reduction ([nb][N/4][M][4]) match unsplit matmul bit-for-bit.
static void testW8Accumulation(int K, int N, int M, int rows) {
  const auto plan = rcdl::llm::planKSplit(K, true);
  CHECK(plan.nb > 1);

  uint32_t seed = uint32_t(K * 31 + M * 17 + rows);
  std::vector<int8_t> x_row(size_t(rows) * size_t(K));
  std::vector<int8_t> w_row(size_t(N) * size_t(K));
  std::vector<float> xs(static_cast<size_t>(M), 0.f);
  std::vector<float> ws(static_cast<size_t>(N));
  for (int t = 0; t < rows; ++t) {
    xs[size_t(t)] = 0.005f + float(lcg(seed) % 100) * 1e-4f;
    for (int c = 0; c < K; ++c) x_row[size_t(t) * K + c] = int8_t(int(lcg(seed) % 255) - 127);
  }
  for (int n = 0; n < N; ++n) {
    ws[size_t(n)] = 0.001f + float(lcg(seed) % 50) * 1e-4f;
    for (int c = 0; c < K; ++c) w_row[size_t(n) * K + c] = int8_t(int(lcg(seed) % 255) - 127);
  }

  // Pack x into NPU int8 layout [K/16][M][16], zero-padded for t >= rows.
  std::vector<int8_t> x_npu(size_t(K) * size_t(M), 0);
  for (int t = 0; t < rows; ++t)
    for (int g = 0; g < K / 16; ++g)
      for (int c = 0; c < 16; ++c)
        x_npu[(size_t(g) * size_t(M) + size_t(t)) * 16 + size_t(c)] = x_row[size_t(t) * K + g * 16 + c];

  // Unsplit reference: exact integer accumulation, then (acc * xs[t]) * ws[n].
  std::vector<float> ref(size_t(rows) * size_t(N), 0.f);
  for (int t = 0; t < rows; ++t) {
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int c = 0; c < K; ++c) acc += int32_t(x_row[size_t(t) * K + c]) * int32_t(w_row[size_t(n) * K + c]);
      ref[size_t(t) * N + n] = (float(acc) * xs[size_t(t)]) * ws[size_t(n)];
    }
  }

  // Split execution: each slice reads contiguous x_npu + k0 * M and writes P.d[b] in [N/4][M][4].
  const size_t stride = size_t(M) * size_t(N);
  std::vector<float> pd(size_t(plan.nb) * stride, 0.f);
  for (int b = 0; b < plan.nb; ++b) {
    const int k0 = plan.sliceOffset(b), kn = plan.sliceWidth(b, K);
    const int8_t* x_slice = x_npu.data() + size_t(k0) * size_t(M);
    float* out_slice = pd.data() + size_t(b) * stride;
    for (int n = 0; n < N; ++n) {
      for (int t = 0; t < M; ++t) {
        int32_t acc = 0;
        for (int g = 0; g < kn / 16; ++g) {
          const int8_t* xg = x_slice + (size_t(g) * size_t(M) + size_t(t)) * 16;
          for (int c = 0; c < 16; ++c) acc += int32_t(xg[c]) * int32_t(w_row[size_t(n) * K + k0 + g * 16 + c]);
        }
        out_slice[(size_t(n / 4) * size_t(M) + size_t(t)) * 4 + size_t(n % 4)] = float(acc);
      }
    }
  }

  // Reduce across slices exactly as qwen35.cc::getOut does.
  std::vector<float> got(size_t(rows) * size_t(N), 0.f);
  for (int g = 0; g < N / 4; ++g) {
    const size_t off = size_t(g) * size_t(M) * 4;
    for (int t = 0; t < rows; ++t) {
      for (int u = 0; u < 4; ++u) {
        float acc = pd[off + size_t(t) * 4 + size_t(u)];
        for (int bl = 1; bl < plan.nb; ++bl) acc += pd[size_t(bl) * stride + off + size_t(t) * 4 + size_t(u)];
        got[size_t(t) * N + g * 4 + u] = (acc * xs[size_t(t)]) * ws[size_t(g * 4 + u)];
      }
    }
  }

  for (size_t i = 0; i < ref.size(); ++i) CHECK(got[i] == ref[i]);
}

// Verify fp16-like K-split layout slicing ([K/8][M][8]) and partial-sum reduction ([nb][N/8][M][8]).
static void testFp16Accumulation(int K, int N, int M, int rows) {
  const auto plan = rcdl::llm::planKSplit(K, true);
  CHECK(plan.nb > 1);

  uint32_t seed = uint32_t(K * 13 + M * 7 + rows + 99);
  std::vector<float> x_row(size_t(rows) * size_t(K));
  std::vector<float> w_row(size_t(N) * size_t(K));
  // Small dyadic values (exact in fp16) to test layout + slice indexing cleanly.
  for (auto& v : x_row) v = float(int(lcg(seed) % 9) - 4) * 0.25f;
  for (auto& v : w_row) v = float(int(lcg(seed) % 9) - 4) * 0.25f;

  // Pack x into [K/8][M][8].
  std::vector<float> x_npu(size_t(K) * size_t(M), 0.f);
  for (int t = 0; t < rows; ++t)
    for (int g = 0; g < K / 8; ++g)
      for (int c = 0; c < 8; ++c)
        x_npu[(size_t(g) * size_t(M) + size_t(t)) * 8 + size_t(c)] = x_row[size_t(t) * K + g * 8 + c];

  std::vector<float> ref(size_t(rows) * size_t(N), 0.f);
  for (int t = 0; t < rows; ++t)
    for (int n = 0; n < N; ++n) {
      float acc = 0.f;
      for (int c = 0; c < K; ++c) acc += x_row[size_t(t) * K + c] * w_row[size_t(n) * K + c];
      ref[size_t(t) * N + n] = acc;
    }

  const size_t stride = size_t(M) * size_t(N);
  std::vector<float> pd(size_t(plan.nb) * stride, 0.f);
  for (int b = 0; b < plan.nb; ++b) {
    const int k0 = plan.sliceOffset(b), kn = plan.sliceWidth(b, K);
    const float* x_slice = x_npu.data() + size_t(k0) * size_t(M);
    float* out_slice = pd.data() + size_t(b) * stride;
    for (int n = 0; n < N; ++n) {
      for (int t = 0; t < M; ++t) {
        float acc = 0.f;
        for (int g = 0; g < kn / 8; ++g) {
          const float* xg = x_slice + (size_t(g) * size_t(M) + size_t(t)) * 8;
          for (int c = 0; c < 8; ++c) acc += xg[c] * w_row[size_t(n) * K + k0 + g * 8 + c];
        }
        out_slice[(size_t(n / 8) * size_t(M) + size_t(t)) * 8 + size_t(n % 8)] = acc;
      }
    }
  }

  std::vector<float> got(size_t(rows) * size_t(N), 0.f);
  for (int g = 0; g < N / 8; ++g) {
    const size_t off = size_t(g) * size_t(M) * 8;
    for (int t = 0; t < rows; ++t) {
      for (int u = 0; u < 8; ++u) {
        float acc = pd[off + size_t(t) * 8 + size_t(u)];
        for (int bl = 1; bl < plan.nb; ++bl) acc += pd[size_t(bl) * stride + off + size_t(t) * 8 + size_t(u)];
        got[size_t(t) * N + g * 8 + u] = acc;
      }
    }
  }

  for (size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-4f);
}

int main() {
  testPlanEdgeCases();

  // w8: M=1 (decode) and M=64 (prefill block, full and partial tail), even and uneven K splits.
  testW8Accumulation(3584, 32, 1, 1);
  testW8Accumulation(3584, 32, 64, 64);
  testW8Accumulation(7680, 32, 1, 1);
  testW8Accumulation(7680, 32, 64, 23);
  testW8Accumulation(5120, 32, 64, 17);
  testW8Accumulation(2064, 32, 64, 5);

  // fp16: M=1 and M=64, even and uneven K splits.
  testFp16Accumulation(3584, 32, 1, 1);
  testFp16Accumulation(7680, 32, 64, 19);
  testFp16Accumulation(2064, 32, 64, 7);

  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("ksplit_test: all checks passed\n");
  return 0;
}

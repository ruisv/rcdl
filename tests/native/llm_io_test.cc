// The language-model engine's way in and out of the NPU's layouts (src/llm/qwen35.cc: toNpu8, zeroNpu8Tail,
// fromNpu32Tile, unpack4WithSumSq, addNormedWithRms, mlpGateW8, mlpGateW8Rows) against plain loops, bit by bit: every number of rows, ranges that start and end anywhere,
// layers split along K, and rows of zeros, denormals and infinities. Built with the library's flags:
// the additions must not become fused multiply-adds.
#include <cstdio>
#include <random>

#include "../../src/llm/qwen35.cc"

using namespace rcdl::llm;

static int failures = 0;
static void check(bool ok, const char* what, int a, int b, int c, int d) {
  if (!ok && failures++ < 20) std::printf("FAILED %s: %d %d %d %d\n", what, a, b, c, d);
}
static bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static std::mt19937 rng(11);
static float value(int kind) {
  static std::normal_distribution<float> nd;
  const float v = nd(rng);
  if (kind == 1) return 0.f;
  if (kind == 2) return v * 1e-39f;  // denormals
  if (kind == 3 && rng() % 61 == 0) return v < 0 ? -INFINITY : INFINITY;
  return v;
}
static std::vector<float> values(size_t n, int kind, float scale = 1.f) {
  std::vector<float> v(n);
  for (float& x : v) x = value(kind) * scale;
  return v;
}

static void quantize() {
  for (int M : {1, 2, 3, 4, 7, 16, 48, 64})
    for (int rows = 1; rows <= M; ++rows)
      for (int kind = 0; kind < 4; ++kind) {
        const int K = 16 * (1 + int(rng() % 5)), ld = K + 16 * int(rng() % 2);
        const auto x = values(size_t(rows) * ld, kind);
        for (int rep = 0; rep < 3; ++rep) {
          int t0 = 0, t1 = M;
          if (rep) t0 = int(rng() % unsigned(M)), t1 = t0 + int(rng() % unsigned(M - t0 + 1));
          std::vector<int8_t> got(size_t(M) * K, 0x55), want = got;
          std::vector<float> gs(size_t(M), 7.f), ws = gs;
          toNpu8(x.data(), ld, rows, M, K, got.data(), gs.data(), t0, t1);
          for (int t = t0; t < t1; ++t) {
            float m = 0.f;
            for (int k = 0; t < rows && k < K; ++k) m = std::max(m, std::fabs(x[size_t(t) * ld + k]));
            const float s = m > 0.f ? m / 127.f : 1.f, inv = 1.f / s;
            ws[size_t(t)] = t < rows ? s : 0.f;
            for (int k = 0; k < K; ++k) {
              float q = 0.f;
              if (t < rows) {
                q = x[size_t(t) * ld + k] * inv;
                q = std::isnan(q) ? 0.f : std::nearbyint(std::min(127.f, std::max(-127.f, q)));
              }
              want[(size_t(k / 16) * M + t) * 16 + k % 16] = int8_t(q);
            }
          }
          check(got == want && same(gs, ws), "toNpu8 M rows t0 t1", M, rows, t0, t1);
        }
      }
}

static void tail() {
  for (int M : {1, 2, 3, 4, 7, 16, 48, 64})
    for (int rows = 1; rows <= M; ++rows) {
      const int K = 48, from = std::min(M, (rows + 3) / 4 * 4);
      std::vector<int8_t> got(size_t(M) * K, 0x55), want = got;
      std::vector<float> gs(size_t(M), 7.f), ws = gs;
      zeroNpu8Tail(got.data(), gs.data(), rows, M, K);
      for (int t = from; t < M; ++t) {
        ws[size_t(t)] = 0.f;
        for (int k = 0; k < K; ++k) want[(size_t(k / 16) * M + t) * 16 + k % 16] = 0;
      }
      check(got == want && same(gs, ws), "zeroNpu8Tail M rows", M, rows, 0, 0);
    }
}

static void unpack() {
  for (int M : {1, 2, 3, 4, 16, 48, 64})
    for (int nb = 1; nb <= 4; ++nb)
      for (int rep = 0; rep < 60; ++rep) {
        const int N = 4 * (1 + int(rng() % 13)), ld = N + 4 * int(rng() % 3);
        const auto src = values(size_t(nb) * M * N, rep % 3, 5000.f);
        const auto xs = values(size_t(M), 0, 1e-3f), ws = values(size_t(N), 0, 1e-3f), h = values(size_t(M) * ld, 0);
        int t0 = 0, t1 = M;
        if (rep % 4) t0 = int(rng() % unsigned(M)), t1 = t0 + int(rng() % unsigned(M - t0 + 1));
        std::vector<float> set = h, add = h, want_set = h, want_add = h;
        fromNpu32Tile(src.data(), M, N, nb, xs.data(), ws.data(), set.data(), ld, t0, t1);
        fromNpu32Tile<true>(src.data(), M, N, nb, xs.data(), ws.data(), add.data(), ld, t0, t1);
        for (int t = t0; t < t1; ++t)
          for (int n = 0; n < N; ++n) {
            volatile float a = 0.f;  // (volatile: each operation rounded on its own)
            for (int b = 0; b < nb; ++b) {
              const float v = src[size_t(b) * M * N + (size_t(n / 4) * M + t) * 4 + n % 4];
              a = b ? a + v : v;
            }
            a = a * xs[size_t(t)];
            a = a * ws[size_t(n)];
            want_set[size_t(t) * ld + n] = a;
            want_add[size_t(t) * ld + n] = h[size_t(t) * ld + n] + a;
          }
        check(same(set, want_set), "fromNpu32Tile M N nb t0", M, N, nb, t0);
        check(same(add, want_add), "fromNpu32Tile added M N nb t0", M, N, nb, t0);
      }
}

// A sandwich norm: up to four rows and their sums of squares in one pass, then the norm added to the
// stream, against the rows converted first and normed by the kernel every other path takes.
static void normed() {
  const float eps = 1e-6f;
  for (int M : {1, 2, 3, 4, 16, 64})
    for (int nb = 1; nb <= 4; ++nb)
      for (int N : {16, 64, 256})
        for (int rep = 0; rep < 12; ++rep) {
          const auto src = values(size_t(nb) * M * N, rep % 3, 5000.f);
          const auto xs = values(size_t(M), 0, 1e-3f), ws = values(size_t(N), 0, 1e-3f), g = values(size_t(N), 0);
          const auto h = values(size_t(4) * N, 0);
          std::vector<float> s0(size_t(N), 1.f);
          for (float& s : s0) s = rng() % 2 ? 1.f : -1.f;
          const int tc = 1 + int(rng() % unsigned(std::min(4, M))), tb = int(rng() % unsigned(M - tc + 1));
          std::vector<float> buf(size_t(4) * N), all(size_t(M) * N);
          double ss[4];
          unpack4WithSumSq(src.data(), M, N, nb, xs.data(), ws.data(), buf.data(), tb, tc, ss);
          fromNpu32Tile(src.data(), M, N, nb, xs.data(), ws.data(), all.data(), N, tb, tb + tc);
          check(std::memcmp(buf.data(), &all[size_t(tb) * N], size_t(tc) * N * sizeof(float)) == 0,
                "unpack4WithSumSq M N nb tc", M, N, nb, tc);
          for (const bool turned : {false, true}) {
            std::vector<float> got = h, want = h, y = buf, z = all;
            for (int r = 0; r < tc; ++r) {
              const float f = 1.f / std::sqrt(float(ss[r] / N) + eps);
              addNormedWithRms(&got[size_t(r) * N], &y[size_t(r) * N], g.data(), s0.data(), N, f, turned);
              float *o = &want[size_t(r) * N], *x = &z[size_t(tb + r) * N];
              if (turned)
                cpu::addNormedRotated(o, x, g.data(), s0.data(), N, eps);
              else
                cpu::addNormedPlain(o, x, g.data(), N, eps);
            }
            check(same(got, want), "addNormedWithRms M N nb turned", M, N, nb, turned);
          }
        }
}

template <bool Gelu>
static void gate() {
  for (int M : {1, 2, 16, 64})
    for (int I : {4, 16, 20, 64}) {
      const auto acc = values(size_t(M) * 2 * I, 0, 4000.f), xs = values(size_t(M), 0, 1e-3f);
      const auto ws = values(size_t(2 * I), 0, 1e-1f);
      std::vector<float> block(size_t(M) * I), row = block, want = block;
      const int cut = int(rng() % unsigned(M + 1));
      mlpGateW8Rows<Gelu>(acc.data(), size_t(M), xs.data(), ws.data(), I, 0, cut, block.data());
      mlpGateW8Rows<Gelu>(acc.data(), size_t(M), xs.data(), ws.data(), I, cut, M, block.data());
      for (int t = 0; t < M; ++t) {
        mlpGateW8<Gelu>(acc.data() + size_t(t) * 4, size_t(M), xs[size_t(t)], ws.data(), I, &row[size_t(t) * I]);
        std::vector<float> gu(size_t(2 * I));
        for (int i = 0; i < 2 * I; ++i) {
          volatile float v = acc[(size_t(i / 4) * M + t) * 4 + i % 4] * xs[size_t(t)];
          gu[size_t(i)] = v * ws[size_t(i)];
        }
        mlpGateF32<Gelu>(gu.data(), I, &want[size_t(t) * I]);
      }
      check(same(block, want) && same(row, want), Gelu ? "gelu gate M I" : "silu gate M I", M, I, cut, 0);
    }
}

int main() {
  quantize();
  tail();
  unpack();
  normed();
  gate<false>();
  gate<true>();
  std::printf("%d failures\n", failures);
  return failures != 0;
}

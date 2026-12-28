// Native unit tests for src/npu/weight_pack.h: verifies bit-exact parity with
// the original scalar Conv2d::Impl::packWeights() loop across int8 (unsigned
// and signed), fp16, odd/unaligned shapes, per-channel zero points, K-split
// row strides, spatial kernels, single- vs multi-threaded execution, and
// group_offset tables. Compiles on x86_64 (scalar fallback) and aarch64 (NEON).
#include "weight_pack.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace rcdl::npu::weight_pack;

namespace {

int failures = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++failures;
  }
}

unsigned alignUp(unsigned v, unsigned a) { return (v + a - 1u) / a * a; }
unsigned divUp(unsigned v, unsigned d) { return (v + d - 1u) / d; }

// Exact reference implementation matching original Conv2d::Impl::packWeights().
size_t packReference(const Spec& s, const uint8_t* w, uint8_t* out,
                     std::vector<size_t>& group_offset) {
  const unsigned eb = unsigned(s.elemBytes());
  const unsigned kh = s.kh, kw = s.kw, IC = s.in_c;
  const size_t row_stride = s.rowStride();
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w);
  uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
  size_t n = 0;
  auto put = [&](int v8, uint16_t v16) {
    if (s.fp16)
      out16[n++] = v16;
    else
      out[n++] = uint8_t(int8_t(v8));
  };
  group_offset.clear();
  for (unsigned oc1 = 0; oc1 < divUp(s.oc_count, s.wa); ++oc1) {
    group_offset.push_back(size_t(n) * eb);
    for (unsigned ic1 = 0; ic1 < s.ic1_n; ++ic1)
      for (unsigned y = 0; y < kh; ++y)
        for (unsigned x = 0; x < kw; ++x)
          for (unsigned oc2 = 0; oc2 < s.oc2_n; ++oc2)
            for (unsigned ic2 = 0; ic2 < s.ic2_n; ++ic2) {
              const unsigned oc = oc1 * s.wa + oc2;
              const unsigned ic = ic1 * s.groups + ic2;
              if (s.out_c > 2 && oc >= alignUp(s.out_c, 2)) continue;
              if (oc >= s.out_c) {
                if (ic < s.w_c) put(0, 0);  // (as wide as the other kernels)
              } else if (ic >= IC) {
                if (ic < s.w_c) put(s.wzp(oc) - 0x80, 0);
              } else {
                const size_t idx = size_t(oc) * row_stride + (size_t(y) * kw + x) * IC + ic;
                if (s.fp16)
                  put(0, w16[idx]);
                else
                  put(s.signed_int8 ? int(int8_t(w[idx])) : int(w[idx]) - 0x80, 0);
              }
            }
  }
  return size_t(n) * eb;
}

Spec makeSpec(bool fp16, bool signed_int8, unsigned kh, unsigned kw, unsigned in_c,
              unsigned out_c, size_t row_stride, const std::vector<int>& wzp_vec,
              unsigned threads) {
  Spec s;
  s.fp16 = fp16;
  s.signed_int8 = signed_int8;
  s.kh = kh;
  s.kw = kw;
  s.in_c = in_c;
  s.out_c = out_c;
  s.row_stride = row_stride;
  const unsigned fa = fp16 ? 8u : 16u;
  s.wa = fp16 ? 16u : 32u;
  const unsigned in_c_aligned = alignUp(std::max(in_c, fa), fa);
  s.w_c = in_c_aligned;
  if (fp16 && (s.w_c / 8u) % 4u == 3u) s.w_c += 8u;
  s.groups = 32u;
  s.oc_count = alignUp(out_c, 2u);
  s.ic1_n = divUp(s.w_c, s.groups);
  s.ic2_n = std::min(s.w_c, s.groups);
  s.oc2_n = std::min(s.oc_count, s.wa);
  s.default_wzp = 128;
  if (!wzp_vec.empty()) {
    s.wzp_per_oc = wzp_vec.data();
    s.wzp_count = wzp_vec.size();
  }
  s.out_capacity = size_t(s.oc_count) * kh * kw * s.ic1_n * s.ic2_n * s.elemBytes();
  s.threads = threads;
  return s;
}

void runCase(std::mt19937& rng, bool fp16, unsigned kh, unsigned kw, unsigned in_c,
             unsigned out_c, size_t extra_stride, bool per_oc_zp, unsigned threads) {
  const size_t row_stride = extra_stride ? size_t(kh) * kw * in_c + extra_stride : 0;
  const size_t actual_stride = row_stride ? row_stride : size_t(kh) * kw * in_c;
  std::vector<int> wzp_vec;
  if (!fp16 && per_oc_zp) {
    wzp_vec.resize(out_c);
    for (unsigned oc = 0; oc < out_c; ++oc) wzp_vec[oc] = int(rng() & 0xffu);
  }
  Spec su = makeSpec(fp16, false, kh, kw, in_c, out_c, row_stride, wzp_vec, threads);
  std::vector<uint8_t> src_u(size_t(out_c) * actual_stride * su.elemBytes());
  for (uint8_t& b : src_u) b = uint8_t(rng() & 0xffu);

  const uint8_t sentinel = 0xA5;
  std::vector<uint8_t> ref_buf(su.out_capacity, sentinel);
  std::vector<uint8_t> got_buf(su.out_capacity, sentinel);
  std::vector<size_t> ref_off, got_off;

  const size_t ref_n = packReference(su, src_u.data(), ref_buf.data(), ref_off);
  const size_t got_n = packRegular(su, src_u.data(), got_buf.data(), got_off);
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "fp16=%d k=%ux%u in=%u out=%u stride=%zu pc_zp=%d th=%u",
                int(fp16), kh, kw, in_c, out_c, row_stride, int(per_oc_zp), threads);
  check(ref_n == got_n, msg);
  check(ref_off == got_off, msg);
  check(std::memcmp(ref_buf.data(), got_buf.data(), su.out_capacity) == 0, msg);

  if (!fp16 && !per_oc_zp) {
    // Signed int8 path must match unsigned int8 with offset128 bit-for-bit.
    std::vector<uint8_t> src_s(src_u.size());
    for (size_t i = 0; i < src_u.size(); ++i) src_s[i] = uint8_t(src_u[i] ^ 0x80u);
    Spec ss = makeSpec(false, true, kh, kw, in_c, out_c, row_stride, {}, threads);
    std::vector<uint8_t> got_s(ss.out_capacity, sentinel);
    std::vector<size_t> got_s_off;
    const size_t got_sn = packRegular(ss, src_s.data(), got_s.data(), got_s_off);
    check(ref_n == got_sn, "signed length");
    check(ref_off == got_s_off, "signed group_offset");
    check(std::memcmp(ref_buf.data(), got_s.data(), ss.out_capacity) == 0, "signed parity");
  }
}

void testAllShapes() {
  std::mt19937 rng(12345);
  // 1x1 int8 shapes covering 4-tile, 2-tile, 1-tile, and tail paths.
  for (unsigned in_c : {2u, 15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u, 64u, 96u, 128u, 129u, 160u, 224u, 255u, 256u}) {
    for (unsigned out_c : {1u, 2u, 3u, 5u, 31u, 32u, 33u, 63u, 64u, 65u}) {
      runCase(rng, false, 1, 1, in_c, out_c, 0, false, 1);
      if (in_c % 32u == 0u || in_c == 47u) runCase(rng, false, 1, 1, in_c, out_c, 0, true, 1);
    }
  }
  // Strided 1x1 slices (K-split path).
  for (unsigned in_c : {32u, 47u, 64u, 128u, 160u, 256u}) {
    for (unsigned out_c : {31u, 32u, 64u, 96u}) {
      runCase(rng, false, 1, 1, in_c, out_c, 19, false, 1);
      runCase(rng, false, 1, 1, in_c, out_c, 128, false, 4);
    }
  }
  // Spatial kernels (int8).
  for (auto [kh, kw] : {std::pair{3u, 3u}, {1u, 7u}, {5u, 3u}}) {
    for (unsigned in_c : {2u, 15u, 32u, 49u, 64u}) {
      for (unsigned out_c : {1u, 3u, 32u, 35u}) {
        runCase(rng, false, kh, kw, in_c, out_c, 0, (out_c == 35u), 1);
      }
    }
  }
  // fp16 including (w_c/8)%4 == 3 padding (in_c=24, 56).
  for (unsigned in_c : {1u, 7u, 8u, 24u, 32u, 56u, 64u}) {
    for (unsigned out_c : {1u, 2u, 3u, 15u, 16u, 17u, 32u}) {
      runCase(rng, true, 1, 1, in_c, out_c, 0, false, 1);
      runCase(rng, true, 3, 3, in_c, out_c, 0, false, 1);
    }
  }
  // Multi-threaded large buffer (>= 256 KB to trigger parallel worker pool).
  for (unsigned th : {1u, 2u, 4u, 8u, 0u}) {
    runCase(rng, false, 1, 1, 512, 512, 0, false, th);    // 256 KB exact
    runCase(rng, false, 1, 1, 512, 513, 64, false, th);   // strided + odd OC
    runCase(rng, false, 1, 1, 520, 512, 0, true, th);     // tail IC + per-oc zp
    runCase(rng, true, 1, 1, 256, 512, 0, false, th);     // fp16 parallel
  }
}

void testRk3576RegularParity() {
  std::mt19937 rng(67890);
  // RK3576 f32out uses oc_n = alignUp(OC, 32u) and ic_n = alignUp(max(IC, 16u), 16u).
  // Fast path applies when oc_n == OC || ic_n % 32 == 0 || ic_n <= 32.
  for (bool f32out : {true, false}) {
    for (unsigned in_c : {16u, 32u, 64u, 128u, 192u}) {
      for (unsigned out_c : {32u, 64u, 100u, 1000u}) {
        for (size_t extra_stride : {size_t(0), size_t(37)}) {
          for (bool signed_int8 : {false, true}) {
            const unsigned ic_n = alignUp(std::max(in_c, 16u), 16u);
            const unsigned oc_n = alignUp(out_c, f32out ? 32u : 2u);
            const size_t row_stride = extra_stride ? size_t(in_c) + extra_stride : 0;
            const size_t actual_stride = row_stride ? row_stride : size_t(in_c);
            const size_t size = size_t(oc_n) * ic_n;

            std::vector<uint8_t> w(size_t(out_c) * actual_stride);
            for (uint8_t& b : w) b = uint8_t(rng() & 0xffu);

            std::vector<uint8_t> ref(size, 0xA5);
            size_t n = 0;
            for (unsigned o0 = 0; o0 < oc_n; o0 += 32u)
              for (unsigned c0 = 0; c0 < ic_n; c0 += 32u)
                for (unsigned oc = o0; oc < std::min(o0 + 32u, oc_n); ++oc)
                  for (unsigned ic = c0; ic < std::min(c0 + 32u, ic_n); ++ic) {
                    const int v = oc >= out_c ? 0
                                  : (ic < in_c ? (signed_int8 ? int(int8_t(w[size_t(oc) * actual_stride + ic]))
                                                              : int(w[size_t(oc) * actual_stride + ic]) - 0x80)
                                               : 0);
                    ref[n++] = uint8_t(int8_t(v));
                  }

            Spec s;
            s.fp16 = false;
            s.signed_int8 = signed_int8;
            s.kh = 1;
            s.kw = 1;
            s.in_c = in_c;
            s.out_c = out_c;
            s.w_c = ic_n;
            s.wa = 32u;
            s.groups = 32u;
            s.ic1_n = divUp(ic_n, 32u);
            s.ic2_n = std::min(ic_n, 32u);
            s.oc_count = oc_n;
            s.oc2_n = std::min(oc_n, 32u);
            s.row_stride = row_stride;
            s.default_wzp = 128;
            s.out_capacity = size;
            s.threads = (out_c == 1000u) ? 4u : 1u;

            std::vector<uint8_t> got(size, 0x5A);
            std::vector<size_t> off;
            const size_t written = packRegular(s, w.data(), got.data(), off);
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "rk3576 f32=%d in=%u out=%u stride=%zu signed=%d",
                          int(f32out), in_c, out_c, row_stride, int(signed_int8));
            check(n == size, msg);
            check(written == size, msg);
            check(std::memcmp(ref.data(), got.data(), size) == 0, msg);
          }
        }
      }
    }
  }
}

// Where the engine reads each weight, written down as a formula and not as the
// packing loops: kernels in groups of `wa` (an odd count made even), input
// channels in groups of 32 (the last one as wide as w_c leaves it), then
// kernel position, kernel, channel. Every kernel is w_c channels wide, also the
// one that makes the count even. All remainders of the input and output counts.
void testLayoutFormula() {
  std::mt19937 rng(4711);
  for (bool fp16 : {false, true})
    for (auto [kh, kw] : {std::pair{1u, 1u}, {3u, 3u}, {1u, 7u}, {5u, 2u}})
      for (unsigned in_c = 1; in_c <= 100; ++in_c)
        for (unsigned out_c : {1u, 2u, 3u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u, 55u, 64u, 65u}) {
          const Spec s = makeSpec(fp16, false, kh, kw, in_c, out_c, 0, {}, 1);
          const size_t taps = size_t(kh) * kw, eb = s.elemBytes(), n = size_t(s.oc_count) * taps * s.w_c;
          std::vector<uint8_t> w(size_t(out_c) * taps * in_c * eb);
          for (uint8_t& b : w) b = uint8_t(rng() & 0xffu);
          std::vector<uint8_t> want(n * eb, 0), got(s.out_capacity, 0x5A);
          for (unsigned oc = 0; oc < s.oc_count; ++oc)
            for (size_t tap = 0; tap < taps; ++tap)
              for (unsigned ic = 0; ic < in_c && oc < out_c; ++ic) {
                const unsigned first = oc / s.wa * s.wa, kernels = std::min(s.wa, s.oc_count - first);
                const unsigned c0 = ic / 32u * 32u, wide = std::min(32u, s.w_c - c0);
                const size_t at = first * taps * s.w_c + c0 * taps * kernels + (tap * kernels + (oc - first)) * wide + (ic - c0);
                const size_t from = (size_t(oc) * taps + tap) * in_c + ic;
                if (fp16)
                  std::memcpy(&want[at * 2], &w[from * 2], 2);
                else
                  want[at] = uint8_t(w[from] ^ 0x80u);
              }
          std::vector<size_t> off;
          const size_t written = packRegular(s, w.data(), got.data(), off);
          char msg[128];
          std::snprintf(msg, sizeof(msg), "formula fp16=%d k=%ux%u in=%u out=%u", int(fp16), kh, kw, in_c, out_c);
          check(written == n * eb, msg);
          check(std::memcmp(want.data(), got.data(), n * eb) == 0, msg);
        }
}

void testInt4Parity() {
  std::mt19937 rng(54321);
  auto packInt4Ref = [](const Spec& s, const uint8_t* w, uint8_t* out,
                        std::vector<size_t>& group_offset) -> size_t {
    const size_t row_stride = s.rowStride();
    size_t n = 0;
    auto put = [&](int v8) {
      uint8_t& b = out[n / 2];
      b = (n & 1) ? uint8_t((b & 0x0f) | ((v8 & 0xf) << 4)) : uint8_t(v8 & 0xf);
      ++n;
    };
    group_offset.clear();
    for (unsigned oc1 = 0; oc1 < divUp(s.oc_count, s.wa); ++oc1) {
      group_offset.push_back(n / 2);
      for (unsigned ic1 = 0; ic1 < s.ic1_n; ++ic1)
        for (unsigned oc2 = 0; oc2 < s.oc2_n; ++oc2)
          for (unsigned ic2 = 0; ic2 < s.ic2_n; ++ic2) {
            const unsigned oc = oc1 * s.wa + oc2;
            const unsigned ic = ic1 * s.groups + ic2;
            if (s.out_c > 2 && oc >= s.oc_count) continue;
            if (oc >= s.out_c) {
              put(0);
            } else {
              const size_t idx = size_t(oc) * row_stride + ic;
              put(s.signed_int8 ? int(int8_t(w[idx])) : int(w[idx]) - 0x80);
            }
          }
    }
    return n / 2;
  };

  auto runInt4 = [&](unsigned wa, unsigned in_c, unsigned out_c, size_t extra_stride,
                     unsigned threads) {
    const size_t row_stride = extra_stride ? size_t(in_c) + extra_stride : 0;
    const size_t actual_stride = row_stride ? row_stride : size_t(in_c);
    Spec s;
    s.fp16 = false;
    s.signed_int8 = false;
    s.kh = 1;
    s.kw = 1;
    s.in_c = in_c;
    s.out_c = out_c;
    s.w_c = in_c;
    s.wa = wa;
    s.groups = 32u;
    s.ic1_n = in_c / 32u;
    s.ic2_n = 32u;
    s.oc_count = alignUp(out_c, 4u);
    s.oc2_n = std::min(s.oc_count, s.wa);
    s.row_stride = row_stride;
    s.default_wzp = 128;
    s.out_capacity = size_t(s.oc_count) * in_c / 2u;
    s.threads = threads;

    std::vector<uint8_t> src_u(size_t(out_c) * actual_stride);
    for (uint8_t& b : src_u) b = uint8_t(120 + int(rng() % 16u));  // [120..135]

    const uint8_t sentinel = 0xA5;
    std::vector<uint8_t> ref_buf(s.out_capacity, sentinel);
    std::vector<uint8_t> got_buf(s.out_capacity, sentinel);
    std::vector<size_t> ref_off, got_off;

    const size_t ref_n = packInt4Ref(s, src_u.data(), ref_buf.data(), ref_off);
    const size_t got_n = packInt4(s, src_u.data(), got_buf.data(), got_off);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "int4 wa=%u in=%u out=%u stride=%zu th=%u",
                  wa, in_c, out_c, row_stride, threads);
    check(ref_n == got_n, msg);
    check(ref_off == got_off, msg);
    check(std::memcmp(ref_buf.data(), got_buf.data(), s.out_capacity) == 0, msg);

    // Signed int8 [-8..7] must pack identically to unsigned [120..135].
    std::vector<uint8_t> src_s(src_u.size());
    for (size_t i = 0; i < src_u.size(); ++i) src_s[i] = uint8_t(int(src_u[i]) - 128);
    s.signed_int8 = true;
    std::vector<uint8_t> got_s(s.out_capacity, sentinel);
    std::vector<size_t> got_s_off;
    const size_t got_sn = packInt4(s, src_s.data(), got_s.data(), got_s_off);
    check(ref_n == got_sn, "int4 signed length");
    check(ref_off == got_s_off, "int4 signed group_offset");
    check(std::memcmp(ref_buf.data(), got_s.data(), s.out_capacity) == 0, "int4 signed parity");
  };

  for (unsigned wa : {16u, 32u}) {
    for (unsigned in_c : {32u, 64u, 128u, 256u}) {
      for (unsigned out_c : {1u, 2u, 3u, 15u, 16u, 17u, 32u, 33u, 64u}) {
        runInt4(wa, in_c, out_c, 0, 1);
      }
    }
    runInt4(wa, 128, 33, 64, 1);
  }
  // Multi-threaded large buffer (>= 256 KB to trigger parallel worker pool).
  for (unsigned th : {1u, 2u, 4u, 8u, 0u}) {
    runInt4(16u, 512, 1024, 0, th);
    runInt4(16u, 512, 1025, 128, th);
    runInt4(32u, 512, 1024, 64, th);
  }
}

void testOverflowGuard() {
  Spec s = makeSpec(false, true, 1, 1, 64, 64, 0, {}, 1);
  s.out_capacity -= 1;
  std::vector<uint8_t> src(64 * 64, 0), dst(s.out_capacity, 0);
  std::vector<size_t> off;
  check(packRegular(s, src.data(), dst.data(), off) > s.out_capacity, "overflow guard");

  Spec s4 = s;
  s4.wa = 16u;
  s4.oc2_n = 16u;
  s4.out_capacity = 64 * 64 / 2 - 1;
  std::vector<uint8_t> dst4(s4.out_capacity, 0);
  check(packInt4(s4, src.data(), dst4.data(), off) > s4.out_capacity, "int4 overflow guard");
}

}  // namespace

int main() {
  testAllShapes();
  testRk3576RegularParity();
  testLayoutFormula();
  testInt4Parity();
  testOverflowGuard();
  if (failures) {
    std::fprintf(stderr, "npu_weight_pack_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("npu_weight_pack_test: OK\n");
  return 0;
}

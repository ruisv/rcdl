// SPDX-License-Identifier: Apache-2.0
//
// Parallel, NEON-accelerated (with portable scalar fallback) weight packing for
// regular convolutions (int8 and fp16/bf16; the RK3576's int8 too). Produces the exact
// byte-for-byte layout of Conv2d::Impl::packWeights() while processing full
// cache lines per input row and parallelizing across output-channel groups.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rcdl::npu::weight_pack {

struct Spec {
  bool fp16 = false;
  bool signed_int8 = false;  // int8 weights already in [ -128, 127 ] (uint8 - 0x80)
  unsigned kh = 1;
  unsigned kw = 1;
  unsigned in_c = 0;
  unsigned out_c = 0;
  unsigned w_c = 0;
  unsigned wa = 32;
  unsigned groups = 32;
  unsigned ic1_n = 0;
  unsigned ic2_n = 0;
  unsigned oc_count = 0;
  unsigned oc2_n = 0;
  size_t row_stride = 0;  // in elements; 0 = kh * kw * in_c
  int default_wzp = 128;
  const int* wzp_per_oc = nullptr;  // optional length >= out_c
  size_t wzp_count = 0;
  size_t out_capacity = 0;  // in bytes
  unsigned threads = 0;     // 0 = auto, 1 = single-threaded

  int wzp(unsigned oc) const {
    return (wzp_per_oc && oc < wzp_count) ? wzp_per_oc[oc] : default_wzp;
  }
  size_t elemBytes() const { return fp16 ? 2u : 1u; }
  size_t rowStride() const {
    return row_stride ? row_stride : size_t(kh) * size_t(kw) * size_t(in_c);
  }
};

inline void copyInt8Row32(uint8_t* dst, const uint8_t* src, bool signed_int8) {
  if (signed_int8) {
    std::memcpy(dst, src, 32);
    return;
  }
#if defined(__aarch64__)
  const uint8x16_t mask = vdupq_n_u8(0x80);
  vst1q_u8(dst, veorq_u8(vld1q_u8(src), mask));
  vst1q_u8(dst + 16, veorq_u8(vld1q_u8(src + 16), mask));
#else
  for (unsigned i = 0; i < 32; ++i) dst[i] = uint8_t(src[i] ^ 0x80u);
#endif
}

inline void copyInt8RowN(uint8_t* dst, const uint8_t* src, unsigned n, bool signed_int8) {
  if (signed_int8) {
    std::memcpy(dst, src, n);
    return;
  }
  unsigned i = 0;
#if defined(__aarch64__)
  const uint8x16_t mask = vdupq_n_u8(0x80);
  for (; i + 16 <= n; i += 16) vst1q_u8(dst + i, veorq_u8(vld1q_u8(src + i), mask));
#endif
  for (; i < n; ++i) dst[i] = uint8_t(src[i] ^ 0x80u);
}

inline void packInt8Tile4x32(uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3,
                              const uint8_t* w, unsigned oc_start, size_t row_stride,
                              unsigned ic_off, bool signed_int8) {
#if defined(__aarch64__)
  const uint8x16_t mask = vdupq_n_u8(0x80);
  for (unsigned oc2 = 0; oc2 < 32; ++oc2) {
    const uint8_t* src = w + size_t(oc_start + oc2) * row_stride + ic_off;
    uint8x16_t v0 = vld1q_u8(src);
    uint8x16_t v1 = vld1q_u8(src + 16);
    uint8x16_t v2 = vld1q_u8(src + 32);
    uint8x16_t v3 = vld1q_u8(src + 48);
    uint8x16_t v4 = vld1q_u8(src + 64);
    uint8x16_t v5 = vld1q_u8(src + 80);
    uint8x16_t v6 = vld1q_u8(src + 96);
    uint8x16_t v7 = vld1q_u8(src + 112);
    if (!signed_int8) {
      v0 = veorq_u8(v0, mask);
      v1 = veorq_u8(v1, mask);
      v2 = veorq_u8(v2, mask);
      v3 = veorq_u8(v3, mask);
      v4 = veorq_u8(v4, mask);
      v5 = veorq_u8(v5, mask);
      v6 = veorq_u8(v6, mask);
      v7 = veorq_u8(v7, mask);
    }
    const size_t o = size_t(oc2) * 32;
    vst1q_u8(dst0 + o, v0);
    vst1q_u8(dst0 + o + 16, v1);
    vst1q_u8(dst1 + o, v2);
    vst1q_u8(dst1 + o + 16, v3);
    vst1q_u8(dst2 + o, v4);
    vst1q_u8(dst2 + o + 16, v5);
    vst1q_u8(dst3 + o, v6);
    vst1q_u8(dst3 + o + 16, v7);
  }
#else
  for (unsigned oc2 = 0; oc2 < 32; ++oc2) {
    const uint8_t* src = w + size_t(oc_start + oc2) * row_stride + ic_off;
    const size_t o = size_t(oc2) * 32;
    copyInt8Row32(dst0 + o, src, signed_int8);
    copyInt8Row32(dst1 + o, src + 32, signed_int8);
    copyInt8Row32(dst2 + o, src + 64, signed_int8);
    copyInt8Row32(dst3 + o, src + 96, signed_int8);
  }
#endif
}

inline void packInt8Tile2x32(uint8_t* dst0, uint8_t* dst1, const uint8_t* w,
                              unsigned oc_start, size_t row_stride, unsigned ic_off,
                              bool signed_int8) {
#if defined(__aarch64__)
  const uint8x16_t mask = vdupq_n_u8(0x80);
  for (unsigned oc2 = 0; oc2 < 32; ++oc2) {
    const uint8_t* src = w + size_t(oc_start + oc2) * row_stride + ic_off;
    uint8x16_t v0 = vld1q_u8(src);
    uint8x16_t v1 = vld1q_u8(src + 16);
    uint8x16_t v2 = vld1q_u8(src + 32);
    uint8x16_t v3 = vld1q_u8(src + 48);
    if (!signed_int8) {
      v0 = veorq_u8(v0, mask);
      v1 = veorq_u8(v1, mask);
      v2 = veorq_u8(v2, mask);
      v3 = veorq_u8(v3, mask);
    }
    const size_t o = size_t(oc2) * 32;
    vst1q_u8(dst0 + o, v0);
    vst1q_u8(dst0 + o + 16, v1);
    vst1q_u8(dst1 + o, v2);
    vst1q_u8(dst1 + o + 16, v3);
  }
#else
  for (unsigned oc2 = 0; oc2 < 32; ++oc2) {
    const uint8_t* src = w + size_t(oc_start + oc2) * row_stride + ic_off;
    const size_t o = size_t(oc2) * 32;
    copyInt8Row32(dst0 + o, src, signed_int8);
    copyInt8Row32(dst1 + o, src + 32, signed_int8);
  }
#endif
}

inline void packGroupRegular(const Spec& s, unsigned oc1, const uint8_t* w, uint8_t* group_out) {
  const unsigned oc_start = oc1 * s.wa;
  const unsigned oc_end = std::min(oc_start + s.wa, s.oc_count);
  const unsigned oc2_valid = oc_end - oc_start;
  const size_t row_stride = s.rowStride();
  const size_t eb = s.elemBytes();

  // Fast path for 1x1 full 32x32 int8 tiles (covers transformer projections and heads).
  if (!s.fp16 && s.kh == 1 && s.kw == 1 && s.groups == 32 && s.ic2_n == 32 && oc2_valid == 32 &&
      oc_end <= s.out_c) {
    unsigned ic1 = 0;
    const unsigned full_ic1 = s.in_c / 32u;
    for (; ic1 + 4 <= full_ic1; ic1 += 4) {
      uint8_t* base = group_out + size_t(ic1) * 1024u;
      packInt8Tile4x32(base, base + 1024u, base + 2048u, base + 3072u, w, oc_start, row_stride,
                        ic1 * 32u, s.signed_int8);
    }
    for (; ic1 + 2 <= full_ic1; ic1 += 2) {
      uint8_t* base = group_out + size_t(ic1) * 1024u;
      packInt8Tile2x32(base, base + 1024u, w, oc_start, row_stride, ic1 * 32u, s.signed_int8);
    }
    for (; ic1 < full_ic1; ++ic1) {
      uint8_t* dst = group_out + size_t(ic1) * 1024u;
      const unsigned ic_off = ic1 * 32u;
      for (unsigned oc2 = 0; oc2 < 32; ++oc2)
        copyInt8Row32(dst + size_t(oc2) * 32u, w + size_t(oc_start + oc2) * row_stride + ic_off,
                      s.signed_int8);
    }
    if (ic1 < s.ic1_n) {
      uint8_t* p = group_out + size_t(ic1) * 1024u;
      for (; ic1 < s.ic1_n; ++ic1) {
        const unsigned ic_base = ic1 * 32u;
        const unsigned ic_keep = ic_base < s.w_c ? std::min(32u, s.w_c - ic_base) : 0u;
        const unsigned ic_real = ic_base < s.in_c ? std::min(ic_keep, s.in_c - ic_base) : 0u;
        for (unsigned oc2 = 0; oc2 < 32; ++oc2) {
          const unsigned oc = oc_start + oc2;
          if (ic_real)
            copyInt8RowN(p, w + size_t(oc) * row_stride + ic_base, ic_real, s.signed_int8);
          if (ic_keep > ic_real)
            std::memset(p + ic_real, uint8_t(s.wzp(oc) - 0x80), ic_keep - ic_real);
          p += ic_keep;
        }
      }
    }
    return;
  }

  // General regular (non-depthwise, non-int4) packing: exact match with the scalar loop.
  uint8_t* p = group_out;
  for (unsigned ic1 = 0; ic1 < s.ic1_n; ++ic1) {
    const unsigned ic_base = ic1 * s.groups;
    const unsigned ic_keep = ic_base < s.w_c ? std::min(s.ic2_n, s.w_c - ic_base) : 0u;
    const unsigned ic_real = ic_base < s.in_c ? std::min(ic_keep, s.in_c - ic_base) : 0u;
    for (unsigned y = 0; y < s.kh; ++y) {
      for (unsigned x = 0; x < s.kw; ++x) {
        const size_t tap_off = (size_t(y) * s.kw + x) * s.in_c + ic_base;
        for (unsigned oc2 = 0; oc2 < oc2_valid; ++oc2) {
          const unsigned oc = oc_start + oc2;
          if (oc >= s.out_c) {
            // (as wide as the others: the engine reads every kernel w_c channels wide)
            std::memset(p, 0, size_t(ic_keep) * eb);
            p += size_t(ic_keep) * eb;
            continue;
          }
          const size_t src_off = size_t(oc) * row_stride + tap_off;
          if (ic_real) {
            if (s.fp16) {
              std::memcpy(p, w + src_off * 2u, size_t(ic_real) * 2u);
            } else if (ic_real == 32u) {
              copyInt8Row32(p, w + src_off, s.signed_int8);
            } else {
              copyInt8RowN(p, w + src_off, ic_real, s.signed_int8);
            }
          }
          if (ic_keep > ic_real) {
            const uint8_t pad = s.fp16 ? 0u : uint8_t(s.wzp(oc) - 0x80);
            std::memset(p + size_t(ic_real) * eb, pad, size_t(ic_keep - ic_real) * eb);
          }
          p += size_t(ic_keep) * eb;
        }
      }
    }
  }
}

/// Computes `group_offset` and packs all non-depthwise, non-int4 groups.
/// Returns total bytes written (guaranteed <= spec.out_capacity, else > out_capacity).
inline size_t packRegular(const Spec& s, const uint8_t* w, uint8_t* out,
                          std::vector<size_t>& group_offset) {
  const unsigned n_groups = (s.oc_count + s.wa - 1u) / s.wa;
  group_offset.resize(n_groups);
  const size_t eb = s.elemBytes();
  size_t byte_off = 0;
  for (unsigned oc1 = 0; oc1 < n_groups; ++oc1) {
    group_offset[oc1] = byte_off;
    const unsigned oc_start = oc1 * s.wa;
    const unsigned oc_end = std::min(oc_start + s.wa, s.oc_count);
    const size_t group_elems =
        size_t(s.kh) * size_t(s.kw) *
        size_t(oc_end - oc_start) * size_t(s.w_c);
    byte_off += group_elems * eb;
  }
  if (byte_off > s.out_capacity) return byte_off;

  unsigned threads = s.threads;
  if (threads == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    threads = hw ? std::min(hw, 8u) : 1u;
  }
  // Avoid thread-launch overhead on small layers.
  constexpr size_t kMinParallelBytes = size_t(256) * 1024u;
  if (threads <= 1 || n_groups < 2 || byte_off < kMinParallelBytes) {
    for (unsigned oc1 = 0; oc1 < n_groups; ++oc1)
      packGroupRegular(s, oc1, w, out + group_offset[oc1]);
    return byte_off;
  }

  threads = std::min(threads, n_groups);
  const unsigned chunk = std::max(1u, std::min(4u, n_groups / (threads * 4u)));
  std::atomic<unsigned> next{0};
  auto worker = [&] {
    for (;;) {
      const unsigned g0 = next.fetch_add(chunk, std::memory_order_relaxed);
      if (g0 >= n_groups) break;
      const unsigned g1 = std::min(g0 + chunk, n_groups);
      for (unsigned oc1 = g0; oc1 < g1; ++oc1)
        packGroupRegular(s, oc1, w, out + group_offset[oc1]);
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  try {
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
  } catch (const std::system_error&) {  // (no more threads to be had: the ones there are do it all)
  }
  worker();
  for (std::thread& th : pool) th.join();
  return byte_off;
}

/// Packs one 32-channel row of int4 weights (each element in [-8, 7] if signed_int8, or
/// [120, 135] with zero_point 128 otherwise; low 4 bits are identical in both cases) into 16
/// bytes: even channels in low nibbles, odd channels in high nibbles.
inline void packInt4Row32(uint8_t* dst, const uint8_t* src) {
#if defined(__aarch64__)
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  const uint8x16_t u0 = vandq_u8(vld1q_u8(src), mask0f);
  const uint8x16_t u1 = vandq_u8(vld1q_u8(src + 16), mask0f);
  vst1q_u8(dst, vorrq_u8(vuzp1q_u8(u0, u1), vshlq_n_u8(vuzp2q_u8(u0, u1), 4)));
#else
  for (unsigned i = 0; i < 16; ++i)
    dst[i] = uint8_t((src[2 * i] & 0x0fu) | ((src[2 * i + 1] & 0x0fu) << 4));
#endif
}

inline void packGroupInt4(const Spec& s, unsigned oc1, const uint8_t* w, uint8_t* group_out) {
  const unsigned oc_start = oc1 * s.wa;
  const unsigned oc_end = std::min(oc_start + s.wa, s.oc_count);
  const unsigned oc2_valid = oc_end - oc_start;
  const size_t row_stride = s.rowStride();
  const unsigned full_ic1 = s.in_c / 32u;
  for (unsigned ic1 = 0; ic1 < full_ic1; ++ic1) {
    uint8_t* base = group_out + size_t(ic1) * size_t(oc2_valid) * 16u;
    const unsigned ic_off = ic1 * 32u;
    for (unsigned oc2 = 0; oc2 < oc2_valid; ++oc2) {
      const unsigned oc = oc_start + oc2;
      uint8_t* dst = base + size_t(oc2) * 16u;
      if (oc >= s.out_c) {
        std::memset(dst, 0, 16);
      } else {
        packInt4Row32(dst, w + size_t(oc) * row_stride + ic_off);
      }
    }
  }
}

/// Parallel NEON weight packing for 1x1 non-depthwise int4 convolutions with in_c == w_c a
/// multiple of 32. Returns total bytes written (guaranteed <= spec.out_capacity, else > out_capacity).
inline size_t packInt4(const Spec& s, const uint8_t* w, uint8_t* out,
                       std::vector<size_t>& group_offset) {
  const unsigned n_groups = (s.oc_count + s.wa - 1u) / s.wa;
  group_offset.resize(n_groups);
  size_t byte_off = 0;
  for (unsigned oc1 = 0; oc1 < n_groups; ++oc1) {
    group_offset[oc1] = byte_off;
    const unsigned oc_start = oc1 * s.wa;
    const unsigned oc2_valid = std::min(oc_start + s.wa, s.oc_count) - oc_start;
    byte_off += size_t(s.ic1_n) * size_t(oc2_valid) * 16u;
  }
  if (byte_off > s.out_capacity) return byte_off;

  unsigned threads = s.threads;
  if (threads == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    threads = hw ? std::min(hw, 8u) : 1u;
  }
  constexpr size_t kMinParallelBytes = size_t(128) * 1024u;
  if (threads <= 1 || n_groups < 2 || byte_off < kMinParallelBytes) {
    for (unsigned oc1 = 0; oc1 < n_groups; ++oc1)
      packGroupInt4(s, oc1, w, out + group_offset[oc1]);
    return byte_off;
  }

  threads = std::min(threads, n_groups);
  const unsigned chunk = std::max(1u, std::min(4u, n_groups / (threads * 4u)));
  std::atomic<unsigned> next{0};
  auto worker = [&] {
    for (;;) {
      const unsigned g0 = next.fetch_add(chunk, std::memory_order_relaxed);
      if (g0 >= n_groups) break;
      const unsigned g1 = std::min(g0 + chunk, n_groups);
      for (unsigned oc1 = g0; oc1 < g1; ++oc1)
        packGroupInt4(s, oc1, w, out + group_offset[oc1]);
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  try {
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
  } catch (const std::system_error&) {
  }
  worker();
  for (std::thread& th : pool) th.join();
  return byte_off;
}

}  // namespace rcdl::npu::weight_pack

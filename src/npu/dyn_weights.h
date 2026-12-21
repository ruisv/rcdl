// A run-time weight tensor filled from the NPU's own tensor (fp16 [C/8][H][W][8], or int8
// [C/16][H][W][16]): the index table of its elements split into the pieces it is made of. An
// attention's keys come in whole atoms, copied as they are; its values with rows and columns
// exchanged, eight of each at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "half.h"

namespace rcdl::npu::detail {

struct WeightPiece {
  enum Kind : uint8_t { kZero, kCopy, kCross, kGather };
  uint32_t dst = 0;   // the first element (8 from here; kCross: 8 rows of 8, `step` apart)
  int32_t src = 0;    // kCopy: 8 elements from here; kCross: row r is elements src + r, + atom, + 2 atom, ...
  uint16_t step = 0;
  uint8_t count = 8;  // (kGather: fewer in the table's last piece)
  Kind kind = kGather;
};

/// The pieces of the table `at`: weight k is source element at[k], or 0 where that is negative.
/// `atom`: the source's channels an atom, 8 or 16.
inline std::vector<WeightPiece> weightPieces(const std::vector<int32_t>& at, int32_t atom) {
  const size_t n = at.size(), n8 = n / 8;
  const auto spaced = [&](size_t c, int32_t first, int32_t by) {
    for (size_t j = 0; j < 8; ++j)
      if (at[c * 8 + j] != first + int32_t(j) * by) return false;
    return first >= 0;
  };
  std::vector<uint8_t> done(n8, 0);
  std::vector<WeightPiece> out;
  for (size_t c = 0; c < n8; ++c) {
    if (done[c]) continue;
    WeightPiece p;
    p.dst = uint32_t(c * 8);
    p.src = at[c * 8];
    bool zero = true;
    for (size_t j = 0; j < 8; ++j) zero = zero && at[c * 8 + j] < 0;
    if (zero) {
      p.kind = WeightPiece::kZero;
    } else if (spaced(c, p.src, 1)) {
      p.kind = WeightPiece::kCopy;
    } else if (p.src >= 0 && p.src % 8 == 0 && spaced(c, p.src, atom)) {
      for (size_t s = 1; s <= 8 && p.kind != WeightPiece::kCross; ++s) {
        bool all = true;
        for (size_t r = 1; r < 8 && all; ++r) all = c + r * s < n8 && !done[c + r * s] && spaced(c + r * s, p.src + int32_t(r), atom);
        if (!all) continue;
        p.kind = WeightPiece::kCross;
        p.step = uint16_t(s * 8);
        for (size_t r = 1; r < 8; ++r) done[c + r * s] = 1;
      }
    }
    out.push_back(p);
  }
  if (n % 8) {
    WeightPiece p;
    p.dst = uint32_t(n8 * 8);
    p.count = uint8_t(n % 8);
    out.push_back(p);
  }
  return out;
}

/// An fp16 source: each element times s, as it is for s == 1.
struct HalfSource {
  using Element = uint16_t;
  static constexpr int kAtom = 8;
  const uint16_t* base;
  float s;
  uint16_t one(int32_t at) const { return s == 1.f ? base[at] : toHalf(fromHalf(base[at]) * s); }
#if defined(__aarch64__)
  static uint16x8_t load(const uint16_t* p) { return vld1q_u16(p); }
  uint16x8_t half(uint16x8_t v) const {
    if (s == 1.f) return v;
    const float16x8_t h = vreinterpretq_f16_u16(v);
    const float32x4_t a = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(h)), s), b = vmulq_n_f32(vcvt_f32_f16(vget_high_f16(h)), s);
    return vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
  }
#endif
};

/// An int8 source: (q - zp) * step (what its conversion to float gives), times s.
struct Int8Source {
  using Element = int8_t;
  static constexpr int kAtom = 16;
  const int8_t* base;
  float step, s;
  int zp;  // in the stored int8's domain
  uint16_t one(int32_t at) const { return toHalf(float(int(base[at]) - zp) * step * s); }
#if defined(__aarch64__)
  static uint16x8_t load(const int8_t* p) { return vreinterpretq_u16_s16(vmovl_s8(vld1_s8(p))); }
  uint16x8_t half(uint16x8_t v) const {
    const int16x8_t q = vreinterpretq_s16_u16(v);
    const int32x4_t z = vdupq_n_s32(zp);
    const float32x4_t a = vmulq_n_f32(vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_low_s16(q)), z)), step), s);
    const float32x4_t b = vmulq_n_f32(vmulq_n_f32(vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_high_s16(q)), z)), step), s);
    return vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
  }
#endif
};

/// Pieces [p, p + n) of the weights w, from `src`.
template <typename Source>
inline void fillWeights(const WeightPiece* p, size_t n, const int32_t* at, const Source& src, uint16_t* w) {
  for (const WeightPiece* e = p + n; p < e; ++p) {
    uint16_t* o = w + p->dst;
    if (p->kind == WeightPiece::kZero) {
      std::memset(o, 0, 16);
      continue;
    }
#if defined(__aarch64__)
    if (p->kind == WeightPiece::kCopy) {
      vst1q_u16(o, src.half(Source::load(src.base + p->src)));
      continue;
    }
    if (p->kind == WeightPiece::kCross) {
      uint16x8_t r[8], a[8];
      for (int j = 0; j < 8; ++j) r[j] = Source::load(src.base + p->src + Source::kAtom * j);
      for (int j = 0; j < 8; j += 2) {
        a[j] = vtrn1q_u16(r[j], r[j + 1]);
        a[j + 1] = vtrn2q_u16(r[j], r[j + 1]);
      }
      const auto t32 = [](uint16x8_t x, uint16x8_t y, bool second) {
        const uint32x4_t u = vreinterpretq_u32_u16(x), v = vreinterpretq_u32_u16(y);
        return vreinterpretq_u16_u32(second ? vtrn2q_u32(u, v) : vtrn1q_u32(u, v));
      };
      for (int j = 0; j < 8; j += 4)
        for (int i = 0; i < 2; ++i) {
          r[j + i] = t32(a[j + i], a[j + i + 2], false);
          r[j + i + 2] = t32(a[j + i], a[j + i + 2], true);
        }
      for (int j = 0; j < 4; ++j) {
        const uint64x2_t u = vreinterpretq_u64_u16(r[j]), v = vreinterpretq_u64_u16(r[j + 4]);
        a[j] = vreinterpretq_u16_u64(vtrn1q_u64(u, v));
        a[j + 4] = vreinterpretq_u16_u64(vtrn2q_u64(u, v));
      }
      for (int j = 0; j < 8; ++j) vst1q_u16(o + j * p->step, src.half(a[j]));
      continue;
    }
#endif
    const int rows = p->kind == WeightPiece::kCross ? 8 : 1;
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < int(p->count); ++j) {
        const size_t k = p->dst + size_t(r) * p->step + size_t(j);
        w[k] = at[k] < 0 ? 0 : src.one(at[k]);
      }
  }
}

/// Reads [p, p + bytes) line by line, in order: the pieces then take from the cache what they
/// would wait for one line at a time (the NPU has just written it, and they jump about in it).
inline void readAhead(const void* p, size_t bytes) {
#if defined(__aarch64__)
  const uint8_t* b = static_cast<const uint8_t*>(p);
  uint8x16_t x = vdupq_n_u8(0);
  for (size_t i = 0; i + 16 <= bytes; i += 64) x = veorq_u8(x, vld1q_u8(b + i));
  asm volatile("" : : "w"(x));
#else
  (void)p, (void)bytes;
#endif
}

}  // namespace rcdl::npu::detail

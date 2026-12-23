// What the first bytes of a stream say, read here because MPP does not tell: whether a picture can
// be expected at all, and whether an AV1 stream is of a kind it refuses. Internal; no MPP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "rcdl/media/video_codec.h"

#include "../core/soc.h"

namespace rcdl::detail {

/// Bits of a buffer, first bit first. Past the end: zeros, and `ok` is false.
class BitReader {
 public:
  BitReader(const std::uint8_t* data, std::size_t size) : data_(data), bits_(size * 8) {}
  std::uint32_t get(int n) {
    std::uint32_t v = 0;
    for (; n > 0; --n, ++at_) {
      if (at_ >= bits_) ok = false;
      v = v << 1 | (at_ < bits_ ? data_[at_ / 8] >> (7 - at_ % 8) & 1u : 0u);
    }
    return v;
  }
  void skip(int n) { while (n > 0) { get(n < 32 ? n : 32); n -= 32; } }
  /// Is what is left a one and then only zeros, as at the end of an AV1 header?
  bool atTrailingBits() {
    if (!ok || at_ >= bits_ || get(1) != 1) return false;
    while (at_ < bits_) {
      if (get(1) != 0) return false;
    }
    return true;
  }
  bool ok = true;

 private:
  const std::uint8_t* data_;
  std::size_t bits_, at_ = 0;
};

/// The payload of the first AV1 sequence header in whole OBUs; null if there is none.
inline const std::uint8_t* av1SequenceHeader(const std::uint8_t* p, std::size_t size, std::size_t* length) {
  constexpr int kSequenceHeader = 1;
  for (std::size_t at = 0; at < size;) {
    const std::uint8_t head = p[at++];
    if ((head & 0x81) != 0) return nullptr;  // (forbidden and reserved bits: not the start of an OBU)
    if ((head & 4) != 0) ++at;
    std::uint64_t n = at < size ? size - at : 0;
    if ((head & 2) != 0) {
      n = 0;
      for (int i = 0;; ++i) {
        if (i == 8 || at >= size) return nullptr;
        n |= std::uint64_t(p[at] & 0x7f) << (7 * i);
        if ((p[at++] & 0x80) == 0) break;
      }
    }
    if (at > size || n > size - at) return nullptr;
    if ((head >> 3 & 15) == kSequenceHeader) {
      *length = std::size_t(n);
      return p + at;
    }
    at += std::size_t(n);
  }
  return nullptr;
}

/// What an AV1 sequence header says.
struct Av1Start {
  int width = 0, height = 0;  ///< the largest picture of the sequence
  std::string refused;        ///< the name of the format if MPP's decoder refuses it, else ""
  bool monochrome = false;    ///< with 8 or 10 bits
  bool whole = false;         ///< read to its last bit, which bytes that only look like a header do not survive
};

inline Av1Start av1Start(const std::uint8_t* p, std::size_t size) {
  Av1Start out;
  BitReader b(p, size);
  const std::uint32_t profile = b.get(3);
  b.skip(1);
  const bool reduced = b.get(1) != 0;
  if (reduced) {
    b.skip(5);
  } else {
    bool model = false;
    int delay_bits = 0;
    if (b.get(1) != 0) {  // timing info
      b.skip(64);
      if (b.get(1) != 0) {
        int zeros = 0;
        while (b.ok && b.get(1) == 0) ++zeros;
        b.skip(zeros < 32 ? zeros : 0);
      }
      model = b.get(1) != 0;
      if (model) {
        delay_bits = int(b.get(5)) + 1;
        b.skip(32 + 5 + 5);
      }
    }
    const bool display_delay = b.get(1) != 0;
    for (int left = int(b.get(5)); left >= 0; --left) {  // operating points
      b.skip(12);
      if (b.get(5) > 7) b.skip(1);
      if (model && b.get(1) != 0) b.skip(2 * delay_bits + 1);
      if (display_delay && b.get(1) != 0) b.skip(4);
    }
  }
  const int wide = int(b.get(4)) + 1, high = int(b.get(4)) + 1;
  out.width = int(b.get(wide)) + 1;
  out.height = int(b.get(high)) + 1;
  if (!reduced && b.get(1) != 0) b.skip(4 + 3);  // frame ids
  b.skip(3);
  if (!reduced) {
    b.skip(4);
    const bool order_hint = b.get(1) != 0;
    if (order_hint) b.skip(2);
    const bool screen_content = b.get(1) != 0 || b.get(1) != 0;
    if (screen_content && b.get(1) == 0) b.skip(1);
    if (order_hint) b.skip(3);
  }
  b.skip(3);

  const bool deep = b.get(1) != 0;
  const bool twelve = profile == 2 && deep && b.get(1) != 0;
  const bool mono = profile != 1 && b.get(1) != 0;
  bool rgb = false;
  if (b.get(1) != 0) {
    const std::uint32_t primaries = b.get(8), transfer = b.get(8), matrix = b.get(8);
    rgb = !mono && primaries == 1 && transfer == 13 && matrix == 0;
  }
  bool sub_x = profile != 1, sub_y = profile == 0;
  if (mono) {
    b.skip(1);
  } else {
    if (!rgb) {
      b.skip(1);
      if (twelve) {
        sub_x = b.get(1) != 0;
        sub_y = sub_x && b.get(1) != 0;
      }
      if (sub_x && sub_y) b.skip(2);
    }
    b.skip(1);
  }
  const bool ok = b.ok;
  b.skip(1);  // film grain
  out.whole = b.atTrailingBits() && profile <= 2;
  if (!ok || profile > 2) return out;
  const std::string depth = twelve ? ", 12 bit" : deep ? ", 10 bit" : ", 8 bit";
  out.monochrome = mono && !twelve;
  if (mono) {
    out.refused = "4:0:0 (monochrome)" + depth;
  } else if (rgb || !sub_x) {
    out.refused = "4:4:4" + depth;
  } else if (twelve || !sub_y) {  // (MPP takes 4:2:2 with 8 bits, and gives wrong pictures)
    out.refused = (sub_y ? "4:2:0" : "4:2:2") + depth;
  }
  return out;
}

/// The size in a VP8 key picture's header. False: `p` does not start with one.
inline bool vp8KeySize(const std::uint8_t* p, std::size_t size, int* width, int* height) {
  if (size < 10 || (p[0] & 1) != 0 || p[3] != 0x9d || p[4] != 0x01 || p[5] != 0x2a) return false;
  *width = (p[6] | p[7] << 8) & 0x3fff;
  *height = (p[8] | p[9] << 8) & 0x3fff;
  return *width > 0 && *height > 0;
}

/// What a VP9 key picture's header says.
struct Vp9Start {
  int width = 0, height = 0;
  std::string refused;  ///< the name of the format if it is not 4:2:0 with 8 or 10 bits, else ""
  bool key = false;     ///< false: this is not the start of a key picture
};

inline Vp9Start vp9Start(const std::uint8_t* p, std::size_t size) {
  Vp9Start out;
  BitReader b(p, size);
  if (b.get(2) != 2) return out;
  const std::uint32_t low = b.get(1), profile = b.get(1) << 1 | low;
  if (profile == 3 && b.get(1) != 0) return out;     // (reserved)
  if (b.get(1) != 0 || b.get(1) != 0) return out;    // shown again, or not a key picture
  b.skip(2);
  if (b.get(24) != 0x498342) return out;
  const bool deep = profile >= 2, twelve = deep && b.get(1) != 0;
  const bool rgb = b.get(3) == 7;
  bool sub_x = !rgb, sub_y = !rgb;
  if (!rgb) b.skip(1);
  if (low != 0) {
    if (!rgb) {
      sub_x = b.get(1) != 0;
      sub_y = b.get(1) != 0;
    }
    b.skip(1);
  }
  out.width = int(b.get(16)) + 1;
  out.height = int(b.get(16)) + 1;
  out.key = b.ok;
  if (twelve || !sub_x || !sub_y) {
    out.refused = std::string(sub_x ? (sub_y ? "4:2:0" : "4:2:2") : (sub_y ? "4:4:0" : "4:4:4")) +
                  (twelve ? ", 12 bit" : deep ? ", 10 bit" : ", 8 bit");
  }
  return out;
}

/// Why the VPU cannot decode the stream whose key picture starts here although software can.
struct SoftwareCase {
  std::string stream, reason;  ///< "VP9 48x48", "the VPU needs at least 64x64"; both empty: no such case
  int width = 0, height = 0;
  explicit operator bool() const { return !reason.empty(); }
};

/// Only what is certain counts: bytes that are not the start of a key picture are no case.
inline SoftwareCase softwareCase(VideoCodec codec, Soc chip, const std::uint8_t* p, std::size_t size) {
  SoftwareCase c;
  const bool rk3588 = chip == Soc::Rk3588 || chip == Soc::Unknown;
  // Smaller pictures come out wrong and unmarked. The RK3576 has shown no such limit.
  const auto below = [&](int least) { return chip != Soc::Rk3576 && (c.width < least || c.height < least); };
  std::string name;
  if (codec == VideoCodec::VP8) {
    if (!vp8KeySize(p, size, &c.width, &c.height)) return c;
    name = "VP8";
    const long blocks = long((c.width + 15) / 16) * ((c.height + 15) / 16);
    if (chip == Soc::Rk3576) {
      c.reason = "the VPU has no VP8 decoder";
    } else if (rk3588 && (c.width > 1920 || blocks > 8160)) {
      c.reason = "the VPU decodes VP8 up to 1920 wide and 8160 blocks of 16x16";
    }
  } else if (codec == VideoCodec::VP9) {
    const Vp9Start v = vp9Start(p, size);
    if (!v.key || !v.refused.empty()) return c;
    c.width = v.width;
    c.height = v.height;
    name = "VP9";
    if (below(64)) c.reason = "the VPU needs at least 64x64";
  } else if (codec == VideoCodec::AV1) {
    std::size_t n = 0;
    const std::uint8_t* header = av1SequenceHeader(p, size, &n);
    if (header == nullptr) return c;
    const Av1Start a = av1Start(header, n);
    if (!a.whole || (!a.refused.empty() && !a.monochrome)) return c;
    c.width = a.width;
    c.height = a.height;
    name = a.monochrome ? "monochrome AV1" : "AV1";
    if (a.monochrome) {
      c.reason = "the VPU decodes no monochrome AV1";
    } else if (below(65)) {
      c.reason = "the VPU needs more than 64 pixels each way";
    }
  }
  if (c) c.stream = name + " " + std::to_string(c.width) + "x" + std::to_string(c.height);
  return c;
}

/// Looks for the first key picture in what is fed, in chunks cut anywhere (VP8, VP9, AV1: whole
/// pictures). From there on a stream has pictures to give.
class KeyPictureSearch {
 public:
  bool found(VideoCodec codec, const std::uint8_t* p, std::size_t size) {
    std::size_t n = 0;
    switch (codec) {
      case VideoCodec::H264:
      case VideoCodec::H265:
        for (std::size_t i = 0; i < size; ++i) {
          last_ = last_ << 8 | p[i];
          if (last_ >> 8 != 1) continue;
          const int type = codec == VideoCodec::H264 ? p[i] & 31 : p[i] >> 1 & 63;
          if (codec == VideoCodec::H264 ? type == 5 : type >= 16 && type <= 21) return true;
        }
        return false;
      case VideoCodec::VP8:
        return size >= 6 && (p[0] & 1) == 0 && p[3] == 0x9d && p[4] == 0x01 && p[5] == 0x2a;
      case VideoCodec::VP9: {
        BitReader b(p, size);
        if (b.get(2) != 2) return false;
        if (b.get(2) == 3) b.skip(1);
        const bool shown_again = b.get(1) != 0;
        return !shown_again && b.get(1) == 0 && b.ok;
      }
      case VideoCodec::AV1: return av1SequenceHeader(p, size, &n) != nullptr;
      case VideoCodec::MJPEG: return false;
    }
    return false;
  }
  void reset() { last_ = ~0u; }

 private:
  std::uint32_t last_ = ~0u;
};

}  // namespace rcdl::detail

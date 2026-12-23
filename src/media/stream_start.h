// What the first bytes of a stream say, read here because MPP does not tell: whether a picture can
// be expected at all, and whether an AV1 stream is of a kind it refuses. Internal; no MPP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "rcdl/media/video_codec.h"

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

/// The name of the format if MPP's AV1 decoder refuses it, else "" (also when the header is cut off).
inline std::string av1RefusedFormat(const std::uint8_t* p, std::size_t size) {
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
  b.skip(wide + high);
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
  if (!mono && !rgb) {
    b.skip(1);
    if (twelve) {
      sub_x = b.get(1) != 0;
      sub_y = sub_x && b.get(1) != 0;
    }
  }
  if (!b.ok || profile > 2) return "";
  const std::string depth = twelve ? ", 12 bit" : deep ? ", 10 bit" : ", 8 bit";
  if (mono) return "4:0:0 (monochrome)" + depth;
  if (rgb || !sub_x) return "4:4:4" + depth;
  if (twelve || (deep && !sub_y)) return (sub_y ? "4:2:0" : "4:2:2") + depth;
  return "";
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

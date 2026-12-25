// SPDX-License-Identifier: Apache-2.0
//
// Encoded images (JPEG / PNG / PPM) -> RGB888, a bicubic resize with Pillow's
// results, and base64 / data-URI decoding for request images. What comes in is
// not trusted: every size is checked before memory is taken for it.
#include "rcdl/llm/image.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "rcdl/core/status.h"

#if defined(RCDL_HAVE_ZLIB) && RCDL_HAVE_ZLIB
#include <zlib.h>
#endif

#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
#include "rcdl/media/jpeg_codec.h"
#include "rcdl/media/video_frame.h"
#endif

namespace rcdl::llm {
namespace {

[[noreturn]] void badImage(const std::string& why) { throw Error(-1, "RCDL llm image: " + why); }

/// The largest image read: 64 megapixels, 32768 a side. A PNG of a few hundred kilobytes can
/// claim gigabytes; every reader's sizes stay within int and its memory within 200 MB.
constexpr std::uint64_t kMaxPixels = 64u << 20, kMaxSide = 32768;

void checkSize(std::uint64_t w, std::uint64_t h) {
  if (w == 0 || h == 0) badImage("an image without pixels");
  if (w > kMaxSide || h > kMaxSide || w * h > kMaxPixels)
    badImage("an image of " + std::to_string(w) + " x " + std::to_string(h) + " (at most 64 megapixels, 32768 a side)");
}

#if defined(RCDL_HAVE_ZLIB) && RCDL_HAVE_ZLIB
std::uint32_t be32(const std::uint8_t* p) {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

#endif

// ── PPM P6 ──────────────────────────────────────────────────────────────────────────────

RgbImage decodePpm(const std::uint8_t* data, std::size_t size) {
  std::size_t p = 2;
  auto token = [&]() -> std::string {
    for (;;) {
      while (p < size && (data[p] == ' ' || data[p] == '\t' || data[p] == '\n' || data[p] == '\r')) ++p;
      if (p < size && data[p] == '#') {
        while (p < size && data[p] != '\n') ++p;
        continue;
      }
      break;
    }
    const std::size_t s = p;
    while (p < size && data[p] != ' ' && data[p] != '\t' && data[p] != '\n' && data[p] != '\r') ++p;
    return std::string(reinterpret_cast<const char*>(data + s), p - s);
  };
  auto number = [&]() -> std::uint64_t {
    const std::string t = token();
    if (t.empty() || t.size() > 9 || t.find_first_not_of("0123456789") != std::string::npos)
      badImage("cannot read PPM image (bad header)");
    return std::strtoull(t.c_str(), nullptr, 10);
  };
  const std::uint64_t w = number(), h = number(), maxv = number();
  if (p < size) ++p;  // the single whitespace after maxval
  if (maxv != 255) badImage("cannot read PPM image (only 8-bit samples are supported)");
  checkSize(w, h);
  if (w * h * 3 > size - p) badImage("cannot read PPM image (truncated)");
  RgbImage img;
  img.width = int(w);
  img.height = int(h);
  img.rgb.assign(data + p, data + p + std::size_t(w) * std::size_t(h) * 3);
  return img;
}

// ── PNG (8-bit, non-interlaced) ─────────────────────────────────────────────────────────

#if defined(RCDL_HAVE_ZLIB) && RCDL_HAVE_ZLIB

RgbImage decodePng(const std::uint8_t* data, std::size_t size) {
  std::uint32_t width = 0, height = 0;
  int bit_depth = 0, color_type = -1, interlace = 0;
  bool have_header = false;
  std::vector<std::uint8_t> idat, palette;
  for (std::size_t p = 8; p + 12 <= size;) {
    const std::uint32_t len = be32(data + p);
    if (len > size - p - 12) badImage("cannot read PNG image (truncated chunk)");
    const std::uint8_t* type = data + p + 4;
    const std::uint8_t* body = data + p + 8;
    if (std::memcmp(type, "IHDR", 4) == 0) {
      if (len != 13) badImage("cannot read PNG image (bad IHDR)");
      width = be32(body);
      height = be32(body + 4);
      bit_depth = body[8];
      color_type = body[9];
      if (body[10] != 0 || body[11] != 0) badImage("cannot read PNG image (compression or filter method)");
      interlace = body[12];
      have_header = true;
    } else if (std::memcmp(type, "PLTE", 4) == 0) {
      palette.assign(body, body + len);
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      idat.insert(idat.end(), body, body + len);
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      break;
    }
    p += 12 + std::size_t(len);
  }
  if (!have_header || idat.empty()) badImage("cannot read PNG image (no header or data)");
  checkSize(width, height);
  if (interlace != 0) badImage("cannot read PNG image (interlaced PNG is not supported)");
  int channels = 0;
  switch (color_type) {
    case 0: channels = 1; break;  // gray
    case 2: channels = 3; break;  // RGB
    case 3: channels = 1; break;  // palette
    case 4: channels = 2; break;  // gray + alpha
    case 6: channels = 4; break;  // RGBA
    default: badImage("cannot read PNG image (unknown color type)");
  }
  const bool packed = color_type == 0 || color_type == 3;  // 1, 2, 4 or 8 samples per byte
  if (packed) {
    if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 && bit_depth != 8)
      badImage("cannot read PNG image (gray or palette bit depth must be 1, 2, 4 or 8)");
  } else if (bit_depth != 8) {
    badImage("cannot read PNG image (only 8-bit samples are supported)");
  }
  if (color_type == 3 && palette.empty()) badImage("cannot read PNG image (palette missing)");
  const std::uint64_t stride64 =
      (std::uint64_t(width) * std::uint64_t(channels) * std::uint64_t(bit_depth) + 7) / 8;
  const std::uint64_t need64 = std::uint64_t(height) * (1 + stride64);
  // (deflate makes at most 1032 bytes of one: data too short for its picture takes no memory)
  if (need64 / 1032 > idat.size()) badImage("cannot read PNG image (truncated image data)");
  const std::size_t stride = std::size_t(stride64), need = std::size_t(need64);
  const std::size_t bpp = std::max<std::size_t>(1, std::size_t(channels) * std::size_t(bit_depth) / 8);

  std::vector<std::uint8_t> raw(need + 1);
  z_stream zs{};
  if (inflateInit(&zs) != Z_OK) badImage("cannot read PNG image (zlib)");
  zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(idat.data()));
  zs.avail_in = static_cast<uInt>(idat.size());
  zs.next_out = raw.data();
  zs.avail_out = static_cast<uInt>(raw.size());
  const int ret = inflate(&zs, Z_FINISH);
  const std::size_t produced = std::size_t(zs.total_out);
  inflateEnd(&zs);
  if (ret != Z_STREAM_END || produced != need) badImage("cannot read PNG image (corrupt image data)");

  RgbImage img;
  img.width = int(width);
  img.height = int(height);
  img.rgb.resize(std::size_t(width) * std::size_t(height) * 3);
  std::vector<std::uint8_t> prev(stride, 0), cur(stride);
  auto paeth = [](int a, int b, int c) {
    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    return pa <= pb && pa <= pc ? a : (pb <= pc ? b : c);
  };
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::uint8_t* row = raw.data() + std::size_t(y) * (1 + stride);
    const int filter = row[0];
    for (std::size_t i = 0; i < stride; ++i) {
      const int a = i >= bpp ? cur[i - bpp] : 0;
      const int b = prev[i];
      const int c = i >= bpp ? prev[i - bpp] : 0;
      int v = row[1 + i];
      switch (filter) {
        case 0: break;
        case 1: v += a; break;
        case 2: v += b; break;
        case 3: v += (a + b) >> 1; break;
        case 4: v += paeth(a, b, c); break;
        default: badImage("cannot read PNG image (bad row filter)");
      }
      cur[i] = std::uint8_t(v & 0xFF);
    }
    auto sample = [&](std::uint32_t x) -> int {
      if (bit_depth == 8) return cur[x];
      const std::size_t bit = std::size_t(x) * std::size_t(bit_depth);
      const int shift = 8 - bit_depth - int(bit & 7);
      return (cur[bit >> 3] >> shift) & ((1 << bit_depth) - 1);
    };
    std::uint8_t* dst = img.rgb.data() + std::size_t(y) * std::size_t(width) * 3;
    for (std::uint32_t x = 0; x < width; ++x) {
      std::uint8_t* o = dst + std::size_t(x) * 3;
      if (color_type == 0) {
        const int v = sample(x) * 255 / ((1 << bit_depth) - 1);
        o[0] = o[1] = o[2] = std::uint8_t(v);
      } else if (color_type == 4) {
        const std::uint8_t* px = cur.data() + std::size_t(x) * std::size_t(channels);
        o[0] = o[1] = o[2] = px[0];
      } else if (color_type == 2 || color_type == 6) {
        const std::uint8_t* px = cur.data() + std::size_t(x) * std::size_t(channels);
        o[0] = px[0];
        o[1] = px[1];
        o[2] = px[2];
      } else {  // palette
        const std::size_t k = std::size_t(sample(x)) * 3;
        if (k + 2 >= palette.size()) badImage("cannot read PNG image (palette index out of range)");
        o[0] = palette[k];
        o[1] = palette[k + 1];
        o[2] = palette[k + 2];
      }
    }
    prev.swap(cur);
  }
  return img;
}

#endif

// ── JPEG (MPP) ──────────────────────────────────────────────────────────────────────────

#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
RgbImage decodeJpeg(const std::uint8_t* data, std::size_t size) {
  JpegDecoder dec(PixelFormat::RGB888);
  VideoFrame frame;
  if (!dec.decode(data, size, frame))
    badImage("cannot decode JPEG: " + dec.lastError());
  if (frame.format() != PixelFormat::RGB888) badImage("JPEG decoder did not give RGB888");
  const int w = frame.width(), h = frame.height();
  const int stride = frame.view().effWStride();  // pixels
  RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.resize(std::size_t(w) * std::size_t(h) * 3);
  const std::uint8_t* px = frame.beginCpuRead();
  for (int y = 0; y < h; ++y)
    std::memcpy(img.rgb.data() + std::size_t(y) * std::size_t(w) * 3,
                px + std::size_t(y) * std::size_t(stride) * 3, std::size_t(w) * 3);
  frame.endCpuRead();
  return img;
}
#endif

// ── base64 / data URI ───────────────────────────────────────────────────────────────────

bool ieqChar(char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); }
bool ieqPrefix(const std::string& s, const char* pre) {
  const std::size_t n = std::strlen(pre);
  if (s.size() < n) return false;
  for (std::size_t i = 0; i < n; ++i)
    if (!ieqChar(s[i], pre[i])) return false;
  return true;
}
bool headerParamOk(const std::string& s) {
  if (s.empty()) return false;
  for (const char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '+' || c == '-' || c == '='))
      return false;
  return true;
}

}  // namespace

RgbImage decodeImage(const std::uint8_t* data, std::size_t size) {
  if (data == nullptr || size == 0) badImage("an empty image");
  if (size >= 2 && data[0] == 'P' && data[1] == '6') return decodePpm(data, size);
  if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G' && data[4] == 0x0D &&
      data[5] == 0x0A && data[6] == 0x1A && data[7] == 0x0A) {
#if defined(RCDL_HAVE_ZLIB) && RCDL_HAVE_ZLIB
    return decodePng(data, size);
#else
    badImage("this build of RCDL reads no PNG (it was made without zlib)");
#endif
  }
#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
  if (size >= 2 && data[0] == 0xFF && data[1] == 0xD8) return decodeJpeg(data, size);
#endif
  badImage("unsupported image format (JPEG needs a build with MPP; PNG and PPM P6 are supported)");
}

RgbImage loadImage(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) badImage("cannot open image " + path);
  const std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return decodeImage(data.data(), data.size());
}

// Pillow's Image.resize with BICUBIC (a = -0.5, support 2.0, antialiased when downscaling, fixed
// point 22 bits), after its src/libImaging/Resample.c: the language models saw pictures it made.
// The width first, as Pillow did in every case before version 13.
// Pillow is under the MIT-CMU (HPND) license: see NOTICE.
RgbImage resizeBicubic(const RgbImage& src, int out_h, int out_w) {
  if (src.width <= 0 || src.height <= 0 || src.rgb.size() != std::size_t(src.width) * std::size_t(src.height) * 3)
    badImage("resize: the image's size and its pixels do not agree");
  checkSize(std::uint64_t(std::max(out_w, 0)), std::uint64_t(std::max(out_h, 0)));
  if (src.height == out_h && src.width == out_w) return src;
  struct Coeff {
    int start;
    std::vector<long long> k;
  };
  auto build = [](int in_size, int out_size) {
    std::vector<Coeff> cs;
    cs.resize(size_t(out_size));
    const double scale = double(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale, ss = 1.0 / filterscale;
    auto bicubic = [](double x) {
      const double a = -0.5;
      x = std::fabs(x);
      if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
      if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
      return 0.0;
    };
    for (int xx = 0; xx < out_size; ++xx) {
      const double center = (xx + 0.5) * scale;
      int xmin = int(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      int xmax = int(center + support + 0.5);
      if (xmax > in_size) xmax = in_size;
      std::vector<double> w(size_t(xmax - xmin));
      double ww = 0.0;
      for (int x = xmin; x < xmax; ++x) {
        w[size_t(x - xmin)] = bicubic((x - center + 0.5) * ss);
        ww += w[size_t(x - xmin)];
      }
      Coeff c{xmin, {}};
      c.k.resize(w.size());
      for (size_t i = 0; i < w.size(); ++i) {
        const double v = ww != 0.0 ? w[i] / ww * (1 << 22) : 0.0;
        c.k[i] = v >= 0.0 ? (long long)(v + 0.5) : -(long long)(-v + 0.5);
      }
      cs[size_t(xx)] = std::move(c);
    }
    return cs;
  };
  auto clip8 = [](long long s) -> std::uint8_t {
    const long long v = (s + (1LL << 21)) >> 22;
    return std::uint8_t(v <= 0 ? 0 : (v >= 255 ? 255 : v));
  };
  RgbImage cur = src;
  if (cur.width != out_w) {
    const auto cs = build(cur.width, out_w);
    RgbImage tmp;
    tmp.width = out_w;
    tmp.height = cur.height;
    tmp.rgb.resize(size_t(out_w) * size_t(cur.height) * 3);
    for (int y = 0; y < cur.height; ++y) {
      const std::uint8_t* row = cur.rgb.data() + size_t(y) * size_t(cur.width) * 3;
      std::uint8_t* dst = tmp.rgb.data() + size_t(y) * size_t(out_w) * 3;
      for (int x = 0; x < out_w; ++x) {
        const Coeff& c = cs[size_t(x)];
        long long s0 = 0, s1 = 0, s2 = 0;
        for (size_t k = 0; k < c.k.size(); ++k) {
          const std::uint8_t* px = row + size_t(c.start + int(k)) * 3;
          s0 += px[0] * c.k[k];
          s1 += px[1] * c.k[k];
          s2 += px[2] * c.k[k];
        }
        dst[size_t(x) * 3] = clip8(s0);
        dst[size_t(x) * 3 + 1] = clip8(s1);
        dst[size_t(x) * 3 + 2] = clip8(s2);
      }
    }
    cur = std::move(tmp);
  }
  if (cur.height != out_h) {
    const auto cs = build(cur.height, out_h);
    RgbImage tmp;
    tmp.width = cur.width;
    tmp.height = out_h;
    tmp.rgb.resize(size_t(cur.width) * size_t(out_h) * 3);
    for (int y = 0; y < out_h; ++y) {
      const Coeff& c = cs[size_t(y)];
      std::uint8_t* dst = tmp.rgb.data() + size_t(y) * size_t(cur.width) * 3;
      for (int x = 0; x < cur.width; ++x) {
        long long s0 = 0, s1 = 0, s2 = 0;
        for (size_t k = 0; k < c.k.size(); ++k) {
          const std::uint8_t* px = cur.rgb.data() + (size_t(c.start + int(k)) * size_t(cur.width) + size_t(x)) * 3;
          s0 += px[0] * c.k[k];
          s1 += px[1] * c.k[k];
          s2 += px[2] * c.k[k];
        }
        dst[size_t(x) * 3] = clip8(s0);
        dst[size_t(x) * 3 + 1] = clip8(s1);
        dst[size_t(x) * 3 + 2] = clip8(s2);
      }
    }
    cur = std::move(tmp);
  }
  return cur;
}

std::vector<std::uint8_t> decodeBase64(const std::string& text) {
  static const char* kBad = "an image must be a base64 string or a data URI";
  std::size_t start = 0;
  if (ieqPrefix(text, "data:")) {
    const std::size_t comma = text.find(',');
    if (comma == std::string::npos) badImage(kBad);
    const std::string header = text.substr(5, comma - 5);
    std::vector<std::string> parts;
    for (std::size_t p = 0;;) {
      const std::size_t semi = header.find(';', p);
      parts.push_back(header.substr(p, semi == std::string::npos ? std::string::npos : semi - p));
      if (semi == std::string::npos) break;
      p = semi + 1;
    }
    bool ok = parts.size() >= 2 && parts.back().size() == 6 && ieqPrefix(parts.back(), "base64");
    const std::string& mime = parts[0];
    if (!mime.empty()) {
      if (!ieqPrefix(mime, "image/") || !headerParamOk(mime.substr(6))) ok = false;
    }
    for (std::size_t i = 1; ok && i + 1 < parts.size(); ++i)
      if (!headerParamOk(parts[i])) ok = false;
    if (!ok) badImage(kBad);
    start = comma + 1;
  }
  std::string s;
  s.reserve(text.size() - start);
  for (std::size_t i = start; i < text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (std::isspace(c)) continue;
    s += char(c);
  }
  if (s.empty()) return {};
  if (s.size() % 4 != 0) badImage(kBad);
  std::size_t pad = 0;
  while (pad < s.size() && s[s.size() - 1 - pad] == '=') ++pad;
  if (pad > 2) badImage(kBad);
  for (std::size_t i = 0; i + pad < s.size(); ++i)
    if (s[i] == '=') badImage(kBad);
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<std::uint8_t> out;
  out.reserve(s.size() / 4 * 3);
  for (std::size_t i = 0; i < s.size(); i += 4) {
    const int a = val(s[i]), b = val(s[i + 1]);
    const bool last = i + 4 == s.size();
    const int c = s[i + 2] == '=' ? -2 : val(s[i + 2]);
    const int d = s[i + 3] == '=' ? -2 : val(s[i + 3]);
    if (a < 0 || b < 0) badImage(kBad);
    if ((c == -2 || d == -2) && !last) badImage(kBad);
    if (c == -2 && d != -2) badImage(kBad);
    if (c < 0 && c != -2) badImage(kBad);
    if (d < 0 && d != -2) badImage(kBad);
    out.push_back(std::uint8_t((a << 2) | (b >> 4)));
    if (c != -2) {
      out.push_back(std::uint8_t(((b & 15) << 4) | (c >> 2)));
      if (d != -2) out.push_back(std::uint8_t(((c & 3) << 6) | d));
    }
  }
  return out;
}

}  // namespace rcdl::llm

#include "rcdl/preproc/draw.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>

#include "rcdl/core/dma_buf.h"
#include "rcdl/core/status.h"

namespace rcdl {
namespace {

// The built-in font: seven rows of five pixels, the highest bit of the five on the left.
struct Glyph {
  char c;
  std::uint8_t rows[7];
};
const Glyph kFont[] = {
    {'0', {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}}, {'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
    {'2', {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}}, {'3', {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}},
    {'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}}, {'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
    {'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}}, {'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
    {'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}}, {'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
    {'A', {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}}, {'B', {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}},
    {'C', {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}}, {'D', {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E}},
    {'E', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}}, {'F', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}},
    {'G', {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}}, {'H', {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
    {'I', {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}}, {'J', {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}},
    {'K', {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}}, {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}},
    {'M', {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}}, {'N', {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}},
    {'O', {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}}, {'P', {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}},
    {'Q', {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}}, {'R', {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}},
    {'S', {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}}, {'T', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
    {'U', {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}}, {'V', {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}},
    {'W', {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}}, {'X', {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}},
    {'Y', {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}}, {'Z', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}},
    {' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}}, {'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}},
    {',', {0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08}}, {':', {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}},
    {'-', {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}}, {'+', {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}},
    {'/', {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10}}, {'%', {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}},
    {'#', {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A}}, {'(', {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}},
    {')', {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}}, {'<', {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02}},
    {'>', {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08}}, {'=', {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00}},
    {'_', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}},
};
const std::uint8_t kUnknownGlyph[7] = {0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F};

const std::uint8_t* glyph(char c) {
  if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  for (const Glyph& g : kFont)
    if (g.c == c) return g.rows;
  return kUnknownGlyph;
}

// The part of the picture a shape covers, and how opaque it is at each pixel (0 to 255). The
// whole shape goes in here first and is blended at once: where its pieces overlap, the more
// opaque one counts, not both.
class Mask {
 public:
  // [x0, x1) x [y0, y1), clipped to the picture; whole 2x2 blocks, for the chroma.
  Mask(const ImageView& v, double x0, double y0, double x1, double y1) {
    x0_ = static_cast<int>(std::clamp(std::floor(x0), 0.0, double(v.width))) & ~1;
    y0_ = static_cast<int>(std::clamp(std::floor(y0), 0.0, double(v.height))) & ~1;
    x1_ = std::min(v.width, (static_cast<int>(std::clamp(std::ceil(x1), 0.0, double(v.width))) + 1) & ~1);
    y1_ = std::min(v.height, (static_cast<int>(std::clamp(std::ceil(y1), 0.0, double(v.height))) + 1) & ~1);
    if (!empty()) a_.assign(static_cast<std::size_t>(x1_ - x0_) * (y1_ - y0_), 0);
  }
  bool empty() const { return x1_ <= x0_ || y1_ <= y0_; }
  int x0() const { return x0_; }
  int y0() const { return y0_; }
  int x1() const { return x1_; }
  int y1() const { return y1_; }
  std::uint8_t* row(int y) { return a_.data() + static_cast<std::size_t>(y - y0_) * (x1_ - x0_); }
  const std::uint8_t* row(int y) const { return a_.data() + static_cast<std::size_t>(y - y0_) * (x1_ - x0_); }

  void box(double x0, double y0, double x1, double y1, float opacity) {
    const auto v = static_cast<std::uint8_t>(std::lround(255 * std::clamp(opacity, 0.0f, 1.0f)));
    const int xa = int(std::clamp(x0, double(x0_), double(x1_))), xb = int(std::clamp(x1, double(x0_), double(x1_)));
    const int ya = int(std::clamp(y0, double(y0_), double(y1_))), yb = int(std::clamp(y1, double(y0_), double(y1_)));
    for (int y = ya; y < yb; ++y)
      for (int x = xa; x < xb; ++x) row(y)[x - x0_] = std::max(row(y)[x - x0_], v);
  }

  // All pixels whose centre is within `r` of the segment, row by row: what a row cuts out of
  // such a shape is one piece.
  void segment(PointF a, PointF b, double r, float oa, float ob) {
    const double dx = double(b.x) - a.x, dy = double(b.y) - a.y, len2 = dx * dx + dy * dy, len = std::sqrt(len2);
    const double nx = len > 0 ? -dy / len * r : 0, ny = len > 0 ? dx / len * r : 0;
    const double qx[4] = {a.x + nx, b.x + nx, b.x - nx, a.x - nx}, qy[4] = {a.y + ny, b.y + ny, b.y - ny, a.y - ny};
    const double top = std::clamp(std::floor(std::min(a.y, b.y) - r), double(y0_), double(y1_));
    const double bottom = std::clamp(std::ceil(std::max(a.y, b.y) + r), double(y0_), double(y1_));
    for (int y = int(top); y < int(bottom); ++y) {
      const double cy = y + 0.5;
      double lo = INFINITY, hi = -INFINITY;
      for (const PointF& p : {a, b}) {
        const double h = r * r - (cy - p.y) * (cy - p.y);
        if (h < 0) continue;
        lo = std::min(lo, p.x - std::sqrt(h));
        hi = std::max(hi, p.x + std::sqrt(h));
      }
      for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        if ((qy[i] > cy) == (qy[j] > cy)) continue;
        const double x = qx[i] + (cy - qy[i]) * (qx[j] - qx[i]) / (qy[j] - qy[i]);
        lo = std::min(lo, x);
        hi = std::max(hi, x);
      }
      if (!(lo <= hi)) continue;
      const int xa = int(std::clamp(std::ceil(lo - 0.5), double(x0_), double(x1_)));
      const int xb = int(std::clamp(std::floor(hi - 0.5) + 1, double(x0_), double(x1_)));
      std::uint8_t* m = row(y);
      for (int x = xa; x < xb; ++x) {
        const double s = len2 > 0 ? std::clamp(((x + 0.5 - a.x) * dx + (cy - a.y) * dy) / len2, 0.0, 1.0) : 1.0;
        const auto v = static_cast<std::uint8_t>(255 * (oa + s * (ob - oa)) + 0.5);
        if (v > m[x - x0_]) m[x - x0_] = v;
      }
    }
  }

 private:
  int x0_, y0_, x1_, y1_;
  std::vector<std::uint8_t> a_;
};

inline std::uint8_t mix(std::uint8_t under, std::uint8_t over, int a) {
  return static_cast<std::uint8_t>((under * (255 - a) + over * a + 127) / 255);
}

// Lay a colour over the picture. In 4:2:0 a chroma sample gets the opacity of the most opaque of
// its four pixels, so that a thin line has its colour too.
void blend(const ImageView& dst, const Mask& m, std::uint32_t abgr) {
  if (m.empty()) return;
  const int r = abgr & 0xFF, g = (abgr >> 8) & 0xFF, b = (abgr >> 16) & 0xFF;
  std::uint8_t* base = dst.bytePtr();
  const std::size_t stride = dst.rowBytes();
  if (!isPlanarYuv(dst.format)) {
    const int bpp = bytesPerPixel(dst.format);
    std::uint8_t px[4] = {std::uint8_t(r), std::uint8_t(g), std::uint8_t(b), 255};
    if (dst.format == PixelFormat::BGR888 || dst.format == PixelFormat::BGRA8888) std::swap(px[0], px[2]);
    if (dst.format == PixelFormat::GRAY8) px[0] = std::uint8_t(std::lround(0.299f * r + 0.587f * g + 0.114f * b));
    for (int y = m.y0(); y < m.y1(); ++y) {
      const std::uint8_t* a = m.row(y);
      std::uint8_t* p = base + y * stride + std::size_t(m.x0()) * bpp;
      for (int x = m.x0(); x < m.x1(); ++x, ++a, p += bpp)
        if (*a)
          for (int c = 0; c < bpp; ++c) p[c] = mix(p[c], px[c], *a);
    }
    return;
  }
  // (the same numbers as rgaDrawRects() and the hardware's fill: BT.601, studio swing)
  const auto yv = std::uint8_t(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
  const auto cb = std::uint8_t(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
  const auto cr = std::uint8_t(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
  const bool planar = dst.format == PixelFormat::YUV420P;
  const std::size_t cstride = planar ? stride / 2 : stride;
  std::uint8_t* uv = base + dst.uvOffset();
  std::uint8_t* first = uv + (dst.format == PixelFormat::NV21 ? 1 : 0);
  std::uint8_t* second = planar ? uv + cstride * std::size_t(dst.effHStride() / 2) : uv + (dst.format == PixelFormat::NV21 ? 0 : 1);
  const int step = planar ? 1 : 2;
  for (int y = m.y0(); y < m.y1(); y += 2) {
    const bool two = y + 1 < m.y1();
    const std::uint8_t* a0 = m.row(y);
    const std::uint8_t* a1 = two ? m.row(y + 1) : a0;
    std::uint8_t* p0 = base + y * stride;
    std::uint8_t* p1 = two ? p0 + stride : p0;
    for (int x = m.x0(); x < m.x1(); x += 2, a0 += 2, a1 += 2) {
      const int n = x + 1 < m.x1() ? 2 : 1;
      int most = 0;
      for (int i = 0; i < n; ++i) {
        if (a0[i]) p0[x + i] = mix(p0[x + i], yv, a0[i]);
        if (two && a1[i]) p1[x + i] = mix(p1[x + i], yv, a1[i]);
        most = std::max({most, int(a0[i]), int(a1[i])});
      }
      // (a picture of odd size has no chroma sample of its own for its last column and row)
      if (!most || x / 2 >= dst.width / 2 || y / 2 >= dst.height / 2) continue;
      std::uint8_t& u = first[(y / 2) * cstride + (x / 2) * step];
      std::uint8_t& w = second[(y / 2) * cstride + (x / 2) * step];
      u = mix(u, cb, most);
      w = mix(w, cr, most);
    }
  }
}

void drawLine(const ImageView& dst, const PolylineSpec& l) {
  const std::size_t n = l.points.size();
  RCDL_REQUIRE(l.opacity.empty() || l.opacity.size() == n, "drawShapes: one opacity per point, or none");
  if (n == 0 || !(l.thickness > 0)) return;
  const double r = 0.5 * std::min(l.thickness, 1000.0f);
  double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
  for (const PointF& p : l.points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return;
    x0 = std::min(x0, double(p.x)), x1 = std::max(x1, double(p.x));
    y0 = std::min(y0, double(p.y)), y1 = std::max(y1, double(p.y));
  }
  Mask m(dst, x0 - r, y0 - r, x1 + r + 1, y1 + r + 1);
  if (m.empty()) return;
  const auto opacity = [&](std::size_t i) { return l.opacity.empty() ? 1.0f : std::clamp(l.opacity[i], 0.0f, 1.0f); };
  if (n == 1) m.segment(l.points[0], l.points[0], r, opacity(0), opacity(0));
  for (std::size_t i = 0; i + 1 < n + (l.closed && n > 2 ? 1 : 0); ++i) {
    const std::size_t j = (i + 1) % n;
    m.segment(l.points[i], l.points[j], r, opacity(i), opacity(j));
  }
  blend(dst, m, l.abgr);
}

void drawText(const ImageView& dst, const TextSpec& t) {
  if (t.text.empty() || t.scale < 1 || !std::isfinite(t.x) || !std::isfinite(t.y)) return;
  const double s = std::min(t.scale, 200), x0 = std::floor(t.x), y0 = std::floor(t.y);
  const double w = (6.0 * t.text.size() - 1) * s, h = 7 * s;
  Mask back(dst, x0 - s, y0 - s, x0 + w + s, y0 + h + s), m(dst, x0, y0, x0 + w, y0 + h);
  if (!back.empty() && t.back > 0) {
    back.box(x0 - s, y0 - s, x0 + w + s, y0 + h + s, t.back);
    blend(dst, back, 0xFF000000u);
  }
  if (m.empty()) return;
  for (std::size_t i = 0; i < t.text.size(); ++i) {
    const double gx = x0 + 6 * s * i;
    if (gx >= m.x1() || gx + 5 * s <= m.x0()) continue;
    const std::uint8_t* rows = glyph(t.text[i]);
    for (int y = 0; y < 7; ++y)
      for (int x = 0; x < 5; ++x)
        if (rows[y] >> (4 - x) & 1) m.box(gx + x * s, y0 + y * s, gx + (x + 1) * s, y0 + (y + 1) * s, 1.0f);
  }
  blend(dst, m, t.abgr);
}

// The destination as the CPU sees it, mapped here if it is a dma-buf without a mapping, and in
// step with the cache for as long as this lives.
class CpuWrite {
 public:
  explicit CpuWrite(const ImageView& dst) : view_(dst) {
    if (view_.data == nullptr) {
      bytes_ = dst.bytes();
      map_ = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, dst.fd, 0);
      RCDL_REQUIRE(map_ != MAP_FAILED, "drawShapes: could not mmap the destination dma-buf");
      view_.data = map_;
    }
    if (dst.fd < 0) return;
    // What the caller wrote with the CPU and did not end goes to memory first; then what the
    // hardware wrote comes in.
    dmaBufSyncEnd(dst.fd, /*read=*/false, /*write=*/true);
    dmaBufSyncStart(dst.fd, /*read=*/true, /*write=*/true);
  }
  ~CpuWrite() {
    if (view_.fd >= 0) {
      try {
        dmaBufSyncEnd(view_.fd, true, true);
      } catch (...) {
      }
    }
    if (map_ != nullptr) ::munmap(map_, bytes_);
  }
  CpuWrite(const CpuWrite&) = delete;
  CpuWrite& operator=(const CpuWrite&) = delete;
  const ImageView& view() const noexcept { return view_; }

 private:
  ImageView view_;
  void* map_ = nullptr;
  std::size_t bytes_ = 0;
};

}  // namespace

void drawShapes(const ImageView& dst, const std::vector<PolylineSpec>& lines, const std::vector<TextSpec>& texts) {
  RCDL_REQUIRE(dst.valid(), "drawShapes: the destination view is not usable");
  if (lines.empty() && texts.empty()) return;
  const CpuWrite cpu(dst);
  for (const PolylineSpec& l : lines) drawLine(cpu.view(), l);
  for (const TextSpec& t : texts) drawText(cpu.view(), t);
}

}  // namespace rcdl

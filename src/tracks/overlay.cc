#include "rcdl/tracks/overlay.h"

#include <algorithm>
#include <cmath>

namespace rcdl {

std::uint32_t trackColor(int track_id) noexcept {
  // Steps of the golden ratio round the colour circle: ids near each other land far apart. Three
  // brightnesses take turns.
  const double h = std::fmod((static_cast<std::uint32_t>(track_id) % 100000u) * 0.6180339887498949, 1.0) * 6.0;
  const double v = 255.0 - 40.0 * (static_cast<std::uint32_t>(track_id) % 3u), low = 0.25;
  const auto channel = [&](double shift) {
    const double k = std::fmod(shift + h, 6.0);
    const double c = 1.0 - (1.0 - low) * std::clamp(std::min(k, 4.0 - k), 0.0, 1.0);
    return static_cast<std::uint32_t>(std::lround(v * c));
  };
  return 0xFF000000u | (channel(1.0) << 16) | (channel(3.0) << 8) | channel(5.0);
}

void Overlay::addPath(const std::vector<TrackPoint>& path, std::uint32_t abgr, float thickness, double fade_s,
                      std::int64_t now_us) {
  PolylineSpec l;
  l.abgr = abgr;
  l.thickness = thickness;
  const auto put = [&] {
    if (!l.points.empty()) lines_.push_back(l);
    l.points.clear();
    l.opacity.clear();
  };
  for (const TrackPoint& p : path) {
    if (p.gap) put();
    l.points.push_back({p.x, p.y});
    if (fade_s > 0)
      l.opacity.push_back(
          static_cast<float>(std::clamp(1.0 - static_cast<double>(now_us - p.time_us) / 1e6 / fade_s, 0.0, 1.0)));
  }
  put();
}

void Overlay::addPaths(const TrackHistory& history, float thickness) {
  for (const int id : history.ids())
    addPath(history.path(id), trackColor(id), thickness, history.config().max_age_s, history.nowUs());
}

void Overlay::addLine(const LineCounter& line, std::uint32_t abgr, float thickness, int text_scale) {
  addLine(line.a(), line.b(), line.counts(), abgr, thickness, text_scale);
}

void Overlay::addLine(PointF a, PointF b, const LineCounts& c, std::uint32_t abgr, float thickness, int text_scale) {
  const float dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
  if (!(len > 0)) return;
  const float ux = dx / len, uy = dy / len;  // along the line; (uy, -ux) points to its left, the side "in" leads to
  const float r = std::max(12.0f, 5 * thickness);
  const PointF m{0.5f * (a.x + b.x), 0.5f * (a.y + b.y)};
  const PointF tip{m.x + 2 * r * uy, m.y - 2 * r * ux};
  PolylineSpec l;
  l.abgr = abgr;
  l.thickness = thickness;
  l.points = {a, b};
  lines_.push_back(l);
  l.points = {m, tip};
  lines_.push_back(l);
  l.points = {{tip.x - r * uy + 0.6f * r * ux, tip.y + r * ux + 0.6f * r * uy}, tip,
              {tip.x - r * uy - 0.6f * r * ux, tip.y + r * ux - 0.6f * r * uy}};
  lines_.push_back(l);
  addText("IN " + std::to_string(c.in) + " OUT " + std::to_string(c.out), m.x + r, m.y + r, abgr, text_scale);
}

void Overlay::addZone(const ZoneCounter& zone, std::uint32_t abgr, float thickness, int text_scale) {
  addZone(zone.polygon(), zone.counts().inside, abgr, thickness, text_scale);
}

void Overlay::addZone(const std::vector<PointF>& polygon, std::int64_t inside, std::uint32_t abgr, float thickness,
                      int text_scale) {
  if (polygon.empty()) return;
  PolylineSpec l;
  l.abgr = abgr;
  l.thickness = thickness;
  l.closed = true;
  l.points = polygon;
  // The number goes to the upper left corner: a zone's middle need not be inside it.
  const PointF at = *std::min_element(l.points.begin(), l.points.end(),
                                      [](PointF p, PointF q) { return p.x + p.y < q.x + q.y; });
  lines_.push_back(std::move(l));
  addText(std::to_string(inside), at.x + thickness + text_scale, at.y + thickness + text_scale, abgr, text_scale);
}

void Overlay::addText(const std::string& text, float x, float y, std::uint32_t abgr, int scale) {
  TextSpec t;
  t.text = text;
  t.x = x;
  t.y = y;
  t.abgr = abgr;
  t.scale = scale;
  texts_.push_back(std::move(t));
}

void Overlay::clear() {
  lines_.clear();
  texts_.clear();
}

}  // namespace rcdl

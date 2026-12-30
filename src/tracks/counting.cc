#include "rcdl/tracks/counting.h"

#include <algorithm>
#include <cmath>

#include "rcdl/core/status.h"

namespace rcdl {
namespace {

void check(const CountingConfig& cfg) {
  RCDL_REQUIRE(cfg.margin >= 0 && cfg.margin <= 10, "CountingConfig: margin must be from 0 to 10 box sizes");
  RCDL_REQUIRE(cfg.forget_after_s > 0 && cfg.forget_after_s <= 1e6,
               "CountingConfig: forget_after_s must be above 0 (and at most 1e6)");
}

bool finite(PointF p) { return std::isfinite(p.x) && std::isfinite(p.y); }

bool usable(const Track& t) {
  return std::isfinite(t.x1) && std::isfinite(t.y1) && std::isfinite(t.x2) && std::isfinite(t.y2);
}

double marginOf(const Track& t, const CountingConfig& cfg) {
  const double w = std::max(0.0, double(t.x2) - t.x1), h = std::max(0.0, double(t.y2) - t.y1);
  return cfg.margin * std::sqrt(w * h);
}

double cross(double ax, double ay, double bx, double by) { return ax * by - ay * bx; }

std::int64_t between(std::int64_t t0, std::int64_t t1, double s) {
  return t0 + static_cast<std::int64_t>(std::llround(s * static_cast<double>(t1 - t0)));
}

double segmentDistance(double x, double y, PointF a, PointF b) {
  const double dx = double(b.x) - a.x, dy = double(b.y) - a.y, len = dx * dx + dy * dy;
  double s = len > 0 ? ((x - a.x) * dx + (y - a.y) * dy) / len : 0.0;
  s = std::clamp(s, 0.0, 1.0);
  return std::hypot(x - (a.x + s * dx), y - (a.y + s * dy));
}

// Whether two segments cross in a point inside both.
bool crossing(PointF a, PointF b, PointF c, PointF d) {
  const auto side = [](PointF p, PointF q, PointF r) {
    const double v = cross(double(q.x) - p.x, double(q.y) - p.y, double(r.x) - p.x, double(r.y) - p.y);
    return (v > 0) - (v < 0);
  };
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
}

}  // namespace

void detail::ClassVote::add(int class_id) {
  auto it = std::find_if(votes_.begin(), votes_.end(), [&](const auto& v) { return v.first == class_id; });
  if (it == votes_.end()) {
    if (votes_.size() >= 8) return;
    it = votes_.insert(votes_.end(), {class_id, 0});
  }
  if (it->second < 1000000000) ++it->second;
  if (it->second > best_votes_) {
    best_votes_ = it->second;
    best_ = class_id;
  }
}

// --- a line ----------------------------------------------------------------

LineCounter::LineCounter(PointF a, PointF b, CountingConfig cfg) : a_(a), b_(b), cfg_(cfg) {
  check(cfg_);
  RCDL_REQUIRE(finite(a) && finite(b) && (a.x != b.x || a.y != b.y), "LineCounter: the line needs two different points");
}

std::vector<LineCrossing> LineCounter::update(const std::vector<Track>& tracks, std::int64_t time_us) {
  const std::int64_t now = clock_.advance(time_us);
  const std::int64_t oldest = now - static_cast<std::int64_t>(cfg_.forget_after_s * 1e6);
  ++updates_;
  for (auto it = tracks_.begin(); it != tracks_.end();)
    it = it->second.time_us < oldest ? tracks_.erase(it) : std::next(it);

  const double dx = double(b_.x) - a_.x, dy = double(b_.y) - a_.y, len = std::hypot(dx, dy);
  // The distance from the line, positive on the left of a->b as the picture shows it (y grows downwards).
  const auto distance = [&](PointF p) { return -cross(dx, dy, double(p.x) - a_.x, double(p.y) - a_.y) / len; };

  std::vector<LineCrossing> out;
  for (const Track& t : tracks) {
    if (!usable(t)) continue;
    const PointF p = anchorOf(t, cfg_.anchor);
    const auto put = tracks_.try_emplace(t.track_id);
    State& s = put.first->second;
    if (s.update == updates_) continue;  // (an id twice in one frame: the first)
    s.vote.add(t.class_id);
    const double d = distance(p);
    if (!put.second) {
      // A point on the line itself belongs to the right side here, so that a path over it is one step.
      const double d0 = distance(s.at);
      if ((d0 > 0) != (d > 0)) {
        const double f = d0 / (d0 - d);
        const double x = s.at.x + f * (double(p.x) - s.at.x), y = s.at.y + f * (double(p.y) - s.at.y);
        const double along = ((x - a_.x) * dx + (y - a_.y) * dy) / (len * len);
        if (along >= 0 && along <= 1) {
          s.net += d > 0 ? 1 : -1;
          s.cross = {static_cast<float>(x), static_cast<float>(y)};
          s.cross_us = between(s.time_us, now, f);
        }
      }
    }
    s.at = p;
    s.time_us = now;
    s.update = updates_;
    if (s.side == 0 && d != 0) {  // where it starts: the side it is first seen on, however close
      s.side = d > 0 ? 1 : -1;
      s.net = 0;
    }
    if (!(std::abs(d) > marginOf(t, cfg_))) continue;
    const int side = d > 0 ? 1 : -1;
    // From one side to the other, over the segment. (Over it and back round its end, or the other
    // way round, leaves no step or one against the change of sides.)
    if (s.side == -side && s.net * side > 0) {
      const bool in = side > 0;
      const int cls = s.vote.best();
      LineCounts& c = by_class_[cls];
      ++(in ? total_.in : total_.out);
      ++(in ? c.in : c.out);
      out.push_back({t.track_id, cls, in ? LineDirection::kIn : LineDirection::kOut, s.cross.x, s.cross.y, s.cross_us});
    }
    s.side = side;
    s.net = 0;
  }
  return out;
}

void LineCounter::reset() {
  clock_.reset();
  updates_ = 0;
  tracks_.clear();
  total_ = {};
  by_class_.clear();
}

// --- a zone ----------------------------------------------------------------

ZoneCounter::ZoneCounter(std::vector<PointF> polygon, CountingConfig cfg) : polygon_(std::move(polygon)), cfg_(cfg) {
  check(cfg_);
  const std::size_t n = polygon_.size();
  RCDL_REQUIRE(n >= 3, "ZoneCounter: a polygon has at least three corners");
  double area = 0, around = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const PointF p = polygon_[i], q = polygon_[(i + 1) % n];
    RCDL_REQUIRE(finite(p), "ZoneCounter: a corner is not a number");
    area += cross(double(p.x) - polygon_[0].x, double(p.y) - polygon_[0].y, double(q.x) - polygon_[0].x,
                  double(q.y) - polygon_[0].y) / 2;
    around += std::hypot(double(q.x) - p.x, double(q.y) - p.y);
    for (std::size_t j = i + 1; j < n; ++j)
      RCDL_REQUIRE(!crossing(p, q, polygon_[j], polygon_[(j + 1) % n]),
                   "ZoneCounter: the polygon's edges cross each other (are its corners in order?)");
  }
  RCDL_REQUIRE(std::abs(area) > 1e-6, "ZoneCounter: the polygon has no area");
  // The point deepest inside is at least area / circumference away from the border, in any shape
  // without a hole. Half of that can always be reached.
  max_margin_ = 0.5 * std::abs(area) / around;
}

// Even-odd rule. An edge holds its upper end and not its lower one, so that a ray through a corner
// is counted once.
bool ZoneCounter::contains(double x, double y) const noexcept {
  bool in = false;
  for (std::size_t i = 0, n = polygon_.size(); i < n; ++i) {
    const PointF p = polygon_[i], q = polygon_[(i + 1) % n];
    if ((p.y > y) == (q.y > y)) continue;
    if (x < p.x + (y - p.y) * (double(q.x) - p.x) / (double(q.y) - p.y)) in = !in;
  }
  return in;
}

double ZoneCounter::borderDistance(double x, double y) const noexcept {
  double d = INFINITY;
  for (std::size_t i = 0, n = polygon_.size(); i < n; ++i)
    d = std::min(d, segmentDistance(x, y, polygon_[i], polygon_[(i + 1) % n]));
  return d;
}

void ZoneCounter::enter(int id, State& s, std::vector<ZoneEvent>& out) {
  const bool seen_outside = s.side < 0;
  s.side = 1;
  s.entered_us = s.since_us;
  s.class_id = s.vote.best();
  for (ZoneCounts* c : {&total_, &by_class_[s.class_id]}) {
    ++(seen_outside ? c->entered : c->appeared);
    ++c->inside;
  }
  out.push_back({id, s.class_id, seen_outside ? ZoneEventType::kEntered : ZoneEventType::kAppeared, s.entered_us, 0.0,
                 s.since_at.x, s.since_at.y});
}

void ZoneCounter::leave(int id, State& s, ZoneEventType type, std::int64_t time_us, PointF at,
                        std::vector<ZoneEvent>& out) {
  s.side = -1;
  for (ZoneCounts* c : {&total_, &by_class_[s.class_id]}) {
    ++(type == ZoneEventType::kLeft ? c->left : c->vanished);
    --c->inside;
  }
  out.push_back({id, s.class_id, type, time_us, static_cast<double>(time_us - s.entered_us) / 1e6, at.x, at.y});
}

// The track is known to be on the side its point is on, since `since_us`.
void ZoneCounter::settle(int id, State& s, std::vector<ZoneEvent>& out) {
  if (s.in) enter(id, s, out);
  else if (s.side > 0) leave(id, s, ZoneEventType::kLeft, s.since_us, s.since_at, out);
  s.side = s.in ? 1 : -1;
}

// Whether a way from a to b on one side of the border, with these distances from it at its ends,
// is somewhere farther from it than `margin`. In between it can be at most (da + db + length) / 2
// away; so halve it until that is not enough. (To within a twentieth of a pixel.)
bool ZoneCounter::deeper(double ax, double ay, double da, double bx, double by, double db, double margin) const noexcept {
  if (da > margin || db > margin) return true;
  if (0.5 * (da + db + std::hypot(bx - ax, by - ay)) <= margin + 0.05) return false;
  const double mx = 0.5 * (ax + bx), my = 0.5 * (ay + by), dm = borderDistance(mx, my);
  return deeper(ax, ay, da, mx, my, dm, margin) || deeper(mx, my, dm, bx, by, db, margin);
}

std::vector<ZoneEvent> ZoneCounter::update(const std::vector<Track>& tracks, std::int64_t time_us) {
  const std::int64_t now = clock_.advance(time_us);
  const std::int64_t oldest = now - static_cast<std::int64_t>(cfg_.forget_after_s * 1e6);
  ++updates_;
  std::vector<ZoneEvent> out;
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    State& s = it->second;
    if (s.time_us >= oldest) {
      ++it;
      continue;
    }
    if (s.side > 0) leave(it->first, s, ZoneEventType::kVanished, s.time_us, s.at, out);
    it = tracks_.erase(it);
  }

  std::vector<double> cuts;
  for (const Track& t : tracks) {
    if (!usable(t)) continue;
    const PointF p = anchorOf(t, cfg_.anchor);
    const auto put = tracks_.try_emplace(t.track_id);
    State& s = put.first->second;
    if (s.update == updates_) continue;  // (an id twice in one frame: the first)
    s.vote.add(t.class_id);
    const double margin = std::min(marginOf(t, cfg_), max_margin_);
    const bool in = contains(p.x, p.y);
    if (put.second) {
      s.in = in;
      s.since_us = now;
      s.since_at = p;
    } else if (p.x != s.at.x || p.y != s.at.y) {
      // The way from the last sighting, cut where it meets the border.
      const double x0 = s.at.x, y0 = s.at.y, dx = p.x - x0, dy = p.y - y0;
      cuts.assign({0.0, 1.0});
      for (std::size_t i = 0, n = polygon_.size(); i < n; ++i) {
        const PointF a = polygon_[i], b = polygon_[(i + 1) % n];
        const double ex = double(b.x) - a.x, ey = double(b.y) - a.y;
        const double den = cross(dx, dy, ex, ey);
        if (den == 0) continue;  // (along the edge: its neighbours cut)
        const double f = cross(a.x - x0, a.y - y0, ex, ey) / den, g = cross(a.x - x0, a.y - y0, dx, dy) / den;
        if (f > 0 && f < 1 && g >= -1e-9 && g <= 1 + 1e-9) cuts.push_back(f);
      }
      std::sort(cuts.begin(), cuts.end());
      for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
        const double f0 = cuts[i], f1 = cuts[i + 1];
        if (f1 - f0 < 1e-9) continue;
        const double fm = 0.5 * (f0 + f1);
        const bool part_in = contains(x0 + fm * dx, y0 + fm * dy);
        if (part_in != s.in) {
          s.in = part_in;
          s.since_us = between(s.time_us, now, f0);
          s.since_at = {static_cast<float>(x0 + f0 * dx), static_cast<float>(y0 + f0 * dy)};
        }
        // Far enough on that side to count?
        if (s.side == (part_in ? 1 : -1)) continue;
        const double ax = x0 + f0 * dx, ay = y0 + f0 * dy, bx = x0 + f1 * dx, by = y0 + f1 * dy;
        if (deeper(ax, ay, borderDistance(ax, ay), bx, by, borderDistance(bx, by), margin)) settle(t.track_id, s, out);
      }
      if (in != s.in) {  // (it ends on the border itself)
        s.in = in;
        s.since_us = now;
        s.since_at = p;
      }
    }
    s.at = p;
    s.time_us = now;
    s.update = updates_;
    // Its first side is the one it is first seen on, however close to the border; after that the margin holds.
    if (s.side != (in ? 1 : -1) && borderDistance(p.x, p.y) > (s.side == 0 ? 0.0 : margin)) settle(t.track_id, s, out);
  }
  return out;
}

std::vector<ZoneStay> ZoneCounter::inside() const {
  std::vector<ZoneStay> out;
  for (const auto& [id, s] : tracks_)
    if (s.side > 0) out.push_back({id, s.class_id, s.entered_us, static_cast<double>(s.time_us - s.entered_us) / 1e6});
  return out;
}

void ZoneCounter::reset() {
  clock_.reset();
  updates_ = 0;
  tracks_.clear();
  total_ = {};
  by_class_.clear();
}

}  // namespace rcdl

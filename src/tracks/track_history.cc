#include "rcdl/tracks/track_history.h"

#include <cmath>

#include "rcdl/core/status.h"

namespace rcdl {

PointF anchorOf(const Track& t, TrackAnchor anchor) noexcept {
  return {0.5f * (t.x1 + t.x2), anchor == TrackAnchor::kCenter ? 0.5f * (t.y1 + t.y2) : t.y2};
}

TrackHistory::TrackHistory(TrackHistoryConfig cfg) : cfg_(cfg) {
  RCDL_REQUIRE(cfg_.max_points >= 1, "TrackHistory: max_points must be at least 1");
  RCDL_REQUIRE(cfg_.max_age_s > 0 && cfg_.max_age_s <= 1e6, "TrackHistory: max_age_s must be above 0 (and at most 1e6)");
}

void TrackHistory::update(const std::vector<Track>& tracks, std::int64_t time_us) {
  const std::int64_t now = clock_.advance(time_us);
  const std::int64_t oldest = now - static_cast<std::int64_t>(cfg_.max_age_s * 1e6);
  ++updates_;
  // Old points first: a track that comes back after longer than that starts a new path.
  for (auto it = paths_.begin(); it != paths_.end();) {
    auto& p = it->second.points;
    while (!p.empty() && p.front().time_us < oldest) p.pop_front();
    it = p.empty() ? paths_.erase(it) : std::next(it);
  }
  for (const Track& t : tracks) {
    const PointF at = anchorOf(t, cfg_.anchor);
    if (!std::isfinite(at.x) || !std::isfinite(at.y)) continue;
    Path& p = paths_[t.track_id];
    if (p.update == updates_) continue;  // (an id twice in one frame: the first)
    p.points.push_back({at.x, at.y, now, !p.points.empty() && p.update + 1 != updates_});
    p.update = updates_;
    if (p.points.size() > static_cast<std::size_t>(cfg_.max_points)) p.points.pop_front();
  }
}

std::vector<TrackPoint> TrackHistory::path(int track_id) const {
  const auto it = paths_.find(track_id);
  if (it == paths_.end()) return {};
  return {it->second.points.begin(), it->second.points.end()};
}

std::vector<int> TrackHistory::ids() const {
  std::vector<int> out;
  for (const auto& p : paths_) out.push_back(p.first);
  return out;
}

void TrackHistory::reset() {
  clock_.reset();
  updates_ = 0;
  paths_.clear();
}

}  // namespace rcdl

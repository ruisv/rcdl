#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

#include "rcdl/preproc/geometry.h"
#include "rcdl/tracks/byte_tracker.h"
#include "rcdl/tracks/track_clock.h"

namespace rcdl {

/// The point of a track's box that stands for the object.
enum class TrackAnchor {
  kCenter,
  kBottomCenter,  ///< where something standing on the ground touches it
};

PointF anchorOf(const Track& track, TrackAnchor anchor) noexcept;

/// Where a track was at one moment.
struct TrackPoint {
  float x, y;
  std::int64_t time_us;
  bool gap;  ///< the track was missing in an update between the point before and this one
};

struct TrackHistoryConfig {
  TrackAnchor anchor = TrackAnchor::kBottomCenter;
  int max_points = 64;     ///< a track's latest points that are kept
  double max_age_s = 2.0;  ///< points older than this are dropped
};

/// The way each track has come: its latest points, by track id. Pure bookkeeping, no pixels.
///
/// Call update() once per frame with the tracker's result, also when it is empty. A track that is
/// lost keeps its points until they are too old, so one that is found again under its id goes on
/// where it stopped (the point after the hole has `gap` set). An id is forgotten with its last
/// point; so memory depends on `max_points` and on the tracks of the last `max_age_s` seconds, not
/// on how long the program runs.
///
/// `time_us` is the frame's time (VideoFrame::ptsUs()). None (below zero), or one that has not
/// advanced, counts as one frame, see StreamClock. A jump forward makes the older points old: a
/// path does not reach over a hole longer than `max_age_s`.
///
/// Points are picture coordinates: with a moving camera a path shows both motions. ByteTracker::
/// reset() starts ids at 1 again: reset this with it.
class TrackHistory {
 public:
  explicit TrackHistory(TrackHistoryConfig cfg = {});

  void update(const std::vector<Track>& tracks, std::int64_t time_us);

  /// The points of one track, oldest first; empty for an id that is not known (any more).
  std::vector<TrackPoint> path(int track_id) const;
  /// The ids that have a path, ascending. Tracks that are missing now are among them.
  std::vector<int> ids() const;
  /// The time of the last update on the scale of TrackPoint::time_us, to tell a point's age.
  std::int64_t nowUs() const noexcept { return clock_.nowUs(); }
  void reset();

  const TrackHistoryConfig& config() const noexcept { return cfg_; }

 private:
  struct Path {
    std::deque<TrackPoint> points;
    std::uint64_t update = 0;  // the update that saw it last
  };
  TrackHistoryConfig cfg_;
  StreamClock clock_;
  std::uint64_t updates_ = 0;
  std::map<int, Path> paths_;
};

}  // namespace rcdl

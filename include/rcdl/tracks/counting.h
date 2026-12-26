#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "rcdl/preproc/geometry.h"
#include "rcdl/tracks/byte_tracker.h"
#include "rcdl/tracks/track_clock.h"
#include "rcdl/tracks/track_history.h"

namespace rcdl {

// ===========================================================================
// Counting tracks at a line and in a zone (pure geometry, no pixels)
// ===========================================================================
//
// Both take the tracker's result once per frame, also when it is empty, with the frame's time.
// An object is one point of its box, and between two sightings it is taken to have moved
// straight: so it is counted also when it was never seen on the line, or in the zone, itself.
//
// JITTER. A box is never still, and one that stands on the border would be counted again and
// again. So a track changes sides only when its point is farther than `margin` beyond the border.
// Closer than that, it stays on the side it had.
//
// THE FIRST SIDE a track is seen on is where it starts, however close to the border (exactly on it: the
// side it leaves it for); that is no crossing. So an object first seen standing on the border can count
// once, when its box shifts beyond the margin on the other side. A new id is a new
// object here: when the tracker loses an object just before the border and finds it behind under
// another id, that crossing is not counted.
//
// TIME. None (below zero), or one that has not advanced, counts as one frame (StreamClock). A track
// missing for longer than `forget_after_s` is forgotten; that includes one that is there before and
// after a hole in the stream, or a jump of its clock, of that length. Its stay in a zone ends where
// it was last seen, so no dwell time contains such a hole.
//
// CLASSES. A detector may change its mind about an object. A track counts as the class it has
// been seen as most often so far, and a stay in a zone keeps the class it began with.

struct CountingConfig {
  TrackAnchor anchor = TrackAnchor::kBottomCenter;
  /// How far beyond the border a track must be to have changed sides, as a part of its box's size
  /// (the square root of its area); 0.05 is about 6 pixels for a person 200 pixels high. For a
  /// zone never more than half of what its narrowest shape allows, so that a narrow one still
  /// counts. 0: every step over the border counts.
  float margin = 0.05f;
  /// How long a missing track is waited for. Longer than the tracker keeps a lost one
  /// (`track_buffer / 30` seconds), or an object found again is taken for one just come.
  double forget_after_s = 2.0;
};

namespace detail {
/// The class a track has been seen as most often.
class ClassVote {
 public:
  void add(int class_id);
  int best() const noexcept { return best_; }

 private:
  std::vector<std::pair<int, int>> votes_;  // class, times; the 8 classes seen first
  int best_ = -1;
  int best_votes_ = 0;
};
}  // namespace detail

// --- a line ----------------------------------------------------------------

/// Which way a track crossed the line from `a` to `b`, looking from a to b on the picture.
enum class LineDirection {
  kIn,   ///< from the right side to the left: upwards over a line drawn from left to right
  kOut,  ///< from the left side to the right
};

struct LineCrossing {
  int track_id;
  int class_id;
  LineDirection direction;
  float x, y;            ///< where it crossed
  std::int64_t time_us;  ///< when, between the two sightings; it is reported once beyond the margin
};

struct LineCounts {
  std::int64_t in = 0;
  std::int64_t out = 0;
};

/// Counts the tracks that cross the line segment from `a` to `b`, by direction and class. Going
/// round an end of the segment to the other side is no crossing.
class LineCounter {
 public:
  LineCounter(PointF a, PointF b, CountingConfig cfg = {});

  /// Take a frame's tracks; returns the crossings found in it.
  std::vector<LineCrossing> update(const std::vector<Track>& tracks, std::int64_t time_us);

  LineCounts counts() const noexcept { return total_; }
  const std::map<int, LineCounts>& countsByClass() const noexcept { return by_class_; }
  /// Tracks remembered now (bounded by those of the last `forget_after_s`).
  std::size_t trackCount() const noexcept { return tracks_.size(); }
  void reset();

  PointF a() const noexcept { return a_; }
  PointF b() const noexcept { return b_; }
  const CountingConfig& config() const noexcept { return cfg_; }

 private:
  struct State {
    PointF at;
    std::int64_t time_us = 0;
    std::uint64_t update = 0;
    int side = 0;  // the side it is known to be on: 1 left of a->b, -1 right, 0 none yet
    int net = 0;   // steps over the segment since then, to the left minus to the right
    PointF cross;  // the last of them
    std::int64_t cross_us = 0;
    detail::ClassVote vote;
  };
  PointF a_, b_;
  CountingConfig cfg_;
  StreamClock clock_;
  std::uint64_t updates_ = 0;
  std::map<int, State> tracks_;
  LineCounts total_;
  std::map<int, LineCounts> by_class_;
};

// --- a zone ----------------------------------------------------------------

enum class ZoneEventType {
  kEntered,   ///< came in over the border
  kLeft,      ///< went out over the border
  kAppeared,  ///< inside when first seen
  kVanished,  ///< missing for longer than `forget_after_s`, and inside when last seen
};

struct ZoneEvent {
  int track_id;
  int class_id;
  ZoneEventType type;
  std::int64_t time_us;  ///< when it happened: on the way between two sightings, or the sighting itself
  double dwell_s;        ///< kLeft, kVanished: how long the stay was; 0 for the others
  float x, y;            ///< where the track was then: on the border, or where it was seen
};

/// entered + appeared - left - vanished = inside, at any time and for every class.
struct ZoneCounts {
  std::int64_t entered = 0;
  std::int64_t left = 0;
  std::int64_t appeared = 0;
  std::int64_t vanished = 0;
  std::int64_t inside = 0;  ///< now; a track that is missing counts until it is forgotten
};

/// A track that is in the zone now.
struct ZoneStay {
  int track_id;
  int class_id;
  std::int64_t since_us;
  double dwell_s;  ///< up to when it was last seen
};

/// Watches a polygon: who comes in and goes out, who is inside, and for how long. A track that
/// passes through between two frames is reported as entered and left in one update, if its way
/// led deeper into the zone than the margin (cutting a corner is not enough). In the same way, one
/// whose way led out and in again has left and entered.
class ZoneCounter {
 public:
  /// `polygon`: at least three corners in order, either way round; the last one is joined to the
  /// first. It may be concave, but its edges must not cross each other.
  explicit ZoneCounter(std::vector<PointF> polygon, CountingConfig cfg = {});

  /// Take a frame's tracks; returns what happened, a track's events in their order.
  std::vector<ZoneEvent> update(const std::vector<Track>& tracks, std::int64_t time_us);

  /// The tracks inside now, by id.
  std::vector<ZoneStay> inside() const;
  ZoneCounts counts() const noexcept { return total_; }
  const std::map<int, ZoneCounts>& countsByClass() const noexcept { return by_class_; }
  /// Tracks remembered now (bounded by those of the last `forget_after_s`).
  std::size_t trackCount() const noexcept { return tracks_.size(); }
  void reset();

  const std::vector<PointF>& polygon() const noexcept { return polygon_; }
  const CountingConfig& config() const noexcept { return cfg_; }

 private:
  struct State {
    PointF at;
    std::int64_t time_us = 0;
    std::uint64_t update = 0;
    int side = 0;               // the side it is known to be on: 1 inside, -1 outside, 0 not known yet
    bool in = false;            // the side its point is on
    std::int64_t since_us = 0;  // when its point last changed sides, and where
    PointF since_at;
    std::int64_t entered_us = 0;
    int class_id = -1;  // the stay's
    detail::ClassVote vote;
  };
  void enter(int id, State& s, std::vector<ZoneEvent>& out);
  void leave(int id, State& s, ZoneEventType type, std::int64_t time_us, PointF at, std::vector<ZoneEvent>& out);
  void settle(int id, State& s, std::vector<ZoneEvent>& out);
  bool deeper(double ax, double ay, double da, double bx, double by, double db, double margin) const noexcept;
  bool contains(double x, double y) const noexcept;
  double borderDistance(double x, double y) const noexcept;

  std::vector<PointF> polygon_;
  CountingConfig cfg_;
  double max_margin_ = 0;
  StreamClock clock_;
  std::uint64_t updates_ = 0;
  std::map<int, State> tracks_;
  ZoneCounts total_;
  std::map<int, ZoneCounts> by_class_;
};

}  // namespace rcdl

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rcdl/preproc/draw.h"
#include "rcdl/tracks/counting.h"
#include "rcdl/tracks/track_history.h"

namespace rcdl {

/// A track's colour (0xAABBGGRR): always the same for an id, and well apart for ids that follow
/// each other.
std::uint32_t trackColor(int track_id) noexcept;

/// What to draw over a frame: paths, lines, zones, texts. Pure geometry, it holds no picture;
/// drawOverlay() draws it, and its lists can be read for a renderer of your own.
class Overlay {
 public:
  /// The way a track has come. It fades out over `fade_s` seconds before `now_us`
  /// (TrackHistory::nowUs()); 0: opaque all along. Where the track was missing, the path has a hole.
  void addPath(const std::vector<TrackPoint>& path, std::uint32_t abgr, float thickness = 3, double fade_s = 0,
               std::int64_t now_us = 0);
  /// Every path of a history, each in its track's colour, fading out over the history's max_age_s.
  void addPaths(const TrackHistory& history, float thickness = 3);
  /// A counting line, an arrow in its middle for the way that counts as in, and "IN 3 OUT 5".
  void addLine(const LineCounter& line, std::uint32_t abgr = 0xFF00D7FFu, float thickness = 3, int text_scale = 3);
  /// The same from the line and its counts, without a counter (one that runs elsewhere).
  void addLine(PointF a, PointF b, const LineCounts& counts, std::uint32_t abgr = 0xFF00D7FFu, float thickness = 3,
               int text_scale = 3);
  /// A zone's border and the number of tracks inside.
  void addZone(const ZoneCounter& zone, std::uint32_t abgr = 0xFFFFB000u, float thickness = 3, int text_scale = 3);
  void addZone(const std::vector<PointF>& polygon, std::int64_t inside, std::uint32_t abgr = 0xFFFFB000u,
               float thickness = 3, int text_scale = 3);
  void addText(const std::string& text, float x, float y, std::uint32_t abgr = 0xFFFFFFFFu, int scale = 2);

  bool empty() const noexcept { return lines_.empty() && texts_.empty(); }
  void clear();
  const std::vector<PolylineSpec>& lines() const noexcept { return lines_; }
  const std::vector<TextSpec>& texts() const noexcept { return texts_; }

 private:
  std::vector<PolylineSpec> lines_;
  std::vector<TextSpec> texts_;
};

/// Draw it with the CPU; see drawShapes(), also for what a decoded frame needs first.
inline void drawOverlay(const ImageView& dst, const Overlay& overlay) {
  drawShapes(dst, overlay.lines(), overlay.texts());
}

}  // namespace rcdl

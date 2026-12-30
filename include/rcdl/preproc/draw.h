#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rcdl/preproc/geometry.h"
#include "rcdl/preproc/image.h"

namespace rcdl {

/// Connected straight lines, in the picture's pixels. A pixel's centre is at (x + 0.5, y + 0.5).
struct PolylineSpec {
  std::vector<PointF> points;  ///< one point alone is a dot
  /// How opaque the line is at each point, 0 to 1, in between evenly changing; empty: opaque.
  std::vector<float> opacity;
  std::uint32_t abgr = 0xFFFFFFFFu;  ///< 0xAABBGGRR as in RectSpec; its alpha is not used
  float thickness = 2;
  bool closed = false;  ///< the last point joined to the first
};

/// A line of text in a built-in 5 x 7 font: digits, letters (all as capitals), space and
/// . , : - + / % # ( ) < > = _ ; anything else is drawn as an empty box.
struct TextSpec {
  std::string text;
  float x = 0, y = 0;  ///< its top left corner
  int scale = 2;       ///< picture pixels per font pixel; a letter is 6 * scale wide, 7 * scale high
  std::uint32_t abgr = 0xFFFFFFFFu;
  float back = 0.5f;   ///< how opaque the black behind it is, 0 to 1
};

/// Draw lines, then texts over them, with the CPU, clipped to the picture. Every format but
/// PixelFormat::Unknown; colours as rgaDrawRects() writes them. `dst` may be host memory or a
/// dma-buf: that is mapped and synchronised once for the whole call, and nothing else may write to it
/// meanwhile. (There is no RGA variant: it fills upright rectangles only.)
///
/// A decoded frame needs VideoFrame::makeWritable() first: the decoder predicts later frames from
/// its buffer, and would carry the drawing along.
void drawShapes(const ImageView& dst, const std::vector<PolylineSpec>& lines, const std::vector<TextSpec>& texts);

}  // namespace rcdl

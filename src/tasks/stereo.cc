#include "rcdl/tasks/stereo.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
void observe(DepthMap& m, bool skip_zero) {
  float lo = std::numeric_limits<float>::max(), hi = std::numeric_limits<float>::lowest();
  for (float v : m.data) {
    if (skip_zero && v == 0.0f) continue;
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  m.vmin = lo <= hi ? lo : 0.0f;
  m.vmax = lo <= hi ? hi : 0.0f;
}
}  // namespace

DepthMap decodeDisparity(const float* data, int w, int h, int in_w, int src_w, int src_h) {
  RCDL_REQUIRE(data != nullptr && w > 0 && h > 0 && in_w > 0 && src_w > 0 && src_h > 0,
               "RCDL decodeDisparity: bad map or sizes");
  DepthMap in;
  in.width = w;
  in.height = h;
  in.data.assign(data, data + static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
  DepthMap out = (w == src_w && h == src_h) ? std::move(in) : depthResize(in, src_w, src_h);
  const float k = static_cast<float>(src_w) / static_cast<float>(in_w);
  for (float& v : out.data) v *= k;
  observe(out, false);
  return out;
}

DepthMap disparityToDepth(const DepthMap& disparity, float focal_px, float baseline, float min_disparity) {
  DepthMap out;
  out.width = disparity.width;
  out.height = disparity.height;
  out.data.resize(disparity.data.size());
  const float fb = focal_px * baseline;
  const float lo = std::max(min_disparity, 1e-6f);
  for (std::size_t i = 0; i < disparity.data.size(); ++i) {
    const float d = disparity.data[i];
    out.data[i] = d >= lo ? fb / d : 0.0f;
  }
  observe(out, true);
  return out;
}

StereoMatcher::StereoMatcher(Engine& engine) : engine_(engine) {
  const std::string who = "RCDL StereoMatcher: ";
  if (engine_.numInputs() != 2) throw Error(-1, who + "the model takes a left and a right image");
  const std::vector<int> a = detail::logicalInputShape(engine_, 0);
  const std::vector<int> b = detail::logicalInputShape(engine_, 1);
  if (a.size() != 4 || a != b)
    throw Error(-1, who + "the two inputs must be images of one size, got " + detail::shapeStr(a) + " and " +
                        detail::shapeStr(b));
  in_h_ = a[2];
  in_w_ = a[3];
  const std::vector<int> o = detail::logicalOutputShape(engine_, 0);
  if (o.size() != 4 || o[0] != 1 || o[1] != 1)
    throw Error(-1, who + "the disparity must be [1, 1, h, w], got " + detail::shapeStr(o));
  out_h_ = o[2];
  out_w_ = o[3];
}

DepthMap StereoMatcher::postprocess(int src_w, int src_h) const {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL StereoMatcher: the source pair has no extent");
  std::vector<float> scratch;
  std::vector<int> shape;
  const float* d = detail::outputFloat(engine_, 0, scratch, shape);
  // (disparities in the input's pixels, whatever the map's own size)
  return decodeDisparity(d, out_w_, out_h_, in_w_, src_w, src_h);
}

}  // namespace rcdl

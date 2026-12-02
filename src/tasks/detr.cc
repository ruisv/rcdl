#include "rcdl/tasks/detr.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "RCDL DetrDetector: ";
// COCO's 80 category ids in index order (the 11 gaps: 12 26 29 30 45 66 68 69 71 83, and 0).
constexpr int kCocoIds[80] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                              22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                              46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
                              67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};
}  // namespace

int cocoCategoryToIndex(int category_id) noexcept {
  const int* end = kCocoIds + 80;
  const int* it = std::lower_bound(kCocoIds, end, category_id);
  return it != end && *it == category_id ? static_cast<int>(it - kCocoIds) : -1;
}

namespace {
struct Pair {
  Detection d;
  int query;
};

std::vector<Pair> detrPairs(const float* boxes, const float* logits, int queries, int classes, const DetrConfig& cfg,
                            float img_w, float img_h) {
  std::vector<Pair> out;
  if (queries <= 0 || classes <= 0 || cfg.max_dets <= 0) return out;
  // A logit passes where sigmoid(logit) >= conf: compare logits, take the
  // sigmoid of the few that pass.
  const float c = std::min(std::max(cfg.conf_thresh, 1e-6f), 1.0f - 1e-6f);
  const float lo = cfg.apply_sigmoid ? std::log(c / (1.0f - c)) : cfg.conf_thresh;
  for (int q = 0; q < queries; ++q) {
    const float* l = logits + static_cast<std::size_t>(q) * classes;
    const float* b = boxes + static_cast<std::size_t>(q) * 4;
    for (int k = 0; k < classes; ++k) {
      if (!(l[k] >= lo)) continue;
      const int id = cfg.coco_category_ids ? cocoCategoryToIndex(k) : k;
      if (id < 0) continue;
      const float s = cfg.apply_sigmoid ? 1.0f / (1.0f + std::exp(-l[k])) : l[k];
      if (s < cfg.conf_thresh) continue;
      const float cx = b[0] * img_w, cy = b[1] * img_h, hw = 0.5f * b[2] * img_w, hh = 0.5f * b[3] * img_h;
      Detection d;
      d.x1 = std::min(std::max(cx - hw, 0.0f), img_w);
      d.y1 = std::min(std::max(cy - hh, 0.0f), img_h);
      d.x2 = std::min(std::max(cx + hw, 0.0f), img_w);
      d.y2 = std::min(std::max(cy + hh, 0.0f), img_h);
      d.score = s;
      d.class_id = id;
      out.push_back({d, q});
    }
  }
  std::stable_sort(out.begin(), out.end(), [](const Pair& a, const Pair& b) { return a.d.score > b.d.score; });
  if (out.size() > static_cast<std::size_t>(cfg.max_dets)) out.resize(static_cast<std::size_t>(cfg.max_dets));
  return out;
}
}  // namespace

std::vector<Detection> decodeDetr(const float* boxes, const float* logits, int queries, int classes,
                                  const DetrConfig& cfg, float img_w, float img_h) {
  std::vector<Detection> out;
  for (const Pair& p : detrPairs(boxes, logits, queries, classes, cfg, img_w, img_h)) out.push_back(p.d);
  return out;
}

std::vector<InstanceMask> decodeDetrSeg(const float* boxes, const float* logits, const float* masks, int queries,
                                        int classes, int mh, int mw, const DetrConfig& cfg, int img_w, int img_h) {
  std::vector<InstanceMask> out;
  if (mh <= 0 || mw <= 0 || img_w <= 0 || img_h <= 0) return out;
  // Bilinear source coordinates (align corners off) of every image column and row.
  auto axis = [](int n, int m, std::vector<int>& i0, std::vector<float>& f) {
    i0.resize(static_cast<std::size_t>(n));
    f.resize(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
      float u = (static_cast<float>(k) + 0.5f) * static_cast<float>(m) / static_cast<float>(n) - 0.5f;
      u = std::min(std::max(u, 0.0f), static_cast<float>(m - 1));
      const int a = std::min(static_cast<int>(u), m - 1);
      i0[static_cast<std::size_t>(k)] = a;
      f[static_cast<std::size_t>(k)] = u - static_cast<float>(a);
    }
  };
  std::vector<int> xi, yi;
  std::vector<float> xf, yf;
  axis(img_w, mw, xi, xf);
  axis(img_h, mh, yi, yf);
  for (const Pair& p : detrPairs(boxes, logits, queries, classes, cfg, static_cast<float>(img_w),
                                 static_cast<float>(img_h))) {
    InstanceMask im{};
    im.x1 = p.d.x1, im.y1 = p.d.y1, im.x2 = p.d.x2, im.y2 = p.d.y2, im.score = p.d.score, im.class_id = p.d.class_id;
    const int x0 = std::max(0, static_cast<int>(std::floor(p.d.x1)));
    const int y0 = std::max(0, static_cast<int>(std::floor(p.d.y1)));
    const int x1 = std::min(img_w, static_cast<int>(std::ceil(p.d.x2)));
    const int y1 = std::min(img_h, static_cast<int>(std::ceil(p.d.y2)));
    im.mask_x0 = x0, im.mask_y0 = y0, im.mask_w = std::max(0, x1 - x0), im.mask_h = std::max(0, y1 - y0);
    im.mask.assign(static_cast<std::size_t>(im.mask_w) * static_cast<std::size_t>(im.mask_h), 0);
    const float* m = masks + static_cast<std::size_t>(p.query) * mh * mw;
    for (int y = y0; y < y1; ++y) {
      const int a = yi[static_cast<std::size_t>(y)], b = std::min(a + 1, mh - 1);
      const float fy = yf[static_cast<std::size_t>(y)];
      const float* r0 = m + static_cast<std::size_t>(a) * mw;
      const float* r1 = m + static_cast<std::size_t>(b) * mw;
      for (int x = x0; x < x1; ++x) {
        const int c = xi[static_cast<std::size_t>(x)], d = std::min(c + 1, mw - 1);
        const float fx = xf[static_cast<std::size_t>(x)];
        const float v = (r0[c] * (1.0f - fx) + r0[d] * fx) * (1.0f - fy) + (r1[c] * (1.0f - fx) + r1[d] * fx) * fy;
        im.mask[static_cast<std::size_t>(y - y0) * im.mask_w + static_cast<std::size_t>(x - x0)] = v > 0.0f ? 1 : 0;
      }
    }
    out.push_back(std::move(im));
  }
  return out;
}

DetrDetector::DetrDetector(Engine& engine, DetrConfig cfg) : engine_(engine), cfg_(cfg) {
  for (int i = 0; i < engine_.numOutputs(); ++i) {
    const std::vector<int> s = detail::logicalOutputShape(engine_, i);
    if (s.size() != 3 || s[0] != 1) continue;
    if (s[2] == 4 && boxes_out_ < 0)
      boxes_out_ = i;
    else if (logits_out_ < 0)
      logits_out_ = i;
  }
  if (boxes_out_ < 0 || logits_out_ < 0)
    throw Error(-1, std::string(kWho) + "the model needs a [1, Q, 4] box output and a [1, Q, C] logit output");
  const std::vector<int> b = detail::logicalOutputShape(engine_, boxes_out_);
  const std::vector<int> l = detail::logicalOutputShape(engine_, logits_out_);
  if (b[1] != l[1])
    throw Error(-1, std::string(kWho) + "boxes " + detail::shapeStr(b) + " and logits " + detail::shapeStr(l) +
                        " answer different numbers of queries");
  queries_ = b[1];
  classes_ = l[2];
}

std::vector<Detection> DetrDetector::postprocess(int src_w, int src_h) const {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL DetrDetector: the source image has no extent");
  std::vector<float> sb, sl;
  std::vector<int> shape;
  const float* b = detail::outputFloat(engine_, boxes_out_, sb, shape);
  const float* l = detail::outputFloat(engine_, logits_out_, sl, shape);
  return decodeDetr(b, l, queries_, classes_, cfg_, static_cast<float>(src_w), static_cast<float>(src_h));
}

}  // namespace rcdl

namespace rcdl {

DetrSegmenter::DetrSegmenter(Engine& engine, DetrConfig cfg) : engine_(engine), cfg_(cfg) {
  const std::string who = "RCDL DetrSegmenter: ";
  for (int i = 0; i < engine_.numOutputs(); ++i) {
    const std::vector<int> s = detail::logicalOutputShape(engine_, i);
    if (s.size() == 4 && s[0] == 1 && masks_out_ < 0) masks_out_ = i;
    else if (s.size() == 3 && s[0] == 1 && s[2] == 4 && boxes_out_ < 0) boxes_out_ = i;
    else if (s.size() == 3 && s[0] == 1 && logits_out_ < 0) logits_out_ = i;
  }
  if (boxes_out_ < 0 || logits_out_ < 0 || masks_out_ < 0)
    throw Error(-1, who + "the model needs [1, Q, 4] boxes, [1, Q, C] logits and [1, Q, mh, mw] masks");
  const std::vector<int> b = detail::logicalOutputShape(engine_, boxes_out_);
  const std::vector<int> l = detail::logicalOutputShape(engine_, logits_out_);
  const std::vector<int> m = detail::logicalOutputShape(engine_, masks_out_);
  if (b[1] != l[1] || b[1] != m[1]) throw Error(-1, who + "boxes, logits and masks answer different numbers of queries");
  queries_ = b[1], classes_ = l[2], mh_ = m[2], mw_ = m[3];
}

std::vector<InstanceMask> DetrSegmenter::postprocess(int src_w, int src_h) const {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL DetrSegmenter: the source image has no extent");
  std::vector<float> sb, sl, sm;
  std::vector<int> shape;
  const float* b = detail::outputFloat(engine_, boxes_out_, sb, shape);
  const float* l = detail::outputFloat(engine_, logits_out_, sl, shape);
  const float* m = detail::outputFloat(engine_, masks_out_, sm, shape);
  return decodeDetrSeg(b, l, m, queries_, classes_, mh_, mw_, cfg_, src_w, src_h);
}

}  // namespace rcdl

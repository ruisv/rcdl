#include "rcdl/tasks/box_score.h"

#include <algorithm>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "RCDL BoxScoreDetector: ";
}

std::vector<Detection> decodeBoxScores(const float* boxes, const float* scores, int n, int classes,
                                       bool class_major, const BoxScoreConfig& cfg, float model_w, float model_h,
                                       float img_w, float img_h) {
  std::vector<Detection> cand;
  if (n <= 0 || classes <= 0 || cfg.max_dets <= 0 || model_w <= 0.0f || model_h <= 0.0f) return cand;
  const float sx = img_w / model_w, sy = img_h / model_h;
  for (int c = 0; c < classes; ++c) {
    for (int i = 0; i < n; ++i) {
      const float s = class_major ? scores[static_cast<std::size_t>(c) * n + i]
                                  : scores[static_cast<std::size_t>(i) * classes + c];
      if (!(s >= cfg.conf_thresh)) continue;
      const float* b = boxes + static_cast<std::size_t>(i) * 4;
      Detection d;
      d.x1 = std::min(std::max(b[0] * sx, 0.0f), img_w);
      d.y1 = std::min(std::max(b[1] * sy, 0.0f), img_h);
      d.x2 = std::min(std::max(b[2] * sx, 0.0f), img_w);
      d.y2 = std::min(std::max(b[3] * sy, 0.0f), img_h);
      d.score = s;
      d.class_id = c;
      cand.push_back(d);
    }
  }
  // NMS on the boxes in the image's pixels, as PaddleDetection's export runs
  // it (after dividing by the scale factor): under an anisotropic stretch the
  // overlaps differ from those in the model's pixels.
  std::vector<Detection> out;
  for (int k : nms(cand, cfg.iou_thresh, cfg.max_dets)) out.push_back(cand[static_cast<std::size_t>(k)]);
  return out;
}

BoxScoreDetector::BoxScoreDetector(Engine& engine, BoxScoreConfig cfg) : engine_(engine), cfg_(cfg) {
  for (int i = 0; i < engine_.numOutputs(); ++i) {
    const std::vector<int> s = detail::logicalOutputShape(engine_, i);
    if (s.size() == 3 && s[0] == 1 && s[2] == 4 && boxes_out_ < 0) {
      boxes_out_ = i;
      boxes_n_ = s[1];
    }
  }
  if (boxes_out_ < 0) throw Error(-1, std::string(kWho) + "the model needs a [1, N, 4] box output");
  for (int i = 0; i < engine_.numOutputs(); ++i) {
    if (i == boxes_out_) continue;
    const std::vector<int> s = detail::logicalOutputShape(engine_, i);
    if (s.size() != 3 || s[0] != 1) continue;
    if (s[2] == boxes_n_) {
      scores_out_ = i, classes_ = s[1], class_major_ = true;
      break;
    }
    if (s[1] == boxes_n_) {
      scores_out_ = i, classes_ = s[2], class_major_ = false;
      break;
    }
  }
  if (scores_out_ < 0)
    throw Error(-1, std::string(kWho) + "no [1, C, " + std::to_string(boxes_n_) + "] or [1, " +
                        std::to_string(boxes_n_) + ", C] score output");
  const std::vector<int> in = detail::logicalInputShape(engine_, 0);
  if (in.size() != 4) throw Error(-1, std::string(kWho) + "the model input must be an image, got " + detail::shapeStr(in));
  in_h_ = in[2];
  in_w_ = in[3];
}

std::vector<Detection> BoxScoreDetector::postprocess(int src_w, int src_h) const {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL BoxScoreDetector: the source image has no extent");
  std::vector<float> sb, ss;
  std::vector<int> shape;
  const float* b = detail::outputFloat(engine_, boxes_out_, sb, shape);
  const float* s = detail::outputFloat(engine_, scores_out_, ss, shape);
  return decodeBoxScores(b, s, boxes_n_, classes_, class_major_, cfg_, static_cast<float>(in_w_),
                         static_cast<float>(in_h_), static_cast<float>(src_w), static_cast<float>(src_h));
}

}  // namespace rcdl

#pragma once

#include <vector>

#include "rcdl/tasks/detection.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Decoded boxes and class scores, then NMS (PicoDet: PP-DocLayout-S)
// ===========================================================================
//
// A dense head whose decode is in the graph: boxes [1, N, 4] (x1, y1, x2, y2
// in model-input pixels) and per-class probabilities [1, C, N] (or
// [1, N, C]), the export cut before its NMS. Every (box, class) pair at or
// above the threshold is a candidate; greedy NMS per class keeps the rest.
//
// The model takes the image stretched to its input (PP-DocLayout-S: 480 x
// 480, no letterbox), so the boxes scale back by width and height apart.

struct BoxScoreConfig {
  float conf_thresh = 0.5f;
  float iou_thresh = 0.6f;  ///< per-class NMS (PP-DocLayout-S's own value)
  int max_dets = 300;
};

/// Decode `n` boxes [n, 4] (x1, y1, x2, y2 in pixels of a `model_w` x
/// `model_h` input) and scores, class-major [classes, n] or box-major
/// [n, classes]: threshold, per-class NMS, highest first, at most max_dets;
/// boxes in pixels of an `img_w` x `img_h` image stretched onto the input
/// (clamped to it). Pure.
std::vector<Detection> decodeBoxScores(const float* boxes, const float* scores, int n, int classes,
                                       bool class_major, const BoxScoreConfig& cfg, float model_w, float model_h,
                                       float img_w, float img_h);

/// Engine-bound decoder: finds the [1, N, 4] boxes and the [1, C, N] or
/// [1, N, C] scores among the outputs; the input size from the model.
class BoxScoreDetector {
 public:
  explicit BoxScoreDetector(Engine& engine, BoxScoreConfig cfg = BoxScoreConfig());

  /// Detections for a `src_w` x `src_h` image the caller stretched onto the
  /// model input and ran.
  std::vector<Detection> postprocess(int src_w, int src_h) const;

  int numBoxes() const noexcept { return boxes_n_; }
  int numClasses() const noexcept { return classes_; }
  const BoxScoreConfig& config() const noexcept { return cfg_; }

 private:
  Engine& engine_;
  BoxScoreConfig cfg_;
  int boxes_out_ = -1, scores_out_ = -1, boxes_n_ = 0, classes_ = 0, in_w_ = 0, in_h_ = 0;
  bool class_major_ = true;
};

}  // namespace rcdl

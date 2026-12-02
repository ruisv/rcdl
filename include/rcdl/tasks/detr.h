#pragma once

#include <vector>

#include "rcdl/tasks/detection.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// DETR-family detection (RF-DETR): a fixed set of queries, no NMS
// ===========================================================================
//
// The model answers a fixed number of queries (300 for RF-DETR), each a box
// (cx, cy, w, h, normalised to the input) and one logit per class. Nothing
// overlaps by construction, so there is no NMS: every (query, class) pair
// whose sigmoid passes the threshold is a detection.
//
// RF-DETR is trained on images stretched to its square input (no letterbox),
// so a normalised box scales straight back to the source image.
//
// Its classes are COCO's category ids (91 slots, 1 = person ... 90 =
// toothbrush, 11 of them unused); with `coco_category_ids` they come back as
// the 80 contiguous indices every YOLO model in RCDL uses (cocoClassName).

/// COCO category id (1..90) to the contiguous 80-class index (0..79); -1 for
/// the 11 ids COCO leaves unused (and anything out of range).
int cocoCategoryToIndex(int category_id) noexcept;

struct DetrConfig {
  float conf_thresh = 0.5f;
  int max_dets = 300;
  bool apply_sigmoid = true;       ///< the head emits logits
  bool coco_category_ids = true;   ///< map COCO category ids to 0..79; drop unused ids
};

/// Decode `queries` boxes [Q, 4] (cx, cy, w, h in 0..1 of the model input)
/// and logits [Q, C]: every (query, class) pair at or above the threshold,
/// highest first, at most `max_dets`, boxes in pixels of an `img_w` x `img_h`
/// image stretched onto the model input (clamped to it). Pure.
std::vector<Detection> decodeDetr(const float* boxes, const float* logits, int queries, int classes,
                                  const DetrConfig& cfg, float img_w, float img_h);

/// Engine-bound decoder: finds the [1, Q, 4] boxes and the [1, Q, C] logits
/// among the outputs.
class DetrDetector {
 public:
  explicit DetrDetector(Engine& engine, DetrConfig cfg = DetrConfig());

  /// Detections for a `src_w` x `src_h` image the caller stretched onto the
  /// model input and ran.
  std::vector<Detection> postprocess(int src_w, int src_h) const;

  int numQueries() const noexcept { return queries_; }
  int numClasses() const noexcept { return classes_; }
  const DetrConfig& config() const noexcept { return cfg_; }

 private:
  Engine& engine_;
  DetrConfig cfg_;
  int boxes_out_ = -1, logits_out_ = -1, queries_ = 0, classes_ = 0;
};

}  // namespace rcdl

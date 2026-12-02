#pragma once

#include <vector>

#include "rcdl/preproc/geometry.h"
#include "rcdl/tasks/pose.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// RTMO: one-stage multi-person pose, in two builds around an NMS
// ===========================================================================
//
// RTMO (OpenMMLab) scores a box and a 256-wide pose vector per anchor (2000 at
// 640: strides 16 and 32), keeps the best by NMS and only then decodes each
// kept pose vector into 17 keypoints (its dynamic coordinate classifier: a
// gated attention over the joints, then x and y bin distributions placed
// around the box). The export does all of that in one graph whose size after
// the NMS depends on the image, so here it is two fixed-shape builds:
//
//   dense : image -> boxes [1,N,4] (x1 y1 x2 y2, input pixels), scores
//           [1,N,1], pose vectors [1,N,256], keypoint visibility [1,N,17]
//   NMS   : on the CPU, greedy, boxes at or above the threshold
//   dcc   : K kept rows at a time -> keypoints [1,K,17,2] (input pixels),
//           from pose vectors [1,K,256], boxes + scores [1,K,5] and the
//           anchors' grid points [1,K,2]
//
// Keeping only boxes at or above the output threshold before the NMS gives
// the same output as the export's lower NMS threshold followed by that
// threshold: a box can only be suppressed by a higher-scoring one.

struct RtmoConfig {
  float conf_thresh = 0.3f;
  float iou_thresh = 0.65f;      ///< the export's NMS overlap
  int max_dets = 50;             ///< the export's limit
  std::vector<int> strides{16, 32};
};

/// The anchors' grid points of a `w` x `h` input, level after level, row-major
/// within a level: ((x + 0.5) s - 0.5, (y + 0.5) s - 0.5). Pure.
std::vector<float> rtmoGrid(int w, int h, const std::vector<int>& strides);

/// Indices of the rows the NMS keeps: scores at or above conf_thresh, highest
/// first, greedy suppression at iou_thresh, at most max_dets. Pure.
std::vector<int> rtmoSelect(const float* boxes, const float* scores, int n, const RtmoConfig& cfg);

/// Engine-bound estimator over the two builds.
class RtmoPoseEstimator {
 public:
  RtmoPoseEstimator(Engine& dense, Engine& dcc, RtmoConfig cfg = RtmoConfig());

  /// Poses of the frame the dense Engine last ran, in original-image pixels
  /// through `lb` (runs the dcc Engine, K kept rows at a time).
  std::vector<PoseDetection> postprocess(const LetterboxInfo& lb);

  int numAnchors() const noexcept { return n_; }
  int batchRows() const noexcept { return k_; }
  const RtmoConfig& config() const noexcept { return cfg_; }

 private:
  Engine& dense_;
  Engine& dcc_;
  RtmoConfig cfg_;
  int n_ = 0, dim_ = 0, joints_ = 0, k_ = 0, in_w_ = 0, in_h_ = 0;
  int boxes_out_ = -1, scores_out_ = -1, vecs_out_ = -1, vis_out_ = -1;
  int dcc_vecs_ = -1, dcc_dets_ = -1, dcc_grid_ = -1;
  std::vector<float> grid_, v_, d_, g_, stage_;
};

}  // namespace rcdl

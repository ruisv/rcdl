#pragma once

#include <vector>

#include "rcdl/tasks/depth.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Stereo matching (a rectified pair -> disparity -> metric depth)
// ===========================================================================
//
// A stereo model (Lite Any Stereo V2) takes the left and right images of a
// rectified pair, the same size, and gives the left image's disparity: how
// many pixels to the left each of its points appears in the right image. With
// the camera's focal length f (pixels) and baseline B, depth = f B / d: in B's
// units, metres for a baseline in metres, with no scale to guess.
//
// Both images are stretched onto the model input (no letterbox: the rows stay
// rows), so a disparity in model pixels is the source's times in_w / src_w;
// decodeDisparity gives it back in source pixels, at the source size.

/// The model's disparity [h, w] (pixels of an in_w-wide input) as a DepthMap
/// of disparities in pixels of the src_w x src_h pair stretched onto it:
/// resized bilinearly (pixel centres), every value times src_w / in_w. vmin /
/// vmax are the observed range; nothing is normalised. Pure.
DepthMap decodeDisparity(const float* data, int w, int h, int in_w, int src_w, int src_h);

/// Depth from disparity: focal_px * baseline / d, 0 where d < min_disparity
/// (no match, or too far to tell). vmin / vmax over the pixels given a depth.
/// Pure.
DepthMap disparityToDepth(const DepthMap& disparity, float focal_px, float baseline, float min_disparity = 0.5f);

/// Engine-bound stereo matcher: the left image is input 0, the right input 1,
/// the disparity [1, 1, h, w] output 0.
class StereoMatcher {
 public:
  explicit StereoMatcher(Engine& engine);

  /// The disparity of the pair the caller stretched onto the inputs and ran,
  /// in pixels of the src_w x src_h source, at that size.
  DepthMap postprocess(int src_w, int src_h) const;

  int inputWidth() const noexcept { return in_w_; }
  int inputHeight() const noexcept { return in_h_; }

 private:
  Engine& engine_;
  int in_w_ = 0, in_h_ = 0, out_w_ = 0, out_h_ = 0;
};

}  // namespace rcdl

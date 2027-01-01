#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Sparse local features (detector + descriptor) and matching
// ===========================================================================
//
// This is the one category that answers a DIFFERENT question from every other
// head here. The rest reduce a frame to a description of what is in it; this
// one answers WHERE THE SAME THING IS IN TWO FRAMES, and it is the geometry
// that stitching, calibration, homography / pose estimation and the front end
// of a SLAM system are built on.
//
// It groups SEVERAL models as variants in one file, exactly the way
// detection.h holds the fused YOLOv8/YOLOv5 and the LTRB multi-scale heads in
// one place: each model has its own config + Engine-bound extractor class, but
// they all produce the same result type.
//
// TWO KINDS OF ALGORITHM LIVE HERE:
//
//   DETECTORS  — turn one frame into sparse keypoints + descriptors:
//       XFeat        (features.cc, dense 3-map 1/8-scale head)
//       SuperPoint   (hybrid: NPU CNN backbone + CPU decoder)
//       ALIKED       (dense score/feature map, no 65-way bin)
//
//   MATCHERS   — turn two keypoint/descriptor sets into correspondences:
//       mutual-NN cosine      (matchFeatures; the cheap, always-available one)
//       LightGlue / MINIMA-LightGlue / LoMa  (sim + z0 + z1 log-assignment)
//       SuperGlue                              (cost -> log-sinkhorn)
//
// The detectors share `FeatureSet`; the matchers share `FeatureMatch`. Both
// are the contract the rest of the library and any downstream caller (OpenCV
// findHomography, an affine estimator) reads.
//
// ---------------------------------------------------------------------------
// WHY THE COMPILED PART IS SMALL
// ---------------------------------------------------------------------------
// For every model here the NPU runs the CNN / transformer backbone and emits
// dense maps; everything data-dependent — softmax, non-max suppression, top-k,
// sampling, the matching itself — stays on the CPU as control flow, exactly
// what makes a graph un-compilable and therefore excluded from it. That is why
// the decoders below are pure functions over raw buffers (no Engine): they are
// host-testable against a numpy oracle.
//
// INPUT-IS-NOT-IMAGE-BYTES. XFeat and SuperPoint take a computed MAP (an
// InstanceNorm / luma-normalized frame), not pixels; ALIKED takes an RGB float
// in [0,1]. A quantized model's u8 path cannot express the negative half of a
// mean-zero map, so those two must be opened with
// `EngineOptions::float_inputs = {0}` and their extractors refuse to run
// otherwise. Matching models instead take a fixed-shape 6-input protocol.

// ---------------------------------------------------------------------------
// Shared result types
// ---------------------------------------------------------------------------

/// One detected feature, in ORIGINAL-image pixels.
struct Feature {
  float x;
  float y;
  float score;  ///< detector probability (times neighbourhood reliability)
};

/// A frame's features plus their descriptors. `descriptors` is row-major
/// `size() x dim`, each row L2-normalized, so a dot product IS the cosine
/// similarity — which is what matchFeatures() relies on.
struct FeatureSet {
  std::vector<Feature> keypoints;
  std::vector<float> descriptors;
  int dim = 0;

  std::size_t size() const { return keypoints.size(); }
  const float* descriptor(std::size_t i) const { return descriptors.data() + i * dim; }
};

/// One accepted correspondence: index into set A, index into set B, cosine /
/// assignment score.
struct FeatureMatch {
  int a;
  int b;
  float score;
};

// ===========================================================================
// XFeat sparse local features (detector + descriptor) — tasks/features.cc
// ===========================================================================
//
// Small all-convolutional net emitting THREE maps at 1/8 scale:
//   feats       : [1, 64, H/8, W/8]  dense descriptors
//   keypoints   : [1, 65, H/8, W/8]  per-cell logits over an 8x8 block plus a
//                                    "no keypoint here" bin
//   reliability : [1,  1, H/8, W/8]  how trustworthy this neighbourhood is
//
// The 65th logit is the reject bin: after the softmax over all 65 only the
// first 64 are kept and scattered back to full resolution.

struct XfeatConfig {
  /// Minimum detector probability. The reference default; lower it for
  /// texture-poor scenes, raise it to thin out matches.
  float detection_thresh = 0.05f;
  /// Side of the square non-maximum suppression window, in full-resolution
  /// pixels. Must be odd.
  int nms_kernel = 5;
  /// Keep at most this many features, highest score first. Matching is
  /// O(N*M*64), so this is the knob that decides whether matching costs
  /// milliseconds or seconds — see matchFeatures().
  int top_k = 4096;
};

/// Grayscale + resize + InstanceNorm into the model's `[1,1,in_h,in_w]` input.
///
/// TAKES BGR like every other image entry point here. Grayscale is the plain
/// CHANNEL MEAN, not a luma weighting — the reference uses `x.mean(dim=1)`, and
/// a Rec.601 gray would shift every descriptor.
///
/// Writes `in_w*in_h` floats to `out` and returns the scale factors that map
/// model-space coordinates back to the source image, to hand to decodeXfeat().
void xfeatPreprocess(const std::uint8_t* bgr, int width, int height, int stride, int in_w,
                     int in_h, std::vector<float>& out, float* scale_x, float* scale_y);

/// Decode the three maps into sparse features. Pure function: no Engine,
/// numpy-testable.
///
/// `feats`       : row-major [64, fh, fw]
/// `kpt_logits`  : row-major [65, fh, fw]
/// `reliability` : row-major [1, fh, fw]
/// `in_h/in_w`   : the model's input size; must be exactly 8*fh by 8*fw.
/// `scale_x/y`   : from xfeatPreprocess(), to return ORIGINAL-image pixels.
FeatureSet decodeXfeat(const float* feats, const float* kpt_logits, const float* reliability,
                       int fh, int fw, int in_h, int in_w, const XfeatConfig& cfg,
                       float scale_x = 1.0f, float scale_y = 1.0f);

/// Engine-bound extractor. Reads three outputs starting at `output_base`, in the
/// model's order (feats, keypoints, reliability).
class FeatureExtractor {
 public:
  FeatureExtractor(Engine& engine, XfeatConfig cfg = {}, int output_base = 0);

  /// Preprocess + infer + decode one BGR frame.
  FeatureSet extract(const std::uint8_t* bgr, int width, int height, int stride = 0);

  /// Decode the Engine's current outputs (run infer() yourself first).
  FeatureSet postprocess(float scale_x = 1.0f, float scale_y = 1.0f) const;

  int inputWidth() const { return in_w_; }
  int inputHeight() const { return in_h_; }
  const XfeatConfig& config() const { return cfg_; }

 private:
  Engine& engine_;
  XfeatConfig cfg_;
  int out_base_;
  int in_w_ = 0;
  int in_h_ = 0;
  std::vector<float> input_;
};

// ===========================================================================
// SuperPoint sparse local features (detector + descriptor) — hybrid route
// ===========================================================================
//
// The NPU runs the SuperPoint CNN backbone (conv1a..conv4b + convPa/Pb +
// convDa/Db) and emits two dense maps at 1/8 scale:
//   logits      : [1, 65, H/8, W/8]  raw detector logits before softmax
//   descriptors : [1, 256, H/8, W/8] raw descriptor map before L2 normalization
//
// Everything data-dependent stays on the CPU, as in the XFeat task. The model
// input is a normalized grey map in [0, 1], not image bytes: an int8 build must
// be opened with EngineOptions::float_inputs = {0}; an fp16 `--input-type f32`
// build already presents float32.

struct SuperPointConfig {
  /// Detector probability threshold. Reference default 0.0005.
  float detection_thresh = 0.0005f;
  /// Non-maximum suppression radius (kernel = 2*r + 1). Reference default 4.
  int nms_radius = 4;
  /// Discard keypoints within this many pixels of the image border. Reference
  /// default 4; 0 disables border removal.
  int remove_borders = 4;
  /// Keep at most this many keypoints, highest score first. Reference
  /// max_num_keypoints default is None; the task default is 2048.
  int top_k = 2048;
};

/// Grayscale (Rec.601 luma, BGR order) + bilinear resize + /255 into the
/// model's [1,1,in_h,in_w] float input. Takes BGR uint8. Returns scale_x =
/// width/in_w, scale_y = height/in_h for decodeSuperPoint().
void superpointPreprocess(const std::uint8_t* bgr, int width, int height, int stride,
                          int in_w, int in_h, std::vector<float>& out, float* scale_x,
                          float* scale_y);

/// Decode raw SuperPoint maps into sparse features in ORIGINAL-image pixels.
///
/// `logits`      : row-major [65, fh, fw] raw convPb logits (before softmax)
/// `descriptors` : row-major [256, fh, fw] raw convDb map (before L2 norm)
/// `in_h/in_w`   : model input size; must be exactly 8*fh by 8*fw
/// `scale_x/y`   : from superpointPreprocess(), mapping model pixels to source
///                 pixels with the reference half-pixel convention.
FeatureSet decodeSuperPoint(const float* logits, const float* descriptors, int fh, int fw,
                            int in_h, int in_w, const SuperPointConfig& cfg,
                            float scale_x = 1.0f, float scale_y = 1.0f);

/// Engine-bound extractor. Reads two outputs starting at `output_base`, in the
/// model's order (logits, descriptors).
class SuperPointFeatureExtractor {
 public:
  SuperPointFeatureExtractor(Engine& engine, SuperPointConfig cfg = {}, int output_base = 0);

  /// Preprocess + infer + decode one BGR frame.
  FeatureSet extract(const std::uint8_t* bgr, int width, int height, int stride = 0);

  /// Decode the Engine's current outputs (run infer() yourself first).
  FeatureSet postprocess(float scale_x = 1.0f, float scale_y = 1.0f) const;

  int inputWidth() const { return in_w_; }
  int inputHeight() const { return in_h_; }
  const SuperPointConfig& config() const { return cfg_; }

 private:
  Engine& engine_;
  SuperPointConfig cfg_;
  int out_base_;
  int in_w_ = 0;
  int in_h_ = 0;
  std::vector<float> input_;
};

// ===========================================================================
// ALIKED sparse local features (detector + descriptor) — dense-map head
// ===========================================================================
//
// The ALIKED backbone exported for the board is denormalized to a DENSE map:
// after the network it already upsampled to the input resolution, so a single
// forward returns
//
//   score_map   [1, 1, H, W]    float32, in [0, 1]
//   feature_map [1, D, H, W]    float32, per-pixel 128-d descriptors
//
// (there is no 65-way reject bin and no 8x8 cell scatter — every spatial
// position is already a candidate). The NPU only computes those two maps; the
// peak selection (NMS), top-k and descriptor sampling stay on the CPU, exactly
// like the XFeat / SuperPoint tasks.

struct AlikedConfig {
  /// Keep at most this many keypoints, highest score first.
  int top_k = 2000;
  /// Odd square window used for non-max suppression.
  int nms_kernel = 5;
  /// Minimum score to accept a keypoint.
  float detection_thresh = 0.0f;
  /// Square the image is resized to before the backbone (the export is 640).
  int input_size = 640;
  /// Descriptor dimensionality (the exported model is 128).
  int descriptor_dim = 128;
};

/// Turn a BGR uint8 HxWx3 image into the model's [1,3,size,size] float input,
/// scaled to [0,1] (RGB order). Returns scale_x = w/size, scale_y = h/size for
/// decodeAliked().
void alikedPreprocess(const std::uint8_t* bgr, int width, int height, int stride, int size,
                      std::vector<float>& out, float* scale_x, float* scale_y);

/// Decode dense ALIKED maps into sparse features. Pure function.
///
/// `score_map`   : row-major [1,1,H,W] (or [H,W])
/// `feature_map` : row-major [D,H,W]  (or [1,D,H,W])
/// `d`           : descriptor dim (128)
/// `scale`       : (sx, sy) mapping model pixels to original-image pixels.
/// Returns `xy` [K,2] original pixels, `scores` [K,], `descriptors` [K,D]
/// L2-normalized, in descending score order.
FeatureSet decodeAliked(const float* score_map, const float* feature_map, int d, int h, int w,
                        const AlikedConfig& cfg, float scale_x = 1.0f, float scale_y = 1.0f);

/// Engine-bound extractor. Reads two outputs starting at `output_base`, in the
/// model's order (score_map, feature_map).
class AlikedFeatureExtractor {
 public:
  AlikedFeatureExtractor(Engine& engine, AlikedConfig cfg = {}, int output_base = 0);

  /// Preprocess + infer + decode one BGR frame.
  FeatureSet extract(const std::uint8_t* bgr, int width, int height, int stride = 0);

  /// Decode the Engine's current outputs (run infer() yourself first).
  FeatureSet postprocess(float scale_x = 1.0f, float scale_y = 1.0f) const;

  int inputWidth() const { return in_w_; }
  int inputHeight() const { return in_h_; }
  const AlikedConfig& config() const { return cfg_; }

 private:
  Engine& engine_;
  AlikedConfig cfg_;
  int out_base_;
  int in_w_ = 0;
  int in_h_ = 0;
  std::vector<float> input_;
};

// ===========================================================================
// Matchers — turn two keypoint/descriptor sets into correspondences
// ===========================================================================
//
// Every neural matcher here shares a fixed-shape, 6-input protocol (the number
// of descriptor/keypoint slots is the model's constant N; `valid` marks the
// real ones — padding is never a real keypoint):
//
//   desc0 [1,N,D], desc1 [1,N,D]
//   kpts0 [1,N,2], kpts1 [1,N,2]   (normalized to [-1,1])
//   valid0 [1,N,1], valid1 [1,N,1]
//
// They differ only in the compiled graph's outputs and the CPU post-processing
// that turns them into correspondences:
//
//   LightGlue / MINIMA-LightGlue / LoMa
//       out: sim [1,N,N], z0 [1,N,1], z1 [1,N,1]
//       post: sigmoid_log_double_softmax + filter_matches
//   SuperGlue
//       out: cost [1,N,N]
//       post: log_sinkhorn(50 iterations) + mutual nearest neighbour
//       (the learned bin_score ships as a scalar in MatcherConfig)
//
// Both post-processors are faithful re-implementations of the published code,
// exposed as pure functions so they are host-testable against a numpy oracle.

struct MatcherConfig {
  /// Fixed padded width of the compiled model (>= the keypoints extracted, or
  /// the packing truncates).
  int N = 2048;
  /// LightGlue / LoMa / MINIMA-LightGlue match gate.
  float filter_threshold = 0.1f;
  /// SuperGlue sinkhorn iterations and assignment gate.
  int sinkhorn_iters = 50;
  float sinkhorn_thr = 0.2f;
  /// SuperGlue's learned dustbin score.
  float bin_score = 4.4124f;
};

/// The log-assignment matrix of a LightGlue-style head.
///
/// `sim` [b,m,n]; `z0` [b,m,1]; `z1` [b,n,1] -> `scores` [b,m+1,n+1].
/// `out` holds b*(m+1)*(n+1) floats, row-major.
void sigmoidLogDoubleSoftmax(const float* sim, const float* z0, const float* z1, int b, int m,
                             int n, std::vector<float>& out);

/// Obtain matches from a log-assignment matrix [B,M+1,N+1] (output of
/// sigmoidLogDoubleSoftmax). Writes, in order, `m0` (B*M, -1 = unmatched row),
/// `m1` (B*N), `mscores0` (B*M), `mscores1` (B*N).
void filterMatches(const float* scores, int b, int m, int n, float th, std::vector<int>& m0,
                   std::vector<int>& m1, std::vector<float>& ms0, std::vector<float>& ms1);

/// SuperGlue's log-space sinkhorn assignment on a [B,M,N] cost matrix. Returns a
/// [B,M+1,N+1] buffer (row-major).
void logSinkhorn(const float* cost, int b, int m, int n, float bin_score, int iters,
                 std::vector<float>& out);

/// Engine-bound neural matcher base: packs two FeatureSets into the fixed-shape
/// protocol, infers, and decodes the outputs. `size_x/y` map original pixels to
/// the normalized [-1,1] domain for each side.
class Matcher {
 public:
  Matcher(Engine& engine, MatcherConfig cfg = {}, int output_base = 0);

  /// Match two feature sets; returns correspondences (a, b, score).
  std::vector<FeatureMatch> match(const FeatureSet& a, float aw, float ah, const FeatureSet& b,
                                  float bw, float bh);

  /// Decode the Engine's current outputs (run infer() yourself first), given the
  /// number of real keypoints on each side.
  std::vector<FeatureMatch> postprocess(int n0, int n1) const;

  const MatcherConfig& config() const { return cfg_; }
  int width() const { return n_; }
  int dim() const { return d_; }

 protected:
  /// Build the 6-input feed from two feature sets.
  virtual void feed(const FeatureSet& a, float aw, float ah, const FeatureSet& b, float bw,
                    float bh, std::vector<std::vector<float>>& inputs) const;
  /// Turn engine outputs into correspondences.
  virtual std::vector<FeatureMatch> decode(int n0, int n1) const = 0;

  Engine& engine_;
  MatcherConfig cfg_;
  int out_base_;
  int n_ = 0;  ///< fixed padded width N from inputShape
  int d_ = 0;  ///< descriptor dim
};

/// LightGlue / MINIMA-LightGlue / LoMa: sim + z0 + z1 -> log-double-softmax.
class LightGlueMatcher : public Matcher {
 public:
  using Matcher::Matcher;
  LightGlueMatcher(Engine& engine, MatcherConfig cfg = {}, int output_base = 0);

  std::vector<FeatureMatch> decode(int n0, int n1) const override;
};

/// SuperGlue: cost -> log_sinkhorn -> mutual nearest neighbour.
class SuperGlueMatcher : public Matcher {
 public:
  using Matcher::Matcher;
  SuperGlueMatcher(Engine& engine, MatcherConfig cfg = {}, int output_base = 0);

  std::vector<FeatureMatch> decode(int n0, int n1) const override;
};

// ===========================================================================
// Matching — mutual nearest neighbour with a cosine floor
// ===========================================================================
//
// A pair survives only if each is the other's best match, which is what makes
// this usable without a ratio test: a repeated texture produces a high cosine
// for many candidates, but only one of them can be mutual. COST is
// O(|a| * |b| * dim) — see features.cc. `min_cossim <= 0` disables the floor.
std::vector<FeatureMatch> matchFeatures(const FeatureSet& a, const FeatureSet& b,
                                        float min_cossim = 0.82f);

}  // namespace rcdl

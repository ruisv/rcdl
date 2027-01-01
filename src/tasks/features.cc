#include "rcdl/tasks/features.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rcdl/backend/engine.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"

namespace rcdl {

namespace {

/// Bilinear sample of a [C, h, w] plane stack at (gx, gy) in SOURCE-grid
/// coordinates, writing C values. Outside the grid reads as zero, matching the
/// reference sampler's zero padding — a keypoint near the border legitimately
/// gets a partially-zero descriptor rather than a clamped-edge one.
void sampleBilinear(const float* planes, int c, int h, int w, float gx, float gy, float* out) {
  const int x0 = static_cast<int>(std::floor(gx));
  const int y0 = static_cast<int>(std::floor(gy));
  const float fx = gx - x0, fy = gy - y0;
  const float wts[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
  const int xs[4] = {x0, x0 + 1, x0, x0 + 1};
  const int ys[4] = {y0, y0, y0 + 1, y0 + 1};

  for (int ch = 0; ch < c; ++ch) out[ch] = 0.0f;
  const std::size_t plane = static_cast<std::size_t>(h) * w;
  for (int k = 0; k < 4; ++k) {
    if (xs[k] < 0 || xs[k] >= w || ys[k] < 0 || ys[k] >= h || wts[k] == 0.0f) continue;
    const float* p = planes + static_cast<std::size_t>(ys[k]) * w + xs[k];
    for (int ch = 0; ch < c; ++ch) out[ch] += wts[k] * p[ch * plane];
  }
}

/// Cubic convolution kernel with A = -0.75, the coefficient torch's grid_sample
/// (and cv::INTER_CUBIC) use.
inline float cubic1(float x, float a) { return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f; }
inline float cubic2(float x, float a) { return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a; }

void cubicWeights(float t, float w[4]) {
  constexpr float kA = -0.75f;
  w[0] = cubic2(t + 1.0f, kA);
  w[1] = cubic1(t, kA);
  w[2] = cubic1(1.0f - t, kA);
  w[3] = cubic2(2.0f - t, kA);
}

/// Bicubic sample of a [C, h, w] plane stack, zero outside the grid.
///
/// The descriptors are sampled BICUBICALLY, not bilinearly — the reference's
/// sparse interpolator defaults to bicubic and XFeat takes that default. Reading
/// it as bilinear is invisible in every shape and count and still produces
/// plausible descriptors; it just moves the marginal matches.
void sampleBicubic(const float* planes, int c, int h, int w, float gx, float gy, float* out) {
  const int x0 = static_cast<int>(std::floor(gx));
  const int y0 = static_cast<int>(std::floor(gy));
  float wx[4], wy[4];
  cubicWeights(gx - x0, wx);
  cubicWeights(gy - y0, wy);

  for (int ch = 0; ch < c; ++ch) out[ch] = 0.0f;
  const std::size_t plane = static_cast<std::size_t>(h) * w;
  for (int j = 0; j < 4; ++j) {
    const int sy = y0 - 1 + j;
    if (sy < 0 || sy >= h) continue;
    for (int i = 0; i < 4; ++i) {
      const int sx = x0 - 1 + i;
      if (sx < 0 || sx >= w) continue;
      const float wgt = wy[j] * wx[i];
      if (wgt == 0.0f) continue;
      const float* p = planes + static_cast<std::size_t>(sy) * w + sx;
      for (int ch = 0; ch < c; ++ch) out[ch] += wgt * p[ch * plane];
    }
  }
}

/// Map a full-resolution pixel to the coordinates of a `src`-wide grid, in the
/// reference's convention: normalize by (full - 1), then un-normalize with
/// align_corners=false. The two do not use the same convention, which looks like
/// a mistake but is what the published model's own sampler does — matching it
/// matters more than tidying it.
inline float toGrid(int p, int src, int full) {
  return static_cast<float>(p) * src / static_cast<float>(full - 1) - 0.5f;
}

/// Separable max filter with a square window, used for non-maximum suppression.
/// Separable because a square max IS the composition of a horizontal and a
/// vertical max — 2*k comparisons per pixel instead of k*k, which on a 640x480
/// map is the difference between ~3M and ~7.7M.
/// Edge-replicating padding (the numpy `_local_max` reference) gives the same
/// maximum as clamping for a max: the copied border values are themselves
/// in-bounds values, so they can never exceed the in-bounds max.
void maxFilter(const std::vector<float>& src, int h, int w, int k, std::vector<float>& dst) {
  const int r = k / 2;
  std::vector<float> tmp(src.size());
  for (int y = 0; y < h; ++y) {
    const float* row = src.data() + static_cast<std::size_t>(y) * w;
    float* trow = tmp.data() + static_cast<std::size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      float m = row[x];
      const int lo = std::max(0, x - r), hi = std::min(w - 1, x + r);
      for (int i = lo; i <= hi; ++i) m = std::max(m, row[i]);
      trow[x] = m;
    }
  }
  dst.assign(src.size(), 0.0f);
  for (int y = 0; y < h; ++y) {
    const int lo = std::max(0, y - r), hi = std::min(h - 1, y + r);
    float* drow = dst.data() + static_cast<std::size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      float m = tmp[static_cast<std::size_t>(lo) * w + x];
      for (int j = lo + 1; j <= hi; ++j) m = std::max(m, tmp[static_cast<std::size_t>(j) * w + x]);
      drow[x] = m;
    }
  }
}

/// SuperPoint's simple_nms(): a max-pool maximum mask, followed by two passes
/// that suppress responses adjacent to an already-selected maximum. The result
/// is the score map with non-maxima zeroed (not a list of points).
std::vector<float> simpleNms(const std::vector<float>& scores, int h, int w, int radius) {
  const int k = radius * 2 + 1;
  std::vector<float> local, mask(scores.size()), zeros(scores.size(), 0.0f);
  maxFilter(scores, h, w, k, local);
  for (std::size_t i = 0; i < scores.size(); ++i) mask[i] = (scores[i] == local[i]) ? 1.0f : 0.0f;

  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> suppMask, suppScores(scores.size()), localSupp;
    maxFilter(mask, h, w, k, suppMask);
    for (std::size_t i = 0; i < scores.size(); ++i)
      suppScores[i] = (suppMask[i] > 0.0f) ? 0.0f : scores[i];
    maxFilter(suppScores, h, w, k, localSupp);
    for (std::size_t i = 0; i < scores.size(); ++i) {
      const bool newMax = (suppScores[i] == localSupp[i]);
      if (newMax && suppMask[i] <= 0.0f) mask[i] = 1.0f;
    }
  }

  std::vector<float> out(scores.size());
  for (std::size_t i = 0; i < scores.size(); ++i) out[i] = mask[i] ? scores[i] : 0.0f;
  return out;
}

/// log(sigmoid(x)), stable for large |x| — the matcher references call this
/// `_logsigmoid`.
inline float logsigmoid(float x) {
  if (x >= 0.0f) return -std::log1p(std::exp(-x));
  return x - std::log1p(std::exp(x));
}

/// Pack one feature set into the fixed-shape matcher protocol: descriptors
/// [1,N,D] padded with ones, keypoints [1,N,2] padded with (1,1) then
/// normalized to [-1,1] by (kpt - size/2) / (max(size)/2), valid [1,N,1].
void packSide(const FeatureSet& s, float w, float h, int N, int D,
              std::vector<float>& desc, std::vector<float>& kpts,
              std::vector<float>& valid) {
  RCDL_REQUIRE(s.dim == D,
               "Matcher: feature descriptor dim does not match the model input width");
  const int K = static_cast<int>(s.size());
  const int k = std::min(K, N);
  const float scale = std::max(w, h) / 2.0f;
  RCDL_REQUIRE(scale > 0.0f, "Matcher: image size must be positive");
  const float sx = w / 2.0f, sy = h / 2.0f;

  desc.assign(static_cast<std::size_t>(N) * D, 1.0f);   // padding rows are all ones
  kpts.assign(static_cast<std::size_t>(N) * 2, 0.0f);
  valid.assign(static_cast<std::size_t>(N), 0.0f);
  for (int i = 0; i < N; ++i) {
    float x = 1.0f, y = 1.0f;  // padding keypoints are (1,1), as in the reference
    if (i < k) {
      x = s.keypoints[static_cast<std::size_t>(i)].x;
      y = s.keypoints[static_cast<std::size_t>(i)].y;
      const float* d = s.descriptor(static_cast<std::size_t>(i));
      std::copy(d, d + D, desc.data() + static_cast<std::size_t>(i) * D);
      valid[static_cast<std::size_t>(i)] = 1.0f;
    }
    kpts[static_cast<std::size_t>(i) * 2 + 0] = (x - sx) / scale;
    kpts[static_cast<std::size_t>(i) * 2 + 1] = (y - sy) / scale;
  }
}

/// Mutual nearest-neighbour on a plain [m, n] score matrix (SuperGlue's
/// post-sinkhorn step). Reports, per row i, its column (or -1) and probability.
void mutualNnScores(const float* s, int m, int n, float thr,
                    std::vector<int>& out0, std::vector<float>& ms0) {
  out0.assign(static_cast<std::size_t>(m), -1);
  ms0.assign(static_cast<std::size_t>(m), 0.0f);
  if (m <= 0 || n <= 0) return;
  std::vector<int> row_arg(m), col_arg(n);
  std::vector<float> row_mx(m);
  for (int i = 0; i < m; ++i) {
    const float* r = s + static_cast<std::size_t>(i) * n;
    float mx = r[0];
    int b = 0;
    for (int j = 1; j < n; ++j)
      if (r[j] > mx) { mx = r[j]; b = j; }
    row_arg[i] = b;
    row_mx[i] = mx;
  }
  for (int j = 0; j < n; ++j) {
    float mx = s[j];
    int b = 0;
    for (int i = 1; i < m; ++i) {
      const float v = s[static_cast<std::size_t>(i) * n + j];
      if (v > mx) { mx = v; b = i; }
    }
    col_arg[j] = b;
  }
  for (int i = 0; i < m; ++i) {
    const int bc = row_arg[i];
    const bool mutual = (col_arg[bc] == i);
    const float p = mutual ? std::exp(row_mx[i]) : 0.0f;
    if (mutual) ms0[i] = p;
    if (mutual && p > thr) out0[i] = bc;
  }
}

}  // namespace

// ===========================================================================
// XFeat
// ===========================================================================

void xfeatPreprocess(const std::uint8_t* bgr, int width, int height, int stride, int in_w,
                     int in_h, std::vector<float>& out, float* scale_x, float* scale_y) {
  RCDL_REQUIRE(bgr != nullptr && width > 0 && height > 0 && in_w > 0 && in_h > 0,
               "xfeatPreprocess: bad image or model dimensions");
  if (stride <= 0) stride = width * 3;
  out.assign(static_cast<std::size_t>(in_w) * in_h, 0.0f);

  // Grayscale by CHANNEL MEAN + bilinear resize, in one pass.
  const float rx = static_cast<float>(width) / in_w;
  const float ry = static_cast<float>(height) / in_h;
  for (int oy = 0; oy < in_h; ++oy) {
    const float sy = std::clamp((oy + 0.5f) * ry - 0.5f, 0.0f, static_cast<float>(height - 1));
    const int y0 = static_cast<int>(sy);
    const int y1 = std::min(y0 + 1, height - 1);
    const float wy = sy - y0;
    for (int ox = 0; ox < in_w; ++ox) {
      const float sx = std::clamp((ox + 0.5f) * rx - 0.5f, 0.0f, static_cast<float>(width - 1));
      const int x0 = static_cast<int>(sx);
      const int x1 = std::min(x0 + 1, width - 1);
      const float wx = sx - x0;
      const int ys[2] = {y0, y1};
      const int xs[2] = {x0, x1};
      const float wys[2] = {1 - wy, wy};
      const float wxs[2] = {1 - wx, wx};
      float acc = 0.0f;
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          const std::uint8_t* p = bgr + static_cast<std::size_t>(ys[j]) * stride +
                                  static_cast<std::size_t>(xs[i]) * 3;
          acc += wys[j] * wxs[i] * (p[0] + p[1] + p[2]) / 3.0f;
        }
      }
      out[static_cast<std::size_t>(oy) * in_w + ox] = acc;
    }
  }

  // InstanceNorm over the single channel: a plain standardization of the frame.
  // The variance is the BIASED one and eps is 1e-5, both as in the reference —
  // an unbiased variance would shift every activation slightly.
  double sum = 0.0, sq = 0.0;
  for (float v : out) {
    sum += v;
    sq += static_cast<double>(v) * v;
  }
  const double n = static_cast<double>(out.size());
  const double mean = sum / n;
  const double var = sq / n - mean * mean;
  const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
  for (float& v : out) v = (v - static_cast<float>(mean)) * inv;

  if (scale_x) *scale_x = static_cast<float>(width) / in_w;
  if (scale_y) *scale_y = static_cast<float>(height) / in_h;
}

FeatureSet decodeXfeat(const float* feats, const float* kpt_logits, const float* reliability,
                       int fh, int fw, int in_h, int in_w, const XfeatConfig& cfg,
                       float scale_x, float scale_y) {
  RCDL_REQUIRE(feats != nullptr && kpt_logits != nullptr && reliability != nullptr && fh > 0 &&
                   fw > 0,
               "decodeXfeat: bad map dimensions");
  RCDL_REQUIRE(in_h == fh * 8 && in_w == fw * 8,
               ("decodeXfeat: input must be exactly 8x the map (" + std::to_string(in_w) + "x" +
                std::to_string(in_h) + " vs " + std::to_string(fw) + "x" + std::to_string(fh) + ")")
                   .c_str());
  RCDL_REQUIRE(cfg.nms_kernel >= 1 && cfg.nms_kernel % 2 == 1,
               ("decodeXfeat: nms_kernel must be odd, got " + std::to_string(cfg.nms_kernel))
                   .c_str());

  const std::size_t cell = static_cast<std::size_t>(fh) * fw;
  const std::size_t full = static_cast<std::size_t>(in_h) * in_w;

  // --- 1. logits -> softmax over 65 -> scatter the 64 kept bins to full res ---
  // Channel c of a cell owns the pixel at offset (c/8, c%8) inside its 8x8
  // block; the 65th is the reject bin and is only ever part of the denominator.
  std::vector<float> heat(full, 0.0f);
  for (int gy = 0; gy < fh; ++gy) {
    for (int gx = 0; gx < fw; ++gx) {
      const std::size_t o = static_cast<std::size_t>(gy) * fw + gx;
      float m = kpt_logits[o];
      for (int c = 1; c < 65; ++c) m = std::max(m, kpt_logits[c * cell + o]);
      float denom = 0.0f;
      for (int c = 0; c < 65; ++c) denom += std::exp(kpt_logits[c * cell + o] - m);
      for (int c = 0; c < 64; ++c) {
        const int py = gy * 8 + c / 8;
        const int px = gx * 8 + c % 8;
        heat[static_cast<std::size_t>(py) * in_w + px] =
            std::exp(kpt_logits[c * cell + o] - m) / denom;
      }
    }
  }

  // --- 2. non-maximum suppression (SINGLE max filter; no second pass) ------
  std::vector<float> local;
  maxFilter(heat, in_h, in_w, cfg.nms_kernel, local);

  struct Cand {
    int px, py;
    float score;
  };
  std::vector<Cand> cands;
  float rel = 0.0f;
  for (int py = 0; py < in_h; ++py) {
    for (int px = 0; px < in_w; ++px) {
      const std::size_t o = static_cast<std::size_t>(py) * in_w + px;
      if (heat[o] <= cfg.detection_thresh || heat[o] != local[o]) continue;
      // Score = detector probability at the pixel times the reliability of its
      // neighbourhood, sampled off the 1/8 map.
      sampleBilinear(reliability, 1, fh, fw, toGrid(px, fw, in_w), toGrid(py, fh, in_h), &rel);
      const float s = heat[o] * rel;
      if (s > 0.0f) cands.push_back({px, py, s});
    }
  }

  // --- 3. top-k by score ------------------------------------------------------
  const std::size_t keep =
      cfg.top_k > 0 ? std::min(cands.size(), static_cast<std::size_t>(cfg.top_k)) : cands.size();
  std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                    [](const Cand& a, const Cand& b) { return a.score > b.score; });
  cands.resize(keep);

  // --- 4. descriptors ---------------------------------------------------------
  // The dense map is L2-normalized PER PIXEL first and each sampled descriptor
  // again afterwards. Both matter: sampling mixes sixteen unit vectors, and the
  // mixture is not itself unit length.
  constexpr int kDim = 64;
  std::vector<float> norm(static_cast<std::size_t>(kDim) * cell);
  for (std::size_t o = 0; o < cell; ++o) {
    float ss = 0.0f;
    for (int c = 0; c < kDim; ++c) ss += feats[c * cell + o] * feats[c * cell + o];
    const float inv = 1.0f / std::sqrt(std::max(ss, 1e-12f));
    for (int c = 0; c < kDim; ++c) norm[c * cell + o] = feats[c * cell + o] * inv;
  }

  FeatureSet out;
  out.dim = kDim;
  out.keypoints.reserve(cands.size());
  out.descriptors.resize(cands.size() * kDim);
  for (std::size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    float* d = out.descriptors.data() + i * kDim;
    sampleBicubic(norm.data(), kDim, fh, fw, toGrid(c.px, fw, in_w), toGrid(c.py, fh, in_h), d);
    float ss = 0.0f;
    for (int k = 0; k < kDim; ++k) ss += d[k] * d[k];
    const float inv = 1.0f / std::sqrt(std::max(ss, 1e-12f));
    for (int k = 0; k < kDim; ++k) d[k] *= inv;
    out.keypoints.push_back({c.px * scale_x, c.py * scale_y, c.score});
  }
  return out;
}

FeatureExtractor::FeatureExtractor(Engine& engine, XfeatConfig cfg, int output_base)
    : engine_(engine), cfg_(cfg), out_base_(output_base) {
  RCDL_REQUIRE(output_base >= 0 && output_base + 3 <= engine.numOutputs(),
               "FeatureExtractor: needs three outputs from output_base "
               "(feats, keypoints, reliability)");
  const std::vector<int> s = engine.inputShape(0);
  RCDL_REQUIRE(s.size() == 4, "FeatureExtractor: expected a 4-D single-channel input");
  // The toolkit reports this input as NHWC even though the ONNX is NCHW, so the
  // spatial dims have to be read through the format rather than by position —
  // taking dims[2]/dims[3] blindly gives a 640x1 "image" and a shape error far
  // away from the cause.
  const bool nhwc = engine.inputFormat(0) == TensorFormat::NHWC;
  in_h_ = nhwc ? s[1] : s[2];
  in_w_ = nhwc ? s[2] : s[3];
  const int in_c = nhwc ? s[3] : s[1];
  RCDL_REQUIRE(in_w_ > 0 && in_h_ > 0, "FeatureExtractor: model input has an empty spatial size");
  RCDL_REQUIRE(in_c == 1, "FeatureExtractor: XFeat takes ONE normalized grey channel");
  // The input is a normalized map, not image bytes. Presented as u8 it would
  // lose its whole negative half to the zero point and still decode into
  // plausible-looking keypoints, so this is an error and not a warning.
  RCDL_REQUIRE(engine.inputType(0) == TensorType::Float32,
               "FeatureExtractor: XFeat's input is a normalized map, not image bytes — "
               "construct the Engine with EngineOptions::float_inputs = {0}");
}

FeatureSet FeatureExtractor::extract(const std::uint8_t* bgr, int width, int height, int stride) {
  float sx = 1.0f, sy = 1.0f;
  xfeatPreprocess(bgr, width, height, stride, in_w_, in_h_, input_, &sx, &sy);
  engine_.setInput(0, input_.data(), input_.size() * sizeof(float));
  engine_.infer();
  return postprocess(sx, sy);
}

FeatureSet FeatureExtractor::postprocess(float scale_x, float scale_y) const {
  std::vector<float> s0, s1, s2;
  std::vector<int> h0, h1, h2;
  const float* feats = outputAsFloat(engine_, out_base_ + 0, s0, h0);
  const float* kpts = outputAsFloat(engine_, out_base_ + 1, s1, h1);
  const float* rel = outputAsFloat(engine_, out_base_ + 2, s2, h2);
  RCDL_REQUIRE(h0.size() == 4 && h1.size() == 4 && h2.size() == 4,
               "FeatureExtractor: expected [1,C,H,W] outputs");
  RCDL_REQUIRE(h0[1] == 64 && h1[1] == 65 && h2[1] == 1,
               "FeatureExtractor: outputs are not (feats 64, keypoints 65, reliability 1) — "
               "check output_base and the export's output order");
  const int fh = h0[2], fw = h0[3];
  return decodeXfeat(feats, kpts, rel, fh, fw, fh * 8, fw * 8, cfg_, scale_x, scale_y);
}

std::vector<FeatureMatch> matchFeatures(const FeatureSet& a, const FeatureSet& b,
                                        float min_cossim) {
  std::vector<FeatureMatch> out;
  if (a.size() == 0 || b.size() == 0) return out;
  RCDL_REQUIRE(a.dim == b.dim, "matchFeatures: descriptor dims differ");

  const int dim = a.dim;
  const int na = static_cast<int>(a.size()), nb = static_cast<int>(b.size());
  std::vector<int> best_b(na, -1);
  std::vector<float> best_b_val(na, -2.0f);
  std::vector<int> best_a(nb, -1);
  std::vector<float> best_a_val(nb, -2.0f);

  // One pass computes BOTH directions: while scanning row `i` we also keep each
  // column's running best. That avoids materializing the full na x nb similarity
  // matrix, which at the default top_k would be 67 MB.
#pragma omp parallel
  {
    std::vector<int> loc_a(nb, -1);
    std::vector<float> loc_a_val(nb, -2.0f);
#pragma omp for schedule(static)
    for (int i = 0; i < na; ++i) {
      const float* da = a.descriptor(static_cast<std::size_t>(i));
      float bv = -2.0f;
      int bi = -1;
      for (int j = 0; j < nb; ++j) {
        const float* db = b.descriptor(static_cast<std::size_t>(j));
        float s = 0.0f;
        for (int k = 0; k < dim; ++k) s += da[k] * db[k];
        if (s > bv) {
          bv = s;
          bi = j;
        }
        if (s > loc_a_val[j]) {
          loc_a_val[j] = s;
          loc_a[j] = i;
        }
      }
      best_b[i] = bi;
      best_b_val[i] = bv;
    }
#pragma omp critical
    {
      for (int j = 0; j < nb; ++j) {
        if (loc_a_val[j] > best_a_val[j]) {
          best_a_val[j] = loc_a_val[j];
          best_a[j] = loc_a[j];
        }
      }
    }
  }

  for (int i = 0; i < na; ++i) {
    const int j = best_b[i];
    if (j < 0 || best_a[j] != i) continue;              // not mutual
    if (min_cossim > 0.0f && best_b_val[i] <= min_cossim) continue;
    out.push_back({i, j, best_b_val[i]});
  }
  return out;
}

// ===========================================================================
// SuperPoint
// ===========================================================================

void superpointPreprocess(const std::uint8_t* bgr, int width, int height, int stride, int in_w,
                          int in_h, std::vector<float>& out, float* scale_x, float* scale_y) {
  RCDL_REQUIRE(bgr != nullptr && width > 0 && height > 0 && in_w > 0 && in_h > 0,
               "superpointPreprocess: bad image or model dimensions");
  if (stride <= 0) stride = width * 3;
  out.assign(static_cast<std::size_t>(in_w) * in_h, 0.0f);

  // Rec.601 luma of a BGR pixel: B*0.114 + G*0.587 + R*0.299. This is the
  // weighting SuperPoint's RGB grayscale uses, applied to BGR bytes.
  const float rx = static_cast<float>(width) / in_w;
  const float ry = static_cast<float>(height) / in_h;
  for (int oy = 0; oy < in_h; ++oy) {
    const float sy = std::clamp((oy + 0.5f) * ry - 0.5f, 0.0f, static_cast<float>(height - 1));
    const int y0 = static_cast<int>(sy);
    const int y1 = std::min(y0 + 1, height - 1);
    const float wy = sy - y0;
    for (int ox = 0; ox < in_w; ++ox) {
      const float sx = std::clamp((ox + 0.5f) * rx - 0.5f, 0.0f, static_cast<float>(width - 1));
      const int x0 = static_cast<int>(sx);
      const int x1 = std::min(x0 + 1, width - 1);
      const float wx = sx - x0;
      const int ys[2] = {y0, y1};
      const int xs[2] = {x0, x1};
      const float wys[2] = {1 - wy, wy};
      const float wxs[2] = {1 - wx, wx};
      float acc = 0.0f;
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          const std::uint8_t* p = bgr + static_cast<std::size_t>(ys[j]) * stride +
                                  static_cast<std::size_t>(xs[i]) * 3;
          const float luma = 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2];
          acc += wys[j] * wxs[i] * luma;
        }
      }
      out[static_cast<std::size_t>(oy) * in_w + ox] = acc / 255.0f;
    }
  }

  if (scale_x) *scale_x = static_cast<float>(width) / in_w;
  if (scale_y) *scale_y = static_cast<float>(height) / in_h;
}

FeatureSet decodeSuperPoint(const float* logits, const float* descriptors, int fh, int fw,
                            int in_h, int in_w, const SuperPointConfig& cfg, float scale_x,
                            float scale_y) {
  RCDL_REQUIRE(logits != nullptr && descriptors != nullptr && fh > 0 && fw > 0,
               "decodeSuperPoint: bad map dimensions");
  RCDL_REQUIRE(in_h == fh * 8 && in_w == fw * 8,
               ("decodeSuperPoint: input must be exactly 8x the map (" + std::to_string(in_w) +
                "x" + std::to_string(in_h) + " vs " + std::to_string(fw) + "x" +
                std::to_string(fh) + ")")
                   .c_str());
  RCDL_REQUIRE(cfg.nms_radius >= 0,
               ("decodeSuperPoint: nms_radius must be >= 0, got " + std::to_string(cfg.nms_radius))
                   .c_str());

  const std::size_t cell = static_cast<std::size_t>(fh) * fw;
  const std::size_t full = static_cast<std::size_t>(in_h) * in_w;

  // --- 1. softmax over 65 bins, keep 64, scatter to full resolution --------
  std::vector<float> heat(full, 0.0f);
  for (int gy = 0; gy < fh; ++gy) {
    for (int gx = 0; gx < fw; ++gx) {
      const std::size_t o = static_cast<std::size_t>(gy) * fw + gx;
      float m = logits[o];
      for (int c = 1; c < 65; ++c) m = std::max(m, logits[c * cell + o]);
      float denom = 0.0f;
      for (int c = 0; c < 65; ++c) denom += std::exp(logits[c * cell + o] - m);
      for (int c = 0; c < 64; ++c) {
        const int py = gy * 8 + c / 8;
        const int px = gx * 8 + c % 8;
        heat[static_cast<std::size_t>(py) * in_w + px] =
            std::exp(logits[c * cell + o] - m) / denom;
      }
    }
  }

  // --- 2. simple NMS (two suppression passes) ------------------------------
  std::vector<float> scores = simpleNms(heat, in_h, in_w, cfg.nms_radius);

  // --- 3. discard keypoints near the image borders -------------------------
  if (cfg.remove_borders > 0) {
    const int pad = cfg.remove_borders;
    if (pad * 2 >= in_h || pad * 2 >= in_w) {
      std::fill(scores.begin(), scores.end(), -1.0f);
    } else {
      for (int y = 0; y < in_h; ++y) {
        const bool borderRow = y < pad || y >= in_h - pad;
        for (int x = 0; x < in_w; ++x)
          if (borderRow || x < pad || x >= in_w - pad)
            scores[static_cast<std::size_t>(y) * in_w + x] = -1.0f;
      }
    }
  }

  // --- 4. threshold and top-k by score ------------------------------------
  struct Cand {
    int px, py;
    float score;
  };
  std::vector<Cand> cands;
  for (int py = 0; py < in_h; ++py) {
    for (int px = 0; px < in_w; ++px) {
      const float s = scores[static_cast<std::size_t>(py) * in_w + px];
      if (s > cfg.detection_thresh) cands.push_back({px, py, s});
    }
  }
  const std::size_t keep =
      cfg.top_k > 0 ? std::min(cands.size(), static_cast<std::size_t>(cfg.top_k)) : cands.size();
  if (keep < cands.size())
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });
  cands.resize(keep);

  // --- 5. descriptors: normalize dense map, bilinear sample, normalize -----
  // Per-pixel normalization first is load-bearing (the sampled mixture of unit
  // vectors is not unit length), then each sampled descriptor is normalized.
  constexpr int kDim = 256;
  std::vector<float> norm(static_cast<std::size_t>(kDim) * cell);
  for (std::size_t o = 0; o < cell; ++o) {
    float ss = 0.0f;
    for (int c = 0; c < kDim; ++c) ss += descriptors[c * cell + o] * descriptors[c * cell + o];
    const float inv = 1.0f / std::sqrt(std::max(ss, 1e-12f));
    for (int c = 0; c < kDim; ++c) norm[c * cell + o] = descriptors[c * cell + o] * inv;
  }

  FeatureSet out;
  out.dim = kDim;
  out.keypoints.reserve(cands.size());
  out.descriptors.resize(cands.size() * kDim);
  for (std::size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    float* d = out.descriptors.data() + i * kDim;
    // SuperPoint.sample_descriptors(): subtract s/2 - 0.5, normalize by
    // (full - s/2 - 0.5), map to [-1,1], then grid_sample(align_corners=True).
    // Together this is a source-grid coordinate:
    //   gx = (px - 3.5) * (fw - 1) / (in_w - 4.5)
    // and similarly gy. Zero padding outside the map is what grid_sample does.
    const float src_x = (static_cast<float>(c.px) - 3.5f) * static_cast<float>(fw - 1) /
                        static_cast<float>(in_w - 4.5f);
    const float src_y = (static_cast<float>(c.py) - 3.5f) * static_cast<float>(fh - 1) /
                        static_cast<float>(in_h - 4.5f);
    sampleBilinear(norm.data(), kDim, fh, fw, src_x, src_y, d);
    float ss = 0.0f;
    for (int k = 0; k < kDim; ++k) ss += d[k] * d[k];
    const float inv = 1.0f / std::sqrt(std::max(ss, 1e-12f));
    for (int k = 0; k < kDim; ++k) d[k] *= inv;
    out.keypoints.push_back({(static_cast<float>(c.px) + 0.5f) * scale_x - 0.5f,
                             (static_cast<float>(c.py) + 0.5f) * scale_y - 0.5f, c.score});
  }
  return out;
}

SuperPointFeatureExtractor::SuperPointFeatureExtractor(Engine& engine, SuperPointConfig cfg,
                                                       int output_base)
    : engine_(engine), cfg_(cfg), out_base_(output_base) {
  RCDL_REQUIRE(output_base >= 0 && output_base + 2 <= engine.numOutputs(),
               "SuperPointFeatureExtractor: needs two outputs from output_base "
               "(logits, descriptors)");
  const std::vector<int> s = engine.inputShape(0);
  RCDL_REQUIRE(s.size() == 4, "SuperPointFeatureExtractor: expected a 4-D single-channel input");
  const bool nhwc = engine.inputFormat(0) == TensorFormat::NHWC;
  in_h_ = nhwc ? s[1] : s[2];
  in_w_ = nhwc ? s[2] : s[3];
  const int in_c = nhwc ? s[3] : s[1];
  RCDL_REQUIRE(in_w_ > 0 && in_h_ > 0,
               "SuperPointFeatureExtractor: model input has an empty spatial size");
  RCDL_REQUIRE(in_c == 1, "SuperPointFeatureExtractor: SuperPoint takes ONE grayscale channel");
  RCDL_REQUIRE(engine.inputType(0) == TensorType::Float32,
               "SuperPointFeatureExtractor: SuperPoint's input is a normalized grayscale map, "
               "not image bytes — construct the Engine with EngineOptions::float_inputs = {0}");
}

FeatureSet SuperPointFeatureExtractor::extract(const std::uint8_t* bgr, int width, int height,
                                               int stride) {
  float sx = 1.0f, sy = 1.0f;
  superpointPreprocess(bgr, width, height, stride, in_w_, in_h_, input_, &sx, &sy);
  engine_.setInput(0, input_.data(), input_.size() * sizeof(float));
  engine_.infer();
  return postprocess(sx, sy);
}

FeatureSet SuperPointFeatureExtractor::postprocess(float scale_x, float scale_y) const {
  std::vector<float> s0, s1;
  std::vector<int> h0, h1;
  const float* logits = outputAsFloat(engine_, out_base_ + 0, s0, h0);
  const float* desc = outputAsFloat(engine_, out_base_ + 1, s1, h1);
  RCDL_REQUIRE(h0.size() == 4 && h1.size() == 4,
               "SuperPointFeatureExtractor: expected [1,C,H,W] outputs");
  RCDL_REQUIRE(h0[1] == 65 && h1[1] == 256,
               "SuperPointFeatureExtractor: outputs are not (logits 65, descriptors 256) — "
               "check output_base and the export's output order");
  RCDL_REQUIRE(h0[2] == h1[2] && h0[3] == h1[3],
               "SuperPointFeatureExtractor: logits and descriptors must share (H,W)");
  const int fh = h0[2], fw = h0[3];
  return decodeSuperPoint(logits, desc, fh, fw, fh * 8, fw * 8, cfg_, scale_x, scale_y);
}

// ===========================================================================
// ALIKED
// ===========================================================================

void alikedPreprocess(const std::uint8_t* bgr, int width, int height, int stride, int size,
                      std::vector<float>& out, float* scale_x, float* scale_y) {
  RCDL_REQUIRE(bgr != nullptr && width > 0 && height > 0 && size > 0,
               "alikedPreprocess: bad image or model dimensions");
  if (stride <= 0) stride = width * 3;
  const std::size_t plane = static_cast<std::size_t>(size) * size;
  out.assign(3 * plane, 0.0f);

  // Bilinear resize to size x size, BGR -> RGB, /255, channel-major [3,H,W].
  const float rx = static_cast<float>(width) / size;
  const float ry = static_cast<float>(height) / size;
  for (int oy = 0; oy < size; ++oy) {
    const float sy = std::clamp((oy + 0.5f) * ry - 0.5f, 0.0f, static_cast<float>(height - 1));
    const int y0 = static_cast<int>(sy);
    const int y1 = std::min(y0 + 1, height - 1);
    const float wy = sy - y0;
    for (int ox = 0; ox < size; ++ox) {
      const float sx = std::clamp((ox + 0.5f) * rx - 0.5f, 0.0f, static_cast<float>(width - 1));
      const int x0 = static_cast<int>(sx);
      const int x1 = std::min(x0 + 1, width - 1);
      const float wx = sx - x0;
      const int ys[2] = {y0, y1};
      const int xs[2] = {x0, x1};
      const float wys[2] = {1 - wy, wy};
      const float wxs[2] = {1 - wx, wx};
      float r = 0.0f, g = 0.0f, bl = 0.0f;
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          const std::uint8_t* p = bgr + static_cast<std::size_t>(ys[j]) * stride +
                                  static_cast<std::size_t>(xs[i]) * 3;
          const float wt = wys[j] * wxs[i];
          bl += wt * p[0];
          g += wt * p[1];
          r += wt * p[2];
        }
      }
      const std::size_t o = static_cast<std::size_t>(oy) * size + ox;
      out[o] = r / 255.0f;
      out[plane + o] = g / 255.0f;
      out[2 * plane + o] = bl / 255.0f;
    }
  }

  if (scale_x) *scale_x = static_cast<float>(width) / size;
  if (scale_y) *scale_y = static_cast<float>(height) / size;
}

FeatureSet decodeAliked(const float* score_map, const float* feature_map, int d, int h, int w,
                        const AlikedConfig& cfg, float scale_x, float scale_y) {
  RCDL_REQUIRE(score_map != nullptr && feature_map != nullptr && h > 0 && w > 0 && d > 0,
               "decodeAliked: bad map dimensions");
  RCDL_REQUIRE(cfg.nms_kernel >= 1 && cfg.nms_kernel % 2 == 1,
               ("decodeAliked: nms_kernel must be odd, got " + std::to_string(cfg.nms_kernel))
                   .c_str());

  const std::size_t cell = static_cast<std::size_t>(h) * w;
  std::vector<float> sm(score_map, score_map + cell);
  std::vector<float> local;
  // Single-window max mask (the reference's `_local_max`): a pixel is a peak iff
  // it equals the max of its k x k neighbourhood. NOT the two-pass simpleNms.
  maxFilter(sm, h, w, cfg.nms_kernel, local);

  struct Cand {
    int x, y;
    float score;
  };
  std::vector<Cand> cands;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t o = static_cast<std::size_t>(y) * w + x;
      if (sm[o] < cfg.detection_thresh) continue;
      if (sm[o] != local[o]) continue;
      cands.push_back({x, y, sm[o]});
    }
  }
  const std::size_t keep = cfg.top_k > 0
                               ? std::min(cands.size(), static_cast<std::size_t>(cfg.top_k))
                               : cands.size();
  if (keep < cands.size())
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });
  cands.resize(keep);

  FeatureSet out;
  out.dim = d;
  out.keypoints.reserve(cands.size());
  out.descriptors.resize(cands.size() * static_cast<std::size_t>(d));
  for (std::size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    float* dd = out.descriptors.data() + i * static_cast<std::size_t>(d);
    const std::size_t base = static_cast<std::size_t>(c.y) * w + c.x;
    float ss = 0.0f;
    for (int ch = 0; ch < d; ++ch) {
      const float v = feature_map[static_cast<std::size_t>(ch) * cell + base];
      dd[ch] = v;
      ss += v * v;
    }
    const float norm = std::sqrt(ss);
    const float inv = 1.0f / std::max(norm, 1e-6f);  // reference: max(norm, 1e-6)
    for (int ch = 0; ch < d; ++ch) dd[ch] *= inv;
    out.keypoints.push_back({static_cast<float>(c.x) * scale_x,
                             static_cast<float>(c.y) * scale_y, c.score});
  }
  return out;
}

AlikedFeatureExtractor::AlikedFeatureExtractor(Engine& engine, AlikedConfig cfg, int output_base)
    : engine_(engine), cfg_(cfg), out_base_(output_base) {
  RCDL_REQUIRE(output_base >= 0 && output_base + 2 <= engine.numOutputs(),
               "AlikedFeatureExtractor: needs two outputs from output_base "
               "(score_map, feature_map)");
  const std::vector<int> s = engine.inputShape(0);
  RCDL_REQUIRE(s.size() == 4, "AlikedFeatureExtractor: expected a 4-D input");
  const bool nhwc = engine.inputFormat(0) == TensorFormat::NHWC;
  in_h_ = nhwc ? s[1] : s[2];
  in_w_ = nhwc ? s[2] : s[3];
  const int in_c = nhwc ? s[3] : s[1];
  RCDL_REQUIRE(in_w_ > 0 && in_h_ > 0,
               "AlikedFeatureExtractor: model input has an empty spatial size");
  RCDL_REQUIRE(in_w_ == in_h_,
               "AlikedFeatureExtractor: expected a square input (the ALIKED export is square)");
  RCDL_REQUIRE(in_c == 3, "AlikedFeatureExtractor: ALIKED takes three RGB channels");
  RCDL_REQUIRE(engine.inputType(0) == TensorType::Float32,
               "AlikedFeatureExtractor: ALIKED's input is a [0,1] RGB float tensor, not image "
               "bytes — construct the Engine with EngineOptions::float_inputs = {0}");
}

FeatureSet AlikedFeatureExtractor::extract(const std::uint8_t* bgr, int width, int height,
                                           int stride) {
  float sx = 1.0f, sy = 1.0f;
  alikedPreprocess(bgr, width, height, stride, in_w_, input_, &sx, &sy);
  engine_.setInput(0, input_.data(), input_.size() * sizeof(float));
  engine_.infer();
  return postprocess(sx, sy);
}

FeatureSet AlikedFeatureExtractor::postprocess(float scale_x, float scale_y) const {
  std::vector<float> s0, s1;
  std::vector<int> h0, h1;
  const float* score = outputAsFloat(engine_, out_base_ + 0, s0, h0);
  const float* feat = outputAsFloat(engine_, out_base_ + 1, s1, h1);
  RCDL_REQUIRE(h0.size() == 4 && h1.size() == 4,
               "AlikedFeatureExtractor: expected [1,C,H,W] outputs");
  RCDL_REQUIRE(h0[1] == 1,
               "AlikedFeatureExtractor: output0 is not [1,1,H,W] (score_map)");
  RCDL_REQUIRE(h0[2] == h1[2] && h0[3] == h1[3],
               "AlikedFeatureExtractor: score_map and feature_map must share (H,W)");
  const int h = h0[2], w = h0[3];
  const int d = h1[1];
  return decodeAliked(score, feat, d, h, w, cfg_, scale_x, scale_y);
}

// ===========================================================================
// Matcher post-processing primitives
// ===========================================================================

void sigmoidLogDoubleSoftmax(const float* sim, const float* z0, const float* z1, int b, int m,
                             int n, std::vector<float>& out) {
  RCDL_REQUIRE(m > 0 && n > 0 && b > 0, "sigmoidLogDoubleSoftmax: empty matrix");
  const int mm = m + 1, nn = n + 1;
  out.assign(static_cast<std::size_t>(b) * mm * nn, 0.0f);
  for (int t = 0; t < b; ++t) {
    const float* sb = sim + static_cast<std::size_t>(t) * m * n;
    const float* zb0 = z0 + static_cast<std::size_t>(t) * m;
    const float* zb1 = z1 + static_cast<std::size_t>(t) * n;
    float* o = out.data() + static_cast<std::size_t>(t) * mm * nn;

    std::vector<float> lz0(static_cast<std::size_t>(m)), lz0n(static_cast<std::size_t>(m));
    std::vector<float> lz1(static_cast<std::size_t>(n)), lz1n(static_cast<std::size_t>(n));
    for (int i = 0; i < m; ++i) { lz0[i] = logsigmoid(zb0[i]); lz0n[i] = logsigmoid(-zb0[i]); }
    for (int j = 0; j < n; ++j) { lz1[j] = logsigmoid(zb1[j]); lz1n[j] = logsigmoid(-zb1[j]); }

    // log_softmax along the row (axis -1) and the column (axis -2).
    std::vector<float> rowLse(static_cast<std::size_t>(m)), colLse(static_cast<std::size_t>(n));
    for (int i = 0; i < m; ++i) {
      const float* row = sb + static_cast<std::size_t>(i) * n;
      float mx = row[0];
      for (int j = 1; j < n; ++j) mx = std::max(mx, row[j]);
      float sum = 0.0f;
      for (int j = 0; j < n; ++j) sum += std::exp(row[j] - mx);
      rowLse[i] = mx + std::log(sum);
    }
    for (int j = 0; j < n; ++j) {
      float mx = sb[j];
      for (int i = 1; i < m; ++i) {
        const float v = sb[static_cast<std::size_t>(i) * n + j];
        if (v > mx) mx = v;
      }
      float sum = 0.0f;
      for (int i = 0; i < m; ++i)
        sum += std::exp(sb[static_cast<std::size_t>(i) * n + j] - mx);
      colLse[j] = mx + std::log(sum);
    }

    for (int i = 0; i < m; ++i) {
      float* orow = o + static_cast<std::size_t>(i) * nn;
      for (int j = 0; j < n; ++j) {
        const float v = sb[static_cast<std::size_t>(i) * n + j];
        orow[j] = (v - rowLse[i]) + (v - colLse[j]) + lz0[i] + lz1[j];
      }
      orow[n] = lz0n[i];
    }
    float* lrow = o + static_cast<std::size_t>(m) * nn;
    for (int j = 0; j < n; ++j) lrow[j] = lz1n[j];
    lrow[n] = 0.0f;
  }
}

void filterMatches(const float* scores, int b, int m, int n, float th, std::vector<int>& m0,
                   std::vector<int>& m1, std::vector<float>& ms0, std::vector<float>& ms1) {
  RCDL_REQUIRE(m > 0 && n > 0 && b > 0, "filterMatches: empty matrix");
  m0.assign(static_cast<std::size_t>(b) * m, -1);
  m1.assign(static_cast<std::size_t>(b) * n, -1);
  ms0.assign(static_cast<std::size_t>(b) * m, 0.0f);
  ms1.assign(static_cast<std::size_t>(b) * n, 0.0f);

  const int stride = n + 1;
  std::vector<int> row_arg(static_cast<std::size_t>(b) * m);
  std::vector<int> col_arg(static_cast<std::size_t>(b) * n);
  std::vector<float> row_max(static_cast<std::size_t>(b) * m);

  for (int t = 0; t < b; ++t) {
    const float* s = scores + static_cast<std::size_t>(t) * (m + 1) * (n + 1);
    for (int i = 0; i < m; ++i) {
      const float* r = s + static_cast<std::size_t>(i) * stride;
      float mx = r[0];
      int best = 0;
      for (int j = 1; j < n; ++j)
        if (r[j] > mx) { mx = r[j]; best = j; }
      row_arg[t * m + i] = best;
      row_max[t * m + i] = mx;
    }
    for (int j = 0; j < n; ++j) {
      float mx = s[j];
      int best = 0;
      for (int i = 1; i < m; ++i) {
        const float v = s[static_cast<std::size_t>(i) * stride + j];
        if (v > mx) { mx = v; best = i; }
      }
      col_arg[t * n + j] = best;
    }
  }

  for (int t = 0; t < b; ++t) {
    for (int i = 0; i < m; ++i) {
      const int bc = row_arg[t * m + i];
      const bool mutual = (col_arg[t * n + bc] == i);
      const float ms = mutual ? std::exp(row_max[t * m + i]) : 0.0f;
      ms0[t * m + i] = ms;
      if (mutual && ms > th) m0[t * m + i] = bc;
    }
    for (int j = 0; j < n; ++j) {
      const int br = col_arg[t * n + j];
      const bool mutual = (row_arg[t * m + br] == j);
      const float ms = mutual ? ms0[t * m + br] : 0.0f;
      ms1[t * n + j] = ms;
      if (mutual && m0[t * m + br] >= 0) m1[t * n + j] = br;
    }
  }
}

void logSinkhorn(const float* cost, int b, int m, int n, float bin_score, int iters,
                 std::vector<float>& out) {
  RCDL_REQUIRE(m > 0 && n > 0 && b > 0, "logSinkhorn: empty matrix");
  const int mm = m + 1, nn = n + 1;
  out.assign(static_cast<std::size_t>(b) * mm * nn, 0.0f);
  const float norm = -std::log(static_cast<float>(m) + static_cast<float>(n));

  std::vector<float> log_mu(static_cast<std::size_t>(mm));
  std::vector<float> log_nu(static_cast<std::size_t>(nn));
  for (int i = 0; i < m; ++i) log_mu[i] = norm;
  log_mu[m] = std::log(static_cast<float>(n)) + norm;
  for (int j = 0; j < n; ++j) log_nu[j] = norm;
  log_nu[n] = std::log(static_cast<float>(m)) + norm;

  for (int t = 0; t < b; ++t) {
    float* c = out.data() + static_cast<std::size_t>(t) * mm * nn;
    const float* costb = cost + static_cast<std::size_t>(t) * m * n;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        c[static_cast<std::size_t>(i) * nn + j] = costb[static_cast<std::size_t>(i) * n + j];
    for (int i = 0; i < m; ++i) c[static_cast<std::size_t>(i) * nn + n] = bin_score;
    for (int j = 0; j < n; ++j) c[static_cast<std::size_t>(m) * nn + j] = bin_score;
    c[static_cast<std::size_t>(m) * nn + n] = bin_score;

    std::vector<float> u(static_cast<std::size_t>(mm), 0.0f);
    std::vector<float> v(static_cast<std::size_t>(nn), 0.0f);
    for (int it = 0; it < iters; ++it) {
      for (int i = 0; i < mm; ++i) {
        const float* row = c + static_cast<std::size_t>(i) * nn;
        float mx = row[0] + v[0];
        for (int j = 1; j < nn; ++j) mx = std::max(mx, row[j] + v[j]);
        float sum = 0.0f;
        for (int j = 0; j < nn; ++j) sum += std::exp(row[j] + v[j] - mx);
        u[i] = log_mu[i] - (mx + std::log(sum));
      }
      for (int j = 0; j < nn; ++j) {
        float mx = c[j] + u[0];
        for (int i = 1; i < mm; ++i)
          mx = std::max(mx, c[static_cast<std::size_t>(i) * nn + j] + u[i]);
        float sum = 0.0f;
        for (int i = 0; i < mm; ++i)
          sum += std::exp(c[static_cast<std::size_t>(i) * nn + j] + u[i] - mx);
        v[j] = log_nu[j] - (mx + std::log(sum));
      }
    }
    for (int i = 0; i < mm; ++i) {
      float* row = c + static_cast<std::size_t>(i) * nn;
      for (int j = 0; j < nn; ++j) row[j] = row[j] + u[i] + v[j] - norm;
    }
  }
}

// ===========================================================================
// Engine-bound matcher tasks
// ===========================================================================

Matcher::Matcher(Engine& engine, MatcherConfig cfg, int output_base)
    : engine_(engine), cfg_(cfg), out_base_(output_base) {
  RCDL_REQUIRE(output_base >= 0, "Matcher: output_base must be >= 0");
  RCDL_REQUIRE(engine.numInputs() >= 6, "Matcher: expected a 6-input fixed-shape protocol");
  const std::vector<int> s = engine.inputShape(0);
  RCDL_REQUIRE(s.size() == 3, "Matcher: expected a 3-D [1,N,D] descriptor input");
  n_ = s[1];
  d_ = s[2];
  RCDL_REQUIRE(n_ > 0 && d_ > 0, "Matcher: input has an empty N or D");
}

void Matcher::feed(const FeatureSet& a, float aw, float ah, const FeatureSet& b, float bw,
                   float bh, std::vector<std::vector<float>>& inputs) const {
  inputs.assign(6, std::vector<float>());
  packSide(a, aw, ah, n_, d_, inputs[0], inputs[2], inputs[4]);
  packSide(b, bw, bh, n_, d_, inputs[1], inputs[3], inputs[5]);
}

std::vector<FeatureMatch> Matcher::postprocess(int n0, int n1) const { return decode(n0, n1); }

std::vector<FeatureMatch> Matcher::match(const FeatureSet& a, float aw, float ah,
                                         const FeatureSet& b, float bw, float bh) {
  if (a.size() == 0 || b.size() == 0) return {};
  std::vector<std::vector<float>> inputs;
  feed(a, aw, ah, b, bw, bh, inputs);
  for (int i = 0; i < 6; ++i)
    engine_.setInput(i, inputs[i].data(), inputs[i].size() * sizeof(float));
  engine_.infer();
  return decode(static_cast<int>(a.size()), static_cast<int>(b.size()));
}

LightGlueMatcher::LightGlueMatcher(Engine& engine, MatcherConfig cfg, int output_base)
    : Matcher(engine, cfg, output_base) {
  RCDL_REQUIRE(output_base >= 0 && output_base + 3 <= engine.numOutputs(),
               "LightGlueMatcher: needs three outputs (sim, z0, z1)");
}

std::vector<FeatureMatch> LightGlueMatcher::decode(int n0, int n1) const {
  const int r0 = std::min(n0, n_);
  const int r1 = std::min(n1, n_);
  if (r0 <= 0 || r1 <= 0) return {};

  std::vector<float> sim, z0, z1;
  std::vector<int> hs, hz0, hz1;
  const float* sp = outputAsFloat(engine_, out_base_ + 0, sim, hs);
  const float* zp0 = outputAsFloat(engine_, out_base_ + 1, z0, hz0);
  const float* zp1 = outputAsFloat(engine_, out_base_ + 2, z1, hz1);
  RCDL_REQUIRE(hs.size() == 3 && hs[1] == n_ && hs[2] == n_,
               "LightGlueMatcher: output0 is not [1,N,N] (sim)");

  std::vector<float> simc(static_cast<std::size_t>(r0) * r1);
  for (int i = 0; i < r0; ++i)
    for (int j = 0; j < r1; ++j)
      simc[static_cast<std::size_t>(i) * r1 + j] = sp[static_cast<std::size_t>(i) * n_ + j];
  std::vector<float> z0c(static_cast<std::size_t>(r0));
  std::vector<float> z1c(static_cast<std::size_t>(r1));
  for (int i = 0; i < r0; ++i) z0c[i] = zp0[i];
  for (int j = 0; j < r1; ++j) z1c[j] = zp1[j];

  std::vector<float> scores;
  sigmoidLogDoubleSoftmax(simc.data(), z0c.data(), z1c.data(), 1, r0, r1, scores);
  std::vector<int> m0, m1;
  std::vector<float> ms0, ms1;
  filterMatches(scores.data(), 1, r0, r1, cfg_.filter_threshold, m0, m1, ms0, ms1);

  std::vector<FeatureMatch> out;
  for (int i = 0; i < r0; ++i)
    if (m0[i] >= 0) out.push_back({i, m0[i], ms0[i]});
  return out;
}

SuperGlueMatcher::SuperGlueMatcher(Engine& engine, MatcherConfig cfg, int output_base)
    : Matcher(engine, cfg, output_base) {
  RCDL_REQUIRE(output_base >= 0 && output_base + 1 <= engine.numOutputs(),
               "SuperGlueMatcher: needs one output (cost)");
}

std::vector<FeatureMatch> SuperGlueMatcher::decode(int n0, int n1) const {
  const int r0 = std::min(n0, n_);
  const int r1 = std::min(n1, n_);
  if (r0 <= 0 || r1 <= 0) return {};

  std::vector<float> cost;
  std::vector<int> hc;
  const float* cp = outputAsFloat(engine_, out_base_ + 0, cost, hc);
  RCDL_REQUIRE(hc.size() == 3 && hc[1] == n_ && hc[2] == n_,
               "SuperGlueMatcher: output0 is not [1,N,N] (cost)");

  std::vector<float> costc(static_cast<std::size_t>(r0) * r1);
  for (int i = 0; i < r0; ++i)
    for (int j = 0; j < r1; ++j)
      costc[static_cast<std::size_t>(i) * r1 + j] = cp[static_cast<std::size_t>(i) * n_ + j];

  std::vector<float> total;
  logSinkhorn(costc.data(), 1, r0, r1, cfg_.bin_score, cfg_.sinkhorn_iters, total);

  const int stride = r1 + 1;
  std::vector<float> scores(static_cast<std::size_t>(r0) * r1);
  for (int i = 0; i < r0; ++i)
    for (int j = 0; j < r1; ++j)
      scores[static_cast<std::size_t>(i) * r1 + j] =
          total[static_cast<std::size_t>(i) * stride + j];

  std::vector<int> out0;
  std::vector<float> ms0;
  mutualNnScores(scores.data(), r0, r1, cfg_.sinkhorn_thr, out0, ms0);

  std::vector<FeatureMatch> out;
  for (int i = 0; i < r0; ++i)
    if (out0[i] >= 0) out.push_back({i, out0[i], ms0[i]});
  return out;
}

}  // namespace rcdl

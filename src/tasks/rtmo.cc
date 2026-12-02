#include "rcdl/tasks/rtmo.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <utility>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "RtmoPoseEstimator";

float boxIou(const float* a, const float* b) {
  const float iw = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const float ih = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const float u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih;
  return u > 0.0f ? iw * ih / u : 0.0f;
}
}  // namespace

std::vector<float> rtmoGrid(int w, int h, const std::vector<int>& strides) {
  std::vector<float> g;
  for (int s : strides) {
    if (s <= 0) continue;
    const int gw = w / s, gh = h / s;
    for (int y = 0; y < gh; ++y)
      for (int x = 0; x < gw; ++x) {
        g.push_back((static_cast<float>(x) + 0.5f) * static_cast<float>(s) - 0.5f);
        g.push_back((static_cast<float>(y) + 0.5f) * static_cast<float>(s) - 0.5f);
      }
  }
  return g;
}

std::vector<int> rtmoSelect(const float* boxes, const float* scores, int n, const RtmoConfig& cfg) {
  std::vector<int> order;
  for (int i = 0; i < n; ++i)
    if (scores[i] >= cfg.conf_thresh) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  std::vector<int> keep;
  for (int i : order) {
    if (static_cast<int>(keep.size()) >= cfg.max_dets) break;
    bool ok = true;
    for (int k : keep)
      if (boxIou(boxes + static_cast<std::size_t>(i) * 4, boxes + static_cast<std::size_t>(k) * 4) > cfg.iou_thresh) {
        ok = false;
        break;
      }
    if (ok) keep.push_back(i);
  }
  return keep;
}

RtmoPoseEstimator::RtmoPoseEstimator(Engine& dense, Engine& dcc, RtmoConfig cfg)
    : dense_(dense), dcc_(dcc), cfg_(std::move(cfg)) {
  const std::string who = std::string("RCDL ") + kWho + ": ";
  const std::vector<int> in = detail::logicalInputShape(dense_, 0);
  if (in.size() != 4) throw Error(-1, who + "the dense model's input must be an image, got " + detail::shapeStr(in));
  in_h_ = in[2];
  in_w_ = in[3];
  // dense outputs, by shape: [1,N,4] boxes, [1,N,1] scores, the widest [1,N,D] pose vectors, the other visibility
  std::vector<std::vector<int>> s(static_cast<std::size_t>(dense_.numOutputs()));
  for (int i = 0; i < dense_.numOutputs(); ++i) s[static_cast<std::size_t>(i)] = detail::logicalOutputShape(dense_, i);
  for (int i = 0; i < dense_.numOutputs(); ++i) {
    const auto& t = s[static_cast<std::size_t>(i)];
    if (t.size() != 3 || t[0] != 1) continue;
    if (t[2] == 4 && boxes_out_ < 0) boxes_out_ = i;
    else if (t[2] == 1 && scores_out_ < 0) scores_out_ = i;
  }
  if (boxes_out_ < 0 || scores_out_ < 0) throw Error(-1, who + "the dense model needs [1,N,4] boxes and [1,N,1] scores");
  n_ = s[static_cast<std::size_t>(boxes_out_)][1];
  for (int i = 0; i < dense_.numOutputs(); ++i) {
    const auto& t = s[static_cast<std::size_t>(i)];
    if (i == boxes_out_ || i == scores_out_ || t.size() != 3 || t[0] != 1 || t[1] != n_) continue;
    if (vecs_out_ < 0 || t[2] > s[static_cast<std::size_t>(vecs_out_)][2]) {
      if (vecs_out_ >= 0) vis_out_ = vecs_out_;
      vecs_out_ = i;
    } else {
      vis_out_ = i;
    }
  }
  if (vecs_out_ < 0 || vis_out_ < 0) throw Error(-1, who + "the dense model needs pose vectors and visibilities");
  dim_ = s[static_cast<std::size_t>(vecs_out_)][2];
  joints_ = s[static_cast<std::size_t>(vis_out_)][2];
  grid_ = rtmoGrid(in_w_, in_h_, cfg_.strides);
  if (static_cast<int>(grid_.size()) != 2 * n_)
    throw Error(-1, who + std::to_string(n_) + " anchors do not fit a " + std::to_string(in_w_) + "x" +
                        std::to_string(in_h_) + " input at the configured strides");
  // dcc inputs, by their last axis: D pose vector, 5 box + score, 2 grid point
  if (dcc_.numInputs() != 3) throw Error(-1, who + "the dcc model takes three inputs");
  for (int i = 0; i < 3; ++i) {
    const std::vector<int> t = detail::logicalInputShape(dcc_, i);
    if (t.size() != 3 || t[0] != 1) throw Error(-1, who + "dcc input " + detail::shapeStr(t) + " is not [1,K,C]");
    if (k_ == 0) k_ = t[1];
    if (t[1] != k_) throw Error(-1, who + "the dcc inputs disagree on K");
    if (t[2] == dim_) dcc_vecs_ = i;
    else if (t[2] == 5) dcc_dets_ = i;
    else if (t[2] == 2) dcc_grid_ = i;
  }
  if (dcc_vecs_ < 0 || dcc_dets_ < 0 || dcc_grid_ < 0)
    throw Error(-1, who + "the dcc model needs [1,K," + std::to_string(dim_) + "], [1,K,5] and [1,K,2] inputs");
  const std::vector<int> o = detail::logicalOutputShape(dcc_, 0);
  if (o.size() != 4 || o[1] != k_ || o[2] != joints_ || o[3] != 2)
    throw Error(-1, who + "the dcc output must be [1," + std::to_string(k_) + "," + std::to_string(joints_) +
                        ",2], got " + detail::shapeStr(o));
}

std::vector<PoseDetection> RtmoPoseEstimator::postprocess(const LetterboxInfo& lb) {
  std::vector<float> sb, ss, sv, sz;
  std::vector<int> shape;
  const float* B = detail::outputFloat(dense_, boxes_out_, sb, shape);
  const float* S = detail::outputFloat(dense_, scores_out_, ss, shape);
  const float* V = detail::outputFloat(dense_, vecs_out_, sv, shape);
  const float* Z = detail::outputFloat(dense_, vis_out_, sz, shape);
  const std::vector<int> keep = rtmoSelect(B, S, n_, cfg_);
  std::vector<PoseDetection> out;
  for (std::size_t a = 0; a < keep.size(); a += static_cast<std::size_t>(k_)) {
    v_.assign(static_cast<std::size_t>(k_) * dim_, 0.0f);
    d_.assign(static_cast<std::size_t>(k_) * 5, 0.0f);
    g_.assign(static_cast<std::size_t>(k_) * 2, 0.0f);
    const std::size_t m = std::min(keep.size() - a, static_cast<std::size_t>(k_));
    for (std::size_t r = 0; r < static_cast<std::size_t>(k_); ++r) {
      const int i = keep[a + std::min(r, m - 1)];  // (rows past the kept ones repeat the last)
      std::copy_n(V + static_cast<std::size_t>(i) * dim_, dim_, v_.begin() + static_cast<std::ptrdiff_t>(r * dim_));
      std::copy_n(B + static_cast<std::size_t>(i) * 4, 4, d_.begin() + static_cast<std::ptrdiff_t>(r * 5));
      d_[r * 5 + 4] = S[i];
      g_[r * 2] = grid_[static_cast<std::size_t>(i) * 2];
      g_[r * 2 + 1] = grid_[static_cast<std::size_t>(i) * 2 + 1];
    }
    detail::setInputFloat(dcc_, dcc_vecs_, v_.data(), v_.size(), stage_, kWho);
    detail::setInputFloat(dcc_, dcc_dets_, d_.data(), d_.size(), stage_, kWho);
    detail::setInputFloat(dcc_, dcc_grid_, g_.data(), g_.size(), stage_, kWho);
    dcc_.infer();
    std::vector<float> sk;
    const float* K = detail::outputFloat(dcc_, 0, sk, shape);
    for (std::size_t r = 0; r < m; ++r) {
      const int i = keep[a + r];
      const float* b = B + static_cast<std::size_t>(i) * 4;
      PoseDetection p;
      p.box.x1 = lb.clampX(lb.invX(b[0]));
      p.box.y1 = lb.clampY(lb.invY(b[1]));
      p.box.x2 = lb.clampX(lb.invX(b[2]));
      p.box.y2 = lb.clampY(lb.invY(b[3]));
      p.box.score = S[i];
      p.box.class_id = 0;
      for (int j = 0; j < joints_; ++j) {
        const float* k = K + (r * static_cast<std::size_t>(joints_) + static_cast<std::size_t>(j)) * 2;
        p.keypoints.push_back({lb.invX(k[0]), lb.invY(k[1]), Z[static_cast<std::size_t>(i) * joints_ + j]});
      }
      out.push_back(std::move(p));
    }
  }
  return out;
}

}  // namespace rcdl

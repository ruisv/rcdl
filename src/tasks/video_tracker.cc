#include "rcdl/tasks/video_tracker.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "float_io.h"
#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "task_util.h"

namespace rcdl {

namespace {
constexpr char kWho[] = "VideoObjectTracker";
constexpr int kSlots = 7, kSlotTokens = 512, kPtrs = 16, kPtrTokens = 4, kMemDim = 64;
constexpr int kKeys = kSlots * kSlotTokens + kPtrs * kPtrTokens;  // 3648
constexpr int kLow = 256, kCanvas = 1024, kDim = 256;
constexpr float kAbsent = -30000.0f;

/// Bilinear resize of an h x w map to oh x ow, pixel centres (align corners
/// off, as F.interpolate), into out.
void resizeBilinear(const float* in, int h, int w, int oh, int ow, std::vector<float>& out) {
  out.resize(static_cast<std::size_t>(oh) * ow);
  std::vector<int> x0(static_cast<std::size_t>(ow)), x1(static_cast<std::size_t>(ow));
  std::vector<float> fx(static_cast<std::size_t>(ow));
  for (int x = 0; x < ow; ++x) {
    float u = (static_cast<float>(x) + 0.5f) * static_cast<float>(w) / static_cast<float>(ow) - 0.5f;
    u = std::max(u, 0.0f);
    const int a = std::min(static_cast<int>(u), w - 1);
    x0[static_cast<std::size_t>(x)] = a;
    x1[static_cast<std::size_t>(x)] = std::min(a + 1, w - 1);
    fx[static_cast<std::size_t>(x)] = u - static_cast<float>(a);
  }
  for (int y = 0; y < oh; ++y) {
    float v = (static_cast<float>(y) + 0.5f) * static_cast<float>(h) / static_cast<float>(oh) - 0.5f;
    v = std::max(v, 0.0f);
    const int b = std::min(static_cast<int>(v), h - 1), b1 = std::min(b + 1, h - 1);
    const float fy = v - static_cast<float>(b);
    const float* r0 = in + static_cast<std::size_t>(b) * w;
    const float* r1 = in + static_cast<std::size_t>(b1) * w;
    float* o = out.data() + static_cast<std::size_t>(y) * ow;
    for (int x = 0; x < ow; ++x) {
      const std::size_t i = static_cast<std::size_t>(x);
      const float t = r0[x0[i]] + (r0[x1[i]] - r0[x0[i]]) * fx[i];
      const float u = r1[x0[i]] + (r1[x1[i]] - r1[x0[i]]) * fx[i];
      o[x] = t + (u - t) * fy;
    }
  }
}

int need(int i, const char* what) {
  if (i < 0) throw Error(-1, std::string("RCDL ") + kWho + ": the build has no tensor named " + what);
  return i;
}
}  // namespace

int trackerChooseMask(const float* masks, const float* iou, int h, int w, bool multimask) {
  const int best = 1 + static_cast<int>(std::max_element(iou + 1, iou + 4) - (iou + 1));
  if (multimask) return best;
  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::size_t inter = 0, uni = 0;
  for (std::size_t i = 0; i < n; ++i) {
    inter += masks[i] > 0.05f;
    uni += masks[i] > -0.05f;
  }
  const float stability = uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 1.0f;
  return stability >= 0.98f ? 0 : best;
}

std::vector<int> trackerMemoryFrames(int t) {
  std::vector<int> f(kSlots, -1);
  f[0] = 0;
  for (int s = 1; s < kSlots; ++s) {
    const int g = t - (kSlots - s);
    f[static_cast<std::size_t>(s)] = g >= 1 ? g : -1;
  }
  return f;
}

std::vector<int> trackerPointerFrames(int t) {
  std::vector<int> f{0};
  for (int d = 1; d < kPtrs; ++d)
    if (t - d >= 1) f.push_back(t - d);
  return f;
}

VideoObjectTracker::VideoObjectTracker(Engine& encoder, Engine& memory_attention, Engine& decoder_p2,
                                       Engine& decoder_p3, Engine& memory_encoder)
    : enc_(encoder), attn_(memory_attention), dec2_(decoder_p2), dec3_(decoder_p3), menc_(memory_encoder) {
  using detail::inputIndex;
  using detail::outputIndex;
  e_vision_ = need(outputIndex(enc_, "vision"), "vision (encoder)");
  e_hr0_ = need(outputIndex(enc_, "hr0"), "hr0 (encoder)");
  e_hr1_ = need(outputIndex(enc_, "hr1"), "hr1 (encoder)");
  a_vision_ = need(inputIndex(attn_, "vision"), "vision (memory attention)");
  a_memory_ = need(inputIndex(attn_, "memory"), "memory (memory attention)");
  a_mask_ = need(inputIndex(attn_, "mem_mask"), "mem_mask (memory attention)");
  m_vision_ = need(inputIndex(menc_, "vision"), "vision (memory encoder)");
  m_mask_ = need(inputIndex(menc_, "mask"), "mask (memory encoder)");
  for (auto [e, io] : {std::pair<Engine*, DecIo*>{&dec2_, &d2_}, {&dec3_, &d3_}}) {
    io->embed = need(inputIndex(*e, "image_embed"), "image_embed (decoder)");
    io->hr0 = need(inputIndex(*e, "hr0"), "hr0 (decoder)");
    io->hr1 = need(inputIndex(*e, "hr1"), "hr1 (decoder)");
    io->coords = need(inputIndex(*e, "coords"), "coords (decoder)");
    io->labels = need(inputIndex(*e, "labels"), "labels (decoder)");
    io->no_mem = need(inputIndex(*e, "no_mem"), "no_mem (decoder)");
    io->masks = need(outputIndex(*e, "masks"), "masks (decoder)");
    io->iou = need(outputIndex(*e, "iou"), "iou (decoder)");
    io->ptr = need(outputIndex(*e, "obj_ptr"), "obj_ptr (decoder)");
    io->score = need(outputIndex(*e, "score"), "score (decoder)");
  }
  const std::vector<int> in = detail::logicalInputShape(enc_, 0);
  if (in.size() != 4 || in[2] != kCanvas || in[3] != kCanvas)
    throw Error(-1, std::string("RCDL ") + kWho + ": the encoder takes a 1024 x 1024 image, got " +
                        detail::shapeStr(in));
  const std::vector<int> c = detail::logicalInputShape(dec2_, d2_.coords);
  const std::vector<int> c3 = detail::logicalInputShape(dec3_, d3_.coords);
  if (c.size() != 3 || c[1] != 2 || c3.size() != 3 || c3[1] != 3)
    throw Error(-1, std::string("RCDL ") + kWho + ": the decoders take 2 and 3 prompt points");
}

void VideoObjectTracker::readFeatures() {
  std::vector<int> shape;
  auto copy = [&](int i, std::vector<float>& dst) {
    const float* p = detail::outputFloat(enc_, i, scratch_, shape);
    std::size_t n = 1;
    for (int s : shape) n *= static_cast<std::size_t>(s);
    dst.assign(p, p + n);
  };
  copy(e_vision_, vision_);
  copy(e_hr0_, hr0_);
  copy(e_hr1_, hr1_);
}

void VideoObjectTracker::runDecoder(Engine& dec, const float* image_embed, const float* coords, const float* labels,
                                    float no_mem) {
  const DecIo& io = &dec == &dec2_ ? d2_ : d3_;
  const int points = &dec == &dec2_ ? 2 : 3;
  detail::setInputFloat(dec, io.embed, image_embed, vision_.size(), stage_, kWho);
  detail::setInputFloat(dec, io.hr0, hr0_.data(), hr0_.size(), stage_, kWho);
  detail::setInputFloat(dec, io.hr1, hr1_.data(), hr1_.size(), stage_, kWho);
  detail::setInputFloat(dec, io.coords, coords, static_cast<std::size_t>(points) * 2, stage_, kWho);
  detail::setInputFloat(dec, io.labels, labels, static_cast<std::size_t>(points) * 5, stage_, kWho);
  detail::setInputFloat(dec, io.no_mem, &no_mem, 1, stage_, kWho);
  dec.infer();
  std::vector<int> shape;
  const float* m = detail::outputFloat(dec, io.masks, scratch_, shape);
  masks_.assign(m, m + static_cast<std::size_t>(4) * kLow * kLow);
  const float* s = detail::outputFloat(dec, io.iou, scratch_, shape);
  iou_.assign(s, s + 4);
  const float* p = detail::outputFloat(dec, io.ptr, scratch_, shape);
  ptrs_.assign(p, p + static_cast<std::size_t>(4) * kDim);
  score_ = *detail::outputFloat(dec, io.score, scratch_, shape);
}

void VideoObjectTracker::encodeMemory(const std::vector<float>& low, bool binarize, Frame& f) {
  resizeBilinear(low.data(), kLow, kLow, kCanvas, kCanvas, high_);
  for (float& v : high_) v = binarize ? (v > 0.0f ? 10.0f : -10.0f) : 20.0f / (1.0f + std::exp(-v)) - 10.0f;
  detail::setInputFloat(menc_, m_vision_, vision_.data(), vision_.size(), stage_, kWho);
  detail::setInputFloat(menc_, m_mask_, high_.data(), high_.size(), stage_, kWho);
  menc_.infer();
  std::vector<int> shape;
  const float* m = detail::outputFloat(menc_, 0, scratch_, shape);
  f.memory.assign(m, m + static_cast<std::size_t>(kSlotTokens) * kMemDim);
}

TrackedMask VideoObjectTracker::finish(int src_w, int src_h, bool binarize) {
  const std::vector<float> low(masks_.begin() + static_cast<std::ptrdiff_t>(chosen_) * kLow * kLow,
                               masks_.begin() + static_cast<std::ptrdiff_t>(chosen_ + 1) * kLow * kLow);
  Frame f;
  f.t = t_;
  f.ptr.assign(ptrs_.begin() + static_cast<std::ptrdiff_t>(ptr_index_) * kDim,
               ptrs_.begin() + static_cast<std::ptrdiff_t>(ptr_index_ + 1) * kDim);
  encodeMemory(low, binarize, f);
  if (t_ == 0) {
    cond_ = std::move(f);
  } else {
    recent_.push_back(std::move(f));
    while (recent_.size() > static_cast<std::size_t>(kPtrs - 1)) recent_.pop_front();
  }
  TrackedMask out;
  out.width = src_w;
  out.height = src_h;
  out.iou = iou_[static_cast<std::size_t>(chosen_)];
  out.object_score = score_;
  resizeBilinear(low.data(), kLow, kLow, src_h, src_w, high_);
  out.data.resize(high_.size());
  for (std::size_t i = 0; i < high_.size(); ++i) out.data[i] = high_[i] > 0.0f ? 1 : 0;
  return out;
}

TrackedMask VideoObjectTracker::prompted(int src_w, int src_h, const float* coords, const float* labels, int points,
                                         bool box) {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL VideoObjectTracker: the frame has no extent");
  t_ = 0;
  recent_.clear();
  readFeatures();
  runDecoder(points == 2 ? dec2_ : dec3_, vision_.data(), coords, labels, 1.0f);
  chosen_ = trackerChooseMask(masks_.data(), iou_.data(), kLow, kLow, !box);
  // (a box: its single mask, perhaps replaced for stability, but the single
  // mask token's pointer either way)
  ptr_index_ = box ? 0 : chosen_;
  return finish(src_w, src_h, true);
}

TrackedMask VideoObjectTracker::startClick(int src_w, int src_h, float x, float y) {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL VideoObjectTracker: the frame has no extent");
  const float coords[4] = {x * kCanvas / static_cast<float>(src_w), y * kCanvas / static_cast<float>(src_h), 0.0f,
                           0.0f};
  const float labels[10] = {0, 0, 1, 0, 0, 1, 0, 0, 0, 0};  // a positive click, the padding point
  return prompted(src_w, src_h, coords, labels, 2, false);
}

TrackedMask VideoObjectTracker::startBox(int src_w, int src_h, float x1, float y1, float x2, float y2) {
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL VideoObjectTracker: the frame has no extent");
  const float sx = kCanvas / static_cast<float>(src_w), sy = kCanvas / static_cast<float>(src_h);
  const float coords[6] = {x1 * sx, y1 * sy, x2 * sx, y2 * sy, 0.0f, 0.0f};
  const float labels[15] = {0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0};  // corners 1 and 2, the padding point
  return prompted(src_w, src_h, coords, labels, 3, true);
}

TrackedMask VideoObjectTracker::track(int src_w, int src_h) {
  RCDL_REQUIRE(t_ >= 0, "RCDL VideoObjectTracker: start() on a prompted frame first");
  RCDL_REQUIRE(src_w > 0 && src_h > 0, "RCDL VideoObjectTracker: the frame has no extent");
  ++t_;
  readFeatures();
  memory_.assign(static_cast<std::size_t>(kKeys) * kMemDim, 0.0f);
  mask_.assign(static_cast<std::size_t>(kKeys), kAbsent);
  auto frame = [&](int f) -> const Frame* {
    if (f == 0) return &cond_;
    for (const Frame& r : recent_)
      if (r.t == f) return &r;
    return nullptr;
  };
  const std::vector<int> mf = trackerMemoryFrames(t_);
  for (int s = 0; s < kSlots; ++s) {
    const Frame* fr = mf[static_cast<std::size_t>(s)] >= 0 ? frame(mf[static_cast<std::size_t>(s)]) : nullptr;
    if (fr == nullptr) continue;
    std::copy(fr->memory.begin(), fr->memory.end(),
              memory_.begin() + static_cast<std::ptrdiff_t>(s) * kSlotTokens * kMemDim);
    std::fill_n(mask_.begin() + static_cast<std::ptrdiff_t>(s) * kSlotTokens, kSlotTokens, 0.0f);
  }
  const std::vector<int> pf = trackerPointerFrames(t_);
  for (std::size_t j = 0; j < pf.size(); ++j) {
    const Frame* fr = frame(pf[j]);
    if (fr == nullptr) continue;
    const std::size_t at = static_cast<std::size_t>(kSlots) * kSlotTokens + j * kPtrTokens;
    std::copy(fr->ptr.begin(), fr->ptr.end(), memory_.begin() + static_cast<std::ptrdiff_t>(at * kMemDim));
    std::fill_n(mask_.begin() + static_cast<std::ptrdiff_t>(at), kPtrTokens, 0.0f);
  }
  detail::setInputFloat(attn_, a_vision_, vision_.data(), vision_.size(), stage_, kWho);
  detail::setInputFloat(attn_, a_memory_, memory_.data(), memory_.size(), stage_, kWho);
  detail::setInputFloat(attn_, a_mask_, mask_.data(), mask_.size(), stage_, kWho);
  attn_.infer();
  std::vector<int> shape;
  const float* p = detail::outputFloat(attn_, 0, scratch_, shape);
  pix_.assign(p, p + vision_.size());
  const float coords[4] = {0, 0, 0, 0};
  const float labels[10] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0};  // no point: two padding points
  runDecoder(dec2_, pix_.data(), coords, labels, 0.0f);
  chosen_ = trackerChooseMask(masks_.data(), iou_.data(), kLow, kLow, true);
  ptr_index_ = chosen_;
  return finish(src_w, src_h, false);
}

}  // namespace rcdl

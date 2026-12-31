#include "rcdl/tasks/promptable_seg.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "rcdl/backend/engine.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"
#include "rcdl/preproc/letterbox.h"
#include "float_io.h"

namespace rcdl {

namespace {

/// Bilinear sample of a row-major h*w float map, clamped at the edges.
float sampleMap(const float* m, int w, int h, float x, float y) {
  x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
  y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
  const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
  const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
  const float fx = x - x0, fy = y - y0;
  const float a = m[static_cast<std::size_t>(y0) * w + x0];
  const float b = m[static_cast<std::size_t>(y0) * w + x1];
  const float c = m[static_cast<std::size_t>(y1) * w + x0];
  const float d = m[static_cast<std::size_t>(y1) * w + x1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

/// Index of the tensor named `name` (or, failing that, the one with exactly
/// `shape`), on the engine's inputs or outputs. -1 when neither hits.
int pickTensor(const Engine& e, bool output, const char* name, const std::vector<int>& shape) {
  const int named = output ? detail::outputIndex(e, name) : detail::inputIndex(e, name);
  if (named >= 0) return named;
  const int count = output ? e.numOutputs() : e.numInputs();
  for (int i = 0; i < count; ++i) {
    const std::vector<int> s =
        output ? detail::logicalOutputShape(e, i) : detail::logicalInputShape(e, i);
    if (s == shape) return i;
  }
  return -1;
}

}  // namespace

float PromptMask::area() const {
  if (data.empty()) return 0.0f;
  std::size_t on = 0;
  for (std::uint8_t v : data) on += v ? 1u : 0u;
  return static_cast<float>(on) / static_cast<float>(data.size());
}

void encodeBoxPrompt(float x1, float y1, float x2, float y2, const LetterboxInfo& lb,
                     float* coords, float* labels) {
  RCDL_REQUIRE(coords != nullptr && labels != nullptr, "encodeBoxPrompt: null output");
  coords[0] = lb.fwdX(x1);
  coords[1] = lb.fwdY(y1);
  coords[2] = lb.fwdX(x2);
  coords[3] = lb.fwdY(y2);
  labels[0] = 2.0f;  // SAM: box top-left
  labels[1] = 3.0f;  // SAM: box bottom-right
}

void encodePointPrompt(float x, float y, bool positive, const LetterboxInfo& lb, float* coords,
                       float* labels) {
  RCDL_REQUIRE(coords != nullptr && labels != nullptr, "encodePointPrompt: null output");
  coords[0] = lb.fwdX(x);
  coords[1] = lb.fwdY(y);
  // The padding point is what lets one exported graph serve both prompt kinds:
  // its label -1 tells the decoder to ignore it.
  coords[2] = 0.0f;
  coords[3] = 0.0f;
  labels[0] = positive ? 1.0f : 0.0f;
  labels[1] = -1.0f;
}

PromptMask maskFromLogits(const float* logits, int w, int h, const LetterboxInfo& lb,
                          float thresh, float score) {
  RCDL_REQUIRE(logits != nullptr && w > 0 && h > 0, "maskFromLogits: empty logit map");
  RCDL_REQUIRE(lb.srcW > 0 && lb.srcH > 0 && lb.dstW > 0 && lb.dstH > 0,
               "maskFromLogits: the letterbox has no geometry — call setImage() first");

  PromptMask out;
  out.width = lb.srcW;
  out.height = lb.srcH;
  out.score = score;
  out.data.assign(static_cast<std::size_t>(lb.srcW) * lb.srcH, 0);

  // Every SOURCE pixel centre is pushed forward through the letterbox and
  // sampled back out of the map, so the padding never contributes and no
  // intermediate image is built — the same projection depthToSource() uses for
  // a depth map, which this is: a float map over the model canvas.
  const float mx = static_cast<float>(w) / static_cast<float>(lb.dstW);
  const float my = static_cast<float>(h) / static_cast<float>(lb.dstH);
  int x0 = lb.srcW, y0 = lb.srcH, x1 = 0, y1 = 0;
  for (int y = 0; y < lb.srcH; ++y) {
    const float sy = lb.fwdY(y + 0.5f) * my - 0.5f;
    std::uint8_t* row = out.data.data() + static_cast<std::size_t>(y) * lb.srcW;
    for (int x = 0; x < lb.srcW; ++x) {
      const float sx = lb.fwdX(x + 0.5f) * mx - 0.5f;
      if (sampleMap(logits, w, h, sx, sy) > thresh) {
        row[x] = 1;
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x + 1);
        y1 = std::max(y1, y + 1);
      }
    }
  }
  if (x1 > x0 && y1 > y0) {
    out.x0 = x0;
    out.y0 = y0;
    out.x1 = x1;
    out.y1 = y1;
  }
  return out;
}

PromptableSegmenter::PromptableSegmenter(Engine& encoder, Engine& decoder, PromptConfig cfg)
    : encoder_(encoder), decoder_(decoder), cfg_(cfg) {
  const std::vector<int> es = encoder.inputShape(0);
  RCDL_REQUIRE(es.size() == 4, "PromptableSegmenter: the encoder wants a 4-D image tensor");
  const bool nhwc = encoder.inputFormat(0) == TensorFormat::NHWC;
  in_h_ = nhwc ? es[1] : es[2];
  in_w_ = nhwc ? es[2] : es[3];
  RCDL_REQUIRE(in_w_ > 0 && in_h_ > 0, "PromptableSegmenter: empty encoder input size");

  RCDL_REQUIRE(decoder.numInputs() >= 3,
               "PromptableSegmenter: the decoder takes (embedding, point_coords, point_labels)");
  RCDL_REQUIRE(decoder.numOutputs() >= 2,
               "PromptableSegmenter: the decoder returns (scores, masks)");
  // EdgeSAM's decoder puts the scores first ([1,N]) and the masks second
  // ([1,N,H,W]); SAM 2.1's puts the three masks first and the IoU predictions
  // second. Resolve the pair by shape, so either generation wires.
  dec_masks_out_ = -1;
  dec_scores_out_ = -1;
  for (int o = 0; o < decoder.numOutputs(); ++o) {
    const std::vector<int> s = decoder.outputShape(o);
    if (s.size() == 4 && dec_masks_out_ < 0) dec_masks_out_ = o;
    if (s.size() == 2 && s[0] == 1 && dec_scores_out_ < 0) dec_scores_out_ = o;
  }
  RCDL_REQUIRE(dec_masks_out_ >= 0 && dec_scores_out_ >= 0,
               "PromptableSegmenter: the decoder returns neither a [1,N] score "
               "tensor beside a [1,N,H,W] mask tensor");
  const std::vector<int> ms = decoder.outputShape(dec_masks_out_);
  num_masks_ = ms[1];
  mask_h_ = ms[2];
  mask_w_ = ms[3];
  RCDL_REQUIRE(num_masks_ >= 1 && mask_w_ > 0 && mask_h_ > 0,
               "PromptableSegmenter: the decoder's mask output has no geometry");

  // Both models are float here (see the header: the int8 encoder loses small
  // objects entirely), and the prompt tensors could not be image bytes in any
  // case — they are coordinates in a 1024-pixel canvas.
  RCDL_REQUIRE(encoder.inputType(0) == TensorType::Float32,
               "PromptableSegmenter: this encoder's input is not float32 — an int8 build "
               "would take image bytes, and its embeddings are not usable (docs/MODELS.md)");

  // SAM 2.1 (model_zoo/sam2): the decoder takes five inputs — the embedding,
  // the encoder's two high-resolution features, and the prompt tensors — where
  // a SAM-1-shaped decoder takes three. Detect by shape and resolve every
  // index by name, so either generation plugs in without a flag.
  const int hr0 = pickTensor(decoder, false, "high_res_feats_0", {1, 32, 256, 256});
  const int hr1 = pickTensor(decoder, false, "high_res_feats_1", {1, 64, 128, 128});
  if (hr0 >= 0 && hr1 >= 0) {
    sam2_ = true;
    dec_hr_in_[0] = hr0;
    dec_hr_in_[1] = hr1;

    dec_embed_in_ = pickTensor(decoder, false, "image_embed", {1, 256, 64, 64});
    RCDL_REQUIRE(dec_embed_in_ >= 0,
                 "PromptableSegmenter: this decoder takes the high-resolution features but no "
                 "embedding input was found (expected image_embed [1,256,64,64])");
    enc_embed_out_ = pickTensor(encoder, true, "image_embed", {1, 256, 64, 64});
    RCDL_REQUIRE(enc_embed_out_ >= 0,
                 "PromptableSegmenter: this decoder wants a SAM 2 embedding but the encoder "
                 "has no image_embed output ([1,256,64,64])");
    enc_hr_out_[0] = pickTensor(encoder, true, "high_res_feats_0", {1, 32, 256, 256});
    enc_hr_out_[1] = pickTensor(encoder, true, "high_res_feats_1", {1, 64, 128, 128});
    RCDL_REQUIRE(enc_hr_out_[0] >= 0 && enc_hr_out_[1] >= 0,
                 "PromptableSegmenter: a SAM 2 encoder must emit the two high-resolution "
                 "features beside the embedding");
  }
  dec_coords_in_ = pickTensor(decoder, false, "point_coords", {1, 2, 2});
  dec_labels_in_ = pickTensor(decoder, false, "point_labels", {1, 2});
  if (dec_coords_in_ < 0) dec_coords_in_ = sam2_ ? 3 : 1;
  if (dec_labels_in_ < 0) dec_labels_in_ = sam2_ ? 4 : 2;
  for (int i : {dec_coords_in_, dec_labels_in_}) {
    RCDL_REQUIRE(decoder.inputType(i) == TensorType::Float32,
                 "PromptableSegmenter: the decoder's prompt inputs must be float32");
  }
  // The exported graph freezes a prompt width (2 by default; --points 6 widens
  // it, the cosmoedge contract's shape). Whatever it is, the task's two-point
  // prompt rides in the first two slots and the rest stay the (0,0,-1) pad the
  // prompt encoder reads as nothing.
  const std::vector<int> cs = detail::logicalInputShape(decoder, dec_coords_in_);
  if (cs.size() == 3 && cs[1] >= 2) prompt_points_ = cs[1];

  // Refinement memory: a SAM 2.1 export built with --keep-mask-memory keeps
  // mask_input/has_mask_input as real inputs. Resolve by name; their absence
  // is the default and means prompts are answered without memory.
  dec_mask_in_ = detail::inputIndex(decoder, "mask_input");
  dec_has_mask_in_ = detail::inputIndex(decoder, "has_mask_input");
  if (dec_mask_in_ >= 0) {
    RCDL_REQUIRE(dec_has_mask_in_ >= 0,
                 "PromptableSegmenter: this decoder takes mask_input but not has_mask_input");
    const std::vector<int> ms = detail::logicalInputShape(decoder, dec_mask_in_);
    const std::size_t elems = ms.size() == 4
                                  ? static_cast<std::size_t>(ms[1]) * ms[2] * ms[3]
                                  : static_cast<std::size_t>(mask_w_) * mask_h_;
    mem_mask_.assign(elems, 0.0f);
  }

  // export_sam2_ckpt.py's decoder takes the coordinate frame beside the prompt.
  // This task already maps prompts into the encoder's letterbox canvas, so the
  // frame fed there is that canvas — never the source image's dimensions.
  dec_orig_size_in_ = detail::inputIndex(decoder, "orig_im_size");
  if (dec_orig_size_in_ >= 0) {
    const std::vector<int> os = detail::logicalInputShape(decoder, dec_orig_size_in_);
    RCDL_REQUIRE(os.size() == 1 && os[0] == 2,
                 "PromptableSegmenter: orig_im_size must hold two values (width, height)");
    const TensorType t = decoder.inputType(dec_orig_size_in_);
    RCDL_REQUIRE(t == TensorType::Float32 || t == TensorType::Int32,
                 "PromptableSegmenter: orig_im_size must be float32 or int32");
  }
}

void PromptableSegmenter::setImage(const ImageView& src, PreprocBackend backend) {
  RCDL_REQUIRE(src.width > 0 && src.height > 0, "setImage: empty source image");
  // An image and a result/memory made against another image must never be
  // mixed. Invalidate first, so an encoder failure cannot leave the old image
  // usable under the new letterbox.
  have_image_ = false;
  logits_.clear();
  scores_.clear();
  best_pick_ = 0;
  has_mem_ = false;
  embedding_.clear();
  for (std::vector<float>& f : hr_) f.clear();
  if (!stage_.valid() || stage_.width() != in_w_ || stage_.height() != in_h_) {
    // A dma-buf canvas so RGA can do the resize; the CPU then widens it into the
    // float tensor. The encoder is a FLOAT model, so its input cannot be written
    // by the hardware directly the way a quantized model's can.
    stage_ = Image::alloc(in_w_, in_h_, PixelFormat::RGB888);
    RCDL_REQUIRE(stage_.valid(), "setImage: could not allocate the encoder canvas");
  }
  const ImageView dst = stage_.view();
  lb_ = rcdl::letterbox(dst, src, cfg_.pad, backend, YuvColorSpace(), &last_backend_);

  stage_.syncStart(/*read=*/true, /*write=*/false);
  input_.resize(static_cast<std::size_t>(in_w_) * in_h_ * 3);
  const std::uint8_t* base = static_cast<const std::uint8_t*>(dst.data);
  const std::size_t stride = dst.rowBytes();
  for (int y = 0; y < in_h_; ++y) {
    const std::uint8_t* row = base + static_cast<std::size_t>(y) * stride;
    float* out = input_.data() + static_cast<std::size_t>(y) * in_w_ * 3;
    // 0..255, not 0..1: the mean/std normalisation is folded into the .rknn, so
    // the tensor wants the pixel values themselves.
    for (int i = 0; i < in_w_ * 3; ++i) out[i] = row[i];
  }
  stage_.syncEnd(/*read=*/true, /*write=*/false);

  encoder_.setInput(0, input_.data(), input_.size() * sizeof(float));
  encoder_.infer();

  // The encoder emits its features [1,C,H,W] and the decoder's tensor inputs
  // may be reported NHWC, so planes have to be interleaved on the way across.
  // Handing a planar buffer over unchanged is accepted by every shape check
  // and produces masks that are simply wrong.
  std::vector<float> scratch;
  std::vector<int> shape;
  const float* emb = outputAsFloat(encoder_, enc_embed_out_, scratch, shape);
  RCDL_REQUIRE(shape.size() == 4, "setImage: expected a [1,C,H,W] embedding");
  stageDecoderTensor(emb, shape, dec_embed_in_, embedding_);
  if (sam2_) {
    for (int k = 0; k < 2; ++k) {
      const float* feat = outputAsFloat(encoder_, enc_hr_out_[k], scratch, shape);
      RCDL_REQUIRE(shape.size() == 4,
                   "setImage: expected a [1,C,H,W] high-resolution feature");
      stageDecoderTensor(feat, shape, dec_hr_in_[k], hr_[k]);
    }
  }
  have_image_ = true;
}

void PromptableSegmenter::stageDecoderTensor(const float* src, const std::vector<int>& shape,
                                             int dec_input, std::vector<float>& buf) {
  const int c = shape[1], h = shape[2], w = shape[3];
  const std::size_t plane = static_cast<std::size_t>(h) * w;
  buf.resize(plane * c);
  if (decoder_.inputFormat(dec_input) == TensorFormat::NHWC) {
    for (std::size_t p = 0; p < plane; ++p) {
      for (int ch = 0; ch < c; ++ch) buf[p * c + ch] = src[ch * plane + p];
    }
  } else {
    std::copy(src, src + plane * c, buf.begin());
  }
}

void PromptableSegmenter::runDecoder(const float* coords, const float* labels) {
  RCDL_REQUIRE(have_image_, "PromptableSegmenter: call setImage() before prompting");
  // A failed decoder run must not expose the previous prompt's result as this
  // prompt's answer.
  logits_.clear();
  scores_.clear();
  best_pick_ = 0;
  decoder_.setInput(dec_embed_in_, embedding_.data(), embedding_.size() * sizeof(float));
  if (sam2_) {
    for (int k = 0; k < 2; ++k) {
      decoder_.setInput(dec_hr_in_[k], hr_[k].data(), hr_[k].size() * sizeof(float));
    }
  }
  if (prompt_points_ > 2) {
    // Wider prompt tensors: the task's two points in the first slots, the
    // rest the (0,0,-1) pad the prompt encoder treats as nothing.
    prompt_coords_.assign(static_cast<std::size_t>(prompt_points_) * 2, 0.0f);
    prompt_labels_.assign(static_cast<std::size_t>(prompt_points_), -1.0f);
    std::copy_n(coords, 4, prompt_coords_.begin());
    std::copy_n(labels, 2, prompt_labels_.begin());
    decoder_.setInput(dec_coords_in_, prompt_coords_.data(),
                      prompt_coords_.size() * sizeof(float));
    decoder_.setInput(dec_labels_in_, prompt_labels_.data(),
                      prompt_labels_.size() * sizeof(float));
  } else {
    decoder_.setInput(dec_coords_in_, coords, 4 * sizeof(float));
    decoder_.setInput(dec_labels_in_, labels, 2 * sizeof(float));
  }
  if (dec_mask_in_ >= 0) {
    decoder_.setInput(dec_mask_in_, mem_mask_.data(), mem_mask_.size() * sizeof(float));
    const float has = has_mem_ ? 1.0f : 0.0f;
    decoder_.setInput(dec_has_mask_in_, &has, sizeof(float));
  }
  if (dec_orig_size_in_ >= 0) {
    // The wrapper maps coords/orig_im_size*image_size. Prompts here are already
    // in encoder-canvas coordinates, so the identity frame is the canvas itself.
    if (decoder_.inputType(dec_orig_size_in_) == TensorType::Int32) {
      const std::int32_t size[2] = {in_w_, in_h_};
      decoder_.setInput(dec_orig_size_in_, size, sizeof(size));
    } else {
      const float size[2] = {static_cast<float>(in_w_), static_cast<float>(in_h_)};
      decoder_.setInput(dec_orig_size_in_, size, sizeof(size));
    }
  }
  decoder_.infer();

  std::vector<float> s_scratch, m_scratch;
  std::vector<int> s_shape, m_shape;
  const float* scores = outputAsFloat(decoder_, dec_scores_out_, s_scratch, s_shape);
  const float* masks = outputAsFloat(decoder_, dec_masks_out_, m_scratch, m_shape);
  scores_.assign(scores, scores + num_masks_);
  logits_.assign(masks, masks + static_cast<std::size_t>(num_masks_) * mask_w_ * mask_h_);

  best_pick_ = 0;
  if (cfg_.multimask) {
    for (int i = 1; i < num_masks_; ++i) {
      if (scores_[i] > scores_[best_pick_]) best_pick_ = i;
    }
  }
}

PromptMask PromptableSegmenter::box(float x1, float y1, float x2, float y2) {
  float coords[4], labels[2];
  encodeBoxPrompt(x1, y1, x2, y2, lb_, coords, labels);
  runDecoder(coords, labels);
  return best();
}

PromptMask PromptableSegmenter::point(float x, float y, bool positive) {
  float coords[4], labels[2];
  encodePointPrompt(x, y, positive, lb_, coords, labels);
  runDecoder(coords, labels);
  return best();
}

PromptMask PromptableSegmenter::best() const {
  // Only the selected mask is projected. Each projection walks the whole source
  // frame, so building all four to return one costs four times as much CPU as
  // the answer needs — and on a 1080p frame that is not small.
  int pick = 0;
  if (cfg_.multimask) {
    for (int i = 1; i < num_masks_; ++i) {
      if (scores_[i] > scores_[pick]) pick = i;
    }
  }
  const std::size_t plane = static_cast<std::size_t>(mask_w_) * mask_h_;
  return maskFromLogits(logits_.data() + pick * plane, mask_w_, mask_h_, lb_, cfg_.mask_thresh,
                        scores_[pick]);
}

std::vector<PromptMask> PromptableSegmenter::masks() const {
  RCDL_REQUIRE(!logits_.empty(), "PromptableSegmenter::masks: no prompt has been run");
  const std::size_t plane = static_cast<std::size_t>(mask_w_) * mask_h_;
  std::vector<int> order(num_masks_);
  for (int i = 0; i < num_masks_; ++i) order[i] = i;
  if (cfg_.multimask) {
    std::sort(order.begin(), order.end(),
              [this](int a, int b) { return scores_[a] > scores_[b]; });
  }
  std::vector<PromptMask> out;
  out.reserve(order.size());
  for (int i : order) {
    out.push_back(maskFromLogits(logits_.data() + i * plane, mask_w_, mask_h_, lb_,
                                 cfg_.mask_thresh, scores_[i]));
  }
  return out;
}

std::vector<float> PromptableSegmenter::lowResLogits() const {
  RCDL_REQUIRE(!logits_.empty(), "PromptableSegmenter::lowResLogits: no prompt has been run");
  const std::size_t plane = static_cast<std::size_t>(mask_w_) * mask_h_;
  return {logits_.begin() + static_cast<std::ptrdiff_t>(best_pick_) * plane,
          logits_.begin() + static_cast<std::ptrdiff_t>(best_pick_ + 1) * plane};
}

void PromptableSegmenter::setMemoryMask(const float* logits) {
  RCDL_REQUIRE(dec_mask_in_ >= 0,
               "PromptableSegmenter::setMemoryMask: this decoder has no mask_input "
               "(export with --keep-mask-memory)");
  RCDL_REQUIRE(logits != nullptr, "setMemoryMask: null logits");
  setMemoryMask(logits, mem_mask_.size());
}

void PromptableSegmenter::setMemoryMask(const float* logits, std::size_t count) {
  RCDL_REQUIRE(dec_mask_in_ >= 0,
               "PromptableSegmenter::setMemoryMask: this decoder has no mask_input "
               "(export with --keep-mask-memory)");
  RCDL_REQUIRE(logits != nullptr, "setMemoryMask: null logits");
  if (count != mem_mask_.size()) {
    throw Error(-1, "setMemoryMask: expected " + std::to_string(mem_mask_.size()) +
                        " float32 logits, got " + std::to_string(count));
  }
  mem_mask_.assign(logits, logits + count);
  has_mem_ = true;
}

void PromptableSegmenter::clearMemoryMask() { has_mem_ = false; }

}  // namespace rcdl

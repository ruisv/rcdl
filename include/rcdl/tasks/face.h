#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <memory>
#include <vector>

#include "rcdl/preproc/geometry.h"
#include "rcdl/preproc/image.h"

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// RetinaFace — anchor-based ("prior box") face detection with 5 landmarks
// ===========================================================================
//
// Unlike every YOLO head in this repo, RetinaFace is an SSD-family detector: it
// does NOT predict boxes in image coordinates. The graph emits, for each of a
// fixed set of PRIOR boxes laid out over the feature maps, a small *delta*
// against that prior. So the decoder is only half of the story — the other half
// is regenerating the exact same priors the model was trained and exported
// with. Get the prior layout wrong (a step, a min_size, or the nesting order of
// the generation loops) and nothing errors: boxes just land slightly, or wildly,
// off, and the landmarks scatter. generatePriors() therefore mirrors the
// reference generator exactly, and FaceDetector cross-checks its prior count
// against the model's own anchor count before it decodes anything.
//
// THE THREE OUTPUTS, per prior:
//   loc   : [N, 4]   box delta (dcx, dcy, dw, dh)
//   conf  : [N, 2]   class scores, SOFTMAXED IN THE GRAPH — [background, face]
//   landm : [N, 10]  five landmark deltas (dx, dy), same encoding as the centre
//
// DECODE (all in NORMALIZED [0,1] coordinates, then scaled by the model input):
//   cx = p.cx + dcx * var_center * p.w      w = p.w * exp(dw * var_size)
//   cy = p.cy + dcy * var_center * p.h      h = p.h * exp(dh * var_size)
//   lx = p.cx + dx  * var_center * p.w      ly = p.cy + dy  * var_center * p.h
//
// Landmarks use var_center on BOTH axes: they are centre-like offsets, not
// sizes, so the size variance never appears in them. Swapping the two variances
// is the classic RetinaFace porting bug — it shows up as landmarks drifting off
// the face while the box still looks roughly right.
//
// The two variances are part of the training recipe, not free parameters: they
// rescale the regression targets so the network learns comparable magnitudes for
// centre and size. They must match the weights, which is why they live in the
// config with the reference values rather than being derived.
//
// PREPROCESSING NOTE (not this header's job, but it decides whether any of the
// above produces faces): RetinaFace is trained with BGR channel order and BGR
// mean subtraction, so a converted model usually wants a BGR tensor — unlike the
// YOLO exports in this repo, which take RGB. Feeding the wrong order does not
// error and does not scatter the landmarks; it quietly costs the model most of
// its recall, leaving only the easiest face in a frame. Letterbox into the
// Engine input with PixelFormat::BGR888 unless the model card says otherwise.

/// One detected face in ORIGINAL-image pixels (already un-letterboxed), with
/// its five landmarks in the canonical RetinaFace order: left eye, right eye,
/// nose, left mouth corner, right mouth corner. "Left" is the viewer's left,
/// i.e. the subject's right.
struct FaceDetection {
  float x1;     ///< top-left x
  float y1;     ///< top-left y
  float x2;     ///< bottom-right x
  float y2;     ///< bottom-right y
  float score;  ///< face-class probability in [0,1]
  /// 5 landmarks as (x, y) pairs, original-image pixels, clamped to the source
  /// extent like the box is.
  std::vector<std::pair<float, float>> landmarks;
};

/// One prior ("anchor") box in NORMALIZED coordinates: centre and size are each
/// a fraction of the model input, so the same prior set is valid whatever the
/// canvas is scaled to. Sizes come straight from min_sizes / input; centres from
/// the feature-map cell grid.
struct PriorBox {
  float cx;
  float cy;
  float w;
  float h;
};

/// Post-processing parameters for the RetinaFace head.
///
/// The prior-generation fields (`steps`, `min_sizes`, `clip`) plus the input
/// size fully determine the anchor set; the defaults are the reference
/// RetinaFace (mobilenet/resnet backbone) configuration that the public export
/// uses, and produce 4200 priors at 320x320 and 16800 at 640x640.
struct FaceConfig {
  int input_w = 320;  ///< model input width  (letterbox canvas)
  int input_h = 320;  ///< model input height (letterbox canvas)

  float conf_thresh = 0.5f;
  float iou_thresh = 0.4f;
  int max_faces = 100;

  /// Variance the box/landmark regression targets were encoded with.
  /// `var_center` scales centre and landmark offsets, `var_size` the log-size
  /// deltas. These belong to the trained weights — change them only to match a
  /// differently-trained export.
  float var_center = 0.1f;
  float var_size = 0.2f;

  /// Feature-map strides, one per scale, in model-input pixels. The grid for
  /// scale k is ceil(input_h / steps[k]) x ceil(input_w / steps[k]).
  std::vector<int> steps = {8, 16, 32};
  /// Prior side lengths in model-input pixels, per scale. Every entry adds one
  /// prior per cell of that scale, so the anchor count is
  /// Σ_k grid_h(k) * grid_w(k) * min_sizes[k].size().
  std::vector<std::vector<int>> min_sizes = {{16, 32}, {64, 128}, {256, 512}};
  /// Clamp priors into [0,1]. The reference generator leaves them unclamped
  /// (large priors at the border legitimately hang off the canvas), so this is
  /// off by default; it exists because some forks enable it and a mismatch
  /// shifts every border box.
  bool clip = false;

  /// Column of the conf tensor holding the face probability. The exported head
  /// is [background, face], so 1.
  int face_class = 1;
  /// Softmax the conf channels before thresholding. The deployed export already
  /// has the softmax in the graph, so this is off; set it for an export that
  /// emits raw logits.
  bool apply_softmax = false;
};

/// Generate the prior boxes for `cfg`, in the exact order the network's output
/// rows are in.
///
/// The nesting is load-bearing and mirrors the reference implementation:
///
///     for each scale k (in cfg.steps order)
///       for each row i, column j of that scale's grid   (row-major)
///         for each min_size of that scale                (varies FASTEST)
///
/// so prior index = ((scale_base + i * grid_w + j) * n_min_sizes) + m. Any other
/// nesting produces the same COUNT with a permuted layout — which is why the
/// count check in FaceDetector is necessary but not sufficient, and why this
/// order is spelled out rather than left to the reader.
///
/// Throws rcdl::Error when the input size is non-positive, `steps` and
/// `min_sizes` disagree in length, or a step / min_size is not positive.
std::vector<PriorBox> generatePriors(const FaceConfig& cfg);

/// Decode the three RetinaFace output tensors into faces.
///
/// `loc`   / `loc_shape`   : [1,N,4]  or [1,4,N]  box deltas.
/// `conf`  / `conf_shape`  : [1,N,2]  or [1,2,N]  class scores.
/// `landm` / `landm_shape` : [1,N,10] or [1,10,N] landmark deltas.
/// `priors` : generatePriors(cfg) — must hold exactly N entries.
/// `lb`     : letterbox geometry used at preprocess time; boxes AND landmarks
///            are mapped back to original-image pixels via lb.invX/invY and
///            clamped to the source extent.
///
/// Each tensor's axis order is read from its own shape rather than assumed: the
/// channel axis is the one matching that tensor's known channel count (4 / 2 /
/// 10), which is unambiguous because N is in the thousands. Leading unit axes
/// are ignored, so [1,N,C], [N,C] and [1,1,N,C] all decode alike.
///
/// Runs threshold -> NMS -> max_faces truncation. Throws rcdl::Error when a
/// shape cannot be reconciled with the prior count.
std::vector<FaceDetection> decodeFaces(const float* loc, const std::vector<int>& loc_shape,
                                       const float* conf, const std::vector<int>& conf_shape,
                                       const float* landm, const std::vector<int>& landm_shape,
                                       const std::vector<PriorBox>& priors,
                                       const FaceConfig& cfg, const LetterboxInfo& lb);

/// Which Engine output holds which branch of the head, plus the anchor count the
/// model itself declares. Resolved from the output signature, never assumed.
struct FaceHeadLayout {
  int loc_index = -1;    ///< [.., N, 4]
  int conf_index = -1;   ///< [.., N, 2]
  int landm_index = -1;  ///< [.., N, 10]
  int num_priors = 0;    ///< N, as read from the model
  int input_w = 0;       ///< model input width  (from input 0)
  int input_h = 0;       ///< model input height
  std::string describe() const;
};

/// Work out the head layout from the Engine's signature alone.
///
/// The three branches are told apart by their channel count (4 / 2 / 10) — they
/// are distinct and fixed for this head, so no index convention is needed and a
/// re-exported model with a different output ORDER still resolves. All three
/// must report the same N. Throws rcdl::Error describing what it saw when the
/// outputs are not a RetinaFace head, so a mismatched model fails at
/// construction instead of decoding garbage.
FaceHeadLayout resolveFaceHead(const Engine& engine);

/// Engine-bound RetinaFace detector.
///
/// Construction resolves the head (resolveFaceHead), takes the canvas size from
/// the model's own input tensor — overriding `cfg.input_w/h` — and generates the
/// priors once. The prior count is then checked against the model's anchor
/// count: a mismatch means the configured steps / min_sizes are not the ones the
/// model was exported with, so it throws rather than decode boxes that would be
/// subtly and silently wrong.
class FaceDetector {
 public:
  explicit FaceDetector(Engine& engine, FaceConfig cfg = FaceConfig());

  std::vector<FaceDetection> postprocess(const LetterboxInfo& lb) const;

  const FaceConfig& config() const { return cfg_; }
  const FaceHeadLayout& layout() const { return layout_; }
  /// The generated prior set, in output-row order.
  const std::vector<PriorBox>& priors() const { return priors_; }

 private:
  Engine& engine_;
  FaceConfig cfg_;
  FaceHeadLayout layout_;
  std::vector<PriorBox> priors_;
};

// ===========================================================================
// Face alignment — the 5-point similarity transform recognition depends on
// ===========================================================================
//
// An identity embedding is not computed on the detector's box. Every ArcFace-
// style model is trained on a crop in a FIXED canonical pose: the five landmarks
// are mapped onto a template, so the eyes sit on the same pixels for every face
// the network ever sees. Skip that and hand it the bounding box instead and it
// still returns a 512-d vector, still unit length, still comparable — and the
// cosine between two pictures of one person collapses towards the cosine
// between two different people. Nothing in the output says the crop was wrong.
//
// So alignment is part of the task, not a preprocessing nicety, and it is the
// part this header owns. The geometry below is public so a caller can do the
// warp with whatever it already has (cv2, RGA); FaceRecognizer additionally
// does it internally, and that is the path to prefer — the conventions the warp
// has to respect (template, output size, channel order, and whether the model
// wants bytes or floats still scaled 0..255) are all model contract, and a
// caller-side warp is exactly where they get lost without any error.

/// The canonical 5-point template ArcFace-family models are trained on, written
/// as x0,y0..x4,y4 in the order the detector produces: left eye, right eye,
/// nose, left mouth corner, right mouth corner.
///
/// The reference values are for a 112x112 crop; `out_w`/`out_h` scale them, so
/// a 128x128 model gets the same pose at a different size. (`x` is scaled by
/// out_w/112 and `y` by out_h/112 — the template is not square-symmetric, and
/// scaling both axes by one factor would tilt every face on a non-square crop.)
void arcFaceTemplate(float out[10], int out_w = 112, int out_h = 112);

/// Least-squares SIMILARITY transform (rotation + uniform scale + translation)
/// taking `src` five points onto `dst` five points. Writes a row-major 2x3
/// affine matrix: [m0 m1 m2; m3 m4 m5], so x' = m0*x + m1*y + m2.
///
/// Closed form, and worth knowing why no SVD appears: a 2-D similarity is
/// exactly a multiplication by one complex number, so the least-squares fit is
/// c = sum(w_i * conj(z_i)) / sum(|z_i|^2) over the centred points, and the
/// matrix is [[a, -b], [b, a]] with c = a + bi. That formulation cannot produce
/// a REFLECTION, which is the right constraint here — a reflected "alignment"
/// would mirror the face and still look like a plausible fit to five points,
/// and the general Procrustes solution needs an explicit determinant check to
/// avoid it. Degenerate input (all five points coincident) yields the identity
/// scaled to nothing but a translation, rather than a division by zero.
void similarityTransform(const float src[10], const float dst[10], float m[6]);

/// The transform that maps a detection's landmarks onto the ArcFace template at
/// `out_w` x `out_h` — `similarityTransform` against `arcFaceTemplate`.
/// `landmarks` is the flat x0,y0..x4,y4 form of FaceDetection::landmarks.
void faceAlignTransform(const float landmarks[10], int out_w, int out_h, float m[6]);

// ===========================================================================
// Face recognition — the identity embedding itself
// ===========================================================================
//
// One aligned crop in, one unit-length vector out. Two vectors of the same
// person score high on cosine similarity, two of different people score low,
// and that threshold is the whole API. `tracks/reid.h`'s normalizeEmbedding /
// cosineSimilarity are the same primitives and work on these vectors unchanged.
//
// The class reads the model's own input type and feeds it accordingly: a
// quantized build takes the crop as u8 bytes, a float build takes float32
// STILL SCALED 0..255, because the (x-127.5)/127.5 the reference applies is
// folded into the `.rknn`. Handing a float model 0..1 is not an error anywhere
// in the stack — it returns a well-formed unit vector computed from a picture
// 255 times too dark.

/// Post-processing parameters for an identity embedding.
struct FaceRecogConfig {
  /// Channel order the model was trained on. ArcFace/insightface is RGB.
  PixelFormat model_input = PixelFormat::RGB888;
  /// L2-normalise the output, so cosine similarity is a dot product.
  bool normalize = true;
  /// Value used where the aligned crop falls outside the source frame. A face
  /// at the edge of the frame is normal and the template reaches past it.
  std::uint8_t pad = 0;
};

/// Engine-bound identity embedder. Input size comes from the model.
class FaceRecognizer {
 public:
  explicit FaceRecognizer(Engine& engine, FaceRecogConfig cfg = FaceRecogConfig(),
                          int output_index = 0);

  /// Warp `src` onto the ArcFace template through the face's five landmarks
  /// (x0,y0..x4,y4 in SOURCE pixels, the order FaceDetection produces), run the
  /// model, and return the embedding. This is the entry point to prefer.
  /// `src` needs a CPU address. With an fd it is synchronised on every call: for the many
  /// faces of one picture, hold a CpuReads (preproc/image.h) over the loop.
  std::vector<float> embed(const ImageView& src, const float landmarks[10]);

  /// Embed a crop that is ALREADY aligned to the template at the model's input
  /// size — for a caller that did the warp itself, or is replaying stored crops.
  std::vector<float> embedAligned(const ImageView& aligned);

  /// Run the model on the crop an affine transform `m` (source pixels to input
  /// pixels, row-major 2x3) takes from `src`, and return its raw output (a
  /// unit vector when the config normalises). For crops that are not a face
  /// alignment: FaceLiveness's widened boxes.
  std::vector<float> runTransform(const ImageView& src, const float m[6]);

  /// Decode the CURRENT contents of the bound output (i.e. after an infer()).
  std::vector<float> postprocess() const;

  int dim() const noexcept { return dim_; }
  int inputWidth() const noexcept { return in_w_; }
  int inputHeight() const noexcept { return in_h_; }
  /// The affine used by the most recent embed(), row-major 2x3.
  const std::array<float, 6>& lastTransform() const noexcept { return last_m_; }

  const FaceRecogConfig& config() const noexcept { return cfg_; }

 private:
  void feed(const ImageView& src, const float m[6]);

  Engine& engine_;
  FaceRecogConfig cfg_;
  int out_idx_;
  int in_w_ = 0;
  int in_h_ = 0;
  int dim_ = 0;
  bool float_input_ = false;
  std::vector<float> scratch_;      ///< float input staging, when the model wants floats
  std::array<float, 6> last_m_{};
};

/// Flatten FaceDetection::landmarks into the x0,y0..x4,y4 form the two functions
/// above take. Throws rcdl::Error unless there are exactly five of them, because
/// a detector that produced fewer would otherwise align against uninitialised
/// memory.
void faceLandmarkArray(const FaceDetection& face, float out[10]);

// ===========================================================================
// Face liveness (Silent-Face-Anti-Spoofing's MiniFASNet)
// ===========================================================================
//
// Is this a live face or a photo / screen in front of the camera? Each model
// looks at the face's box widened about its centre (2.7 and 4.0 times for the
// two released models), resized to 80 x 80 BGR, and gives the probabilities of
// three classes, class 1 a live face; the models' probabilities are averaged.
// Passive and single-frame: one model alone is weaker, and neither replaces a
// challenge (blink, turn) where it matters.

/// Pixel bounds (inclusive) of a liveness crop: the box (x1, y1)-(x2, y2)
/// widened `scale` times about its centre (at most as far as the frame
/// allows), then moved inside the frame — Silent-Face-Anti-Spoofing's
/// CropImage._get_new_box. Pure.
struct LivenessCrop {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};
LivenessCrop livenessCropBox(int img_w, int img_h, float x1, float y1, float x2, float y2, float scale);

/// The affine (source pixels to input pixels) of resizing the inclusive crop
/// `c` to out_w x out_h, as cv2.resize samples (pixel centres). Pure.
void cropResizeTransform(const LivenessCrop& c, int out_w, int out_h, float m[6]);

struct LivenessConfig {
  float scale_a = 2.7f;  ///< widening for the first model (MiniFASNetV2)
  float scale_b = 4.0f;  ///< for the second (MiniFASNetV1SE)
  int live_class = 1;
};

/// One or two MiniFASNet engines (80 x 80 BGR in, 3 probabilities out).
class FaceLiveness {
 public:
  explicit FaceLiveness(Engine& model_a, Engine* model_b = nullptr, LivenessConfig cfg = {});

  /// Probability that the face in box (x1, y1)-(x2, y2) of `src` is live: the
  /// models' mean.
  float score(const ImageView& src, float x1, float y1, float x2, float y2);

  /// Each model's three probabilities for that box (a, then b if present).
  std::vector<std::vector<float>> probabilities(const ImageView& src, float x1, float y1, float x2, float y2);

  const LivenessConfig& config() const noexcept { return cfg_; }

 private:
  LivenessConfig cfg_;
  FaceRecognizer a_;
  std::unique_ptr<FaceRecognizer> b_;
};

}  // namespace rcdl

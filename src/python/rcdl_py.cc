// nanobind bindings for RCDL.
//
// The data path stays explicit: inputs come in as C-contiguous numpy arrays
// (raw bytes copied into the NPU input buffer), outputs go out as float32
// numpy arrays (dequantized) or raw bytes + dtype. The pure-python `rcdl`
// wrapper (python/rcdl/__init__.py) adds the numpy conveniences on top.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "rcdl/backend/engine.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/core/dma_buf.h"
#include "rcdl/core/status.h"
#include "rcdl/llm/grammar.h"
#include "rcdl/llm/model.h"
#include "rcdl/llm/sampler.h"
#include "rcdl/llm/vision.h"
#include "rcdl/media/jpeg_codec.h"
#include "rcdl/media/media_io.h"
#include "rcdl/media/video_codec.h"
#include "rcdl/media/video_frame.h"
#include "rcdl/pipeline/async_video_detection_pipeline.h"
#include "rcdl/pipeline/detection_pipeline.h"
#include "rcdl/pipeline/tracking_pipeline.h"
#include "rcdl/preproc/image.h"
#include "rcdl/preproc/letterbox.h"
#include "rcdl/preproc/rga.h"
#include "rcdl/tasks/classification.h"
#include "rcdl/tasks/depth.h"
#include "rcdl/tasks/detection.h"
#include "rcdl/tasks/embedding.h"
#include "rcdl/tasks/face.h"
#include "rcdl/tasks/features.h"
#include "rcdl/tasks/optical_flow.h"
#include "rcdl/tasks/promptable_seg.h"
#include "rcdl/tasks/superres.h"
#include "rcdl/tasks/wholebody.h"
#include "rcdl/tasks/instance_seg.h"
#include "rcdl/tasks/box_score.h"
#include "rcdl/tasks/detr.h"
#include "rcdl/tasks/obb.h"
#include "rcdl/tasks/rtmo.h"
#include "rcdl/tasks/stereo.h"
#include "rcdl/tasks/video_tracker.h"
#include "rcdl/tasks/open_vocab.h"
#include "rcdl/tasks/panoptic_drive.h"
#include "rcdl/tasks/ocr.h"
#include "rcdl/tasks/pose.h"
#include "rcdl/tasks/segmentation.h"
#include "rcdl/preproc/fbank.h"
#include "rcdl/preproc/istft.h"
#include "rcdl/tasks/asr.h"
#include "rcdl/tasks/speaker.h"
#include "rcdl/tasks/audio_tag.h"
#include "rcdl/tasks/command.h"
#include "rcdl/tasks/kws.h"
#include "rcdl/tasks/kokoro.h"
#include "rcdl/tasks/tts.h"
#include "rcdl/tasks/vad.h"
#include "rcdl/tasks/vocoder.h"
#include "rcdl/tracks/byte_tracker.h"
#include "rcdl/tracks/counting.h"
#include "rcdl/tracks/overlay.h"
#include "rcdl/tracks/reid.h"
#include "rcdl/tracks/track_history.h"
#include "rcdl/version.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Contig = nb::ndarray<nb::numpy, nb::c_contig, nb::device::cpu>;

void setInputFromArray(rcdl::Engine& e, int i, const Contig& arr) {
  std::size_t bytes = arr.itemsize();
  for (std::size_t d = 0; d < arr.ndim(); ++d) bytes *= arr.shape(d);
  e.setInput(i, arr.data(), bytes);
}

nb::ndarray<nb::numpy, float> outputFloat(const rcdl::Engine& e, int i) {
  const auto& a = e.outputAttr(i);
  std::vector<std::size_t> shape(a.dims, a.dims + a.n_dims);
  if (shape.empty()) shape.push_back(a.n_elems);
  float* buf = new float[a.n_elems];
  e.outputAsFloat(i, buf, a.n_elems);
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  return nb::ndarray<nb::numpy, float>(buf, shape.size(), shape.data(), owner);
}


// --- M1: preproc + detection helpers -----------------------------------------

using LbTuple = std::tuple<float, float, float, int, int, int, int>;

rcdl::LetterboxInfo lbFromTuple(const LbTuple& t) {
  rcdl::LetterboxInfo lb;
  lb.scale = std::get<0>(t);
  lb.padX = std::get<1>(t);
  lb.padY = std::get<2>(t);
  lb.srcW = std::get<3>(t);
  lb.srcH = std::get<4>(t);
  lb.dstW = std::get<5>(t);
  lb.dstH = std::get<6>(t);
  return lb;
}

LbTuple lbToTuple(const rcdl::LetterboxInfo& lb) {
  return LbTuple(lb.scale, lb.padX, lb.padY, lb.srcW, lb.srcH, lb.dstW, lb.dstH);
}

// Names of formats, codecs and rate-control modes are taken in any case: C++ and
// MediaReader.info spell them "H264", "BGR888".
std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

rcdl::PixelFormat formatFromName(const std::string& name) {
  const std::string n = lower(name);
  if (n == "rgb888") return rcdl::PixelFormat::RGB888;
  if (n == "bgr888") return rcdl::PixelFormat::BGR888;
  if (n == "rgba8888") return rcdl::PixelFormat::RGBA8888;
  if (n == "bgra8888") return rcdl::PixelFormat::BGRA8888;
  if (n == "gray8") return rcdl::PixelFormat::GRAY8;
  if (n == "nv12") return rcdl::PixelFormat::NV12;
  if (n == "nv21") return rcdl::PixelFormat::NV21;
  if (n == "yuv420p") return rcdl::PixelFormat::YUV420P;
  throw std::invalid_argument("unknown pixel format: " + name);
}

// dma-heap names as /dev/dma_heap/ spells them.
rcdl::DmaBuf::Heap heapFromName(const std::string& n) {
  if (n == "system") return rcdl::DmaBuf::Heap::System;
  if (n == "system-uncached") return rcdl::DmaBuf::Heap::SystemUncached;
  if (n == "cma") return rcdl::DmaBuf::Heap::Cma;
  if (n == "cma-uncached") return rcdl::DmaBuf::Heap::CmaUncached;
  if (n == "system-dma32") return rcdl::DmaBuf::Heap::SystemDma32;
  if (n == "system-uncached-dma32") return rcdl::DmaBuf::Heap::SystemUncachedDma32;
  throw std::invalid_argument("unknown dma-heap: " + n +
                              " (system, system-uncached, cma, cma-uncached, system-dma32, "
                              "system-uncached-dma32)");
}

// An (r, g, b) or (r, g, b, a) colour as im2d's 0xAABBGGRR.
std::uint32_t abgrFrom(nb::handle colour) {
  nb::sequence seq = nb::cast<nb::sequence>(colour);
  const std::size_t n = nb::len(seq);
  if (n != 3 && n != 4) throw std::invalid_argument("colour must be (r, g, b) or (r, g, b, a)");
  auto ch = [&](std::size_t i) {
    const int v = nb::cast<int>(seq[i]);
    if (v < 0 || v > 255) throw std::invalid_argument("colour channels are 0..255");
    return static_cast<std::uint32_t>(v);
  };
  const std::uint32_t a = n == 4 ? ch(3) : 255u;
  return (a << 24) | (ch(2) << 16) | (ch(1) << 8) | ch(0);
}

// Boxes as a sequence of (x1, y1, x2, y2), colours as one (r, g, b) for all or
// one per box, into the RectSpecs rgaDrawRects() takes.
std::vector<rcdl::RectSpec> rectsFrom(nb::handle boxes, nb::handle colour, int thickness) {
  std::vector<rcdl::RectSpec> out;
  nb::sequence bseq = nb::cast<nb::sequence>(boxes);
  const std::size_t n = nb::len(bseq);
  out.reserve(n);
  std::vector<std::uint32_t> colours;
  bool per_box = false;
  if (n > 0 && nb::isinstance<nb::sequence>(colour) && nb::len(nb::cast<nb::sequence>(colour)) > 0 &&
      nb::isinstance<nb::sequence>(nb::cast<nb::sequence>(colour)[0])) {
    per_box = true;
    nb::sequence cseq = nb::cast<nb::sequence>(colour);
    if (nb::len(cseq) != n) throw std::invalid_argument("one colour per box, or one for all");
    for (std::size_t i = 0; i < n; ++i) colours.push_back(abgrFrom(cseq[i]));
  }
  const std::uint32_t one = per_box ? 0u : abgrFrom(colour);
  for (std::size_t i = 0; i < n; ++i) {
    nb::sequence b = nb::cast<nb::sequence>(bseq[i]);
    if (nb::len(b) < 4) throw std::invalid_argument("each box is (x1, y1, x2, y2)");
    const int x1 = static_cast<int>(std::floor(nb::cast<double>(b[0])));
    const int y1 = static_cast<int>(std::floor(nb::cast<double>(b[1])));
    const int x2 = static_cast<int>(std::ceil(nb::cast<double>(b[2])));
    const int y2 = static_cast<int>(std::ceil(nb::cast<double>(b[3])));
    rcdl::RectSpec r;
    r.x = x1;
    r.y = y1;
    r.w = x2 - x1;
    r.h = y2 - y1;
    r.abgr = per_box ? colours[i] : one;
    r.thickness = thickness;
    out.push_back(r);
  }
  return out;
}

rcdl::TrackAnchor anchorFrom(const std::string& name) {
  if (name == "center") return rcdl::TrackAnchor::kCenter;
  if (name == "bottom_center") return rcdl::TrackAnchor::kBottomCenter;
  throw std::invalid_argument("anchor: \"bottom_center\" or \"center\", not \"" + name + "\"");
}
rcdl::CountingConfig countingConfig(const std::string& anchor, float margin, double forget_after_s) {
  rcdl::CountingConfig c;
  c.anchor = anchorFrom(anchor);
  c.margin = margin;
  c.forget_after_s = forget_after_s;
  return c;
}
rcdl::PointF pointFrom(const std::pair<float, float>& p) { return {p.first, p.second}; }
const char* zoneEventName(rcdl::ZoneEventType t) noexcept {
  switch (t) {
    case rcdl::ZoneEventType::kEntered: return "entered";
    case rcdl::ZoneEventType::kLeft: return "left";
    case rcdl::ZoneEventType::kAppeared: return "appeared";
    case rcdl::ZoneEventType::kVanished: return "vanished";
  }
  return "";
}

// The Python API names formats and codecs with the lower-case tokens
// formatFromName()/codecFromName() accept, so a value read off an object can be
// passed straight back in (`rcdl.letterbox(x, ..., src_fmt=frame.format)`).
// The C++ formatName()/codecName() spellings are for human-readable messages.
const char* pyFormatName(rcdl::PixelFormat f) noexcept {
  switch (f) {
    case rcdl::PixelFormat::RGB888: return "rgb888";
    case rcdl::PixelFormat::BGR888: return "bgr888";
    case rcdl::PixelFormat::RGBA8888: return "rgba8888";
    case rcdl::PixelFormat::BGRA8888: return "bgra8888";
    case rcdl::PixelFormat::GRAY8: return "gray8";
    case rcdl::PixelFormat::NV12: return "nv12";
    case rcdl::PixelFormat::NV21: return "nv21";
    case rcdl::PixelFormat::YUV420P: return "yuv420p";
    case rcdl::PixelFormat::Unknown: break;
  }
  return "unknown";
}

const char* pyCodecName(rcdl::VideoCodec c) noexcept {
  switch (c) {
    case rcdl::VideoCodec::H264: return "h264";
    case rcdl::VideoCodec::H265: return "h265";
    case rcdl::VideoCodec::VP8: return "vp8";
    case rcdl::VideoCodec::VP9: return "vp9";
    case rcdl::VideoCodec::AV1: return "av1";
    case rcdl::VideoCodec::MJPEG: return "mjpeg";
  }
  return "unknown";
}

rcdl::PreprocBackend backendFromName(const std::string& n) {
  if (n == "auto") return rcdl::PreprocBackend::Auto;
  if (n == "rga") return rcdl::PreprocBackend::Rga;
  if (n == "cpu") return rcdl::PreprocBackend::Cpu;
  throw std::invalid_argument("unknown preproc backend: " + n);
}

// The Python layer spells the YUV side as two keyword arguments: `studio_range`
// (True: studio swing, False: full range, None: what the frame says, studio swing
// when it says nothing; or what VideoFrame.yuv_range gives: "studio", "full", "auto") and `matrix`
// ("bt601", "bt709", or "auto": the frame's).
using StudioRange = std::optional<std::variant<bool, std::string>>;

rcdl::YuvColorSpace yuvFromArgs(const StudioRange& studio_range, const std::string& matrix) {
  rcdl::YuvColorSpace c;
  if (studio_range) {
    if (const bool* b = std::get_if<bool>(&*studio_range)) {
      c.range = *b ? rcdl::YuvRange::kStudioToFull : rcdl::YuvRange::kAsIs;
    } else {
      const std::string& n = std::get<std::string>(*studio_range);
      if (n == "studio") c.range = rcdl::YuvRange::kStudioToFull;
      else if (n == "full") c.range = rcdl::YuvRange::kAsIs;
      else if (n != "auto")
        throw std::invalid_argument("unknown studio_range: " + n + " (expected True, False, None, studio, full or auto)");
    }
  }
  if (matrix == "bt601") c.matrix = rcdl::YuvMatrix::kBt601;
  else if (matrix == "bt709") c.matrix = rcdl::YuvMatrix::kBt709;
  else if (matrix != "auto") throw std::invalid_argument("unknown YUV matrix: " + matrix + " (expected bt601, bt709 or auto)");
  return c;
}

// `Contig` is dtype-AGNOSTIC (nanobind only constrains contiguity and device),
// so every raw reinterpret below has to check the dtype itself. Without this a
// float64 array — numpy's default for a Python list of numbers — is silently
// read as float32 and produces nonsense, and a float16 array reads twice past
// the end of the buffer.
const float* floatData(const Contig& a, const char* what) {
  if (a.dtype() != nb::dtype<float>()) {
    throw std::invalid_argument(std::string(what) + ": expected a float32 array");
  }
  return static_cast<const float*>(a.data());
}

std::size_t elemCount(const Contig& a) {
  std::size_t n = 1;
  for (std::size_t d = 0; d < a.ndim(); ++d) n *= a.shape(d);
  return n;
}

// A uint8 numpy array viewed as an image. Planar YUV arrives flat (or as an
// (H*3/2, W) array); packed formats arrive as (H, W, C) — either way the array
// is only a byte container, so the caller states width/height/format.
rcdl::ImageView viewFromArray(const Contig& a, int width, int height,
                              const std::string& fmt, int wstride, int hstride) {
  const rcdl::PixelFormat f = formatFromName(fmt);
  if (a.dtype() != nb::dtype<std::uint8_t>()) {
    throw std::invalid_argument("image arrays must be uint8");
  }
  rcdl::ImageView v = rcdl::hostView(const_cast<void*>(a.data()), width, height, f,
                                     wstride, hstride);
  std::size_t bytes = a.itemsize();
  for (std::size_t d = 0; d < a.ndim(); ++d) bytes *= a.shape(d);
  if (bytes < v.bytes()) {
    throw std::invalid_argument("array holds " + std::to_string(bytes) + " bytes but " +
                                v.describe() + " needs " + std::to_string(v.bytes()));
  }
  v.size = bytes;
  return v;
}
// ... and what its YUV is (studio_range= / matrix=, as for a frame's letterbox): an array says
// nothing of itself, and kAuto takes it as studio-swing BT.601.
rcdl::ImageView viewFromArray(const Contig& a, int width, int height, const std::string& fmt, int wstride,
                              int hstride, const rcdl::YuvColorSpace& yuv) {
  rcdl::ImageView v = viewFromArray(a, width, height, fmt, wstride, hstride);
  v.yuv_range = yuv.range;
  v.yuv_matrix = yuv.matrix;
  return v;
}

rcdl::VideoCodec codecFromName(const std::string& name) {
  const std::string n = lower(name);
  if (n == "h264") return rcdl::VideoCodec::H264;
  if (n == "h265" || n == "hevc") return rcdl::VideoCodec::H265;
  if (n == "vp8") return rcdl::VideoCodec::VP8;
  if (n == "vp9") return rcdl::VideoCodec::VP9;
  if (n == "av1") return rcdl::VideoCodec::AV1;
  if (n == "mjpeg" || n == "jpeg") return rcdl::VideoCodec::MJPEG;
  throw std::invalid_argument("unknown video codec: " + name);
}

rcdl::RcMode rcFromName(const std::string& name) {
  const std::string n = lower(name);
  if (n == "cbr") return rcdl::RcMode::Cbr;
  if (n == "vbr") return rcdl::RcMode::Vbr;
  if (n == "fixqp") return rcdl::RcMode::FixQp;
  if (n == "avbr") return rcdl::RcMode::AvBr;
  throw std::invalid_argument("unknown rate-control mode: " + name);
}

// receive() shapes: None when nothing is ready, so a caller can poll in a loop.
template <typename Dec>
std::unique_ptr<rcdl::VideoFrame> receiveFrame(Dec& d, int timeout_ms) {
  auto f = std::make_unique<rcdl::VideoFrame>();
  bool got;
  {
    nb::gil_scoped_release nogil;
    got = d.receive(*f, timeout_ms);
  }
  return got ? std::move(f) : nullptr;
}

template <typename Enc>
nb::object receivePacket(Enc& e, int timeout_ms) {
  std::vector<std::uint8_t> out;
  bool got;
  {
    nb::gil_scoped_release nogil;
    got = e.receive(out, timeout_ms);
  }
  if (!got) return nb::none();
  return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size());
}

// Every Engine-bound head takes "an Engine", and Python spells that two ways:
// the compiled `rcdl_py.Engine`, and the `rcdl.Engine` wrapper that holds one in
// `_e`. Accept both. The alternative is that `rcdl.Segmenter(engine)` — the
// obvious thing to write once `rcdl.Engine` exists — fails with an
// argument-type error mentioning neither the wrapper nor `_e`.
//
// Lifetime: every constructor below also carries nb::keep_alive<1, 2>, which
// pins whichever OBJECT was passed. When that is the wrapper, the wrapper owns
// `_e`, so the C++ Engine this reference points at outlives the head either way.
rcdl::Engine& engineFrom(nb::handle engine) {
  if (nb::hasattr(engine, "_e")) return nb::cast<rcdl::Engine&>(engine.attr("_e"));
  return nb::cast<rcdl::Engine&>(engine);
}

// --- M4: task-head helpers ----------------------------------------------------

// An array's shape as the decoders want it. The task decoders take the tensor
// shape as a vector<int> and resolve the layout themselves, so passing the
// numpy shape through means a [1,1000] and a [1,1,1,1000] classifier head are
// both understood — and a tensor that is not a score vector at all is rejected
// there instead of being flattened into nonsense.
std::vector<int> shapeOf(const Contig& a) {
  std::vector<int> s;
  s.reserve(a.ndim());
  for (std::size_t d = 0; d < a.ndim(); ++d) s.push_back(static_cast<int>(a.shape(d)));
  return s;
}

const std::int32_t* int32Data(const Contig& a, const char* what) {
  if (a.dtype() != nb::dtype<std::int32_t>()) {
    throw std::invalid_argument(std::string(what) + ": expected an int32 array");
  }
  return static_cast<const std::int32_t*>(a.data());
}

// Move a std::vector into a numpy array that owns it (freed by a capsule when
// the array is collected): no copy of the payload. The speech bindings return
// their PCM, features and embeddings this way.
template <typename T>
nb::ndarray<nb::numpy, T> toNumpy(std::vector<T> vec, std::initializer_list<std::size_t> shape) {
  auto* held = new std::vector<T>(std::move(vec));
  nb::capsule owner(held, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  std::vector<std::size_t> dims(shape);
  return nb::ndarray<nb::numpy, T>(held->data(), dims.size(), dims.data(), owner);
}

// Masks, label maps and depth maps go out as numpy arrays of the map's own
// shape, never as flat buffers: a (h*w,) vector plus a width the caller has to
// remember is exactly how a mask ends up transposed. Always a COPY — the C++
// object stays the owner of its storage and may be a temporary.
template <typename T>
nb::ndarray<nb::numpy, T> ownedArray(const T* src, std::vector<std::size_t> shape) {
  std::size_t n = 1;
  for (std::size_t s : shape) n *= s;
  T* buf = new T[n > 0 ? n : 1];
  if (n > 0 && src != nullptr) std::memcpy(buf, src, n * sizeof(T));
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(buf, shape.size(), shape.data(), owner);
}

// Shape a decoder's output vector into (h, w[, c]), falling back to an empty
// array when the vector does not hold the whole map (masks are optional, and
// `compute_masks=False` leaves the geometry set but the buffer empty).
template <typename T>
nb::ndarray<nb::numpy, T> shapedArray(const std::vector<T>& v, std::vector<std::size_t> shape) {
  std::size_t n = 1;
  for (std::size_t s : shape) n *= s;
  if (n != v.size()) return ownedArray<T>(nullptr, {0, 0});
  return ownedArray<T>(v.data(), std::move(shape));
}

rcdl::SegScore segScoreFromName(const std::string& n) {
  if (n == "none") return rcdl::SegScore::kNone;
  if (n == "softmax") return rcdl::SegScore::kSoftmax;
  if (n == "max") return rcdl::SegScore::kMax;
  throw std::invalid_argument("unknown segmentation score mode: " + n);
}

// A 2-D int32 label array as a SegMask, so seg_colorize()/seg_resize() work on
// a plain numpy map and not only on what decode_seg() returned.
rcdl::SegMask segMaskFromArray(const Contig& labels) {
  if (labels.ndim() != 2) {
    throw std::invalid_argument("expected an (h, w) int32 label array");
  }
  const std::int32_t* p = int32Data(labels, "label map");
  rcdl::SegMask m;
  m.height = static_cast<int>(labels.shape(0));
  m.width = static_cast<int>(labels.shape(1));
  m.labels.assign(p, p + elemCount(labels));
  std::int32_t hi = -1;
  for (std::int32_t v : m.labels) hi = std::max(hi, v);
  m.num_classes = hi + 1;
  return m;
}

// The same for a float32 depth map.
rcdl::DepthMap depthMapFromArray(const Contig& data) {
  if (data.ndim() != 2) {
    throw std::invalid_argument("expected an (h, w) float32 depth array");
  }
  const float* p = floatData(data, "depth map");
  rcdl::DepthMap m;
  m.height = static_cast<int>(data.shape(0));
  m.width = static_cast<int>(data.shape(1));
  m.data.assign(p, p + elemCount(data));
  if (!m.data.empty()) {
    m.vmin = *std::min_element(m.data.begin(), m.data.end());
    m.vmax = *std::max_element(m.data.begin(), m.data.end());
  }
  return m;
}

// --- M4b: pose / OBB / OCR / face helpers -------------------------------------

rcdl::KeypointDecode kptDecodeFromName(const std::string& n) {
  if (n == "model_pixels") return rcdl::KeypointDecode::kModelPixels;
  if (n == "cell_relative") return rcdl::KeypointDecode::kCellRelative;
  if (n == "cell_relative_whole") return rcdl::KeypointDecode::kCellRelativeWhole;
  throw std::invalid_argument("unknown keypoint decode: " + n);
}

const char* pyKptDecodeName(rcdl::KeypointDecode d) noexcept {
  if (d == rcdl::KeypointDecode::kCellRelative) return "cell_relative";
  if (d == rcdl::KeypointDecode::kCellRelativeWhole) return "cell_relative_whole";
  return "model_pixels";
}

// A rotated box as the 5-tuple Python spells it, so `rotated_iou((cx, cy, w, h,
// a), ...)` works without constructing a RotatedBox first — the same courtesy
// nms() extends by taking an (N, 6) array instead of a list of Detections.
using RrTuple = std::tuple<float, float, float, float, float>;

rcdl::RotatedBox rrFromTuple(const RrTuple& t) {
  rcdl::RotatedBox r;
  r.cx = std::get<0>(t);
  r.cy = std::get<1>(t);
  r.w = std::get<2>(t);
  r.h = std::get<3>(t);
  r.angle = std::get<4>(t);
  return r;
}

// The per-scale buffers of a multi-branch head, checked the way
// decode_yolo_ltrb checks them: the decoder indexes with the CALLER's grid,
// class and reg_max numbers, and nothing in numpy ties those to the arrays'
// real sizes, so an inconsistent call would read far out of bounds.
void requireSameLength(std::size_t n, std::size_t want, const char* what) {
  if (n != want) throw std::invalid_argument(what);
}

void requireElems(const Contig& a, std::size_t need, const char* what, std::size_t scale) {
  if (elemCount(a) < need) {
    throw std::invalid_argument(std::string(what) + ": scale " + std::to_string(scale) +
                                " needs " + std::to_string(need) + " elements, got " +
                                std::to_string(elemCount(a)));
  }
}

// A probability / logit map as (H, W). Unit axes are dropped first, so the
// [1,1,H,W] of an NCHW export and the [1,H,W,1] of an NHWC one both resolve —
// the same reconciliation TextDetector does from the tensor's own attr.
std::pair<int, int> mapHW(const Contig& a, const char* what) {
  std::vector<int> dims;
  for (std::size_t d = 0; d < a.ndim(); ++d) {
    const int v = static_cast<int>(a.shape(d));
    if (v != 1) dims.push_back(v);
  }
  if (dims.size() != 2) {
    throw std::invalid_argument(std::string(what) +
                                ": expected an (h, w) map (unit axes are ignored)");
  }
  return {dims[0], dims[1]};
}

// 5 landmarks as (5, 2) or a flat (10,) float32 array — the order the detector
// produces: left eye, right eye, nose, left mouth corner, right mouth corner.
void quadOrFive(const Contig& a, float out[10], const char* what) {
  if (elemCount(a) != 10) {
    throw std::invalid_argument(std::string(what) +
                                ": expected 5 points — a (5, 2) or (10,) float32 array");
  }
  const float* p = floatData(a, what);
  std::copy(p, p + 10, out);
}

// 4 corners as (4, 2) or a flat (8,) float32 array — TL, TR, BR, BL.
void quadFromArray(const Contig& a, float out[8], const char* what) {
  if (elemCount(a) != 8) {
    throw std::invalid_argument(std::string(what) +
                                ": expected 4 corners — a (4, 2) or (8,) float32 array");
  }
  const float* p = floatData(a, what);
  std::copy(p, p + 8, out);
}

// Prior boxes go out as an (N, 4) array of normalized (cx, cy, w, h) rather than
// N little objects: the whole point of a prior set is that it is compared,
// counted and plotted as a block, and 16800 bound instances is not that.
nb::ndarray<nb::numpy, float> priorsArray(const std::vector<rcdl::PriorBox>& priors) {
  std::vector<float> flat;
  flat.reserve(priors.size() * 4);
  for (const rcdl::PriorBox& p : priors) {
    flat.push_back(p.cx);
    flat.push_back(p.cy);
    flat.push_back(p.w);
    flat.push_back(p.h);
  }
  return ownedArray<float>(flat.data(), {priors.size(), 4});
}

/// Narrowest destination rectangle worth asking RGA for, measured on RK3588.
///
/// Both line-crop heads below scale into a NARROW left sub-view of a host
/// buffer, and librga's own `imcheck` passes rectangles the hardware then
/// refuses: a 320x48 recogniser input holding an 11-px-wide crop is accepted by
/// the check and fails at SUBMIT ("Failed to call RockChipRga interface"),
/// costing an ioctl and a page of driver log per crop before the CPU fallback
/// produces the right answer anyway. Measured on this board, a destination
/// rectangle 32, 48, 64 or 80 px wide fails and 96 px works, so anything below
/// that goes straight to the CPU — which for a crop this small is where it
/// belongs regardless. rgaCanHandle() cannot express this yet; see docs/RGA.md.
constexpr int kRgaMinBlitWidth = 96;

/// The Engine-bound text recogniser, which cannot be a BoundTask.
///
/// The deployed PP-OCR recognition export is a FLOAT model — [1,48,320,3] f32
/// in, [1,40,6625] f16 out — so there is no uint8 input tensor for RGA to write
/// into and the zero-copy chain the other heads use does not apply. This is the
/// host path instead: resize the line crop into a packed uint8 scratch buffer
/// (RGA imports the mapping when it will take it, CPU otherwise), convert that
/// into the encoding the model's input actually takes, and hand it over with
/// Engine::setInput. A quantized rec export takes the bytes unchanged; a float
/// one gets `pixel * scale + shift`, because the mean/std a quantized export
/// carries inside its graph is not there to be folded into.
///
/// It also does NOT letterbox: a CRNN line crop is already the region of
/// interest, and centring it between two bars would spend most of the sequence
/// axis on background. What it does instead is PP-OCR's own fit — scale to the
/// input's HEIGHT, cap the width there, anchor left and pad the remainder, the
/// same ocrLineFitWidth() rule the direction head uses. For any crop WIDER than
/// the input's aspect ratio the cap makes that identical to a plain resize,
/// which is why this code stretched for as long as it did without anyone
/// noticing; on short crops it is measurably better and the header explains by
/// how much. `fit="stretch"` keeps the old behaviour.

// A vocabulary's token bytes for grammars (LlmTokenTable), shared by every constraint.
struct LlmTokenTable {
  std::shared_ptr<const std::vector<std::string>> text;
};

struct BoundRecognizer {
  rcdl::Engine* engine;
  int in_w = 0;
  int in_h = 0;
  rcdl::PixelFormat in_fmt;
  bool float_input = false;
  float scale = 1.0f / 255.0f;
  float shift = 0.0f;
  /// How the crop is fitted into the model's input; see the constructor.
  enum class Fit { kStretch, kLetterbox, kPad } fit_mode = Fit::kStretch;
  std::uint8_t pad = 0;
  int last_fit_w = 0;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  std::vector<std::uint8_t> host;   ///< packed WxHxC scratch, reused per call
  std::vector<float> floats;        ///< float conversion of `host`, when needed
  rcdl::TextRecognizer task;

  template <typename Dict>
  BoundRecognizer(rcdl::Engine& e, const std::string& model_input, const std::string& fit,
                  float in_scale, float in_shift, const std::string& backend_name, Dict&& dict,
                  const rcdl::OcrRecConfig& cfg, int output_index)
      : engine(&e),
        in_fmt(formatFromName(model_input)),
        scale(in_scale),
        shift(in_shift),
        fit_mode(fit == "stretch"   ? Fit::kStretch
                 : fit == "letterbox" ? Fit::kLetterbox
                 : fit == "pad"       ? Fit::kPad
                                      : Fit::kStretch),
        backend(backendFromName(backend_name)),
        task(e, std::forward<Dict>(dict), cfg, output_index) {
    if (fit != "stretch" && fit != "letterbox" && fit != "pad") {
      throw std::invalid_argument("unknown fit mode: " + fit);
    }
    const rcdl::TensorInfo& a = e.inputAttr(0);
    if (a.n_dims != 4u || a.fmt != rcdl::TensorFormat::NHWC) {
      throw std::invalid_argument("TextRecognizer: input 0 is not a 4-D NHWC image tensor");
    }
    in_h = static_cast<int>(a.dims[1]);
    in_w = static_cast<int>(a.dims[2]);
    const std::size_t bytes = rcdl::imageBytes(in_fmt, in_w, in_h);
    const std::size_t channels = static_cast<std::size_t>(a.dims[3]);
    if (in_w <= 0 || in_h <= 0 ||
        bytes != static_cast<std::size_t>(in_w) * static_cast<std::size_t>(in_h) * channels) {
      throw std::invalid_argument("TextRecognizer: input 0 has " + std::to_string(channels) +
                                  " channels, which " + std::string(pyFormatName(in_fmt)) +
                                  " does not carry");
    }
    const rcdl::TensorType t = e.inputType(0);
    if (t == rcdl::TensorType::Float32) {
      float_input = true;
      floats.resize(bytes);
    } else if (t != rcdl::TensorType::Uint8) {
      throw std::invalid_argument("TextRecognizer: input 0 takes " +
                                  std::string(rcdl::dtypeName(t)) +
                                  "; only u8 and f32 image inputs are supported");
    }
    host.resize(bytes);
  }

  /// Preproc + infer. Call with the GIL released: this is all hardware bar the
  /// float conversion.
  void run(const rcdl::ImageView& src) {
    rcdl::ImageView dst = rcdl::hostView(host.data(), in_w, in_h, in_fmt);
    dst.size = host.size();
    last_fit_w = in_w;
    if (fit_mode == Fit::kLetterbox) {
      rcdl::letterbox(dst, src, pad, backend, rcdl::YuvColorSpace(), &last_backend);
    } else {
      if (fit_mode == Fit::kPad) {
        // PP-OCR's own rule, shared with the direction head: scale to the input's
        // HEIGHT, cap the width there, anchor left and pad the remainder. Only a
        // crop wider than the input's aspect ratio is squeezed, and for those
        // this is exactly what kStretch does — which is why a page of long lines
        // cannot tell the two apart and a short crop can. Pad first, then resize
        // into the left sub-view: both are host writes on a buffer no hardware
        // owns (see BoundAngleClassifier for why that matters).
        last_fit_w = rcdl::ocrLineFitWidth(src.width, src.height, in_w, in_h);
        if (last_fit_w < in_w) {
          std::fill(host.begin(), host.end(), pad);
          dst.width = last_fit_w;  // left sub-view; the row stride stays in_w
          dst.wstride = in_w;
        }
      }
      const rcdl::PreprocBackend b =
          dst.width < kRgaMinBlitWidth ? rcdl::PreprocBackend::Cpu : backend;
      rcdl::resize(dst, src, b, rcdl::YuvColorSpace(), &last_backend);
    }
    if (float_input) {
      for (std::size_t i = 0; i < host.size(); ++i) {
        floats[i] = static_cast<float>(host[i]) * scale + shift;
      }
      engine->setInput(0, floats.data(), floats.size() * sizeof(float));
    } else {
      engine->setInput(0, host.data(), host.size());
    }
    engine->infer();
  }
};

/// The Engine-bound direction classifier, which cannot be a plain BoundTask
/// because its input is not a letterbox.
///
/// PP-OCR fits a line crop to the model's HEIGHT, caps the width, anchors it at
/// the top-left and pads the rest — see ocrLineFitWidth() for what feeding it a
/// centred letterbox instead costs (16/16 orientations right becomes 9/16). The
/// resize therefore goes into a LEFT SUB-VIEW of a host scratch buffer, whose
/// remainder is set to the pad value, and the result is handed over with
/// setInput. A host buffer rather than the NPU's tensor because the padding is a
/// CPU write, and a CPU write into a buffer RGA is also writing is exactly the
/// race docs/RGA.md 3.1 is about.
struct BoundAngleClassifier {
  rcdl::Engine* engine;
  int in_w = 0;
  int in_h = 0;
  rcdl::PixelFormat in_fmt;
  std::uint8_t pad;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  int last_fit_w = 0;
  std::vector<std::uint8_t> host;  ///< packed WxHxC scratch, reused per call
  rcdl::TextAngleClassifier task;

  BoundAngleClassifier(rcdl::Engine& e, const std::string& model_input, std::uint8_t pad_value,
                       const std::string& backend_name, float thresh, int output_index)
      : engine(&e),
        in_fmt(formatFromName(model_input)),
        pad(pad_value),
        backend(backendFromName(backend_name)),
        task(e, thresh, output_index) {
    const rcdl::TensorInfo& a = e.inputAttr(0);
    if (a.n_dims != 4u || a.fmt != rcdl::TensorFormat::NHWC) {
      throw std::invalid_argument("TextAngleClassifier: input 0 is not a 4-D NHWC image tensor");
    }
    in_h = static_cast<int>(a.dims[1]);
    in_w = static_cast<int>(a.dims[2]);
    const std::size_t bytes = rcdl::imageBytes(in_fmt, in_w, in_h);
    const std::size_t channels = static_cast<std::size_t>(a.dims[3]);
    if (in_w <= 0 || in_h <= 0 ||
        bytes != static_cast<std::size_t>(in_w) * static_cast<std::size_t>(in_h) * channels) {
      throw std::invalid_argument("TextAngleClassifier: input 0 has " + std::to_string(channels) +
                                  " channels, which " + std::string(pyFormatName(in_fmt)) +
                                  " does not carry");
    }
    if (e.inputType(0) != rcdl::TensorType::Uint8) {
      throw std::invalid_argument("TextAngleClassifier: input 0 takes " +
                                  std::string(rcdl::dtypeName(e.inputType(0))) +
                                  "; this head expects a quantized u8 image input");
    }
    host.resize(bytes);
  }

  /// Preproc + infer. Call with the GIL released.
  void run(const rcdl::ImageView& src) {
    last_fit_w = rcdl::ocrLineFitWidth(src.width, src.height, in_w, in_h);
    rcdl::ImageView dst = rcdl::hostView(host.data(), in_w, in_h, in_fmt);
    dst.size = host.size();
    if (last_fit_w < in_w) {
      // Pad first, then resize: both are host writes on a buffer no hardware
      // owns, and painting the whole canvas is cheaper to get right than
      // painting the leftover strip row by row.
      std::fill(host.begin(), host.end(), pad);
      dst.width = last_fit_w;  // the left sub-view; the row stride stays in_w
      dst.wstride = in_w;
    }
    const rcdl::PreprocBackend b =
        dst.width < kRgaMinBlitWidth ? rcdl::PreprocBackend::Cpu : backend;
    rcdl::resize(dst, src, b, rcdl::YuvColorSpace(), &last_backend);
    engine->setInput(0, host.data(), host.size());
    engine->infer();
  }
};

// An Engine-bound head that only postprocesses (Segmenter, DepthEstimator,
// InstanceSegmenter) plus the preprocessing it needs to be usable from Python:
// RGA letterboxes the source straight into the NPU's input tensor, exactly as
// DetectionPipeline does, so process() is one hardware chain with no host copy.
template <typename Task>
struct BoundTask {
  rcdl::Engine* engine;
  rcdl::ImageView input;  ///< the NPU's own input tensor, resolved once
  std::uint8_t pad;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  rcdl::LetterboxInfo last_lb;
  Task task;

  template <typename... Args>
  BoundTask(rcdl::Engine& e, const std::string& model_input, std::uint8_t pad_value,
            const std::string& backend_name, Args&&... args)
      : engine(&e),
        input(rcdl::engineInputView(e, 0, formatFromName(model_input))),
        pad(pad_value),
        backend(backendFromName(backend_name)),
        task(e, std::forward<Args>(args)...) {}

  /// Preproc + infer. Call with the GIL released: this is all hardware.
  void run(const rcdl::ImageView& src) {
    last_lb = rcdl::letterbox(input, src, pad, backend, rcdl::YuvColorSpace(),
                              &last_backend);
    engine->infer();
  }
};

// A head whose model takes the whole image stretched onto its input, no
// letterbox (RF-DETR is trained that way): RGA, or the CPU, resizes the
// source straight into the NPU's input tensor.
template <typename Task>
struct StretchTask {
  rcdl::Engine* engine;
  rcdl::ImageView input;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  int last_w = 0, last_h = 0;
  Task task;

  template <typename... Args>
  StretchTask(rcdl::Engine& e, const std::string& model_input, const std::string& backend_name, Args&&... args)
      : engine(&e),
        input(rcdl::engineInputView(e, 0, formatFromName(model_input))),
        backend(backendFromName(backend_name)),
        task(e, std::forward<Args>(args)...) {}

  /// Preproc + infer. Call with the GIL released.
  void run(const rcdl::ImageView& src) {
    rcdl::resize(input, src, backend, rcdl::YuvColorSpace(), &last_backend);
    last_w = src.width;
    last_h = src.height;
    engine->infer();
  }
};

// A rectified stereo pair stretched onto the model's two inputs (left 0,
// right 1), RGA or the CPU resizing each straight into its NPU tensor.
struct StereoTask {
  rcdl::Engine* engine;
  rcdl::ImageView left, right;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  int last_w = 0, last_h = 0;
  rcdl::StereoMatcher task;

  StereoTask(rcdl::Engine& e, const std::string& model_input, const std::string& backend_name)
      : engine(&e),
        left(rcdl::engineInputView(e, 0, formatFromName(model_input))),
        right(rcdl::engineInputView(e, 1, formatFromName(model_input))),
        backend(backendFromName(backend_name)),
        task(e) {}

  /// Preproc + infer. Call with the GIL released.
  void run(const rcdl::ImageView& l, const rcdl::ImageView& r) {
    rcdl::resize(left, l, backend, rcdl::YuvColorSpace(), &last_backend);
    rcdl::resize(right, r, backend, rcdl::YuvColorSpace(), &last_backend);
    last_w = l.width;
    last_h = l.height;
    engine->infer();
  }
};

// EdgeTAM over its five builds: each frame stretched onto the encoder's
// input (RGA or the CPU) and encoded, the tracker running the rest.
struct TrackerTask {
  rcdl::Engine* enc;
  rcdl::ImageView input;
  rcdl::PreprocBackend backend;
  rcdl::PreprocBackend last_backend = rcdl::PreprocBackend::Auto;
  rcdl::VideoObjectTracker task;

  TrackerTask(rcdl::Engine& e, rcdl::Engine& a, rcdl::Engine& d2, rcdl::Engine& d3, rcdl::Engine& m,
              const std::string& model_input, const std::string& backend_name)
      : enc(&e),
        input(rcdl::engineInputView(e, 0, formatFromName(model_input))),
        backend(backendFromName(backend_name)),
        task(e, a, d2, d3, m) {}

  /// Preproc + the encoder. Call with the GIL released.
  void encode(const rcdl::ImageView& src) {
    rcdl::resize(input, src, backend, rcdl::YuvColorSpace(), &last_backend);
    enc->infer();
  }
};

/// MediaWriter for Python: letting go of one that was not closed ends its file or stream, which
/// takes a while on a slow network, and other threads go on meanwhile.
struct PyMediaWriter : rcdl::MediaWriter {
  using rcdl::MediaWriter::MediaWriter;
  ~PyMediaWriter() {
    nb::gil_scoped_release nogil;
    try {
      close();
    } catch (...) {  // (as in C++: only close() itself reports a failure)
    }
  }
};

/// rcdl::Error -> rcdl.Error, a RuntimeError with the C++ exception's code().
/// (nb::exception<> gives the class, but no attribute.) `cls` is the Python class.
void raiseError(const std::exception_ptr& p, void* cls) {
  try {
    std::rethrow_exception(p);
  } catch (const rcdl::Error& e) {
    const char* what = e.what();
    const nb::object text = nb::steal(PyUnicode_DecodeUTF8(what, static_cast<Py_ssize_t>(std::strlen(what)), "replace"));
    const nb::object error = text.is_valid() ? nb::steal(PyObject_CallOneArg(static_cast<PyObject*>(cls), text.ptr()))
                                             : nb::object();
    const nb::object code = nb::steal(PyLong_FromLong(e.code()));
    if (error.is_valid() && code.is_valid() && PyObject_SetAttrString(error.ptr(), "code", code.ptr()) == 0)
      PyErr_SetObject(static_cast<PyObject*>(cls), error.ptr());
  }
}

}  // namespace

NB_MODULE(rcdl_py, m) {
  m.doc() = "RCDL — RKNPU inference & media library (compiled core)";

  nb::dict members;
  members["code"] = -1;
  const nb::object error = nb::steal(PyErr_NewExceptionWithDoc(
      "rcdl.Error",
      "What RCDL raises when a model, a device or a vendor library fails. A RuntimeError; `code` is the error "
      "code of the layer below (RKNN_ERR_*, MPP_ERR_*, IM_STATUS), -1 for RCDL's own checks. Wrong arguments are a "
      "ValueError or TypeError.",
      PyExc_RuntimeError, members.ptr()));
  if (!error.is_valid()) throw nb::python_error();
  m.attr("Error") = error;
  nb::register_exception_translator(raiseError, error.ptr());  // (the module keeps the class)
  m.attr("__version__") = RCDL_VERSION_STRING;
  m.attr("WITH_RKNN") = rcdl::Engine::rknnSupported();

  nb::enum_<rcdl::NpuCore>(m, "NpuCore")
      .value("AUTO", rcdl::NpuCore::Auto)
      .value("CORE_0", rcdl::NpuCore::Core0)
      .value("CORE_1", rcdl::NpuCore::Core1)
      .value("CORE_2", rcdl::NpuCore::Core2)
      .value("CORE_0_1", rcdl::NpuCore::Core01)
      .value("CORE_0_1_2", rcdl::NpuCore::Core012)
      .value("ALL", rcdl::NpuCore::All);
  m.def("npu_core_count", &rcdl::npuCoreCount, "NPU cores of this board's chip: 3 (RK3588), 2 (RK3576, RK3583) or 1 (RK356x)");

  nb::class_<rcdl::Engine>(m, "Engine")
      .def(
          "__init__",
          [](rcdl::Engine* self, const std::string& path, rcdl::NpuCore core,
             std::uint32_t init_flags, const std::vector<int>& float_inputs, bool custom_ops) {
            rcdl::Engine::Options o;
            o.core = core;
            o.init_flags = init_flags;
            o.float_inputs = float_inputs;
            o.custom_ops = custom_ops;
            new (self) rcdl::Engine(path, o);
          },
          "path"_a, "core"_a = rcdl::NpuCore::Auto, "init_flags"_a = 0u,
          "float_inputs"_a = std::vector<int>(), "custom_ops"_a = true,
          "float_inputs: indices whose input is a normalized MAP rather than image bytes "
          "(XFeat), presented to the runtime as float32 instead of u8. custom_ops: register "
          "RCDL's CPU kernels for operators this runtime lacks (GridSample)")
      .def("dup", &rcdl::Engine::dup, "core"_a = rcdl::NpuCore::Auto, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("path", &rcdl::Engine::path)
      .def_prop_ro("core", &rcdl::Engine::core)
      .def_prop_ro("assigned_core", &rcdl::Engine::assignedCore,
                   "open backend: the core the model runs on (3: all three), -1 with librknnrt")
      .def_prop_ro("num_inputs", &rcdl::Engine::numInputs)
      .def_prop_ro("num_outputs", &rcdl::Engine::numOutputs)
      .def("input_shape", &rcdl::Engine::inputShape, "i"_a)
      .def("output_shape", &rcdl::Engine::outputShape, "i"_a)
      .def("input_name", &rcdl::Engine::inputName, "i"_a)
      .def("output_name", &rcdl::Engine::outputName, "i"_a)
      .def(
          "input_dtype", [](const rcdl::Engine& e, int i) { return rcdl::dtypeName(e.inputType(i)); },
          "i"_a, "dtype the caller provides for input i ('u8' for quantized image models, 'f32' for float models)")
      .def(
          "output_dtype",
          [](const rcdl::Engine& e, int i) { return rcdl::dtypeName(e.outputType(i)); }, "i"_a)
      .def(
          "input_format",
          [](const rcdl::Engine& e, int i) { return rcdl::tensorFormatName(e.inputFormat(i)); }, "i"_a)
      .def(
          "output_quant",
          [](const rcdl::Engine& e, int i) {
            const auto& a = e.outputAttr(i);
            return nb::make_tuple(static_cast<int>(a.qnt_type), a.zp, a.scale, static_cast<int>(a.fl));
          },
          "i"_a, "(qnt_type, zp, scale, fl) of output i")
      .def("input_bytes", &rcdl::Engine::inputBytes, "i"_a)
      .def("input_packed_bytes", &rcdl::Engine::inputPackedBytes, "i"_a)
      .def("input_width_stride", &rcdl::Engine::inputWidthStride, "i"_a)
      .def("input_fd", &rcdl::Engine::inputFd, "i"_a)
      .def("swap_input", &rcdl::Engine::swapInput, "i"_a, nb::call_guard<nb::gil_scoped_release>(),
           "Change input i's buffer for a second one, and back the next time; False if the model cannot")
      .def("output_bytes", &rcdl::Engine::outputBytes, "i"_a)
      .def("output_packed_bytes", &rcdl::Engine::outputPackedBytes, "i"_a)
      .def("output_fd", &rcdl::Engine::outputFd, "i"_a)
      .def("set_input", &setInputFromArray, "i"_a, "array"_a,
           "Copy a C-contiguous array (packed or device-strided byte count) into input i")
      .def(
          "infer", [](rcdl::Engine& e) { nb::gil_scoped_release nogil; e.infer(); },
          "Run one inference (blocking, GIL released)")
      .def(
          "infer_async", [](rcdl::Engine& e) { nb::gil_scoped_release nogil; e.inferAsync(); })
      .def(
          "wait",
          [](rcdl::Engine& e, int timeout_ms) {
            nb::gil_scoped_release nogil;
            e.wait(timeout_ms);
          },
          "timeout_ms"_a = 0)
      .def("output_float", &outputFloat, "i"_a,
           "Output i dequantized to a float32 numpy array of the model's shape")
      .def(
          "output_raw",
          [](const rcdl::Engine& e, int i) {
            return nb::bytes(static_cast<const char*>(e.outputData(i)), e.outputBytes(i));
          },
          "i"_a, "Raw output buffer (model encoding, device layout)")
      .def("last_run_micros", &rcdl::Engine::lastRunMicros)
      .def("perf_detail", &rcdl::Engine::perfDetail)
      .def("sdk_version", &rcdl::Engine::sdkVersion)
      .def("driver_version", &rcdl::Engine::driverVersion);

  nb::enum_<rcdl::DmaBuf::Heap>(m, "DmaHeap")
      .value("SYSTEM", rcdl::DmaBuf::Heap::System)
      .value("SYSTEM_UNCACHED", rcdl::DmaBuf::Heap::SystemUncached)
      .value("CMA", rcdl::DmaBuf::Heap::Cma)
      .value("CMA_UNCACHED", rcdl::DmaBuf::Heap::CmaUncached)
      .value("SYSTEM_DMA32", rcdl::DmaBuf::Heap::SystemDma32,
             "pages below 4 GB physical — what the RGA2 core (colour fill, GRAY8) can reach")
      .value("SYSTEM_UNCACHED_DMA32", rcdl::DmaBuf::Heap::SystemUncachedDma32);

  nb::class_<rcdl::DmaBuf>(m, "DmaBuf")
      .def_static(
          "alloc",
          [](std::size_t size, rcdl::DmaBuf::Heap heap) {
            return std::make_unique<rcdl::DmaBuf>(rcdl::DmaBuf::alloc(size, heap));
          },
          "size"_a, "heap"_a = rcdl::DmaBuf::Heap::System)
      .def_prop_ro("fd", &rcdl::DmaBuf::fd)
      .def_prop_ro("size", &rcdl::DmaBuf::size)
      .def_prop_ro("heap", [](const rcdl::DmaBuf& b) { return std::string(rcdl::DmaBuf::heapName(b.heap())); })
      .def_prop_ro("below_4g", &rcdl::DmaBuf::below4G,
                   "Every page is known to be below 4 GB physical (a dma32 heap)")
      .def("sync_start", &rcdl::DmaBuf::syncStart, "read"_a = true, "write"_a = true)
      .def("sync_end", &rcdl::DmaBuf::syncEnd, "read"_a = true, "write"_a = true)
      .def(
          "write",
          [](rcdl::DmaBuf& b, nb::bytes data, std::size_t offset) {
            if (offset + data.size() > b.size()) throw std::out_of_range("DmaBuf.write overflow");
            // READ as well: the ends share cache lines with bytes hardware may have written.
            b.syncStart(true, true);
            std::memcpy(static_cast<char*>(b.data()) + offset, data.c_str(), data.size());
            b.syncEnd(true, true);
          },
          "data"_a, "offset"_a = 0)
      .def(
          "read",
          [](rcdl::DmaBuf& b, std::size_t n, std::size_t offset) {
            if (offset + n > b.size()) throw std::out_of_range("DmaBuf.read overflow");
            b.syncStart(true, false);
            nb::bytes out(static_cast<const char*>(b.data()) + offset, n);
            b.syncEnd(true, false);
            return out;
          },
          "n"_a, "offset"_a = 0);

  m.def(
      "float_to_half",
      [](const Contig& v) {
        if (v.dtype() != nb::dtype<float>()) {
          throw std::invalid_argument("float_to_half: expected a float32 array");
        }
        const std::size_t n = elemCount(v);
        const float* src = static_cast<const float*>(v.data());
        std::vector<std::uint16_t> out(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = rcdl::floatToHalf(src[i]);
        std::vector<std::size_t> shape;
        for (std::size_t d = 0; d < v.ndim(); ++d) shape.push_back(v.shape(d));
        return ownedArray<std::uint16_t>(out.data(), shape);
      },
      "values"_a,
      "fp32 -> fp16 bit patterns (uint16), round-to-nearest-even. The direction a "
      "custom-op kernel needs when a graph carries fp16 between its stages.");

  m.def("dequantize", [](nb::bytes raw, const std::string& dtype, int qnt_type, int zp, float scale,
                         int fl) {
    rcdl::TensorInfo a{};
    if (dtype == "f32") a.type = rcdl::TensorType::Float32;
    else if (dtype == "f16") a.type = rcdl::TensorType::Float16;
    else if (dtype == "i8") a.type = rcdl::TensorType::Int8;
    else if (dtype == "u8") a.type = rcdl::TensorType::Uint8;
    else if (dtype == "i16") a.type = rcdl::TensorType::Int16;
    else if (dtype == "u16") a.type = rcdl::TensorType::Uint16;
    else if (dtype == "i32") a.type = rcdl::TensorType::Int32;
    else if (dtype == "u32") a.type = rcdl::TensorType::Uint32;
    else if (dtype == "i64") a.type = rcdl::TensorType::Int64;
    else if (dtype == "bool") a.type = rcdl::TensorType::Bool;
    else throw std::invalid_argument("dequantize: unknown dtype " + dtype);
    a.qnt_type = static_cast<rcdl::QuantType>(qnt_type);
    a.zp = zp;
    a.scale = scale;
    a.fl = static_cast<std::int8_t>(fl);
    const std::size_t elem = rcdl::elementSize(a.type);
    const std::size_t n = raw.size() / elem;
    float* buf = new float[n];
    rcdl::dequantizeToFloat(a, raw.c_str(), buf, n);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, float>(buf, 1, shape, owner);
  }, "raw"_a, "dtype"_a, "qnt_type"_a = 0, "zp"_a = 0, "scale"_a = 1.0f, "fl"_a = 0,
     "Dequantize raw tensor bytes the way Engine.output_float does (test hook; needs no NPU)");

  // --- geometry ---------------------------------------------------------------
  m.def(
      "compute_letterbox",
      [](int src_w, int src_h, int dst_w, int dst_h, bool center_pad) {
        return lbToTuple(rcdl::computeLetterbox(src_w, src_h, dst_w, dst_h, center_pad));
      },
      "src_w"_a, "src_h"_a, "dst_w"_a, "dst_h"_a, "center_pad"_a = true,
      "(scale, pad_x, pad_y, src_w, src_h, dst_w, dst_h) for an aspect-preserving fit");

  // --- preprocessing ----------------------------------------------------------
  m.def("rga_available", &rcdl::rgaAvailable, "Is the RGA 2-D engine usable in this build/board?");
  m.def("rga_version", &rcdl::rgaVersion);

  m.def(
      "letterbox",
      [](const Contig& src, int src_w, int src_h, const std::string& src_fmt, int dst_w,
         int dst_h, const std::string& dst_fmt, std::uint8_t pad, const std::string& backend,
         const StudioRange& studio_range, const std::string& matrix, int src_wstride, int src_hstride) {
        const rcdl::YuvColorSpace color = yuvFromArgs(studio_range, matrix);
        const rcdl::ImageView sv = viewFromArray(src, src_w, src_h, src_fmt, src_wstride, src_hstride);
        const rcdl::PixelFormat df = formatFromName(dst_fmt);
        const int dws = rcdl::alignUp(dst_w, rcdl::strideAlign(df));
        const std::size_t nbytes = rcdl::imageBytes(df, dws, dst_h);
        auto* buf = new std::uint8_t[nbytes];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<std::uint8_t*>(p); });
        rcdl::ImageView dv = rcdl::hostView(buf, dst_w, dst_h, df, dws, dst_h);
        dv.size = nbytes;
        rcdl::PreprocBackend used = rcdl::PreprocBackend::Auto;
        rcdl::LetterboxInfo lb;
        {
          nb::gil_scoped_release nogil;
          lb = rcdl::letterbox(dv, sv, pad, backendFromName(backend), color, &used);
        }
        std::size_t shape[1] = {nbytes};
        auto arr = nb::ndarray<nb::numpy, std::uint8_t>(buf, 1, shape, owner);
        return nb::make_tuple(arr, lbToTuple(lb), std::string(rcdl::backendName(used)), dws);
      },
      "src"_a, "src_w"_a, "src_h"_a, "src_fmt"_a, "dst_w"_a, "dst_h"_a, "dst_fmt"_a = "rgb888",
      "pad"_a = std::uint8_t(114), "backend"_a = "auto", "studio_range"_a = nb::none(),
      "matrix"_a = "auto", "src_wstride"_a = 0, "src_hstride"_a = 0,
      "Letterbox a uint8 image buffer; returns (flat_dst_bytes, letterbox, backend, dst_wstride)");

  m.def(
      "cvt_color",
      [](const Contig& src, int w, int h, const std::string& src_fmt, const std::string& dst_fmt,
         const std::string& backend, const StudioRange& studio_range, const std::string& matrix,
         int src_wstride, int src_hstride) {
        const rcdl::YuvColorSpace color = yuvFromArgs(studio_range, matrix);
        const rcdl::ImageView sv = viewFromArray(src, w, h, src_fmt, src_wstride, src_hstride);
        const rcdl::PixelFormat df = formatFromName(dst_fmt);
        const int dws = rcdl::alignUp(w, rcdl::strideAlign(df));
        const std::size_t nbytes = rcdl::imageBytes(df, dws, h);
        auto* buf = new std::uint8_t[nbytes];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<std::uint8_t*>(p); });
        rcdl::ImageView dv = rcdl::hostView(buf, w, h, df, dws, h);
        dv.size = nbytes;
        rcdl::PreprocBackend used = rcdl::PreprocBackend::Auto;
        {
          nb::gil_scoped_release nogil;
          rcdl::cvtColor(dv, sv, backendFromName(backend), color, &used);
        }
        std::size_t shape[1] = {nbytes};
        auto arr = nb::ndarray<nb::numpy, std::uint8_t>(buf, 1, shape, owner);
        return nb::make_tuple(arr, std::string(rcdl::backendName(used)), dws);
      },
      "src"_a, "w"_a, "h"_a, "src_fmt"_a, "dst_fmt"_a, "backend"_a = "auto",
      "studio_range"_a = nb::none(), "matrix"_a = "auto", "src_wstride"_a = 0, "src_hstride"_a = 0,
      "Colour-convert a uint8 image; returns (flat_dst_bytes, backend, dst_wstride)");

  // --- detection post-processing ----------------------------------------------
  nb::class_<rcdl::Detection>(m, "Detection")
      .def(nb::init<>())
      .def_rw("x1", &rcdl::Detection::x1)
      .def_rw("y1", &rcdl::Detection::y1)
      .def_rw("x2", &rcdl::Detection::x2)
      .def_rw("y2", &rcdl::Detection::y2)
      .def_rw("score", &rcdl::Detection::score)
      .def_rw("class_id", &rcdl::Detection::class_id)
      .def("__repr__", [](const rcdl::Detection& d) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "Detection(cls=%d score=%.3f box=[%.1f,%.1f,%.1f,%.1f])",
                      d.class_id, d.score, d.x1, d.y1, d.x2, d.y2);
        return std::string(buf);
      });

  m.def("coco_class_name", &rcdl::cocoClassName, "class_id"_a);
  m.def("coco_class_names", &rcdl::cocoClassNames);

  m.def(
      "nms",
      [](const Contig& boxes, float iou_thresh, int max_dets) {
        if (boxes.ndim() != 2 || boxes.shape(1) != 6) {
          throw std::invalid_argument("nms: expected an (N, 6) [x1,y1,x2,y2,score,class] array");
        }
        const float* p = floatData(boxes, "nms");
        std::vector<rcdl::Detection> dets(boxes.shape(0));
        for (std::size_t i = 0; i < boxes.shape(0); ++i) {
          const float* r = p + i * 6;
          dets[i] = {r[0], r[1], r[2], r[3], r[4], static_cast<int>(r[5])};
        }
        return rcdl::nms(dets, iou_thresh, max_dets);
      },
      "boxes"_a, "iou_thresh"_a = 0.45f, "max_dets"_a = 300,
      "Per-class greedy NMS over an (N,6) float32 array; returns kept row indices");

  m.def(
      "decode",
      [](const Contig& tensor, const LbTuple& lb, int num_classes, float conf_thresh,
         float iou_thresh, int max_dets, bool channels_first, bool apply_sigmoid, bool has_obj) {
        rcdl::DetectConfig cfg;
        cfg.num_classes = num_classes;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.channels_first = channels_first;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.layout = has_obj ? rcdl::DecodeLayout::kYoloV5 : rcdl::DecodeLayout::kYoloV8;
        const float* data = floatData(tensor, "decode");
        std::vector<int> shape;
        for (std::size_t d = 0; d < tensor.ndim(); ++d) shape.push_back(static_cast<int>(tensor.shape(d)));
        return rcdl::decode(data, shape, cfg, lbFromTuple(lb));
      },
      "tensor"_a, "letterbox"_a, "num_classes"_a = 80, "conf_thresh"_a = 0.25f,
      "iou_thresh"_a = 0.45f, "max_dets"_a = 300, "channels_first"_a = true,
      "apply_sigmoid"_a = false, "has_obj"_a = false,
      "Decode a fused single-tensor YOLO head (float32) into Detections");

  m.def(
      "decode_yolo_ltrb",
      [](const std::vector<Contig>& cls, const std::vector<Contig>& box,
         const std::vector<std::pair<int, int>>& grid_hw, const std::vector<int>& strides,
         const LbTuple& lb, int num_classes, float conf_thresh, float iou_thresh, int max_dets,
         int reg_max, bool channels_first, bool apply_sigmoid) {
        rcdl::YoloLtrbConfig cfg;
        cfg.num_classes = num_classes;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.strides = strides;
        cfg.reg_max = reg_max;
        cfg.channels_first = channels_first;
        cfg.apply_sigmoid = apply_sigmoid;
        // The decoder indexes up to (nc-1)*H*W and (4*reg_max-1)*H*W from these
        // pointers using the caller's grid/class/reg_max numbers. Nothing in
        // numpy ties those to the arrays' real sizes, so an inconsistent call
        // would read far out of bounds — check here, the way the C++
        // YoloLtrbDetector checks before it decodes.
        if (cls.size() != box.size() || cls.size() != grid_hw.size() ||
            cls.size() != strides.size()) {
          throw std::invalid_argument(
              "decode_yolo_ltrb: cls, box, grid_hw and strides must have the same length");
        }
        const int box_ch = reg_max > 0 ? 4 * reg_max : 4;
        std::vector<const float*> cp, bp;
        cp.reserve(cls.size());
        bp.reserve(box.size());
        for (std::size_t i = 0; i < cls.size(); ++i) {
          const std::size_t cells = static_cast<std::size_t>(grid_hw[i].first) *
                                    static_cast<std::size_t>(grid_hw[i].second);
          const std::size_t need_cls = cells * static_cast<std::size_t>(num_classes);
          const std::size_t need_box = cells * static_cast<std::size_t>(box_ch);
          if (elemCount(cls[i]) < need_cls || elemCount(box[i]) < need_box) {
            throw std::invalid_argument(
                "decode_yolo_ltrb: scale " + std::to_string(i) + " needs " +
                std::to_string(need_cls) + " cls and " + std::to_string(need_box) +
                " box elements for a " + std::to_string(grid_hw[i].first) + "x" +
                std::to_string(grid_hw[i].second) + " grid, got " +
                std::to_string(elemCount(cls[i])) + " and " + std::to_string(elemCount(box[i])));
          }
          cp.push_back(floatData(cls[i], "decode_yolo_ltrb cls"));
          bp.push_back(floatData(box[i], "decode_yolo_ltrb box"));
        }
        return rcdl::decodeYoloLtrb(cp, bp, grid_hw, cfg, lbFromTuple(lb));
      },
      "cls"_a, "box"_a, "grid_hw"_a, "strides"_a, "letterbox"_a, "num_classes"_a = 80,
      "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f, "max_dets"_a = 300, "reg_max"_a = 0,
      "channels_first"_a = true, "apply_sigmoid"_a = false,
      "Decode the anchor-free LTRB multi-scale head from per-scale float32 cls/box buffers");

  m.def(
      "yolo_head_classes",
      [](nb::handle engine_arg, int claim) {
        // TWO MODES, because neither alone is a real check.
        //
        // claim = 0 resolves from the signature alone. Honest, but a signature
        // can be genuinely ambiguous: {4, 64} channels is both "plain-LTRB box
        // + 64 classes" and "DFL box + 4 classes", and the heuristic picks the
        // first.
        //
        // claim > 0 states a class count — which is the only thing that
        // disambiguates those — but on its own it is a tautology: resolveYoloHead
        // picks the branch MATCHING the claim and reports the claim back, so a
        // labels file with 64 names against an 80-class model resolves happily
        // with the 80-channel CLASS branch reinterpreted as a box head. What
        // gives that away is the box width it implies: 80/4 = reg_max 20, which
        // no export produces. Real heads are 4 channels (plain LTRB) or 64
        // (ultralytics DFL, reg_max 16).
        rcdl::Engine& engine = engineFrom(engine_arg);
        int num_classes = 0, reg_max = 0;
        try {
          const rcdl::YoloHeadLayout layout = rcdl::resolveYoloHead(engine, claim);
          num_classes = layout.num_classes;
          reg_max = layout.reg_max;
        } catch (const rcdl::Error&) {
          // Not a detection head. An open-vocabulary SEG build carries four
          // tensors per scale rather than three, and the caller asking "how many
          // classes does this model declare" should not have to know which head
          // family answered.
          const rcdl::InstanceSegHeadLayout seg = rcdl::resolveInstanceSegHead(engine, claim);
          num_classes = seg.num_classes;
          reg_max = seg.reg_max;
        }
        if (claim > 0 && reg_max != 0 && reg_max != 16) {
          throw std::invalid_argument(
              "yolo_head_classes: claiming " + std::to_string(claim) +
              " classes leaves a box branch of " + std::to_string(4 * reg_max) +
              " channels (reg_max " + std::to_string(reg_max) +
              "), which no export produces — the claim almost certainly belongs to a "
              "different model");
        }
        return num_classes;
      },
      "engine"_a, "claim"_a = 0,
      "The class count a YOLO head declares — detection or instance-seg. With claim=0 it is "
      "resolved from the output "
      "signature alone; with claim>0 that count is asserted against the model and the "
      "resulting head checked for plausibility");

  // --- detection pipeline -------------------------------------------------------
  nb::class_<rcdl::DetectionPipeline>(m, "DetectionPipeline")
      .def(
          "__init__",
          [](rcdl::DetectionPipeline* self, nb::handle engine_arg, const std::string& model_input,
             float conf_thresh, float iou_thresh, int max_dets, int num_classes,
             bool apply_sigmoid, std::uint8_t pad, const std::string& backend, const StudioRange& studio_range,
             const std::string& matrix) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::PipelineConfig cfg;
            cfg.model_input = formatFromName(model_input);
            cfg.pad_value = pad;
            cfg.backend = backendFromName(backend);
            const rcdl::YuvColorSpace color = yuvFromArgs(studio_range, matrix);
            cfg.yuv_range = color.range;
            cfg.yuv_matrix = color.matrix;
            cfg.detect.conf_thresh = cfg.ltrb.conf_thresh = conf_thresh;
            cfg.detect.iou_thresh = cfg.ltrb.iou_thresh = iou_thresh;
            cfg.detect.max_dets = cfg.ltrb.max_dets = max_dets;
            cfg.detect.num_classes = cfg.ltrb.num_classes = num_classes;
            cfg.detect.apply_sigmoid = cfg.ltrb.apply_sigmoid = apply_sigmoid;
            new (self) rcdl::DetectionPipeline(engine, cfg);
          },
          "engine"_a, "model_input"_a = "rgb888", "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f,
          "max_dets"_a = 300, "num_classes"_a = 80, "apply_sigmoid"_a = false,
          "pad"_a = std::uint8_t(114), "backend"_a = "auto", "studio_range"_a = nb::none(),
          "matrix"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](rcdl::DetectionPipeline& p, const Contig& img, int w, int h,
             const std::string& fmt, int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // preproc + NPU infer + decode
            return p.process(v);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; returns Detections in source pixels")
      .def(
          "process_frame",
          [](rcdl::DetectionPipeline& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            return p.process(f.view());
          },
          "frame"_a,
          "Detect on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def_prop_ro("letterbox", [](const rcdl::DetectionPipeline& p) {
        return lbToTuple(p.lastLetterbox());
      })
      .def_prop_ro("backend", [](const rcdl::DetectionPipeline& p) {
        return std::string(rcdl::backendName(p.lastBackend()));
      })
      .def_prop_ro("head", [](const rcdl::DetectionPipeline& p) {
        return std::string(rcdl::headName(p.head()));
      })
      .def_prop_ro("head_layout", [](const rcdl::DetectionPipeline& p) {
        const auto* d = p.decoder().ltrb();
        return d ? d->layout().describe() : std::string("(single-tensor head)");
      })
      // What THIS pipeline decodes with. Note that when a class count was
      // configured, resolveYoloHead picks the branch matching it, so this
      // reports the configured number back — use yolo_head_classes() for the
      // count the model itself declares.
      .def_prop_ro("num_classes", [](const rcdl::DetectionPipeline& p) {
        const auto* d = p.decoder().ltrb();
        return d ? d->layout().num_classes : p.config().detect.num_classes;
      })
      .def("reset_profile", &rcdl::DetectionPipeline::resetProfile)
      .def_prop_ro("profile", [](const rcdl::DetectionPipeline& p) {
        const auto& s = p.profile();
        return nb::make_tuple(s.preprocPerFrame(), s.inferPerFrame(), s.postprocPerFrame(),
                              s.frames);
      }, "(preproc_ms, infer_ms, postproc_ms, frames) averaged per frame");

  // --- media: VPU codecs --------------------------------------------------------
  m.def("mpp_available", &rcdl::mppAvailable,
        "Is the VPU (MPP) usable in this build/board?");

  nb::class_<rcdl::VideoFrame>(m, "VideoFrame")
      .def_prop_ro("valid", &rcdl::VideoFrame::valid)
      .def_prop_ro("width", &rcdl::VideoFrame::width)
      .def_prop_ro("height", &rcdl::VideoFrame::height)
      .def_prop_ro("fd", &rcdl::VideoFrame::fd,
                   "dma-buf fd the VPU decoded into (-1 if none) — the zero-copy handle")
      .def_prop_ro("pts_us", &rcdl::VideoFrame::ptsUs)
      .def_prop_ro("index", &rcdl::VideoFrame::index)
      .def_prop_ro("format",
                   [](const rcdl::VideoFrame& f) { return std::string(pyFormatName(f.format())); })
      .def_prop_ro("width_stride", [](const rcdl::VideoFrame& f) { return f.view().effWStride(); })
      .def_prop_ro("height_stride", [](const rcdl::VideoFrame& f) { return f.view().effHStride(); })
      .def_prop_ro("yuv_range", [](const rcdl::VideoFrame& f) { return std::string(rcdl::yuvRangeName(f.view().yuv_range)); },
                   "What the stream says the frame's levels are: \"full\", \"studio\", or \"auto\" (nothing said: "
                   "taken as studio swing)")
      .def_prop_ro("yuv_matrix", [](const rcdl::VideoFrame& f) { return std::string(rcdl::yuvMatrixName(f.view().yuv_matrix)); },
                   "What the stream says the frame's colour matrix is: \"bt601\", \"bt709\", or \"auto\" (taken as BT.601)")
      .def_prop_ro("below_4g", [](const rcdl::VideoFrame& f) { return f.view().below4g; },
                   "The frame's pages are known to be below 4 GB (a system-dma32 pool), so the "
                   "RGA2 core can draw on it")
      .def(
          "draw_rects",
          [](rcdl::VideoFrame& f, nb::handle boxes, nb::handle color, int thickness,
             const std::string& backend) {
            const std::vector<rcdl::RectSpec> rects = rectsFrom(boxes, color, thickness);
            const rcdl::PreprocBackend want = backendFromName(backend);
            rcdl::PreprocBackend used = rcdl::PreprocBackend::Cpu;
            {
              nb::gil_scoped_release nogil;
              if (!rects.empty()) f.makeWritable();  // (the decoder still predicts from its own buffer)
              rcdl::rgaDrawRects(f.view(), rects.data(), rects.size(), want, &used);
            }
            return std::string(rcdl::backendName(used));
          },
          "boxes"_a, "color"_a = nb::make_tuple(0, 255, 0), "thickness"_a = 2,
          "backend"_a = "auto",
          "Draw box outlines on the frame, which first gets a dma-buf of its own (see "
          "make_writable; its fd changes): boxes are (x1, y1, x2, y2) in "
          "frame pixels, color one (r, g, b) or one per box. Returns the backend that drew "
          "(\"cpu\" — the measured fast path — or \"rga\", which needs a system-dma32 pool)")
      .def(
          "draw_overlay",
          [](rcdl::VideoFrame& f, const rcdl::Overlay& overlay) {
            if (overlay.empty()) return;
            nb::gil_scoped_release nogil;
            f.makeWritable();  // (the decoder still predicts from its own buffer)
            rcdl::drawOverlay(f.view(), overlay);
          },
          "overlay"_a,
          "Draw an Overlay on the frame with the CPU. Like draw_rects, it first gives the frame a dma-buf "
          "of its own; its fd changes")
      .def("make_writable", &rcdl::VideoFrame::makeWritable, nb::call_guard<nb::gil_scoped_release>(),
           "Give the frame a dma-buf of its own, copied by the hardware once, for code that writes to "
           "its fd: the decoder predicts the next frames from the buffer it handed out, and whatever "
           "is written there shows up in them. draw_rects does this itself; fd changes")
      .def("release", &rcdl::VideoFrame::reset,
           "Return the buffer to the decoder pool now; holding frames stalls decoding")
      .def("reset", &rcdl::VideoFrame::reset, "The same as release(), under its C++ name")
      .def("__repr__", [](const rcdl::VideoFrame& f) { return f.describe(); })
      .def(
          "to_numpy",
          [](rcdl::VideoFrame& f, bool keep_stride) {
            // Always a COPY: the decoder needs its buffer back within a few
            // frames, so handing numpy a view would alias recycled memory.
            //
            // By default the VPU's stride padding is removed as we copy, because
            // hor_stride/ver_stride are aligned up from the display size and an
            // array shaped by `width` over stride-padded rows is the classic way
            // to get a sheared picture. `keep_stride=True` returns the raw device
            // layout for code that wants to hand the bytes back to hardware.
            const rcdl::ImageView& v = f.view();
            const int w = v.width, h = v.height;
            const std::size_t src_row = v.rowBytes();
            const int bpp = rcdl::bytesPerPixel(v.format);
            const bool yuv = bpp == 0;
            const std::size_t dst_row =
                keep_stride ? src_row : static_cast<std::size_t>(w) * (yuv ? 1 : bpp);
            const int rows = keep_stride ? v.effHStride() : h;
            const int chroma_rows = keep_stride ? v.effHStride() / 2 : h / 2;
            const std::size_t n =
                dst_row * static_cast<std::size_t>(rows) +
                (yuv ? dst_row * static_cast<std::size_t>(chroma_rows) : 0);

            const std::uint8_t* src = f.beginCpuRead();
            auto* buf = new std::uint8_t[n];
            for (int r = 0; r < rows; ++r) {
              std::memcpy(buf + static_cast<std::size_t>(r) * dst_row,
                          src + static_cast<std::size_t>(r) * src_row, dst_row);
            }
            if (yuv) {
              const std::uint8_t* uv = src + v.uvOffset();
              std::uint8_t* dst = buf + dst_row * static_cast<std::size_t>(rows);
              // YUV420P: two planes of half the width, one after the other, instead of one of the full width
              const int planes = v.format == rcdl::PixelFormat::YUV420P ? 2 : 1;
              const std::size_t to = dst_row / planes, from = src_row / planes;
              for (int p = 0; p < planes; ++p) {
                const std::uint8_t* plane = uv + static_cast<std::size_t>(p) * from * (v.effHStride() / 2);
                for (int r = 0; r < chroma_rows; ++r, dst += to) std::memcpy(dst, plane + static_cast<std::size_t>(r) * from, to);
              }
              // Two planes of half an odd width leave one byte per row at the end of the array.
              if (planes == 2 && dst_row % 2 != 0) std::memset(dst, 128, static_cast<std::size_t>(chroma_rows));
            }
            f.endCpuRead();

            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<std::uint8_t*>(p); });
            const int out_w = static_cast<int>(keep_stride ? v.effWStride() : w);
            if (yuv) {
              std::size_t shape[2] = {static_cast<std::size_t>(rows + chroma_rows),
                                      static_cast<std::size_t>(out_w)};
              return nb::ndarray<nb::numpy, std::uint8_t>(buf, 2, shape, owner);
            }
            if (bpp == 1) {
              std::size_t shape[2] = {static_cast<std::size_t>(rows),
                                      static_cast<std::size_t>(out_w)};
              return nb::ndarray<nb::numpy, std::uint8_t>(buf, 2, shape, owner);
            }
            std::size_t shape[3] = {static_cast<std::size_t>(rows),
                                    static_cast<std::size_t>(out_w),
                                    static_cast<std::size_t>(bpp)};
            return nb::ndarray<nb::numpy, std::uint8_t>(buf, 3, shape, owner);
          },
          "keep_stride"_a = false,
          "Copy the frame out as a numpy array: (H*3//2, W) for NV12 and YUV420P, (H, W, C) for "
          "packed formats. Stride padding is removed unless keep_stride is set.")
      .def(
          "letterbox",
          [](const rcdl::VideoFrame& f, int dst_w, int dst_h, const std::string& dst_fmt,
             std::uint8_t pad, const std::string& backend, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::YuvColorSpace color = yuvFromArgs(studio_range, matrix);
            // Reads the VPU's buffer by fd — the frame is never copied to the
            // host on the way in, which is the whole point of the media layer.
            const rcdl::PixelFormat df = formatFromName(dst_fmt);
            const int dws = rcdl::alignUp(dst_w, rcdl::strideAlign(df));
            const std::size_t nbytes = rcdl::imageBytes(df, dws, dst_h);
            std::unique_ptr<std::uint8_t[]> scratch(new std::uint8_t[nbytes]);
            std::uint8_t* buf = scratch.get();
            rcdl::ImageView dv = rcdl::hostView(buf, dst_w, dst_h, df, dws, dst_h);
            dv.size = nbytes;
            rcdl::PreprocBackend used = rcdl::PreprocBackend::Auto;
            rcdl::LetterboxInfo lb;
            {
              nb::gil_scoped_release nogil;
              lb = rcdl::letterbox(dv, f.view(), pad, backendFromName(backend), color, &used);
            }
            // Shape it here rather than handing back flat bytes plus a stride:
            // this is the convenience entry point, and `rcdl.letterbox()` in the
            // Python wrapper returns a shaped array too. `dws` may exceed dst_w
            // (strideAlign), so drop the padding as we shape.
            const int bpp = rcdl::bytesPerPixel(df);
            const bool yuv = bpp == 0;
            const std::size_t out_row =
                static_cast<std::size_t>(dst_w) * (yuv ? 1 : bpp);
            const int out_rows = yuv ? dst_h * 3 / 2 : dst_h;
            auto* packed = new std::uint8_t[out_row * static_cast<std::size_t>(out_rows)];
            for (int r = 0; r < out_rows; ++r) {
              std::memcpy(packed + static_cast<std::size_t>(r) * out_row,
                          buf + static_cast<std::size_t>(r) * dv.rowBytes(), out_row);
            }
            scratch.reset();
            nb::capsule powner(packed,
                               [](void* q) noexcept { delete[] static_cast<std::uint8_t*>(q); });
            if (yuv || bpp == 1) {
              std::size_t shape[2] = {static_cast<std::size_t>(out_rows),
                                      static_cast<std::size_t>(dst_w)};
              return nb::make_tuple(nb::ndarray<nb::numpy, std::uint8_t>(packed, 2, shape, powner),
                                    lbToTuple(lb), std::string(rcdl::backendName(used)));
            }
            std::size_t shape[3] = {static_cast<std::size_t>(dst_h),
                                    static_cast<std::size_t>(dst_w),
                                    static_cast<std::size_t>(bpp)};
            return nb::make_tuple(nb::ndarray<nb::numpy, std::uint8_t>(packed, 3, shape, powner),
                                  lbToTuple(lb), std::string(rcdl::backendName(used)));
          },
          "dst_w"_a, "dst_h"_a, "dst_fmt"_a = "rgb888", "pad"_a = std::uint8_t(114),
          "backend"_a = "auto", "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Letterbox this frame out of the VPU's buffer without copying it first; "
          "returns (image, letterbox, backend)");

  // --- containers and network streams (libavformat demux / mux, MPP decode) ------------
  m.def("media_io_available", &rcdl::mediaIoAvailable,
        "Was this build linked against FFmpeg's libavformat (MediaReader / MediaWriter)?");
  nb::class_<rcdl::MediaReader>(m, "MediaReader")
      .def(
          "__init__",
          [](rcdl::MediaReader* self, const std::string& url, const std::map<std::string, std::string>& options,
             int timeout_ms, bool low_latency, int reconnect, int reconnect_delay_ms, bool loop, const std::string& fmt,
             int extra_buffers, const std::string& pool_heap, bool immediate_out,
             std::optional<bool> fast_first_frame, bool software_fallback) {
            rcdl::MediaReaderConfig cfg;
            cfg.options = options;
            cfg.timeout_ms = timeout_ms;
            cfg.low_latency = low_latency;
            cfg.reconnect = reconnect;
            cfg.reconnect_delay_ms = reconnect_delay_ms;
            cfg.loop = loop;
            cfg.decoder.format = formatFromName(fmt);
            cfg.decoder.extra_buffers = extra_buffers;
            cfg.decoder.pool_heap = heapFromName(pool_heap);
            cfg.decoder.immediate_out = immediate_out;
            cfg.decoder.fast_first_frame = fast_first_frame;
            cfg.decoder.software_fallback = software_fallback;
            nb::gil_scoped_release nogil;  // (opening a network source can take seconds)
            new (self) rcdl::MediaReader(url, cfg);
          },
          "url"_a, "options"_a = std::map<std::string, std::string>(), "timeout_ms"_a = 10000, "low_latency"_a = true,
          "reconnect"_a = -1, "reconnect_delay_ms"_a = 1000, "loop"_a = false, "format"_a = "nv12",
          "extra_buffers"_a = 4, "pool_heap"_a = "system", "immediate_out"_a = false,
          "fast_first_frame"_a = nb::none(), "software_fallback"_a = true,
          "Open a file in any container (MP4, MKV, MPEG-TS, ...) or a network stream (rtsp://, rtmp://, srt://, "
          "http://, udp://); its video is decoded by the VPU. `options` go to libavformat as they are.")
      .def(
          "read",
          [](rcdl::MediaReader& r) -> std::unique_ptr<rcdl::VideoFrame> {
            auto f = std::make_unique<rcdl::VideoFrame>();
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = r.read(*f);
            }
            return got ? std::move(f) : nullptr;
          },
          nb::keep_alive<0, 1>(),  // the frame's buffer belongs to the reader's decoder (see VideoDecoder.receive)
          "The next decoded frame (in the VPU's dma-buf), or None at the end")
      .def(
          "read_packet",
          [](rcdl::MediaReader& r) -> nb::object {
            rcdl::MediaPacket p;
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = r.readPacket(p);
            }
            if (!got) return nb::none();
            return nb::make_tuple(nb::bytes(reinterpret_cast<const char*>(p.data.data()), p.data.size()), p.pts_us,
                                  p.key);
          },
          "The next compressed access unit, not decoded: (bytes, pts_us, key), or None at the end")
      .def("stop", &rcdl::MediaReader::stop, "Make a read() in another thread return None soon")
      .def("__iter__", [](nb::handle self) { return self; })
      .def("__next__",
           [](rcdl::MediaReader& r) -> std::unique_ptr<rcdl::VideoFrame> {
             auto f = std::make_unique<rcdl::VideoFrame>();
             bool got;
             {
               nb::gil_scoped_release nogil;
               got = r.read(*f);
             }
             if (!got) throw nb::stop_iteration();
             return f;
           },
           nb::keep_alive<0, 1>())
      .def_prop_ro("info",
                   [](const rcdl::MediaReader& r) {
                     const rcdl::MediaInfo& i = r.info();
                     nb::dict d;
                     d["url"] = i.url;
                     d["container"] = i.container;
                     d["codec"] = std::string(rcdl::codecName(i.codec));
                     d["width"] = i.width;
                     d["height"] = i.height;
                     d["fps"] = i.fps;
                     d["duration_s"] = i.duration_s;
                     d["live"] = i.live;
                     d["yuv_range"] = std::string(rcdl::yuvRangeName(i.yuv_range));
                     d["yuv_matrix"] = std::string(rcdl::yuvMatrixName(i.yuv_matrix));
                     d["extradata"] = nb::bytes(reinterpret_cast<const char*>(i.extradata.data()), i.extradata.size());
                     return d;
                   })
      .def_prop_ro("reconnects", &rcdl::MediaReader::reconnects)
      .def_prop_ro("last_error", &rcdl::MediaReader::lastError)
      .def_prop_ro("packets", &rcdl::MediaReader::packets)
      .def_prop_ro("frames", &rcdl::MediaReader::frames)
      .def_prop_ro("uses_software", &rcdl::MediaReader::usesSoftware, "Is the video decoded on the CPU?")
      .def_prop_ro("dropped", &rcdl::MediaReader::dropped,
                   "Pictures left out because the decoder marked them as damaged");

  nb::class_<PyMediaWriter>(m, "MediaWriter")
      .def(
          "__init__",
          [](PyMediaWriter* self, const std::string& url, const std::string& codec, int width, int height,
             double fps, nb::bytes extradata, const std::string& format,
             const std::map<std::string, std::string>& options, int timeout_ms) {
            rcdl::VideoCodec c;
            if (!rcdl::codecFromExtension("x." + codec, &c)) throw std::invalid_argument("unknown codec: " + codec);
            const auto* e = reinterpret_cast<const std::uint8_t*>(extradata.c_str());
            rcdl::MediaWriterConfig cfg;
            cfg.format = format;
            cfg.options = options;
            cfg.timeout_ms = timeout_ms;
            new (self) PyMediaWriter(url, c, width, height, fps, std::vector<std::uint8_t>(e, e + extradata.size()), cfg);
          },
          "url"_a, "codec"_a = "h264", "width"_a = 0, "height"_a = 0, "fps"_a = 30.0, "extradata"_a = nb::bytes(""),
          "format"_a = "", "options"_a = std::map<std::string, std::string>(), "timeout_ms"_a = 0,
          "Encoded video into a file (.mp4, .mkv, .ts, ...) or onto the network (rtsp://, rtmp://, srt://). "
          "timeout_ms: how long opening, a write or close() may wait for the network before it fails; 0: without end")
      .def(
          "write",
          [](PyMediaWriter& w, nb::bytes data, std::int64_t pts_us, bool key) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(data.c_str());
            const std::size_t n = data.size();
            nb::gil_scoped_release nogil;
            w.write(p, n, pts_us, key);
          },
          "data"_a, "pts_us"_a, "key"_a = false, "One access unit (an encoder's packet); pts in microseconds")
      .def("close", [](PyMediaWriter& w) { w.close(); }, nb::call_guard<nb::gil_scoped_release>(),
           "Finish the file / end the stream")
      .def("__enter__", [](nb::handle self) { return self; })
      .def("__exit__", [](PyMediaWriter& w, nb::handle, nb::handle, nb::handle) {
             nb::gil_scoped_release nogil;
             w.close();
           },
           "exc_type"_a.none(), "exc"_a.none(), "tb"_a.none())
      .def_prop_ro("packets", [](const PyMediaWriter& w) { return w.packets(); });

  nb::class_<rcdl::VideoDecoder>(m, "VideoDecoder")
      .def(
          "__init__",
          [](rcdl::VideoDecoder* self, const std::string& codec, const std::string& fmt,
             bool split_parse, bool external_buffers, int buffer_count, int extra_buffers,
             const std::string& pool_heap, bool immediate_out, std::optional<bool> fast_first_frame,
             bool software_fallback) {
            rcdl::VideoDecConfig c;
            c.codec = codecFromName(codec);
            c.format = formatFromName(fmt);
            c.split_parse = split_parse;
            c.external_buffers = external_buffers;
            c.buffer_count = buffer_count;
            c.extra_buffers = extra_buffers;
            c.pool_heap = heapFromName(pool_heap);
            c.immediate_out = immediate_out;
            c.fast_first_frame = fast_first_frame;
            c.software_fallback = software_fallback;
            new (self) rcdl::VideoDecoder(c);
          },
          "codec"_a = "h264", "format"_a = "nv12", "split_parse"_a = true,
          "external_buffers"_a = true, "buffer_count"_a = 0, "extra_buffers"_a = 4,
          "pool_heap"_a = "system", "immediate_out"_a = false, "fast_first_frame"_a = nb::none(),
          "software_fallback"_a = true,
          "pool_heap: dma-heap for the frame pool; \"system-dma32\" keeps frames below 4 GB so "
          "the RGA2 core can draw on them (VideoFrame.draw_rects(backend=\"rga\")). "
          "immediate_out: every picture as soon as it is decoded, in decoding order. "
          "fast_first_frame: the first picture at once (None: on for H.264, off for H.265). "
          "software_fallback: decode on the CPU what the VPU cannot (small AV1 / VP9, monochrome AV1, large VP8)")
      .def(
          "feed",
          [](rcdl::VideoDecoder& d, nb::bytes data, std::uint64_t pts_us, int timeout_ms) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(data.c_str());
            const std::size_t n = data.size();
            nb::gil_scoped_release nogil;
            return d.feed(p, n, pts_us, timeout_ms);
          },
          "data"_a, "pts_us"_a = 0, "timeout_ms"_a = 20,
          "Queue compressed bytes; False means the input queue is full — drain and retry")
      // keep_alive<0, 1>: the frame owns an MppFrame whose BUFFER belongs to the
      // decoder's group. Letting Python collect the decoder while a frame is
      // still referenced would destroy the group first, and the frame's
      // destructor would then release a buffer into freed MPP state.
      .def("receive", &receiveFrame<rcdl::VideoDecoder>, "timeout_ms"_a = 0,
           nb::keep_alive<0, 1>(), "Next decoded frame in display order, or None")
      .def(
          "flush",
          [](rcdl::VideoDecoder& d) {
            auto f = std::make_unique<rcdl::VideoFrame>();
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = d.flush(*f);
            }
            return got ? std::move(f) : nullptr;
          },
          nb::keep_alive<0, 1>(),
          "End the stream, then drain what is left — call until it returns None")
      .def("feed_end_of_stream", &rcdl::VideoDecoder::feedEndOfStream)
      .def("grow_for_speed", &rcdl::VideoDecoder::growForSpeed, "on"_a,
           "May the decoder add frame buffers only to be faster (default: yes)? False saves memory and memory "
           "bandwidth when you take pictures more slowly than the VPU can make them")
      .def("reset", &rcdl::VideoDecoder::reset, nb::call_guard<nb::gil_scoped_release>(),
           "Discard what is queued and buffered, for seeking; frames already handed out stay valid")
      .def_prop_ro("width", &rcdl::VideoDecoder::width)
      .def_prop_ro("height", &rcdl::VideoDecoder::height)
      .def_prop_ro("width_stride", &rcdl::VideoDecoder::widthStride)
      .def_prop_ro("height_stride", &rcdl::VideoDecoder::heightStride)
      .def_prop_ro("pool_heap",
                   [](const rcdl::VideoDecoder& d) { return std::string(rcdl::DmaBuf::heapName(d.poolHeap())); },
                   "The heap the external frame pool came from (after any fallback)")
      .def_prop_ro("uses_software", &rcdl::VideoDecoder::usesSoftware,
                   "Is this stream decoded on the CPU? Known once its first key picture has been fed")
      .def_prop_ro("frames_decoded", &rcdl::VideoDecoder::framesDecoded)
      .def_prop_ro("frames_dropped", &rcdl::VideoDecoder::framesDropped,
                   "Pictures not handed out because the decoder marked them as damaged")
      .def_prop_ro("end_of_stream", &rcdl::VideoDecoder::endOfStream)
      .def_prop_ro("using_external_buffers", &rcdl::VideoDecoder::usingExternalBuffers)
      .def_prop_ro("codec",
                   [](const rcdl::VideoDecoder& d) { return std::string(pyCodecName(d.codec())); });

  nb::class_<rcdl::VideoEncoder>(m, "VideoEncoder")
      .def(
          "__init__",
          [](rcdl::VideoEncoder* self, int width, int height, const std::string& codec,
             const std::string& fmt, int fps, int bitrate_kbps, int gop, const std::string& rc,
             int qp, int profile, const StudioRange& studio_range, const std::string& matrix) {
            rcdl::VideoEncConfig c;
            c.yuv = yuvFromArgs(studio_range, matrix);
            c.codec = codecFromName(codec);
            c.width = width;
            c.height = height;
            c.format = formatFromName(fmt);
            c.fps = fps;
            c.bitrate_kbps = bitrate_kbps;
            c.gop = gop;
            c.rc = rcFromName(rc);
            c.qp = qp;
            c.profile = profile;
            new (self) rcdl::VideoEncoder(c);
          },
          "width"_a, "height"_a, "codec"_a = "h264", "format"_a = "nv12", "fps"_a = 30,
          "bitrate_kbps"_a = 4000, "gop"_a = 0, "rc"_a = "cbr", "qp"_a = 0, "profile"_a = 100,
          "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "studio_range / matrix: what the input's YUV is, written into the stream so that it reads back "
          "as it was (a decoded frame's own: frame.yuv_range, frame.yuv_matrix); None / "
          "\"auto\": nothing written")
      .def(
          "feed",
          [](rcdl::VideoEncoder& e, const Contig& img, int w, int h, const std::string& fmt,
             std::uint64_t pts_us, int timeout_ms, int wstride, int hstride) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride);
            nb::gil_scoped_release nogil;
            return e.feed(v, pts_us, timeout_ms);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "nv12", "pts_us"_a = 0, "timeout_ms"_a = 20,
          "wstride"_a = 0, "hstride"_a = 0)
      .def(
          "feed_frame",
          [](rcdl::VideoEncoder& e, const rcdl::VideoFrame& f, std::uint64_t pts_us,
             int timeout_ms) {
            nb::gil_scoped_release nogil;
            return e.feed(f.view(), pts_us, timeout_ms);
          },
          "frame"_a, "pts_us"_a = 0, "timeout_ms"_a = 20,
          "Read the decoded frame in place when its format and stride are supported")
      .def("receive", &receivePacket<rcdl::VideoEncoder>, "timeout_ms"_a = 0,
           "Next compressed packet as bytes, or None")
      .def(
          "flush",
          [](rcdl::VideoEncoder& e) -> nb::object {
            std::vector<std::uint8_t> out;
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = e.flush(out);
            }
            if (!got) return nb::none();
            return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size());
          })
      .def("feed_end_of_stream", &rcdl::VideoEncoder::feedEndOfStream)
      .def_prop_ro("extra_data",
                   [](const rcdl::VideoEncoder& e) {
                     const auto& x = e.extraData();
                     return nb::bytes(reinterpret_cast<const char*>(x.data()), x.size());
                   })
      .def_prop_ro("frames_encoded", &rcdl::VideoEncoder::framesEncoded)
      .def_prop_ro("last_packet_was_keyframe", &rcdl::VideoEncoder::lastPacketWasKeyframe,
                   "Whether the packet receive() / flush() gave last holds a key frame (MediaWriter's `key`)")
      .def_prop_ro("width", &rcdl::VideoEncoder::width)
      .def_prop_ro("height", &rcdl::VideoEncoder::height)
      .def_prop_ro("codec",
                   [](const rcdl::VideoEncoder& e) { return std::string(pyCodecName(e.codec())); });

  nb::class_<rcdl::JpegEncoder>(m, "JpegEncoder")
      .def(
          "__init__",
          [](rcdl::JpegEncoder* self, int width, int height, const std::string& fmt, int quality) {
            new (self) rcdl::JpegEncoder(width, height, formatFromName(fmt), quality);
          },
          "width"_a, "height"_a, "format"_a = "nv12", "quality"_a = 80)
      .def(
          "encode",
          [](rcdl::JpegEncoder& j, const Contig& img, int w, int h, const std::optional<std::string>& fmt,
             int wstride, int hstride) {
            // The encoder already knows its size and format; -1 and None mean "use them",
            // so a caller does not have to repeat what it passed to the constructor.
            if (w <= 0) w = j.width();
            if (h <= 0) h = j.height();
            const rcdl::ImageView v =
                viewFromArray(img, w, h, fmt ? *fmt : std::string(pyFormatName(j.format())), wstride, hstride);
            std::vector<std::uint8_t> out;
            {
              nb::gil_scoped_release nogil;
              out = j.encode(v);
            }
            return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size());
          },
          "image"_a, "w"_a = -1, "h"_a = -1, "fmt"_a = nb::none(), "wstride"_a = 0,
          "hstride"_a = 0, "One image as a JPEG file (bytes); fmt: what the encoder was made for")
      .def(
          "encode_frame",
          [](rcdl::JpegEncoder& j, const rcdl::VideoFrame& f) {
            std::vector<std::uint8_t> out;
            {
              nb::gil_scoped_release nogil;
              out = j.encode(f.view());
            }
            return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size());
          },
          "frame"_a, "Read the decoded frame in place when its format and stride are supported");

  nb::class_<rcdl::JpegDecoder>(m, "JpegDecoder")
      .def(
          "__init__",
          [](rcdl::JpegDecoder* self, const std::string& fmt) {
            new (self) rcdl::JpegDecoder(formatFromName(fmt));
          },
          "format"_a = "nv12")
      .def(
          "decode",
          [](rcdl::JpegDecoder& j, nb::bytes data) -> std::unique_ptr<rcdl::VideoFrame> {
            auto f = std::make_unique<rcdl::VideoFrame>();
            const auto* p = reinterpret_cast<const std::uint8_t*>(data.c_str());
            const std::size_t n = data.size();
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = j.decode(p, n, *f);
            }
            return got ? std::move(f) : nullptr;
          },
          "data"_a, nb::keep_alive<0, 1>(),
          "Decode a JPEG file into a dma-buf frame, or None if the VPU refused it");

  // --- async video detection pipeline -------------------------------------------
  //
  // The whole VPU -> RGA -> NPU path behind two calls. A Python driver that only
  // pumps bytes and takes detections runs at the C++ pipeline's speed, because
  // every stage — decode, letterbox, infer — is a C++ thread with the GIL
  // released; Python never sees a frame.
  nb::class_<rcdl::AsyncVideoDetectionPipeline>(m, "AsyncVideoDetectionPipeline")
      .def(
          "__init__",
          [](rcdl::AsyncVideoDetectionPipeline* self, nb::handle engine_arg,
             const std::string& codec, const std::string& model_input, float conf_thresh,
             float iou_thresh, int max_dets, int num_classes, bool apply_sigmoid,
             std::uint8_t pad, const std::string& backend, int workers, bool pin_cores,
             int reorder_depth, int queue_depth, bool external_buffers, int extra_buffers,
             const std::string& pool_heap, bool immediate_out, std::optional<bool> fast_first_frame, int prepared,
             int letterbox_threads) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::PipelineConfig cfg;
            cfg.model_input = formatFromName(model_input);
            cfg.pad_value = pad;
            cfg.backend = backendFromName(backend);
            cfg.detect.conf_thresh = cfg.ltrb.conf_thresh = conf_thresh;
            cfg.detect.iou_thresh = cfg.ltrb.iou_thresh = iou_thresh;
            cfg.detect.max_dets = cfg.ltrb.max_dets = max_dets;
            cfg.detect.num_classes = cfg.ltrb.num_classes = num_classes;
            cfg.detect.apply_sigmoid = cfg.ltrb.apply_sigmoid = apply_sigmoid;
            rcdl::VideoDecConfig dec;
            dec.codec = codecFromName(codec);
            dec.external_buffers = external_buffers;
            dec.extra_buffers = extra_buffers;
            dec.pool_heap = heapFromName(pool_heap);
            dec.immediate_out = immediate_out;
            dec.fast_first_frame = fast_first_frame;
            rcdl::VideoAsyncConfig vcfg;
            vcfg.async.workers = workers;
            vcfg.async.pin_cores = pin_cores;
            vcfg.async.reorder_depth = reorder_depth;
            vcfg.async.prepared = prepared;
            vcfg.queue_depth = queue_depth;
            vcfg.letterbox_threads = letterbox_threads;
            new (self) rcdl::AsyncVideoDetectionPipeline(engine, cfg, dec, vcfg);
          },
          "engine"_a, "codec"_a = "h264", "model_input"_a = "rgb888", "conf_thresh"_a = 0.25f,
          "iou_thresh"_a = 0.45f, "max_dets"_a = 300, "num_classes"_a = 80,
          "apply_sigmoid"_a = false, "pad"_a = std::uint8_t(114), "backend"_a = "auto",
          "workers"_a = 0, "pin_cores"_a = true, "reorder_depth"_a = 0, "queue_depth"_a = 2,
          "external_buffers"_a = true, "extra_buffers"_a = 4, "pool_heap"_a = "system",
          "immediate_out"_a = false, "fast_first_frame"_a = nb::none(), "prepared"_a = -1,
          "letterbox_threads"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "submit",
          [](rcdl::AsyncVideoDetectionPipeline& p, nb::bytes data, int timeout_ms) {
            const auto* d = reinterpret_cast<const std::uint8_t*>(data.c_str());
            const std::size_t n = data.size();
            nb::gil_scoped_release nogil;
            return p.submit(d, n, timeout_ms);
          },
          "data"_a, "timeout_ms"_a = 20,
          "Feed compressed bytes; False means back-pressure (drain and retry the SAME "
          "bytes) unless .finished")
      .def(
          "next",
          [](rcdl::AsyncVideoDetectionPipeline& p) -> nb::object {
            std::vector<rcdl::Detection> dets;
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = p.next(dets);
            }
            return got ? nb::cast(dets) : nb::none();
          },
          "Next frame's detections in display order, blocking; None once drained")
      .def(
          "try_next",
          [](rcdl::AsyncVideoDetectionPipeline& p) -> nb::object {
            std::vector<rcdl::Detection> dets;
            bool got;
            {
              nb::gil_scoped_release nogil;
              got = p.tryNext(dets);
            }
            return got ? nb::cast(dets) : nb::none();
          },
          "Non-blocking next(): None when nothing is ready yet")
      .def("finish", &rcdl::AsyncVideoDetectionPipeline::finish,
           nb::call_guard<nb::gil_scoped_release>(),
           "End of stream: flush the decoder's reorder tail, then drain with next()")
      .def_prop_ro("finished", &rcdl::AsyncVideoDetectionPipeline::finished)
      .def_prop_ro("pts_us", &rcdl::AsyncVideoDetectionPipeline::lastPtsUs,
                   "Presentation timestamp of the last delivered result")
      .def_prop_ro("frame_index", &rcdl::AsyncVideoDetectionPipeline::lastFrameIndex,
                   "Decoder frame index of the last delivered result")
      .def_prop_ro("letterbox", [](const rcdl::AsyncVideoDetectionPipeline& p) {
        return lbToTuple(p.lastLetterbox());
      })
      .def_prop_ro("width", &rcdl::AsyncVideoDetectionPipeline::width)
      .def_prop_ro("height", &rcdl::AsyncVideoDetectionPipeline::height)
      .def_prop_ro("frames_decoded", &rcdl::AsyncVideoDetectionPipeline::framesDecoded)
      .def_prop_ro("using_external_buffers",
                   &rcdl::AsyncVideoDetectionPipeline::usingExternalBuffers)
      .def_prop_ro("workers", &rcdl::AsyncVideoDetectionPipeline::workers)
      .def_prop_ro("head", [](const rcdl::AsyncVideoDetectionPipeline& p) {
        return std::string(rcdl::headName(p.head()));
      })
      .def_prop_ro("profile", [](const rcdl::AsyncVideoDetectionPipeline& p) {
        const rcdl::StageProfile s = p.profile();
        return nb::make_tuple(s.decodePerFrame(), s.preprocPerFrame(), s.inferPerFrame(),
                              s.postprocPerFrame(), s.frames);
      }, "(decode_ms, preproc_ms, infer_ms, postproc_ms, frames) averaged per frame");

  // --- tracking -----------------------------------------------------------------
  nb::class_<rcdl::Track>(m, "Track")
      .def(
          "__init__",
          [](rcdl::Track* self, int id, float x1, float y1, float x2, float y2, float score, int class_id) {
            new (self) rcdl::Track{id, x1, y1, x2, y2, score, class_id};
          },
          "track_id"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "score"_a = 1.0f, "class_id"_a = 0,
          "A track of another tracker, for TrackHistory, LineCounter and ZoneCounter")
      .def_ro("track_id", &rcdl::Track::track_id)
      .def_ro("x1", &rcdl::Track::x1)
      .def_ro("y1", &rcdl::Track::y1)
      .def_ro("x2", &rcdl::Track::x2)
      .def_ro("y2", &rcdl::Track::y2)
      .def_ro("score", &rcdl::Track::score)
      .def_ro("class_id", &rcdl::Track::class_id)
      .def("__repr__", [](const rcdl::Track& t) {
        char buf[144];
        std::snprintf(buf, sizeof(buf),
                      "Track(id=%d cls=%d score=%.3f box=[%.1f,%.1f,%.1f,%.1f])", t.track_id,
                      t.class_id, t.score, t.x1, t.y1, t.x2, t.y2);
        return std::string(buf);
      });

  nb::class_<rcdl::TrackPrediction>(m, "TrackPrediction")
      .def_ro("track_id", &rcdl::TrackPrediction::track_id)
      .def_ro("class_id", &rcdl::TrackPrediction::class_id)
      .def_ro("x1", &rcdl::TrackPrediction::x1)
      .def_ro("y1", &rcdl::TrackPrediction::y1)
      .def_ro("x2", &rcdl::TrackPrediction::x2)
      .def_ro("y2", &rcdl::TrackPrediction::y2)
      .def_ro("vx", &rcdl::TrackPrediction::vx, "Of the box's centre, pixels per second")
      .def_ro("vy", &rcdl::TrackPrediction::vy)
      .def_ro("spread_x", &rcdl::TrackPrediction::spread_x,
              "How far off the centre may be, in pixels: the filter's own spread, a wide bound and not a measured error")
      .def_ro("spread_y", &rcdl::TrackPrediction::spread_y)
      .def_ro("unseen_s", &rcdl::TrackPrediction::unseen_s,
              "How long the track had not been matched at the last update; 0: matched in it");

  nb::class_<rcdl::TrackPoint>(m, "TrackPoint")
      .def_ro("x", &rcdl::TrackPoint::x)
      .def_ro("y", &rcdl::TrackPoint::y)
      .def_ro("time_us", &rcdl::TrackPoint::time_us)
      .def_ro("gap", &rcdl::TrackPoint::gap,
              "The track was missing in an update between the point before and this one");

  nb::class_<rcdl::TrackHistory>(m, "TrackHistory")
      .def(
          "__init__",
          [](rcdl::TrackHistory* self, const std::string& anchor, int max_points, double max_age_s) {
            new (self) rcdl::TrackHistory({anchorFrom(anchor), max_points, max_age_s});
          },
          "anchor"_a = "bottom_center", "max_points"_a = 64, "max_age_s"_a = 2.0,
          "The latest points of every track, `max_points` at most and none older than `max_age_s`. `anchor` "
          "is the point of the box: \"bottom_center\" or \"center\"")
      .def("update", &rcdl::TrackHistory::update, "tracks"_a, "time_us"_a,
           "Take a frame's tracks (also when there are none) and its time")
      .def("path", &rcdl::TrackHistory::path, "track_id"_a, "A track's TrackPoints, oldest first; [] for an unknown id")
      .def("ids", &rcdl::TrackHistory::ids, "The ids that have a path")
      .def_prop_ro("now_us", &rcdl::TrackHistory::nowUs, "The last update's time, on the scale of TrackPoint.time_us")
      .def("reset", &rcdl::TrackHistory::reset);

  nb::class_<rcdl::LineCrossing>(m, "LineCrossing")
      .def_ro("track_id", &rcdl::LineCrossing::track_id)
      .def_ro("class_id", &rcdl::LineCrossing::class_id)
      .def_prop_ro("direction",
                   [](const rcdl::LineCrossing& c) { return c.direction == rcdl::LineDirection::kIn ? "in" : "out"; })
      .def_ro("x", &rcdl::LineCrossing::x)
      .def_ro("y", &rcdl::LineCrossing::y)
      .def_ro("time_us", &rcdl::LineCrossing::time_us);
  nb::class_<rcdl::LineCounts>(m, "LineCounts")
      .def_ro("in_", &rcdl::LineCounts::in)
      .def_ro("out", &rcdl::LineCounts::out)
      .def("__repr__", [](const rcdl::LineCounts& c) {
        return "LineCounts(in_=" + std::to_string(c.in) + ", out=" + std::to_string(c.out) + ")";
      });
  nb::class_<rcdl::LineCounter>(m, "LineCounter")
      .def(
          "__init__",
          [](rcdl::LineCounter* self, std::pair<float, float> a, std::pair<float, float> b, const std::string& anchor,
             float margin, double forget_after_s) {
            new (self) rcdl::LineCounter(pointFrom(a), pointFrom(b), countingConfig(anchor, margin, forget_after_s));
          },
          "a"_a, "b"_a, "anchor"_a = "bottom_center", "margin"_a = 0.05f, "forget_after_s"_a = 2.0,
          "Count the tracks crossing the segment from `a` to `b`, (x, y) each. \"in\" is from its right side to "
          "its left, looking from a to b: upwards over a line drawn from left to right. A track has changed "
          "sides once it is `margin` box sizes beyond the line")
      .def("update", &rcdl::LineCounter::update, "tracks"_a, "time_us"_a,
           "Take a frame's tracks (also when there are none) and its time; returns its LineCrossings")
      .def_prop_ro("counts", &rcdl::LineCounter::counts)
      .def_prop_ro("counts_by_class", [](const rcdl::LineCounter& c) { return c.countsByClass(); })
      .def_prop_ro("track_count", &rcdl::LineCounter::trackCount, "Tracks remembered now")
      .def("reset", &rcdl::LineCounter::reset);

  nb::class_<rcdl::ZoneEvent>(m, "ZoneEvent")
      .def_ro("track_id", &rcdl::ZoneEvent::track_id)
      .def_ro("class_id", &rcdl::ZoneEvent::class_id)
      .def_prop_ro("type", [](const rcdl::ZoneEvent& e) { return zoneEventName(e.type); },
                   "\"entered\", \"left\", \"appeared\" (inside when first seen) or \"vanished\" (lost inside)")
      .def_ro("time_us", &rcdl::ZoneEvent::time_us)
      .def_ro("dwell_s", &rcdl::ZoneEvent::dwell_s, "How long the stay was, for \"left\" and \"vanished\"")
      .def_ro("x", &rcdl::ZoneEvent::x, "Where the track was then: on the border, or where it was seen")
      .def_ro("y", &rcdl::ZoneEvent::y);
  nb::class_<rcdl::ZoneStay>(m, "ZoneStay")
      .def_ro("track_id", &rcdl::ZoneStay::track_id)
      .def_ro("class_id", &rcdl::ZoneStay::class_id)
      .def_ro("since_us", &rcdl::ZoneStay::since_us)
      .def_ro("dwell_s", &rcdl::ZoneStay::dwell_s, "Up to when the track was last seen");
  nb::class_<rcdl::ZoneCounts>(m, "ZoneCounts")
      .def_ro("entered", &rcdl::ZoneCounts::entered)
      .def_ro("left", &rcdl::ZoneCounts::left)
      .def_ro("appeared", &rcdl::ZoneCounts::appeared)
      .def_ro("vanished", &rcdl::ZoneCounts::vanished)
      .def_ro("inside", &rcdl::ZoneCounts::inside)
      .def("__repr__", [](const rcdl::ZoneCounts& c) {
        return "ZoneCounts(entered=" + std::to_string(c.entered) + ", left=" + std::to_string(c.left) + ", appeared=" +
               std::to_string(c.appeared) + ", vanished=" + std::to_string(c.vanished) + ", inside=" +
               std::to_string(c.inside) + ")";
      });
  nb::class_<rcdl::ZoneCounter>(m, "ZoneCounter")
      .def(
          "__init__",
          [](rcdl::ZoneCounter* self, const std::vector<std::pair<float, float>>& polygon, const std::string& anchor,
             float margin, double forget_after_s) {
            std::vector<rcdl::PointF> p;
            for (const auto& c : polygon) p.push_back(pointFrom(c));
            new (self) rcdl::ZoneCounter(std::move(p), countingConfig(anchor, margin, forget_after_s));
          },
          "polygon"_a, "anchor"_a = "bottom_center", "margin"_a = 0.05f, "forget_after_s"_a = 2.0,
          "Watch a polygon, [(x, y), ...] in order: who enters and leaves, who is inside, for how long. A track "
          "has changed sides once it is `margin` box sizes beyond the border; one missing for longer than "
          "`forget_after_s` is forgotten")
      .def("update", &rcdl::ZoneCounter::update, "tracks"_a, "time_us"_a,
           "Take a frame's tracks (also when there are none) and its time; returns its ZoneEvents")
      .def("inside", &rcdl::ZoneCounter::inside, "The ZoneStays going on now")
      .def_prop_ro("counts", &rcdl::ZoneCounter::counts, "entered + appeared - left - vanished = inside")
      .def_prop_ro("counts_by_class", [](const rcdl::ZoneCounter& c) { return c.countsByClass(); })
      .def_prop_ro("track_count", &rcdl::ZoneCounter::trackCount, "Tracks remembered now")
      .def("reset", &rcdl::ZoneCounter::reset);

  m.def("track_color", [](int id) {
        const std::uint32_t c = rcdl::trackColor(id);
        return nb::make_tuple(int(c & 0xFF), int((c >> 8) & 0xFF), int((c >> 16) & 0xFF));
      }, "track_id"_a, "The (r, g, b) an Overlay draws a track in: always the same for an id");
  nb::class_<rcdl::Overlay>(m, "Overlay")
      .def(nb::init<>())
      .def(
          "add_path",
          [](rcdl::Overlay& o, const std::vector<rcdl::TrackPoint>& path, nb::handle color, float thickness,
             double fade_s, std::int64_t now_us) { o.addPath(path, abgrFrom(color), thickness, fade_s, now_us); },
          "path"_a, "color"_a, "thickness"_a = 3.0f, "fade_s"_a = 0.0, "now_us"_a = 0,
          "A path; it fades out over the `fade_s` seconds before `now_us` (0: opaque)")
      .def("add_paths", &rcdl::Overlay::addPaths, "history"_a, "thickness"_a = 3.0f,
           "Every path of a TrackHistory in its track's colour, fading out over its max_age_s")
      .def(
          "add_line",
          [](rcdl::Overlay& o, const rcdl::LineCounter& l, nb::handle color, float thickness, int text_scale) {
            o.addLine(l, abgrFrom(color), thickness, text_scale);
          },
          "line"_a, "color"_a = nb::make_tuple(255, 215, 0), "thickness"_a = 3.0f, "text_scale"_a = 3,
          "A LineCounter's line, an arrow for the way in, and its counts")
      .def(
          "add_zone",
          [](rcdl::Overlay& o, const rcdl::ZoneCounter& z, nb::handle color, float thickness, int text_scale) {
            o.addZone(z, abgrFrom(color), thickness, text_scale);
          },
          "zone"_a, "color"_a = nb::make_tuple(0, 176, 255), "thickness"_a = 3.0f, "text_scale"_a = 3,
          "A ZoneCounter's border and how many are inside")
      .def(
          "add_text",
          [](rcdl::Overlay& o, const std::string& text, float x, float y, nb::handle color, int scale) {
            o.addText(text, x, y, abgrFrom(color), scale);
          },
          "text"_a, "x"_a, "y"_a, "color"_a = nb::make_tuple(255, 255, 255), "scale"_a = 2,
          "Text at (x, y), its top left corner; digits, capitals and simple punctuation")
      .def_prop_ro("empty", &rcdl::Overlay::empty)
      .def("clear", &rcdl::Overlay::clear)
      .def("_lines", [](const rcdl::Overlay& o) {
        nb::list out;
        for (const auto& l : o.lines()) {
          nb::list pts;
          for (const auto& p : l.points) pts.append(nb::make_tuple(p.x, p.y));
          out.append(nb::make_tuple(pts, l.opacity, l.abgr, l.thickness, l.closed));
        }
        return out;
      });
  m.def(
      "draw_overlay",
      [](nb::ndarray<nb::numpy, std::uint8_t, nb::c_contig, nb::device::cpu> img, int w, int h, const std::string& fmt,
         const rcdl::Overlay& overlay) {
        const rcdl::ImageView v = rcdl::hostView(img.data(), w, h, formatFromName(fmt));
        if (img.size() < v.bytes()) throw std::invalid_argument("draw_overlay: the array is smaller than " + v.describe());
        nb::gil_scoped_release nogil;
        rcdl::drawOverlay(v, overlay);
      },
      "image"_a, "w"_a, "h"_a, "fmt"_a, "overlay"_a);

  nb::class_<rcdl::BoostConfig>(m, "BoostConfig")
      .def(nb::init<>())
      .def_rw("rich_similarity", &rcdl::BoostConfig::rich_similarity)
      .def_rw("soft_biou", &rcdl::BoostConfig::soft_biou)
      .def_rw("boost_detections", &rcdl::BoostConfig::boost_detections)
      .def_rw("lambda_iou", &rcdl::BoostConfig::lambda_iou)
      .def_rw("lambda_mhd", &rcdl::BoostConfig::lambda_mhd)
      .def_rw("lambda_shape", &rcdl::BoostConfig::lambda_shape)
      .def_rw("min_iou", &rcdl::BoostConfig::min_iou)
      .def_rw("dlo_alpha", &rcdl::BoostConfig::dlo_alpha)
      .def_rw("vt_start", &rcdl::BoostConfig::vt_start)
      .def_rw("vt_end", &rcdl::BoostConfig::vt_end)
      .def_rw("vt_steps", &rcdl::BoostConfig::vt_steps)
      .def_rw("duo", &rcdl::BoostConfig::duo)
      .def_rw("duo_iou", &rcdl::BoostConfig::duo_iou);

  nb::class_<rcdl::ByteTrackConfig>(m, "ByteTrackConfig")
      .def(nb::init<>())
      .def_rw("track_thresh", &rcdl::ByteTrackConfig::track_thresh)
      .def_rw("high_thresh", &rcdl::ByteTrackConfig::high_thresh)
      .def_rw("match_thresh", &rcdl::ByteTrackConfig::match_thresh)
      .def_rw("track_buffer", &rcdl::ByteTrackConfig::track_buffer)
      .def_rw("frame_rate", &rcdl::ByteTrackConfig::frame_rate)
      .def_rw("proximity_thresh", &rcdl::ByteTrackConfig::proximity_thresh)
      .def_rw("appearance_thresh", &rcdl::ByteTrackConfig::appearance_thresh)
      .def_rw("ema_alpha", &rcdl::ByteTrackConfig::ema_alpha)
      .def_rw("boost", &rcdl::ByteTrackConfig::boost);

  nb::class_<rcdl::ByteTracker>(m, "ByteTracker")
      .def(nb::init<rcdl::ByteTrackConfig>(), "config"_a = rcdl::ByteTrackConfig())
      .def(
          "update",
          [](rcdl::ByteTracker& t, const std::vector<rcdl::Detection>& dets,
             const std::vector<std::vector<float>>& embeddings, std::optional<std::int64_t> time_us) {
            if (time_us) return embeddings.empty() ? t.updateAt(*time_us, dets) : t.updateAt(*time_us, dets, embeddings);
            if (embeddings.empty()) return t.update(dets);
            return t.update(dets, embeddings);
          },
          "detections"_a, "embeddings"_a = std::vector<std::vector<float>>(), "time_us"_a = nb::none(),
          "Advance one frame; returns the active tracks. `embeddings` runs parallel to "
          "`detections` (an empty entry means geometry-only for that detection). `time_us` is the "
          "frame's time (VideoFrame.pts_us): tracks then move by the time that has really passed, for "
          "streams whose frames do not come evenly or are dropped; without it every call is one frame")
      .def("predict", &rcdl::ByteTracker::predict, "ahead_s"_a, "include_lost"_a = false,
           "Where the active tracks will be `ahead_s` seconds (0 to 60) after the last update, if they go on "
           "as they move now: TrackPredictions. n frames are n / frame_rate. With `include_lost` also the "
           "tracks being kept without a match")
      .def(
          "apply_camera_motion",
          [](rcdl::ByteTracker& t, const std::vector<float>& affine) {
            if (affine.size() != 6) {
              throw std::invalid_argument("apply_camera_motion: expected a row-major 2x3 matrix");
            }
            t.applyCameraMotion(affine.data());
          },
          "affine"_a, "Warp every tracklet by a previous->current 2x3 affine before update()")
      .def("reset", &rcdl::ByteTracker::reset);

  // TrackingPipeline — detection + ByteTrack (+ optional ReID) in one object.
  // Bound after ByteTracker because it is the composition of it and
  // DetectionPipeline, and because `reid` being optional is the whole point:
  // pass a second Engine and association gains an appearance term.
  nb::class_<rcdl::TrackingPipeline>(m, "TrackingPipeline")
      .def(
          "__init__",
          [](rcdl::TrackingPipeline* self, nb::handle engine_arg, nb::handle reid_arg,
             const std::string& model_input, float conf_thresh, float iou_thresh, int max_dets,
             int num_classes, bool apply_sigmoid, std::uint8_t pad, const std::string& backend,
             const rcdl::ByteTrackConfig& track_cfg, float reid_min_score, int reid_max_crops) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::PipelineConfig cfg;
            cfg.model_input = formatFromName(model_input);
            cfg.pad_value = pad;
            cfg.backend = backendFromName(backend);
            cfg.detect.conf_thresh = cfg.ltrb.conf_thresh = conf_thresh;
            cfg.detect.iou_thresh = cfg.ltrb.iou_thresh = iou_thresh;
            cfg.detect.max_dets = cfg.ltrb.max_dets = max_dets;
            cfg.detect.num_classes = cfg.ltrb.num_classes = num_classes;
            cfg.detect.apply_sigmoid = cfg.ltrb.apply_sigmoid = apply_sigmoid;
            if (reid_arg.is_none()) {
              new (self) rcdl::TrackingPipeline(engine, cfg, track_cfg);
              return;
            }
            rcdl::TrackingReidConfig rcfg;
            rcfg.min_score = reid_min_score;
            rcfg.max_crops = reid_max_crops;
            new (self) rcdl::TrackingPipeline(engine, engineFrom(reid_arg), cfg, track_cfg, rcfg);
          },
          "engine"_a, "reid"_a = nb::none(), "model_input"_a = "rgb888", "conf_thresh"_a = 0.25f,
          "iou_thresh"_a = 0.45f, "max_dets"_a = 300, "num_classes"_a = 80,
          "apply_sigmoid"_a = false, "pad"_a = std::uint8_t(114), "backend"_a = "auto",
          "track_config"_a = rcdl::ByteTrackConfig(), "reid_min_score"_a = 0.5f,
          "reid_max_crops"_a = 32,
          // Both Engines must outlive the pipeline: it holds them by reference.
          nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def(
          "process",
          [](rcdl::TrackingPipeline& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix, std::optional<std::int64_t> time_us) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // preproc + NPU infer + decode + assoc (+ ReID)
            return time_us ? p.processAt(*time_us, v) : p.process(v);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "time_us"_a = nb::none(),
          "Detect and associate one frame; returns this frame's Tracks in source pixels. `time_us` as in "
          "ByteTracker.update")
      .def(
          "process_frame",
          [](rcdl::TrackingPipeline& p, rcdl::VideoFrame& f, std::optional<std::int64_t> time_us) {
            nb::gil_scoped_release nogil;
            return time_us ? p.processAt(*time_us, f) : p.process(f);
          },
          "frame"_a, "time_us"_a = nb::none(),
          "Pass `time_us=frame.pts_us` for a camera or whenever frames are left out: without it "
          "every frame counts as one step, whatever its time. Track on a decoded VideoFrame. With ReID on, the frame is mapped so the "
          "CPU can read the crops; geometry-only tracking never touches it")
      .def("reset", &rcdl::TrackingPipeline::reset,
           "Drop every tracklet and restart ids at 1 (e.g. on a stream cut)")
      .def_prop_ro("last_detections", &rcdl::TrackingPipeline::lastDetections,
                   "This frame's detections BEFORE association")
      .def_prop_ro("tracker", &rcdl::TrackingPipeline::tracker, nb::rv_policy::reference_internal,
                   "The ByteTracker inside, for predict()")
      .def_prop_ro("has_reid", &rcdl::TrackingPipeline::hasReid)
      .def_prop_ro("last_embed_count", &rcdl::TrackingPipeline::lastEmbedCount,
                   "Crops embedded on the last frame (0 without ReID) — this is the term "
                   "that makes frame time scale with crowd size")
      .def_prop_ro("letterbox", [](const rcdl::TrackingPipeline& p) {
        return lbToTuple(p.lastLetterbox());
      })
      .def_prop_ro("profile", [](const rcdl::TrackingPipeline& p) {
        const auto& s = p.profile();
        return nb::make_tuple(s.preprocPerFrame(), s.inferPerFrame(), s.postprocPerFrame(),
                              s.frames);
      }, "(preproc_ms, infer_ms, postproc_ms, frames) of the DETECTION half, per frame");

  m.def(
      "normalize_embedding",
      [](const Contig& v) {
        const float* p = floatData(v, "normalize_embedding");
        return rcdl::normalizeEmbedding(p, static_cast<int>(elemCount(v)));
      },
      "vector"_a, "L2-normalize an embedding (raw model output is fine)");

  // tasks/embedding.h declares a second cosineSimilarity(const float*, const
  // float*, int), so the name is overloaded here and has to be disambiguated;
  // the sequence form is the one the Python API has always exposed.
  m.def("cosine_similarity",
        static_cast<float (*)(const std::vector<float>&, const std::vector<float>&)>(
            &rcdl::cosineSimilarity),
        "a"_a, "b"_a);

  m.def(
      "reid_preprocess",
      [](const Contig& img, float x1, float y1, float x2, float y2, const std::string& fmt,
         int out_w, int out_h, const StudioRange& studio_range,
             const std::string& matrix) {
        if (img.ndim() != 3 || img.shape(2) != 3) {
          throw std::invalid_argument("reid_preprocess: expected an (H, W, 3) uint8 array");
        }
        const int h = static_cast<int>(img.shape(0));
        const int w = static_cast<int>(img.shape(1));
        const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
        // An empty box means "the whole array" — the usual case when the caller
        // has already cropped, and what makes the box arguments optional.
        if (x2 <= x1 || y2 <= y1) {
          x1 = 0.0f;
          y1 = 0.0f;
          x2 = static_cast<float>(w);
          y2 = static_cast<float>(h);
        }
        std::vector<float> out;
        rcdl::reidPreprocess(v, x1, y1, x2, y2, out_w, out_h, rcdl::ReidConfig(), out);
        auto* buf = new float[out.size()];
        std::memcpy(buf, out.data(), out.size() * sizeof(float));
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        std::size_t shape[3] = {3, static_cast<std::size_t>(out_h),
                                static_cast<std::size_t>(out_w)};
        return nb::ndarray<nb::numpy, float>(buf, 3, shape, owner);
      },
      "image"_a, "x1"_a = 0.0f, "y1"_a = 0.0f, "x2"_a = 0.0f, "y2"_a = 0.0f,
      "fmt"_a = "bgr888", "out_w"_a = 128, "out_h"_a = 256, "studio_range"_a = nb::none(), "matrix"_a = "auto",
      "Crop and normalize a detection box into a ReID model input (CHW float32)");

  // --- classification -----------------------------------------------------------
  nb::class_<rcdl::ClsConfig>(m, "ClsConfig")
      .def(nb::init<>())
      .def_rw("top_k", &rcdl::ClsConfig::top_k)
      .def_rw("apply_softmax", &rcdl::ClsConfig::apply_softmax)
      .def("__repr__", [](const rcdl::ClsConfig& c) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "ClsConfig(top_k=%d softmax=%d)", c.top_k,
                      static_cast<int>(c.apply_softmax));
        return std::string(buf);
      });

  nb::class_<rcdl::ClsResult>(m, "ClsResult")
      .def_ro("class_id", &rcdl::ClsResult::class_id)
      .def_ro("score", &rcdl::ClsResult::score)
      .def("__repr__", [](const rcdl::ClsResult& r) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "ClsResult(cls=%d score=%.4f)", r.class_id, r.score);
        return std::string(buf);
      });

  nb::class_<rcdl::CropBox>(m, "CropBox")
      .def(nb::init<>())
      .def_rw("x", &rcdl::CropBox::x)
      .def_rw("y", &rcdl::CropBox::y)
      .def_rw("w", &rcdl::CropBox::w)
      .def_rw("h", &rcdl::CropBox::h)
      .def("__repr__", [](const rcdl::CropBox& b) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "CropBox(x=%d y=%d w=%d h=%d)", b.x, b.y, b.w, b.h);
        return std::string(buf);
      });

  m.def(
      "decode_classification",
      [](const Contig& scores, const rcdl::ClsConfig& cfg) -> std::vector<rcdl::ClsResult> {
        const float* p = floatData(scores, "decode_classification");
        if (elemCount(scores) == 0) return {};
        // The array's own shape decides the class count, so a feature map is
        // rejected instead of being read as a very long score vector.
        return rcdl::decodeClassification(p, shapeOf(scores), cfg);
      },
      "scores"_a, "config"_a = rcdl::ClsConfig(),
      "Top-k over a float32 classifier head; returns ClsResults, best first");

  m.def("class_count_from_shape", &rcdl::classCountFromShape, "shape"_a,
        "The single non-unit dimension of a classifier output shape (raises otherwise)");

  m.def("center_crop_box", &rcdl::centerCropBox, "src_w"_a, "src_h"_a, "out_w"_a, "out_h"_a,
        "crop_ratio"_a = 0.875f,
        "Source rectangle of the resize-then-centre-crop eval transform");

  m.def("load_class_labels", &rcdl::loadClassLabels, "path"_a, "strip_wnid"_a = true,
        "One class name per line, in class-index order ('nXXXXXXXX ' prefixes stripped)");

  m.def("class_label", &rcdl::classLabel, "labels"_a, "class_id"_a,
        "labels[class_id], or 'class <id>' when the table is shorter than the model");

  m.def(
      "looks_like_probabilities",
      [](const Contig& values, float tol) {
        const float* p = floatData(values, "looks_like_probabilities");
        return rcdl::looksLikeProbabilities(p, static_cast<int>(elemCount(values)), tol);
      },
      "values"_a, "tol"_a = 1e-2f, "Does this output already have the softmax inside the graph?");

  nb::class_<rcdl::Classifier>(m, "Classifier")
      .def(
          "__init__",
          [](rcdl::Classifier* self, nb::handle engine_arg, int top_k, bool apply_softmax,
             const std::string& model_input, float crop_ratio, const std::string& backend,
             int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::ClsConfig cfg;
            cfg.top_k = top_k;
            cfg.apply_softmax = apply_softmax;
            rcdl::ClsPreproc pre;
            pre.model_input = formatFromName(model_input);
            pre.crop_ratio = crop_ratio;
            pre.backend = backendFromName(backend);
            new (self) rcdl::Classifier(engine, cfg, pre, output_index);
          },
          "engine"_a, "top_k"_a = 5, "apply_softmax"_a = true, "model_input"_a = "rgb888",
          "crop_ratio"_a = 0.875f, "backend"_a = "auto", "output_index"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "classify",
          [](rcdl::Classifier& c, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA crop+resize + NPU infer + decode
            return c.classify(v);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Centre-crop, resize into the NPU input tensor, infer and decode one frame")
      .def(
          "classify_frame",
          [](rcdl::Classifier& c, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            return c.classify(f.view());
          },
          "frame"_a, "Classify a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const rcdl::Classifier& c) {
            nb::gil_scoped_release nogil;
            return c.postprocess();
          },
          "Decode the bound output as it stands (the caller ran preproc + infer)")
      .def("crop_for", &rcdl::Classifier::cropFor, "src_w"_a, "src_h"_a,
           "The source rectangle classify() would crop out of a frame this size")
      .def_prop_ro("num_classes", &rcdl::Classifier::numClasses)
      .def_prop_ro("input_width", &rcdl::Classifier::inputWidth)
      .def_prop_ro("input_height", &rcdl::Classifier::inputHeight)
      .def_prop_ro("backend", [](const rcdl::Classifier& c) {
        return std::string(rcdl::backendName(c.lastBackend()));
      });

  // --- embeddings ---------------------------------------------------------------
  nb::class_<rcdl::EmbedConfig>(m, "EmbedConfig")
      .def(nb::init<>())
      .def_rw("l2_normalize", &rcdl::EmbedConfig::l2_normalize);

  nb::class_<rcdl::EmbedMatch>(m, "EmbedMatch")
      .def_ro("index", &rcdl::EmbedMatch::index)
      .def_ro("score", &rcdl::EmbedMatch::score)
      .def_ro("label", &rcdl::EmbedMatch::label)
      .def("__repr__", [](const rcdl::EmbedMatch& e) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "EmbedMatch(index=%d score=%.4f label='%s')", e.index,
                      e.score, e.label.c_str());
        return std::string(buf);
      });

  m.def(
      "decode_embedding",
      [](const Contig& tensor, const rcdl::EmbedConfig& cfg) {
        const float* p = floatData(tensor, "decode_embedding");
        const std::vector<float> v = rcdl::decodeEmbedding(p, shapeOf(tensor), cfg);
        return ownedArray<float>(v.data(), {v.size()});
      },
      "tensor"_a, "config"_a = rcdl::EmbedConfig(),
      "One embedding vector out of a float32 model output (L2-normalized by default)");

  m.def("embedding_dim_from_shape", &rcdl::embeddingDimFromShape, "shape"_a,
        "The single non-unit dimension of an embedding output shape (raises otherwise)");

  m.def(
      "cosine_distance",
      [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) {
          throw std::invalid_argument("cosine_distance: vectors must be non-empty and equal length");
        }
        return rcdl::cosineDistance(a.data(), b.data(), static_cast<int>(a.size()));
      },
      "a"_a, "b"_a, "1 - cosine similarity, the cost a tracker's assignment wants");

  m.def(
      "euclidean_distance",
      [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) {
          throw std::invalid_argument(
              "euclidean_distance: vectors must be non-empty and equal length");
        }
        return rcdl::euclideanDistance(a.data(), b.data(), static_cast<int>(a.size()));
      },
      "a"_a, "b"_a);

  nb::class_<rcdl::EmbeddingBank>(m, "EmbeddingBank")
      .def(nb::init<>())
      .def("add", &rcdl::EmbeddingBank::add, "vector"_a, "label"_a = "",
           "Append a labelled vector; it is L2-normalized in the bank")
      .def("search", &rcdl::EmbeddingBank::search, "query"_a, "k"_a = 5,
           "Top-k cosine matches, best first")
      .def(
          "row",
          [](const rcdl::EmbeddingBank& b, int i) {
            const float* r = b.row(i);
            if (r == nullptr) throw std::out_of_range("EmbeddingBank.row: index out of range");
            return ownedArray<float>(r, {static_cast<std::size_t>(b.dim())});
          },
          "i"_a, "Entry i as a unit-norm float32 array")
      .def("label", &rcdl::EmbeddingBank::label, "i"_a)
      .def("clear", &rcdl::EmbeddingBank::clear)
      .def("__len__", &rcdl::EmbeddingBank::size)
      .def_prop_ro("dim", &rcdl::EmbeddingBank::dim);

  nb::class_<rcdl::ImageEmbedder>(m, "ImageEmbedder")
      .def(
          "__init__",
          [](rcdl::ImageEmbedder* self, nb::handle engine_arg, bool l2_normalize,
             const std::string& model_input, float box_expand, const std::string& backend,
             int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::EmbedConfig cfg;
            cfg.l2_normalize = l2_normalize;
            rcdl::EmbedPreproc pre;
            pre.model_input = formatFromName(model_input);
            pre.box_expand = box_expand;
            pre.backend = backendFromName(backend);
            new (self) rcdl::ImageEmbedder(engine, cfg, pre, output_index);
          },
          "engine"_a, "l2_normalize"_a = true, "model_input"_a = "rgb888", "box_expand"_a = 1.0f,
          "backend"_a = "auto", "output_index"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "embed",
          [](rcdl::ImageEmbedder& e, const Contig& img, int w, int h, const std::string& fmt,
             float x1, float y1, float x2, float y2, int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            std::vector<float> out;
            {
              nb::gil_scoped_release nogil;  // RGA crop+resize + NPU infer
              // An empty box means "the whole frame" — the usual case when the
              // caller has already cropped, and what makes the box optional.
              out = (x2 > x1 && y2 > y1) ? e.embed(v, x1, y1, x2, y2) : e.embed(v);
            }
            return ownedArray<float>(out.data(), {out.size()});
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "x1"_a = 0.0f, "y1"_a = 0.0f,
          "x2"_a = 0.0f, "y2"_a = 0.0f, "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Crop a box (original-image pixels) out of the frame and embed it")
      .def(
          "embed_frame",
          [](rcdl::ImageEmbedder& e, const rcdl::VideoFrame& f, float x1, float y1, float x2,
             float y2) {
            std::vector<float> out;
            {
              nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
              out = (x2 > x1 && y2 > y1) ? e.embed(f.view(), x1, y1, x2, y2) : e.embed(f.view());
            }
            return ownedArray<float>(out.data(), {out.size()});
          },
          "frame"_a, "x1"_a = 0.0f, "y1"_a = 0.0f, "x2"_a = 0.0f, "y2"_a = 0.0f,
          "Embed a box of a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const rcdl::ImageEmbedder& e) {
            std::vector<float> out;
            {
              nb::gil_scoped_release nogil;
              out = e.postprocess();
            }
            return ownedArray<float>(out.data(), {out.size()});
          },
          "Decode the bound output as it stands (the caller ran preproc + infer)")
      .def_prop_ro("dim", &rcdl::ImageEmbedder::dim)
      .def_prop_ro("input_width", &rcdl::ImageEmbedder::inputWidth)
      .def_prop_ro("input_height", &rcdl::ImageEmbedder::inputHeight)
      .def_prop_ro("backend", [](const rcdl::ImageEmbedder& e) {
        return std::string(rcdl::backendName(e.lastBackend()));
      });

  // --- instance segmentation ------------------------------------------------------
  nb::class_<rcdl::InstanceMask>(m, "InstanceMask")
      .def_ro("x1", &rcdl::InstanceMask::x1)
      .def_ro("y1", &rcdl::InstanceMask::y1)
      .def_ro("x2", &rcdl::InstanceMask::x2)
      .def_ro("y2", &rcdl::InstanceMask::y2)
      .def_ro("score", &rcdl::InstanceMask::score)
      .def_ro("class_id", &rcdl::InstanceMask::class_id)
      .def_ro("mask_x0", &rcdl::InstanceMask::mask_x0)
      .def_ro("mask_y0", &rcdl::InstanceMask::mask_y0)
      .def_ro("mask_w", &rcdl::InstanceMask::mask_w)
      .def_ro("mask_h", &rcdl::InstanceMask::mask_h)
      .def_prop_ro(
          "mask",
          [](const rcdl::InstanceMask& im) {
            // (mask_h, mask_w) uint8 0/1, covering [mask_x0, mask_x0+mask_w) x
            // [mask_y0, mask_y0+mask_h) of the SOURCE frame — empty when the
            // decoder ran with compute_masks off.
            return shapedArray<std::uint8_t>(im.mask,
                                             {static_cast<std::size_t>(std::max(0, im.mask_h)),
                                              static_cast<std::size_t>(std::max(0, im.mask_w))});
          },
          // A property's default policy is reference_internal, which nanobind
          // refuses for an ndarray that already owns its buffer through a
          // capsule — and these are copies, so the capsule IS the owner.
          nb::rv_policy::move, "The instance's binary mask as an (h, w) uint8 array")
      .def("at", &rcdl::InstanceMask::at, "x"_a, "y"_a,
           "Mask value at a SOURCE-frame pixel (0 outside the mask window)")
      .def("__repr__", [](const rcdl::InstanceMask& im) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "InstanceMask(cls=%d score=%.3f box=[%.1f,%.1f,%.1f,%.1f] mask=%dx%d@%d,%d)",
                      im.class_id, im.score, im.x1, im.y1, im.x2, im.y2, im.mask_w, im.mask_h,
                      im.mask_x0, im.mask_y0);
        return std::string(buf);
      });

  nb::class_<rcdl::InstanceSegConfig>(m, "InstanceSegConfig")
      .def(nb::init<>())
      .def_rw("num_classes", &rcdl::InstanceSegConfig::num_classes)
      .def_rw("conf_thresh", &rcdl::InstanceSegConfig::conf_thresh)
      .def_rw("iou_thresh", &rcdl::InstanceSegConfig::iou_thresh)
      .def_rw("max_dets", &rcdl::InstanceSegConfig::max_dets)
      .def_rw("strides", &rcdl::InstanceSegConfig::strides)
      .def_rw("reg_max", &rcdl::InstanceSegConfig::reg_max)
      .def_rw("channels_first", &rcdl::InstanceSegConfig::channels_first)
      .def_rw("proto_channels_first", &rcdl::InstanceSegConfig::proto_channels_first)
      .def_rw("apply_sigmoid", &rcdl::InstanceSegConfig::apply_sigmoid)
      .def_rw("mask_thresh", &rcdl::InstanceSegConfig::mask_thresh)
      .def_rw("compute_masks", &rcdl::InstanceSegConfig::compute_masks)
      .def_rw("full_frame_masks", &rcdl::InstanceSegConfig::full_frame_masks);

  m.def(
      "decode_instance_seg",
      [](const std::vector<Contig>& cls, const std::vector<Contig>& box,
         const std::vector<Contig>& mc, const std::vector<std::pair<int, int>>& grid_hw,
         const std::vector<int>& strides, const Contig& proto, const LbTuple& lb, int num_classes,
         float conf_thresh, float iou_thresh, int max_dets, int reg_max, bool channels_first,
         bool proto_channels_first, bool apply_sigmoid, float mask_thresh, bool compute_masks,
         bool full_frame_masks) {
        rcdl::InstanceSegConfig cfg;
        cfg.num_classes = num_classes;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.strides = strides;
        cfg.reg_max = reg_max;
        cfg.channels_first = channels_first;
        cfg.proto_channels_first = proto_channels_first;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.mask_thresh = mask_thresh;
        cfg.compute_masks = compute_masks;
        cfg.full_frame_masks = full_frame_masks;

        if (proto.ndim() != 3) {
          throw std::invalid_argument(
              "decode_instance_seg: prototype must be 3-D — (C, H, W) with "
              "proto_channels_first, else (H, W, C)");
        }
        const int proto_c = static_cast<int>(proto.shape(proto_channels_first ? 0 : 2));
        const int proto_h = static_cast<int>(proto.shape(proto_channels_first ? 1 : 0));
        const int proto_w = static_cast<int>(proto.shape(proto_channels_first ? 2 : 1));

        if (cls.size() != box.size() || cls.size() != mc.size() || cls.size() != grid_hw.size() ||
            cls.size() != strides.size()) {
          throw std::invalid_argument(
              "decode_instance_seg: cls, box, mc, grid_hw and strides must have the same length");
        }
        // Same reasoning as decode_yolo_ltrb: the decoder indexes with the
        // caller's grid / class / reg_max numbers, and nothing in numpy ties
        // those to the arrays' real sizes.
        const int box_ch = reg_max > 0 ? 4 * reg_max : 4;
        std::vector<const float*> cp, bp, kp;
        cp.reserve(cls.size());
        bp.reserve(box.size());
        kp.reserve(mc.size());
        for (std::size_t i = 0; i < cls.size(); ++i) {
          const std::size_t cells = static_cast<std::size_t>(grid_hw[i].first) *
                                    static_cast<std::size_t>(grid_hw[i].second);
          const std::size_t need_cls = cells * static_cast<std::size_t>(std::max(0, num_classes));
          const std::size_t need_box = cells * static_cast<std::size_t>(box_ch);
          const std::size_t need_mc = cells * static_cast<std::size_t>(std::max(0, proto_c));
          if (elemCount(cls[i]) < need_cls || elemCount(box[i]) < need_box ||
              elemCount(mc[i]) < need_mc) {
            throw std::invalid_argument(
                "decode_instance_seg: scale " + std::to_string(i) + " needs " +
                std::to_string(need_cls) + " cls, " + std::to_string(need_box) + " box and " +
                std::to_string(need_mc) + " mask-coefficient elements for a " +
                std::to_string(grid_hw[i].first) + "x" + std::to_string(grid_hw[i].second) +
                " grid, got " + std::to_string(elemCount(cls[i])) + ", " +
                std::to_string(elemCount(box[i])) + " and " + std::to_string(elemCount(mc[i])));
          }
          cp.push_back(floatData(cls[i], "decode_instance_seg cls"));
          bp.push_back(floatData(box[i], "decode_instance_seg box"));
          kp.push_back(floatData(mc[i], "decode_instance_seg mc"));
        }
        return rcdl::decodeInstanceSeg(cp, bp, kp, grid_hw, num_classes,
                                       floatData(proto, "decode_instance_seg proto"), proto_h,
                                       proto_w, proto_c, cfg, lbFromTuple(lb));
      },
      "cls"_a, "box"_a, "mc"_a, "grid_hw"_a, "strides"_a, "proto"_a, "letterbox"_a,
      "num_classes"_a = 0, "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f, "max_dets"_a = 100,
      "reg_max"_a = 0, "channels_first"_a = true, "proto_channels_first"_a = true,
      "apply_sigmoid"_a = false, "mask_thresh"_a = 0.5f, "compute_masks"_a = true,
      "full_frame_masks"_a = true,
      "Decode a YOLO instance-seg head (per-scale cls/box/mask-coef + prototype) into "
      "InstanceMasks in source pixels");

  using PyInstanceSegmenter = BoundTask<rcdl::InstanceSegmenter>;
  nb::class_<PyInstanceSegmenter>(m, "InstanceSegmenter")
      .def(
          "__init__",
          [](PyInstanceSegmenter* self, nb::handle engine_arg, float conf_thresh, float iou_thresh,
             int max_dets, int num_classes, bool apply_sigmoid, float mask_thresh,
             bool compute_masks, bool full_frame_masks, const std::string& model_input,
             std::uint8_t pad, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // Grids, class/coefficient counts, reg_max, both channel orders and
            // the strides come from the model (resolveInstanceSegHead), so only
            // the thresholds and mask options below are honoured.
            rcdl::InstanceSegConfig cfg;
            cfg.num_classes = num_classes;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_dets = max_dets;
            cfg.apply_sigmoid = apply_sigmoid;
            cfg.mask_thresh = mask_thresh;
            cfg.compute_masks = compute_masks;
            cfg.full_frame_masks = full_frame_masks;
            new (self) PyInstanceSegmenter(engine, model_input, pad, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f, "max_dets"_a = 100,
          "num_classes"_a = 0, "apply_sigmoid"_a = false, "mask_thresh"_a = 0.5f,
          "compute_masks"_a = true, "full_frame_masks"_a = true, "model_input"_a = "rgb888",
          "pad"_a = std::uint8_t(114), "backend"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyInstanceSegmenter& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; masks and boxes in source pixels")
      .def(
          "process_frame",
          [](PyInstanceSegmenter& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Segment a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyInstanceSegmenter& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound outputs as they stand, for a given letterbox")
      .def_prop_ro("letterbox",
                   [](const PyInstanceSegmenter& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend",
                   [](const PyInstanceSegmenter& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def_prop_ro("head_layout",
                   [](const PyInstanceSegmenter& p) { return p.task.layout().describe(); });

  // --- semantic segmentation --------------------------------------------------------
  nb::class_<rcdl::SegMask>(m, "SegMask")
      .def(nb::init<>())
      .def_ro("width", &rcdl::SegMask::width)
      .def_ro("height", &rcdl::SegMask::height)
      .def_ro("num_classes", &rcdl::SegMask::num_classes)
      .def_prop_ro(
          "labels",
          [](const rcdl::SegMask& sm) {
            return shapedArray<std::int32_t>(sm.labels,
                                             {static_cast<std::size_t>(std::max(0, sm.height)),
                                              static_cast<std::size_t>(std::max(0, sm.width))});
          },
          nb::rv_policy::move, "Per-pixel class ids as an (h, w) int32 array")
      .def_prop_ro(
          "confidence",
          [](const rcdl::SegMask& sm) -> nb::object {
            if (sm.confidence.empty()) return nb::none();  // score mode was "none"
            return nb::cast(
                shapedArray<float>(sm.confidence,
                                   {static_cast<std::size_t>(std::max(0, sm.height)),
                                    static_cast<std::size_t>(std::max(0, sm.width))}));
          },
          "Per-pixel score as an (h, w) float32 array, or None when it was not computed")
      .def("label_at", &rcdl::SegMask::labelAt, "x"_a, "y"_a)
      .def("__repr__", [](const rcdl::SegMask& sm) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "SegMask(%dx%d, %d classes)", sm.width, sm.height,
                      sm.num_classes);
        return std::string(buf);
      });

  m.def(
      "decode_seg",
      [](const Contig& tensor, bool channels_first, int num_classes, bool argmaxed,
         const std::string& score) {
        rcdl::SegConfig cfg;
        cfg.num_classes = num_classes;
        cfg.channels_first = channels_first;
        cfg.argmaxed = argmaxed;
        cfg.score = segScoreFromName(score);
        return rcdl::decodeSeg(floatData(tensor, "decode_seg"), shapeOf(tensor), cfg);
      },
      "tensor"_a, "channels_first"_a = true, "num_classes"_a = 0, "argmaxed"_a = false,
      "score"_a = "none",
      "Per-pixel argmax of a float32 logit volume ([C,H,W] or [H,W,C]) into a SegMask");

  m.def(
      "seg_resize", [](const rcdl::SegMask& sm, int dst_w, int dst_h) {
        return rcdl::segResize(sm, dst_w, dst_h);
      },
      "mask"_a, "dst_w"_a, "dst_h"_a, "Nearest-neighbour resize of a label map");

  m.def(
      "seg_to_source",
      [](const rcdl::SegMask& sm, const LbTuple& lb) {
        return rcdl::segToSource(sm, lbFromTuple(lb));
      },
      "mask"_a, "letterbox"_a, "Project a label map off the model canvas back onto the frame");

  m.def(
      "seg_colorize",
      [](const rcdl::SegMask& sm) {
        const std::vector<std::uint8_t> bgr = rcdl::segColorize(sm);
        return shapedArray<std::uint8_t>(bgr, {static_cast<std::size_t>(std::max(0, sm.height)),
                                               static_cast<std::size_t>(std::max(0, sm.width)), 3});
      },
      "mask"_a, "Colour a label map with the VOC palette -> (h, w, 3) uint8 BGR");

  m.def(
      "seg_colorize",
      [](const Contig& labels) {
        const rcdl::SegMask sm = segMaskFromArray(labels);
        const std::vector<std::uint8_t> bgr = rcdl::segColorize(sm);
        return shapedArray<std::uint8_t>(bgr, {static_cast<std::size_t>(sm.height),
                                               static_cast<std::size_t>(sm.width), 3});
      },
      "labels"_a, "Colour an (h, w) int32 label array -> (h, w, 3) uint8 BGR");

  m.def("voc_class_name", &rcdl::vocClassName, "class_id"_a);
  m.def("voc_class_names", &rcdl::vocClassNames);

  using PySegmenter = BoundTask<rcdl::Segmenter>;
  nb::class_<PySegmenter>(m, "Segmenter")
      .def(
          "__init__",
          [](PySegmenter* self, nb::handle engine_arg, int num_classes, bool argmaxed,
             const std::string& score, const std::string& model_input, std::uint8_t pad,
             const std::string& backend, int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // No channels_first here on purpose: the Segmenter takes the channel
            // order from the output tensor's own fmt, because an NHWC logit
            // volume and an NCHW one are the same bytes in a different order and
            // only the tensor knows which it is.
            rcdl::SegConfig cfg;
            cfg.num_classes = num_classes;
            cfg.argmaxed = argmaxed;
            cfg.score = segScoreFromName(score);
            new (self) PySegmenter(engine, model_input, pad, backend, cfg, output_index);
          },
          "engine"_a, "num_classes"_a = 0, "argmaxed"_a = false, "score"_a = "none",
          "model_input"_a = "rgb888", "pad"_a = std::uint8_t(114), "backend"_a = "auto",
          "output_index"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PySegmenter& p, const Contig& img, int w, int h, const std::string& fmt, int wstride,
             int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + argmax
            p.run(v);
            // Projected back onto the frame, so the label map lines up with the
            // image the caller passed in rather than with the model canvas.
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; the label map is in source pixels")
      .def(
          "process_frame",
          [](PySegmenter& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Segment a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PySegmenter& p) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess();
          },
          "Decode the bound output as it stands, at the model's own resolution")
      .def(
          "postprocess",
          [](const PySegmenter& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound output as it stands, projected onto the frame")
      .def_prop_ro("letterbox", [](const PySegmenter& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend", [](const PySegmenter& p) {
        return std::string(rcdl::backendName(p.last_backend));
      });

  // --- monocular depth ----------------------------------------------------------------
  nb::class_<rcdl::DepthConfig>(m, "DepthConfig")
      .def(nb::init<>())
      .def_rw("width", &rcdl::DepthConfig::width)
      .def_rw("height", &rcdl::DepthConfig::height)
      .def_rw("scale", &rcdl::DepthConfig::scale)
      .def_rw("shift", &rcdl::DepthConfig::shift)
      .def_rw("inverse", &rcdl::DepthConfig::inverse)
      .def_rw("inverse_eps", &rcdl::DepthConfig::inverse_eps)
      .def_rw("clip_lo", &rcdl::DepthConfig::clip_lo)
      .def_rw("clip_hi", &rcdl::DepthConfig::clip_hi)
      .def_rw("normalize", &rcdl::DepthConfig::normalize);

  nb::class_<rcdl::DepthMap>(m, "DepthMap")
      .def(nb::init<>())
      .def_ro("width", &rcdl::DepthMap::width)
      .def_ro("height", &rcdl::DepthMap::height)
      .def_ro("vmin", &rcdl::DepthMap::vmin, "smallest value BEFORE normalization")
      .def_ro("vmax", &rcdl::DepthMap::vmax, "largest value BEFORE normalization")
      .def_prop_ro(
          "data",
          [](const rcdl::DepthMap& dm) {
            return shapedArray<float>(dm.data, {static_cast<std::size_t>(std::max(0, dm.height)),
                                                static_cast<std::size_t>(std::max(0, dm.width))});
          },
          nb::rv_policy::move, "The depth map as an (h, w) float32 array")
      .def("at", &rcdl::DepthMap::at, "x"_a, "y"_a)
      .def("__repr__", [](const rcdl::DepthMap& dm) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "DepthMap(%dx%d, range [%.4f, %.4f])", dm.width, dm.height,
                      dm.vmin, dm.vmax);
        return std::string(buf);
      });

  m.def(
      "decode_depth",
      [](const Contig& tensor, int width, int height, float scale, float shift, bool inverse,
         float inverse_eps, float clip_lo, float clip_hi, bool normalize) {
        rcdl::DepthConfig cfg;
        cfg.width = width;
        cfg.height = height;
        cfg.scale = scale;
        cfg.shift = shift;
        cfg.inverse = inverse;
        cfg.inverse_eps = inverse_eps;
        cfg.clip_lo = clip_lo;
        cfg.clip_hi = clip_hi;
        cfg.normalize = normalize;
        return rcdl::decodeDepth(floatData(tensor, "decode_depth"), shapeOf(tensor), cfg);
      },
      "tensor"_a, "width"_a = 0, "height"_a = 0, "scale"_a = 1.0f, "shift"_a = 0.0f,
      "inverse"_a = false, "inverse_eps"_a = 1e-6f, "clip_lo"_a = 0.0f, "clip_hi"_a = 0.0f,
      "normalize"_a = true,
      "Decode a single-channel float32 depth head: affine -> inverse -> clip -> normalize");

  m.def(
      "depth_resize",
      [](const rcdl::DepthMap& dm, int dst_w, int dst_h) {
        return rcdl::depthResize(dm, dst_w, dst_h);
      },
      "map"_a, "dst_w"_a, "dst_h"_a, "Bilinear resize of a depth map");

  m.def(
      "depth_to_source",
      [](const rcdl::DepthMap& dm, const LbTuple& lb) {
        return rcdl::depthToSource(dm, lbFromTuple(lb));
      },
      "map"_a, "letterbox"_a, "Project a depth map off the model canvas back onto the frame");

  m.def(
      "depth_to_gray8",
      [](const rcdl::DepthMap& dm) {
        const std::vector<std::uint8_t> g = rcdl::depthToGray8(dm);
        return shapedArray<std::uint8_t>(g, {static_cast<std::size_t>(std::max(0, dm.height)),
                                             static_cast<std::size_t>(std::max(0, dm.width))});
      },
      "map"_a, "Min-max stretch to an (h, w) uint8 array");

  m.def(
      "depth_to_gray8",
      [](const Contig& data) {
        const rcdl::DepthMap dm = depthMapFromArray(data);
        const std::vector<std::uint8_t> g = rcdl::depthToGray8(dm);
        return shapedArray<std::uint8_t>(g, {static_cast<std::size_t>(dm.height),
                                             static_cast<std::size_t>(dm.width)});
      },
      "data"_a, "Min-max stretch of an (h, w) float32 array to uint8");

  m.def(
      "depth_colorize",
      [](const rcdl::DepthMap& dm) {
        const std::vector<std::uint8_t> bgr = rcdl::depthColorize(dm);
        return shapedArray<std::uint8_t>(bgr, {static_cast<std::size_t>(std::max(0, dm.height)),
                                               static_cast<std::size_t>(std::max(0, dm.width)), 3});
      },
      "map"_a, "Turbo colourmap -> (h, w, 3) uint8 BGR");

  m.def(
      "depth_colorize",
      [](const Contig& data) {
        const rcdl::DepthMap dm = depthMapFromArray(data);
        const std::vector<std::uint8_t> bgr = rcdl::depthColorize(dm);
        return shapedArray<std::uint8_t>(bgr, {static_cast<std::size_t>(dm.height),
                                               static_cast<std::size_t>(dm.width), 3});
      },
      "data"_a, "Turbo colourmap of an (h, w) float32 array -> (h, w, 3) uint8 BGR");

  using PyDepthEstimator = BoundTask<rcdl::DepthEstimator>;
  nb::class_<PyDepthEstimator>(m, "DepthEstimator")
      .def(
          "__init__",
          [](PyDepthEstimator* self, nb::handle engine_arg, float scale, float shift, bool inverse,
             float clip_lo, float clip_hi, bool normalize, const std::string& model_input,
             std::uint8_t pad, const std::string& backend, int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::DepthConfig cfg;
            cfg.scale = scale;
            cfg.shift = shift;
            cfg.inverse = inverse;
            cfg.clip_lo = clip_lo;
            cfg.clip_hi = clip_hi;
            cfg.normalize = normalize;
            new (self) PyDepthEstimator(engine, model_input, pad, backend, cfg, output_index);
          },
          "engine"_a, "scale"_a = 1.0f, "shift"_a = 0.0f, "inverse"_a = false, "clip_lo"_a = 0.0f,
          "clip_hi"_a = 0.0f, "normalize"_a = true, "model_input"_a = "rgb888",
          "pad"_a = std::uint8_t(114), "backend"_a = "auto", "output_index"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyDepthEstimator& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; the depth map is in source pixels")
      .def(
          "process_frame",
          [](PyDepthEstimator& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Depth of a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyDepthEstimator& p) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess();
          },
          "Decode the bound output as it stands, at the model's own resolution")
      .def(
          "postprocess",
          [](const PyDepthEstimator& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound output as it stands, projected onto the frame")
      .def_prop_ro("letterbox", [](const PyDepthEstimator& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend", [](const PyDepthEstimator& p) {
        return std::string(rcdl::backendName(p.last_backend));
      });

  // --- pose ---------------------------------------------------------------------
  nb::class_<rcdl::Keypoint>(m, "Keypoint")
      .def(nb::init<>())
      .def_rw("x", &rcdl::Keypoint::x)
      .def_rw("y", &rcdl::Keypoint::y)
      .def_rw("score", &rcdl::Keypoint::score, "visibility / confidence in [0,1]")
      .def("__repr__", [](const rcdl::Keypoint& k) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "Keypoint(x=%.1f y=%.1f score=%.3f)", k.x, k.y, k.score);
        return std::string(buf);
      });

  nb::class_<rcdl::PoseDetection>(m, "PoseDetection")
      .def(nb::init<>())
      // The person box IS a Detection, not a copy of its four fields, so
      // nms(), the trackers and every drawing helper work on `.box` unchanged.
      .def_ro("box", &rcdl::PoseDetection::box, "The person box, as a plain Detection")
      .def_ro("keypoints", &rcdl::PoseDetection::keypoints,
              "num_keypoints Keypoints in source pixels, in COCO order")
      .def("__repr__", [](const rcdl::PoseDetection& p) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "PoseDetection(score=%.3f box=[%.1f,%.1f,%.1f,%.1f] keypoints=%d)",
                      p.box.score, p.box.x1, p.box.y1, p.box.x2, p.box.y2,
                      static_cast<int>(p.keypoints.size()));
        return std::string(buf);
      });

  nb::class_<rcdl::PoseConfig>(m, "PoseConfig")
      .def(nb::init<>())
      .def_rw("num_classes", &rcdl::PoseConfig::num_classes)
      .def_rw("num_keypoints", &rcdl::PoseConfig::num_keypoints)
      .def_rw("conf_thresh", &rcdl::PoseConfig::conf_thresh)
      .def_rw("iou_thresh", &rcdl::PoseConfig::iou_thresh)
      .def_rw("max_dets", &rcdl::PoseConfig::max_dets)
      .def_rw("strides", &rcdl::PoseConfig::strides)
      .def_rw("reg_max", &rcdl::PoseConfig::reg_max)
      .def_rw("channels_first", &rcdl::PoseConfig::channels_first)
      .def_rw("apply_sigmoid", &rcdl::PoseConfig::apply_sigmoid)
      .def_prop_rw(
          "kpt_decode",
          [](const rcdl::PoseConfig& c) { return std::string(pyKptDecodeName(c.kpt_decode)); },
          [](rcdl::PoseConfig& c, const std::string& n) { c.kpt_decode = kptDecodeFromName(n); },
          "'model_pixels' (the export decoded in-graph), 'cell_relative' (raw YOLOv8/11 head, "
          "half-cell offsets) or 'cell_relative_whole' (raw YOLO26 head, whole-cell offsets)")
      .def_rw("kpt_apply_sigmoid", &rcdl::PoseConfig::kpt_apply_sigmoid);

  m.def(
      "decode_pose",
      [](const std::vector<Contig>& cls, const std::vector<Contig>& box,
         const std::vector<Contig>& kpt, const std::vector<std::pair<int, int>>& grid_hw,
         const std::vector<int>& strides, const LbTuple& lb, int num_classes, int num_keypoints,
         float conf_thresh, float iou_thresh, int max_dets, int reg_max, bool channels_first,
         bool apply_sigmoid, const std::string& kpt_decode, bool kpt_apply_sigmoid) {
        rcdl::PoseConfig cfg;
        cfg.num_classes = num_classes;
        cfg.num_keypoints = num_keypoints;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.strides = strides;
        cfg.reg_max = reg_max;
        cfg.channels_first = channels_first;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.kpt_decode = kptDecodeFromName(kpt_decode);
        cfg.kpt_apply_sigmoid = kpt_apply_sigmoid;
        requireSameLength(cls.size(), box.size(),
                          "decode_pose: cls, box, kpt, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), kpt.size(),
                          "decode_pose: cls, box, kpt, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), grid_hw.size(),
                          "decode_pose: cls, box, kpt, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), strides.size(),
                          "decode_pose: cls, box, kpt, grid_hw and strides must have the same "
                          "length");
        const std::size_t box_ch = reg_max > 0 ? 4u * static_cast<std::size_t>(reg_max) : 4u;
        const std::size_t kpt_ch = 3u * static_cast<std::size_t>(std::max(0, num_keypoints));
        std::vector<const float*> cp, bp, kp;
        cp.reserve(cls.size());
        bp.reserve(box.size());
        kp.reserve(kpt.size());
        for (std::size_t i = 0; i < cls.size(); ++i) {
          const std::size_t cells = static_cast<std::size_t>(grid_hw[i].first) *
                                    static_cast<std::size_t>(grid_hw[i].second);
          requireElems(cls[i], cells * static_cast<std::size_t>(std::max(0, num_classes)),
                       "decode_pose cls", i);
          requireElems(box[i], cells * box_ch, "decode_pose box", i);
          requireElems(kpt[i], cells * kpt_ch, "decode_pose kpt", i);
          cp.push_back(floatData(cls[i], "decode_pose cls"));
          bp.push_back(floatData(box[i], "decode_pose box"));
          kp.push_back(floatData(kpt[i], "decode_pose kpt"));
        }
        return rcdl::decodePose(cp, bp, kp, grid_hw, cfg, lbFromTuple(lb));
      },
      "cls"_a, "box"_a, "kpt"_a, "grid_hw"_a, "strides"_a, "letterbox"_a, "num_classes"_a = 1,
      "num_keypoints"_a = 17, "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f, "max_dets"_a = 300,
      "reg_max"_a = 0, "channels_first"_a = true, "apply_sigmoid"_a = true,
      "kpt_decode"_a = "model_pixels", "kpt_apply_sigmoid"_a = false,
      "Decode the anchor-free LTRB pose head from per-scale float32 cls/box/keypoint buffers. "
      "`kpt[i]` is scale i's own [K*3,H,W] (channels_first) or [H,W,K*3] tensor; the shared "
      "[1,K*3,A] layout of the deployed export is resolved from the model by PoseEstimator.");

  m.def("coco_keypoint_name", &rcdl::cocoKeypointName, "keypoint_id"_a);
  m.def("coco_keypoint_names", &rcdl::cocoKeypointNames);
  m.def("coco_skeleton", &rcdl::cocoSkeleton,
        "COCO-17 bones as 0-based (joint, joint) pairs — the topology a demo draws");

  // --- RTMO: one-stage multi-person pose, two builds around an NMS --------------------
  m.def("rtmo_grid", &rcdl::rtmoGrid, "w"_a, "h"_a, "strides"_a = std::vector<int>{16, 32},
        "RTMO's anchor grid points ((x + 0.5) s - 0.5, (y + 0.5) s - 0.5), flat x, y pairs");
  m.def(
      "rtmo_select",
      [](const Contig& boxes, const Contig& scores, float conf_thresh, float iou_thresh, int max_dets) {
        const std::size_t n = boxes.size() / 4;
        if (boxes.size() != n * 4 || scores.size() != n) {
          throw std::invalid_argument("rtmo_select: expected boxes [N, 4] and scores [N]");
        }
        rcdl::RtmoConfig cfg;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        return rcdl::rtmoSelect(floatData(boxes, "rtmo_select"), floatData(scores, "rtmo_select"),
                                static_cast<int>(n), cfg);
      },
      "boxes"_a, "scores"_a, "conf_thresh"_a = 0.3f, "iou_thresh"_a = 0.65f, "max_dets"_a = 50,
      "Rows RTMO's NMS keeps: at or above the threshold, highest first, greedy suppression");

  using PyRtmo = BoundTask<rcdl::RtmoPoseEstimator>;
  nb::class_<PyRtmo>(m, "RtmoPoseEstimator")
      .def(
          "__init__",
          [](PyRtmo* self, nb::handle dense_arg, nb::handle dcc_arg, float conf_thresh, float iou_thresh,
             int max_dets, const std::string& model_input, std::uint8_t pad, const std::string& backend) {
            rcdl::Engine& dense = engineFrom(dense_arg);
            rcdl::Engine& dcc = engineFrom(dcc_arg);
            rcdl::RtmoConfig cfg;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_dets = max_dets;
            new (self) PyRtmo(dense, model_input, pad, backend, dcc, cfg);
          },
          "dense"_a, "dcc"_a, "conf_thresh"_a = 0.3f, "iou_thresh"_a = 0.65f, "max_dets"_a = 50,
          "model_input"_a = "bgr888", "pad"_a = std::uint8_t(114), "backend"_a = "auto", nb::keep_alive<1, 2>(),
          nb::keep_alive<1, 3>())
      .def(
          "process",
          [](PyRtmo& p, const Contig& img, int w, int h, const std::string& fmt, int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // letterbox + both NPU builds + NMS
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Letterbox, run both builds around the NMS; poses in source pixels")
      .def(
          "process_frame",
          [](PyRtmo& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Estimate poses on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def_prop_ro("letterbox", [](const PyRtmo& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend", [](const PyRtmo& p) { return std::string(rcdl::backendName(p.last_backend)); })
      .def_prop_ro("num_anchors", [](const PyRtmo& p) { return p.task.numAnchors(); })
      .def_prop_ro("batch_rows", [](const PyRtmo& p) { return p.task.batchRows(); });

  using PyPoseEstimator = BoundTask<rcdl::PoseEstimator>;
  nb::class_<PyPoseEstimator>(m, "PoseEstimator")
      .def(
          "__init__",
          [](PyPoseEstimator* self, nb::handle engine_arg, float conf_thresh, float iou_thresh,
             int max_dets, int num_classes, int num_keypoints, bool apply_sigmoid,
             const std::string& kpt_decode, bool kpt_apply_sigmoid,
             const std::string& model_input, std::uint8_t pad, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // Grids, keypoint count, reg_max, channel order and strides come
            // from the model (resolvePoseHead), so only the thresholds and the
            // activation conventions below are honoured.
            rcdl::PoseConfig cfg;
            cfg.num_classes = num_classes;
            cfg.num_keypoints = num_keypoints;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_dets = max_dets;
            cfg.apply_sigmoid = apply_sigmoid;
            cfg.kpt_decode = kptDecodeFromName(kpt_decode);
            cfg.kpt_apply_sigmoid = kpt_apply_sigmoid;
            new (self) PyPoseEstimator(engine, model_input, pad, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.45f, "max_dets"_a = 300,
          "num_classes"_a = 1, "num_keypoints"_a = 17, "apply_sigmoid"_a = true,
          "kpt_decode"_a = "model_pixels", "kpt_apply_sigmoid"_a = false,
          "model_input"_a = "rgb888", "pad"_a = std::uint8_t(114), "backend"_a = "auto",
          nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyPoseEstimator& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; boxes and joints in source pixels")
      .def(
          "process_frame",
          [](PyPoseEstimator& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Pose on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyPoseEstimator& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound outputs as they stand, for a given letterbox")
      .def_prop_ro("letterbox", [](const PyPoseEstimator& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend",
                   [](const PyPoseEstimator& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def_prop_ro("num_keypoints",
                   [](const PyPoseEstimator& p) { return p.task.layout().num_keypoints; })
      .def_prop_ro("head_layout",
                   [](const PyPoseEstimator& p) { return p.task.layout().describe(); });

  // --- oriented bounding boxes ----------------------------------------------------
  nb::class_<rcdl::RotatedBox>(m, "RotatedBox")
      .def(nb::init<>())
      .def(
          "__init__",
          [](rcdl::RotatedBox* self, float cx, float cy, float w, float h, float angle) {
            new (self) rcdl::RotatedBox{cx, cy, w, h, angle};
          },
          "cx"_a, "cy"_a, "w"_a, "h"_a, "angle"_a)
      .def_rw("cx", &rcdl::RotatedBox::cx)
      .def_rw("cy", &rcdl::RotatedBox::cy)
      .def_rw("w", &rcdl::RotatedBox::w)
      .def_rw("h", &rcdl::RotatedBox::h)
      .def_rw("angle", &rcdl::RotatedBox::angle, "radians, positive = image x toward image y")
      .def_prop_ro(
          "corners",
          [](const rcdl::RotatedBox& r) {
            // x0,y0,..,x3,y3 — consecutive corners share an edge, so the array
            // draws directly as a closed polyline.
            float out[8];
            rcdl::rotatedBoxCorners(r, out);
            return ownedArray<float>(out, {8});
          },
          nb::rv_policy::move, "The 4 corners as a flat (8,) float32 array")
      .def("__repr__", [](const rcdl::RotatedBox& r) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "RotatedBox(c=[%.1f,%.1f] %.1fx%.1f angle=%.3f)", r.cx,
                      r.cy, r.w, r.h, r.angle);
        return std::string(buf);
      });

  nb::class_<rcdl::ObbDetection>(m, "ObbDetection")
      .def(nb::init<>())
      .def_ro("rrect", &rcdl::ObbDetection::rrect)
      .def_ro("score", &rcdl::ObbDetection::score)
      .def_ro("class_id", &rcdl::ObbDetection::class_id)
      .def("__repr__", [](const rcdl::ObbDetection& d) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "ObbDetection(cls=%d score=%.3f c=[%.1f,%.1f] %.1fx%.1f angle=%.3f)",
                      d.class_id, d.score, d.rrect.cx, d.rrect.cy, d.rrect.w, d.rrect.h,
                      d.rrect.angle);
        return std::string(buf);
      });

  nb::class_<rcdl::ObbConfig>(m, "ObbConfig")
      .def(nb::init<>())
      .def_rw("num_classes", &rcdl::ObbConfig::num_classes)
      .def_rw("conf_thresh", &rcdl::ObbConfig::conf_thresh)
      .def_rw("iou_thresh", &rcdl::ObbConfig::iou_thresh)
      .def_rw("max_dets", &rcdl::ObbConfig::max_dets)
      .def_rw("strides", &rcdl::ObbConfig::strides)
      .def_rw("reg_max", &rcdl::ObbConfig::reg_max)
      .def_rw("channels_first", &rcdl::ObbConfig::channels_first)
      .def_rw("apply_sigmoid", &rcdl::ObbConfig::apply_sigmoid)
      .def_rw("apply_angle_sigmoid", &rcdl::ObbConfig::apply_angle_sigmoid)
      .def_rw("angle_bias", &rcdl::ObbConfig::angle_bias)
      .def_rw("angle_scale", &rcdl::ObbConfig::angle_scale,
              "angle = (value - angle_bias) * angle_scale; pi for the ultralytics\n"
              "fraction-of-a-half-turn convention, 1 for a head that emits radians")
      .def_rw("regularize", &rcdl::ObbConfig::regularize);

  // Two spellings on purpose: a bound RotatedBox, and the (cx, cy, w, h, angle)
  // tuple a numpy caller already has. Registration order matters — a Python
  // tuple never converts to a RotatedBox, so it falls through to the second.
  m.def(
      "rotated_iou",
      [](const rcdl::RotatedBox& a, const rcdl::RotatedBox& b) { return rcdl::rotatedIoU(a, b); },
      "a"_a, "b"_a, "Intersection-over-union of two rotated rectangles");
  m.def(
      "rotated_iou",
      [](const RrTuple& a, const RrTuple& b) {
        return rcdl::rotatedIoU(rrFromTuple(a), rrFromTuple(b));
      },
      "a"_a, "b"_a,
      "Intersection-over-union of two (cx, cy, w, h, angle) rotated rectangles");

  m.def(
      "rotated_nms",
      [](const Contig& boxes, float iou_thresh, int max_dets) {
        if (boxes.ndim() != 2 || boxes.shape(1) != 7) {
          throw std::invalid_argument(
              "rotated_nms: expected an (N, 7) [cx,cy,w,h,angle,score,class] array");
        }
        const float* p = floatData(boxes, "rotated_nms");
        std::vector<rcdl::ObbDetection> dets(boxes.shape(0));
        for (std::size_t i = 0; i < boxes.shape(0); ++i) {
          const float* r = p + i * 7;
          dets[i] = {{r[0], r[1], r[2], r[3], r[4]}, r[5], static_cast<int>(r[6])};
        }
        return rcdl::rotatedNms(dets, iou_thresh, max_dets);
      },
      "boxes"_a, "iou_thresh"_a = 0.4f, "max_dets"_a = 300,
      "Per-class greedy NMS on rotated IoU over an (N,7) float32 array; returns kept row indices");

  m.def(
      "decode_obb",
      [](const std::vector<Contig>& cls, const std::vector<Contig>& box,
         const std::vector<Contig>& angle, const std::vector<std::pair<int, int>>& grid_hw,
         const std::vector<int>& strides, const LbTuple& lb, int num_classes, float conf_thresh,
         float iou_thresh, int max_dets, int reg_max, bool channels_first, bool apply_sigmoid,
         bool apply_angle_sigmoid, float angle_bias, float angle_scale, bool regularize) {
        rcdl::ObbConfig cfg;
        cfg.num_classes = num_classes;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.strides = strides;
        cfg.reg_max = reg_max;
        cfg.channels_first = channels_first;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.apply_angle_sigmoid = apply_angle_sigmoid;
        cfg.angle_bias = angle_bias;
        cfg.angle_scale = angle_scale;
        cfg.regularize = regularize;
        requireSameLength(cls.size(), box.size(),
                          "decode_obb: cls, box, angle, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), angle.size(),
                          "decode_obb: cls, box, angle, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), grid_hw.size(),
                          "decode_obb: cls, box, angle, grid_hw and strides must have the same "
                          "length");
        requireSameLength(cls.size(), strides.size(),
                          "decode_obb: cls, box, angle, grid_hw and strides must have the same "
                          "length");
        const std::size_t box_ch = reg_max > 0 ? 4u * static_cast<std::size_t>(reg_max) : 4u;
        std::vector<const float*> cp, bp, ap;
        cp.reserve(cls.size());
        bp.reserve(box.size());
        ap.reserve(angle.size());
        for (std::size_t i = 0; i < cls.size(); ++i) {
          const std::size_t cells = static_cast<std::size_t>(grid_hw[i].first) *
                                    static_cast<std::size_t>(grid_hw[i].second);
          requireElems(cls[i], cells * static_cast<std::size_t>(std::max(0, num_classes)),
                       "decode_obb cls", i);
          requireElems(box[i], cells * box_ch, "decode_obb box", i);
          // One channel is contiguous per cell in every layout, so the angle
          // needs neither a channel order nor a stride — just `cells` values.
          requireElems(angle[i], cells, "decode_obb angle", i);
          cp.push_back(floatData(cls[i], "decode_obb cls"));
          bp.push_back(floatData(box[i], "decode_obb box"));
          ap.push_back(floatData(angle[i], "decode_obb angle"));
        }
        return rcdl::decodeObb(cp, bp, ap, grid_hw, cfg, lbFromTuple(lb));
      },
      "cls"_a, "box"_a, "angle"_a, "grid_hw"_a, "strides"_a, "letterbox"_a, "num_classes"_a = 15,
      "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.4f, "max_dets"_a = 300, "reg_max"_a = 0,
      "channels_first"_a = true, "apply_sigmoid"_a = true, "apply_angle_sigmoid"_a = false,
      "angle_bias"_a = 0.25f, "angle_scale"_a = 3.14159265358979323846f,
      "regularize"_a = true,
      "Decode the anchor-free LTRB OBB head from per-scale float32 cls/box/angle buffers into "
      "ObbDetections in source pixels");

  m.def("dota_class_name", &rcdl::dotaClassName, "class_id"_a);
  m.def("dota_class_names", &rcdl::dotaClassNames);

  using PyObbDetector = BoundTask<rcdl::ObbDetector>;
  nb::class_<PyObbDetector>(m, "ObbDetector")
      .def(
          "__init__",
          [](PyObbDetector* self, nb::handle engine_arg, float conf_thresh, float iou_thresh,
             int max_dets, int num_classes, bool apply_sigmoid, bool apply_angle_sigmoid,
             float angle_bias, float angle_scale, bool regularize, const std::string& model_input,
             std::uint8_t pad,
             const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // Grids, class count, reg_max, channel order and strides come from
            // the model (resolveObbHead); only the thresholds and the angle /
            // regularise conventions below are honoured.
            rcdl::ObbConfig cfg;
            cfg.num_classes = num_classes;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_dets = max_dets;
            cfg.apply_sigmoid = apply_sigmoid;
            cfg.apply_angle_sigmoid = apply_angle_sigmoid;
            cfg.angle_bias = angle_bias;
            cfg.angle_scale = angle_scale;
            cfg.regularize = regularize;
            new (self) PyObbDetector(engine, model_input, pad, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.25f, "iou_thresh"_a = 0.4f, "max_dets"_a = 300,
          "num_classes"_a = 15, "apply_sigmoid"_a = true, "apply_angle_sigmoid"_a = false,
          "angle_bias"_a = 0.25f, "angle_scale"_a = 3.14159265358979323846f,
          "regularize"_a = true, "model_input"_a = "rgb888",
          "pad"_a = std::uint8_t(114), "backend"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyObbDetector& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; rotated boxes in source pixels")
      .def(
          "process_frame",
          [](PyObbDetector& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Detect on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyObbDetector& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound outputs as they stand, for a given letterbox")
      .def_prop_ro("letterbox", [](const PyObbDetector& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend",
                   [](const PyObbDetector& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def_prop_ro("num_classes",
                   [](const PyObbDetector& p) { return p.task.layout().num_classes; })
      .def_prop_ro("head_layout",
                   [](const PyObbDetector& p) { return p.task.layout().describe(); });

  // --- DETR-family detection (RF-DETR): queries, no NMS ------------------------------
  m.def("coco_category_to_index", &rcdl::cocoCategoryToIndex, "category_id"_a,
        "COCO category id (1..90) to the contiguous 80-class index; -1 for an unused id");
  m.def(
      "decode_detr",
      [](const Contig& boxes, const Contig& logits, float img_w, float img_h, float conf_thresh, int max_dets,
         bool apply_sigmoid, bool coco_category_ids) {
        if (boxes.ndim() < 2 || boxes.shape(boxes.ndim() - 1) != 4 || logits.ndim() < 2) {
          throw std::invalid_argument("decode_detr: expected boxes [..., Q, 4] and logits [..., Q, C]");
        }
        const int q = static_cast<int>(boxes.shape(boxes.ndim() - 2));
        const int c = static_cast<int>(logits.shape(logits.ndim() - 1));
        if (static_cast<int>(logits.shape(logits.ndim() - 2)) != q) {
          throw std::invalid_argument("decode_detr: boxes and logits answer different numbers of queries");
        }
        rcdl::DetrConfig cfg;
        cfg.conf_thresh = conf_thresh;
        cfg.max_dets = max_dets;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.coco_category_ids = coco_category_ids;
        return rcdl::decodeDetr(floatData(boxes, "decode_detr"), floatData(logits, "decode_detr"), q, c, cfg,
                                img_w, img_h);
      },
      "boxes"_a, "logits"_a, "img_w"_a, "img_h"_a, "conf_thresh"_a = 0.5f, "max_dets"_a = 300,
      "apply_sigmoid"_a = true, "coco_category_ids"_a = true,
      "Decode DETR queries (boxes cx, cy, w, h in 0..1; class logits) into Detections in an img_w x img_h image");

  using PyDetrDetector = StretchTask<rcdl::DetrDetector>;
  nb::class_<PyDetrDetector>(m, "DetrDetector")
      .def(
          "__init__",
          [](PyDetrDetector* self, nb::handle engine_arg, float conf_thresh, int max_dets, bool apply_sigmoid,
             bool coco_category_ids, const std::string& model_input, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::DetrConfig cfg;
            cfg.conf_thresh = conf_thresh;
            cfg.max_dets = max_dets;
            cfg.apply_sigmoid = apply_sigmoid;
            cfg.coco_category_ids = coco_category_ids;
            new (self) PyDetrDetector(engine, model_input, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.5f, "max_dets"_a = 300, "apply_sigmoid"_a = true,
          "coco_category_ids"_a = true, "model_input"_a = "rgb888", "backend"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyDetrDetector& p, const Contig& img, int w, int h, const std::string& fmt, int wstride,
             int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // resize + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Stretch onto the input, infer and decode one frame; boxes in source pixels")
      .def(
          "process_frame",
          [](PyDetrDetector& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "frame"_a, "Detect on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyDetrDetector& p, int src_w, int src_h) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(src_w, src_h);
          },
          "src_w"_a, "src_h"_a, "Decode the bound outputs as they stand, for a src_w x src_h source")
      .def_prop_ro("backend",
                   [](const PyDetrDetector& p) { return std::string(rcdl::backendName(p.last_backend)); })
      .def_prop_ro("num_queries", [](const PyDetrDetector& p) { return p.task.numQueries(); })
      .def_prop_ro("num_classes", [](const PyDetrDetector& p) { return p.task.numClasses(); });

  m.def(
      "decode_detr_seg",
      [](const Contig& boxes, const Contig& logits, const Contig& masks, int img_w, int img_h, float conf_thresh,
         int max_dets, bool apply_sigmoid, bool coco_category_ids) {
        if (boxes.ndim() < 2 || boxes.shape(boxes.ndim() - 1) != 4 || logits.ndim() < 2 || masks.ndim() < 3) {
          throw std::invalid_argument("decode_detr_seg: expected boxes [..., Q, 4], logits [..., Q, C], masks [..., Q, mh, mw]");
        }
        const int q = static_cast<int>(boxes.shape(boxes.ndim() - 2));
        const int c = static_cast<int>(logits.shape(logits.ndim() - 1));
        const int mh = static_cast<int>(masks.shape(masks.ndim() - 2)), mw = static_cast<int>(masks.shape(masks.ndim() - 1));
        if (static_cast<int>(logits.shape(logits.ndim() - 2)) != q || static_cast<int>(masks.shape(masks.ndim() - 3)) != q) {
          throw std::invalid_argument("decode_detr_seg: boxes, logits and masks answer different numbers of queries");
        }
        rcdl::DetrConfig cfg;
        cfg.conf_thresh = conf_thresh;
        cfg.max_dets = max_dets;
        cfg.apply_sigmoid = apply_sigmoid;
        cfg.coco_category_ids = coco_category_ids;
        return rcdl::decodeDetrSeg(floatData(boxes, "decode_detr_seg"), floatData(logits, "decode_detr_seg"),
                                   floatData(masks, "decode_detr_seg"), q, c, mh, mw, cfg, img_w, img_h);
      },
      "boxes"_a, "logits"_a, "masks"_a, "img_w"_a, "img_h"_a, "conf_thresh"_a = 0.5f, "max_dets"_a = 300,
      "apply_sigmoid"_a = true, "coco_category_ids"_a = true,
      "decode_detr with mask logits over the model input: resized bilinearly, kept where positive, within each box");

  nb::class_<rcdl::TrackedMask>(m, "TrackedMask")
      .def_ro("width", &rcdl::TrackedMask::width)
      .def_ro("height", &rcdl::TrackedMask::height)
      .def_ro("iou", &rcdl::TrackedMask::iou, "the decoder's IoU estimate of the mask")
      .def_ro("object_score", &rcdl::TrackedMask::object_score, "> 0: the object is in the frame")
      .def_prop_ro("present", &rcdl::TrackedMask::present)
      .def_prop_ro(
          "data",
          [](const rcdl::TrackedMask& t) {
            return shapedArray<std::uint8_t>(t.data, {static_cast<std::size_t>(std::max(0, t.height)),
                                                       static_cast<std::size_t>(std::max(0, t.width))});
          },
          nb::rv_policy::move, "The mask as an (h, w) uint8 array of 0 and 1")
      .def("__repr__", [](const rcdl::TrackedMask& t) {
        char buf[112];
        std::snprintf(buf, sizeof(buf), "TrackedMask(%dx%d, iou %.3f, object score %.2f)", t.width, t.height, t.iou,
                      t.object_score);
        return std::string(buf);
      });
  nb::class_<TrackerTask>(m, "VideoObjectTracker")
      .def(
          "__init__",
          [](TrackerTask* self, nb::handle enc, nb::handle attn, nb::handle dec2, nb::handle dec3, nb::handle menc,
             const std::string& model_input, const std::string& backend) {
            new (self) TrackerTask(engineFrom(enc), engineFrom(attn), engineFrom(dec2), engineFrom(dec3),
                                   engineFrom(menc), model_input, backend);
          },
          "encoder"_a, "memory_attention"_a, "decoder_p2"_a, "decoder_p3"_a, "memory_encoder"_a,
          "model_input"_a = "rgb888", "backend"_a = "cpu", nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
          nb::keep_alive<1, 4>(), nb::keep_alive<1, 5>(), nb::keep_alive<1, 6>())
      .def(
          "start_click",
          [](TrackerTask& p, const Contig& img, int w, int h, float x, float y, const std::string& fmt, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;
            p.encode(v);
            return p.task.startClick(w, h, x, y);
          },
          "image"_a, "w"_a, "h"_a, "x"_a, "y"_a, "fmt"_a = "bgr888", "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Prompt with a click (source pixels) on this frame; its mask")
      .def(
          "start_box",
          [](TrackerTask& p, const Contig& img, int w, int h, float x1, float y1, float x2, float y2,
             const std::string& fmt, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;
            p.encode(v);
            return p.task.startBox(w, h, x1, y1, x2, y2);
          },
          "image"_a, "w"_a, "h"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "fmt"_a = "bgr888", "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Prompt with a box (source pixels) on this frame; its mask")
      .def(
          "track",
          [](TrackerTask& p, const Contig& img, int w, int h, const std::string& fmt, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;
            p.encode(v);
            return p.task.track(w, h);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "studio_range"_a = nb::none(), "matrix"_a = "auto", "The object's mask in the next frame")
      .def_prop_ro("frame_index", [](const TrackerTask& p) { return p.task.frameIndex(); })
      .def_prop_ro("backend", [](const TrackerTask& p) { return std::string(rcdl::backendName(p.last_backend)); });
  m.def(
      "tracker_choose_mask",
      [](const Contig& masks, const Contig& iou, bool multimask) {
        if (masks.ndim() < 3 || masks.shape(masks.ndim() - 3) != 4 || iou.size() != 4)
          throw std::invalid_argument("tracker_choose_mask: expected masks [..., 4, h, w] and iou [4]");
        const int h = static_cast<int>(masks.shape(masks.ndim() - 2)), w = static_cast<int>(masks.shape(masks.ndim() - 1));
        return rcdl::trackerChooseMask(floatData(masks, "tracker_choose_mask"), floatData(iou, "tracker_choose_mask"),
                                       h, w, multimask);
      },
      "masks"_a, "iou"_a, "multimask"_a, "Which of EdgeTAM's four masks it keeps");
  m.def("tracker_memory_frames", &rcdl::trackerMemoryFrames, "t"_a,
        "The frames whose memories frame t attends to, slot by slot (-1: none)");
  m.def("tracker_pointer_frames", &rcdl::trackerPointerFrames, "t"_a,
        "The frames whose object pointers frame t attends to");

  nb::class_<StereoTask>(m, "StereoMatcher")
      .def(
          "__init__",
          [](StereoTask* self, nb::handle engine_arg, const std::string& model_input, const std::string& backend) {
            new (self) StereoTask(engineFrom(engine_arg), model_input, backend);
          },
          "engine"_a, "model_input"_a = "rgb888", "backend"_a = "cpu", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](StereoTask& p, const Contig& left, const Contig& right, int w, int h, const std::string& fmt, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView l = viewFromArray(left, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            const rcdl::ImageView r = viewFromArray(right, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // two resizes + NPU infer + decode
            p.run(l, r);
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "left"_a, "right"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Stretch a rectified pair (one size) onto the inputs, infer; the left image's disparity in source "
          "pixels, at the source size")
      .def_prop_ro("input_width", [](const StereoTask& p) { return p.task.inputWidth(); })
      .def_prop_ro("input_height", [](const StereoTask& p) { return p.task.inputHeight(); })
      .def_prop_ro("last_backend", [](const StereoTask& p) { return std::string(rcdl::backendName(p.last_backend)); });
  m.def(
      "decode_disparity",
      [](const Contig& d, int in_w, int src_w, int src_h) {
        if (d.ndim() < 2) throw std::invalid_argument("decode_disparity: expected a [..., h, w] map");
        const int h = static_cast<int>(d.shape(d.ndim() - 2)), w = static_cast<int>(d.shape(d.ndim() - 1));
        return rcdl::decodeDisparity(floatData(d, "decode_disparity"), w, h, in_w, src_w, src_h);
      },
      "disparity"_a, "in_w"_a, "src_w"_a, "src_h"_a,
      "A model's disparity [..., h, w] (pixels of an in_w-wide input) in pixels of the src_w x src_h pair, at that "
      "size");
  m.def("disparity_to_depth", &rcdl::disparityToDepth, "disparity"_a, "focal_px"_a, "baseline"_a,
        "min_disparity"_a = 0.5f, "focal_px * baseline / disparity; 0 where the disparity is under min_disparity");

  using PyDetrSegmenter = StretchTask<rcdl::DetrSegmenter>;
  nb::class_<PyDetrSegmenter>(m, "DetrSegmenter")
      .def(
          "__init__",
          [](PyDetrSegmenter* self, nb::handle engine_arg, float conf_thresh, int max_dets, bool apply_sigmoid,
             bool coco_category_ids, const std::string& model_input, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::DetrConfig cfg;
            cfg.conf_thresh = conf_thresh;
            cfg.max_dets = max_dets;
            cfg.apply_sigmoid = apply_sigmoid;
            cfg.coco_category_ids = coco_category_ids;
            new (self) PyDetrSegmenter(engine, model_input, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.5f, "max_dets"_a = 300, "apply_sigmoid"_a = true,
          "coco_category_ids"_a = true, "model_input"_a = "rgb888", "backend"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyDetrSegmenter& p, const Contig& img, int w, int h, const std::string& fmt, int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;
            p.run(v);
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Stretch onto the input, infer and decode one frame; boxes and masks in source pixels")
      .def(
          "process_frame",
          [](PyDetrSegmenter& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;
            p.run(f.view());
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "frame"_a, "Segment a decoded VideoFrame without copying it out of the VPU's buffer")
      .def_prop_ro("backend",
                   [](const PyDetrSegmenter& p) { return std::string(rcdl::backendName(p.last_backend)); })
      .def_prop_ro("num_queries", [](const PyDetrSegmenter& p) { return p.task.numQueries(); })
      .def_prop_ro("num_classes", [](const PyDetrSegmenter& p) { return p.task.numClasses(); })
      .def_prop_ro("mask_size", [](const PyDetrSegmenter& p) {
        return nb::make_tuple(p.task.maskWidth(), p.task.maskHeight());
      });

  // --- decoded boxes + class scores, then NMS (PicoDet: PP-DocLayout-S) -------------
  m.def(
      "decode_box_scores",
      [](const Contig& boxes, const Contig& scores, float model_w, float model_h, float img_w, float img_h,
         float conf_thresh, float iou_thresh, int max_dets, bool class_major) {
        if (boxes.ndim() < 2 || boxes.shape(boxes.ndim() - 1) != 4 || scores.ndim() < 2) {
          throw std::invalid_argument("decode_box_scores: expected boxes [..., N, 4] and scores [..., C, N]");
        }
        const int n = static_cast<int>(boxes.shape(boxes.ndim() - 2));
        const std::size_t sa = scores.shape(scores.ndim() - 2), sb = scores.shape(scores.ndim() - 1);
        if ((class_major ? sb : sa) != static_cast<std::size_t>(n)) {
          throw std::invalid_argument("decode_box_scores: the scores do not cover the boxes");
        }
        rcdl::BoxScoreConfig cfg;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        return rcdl::decodeBoxScores(floatData(boxes, "decode_box_scores"), floatData(scores, "decode_box_scores"),
                                     n, static_cast<int>(class_major ? sa : sb), class_major, cfg, model_w,
                                     model_h, img_w, img_h);
      },
      "boxes"_a, "scores"_a, "model_w"_a, "model_h"_a, "img_w"_a, "img_h"_a, "conf_thresh"_a = 0.5f,
      "iou_thresh"_a = 0.6f, "max_dets"_a = 300, "class_major"_a = true,
      "Decode boxes (x1, y1, x2, y2 in model pixels) and class scores, per-class NMS, into an img_w x img_h image");

  using PyBoxScoreDetector = StretchTask<rcdl::BoxScoreDetector>;
  nb::class_<PyBoxScoreDetector>(m, "BoxScoreDetector")
      .def(
          "__init__",
          [](PyBoxScoreDetector* self, nb::handle engine_arg, float conf_thresh, float iou_thresh, int max_dets,
             const std::string& model_input, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            rcdl::BoxScoreConfig cfg;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_dets = max_dets;
            new (self) PyBoxScoreDetector(engine, model_input, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.5f, "iou_thresh"_a = 0.6f, "max_dets"_a = 300, "model_input"_a = "rgb888",
          "backend"_a = "auto", nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyBoxScoreDetector& p, const Contig& img, int w, int h, const std::string& fmt, int wstride,
             int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // resize + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Stretch onto the input, infer and decode one frame; boxes in source pixels")
      .def(
          "process_frame",
          [](PyBoxScoreDetector& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;
            p.run(f.view());
            return p.task.postprocess(p.last_w, p.last_h);
          },
          "frame"_a, "Detect on a decoded VideoFrame without copying it out of the VPU's buffer")
      .def(
          "postprocess",
          [](const PyBoxScoreDetector& p, int src_w, int src_h) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(src_w, src_h);
          },
          "src_w"_a, "src_h"_a, "Decode the bound outputs as they stand, for a src_w x src_h source")
      .def_prop_ro("backend",
                   [](const PyBoxScoreDetector& p) { return std::string(rcdl::backendName(p.last_backend)); })
      .def_prop_ro("num_boxes", [](const PyBoxScoreDetector& p) { return p.task.numBoxes(); })
      .def_prop_ro("num_classes", [](const PyBoxScoreDetector& p) { return p.task.numClasses(); });

  // --- OCR: DBNet detection + CRNN/CTC recognition ---------------------------------
  nb::class_<rcdl::TextBox>(m, "TextBox")
      .def(nb::init<>())
      .def_prop_ro(
          "pts",
          [](const rcdl::TextBox& b) {
            // TL, TR, BR, BL as a flat (8,) array: consecutive corners share an
            // edge, so it draws as a closed polyline and warps upright without
            // re-ordering. reshape(4, 2) for corner-wise work.
            return ownedArray<float>(b.pts, {8});
          },
          nb::rv_policy::move, "The quadrilateral's 4 corners as a flat (8,) float32 array")
      .def_ro("x1", &rcdl::TextBox::x1, "axis-aligned bbox of pts")
      .def_ro("y1", &rcdl::TextBox::y1)
      .def_ro("x2", &rcdl::TextBox::x2)
      .def_ro("y2", &rcdl::TextBox::y2)
      .def_ro("score", &rcdl::TextBox::score, "mean probability inside the region, in [0,1]")
      .def("__repr__", [](const rcdl::TextBox& b) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "TextBox(score=%.3f bbox=[%.1f,%.1f,%.1f,%.1f])", b.score,
                      b.x1, b.y1, b.x2, b.y2);
        return std::string(buf);
      });

  nb::class_<rcdl::OcrDetConfig>(m, "OcrDetConfig")
      .def(nb::init<>())
      .def_rw("bin_thresh", &rcdl::OcrDetConfig::bin_thresh)
      .def_rw("box_thresh", &rcdl::OcrDetConfig::box_thresh)
      .def_rw("unclip_ratio", &rcdl::OcrDetConfig::unclip_ratio)
      .def_rw("min_size", &rcdl::OcrDetConfig::min_size)
      .def_rw("min_box_side", &rcdl::OcrDetConfig::min_box_side)
      .def_rw("max_candidates", &rcdl::OcrDetConfig::max_candidates)
      .def_rw("connectivity", &rcdl::OcrDetConfig::connectivity)
      .def_rw("apply_sigmoid", &rcdl::OcrDetConfig::apply_sigmoid)
      .def("__repr__", [](const rcdl::OcrDetConfig& c) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "OcrDetConfig(bin=%.2f box=%.2f unclip=%.2f min_size=%d)",
                      c.bin_thresh, c.box_thresh, c.unclip_ratio, c.min_size);
        return std::string(buf);
      });

  nb::class_<rcdl::OcrRecConfig>(m, "OcrRecConfig")
      .def(nb::init<>())
      .def_rw("time_major", &rcdl::OcrRecConfig::time_major, "true => [1,T,C], false => [1,C,T]")
      .def_rw("apply_softmax", &rcdl::OcrRecConfig::apply_softmax)
      .def_rw("blank_index", &rcdl::OcrRecConfig::blank_index);

  nb::class_<rcdl::TextLine>(m, "TextLine")
      .def(nb::init<>())
      .def_ro("text", &rcdl::TextLine::text)
      .def_ro("score", &rcdl::TextLine::score,
              "mean confidence over the steps that emitted a character")
      .def("__repr__", [](const rcdl::TextLine& l) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.3f", l.score);
        return "TextLine(text='" + l.text + "' score=" + buf + ")";
      });

  m.def(
      "decode_text_boxes",
      [](const Contig& prob, const rcdl::OcrDetConfig& cfg, const LbTuple& lb) {
        const std::pair<int, int> hw = mapHW(prob, "decode_text_boxes");
        const float* p = floatData(prob, "decode_text_boxes");
        nb::gil_scoped_release nogil;  // connected components + hull fitting
        return rcdl::decodeTextBoxes(p, hw.first, hw.second, cfg, lbFromTuple(lb));
      },
      "prob"_a, "config"_a = rcdl::OcrDetConfig(),
      "letterbox"_a = LbTuple(1.0f, 0.0f, 0.0f, 0, 0, 0, 0),
      "Decode a DB probability map ((h, w) float32) into TextBoxes. The default letterbox has "
      "dst_w == 0, which means 'identity' — coordinates come back in probability-map pixels.");

  m.def(
      "sort_text_boxes",
      [](std::vector<rcdl::TextBox> boxes, float row_tol) {
        rcdl::sortTextBoxes(boxes, row_tol);
        return boxes;
      },
      "boxes"_a, "row_tol"_a = 10.0f,
      "Reading order: top to bottom, then left to right within a visual row. Returns a new list "
      "(the C++ sortTextBoxes() sorts in place; a Python list argument is not mutated).");

  m.def(
      "min_area_quad",
      [](const Contig& points) {
        if (elemCount(points) % 2 != 0) {
          throw std::invalid_argument("min_area_quad: expected an (n, 2) float32 array");
        }
        const float* p = floatData(points, "min_area_quad");
        const int n = static_cast<int>(elemCount(points) / 2);
        float out[8];
        float short_side = 0.0f;
        rcdl::minAreaQuad(p, n, out, &short_side);
        return nb::make_tuple(ownedArray<float>(out, {8}), short_side);
      },
      "points"_a,
      "Minimum-area enclosing rectangle of an (n, 2) point set; returns (corners8, short_side)");

  m.def(
      "unclip_quad",
      [](const Contig& quad, float ratio) {
        float in[8];
        quadFromArray(quad, in, "unclip_quad");
        float out[8];
        rcdl::unclipQuad(in, ratio, out);
        return ownedArray<float>(out, {8});
      },
      "quad"_a, "ratio"_a = 1.5f,
      "Expand a convex quadrilateral outward by the DB unclip distance area*ratio/perimeter");

  m.def(
      "ctc_greedy_decode",
      [](const Contig& logits, const std::vector<std::string>& dict, bool apply_softmax,
         int blank_index) {
        if (logits.ndim() != 2) {
          throw std::invalid_argument(
              "ctc_greedy_decode: expected a row-major (num_steps, num_classes) float32 array");
        }
        rcdl::OcrRecConfig cfg;
        cfg.apply_softmax = apply_softmax;
        cfg.blank_index = blank_index;
        const float* p = floatData(logits, "ctc_greedy_decode");
        return rcdl::ctcGreedyDecode(p, static_cast<int>(logits.shape(0)),
                                     static_cast<int>(logits.shape(1)), dict, cfg);
      },
      "logits"_a, "dict"_a, "apply_softmax"_a = false, "blank_index"_a = 0,
      "CTC best-path decode of a (num_steps, num_classes) float32 head into a TextLine");

  m.def("load_char_dict", &rcdl::loadCharDict, "path"_a, "paddle_special"_a = false,
        "One token per line, class-index order. `paddle_special` prepends the blank and appends "
        "the space token the reference decoder adds to a bare ppocr_keys file.");

  using PyTextDetector = BoundTask<rcdl::TextDetector>;
  nb::class_<PyTextDetector>(m, "TextDetector")
      .def(
          "__init__",
          [](PyTextDetector* self, nb::handle engine_arg, const rcdl::OcrDetConfig& cfg,
             const std::string& model_input, std::uint8_t pad, const std::string& backend,
             int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            new (self) PyTextDetector(engine, model_input, pad, backend, cfg, output_index);
          },
          "engine"_a, "config"_a = rcdl::OcrDetConfig(), "model_input"_a = "rgb888",
          "pad"_a = std::uint8_t(114), "backend"_a = "auto", "output_index"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyTextDetector& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; quadrilaterals in source pixels")
      .def(
          "process_frame",
          [](PyTextDetector& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Detect text in a decoded VideoFrame without copying it out of the VPU")
      .def(
          "postprocess",
          [](const PyTextDetector& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound output as it stands, for a given letterbox")
      .def_prop_ro("letterbox", [](const PyTextDetector& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend",
                   [](const PyTextDetector& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def_prop_ro("map_width", [](const PyTextDetector& p) { return p.task.mapWidth(); })
      .def_prop_ro("map_height", [](const PyTextDetector& p) { return p.task.mapHeight(); })
      .def("describe", [](const PyTextDetector& p) { return p.task.describe(); });

  using PyTextRecognizer = BoundRecognizer;
  nb::class_<PyTextRecognizer>(m, "TextRecognizer")
      .def(
          "__init__",
          [](PyTextRecognizer* self, nb::handle engine_arg, const std::string& dict_path,
             const rcdl::OcrRecConfig& cfg, bool paddle_special, const std::string& model_input,
             const std::string& fit, float input_scale, float input_shift,
             const std::string& backend, int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            new (self) PyTextRecognizer(engine, model_input, fit, input_scale, input_shift,
                                        backend, rcdl::loadCharDict(dict_path, paddle_special),
                                        cfg, output_index);
          },
          "engine"_a, "dict_path"_a, "config"_a = rcdl::OcrRecConfig(), "paddle_special"_a = false,
          "model_input"_a = "rgb888", "fit"_a = "pad", "input_scale"_a = 1.0f / 255.0f,
          "input_shift"_a = 0.0f, "backend"_a = "auto", "output_index"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "__init__",
          [](PyTextRecognizer* self, nb::handle engine_arg, const std::vector<std::string>& dict,
             const rcdl::OcrRecConfig& cfg, const std::string& model_input, const std::string& fit,
             float input_scale, float input_shift, const std::string& backend, int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // The overload for an already-loaded dictionary: several Engines
            // (one per NPU core) sharing one 6625-entry table.
            new (self) PyTextRecognizer(engine, model_input, fit, input_scale, input_shift,
                                        backend, dict, cfg, output_index);
          },
          "engine"_a, "dict"_a, "config"_a = rcdl::OcrRecConfig(), "model_input"_a = "rgb888",
          "fit"_a = "pad", "input_scale"_a = 1.0f / 255.0f, "input_shift"_a = 0.0f,
          "backend"_a = "auto", "output_index"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyTextRecognizer& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // resize + NPU infer + CTC collapse
            p.run(v);
            return p.task.postprocess();
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Recognize ONE already-cropped, upright text line. The crop-and-warp step between "
          "TextDetector and here is the caller's: a TextBox is a quadrilateral in source pixels, "
          "and warping it upright is a host image operation, not a decode.")
      .def(
          "process_frame",
          [](PyTextRecognizer& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;
            p.run(f.view());
            return p.task.postprocess();
          },
          "frame"_a, "Recognize a decoded VideoFrame that already holds one upright text line")
      .def(
          "postprocess",
          [](const PyTextRecognizer& p) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess();
          },
          "Decode the bound output as it stands (the caller ran preproc + infer)")
      .def_prop_ro("dict", [](const PyTextRecognizer& p) { return p.task.dict(); })
      .def_prop_ro("num_steps", [](const PyTextRecognizer& p) { return p.task.numSteps(); })
      .def_prop_ro("num_classes", [](const PyTextRecognizer& p) { return p.task.numClasses(); })
      .def_prop_ro("time_major", [](const PyTextRecognizer& p) { return p.task.timeMajor(); })
      .def_prop_ro("input_width", [](const PyTextRecognizer& p) { return p.in_w; })
      .def_prop_ro("input_height", [](const PyTextRecognizer& p) { return p.in_h; })
      .def_prop_ro("float_input", [](const PyTextRecognizer& p) { return p.float_input; },
                   "Does the model take f32 pixels (and so `input_scale`/`input_shift`)?")
      .def_prop_ro("fit_width", [](const PyTextRecognizer& p) { return p.last_fit_w; },
                   "Columns the last crop occupied, which is input_width unless fit=\"pad\" "
                   "left a padded remainder")
      .def_prop_ro("backend",
                   [](const PyTextRecognizer& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def("describe", [](const PyTextRecognizer& p) { return p.task.describe(); });

  // --- OCR: text-line orientation ----------------------------------------------
  nb::class_<rcdl::TextOrientation>(m, "TextOrientation")
      .def_ro("label", &rcdl::TextOrientation::label, "0 = upright, 1 = rotated 180 degrees")
      .def_ro("score", &rcdl::TextOrientation::score)
      .def_ro("flip180", &rcdl::TextOrientation::flip180,
              "label == 1 and score > threshold: rotate the crop before recognising it")
      .def("__repr__", [](const rcdl::TextOrientation& o) {
        char buf[80];
        std::snprintf(buf, sizeof(buf), "TextOrientation(label=%d score=%.3f%s)", o.label,
                      o.score, o.flip180 ? " flip180" : "");
        return std::string(buf);
      });

  m.def("ocr_line_fit_width", &rcdl::ocrLineFitWidth, "src_w"_a, "src_h"_a, "dst_w"_a,
        "dst_h"_a,
        "Columns a line crop occupies in a dst_w x dst_h input under PP-OCR's fit "
        "(scale to the height, cap the width, anchor top-left, pad the rest)");

  m.def(
      "decode_text_orientation",
      [](const Contig& scores, float thresh) {
        const float* p = floatData(scores, "decode_text_orientation");
        return rcdl::decodeTextOrientation(p, static_cast<int>(elemCount(scores)), thresh);
      },
      "scores"_a, "thresh"_a = 0.9f,
      "Decode a direction head's output ([1,2]) into a TextOrientation");

  using PyTextAngleClassifier = BoundAngleClassifier;
  nb::class_<PyTextAngleClassifier>(m, "TextAngleClassifier")
      .def(
          "__init__",
          [](PyTextAngleClassifier* self, nb::handle engine_arg, float thresh,
             const std::string& model_input, std::uint8_t pad, const std::string& backend,
             int output_index) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            new (self) PyTextAngleClassifier(engine, model_input, pad, backend, thresh,
                                             output_index);
          },
          "engine"_a, "thresh"_a = 0.9f, "model_input"_a = "bgr888", "pad"_a = std::uint8_t(0),
          "backend"_a = "auto", "output_index"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyTextAngleClassifier& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox -> NPU -> argmax
            p.run(v);
            return p.task.postprocess();
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Is this cropped text line upright or upside down?")
      .def(
          "process_frame",
          [](PyTextAngleClassifier& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;
            p.run(f.view());
            return p.task.postprocess();
          },
          "frame"_a)
      .def(
          "postprocess",
          [](const PyTextAngleClassifier& p) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess();
          },
          "Decode the bound output as it stands (the caller ran preproc + infer)")
      .def_prop_ro("threshold", [](const PyTextAngleClassifier& p) { return p.task.threshold(); })
      .def_prop_ro("input_width", [](const PyTextAngleClassifier& p) { return p.in_w; })
      .def_prop_ro("input_height", [](const PyTextAngleClassifier& p) { return p.in_h; })
      .def_prop_ro("fit_width", [](const PyTextAngleClassifier& p) { return p.last_fit_w; },
                   "Columns the last crop occupied; the rest of the input was padding")
      .def_prop_ro("backend",
                   [](const PyTextAngleClassifier& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def("describe", [](const PyTextAngleClassifier& p) { return p.task.describe(); });

  // --- face detection (RetinaFace) --------------------------------------------------
  nb::class_<rcdl::FaceDetection>(m, "FaceDetection")
      .def(nb::init<>())
      .def_ro("x1", &rcdl::FaceDetection::x1)
      .def_ro("y1", &rcdl::FaceDetection::y1)
      .def_ro("x2", &rcdl::FaceDetection::x2)
      .def_ro("y2", &rcdl::FaceDetection::y2)
      .def_ro("score", &rcdl::FaceDetection::score, "face-class probability in [0,1]")
      .def_ro("landmarks", &rcdl::FaceDetection::landmarks,
              "5 (x, y) pairs in source pixels: left eye, right eye, nose, left mouth, right "
              "mouth ('left' is the viewer's left)")
      .def("__repr__", [](const rcdl::FaceDetection& f) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "FaceDetection(score=%.3f box=[%.1f,%.1f,%.1f,%.1f])",
                      f.score, f.x1, f.y1, f.x2, f.y2);
        return std::string(buf);
      });

  nb::class_<rcdl::FaceConfig>(m, "FaceConfig")
      .def(nb::init<>())
      .def_rw("input_w", &rcdl::FaceConfig::input_w)
      .def_rw("input_h", &rcdl::FaceConfig::input_h)
      .def_rw("conf_thresh", &rcdl::FaceConfig::conf_thresh)
      .def_rw("iou_thresh", &rcdl::FaceConfig::iou_thresh)
      .def_rw("max_faces", &rcdl::FaceConfig::max_faces)
      .def_rw("var_center", &rcdl::FaceConfig::var_center,
              "scales centre AND landmark offsets — never the log-size deltas")
      .def_rw("var_size", &rcdl::FaceConfig::var_size)
      .def_rw("steps", &rcdl::FaceConfig::steps)
      .def_rw("min_sizes", &rcdl::FaceConfig::min_sizes)
      .def_rw("clip", &rcdl::FaceConfig::clip)
      .def_rw("face_class", &rcdl::FaceConfig::face_class)
      .def_rw("apply_softmax", &rcdl::FaceConfig::apply_softmax);

  nb::class_<rcdl::FaceHeadLayout>(m, "FaceHeadLayout")
      .def_ro("loc_index", &rcdl::FaceHeadLayout::loc_index)
      .def_ro("conf_index", &rcdl::FaceHeadLayout::conf_index)
      .def_ro("landm_index", &rcdl::FaceHeadLayout::landm_index)
      .def_ro("num_priors", &rcdl::FaceHeadLayout::num_priors, "N, as read from the model")
      .def_ro("input_w", &rcdl::FaceHeadLayout::input_w)
      .def_ro("input_h", &rcdl::FaceHeadLayout::input_h)
      .def("describe", &rcdl::FaceHeadLayout::describe)
      .def("__repr__", [](const rcdl::FaceHeadLayout& l) { return l.describe(); });

  m.def(
      "generate_priors",
      [](int input_w, int input_h, rcdl::FaceConfig cfg) {
        cfg.input_w = input_w;
        cfg.input_h = input_h;
        return priorsArray(rcdl::generatePriors(cfg));
      },
      "input_w"_a, "input_h"_a, "config"_a = rcdl::FaceConfig(),
      "The prior ('anchor') boxes for a canvas, as an (N, 4) float32 array of normalized "
      "(cx, cy, w, h) in the exact order the network's output rows are in");

  m.def(
      "decode_faces",
      [](const Contig& loc, const Contig& conf, const Contig& landm, const LbTuple& lb,
         const rcdl::FaceConfig& cfg) {
        const float* lp = floatData(loc, "decode_faces loc");
        const float* cp = floatData(conf, "decode_faces conf");
        const float* mp = floatData(landm, "decode_faces landm");
        const std::vector<int> ls = shapeOf(loc), cs = shapeOf(conf), ms = shapeOf(landm);
        nb::gil_scoped_release nogil;
        // The priors are regenerated from cfg here rather than taken as an
        // argument: they are not data, they are the configuration, and
        // decodeFaces() throws when the count does not match the tensors.
        return rcdl::decodeFaces(lp, ls, cp, cs, mp, ms, rcdl::generatePriors(cfg), cfg,
                                 lbFromTuple(lb));
      },
      "loc"_a, "conf"_a, "landm"_a, "letterbox"_a, "config"_a = rcdl::FaceConfig(),
      "Decode the three RetinaFace branches — loc (N,4), conf (N,2), landm (N,10), or their "
      "channels-first transposes — into FaceDetections in source pixels");

  using PyFaceDetector = BoundTask<rcdl::FaceDetector>;
  m.def(
      "arcface_template",
      [](int out_w, int out_h) {
        float tpl[10];
        rcdl::arcFaceTemplate(tpl, out_w, out_h);
        return ownedArray<float>(tpl, {5, 2});
      },
      "out_w"_a = 112, "out_h"_a = 112,
      "The canonical 5-point pose ArcFace-family models are trained on, as (5,2)");

  m.def(
      "similarity_transform",
      [](const Contig& src, const Contig& dst) {
        float s[10], d[10], m6[6];
        quadOrFive(src, s, "similarity_transform src");
        quadOrFive(dst, d, "similarity_transform dst");
        rcdl::similarityTransform(s, d, m6);
        return ownedArray<float>(m6, {2, 3});
      },
      "src"_a, "dst"_a,
      "Least-squares similarity (rotation + uniform scale + translation) mapping five "
      "source points onto five target points, as a (2,3) affine matrix");

  m.def(
      "face_align_transform",
      [](const Contig& landmarks, int out_w, int out_h) {
        float l[10], m6[6];
        quadOrFive(landmarks, l, "face_align_transform landmarks");
        rcdl::faceAlignTransform(l, out_w, out_h, m6);
        return ownedArray<float>(m6, {2, 3});
      },
      "landmarks"_a, "out_w"_a = 112, "out_h"_a = 112,
      "The (2,3) affine that warps a face's five landmarks onto the ArcFace template — "
      "feed it to cv2.warpAffine to get the crop an identity model expects");

  // --- face recognition (identity embedding) -----------------------------------------
  nb::class_<rcdl::FaceRecognizer>(m, "FaceRecognizer")
      .def(
          "__init__",
          [](rcdl::FaceRecognizer* self, nb::handle engine_arg, const std::string& model_input,
             bool normalize, std::uint8_t pad, int output_index) {
            rcdl::FaceRecogConfig cfg;
            cfg.model_input = formatFromName(model_input);
            cfg.normalize = normalize;
            cfg.pad = pad;
            new (self) rcdl::FaceRecognizer(engineFrom(engine_arg), cfg, output_index);
          },
          "engine"_a, "model_input"_a = "rgb888", "normalize"_a = true,
          "pad"_a = std::uint8_t(0), "output_index"_a = 0, nb::keep_alive<1, 2>())
      .def(
          "embed",
          [](rcdl::FaceRecognizer& r, const Contig& img, int w, int h, const std::string& fmt,
             const Contig& landmarks, const StudioRange& studio_range,
             const std::string& matrix) {
            float l[10];
            quadOrFive(landmarks, l, "FaceRecognizer.embed landmarks");
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            std::vector<float> e;
            {
              nb::gil_scoped_release nogil;  // CPU warp + NPU
              e = r.embed(v, l);
            }
            return ownedArray<float>(e.data(), {e.size()});
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "landmarks"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Warp the five landmarks onto the ArcFace template and embed — the entry point to "
          "prefer, because it owns the conventions the warp has to respect")
      .def(
          "run_transform",
          [](rcdl::FaceRecognizer& r, const Contig& img, int w, int h, const std::string& fmt,
             const std::vector<float>& m, const StudioRange& studio_range,
             const std::string& matrix) {
            if (m.size() != 6) throw std::invalid_argument("run_transform: m must have 6 values (2x3)");
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            std::vector<float> e;
            {
              nb::gil_scoped_release nogil;
              e = r.runTransform(v, m.data());
            }
            return ownedArray<float>(e.data(), {e.size()});
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "m"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Run the model on the crop the 2x3 affine m (source to input pixels) takes; raw output")
      .def(
          "embed_aligned",
          [](rcdl::FaceRecognizer& r, const Contig& img, int w, int h, const std::string& fmt, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            std::vector<float> e;
            {
              nb::gil_scoped_release nogil;
              e = r.embedAligned(v);
            }
            return ownedArray<float>(e.data(), {e.size()});
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Embed a crop ALREADY aligned to the template at the model's input size")
      .def_prop_ro("dim", &rcdl::FaceRecognizer::dim)
      .def_prop_ro("input_width", &rcdl::FaceRecognizer::inputWidth)
      .def_prop_ro("input_height", &rcdl::FaceRecognizer::inputHeight)
      .def_prop_ro("last_transform", [](const rcdl::FaceRecognizer& r) {
        return ownedArray<float>(r.lastTransform().data(), {std::size_t(2), std::size_t(3)});
      });

  nb::class_<PyFaceDetector>(m, "FaceDetector")
      .def(
          "__init__",
          [](PyFaceDetector* self, nb::handle engine_arg, float conf_thresh, float iou_thresh,
             int max_faces, bool apply_softmax, const rcdl::FaceConfig& base,
             const std::string& model_input, std::uint8_t pad, const std::string& backend) {
            rcdl::Engine& engine = engineFrom(engine_arg);
            // The canvas comes from the model's own input tensor (FaceDetector
            // overrides cfg.input_w/h), and the prior count is cross-checked
            // against the model's anchor count at construction.
            rcdl::FaceConfig cfg = base;
            cfg.conf_thresh = conf_thresh;
            cfg.iou_thresh = iou_thresh;
            cfg.max_faces = max_faces;
            cfg.apply_softmax = apply_softmax;
            new (self) PyFaceDetector(engine, model_input, pad, backend, cfg);
          },
          "engine"_a, "conf_thresh"_a = 0.5f, "iou_thresh"_a = 0.4f, "max_faces"_a = 100,
          "apply_softmax"_a = false, "config"_a = rcdl::FaceConfig(),
          // BGR888, not RGB888 like every YOLO head here: RetinaFace is trained
          // with BGR channel order and BGR mean subtraction. Feeding RGB does
          // not error and does not scatter the landmarks — it quietly costs the
          // model most of its recall (on a two-face frame it finds one).
          "model_input"_a = "bgr888", "pad"_a = std::uint8_t(114), "backend"_a = "auto",
          nb::keep_alive<1, 2>())
      .def(
          "process",
          [](PyFaceDetector& p, const Contig& img, int w, int h, const std::string& fmt,
             int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // RGA letterbox + NPU infer + decode
            p.run(v);
            return p.task.postprocess(p.last_lb);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Preprocess, infer and decode one frame; boxes and landmarks in source pixels")
      .def(
          "process_frame",
          [](PyFaceDetector& p, const rcdl::VideoFrame& f) {
            nb::gil_scoped_release nogil;  // RGA reads the decoder's dma-buf directly
            p.run(f.view());
            return p.task.postprocess(p.last_lb);
          },
          "frame"_a, "Detect faces in a decoded VideoFrame without copying it out of the VPU")
      .def(
          "postprocess",
          [](const PyFaceDetector& p, const LbTuple& lb) {
            nb::gil_scoped_release nogil;
            return p.task.postprocess(lbFromTuple(lb));
          },
          "letterbox"_a, "Decode the bound outputs as they stand, for a given letterbox")
      .def_prop_ro("letterbox", [](const PyFaceDetector& p) { return lbToTuple(p.last_lb); })
      .def_prop_ro("backend",
                   [](const PyFaceDetector& p) {
                     return std::string(rcdl::backendName(p.last_backend));
                   })
      .def_prop_ro("layout", [](const PyFaceDetector& p) { return p.task.layout(); },
                   nb::rv_policy::copy, "Which output holds which branch, plus the anchor count")
      .def_prop_ro(
          "priors", [](const PyFaceDetector& p) { return priorsArray(p.task.priors()); },
          nb::rv_policy::move, "The generated prior set as an (N, 4) array, in output-row order");
  // ===========================================================================
  // Sparse local features (XFeat) — tasks/features.h
  // ===========================================================================
  //
  // The decoder is exposed as a free function on top of the three raw maps, the
  // same shape the numpy oracle in tests/test_features.py checks, and the
  // Engine-bound extractor is a thin wrapper over it. Matching comes back as
  // numpy arrays rather than a list of objects because the next thing anyone
  // does with correspondences is feed them to cv2.findHomography.

  nb::class_<rcdl::XfeatConfig>(m, "XfeatConfig")
      .def(nb::init<>())
      .def_rw("detection_thresh", &rcdl::XfeatConfig::detection_thresh)
      .def_rw("nms_kernel", &rcdl::XfeatConfig::nms_kernel)
      .def_rw("top_k", &rcdl::XfeatConfig::top_k);

  nb::class_<rcdl::FeatureSet>(m, "FeatureSet")
      .def_prop_ro(
          "xy",
          [](const rcdl::FeatureSet& f) {
            std::vector<float> xy(f.size() * 2);
            for (std::size_t i = 0; i < f.size(); ++i) {
              xy[2 * i] = f.keypoints[i].x;
              xy[2 * i + 1] = f.keypoints[i].y;
            }
            return ownedArray<float>(xy.data(), {f.size(), 2});
          },
          nb::rv_policy::move, "(N, 2) keypoints in ORIGINAL-image pixels")
      .def_prop_ro(
          "scores",
          [](const rcdl::FeatureSet& f) {
            std::vector<float> s(f.size());
            for (std::size_t i = 0; i < f.size(); ++i) s[i] = f.keypoints[i].score;
            return ownedArray<float>(s.data(), {f.size()});
          },
          nb::rv_policy::move, "(N,) detector probability times neighbourhood reliability")
      .def_prop_ro(
          "descriptors",
          [](const rcdl::FeatureSet& f) {
            return ownedArray<float>(f.descriptors.data(),
                                     {f.size(), static_cast<std::size_t>(f.dim)});
          },
          nb::rv_policy::move, "(N, 64) L2-normalized rows — a dot product IS the cosine")
      .def_prop_ro("dim", [](const rcdl::FeatureSet& f) { return f.dim; })
      .def("__len__", [](const rcdl::FeatureSet& f) { return f.size(); });

  m.def(
      "xfeat_preprocess",
      [](const Contig& bgr, int in_w, int in_h) {
        if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
          throw std::invalid_argument("xfeat_preprocess: expected an HxWx3 uint8 BGR image");
        }
        const int h = static_cast<int>(bgr.shape(0));
        const int w = static_cast<int>(bgr.shape(1));
        std::vector<float> out;
        float sx = 1.0f, sy = 1.0f;
        rcdl::xfeatPreprocess(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3, in_w,
                              in_h, out, &sx, &sy);
        return nb::make_tuple(
            ownedArray<float>(out.data(), {1, 1, static_cast<std::size_t>(in_h),
                                           static_cast<std::size_t>(in_w)}),
            sx, sy);
      },
      "bgr"_a, "in_w"_a = 640, "in_h"_a = 480,
      "Grayscale (channel MEAN, not luma) + resize + InstanceNorm into the model's "
      "[1,1,H,W] input. Returns (input, scale_x, scale_y).");

  m.def(
      "decode_xfeat",
      [](const Contig& feats, const Contig& kpts, const Contig& rel,
         const rcdl::XfeatConfig& cfg, float scale_x, float scale_y) {
        // [C,H,W] or [1,C,H,W]: the leading 1 is optional, so read the three
        // dims that matter off the end rather than by absolute position.
        auto dim = [](const Contig& a, std::size_t i) {
          return static_cast<int>(a.shape(a.ndim() - 3 + i));
        };
        for (const Contig* a : {&feats, &kpts, &rel}) {
          if (a->ndim() < 3 || a->ndim() > 4 || a->dtype() != nb::dtype<float>()) {
            throw std::invalid_argument(
                "decode_xfeat: expected float32 [C,H,W] or [1,C,H,W] maps");
          }
        }
        const int fh = dim(feats, 1), fw = dim(feats, 2);
        if (dim(feats, 0) != 64 || dim(kpts, 0) != 65 || dim(rel, 0) != 1) {
          throw std::invalid_argument(
              "decode_xfeat: channel counts must be 64 / 65 / 1 (feats/keypoints/reliability)");
        }
        if (dim(kpts, 1) != fh || dim(kpts, 2) != fw || dim(rel, 1) != fh ||
            dim(rel, 2) != fw) {
          throw std::invalid_argument("decode_xfeat: the three maps must share (H,W)");
        }
        return rcdl::decodeXfeat(static_cast<const float*>(feats.data()),
                                 static_cast<const float*>(kpts.data()),
                                 static_cast<const float*>(rel.data()), fh, fw, fh * 8, fw * 8,
                                 cfg, scale_x, scale_y);
      },
      "feats"_a, "keypoints"_a, "reliability"_a, "config"_a = rcdl::XfeatConfig{},
      "scale_x"_a = 1.0f, "scale_y"_a = 1.0f,
      "Decode the three XFeat maps into sparse features (softmax -> NMS -> top-k -> "
      "bicubic descriptor sampling), in original-image pixels.");

  m.def(
      "match_features",
      [](const rcdl::FeatureSet& a, const rcdl::FeatureSet& b, float min_cossim) {
        std::vector<rcdl::FeatureMatch> m2;
        {
          nb::gil_scoped_release nogil;  // O(|a|*|b|*64), OpenMP inside
          m2 = rcdl::matchFeatures(a, b, min_cossim);
        }
        std::vector<int> pairs(m2.size() * 2);
        std::vector<float> scores(m2.size());
        for (std::size_t i = 0; i < m2.size(); ++i) {
          pairs[2 * i] = m2[i].a;
          pairs[2 * i + 1] = m2[i].b;
          scores[i] = m2[i].score;
        }
        return nb::make_tuple(ownedArray<int>(pairs.data(), {m2.size(), 2}),
                              ownedArray<float>(scores.data(), {m2.size()}));
      },
      "a"_a, "b"_a, "min_cossim"_a = 0.82f,
      "Mutual nearest-neighbour matching with a cosine floor. Returns "
      "((M,2) int32 index pairs, (M,) cosines). O(|a|*|b|*dim).");

  nb::class_<rcdl::FeatureExtractor>(m, "FeatureExtractor")
      .def(
          "__init__",
          [](rcdl::FeatureExtractor* self, nb::handle engine_arg, const rcdl::XfeatConfig& cfg,
             int output_base) {
            new (self) rcdl::FeatureExtractor(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::XfeatConfig{}, "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "extract",
          [](rcdl::FeatureExtractor& e, const Contig& bgr) {
            if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
              throw std::invalid_argument("extract: expected an HxWx3 uint8 BGR image");
            }
            const int h = static_cast<int>(bgr.shape(0));
            const int w = static_cast<int>(bgr.shape(1));
            nb::gil_scoped_release nogil;  // CPU preproc + NPU infer + CPU decode
            return e.extract(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3);
          },
          "bgr"_a, "Preprocess + infer + decode one BGR frame")
      .def("postprocess", &rcdl::FeatureExtractor::postprocess, "scale_x"_a = 1.0f,
           "scale_y"_a = 1.0f)
      .def_prop_ro("input_width", &rcdl::FeatureExtractor::inputWidth)
      .def_prop_ro("input_height", &rcdl::FeatureExtractor::inputHeight)
      .def_prop_ro("config", &rcdl::FeatureExtractor::config, nb::rv_policy::copy);
  // ===========================================================================
  // SuperPoint sparse local features — tasks/features.h
  // ===========================================================================
  //
  // The hybrid route: the NPU runs the SuperPoint CNN backbone and returns two
  // dense maps (raw logits 65ch, raw descriptors 256ch); the CPU decoder does
  // softmax -> NMS -> top-k -> bilinear descriptor sampling.

  nb::class_<rcdl::SuperPointConfig>(m, "SuperPointConfig")
      .def(
          "__init__",
          [](rcdl::SuperPointConfig* self, float detection_thresh, int nms_radius,
             int remove_borders, int top_k) {
            new (self) rcdl::SuperPointConfig{detection_thresh, nms_radius, remove_borders,
                                              top_k};
          },
          "detection_thresh"_a = rcdl::SuperPointConfig{}.detection_thresh,
          "nms_radius"_a = rcdl::SuperPointConfig{}.nms_radius,
          "remove_borders"_a = rcdl::SuperPointConfig{}.remove_borders,
          "top_k"_a = rcdl::SuperPointConfig{}.top_k)
      .def_rw("detection_thresh", &rcdl::SuperPointConfig::detection_thresh)
      .def_rw("nms_radius", &rcdl::SuperPointConfig::nms_radius)
      .def_rw("remove_borders", &rcdl::SuperPointConfig::remove_borders)
      .def_rw("top_k", &rcdl::SuperPointConfig::top_k);

  m.def(
      "superpoint_preprocess",
      [](const Contig& bgr, int in_w, int in_h) {
        if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
          throw std::invalid_argument("superpoint_preprocess: expected an HxWx3 uint8 BGR image");
        }
        const int h = static_cast<int>(bgr.shape(0));
        const int w = static_cast<int>(bgr.shape(1));
        std::vector<float> out;
        float sx = 1.0f, sy = 1.0f;
        rcdl::superpointPreprocess(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3,
                                   in_w, in_h, out, &sx, &sy);
        return nb::make_tuple(
            ownedArray<float>(out.data(), {1, 1, static_cast<std::size_t>(in_h),
                                           static_cast<std::size_t>(in_w)}),
            sx, sy);
      },
      "bgr"_a, "in_w"_a = 1024, "in_h"_a = 1024,
      "Luma (Rec.601, BGR order) + bilinear resize + /255 into the model's [1,1,H,W] "
      "input. Returns (input, scale_x, scale_y).");

  m.def(
      "decode_superpoint",
      [](const Contig& logits, const Contig& desc, const rcdl::SuperPointConfig& cfg,
         float scale_x, float scale_y) {
        auto dim = [](const Contig& a, std::size_t i) {
          return static_cast<int>(a.shape(a.ndim() - 3 + i));
        };
        for (const Contig* a : {&logits, &desc}) {
          if (a->ndim() < 3 || a->ndim() > 4 || a->dtype() != nb::dtype<float>()) {
            throw std::invalid_argument(
                "decode_superpoint: expected float32 [C,H,W] or [1,C,H,W] maps");
          }
        }
        const int fh = dim(logits, 1), fw = dim(logits, 2);
        if (dim(logits, 0) != 65 || dim(desc, 0) != 256) {
          throw std::invalid_argument(
              "decode_superpoint: channel counts must be 65 / 256 (logits/descriptors)");
        }
        if (dim(desc, 1) != fh || dim(desc, 2) != fw) {
          throw std::invalid_argument("decode_superpoint: the two maps must share (H,W)");
        }
        return rcdl::decodeSuperPoint(static_cast<const float*>(logits.data()),
                                      static_cast<const float*>(desc.data()), fh, fw, fh * 8,
                                      fw * 8, cfg, scale_x, scale_y);
      },
      "logits"_a, "descriptors"_a, "config"_a = rcdl::SuperPointConfig{}, "scale_x"_a = 1.0f,
      "scale_y"_a = 1.0f,
      "Decode raw SuperPoint maps into sparse features (softmax -> NMS -> top-k -> "
      "bilinear descriptor sampling), in original-image pixels.");

  nb::class_<rcdl::SuperPointFeatureExtractor>(m, "SuperPointFeatureExtractor")
      .def(
          "__init__",
          [](rcdl::SuperPointFeatureExtractor* self, nb::handle engine_arg,
             const rcdl::SuperPointConfig& cfg, int output_base) {
            new (self) rcdl::SuperPointFeatureExtractor(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::SuperPointConfig{}, "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "extract",
          [](rcdl::SuperPointFeatureExtractor& e, const Contig& bgr) {
            if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
              throw std::invalid_argument("extract: expected an HxWx3 uint8 BGR image");
            }
            const int h = static_cast<int>(bgr.shape(0));
            const int w = static_cast<int>(bgr.shape(1));
            nb::gil_scoped_release nogil;  // CPU preproc + NPU infer + CPU decode
            return e.extract(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3);
          },
          "bgr"_a, "Preprocess + infer + decode one BGR frame")
      .def("postprocess", &rcdl::SuperPointFeatureExtractor::postprocess, "scale_x"_a = 1.0f,
           "scale_y"_a = 1.0f)
      .def_prop_ro("input_width", &rcdl::SuperPointFeatureExtractor::inputWidth)
      .def_prop_ro("input_height", &rcdl::SuperPointFeatureExtractor::inputHeight)
      .def_prop_ro("config", &rcdl::SuperPointFeatureExtractor::config, nb::rv_policy::copy);

  // ===========================================================================
  // ALIKED sparse local features — tasks/features.h
  // ===========================================================================
  //
  // Dense-map head: the NPU returns score_map [1,1,H,W] and feature_map
  // [1,D,H,W]; the CPU does single-window local-max NMS -> top-k -> L2-normalized
  // descriptor sampling.

  nb::class_<rcdl::AlikedConfig>(m, "AlikedConfig")
      .def(
          "__init__",
          [](rcdl::AlikedConfig* self, int top_k, int nms_kernel, float detection_thresh,
             int input_size, int descriptor_dim) {
            new (self) rcdl::AlikedConfig{top_k, nms_kernel, detection_thresh, input_size,
                                          descriptor_dim};
          },
          "top_k"_a = rcdl::AlikedConfig{}.top_k,
          "nms_kernel"_a = rcdl::AlikedConfig{}.nms_kernel,
          "detection_thresh"_a = rcdl::AlikedConfig{}.detection_thresh,
          "input_size"_a = rcdl::AlikedConfig{}.input_size,
          "descriptor_dim"_a = rcdl::AlikedConfig{}.descriptor_dim)
      .def_rw("top_k", &rcdl::AlikedConfig::top_k)
      .def_rw("nms_kernel", &rcdl::AlikedConfig::nms_kernel)
      .def_rw("detection_thresh", &rcdl::AlikedConfig::detection_thresh)
      .def_rw("input_size", &rcdl::AlikedConfig::input_size)
      .def_rw("descriptor_dim", &rcdl::AlikedConfig::descriptor_dim);

  m.def(
      "aliked_preprocess",
      [](const Contig& bgr, int size) {
        if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
          throw std::invalid_argument("aliked_preprocess: expected an HxWx3 uint8 BGR image");
        }
        const int h = static_cast<int>(bgr.shape(0));
        const int w = static_cast<int>(bgr.shape(1));
        std::vector<float> out;
        float sx = 1.0f, sy = 1.0f;
        rcdl::alikedPreprocess(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3, size,
                               out, &sx, &sy);
        return nb::make_tuple(
            ownedArray<float>(out.data(), {1, 3, static_cast<std::size_t>(size),
                                           static_cast<std::size_t>(size)}),
            sx, sy);
      },
      "bgr"_a, "size"_a = 640,
      "BGR -> bilinear resize to size x size, BGR->RGB, /255 -> [1,3,size,size] float. "
      "Returns (input, scale_x, scale_y).");

  m.def(
      "decode_aliked",
      [](const Contig& score, const Contig& feat, const rcdl::AlikedConfig& cfg, float scale_x,
         float scale_y) {
        auto dim = [](const Contig& a, std::size_t i) {
          return static_cast<int>(a.shape(a.ndim() - 3 + i));
        };
        for (const Contig* a : {&score, &feat}) {
          if (a->ndim() < 3 || a->ndim() > 4 || a->dtype() != nb::dtype<float>()) {
            throw std::invalid_argument(
                "decode_aliked: expected float32 [C,H,W] or [1,C,H,W] maps");
          }
        }
        const int h = dim(score, 1), w = dim(score, 2);
        if (dim(score, 0) != 1) {
          throw std::invalid_argument("decode_aliked: score_map must have 1 channel");
        }
        const int d = dim(feat, 0);
        if (dim(feat, 1) != h || dim(feat, 2) != w) {
          throw std::invalid_argument("decode_aliked: score_map and feature_map must share (H,W)");
        }
        return rcdl::decodeAliked(static_cast<const float*>(score.data()),
                                  static_cast<const float*>(feat.data()), d, h, w, cfg, scale_x,
                                  scale_y);
      },
      "score_map"_a, "feature_map"_a, "config"_a = rcdl::AlikedConfig{}, "scale_x"_a = 1.0f,
      "scale_y"_a = 1.0f,
      "Decode dense ALIKED maps (local-max NMS -> top-k -> L2-normalized descriptors), in "
      "original-image pixels.");

  nb::class_<rcdl::AlikedFeatureExtractor>(m, "AlikedFeatureExtractor")
      .def(
          "__init__",
          [](rcdl::AlikedFeatureExtractor* self, nb::handle engine_arg,
             const rcdl::AlikedConfig& cfg, int output_base) {
            new (self) rcdl::AlikedFeatureExtractor(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::AlikedConfig{}, "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "extract",
          [](rcdl::AlikedFeatureExtractor& e, const Contig& bgr) {
            if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
              throw std::invalid_argument("extract: expected an HxWx3 uint8 BGR image");
            }
            const int h = static_cast<int>(bgr.shape(0));
            const int w = static_cast<int>(bgr.shape(1));
            nb::gil_scoped_release nogil;  // CPU preproc + NPU infer + CPU decode
            return e.extract(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3);
          },
          "bgr"_a, "Preprocess + infer + decode one BGR frame")
      .def("postprocess", &rcdl::AlikedFeatureExtractor::postprocess, "scale_x"_a = 1.0f,
           "scale_y"_a = 1.0f)
      .def_prop_ro("input_width", &rcdl::AlikedFeatureExtractor::inputWidth)
      .def_prop_ro("input_height", &rcdl::AlikedFeatureExtractor::inputHeight)
      .def_prop_ro("config", &rcdl::AlikedFeatureExtractor::config, nb::rv_policy::copy);

  // ===========================================================================
  // Neural matchers — LightGlue / MINIMA-LightGlue / LoMa and SuperGlue
  // ===========================================================================
  //
  // The fixed-shape 6-input protocol is handled inside the C++ Matcher base; the
  // Python side only supplies the two FeatureSets and their source image sizes.
  // Post-processing primitives are exposed as free functions so they can be
  // checked against the numpy reference in tests/test_matching.py.

  nb::class_<rcdl::MatcherConfig>(m, "MatcherConfig")
      .def(
          "__init__",
          [](rcdl::MatcherConfig* self, int N, float filter_threshold, int sinkhorn_iters,
             float sinkhorn_thr, float bin_score) {
            new (self) rcdl::MatcherConfig{N, filter_threshold, sinkhorn_iters, sinkhorn_thr,
                                           bin_score};
          },
          "N"_a = rcdl::MatcherConfig{}.N,
          "filter_threshold"_a = rcdl::MatcherConfig{}.filter_threshold,
          "sinkhorn_iters"_a = rcdl::MatcherConfig{}.sinkhorn_iters,
          "sinkhorn_thr"_a = rcdl::MatcherConfig{}.sinkhorn_thr,
          "bin_score"_a = rcdl::MatcherConfig{}.bin_score)
      .def_rw("N", &rcdl::MatcherConfig::N)
      .def_rw("filter_threshold", &rcdl::MatcherConfig::filter_threshold)
      .def_rw("sinkhorn_iters", &rcdl::MatcherConfig::sinkhorn_iters)
      .def_rw("sinkhorn_thr", &rcdl::MatcherConfig::sinkhorn_thr)
      .def_rw("bin_score", &rcdl::MatcherConfig::bin_score);

  m.def(
      "sigmoid_log_double_softmax",
      [](const Contig& sim, const Contig& z0, const Contig& z1) {
        if (sim.ndim() != 3 || sim.dtype() != nb::dtype<float>()) {
          throw std::invalid_argument("sigmoid_log_double_softmax: expected float32 [b,m,n]");
        }
        const int b = static_cast<int>(sim.shape(0));
        const int m = static_cast<int>(sim.shape(1));
        const int n = static_cast<int>(sim.shape(2));
        if (z0.dtype() != nb::dtype<float>() || z1.dtype() != nb::dtype<float>()) {
          throw std::invalid_argument("sigmoid_log_double_softmax: z0/z1 must be float32");
        }
        std::size_t z0n = 1, z1n = 1;
        for (std::size_t d = 0; d < z0.ndim(); ++d) z0n *= z0.shape(d);
        for (std::size_t d = 0; d < z1.ndim(); ++d) z1n *= z1.shape(d);
        if (z0n != static_cast<std::size_t>(b) * m ||
            z1n != static_cast<std::size_t>(b) * n) {
          throw std::invalid_argument(
              "sigmoid_log_double_softmax: z0/z1 must hold b*m / b*n values");
        }
        std::vector<float> out;
        rcdl::sigmoidLogDoubleSoftmax(static_cast<const float*>(sim.data()),
                                      static_cast<const float*>(z0.data()),
                                      static_cast<const float*>(z1.data()), b, m, n, out);
        return ownedArray<float>(out.data(), {static_cast<std::size_t>(b),
                                              static_cast<std::size_t>(m + 1),
                                              static_cast<std::size_t>(n + 1)});
      },
      "sim"_a, "z0"_a, "z1"_a,
      "Log assignment matrix [b,m+1,n+1] from sim [b,m,n], z0/z1 (b*m / b*n values).");

  m.def(
      "filter_matches",
      [](const Contig& scores, float th) {
        if (scores.ndim() != 3 || scores.dtype() != nb::dtype<float>()) {
          throw std::invalid_argument("filter_matches: expected float32 [b,m+1,n+1]");
        }
        const int b = static_cast<int>(scores.shape(0));
        const int m = static_cast<int>(scores.shape(1)) - 1;
        const int n = static_cast<int>(scores.shape(2)) - 1;
        if (m < 1 || n < 1) {
          throw std::invalid_argument("filter_matches: need at least one row and column");
        }
        std::vector<int> m0, m1;
        std::vector<float> ms0, ms1;
        rcdl::filterMatches(static_cast<const float*>(scores.data()), b, m, n, th, m0, m1, ms0,
                            ms1);
        return nb::make_tuple(
            ownedArray<int>(m0.data(),
                            {static_cast<std::size_t>(b), static_cast<std::size_t>(m)}),
            ownedArray<int>(m1.data(),
                            {static_cast<std::size_t>(b), static_cast<std::size_t>(n)}),
            ownedArray<float>(ms0.data(),
                              {static_cast<std::size_t>(b), static_cast<std::size_t>(m)}),
            ownedArray<float>(ms1.data(),
                              {static_cast<std::size_t>(b), static_cast<std::size_t>(n)}));
      },
      "scores"_a, "th"_a = 0.1f,
      "Mutual matches from a log assignment matrix [b,m+1,n+1]. Returns "
      "(m0, m1, mscores0, mscores1).");

  m.def(
      "log_sinkhorn",
      [](const Contig& cost, float bin_score, int iters) {
        if (cost.ndim() != 3 || cost.dtype() != nb::dtype<float>()) {
          throw std::invalid_argument("log_sinkhorn: expected float32 [b,m,n]");
        }
        const int b = static_cast<int>(cost.shape(0));
        const int m = static_cast<int>(cost.shape(1));
        const int n = static_cast<int>(cost.shape(2));
        std::vector<float> out;
        rcdl::logSinkhorn(static_cast<const float*>(cost.data()), b, m, n, bin_score, iters, out);
        return ownedArray<float>(out.data(), {static_cast<std::size_t>(b),
                                              static_cast<std::size_t>(m + 1),
                                              static_cast<std::size_t>(n + 1)});
      },
      "cost"_a, "bin_score"_a = 4.4124f, "iters"_a = 50,
      "SuperGlue log-space sinkhorn on [b,m,n] cost -> [b,m+1,n+1].");

  auto matchTuple = [](const std::vector<rcdl::FeatureMatch>& ms) {
    std::vector<int> pairs(ms.size() * 2);
    std::vector<float> scores(ms.size());
    for (std::size_t i = 0; i < ms.size(); ++i) {
      pairs[2 * i] = ms[i].a;
      pairs[2 * i + 1] = ms[i].b;
      scores[i] = ms[i].score;
    }
    return nb::make_tuple(ownedArray<int>(pairs.data(), {ms.size(), 2}),
                          ownedArray<float>(scores.data(), {ms.size()}));
  };

  nb::class_<rcdl::Matcher>(m, "Matcher")
      .def(
          "match",
          [matchTuple](rcdl::Matcher& mt, const rcdl::FeatureSet& a, float aw, float ah,
                       const rcdl::FeatureSet& b, float bw, float bh) {
            std::vector<rcdl::FeatureMatch> ms;
            {
              nb::gil_scoped_release nogil;  // CPU pack + NPU infer + CPU post
              ms = mt.match(a, aw, ah, b, bw, bh);
            }
            return matchTuple(ms);
          },
          "a"_a, "aw"_a, "ah"_a, "b"_a, "bw"_a, "bh"_a,
          "Match two FeatureSets (pass each side's source image width/height). Returns "
          "((M,2) int32 index pairs, (M,) scores).")
      .def(
          "match_pair",
          [matchTuple](rcdl::Matcher& mt, const Contig& d0, const Contig& k0,
                       std::tuple<float, float> size0, const Contig& d1, const Contig& k1,
                       std::tuple<float, float> size1) {
            auto build = [](const Contig& d, const Contig& k, rcdl::FeatureSet& fs) {
              if (d.dtype() != nb::dtype<float>() || k.dtype() != nb::dtype<float>()) {
                throw std::invalid_argument("match_pair: descriptors/keypoints must be float32");
              }
              if ((d.ndim() != 2 && d.ndim() != 3) || (k.ndim() != 2 && k.ndim() != 3)) {
                throw std::invalid_argument(
                    "match_pair: expected desc [K,D] or [1,K,D] and kpts [K,2] or [1,K,2]");
              }
              const std::size_t rows = d.ndim() == 3 ? d.shape(1) : d.shape(0);
              const std::size_t dim = d.ndim() == 3 ? d.shape(2) : d.shape(1);
              const std::size_t krows = k.ndim() == 3 ? k.shape(1) : k.shape(0);
              const std::size_t kcols = k.ndim() == 3 ? k.shape(2) : k.shape(1);
              if (krows != rows || kcols != 2) {
                throw std::invalid_argument(
                    "match_pair: keypoints must be [K,2] matching the descriptor rows");
              }
              if (rows > 0 && dim == 0) {
                throw std::invalid_argument("match_pair: descriptors must have D > 0");
              }
              fs.keypoints.clear();
              fs.descriptors.clear();
              fs.dim = static_cast<int>(dim);
              if (rows == 0) return;
              const float* dp = static_cast<const float*>(d.data());
              fs.descriptors.assign(dp, dp + rows * dim);
              const float* kp = static_cast<const float*>(k.data());
              fs.keypoints.resize(rows);
              for (std::size_t i = 0; i < rows; ++i) {
                fs.keypoints[i] = rcdl::Feature{kp[2 * i], kp[2 * i + 1], 1.0f};
              }
            };
            rcdl::FeatureSet a, b;
            build(d0, k0, a);
            build(d1, k1, b);
            if (a.size() == 0 || b.size() == 0) {
              return matchTuple(std::vector<rcdl::FeatureMatch>{});
            }
            std::vector<rcdl::FeatureMatch> ms;
            {
              nb::gil_scoped_release nogil;  // CPU pack + NPU infer + CPU post
              ms = mt.match(a, std::get<0>(size0), std::get<1>(size0), b, std::get<0>(size1),
                            std::get<1>(size1));
            }
            return matchTuple(ms);
          },
          "desc0"_a, "kpts0"_a, "size0"_a, "desc1"_a, "kpts1"_a, "size1"_a,
          "Array-level entry for the fixed-shape protocol: desc [K,D]/[1,K,D] float32, "
          "kpts [K,2]/[1,K,2] float32 in ORIGINAL-image pixels, size=(width,height). "
          "Returns ((M,2) int32 index pairs, (M,) scores).")
      .def_prop_ro("width", &rcdl::Matcher::width)
      .def_prop_ro("dim", &rcdl::Matcher::dim)
      .def_prop_ro("config", &rcdl::Matcher::config, nb::rv_policy::copy);

  nb::class_<rcdl::LightGlueMatcher, rcdl::Matcher>(m, "LightGlueMatcher")
      .def(
          "__init__",
          [](rcdl::LightGlueMatcher* self, nb::handle engine_arg,
             const rcdl::MatcherConfig& cfg, int output_base) {
            new (self) rcdl::LightGlueMatcher(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::MatcherConfig{}, "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "postprocess",
          [matchTuple](const rcdl::LightGlueMatcher& mt, int n0, int n1) {
            return matchTuple(mt.postprocess(n0, n1));
          },
          "n0"_a, "n1"_a);

  nb::class_<rcdl::SuperGlueMatcher, rcdl::Matcher>(m, "SuperGlueMatcher")
      .def(
          "__init__",
          [](rcdl::SuperGlueMatcher* self, nb::handle engine_arg, const rcdl::MatcherConfig& cfg,
             int output_base) {
            new (self) rcdl::SuperGlueMatcher(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::MatcherConfig{}, "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "postprocess",
          [matchTuple](const rcdl::SuperGlueMatcher& mt, int n0, int n1) {
            return matchTuple(mt.postprocess(n0, n1));
          },
          "n0"_a, "n1"_a);
  // ===========================================================================
  // Super-resolution — tasks/superres.h
  // ===========================================================================
  //
  // The tiling helpers are exposed as free functions because they are what the
  // numpy oracle checks: coverage and cross-fade weights are pure geometry, and
  // getting either wrong shows up as a seam rather than as an error.

  nb::class_<rcdl::SuperResConfig>(m, "SuperResConfig")
      .def(nb::init<>())
      .def_rw("overlap", &rcdl::SuperResConfig::overlap);

  m.def(
      "plan_tiles",
      [](int width, int height, int tile_w, int tile_h, int overlap) {
        const std::vector<rcdl::TilePlacement> p =
            rcdl::planTiles(width, height, tile_w, tile_h, overlap);
        std::vector<int> flat(p.size() * 2);
        for (std::size_t i = 0; i < p.size(); ++i) {
          flat[2 * i] = p[i].x;
          flat[2 * i + 1] = p[i].y;
        }
        return ownedArray<int>(flat.data(), {p.size(), 2});
      },
      "width"_a, "height"_a, "tile_w"_a, "tile_h"_a, "overlap"_a = 16,
      "Tile origins covering the image, last one flush against the far edge — (N,2) int32");

  m.def("tile_weight", &rcdl::tileWeight, "i"_a, "len"_a, "ramp"_a,
        "Cross-fade weight along one tile axis; always > 0 so the blend can normalize");

  nb::class_<rcdl::SuperResolver>(m, "SuperResolver")
      .def(
          "__init__",
          [](rcdl::SuperResolver* self, nb::handle engine_arg, int overlap, int input_index,
             int output_index) {
            rcdl::SuperResConfig cfg;
            cfg.overlap = overlap;
            new (self) rcdl::SuperResolver(engineFrom(engine_arg), cfg, input_index,
                                           output_index);
          },
          "engine"_a, "overlap"_a = 16, "input_index"_a = 0, "output_index"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "upscale",
          [](rcdl::SuperResolver& sr, const Contig& bgr) {
            if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
              throw std::invalid_argument("upscale: expected an HxWx3 uint8 BGR image");
            }
            const int h = static_cast<int>(bgr.shape(0));
            const int w = static_cast<int>(bgr.shape(1));
            rcdl::SrImage out;
            {
              nb::gil_scoped_release nogil;  // one NPU inference per tile
              out = sr.upscale(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3);
            }
            return ownedArray<std::uint8_t>(out.data.data(),
                                            {static_cast<std::size_t>(out.height),
                                             static_cast<std::size_t>(out.width), 3});
          },
          "bgr"_a, "Upscale a BGR image, tiling as needed -> (H*scale, W*scale, 3) uint8 BGR")
      .def_prop_ro("scale", &rcdl::SuperResolver::scale)
      .def_prop_ro("tile", &rcdl::SuperResolver::tile)
      .def_prop_ro("tile_height", &rcdl::SuperResolver::tileHeight)
      .def_prop_ro("last_tile_count", &rcdl::SuperResolver::lastTileCount,
                   "Tiles the last upscale() ran — cost is linear in this");
  // ===========================================================================
  // Dense optical flow — tasks/optical_flow.h
  // ===========================================================================
  //
  // A flow field is one dense array, so Python gets it as (H, W, 2) float32
  // rather than as a bound object: that is what cv2.remap, np.hypot and a
  // visualiser all want, and it is the same interleaved layout the C++ side
  // keeps.

  m.def(
      "decode_flow",
      [](const Contig& tensor, bool channels_first, float scale_x, float scale_y) {
        if (tensor.dtype() != nb::dtype<float>() || tensor.ndim() < 3 || tensor.ndim() > 4) {
          throw std::invalid_argument(
              "decode_flow: expected a float32 [1,2,H,W] / [2,H,W] / [1,H,W,2] / [H,W,2] tensor");
        }
        std::vector<int> shape;
        for (std::size_t i = 0; i < tensor.ndim(); ++i) {
          shape.push_back(static_cast<int>(tensor.shape(i)));
        }
        rcdl::FlowConfig cfg;
        cfg.channels_first = channels_first;
        cfg.scale_x = scale_x;
        cfg.scale_y = scale_y;
        const rcdl::FlowField f =
            rcdl::decodeFlow(static_cast<const float*>(tensor.data()), shape, cfg);
        return ownedArray<float>(f.data.data(), {static_cast<std::size_t>(f.height),
                                                 static_cast<std::size_t>(f.width), 2});
      },
      "tensor"_a, "channels_first"_a = true, "scale_x"_a = 1.0f, "scale_y"_a = 1.0f,
      "De-planarize a flow tensor into (H, W, 2) pixel displacements, +u right +v down");

  m.def(
      "flow_colorize",
      [](const Contig& field, float max_magnitude) {
        if (field.dtype() != nb::dtype<float>() || field.ndim() != 3 || field.shape(2) != 2) {
          throw std::invalid_argument("flow_colorize: expected a float32 (H, W, 2) field");
        }
        rcdl::FlowField f;
        f.height = static_cast<int>(field.shape(0));
        f.width = static_cast<int>(field.shape(1));
        const float* p = static_cast<const float*>(field.data());
        f.data.assign(p, p + static_cast<std::size_t>(f.width) * f.height * 2);
        const std::vector<std::uint8_t> bgr = rcdl::flowColorize(f, max_magnitude);
        return ownedArray<std::uint8_t>(bgr.data(), {static_cast<std::size_t>(f.height),
                                                     static_cast<std::size_t>(f.width), 3});
      },
      "field"_a, "max_magnitude"_a = 0.0f,
      "Middlebury colour wheel -> (H, W, 3) uint8 BGR; 0 normalizes by the field's own "
      "99th-percentile speed");

  m.def(
      "flow_preprocess",
      [](const Contig& bgr, int in_w, int in_h) {
        if (bgr.ndim() != 3 || bgr.shape(2) != 3 || bgr.dtype() != nb::dtype<std::uint8_t>()) {
          throw std::invalid_argument("flow_preprocess: expected an HxWx3 uint8 BGR image");
        }
        const int h = static_cast<int>(bgr.shape(0));
        const int w = static_cast<int>(bgr.shape(1));
        std::vector<float> out;
        rcdl::flowPreprocess(static_cast<const std::uint8_t*>(bgr.data()), w, h, w * 3, in_w,
                             in_h, out);
        return ownedArray<float>(out.data(), {1, static_cast<std::size_t>(in_h),
                                              static_cast<std::size_t>(in_w), 3});
      },
      "bgr"_a, "in_w"_a, "in_h"_a,
      "Resize one frame into the model's [1,H,W,3] float input — BGR and 0..255 both kept, "
      "because the graph normalizes internally");

  m.def(
      "flow_endpoint_error",
      [](const Contig& a, const Contig& b) {
        auto as_field = [](const Contig& x, const char* what) {
          if (x.dtype() != nb::dtype<float>() || x.ndim() != 3 || x.shape(2) != 2) {
            throw std::invalid_argument(std::string("flow_endpoint_error: ") + what +
                                        " must be a float32 (H, W, 2) field");
          }
          rcdl::FlowField f;
          f.height = static_cast<int>(x.shape(0));
          f.width = static_cast<int>(x.shape(1));
          const float* p = static_cast<const float*>(x.data());
          f.data.assign(p, p + static_cast<std::size_t>(f.width) * f.height * 2);
          return f;
        };
        return rcdl::flowEndpointError(as_field(a, "a"), as_field(b, "b"));
      },
      "a"_a, "b"_a,
      "Mean endpoint error between two fields — the metric to score a quantized build "
      "against its float reference");

  nb::class_<rcdl::OpticalFlowEstimator>(m, "OpticalFlowEstimator")
      .def(
          "__init__",
          [](rcdl::OpticalFlowEstimator* self, nb::handle engine_arg, int output_index,
             int input0_index, int input1_index) {
            new (self) rcdl::OpticalFlowEstimator(engineFrom(engine_arg), rcdl::FlowConfig{},
                                                  output_index, input0_index, input1_index);
          },
          "engine"_a, "output_index"_a = 0, "input0_index"_a = 0, "input1_index"_a = 1,
          nb::keep_alive<1, 2>())
      .def(
          "estimate",
          [](rcdl::OpticalFlowEstimator& e, const Contig& a, const Contig& b) {
            auto check = [](const Contig& x) {
              if (x.ndim() != 3 || x.shape(2) != 3 || x.dtype() != nb::dtype<std::uint8_t>()) {
                throw std::invalid_argument("estimate: expected HxWx3 uint8 BGR frames");
              }
            };
            check(a);
            check(b);
            if (a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1)) {
              throw std::invalid_argument("estimate: the two frames must be the same size");
            }
            const int h = static_cast<int>(a.shape(0));
            const int w = static_cast<int>(a.shape(1));
            rcdl::FlowField f;
            {
              nb::gil_scoped_release nogil;  // CPU preproc + NPU + the CPU custom ops
              f = e.estimate(static_cast<const std::uint8_t*>(a.data()),
                             static_cast<const std::uint8_t*>(b.data()), w, h, w * 3);
            }
            return ownedArray<float>(f.data.data(), {static_cast<std::size_t>(f.height),
                                                     static_cast<std::size_t>(f.width), 2});
          },
          "a"_a, "b"_a,
          "Flow from frame a to frame b as (H, W, 2), in the SOURCE image's pixels")
      .def_prop_ro("input_width", &rcdl::OpticalFlowEstimator::inputWidth)
      .def_prop_ro("input_height", &rcdl::OpticalFlowEstimator::inputHeight);
  // ===========================================================================
  // Promptable segmentation — tasks/promptable_seg.h
  // ===========================================================================
  //
  // The encoder/decoder split is visible in the API on purpose: `set_image` is
  // the expensive call and every prompt after it is cheap by comparison, so a
  // caller that hides the difference will write the slow loop by accident.

  nb::class_<rcdl::PromptMask>(m, "PromptMask")
      .def_prop_ro(
          "mask",
          [](const rcdl::PromptMask& p) {
            return ownedArray<std::uint8_t>(p.data.data(),
                                            {static_cast<std::size_t>(p.height),
                                             static_cast<std::size_t>(p.width)});
          },
          nb::rv_policy::move, "(H, W) uint8 0/1 in SOURCE-image pixels")
      .def_ro("score", &rcdl::PromptMask::score,
              "The decoder's own predicted IoU for this mask, not a class confidence")
      .def_prop_ro("bbox",
                   [](const rcdl::PromptMask& p) {
                     return nb::make_tuple(p.x0, p.y0, p.x1, p.y1);
                   },
                   "Tight (x0, y0, x1, y1) of the set pixels; all zero when empty")
      .def_prop_ro("area", &rcdl::PromptMask::area, "Fraction of the frame covered")
      .def_prop_ro("empty", &rcdl::PromptMask::empty)
      .def_ro("width", &rcdl::PromptMask::width)
      .def_ro("height", &rcdl::PromptMask::height);

  m.def(
      "encode_box_prompt",
      [](float x1, float y1, float x2, float y2, const LbTuple& lb) {
        float coords[4], labels[2];
        rcdl::encodeBoxPrompt(x1, y1, x2, y2, lbFromTuple(lb), coords, labels);
        return nb::make_tuple(ownedArray<float>(coords, {1, 2, 2}),
                              ownedArray<float>(labels, {1, 2}));
      },
      "x1"_a, "y1"_a, "x2"_a, "y2"_a, "letterbox"_a,
      "A box in source pixels -> SAM's two labelled corners (labels 2 and 3), in the "
      "model's canvas");

  m.def(
      "encode_point_prompt",
      [](float x, float y, bool positive, const LbTuple& lb) {
        float coords[4], labels[2];
        rcdl::encodePointPrompt(x, y, positive, lbFromTuple(lb), coords, labels);
        return nb::make_tuple(ownedArray<float>(coords, {1, 2, 2}),
                              ownedArray<float>(labels, {1, 2}));
      },
      "x"_a, "y"_a, "positive"_a = true, "letterbox"_a = LbTuple{},
      "A click -> one labelled point (1 foreground / 0 background) padded with the "
      "(0,0) point labelled -1 that the fixed-size decoder ignores");

  m.def(
      "mask_from_logits",
      [](const Contig& logits, const LbTuple& lb, float thresh, float score) {
        if (logits.dtype() != nb::dtype<float>() || logits.ndim() != 2) {
          throw std::invalid_argument("mask_from_logits: expected a float32 (H, W) logit map");
        }
        return rcdl::maskFromLogits(static_cast<const float*>(logits.data()),
                                    static_cast<int>(logits.shape(1)),
                                    static_cast<int>(logits.shape(0)), lbFromTuple(lb), thresh,
                                    score);
      },
      "logits"_a, "letterbox"_a, "thresh"_a = 0.0f, "score"_a = 0.0f,
      "Project one decoder logit map through the letterbox onto the source frame and "
      "threshold it");

  nb::class_<rcdl::PromptableSegmenter>(m, "PromptableSegmenter")
      .def(
          "__init__",
          [](rcdl::PromptableSegmenter* self, nb::handle encoder, nb::handle decoder,
             float mask_thresh, bool multimask, std::uint8_t pad) {
            rcdl::PromptConfig cfg;
            cfg.mask_thresh = mask_thresh;
            cfg.multimask = multimask;
            cfg.pad = pad;
            new (self) rcdl::PromptableSegmenter(engineFrom(encoder), engineFrom(decoder), cfg);
          },
          "encoder"_a, "decoder"_a, "mask_thresh"_a = 0.0f, "multimask"_a = true,
          "pad"_a = std::uint8_t(114), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def(
          "set_image",
          [](rcdl::PromptableSegmenter& p, const Contig& img, int w, int h,
             const std::string& fmt, int wstride, int hstride, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, wstride, hstride, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;  // letterbox + the ~300 ms encoder pass
            p.setImage(v);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a = "bgr888", "wstride"_a = 0, "hstride"_a = 0, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Encode one frame. Every prompt after this reuses the embedding")
      .def(
          "box",
          [](rcdl::PromptableSegmenter& p, float x1, float y1, float x2, float y2) {
            nb::gil_scoped_release nogil;
            return p.box(x1, y1, x2, y2);
          },
          "x1"_a, "y1"_a, "x2"_a, "y2"_a, "Mask of whatever the box contains")
      .def(
          "point",
          [](rcdl::PromptableSegmenter& p, float x, float y, bool positive) {
            nb::gil_scoped_release nogil;
            return p.point(x, y, positive);
          },
          "x"_a, "y"_a, "positive"_a = true, "Mask of whatever is under the click")
      .def(
          "masks", [](const rcdl::PromptableSegmenter& p) { return p.masks(); },
          "All four masks for the LAST prompt, best-scoring first")
      .def_prop_ro("letterbox",
                   [](const rcdl::PromptableSegmenter& p) { return lbToTuple(p.letterbox()); })
      .def_prop_ro("backend",
                   [](const rcdl::PromptableSegmenter& p) {
                     return std::string(rcdl::backendName(p.lastBackend()));
                   })
      .def_prop_ro("input_width", &rcdl::PromptableSegmenter::inputWidth)
      .def_prop_ro("input_height", &rcdl::PromptableSegmenter::inputHeight);
  // ===========================================================================
  // Whole-body pose — tasks/wholebody.h
  // ===========================================================================

  nb::enum_<rcdl::BodyPart>(m, "BodyPart")
      .value("BODY", rcdl::BodyPart::Body)
      .value("FOOT", rcdl::BodyPart::Foot)
      .value("FACE", rcdl::BodyPart::Face)
      .value("LEFT_HAND", rcdl::BodyPart::LeftHand)
      .value("RIGHT_HAND", rcdl::BodyPart::RightHand);

  m.def("body_part", &rcdl::bodyPart, "i"_a,
        "Which COCO-WholeBody region keypoint i belongs to");
  m.def("body_part_name",
        [](rcdl::BodyPart p) { return std::string(rcdl::bodyPartName(p)); }, "part"_a);
  m.def(
      "body_part_range",
      [](rcdl::BodyPart p) {
        int b = 0, e = 0;
        rcdl::bodyPartRange(p, &b, &e);
        return nb::make_tuple(b, e);
      },
      "part"_a, "[begin, end) keypoint indices of a region");

  nb::class_<rcdl::CropRect>(m, "CropRect")
      .def_ro("cx", &rcdl::CropRect::cx)
      .def_ro("cy", &rcdl::CropRect::cy)
      .def_ro("w", &rcdl::CropRect::w)
      .def_ro("h", &rcdl::CropRect::h)
      .def_prop_ro("x0", &rcdl::CropRect::x0)
      .def_prop_ro("y0", &rcdl::CropRect::y0);

  m.def("crop_geometry", &rcdl::cropGeometry, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "in_w"_a = 192,
        "in_h"_a = 256, "padding"_a = 1.25f,
        "The rect the top-down model is actually shown: the box padded, then grown to the "
        "model's aspect");

  m.def(
      "decode_simcc",
      [](const Contig& sx, const Contig& sy, const rcdl::CropRect& crop, int in_w, int in_h,
         float kpt_thresh, float split_ratio) {
        auto dims = [](const Contig& a, const char* what) {
          if (a.dtype() != nb::dtype<float>() || a.ndim() < 2 || a.ndim() > 3) {
            throw std::invalid_argument(std::string("decode_simcc: ") + what +
                                        " must be float32 [K,bins] or [1,K,bins]");
          }
          return std::pair<int, int>(static_cast<int>(a.shape(a.ndim() - 2)),
                                     static_cast<int>(a.shape(a.ndim() - 1)));
        };
        const auto x = dims(sx, "simcc_x");
        const auto y = dims(sy, "simcc_y");
        if (x.first != y.first) {
          throw std::invalid_argument("decode_simcc: the two tensors disagree on K");
        }
        rcdl::WholeBodyConfig cfg;
        cfg.kpt_thresh = kpt_thresh;
        cfg.split_ratio = split_ratio;
        const std::vector<rcdl::Keypoint> kp = rcdl::decodeSimcc(
            static_cast<const float*>(sx.data()), static_cast<const float*>(sy.data()), x.first,
            x.second, y.second, crop, in_w, in_h, cfg);
        std::vector<float> flat(kp.size() * 3);
        for (std::size_t i = 0; i < kp.size(); ++i) {
          flat[3 * i] = kp[i].x;
          flat[3 * i + 1] = kp[i].y;
          flat[3 * i + 2] = kp[i].score;
        }
        return ownedArray<float>(flat.data(), {kp.size(), 3});
      },
      "simcc_x"_a, "simcc_y"_a, "crop"_a, "in_w"_a = 192, "in_h"_a = 256,
      "kpt_thresh"_a = 0.3f, "split_ratio"_a = 2.0f,
      "SimCC pair -> (K, 3) x/y/score in SOURCE pixels; below-threshold joints keep their "
      "score and come back at (-1,-1)");

  nb::class_<rcdl::WholeBodyEstimator>(m, "WholeBodyEstimator")
      .def(
          "__init__",
          [](rcdl::WholeBodyEstimator* self, nb::handle engine_arg, float kpt_thresh,
             float padding, float split_ratio, std::uint8_t pad) {
            rcdl::WholeBodyConfig cfg;
            cfg.kpt_thresh = kpt_thresh;
            cfg.padding = padding;
            cfg.split_ratio = split_ratio;
            cfg.pad = pad;
            new (self) rcdl::WholeBodyEstimator(engineFrom(engine_arg), cfg);
          },
          "engine"_a, "kpt_thresh"_a = 0.3f, "padding"_a = 1.25f, "split_ratio"_a = 2.0f,
          "pad"_a = std::uint8_t(114), nb::keep_alive<1, 2>())
      .def(
          "estimate",
          [](rcdl::WholeBodyEstimator& e, const Contig& img, int w, int h,
             const std::string& fmt, float x1, float y1, float x2, float y2, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            std::vector<rcdl::Keypoint> kp;
            {
              nb::gil_scoped_release nogil;  // CPU crop + NPU
              kp = e.estimate(v, x1, y1, x2, y2);
            }
            std::vector<float> flat(kp.size() * 3);
            for (std::size_t i = 0; i < kp.size(); ++i) {
              flat[3 * i] = kp[i].x;
              flat[3 * i + 1] = kp[i].y;
              flat[3 * i + 2] = kp[i].score;
            }
            return ownedArray<float>(flat.data(), {kp.size(), 3});
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "One person's box -> (K, 3) keypoints in source pixels")
      .def_prop_ro("last_crop", &rcdl::WholeBodyEstimator::lastCrop, nb::rv_policy::copy)
      .def_prop_ro("input_width", &rcdl::WholeBodyEstimator::inputWidth)
      .def_prop_ro("input_height", &rcdl::WholeBodyEstimator::inputHeight)
      .def_prop_ro("num_keypoints", &rcdl::WholeBodyEstimator::numKeypoints);

  // ===========================================================================
  // Open-vocabulary detection — tasks/open_vocab.h
  // ===========================================================================
  //
  // No decode of its own: a YOLOE build is an ordinary LTRB head whose class
  // axis means words. All that is new at runtime is the table of words.

  nb::class_<rcdl::LabelMap>(m, "LabelMap")
      .def(nb::init<>())
      .def_static("from_file", &rcdl::LabelMap::fromFile, "path"_a,
                  "Load one prompt per line (blank lines dropped)")
      .def_static("from_list", &rcdl::LabelMap::fromList, "names"_a)
      .def_ro("names", &rcdl::LabelMap::names)
      .def("name", &rcdl::LabelMap::name, "class_id"_a,
           "Name for a class id, or '?' out of range")
      .def("require_size", &rcdl::LabelMap::requireSize, "num_classes"_a,
           "Throw unless this table names exactly num_classes classes")
      .def("__len__", &rcdl::LabelMap::size)
      .def("__getitem__",
           [](const rcdl::LabelMap& lm, int i) {
             const int n = static_cast<int>(lm.size());
             if (i < 0) i += n;  // sequence semantics: lm[-1] is the last prompt
             if (i < 0 || i >= n) throw nb::index_error();
             return lm.names[static_cast<std::size_t>(i)];
           })
      .def("__repr__", [](const rcdl::LabelMap& lm) {
        return "<LabelMap " + std::to_string(lm.size()) + " prompts>";
      });

  // ===========================================================================
  // Panoptic driving: anchor-based detection head — tasks/panoptic_drive.h
  // ===========================================================================

  nb::class_<rcdl::Anchor>(m, "Anchor")
      .def(nb::init<>())
      .def("__init__",
           [](rcdl::Anchor* self, float w, float h) { new (self) rcdl::Anchor{w, h}; }, "w"_a,
           "h"_a)
      .def_rw("w", &rcdl::Anchor::w)
      .def_rw("h", &rcdl::Anchor::h)
      .def("__repr__", [](const rcdl::Anchor& a) {
        return "<Anchor " + std::to_string(a.w) + "x" + std::to_string(a.h) + " px>";
      });

  nb::class_<rcdl::AnchorDetectConfig>(m, "AnchorDetectConfig")
      .def(nb::init<>())
      .def_rw("num_classes", &rcdl::AnchorDetectConfig::num_classes)
      .def_rw("conf_thresh", &rcdl::AnchorDetectConfig::conf_thresh)
      .def_rw("iou_thresh", &rcdl::AnchorDetectConfig::iou_thresh)
      .def_rw("max_dets", &rcdl::AnchorDetectConfig::max_dets)
      .def_rw("strides", &rcdl::AnchorDetectConfig::strides)
      .def_rw("anchors", &rcdl::AnchorDetectConfig::anchors);

  m.def(
      "decode_yolov5_anchor",
      [](const std::vector<Contig>& raw, const std::vector<std::pair<int, int>>& grid_hw,
         const std::vector<int>& strides,
         const std::vector<std::vector<rcdl::Anchor>>& anchors, const LbTuple& lb,
         int num_classes, float conf_thresh, float iou_thresh, int max_dets) {
        rcdl::AnchorDetectConfig cfg;
        cfg.num_classes = num_classes;
        cfg.conf_thresh = conf_thresh;
        cfg.iou_thresh = iou_thresh;
        cfg.max_dets = max_dets;
        cfg.strides = strides;
        cfg.anchors = anchors;
        // Same reasoning as decode_yolo_ltrb: the decoder indexes up to
        // (na*(5+nc)-1)*H*W from these pointers using the CALLER's grid, class
        // and anchor counts, and numpy ties none of that to the arrays' real
        // sizes. Check here rather than read out of bounds.
        if (raw.size() != grid_hw.size() || raw.size() != strides.size() ||
            raw.size() != anchors.size()) {
          throw std::invalid_argument(
              "decode_yolov5_anchor: raw, grid_hw, strides and anchors must have the same length");
        }
        std::vector<const float*> rp;
        rp.reserve(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) {
          const std::size_t need = static_cast<std::size_t>(grid_hw[i].first) *
                                   static_cast<std::size_t>(grid_hw[i].second) *
                                   anchors[i].size() *
                                   static_cast<std::size_t>(5 + num_classes);
          if (elemCount(raw[i]) < need) {
            throw std::invalid_argument(
                "decode_yolov5_anchor: scale " + std::to_string(i) + " needs " +
                std::to_string(need) + " elements for a " + std::to_string(grid_hw[i].first) +
                "x" + std::to_string(grid_hw[i].second) + " grid with " +
                std::to_string(anchors[i].size()) + " anchors and " +
                std::to_string(num_classes) + " classes, got " +
                std::to_string(elemCount(raw[i])));
          }
          rp.push_back(floatData(raw[i], "decode_yolov5_anchor raw"));
        }
        return rcdl::decodeYoloV5Anchor(rp, grid_hw, cfg, lbFromTuple(lb));
      },
      "raw"_a, "grid_hw"_a, "strides"_a, "anchors"_a, "letterbox"_a, "num_classes"_a = 1,
      "conf_thresh"_a = 0.35f, "iou_thresh"_a = 0.45f, "max_dets"_a = 300,
      "Decode an anchor-based (YOLOv5-style) multi-scale head from per-scale raw float32 "
      "tensors");

  nb::class_<rcdl::AnchorDetector>(m, "AnchorDetector")
      .def(
          "__init__",
          [](rcdl::AnchorDetector* self, nb::handle engine_arg,
             const rcdl::AnchorDetectConfig& cfg, int output_base) {
            new (self) rcdl::AnchorDetector(engineFrom(engine_arg), cfg, output_base);
          },
          "engine"_a, "config"_a = rcdl::AnchorDetectConfig(), "output_base"_a = 0,
          nb::keep_alive<1, 2>())
      .def(
          "postprocess",
          [](const rcdl::AnchorDetector& d, const LbTuple& lb) {
            const rcdl::LetterboxInfo info = lbFromTuple(lb);
            nb::gil_scoped_release nogil;  // dequantize + decode
            return d.postprocess(info);
          },
          "letterbox"_a, "Decode the bound Engine's raw anchor heads into Detections")
      .def_prop_ro("config", &rcdl::AnchorDetector::config, nb::rv_policy::copy);

  // ===========================================================================
  // Speech: Kaldi fbank front end + Paraformer ASR
  // ===========================================================================
  nb::class_<rcdl::FbankConfig>(m, "FbankConfig")
      .def(nb::init<>())
      .def_rw("sample_rate", &rcdl::FbankConfig::sample_rate)
      .def_rw("num_mel_bins", &rcdl::FbankConfig::num_mel_bins)
      .def_rw("frame_length_ms", &rcdl::FbankConfig::frame_length_ms)
      .def_rw("frame_shift_ms", &rcdl::FbankConfig::frame_shift_ms)
      .def_rw("preemphasis", &rcdl::FbankConfig::preemphasis)
      .def_rw("remove_dc_offset", &rcdl::FbankConfig::remove_dc_offset)
      .def_rw("low_freq", &rcdl::FbankConfig::low_freq)
      .def_rw("high_freq", &rcdl::FbankConfig::high_freq)
      .def_rw("input_scale", &rcdl::FbankConfig::input_scale)
      .def_rw("window", &rcdl::FbankConfig::window);

  nb::class_<rcdl::Fbank>(m, "Fbank")
      .def(nb::init<const rcdl::FbankConfig&>(), "config"_a = rcdl::FbankConfig{})
      .def(
          "compute",
          [](rcdl::Fbank& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            std::vector<float> out;
            int frames;
            {
              nb::gil_scoped_release rel;
              frames = self.compute(pcm.data(), pcm.shape(0), out);
            }
            return toNumpy(std::move(out), {static_cast<size_t>(frames),
                                            static_cast<size_t>(self.config().num_mel_bins)});
          },
          "pcm"_a, "Mono float PCM -> (frames, num_mel_bins) log-mel features.")
      .def("num_frames", &rcdl::Fbank::numFrames, "samples"_a)
      .def_prop_ro("frame_length", &rcdl::Fbank::frameLength)
      .def_prop_ro("frame_shift", &rcdl::Fbank::frameShift)
      .def_prop_ro("fft_size", &rcdl::Fbank::fftSize)
      .def_prop_ro("config", &rcdl::Fbank::config);

  m.def(
      "lfr_stack",
      [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig> feats, int lfr_m, int lfr_n) {
        std::vector<float> out;
        const int dim = static_cast<int>(feats.shape(1));
        const int n = rcdl::lfrStack(feats.data(), static_cast<int>(feats.shape(0)), dim,
                                     lfr_m, lfr_n, out);
        return toNumpy(std::move(out),
                       {static_cast<size_t>(n), static_cast<size_t>(lfr_m) * dim});
      },
      "feats"_a, "lfr_m"_a = 7, "lfr_n"_a = 6,
      "Low-frame-rate stacking: (T, D) -> (ceil(T / lfr_n), lfr_m * D), as FunASR.");

  nb::class_<rcdl::Cmvn>(m, "Cmvn")
      .def(nb::init<>())
      .def_prop_ro("dim", &rcdl::Cmvn::dim)
      .def_prop_ro(
          "shift", [](const rcdl::Cmvn& c) { return toNumpy(std::vector<float>(c.shift), {c.shift.size()}); },
          nb::rv_policy::reference)
      .def_prop_ro(
          "scale", [](const rcdl::Cmvn& c) { return toNumpy(std::vector<float>(c.scale), {c.scale.size()}); },
          nb::rv_policy::reference)
      .def(
          "apply",
          [](const rcdl::Cmvn& c, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> feats) {
            if (static_cast<int>(feats.shape(1)) != c.dim())
              throw std::invalid_argument("Cmvn.apply: feature dim does not match the CMVN");
            std::vector<float> out(feats.data(), feats.data() + feats.size());
            c.apply(out.data(), static_cast<int>(feats.shape(0)));
            return toNumpy(std::move(out), {feats.shape(0), feats.shape(1)});
          },
          "feats"_a, "(x + shift) * scale, per dimension; returns a new array.");
  m.def("parse_kaldi_cmvn", &rcdl::parseKaldiCmvn, "text"_a,
        "Parse an am.mvn (<AddShift> / <Rescale>) into a Cmvn.");
  m.def("load_kaldi_cmvn", &rcdl::loadKaldiCmvn, "path"_a);

  nb::class_<rcdl::CifConfig>(m, "CifConfig")
      .def(nb::init<>())
      .def_rw("threshold", &rcdl::CifConfig::threshold)
      .def_rw("tail_threshold", &rcdl::CifConfig::tail_threshold)
      .def_rw("max_tokens", &rcdl::CifConfig::max_tokens);

  m.def(
      "cif_integrate",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> alphas,
         nb::ndarray<const float, nb::ndim<2>, nb::c_contig> hidden, int valid_frames,
         const rcdl::CifConfig& cfg) {
        if (hidden.shape(0) != alphas.shape(0))
          throw std::invalid_argument("cif_integrate: alphas and hidden differ in frame count");
        std::vector<float> emb;
        const int dim = static_cast<int>(hidden.shape(1));
        const int n = rcdl::cifIntegrate(alphas.data(), hidden.data(),
                                         static_cast<int>(alphas.shape(0)), dim, valid_frames,
                                         cfg, emb);
        return nb::make_tuple(
            toNumpy(std::move(emb), {static_cast<size_t>(cfg.max_tokens), static_cast<size_t>(dim)}),
            n);
      },
      "alphas"_a, "hidden"_a, "valid_frames"_a, "config"_a = rcdl::CifConfig{},
      "Continuous integrate-and-fire -> ((max_tokens, D) embeddings, token count).");

  m.def("load_token_list", &rcdl::loadTokenList, "path"_a,
        "Token list from a JSON array (tokens.json) or one token per line.");
  m.def(
      "argmax_tokens",
      [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig> logits) {
        return rcdl::argmaxTokens(logits.data(), static_cast<int>(logits.shape(0)),
                                  static_cast<int>(logits.shape(1)));
      },
      "logits"_a, "Row-wise argmax of (rows, vocab) logits.");
  m.def("tokens_to_text", &rcdl::tokensToText, "ids"_a, "vocab"_a,
        "Join token pieces: drop <specials>, glue '@@' pieces, space Latin words.");

  nb::class_<rcdl::AsrResult>(m, "AsrResult")
      .def(nb::init<>())
      .def_ro("text", &rcdl::AsrResult::text)
      .def_ro("token_ids", &rcdl::AsrResult::token_ids)
      .def_ro("feature_frames", &rcdl::AsrResult::feature_frames)
      .def_ro("truncated", &rcdl::AsrResult::truncated)
      .def("__repr__", [](const rcdl::AsrResult& r) {
        return "AsrResult(text='" + r.text + "', tokens=" + std::to_string(r.token_ids.size()) +
               (r.truncated ? ", truncated" : "") + ")";
      });

  nb::class_<rcdl::ParaformerConfig>(m, "ParaformerConfig")
      .def(nb::init<>())
      .def_rw("fbank", &rcdl::ParaformerConfig::fbank)
      .def_rw("lfr_m", &rcdl::ParaformerConfig::lfr_m)
      .def_rw("lfr_n", &rcdl::ParaformerConfig::lfr_n)
      .def_rw("cif", &rcdl::ParaformerConfig::cif);

  nb::class_<rcdl::ParaformerAsr>(m, "ParaformerAsr")
      .def(nb::init<rcdl::Engine&, rcdl::Engine&, rcdl::Engine&, std::vector<std::string>,
                    rcdl::Cmvn, rcdl::ParaformerConfig>(),
           "encoder"_a, "predictor"_a, "decoder"_a, "vocab"_a, "cmvn"_a,
           "config"_a = rcdl::ParaformerConfig{}, nb::keep_alive<1, 2>(),
           nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>())
      .def(
          "transcribe",
          [](rcdl::ParaformerAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;  // front end + three NPU stages + CIF
            return self.transcribe(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "One mono 16 kHz float utterance -> AsrResult.")
      .def(
          "transcribe_features",
          [](rcdl::ParaformerAsr& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> f) {
            if (static_cast<int>(f.shape(1)) != self.featureDim())
              throw std::invalid_argument("transcribe_features: feature dim does not match the encoder");
            nb::gil_scoped_release rel;
            return self.transcribeFeatures(f.data(), static_cast<int>(f.shape(0)));
          },
          "feats"_a,
          "(frames, feature_dim) LFR+CMVN features -> AsrResult.")
      .def(
          "features",
          [](rcdl::ParaformerAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            std::vector<float> out;
            int n;
            {
              nb::gil_scoped_release rel;
              n = self.features(pcm.data(), pcm.shape(0), out);
            }
            return toNumpy(std::move(out),
                           {static_cast<size_t>(n), static_cast<size_t>(self.featureDim())});
          },
          "pcm"_a, "Front end only: PCM -> (frames, feature_dim) normalised features.")
      .def("add_window", &rcdl::ParaformerAsr::addWindow, "encoder"_a, "predictor"_a, "decoder"_a,
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>(),
           "The same model built for another window: each utterance runs on the smallest window it fits.")
      .def_prop_ro("windows", &rcdl::ParaformerAsr::windows, "Every window's encoder frames, smallest first.")
      .def_prop_ro("last_window", &rcdl::ParaformerAsr::lastWindow,
                   "The encoder frames of the window the last transcription ran on.")
      .def_prop_ro("max_frames", &rcdl::ParaformerAsr::maxFrames)
      .def_prop_ro("max_seconds", &rcdl::ParaformerAsr::maxSeconds)
      .def_prop_ro("feature_dim", &rcdl::ParaformerAsr::featureDim)
      .def_prop_ro("max_tokens", &rcdl::ParaformerAsr::maxTokens)
      .def_prop_ro("vocab_size", &rcdl::ParaformerAsr::vocabSize)
      .def_prop_ro("config", &rcdl::ParaformerAsr::config);

  m.def("ctc_collapse", &rcdl::ctcCollapse, "ids"_a, "blank"_a = 0,
        "CTC greedy decoding of per-row argmax ids: repeats collapsed, blank dropped.");
  m.def("sentencepiece_text", &rcdl::sentencePieceText, "ids"_a, "vocab"_a,
        "SentencePiece pieces to text: U+2581 starts a word, <specials> dropped.");
  nb::class_<rcdl::SenseVoiceResult>(m, "SenseVoiceResult")
      .def(nb::init<>())
      .def_ro("text", &rcdl::SenseVoiceResult::text)
      .def_ro("language", &rcdl::SenseVoiceResult::language)
      .def_ro("emotion", &rcdl::SenseVoiceResult::emotion)
      .def_ro("event", &rcdl::SenseVoiceResult::event)
      .def_ro("token_ids", &rcdl::SenseVoiceResult::token_ids)
      .def_ro("feature_frames", &rcdl::SenseVoiceResult::feature_frames)
      .def_ro("truncated", &rcdl::SenseVoiceResult::truncated)
      .def("__repr__", [](const rcdl::SenseVoiceResult& r) {
        return "SenseVoiceResult(text='" + r.text + "', language=" + r.language + ", emotion=" + r.emotion +
               ", event=" + r.event + (r.truncated ? ", truncated" : "") + ")";
      });
  m.def(
      "sensevoice_tags",
      [](const std::vector<int>& ids, const std::vector<std::string>& vocab) {
        rcdl::SenseVoiceResult r;
        std::vector<int> rest = rcdl::senseVoiceTags(ids, vocab, r);
        return nb::make_tuple(r.language, r.emotion, r.event, rest);
      },
      "ids"_a, "vocab"_a, "The leading <|...|> tags: (language, emotion, event, the ids after them).");
  nb::class_<rcdl::SenseVoiceConfig>(m, "SenseVoiceConfig")
      .def(nb::init<>())
      .def_rw("fbank", &rcdl::SenseVoiceConfig::fbank)
      .def_rw("lfr_m", &rcdl::SenseVoiceConfig::lfr_m)
      .def_rw("lfr_n", &rcdl::SenseVoiceConfig::lfr_n);
  m.def(
      "quiet_cut",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, std::size_t window, std::size_t search,
         std::size_t frame) { return rcdl::quietCut(pcm.data(), pcm.shape(0), window, search, frame); },
      "pcm"_a, "window"_a, "search"_a = 32000, "frame"_a = 320,
      "Where a window of a longer recording ends: the quietest frame of its last `search` samples");
  nb::class_<rcdl::MoonshineConfig>(m, "MoonshineConfig")
      .def(nb::init<>())
      .def_rw("bos", &rcdl::MoonshineConfig::bos)
      .def_rw("eos", &rcdl::MoonshineConfig::eos)
      .def_rw("tokens_per_second", &rcdl::MoonshineConfig::tokens_per_second);
  nb::class_<rcdl::MoonshineAsr>(m, "MoonshineAsr")
      .def(nb::init<rcdl::Engine&, rcdl::Engine&, std::vector<std::string>, rcdl::MoonshineConfig>(), "encoder"_a,
           "decoder"_a, "vocab"_a, "config"_a = rcdl::MoonshineConfig{}, nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def(
          "transcribe",
          [](rcdl::MoonshineAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;
            return self.transcribe(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "One mono 16 kHz float recording -> text (windows of the build's length, joined).")
      .def(
          "decode_window",
          [](rcdl::MoonshineAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;
            return self.decodeWindow(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "The token ids of one window (no <s> / </s>).")
      .def_prop_ro("window_seconds", &rcdl::MoonshineAsr::windowSeconds)
      .def_prop_ro("max_tokens", &rcdl::MoonshineAsr::maxTokens);

  nb::class_<rcdl::SenseVoiceAsr>(m, "SenseVoiceAsr")
      .def(nb::init<rcdl::Engine&, std::vector<std::string>, rcdl::Cmvn, rcdl::SenseVoiceConfig>(), "model"_a,
           "vocab"_a, "cmvn"_a, "config"_a = rcdl::SenseVoiceConfig{}, nb::keep_alive<1, 2>())
      .def(
          "transcribe",
          [](rcdl::SenseVoiceAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm,
             const std::string& language, bool itn) {
            nb::gil_scoped_release rel;
            return self.transcribe(pcm.data(), pcm.shape(0), language, itn);
          },
          "pcm"_a, "language"_a = "auto", "itn"_a = true, "One mono 16 kHz float recording -> SenseVoiceResult.")
      .def(
          "transcribe_features",
          [](rcdl::SenseVoiceAsr& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> f,
             const std::string& language, bool itn) {
            if (static_cast<int>(f.shape(1)) != self.featureDim())
              throw std::invalid_argument("transcribe_features: feature dim does not match the model");
            nb::gil_scoped_release rel;
            return self.transcribeFeatures(f.data(), static_cast<int>(f.shape(0)), language, itn);
          },
          "feats"_a, "language"_a = "auto", "itn"_a = true, "(frames, feature_dim) LFR+CMVN features -> SenseVoiceResult.")
      .def(
          "features",
          [](rcdl::SenseVoiceAsr& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            std::vector<float> out;
            int n;
            {
              nb::gil_scoped_release rel;
              n = self.features(pcm.data(), pcm.shape(0), out);
            }
            return toNumpy(std::move(out), {static_cast<size_t>(n), static_cast<size_t>(self.featureDim())});
          },
          "pcm"_a, "Front end only: PCM -> (frames, feature_dim) normalised features.")
      .def_prop_ro("max_frames", &rcdl::SenseVoiceAsr::maxFrames)
      .def_prop_ro("max_seconds", &rcdl::SenseVoiceAsr::maxSeconds)
      .def_prop_ro("feature_dim", &rcdl::SenseVoiceAsr::featureDim)
      .def_prop_ro("vocab_size", &rcdl::SenseVoiceAsr::vocabSize);

  m.def(
      "mean_normalize_frames",
      [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig> f) {
        std::vector<float> out(f.data(), f.data() + f.size());
        rcdl::meanNormalizeFrames(out.data(), static_cast<int>(f.shape(0)), static_cast<int>(f.shape(1)));
        return toNumpy(std::move(out), {f.shape(0), f.shape(1)});
      },
      "feats"_a, "Each column minus its mean over the rows (a new array).");
  m.def("window_starts", &rcdl::windowStarts, "frames"_a, "window"_a, "hop"_a,
        "Start rows of windows `hop` apart covering `frames` rows, the last ending on the last row.");
  nb::class_<rcdl::SpeakerConfig>(m, "SpeakerConfig")
      .def(nb::init<>())
      .def_rw("fbank", &rcdl::SpeakerConfig::fbank)
      .def_rw("hop_frames", &rcdl::SpeakerConfig::hop_frames);
  nb::class_<rcdl::SpeakerEmbedder>(m, "SpeakerEmbedder")
      .def(nb::init<rcdl::Engine&, rcdl::SpeakerConfig>(), "model"_a, "config"_a = rcdl::SpeakerConfig{},
           nb::keep_alive<1, 2>())
      .def(
          "embed",
          [](rcdl::SpeakerEmbedder& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            std::vector<float> e;
            {
              nb::gil_scoped_release rel;
              e = self.embed(pcm.data(), pcm.shape(0));
            }
            const size_t n = e.size();
            return toNumpy(std::move(e), {n});
          },
          "pcm"_a, "One mono 16 kHz float recording -> its unit embedding (D,).")
      .def(
          "features",
          [](rcdl::SpeakerEmbedder& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            std::vector<float> out;
            int n;
            {
              nb::gil_scoped_release rel;
              n = self.features(pcm.data(), pcm.shape(0), out);
            }
            return toNumpy(std::move(out), {static_cast<size_t>(n), static_cast<size_t>(80)});
          },
          "pcm"_a, "Front end only: PCM -> (frames, 80) mean-normalised features.")
      .def_prop_ro("dim", &rcdl::SpeakerEmbedder::dim)
      .def_prop_ro("window_frames", &rcdl::SpeakerEmbedder::windowFrames)
      .def_prop_ro("window_seconds", &rcdl::SpeakerEmbedder::windowSeconds);

  m.def(
      "liveness_crop_box",
      [](int img_w, int img_h, float x1, float y1, float x2, float y2, float scale) {
        const rcdl::LivenessCrop c = rcdl::livenessCropBox(img_w, img_h, x1, y1, x2, y2, scale);
        return nb::make_tuple(c.x0, c.y0, c.x1, c.y1);
      },
      "img_w"_a, "img_h"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "scale"_a,
      "Inclusive (x0, y0, x1, y1) of the box widened `scale` times and moved inside the frame.");
  m.def(
      "crop_resize_transform",
      [](int x0, int y0, int x1, int y1, int out_w, int out_h) {
        float m6[6];
        rcdl::cropResizeTransform(rcdl::LivenessCrop{x0, y0, x1, y1}, out_w, out_h, m6);
        return std::vector<float>(m6, m6 + 6);
      },
      "x0"_a, "y0"_a, "x1"_a, "y1"_a, "out_w"_a, "out_h"_a,
      "The 2x3 affine of resizing the inclusive crop to out_w x out_h (cv2.resize's sampling).");
  nb::class_<rcdl::LivenessConfig>(m, "LivenessConfig")
      .def(nb::init<>())
      .def_rw("scale_a", &rcdl::LivenessConfig::scale_a)
      .def_rw("scale_b", &rcdl::LivenessConfig::scale_b)
      .def_rw("live_class", &rcdl::LivenessConfig::live_class);
  nb::class_<rcdl::FaceLiveness>(m, "FaceLiveness")
      .def(
          "__init__",
          [](rcdl::FaceLiveness* self, nb::handle a, nb::handle b, const rcdl::LivenessConfig& cfg) {
            new (self) rcdl::FaceLiveness(engineFrom(a), b.is_none() ? nullptr : &engineFrom(b), cfg);
          },
          "model_a"_a, "model_b"_a = nb::none(), "config"_a = rcdl::LivenessConfig{}, nb::keep_alive<1, 2>(),
          nb::keep_alive<1, 3>())
      .def(
          "score",
          [](rcdl::FaceLiveness& l, const Contig& img, int w, int h, const std::string& fmt, float x1, float y1,
             float x2, float y2, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            nb::gil_scoped_release nogil;
            return l.score(v, x1, y1, x2, y2);
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Probability that the face in the box is live (the models' mean).")
      .def(
          "probabilities",
          [](rcdl::FaceLiveness& l, const Contig& img, int w, int h, const std::string& fmt, float x1, float y1,
             float x2, float y2, const StudioRange& studio_range,
             const std::string& matrix) {
            const rcdl::ImageView v = viewFromArray(img, w, h, fmt, 0, 0, yuvFromArgs(studio_range, matrix));
            std::vector<std::vector<float>> p;
            {
              nb::gil_scoped_release nogil;
              p = l.probabilities(v, x1, y1, x2, y2);
            }
            return p;
          },
          "image"_a, "w"_a, "h"_a, "fmt"_a, "x1"_a, "y1"_a, "x2"_a, "y2"_a, "studio_range"_a = nb::none(), "matrix"_a = "auto",
          "Each model's three class probabilities for the box.");

  m.def(
      "upsample2x",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, int taps) {
        std::vector<float> out = rcdl::upsample2x(pcm.data(), pcm.shape(0), taps);
        const size_t n = out.size();
        return toNumpy(std::move(out), {n});
      },
      "pcm"_a, "taps"_a = 32, "Upsample by 2 (16 -> 32 kHz) with a windowed-sinc low-pass.");
  nb::class_<rcdl::AudioMelConfig>(m, "AudioMelConfig")
      .def(nb::init<>())
      .def_rw("sample_rate", &rcdl::AudioMelConfig::sample_rate)
      .def_rw("n_fft", &rcdl::AudioMelConfig::n_fft)
      .def_rw("win_length", &rcdl::AudioMelConfig::win_length)
      .def_rw("hop", &rcdl::AudioMelConfig::hop)
      .def_rw("n_mels", &rcdl::AudioMelConfig::n_mels)
      .def_rw("fmin", &rcdl::AudioMelConfig::fmin)
      .def_rw("fmax", &rcdl::AudioMelConfig::fmax)
      .def_rw("preemphasis", &rcdl::AudioMelConfig::preemphasis);
  m.def(
      "audio_mel",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, const rcdl::AudioMelConfig& cfg) {
        rcdl::AudioMel mel(cfg);
        std::vector<float> out;
        const int frames = mel.compute(pcm.data(), pcm.shape(0), out);
        return toNumpy(std::move(out), {static_cast<size_t>(cfg.n_mels), static_cast<size_t>(frames)});
      },
      "pcm"_a, "config"_a = rcdl::AudioMelConfig{},
      "EfficientAT's log-mel front end: (n_mels, frames) for 32 kHz audio.");
  m.def("load_audioset_labels", &rcdl::loadAudioSetLabels, "path"_a,
        "AudioSet's class names in index order, from class_labels_indices.csv.");
  nb::class_<rcdl::AudioTagConfig>(m, "AudioTagConfig")
      .def(nb::init<>())
      .def_rw("mel", &rcdl::AudioTagConfig::mel)
      .def_rw("hop_seconds", &rcdl::AudioTagConfig::hop_seconds);
  nb::class_<rcdl::AudioTag>(m, "AudioTag")
      .def(nb::init<>())
      .def_ro("index", &rcdl::AudioTag::index)
      .def_ro("probability", &rcdl::AudioTag::probability)
      .def("__repr__", [](const rcdl::AudioTag& t) {
        return "AudioTag(index=" + std::to_string(t.index) + ", probability=" + std::to_string(t.probability) + ")";
      });
  nb::class_<rcdl::AudioTagger>(m, "AudioTagger")
      .def(nb::init<rcdl::Engine&, rcdl::AudioTagConfig>(), "model"_a, "config"_a = rcdl::AudioTagConfig{},
           nb::keep_alive<1, 2>())
      .def(
          "probabilities",
          [](rcdl::AudioTagger& t, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, int sample_rate) {
            std::vector<float> p;
            {
              nb::gil_scoped_release rel;
              p = t.probabilities(pcm.data(), pcm.shape(0), sample_rate);
            }
            const size_t n = p.size();
            return toNumpy(std::move(p), {n});
          },
          "pcm"_a, "sample_rate"_a = 16000, "Every class's probability (C,).")
      .def(
          "top",
          [](rcdl::AudioTagger& t, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, int k, int sample_rate) {
            nb::gil_scoped_release rel;
            return t.top(pcm.data(), pcm.shape(0), k, sample_rate);
          },
          "pcm"_a, "k"_a = 5, "sample_rate"_a = 16000, "The k most probable classes.")
      .def_prop_ro("num_classes", &rcdl::AudioTagger::numClasses)
      .def_prop_ro("window_seconds", &rcdl::AudioTagger::windowSeconds);

  m.def("to_pinyin", &rcdl::toPinyin, "text"_a,
        "Toneless pinyin of a UTF-8 string, one token per syllable.");
  nb::class_<rcdl::CommandMatch>(m, "CommandMatch")
      .def(nb::init<>())
      .def_ro("index", &rcdl::CommandMatch::index)
      .def_ro("nearest", &rcdl::CommandMatch::nearest)
      .def_ro("distance", &rcdl::CommandMatch::distance)
      .def_ro("command", &rcdl::CommandMatch::command)
      .def("__bool__", [](const rcdl::CommandMatch& r) { return r.index >= 0; })
      .def("__repr__", [](const rcdl::CommandMatch& r) {
        return "CommandMatch(index=" + std::to_string(r.index) + ", command='" + r.command +
               "', nearest=" + std::to_string(r.nearest) +
               ", distance=" + std::to_string(r.distance) + ")";
      });
  nb::class_<rcdl::CommandMatcher>(m, "CommandMatcher")
      .def(nb::init<std::vector<std::string>, float>(), "commands"_a, "max_distance"_a = 0.5f)
      .def("match", &rcdl::CommandMatcher::match, "text"_a,
           "Recogniser text -> CommandMatch (index -1 = not a command).")
      .def("distances", &rcdl::CommandMatcher::distances, "text"_a,
           "Normalised pinyin edit distance to every command, in list order.")
      .def_prop_ro("commands", &rcdl::CommandMatcher::commands)
      .def_prop_ro("max_distance", &rcdl::CommandMatcher::maxDistance)
      .def("__len__", &rcdl::CommandMatcher::size);

  // Speech synthesis back end: iSTFT + Vocos
  nb::class_<rcdl::IstftConfig>(m, "IstftConfig")
      .def(nb::init<>())
      .def_rw("n_fft", &rcdl::IstftConfig::n_fft)
      .def_rw("hop_length", &rcdl::IstftConfig::hop_length)
      .def_rw("center", &rcdl::IstftConfig::center);
  nb::class_<rcdl::Istft>(m, "Istft")
      .def(nb::init<const rcdl::IstftConfig&>(), "config"_a = rcdl::IstftConfig{})
      .def(
          "compute",
          [](rcdl::Istft& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> real,
             nb::ndarray<const float, nb::ndim<2>, nb::c_contig> imag) {
            if (real.shape(0) != imag.shape(0) || real.shape(1) != imag.shape(1) ||
                static_cast<int>(real.shape(1)) != self.bins())
              throw std::invalid_argument("Istft.compute: real and imag must both be (frames, " +
                                          std::to_string(self.bins()) + ")");
            std::vector<float> out;
            {
              nb::gil_scoped_release rel;
              self.compute(real.data(), imag.data(), static_cast<int>(real.shape(0)), out);
            }
            const size_t n = out.size();
            return toNumpy(std::move(out), {n});
          },
          "real"_a, "imag"_a, "(frames, n_fft/2+1) real and imaginary parts -> waveform.")
      .def(
          "compute_polar",
          [](rcdl::Istft& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> mag,
             nb::ndarray<const float, nb::ndim<2>, nb::c_contig> cos,
             nb::ndarray<const float, nb::ndim<2>, nb::c_contig> sin) {
            const auto ok = [&](const auto& a) {
              return a.shape(0) == mag.shape(0) && a.shape(1) == mag.shape(1);
            };
            if (static_cast<int>(mag.shape(0)) != self.bins() || !ok(cos) || !ok(sin))
              throw std::invalid_argument("Istft.compute_polar: mag, cos, sin must all be (" +
                                          std::to_string(self.bins()) + ", frames)");
            std::vector<float> out;
            {
              nb::gil_scoped_release rel;
              self.computePolar(mag.data(), cos.data(), sin.data(),
                                static_cast<int>(mag.shape(1)), out);
            }
            const size_t n = out.size();
            return toNumpy(std::move(out), {n});
          },
          "mag"_a, "cos"_a, "sin"_a,
          "(n_fft/2+1, frames) magnitude and phase cos/sin (Vocos layout) -> waveform.")
      .def("num_samples", &rcdl::Istft::numSamples, "frames"_a)
      .def_prop_ro("bins", &rcdl::Istft::bins)
      .def_prop_ro("config", &rcdl::Istft::config);
  nb::class_<rcdl::VocosConfig>(m, "VocosConfig")
      .def(nb::init<>())
      .def_rw("stft", &rcdl::VocosConfig::stft)
      .def_rw("context", &rcdl::VocosConfig::context)
      .def_rw("pad_value", &rcdl::VocosConfig::pad_value)
      .def_rw("max_magnitude", &rcdl::VocosConfig::max_magnitude)
      .def_rw("sample_rate", &rcdl::VocosConfig::sample_rate);
  nb::class_<rcdl::VocosVocoder>(m, "VocosVocoder")
      .def(nb::init<rcdl::Engine&, rcdl::VocosConfig>(), "engine"_a,
           "config"_a = rcdl::VocosConfig{}, nb::keep_alive<1, 2>())
      .def(
          "synthesize",
          [](rcdl::VocosVocoder& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig> mel) {
            if (static_cast<int>(mel.shape(0)) != self.numMels())
              throw std::invalid_argument("VocosVocoder.synthesize: mel must be (" +
                                          std::to_string(self.numMels()) + ", frames)");
            std::vector<float> out;
            {
              nb::gil_scoped_release rel;
              self.synthesize(mel.data(), static_cast<int>(mel.shape(1)), out);
            }
            const size_t n = out.size();
            return toNumpy(std::move(out), {n});
          },
          "mel"_a, "(num_mels, frames) log-mel -> float waveform.")
      .def_prop_ro("num_mels", &rcdl::VocosVocoder::numMels)
      .def_prop_ro("chunk_frames", &rcdl::VocosVocoder::chunkFrames)
      .def_prop_ro("body_frames", &rcdl::VocosVocoder::bodyFrames)
      .def_prop_ro("sample_rate", &rcdl::VocosVocoder::sampleRate)
      .def_prop_ro("config", &rcdl::VocosVocoder::config);

  // Voice activity detection: Silero VAD + streaming segmenter
  nb::class_<rcdl::SileroVad>(m, "SileroVad")
      .def(nb::init<rcdl::Engine&>(), "engine"_a, nb::keep_alive<1, 2>())
      .def(
          "probability",
          [](rcdl::SileroVad& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> chunk) {
            if (chunk.shape(0) != static_cast<size_t>(rcdl::SileroVad::kChunk))
              throw std::invalid_argument("SileroVad.probability: chunk must be " +
                                          std::to_string(rcdl::SileroVad::kChunk) +
                                          " samples");
            nb::gil_scoped_release rel;
            return self.probability(chunk.data());
          },
          "chunk"_a,
          "Speech probability of the next 512 samples (16 kHz float PCM); stateful.")
      .def("reset", &rcdl::SileroVad::reset)
      .def_prop_ro_static("chunk", [](nb::handle) { return rcdl::SileroVad::kChunk; })
      .def_prop_ro_static("sample_rate", [](nb::handle) { return rcdl::SileroVad::kSampleRate; });
  nb::class_<rcdl::VadConfig>(m, "VadConfig")
      .def(nb::init<>())
      .def_rw("threshold", &rcdl::VadConfig::threshold)
      .def_rw("neg_threshold", &rcdl::VadConfig::neg_threshold)
      .def_rw("min_speech_ms", &rcdl::VadConfig::min_speech_ms)
      .def_rw("min_silence_ms", &rcdl::VadConfig::min_silence_ms)
      .def_rw("speech_pad_ms", &rcdl::VadConfig::speech_pad_ms)
      .def_rw("max_speech_s", &rcdl::VadConfig::max_speech_s);
  nb::class_<rcdl::VadSegment>(m, "VadSegment")
      .def_ro("start", &rcdl::VadSegment::start)
      .def_ro("end", &rcdl::VadSegment::end)
      .def_prop_ro("pcm",
                   [](const rcdl::VadSegment& s) {
                     return toNumpy(std::vector<float>(s.pcm), {s.pcm.size()});
                   },
                   nb::rv_policy::reference);
  nb::class_<rcdl::VadSegmenter>(m, "VadSegmenter")
      .def(nb::init<rcdl::SileroVad&, rcdl::VadConfig>(), "vad"_a,
           "config"_a = rcdl::VadConfig{}, nb::keep_alive<1, 2>())
      .def(
          "feed",
          [](rcdl::VadSegmenter& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;
            return self.feed(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "Float PCM of any length -> utterances that closed.")
      .def("flush", &rcdl::VadSegmenter::flush)
      .def(
          "segments",
          [](rcdl::VadSegmenter& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;
            return self.segments(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "Whole recording -> its utterances (from a reset).")
      .def("reset", &rcdl::VadSegmenter::reset)
      .def_prop_ro("in_speech", &rcdl::VadSegmenter::inSpeech)
      .def_prop_ro("last_probability", &rcdl::VadSegmenter::lastProbability)
      .def_prop_ro("config", &rcdl::VadSegmenter::config);

  // Keyword spotting: streaming zipformer transducer
  nb::class_<rcdl::KwsConfig>(m, "KwsConfig")
      .def(nb::init<>())
      .def_rw("keywords_score", &rcdl::KwsConfig::keywords_score)
      .def_rw("keywords_threshold", &rcdl::KwsConfig::keywords_threshold)
      .def_rw("num_trailing_blanks", &rcdl::KwsConfig::num_trailing_blanks)
      .def_rw("max_active_paths", &rcdl::KwsConfig::max_active_paths);
  nb::class_<rcdl::KwsDetection>(m, "KwsDetection")
      .def_ro("keyword", &rcdl::KwsDetection::keyword)
      .def_ro("index", &rcdl::KwsDetection::index)
      .def_ro("start", &rcdl::KwsDetection::start)
      .def_ro("end", &rcdl::KwsDetection::end)
      .def_ro("tokens", &rcdl::KwsDetection::tokens)
      .def("__repr__", [](const rcdl::KwsDetection& d) {
        return "KwsDetection('" + d.keyword + "', " + std::to_string(d.start) + "-" +
               std::to_string(d.end) + " s)";
      });
  nb::class_<rcdl::KeywordSpotter>(m, "KeywordSpotter")
      .def(nb::init<rcdl::Engine&, const std::string&, const std::string&, rcdl::KwsConfig>(),
           "encoder"_a, "decoder_joiner"_a, "tokens"_a, "config"_a = rcdl::KwsConfig{},
           nb::keep_alive<1, 2>())
      .def("set_keywords", &rcdl::KeywordSpotter::setKeywords, "text"_a)
      .def("load_keywords", &rcdl::KeywordSpotter::loadKeywords, "path"_a)
      .def_prop_ro("keywords", &rcdl::KeywordSpotter::keywords)
      .def(
          "feed",
          [](rcdl::KeywordSpotter& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            nb::gil_scoped_release rel;
            return self.feed(pcm.data(), pcm.shape(0));
          },
          "pcm"_a, "16 kHz float PCM of any length -> detections.")
      .def(
          "encode",
          [](rcdl::KeywordSpotter& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm) {
            int frames = 0;
            std::vector<float> e;
            {
              nb::gil_scoped_release rel;
              e = self.encode(pcm.data(), pcm.shape(0), frames);
            }
            const size_t d = frames ? e.size() / frames : 0;
            return toNumpy(std::move(e), {static_cast<size_t>(frames), d});
          },
          "pcm"_a, "Encoder output (frames, D) of a whole recording, from a reset.")
      .def(
          "flush",
          [](rcdl::KeywordSpotter& self) {
            nb::gil_scoped_release rel;
            return self.flush();
          },
          "End of stream: what still fires, then reset.")
      .def("reset", &rcdl::KeywordSpotter::reset)
      .def("token_id", &rcdl::KeywordSpotter::tokenId, "token"_a)
      .def_prop_ro("vocab_size", &rcdl::KeywordSpotter::vocabSize)
      .def_prop_ro("config", &rcdl::KeywordSpotter::config);

  // Speech synthesis: Matcha-TTS front end + acoustic model, and the whole chain
  nb::class_<rcdl::MatchaFrontendConfig>(m, "MatchaFrontendConfig")
      .def(nb::init<>())
      .def_rw("min_words", &rcdl::MatchaFrontendConfig::min_words)
      .def_rw("max_words", &rcdl::MatchaFrontendConfig::max_words);
  nb::class_<rcdl::MatchaFrontend>(m, "MatchaFrontend")
      .def(nb::init<const std::string&, const std::string&, rcdl::MatchaFrontendConfig>(),
           "tokens"_a, "lexicon"_a, "config"_a = rcdl::MatchaFrontendConfig{})
      .def("encode", &rcdl::MatchaFrontend::encode, "text"_a,
           "Text -> one token-id list per sentence.")
      .def("sentences", &rcdl::MatchaFrontend::sentences, "text"_a)
      .def_static("read_numbers", &rcdl::MatchaFrontend::readNumbers, "text"_a)
      .def_prop_ro("vocab_size", &rcdl::MatchaFrontend::vocabSize)
      .def_prop_ro("lexicon_size", &rcdl::MatchaFrontend::lexiconSize);
  nb::class_<rcdl::MatchaConfig>(m, "MatchaConfig")
      .def(nb::init<>())
      .def_rw("noise_scale", &rcdl::MatchaConfig::noise_scale)
      .def_rw("length_scale", &rcdl::MatchaConfig::length_scale)
      .def_rw("seed", &rcdl::MatchaConfig::seed);
  nb::class_<rcdl::MatchaResult>(m, "MatchaResult")
      .def_prop_ro("mel",
                   [](const rcdl::MatchaResult& r) {
                     const size_t mels = r.frames ? r.mel.size() / r.frames : 0;
                     return toNumpy(std::vector<float>(r.mel),
                                    {mels, static_cast<size_t>(r.frames)});
                   },
                   nb::rv_policy::reference)
      .def_ro("frames", &rcdl::MatchaResult::frames)
      .def_ro("durations", &rcdl::MatchaResult::durations)
      .def_ro("truncated", &rcdl::MatchaResult::truncated);
  nb::class_<rcdl::MatchaAcoustic>(m, "MatchaAcoustic")
      .def(nb::init<rcdl::Engine&, rcdl::Engine&, const std::string&, rcdl::MatchaConfig>(),
           "encoder"_a, "decoder"_a, "embedding"_a, "config"_a = rcdl::MatchaConfig{},
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def(
          "synthesize",
          [](rcdl::MatchaAcoustic& self, const std::vector<int>& ids) {
            nb::gil_scoped_release rel;
            return self.synthesize(ids.data(), static_cast<int>(ids.size()));
          },
          "ids"_a, "One sentence's token ids -> MatchaResult.")
      .def("seed", &rcdl::MatchaAcoustic::seed, "seed"_a)
      .def_prop_ro("max_tokens", &rcdl::MatchaAcoustic::maxTokens)
      .def_prop_ro("max_frames", &rcdl::MatchaAcoustic::maxFrames)
      .def_prop_ro("num_mels", &rcdl::MatchaAcoustic::numMels)
      .def_prop_ro("vocab_size", &rcdl::MatchaAcoustic::vocabSize)
      .def_prop_ro("config", &rcdl::MatchaAcoustic::config);
  nb::class_<rcdl::TtsResult>(m, "TtsResult")
      .def_prop_ro("pcm",
                   [](const rcdl::TtsResult& r) {
                     return toNumpy(std::vector<float>(r.pcm), {r.pcm.size()});
                   },
                   nb::rv_policy::reference)
      .def_ro("sample_rate", &rcdl::TtsResult::sample_rate)
      .def_ro("sentences", &rcdl::TtsResult::sentences)
      .def_ro("truncated", &rcdl::TtsResult::truncated);
  m.def(
      "scale_silence",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> pcm, int sample_rate, float scale,
         float min_pause_s, float level) {
        std::vector<float> in(pcm.data(), pcm.data() + pcm.shape(0));
        std::vector<float> out = rcdl::scaleSilence(in, sample_rate, scale, min_pause_s, level);
        const size_t n = out.size();
        return toNumpy(std::move(out), {n});
      },
      "pcm"_a, "sample_rate"_a, "scale"_a, "min_pause_s"_a = 0.2f, "level"_a = 0.01f,
      "Shorten every pause (|x| <= level for >= min_pause_s) to scale of its length.");
  nb::class_<rcdl::TextToSpeechConfig>(m, "TextToSpeechConfig")
      .def(nb::init<>())
      .def_rw("silence_scale", &rcdl::TextToSpeechConfig::silence_scale);
  nb::class_<rcdl::TextToSpeech>(m, "TextToSpeech")
      .def(nb::init<rcdl::MatchaFrontend, rcdl::MatchaAcoustic&, rcdl::VocosVocoder&,
                    rcdl::TextToSpeechConfig>(),
           "frontend"_a, "acoustic"_a, "vocoder"_a, "config"_a = rcdl::TextToSpeechConfig{},
           nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>())
      .def(
          "synthesize",
          [](rcdl::TextToSpeech& self, const std::string& text) {
            nb::gil_scoped_release rel;
            return self.synthesize(text);
          },
          "text"_a, "Text -> TtsResult (16 kHz float PCM).")
      .def_prop_ro("frontend", &rcdl::TextToSpeech::frontend)
      .def_prop_ro("config", &rcdl::TextToSpeech::config);

  // ---- Kokoro (Mandarin and English, 24 kHz) ----
  m.def(
      "kokoro_frames",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> dur, float speed) {
        return rcdl::kokoroFrames(dur.data(), static_cast<int>(dur.shape(0)), speed);
      },
      "dur"_a, "speed"_a = 1.0f, "Frames per token: round(dur / speed), at least 1.");
  m.def(
      "kokoro_harmonic_source",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> f0, nb::ndarray<const float, nb::ndim<1>, nb::c_contig> w,
         float b, std::uint32_t seed) {
        if (w.shape(0) != 9) throw nb::value_error("kokoro_harmonic_source: 9 weights");
        std::vector<float> out = rcdl::kokoroHarmonicSource(f0.data(), static_cast<int>(f0.shape(0)), w.data(), b, seed);
        const size_t n = out.size();
        return toNumpy(std::move(out), {n});
      },
      "f0"_a, "w"_a, "b"_a, "seed"_a = 0u, "The generator's harmonic source: 300 samples per pitch value.");
  m.def(
      "kokoro_stft",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig> x) {
        std::vector<float> out;
        int frames = 0;
        rcdl::kokoroStft(x.data(), static_cast<int>(x.shape(0)), out, frames);
        return toNumpy(std::move(out), {22, static_cast<size_t>(frames)});
      },
      "x"_a, "STFT (n_fft 20, hop 5, centred): [22, frames], magnitudes then phases.");
  m.def(
      "kokoro_istft",
      [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig> x, int frames) {
        if (x.shape(0) != 22) throw nb::value_error("kokoro_istft: x is [22, n]");
        std::vector<float> out = rcdl::kokoroIstft(x.data(), frames, static_cast<int>(x.shape(1)));
        const size_t n = out.size();
        return toNumpy(std::move(out), {n});
      },
      "x"_a, "frames"_a, "The generator's output (log magnitudes, phases before their sine) to samples.");
  nb::class_<rcdl::KokoroVocab>(m, "KokoroVocab")
      .def(nb::init<const std::string&>(), "tokens"_a)
      .def(
          "ids",
          [](const rcdl::KokoroVocab& v, const std::string& ps) {
            int symbols = 0;
            std::vector<int> ids = v.ids(ps, &symbols);
            return nb::make_tuple(ids, symbols);
          },
          "phonemes"_a, "A phoneme string -> (ids, its length in symbols).")
      .def_prop_ro("size", &rcdl::KokoroVocab::size);
  nb::class_<rcdl::KokoroFrontend>(m, "KokoroFrontend")
      .def(nb::init<const std::string&, const std::string&>(), "lexicon"_a, "lexicon_en"_a = std::string())
      .def("phonemes", &rcdl::KokoroFrontend::phonemes, "text"_a, "Text -> Kokoro's phonemes (misaki's).")
      .def("english", &rcdl::KokoroFrontend::english, "text"_a, "English words alone -> phonemes (misaki's en.G2P).")
      .def("chunks", &rcdl::KokoroFrontend::chunks, "text"_a, "max_symbols"_a,
           "The text's phonemes in chunks of at most max_symbols, cut at sentences first.")
      .def_prop_ro("lexicon_size", &rcdl::KokoroFrontend::lexiconSize);
  nb::class_<rcdl::KokoroConfig>(m, "KokoroConfig")
      .def(nb::init<>())
      .def_rw("speed", &rcdl::KokoroConfig::speed)
      .def_rw("seed", &rcdl::KokoroConfig::seed);
  nb::class_<rcdl::KokoroResult>(m, "KokoroResult")
      .def_prop_ro("pcm",
                   [](const rcdl::KokoroResult& r) { return toNumpy(std::vector<float>(r.pcm), {r.pcm.size()}); },
                   nb::rv_policy::reference)
      .def_ro("sample_rate", &rcdl::KokoroResult::sample_rate)
      .def_ro("durations", &rcdl::KokoroResult::durations)
      .def_ro("truncated", &rcdl::KokoroResult::truncated);
  nb::class_<rcdl::KokoroAcoustic>(m, "KokoroAcoustic")
      .def(nb::init<rcdl::Engine&, rcdl::Engine&, rcdl::Engine&, const std::string&>(), "text"_a, "f0n"_a, "decoder"_a,
           "source"_a, nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>())
      .def(
          "synthesize",
          [](rcdl::KokoroAcoustic& self, const std::vector<int>& ids,
             nb::ndarray<const float, nb::ndim<1>, nb::c_contig> style, const rcdl::KokoroConfig& cfg) {
            if (style.shape(0) != 256) throw nb::value_error("KokoroAcoustic.synthesize: style is the voice's 256 values");
            nb::gil_scoped_release rel;
            return self.synthesize(ids.data(), static_cast<int>(ids.size()), style.data(), cfg);
          },
          "ids"_a, "style"_a, "config"_a = rcdl::KokoroConfig{}, "One chunk's phoneme ids and its voice row -> KokoroResult.")
      .def("add_length", &rcdl::KokoroAcoustic::addLength, "f0n"_a, "decoder"_a, nb::keep_alive<1, 2>(),
           nb::keep_alive<1, 3>(), "Another f0n / decoder pair, for another number of frames.")
      .def_prop_ro("max_tokens", &rcdl::KokoroAcoustic::maxTokens)
      .def_prop_ro("max_frames", &rcdl::KokoroAcoustic::maxFrames);
  nb::class_<rcdl::KokoroTtsResult>(m, "KokoroTtsResult")
      .def_prop_ro("pcm",
                   [](const rcdl::KokoroTtsResult& r) { return toNumpy(std::vector<float>(r.pcm), {r.pcm.size()}); },
                   nb::rv_policy::reference)
      .def_ro("sample_rate", &rcdl::KokoroTtsResult::sample_rate)
      .def_ro("chunks", &rcdl::KokoroTtsResult::chunks)
      .def_ro("truncated", &rcdl::KokoroTtsResult::truncated);
  nb::class_<rcdl::KokoroTts>(m, "KokoroTts")
      .def(nb::init<rcdl::KokoroFrontend, rcdl::KokoroAcoustic&, const std::string&, const std::string&>(), "frontend"_a,
           "acoustic"_a, "tokens"_a, "voice"_a, nb::keep_alive<1, 3>())
      .def(
          "synthesize",
          [](rcdl::KokoroTts& self, const std::string& text, const rcdl::KokoroConfig& cfg) {
            nb::gil_scoped_release rel;
            return self.synthesize(text, cfg);
          },
          "text"_a, "config"_a = rcdl::KokoroConfig{}, "Text -> KokoroTtsResult (24 kHz float PCM).")
      .def(
          "speak",
          [](rcdl::KokoroTts& self, const std::string& ph, const rcdl::KokoroConfig& cfg) {
            nb::gil_scoped_release rel;
            return self.speak(ph, cfg);
          },
          "phonemes"_a, "config"_a = rcdl::KokoroConfig{}, "One chunk's phonemes -> KokoroResult.")
      .def("set_voice", &rcdl::KokoroTts::setVoice, "voice"_a)
      .def_prop_ro("frontend", &rcdl::KokoroTts::frontend);

  // ---- language models (python/rcdl/llm) -------------------------------------
  nb::class_<rcdl::llm::Timing>(m, "LlmTiming")
      .def_ro("decode_tokens", &rcdl::llm::Timing::decode_tokens)
      .def_ro("prefill_tokens", &rcdl::llm::Timing::prefill_tokens)
      .def_ro("decode_ms", &rcdl::llm::Timing::decode_ms)
      .def_ro("prefill_ms", &rcdl::llm::Timing::prefill_ms)
      .def_ro("npu_ms", &rcdl::llm::Timing::npu_ms)
      .def_ro("gdn_ms", &rcdl::llm::Timing::gdn_ms)
      .def_ro("attention_ms", &rcdl::llm::Timing::attention_ms)
      .def_ro("npu_submissions", &rcdl::llm::Timing::npu_submissions)
      .def_ro("io_ms", &rcdl::llm::Timing::io_ms)
      .def_ro("front_ms", &rcdl::llm::Timing::front_ms)
      .def_ro("spec_steps", &rcdl::llm::Timing::spec_steps)
      .def_ro("spec_accepted", &rcdl::llm::Timing::spec_accepted);
  nb::class_<rcdl::llm::SamplingParams>(m, "LlmSamplingParams")
      .def(nb::init<>())
      .def_rw("temperature", &rcdl::llm::SamplingParams::temp)
      .def_rw("top_k", &rcdl::llm::SamplingParams::top_k)
      .def_rw("top_p", &rcdl::llm::SamplingParams::top_p)
      .def_rw("min_p", &rcdl::llm::SamplingParams::min_p)
      .def_rw("typical_p", &rcdl::llm::SamplingParams::typ_p)
      .def_rw("min_keep", &rcdl::llm::SamplingParams::min_keep)
      .def_rw("penalty_last_n", &rcdl::llm::SamplingParams::penalty_last_n)
      .def_rw("repetition_penalty", &rcdl::llm::SamplingParams::rep_pen)
      .def_rw("frequency_penalty", &rcdl::llm::SamplingParams::penalty_freq)
      .def_rw("presence_penalty", &rcdl::llm::SamplingParams::penalty_present)
      .def_rw("seed", &rcdl::llm::SamplingParams::seed)
      .def_rw("logit_bias", &rcdl::llm::SamplingParams::logit_bias)
      .def_rw("eos", &rcdl::llm::SamplingParams::eos,
              "The stop ids: a grammar that is a whole match may end with one of them.");
  m.def(
      "llm_vision_conv",
      [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> bx,
         nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> c,
         nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> taps, int gh, int gw) {
        const size_t rows = bx.shape(0), C = bx.shape(1);
        if (gh <= 0 || gw <= 0 || size_t(gh) * size_t(gw) > rows || c.shape(0) != rows || c.shape(1) != C ||
            taps.shape(0) != 9 || taps.shape(1) != C)
          throw std::invalid_argument("llm_vision_conv: bx and c [rows >= gh * gw, channels], taps [9, channels]");
        float* z = new float[rows * C];
        nb::capsule owner(z, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        {
          nb::gil_scoped_release nogil;
          rcdl::llm::visionGatedConv(bx.data(), c.data(), taps.data(), gh, gw, int(C), z);
          std::fill(z + size_t(gh) * size_t(gw) * C, z + rows * C, 0.f);
        }
        const size_t shape[2] = {rows, C};
        return nb::ndarray<nb::numpy, float>(z, 2, shape, owner);
      },
      "bx"_a, "c"_a, "taps"_a, "gh"_a, "gw"_a,
      "LFM3-VL's gated 3 x 3 depthwise convolution over an image's gh x gw patch grid, rows in merge-block "
      "order: c * conv(bx) for the first gh * gw rows, 0 for the rest (float32 [rows, channels]).");
  nb::class_<rcdl::llm::Model::State>(m, "LlmState", "A saved context (LlmModel.save()).")
      .def_prop_ro("position", &rcdl::llm::Model::State::position)
      .def_prop_ro("bytes", &rcdl::llm::Model::State::bytes);
  nb::class_<rcdl::llm::Model>(m, "LlmModel")
      .def_static(
          "load",
          [](const std::string& dir, int max_context, int prefill_chunk, int threads, bool pin_threads,
             bool all_logits, bool speculative, int npu_core, bool npu_attention, bool overlap,
             const std::string& front, int front_layers, int address_space_split, int sequences, bool load_head) {
            rcdl::llm::LoadOptions o;
            o.sequences = sequences;
            o.load_head = load_head;
            o.front = front;
            o.front_layers = front_layers;
            o.address_space_split = address_space_split;
            o.speculative = speculative;
            o.npu_core = npu_core;
            o.npu_attention = npu_attention;
            o.overlap = overlap;
            o.max_context = max_context;
            o.prefill_chunk = prefill_chunk;
            o.threads = threads;
            o.pin_threads = pin_threads;
            o.all_logits = all_logits;
            nb::gil_scoped_release nogil;
            return std::make_unique<rcdl::llm::Model>(rcdl::llm::Model::load(dir, o));
          },
          "dir"_a, "max_context"_a = 8192, "prefill_chunk"_a = 64, "threads"_a = 4, "pin_threads"_a = true,
          "all_logits"_a = false, "speculative"_a = true, "npu_core"_a = -1, "npu_attention"_a = true, "overlap"_a = true,
          "front"_a = "", "front_layers"_a = 0, "address_space_split"_a = 0, "sequences"_a = 1, "load_head"_a = true,
          "A converted model directory (python -m rcdl.llm.convert).")
      .def_prop_ro("first_layer", [](const rcdl::llm::Model& x) { return x.info().first_layer; })
      .def_prop_ro("last_layer", [](const rcdl::llm::Model& x) { return x.info().last_layer; })
      .def(
          "serve_front",
          [](rcdl::llm::Model& x, const std::string& host, int port) {
            nb::gil_scoped_release nogil;
            x.serveFront(host, port);
          },
          "host"_a = "0.0.0.0", "port"_a = 8001,
          "A front board's loop (front_layers): runs its layers for the board that connects. Does not return.")
      .def_prop_ro("speculative", [](const rcdl::llm::Model& x) { return x.info().speculative; })
      .def_prop_ro("vocab", [](const rcdl::llm::Model& x) { return x.info().vocab; })
      .def_prop_ro("hidden", [](const rcdl::llm::Model& x) { return x.info().hidden; })
      .def_prop_ro("layers", [](const rcdl::llm::Model& x) { return x.info().layers; })
      .def_prop_ro("max_context", [](const rcdl::llm::Model& x) { return x.info().max_context; })
      .def_prop_ro("prefill_chunk", [](const rcdl::llm::Model& x) { return x.info().prefill_chunk; })
      .def_prop_ro("stop_ids", [](const rcdl::llm::Model& x) { return x.info().stop_ids; })
      .def_prop_ro("arch", [](const rcdl::llm::Model& x) { return x.info().arch; })
      .def_prop_ro("precision", [](const rcdl::llm::Model& x) { return x.info().precision; })
      .def_prop_ro("decode_weight_bytes", [](const rcdl::llm::Model& x) { return x.info().decode_weight_bytes; })
      .def_prop_ro("position", nb::overload_cast<>(&rcdl::llm::Model::position, nb::const_))
      .def_prop_ro("sequences", [](const rcdl::llm::Model& x) { return x.info().sequences; })
      .def_prop_ro("current", &rcdl::llm::Model::current, "The current sequence.")
      .def("use", &rcdl::llm::Model::use, "i"_a,
           "Makes sequence i current: feed, sample, save, restore and reset work on it from now on.")
      .def("position_of", nb::overload_cast<int>(&rcdl::llm::Model::position, nb::const_), "i"_a,
           "Tokens sequence i holds.")
      .def(
          "decode_batch",
          [](rcdl::llm::Model& x, const std::vector<int32_t>& tokens, const std::vector<int>& seqs) {
            if (tokens.size() != seqs.size()) throw std::invalid_argument("decode_batch: a sequence for each token");
            const size_t V = static_cast<size_t>(x.info().vocab);
            std::vector<float> out(tokens.size() * V);
            {
              nb::gil_scoped_release nogil;
              x.decodeBatch(tokens.data(), seqs.data(), static_cast<int>(tokens.size()), out.data());
            }
            return toNumpy(std::move(out), {tokens.size(), V});
          },
          "tokens"_a, "seqs"_a,
          "One token into each of several sequences (tokens[r] into seqs[r]) at once -> the logits after "
          "each (float32 [n, vocab]).")
      .def("reset", &rcdl::llm::Model::reset, "Empties the context.")
      .def(
          "save", [](const rcdl::llm::Model& x) { return std::const_pointer_cast<rcdl::llm::Model::State>(x.save()); },
          "The context as it stands, for restore().")
      .def(
          "restore",
          [](rcdl::llm::Model& x, const rcdl::llm::Model::State& st) {
            nb::gil_scoped_release nogil;
            x.restore(st);
          },
          "state"_a, "Returns the context to a saved one.")
      .def(
          "feed",
          [](rcdl::llm::Model& x, const std::vector<int32_t>& ids, const std::function<bool()>& cancelled)
              -> std::optional<nb::ndarray<nb::numpy, float>> {
            const float* l;
            {
              nb::gil_scoped_release nogil;
              const int n = static_cast<int>(ids.size());
              l = cancelled ? x.feedCancellable(ids.data(), n, cancelled) : x.feed(ids.data(), n);
            }
            if (!l) return std::nullopt;
            return ownedArray<float>(l, {static_cast<size_t>(x.info().vocab)});
          },
          "ids"_a, "cancelled"_a = nb::none(),
          "Appends tokens -> last logits (float32 [vocab]). On one board, cancelled() is checked at block "
          "boundaries. True clears this sequence and returns None.")
      .def(
          "feed_embeddings",
          [](rcdl::llm::Model& x, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows,
             nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> pos3, int32_t placeholder,
             std::optional<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>> deepstack) {
            const size_t n = rows.shape(0), H = static_cast<size_t>(x.info().hidden);
            if (rows.shape(1) != H || pos3.shape(0) != n || pos3.shape(1) != 3)
              throw std::invalid_argument("feed_embeddings: rows [n, hidden] float32 and pos3 [n, 3] int32");
            const float* ds_ptr = nullptr;
            int ds_num = 0;
            if (deepstack && deepstack->shape(0) > 0) {
              if (deepstack->shape(1) != n || deepstack->shape(2) != H)
                throw std::invalid_argument("feed_embeddings: deepstack [layers, n, hidden] float32");
              ds_ptr = deepstack->data();
              ds_num = static_cast<int>(deepstack->shape(0));
            }
            const float* l;
            {
              nb::gil_scoped_release nogil;
              l = x.feedEmbeddingsDeepStack(rows.data(), pos3.data(), static_cast<int>(n), placeholder, ds_ptr, ds_num);
            }
            return ownedArray<float>(l, {static_cast<size_t>(x.info().vocab)});
          },
          "rows"_a, "pos3"_a, "placeholder"_a, "deepstack"_a = nb::none(),
          "Appends positions given as input rows (an image's, [n, hidden] float32) at rotary positions pos3 "
          "([n, 3] int32), optionally with DeepStack features ([layers, n, hidden] float32) -> the logits after "
          "the last.")
      .def(
          "feed_mixed",
          [](rcdl::llm::Model& x, nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
             nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows,
             nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> pos3, int32_t placeholder,
             std::optional<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>> deepstack,
             const std::function<bool()>& cancelled) -> std::optional<nb::ndarray<nb::numpy, float>> {
            const int n = static_cast<int>(ids.shape(0));
            const size_t H = static_cast<size_t>(x.info().hidden);
            size_t given = 0;
            for (int i = 0; i < n; ++i) given += ids.data()[i] < 0;
            if (rows.shape(0) != given || rows.shape(1) != H || pos3.shape(0) != size_t(n) || pos3.shape(1) != 3)
              throw std::invalid_argument("feed_mixed: rows [one per negative id, hidden] float32, pos3 [n, 3] int32");
            const float* ds_ptr = nullptr;
            int ds_num = 0;
            if (deepstack && deepstack->shape(0) > 0) {
              if (deepstack->shape(1) != given || deepstack->shape(2) != H)
                throw std::invalid_argument("feed_mixed: deepstack [layers, one per negative id, hidden] float32");
              ds_ptr = deepstack->data();
              ds_num = static_cast<int>(deepstack->shape(0));
            }
            const float* l;
            {
              nb::gil_scoped_release nogil;
              l = cancelled ? x.feedMixedCancellable(ids.data(), n, rows.data(), pos3.data(), placeholder,
                                                     cancelled, ds_ptr, ds_num)
                            : x.feedMixedDeepStack(ids.data(), n, rows.data(), pos3.data(), placeholder, ds_ptr, ds_num);
            }
            if (!l) return std::nullopt;
            return ownedArray<float>(l, {static_cast<size_t>(x.info().vocab)});
          },
          "ids"_a, "rows"_a, "pos3"_a, "placeholder"_a, "deepstack"_a = nb::none(), "cancelled"_a = nb::none(),
          "Tokens and given rows (an image's: a negative id each, in order) in one prompt, at rotary positions pos3 "
          "([n, 3] int32), optionally with DeepStack features ([layers, one per negative id, hidden] float32) -> "
          "the logits after the last. Cancellation works as in feed().")
      .def_prop_ro("rope_position", &rcdl::llm::Model::ropePosition)
      .def(
          "encode",
          [](rcdl::llm::Model& x, nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
             std::optional<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>> rows, int state,
             std::optional<nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>> group,
             nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> want,
             std::optional<nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>> pos3) {
            const int n = static_cast<int>(ids.shape(0));
            const size_t H = static_cast<size_t>(x.info().hidden);
            size_t images = 0;
            for (int i = 0; i < n; ++i) images += ids.data()[i] < 0;
            if (images && (!rows || rows->shape(0) != images || rows->shape(1) != H))
              throw std::invalid_argument("encode: rows [one per negative id, hidden] float32");
            if (state >= 0 && (!group || group->shape(0) != size_t(n)))
              throw std::invalid_argument("encode: group, one number per id, with a state");
            if (pos3 && (pos3->shape(0) != size_t(n) || pos3->shape(1) != 3))
              throw std::invalid_argument("encode: pos3 [n, 3] int32");
            const size_t nw = want.shape(0);
            float* out = new float[nw * H > 0 ? nw * H : 1];
            nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            {
              nb::gil_scoped_release nogil;
              x.encode(ids.data(), n, rows ? rows->data() : nullptr, state, group ? group->data() : nullptr,
                       want.data(), static_cast<int>(nw), out, pos3 ? pos3->data() : nullptr);
            }
            const size_t shape[2] = {nw, H};
            return nb::ndarray<nb::numpy, float>(out, 2, shape, owner);
          },
          "ids"_a, "rows"_a = nb::none(), "state"_a = -1, "group"_a = nb::none(), "want"_a, "pos3"_a = nb::none(),
          "A whole sequence at once, each layer over all of it (one-pass decisions): token ids, a negative one for "
          "each image row of rows ([n, hidden] float32); state -1: causal; -2: StartLux prompt-bidirectional "
          "attention (every position sees the whole sequence in the global attention layers); else d1's set mask "
          "on the global attention layers (group: -1 in the state, each question's number after it). pos3 "
          "([n, 3] int32, optional): each position's rotary position (temporal, height, width) — an image's rows "
          "and the text around them. Returns the "
          "final norm's output at the positions want (float32 [len(want), hidden]). Empties the context.")
      .def(
          "last_hidden",
          [](const rcdl::llm::Model& x) {
            const auto& h = x.lastHidden();
            return ownedArray<float>(h.data(), {h.size()});
          },
          "The final norm's output after the last position fed (float32 [hidden]; empty before any).")
      .def(
          "token_logits",
          [](const rcdl::llm::Model& x, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> hidden,
             nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> tokens) {
            if (hidden.shape(1) != static_cast<size_t>(x.info().hidden))
              throw std::invalid_argument("token_logits: hidden [n, hidden] float32");
            const size_t n = hidden.shape(0), k = tokens.shape(0);
            float* out = new float[n * k > 0 ? n * k : 1];
            nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            {
              nb::gil_scoped_release nogil;
              x.tokenLogits(hidden.data(), static_cast<int>(n), tokens.data(), static_cast<int>(k), out);
            }
            const size_t shape[2] = {n, k};
            return nb::ndarray<nb::numpy, float>(out, 2, shape, owner);
          },
          "hidden"_a, "tokens"_a,
          "The vocabulary head's logits of these tokens for rows of encode()'s output (float32 [n, len(tokens)]).")
      .def(
          "feed_all",
          [](rcdl::llm::Model& x, const std::vector<int32_t>& ids) {
            const size_t V = static_cast<size_t>(x.info().vocab);
            std::vector<float> out(ids.size() * V);
            {
              nb::gil_scoped_release nogil;
              x.feedAll(ids.data(), static_cast<int>(ids.size()), out.data());
            }
            return toNumpy(std::move(out), {ids.size(), V});
          },
          "ids"_a, "Appends tokens -> the logits after every one (float32 [n, vocab]); needs all_logits.")
      .def(
          "feed_sample",
          [](rcdl::llm::Model& x, const std::vector<int32_t>& ids, rcdl::llm::Sampler& s,
             const std::function<bool()>& cancelled) -> std::optional<int> {
            nb::gil_scoped_release nogil;
            const int n = static_cast<int>(ids.size());
            const float* l = cancelled ? x.feedCancellable(ids.data(), n, cancelled) : x.feed(ids.data(), n);
            if (!l) return std::nullopt;
            const int id = s.pick([l](int i) { return l[i]; }, x.info().vocab);
            if (id >= 0) s.record(id);
            return id;
          },
          "ids"_a, "sampler"_a, "cancelled"_a = nb::none(),
          "Appends tokens and picks the next one. Cancellation works as in feed() and skips sampling.")
      .def(
          "sample",
          [](rcdl::llm::Model& x, rcdl::llm::Sampler& s) {
            const float* l = x.logits();
            const int id = s.pick([l](int i) { return l[i]; }, x.info().vocab);
            if (id >= 0) s.record(id);
            return id;
          },
          "sampler"_a, "Picks the next token from the logits after the last token fed (feeds nothing).")
      .def(
          "logprobs",
          [](const rcdl::llm::Model& x, int id, int top_n) {
            if (id < 0 || id >= x.info().vocab) throw std::invalid_argument("logprobs: token id outside the vocabulary");
            rcdl::llm::TokenLogprobs r;
            {
              nb::gil_scoped_release nogil;
              r = x.logprobs(id, top_n);
            }
            return nb::make_tuple(r.logprob, r.top);
          },
          "id"_a, "top_n"_a = 0,
          "log p(id) under the logits after the last token fed (the model's own distribution: no "
          "temperature, penalty or bias), and the top_n most likely (id, logprob), most likely first.")
      .def(
          "spec_step",
          [](rcdl::llm::Model& x, int32_t cur, rcdl::llm::Sampler& s) {
            int32_t out[2];
            int n;
            {
              nb::gil_scoped_release nogil;
              n = x.speculativeStep(cur, s, out);
            }
            return std::vector<int32_t>(out, out + n);
          },
          "cur"_a, "sampler"_a,
          "One speculative step after `cur` (sampled, not fed): the new tokens (1 or 2; all but the last fed).")
      .def(
          "capture_layers", [](rcdl::llm::Model& x, bool on) { x.captureLayers(on); }, "on"_a,
          "Keep the residual stream after every layer of the next feeds.")
      .def("layer_outputs",
           [](const rcdl::llm::Model& x) {
             const std::vector<float>& v = x.layerOutputs();
             return ownedArray<float>(v.data(), {static_cast<size_t>(x.info().layers),
                                                 static_cast<size_t>(x.capturedTokens()),
                                                 static_cast<size_t>(x.info().hidden)});
           })
      .def("timing", &rcdl::llm::Model::timing)
      .def("reset_timing", &rcdl::llm::Model::resetTiming);
  nb::class_<LlmTokenTable>(m, "LlmTokenTable",
                            "Each token's bytes, for grammars: built once from the tokenizer's raw "
                            "(byte-level) vocabulary.")
      .def(
          "__init__",
          [](LlmTokenTable* self, const std::vector<std::string>& raw, const std::vector<int>& control) {
            auto text = std::make_shared<std::vector<std::string>>(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
              std::string b;
              if (!raw[i].empty() && !rcdl::llm::isControlTokenText(raw[i]) &&
                  rcdl::llm::decodeByteLevelToken(raw[i], &b))
                (*text)[i] = std::move(b);
            }
            for (int id : control)
              if (id >= 0 && size_t(id) < text->size()) (*text)[size_t(id)].clear();
            new (self) LlmTokenTable{std::move(text)};
          },
          "raw"_a, "control"_a,
          "raw[id]: token id's raw vocabulary string (\"\" for none); control: ids never offered to a "
          "grammar (stop, chat and thinking markers).")
      .def_prop_ro("size", [](const LlmTokenTable& t) { return t.text->size(); })
      .def(
          "token_bytes",
          [](const LlmTokenTable& t, int id) {
            if (id < 0 || size_t(id) >= t.text->size()) return nb::bytes("", 0);
            const std::string& b = (*t.text)[size_t(id)];
            return nb::bytes(b.data(), b.size());
          },
          "id"_a, "The bytes token id stands for (empty for a control token).");
  nb::class_<rcdl::llm::GrammarConstraint>(m, "LlmGrammar",
                                           "A GBNF grammar (llama.cpp's format) over a token table: "
                                           "constrains a sampler, one generation each.")
      .def(
          "__init__",
          [](rcdl::llm::GrammarConstraint* self, const std::string& gbnf, const LlmTokenTable& table,
             const std::string& root) {
            rcdl::llm::Grammar g = [&] {
              try {
                return rcdl::llm::Grammar(gbnf, root);
              } catch (const std::runtime_error& e) {
                throw std::invalid_argument(e.what());  // (a bad grammar is the caller's)
              }
            }();
            new (self) rcdl::llm::GrammarConstraint(std::move(g), table.text);
          },
          "gbnf"_a, "table"_a, "root"_a = "root")
      .def("can_end", &rcdl::llm::GrammarConstraint::can_end, "Is what was accepted a whole match?")
      .def("allows", &rcdl::llm::GrammarConstraint::allows, "id"_a, "May token id come next?")
      .def("accept", &rcdl::llm::GrammarConstraint::accept, "id"_a, "Commits token id.");
  nb::class_<rcdl::llm::Sampler>(m, "LlmSampler")
      .def(nb::init<const rcdl::llm::SamplingParams&>(), "params"_a)
      .def(
          "__init__",
          [](rcdl::llm::Sampler* self, const rcdl::llm::SamplingParams& p, rcdl::llm::GrammarConstraint* grammar) {
            rcdl::llm::SamplingParams q = p;
            q.constraint = grammar;
            new (self) rcdl::llm::Sampler(q);
          },
          "params"_a, "grammar"_a.none(), nb::keep_alive<1, 3>(),
          "A sampler whose tokens a grammar constrains (None: unconstrained). The grammar advances "
          "with every token the sampler picks; when it allows nothing more, picking returns -1.")
      .def("record", &rcdl::llm::Sampler::record, "id"_a, "A token generated outside the sampler (penalty window).")
      .def(
          "pick",
          [](rcdl::llm::Sampler& s, nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits) {
            const float* l = logits.data();
            const int n = static_cast<int>(logits.shape(0));
            int id;
            {
              nb::gil_scoped_release nogil;
              id = s.pick([l](int i) { return l[i]; }, n);
            }
            if (id >= 0) s.record(id);
            return id;
          },
          "logits"_a, "Picks a token from these logits (and records it); -1 when a grammar allows nothing more.");
  m.def(
      "llm_logprobs",
      [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits, int id, int top_n) {
        rcdl::llm::TokenLogprobs r;
        {
          nb::gil_scoped_release nogil;
          r = rcdl::llm::logprobs(logits.data(), static_cast<int>(logits.shape(0)), id, top_n);
        }
        return nb::make_tuple(r.logprob, r.top);
      },
      "logits"_a, "id"_a, "top_n"_a = 0,
      "log p(id) under these logits and the top_n most likely (id, logprob), most likely first.");
}

#pragma once

#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace rcdl {

class Engine;  // backend/engine.h — referenced by ref, not owned.

// ===========================================================================
// Video object tracking (EdgeTAM): click an object once, follow its mask
// ===========================================================================
//
// EdgeTAM (SAM 2's video tracking at about 14M parameters) takes a click or
// a box on one frame and gives the object's mask on that frame and every
// later one. What carries it from frame to frame is a memory: each frame it
// has segmented is encoded into 512 tokens, and the next frame's features
// attend to the prompted frame's memory, the six latest frames' and the
// object pointers of the fifteen latest, before the mask decoder runs.
//
// Here that is five fixed-shape models (scripts/edgetam_export.py) and the
// memory, which this class keeps:
//
//   encoder           the frame, stretched to 1024 x 1024, once a frame
//   memory attention  the frame's features against the memory (7 slots of
//                     512 tokens, 16 pointers of 4; absent ones masked)
//   decoder P2 / P3   the mask: four candidates, their IoU estimates, their
//                     object pointers, whether the object is there at all
//   memory encoder    the frame and its mask into the frame's memory
//
// The prompted frame's features skip the memory attention (EdgeTAM adds its
// "no memory" embedding instead). A click chooses the best of the decoder's
// three multi-mask candidates; a box takes its single mask unless that one is
// unstable (SAM 2's rule); a tracked frame, as a click. Only one frame is
// prompted: start() again to begin anew.

/// A tracked object's mask in SOURCE pixels, row-major width * height bytes, 0
/// or 1, and what the decoder thought of it.
struct TrackedMask {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> data;
  float iou = 0.0f;           ///< the decoder's IoU estimate of the chosen mask
  float object_score = 0.0f;  ///< > 0: the object is in the frame
  bool present() const noexcept { return object_score > 0.0f; }
};

/// Which of the decoder's four masks [4, h, w] (logits) EdgeTAM keeps:
/// with `multimask` (a click, a tracked frame) the best of 1..3 by IoU; else
/// mask 0 when it is stable (the share of pixels over +0.05 among those over
/// -0.05 at least 0.98), the best of 1..3 when not. Pure.
int trackerChooseMask(const float* masks, const float* iou, int h, int w, bool multimask);

/// The frames whose memory frame t (t >= 1, the prompted frame 0) attends to,
/// slot by slot: slot 0 the prompted frame, slot k the frame 7 - k back (-1
/// before frame 1). Pure.
std::vector<int> trackerMemoryFrames(int t);

/// The frames whose object pointers frame t attends to, in order: the
/// prompted frame's, then frames t - 1 .. t - 15 from frame 1 on. Pure.
std::vector<int> trackerPointerFrames(int t);

/// Engine-bound tracker over the five builds. The caller stretches each frame
/// onto the encoder's input (1024 x 1024 RGB) and runs it; start() and
/// track() run the rest.
class VideoObjectTracker {
 public:
  VideoObjectTracker(Engine& encoder, Engine& memory_attention, Engine& decoder_p2, Engine& decoder_p3,
                     Engine& memory_encoder);

  /// The frame the encoder last ran is the prompted one: a click at (x, y)
  /// in source pixels of a src_w x src_h frame. Forgets any earlier track.
  TrackedMask startClick(int src_w, int src_h, float x, float y);
  /// ... or a box (x1, y1, x2, y2).
  TrackedMask startBox(int src_w, int src_h, float x1, float y1, float x2, float y2);
  /// The object in the next frame (the encoder having run on it).
  TrackedMask track(int src_w, int src_h);

  int frameIndex() const noexcept { return t_; }  ///< frames since the prompt (0 on it)
  bool started() const noexcept { return t_ >= 0; }

 private:
  struct Frame {
    int t;
    std::vector<float> memory;  // [512, 64]
    std::vector<float> ptr;     // [256]
  };
  TrackedMask prompted(int src_w, int src_h, const float* coords, const float* labels, int points, bool box);
  void readFeatures();
  TrackedMask finish(int src_w, int src_h, bool binarize);
  void runDecoder(Engine& dec, const float* image_embed, const float* coords, const float* labels, float no_mem);
  void encodeMemory(const std::vector<float>& low, bool binarize, Frame& f);

  Engine& enc_;
  Engine& attn_;
  Engine& dec2_;
  Engine& dec3_;
  Engine& menc_;
  int t_ = -1;
  Frame cond_;
  std::deque<Frame> recent_;  // the latest frames, oldest first (pointers: 15; memories: 6)
  std::vector<float> vision_, hr0_, hr1_, pix_, memory_, mask_, stage_, scratch_, high_;
  std::vector<float> masks_, iou_, ptrs_;
  float score_ = 0.0f;
  int chosen_ = 0, ptr_index_ = 0;
  // decoder input indices by name
  struct DecIo {
    int embed = -1, hr0 = -1, hr1 = -1, coords = -1, labels = -1, no_mem = -1;
    int masks = -1, iou = -1, ptr = -1, score = -1;
  } d2_, d3_;
  int a_vision_ = -1, a_memory_ = -1, a_mask_ = -1, m_vision_ = -1, m_mask_ = -1;
  int e_vision_ = -1, e_hr0_ = -1, e_hr1_ = -1;
};

}  // namespace rcdl

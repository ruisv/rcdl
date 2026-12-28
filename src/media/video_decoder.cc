#ifndef MODULE_TAG
#define MODULE_TAG "rcdl_media"  // names this file in MPP's logs; see mpp_common.cc
#endif

#include "rcdl/media/video_codec.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "rcdl/core/dma_buf.h"
#include "rcdl/core/status.h"
#include "rcdl/media/jpeg_codec.h"

#include "../core/rga_gate.h"
#include "../core/soc.h"
#include "frame_copies.h"
#include "mpp_common.h"
#include "soft_decoder.h"
#include "stream_start.h"

namespace rcdl {

// ===========================================================================
// Codec naming — free of MPP, so it also works in a build without the VPU.
// ===========================================================================

const char* codecName(VideoCodec c) noexcept {
  switch (c) {
    case VideoCodec::H264: return "H264";
    case VideoCodec::H265: return "H265";
    case VideoCodec::VP8: return "VP8";
    case VideoCodec::VP9: return "VP9";
    case VideoCodec::AV1: return "AV1";
    case VideoCodec::MJPEG: return "MJPEG";
  }
  return "unknown";
}

bool codecFromExtension(const std::string& path, VideoCodec* out) noexcept {
  if (out == nullptr) return false;
  // Only look at the last path component, so a dot in a directory name
  // ("~/clips.raw/stream") cannot be mistaken for an extension.
  const std::size_t slash = path.find_last_of('/');
  const std::size_t start = (slash == std::string::npos) ? 0 : slash + 1;
  const std::size_t dot = path.find_last_of('.');
  if (dot == std::string::npos || dot < start || dot + 1 >= path.size()) return false;

  std::string ext = path.substr(dot + 1);
  for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

  // Elementary-stream extensions only. A container (.mp4, .mkv, .ts) says
  // nothing about which codec is inside it, so those deliberately return false
  // rather than guessing H.264 and failing at the first access unit.
  if (ext == "h264" || ext == "264" || ext == "avc") { *out = VideoCodec::H264; return true; }
  if (ext == "h265" || ext == "265" || ext == "hevc") { *out = VideoCodec::H265; return true; }
  if (ext == "vp8") { *out = VideoCodec::VP8; return true; }
  if (ext == "vp9") { *out = VideoCodec::VP9; return true; }
  if (ext == "av1" || ext == "obu") { *out = VideoCodec::AV1; return true; }
  if (ext == "mjpeg" || ext == "mjpg") { *out = VideoCodec::MJPEG; return true; }
  return false;
}

#if RCDL_HAVE_MPP

namespace {

using Clock = std::chrono::steady_clock;

// MppPollType caps a timeout at 8000 ms; anything larger is rejected as an
// invalid poll value, so clamp rather than let the control fail.
constexpr int kMaxPollMs = 8000;

// Only used when MPP's own input/output timeouts turn out to be no-ops (older
// runtimes ignore them in the simple decode_put_packet / decode_get_frame API).
// Without a pause here a back-pressured feed() or an empty drain would spin a
// core at 100% for the whole timeout window.
constexpr int kPollSleepUs = 200;

constexpr int kDecodeWaitMs = 40;   // decode(): wait for one ready frame
constexpr int kFlushWaitMs = 300;   // flush(): drain the reorder tail
constexpr int kEosFeedWaitMs = 500; // feedEndOfStream(): the marker must land

// Fallback when MPP does not say how many slots are in use.
// Enough for an H.264 level-4 DPB plus reorder.
constexpr int kDefaultSlots = 8;
constexpr int kMinSlots = 4;
constexpr int kMaxSlots = 64;
// See growPool(): how long no picture must have come while MPP had no free buffer. Longer than
// a big picture takes to decode on a busy board; once the pool has grown and still nothing
// came, a short while will do. Longer again when that is no proof: a buffer or two is left, or
// the caller holds more than it said it would and may let go.
constexpr auto kStarvedAfter = std::chrono::milliseconds(100);
constexpr auto kStarvedAgain = std::chrono::milliseconds(25);
constexpr auto kStarvedPerhaps = std::chrono::milliseconds(200);
constexpr int kStarvedPollMs = 5;
// See shortOfBuffers(): a wait of feed()'s that says something, how many of them, among how many pictures.
constexpr int kLongFeedMs = 5;
constexpr int kShortTimes = 3;
constexpr std::uint64_t kShortWithin = 64;
constexpr int kGrowBy = 2;
// How many more it gets at most for waits that were not in vain: more make nothing faster.
constexpr int kMostForWaits = 4;
// And how many such waits are looked into: each costs up to three questions to MPP, and a stream
// that never needs a buffer would have them asked as long as it runs. A few more every so many
// pictures: a camera's stream may turn to B-pictures later.
constexpr int kMostLooks = 64;
constexpr int kLooksAgain = 8;
constexpr std::uint64_t kLooksEvery = 512;
// The most an intact stream can ask for: 16 pictures for reference and reordering (H.264 keeps both
// in one store), the current one and two more in the hardware's queue, four at the deinterlacer,
// and three that MPP wants to see free before it goes on with that. For speed no more are added.
constexpr int kIntactMost = 26;
// And the most that any stream can, however damaged: each decoded picture takes one of MPP's slots,
// 35 for H.264 and 25 for the others; the deinterlacer keeps two outputs beside them, and wants three
// free. (MPP has it ready for every stream, so it counts for a progressive one too.) A damaged H.264
// stream was seen to need 26. Only one that would stand still for ever gets there.
constexpr int kMostH264 = 35 + 2 + 3;
constexpr int kMostOthers = 25 + 2 + 3;
constexpr auto kStuckAfter = std::chrono::seconds(2);
// See silence(): so long without a job done, and the VPU is not only kept busy by another program.
constexpr auto kLastWait = std::chrono::seconds(5);
// And after a deinterlaced picture that bears the mark of the end: MPP puts out the other picture of
// that frame and the mark without a picture in one go, without waiting for the hardware in between.
constexpr auto kAfterMark = std::chrono::milliseconds(500);
constexpr auto kLookEvery = std::chrono::milliseconds(100);
constexpr auto kAskedLately = std::chrono::milliseconds(500);
constexpr auto kIdleBeforeFree = std::chrono::milliseconds(5);  // see releaseRetired()

// Buffer types tried, in order, for the external frame group. All four end up
// importing a plain dma-buf fd; which one the runtime accepts depends on how
// librockchip_mpp was built and on what the kernel exposes:
//   DMA_HEAP  — /dev/dma_heap/*, the native path on a 5.10+ kernel and what
//               rcdl::DmaBuf allocates from, so it is the first choice.
//   ION       — the legacy Android-style allocator, still present on some images
//   DRM       — imports through the DRM PRIME ioctls
//   EXT_DMA   — the generic "external dma_buf fd" importer; documented as such
//               in mpp_buffer.h and the last thing worth trying before giving
//               up on the external group entirely.
constexpr MppBufferType kBufferTypes[] = {
    MPP_BUFFER_TYPE_DMA_HEAP,
    MPP_BUFFER_TYPE_ION,
    MPP_BUFFER_TYPE_DRM,
    MPP_BUFFER_TYPE_EXT_DMA,
};

// One generation of frame buffers: the group MPP draws slots from, plus the
// dma-bufs behind it when we allocated them ourselves.
struct FramePool {
  MppBufferGroup group = nullptr;
  std::vector<DmaBuf> slots;  ///< empty for an MPP-internal group
  std::size_t slot_bytes = 0;
  int count = 0;
  bool external = false;
  MppBufferType type = MPP_BUFFER_TYPE_DMA_HEAP;
  DmaBuf::Heap heap = DmaBuf::Heap::System;  ///< where the slots came from
  std::optional<Clock::time_point> idle;     ///< retired: since when no buffer has been in use
};

const char* chipName() noexcept {
  const detail::Soc chip = detail::soc();
  return chip == detail::Soc::Rk3588 ? "the RK3588" : chip == detail::Soc::Rk3576 ? "the RK3576" : "this chip";
}

}  // namespace

// ===========================================================================
// VideoDecoder::Impl
// ===========================================================================
//
// BUFFER OWNERSHIP (the rule the rest of this file is written against):
//
//   The Impl owns every frame buffer. `pool_->slots` holds the DmaBufs, and
//   `pool_->group` is the MppBufferGroup MPP hands slots out of. A decoded
//   VideoFrame holds only an MppFrame, i.e. a REFERENCE into that group; its
//   destructor returns the reference, never memory.
//
//   Consequences, in order of how likely they are to bite:
//     1. A VideoFrame must be released before the VideoDecoder that produced
//        it. Outliving the decoder means mpp_frame_deinit() on a group that no
//        longer exists.
//     2. ~Impl calls mpp_destroy() FIRST — that stops the decode threads and
//        drops every reference MPP itself still holds — and only then puts the
//        groups and frees the dma-bufs.
//     3. A mid-stream resolution change cannot free the old buffers, because
//        the caller may still be holding frames from them. The old pool is
//        moved to `retired_` and released as soon as none of its buffers is
//        with the caller or with MPP (releaseRetired), at the latest in ~Impl.
//
// THREADING: `mu_` guards only the small shared state (resolution, eos flags,
// frame counter, which pool is current). It is never held across a call into
// MPP — decode_put_packet and decode_get_frame both block, and MPP has its own
// locking, so holding ours across them would serialise the feeder against the
// drainer for no reason.
// MJPEG: MPP decodes JPEG only through its task path, one whole image a packet with the output
// buffer handed in (JpegDecoder); fed to its stream parser like H.264, a JPEG never comes out as
// a picture. So a byte stream of JPEG images (a .mjpeg file, a camera's or a topic's images in
// any chunks) is cut into whole images here, and each goes through a JpegDecoder.
struct MjpegStream {
  JpegDecoder jpeg;
  std::vector<std::uint8_t> buf;  // what has come of the next image
  std::uint64_t buf_pts = 0;      // the pts fed with the image's first bytes
  std::deque<VideoFrame> ready;
  bool eos = false;
  std::uint64_t frames = 0;
  std::atomic<std::uint64_t> dropped{0};
  int width = 0, height = 0, hor_stride = 0, ver_stride = 0;

  explicit MjpegStream(PixelFormat format) : jpeg(format) {}

  // The end of the image buf starts with (just past its EOI marker), or 0 while it is not all
  // there. The segments are walked by their lengths up to the scan, so an EXIF thumbnail's own
  // markers inside an APP segment are not taken for the image's.
  std::size_t imageEnd() const {
    const std::size_t n = buf.size();
    if (n < 4) return 0;
    std::size_t p = 2;  // past SOI
    for (;;) {
      while (p < n && buf[p] != 0xFF) ++p;  // (stray bytes between segments)
      while (p + 1 < n && buf[p + 1] == 0xFF) ++p;  // fill bytes
      if (p + 1 >= n) return 0;
      const std::uint8_t m = buf[p + 1];
      if (m == 0xD9) return p + 2;  // EOI
      if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) {  // markers without a length
        p += 2;
        continue;
      }
      if (p + 4 > n) return 0;
      const std::size_t len = (std::size_t(buf[p + 2]) << 8) | buf[p + 3];
      p += 2 + len;
      if (m != 0xDA) continue;
      // Entropy-coded data: it ends at the first 0xFF that is neither stuffing (0xFF00) nor a
      // restart marker.
      for (; p + 1 < n; ++p) {
        if (buf[p] != 0xFF) continue;
        const std::uint8_t q = buf[p + 1];
        if (q == 0x00 || (q >= 0xD0 && q <= 0xD7) || q == 0xFF) continue;
        break;
      }
      if (p + 1 >= n) return 0;
    }
  }

  void decodeOne(std::size_t size) {
    VideoFrame f;
    if (jpeg.decode(buf.data(), size, f, buf_pts)) {
      const ImageView& v = f.view();
      width = v.width;
      height = v.height;
      hor_stride = v.effWStride();
      ver_stride = v.effHStride();
      ++frames;
      ready.push_back(std::move(f));
    } else {
      ++dropped;  // (an image the VPU refuses is skipped, as a decoder skips a broken picture)
    }
  }

  void feed(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us) {
    if (buf.empty()) buf_pts = pts_us;
    buf.insert(buf.end(), data, data + size);
    for (;;) {
      // An image starts with SOI: what comes before one is not an image.
      std::size_t start = 0;
      while (start + 1 < buf.size() && !(buf[start] == 0xFF && buf[start + 1] == 0xD8)) ++start;
      if (start > 0) {
        // (what is left of an earlier chunk is at most a 0xFF, so this one has the SOI)
        buf_pts = pts_us;
        buf.erase(buf.begin(), buf.begin() + std::ptrdiff_t(start));
      }
      if (buf.size() == 1 && buf.front() != 0xFF) buf.clear();
      const std::size_t end = imageEnd();
      if (end == 0) break;
      decodeOne(end);
      buf.erase(buf.begin(), buf.begin() + std::ptrdiff_t(end));
      buf_pts = pts_us;
    }
  }

  void endOfStream() {
    // (what is left without its EOI is still offered: a file cut short at its very end)
    if (buf.size() > 4 && buf[0] == 0xFF && buf[1] == 0xD8) decodeOne(buf.size());
    buf.clear();
    eos = true;
  }

  bool receive(VideoFrame& out) {
    if (ready.empty()) return false;
    out = std::move(ready.front());
    ready.pop_front();
    return true;
  }

  void reset() {
    buf.clear();
    ready.clear();
    eos = false;
  }
};

struct VideoDecoder::Impl {
  VideoDecConfig cfg;
  MppCtx ctx = nullptr;
  MppApi* mpi = nullptr;

  std::unique_ptr<FramePool> pool_;
  std::mutex group_mu_;                      // the thread that feeds looks at the group, the other one replaces it
  MppBufferGroup external_group_ = nullptr;  // (group_mu_) pool_'s, if it is ours
  std::vector<std::unique_ptr<FramePool>> retired_;
  std::optional<MppBufferType> external_type_;  // the one that worked last
  std::shared_ptr<detail::FrameCopies> copies_ = std::make_shared<detail::FrameCopies>();
  std::atomic<bool> refused_{false};              // MPP would take no input the last time
  std::atomic<bool> short_{false};                // and had no free buffer after a wait for it
  std::atomic<std::uint32_t> none_at_{0};         // see picturesReady()
  std::atomic<std::uint32_t> taken_{0};
  std::atomic<bool> recount_{false};
  detail::KeyPictureSearch key_search_;           // (used by the thread that feeds)
  std::atomic<bool> key_fed_{false};              // the stream has had a picture to give
  std::optional<Clock::time_point> waiting_;      // since when it has waited for the caller's frames
  std::atomic<Clock::time_point> asked_{Clock::time_point{}};  // and when the caller last waited, here or in feed()
  bool said_ = false;                             // and that was reported
  struct Silence {                                // see silence()
    std::optional<Clock::time_point> since;
    Clock::time_point looked{};
    std::uint32_t jobs = 0;
  };
  Silence silent_;                                // see endedInSilence()
  bool marked_ = false;                           // a deinterlaced picture bore the mark of the end,
  std::optional<Clock::time_point> marked_quiet_; // and nothing has come since
  std::uint32_t jobs_before_ = 0;                 // jobsDone() when the stream began
  std::atomic<bool> eos_asked_{false};            // the end is to be fed, or was
  int short_times_ = 0;                           // pictures that came out of such a wait,
  std::uint64_t short_since_ = 0;                 // since this one
  std::atomic<int> slots_{0};                     // pool_->count, for the thread that feeds,
  std::atomic<int> first_slots_{0};               // and what it was at first
  std::atomic<int> kept_{0};                      // how many pictures the stream may keep, if it says so
  std::atomic<int> most_kept_{0};                 // and how many one of its kind and size can keep
  std::atomic<std::uint32_t> sizes_{0};           // how often MPP has told a size since the stream began
  std::atomic<int> looks_{kMostLooks};            // see kMostLooks
  std::atomic<int> interlaced_{-1};               // was there such a picture? -1: there was none at all
  std::atomic<bool> for_speed_{true};             // see growForSpeed()
  int owed_ = 0;                                  // buffers still to be added, see payOne()
  bool owed_for_speed_ = false;                   // and the stream can go on without them
  Silence starved_;                               // since when it has had no free buffer and given no picture
  bool grown_ = false;                            // and the pool has grown since the last picture

  mutable std::mutex mu_;
  int width = 0;
  int height = 0;
  int hor_stride = 0;
  int ver_stride = 0;
  bool info_ready = false;
  DmaBuf::Heap pool_heap = DmaBuf::Heap::System;
  bool external = false;
  bool eos_fed = false;
  bool eos_seen = false;
  std::uint64_t frames = 0;
  std::uint64_t frames_before_ = 0;       // `frames` at the last reset()
  std::atomic<std::uint64_t> dropped{0};  // pictures not handed out because they were marked bad

  // Cached MPP timeout settings. The feeder only touches the input pair and the
  // drainer only the output pair, so these need no lock. `*_ctl_ok` goes false
  // once a runtime rejects the command, after which the deadline loops below
  // carry the timeout on their own.
  int in_timeout_ms = -999;  // -999 = "never set"
  int out_timeout_ms = -999;
  bool in_ctl_ok = true;
  bool out_ctl_ok = true;

  std::mutex tail_mu_;                // feed() against reset()
  // feed() against reset(): a chunk belongs to the stream before a reset that began while feed() had it.
  // Resets at work, and all that began; chunks on their way into MPP, and all that arrived. feed() keeps
  // back while a reset is at work, also because it holds tail_mu_ while it waits for room and takes it
  // again at once, so that reset() would hardly ever get it.
  std::atomic<int> resetting_{0};
  std::atomic<unsigned> resets_{0};
  std::atomic<int> putting_{0};
  std::atomic<unsigned> puts_{0};
  std::vector<std::uint8_t> tail_;    // bytes held back for the next chunk, see startCodeTail()
  std::vector<std::uint8_t> joined_;  // (kept for its storage)
  std::uint64_t tail_pts_ = 0;

  // What the VPU cannot decode (VideoDecConfig::software_fallback). Set by the thread that feeds, at
  // the first key picture, and then for good.
  std::unique_ptr<detail::SoftDecoder> soft_owner_;
  std::atomic<detail::SoftDecoder*> soft{nullptr};
  std::string turned_;                 // (mu_) why the stream cannot go on, once its pictures are out
  std::atomic<bool> turning_{false};

  std::unique_ptr<MjpegStream> mjpeg;  // MJPEG goes this way, not through the MPP context below

  explicit Impl(const VideoDecConfig& c) : cfg(c) {
    if (cfg.codec == VideoCodec::MJPEG) {
      mjpeg = std::make_unique<MjpegStream>(cfg.format);
      return;
    }
    const MppCodingType coding = mpp::codingType(cfg.codec);
    // (MPP's own check lets VP8 pass on the RK3576, which has no decoder for it)
    const bool lacks = cfg.codec == VideoCodec::VP8 && detail::soc() == detail::Soc::Rk3576;
    if (lacks && softwareAllowed()) return;  // (no MPP context then: feed() makes the software decoder)
    if (lacks || mpp_check_support_format(MPP_CTX_DEC, coding) != MPP_OK) {
      throw Error(-1, std::string("VideoDecoder: ") + chipName() + "'s VPU does not decode " + codecName(cfg.codec));
    }
    mpp::check(mpp::createContext(&ctx, &mpi), "mpp_create");
    // From here on the context exists; a throw would leak it (a constructor
    // that throws never runs ~Impl), so everything else goes through a catch.
    try {
      // MPP_DEC_SET_PARSER_SPLIT_MODE is annotated "Need to setup before init"
      // in rk_mpi_cmd.h: the parser is instantiated by mpp_init(), and whether
      // it owns a frame spliter is decided there. With split on, feed() may be
      // handed arbitrary chunks of an elementary stream; with it off every
      // feed() must be exactly one access unit.
      RK_U32 split = cfg.split_parse ? 1u : 0u;
      mpp::check(mpi->control(ctx, MPP_DEC_SET_PARSER_SPLIT_MODE, &split),
                 "MPP_DEC_SET_PARSER_SPLIT_MODE");

      mpp::checkInit(mpp::initContext(ctx, MPP_CTX_DEC, coding), "mpp_init");

      // Newer MPP prefers the MppDecCfg object over the legacy per-command
      // controls and treats it as authoritative, so restate split_parse there.
      // Best-effort on purpose: a runtime that does not know the key name is
      // exactly the runtime whose legacy control above already did the job, and
      // failing the whole decoder over a duplicated setting would be absurd.
      applyDecCfg();

      if (cfg.immediate_out) {
        // Each picture as soon as the hardware is done with it: decoding order,
        // not display order, once a stream has B-pictures.
        RK_U32 immediate = 1;
        mpp::check(mpi->control(ctx, MPP_DEC_SET_IMMEDIATE_OUT, &immediate),
                   "MPP_DEC_SET_IMMEDIATE_OUT");
      }

      if (cfg.format != PixelFormat::NV12) {
        // NV12 is what the VPU writes natively; anything else costs a pass
        // through MPP's format converter. Only ask when it is actually needed.
        MppFrameFormat fmt = mpp::frameFormat(cfg.format);
        mpp::check(mpi->control(ctx, MPP_DEC_SET_OUTPUT_FORMAT, &fmt),
                   "MPP_DEC_SET_OUTPUT_FORMAT");
      }

      // Start non-blocking on both ports; feed()/receive() raise the timeout to
      // whatever the caller asked for.
      setInputTimeout(0);
      setOutputTimeout(0);
    } catch (...) {
      mpp_destroy(ctx);
      ctx = nullptr;
      mpi = nullptr;
      throw;
    }
  }

  ~Impl() {
    // Step 2 of the ownership rule: tear the context down before the memory it
    // was decoding into.
    if (ctx != nullptr) {
      // A decoder closed half way through a stream (a node shut down, a file abandoned) has
      // pictures decoded and not fetched, and one perhaps still decoding: destroyed as it is,
      // MPP's slot bookkeeping asserted now and then. So what it has ready is taken and let go,
      // and reset() waits for its threads to drop the rest, before it is destroyed.
      if (mpi != nullptr) {
        RK_S64 poll = MPP_POLL_NON_BLOCK;  // (the control takes an RK_S64)
        mpi->control(ctx, MPP_SET_OUTPUT_TIMEOUT, &poll);
        for (int i = 0; i < 64; ++i) {
          MppFrame f = nullptr;
          if (mpi->decode_get_frame(ctx, &f) != MPP_OK || f == nullptr) break;
          mpp_frame_deinit(&f);
        }
        mpi->reset(ctx);
      }
      mpp_destroy(ctx);
      ctx = nullptr;
      mpi = nullptr;
    }
    releasePool(pool_.get());
    for (auto& p : retired_) releasePool(p.get());
  }

  // Frees the pools of earlier picture sizes that nobody has a buffer of any more. A stream may
  // change its size with every picture (VP9 with spatial layers, some video calls), so they must
  // not wait for the end. Called by the thread that receives, which also makes the pools.
  // The last buffer counts as unused a moment before MPP's thread is done with the group, so a
  // pool goes only when it was idle some time ago already. (MPP's own pools do not say how many
  // buffers they have; they stay.)
  void releaseRetired() {
    const auto now = Clock::now();
    for (auto it = retired_.begin(); it != retired_.end();) {
      FramePool* p = it->get();
      const bool idle = p->external && p->group != nullptr && mpp_buffer_group_unused(p->group) >= p->count;
      if (!idle) p->idle.reset();
      if (idle && !p->idle) p->idle = now;
      if (idle && now - *p->idle >= kIdleBeforeFree) {
        releasePool(p);
        it = retired_.erase(it);
      } else {
        ++it;
      }
    }
  }

  static void releasePool(FramePool* p) noexcept {
    if (p == nullptr) return;
    const detail::RgaPause pause;  // RGA reads decoded frames in place
    if (p->group != nullptr) {
      mpp_buffer_group_put(p->group);
      p->group = nullptr;
    }
    p->slots.clear();  // closes our dma-buf fds; MPP dup'd its own on commit
  }

  // -------------------------------------------------------------------------
  // Configuration helpers
  // -------------------------------------------------------------------------

  void applyDecCfg() noexcept {
    MppDecCfg dec_cfg = nullptr;
    if (mpp_dec_cfg_init(&dec_cfg) != MPP_OK || dec_cfg == nullptr) return;
    // Read the decoder's current config first: MPP_DEC_SET_CFG applies every
    // field of the object, so writing one built from scratch would stamp zeroed
    // defaults over settings the runtime chose for this codec.
    if (mpi->control(ctx, MPP_DEC_GET_CFG, dec_cfg) == MPP_OK) {
      mpp_dec_cfg_set_u32(dec_cfg, "base:split_parse", cfg.split_parse ? 1u : 0u);
      mpp_dec_cfg_set_u32(dec_cfg, "base:fast_out", cfg.immediate_out ? 1u : 0u);
      // MPP's own default is on for every codec. (An MPP that does not know the key ignores it.)
      if (cfg.codec == VideoCodec::H264 || cfg.codec == VideoCodec::H265)
        mpp_dec_cfg_set_u32(dec_cfg, "base:enable_fast_play",
                            cfg.fast_first_frame.value_or(cfg.codec == VideoCodec::H264) ? 1u : 0u);
      mpi->control(ctx, MPP_DEC_SET_CFG, dec_cfg);
    }
    mpp_dec_cfg_deinit(dec_cfg);
  }

  // MPP_SET_INPUT_TIMEOUT / MPP_SET_OUTPUT_TIMEOUT take an RK_S64 holding an
  // MppPollType: 0 = non-blocking, negative = block forever, positive = ms
  // (capped at 8000). Blocking inside MPP is far better than polling from here
  // — it parks the thread on the runtime's own condition variable instead of
  // burning a core — so this is the primary waiting mechanism and the sleep
  // loops in feed()/recv() are only the fallback.
  void setInputTimeout(int ms) noexcept {
    if (!in_ctl_ok || ms == in_timeout_ms) return;
    RK_S64 v = std::min(ms, kMaxPollMs);
    if (mpi->control(ctx, MPP_SET_INPUT_TIMEOUT, &v) != MPP_OK) {
      in_ctl_ok = false;
      return;
    }
    in_timeout_ms = ms;
  }

  void setOutputTimeout(int ms) noexcept {
    if (!out_ctl_ok || ms == out_timeout_ms) return;
    RK_S64 v = std::min(ms, kMaxPollMs);
    if (mpi->control(ctx, MPP_SET_OUTPUT_TIMEOUT, &v) != MPP_OK) {
      out_ctl_ok = false;
      return;
    }
    out_timeout_ms = ms;
  }

  // -------------------------------------------------------------------------
  // Feed side
  // -------------------------------------------------------------------------

  // MPP's H.265 splitter loses a whole picture when a chunk ends inside the start code of the
  // next one or in the two bytes behind it (seen with MPP 1.1.0). So a chunk that ends like that
  // keeps those bytes, six at most, for the front of the next one. Nothing waits for them: a
  // picture is only known to be complete once the bytes behind them have come.
  //
  // How many bytes at the end of `p` are such a beginning; 0 for none.
  static std::size_t startCodeTail(const std::uint8_t* p, std::size_t n) noexcept {
    for (std::size_t k = std::min<std::size_t>(n, 6); k > 0; --k) {
      const std::uint8_t* t = p + n - k;
      std::size_t z = 0;
      while (z < k && t[z] == 0) ++z;
      if (z == k && z <= 3) return k;                                    // zeros only, so far
      if ((z == 2 || z == 3) && z < k && t[z] == 1 && k <= z + 3) return k;  // 00 00 01 and up to 2 more
    }
    return 0;
  }

  // For the thread that feeds: gives a reset at work the time to end.
  void waitForReset(int timeout_ms) const {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (resetting_.load() > 0 && Clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::microseconds(kPollSleepUs));
  }

  // Discards all that MPP has, with what a feed() at work puts in meanwhile.
  void discard() {
    const unsigned puts = puts_.load();
    mpp::check(mpi->reset(ctx), "MppApi::reset");
    // (A put that waited for room has it now. Later ones see that a reset is at work.)
    while (putting_.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(kPollSleepUs));
    if (puts_.load() != puts) mpp::check(mpi->reset(ctx), "MppApi::reset");
  }

  // One chunk of the caller's. False: nothing was taken, and the same chunk may come again.
  bool feedChunk(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us, int timeout_ms) {
    const unsigned resets = resets_.load();
    if (resetting_.load() > 0) {
      waitForReset(timeout_ms);
      return false;
    }
    if (cfg.codec == VideoCodec::VP8 || cfg.codec == VideoCodec::VP9 || cfg.codec == VideoCodec::AV1) {
      if (soft.load() == nullptr && !turning_) chooseDecoder(data, size);
      if (soft.load() == nullptr && !turning_) refuseFormat(data, size);
      if (detail::SoftDecoder* s = soft.load()) return s->feed(data, size, pts_us, timeout_ms);
      if (turning_) {  // receive() says why, after the last picture
        feedEos();
        std::this_thread::sleep_for(std::chrono::milliseconds(timeout_ms));
        return false;
      }
      if (ctx == nullptr) return true;  // no key picture yet, so nothing that could be decoded
    }
    if (!key_fed_) {
      std::lock_guard<std::mutex> lock(mu_);  // (reset() clears under it what an old chunk has set here)
      if (resets_.load() != resets) return false;
      lookAtStart(data, size);
    }
    if (!cfg.split_parse || cfg.codec != VideoCodec::H265)
      return putPacket(data, size, pts_us, /*eos=*/false, timeout_ms, resets);
    std::lock_guard<std::mutex> lock(tail_mu_);
    if (!tail_.empty()) {
      joined_.assign(tail_.begin(), tail_.end());
      joined_.insert(joined_.end(), data, data + size);
      data = joined_.data();
      size = joined_.size();
    }
    const std::size_t now = size - startCodeTail(data, size);
    // The bytes kept are the next picture's first ones, so they go with the next chunk's time.
    if (now > 0 && !putPacket(data, now, pts_us, /*eos=*/false, timeout_ms, resets)) return false;
    tail_.assign(data + now, data + size);
    tail_pts_ = pts_us;
    return true;
  }

  // Queue one chunk of bitstream. Returns false for back-pressure, and when a reset began after
  // `resets` was read: then the chunk is not taken.
  bool putPacket(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us,
                 bool eos, int timeout_ms, unsigned resets) {
    // A dummy byte for the end-of-stream marker: the packet carries no payload
    // (length 0) but mpp_packet_init wants a non-null base address, and the
    // packet is deinit'd before this frame exits, so a local is fine.
    std::uint8_t eos_byte = 0;
    void* base = eos ? static_cast<void*>(&eos_byte)
                     : const_cast<void*>(static_cast<const void*>(data));
    const std::size_t len = eos ? 0 : size;

    MppPacket pkt = nullptr;
    mpp::check(mpp_packet_init(&pkt, base, len), "mpp_packet_init");
    // decode_put_packet COPIES the bytes into MPP's own stream buffer before it
    // returns, so the caller's memory only has to stay alive for this call —
    // which is what lets feed() take a plain const pointer.
    mpp_packet_set_pos(pkt, base);
    mpp_packet_set_length(pkt, len);
    mpp_packet_set_pts(pkt, static_cast<RK_S64>(pts_us));
    if (eos) mpp_packet_set_eos(pkt);

    const auto began = Clock::now();
    const auto deadline = began + std::chrono::milliseconds(timeout_ms);
    setInputTimeout(timeout_ms);

    bool queued = false;
    MPP_RET ret = MPP_OK;
    for (;;) {
      {
        struct OnItsWay {
          explicit OnItsWay(std::atomic<int>& n) : n(n) { ++n; }
          ~OnItsWay() { --n; }
          std::atomic<int>& n;
        } on_its_way(putting_);
        if (resetting_.load() > 0 || resets_.load() != resets) {
          ret = MPP_ERR_BUFFER_FULL;
          break;
        }
        ret = mpi->decode_put_packet(ctx, pkt);
        if (ret == MPP_OK) {
          ++puts_;
          queued = true;
          break;
        }
      }
      // MPP_ERR_BUFFER_FULL is the decoder saying "my input queue is full" —
      // back-pressure, not a failure. The caller's contract is to drain frames
      // and try again, so it must not surface as an exception.
      // MPP says MPP_NOK when a reset takes away the room it had just seen: not taken either.
      if (ret == MPP_NOK && resets_.load() != resets) ret = MPP_ERR_BUFFER_FULL;
      if (ret != MPP_ERR_BUFFER_FULL) break;
      if (Clock::now() >= deadline) break;
      // Only reached when the runtime ignored MPP_SET_INPUT_TIMEOUT and
      // returned immediately; otherwise the call above already consumed the
      // whole budget and the deadline check exits the loop.
      std::this_thread::sleep_for(std::chrono::microseconds(kPollSleepUs));
    }

    mpp_packet_deinit(&pkt);
    const int most = std::max(first_slots_ + kMostForWaits, slotsWanted());
    if (!queued && ret == MPP_ERR_BUFFER_FULL && timeout_ms >= kLongFeedMs)
      // (One may be at work. A stream that does not say what it keeps may keep all it is allowed to;
      // but with the deinterlacer one or two free buffers look like kept ones.)
      short_ = for_speed_ && keepsMoreThan(1) &&
               slots_ < (kept_ > 0 || interlaced_ > 0 ? most : std::max(most, slotsFor(most_kept_)));
    else if (queued && !short_ && for_speed_ && slots_ < most &&
             Clock::now() - began >= std::chrono::milliseconds(kLongFeedMs) && noFreeBuffer() && looks_ > 0) {
      --looks_;
      // One at work and one for reference: that is every stream. An interlaced H.264 picture may be two
      // jobs, one for each field, so nothing can be told from their number; and with the deinterlacer
      // at work it is faster with more buffers. There the wait alone is enough.
      short_ = keepsMoreThan(2) && ((cfg.codec == VideoCodec::H264 && interlaced_ > 0) || ordersPictures());
    }
    refused_ = !queued;
    if (!queued) asked_ = Clock::now();
    if (!queued && ret != MPP_ERR_BUFFER_FULL) mpp::check(ret, "decode_put_packet");
    return queued;
  }

  // For the thread that feeds: is no buffer free, and does MPP keep more than `n` that hold neither
  // a picture to be fetched nor one of the caller's?
  bool keepsMoreThan(int n) {
    return noFreeBuffer() && copies_.use_count() - 1 < slots_ - n && picturesReady() + copies_.use_count() - 1 < slots_ - n;
  }

  // For the thread that feeds: does a decoded picture wait in MPP for its turn? Then more jobs are
  // done than pictures put out. (A size counts as one put out. A difference of more than 16 is
  // something else: damage.)
  bool ordersPictures() noexcept {
    if ((cfg.codec != VideoCodec::H264 && cfg.codec != VideoCodec::H265) || interlaced_ < 0) return false;
    const auto wait = static_cast<std::int32_t>(jobsDone() + sizes_ - putOut());
    return wait >= 1 && wait <= 16;
  }

  // For the thread that feeds: has our pool no buffer left to go on with? With the deinterlacer at
  // work MPP stops when fewer than three are free.
  bool noFreeBuffer() {
    std::lock_guard<std::mutex> lock(group_mu_);
    return external_group_ != nullptr && mpp_buffer_group_unused(external_group_) < (interlaced_ > 0 ? 3 : 1);
  }

  // At the end of the stream: what was held back is not the start of anything.
  bool putTail(unsigned resets) {
    std::lock_guard<std::mutex> lock(tail_mu_);
    if (tail_.empty()) return true;
    if (!putPacket(tail_.data(), tail_.size(), tail_pts_, /*eos=*/false, kEosFeedWaitMs, resets)) return false;
    tail_.clear();
    return true;
  }

  bool softwareAllowed() const { return cfg.software_fallback && !detail::softDecoderName(cfg.codec).empty(); }

  // At a key picture: is it one that the VPU cannot decode?
  void chooseDecoder(const std::uint8_t* data, std::size_t size) {
    const detail::SoftwareCase c = detail::softwareCase(cfg.codec, detail::soc(), data, size);
    if (!c) return;
    const std::string cannot = "VideoDecoder: this stream is " + c.stream + ", which cannot be decoded on " +
                               chipName() + ": " + c.reason;
    if (key_fed_) return turn(cannot + ". It changed in the middle; a new VideoDecoder can decode it from here on in software");
    if (!softwareAllowed()) {
      throw Error(-1, cannot + (cfg.software_fallback ? ", and this build has no software decoder for it"
                                                      : "; software_fallback, which could, is off"));
    }
    if (cfg.format != PixelFormat::NV12) {
      throw Error(-1, cannot + ". Software can, but gives NV12 only: ask for NV12, or set software_fallback to "
                               "false to do without such streams");
    }
    std::uint64_t first = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      first = frames;
    }
    soft_owner_ = std::make_unique<detail::SoftDecoder>(cfg, first);
    std::fprintf(stderr, "RCDL VideoDecoder: %s is decoded in software (%s): %s\n", c.stream.c_str(),
                 detail::softDecoderName(cfg.codec).c_str(), c.reason.c_str());
    soft = soft_owner_.get();
  }

  // The stream has changed to one this decoder cannot go on with. What the VPU has of it comes out
  // first, then the error.
  void turn(std::string why) {
    std::lock_guard<std::mutex> lock(mu_);
    turned_ = std::move(why);
    turning_ = true;
  }

  // Throws if the stream has turned into one the VPU cannot decode.
  void checkTurned() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!turned_.empty()) throw Error(-1, turned_);
  }

  // At a key picture: MPP drops the pictures of a format it does not take without a word to the
  // caller, or gives wrong ones.
  void refuseFormat(const std::uint8_t* data, std::size_t size) {
    std::string format;
    if (cfg.codec == VideoCodec::VP9) {
      const detail::Vp9Start v = detail::vp9Start(data, size);
      if (v.key) format = v.refused;
    } else if (cfg.codec == VideoCodec::AV1) {
      std::size_t n = 0;
      const std::uint8_t* header = detail::av1SequenceHeader(data, size, &n);
      if (header != nullptr) {
        const detail::Av1Start a = detail::av1Start(header, n);
        if (a.whole) format = a.refused;
      }
    }
    if (format.empty()) return;
    const std::string cannot = std::string("VideoDecoder: this ") + codecName(cfg.codec) + " stream is " + format +
                               ", which cannot be decoded on " + chipName() + "; 4:2:0 with 8 or 10 bit can";
    if (key_fed_) return turn(cannot + ". It changed in the middle");
    throw Error(-1, cannot);
  }

  void lookAtStart(const std::uint8_t* data, std::size_t size) {
    if (kept_ == 0) kept_ = detail::picturesKept(cfg.codec, data, size);
    if (key_search_.found(cfg.codec, data, size)) key_fed_ = true;
  }

  // Where a stream begins with an open group, MPP leaves out the pictures that need earlier ones,
  // with the same mark that a broken picture nothing refers to gets. They come before the second
  // picture that is handed out, and they are no damage.
  bool atStart() {
    std::lock_guard<std::mutex> lock(mu_);
    return frames - frames_before_ <= 1;
  }

  // How long the VPU has done nothing for this decoder, since `s` was started at most. (A job of
  // another program that hangs keeps the unit for seconds: time alone says nothing.)
  Clock::duration silence(Silence& s) {
    const auto now = Clock::now();
    if (!s.since) s.since = now;
    if (now - s.looked >= kLookEvery) {
      s.looked = now;
      const std::uint32_t done = jobsDone();
      if (done != s.jobs) s.since = now;
      s.jobs = done;
    }
    return now - *s.since;
  }

  // Once the end was fed, MPP reports it after the last picture, however long that takes: another
  // program's job that hangs keeps the unit for half a second, and of a stream with B-pictures
  // several must be decoded before the first comes out. Until then flush()'s caller has to wait
  // (`waits`), since it takes "nothing" for the end. Some streams never get there. So a while
  // without a picture and without a job done by the VPU is the end as well, unless the decoder is
  // short of buffers (`growing`); a longer one if the stream has had a picture to give: a key
  // picture went in, or one came out, or the VPU has worked on it (H.264 can be joined without an
  // IDR picture).
  bool endedInSilence(bool growing, bool* waits) {
    *waits = false;
    if (!endFed() || growing) {
      silent_.since.reset();
      marked_quiet_.reset();
      return false;
    }
    if (marked_) {
      const auto now = Clock::now();
      if (!marked_quiet_) marked_quiet_ = now;
      if (now - *marked_quiet_ < kAfterMark) {
        *waits = true;
        return false;
      }
      std::lock_guard<std::mutex> lock(mu_);
      return eos_seen = true;
    }
    const bool gave = gaveAny();
    const auto quiet = silence(silent_);  // (first: it looks at the jobs)
    if (quiet < (key_fed_ || gave || silent_.jobs != jobs_before_ ? kLastWait : kStuckAfter)) {
      *waits = true;
      return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    eos_seen = true;
    if (gave) {
      std::fprintf(stderr, "RCDL VideoDecoder: the %s decoder did not report the end of the stream and the VPU has "
                   "done nothing for a while: taken for ended. Pictures are missing if another program held the VPU.\n",
                   codecName(cfg.codec));
    }
    return true;
  }

  // How many jobs the VPU has done for this decoder. (MPP's parser thread answers.)
  std::uint32_t jobsDone() noexcept {
    MppDecQueryCfg q{};
    q.query_flag = MPP_DEC_QUERY_DEC_WORK;
    return mpi->control(ctx, MPP_DEC_QUERY, &q) == MPP_OK ? q.dec_hw_run_cnt : 0;
  }

  bool gaveAny() {
    std::lock_guard<std::mutex> lock(mu_);
    return frames > frames_before_;
  }

  // At the end of the stream. (Without a key picture, or without any input, there was nothing to give.)
  void checkGaveAny() {
    checkTurned();
    if (gaveAny() || !key_fed_) return;
    throw Error(-1, std::string("VideoDecoder: the ") + codecName(cfg.codec) + " stream ended and not one picture " +
                "came out: it is damaged, or of a format or size that " + chipName() + "'s VPU does not decode, or another program held the VPU");
  }

  bool endFed() {
    std::lock_guard<std::mutex> lock(mu_);
    return eos_fed;
  }

  void feedEos() {
    const unsigned resets = resets_.load();
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (eos_fed) return;  // idempotent: a second EOS packet confuses the parser
      eos_fed = true;
      eos_asked_ = true;
      if (ctx == nullptr) eos_seen = true;
    }
    if (ctx == nullptr) return;
    // Losing the marker means flush() never terminates, so give it a real
    // budget rather than the caller's usual 20 ms.
    if (!putTail(resets) || !putPacket(nullptr, 0, 0, /*eos=*/true, kEosFeedWaitMs, resets)) {
      std::lock_guard<std::mutex> lock(mu_);
      eos_fed = false;  // it never landed — let the next call try again
    }
  }

  // -------------------------------------------------------------------------
  // Info change: sizing and committing the frame buffers
  // -------------------------------------------------------------------------
  //
  // MPP cannot know the picture geometry until the first sequence header has
  // been parsed, so it decodes nothing until the caller has agreed on a buffer
  // pool. It signals that point by returning a frame with the info-change flag
  // set — a description, not a picture: it carries width/height, the aligned
  // hor_stride/ver_stride the VPU will actually write with, the output format
  // and the required buffer size, and it has no MppBuffer attached. The decode
  // thread is parked until MPP_DEC_SET_INFO_CHANGE_READY, so this must not be
  // slow and must not be skipped.
  //
  // The sequence, and why each step is where it is:
  //   1. read the geometry off the info-change frame;
  //   2. size one slot — mpp_frame_get_buf_size() is what MPP itself wants,
  //      widened to our own computation if that is larger;
  //   3. count the slots: cfg.buffer_count if pinned, else those in use so far
  //      (MPP_DEC_GET_VPUMEM_USED_COUNT) plus cfg.extra_buffers of headroom for
  //      frames in flight downstream. Only a beginning: see growPool();
  //   4. allocate them as rcdl::DmaBufs and commit each into an EXTERNAL group,
  //      which is what stops MPP allocating its own and makes the heap ours;
  //   5. hand the group over with MPP_DEC_SET_EXT_BUF_GROUP;
  //   6. acknowledge with MPP_DEC_SET_INFO_CHANGE_READY, which unblocks decode;
  //   7. release the info-change frame.
  //
  // Any failure in 4-5 falls back to an MPP-internal group (still a dma-buf, so
  // zero-copy downstream still works — we just do not choose the heap or the
  // count) and, failing even that, to no group at all, which leaves MPP on its
  // default pool. The external path is an optimisation; a board where it does
  // not work must still decode.
  void handleInfoChange(MppFrame frame) {
    const int w = static_cast<int>(mpp_frame_get_width(frame));
    const int h = static_cast<int>(mpp_frame_get_height(frame));
    const int hs = static_cast<int>(mpp_frame_get_hor_stride(frame));
    const int vs = static_cast<int>(mpp_frame_get_ver_stride(frame));
    const MppFrameFormat fmt = mpp_frame_get_fmt(frame);

    // MPP fills buf_size on the info-change frame precisely so the caller can
    // size an external group; our own arithmetic is the floor under it, for the
    // formats or runtimes where it comes back as 0.
    std::size_t bytes = mpp_frame_get_buf_size(frame);
    const std::size_t computed = mpp::frameBufferBytes(fmt, hs, vs);
    if (computed > bytes) bytes = computed;
    RCDL_REQUIRE(bytes > 0, "VideoDecoder: info change reported a zero frame buffer size");

    int count = cfg.buffer_count;
    if (count <= 0) {
      RK_S32 used = 0;
      // Best-effort: the slots in use now, not what the stream will need.
      // Not every codec/runtime answers, hence the default.
      if (mpi->control(ctx, MPP_DEC_GET_VPUMEM_USED_COUNT, &used) != MPP_OK || used <= 0) {
        used = kDefaultSlots;
      }
      count = used + std::max(0, cfg.extra_buffers);
    }
    count = std::min(std::max(count, kMinSlots), kMaxSlots);

    // A repeat info change with the SAME geometry — which is what a seek or a
    // reset() produces — must reuse the pool it already has. Rebuilding it every
    // time would allocate a fresh set of frame buffers per seek and, because the
    // old set cannot be freed (below), grow without bound.
    bool same_geometry = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      same_geometry = info_ready && width == w && height == h && hor_stride == hs &&
                      ver_stride == vs;
    }
    // What the stream said it keeps was said of its first size. (The new header went by long ago, and
    // looking for it in everything that is fed is not worth it: the pool then grows in steps of two.)
    if (sizes_ > 1 && !same_geometry) {
      kept_ = 0;
      looks_ = kMostLooks;
    }
    most_kept_ = detail::mostKept(cfg.codec, w, h);
    kept_ = std::min<int>(kept_, most_kept_);
    // Reuse the existing pool when the geometry has not actually changed —
    // MPP re-raises an info change after every reset(), i.e. after every seek.
    // The `slot_bytes`/`count` test only means anything for a pool WE sized, so
    // an internal pool (either by config or because the external path fell back
    // on this board) qualifies on geometry alone. Leaving it out was retiring
    // one whole MppBufferGroup per seek into `retired_`, and an internal one is
    // not released until ~Impl — unbounded growth in exactly the long-running case.
    const bool pool_fits = pool_ && (!pool_->external ||
                                     (pool_->slot_bytes >= bytes && pool_->count >= count));
    if (same_geometry && pool_fits) {
      mpp::check(mpi->control(ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr),
                 "MPP_DEC_SET_INFO_CHANGE_READY");
      publishGeometry(w, h, hs, vs, true);
      return;
    }
    // The geometry really changed. The old buffers cannot be freed here — the
    // caller may still be holding frames backed by them, and MPP pictures it
    // refers to — so the whole pool is retired; releaseRetired() frees it.
    setExternalGroup(nullptr);
    owed_ = 0;
    if (pool_) retired_.push_back(std::move(pool_));

    bool ext = false;
    if (cfg.external_buffers) {
      // Start from the type that worked last time — on a re-negotiation there is
      // no point rediscovering that this board rejects ION.
      const MppBufferType first =
          external_type_ ? *external_type_ : kBufferTypes[0];
      ext = buildExternalPool(first, count, bytes);
      if (ext) external_type_ = pool_->type;
    }
    if (!ext) buildInternalPool();

    mpp::check(mpi->control(ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr),
               "MPP_DEC_SET_INFO_CHANGE_READY");
    publishGeometry(w, h, hs, vs, ext);
  }

  void setExternalGroup(MppBufferGroup group) {
    std::lock_guard<std::mutex> lock(group_mu_);
    external_group_ = group;
  }

  void publishGeometry(int w, int h, int hs, int vs, bool ext) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    width = w;
    height = h;
    hor_stride = hs;
    ver_stride = vs;
    info_ready = true;
    external = ext;
    pool_heap = ext && pool_ ? pool_->heap : DmaBuf::Heap::System;
  }

  // How many buffers a stream needs is not known beforehand: MPP only says how many are in use.
  // A stream with 16 reference pictures, or one whose pictures wait for their place in display
  // order, can therefore take every buffer of the pool and come to a stand. So the pool grows:
  // when no picture has come and MPP has had no free buffer for a while, although the caller
  // holds no more frames than it said it would, two more are committed, which wakes MPP up. If not
  // one is free, all that the stream says it keeps will be needed: the rest follows, see payOne().
  // A stream that needs more has them after its first pictures, and keeps them. No stream needs
  // more than streamMost(), the caller's among them; if that is not enough either, or there is no
  // memory, it is an error, not a wait without end.
  // Once the stream has ended, the frames the caller holds do not count: what is left to come is
  // little, and "nothing more" would lose it.
  // True while a picture may still come because of it.
  int streamMost() const {
    return (cfg.codec == VideoCodec::H264 ? kMostH264 : kMostOthers) + std::max(1, cfg.extra_buffers);
  }
  bool growPool() {
    if (!pool_ || !pool_->external) return false;
    const bool ended = eos_asked_;  // (it may wait for room, which takes a buffer)
    const int unused = mpp_buffer_group_unused(pool_->group);
    // (With the deinterlacer at work MPP wants three. Then it takes no input either.)
    const bool stuck = ended || refused_.load();
    const int allowed = std::max(1, cfg.extra_buffers);
    // Every frame of the caller's shares copies_ until it is let go.
    const bool holds_more = copies_.use_count() - 1 > allowed;
    if (holds_more && !ended && unused <= 0) {
      sayWaiting();
    } else {
      waiting_.reset();
    }
    if (unused >= (stuck ? 3 : 1) || (holds_more && !ended)) {
      starved_.since.reset();
      return false;
    }
    const auto now = Clock::now();
    if (!starved_.since) starved_.since = now;
    const int most = holds_more ? std::max(kMaxSlots, streamMost()) : streamMost();
    if (pool_->count >= most) {
      const bool none_left = unused < (interlaced_ > 0 ? 3 : 1);
      if (stuck && none_left && silence(starved_) >= kLastWait) {
        throw Error(-1, "VideoDecoder: the stream takes all " + std::to_string(pool_->count) +
                    " frame buffers and gives no picture");
      }
      return stuck && none_left;
    }
    const auto patience = grown_ ? kStarvedAgain : unused > 0 || holds_more ? kStarvedPerhaps : kStarvedAfter;
    if (now - *starved_.since < patience) return true;
    starved_.since.reset();
    grown_ = true;
    owed_ = std::max(kGrowBy, unused <= 0 ? slotsWanted() - pool_->count : 0);
    owed_ = std::min(owed_, most - pool_->count);
    owed_for_speed_ = false;
    for (int i = 0; i < kGrowBy && owed_ > 0; ++i) {
      std::string why;
      if (payOne(&why) || i > 0) continue;  // (one more may do; if not, the next call says so)
      throw Error(-1, "VideoDecoder: the stream needs more than " + std::to_string(pool_->count) +
                  " frame buffers of " + std::to_string(pool_->slot_bytes) +
                  " bytes, and there is no other: " + why);
    }
    return true;
  }

  // No error: the caller may only be slow, and would get its pictures. But one that never lets go
  // of them waits for ever, so it is told why, once.
  void sayWaiting() {
    const auto now = Clock::now();
    if (!waiting_ || now - asked_.load() > kAskedLately) waiting_ = now;  // (nobody waited in between)
    asked_ = now;
    if (said_ || now - *waiting_ < kStuckAfter) return;
    said_ = true;
    std::fprintf(stderr, "RCDL VideoDecoder: no free frame buffer: %ld frames are held and extra_buffers is %d. "
                 "Release frames, or set extra_buffers to as many as you keep.\n",
                 static_cast<long>(copies_.use_count() - 1), cfg.extra_buffers);
  }

  // How many pictures MPP has put out so far, of any kind.
  std::uint32_t putOut() noexcept {
    MppDecQueryCfg q{};
    q.query_flag = MPP_DEC_QUERY_DEC_OUT_FRM;
    return mpi->control(ctx, MPP_DEC_QUERY, &q) == MPP_OK ? q.dec_out_frm_cnt : 0;
  }
  // How many of them wait to be fetched. Not for every picture: MPP's parser thread answers, and
  // that takes up to a millisecond. The deinterlacer gives more pictures than MPP counts; the
  // count then starts anew the next time there is none.
  int picturesReady() noexcept {
    const int ready = static_cast<int>(putOut() - none_at_ - taken_);
    if (ready < 0) recount_ = true;
    return std::max(ready, 0);
  }

  // As many buffers as the stream keeps pictures, one to decode into and the caller's; 0 if the stream does not say.
  int slotsWanted() const { return kept_ > 0 ? slotsFor(kept_) : 0; }
  int slotsFor(int kept) const { return kept + 1 + std::max(1, cfg.extra_buffers); }

  // Adds one of the buffers that are still to come. Many big ones together take longer to make than
  // a picture to decode, so receive() makes one at a time and hands out the pictures in between.
  bool payOne(std::string* why = nullptr) {
    if (owed_ <= 0 || !pool_ || !pool_->external) return false;
    --owed_;
    bool ok = false;
    std::string error = "MPP refused it";
    try {
      ok = commitSlot(*pool_);
    } catch (const std::exception& e) {
      error = e.what();
    }
    if (!ok) owed_ = 0;  // (only slower without them, or growPool() says so)
    if (!ok && why != nullptr) *why = error;
    slots_ = pool_->count;
    return ok;
  }

  void payNext() {
    if (eos_asked_ || (owed_for_speed_ && !for_speed_)) owed_ = 0;  // (what is left to come is little)
    payOne();
  }

  // Pictures come, but the decoder keeps running out of buffers: feed() waited, in vain or not, because
  // MPP had none to go on with, and some of them held neither a picture to be fetched nor one of
  // the caller's, but one kept for reference or for its turn. That costs most of the speed, so
  // the pool grows here too. Without B-pictures every picture is to be fetched at once, and the
  // pool stays as it is; so it does when the decoder is simply busy, for then it takes its next
  // input in that time. Called with every picture, before the caller has it.
  void shortOfBuffers() {
    if (!for_speed_) short_times_ = 0;  // (what was asked for before that does not count either)
    if (!short_.exchange(false) || !for_speed_ || !pool_ || !pool_->external || owed_ > 0) return;
    const std::uint64_t now = frames;  // (written by this thread only)
    if (short_times_ == 0 || now - short_since_ > kShortWithin) {
      short_times_ = 0;
      short_since_ = now;
    }
    if (++short_times_ < kShortTimes) return;
    short_times_ = 0;
    const int most = std::min(kIntactMost + std::max(1, cfg.extra_buffers), kMaxSlots);
    owed_ = std::max(0, std::min(std::max(kGrowBy, slotsWanted() - pool_->count), most - pool_->count));
    owed_for_speed_ = true;
  }

  static bool commitSlot(FramePool& pool) {
    // The system dma-heap is the one every unit on this SoC can import:
    // NPU, RGA and VPU all sit behind an IOMMU, so physical contiguity is
    // not required and the cached heap keeps CPU inspection affordable.
    // The dma32 variant is for frames the RGA2 core must write.
    DmaBuf b = DmaBuf::alloc(pool.slot_bytes, pool.heap);
    MppBufferInfo info;
    info.type = pool.type;
    info.size = pool.slot_bytes;
    info.ptr = nullptr;  // fd-only import; MPP mmaps on demand
    info.hnd = nullptr;
    info.fd = b.fd();
    info.index = static_cast<int>(pool.slots.size());
    // commit == "this slot exists and is unused". MPP dup()s the fd, so our
    // DmaBuf keeps its own descriptor and both sides can close independently.
    pool.slots.push_back(std::move(b));
    if (mpp_buffer_commit(pool.group, &info) != MPP_OK) {
      pool.slots.pop_back();
      return false;
    }
    pool.count = static_cast<int>(pool.slots.size());
    return true;
  }

  // Try every buffer type in turn; each attempt is all-or-nothing (group +
  // every commit + handover), because a half-committed group is worse than no
  // group at all.
  bool buildExternalPool(MppBufferType first, int count, std::size_t bytes) {
    // The requested heap first; if it is missing on this image (or refuses the
    // allocation), the ordinary heap, so a pipeline still runs — its frames
    // then just do not carry `below4g`, and RGA2-only ops stay off them.
    for (DmaBuf::Heap heap : {cfg.pool_heap, DmaBuf::Heap::System}) {
      if (tryExternalPool(first, count, bytes, heap)) return true;
      for (MppBufferType t : kBufferTypes) {
        if (t == first) continue;
        if (tryExternalPool(t, count, bytes, heap)) return true;
      }
      if (heap == DmaBuf::Heap::System) break;
    }
    return false;
  }

  bool tryExternalPool(MppBufferType type, int count, std::size_t bytes, DmaBuf::Heap heap) {
    auto pool = std::unique_ptr<FramePool>(new FramePool());
    pool->slot_bytes = bytes;
    pool->external = true;
    pool->type = type;
    pool->heap = heap;

    if (mpp_buffer_group_get_external(&pool->group, type) != MPP_OK ||
        pool->group == nullptr) {
      pool->group = nullptr;
      return false;
    }
    try {
      pool->slots.reserve(static_cast<std::size_t>(count));
      for (int i = 0; i < count; ++i)
        if (!commitSlot(*pool)) return releaseAndFail(pool.get());
      // Handing the group over is what switches the decoder off its internal
      // allocator: from here MPP draws every output frame from our slots.
      if (mpi->control(ctx, MPP_DEC_SET_EXT_BUF_GROUP, pool->group) != MPP_OK) {
        return releaseAndFail(pool.get());
      }
    } catch (const std::exception&) {
      // DmaBuf::alloc throws (no dma-heap, EACCES, out of memory). Nothing has
      // been handed to the decoder yet, so unwinding here is clean.
      return releaseAndFail(pool.get());
    }
    pool_ = std::move(pool);
    slots_ = first_slots_ = pool_->count;
    setExternalGroup(pool_->group);
    return true;
  }

  static bool releaseAndFail(FramePool* p) noexcept {
    releasePool(p);
    return false;
  }

  // Fallback: let MPP allocate, but still through a group we hold, so the
  // frames are dma-bufs and the zero-copy path downstream is unchanged.
  void buildInternalPool() {
    auto pool = std::unique_ptr<FramePool>(new FramePool());
    pool->external = false;
    for (MppBufferType t : kBufferTypes) {
      if (mpp_buffer_group_get_internal(&pool->group, t) == MPP_OK && pool->group != nullptr) {
        pool->type = t;
        // No limit_config: MPP grows this pool as the stream needs it, and a
        // ceiling picked here is a deadlock waiting for a stream that needs one
        // more reference frame than we guessed.
        if (mpi->control(ctx, MPP_DEC_SET_EXT_BUF_GROUP, pool->group) == MPP_OK) {
          pool_ = std::move(pool);
          return;
        }
        releasePool(pool.get());
      }
      pool->group = nullptr;
    }
    // Last resort: acknowledge the info change with no group at all. MPP then
    // uses its own default pool — least control, still correct.
    pool_.reset();
  }

  // -------------------------------------------------------------------------
  // Drain side
  // -------------------------------------------------------------------------

  // `last`: the caller takes "nothing" for the end of the stream, so a decoder that only waits
  // for a buffer gets the time it needs.
  bool recv(VideoFrame& out, int timeout_ms, bool last = false) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (eos_seen && !turned_.empty()) throw Error(-1, turned_);
      if (eos_seen) return false;  // the stream is over; nothing more will come
    }
    auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    if (ctx == nullptr) {  // (until the first key picture is fed)
      while (soft.load() == nullptr && Clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      return soft.load() != nullptr && soft.load()->receive(out, 0);
    }
    // Set once for the whole call, not per iteration: an info change or a
    // dropped frame can push a single receive() past its nominal budget, which
    // is a far better trade than a control() ioctl per loop turn.
    // MPP waits in short pieces when the pool is ours: it has to grow in between.
    setOutputTimeout(cfg.external_buffers ? std::min(timeout_ms, kStarvedPollMs) : timeout_ms);

    for (;;) {
      if (detail::SoftDecoder* s = soft.load()) {  // (chosen by the other thread while this one waits)
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        return s->receive(out, int(std::max<long long>(0, left)));
      }
      if (!retired_.empty()) releaseRetired();
      MppFrame frame = nullptr;
      const MPP_RET ret = mpi->decode_get_frame(ctx, &frame);
      // A non-OK return WITH a frame is a real failure. A non-OK return with no
      // frame is not: this runtime answers a poll that has nothing ready with
      // MPP_NOK as readily as with MPP_ERR_TIMEOUT, and which one you get
      // depends on where the decoder happens to be — so treating MPP_NOK as
      // fatal works at 1080p and then kills a 4K stream, where the decoder is
      // more often mid-picture when we ask. The frame pointer is the signal;
      // the deadline below is what ends the wait.
      if (ret != MPP_OK && frame != nullptr) {
        mpp_frame_deinit(&frame);
        mpp::check(ret, "decode_get_frame");
      }

      if (frame == nullptr) {
        if (recount_.exchange(false)) {
          none_at_ = putOut();
          taken_ = 0;
        }
        payNext();
        const bool growing = growPool();
        bool waits = false;
        const bool ended = endedInSilence(growing, &waits);
        if ((growing || waits) && last) deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        if (ended) {
          checkGaveAny();
          return false;
        }
        if (Clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(kPollSleepUs));
        continue;
      }

      ++taken_;
      silent_.since.reset();
      waiting_.reset();
      starved_.since.reset();
      grown_ = false;
      if (mpp_frame_get_info_change(frame) != 0) {
        ++sizes_;
        // The info-change frame is a description, never a picture; it goes back
        // to MPP whether the renegotiation succeeded or threw.
        try {
          handleInfoChange(frame);
        } catch (...) {
          mpp_frame_deinit(&frame);
          throw;
        }
        mpp_frame_deinit(&frame);
        // (The buffers may have taken longer than that: the first picture is only decoded now.)
        if (last) deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        if (Clock::now() >= deadline) return false;
        continue;  // the first real picture follows once the decoder restarts
      }

      // The deinterlacer makes two pictures of the last frame and marks both as the end. After them
      // comes a mark without a picture, and that is the end; if it does not come, see endedInSilence().
      MppBuffer buf = mpp_frame_get_buffer(frame);
      const bool field = buf != nullptr && (mpp_frame_get_mode(frame) & MPP_FRAME_FLAG_IEP_DEI_MASK) != 0;
      const bool mark = mpp_frame_get_eos(frame) != 0;
      const bool eos = mark && !field;
      if (buf != nullptr) marked_ = mark && field;
      marked_quiet_.reset();
      if (eos) {
        std::lock_guard<std::mutex> lock(mu_);
        eos_seen = true;
      }

      // errinfo is the hardware's own verdict on this picture (missing
      // reference, bitstream error, unsupported feature); discard is the
      // parser asking for it to be thrown away. Either way the pixels are not
      // the picture the stream describes, so hand back the slot rather than
      // pass a corrupt frame down a detection pipeline.
      const bool damaged = mpp_frame_get_errinfo(frame) != 0;
      const bool bad = damaged || mpp_frame_get_discard(frame) != 0;
      if (bad || buf == nullptr) {
        // A buffer-less frame is normal: it is how MPP delivers the end-of-
        // stream marker once the reorder queue has drained.
        if (buf != nullptr && (damaged || !atStart())) ++dropped;
        mpp_frame_deinit(&frame);
        if (eos) checkGaveAny();
        if (eos || Clock::now() >= deadline) return false;
        continue;
      }

      if ((mpp_frame_get_mode(frame) & (MPP_FRAME_FLAG_PAIRED_FIELD | MPP_FRAME_FLAG_FIELD_ORDER_MASK)) != 0)
        interlaced_ = 1;  // (and so it stays: MPP keeps the deinterlacer)
      else if (interlaced_ < 0)
        interlaced_ = 0;
      shortOfBuffers();
      payNext();
      if (frames % kLooksEvery == 0 && looks_ < kLooksAgain) looks_ = kLooksAgain;  // (this thread writes `frames`)
      ImageView view = mpp::viewOfFrame(frame);
      // What the stream did not say about its YUV: the configuration's, then JFIF's for MJPEG.
      if (view.yuv_range == YuvRange::kAuto) view.yuv_range = cfg.yuv.range;
      if (view.yuv_matrix == YuvMatrix::kAuto) view.yuv_matrix = cfg.yuv.matrix;
      if (cfg.codec == VideoCodec::MJPEG) {
        if (view.yuv_range == YuvRange::kAuto) view.yuv_range = YuvRange::kAsIs;
        if (view.yuv_matrix == YuvMatrix::kAuto) view.yuv_matrix = YuvMatrix::kBt601;
      }
      // Every slot of an external pool came from one heap, so the frame knows
      // whether RGA2 can reach it. MPP's own pool: unknown, hence false.
      if (pool_ && pool_->external) view.below4g = DmaBuf::heapBelow4G(pool_->heap);
      const std::uint64_t pts = static_cast<std::uint64_t>(mpp_frame_get_pts(frame));
      std::uint64_t index = 0;
      {
        std::lock_guard<std::mutex> lock(mu_);
        index = frames++;
      }
      // Ownership of the MppFrame moves into the VideoFrame here — no pixel
      // copy anywhere on this path; the caller gets the fd the VPU wrote into.
      out = VideoFrame::adopt(frame, view, pts, index, copies_);
      return true;
    }
  }
};

// ===========================================================================
// VideoDecoder — public surface
// ===========================================================================

VideoDecoder::VideoDecoder(const VideoDecConfig& cfg)
    : impl_(std::unique_ptr<Impl>(new Impl(cfg))) {}

VideoDecoder::~VideoDecoder() = default;

bool VideoDecoder::feed(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us,
                        int timeout_ms) {
  RCDL_REQUIRE(data != nullptr && size > 0, "VideoDecoder::feed given empty input");
  if (impl_->mjpeg) {
    impl_->mjpeg->feed(data, size, pts_us);
    return true;
  }
  return impl_->feedChunk(data, size, pts_us, std::max(0, timeout_ms));
}

bool VideoDecoder::receive(VideoFrame& out, int timeout_ms) {
  if (impl_->mjpeg) return impl_->mjpeg->receive(out);  // (decoded as it was fed: nothing to wait for)
  if (auto* s = impl_->soft.load()) return s->receive(out, std::max(0, timeout_ms));
  return impl_->recv(out, std::max(0, timeout_ms));
}

bool VideoDecoder::decode(const std::uint8_t* data, std::size_t size, VideoFrame& out) {
  if (!feed(data, size)) return false;
  if (impl_->mjpeg) return impl_->mjpeg->receive(out);
  if (auto* s = impl_->soft.load()) return s->receive(out, 0);
  return impl_->recv(out, kDecodeWaitMs);
}

bool VideoDecoder::flush(VideoFrame& out) {
  // MPP's input may be full when the VPU is busy: then the end is not fed yet, and "nothing" is not
  // the end either, as long as the VPU works.
  Impl::Silence before_end;
  do {
    feedEndOfStream();
    if (impl_->mjpeg) return impl_->mjpeg->receive(out);
    if (auto* s = impl_->soft.load()) return s->receive(out, 0);
    if (impl_->recv(out, kFlushWaitMs, true)) return true;
  } while (!impl_->endFed() && impl_->silence(before_end) < kLastWait);
  return false;
}

void VideoDecoder::feedEndOfStream() {
  if (impl_->mjpeg) return impl_->mjpeg->endOfStream();
  if (auto* s = impl_->soft.load()) return s->endOfStream();
  impl_->feedEos();
}

void VideoDecoder::reset() {
  // mpi->reset() blocks until the decoder's threads have dropped everything
  // queued, so it is called without the lock; the flags are only touched
  // afterwards, when there is nothing left in flight to disagree with them.
  if (impl_->mjpeg) return impl_->mjpeg->reset();
  if (auto* s = impl_->soft.load()) return s->reset();
  struct AtWork {
    explicit AtWork(Impl& i) : impl(i) { ++impl.resetting_, ++impl.resets_; }
    ~AtWork() { --impl.resetting_; }
    Impl& impl;
  } at_work(*impl_);
  if (impl_->ctx != nullptr) {
    impl_->discard();
    impl_->silent_.jobs = impl_->jobs_before_ = impl_->jobsDone();
  }
  {
    std::lock_guard<std::mutex> lock(impl_->tail_mu_);
    impl_->tail_.clear();
  }
  std::lock_guard<std::mutex> lock(impl_->mu_);
  impl_->eos_fed = false;
  impl_->eos_seen = false;
  impl_->turned_.clear();
  impl_->turning_ = false;
  impl_->refused_ = false;
  impl_->short_ = false;
  impl_->sizes_ = 0;
  impl_->kept_ = 0;
  impl_->looks_ = kMostLooks;
  impl_->interlaced_ = -1;
  impl_->marked_ = false;
  impl_->marked_quiet_.reset();
  impl_->owed_ = 0;
  impl_->short_times_ = 0;
  impl_->recount_ = true;
  impl_->key_fed_ = false;
  impl_->key_search_.reset();
  impl_->waiting_.reset();
  impl_->frames_before_ = impl_->frames;
  impl_->silent_.since.reset();
  impl_->eos_asked_ = false;
  impl_->starved_.since.reset();
  impl_->grown_ = false;
}

int VideoDecoder::width() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->width;
  if (auto* s = impl_->soft.load()) return s->width();
  return impl_->width;
}

int VideoDecoder::height() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->height;
  if (auto* s = impl_->soft.load()) return s->height();
  return impl_->height;
}

int VideoDecoder::widthStride() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->hor_stride;
  if (auto* s = impl_->soft.load()) return s->horStride();
  return impl_->hor_stride;
}

int VideoDecoder::heightStride() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->ver_stride;
  if (auto* s = impl_->soft.load()) return s->verStride();
  return impl_->ver_stride;
}

VideoCodec VideoDecoder::codec() const noexcept { return impl_->cfg.codec; }

std::uint64_t VideoDecoder::framesDecoded() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->frames;
  if (auto* s = impl_->soft.load()) return impl_->frames + s->frames();
  return impl_->frames;
}

std::uint64_t VideoDecoder::framesDropped() const noexcept {
  if (impl_->mjpeg) return impl_->mjpeg->dropped;
  const detail::SoftDecoder* s = impl_->soft.load();
  return impl_->dropped + (s != nullptr ? s->dropped() : 0);
}

bool VideoDecoder::usesSoftware() const noexcept { return impl_->soft.load() != nullptr; }

void VideoDecoder::growForSpeed(bool on) noexcept { impl_->for_speed_ = on; }

bool VideoDecoder::endOfStream() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (impl_->mjpeg) return impl_->mjpeg->eos && impl_->mjpeg->ready.empty();
  if (auto* s = impl_->soft.load()) return s->ended();
  return impl_->eos_seen;
}

bool VideoDecoder::usingExternalBuffers() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  return impl_->external || impl_->soft.load() != nullptr;
}

DmaBuf::Heap VideoDecoder::poolHeap() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu_);
  if (auto* s = impl_->soft.load()) return s->poolHeap();
  return impl_->pool_heap;
}

#else  // !RCDL_HAVE_MPP

// No MPP in this build: the class still exists and still links, but every entry
// point says so instead of dereferencing a null Impl.
struct VideoDecoder::Impl {};

VideoDecoder::VideoDecoder(const VideoDecConfig&) { throw Error(-1, mpp::kUnavailable); }
VideoDecoder::~VideoDecoder() = default;

bool VideoDecoder::feed(const std::uint8_t*, std::size_t, std::uint64_t, int) {
  throw Error(-1, mpp::kUnavailable);
}
bool VideoDecoder::receive(VideoFrame&, int) { throw Error(-1, mpp::kUnavailable); }
bool VideoDecoder::decode(const std::uint8_t*, std::size_t, VideoFrame&) {
  throw Error(-1, mpp::kUnavailable);
}
bool VideoDecoder::flush(VideoFrame&) { throw Error(-1, mpp::kUnavailable); }
void VideoDecoder::feedEndOfStream() { throw Error(-1, mpp::kUnavailable); }
void VideoDecoder::reset() { throw Error(-1, mpp::kUnavailable); }
void VideoDecoder::growForSpeed(bool) noexcept {}
int VideoDecoder::width() const noexcept { return 0; }
int VideoDecoder::height() const noexcept { return 0; }
int VideoDecoder::widthStride() const noexcept { return 0; }
int VideoDecoder::heightStride() const noexcept { return 0; }
VideoCodec VideoDecoder::codec() const noexcept { return VideoCodec::H264; }
std::uint64_t VideoDecoder::framesDecoded() const noexcept { return 0; }
std::uint64_t VideoDecoder::framesDropped() const noexcept { return 0; }
bool VideoDecoder::usesSoftware() const noexcept { return false; }
bool VideoDecoder::endOfStream() const noexcept { return false; }
bool VideoDecoder::usingExternalBuffers() const noexcept { return false; }

DmaBuf::Heap VideoDecoder::poolHeap() const noexcept { return DmaBuf::Heap::System; }

#endif  // RCDL_HAVE_MPP

}  // namespace rcdl

#include "rcdl/pipeline/async_video_detection_pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"
#include "rcdl/media/video_frame.h"
#include "../core/soc.h"

namespace rcdl {

namespace {

inline double msBetween(std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

/// Granularity of an indefinite (`timeout_ms < 0`) feed: how long one attempt
/// waits before looking again at whether the pipeline is shutting down.
constexpr int kFeedSliceMs = 20;

/// The decoder is the slower part when NPU slots stand empty for a frame during this share of the
/// time in which so many frames pass. (Not frame by frame: B-pictures come in bursts.)
constexpr double kSlotsEmpty = 0.15;
constexpr int kLookAt = 8;
/// So many looks in a row must say so before the decoder may add buffers; one is enough to stop it.
constexpr int kLooks = 3;

/// Consecutive empty flush attempts before the drain gives up on a decoder that
/// has stopped producing frames without ever signalling end of stream. Each
/// attempt carries VideoDecoder::flush's own wait, so this is seconds of silence
/// rather than a spin.
constexpr int kMaxEmptyFlushes = 3;  // (each waits for seconds by itself)

/// One picture prepared for the next free NPU slot, unless the caller said otherwise.
AsyncConfig prepareOne(AsyncConfig async) {
  if (async.prepared < 0) async.prepared = 1;
  return async;
}

/// The number of letterbox threads put in for 0. Two on an RK3576, and on an RK3588 for an .rnpu (YOLOv8n int8,
/// 4K H.265: 149 frames a second with one, 195 with two; level at 1080p). An .rknn gains nothing there.
VideoAsyncConfig chooseThreads(VideoAsyncConfig vcfg, const AsyncDetectionPipeline& detect) {
  const detail::Soc soc = detail::soc();
  const bool two = soc == detail::Soc::Rk3576 || (soc == detail::Soc::Rk3588 && detect.openNpu());
  if (vcfg.letterbox_threads <= 0) vcfg.letterbox_threads = two ? 2 : 1;
  return vcfg;
}

/// Size the decoder's pool against what this pipeline holds at once: the frames
/// parked in the queue, the one the drain thread is receiving into, and the one
/// each letterbox thread is reading. Too few and the decoder stalls on its own
/// buffers — which looks exactly like a slow stream, so it is worth doing here
/// rather than leaving to the caller.
VideoDecConfig sizePool(VideoDecConfig dec, const VideoAsyncConfig& vcfg) {
  const int held = (vcfg.queue_depth > 0 ? vcfg.queue_depth : 1) + 1 + vcfg.letterbox_threads;
  if (dec.extra_buffers < held) dec.extra_buffers = held;
  return dec;
}

/// A bounded, closable, move-only channel between two pipeline stages: push()
/// blocks while full (back-pressure), pop() blocks while empty, close() wakes
/// both sides and lets pop() drain what is left before it reports the end.
template <class T>
class Channel {
 public:
  explicit Channel(std::size_t cap) : cap_(cap ? cap : 1) {}

  bool push(T v) {
    std::unique_lock<std::mutex> lk(m_);
    not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });
    if (closed_) return false;
    q_.push_back(std::move(v));
    not_empty_.notify_one();
    return true;
  }

  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(m_);
    not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }

  /// Wait until pop() has something to give; false at the end. For the only thread that pops.
  bool wait() {
    std::unique_lock<std::mutex> lk(m_);
    not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
    return !q_.empty();
  }

  void close() {
    std::lock_guard<std::mutex> lk(m_);
    closed_ = true;
    not_full_.notify_all();
    not_empty_.notify_all();
  }

 private:
  std::size_t cap_;
  std::mutex m_;
  std::condition_variable not_full_, not_empty_;
  std::deque<T> q_;
  bool closed_ = false;
};

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
//
// FOUR STAGES, three of them on threads here and the fourth inside the detector:
//
//   caller thread  submit()  -> VideoDecoder::feed        (MPP parser + VPU)
//   drain thread   receive() -> frames_ channel           (display order)
//   lb threads     acquireSlot / letterboxIntoSlot / commitSlot   (RGA)
//   detector       N workers: rknn_run + head decode + NMS        (NPU + CPU)
//
// One feeder and one drainer, which is exactly the threading VideoDecoder
// documents. The letterbox is a separate stage from the drain so RGA overlaps
// the VPU instead of serialising behind it, and it uses the detector's
// acquire/letterbox/commit split rather than submit(): a stage that blocked
// inside submit() while holding a decoded frame would keep that buffer out of
// the decoder's pool, starving the very producer it is waiting for. Waiting for
// the NPU slot FIRST holds nothing.
//
// Several letterbox threads: one at a time takes a slot and the next frame (under
// pop_mu), which gives the frame its number; they letterbox side by side; and they
// commit by number (commit_mu), so the detector sees the frames in display order.
// pop_mu may be held for as long as the detector has no room; what makes room
// (workers, next(), the commits of the other threads) never takes it.
struct AsyncVideoDetectionPipeline::Impl {
  /// What the detector cannot carry for us. The decoded buffer is recycled the
  /// moment it has been letterboxed, so the pts and index have to travel beside
  /// the frame: pushed in commit order, popped in delivery order, which is the
  /// same order because the detector delivers by submission sequence.
  struct FrameMeta {
    std::uint64_t pts_us = 0;
    std::uint64_t index = 0;
  };

  /// Which part is the slower one, see letterboxLoop().
  struct Look {
    int frames = -kLookAt;  ///< of the present look (the first ones only fill the pipeline)
    int slow = 0;           ///< looks in a row that found the decoder the slower part
    double waited = 0;
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
  };

  VideoDecoder dec;
  std::unique_ptr<AsyncDetectionPipeline> detect;
  Channel<VideoFrame> frames;

  std::thread drain_thr;
  std::vector<std::thread> lb_thrs;
  std::mutex pop_mu;                ///< taking a slot and a frame; guards the next three
  std::uint64_t taken = 0;          ///< frames taken so far: the next one's number
  Look look;
  std::mutex commit_mu;             ///< committing; guards `committed`. Taken before `mu`, never after
  std::condition_variable commit_cv;
  std::uint64_t committed = 0;      ///< the number of the frame whose turn it is
  std::atomic<int> lb_alive{0};     ///< letterbox threads that have not ended
  /// Set by finish() on the caller's thread and read by submit()/finished().
  /// Atomic because finished() is the one accessor a second thread has a
  /// reason to call — a driver that feeds on one thread and drains on another.
  std::atomic<bool> finished{false};

  mutable std::mutex mu;            ///< guards the meta FIFO, the flags and the error
  std::deque<FrameMeta> meta;       ///< in flight, oldest first
  FrameMeta last_meta;              ///< of the last delivered result
  bool input_done = false;          ///< every byte fed: the drain may flush the tail
  bool stopping = false;            ///< shutting down: every wait must end
  std::string error;                ///< first failure on any pipeline thread

  mutable std::mutex prof_mu;
  double decode_ms = 0;  ///< drain thread only

  int poll_ms;

  Impl(std::unique_ptr<AsyncDetectionPipeline> det, const VideoDecConfig& dec_cfg,
       const VideoAsyncConfig& vcfg)
      : dec(dec_cfg),
        detect(std::move(det)),
        frames(static_cast<std::size_t>(vcfg.queue_depth > 0 ? vcfg.queue_depth : 1)),
        poll_ms(vcfg.drain_poll_ms > 0 ? vcfg.drain_poll_ms : 10) {
    // With the NPU as the slower part, a decoder that runs ahead only makes the letterbox slower,
    // and with it everything, by about 1 %. letterboxLoop() says when it is the other way round.
    dec.growForSpeed(false);
    const int n_lb = vcfg.letterbox_threads;
    lb_alive = n_lb;
    try {
      drain_thr = std::thread([this] { drainLoop(); });
      for (int i = 0; i < n_lb; ++i) lb_thrs.emplace_back([this] { letterboxLoop(); });
    } catch (...) {  // (a thread that cannot be made: the others end before the members do)
      shutdown();
      throw;
    }
  }

  ~Impl() { shutdown(); }

  bool stopped() {
    std::lock_guard<std::mutex> lk(mu);
    return stopping;
  }

  /// Record the first failure and tear the pipeline down. A thread that throws
  /// is not allowed to escape (that is std::terminate) and must not be
  /// swallowed either, so the message is carried to the caller's thread by
  /// submit()/next() instead.
  void fail(const std::string& what) {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (error.empty()) error = what;
      stopping = true;
    }
    frames.close();
    wakeCommits();
    detect->finish();
  }

  /// After setting `stopping`: end the waits for a frame's turn. (Under their mutex, or a thread
  /// that has just looked at the flag and is about to sleep would not hear it.)
  void wakeCommits() {
    std::lock_guard<std::mutex> lk(commit_mu);
    commit_cv.notify_all();
  }

  /// Rethrow, on the CALLER's thread, whatever a pipeline thread failed with.
  void rethrow() {
    std::string what;
    {
      std::lock_guard<std::mutex> lk(mu);
      what = error;
    }
    if (!what.empty()) {
      RCDL_REQUIRE(false,
                   ("AsyncVideoDetectionPipeline: a pipeline thread failed: " + what).c_str());
    }
  }

  /// VPU -> queue. While the stream is live, poll receive(); once every byte
  /// has been fed, flush() feeds the end-of-stream marker (idempotent) and
  /// drains the reorder tail, which is where a B-frame stream's last pictures
  /// come from.
  void drainLoop() {
    try {
      drainStream();
    } catch (const std::exception& e) {
      fail(e.what());
    }
    // Whatever ended this thread — end of stream, shutdown or a failure — no
    // further frame is coming, and the letterbox stage is parked in pop()
    // waiting to be told so.
    frames.close();
  }

  void drainStream() {
    int empty_flushes = 0;
    for (;;) {
      VideoFrame frame;
      // Timed from here, across the empty polls too: the decode stage's service
      // time is how long this thread takes to produce the next frame, and a
      // frame the VPU has not finished yet is exactly what that measures. (Time
      // spent blocked on a full frame queue is NOT counted — that is downstream
      // back-pressure, and charging it to decode would blame the wrong stage.)
      const auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        if (stopped()) return;
        bool done;
        {
          std::lock_guard<std::mutex> lk(mu);
          done = input_done;
        }
        if (done ? dec.flush(frame) : dec.receive(frame, poll_ms)) {
          empty_flushes = 0;
          break;
        }
        // receive() timing out only means the decoder has nothing ready yet.
        //
        // flush() returning false has TWO meanings and only one of them is the
        // end: the decoder has signalled end of stream, or it simply had nothing
        // ready inside its wait. Treating the second as the first truncates the
        // tail of the stream whenever the board is busy enough for the decoder
        // to fall behind that wait — and a truncated video looks exactly like a
        // short one, with nothing to say frames went missing. So the decoder's
        // own end-of-stream flag decides, and the attempt count is only a
        // backstop for a stream whose EOS marker never arrives.
        if (done && (dec.endOfStream() || ++empty_flushes >= kMaxEmptyFlushes)) return;
      }
      {
        std::lock_guard<std::mutex> lk(prof_mu);
        decode_ms += msBetween(t0, std::chrono::steady_clock::now());
      }
      if (!frames.push(std::move(frame))) return;  // shutting down
    }
  }

  /// queue -> RGA -> NPU input tensor. Takes the NPU slot before the frame, so
  /// nothing is held while waiting for capacity, and gives the frame back to the
  /// decoder the instant the letterbox has read it. The slot is only asked for once there is a
  /// frame: one asked for earlier could be the second input of a busy context, while another
  /// context gets free before the frame comes.
  void letterboxLoop() {
    try {
      while (letterboxOne()) {
      }
    } catch (const std::exception& e) {
      fail(e.what());
      return;
    }
    if (--lb_alive == 0) detect->finish();  // no more frames will reach the detector
  }

  /// One frame; false: there are no more.
  bool letterboxOne() {
    VideoFrame frame;
    int slot = -1;
    std::uint64_t number = 0;
    {
      std::lock_guard<std::mutex> lk(pop_mu);
      const double empty = detect->emptyMs();
      if (!frames.wait()) return false;  // decoder drained
      look.waited += detect->emptyMs() - empty;
      const auto now = std::chrono::steady_clock::now();
      slot = detect->acquireSlot();
      if (slot < 0) return false;  // finished or shutting down
      frames.pop(frame);
      number = taken++;
      if (++look.frames == 0 || look.frames == kLookAt) {
        if (look.frames == kLookAt) {
          look.slow = look.waited > kSlotsEmpty * msBetween(look.since, now) ? std::min(look.slow + 1, kLooks) : 0;
          dec.growForSpeed(look.slow == kLooks);
        }
        look.frames = 0;
        look.waited = 0;
        look.since = now;
      }
    }
    LetterboxInfo lb;
    try {
      lb = detect->letterboxIntoSlot(slot, frame.view());
    } catch (...) {
      detect->releaseSlot(slot);  // keep acquire/commit paired
      throw;  // (the frame's turn never ends: fail() wakes the threads that wait for theirs)
    }
    const FrameMeta fm{frame.ptsUs(), frame.index()};
    frame.reset();  // one buffer back in the decoder's pool, now
    std::unique_lock<std::mutex> turn(commit_mu);
    commit_cv.wait(turn, [&] { return committed == number || stopped(); });
    if (committed != number) {  // shutting down with frames before this one undone
      detect->releaseSlot(slot);
      return false;
    }
    {
      // Published BEFORE the commit: a worker can finish and next() can
      // deliver the moment the frame is queued, and a result whose metadata
      // has not landed yet would pop the wrong entry.
      std::lock_guard<std::mutex> lk(mu);
      meta.push_back(fm);
    }
    const bool ok = detect->commitSlot(slot, lb);
    if (!ok) {
      std::lock_guard<std::mutex> lk(mu);
      meta.pop_back();  // finish() won the race; the frame was dropped
    }
    ++committed;
    commit_cv.notify_all();
    return ok;
  }

  /// Pair a delivered result with the metadata queued for it.
  void popMeta() {
    std::lock_guard<std::mutex> lk(mu);
    if (meta.empty()) return;  // cannot happen; costs nothing to be sure
    last_meta = meta.front();
    meta.pop_front();
  }

  /// One result by `next`, with its metadata. A picture that failed in a worker throws: it has
  /// left the detector as well, so its entry goes too, and the pictures after it keep their own.
  template <class Next>
  bool pull(Next next) {
    bool got;
    try {
      got = next();
    } catch (...) {
      popMeta();
      throw;
    }
    if (got) popMeta();
    return got;
  }

  /// finish() + join, idempotent and safe from the destructor.
  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stopping = true;
      input_done = true;
    }
    frames.close();
    wakeCommits();
    // The letterbox threads may be parked inside acquireSlot() on the detector's
    // own back-pressure, which closing our channel cannot reach.
    detect->finish();
    if (drain_thr.joinable()) drain_thr.join();
    for (auto& t : lb_thrs) {
      if (t.joinable()) t.join();
    }
  }
};

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

AsyncVideoDetectionPipeline::AsyncVideoDetectionPipeline(Engine& engine, PipelineConfig cfg,
                                                         VideoDecConfig dec,
                                                         VideoAsyncConfig vcfg) {
  auto detect = std::make_unique<AsyncDetectionPipeline>(engine, std::move(cfg), prepareOne(vcfg.async));
  vcfg = chooseThreads(std::move(vcfg), *detect);
  impl_ = std::make_unique<Impl>(std::move(detect), sizePool(dec, vcfg), vcfg);
}

AsyncVideoDetectionPipeline::AsyncVideoDetectionPipeline(const std::string& model_path,
                                                         PipelineConfig cfg, VideoDecConfig dec,
                                                         VideoAsyncConfig vcfg) {
  auto detect = std::make_unique<AsyncDetectionPipeline>(model_path, std::move(cfg), prepareOne(vcfg.async));
  vcfg = chooseThreads(std::move(vcfg), *detect);
  impl_ = std::make_unique<Impl>(std::move(detect), sizePool(dec, vcfg), vcfg);
}

AsyncVideoDetectionPipeline::~AsyncVideoDetectionPipeline() = default;

// ---------------------------------------------------------------------------
// Feeding
// ---------------------------------------------------------------------------

bool AsyncVideoDetectionPipeline::submit(const std::uint8_t* data, std::size_t size,
                                        int timeout_ms) {
  impl_->rethrow();
  if (impl_->finished || impl_->stopped()) return false;
  if (data == nullptr || size == 0) return true;
  // feed() returning false is the decoder's input queue being full. One bounded
  // attempt and the answer goes back to the caller, who is very possibly also
  // the only thread that can unblock us by draining a result.
  if (timeout_ms >= 0) return impl_->dec.feed(data, size, 0, timeout_ms);
  // Indefinite: sliced, so a failure on another thread or a shutdown ends the
  // wait instead of leaving this thread parked in MPP.
  while (!impl_->dec.feed(data, size, 0, kFeedSliceMs)) {
    impl_->rethrow();
    if (impl_->finished || impl_->stopped()) return false;
  }
  return true;
}

bool AsyncVideoDetectionPipeline::finished() const noexcept {
  if (impl_->finished) return true;
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->stopping;
}

// ---------------------------------------------------------------------------
// Draining
// ---------------------------------------------------------------------------

bool AsyncVideoDetectionPipeline::next(std::vector<Detection>& out) {
  impl_->rethrow();
  if (!impl_->pull([&] { return impl_->detect->next(out); })) {
    impl_->rethrow();  // a drain/letterbox failure ends the stream; say why
    return false;
  }
  return true;
}

bool AsyncVideoDetectionPipeline::tryNext(std::vector<Detection>& out) {
  impl_->rethrow();
  return impl_->pull([&] { return impl_->detect->tryNext(out); });
}

std::uint64_t AsyncVideoDetectionPipeline::lastPtsUs() const noexcept {
  return impl_->last_meta.pts_us;
}

std::uint64_t AsyncVideoDetectionPipeline::lastFrameIndex() const noexcept {
  return impl_->last_meta.index;
}

const LetterboxInfo& AsyncVideoDetectionPipeline::lastLetterbox() const noexcept {
  return impl_->detect->lastLetterbox();
}

void AsyncVideoDetectionPipeline::finish() {
  if (impl_->finished) return;
  impl_->finished = true;
  {
    // The drain thread reads this and switches from receive() to flush(), which
    // is what feeds the end-of-stream marker and releases the reorder tail. The
    // detector is NOT finished here: the frames still in the decoder have not
    // been submitted to it yet, and the letterbox thread finishes it once the
    // queue runs dry.
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->input_done = true;
  }
}

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------

int AsyncVideoDetectionPipeline::width() const noexcept { return impl_->dec.width(); }
int AsyncVideoDetectionPipeline::height() const noexcept { return impl_->dec.height(); }

std::uint64_t AsyncVideoDetectionPipeline::framesDecoded() const noexcept {
  return impl_->dec.framesDecoded();
}

bool AsyncVideoDetectionPipeline::usingExternalBuffers() const noexcept {
  return impl_->dec.usingExternalBuffers();
}

const PipelineConfig& AsyncVideoDetectionPipeline::config() const noexcept {
  return impl_->detect->config();
}

DetectHead AsyncVideoDetectionPipeline::head() const noexcept { return impl_->detect->head(); }

int AsyncVideoDetectionPipeline::workers() const noexcept { return impl_->detect->workers(); }

StageProfile AsyncVideoDetectionPipeline::profile() const {
  StageProfile p = impl_->detect->profile();  // preproc / infer / postproc / frames
  std::lock_guard<std::mutex> lk(impl_->prof_mu);
  p.decode_ms = impl_->decode_ms;
  return p;
}

}  // namespace rcdl

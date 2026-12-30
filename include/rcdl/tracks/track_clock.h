#pragma once

#include <cstdint>

namespace rcdl {

/// A stream's time, made to go forward. Two kinds of frames count as one frame, that is as long as
/// the last step that did advance (by a second at most), 1/30 s before there was one:
/// - one whose time has not advanced since the last one (a raw stream whose times are all the same, a
///   file that starts over, a camera that reconnects and counts from zero). The time goes on from there;
/// - one without a time: below zero, or a zero after a later time, which is what VideoFrame::ptsUs()
///   gives for a picture that came without one. The next frame with a time brings the clock to where
///   the times say it is, so nothing is counted twice; if it is there already, it stands still (a
///   microsecond a frame) until they have caught up. The first time after a beginning without times
///   is one frame too.
/// A jump forward is taken as it is.
class StreamClock {
 public:
  /// Take a frame's time, and get the time that goes on. Equal to `time_us` until the first frame
  /// whose time is missing or does not advance; a stream that begins without times begins at 0.
  std::int64_t advance(std::int64_t time_us) noexcept {
    if (time_us < 0 || (time_us == 0 && last_ > 0)) {
      if (started_) {
        now_ += step_;
        ahead_ += step_;
        ++unknown_;
      }
      started_ = true;
      return now_;
    }
    if (!started_) {
      now_ = time_us;
    } else if (last_ >= 0 && time_us > last_) {
      const std::int64_t step = time_us - last_, each = step / (unknown_ + 1);
      const std::int64_t go = step > ahead_ ? step - ahead_ : 1;
      now_ += go;
      ahead_ += go - step;
      if (each > 0 && each <= 1000000) step_ = each;  // (a longer one is a hole, not a frame)
    } else {
      now_ += step_;
      ahead_ = 0;
    }
    started_ = true;
    unknown_ = 0;
    last_ = time_us;
    return now_;
  }
  std::int64_t nowUs() const noexcept { return now_; }
  void reset() noexcept { *this = StreamClock(); }

 private:
  bool started_ = false;
  std::int64_t last_ = -1;    // the last frame's that had one
  std::int64_t now_ = 0, step_ = 33333;
  std::int64_t ahead_ = 0;    // how far now_ is before the time that last_ stands for
  std::int64_t unknown_ = 0;  // frames without a time since last_
};

}  // namespace rcdl

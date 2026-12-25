#pragma once

#include <cstdint>

namespace rcdl {

/// A stream's time, made to go forward. A time that has not advanced since the last one (a raw
/// stream without times, a file that starts over, a camera that reconnects and counts from zero)
/// counts as one frame: as long as the last step that did advance (by a second at most), 1/30 s
/// before there was one.
/// From then on the time goes on from there. A jump forward is taken as it is.
class StreamClock {
 public:
  /// Take a frame's time, and get the time that goes on. Equal to `time_us` until the first time
  /// that does not advance.
  std::int64_t advance(std::int64_t time_us) noexcept {
    if (!started_) {
      now_ = time_us;
    } else if (time_us > last_) {
      const std::int64_t step = time_us - last_;
      now_ += step;
      if (step <= 1000000) step_ = step;  // (a longer one is a hole, not a frame)
    } else {
      now_ += step_;
    }
    started_ = true;
    last_ = time_us;
    return now_;
  }
  std::int64_t nowUs() const noexcept { return now_; }
  void reset() noexcept { *this = StreamClock(); }

 private:
  bool started_ = false;
  std::int64_t last_ = 0, now_ = 0, step_ = 33333;
};

}  // namespace rcdl

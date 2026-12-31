// SPDX-License-Identifier: Apache-2.0
//
// Tracks as they come over a topic (vision_msgs/Detection2DArray, whose ids are strings), for the
// library, which wants numbers.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "rcdl/tracks/byte_tracker.h"
#include "rcdl/tracks/overlay.h"
#include "rcdl/tracks/track_clock.h"
#include "rclcpp/rclcpp.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace rcdl_ros {

/// A stamp in microseconds, the library's unit; -1, no time, for one that was never set (zero).
inline std::int64_t stampUs(const builtin_interfaces::msg::Time& t) {
  if (t.sec < 0 || (t.sec == 0 && t.nanosec == 0)) return -1;
  return std::int64_t(t.sec) * 1000000 + t.nanosec / 1000;
}

/// The upright rectangle around a box (which an oriented detector turns), as a track of the library's.
inline rcdl::Track uprightBox(const vision_msgs::msg::BoundingBox2D& b) {
  const double c = std::abs(std::cos(b.center.theta)), s = std::abs(std::sin(b.center.theta));
  const double w = 0.5 * (b.size_x * c + b.size_y * s), h = 0.5 * (b.size_x * s + b.size_y * c);
  const double x = b.center.position.x, y = b.center.position.y;
  rcdl::Track t{};
  t.x1 = float(x - w);
  t.y1 = float(y - h);
  t.x2 = float(x + w);
  t.y2 = float(y + h);
  return t;
}

/// A track's colour: the library's for a number (what its own overlay uses), else by the text.
inline std::uint32_t idColor(const std::string& id) {
  int n = 0;
  const auto r = std::from_chars(id.data(), id.data() + id.size(), n);
  if (r.ec == std::errc() && r.ptr == id.data() + id.size()) return rcdl::trackColor(n);
  return rcdl::trackColor(int(std::hash<std::string>()(id) % 99991));
}

/// Numbers for the ids of one tracks topic. An id is known until it has been missing for longer than
/// `forget_after_s`, as in the library's counters; after that, or from another publisher (a tracker that was
/// restarted and counts from 1 again), the same text is a new number.
class TrackIds {
 public:
  struct Sighting {
    std::string id;                          // the topic's
    vision_msgs::msg::Detection2D detection;
    std_msgs::msg::Header header;            // of the message it was in
    std::int64_t time_us = 0;                // on the clock's scale
  };

  explicit TrackIds(double forget_after_s = 2.0) : forget_us_(std::int64_t(forget_after_s * 1e6)) {}

  /// A message's tracks, numbered. Boxes without an id, or without finite numbers, are left out;
  /// `class_of` gives a detection's class a number.
  template <class ClassOf>
  std::vector<rcdl::Track> take(const vision_msgs::msg::Detection2DArray& m, const rclcpp::MessageInfo& info,
                                const ClassOf& class_of) {
    now_ = clock_.advance(stampUs(m.header.stamp));
    const auto& gid = info.get_rmw_message_info().publisher_gid.data;
    const std::string from(reinterpret_cast<const char*>(gid), sizeof gid);
    std::vector<rcdl::Track> out;
    std::set<int> here;
    for (const auto& d : m.detections) {
      if (d.id.empty()) continue;
      rcdl::Track t = uprightBox(d.bbox);
      if (!(std::isfinite(t.x1) && std::isfinite(t.y1) && std::isfinite(t.x2) && std::isfinite(t.y2))) continue;
      const auto key = std::make_pair(from, d.id);
      const auto known = numbers_.find(key);
      if (known != numbers_.end() && seen_.at(known->second).time_us >= now_ - forget_us_) {
        t.track_id = known->second;
      } else {
        t.track_id = next_;
        next_ = next_ == std::numeric_limits<int>::max() ? 1 : next_ + 1;
        numbers_[key] = t.track_id;
      }
      if (!here.insert(t.track_id).second) continue;  // (an id twice in one message: the first)
      t.class_id = class_of(d);
      t.score = d.results.empty() ? 0.0f : float(d.results[0].hypothesis.score);
      seen_[t.track_id] = {d.id, d, m.header, now_};
      out.push_back(t);
    }
    return out;
  }

  /// Drops what has been missing too long. After the library's update: its last events are about these.
  void forget() {
    for (auto it = numbers_.begin(); it != numbers_.end();)
      it = seen_.at(it->second).time_us < now_ - forget_us_ ? numbers_.erase(it) : std::next(it);
    for (auto it = seen_.begin(); it != seen_.end();)
      it = it->second.time_us < now_ - forget_us_ ? seen_.erase(it) : std::next(it);
  }

  const Sighting& at(int number) const { return seen_.at(number); }
  std::int64_t nowUs() const { return now_; }
  std::size_t size() const { return seen_.size(); }

 private:
  std::int64_t forget_us_, now_ = 0;
  rcdl::StreamClock clock_;
  int next_ = 1;
  std::map<std::pair<std::string, std::string>, int> numbers_;  // (publisher, id)
  std::map<int, Sighting> seen_;
};

}  // namespace rcdl_ros

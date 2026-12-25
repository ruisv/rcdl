// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::TrackCounter: counts tracked objects at lines and in zones. Tracks in on
// `tracks` (a vision_msgs/Detection2DArray whose detections have ids: the tracker node's, or
// another's), no pictures: it uses neither NPU nor frames and may run on any machine. Out on
// `track_events` (rcdl_msgs/TrackEvent, one per crossing, entry ...) and `track_counts`
// (rcdl_msgs/TrackCounts, latched). The service `~/reset` (std_srvs/Trigger) starts from zero.
// What counts as a crossing is the library's: rcdl::LineCounter and rcdl::ZoneCounter.
//
// Parameters:
//   lines, zones (string lists)     their names, e.g. ["gate"]; at least one
//   <name>.points (number list)     x, y of a line's two ends, or of a zone's corners, in pixels
//   anchor (string, bottom_center)  the point of a box that counts: bottom_center | center
//   margin (double, 0.05)           how far beyond the border it must be, in box sizes
//   forget_after (double, 2.0)      seconds a missing track is waited for
//   publish_period (double, 1.0)    seconds between two track_counts at least; 0: at every change
//   image_width, image_height (int, 0)  the picture's size, passed on in the messages; 0: not known
//   autostart (bool, true)
#include <cmath>
#include <memory>
#include <set>
#include <utility>

#include "node.hpp"
#include "rcdl/tracks/counting.h"
#include "rcdl_msgs/msg/track_counts.hpp"
#include "rcdl_msgs/msg/track_event.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "std_srvs/srv/trigger.hpp"
#include "tracks.hpp"

namespace rcdl_ros {

class TrackCounter : public ManagedNode {
 public:
  explicit TrackCounter(const rclcpp::NodeOptions& options) : ManagedNode("track_counter", options) {
    declare_parameter<std::vector<std::string>>("lines", std::vector<std::string>());
    declare_parameter<std::vector<std::string>>("zones", std::vector<std::string>());
    declare_parameter<std::string>("anchor", "bottom_center");
    const rcdl::CountingConfig d;
    declare_parameter<double>("margin", double(std::round(d.margin * 1e6) / 1e6));
    declare_parameter<double>("forget_after", d.forget_after_s);
    declare_parameter<double>("publish_period", 1.0);
    declare_parameter<int>("image_width", 0);
    declare_parameter<int>("image_height", 0);
    start();
  }

 private:
  using Event = rcdl_msgs::msg::TrackEvent;
  using Counts = rcdl_msgs::msg::TrackCounts;
  using Tracks = vision_msgs::msg::Detection2DArray;

  struct Line {
    std::string name;
    std::vector<vision_msgs::msg::Point2D> points;
    rcdl::LineCounter counter;
  };
  struct Zone {
    std::string name;
    std::vector<vision_msgs::msg::Point2D> points;
    rcdl::ZoneCounter counter;
  };
  struct Found {  // an event of the library's
    const std::string* name;
    std::uint8_t type;
    int track, cls;
    std::int64_t time_us;
    float x, y;
    double dwell;
  };

  /// `<name>.points`, whole numbers or not.
  std::vector<vision_msgs::msg::Point2D> points(const std::string& name, const char* what, std::size_t least,
                                                std::size_t most) {
    const std::string key = name + ".points";
    if (!has_parameter(key)) {
      rcl_interfaces::msg::ParameterDescriptor any;
      any.dynamic_typing = true;
      declare_parameter(key, rclcpp::ParameterValue(), any);
    }
    const rclcpp::Parameter p = get_parameter(key);
    std::vector<double> v;
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY) {
      v = p.as_double_array();
    } else if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY) {
      for (const std::int64_t i : p.as_integer_array()) v.push_back(double(i));
    }
    if (v.size() % 2 || v.size() / 2 < least || v.size() / 2 > most) {
      throw std::runtime_error("track_counter: " + key + " must be " + what);
    }
    std::vector<vision_msgs::msg::Point2D> out(v.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i].x = v[2 * i];
      out[i].y = v[2 * i + 1];
    }
    return out;
  }
  static rcdl::PointF point(const vision_msgs::msg::Point2D& p) { return {float(p.x), float(p.y)}; }

  void onConfigure() override {
    rcdl::CountingConfig cfg;
    const std::string anchor = get_parameter("anchor").as_string();
    if (anchor != "bottom_center" && anchor != "center")
      throw std::runtime_error("track_counter: anchor: bottom_center or center, not " + anchor);
    cfg.anchor = anchor == "center" ? rcdl::TrackAnchor::kCenter : rcdl::TrackAnchor::kBottomCenter;
    cfg.margin = float(get_parameter("margin").as_double());
    cfg.forget_after_s = forget_after_ = get_parameter("forget_after").as_double();
    period_ = get_parameter("publish_period").as_double();
    if (!(period_ >= 0 && period_ <= 86400)) throw std::runtime_error("track_counter: publish_period: seconds, 0 or more");
    const auto width = get_parameter("image_width").as_int(), height = get_parameter("image_height").as_int();
    if (width < 0 || height < 0 || width > 65535 || height > 65535)
      throw std::runtime_error("track_counter: image_width, image_height: pixels, or 0");
    width_ = std::uint32_t(width);
    height_ = std::uint32_t(height);

    std::set<std::string> names;
    const auto fresh = [&](const std::string& name) {
      if (name.empty()) throw std::runtime_error("track_counter: a line or zone without a name");
      if (!names.insert(name).second) throw std::runtime_error("track_counter: two lines or zones named " + name);
    };
    const std::vector<std::string> lines = get_parameter("lines").as_string_array();
    for (const std::string& name : lines) {
      fresh(name);
      const auto p = points(name, "four numbers: x, y of the line's two ends", 2, 2);
      try {
        lines_.push_back({name, p, rcdl::LineCounter(point(p[0]), point(p[1]), cfg)});
      } catch (const std::exception& e) {
        throw std::runtime_error("track_counter: " + name + ": " + e.what());
      }
    }
    const std::vector<std::string> zones = get_parameter("zones").as_string_array();
    for (const std::string& name : zones) {
      fresh(name);
      const auto p = points(name, "x, y of each corner, three corners or more", 3, 10000);
      std::vector<rcdl::PointF> polygon;
      for (const auto& q : p) polygon.push_back(point(q));
      try {
        zones_.push_back({name, p, rcdl::ZoneCounter(polygon, cfg)});
      } catch (const std::exception& e) {
        throw std::runtime_error("track_counter: " + name + ": " + e.what());
      }
    }
    if (names.empty())
      throw std::runtime_error("track_counter: nothing to count at: set `lines` or `zones`, and <name>.points");

    events_ = publisher<Event>("track_events", rclcpp::QoS(100).reliable());
    counts_ = publisher<Counts>("track_counts", rclcpp::QoS(1).reliable().transient_local());
    reset_ = create_service<std_srvs::srv::Trigger>(
        "~/reset", [this](const std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr r) {
          r->success = active();
          if (r->success) begin();
          else r->message = "the node is not active";
        });
  }

  void onActivate() override {
    received_.clear();  // (what was sent while there was no subscription is not lost)
    begin();
    // Through the middleware also inside one container: only there do messages have a number and a
    // publisher, by which lost ones and a restarted tracker are known.
    rclcpp::SubscriptionOptions options;
    options.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
    sub_ = create_subscription<Tracks>(
        "tracks", rclcpp::QoS(100).reliable(),
        [this](Tracks::ConstSharedPtr m, const rclcpp::MessageInfo& info) { onTracks(*m, info); }, options);
  }
  void onDeactivate() override {
    sub_.reset();
    if (dirty_) publishCounts();  // (what stays latched is complete)
    timer_.reset();
  }
  void onCleanup() override {
    sub_.reset();
    timer_.reset();
    reset_.reset();
    events_.reset();
    counts_.reset();
    lines_.clear();
    zones_.clear();
  }

  /// Count from zero, from now on.
  void begin() {
    for (Line& l : lines_) l.counter.reset();
    for (Zone& z : zones_) z.counter.reset();
    ids_ = TrackIds(forget_after_);
    classes_.clear();
    class_numbers_.clear();
    tally_.clear();
    inside_.clear();
    seq_ = 0;
    lost_ = 0;
    // (two resets within one tick of a simulated clock are two beginnings all the same)
    const rclcpp::Time t = now();
    since_ = since_.nanoseconds() < t.nanoseconds() ? t : rclcpp::Time(since_.nanoseconds() + 1, t.get_clock_type());
    header_ = std_msgs::msg::Header();
    header_.stamp = since_;
    publishCounts();
  }

  int classOf(const vision_msgs::msg::Detection2D& d) {
    const std::string name = d.results.empty() ? std::string() : d.results[0].hypothesis.class_id;
    const auto put = class_numbers_.try_emplace(name, int(classes_.size()));
    if (put.second) classes_.push_back(name);
    return put.first->second;
  }

  /// Messages the publisher sent between its last one here and this one: this node was held up for longer
  /// than its queue lasts (or the network was). True when `messages_lost` changes. (The middlewares' own
  /// message-lost event says nothing of a queue that overflows, neither Fast DDS's nor Cyclone's.)
  bool lostBefore(const rclcpp::MessageInfo& info) {
    const auto& i = info.get_rmw_message_info();
    if (i.publication_sequence_number == RMW_MESSAGE_INFO_SEQUENCE_NUMBER_UNSUPPORTED) {
      if (lost_ == -1) return false;
      lost_ = -1;
      RCLCPP_WARN(get_logger(), "this ROS middleware (%s) does not number its messages: tracks messages that are lost "
                  "while this node is held up go unnoticed", rmw_get_implementation_identifier());
      return true;
    }
    if (received_.size() > 100) received_.clear();  // (trackers restarted that often)
    const std::string from(reinterpret_cast<const char*>(i.publisher_gid.data), sizeof i.publisher_gid.data);
    const auto last = received_.try_emplace(from, i.publication_sequence_number);
    const std::uint64_t before = std::exchange(last.first->second, i.publication_sequence_number);
    if (last.second || i.publication_sequence_number <= before + 1) return false;
    const std::uint64_t n = i.publication_sequence_number - before - 1;
    lost_ += std::int64_t(n);
    RCLCPP_WARN(get_logger(),
                "%llu tracks messages were lost (%lld since counting began): this node was held up, or the network. "
                "What happened meanwhile may be missing from the counts",
                static_cast<unsigned long long>(n), static_cast<long long>(lost_));
    return true;
  }

  void onTracks(const Tracks& m, const rclcpp::MessageInfo& info) {
    const bool lost = lostBefore(info);
    const std::vector<rcdl::Track> tracks =
        ids_.take(m, info, [this](const vision_msgs::msg::Detection2D& d) { return classOf(d); });
    if (tracks.empty() && !m.detections.empty())
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000,
                           "detections without ids: `tracks` must come from a tracker, not from a detector");
    const std::int64_t time_us = stampUs(m.header.stamp);
    std::vector<Found> found;
    for (Line& l : lines_)
      for (const rcdl::LineCrossing& c : l.counter.update(tracks, time_us))
        found.push_back({&l.name, c.direction == rcdl::LineDirection::kIn ? Event::LINE_IN : Event::LINE_OUT, c.track_id,
                         c.class_id, c.time_us, c.x, c.y, std::numeric_limits<double>::quiet_NaN()});
    for (Zone& z : zones_)
      for (const rcdl::ZoneEvent& e : z.counter.update(tracks, time_us)) {
        const bool ends = e.type == rcdl::ZoneEventType::kLeft || e.type == rcdl::ZoneEventType::kVanished;
        found.push_back({&z.name, zoneType(e.type), e.track_id, e.class_id, e.time_us, e.x, e.y,
                         ends ? e.dwell_s : std::numeric_limits<double>::quiet_NaN()});
      }
    // In the order they happened, so that `inside` is right after each of them.
    std::stable_sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.time_us < b.time_us; });
    header_ = m.header;
    for (const Found& f : found) events_->publish(event(f, m.header));
    ids_.forget();
    if (lost || !found.empty()) changed();
  }

  static std::uint8_t zoneType(rcdl::ZoneEventType t) {
    switch (t) {
      case rcdl::ZoneEventType::kEntered: return Event::ZONE_ENTERED;
      case rcdl::ZoneEventType::kLeft: return Event::ZONE_LEFT;
      case rcdl::ZoneEventType::kAppeared: return Event::ZONE_APPEARED;
      case rcdl::ZoneEventType::kVanished: break;
    }
    return Event::ZONE_VANISHED;
  }

  std::unique_ptr<Event> event(const Found& f, const std_msgs::msg::Header& header) {
    const TrackIds::Sighting& s = ids_.at(f.track);
    auto e = std::make_unique<Event>();
    e->header = s.header;
    // The library's clock always goes forward; the stamps may have gone back. What holds on both is how
    // long before this message it was.
    e->time = f.type == Event::ZONE_VANISHED ? s.header.stamp : before(header.stamp, ids_.nowUs() - f.time_us);
    e->type = f.type;
    e->name = *f.name;
    e->track_id = s.id;
    e->class_id = classes_.at(std::size_t(f.cls));
    e->score = s.detection.results.empty() ? std::numeric_limits<double>::quiet_NaN()
                                           : s.detection.results[0].hypothesis.score;
    e->bbox = s.detection.bbox;
    e->position.x = f.x;
    e->position.y = f.y;
    e->dwell = f.dwell;
    e->count = ++tally_[{*f.name, f.type}];
    if (f.type == Event::LINE_IN || f.type == Event::LINE_OUT) {
      e->inside = -1;
    } else {
      const bool in = f.type == Event::ZONE_ENTERED || f.type == Event::ZONE_APPEARED;
      e->inside = inside_[*f.name] += in ? 1 : -1;
    }
    e->image_width = width_;
    e->image_height = height_;
    e->counting_since = since_;
    e->seq = ++seq_;
    return e;
  }
  static builtin_interfaces::msg::Time before(const builtin_interfaces::msg::Time& t, std::int64_t us) {
    const std::int64_t ns = std::max<std::int64_t>(0, std::int64_t(t.sec) * 1000000000 + t.nanosec - us * 1000);
    builtin_interfaces::msg::Time out;
    out.sec = std::int32_t(ns / 1000000000);
    out.nanosec = std::uint32_t(ns % 1000000000);
    return out;
  }

  /// The counts have changed: out with them now, or when `publish_period` is over.
  void changed() {
    dirty_ = true;
    if (timer_) return;
    const double wait = period_ - std::chrono::duration<double>(std::chrono::steady_clock::now() - published_).count();
    if (wait <= 0) {
      publishCounts();
      return;
    }
    timer_ = create_wall_timer(std::chrono::duration<double>(wait), [this] {
      const auto self = timer_;  // (it lives until this returns)
      timer_.reset();
      if (dirty_) publishCounts();
    });
  }

  void publishCounts() {
    auto m = std::make_unique<Counts>();
    m->header = header_;
    m->counting_since = since_;
    m->seq = seq_;
    m->messages_lost = lost_;
    m->image_width = width_;
    m->image_height = height_;
    for (const Line& l : lines_) {
      rcdl_msgs::msg::LineCount c;
      c.name = l.name;
      c.a = l.points[0];
      c.b = l.points[1];
      c.in_count = l.counter.counts().in;
      c.out_count = l.counter.counts().out;
      for (const auto& [cls, n] : l.counter.countsByClass()) {
        rcdl_msgs::msg::LineClassCount k;
        k.class_id = classes_.at(std::size_t(cls));
        k.in_count = n.in;
        k.out_count = n.out;
        c.classes.push_back(std::move(k));
      }
      byName(c.classes);
      m->lines.push_back(std::move(c));
    }
    const auto copy = [](auto& to, const rcdl::ZoneCounts& n) {
      to.entered = n.entered;
      to.left = n.left;
      to.appeared = n.appeared;
      to.vanished = n.vanished;
      to.inside = n.inside;
    };
    for (const Zone& z : zones_) {
      rcdl_msgs::msg::ZoneCount c;
      c.name = z.name;
      c.corners = z.points;
      copy(c, z.counter.counts());
      for (const auto& [cls, n] : z.counter.countsByClass()) {
        rcdl_msgs::msg::ZoneClassCount k;
        k.class_id = classes_.at(std::size_t(cls));
        copy(k, n);
        c.classes.push_back(std::move(k));
      }
      byName(c.classes);
      m->zones.push_back(std::move(c));
    }
    counts_->publish(std::move(m));
    dirty_ = false;
    published_ = std::chrono::steady_clock::now();
  }
  template <class T>
  static void byName(std::vector<T>& v) {
    std::sort(v.begin(), v.end(), [](const T& a, const T& b) { return a.class_id < b.class_id; });
  }

  double forget_after_ = 2.0, period_ = 1.0;
  std::uint32_t width_ = 0, height_ = 0;
  std::vector<Line> lines_;
  std::vector<Zone> zones_;
  TrackIds ids_;
  std::vector<std::string> classes_;  // by the number the library knows them by
  std::map<std::string, int> class_numbers_;
  std::map<std::pair<std::string, std::uint8_t>, std::int64_t> tally_;
  std::map<std::string, std::int64_t> inside_;
  std::uint64_t seq_ = 0;
  std::map<std::string, std::uint64_t> received_;  // by publisher: the number of its last message
  std::int64_t lost_ = 0;
  rclcpp::Time since_{0, 0, RCL_ROS_TIME};
  std_msgs::msg::Header header_;
  bool dirty_ = false;
  std::chrono::steady_clock::time_point published_;
  rclcpp::Publisher<Event>::SharedPtr events_;
  rclcpp::Publisher<Counts>::SharedPtr counts_;
  rclcpp::Subscription<Tracks>::SharedPtr sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::TrackCounter)

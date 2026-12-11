// SPDX-License-Identifier: Apache-2.0
#include "rcdl_transport/subscriber.hpp"

#include <unistd.h>

#include "rcdl_transport/channel.hpp"

namespace rcdl_transport {

using namespace std::chrono_literals;

// One publisher's channel, as this subscriber reaches it.
struct FrameSubscriber::Source {
  std::shared_ptr<detail::Server> local_server;  // in this process: frames come through `local`
  std::shared_ptr<detail::LocalSink> local;
  std::shared_ptr<detail::Client> client;        // in another process
  bool failed = false;
};

namespace {
// A frame from another process: the descriptor is this process's own; closing it and telling
// the publisher are what letting go of the frame means.
struct Remote {
  int fd;
  std::uint64_t token;
  std::shared_ptr<detail::Client> client;
  ~Remote() {
    ::close(fd);
    client->release(token);
  }
};
}  // namespace

FrameSubscriber::FrameSubscriber(NodeInterfaces node, const std::string& topic, const rclcpp::QoS& qos,
                                 Callback callback, Mode mode, rclcpp::CallbackGroup::SharedPtr group)
    : node_(std::move(node)), topic_(topic), qos_(qos), callback_(std::move(callback)), mode_(mode),
      group_(std::move(group)) {
  // (by these names the graph is asked who publishes: a remapped topic is asked for by its new name)
  ref_name_ = node_.get_node_topics_interface()->resolve_topic_name(topic_ + "/rcdl");
  plain_name_ = node_.get_node_topics_interface()->resolve_topic_name(topic_);
  rclcpp::SubscriptionOptions so;
  so.callback_group = group_;
  if (mode_ != Mode::kPlain)
    ref_sub_ = rclcpp::create_subscription<rcdl_msgs::msg::FrameRef>(
        node_, topic_ + "/rcdl", qos_, [this](rcdl_msgs::msg::FrameRef::ConstSharedPtr ref) { onRef(std::move(ref)); },
        so);
  if (mode_ == Mode::kPlain) remote_only_ = true;
  choose();
  if (mode_ == Mode::kAuto)
    timer_ = rclcpp::create_wall_timer(500ms, [this] { choose(); }, group_, node_.get_node_base_interface().get(),
                                       node_.get_node_timers_interface().get());
}

FrameSubscriber::FrameSubscriber(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos,
                                 Callback callback, Mode mode, rclcpp::CallbackGroup::SharedPtr group)
    : FrameSubscriber(NodeInterfaces(*node), topic, qos, std::move(callback), mode, std::move(group)) {}

FrameSubscriber::~FrameSubscriber() = default;

// The plain image topic is subscribed only while no FramePublisher on this machine offers the
// frames themselves: a publisher copies pixels into it for as long as anybody listens.
void FrameSubscriber::choose() {
  bool want_plain = mode_ == Mode::kPlain;
  if (mode_ == Mode::kAuto) {
    try {
      const auto graph = node_.get_node_graph_interface();
      want_plain = remote_only_ || (graph->count_publishers(ref_name_) == 0 && graph->count_publishers(plain_name_) > 0);
    } catch (const std::exception&) {
      return;  // (the node is shutting down: its graph can no longer be asked, and nothing is left to choose)
    }
  }
  if (want_plain && !plain_sub_) {
    rclcpp::SubscriptionOptions so;
    so.callback_group = group_;
    plain_sub_ = rclcpp::create_subscription<sensor_msgs::msg::Image>(
        node_, topic_, qos_,
        [this](sensor_msgs::msg::Image::ConstSharedPtr img) {
          if (FramePtr f = makeFrame(std::move(img))) {
            ++plain_;
            callback_(std::move(f));
          }
        },
        so);
  } else if (!want_plain && plain_sub_) {
    plain_sub_.reset();
  }
}

void FrameSubscriber::onRef(rcdl_msgs::msg::FrameRef::ConstSharedPtr ref) {
  if (ref->host != hostId()) {  // its buffer is on another machine: the plain image instead
    if (!remote_only_ && mode_ == Mode::kAuto) {
      remote_only_ = true;
      choose();
    }
    return;
  }
  if (remote_only_ && mode_ == Mode::kAuto) {
    remote_only_ = false;
    choose();
  }
  std::shared_ptr<Source> src;
  {
    std::lock_guard<std::mutex> g(mu_);
    auto& slot = sources_[ref->endpoint];
    if (slot && slot->client && !slot->client->alive()) slot.reset();  // (its publisher went away)
    if (!slot) {
      slot = std::make_shared<Source>();
      const std::size_t depth = std::max<std::size_t>(2, qos_.depth() + 1);
      if ((slot->local_server = detail::Server::find(ref->endpoint))) {
        slot->local = std::make_shared<detail::LocalSink>(depth);
        slot->local_server->attach(slot->local);
      } else {
        try {
          slot->client = detail::Client::connect(ref->endpoint, depth);
        } catch (const std::exception& e) {
          slot->failed = true;
          RCLCPP_WARN(node_.get_node_logging_interface()->get_logger(), "%s", e.what());
        }
      }
      ++missed_;  // (this frame was sent before the channel knew of this subscriber)
      return;
    }
    src = slot;
  }
  if (src->failed) return;

  auto frame = std::make_shared<Frame>();
  frame->header = ref->header;
  rcdl::ImageView& v = frame->view;
  if (src->local) {
    FramePtr same;
    std::vector<FramePtr> stale;
    if (!src->local->take(ref->token, 0, same, stale)) {
      ++missed_;
      return;
    }
    ++zero_copy_;
    callback_(std::move(same));
    return;
  }
  const int fd = src->client->take(ref->token, 20);
  if (fd < 0) {
    ++missed_;
    return;
  }
  v.fd = fd;
  v.width = int(ref->width);
  v.height = int(ref->height);
  v.wstride = int(ref->wstride);
  v.hstride = int(ref->hstride);
  v.format = formatFromName(ref->format);
  // (from a publisher that does not say: what the frame's own default says, studio / BT.601)
  v.yuv_range = ref->yuv_range == "full" ? rcdl::YuvRange::kAsIs
                : ref->yuv_range == "studio" ? rcdl::YuvRange::kStudioToFull
                                             : rcdl::YuvRange::kAuto;
  v.yuv_matrix = ref->yuv_matrix == "bt709" ? rcdl::YuvMatrix::kBt709
                 : ref->yuv_matrix == "bt601" ? rcdl::YuvMatrix::kBt601
                                              : rcdl::YuvMatrix::kAuto;
  v.size = ref->size;
  v.below4g = ref->below_4g;
  frame->owner = std::shared_ptr<Remote>(new Remote{fd, ref->token, src->client});
  ++zero_copy_;
  callback_(std::move(frame));
}

}  // namespace rcdl_transport

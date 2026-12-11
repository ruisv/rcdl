// SPDX-License-Identifier: Apache-2.0
#include "rcdl_transport/publisher.hpp"

#include "rcdl_transport/channel.hpp"

namespace rcdl_transport {

FramePublisher::FramePublisher(NodeInterfaces node, const std::string& topic, const rclcpp::QoS& qos)
    : FramePublisher(std::move(node), topic, qos, Options()) {}

FramePublisher::FramePublisher(NodeInterfaces node, const std::string& topic, const rclcpp::QoS& qos,
                               const Options& options)
    : logger_(node.get_node_logging_interface()->get_logger()),
      clock_(node.get_node_clock_interface()->get_clock()),
      server_(detail::Server::create(options.max_held)) {
  ref_pub_ = rclcpp::create_publisher<rcdl_msgs::msg::FrameRef>(node, topic + "/rcdl", qos);
  if (options.plain) plain_pub_ = rclcpp::create_publisher<sensor_msgs::msg::Image>(node, topic, qos);
}

FramePublisher::FramePublisher(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos)
    : FramePublisher(NodeInterfaces(*node), topic, qos, Options()) {}

FramePublisher::FramePublisher(rclcpp::Node* node, const std::string& topic, const rclcpp::QoS& qos,
                               const Options& options)
    : FramePublisher(NodeInterfaces(*node), topic, qos, options) {}

FramePublisher::~FramePublisher() = default;

std::size_t FramePublisher::subscribers() const {
  return ref_pub_->get_subscription_count() + (plain_pub_ ? plain_pub_->get_subscription_count() : 0);
}

std::size_t FramePublisher::held() const { return server_->held(); }

void FramePublisher::forget() { server_->forget(); }

void FramePublisher::publish(const FramePtr& frame) {
  const std::uint64_t token = ++token_;
  if (ref_pub_->get_subscription_count() > 0) {
    // The buffer first, so that it is there when the reference arrives.
    server_->send(token, frame);
    auto ref = std::make_unique<rcdl_msgs::msg::FrameRef>();
    const rcdl::ImageView& v = frame->view;
    ref->header = frame->header;
    ref->width = std::uint32_t(v.width);
    ref->height = std::uint32_t(v.height);
    ref->wstride = std::uint32_t(v.effWStride());
    ref->hstride = std::uint32_t(v.effHStride());
    ref->format = rcdl::formatName(v.format);
    ref->yuv_range = rcdl::yuvRangeName(v.yuv_range);
    ref->yuv_matrix = rcdl::yuvMatrixName(v.yuv_matrix);
    ref->size = v.bytes();
    ref->below_4g = v.below4g;
    ref->token = token;
    ref->endpoint = server_->endpoint();
    ref->host = hostId();
    ref_pub_->publish(std::move(ref));
  }
  if (plain_pub_ && plain_pub_->get_subscription_count() > 0) {
    auto img = std::make_unique<sensor_msgs::msg::Image>();
    try {
      toImage(frame, *img);
      plain_pub_->publish(std::move(img));
    } catch (const std::exception& e) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "%s", e.what());
    }
  }
}

}  // namespace rcdl_transport

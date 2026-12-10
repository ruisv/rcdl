// SPDX-License-Identifier: Apache-2.0
//
// Every RCDL node is a managed (lifecycle) node that starts itself unless told
// not to: ManagedNode.
#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>

#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

namespace rcdl_ros {

/// A managed node (ROS 2 lifecycle). Its parameters are declared when it is made; `configure`
/// reads them and takes what the node needs (a model, a device, a file), `activate` starts
/// the frames through it, `deactivate` stops them, `cleanup` lets go of what configure took.
///
/// With `autostart` (the default) the node configures and activates itself as it starts, and
/// a failure there ends it with the message (as a plain node's constructor would). With
/// autostart:=false it waits in `unconfigured` for a lifecycle manager or `ros2 lifecycle set`.
class ManagedNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  using Return = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  ~ManagedNode() override {
    get_node_base_interface()->get_context()->remove_pre_shutdown_callback(pre_shutdown_);
    finalize();  // (destroyed while ROS goes on: unloaded from a container)
  }

 protected:
  ManagedNode(const std::string& name, const rclcpp::NodeOptions& options)
      : LifecycleNode(name, options), autostart_(declare_parameter<bool>("autostart", true)) {
    // When ROS shuts down (Ctrl-C), the lifecycle is brought to its end, `finalized`, while the
    // transition can still be published. (A LifecycleNode left active says at its destruction that
    // it was not shut down; and after the shutdown its transition cannot be published.)
    pre_shutdown_ = get_node_base_interface()->get_context()->add_pre_shutdown_callback([this] { finalize(); });
  }

  /// The last line of the node's own constructor.
  void start() {
    if (!autostart_) {
      RCLCPP_INFO(get_logger(), "autostart is off: waiting to be configured and activated");
      return;
    }
    using S = lifecycle_msgs::msg::State;
    if (configure().id() != S::PRIMARY_STATE_INACTIVE || activate().id() != S::PRIMARY_STATE_ACTIVE)
      throw std::runtime_error(error_.empty() ? std::string(get_name()) + ": could not start" : error_);
  }

  bool active() { return get_current_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE; }

  virtual void onConfigure() = 0;
  virtual void onActivate() = 0;
  virtual void onDeactivate() = 0;
  virtual void onCleanup() = 0;

  /// A plain publisher. (The node's results only come while it is active: nothing needs a
  /// lifecycle publisher's gate, nor its warning for each message sent while inactive.)
  template <class T>
  typename rclcpp::Publisher<T>::SharedPtr publisher(const std::string& topic, const rclcpp::QoS& qos) {
    return rclcpp::create_publisher<T>(*this, topic, qos);
  }

 private:
  Return run(const char* step, const std::function<void()>& f) {
    try {
      f();
      return Return::SUCCESS;
    } catch (const std::exception& e) {
      error_ = e.what();
      RCLCPP_ERROR(get_logger(), "%s: %s", step, e.what());
      return Return::FAILURE;
    }
  }
  Return on_configure(const rclcpp_lifecycle::State&) override {
    const Return r = run("configure", [this] { onConfigure(); });
    if (r != Return::SUCCESS) run("cleanup", [this] { onCleanup(); });  // (what configure had taken)
    return r;
  }
  Return on_activate(const rclcpp_lifecycle::State&) override { return run("activate", [this] { onActivate(); }); }
  Return on_deactivate(const rclcpp_lifecycle::State&) override {
    return run("deactivate", [this] { onDeactivate(); });
  }
  Return on_cleanup(const rclcpp_lifecycle::State&) override { return run("cleanup", [this] { onCleanup(); }); }
  // To `finalized` without calling into the node's own part: it lets go of what it holds as it is
  // destroyed (here it is gone already, or its frames may be in flight on executor threads).
  void finalize() noexcept {
    std::lock_guard<std::mutex> g(finalize_mu_);
    finalizing_ = true;
    try {
      if (get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_FINALIZED) shutdown();
    } catch (...) {
    }
  }

  Return on_shutdown(const rclcpp_lifecycle::State& from) override {
    if (finalizing_) return Return::SUCCESS;
    using S = lifecycle_msgs::msg::State;
    if (from.id() == S::PRIMARY_STATE_ACTIVE) run("deactivate", [this] { onDeactivate(); });
    if (from.id() != S::PRIMARY_STATE_UNCONFIGURED) run("cleanup", [this] { onCleanup(); });
    return Return::SUCCESS;
  }
  Return on_error(const rclcpp_lifecycle::State&) override {
    if (finalizing_) return Return::SUCCESS;
    // (a transition threw past run(): stop and let go of everything; the node is unconfigured after)
    run("deactivate", [this] { onDeactivate(); });
    run("cleanup", [this] { onCleanup(); });
    return Return::SUCCESS;
  }

  bool autostart_;
  std::atomic<bool> finalizing_{false};
  std::mutex finalize_mu_;
  rclcpp::PreShutdownCallbackHandle pre_shutdown_;
  std::string error_;
};

}  // namespace rcdl_ros

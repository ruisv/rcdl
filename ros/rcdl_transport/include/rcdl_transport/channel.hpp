// SPDX-License-Identifier: Apache-2.0
//
// How a frame's buffer reaches a subscriber on the same machine, beside the
// small FrameRef message on the topic. Internal to rcdl_transport: nodes use
// FramePublisher and FrameSubscriber.
//
// A publisher has a channel: a Unix socket (SOCK_SEQPACKET, an abstract name)
// it listens on. Per frame, every connected subscriber gets one packet, the
// frame's token with the dma-buf's descriptor attached (SCM_RIGHTS), and sends
// the token back once it is done with the frame. Until then the publisher
// keeps the frame, so that a decoder does not write the next picture into a
// buffer somebody still reads. A subscriber in the publisher's own process
// skips the socket: it is handed the frame object itself.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rcdl_transport/frame.hpp"

namespace rcdl_transport::detail {

/// Frames (or their descriptors) that arrived ahead of their FrameRef, by token.
template <class T>
class Arrivals {
 public:
  explicit Arrivals(std::size_t depth) : depth_(depth) {}
  /// Adds one; returns those pushed out by newer arrivals (never claimed).
  std::vector<T> push(std::uint64_t token, T value) {
    std::vector<T> dropped;
    std::lock_guard<std::mutex> g(mu_);
    q_.emplace_back(token, std::move(value));
    while (q_.size() > depth_) {
      dropped.push_back(std::move(q_.front().second));
      q_.pop_front();
    }
    cv_.notify_all();
    return dropped;
  }
  /// Takes `token`, waiting up to wait_ms for it; older ones are returned in `stale`.
  bool take(std::uint64_t token, int wait_ms, T& out, std::vector<T>& stale) {
    std::unique_lock<std::mutex> g(mu_);
    auto have = [&] {
      for (const auto& e : q_)
        if (e.first == token) return true;
      return false;
    };
    if (!cv_.wait_for(g, std::chrono::milliseconds(wait_ms), have)) return false;
    while (!q_.empty() && q_.front().first != token) {
      stale.push_back(std::move(q_.front().second));
      q_.pop_front();
    }
    out = std::move(q_.front().second);
    q_.pop_front();
    return true;
  }
  std::vector<T> clear() {
    std::vector<T> all;
    std::lock_guard<std::mutex> g(mu_);
    for (auto& e : q_) all.push_back(std::move(e.second));
    q_.clear();
    return all;
  }

 private:
  std::size_t depth_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::pair<std::uint64_t, T>> q_;
};

using LocalSink = Arrivals<FramePtr>;

/// The publisher's side.
class Server {
 public:
  /// `max_held`: frames one subscriber in another process may hold at once;
  /// past it, its oldest is taken back (it keeps its descriptor, but the
  /// buffer may be written again).
  explicit Server(std::size_t max_held);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  const std::string& endpoint() const { return endpoint_; }
  /// Hands the frame to every subscriber: the object to those in this
  /// process, its descriptor to the others. Returns how many got it.
  std::size_t send(std::uint64_t token, const FramePtr& frame);
  std::size_t subscribers() const;
  /// Frames kept for subscribers in other processes right now.
  std::size_t held() const;
  /// Lets go of every frame kept here or waiting, unclaimed, at a subscriber
  /// in this process (the frames' maker is about to give their buffers up).
  void forget();

  /// A subscriber in this process: frames go to `sink` while it lives.
  void attach(const std::shared_ptr<LocalSink>& sink);
  /// The server of `endpoint` when it is in this process.
  static std::shared_ptr<Server> find(const std::string& endpoint);
  static std::shared_ptr<Server> create(std::size_t max_held);

 private:
  void loop();
  void dropClient(int fd);
  struct Client {
    std::deque<std::uint64_t> held;  // tokens it has not given back, oldest first
  };
  std::string endpoint_;
  std::size_t max_held_;
  int listen_fd_ = -1, wake_fd_ = -1;
  std::atomic<bool> stop_{false};
  mutable std::mutex mu_;
  std::map<int, Client> clients_;
  std::map<std::uint64_t, std::pair<FramePtr, int>> frames_;  // token -> the frame, its holders
  std::vector<std::weak_ptr<LocalSink>> local_;
  std::thread thread_;
};

/// A subscriber's connection to a publisher in another process.
class Client : public std::enable_shared_from_this<Client> {
 public:
  /// Connects; throws std::runtime_error when nobody listens there.
  static std::shared_ptr<Client> connect(const std::string& endpoint, std::size_t depth);
  ~Client();
  /// The descriptor that came for `token` (the caller's to close), or -1.
  int take(std::uint64_t token, int wait_ms);
  /// Tells the publisher this subscriber is done with the frame.
  void release(std::uint64_t token);
  bool alive() const { return !dead_; }

 private:
  explicit Client(std::size_t depth) : arrivals_(depth ? depth : 1) {}
  void loop();
  int fd_ = -1;
  std::atomic<bool> stop_{false}, dead_{false};
  Arrivals<std::pair<std::uint64_t, int>> arrivals_;
  std::mutex send_mu_;
  std::thread thread_;
};

}  // namespace rcdl_transport::detail

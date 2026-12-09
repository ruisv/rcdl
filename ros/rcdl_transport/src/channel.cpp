// SPDX-License-Identifier: Apache-2.0
#include "rcdl_transport/channel.hpp"

#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace rcdl_transport::detail {
namespace {

// An abstract socket name: nothing on the file system, gone with the process.
socklen_t address(const std::string& endpoint, sockaddr_un& a) {
  std::memset(&a, 0, sizeof a);
  a.sun_family = AF_UNIX;
  const std::size_t n = std::min(endpoint.size(), sizeof a.sun_path - 2);
  std::memcpy(a.sun_path + 1, endpoint.data(), n);
  return socklen_t(offsetof(sockaddr_un, sun_path) + 1 + n);
}

std::mutex g_mu;
std::map<std::string, std::weak_ptr<Server>> g_servers;
std::atomic<unsigned> g_serial{0};

}  // namespace

// ---- Server ------------------------------------------------------------------------

std::shared_ptr<Server> Server::create(std::size_t max_held) {
  auto s = std::make_shared<Server>(max_held);
  std::lock_guard<std::mutex> g(g_mu);
  g_servers[s->endpoint()] = s;
  return s;
}

std::shared_ptr<Server> Server::find(const std::string& endpoint) {
  std::lock_guard<std::mutex> g(g_mu);
  const auto it = g_servers.find(endpoint);
  return it == g_servers.end() ? nullptr : it->second.lock();
}

Server::Server(std::size_t max_held) : max_held_(std::max<std::size_t>(1, max_held)) {
  endpoint_ = "rcdl_frames/" + std::to_string(::getpid()) + "/" + std::to_string(g_serial++);
  listen_fd_ = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (listen_fd_ < 0) throw std::runtime_error(std::string("rcdl_transport: socket: ") + std::strerror(errno));
  sockaddr_un a;
  const socklen_t len = address(endpoint_, a);
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&a), len) || ::listen(listen_fd_, 16)) {
    const int e = errno;
    ::close(listen_fd_);
    throw std::runtime_error(std::string("rcdl_transport: frame channel: ") + std::strerror(e));
  }
  wake_fd_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  thread_ = std::thread([this] { loop(); });
}

Server::~Server() {
  stop_ = true;
  std::uint64_t one = 1;
  if (::write(wake_fd_, &one, sizeof one) < 0) {
  }
  if (thread_.joinable()) thread_.join();
  for (auto& c : clients_) ::close(c.first);
  ::close(listen_fd_);
  ::close(wake_fd_);
  std::lock_guard<std::mutex> g(g_mu);
  g_servers.erase(endpoint_);
}

void Server::attach(const std::shared_ptr<LocalSink>& sink) {
  std::lock_guard<std::mutex> g(mu_);
  local_.push_back(sink);
}

std::size_t Server::subscribers() const {
  std::lock_guard<std::mutex> g(mu_);
  std::size_t n = clients_.size();
  for (const auto& w : local_) n += !w.expired();
  return n;
}

std::size_t Server::held() const {
  std::lock_guard<std::mutex> g(mu_);
  return frames_.size();
}

std::size_t Server::send(std::uint64_t token, const FramePtr& frame) {
  std::size_t reached = 0;
  std::lock_guard<std::mutex> g(mu_);
  for (auto it = local_.begin(); it != local_.end();) {
    if (auto sink = it->lock()) {
      sink->push(token, frame);  // (what it pushes out is simply let go)
      ++reached;
      ++it;
    } else {
      it = local_.erase(it);
    }
  }
  if (frame->view.fd < 0) return reached;  // (host memory: other processes take the plain image topic)
  int holders = 0;
  for (auto& c : clients_) {
    msghdr msg{};
    iovec iov{&token, sizeof token};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    char control[CMSG_SPACE(sizeof(int))] = {};
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    cmsghdr* cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cm), &frame->view.fd, sizeof(int));
    // Never wait for a subscriber: one that does not keep up misses this frame.
    if (::sendmsg(c.first, &msg, MSG_DONTWAIT | MSG_NOSIGNAL) != ssize_t(sizeof token)) continue;
    c.second.held.push_back(token);
    ++holders;
    ++reached;
    while (c.second.held.size() > max_held_) {  // it holds too many: its oldest is taken back
      const auto f = frames_.find(c.second.held.front());
      c.second.held.pop_front();
      if (f != frames_.end() && --f->second.second <= 0) frames_.erase(f);
    }
  }
  if (holders) frames_[token] = {frame, holders};
  return reached;
}

void Server::forget() {
  std::lock_guard<std::mutex> g(mu_);
  frames_.clear();
  for (auto& c : clients_) c.second.held.clear();
  for (auto& w : local_)
    if (auto sink = w.lock()) sink->clear();
}

void Server::dropClient(int fd) {
  const auto it = clients_.find(fd);
  if (it == clients_.end()) return;
  for (std::uint64_t t : it->second.held) {
    const auto f = frames_.find(t);
    if (f != frames_.end() && --f->second.second <= 0) frames_.erase(f);
  }
  clients_.erase(it);
  ::close(fd);
}

void Server::loop() {
  std::vector<pollfd> fds;
  while (!stop_) {
    fds.clear();
    fds.push_back({listen_fd_, POLLIN, 0});
    fds.push_back({wake_fd_, POLLIN, 0});
    {
      std::lock_guard<std::mutex> g(mu_);
      for (const auto& c : clients_) fds.push_back({c.first, POLLIN, 0});
    }
    if (::poll(fds.data(), fds.size(), 500) <= 0) continue;
    if (fds[0].revents & POLLIN) {
      const int c = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
      if (c >= 0) {
        std::lock_guard<std::mutex> g(mu_);
        clients_[c];
      }
    }
    for (std::size_t i = 2; i < fds.size(); ++i) {
      if (!fds[i].revents) continue;
      std::uint64_t tokens[64];
      const ssize_t r = ::recv(fds[i].fd, tokens, sizeof tokens, MSG_DONTWAIT);  // tokens given back
      std::lock_guard<std::mutex> g(mu_);
      if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR) || (fds[i].revents & (POLLHUP | POLLERR) && r <= 0)) {
        dropClient(fds[i].fd);
        continue;
      }
      const auto c = clients_.find(fds[i].fd);
      if (c == clients_.end()) continue;
      for (ssize_t k = 0; k < r / ssize_t(sizeof(std::uint64_t)); ++k) {
        auto& held = c->second.held;
        const auto h = std::find(held.begin(), held.end(), tokens[k]);
        if (h == held.end()) continue;  // (already taken back)
        held.erase(h);
        const auto f = frames_.find(tokens[k]);
        if (f != frames_.end() && --f->second.second <= 0) frames_.erase(f);
      }
    }
  }
}

// ---- Client ------------------------------------------------------------------------

std::shared_ptr<Client> Client::connect(const std::string& endpoint, std::size_t depth) {
  std::shared_ptr<Client> c(new Client(depth));
  c->fd_ = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (c->fd_ < 0) throw std::runtime_error(std::string("rcdl_transport: socket: ") + std::strerror(errno));
  sockaddr_un a;
  const socklen_t len = address(endpoint, a);
  if (::connect(c->fd_, reinterpret_cast<sockaddr*>(&a), len)) {
    const int e = errno;
    ::close(c->fd_);
    c->fd_ = -1;
    throw std::runtime_error("rcdl_transport: frame channel " + endpoint + ": " + std::strerror(e));
  }
  Client* raw = c.get();
  c->thread_ = std::thread([raw] { raw->loop(); });
  return c;
}

Client::~Client() {
  stop_ = true;
  if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
  if (thread_.joinable()) thread_.join();
  for (auto& e : arrivals_.clear()) ::close(e.second);
  if (fd_ >= 0) ::close(fd_);
}

void Client::loop() {
  while (!stop_) {
    std::uint64_t token = 0;
    msghdr msg{};
    iovec iov{&token, sizeof token};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    char control[CMSG_SPACE(sizeof(int))] = {};
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    const ssize_t r = ::recvmsg(fd_, &msg, MSG_CMSG_CLOEXEC);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) break;  // the publisher is gone
    int fd = -1;
    for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm))
      if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) std::memcpy(&fd, CMSG_DATA(cm), sizeof(int));
    if (r != ssize_t(sizeof token) || fd < 0) {
      if (fd >= 0) ::close(fd);
      continue;
    }
    for (auto& old : arrivals_.push(token, {token, fd})) {  // never asked for: back they go
      ::close(old.second);
      release(old.first);
    }
  }
  dead_ = true;
}

int Client::take(std::uint64_t token, int wait_ms) {
  std::pair<std::uint64_t, int> got{0, -1};
  std::vector<std::pair<std::uint64_t, int>> stale;
  const bool ok = arrivals_.take(token, wait_ms, got, stale);
  for (auto& s : stale) {
    ::close(s.second);
    release(s.first);
  }
  return ok ? got.second : -1;
}

void Client::release(std::uint64_t token) {
  std::lock_guard<std::mutex> g(send_mu_);
  if (fd_ >= 0 && !dead_) {
    if (::send(fd_, &token, sizeof token, MSG_NOSIGNAL | MSG_DONTWAIT) < 0) {
    }
  }
}

}  // namespace rcdl_transport::detail

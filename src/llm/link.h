// SPDX-License-Identifier: Apache-2.0
//
// A TCP connection between the two boards of a split language model
// (LoadOptions::front / front_layers): whole reads and writes, errors as
// LinkError.
#pragma once

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>

#include "rcdl/core/status.h"

namespace rcdl::llm {

/// The connection failed (as opposed to the other board refusing a request).
class LinkError : public Error {
 public:
  explicit LinkError(const std::string& what) : Error(-EPIPE, "RCDL llm: " + what) {}
};

class Link {
 public:
  Link() = default;
  Link(const Link&) = delete;
  Link& operator=(const Link&) = delete;
  ~Link() { close(); }

  bool isOpen() const { return fd_ >= 0; }

  /// Connects to "host:port". A read that waits longer than read_timeout_s fails.
  void connect(const std::string& address, int read_timeout_s) {
    close();
    const size_t c = address.rfind(':');
    if (c == std::string::npos || c == 0 || c + 1 == address.size())
      throw LinkError("the other board's address is host:port, not \"" + address + "\"");
    addrinfo hints{}, *ai = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(address.substr(0, c).c_str(), address.substr(c + 1).c_str(), &hints, &ai) || !ai)
      throw LinkError("cannot resolve " + address);
    int err = 0;
    for (addrinfo* a = ai; a; a = a->ai_next) {
      fd_ = ::socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
      if (fd_ < 0) continue;
      timeval tv{5, 0};  // (connecting, and every send)
      setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
      if (::connect(fd_, a->ai_addr, a->ai_addrlen) == 0) break;
      err = errno;
      ::close(fd_);
      fd_ = -1;
    }
    freeaddrinfo(ai);
    if (fd_ < 0) throw LinkError("cannot connect to " + address + ": " + std::strerror(err));
    timeval tv{read_timeout_s, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    tune();
  }

  /// A listening socket on host:port ("" or "0.0.0.0": every address).
  static int listenOn(const std::string& host, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) throw LinkError(std::string("socket: ") + std::strerror(errno));
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0") {
      a.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
      ::close(fd);
      throw LinkError("listen: \"" + host + "\" is not an IPv4 address");
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) || ::listen(fd, 1)) {
      const int e = errno;
      ::close(fd);
      throw LinkError("cannot listen on port " + std::to_string(port) + ": " + std::strerror(e));
    }
    return fd;
  }

  /// Waits for a connection on a listening socket.
  void accept(int listen_fd) {
    close();
    do {
      fd_ = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
    } while (fd_ < 0 && errno == EINTR);
    if (fd_ < 0) throw LinkError(std::string("accept: ") + std::strerror(errno));
    tune();
  }

  /// A read that waits longer than `seconds` fails from now on (0: reads wait as long as it takes).
  void setReadTimeout(int seconds) {
    timeval tv{seconds, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  }

  void read(void* p, size_t n) {
    char* c = static_cast<char*>(p);
    while (n) {
      const ssize_t r = ::recv(fd_, c, n, 0);
      if (r < 0 && errno == EINTR) continue;
      if (r == 0) throw LinkError("the other board closed the connection");
      if (r < 0)
        throw LinkError(errno == EAGAIN || errno == EWOULDBLOCK ? std::string("the other board did not answer in time")
                                                                : std::string("receive: ") + std::strerror(errno));
      c += r;
      n -= static_cast<size_t>(r);
    }
  }
  /// As read(), but false when the connection was closed before the first byte.
  bool readOrEnd(void* p, size_t n) {
    char* c = static_cast<char*>(p);
    ssize_t r;
    do {
      r = ::recv(fd_, c, n, 0);
    } while (r < 0 && errno == EINTR);
    if (r == 0) return false;
    if (r < 0) throw LinkError(std::string("receive: ") + std::strerror(errno));
    if (static_cast<size_t>(r) < n) read(c + r, n - static_cast<size_t>(r));
    return true;
  }
  void write(const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    while (n) {
      const ssize_t r = ::send(fd_, c, n, MSG_NOSIGNAL);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) throw LinkError(std::string("send: ") + std::strerror(errno));
      c += r;
      n -= static_cast<size_t>(r);
    }
  }

  /// Ends the connection; a read blocked in another thread returns.
  void close() {
    if (fd_ < 0) return;
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    fd_ = -1;
  }
  /// Wakes a read blocked in another thread (it fails), the descriptor kept until close().
  void shutdown() {
    if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
  }

 private:
  void tune() {
    int one = 1, big = 4 << 20;
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd_, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
    setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &big, sizeof big);
    setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &big, sizeof big);
  }
  int fd_ = -1;
};

}  // namespace rcdl::llm

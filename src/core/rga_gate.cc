#include "rga_gate.h"

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rcdl::detail {
namespace {

constexpr std::size_t kMaxAside = 16;
constexpr std::size_t kMaxAsideBytes = std::size_t{64} << 20;

struct Gate {
  std::mutex m;
  std::condition_variable cv;
  int running = 0;         ///< jobs in flight
  bool paused = false;     ///< buffers are being freed
  std::vector<int> aside;  ///< fds to close; not empty only while jobs run
  std::size_t aside_bytes = 0;
};

std::atomic<bool> g_used{false};  // has this process run an RGA job?
thread_local int t_pauses = 0;

// Never destroyed: a thread_local or static dma-buf may be freed after static
// destructors have run. A forked child starts over: the jobs in flight and the lock
// holders are threads of the parent, and the buffers stay open there.
Gate* g_gate = nullptr;

Gate& gate() {
  static const bool made = [] {
    g_gate = new Gate;
    ::pthread_atfork(nullptr, nullptr, [] {
      g_gate = new Gate;
      g_used.store(false);
      t_pauses = 0;
    });
    return true;
  }();
  (void)made;
  return *g_gate;
}

struct Iommu {
  int status = -1;      ///< its power/runtime_status
  int control = -1;     ///< its power/control
  int rga_status = -1;  ///< the RGA core's power/runtime_status
};

// The IOMMUs in front of the RGA cores, found through the device links
// (/sys/bus/platform/devices/<x>.rga/supplier:platform:<y>.iommu). Empty where RGA has
// none, or without a /sys: then there is nothing to wait for.
std::vector<Iommu> findIommus() {
  std::vector<Iommu> found;
  const std::string devices = "/sys/bus/platform/devices";
  const auto list = [](const std::string& path) {
    std::vector<std::string> names;
    if (DIR* d = ::opendir(path.c_str())) {
      while (const dirent* e = ::readdir(d)) names.emplace_back(e->d_name);
      ::closedir(d);
    }
    return names;
  };
  const auto endsWith = [](const std::string& s, const char* tail) {
    const std::size_t n = std::strlen(tail);
    return s.size() > n && s.compare(s.size() - n, n, tail) == 0;
  };
  const std::string link = "supplier:platform:";
  for (const std::string& dev : list(devices)) {
    if (!endsWith(dev, ".rga")) continue;
    for (const std::string& name : list(devices + "/" + dev)) {
      if (name.compare(0, link.size(), link) != 0 || !endsWith(name, ".iommu")) continue;
      const auto file = [&](const std::string& device, const char* attribute) {
        return ::open((devices + "/" + device + "/power/" + attribute).c_str(),
                      O_RDONLY | O_CLOEXEC);
      };
      Iommu u;
      u.status = file(name.substr(link.size()), "runtime_status");
      u.control = file(name.substr(link.size()), "control");
      u.rga_status = file(dev, "runtime_status");
      if (u.status >= 0) found.push_back(u);
    }
  }
  return found;
}

bool reads(int fd, const char* word) {
  char b[16] = {};
  const ssize_t n = fd >= 0 ? ::pread(fd, b, sizeof b - 1, 0) : -1;
  return n > 0 && std::strncmp(b, word, std::strlen(word)) == 0;
}

// Can a buffer be freed now without its translations surviving in this IOMMU? Yes when
// it is down, and when power/control = "on" keeps its usage count above zero, for then
// the driver drops them. `busy`: take an RGA core that is up for the same. That is a job
// of another process, as this one runs none; it may end before the buffer is freed, a
// window of microseconds that cannot be closed from here.
bool settled(const Iommu& u, bool busy) {
  return reads(u.status, "suspended") || reads(u.control, "on") ||
         (busy && reads(u.rga_status, "active"));
}

void waitIommusSettled() {
  using Clock = std::chrono::steady_clock;
  static const std::vector<Iommu>* iommus = new std::vector<Iommu>(findIommus());
  const auto start = Clock::now();
  for (;;) {
    const auto waited = Clock::now() - start;
    // A job's call returns a moment before the driver lets go of the core, so one that
    // is still up at first may be the tail of our own.
    const bool busy = waited > std::chrono::microseconds(500);
    if (std::all_of(iommus->begin(), iommus->end(),
                    [&](const Iommu& u) { return settled(u, busy); })) {
      return;
    }
    // The longest wait measured was 12 ms, under disk I/O. The bound only keeps a kernel
    // that never powers the IOMMU down from hanging the caller.
    if (waited > std::chrono::milliseconds(200)) return;
    std::this_thread::sleep_for(std::chrono::microseconds(10));
  }
}

void settle() noexcept {
  try {
    waitIommusSettled();
  } catch (...) {  // (out of memory listing sysfs: free without the wait)
  }
}

void resume(Gate& g) noexcept {
  {
    std::lock_guard<std::mutex> lk(g.m);
    g.paused = false;
  }
  g.cv.notify_all();
}

// With the gate paused by the caller: close what was put aside, then open the gate.
void closeAndResume(Gate& g, const std::vector<int>& fds) noexcept {
  settle();
  for (const int fd : fds) ::close(fd);
  resume(g);
}

std::vector<int> takeAside(Gate& g) {
  g.aside_bytes = 0;
  return std::exchange(g.aside, {});
}

}  // namespace

RgaJob::RgaJob() {
  Gate& g = gate();
  std::unique_lock<std::mutex> lk(g.m);
  g.cv.wait(lk, [&] { return !g.paused; });
  ++g.running;
  g_used.store(true, std::memory_order_relaxed);
}

RgaJob::~RgaJob() {
  Gate& g = gate();
  std::vector<int> fds;
  {
    std::lock_guard<std::mutex> lk(g.m);
    if (--g.running > 0) return;
    if (!g.paused && !g.aside.empty()) {
      g.paused = true;
      fds = takeAside(g);
    }
  }
  if (!fds.empty()) {
    closeAndResume(g, fds);
  } else {
    g.cv.notify_all();
  }
}

RgaPause::RgaPause() noexcept {
  if (!g_used.load(std::memory_order_relaxed)) return;
  held_ = true;
  if (t_pauses++ > 0) return;  // this thread holds it already
  Gate& g = gate();
  {
    std::unique_lock<std::mutex> lk(g.m);
    g.cv.wait(lk, [&] { return !g.paused; });
    g.paused = true;
    g.cv.wait(lk, [&] { return g.running == 0; });
  }
  settle();
}

RgaPause::~RgaPause() {
  if (!held_ || --t_pauses > 0) return;
  Gate& g = gate();
  std::vector<int> fds;
  {
    std::lock_guard<std::mutex> lk(g.m);
    fds = takeAside(g);
  }
  for (const int fd : fds) ::close(fd);
  resume(g);
}

void closeDmaBuf(int fd, std::size_t bytes) noexcept {
  if (!g_used.load(std::memory_order_relaxed) || t_pauses > 0) {
    ::close(fd);
    return;
  }
  Gate& g = gate();
  std::vector<int> fds;
  {
    std::unique_lock<std::mutex> lk(g.m);
    g.cv.wait(lk, [&] { return !g.paused; });
    g.aside.push_back(fd);
    g.aside_bytes += bytes;
    if (g.running > 0 && g.aside.size() < kMaxAside && g.aside_bytes < kMaxAsideBytes) return;
    g.paused = true;
    g.cv.wait(lk, [&] { return g.running == 0; });
    fds = takeAside(g);
  }
  closeAndResume(g, fds);
}

}  // namespace rcdl::detail

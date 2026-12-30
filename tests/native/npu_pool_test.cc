// The CPU operators' thread pool (src/npu/cpu_ops.cc) when several contexts begin their first run at
// the same moment, each on a thread of its own: the pool starts its workers once. Each round is a new
// process, because a process starts them only once.
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "cpu_ops.h"

namespace cpu = rcdl::npu::cpu;

constexpr int kContexts = 2, kRounds = 4000, kChildren = 500, kFirstForks = 300;

static int round() {
  std::atomic<int> ready{0};
  std::atomic<long> sum{0};
  const auto context = [&] {
    ++ready;
    while (ready < kContexts) {
    }
    cpu::setSpin(true);
    cpu::parallelFor(1000, [&](int64_t a, int64_t b) { sum += b - a; }, 1);
    cpu::setSpin(false);
  };
  std::vector<std::thread> threads;
  for (int k = 0; k < kContexts; ++k) threads.emplace_back(context);
  for (std::thread& t : threads) t.join();
  return sum == 1000 * kContexts ? 0 : 1;
}

static bool exitedNormally(pid_t child) {
  int status = 0;
  pid_t result;
  do {
    result = waitpid(child, &status, 0);
  } while (result < 0 && errno == EINTR);
  return result == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// Force a worker to claim a chunk. An inherited busy pool would run the
// whole job inline in the child, which can otherwise hide a stale lock.
static bool usedWorker() {
  const auto caller = std::this_thread::get_id();
  std::atomic<bool> worker{false};
  std::atomic<int64_t> total{0};
  cpu::parallelFor(1024, [&](int64_t a, int64_t b) {
    total += b - a;
    if (std::this_thread::get_id() != caller)
      worker = true;
    else
      while (!worker) std::this_thread::yield();  // bounded by the child's alarm
  }, 1);
  return worker && total == 1024;
}

// The caller can finish the first job before a worker has run at all. A child forked at that moment must not inherit a worker's
// unfinished start. Only the first fork of a process can meet it, so each round is a new process.
static int forkedAtOnce() {
  if (round()) return 1;
  const pid_t child = fork();
  if (child == 0) {
    alarm(5);
    std::exit(round());
  }
  return child > 0 && exitedNormally(child) ? 0 : 1;
}

// A run reads the CPUs' capacities before it touches the pool. A child forked while another thread reads them for the first time
// must be able to read them too.
static int forkedDuringFirstRead() {
  std::atomic<bool> begun{false};
  std::thread other([&] {
    begun = true;
    cpu::bigCores();
  });
  while (!begun) {
  }
  const pid_t child = fork();
  if (child == 0) {
    alarm(5);
    std::exit(round() || cpu::bigCores() != cpu::bigCores());
  }
  other.join();
  return child > 0 && exitedNormally(child) ? 0 : 1;
}

static int afterFork() {
  if (round()) return 1;
  for (int k = 0; k < kChildren; ++k) {
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) {
      alarm(10);
      if (k == 0) std::exit(0);  // exit alone used to crash
      std::exit(round());
    }
    if (!exitedNormally(child)) return 1;
  }

  // Another thread has a job in flight when we fork. The parent must
  // finish exactly that job and its child must be able to start a new one.
  std::atomic<bool> ready{false}, resume{false};
  std::atomic<int64_t> total{0};
  std::thread other([&] {
    cpu::parallelFor(1024, [&](int64_t a, int64_t b) {
      ready = true;
      while (!resume) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      total += b - a;
    }, 1);
  });
  while (!ready) std::this_thread::yield();
  const pid_t child = fork();
  if (child == 0) {
    alarm(10);
    std::exit(usedWorker() ? 0 : 1);
  }
  resume = true;
  other.join();
  return child > 0 && exitedNormally(child) && total == 1024 && round() == 0 ? 0 : 1;
}

int main() {
  int bad = 0;
  for (int k = 0; k < kRounds; ++k) {
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) {
      alarm(10);  // (a round that hangs counts as bad)
      const int r = round();
      std::_Exit(r);
    }
    bad += !exitedNormally(child);
  }
  std::printf("npu_pool_test: %d of %d rounds failed\n", bad, kRounds);
  std::fflush(stdout);
  if (bad) return 1;
  for (int k = 0; k < kFirstForks && !bad; ++k) {
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) {
      alarm(10);
      std::_Exit(forkedAtOnce());
    }
    bad += !exitedNormally(child);
  }
  std::printf("npu_pool_test: a child forked right after the first job: %s\n", bad ? "failed" : "passed");
  std::fflush(stdout);
  if (bad) return 1;
  for (int k = 0; k < kFirstForks && !bad; ++k) {
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) {
      alarm(10);
      std::_Exit(forkedDuringFirstRead());
    }
    bad += !exitedNormally(child);
  }
  std::printf("npu_pool_test: a child forked during the first read of the CPUs: %s\n", bad ? "failed" : "passed");
  std::fflush(stdout);
  if (bad) return 1;
  alarm(120);
  const int result = afterFork();
  alarm(0);
  std::printf("npu_pool_test: children after use and during a job: %s\n", result ? "failed" : "passed");
  return result;
}

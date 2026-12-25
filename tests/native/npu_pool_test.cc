// The CPU operators' thread pool (src/npu/cpu_ops.cc) when several contexts begin their first run at
// the same moment, each on a thread of its own: the pool starts its workers once. Each round is a new
// process, because a process starts them only once.
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "cpu_ops.h"

namespace cpu = rcdl::npu::cpu;

constexpr int kContexts = 2, kRounds = 4000;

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
    int status = 0;
    waitpid(child, &status, 0);
    bad += !WIFEXITED(status) || WEXITSTATUS(status) != 0;
  }
  std::printf("npu_pool_test: %d of %d rounds failed\n", bad, kRounds);
  return bad ? 1 : 0;
}

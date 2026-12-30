// SPDX-License-Identifier: Apache-2.0
//
// src/preproc/heap_probe.h: each heap is measured once, whoever asks and however many at a time, and
// keeps its own answer.
#include "heap_probe.h"

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using rcdl::DmaBuf;

int main() {
  const DmaBuf::Heap heaps[] = {DmaBuf::Heap::System,      DmaBuf::Heap::SystemUncached, DmaBuf::Heap::Cma,
                                DmaBuf::Heap::CmaUncached, DmaBuf::Heap::SystemDma32,    DmaBuf::Heap::SystemUncachedDma32};
  int bad = 0;
  for (int round = 0; round < 200; ++round) {
    rcdl::detail::HeapProbe probe;
    std::atomic<int> measured[6] = {}, wrong{0}, ready{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
      threads.emplace_back([&] {
        for (++ready; ready < 4;) {
        }
        for (int again = 0; again < 3; ++again)
          for (int h = 0; h < 6; ++h) {
            const bool yes = probe(heaps[h], [&] {
              ++measured[h];
              if (round < 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
              return h % 2 == 0;
            });
            wrong += yes != (h % 2 == 0);
          }
      });
    for (std::thread& t : threads) t.join();
    for (int h = 0; h < 6; ++h)
      if (measured[h] != 1) ++bad, std::printf("round %d: heap %d measured %d times\n", round, h, int(measured[h]));
    if (wrong) ++bad, std::printf("round %d: %d wrong answers\n", round, int(wrong));
  }
  return bad != 0;
}

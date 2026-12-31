// SPDX-License-Identifier: Apache-2.0
//
// Which context a pool hands out next (src/backend/least_loaded.h): the first free one while there are
// no more contexts than cores, and with more of them the one on the core with the fewest at work.
#include "least_loaded.h"

#include <cstdio>
#include <cstdlib>

using rcdl::detail::leastLoaded;

static int bad = 0;
static void expect(const char* what, int got, int want) {
  if (got == want) return;
  ++bad;
  std::printf("%s: %d, expected %d\n", what, got, want);
}

int main() {
  expect("all free", leastLoaded({1, 1, 1}, 3), 0);
  expect("the first at work", leastLoaded({0, 1, 1}, 3), 1);
  expect("none free", leastLoaded({0, 0, 0}, 3), -1);
  expect("no contexts", leastLoaded({}, 3), -1);
  // three contexts on two cores: 0 and 2 on core 0, 1 on core 1
  expect("2 at work: core 1 is idle", leastLoaded({1, 1, 0}, 2), 1);
  expect("1 at work", leastLoaded({1, 0, 1}, 2), 0);
  expect("0 at work", leastLoaded({0, 1, 1}, 2), 1);
  expect("0 and 1 at work", leastLoaded({0, 0, 1}, 2), 2);
  // not pinned: any core, so the first free one
  expect("no cores", leastLoaded({0, 1, 1}, 1), 1);
  expect("no cores, 2 at work", leastLoaded({1, 1, 0}, 1), 0);
  expect("a count of 0", leastLoaded({0, 1}, 0), 1);
  // against the definition, for every state of up to eight contexts
  for (int cores = 1; cores <= 3; ++cores)
    for (int n = 1; n <= 8; ++n)
      for (int bits = 0; bits < 1 << n; ++bits) {
        std::vector<char> free;
        for (int i = 0; i < n; ++i) free.push_back(bits >> i & 1);
        int want = -1, least = 1 << 30;
        for (int i = 0; i < n; ++i) {
          int busy = 0;
          for (int k = 0; k < n; ++k) busy += cores > 1 && k % cores == i % cores && !free[size_t(k)];
          if (free[size_t(i)] && busy < least) want = i, least = busy;
        }
        const int got = leastLoaded(free, cores);
        if (got != want) std::printf("cores %d, state %x of %d: %d, expected %d\n", cores, bits, n, got, want), ++bad;
        // no more contexts than cores: the first free one, as always
        int first = -1;
        for (int i = n - 1; i >= 0; --i)
          if (free[size_t(i)]) first = i;
        if (n <= cores && got != first) std::printf("cores %d, state %x of %d: not the first\n", cores, bits, n), ++bad;
      }
  return bad != 0;
}

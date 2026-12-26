// Native unit test for src/npu/cbuf_ring.h: lays the weights of a task out in
// the RK3576's convolution buffer entry by entry and checks that no task cut by
// taskKernels() has a group of kernels in more banks than there are, nor weights
// past the bank in which the size told to the NPU ends. Shapes on both sides of
// every border of a bank; and the shapes measured wrong or hanging with 0.13.0,
// which computed all kernels in one task, must fail when they are not cut.
#include "cbuf_ring.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace rcdl::npu::cbuf;

namespace {

int failures = 0;

enum Fault { kNone = 0, kSpan = 1, kSpill = 2 };

/// The faults of one task over `kernels` kernels, from the entries themselves.
int faults(const Weights& w, unsigned kernels, size_t banks) {
  const unsigned n = (kernels + w.unit - 1) / w.unit * w.unit;
  size_t entry = 0, told = 0;
  int found = kNone;
  for (unsigned g = 0; g < n; g += w.group) {
    const unsigned part = std::min(w.group, n - g);
    const size_t first = entry;
    for (size_t p = 0; p < w.positions; ++p)
      for (unsigned c = 0; c < w.channels; c += 32) {
        const size_t b = size_t(std::min(32u, w.channels - c)) * part * w.bytes;
        told += b;
        entry += b / 64 + (b % 64 != 0);
      }
    if ((entry - 1) / 1024 - first / 1024 + 1 > banks) found |= kSpan;
  }
  const size_t last_told = (told - 1) / kBank, last_held = (entry - 1) / 1024;
  if (last_held > last_told && last_held >= banks) found |= kSpill;
  return found;
}

/// Cuts as the runtime does; every task must be right, and no kernel left out.
void checkCut(const Weights& w, unsigned kernels) {
  const unsigned group = std::min(kernels, w.group);
  if (!groupFits(w, group)) return;  // (goes in half groups, or is refused)
  // (2 banks beside 5 of data are for groups of up to one bank)
  const size_t least = toldBytes(w, group) <= kBank ? 2 : 3;
  unsigned done = 0;
  while (done < kernels) {
    const unsigned n = taskKernels(w, kernels - done);
    const bool whole = done + n == kernels || n % w.group == 0;
    if (n == 0 || n > kernels - done || !whole || faults(w, n, least) || faults(w, n, 3)) {
      if (++failures < 20)
        std::fprintf(stderr, "FAIL: %zu positions, %u channels, %u bytes, %u kernels: a task of %u from %u\n", w.positions, w.channels, w.bytes,
                     kernels, n, done);
      return;
    }
    done += n;
  }
}

Weights fp16(unsigned channels, size_t positions) { return {positions, channels, 2, 16, 1}; }
Weights int8(unsigned channels, size_t positions) { return {positions, channels, 1, 32, 2}; }

void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  // In one task, as 0.13.0 computed them (measured on an RK3576).
  expect(faults(fp16(104, 15), 63, 3) == kSpill, "3x5 104 -> 63 in fp16: wrong values");
  expect(faults(fp16(104, 9), 210, 3) == kSpill, "3x3 104 -> 210 in fp16: wrong values");
  for (unsigned kb : {152u, 168u, 176u, 184u}) expect(faults(fp16(kb * 32, 1), 80, 3) & kSpan, "a group of 152, 168, 176 or 184 KB: no end");
  for (unsigned kb : {144u, 160u, 192u}) expect(faults(fp16(kb * 32, 1), 80, 3) == kNone, "a group of 144, 160 or 192 KB: right");
  // Kernel counts on both sides of every border of a bank.
  const size_t positions[] = {1, 3, 4, 5, 7, 9, 15, 25, 35, 49, 64, 81, 121};
  long shapes = 0, uncut = 0;
  for (size_t p : positions)
    for (unsigned c = 8; c <= 2048; c += 8)
      for (int f = 0; f < 2; ++f) {
        if (!f && c % 16) continue;
        const Weights w = f ? fp16(c, p) : int8(c, p);
        const size_t each = toldBytes(w, w.unit) / w.unit;
        for (size_t bank = 1; bank <= 40; ++bank)
          for (int off = -2; off <= 2; ++off) {
            const long kernels = long(bank * kBank / each) + off;
            if (kernels < 1 || kernels > 8176) continue;
            checkCut(w, unsigned(kernels));
            ++shapes;
            uncut += groupFits(w, std::min(unsigned(kernels), w.group)) && faults(w, unsigned(kernels), 3) != kNone;
          }
      }
  // ... and at random.
  std::mt19937 rng(20);
  for (int i = 0; i < 200000; ++i) {
    const bool f = rng() & 1;
    const unsigned c = (1 + rng() % 256) * (f ? 8 : 16);
    checkCut(f ? fp16(c, positions[rng() % 13]) : int8(c, positions[rng() % 13]), 1 + rng() % 1200);
  }
  expect(uncut > shapes / 100, "0.13.0's single task must fail for some of the shapes");
  std::printf("%ld shapes at the borders of banks, %ld of them wrong in one task; %d failures\n", shapes, uncut, failures);
  return failures != 0;
}

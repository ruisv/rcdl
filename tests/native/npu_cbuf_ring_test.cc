// Native unit test for src/npu/cbuf_ring.h: lays the weights of a task out in
// the convolution buffer entry by entry, for the RK3588 and the RK3576, and
// checks its rule: weights kept for the next task fit their banks completely,
// streamed ones are told to be what they take, and no group of kernels is in
// more banks of an RK3576 than there are. Shapes on both sides of every border
// of a bank; and the shapes measured wrong or hanging with 0.13.0 must fail
// when they are computed as it did.
#include "cbuf_ring.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace rcdl::npu::cbuf;

namespace {

int failures = 0;

constexpr size_t kBank88 = 32768;

enum Fault { kNone = 0, kSpan = 1, kMore = 2 };

struct Laid {
  size_t told = 0, entries = 0, span = 0;  // bytes; 64-byte entries; most banks a group touches
};
Laid lay(const Weights& w, unsigned kernels, size_t bank) {
  const unsigned n = (kernels + w.unit - 1) / w.unit * w.unit;
  const size_t epb = bank / 64;
  Laid l;
  for (unsigned g = 0; g < n; g += w.group) {
    const unsigned part = std::min(w.group, n - g);
    const size_t first = l.entries;
    for (size_t p = 0; p < w.positions; ++p)
      for (unsigned c = 0; c < w.channels; c += 32) {
        const size_t b = size_t(std::min(32u, w.channels - c)) * part * w.bits / 8;
        l.told += b;
        l.entries += b / 64 + (b % 64 != 0);
      }
    l.span = std::max(l.span, (l.entries - 1) / epb - first / epb + 1);
  }
  return l;
}

/// The faults of one task that streams `kernels` kernels through `banks` banks.
int faults(const Weights& w, unsigned kernels, size_t banks, size_t bank = kBank) {
  const Laid l = lay(w, kernels, bank);
  int found = kNone;
  if (l.span > banks) found |= kSpan;
  if (l.entries * 64 > banks * bank && l.entries * 64 != l.told) found |= kMore;
  return found;
}

void fail(const char* what, const Weights& w, unsigned kernels) {
  if (++failures < 20)
    std::fprintf(stderr, "FAIL: %s: %zu positions, %u channels, %u bits, %u kernels\n", what, w.positions, w.channels, w.bits, kernels);
}

/// RK3576. Cuts as the runtime does; every task must be right, and no kernel left out.
void checkCut(const Weights& w, unsigned kernels) {
  const unsigned group = std::min(kernels, w.group);
  if (!groupFits(w, group)) return;  // (goes in half groups, or is refused)
  // (2 banks beside 5 of data are for groups of up to one bank)
  const size_t least = toldBytes(w, group) <= kBank ? 2 : 3;
  for (unsigned done = 0, n; done < kernels; done += n) {
    n = taskKernels(w, kernels - done);
    if (n == 0 || n > kernels - done || (done + n != kernels && n % w.group != 0)) return fail("tasks", w, kernels);
    // (a group alone that passes `least` gets the 3 banks it fits)
    if (faults(w, n, 3) || (n > w.group && faults(w, n, least))) return fail("RK3576", w, kernels);
  }
}

/// RK3588. Kept weights: the banks counted for them hold every entry. Streamed
/// through any number of banks that hold a group: every task right.
void check88(const Weights& w, unsigned kernels) {
  if (heldBytes(w, kernels) != lay(w, kernels, kBank88).entries * 64 || toldBytes(w, kernels) != lay(w, kernels, kBank88).told)
    return fail("RK3588, size", w, kernels);
  const size_t group = lay(w, std::min(kernels, w.group), kBank88).entries * 64;
  for (size_t banks = (group + kBank88 - 1) / kBank88; banks <= 11; banks = banks < 3 ? banks + 1 : banks + 4)
    for (unsigned done = 0, n; done < kernels; done += n) {
      n = streamedKernels(w, kernels - done, kBank88, banks);
      if (n == 0 || n > kernels - done || (done + n != kernels && n % w.group != 0)) return fail("RK3588, tasks", w, kernels);
      if (n > w.group && faults(w, n, banks, kBank88))
        return fail("RK3588", w, kernels);
    }
}

Weights fp16(unsigned channels, size_t positions) { return {positions, channels, 16, 16, 1}; }
Weights int8(unsigned channels, size_t positions) { return {positions, channels, 8, 32, 2}; }
Weights even(Weights w) { return w.unit = 2, w; }  // (an RK3588 also makes an odd count of fp16 kernels whole)
Weights int4(unsigned channels) { return {1, channels, 4, 64, 4}; }

void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  // In one task, as 0.13.0 computed them (measured on an RK3576).
  expect(faults(fp16(104, 15), 63, 3) == kMore, "3x5 104 -> 63 in fp16: wrong values");
  expect(faults(fp16(104, 9), 210, 3) == kMore, "3x3 104 -> 210 in fp16: wrong values");
  expect(faults(fp16(48, 25), 165, 3) == kMore, "5x5 48 -> 325 in fp16, 165 of them on the second core: wrong values");
  for (unsigned n : {160u, 168u, 176u}) expect(faults(fp16(48, 25), n, 3) == kNone, "... with 160, 168 or 176: right");
  for (unsigned kb : {152u, 168u, 176u, 184u}) expect(faults(fp16(kb * 32, 1), 80, 3) & kSpan, "a group of 152, 168, 176 or 184 KB: no end");
  for (unsigned kb : {144u, 160u, 192u}) expect(faults(fp16(kb * 32, 1), 80, 3) == kNone, "a group of 144, 160 or 192 KB: right");
  // ... on an RK3588: 7x1 272 -> 205 in fp16, 77 of them on the third core, kept in the banks 77 take.
  const Weights kept = even(fp16(272, 7));
  expect(heldBytes(fp16(272, 7), 77) <= 9 * kBank88 && lay(kept, 77, kBank88).entries * 64 > 9 * kBank88, "77 kernels are stored as 78: a bank more");
  expect(heldBytes(kept, 77) == lay(kept, 77, kBank88).entries * 64, "... and counted as 78");
  expect(faults(int8(1552, 7), 64, 11, kBank88) & kSpan && streamedKernels(int8(1552, 7), 66, kBank88, 11) == 32,
         "7x1 1552 -> 66 in int8, two groups of 340 KB through 11 banks: no end");
  // Kernel counts on both sides of every border of a bank.
  const size_t positions[] = {1, 3, 4, 5, 7, 9, 15, 25, 35, 49, 64, 81, 121};
  long shapes = 0, uncut = 0;
  for (size_t p : positions)
    for (unsigned c = 8; c <= 2048; c += c < 128 ? 8 : 104)
      for (int f = 0; f < 2; ++f) {
        if (!f && c % 16) continue;
        const Weights w = f ? fp16(c, p) : int8(c, p);
        const size_t each = toldBytes(w, w.unit) / w.unit;
        for (size_t bank = 1; bank <= 40; ++bank)
          for (int off = -2; off <= 2; ++off) {
            const long kernels = long(bank * kBank / each) + off;
            if (kernels < 1 || kernels > 8176) continue;
            checkCut(w, unsigned(kernels));
            check88(even(w), unsigned(kernels));
            ++shapes;
            uncut += groupFits(w, std::min(unsigned(kernels), w.group)) && faults(w, unsigned(kernels), 3) != kNone;
          }
      }
  // An RK3576's int8 depthwise convolutions: the last sizes that run in one
  // task, and those past them that never ended (2000: ended, wrong values).
  const unsigned pairs[][3] = {{49, 1984, 2000}, {49, 1984, 2016}, {64, 1536, 1552}, {196, 448, 512}, {256, 384, 400}};
  for (const auto& p : pairs)
    expect(depthwiseChannels(p[0], p[1]) == p[1] && depthwiseChannels(p[0], p[2]) < p[2], "depthwise, on both sides of 192 KB");
  expect(depthwiseChannels(16 * 16, 8176) == 384, "the largest kernel an NPU convolution has");
  expect(depthwiseChannels(40 * 40, 64) == 0, "no group of 64 fits: nothing to compute in one task");
  for (size_t p : {9u, 49u, 121u, 196u, 225u, 256u, 441u, 961u})
    for (unsigned c = 16; c <= 8176; c += 16) {
      const unsigned n = depthwiseChannels(p, c);
      expect(n > 0 && 2 * p * ((n + 63) / 64 * 64) <= kWeightBanks * kBank && (n == c || n % 64 == 0), "a depthwise task's channels");
    }
  // ... and at random.
  std::mt19937 rng(20);
  for (int i = 0; i < 30000; ++i) {
    const bool f = rng() & 1;
    const unsigned c = (1 + rng() % 256) * (f ? 8 : 16);
    checkCut(f ? fp16(c, positions[rng() % 13]) : int8(c, positions[rng() % 13]), 1 + rng() % 1200);
    check88(f ? even(fp16(c, positions[rng() % 13])) : int8(c, positions[rng() % 13]), 1 + rng() % 1200);
    check88(int4(c), 1 + rng() % 4000);
  }
  expect(uncut > shapes / 100, "0.13.0's single task must fail for some of the shapes");
  std::printf("%ld shapes at the borders of banks, %ld of them wrong in one task; %d failures\n", shapes, uncut, failures);
  return failures != 0;
}

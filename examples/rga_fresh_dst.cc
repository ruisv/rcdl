// A new destination dma-buf for every RGA job, the last one freed: does every job
// land in its own buffer?
//
//   ./rga_fresh_dst [jobs] [threads]      exit 0: every result identical
//
// The kernel reuses a freed buffer's I/O address for the next one. When the old
// translation was still cached in the RGA core's IOMMU, the next job wrote into the
// freed pages and left 64 KB blocks of its own destination untouched, in 1 to 10 of
// 10,000 jobs. The library now frees a dma-buf only between jobs, with the IOMMU
// powered down (src/core/rga_gate.h, docs/RGA.md §7.2). It is a rare event: 40000
// jobs (the default, half a minute) show it clearly, a thousand need not.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "rcdl/rcdl.h"

namespace {

using rcdl::DmaBuf;
using rcdl::ImageView;
using rcdl::PixelFormat;

ImageView layout(int w, int h, PixelFormat f) {
  ImageView v;
  v.width = w;
  v.height = h;
  v.format = f;
  v.wstride = rcdl::alignUp(w, rcdl::strideAlign(f));
  v.hstride = h;
  v.size = rcdl::imageBytes(f, v.wstride, v.hstride);
  return v;
}

constexpr std::uint8_t kFill = 77;

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) {
    std::printf("RGA is not available\n");
    return 2;
  }
  const int jobs = argc > 1 ? std::max(1, std::atoi(argv[1])) : 40000;
  const int threads = argc > 2 ? std::max(1, std::atoi(argv[2])) : 1;
  std::atomic<int> next{0}, wrong{0}, untouched{0};
  std::atomic<std::int64_t> free_ns{0}, worst_ns{0};

  const auto worker = [&](int id) {
    // NV21 noise up to RGB, as a 959 KB destination: below 1 MB the heap builds a
    // buffer from 64 KB pieces, which move from one allocation to the next.
    ImageView src = layout(1386, 280, PixelFormat::NV21);
    const ImageView dst = layout(608, 526, PixelFormat::RGB888);
    DmaBuf sbuf = DmaBuf::alloc(src.size);
    src.fd = sbuf.fd();
    sbuf.syncStart(false, true);
    std::uint32_t x = 5u + static_cast<std::uint32_t>(id);
    for (std::size_t i = 0; i < src.size; ++i) {
      x = x * 1103515245u + 12345u;
      static_cast<std::uint8_t*>(sbuf.data())[i] = static_cast<std::uint8_t>(x >> 16);
    }
    sbuf.syncEnd(false, true);

    std::vector<std::uint8_t> ref;
    while (next.fetch_add(1) < jobs) {
      DmaBuf b = DmaBuf::alloc(dst.size);
      ImageView d = dst;
      d.fd = b.fd();
      b.syncStart(false, true);
      std::memset(b.data(), kFill, dst.size);
      b.syncEnd(false, true);
      rcdl::rgaResize(d, src);
      b.syncStart(true, false);
      const auto* p = static_cast<const std::uint8_t*>(b.data());
      if (ref.empty()) {
        ref.assign(p, p + dst.size);
      } else if (std::memcmp(p, ref.data(), dst.size) != 0) {
        ++wrong;
        int blocks = 0;
        for (std::size_t at = 0; at + 65536 <= dst.size; at += 65536) {
          blocks += std::all_of(p + at, p + at + 65536, [](std::uint8_t v) { return v == kFill; });
        }
        untouched += blocks;
      }
      b.syncEnd(true, false);
      const auto t0 = std::chrono::steady_clock::now();
      b.release();
      const std::int64_t ns =
          std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count();
      free_ns += ns;
      std::int64_t w = worst_ns.load();
      while (ns > w && !worst_ns.compare_exchange_weak(w, ns)) {
      }
    }
  };
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; ++i) pool.emplace_back(worker, i);
  for (std::thread& t : pool) t.join();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%d jobs on %d thread(s): %d wrong, %d blocks of 64 KB untouched; %.0f jobs/s, "
              "freeing a buffer %.0f us (worst %.1f ms)\n",
              jobs, threads, wrong.load(), untouched.load(), jobs / s,
              static_cast<double>(free_ns.load()) / jobs / 1e3,
              static_cast<double>(worst_ns.load()) / 1e6);
  std::printf("%s\n", wrong == 0 ? "PASS" : "FAIL");
  return wrong == 0 ? 0 : 1;
}

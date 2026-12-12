// RGA into host memory: does a host destination get exactly what the same op
// writes into a dma-buf, while another thread writes the bytes right next to it?
//
//   ./rga_host_dst [iterations]      exit 0: every op identical on every iteration
//
// A malloc'd buffer is 16-byte aligned, so its first and last cache lines are
// shared with other data. If RGA wrote such a buffer through its virtual
// address, the driver's cache maintenance after the job would write the CPU's
// stale copy of a shared line back over the result whenever the neighbouring
// data had been written meanwhile — a few dozen wrong bytes at either end of
// the image, now and then in a real program and on every job here, where a
// second thread keeps writing the neighbours. The library therefore stages a
// host destination through a dma-buf (HostStage in src/preproc/rga.cc). Each
// case also checks that the bytes past a row's width (row padding, or the rest
// of a larger image the view is a window into) are left alone.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "rcdl/rcdl.h"

namespace {

using rcdl::DmaBuf;
using rcdl::ImageView;
using rcdl::PixelFormat;

constexpr std::uint8_t kSentinel = 0xA5;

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

// Which bytes of a layout are pixels; the rest is row padding.
std::vector<bool> pixelMask(const ImageView& v) {
  std::vector<bool> m(v.size, false);
  const auto rows = [&](std::size_t offset, std::size_t stride, std::size_t row, int count) {
    for (int r = 0; r < count; ++r) {
      for (std::size_t c = 0; c < row; ++c) m[offset + static_cast<std::size_t>(r) * stride + c] = true;
    }
  };
  const std::size_t ws = static_cast<std::size_t>(v.effWStride());
  const int bpp = rcdl::bytesPerPixel(v.format);
  if (bpp > 0) {
    rows(0, ws * bpp, static_cast<std::size_t>(v.width) * bpp, v.height);
  } else {  // NV12: luma, then interleaved chroma at half the rows
    rows(0, ws, v.width, v.height);
    rows(v.uvOffset(), ws, v.width, v.height / 2);
  }
  return m;
}

struct Case {
  const char* name;
  ImageView dst;
  std::function<void(const ImageView&)> op;
};

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) {
    std::printf("RGA is not available\n");
    return 2;
  }
  const int iters = argc > 1 ? std::max(1, std::atoi(argv[1])) : 300;

  // The source: 1280x720 NV12 in a dma-buf, a fixed pseudo-random picture.
  const int SW = 1280, SH = 720;
  ImageView src = layout(SW, SH, PixelFormat::NV12);
  DmaBuf sbuf = DmaBuf::alloc(src.size);
  src.fd = sbuf.fd();
  sbuf.syncStart(false, true);
  {
    auto* p = static_cast<std::uint8_t*>(sbuf.data());
    std::uint32_t x = 12345;
    for (std::size_t i = 0; i < src.size; ++i) {
      x = x * 1103515245u + 12345u;
      p[i] = static_cast<std::uint8_t>(x >> 16);
    }
  }
  sbuf.syncEnd(false, true);

  const std::vector<Case> cases = {
      {"letterbox  -> 360x270 RGB", layout(360, 270, PixelFormat::RGB888),
       [&](const ImageView& d) { rcdl::rgaLetterbox(d, src, 114); }},
      {"letterbox  -> 640x640 NV12", layout(640, 640, PixelFormat::NV12),
       [&](const ImageView& d) { rcdl::rgaLetterbox(d, src, 114); }},
      {"resize     -> 640x360 RGB", layout(640, 360, PixelFormat::RGB888),
       [&](const ImageView& d) { rcdl::rgaResize(d, src); }},
      {"cvtColor   -> 1280x720 RGB", layout(SW, SH, PixelFormat::RGB888),
       [&](const ImageView& d) { rcdl::rgaCvtColor(d, src); }},
      {"cropResize -> 230x230 BGR", layout(230, 230, PixelFormat::BGR888),
       [&](const ImageView& d) { rcdl::rgaCropResize(d, src, 100, 50, 600, 400); }},
      {"copy       -> 1280x720 NV12", layout(SW, SH, PixelFormat::NV12),
       [&](const ImageView& d) { rcdl::rgaCopy(d, src); }},
  };

  int failed = 0;
  for (const Case& c : cases) {
    // What the op writes into a dma-buf: the reference.
    ImageView rv = c.dst;
    DmaBuf rbuf = DmaBuf::alloc(rv.size);
    rv.fd = rbuf.fd();
    c.op(rv);
    std::vector<std::uint8_t> ref(rv.size);
    rbuf.syncStart(true, false);
    std::memcpy(ref.data(), rbuf.data(), rv.size);
    rbuf.syncEnd(true, false);
    const std::vector<bool> mask = pixelMask(c.dst);

    // The host buffer: 16 bytes past a cache-line boundary, like malloc's.
    std::vector<std::uint8_t> block(c.dst.size + 192);
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(block.data());
    std::uint8_t* host = block.data() + (64 - (base & 63)) + 16;
    volatile std::uint8_t* before = host - 1;
    volatile std::uint8_t* after = host + c.dst.size;
    std::atomic<bool> run{true};
    std::thread neighbour([&] {
      std::uint8_t v = 0;
      while (run.load(std::memory_order_relaxed)) {
        *before = v;
        *after = v;
        ++v;
      }
    });
    ImageView hv = c.dst;
    hv.data = host;

    int bad = 0;
    std::size_t bad_bytes = 0, lo = c.dst.size, hi = 0;
    double us = 0;
    for (int i = 0; i < iters; ++i) {
      std::memset(host, kSentinel, c.dst.size);
      const auto t0 = std::chrono::steady_clock::now();
      c.op(hv);
      us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      std::size_t n = 0;
      for (std::size_t k = 0; k < c.dst.size; ++k) {
        const std::uint8_t want = mask[k] ? ref[k] : kSentinel;
        if (host[k] != want) {
          ++n;
          lo = std::min(lo, k);
          hi = std::max(hi, k);
        }
      }
      if (n != 0) {
        ++bad;
        bad_bytes += n;
      }
    }
    run = false;
    neighbour.join();

    std::printf("%-30s %4d/%d wrong  %6.2f ms/op", c.name, bad, iters, us / iters / 1000.0);
    if (bad != 0) {
      std::printf("  (%zu bytes, offsets %zu..%zu of %zu)", bad_bytes, lo, hi, c.dst.size);
      ++failed;
    }
    std::printf("\n");
  }
  std::printf("%s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

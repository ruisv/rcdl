// RGA from host memory: does a host source give exactly what the same picture in
// a dma-buf gives?
//
//   ./rga_host_src [cases] [seed]      exit 0: every case identical
//
// The library never hands RGA a user address: it copies a host source into a
// dma-buf first, and for a crop only the rectangle that is read (HostSource in
// src/preproc/rga.cc, docs/RGA.md §7.1). This checks that copy over random
// formats, sizes, row paddings and crop rectangles, then lets two threads read
// the same picture through views that start at the same address but differ in
// height, and last prints what the copy costs.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "rcdl/rcdl.h"

namespace {

using rcdl::DmaBuf;
using rcdl::ImageView;
using rcdl::PixelFormat;
using Op = std::function<void(const ImageView&, const ImageView&)>;

ImageView layout(int w, int h, PixelFormat f, int extra_stride = 0) {
  ImageView v;
  v.width = w;
  v.height = h;
  v.format = f;
  v.wstride = rcdl::alignUp(w, rcdl::strideAlign(f)) + extra_stride;
  v.hstride = rcdl::alignUp(h, 2);
  v.size = rcdl::imageBytes(f, v.wstride, v.hstride);
  return v;
}

// The largest picture below: 1968x1080 in four bytes.
constexpr std::size_t kMaxBytes = std::size_t{1968} * 1080 * 4;

// One picture twice: in a dma-buf, and in host memory 16 bytes past a cache line,
// where malloc puts a buffer. The row padding holds noise too, so an op that read
// it would show. `set` draws the next picture into the same buffers.
struct Picture {
  explicit Picture(std::size_t capacity = kMaxBytes)
      : buf(DmaBuf::alloc(capacity)), block(capacity + 128) {}
  Picture(const ImageView& l, std::uint32_t seed) : Picture(l.size) { set(l, seed); }
  void set(const ImageView& l, std::uint32_t seed) {
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(block.data());
    std::uint8_t* host = block.data() + (64 - (base & 63)) + 16;
    for (std::size_t i = 0; i < l.size; ++i) {
      seed = seed * 1103515245u + 12345u;
      host[i] = static_cast<std::uint8_t>(seed >> 16);
    }
    buf.syncStart(false, true);
    std::memcpy(buf.data(), host, l.size);
    buf.syncEnd(false, true);
    fd_view = host_view = l;
    fd_view.fd = buf.fd();
    host_view.data = host;
  }
  ImageView fd_view, host_view;
  DmaBuf buf;
  std::vector<std::uint8_t> block;
};

// One thread's destination: a dma-buf big enough for every case, used again by each.
class Target {
 public:
  Target() : buf_(DmaBuf::alloc(kMaxBytes)) {}
  /// Run `op` into the zeroed buffer and return its bytes.
  std::vector<std::uint8_t> run(const Op& op, ImageView dst, const ImageView& src) {
    dst.fd = buf_.fd();
    buf_.syncStart(false, true);
    std::memset(buf_.data(), 0, dst.size);
    buf_.syncEnd(false, true);
    op(dst, src);
    std::vector<std::uint8_t> out(dst.size);
    buf_.syncStart(true, false);
    std::memcpy(out.data(), buf_.data(), dst.size);
    buf_.syncEnd(true, false);
    return out;
  }

 private:
  DmaBuf buf_;
};

int randomCases(int cases, std::uint32_t seed) {
  const PixelFormat formats[] = {PixelFormat::NV12,   PixelFormat::NV21,     PixelFormat::RGB888,
                                 PixelFormat::BGR888, PixelFormat::RGBA8888, PixelFormat::BGRA8888};
  std::mt19937 rng(seed);
  const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  int ran = 0, wrong = 0, refused = 0;
  Picture pic;
  Target target;
  for (int i = 0; i < cases; ++i) {
    const PixelFormat sf = formats[pick(0, 5)], df = formats[pick(0, 5)];
    const ImageView sl = layout(2 * pick(64, 960), 2 * pick(64, 540), sf, 16 * pick(0, 3));
    pic.set(sl, static_cast<std::uint32_t>(rng()));
    ImageView dl = layout(2 * pick(64, 480), 2 * pick(64, 480), df);
    const int cw = 2 * pick(34, sl.width / 2), ch = 2 * pick(34, sl.height / 2);
    const int cx = 2 * pick(0, (sl.width - cw) / 2), cy = 2 * pick(0, (sl.height - ch) / 2);
    Op op;
    std::string name;
    switch (pick(0, 5)) {
      case 0:
        name = "letterbox";
        op = [](const ImageView& d, const ImageView& s) { rcdl::rgaLetterbox(d, s, 114); };
        break;
      case 1:
        name = "resize";
        op = [](const ImageView& d, const ImageView& s) { rcdl::rgaResize(d, s); };
        break;
      case 2:
        name = "cvtColor";
        dl = layout(sl.width, sl.height, df);
        op = [](const ImageView& d, const ImageView& s) { rcdl::rgaCvtColor(d, s); };
        break;
      case 3:
        name = "copy";
        dl = layout(sl.width, sl.height, sf);
        op = [](const ImageView& d, const ImageView& s) { rcdl::rgaCopy(d, s); };
        break;
      default:
        name = "cropResize " + std::to_string(cx) + "," + std::to_string(cy) + " " +
               std::to_string(cw) + "x" + std::to_string(ch);
        op = [=](const ImageView& d, const ImageView& s) { rcdl::rgaCropResize(d, s, cx, cy, cw, ch); };
    }
    // What RGA takes does not depend on where the source lives: a case it refuses
    // (a scale beyond RGA3's range, say) has to be refused from both.
    std::vector<std::uint8_t> a, b;
    try {
      a = target.run(op, dl, pic.fd_view);
    } catch (const rcdl::Error&) {
    }
    try {
      b = target.run(op, dl, pic.host_view);
    } catch (const rcdl::Error&) {
    }
    if (a.empty() && b.empty()) {
      ++refused;
      continue;
    }
    ++ran;
    if (a != b) {
      ++wrong;
      std::printf("  WRONG %s  %s -> %s%s\n", name.c_str(), pic.host_view.describe().c_str(),
                  dl.describe().c_str(),
                  a.empty() ? "  (dma-buf source refused)" : b.empty() ? "  (host source refused)" : "");
    }
  }
  std::printf("random cases: %d identical, %d wrong, %d refused from both\n", ran - wrong, wrong, refused);
  return wrong + (ran == 0);
}

int sharedAddress(int iters) {
  const Picture pic(layout(1280, 720, PixelFormat::RGB888), 9);
  ImageView strip = pic.host_view;
  strip.height = strip.hstride = 64;
  strip.size = rcdl::imageBytes(strip.format, strip.wstride, strip.hstride);
  const Op op = [](const ImageView& d, const ImageView& s) { rcdl::rgaResize(d, s); };
  std::atomic<int> bad{0};
  const auto reader = [&](const ImageView& src, int out_h) {
    const ImageView dl = layout(640, out_h, PixelFormat::RGB888);
    try {
      Target target;
      const std::vector<std::uint8_t> ref = target.run(op, dl, src);
      for (int i = 0; i < iters; ++i) bad += target.run(op, dl, src) != ref;
    } catch (const rcdl::Error& e) {
      ++bad;
      std::printf("  %s\n", e.what());
    }
  };
  std::thread a(reader, strip, 64), b(reader, pic.host_view, 360);
  a.join();
  b.join();
  std::printf("two threads, one start address: %d of %d wrong\n", bad.load(), 2 * iters);
  return bad;
}

void cost() {
  struct Case {
    const char* name;
    ImageView src, dst;
    Op op;
  };
  const Op letterbox = [](const ImageView& d, const ImageView& s) { rcdl::rgaLetterbox(d, s, 114); };
  const Case cases[] = {
      {"letterbox 1920x1080 NV12 -> 640x640 RGB", layout(1920, 1080, PixelFormat::NV12),
       layout(640, 640, PixelFormat::RGB888), letterbox},
      {"letterbox 1920x1080 BGR  -> 640x640 RGB", layout(1920, 1080, PixelFormat::BGR888),
       layout(640, 640, PixelFormat::RGB888), letterbox},
      {"letterbox 3840x2160 BGR  -> 640x640 RGB", layout(3840, 2160, PixelFormat::BGR888),
       layout(640, 640, PixelFormat::RGB888), letterbox},
      {"crop 480x360 of 1080p NV12 -> 224x224 RGB", layout(1920, 1080, PixelFormat::NV12),
       layout(224, 224, PixelFormat::RGB888),
       [](const ImageView& d, const ImageView& s) { rcdl::rgaCropResize(d, s, 64, 32, 480, 360); }},
  };
  for (const Case& c : cases) {
    const Picture pic(c.src, 3);
    DmaBuf b = DmaBuf::alloc(c.dst.size);
    ImageView dst = c.dst;
    dst.fd = b.fd();
    const auto median = [&](const ImageView& src) {
      std::vector<double> ms;
      for (int i = 0; i < 65; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        c.op(dst, src);
        const std::chrono::duration<double, std::milli> d = std::chrono::steady_clock::now() - t0;
        if (i >= 5) ms.push_back(d.count());
      }
      std::nth_element(ms.begin(), ms.begin() + 30, ms.end());
      return ms[30];
    };
    const double fd = median(pic.fd_view), host = median(pic.host_view);
    std::printf("%-44s dma-buf %6.2f ms, host %6.2f ms\n", c.name, fd, host);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) {
    std::printf("RGA is not available\n");
    return 2;
  }
  const int cases = argc > 1 ? std::max(1, std::atoi(argv[1])) : 400;
  const std::uint32_t seed = argc > 2 ? static_cast<std::uint32_t>(std::atoi(argv[2])) : 1;
  int failed = randomCases(cases, seed);
  failed += sharedAddress(200);
  cost();
  std::printf("%s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

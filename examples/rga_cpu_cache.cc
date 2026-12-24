// The CPU and RGA one after the other on the same dma-buf: does each see what the other wrote?
//
//   ./rga_cpu_cache [rounds] [model] [stream.h264]      exit 0: every picture right
//
// seam   The grey border of a letterbox is a blit of its own. Here that blit is made to fail, so
//        the CPU paints the border next to the picture RGA has just written, in cache lines the
//        two share. On a dma-heap buffer, and with a model on its input tensor.
// first  The first picture RGA writes into a new context's input buffers, and its result.
// source A picture written by RGA (or, with a stream, by the video decoder) into a buffer whose
//        old content is still in the CPU's cache, then read by the CPU path.
// dirty  A picture the CPU wrote without ending its access, read by the CPU path: nothing is lost.
// result A picture the CPU path wrote, read by RGA.
// kept   The same picture read back by the CPU between syncStart() and syncEnd(), before and after
//        RGA has imported and released the buffer: both can drop what is only in the cache.
//
// Every second pair of rounds runs with the buffers also mapped for the NPU all the time. The
// kernel's cache calls act only while some device has the buffer mapped.

#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <rga/im2d.hpp>

#include "rcdl/npu/device.h"
#include "rcdl/rcdl.h"

namespace {
bool g_fail_grey = false;
long g_failed = 0;
}  // namespace

// Takes the place of librga's function for this program and for librcdl.
IM_API IM_STATUS improcess(rga_buffer_t src, rga_buffer_t dst, rga_buffer_t pat, im_rect srect, im_rect drect,
                           im_rect prect, int acquire_fence_fd, int* release_fence_fd, im_opt_t* opt, int usage) {
  using Fn = IM_STATUS (*)(rga_buffer_t, rga_buffer_t, rga_buffer_t, im_rect, im_rect, im_rect, int, int*, im_opt_t*,
                           int);
  static const Fn real =
      reinterpret_cast<Fn>(::dlsym(RTLD_NEXT, "_Z9improcess12rga_buffer_tS_S_7im_rectS0_S0_iPiP6im_opti"));
  // The border's source is the only square one here, and it is stretched over the whole canvas.
  if (g_fail_grey && src.width == src.height && drect.width == dst.width && drect.height == dst.height) {
    ++g_failed;
    return IM_STATUS_FAILED;
  }
  if (real == nullptr) return IM_STATUS_NOT_SUPPORTED;
  return real(src, dst, pat, srect, drect, prect, acquire_fence_fd, release_fence_fd, opt, usage);
}

namespace {

using rcdl::Image;
using rcdl::ImageView;
using rcdl::PixelFormat;
using rcdl::PreprocBackend;

constexpr std::uint8_t kPad = 114;

void noise(std::uint8_t* p, std::size_t n, std::uint32_t seed) {
  std::uint32_t x = seed * 2654435761u + 1u;
  for (std::size_t i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    p[i] = static_cast<std::uint8_t>(x);
  }
}

/// The picture's bytes without the row padding.
std::vector<std::uint8_t> packed(const ImageView& v) {
  const std::size_t row = std::size_t(v.width) * std::size_t(rcdl::bytesPerPixel(v.format));
  std::vector<std::uint8_t> out(row * std::size_t(v.height));
  for (int y = 0; y < v.height; ++y) std::memcpy(out.data() + y * row, v.bytePtr() + y * v.rowBytes(), row);
  return out;
}

/// What is in memory, whatever the CPU's cache says: copied out by RGA.
std::vector<std::uint8_t> inMemory(const ImageView& v) {
  Image out = Image::alloc(v.width, v.height, v.format);
  rcdl::cvtColor(out.deviceView(), v, PreprocBackend::Rga);
  out.syncStart(true, false);
  std::vector<std::uint8_t> r = packed(out.view());
  out.syncEnd(true, false);
  return r;
}

/// Keeps a dma-buf mapped for the NPU, as a decoder's pool or an imported input is.
class Held {
 public:
  Held(const Image& img, bool on) {
    static rcdl::npu::Device dev = rcdl::npu::Device::open();
    if (on) b_ = std::make_unique<rcdl::npu::Buffer>(rcdl::npu::Buffer::import(dev, img.fd()));
  }

 private:
  std::unique_ptr<rcdl::npu::Buffer> b_;
};

struct Count {
  const char* name;
  int rounds = 0, wrong = 0;
  std::size_t bytes = 0;
  void add(const std::vector<std::uint8_t>& got, const std::vector<std::uint8_t>& want,
           const std::vector<std::uint8_t>* or_this = nullptr) {
    ++rounds;
    if (got == want || (or_this != nullptr && got == *or_this)) return;
    ++wrong;
    for (std::size_t i = 0; i < want.size(); ++i) bytes += got[i] != want[i];
  }
  int print() const {
    std::printf("%-22s %d rounds, %d wrong, %zu bytes\n", name, rounds, wrong, bytes);
    return wrong;
  }
};

void fill(Image& img, std::uint32_t seed) {
  img.syncStart(true, true);
  noise(static_cast<std::uint8_t*>(img.view().data), img.bytes(), seed);
  img.syncEnd(true, true);
}

int seamHeap(int rounds) {
  Count c{"seam, dma-heap"};
  // Portrait and landscape: borders at the sides (a seam in every row) and above and below.
  for (int r = 0; r < rounds; ++r) {
    Image src = r % 2 ? Image::alloc(816, 1088, PixelFormat::RGB888) : Image::alloc(1088, 612, PixelFormat::RGB888);
    fill(src, 1000u + std::uint32_t(r));
    static Image dst = Image::alloc(640, 640, PixelFormat::RGB888);
    static Image ref = Image::alloc(640, 640, PixelFormat::RGB888);
    g_fail_grey = false;
    rcdl::letterbox(ref.deviceView(), src.deviceView(), kPad, PreprocBackend::Rga);
    const Held held(dst, r % 4 >= 2);
    fill(dst, std::uint32_t(r));  // (the old picture stays in the cache)
    g_fail_grey = true;
    rcdl::letterbox(dst.view(), src.deviceView(), kPad, PreprocBackend::Rga);
    g_fail_grey = false;
    c.add(inMemory(dst.deviceView()), inMemory(ref.deviceView()));
  }
  return c.print();
}

int seamInput(int rounds, const char* model) {
  Count c{"seam, NPU input"};
  rcdl::Engine engine(model);
  const ImageView in = rcdl::engineInputView(engine, 0, PixelFormat::RGB888);
  if (in.fd < 0) {
    std::printf("%-22s the input has no dma-buf\n", c.name);
    return 0;
  }
  Image ref = Image::alloc(in.width, in.height, PixelFormat::RGB888);
  Image host = Image::alloc(in.width, in.height, PixelFormat::RGB888);
  for (int r = 0; r < rounds; ++r) {
    Image src = r % 2 ? Image::alloc(816, 1088, PixelFormat::RGB888) : Image::alloc(1088, 612, PixelFormat::RGB888);
    fill(src, 5000u + std::uint32_t(r));
    g_fail_grey = false;
    rcdl::letterbox(ref.deviceView(), src.deviceView(), kPad, PreprocBackend::Rga);
    rcdl::letterbox(host.view(), src.view(), kPad, PreprocBackend::Cpu);
    noise(static_cast<std::uint8_t*>(in.data), in.bytes(), std::uint32_t(r));
    engine.infer();  // (writes the cache back and leaves the old picture in it)
    g_fail_grey = true;
    rcdl::letterbox(in, src.view(), kPad, PreprocBackend::Rga);
    g_fail_grey = false;
    engine.infer();
    // Right is the picture as RGA scales it, or the one the CPU scales; not a mix.
    const std::vector<std::uint8_t> cpu = inMemory(host.deviceView());
    c.add(inMemory(in), inMemory(ref.deviceView()), &cpu);
  }
  return c.print();
}

/// The first picture RGA writes into a new context's input: the driver zeroes new memory through the
/// CPU's cache, and lines of it still in there would later come down over the picture.
int firstPicture(int rounds, const char* model) {
  Count c{"first picture, input"}, s{"first picture, second"}, o{"first picture, result"};
  rcdl::Engine engine(model), ref(model);
  std::vector<std::uint8_t> push(16 << 20);
  const auto check = [&](rcdl::Engine& e, Count& count, std::uint32_t seed) {
    const ImageView in = rcdl::engineInputView(e, 0, PixelFormat::RGB888);
    if (in.fd < 0) return;
    Image src = Image::alloc(in.width, in.height, PixelFormat::RGB888);
    fill(src, seed);
    ImageView dev = in;
    dev.data = nullptr;
    rcdl::cvtColor(dev, src.deviceView(), PreprocBackend::Rga);
    noise(push.data(), push.size(), seed);  // (whatever is in the cache goes to memory)
    const std::vector<std::uint8_t> want = inMemory(src.deviceView());
    count.add(inMemory(dev), want);
    e.infer();
    rcdl::cvtColor(rcdl::engineInputView(ref, 0, PixelFormat::RGB888), src.deviceView(), PreprocBackend::Rga);
    ref.infer();
    std::vector<std::uint8_t> a, b;
    for (int i = 0; i < e.numOutputs(); ++i) {
      const auto* p = static_cast<const std::uint8_t*>(e.outputData(i));
      const auto* q = static_cast<const std::uint8_t*>(ref.outputData(i));
      a.insert(a.end(), p, p + e.outputPackedBytes(i));
      b.insert(b.end(), q, q + ref.outputPackedBytes(i));
    }
    o.add(a, b);
  };
  for (int r = 0; r < rounds; ++r) {
    const std::unique_ptr<rcdl::Engine> e = engine.dup();
    check(*e, c, 20000u + 2u * std::uint32_t(r));
    if (e->swapInput(0)) check(*e, s, 20001u + 2u * std::uint32_t(r));
  }
  return c.print() + s.print() + o.print();
}

int source(int rounds) {
  Count hw{"source, RGA wrote it"}, dirty{"dirty source"}, res{"result, RGA reads it"}, kept{"result kept"}, after{"result kept after RGA"};
  Image from = Image::alloc(1280, 720, PixelFormat::RGB888), src = Image::alloc(1280, 720, PixelFormat::RGB888);
  Image dst = Image::alloc(640, 640, PixelFormat::RGB888);
  std::vector<std::uint8_t> want(640 * 640 * 3), got(want.size());
  const ImageView w = rcdl::hostView(want.data(), 640, 640, PixelFormat::RGB888);
  const ImageView g = rcdl::hostView(got.data(), 640, 640, PixelFormat::RGB888);
  for (int r = 0; r < rounds; ++r) {
    const Held h1(src, r % 4 >= 2), h2(dst, r % 4 >= 2);
    const auto read = [&] {
      dst.syncStart(true, false);
      std::vector<std::uint8_t> v = packed(dst.view());
      dst.syncEnd(true, false);
      return v;
    };
    fill(from, 9000u + std::uint32_t(r));
    ImageView plain = from.view();
    plain.fd = -1;
    rcdl::letterbox(w, plain, kPad, PreprocBackend::Cpu);

    fill(src, std::uint32_t(r));
    rcdl::cvtColor(src.deviceView(), from.deviceView(), PreprocBackend::Rga);
    rcdl::letterbox(g, src.view(), kPad, PreprocBackend::Cpu);
    hw.add(got, want);

    std::memcpy(src.view().data, from.view().data, from.bytes());
    rcdl::letterbox(g, src.view(), kPad, PreprocBackend::Cpu);
    dirty.add(got, want);

    rcdl::letterbox(dst.view(), plain, kPad, PreprocBackend::Cpu);
    kept.add(read(), want);
    rcdl::letterbox(dst.view(), plain, kPad, PreprocBackend::Cpu);
    res.add(inMemory(dst.deviceView()), want);
    after.add(read(), want);
  }
  return hw.print() + dirty.print() + kept.print() + res.print() + after.print();
}

/// The decoder's buffers go round; each is mapped once here and read after every frame, so its
/// last picture is in the cache when the next one is written.
int decoded(int rounds, const char* path) {
  Count c{"source, decoder wrote it"};
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr) return std::printf("cannot open the stream\n"), 1;
  rcdl::VideoDecConfig cfg;
  cfg.codec = rcdl::VideoCodec::H264;
  rcdl::VideoDecoder dec(cfg);
  std::map<ino_t, void*> maps;
  std::vector<std::uint8_t> buf(256 * 1024), want(640 * 640 * 3), got(want.size());
  const ImageView w = rcdl::hostView(want.data(), 640, 640, PixelFormat::RGB888);
  const ImageView g = rcdl::hostView(got.data(), 640, 640, PixelFormat::RGB888);
  std::size_t len = 0, fed = 0;
  for (int idle = 0; c.rounds < rounds && idle < 1000;) {
    if (fed == len) {
      len = std::fread(buf.data(), 1, buf.size(), f);
      fed = 0;
      if (len == 0) break;
    }
    if (dec.feed(buf.data() + fed, len - fed, 0, 5)) fed = len;
    rcdl::VideoFrame frame;
    ++idle;
    while (c.rounds < rounds && dec.receive(frame, 5)) {
      idle = 0;
      ImageView v = frame.view();
      struct stat st {};
      ::fstat(v.fd, &st);
      void*& map = maps[st.st_ino];
      if (map == nullptr) map = ::mmap(nullptr, v.bytes(), PROT_READ, MAP_SHARED, v.fd, 0);
      if (map == MAP_FAILED) return std::printf("mmap failed\n"), 1;
      v.data = map;
      rcdl::letterbox(g, v, kPad, PreprocBackend::Cpu);
      Image copy = Image::alloc(v.width, v.height, v.format);  // (a fresh buffer: nothing old in the cache)
      ImageView dev = v;
      dev.data = nullptr;
      rcdl::cvtColor(copy.deviceView(), dev, PreprocBackend::Rga);
      copy.syncStart(true, false);
      ImageView plain = copy.view();
      plain.fd = -1;
      plain.yuv_range = v.yuv_range;
      plain.yuv_matrix = v.yuv_matrix;
      rcdl::letterbox(w, plain, kPad, PreprocBackend::Cpu);
      copy.syncEnd(true, false);
      c.add(got, want);
      volatile std::uint8_t sink = 0;
      for (std::size_t i = 0; i < v.bytes(); i += 64) sink = sink + static_cast<std::uint8_t*>(map)[i];
    }
  }
  std::fclose(f);
  return c.print() + (c.rounds == 0 ? 1 : 0);
}

/// What the synchronisation costs: the CPU path from a dma-buf and from the same bytes as plain memory.
void cost() {
  for (const auto& [w, h] : {std::pair{1920, 1080}, std::pair{3840, 2160}}) {
    Image src = Image::alloc(w, h, PixelFormat::NV12);
    fill(src, 7);
    std::vector<std::uint8_t> out(640 * 640 * 3);
    const ImageView d = rcdl::hostView(out.data(), 640, 640, PixelFormat::RGB888);
    ImageView plain = src.view();
    plain.fd = -1;
    double ms[2] = {1e9, 1e9};
    for (int r = 0; r < 60; ++r)
      for (int k = 0; k < 2; ++k) {
        const auto t = std::chrono::steady_clock::now();
        rcdl::letterbox(d, k ? src.view() : plain, kPad, PreprocBackend::Cpu);
        ms[k] = std::min(ms[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
      }
    std::printf("cost %dx%d NV12        plain memory %.2f ms, dma-buf %.2f ms\n", w, h, ms[0], ms[1]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) return std::printf("RGA is not available\n"), 2;
  const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 200;
  int wrong = 0;
  try {
    wrong += seamHeap(rounds);
    if (argc > 2 && argv[2][0] != '\0') {
      wrong += seamInput(rounds, argv[2]);
      wrong += firstPicture(std::max(1, rounds / 20), argv[2]);
    }
    wrong += source(rounds);
    if (argc > 3) wrong += decoded(rounds, argv[3]);
    cost();
  } catch (const std::exception& e) {
    std::printf("%s\n", e.what());
    return 1;
  }
  std::printf("the border's blit was made to fail %ld times\n", g_failed);
  if (g_failed == 0) return 1;
  return wrong ? 1 : 0;
}

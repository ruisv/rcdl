// The CPU and RGA one after the other on the same dma-buf: does each see what the other wrote?
//
//   ./rga_cpu_cache [rounds] [model] [stream.h264] [face] [liveness a] [liveness b] [whole body]
//   ./rga_cpu_cache input rounds model   (`filled` alone, for any model whose first input has a dma-buf, float too)
//   exit 0: every picture right; "" leaves an argument out
//
// seam   The grey border of a letterbox is a blit of its own. Here that blit is made to fail, so
//        the CPU paints the border next to the picture RGA has just written, in cache lines the
//        two share. On a dma-heap buffer, and with a model on its input tensor.
// filled The CPU fills a model's input, RGA writes another picture into it, with and without a run in
//        between: the result is the second picture's.
// first  The first picture RGA writes into a new context's input buffers, and its result.
// source A picture written by RGA (or, with a stream, by the video decoder) into a buffer whose
//        old content is still in the CPU's cache, then read by the CPU path.
// dirty  A picture the CPU wrote without ending its access, read by the CPU path: nothing is lost.
// result A picture the CPU path wrote, read by RGA.
// boxes  The tasks that crop with the CPU (ReID, faces, whole bodies) on a picture RGA wrote: one box,
//        and several under one CpuReads, which make one synchronisation.
// kept   The same picture read back by the CPU between syncStart() and syncEnd(), before and after
//        RGA has imported and released the buffer: both can drop what is only in the cache.
//
// Every second pair of rounds runs with the buffers also mapped for the NPU all the time. The
// kernel's cache calls act only while some device has the buffer mapped.

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <rga/im2d.hpp>

#include "rcdl/npu/device.h"
#include "rcdl/rcdl.h"

namespace {
bool g_fail_grey = false;
long g_failed = 0;
long g_too_far = 0;  // jobs that scale by more than 16, which every core refuses
int g_sync_fd = -1;  // count the synchronisations of this buffer
long g_syncs = 0;
}  // namespace

// Takes the place of libc's function for this program and for librcdl.
extern "C" int ioctl(int fd, unsigned long request, ...) noexcept {
  std::va_list ap;
  va_start(ap, request);
  void* arg = va_arg(ap, void*);
  va_end(ap);
  if (fd == g_sync_fd && request == DMA_BUF_IOCTL_SYNC) ++g_syncs;
  return static_cast<int>(::syscall(SYS_ioctl, fd, request, arg));
}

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
  const auto far = [](int a, int b) { return a > 0 && b > 0 && (a > 16 * b || b > 16 * a); };
  if (far(srect.width, drect.width) || far(srect.height, drect.height)) ++g_too_far;
  return real(src, dst, pat, srect, drect, prect, acquire_fence_fd, release_fence_fd, opt, usage);
}

// The border of an RK3576 is a colour fill, and a blit only where that fails.
extern "C" IM_STATUS imfill_t(rga_buffer_t dst, im_rect rect, int color, int sync) {
  using Fn = IM_STATUS (*)(rga_buffer_t, im_rect, int, int);
  static const Fn real = reinterpret_cast<Fn>(::dlsym(RTLD_NEXT, "imfill_t"));
  if (g_fail_grey && rect.width == dst.width && rect.height == dst.height) return IM_STATUS_FAILED;
  if (real == nullptr) return IM_STATUS_NOT_SUPPORTED;
  return real(dst, rect, color, sync);
}

namespace {

using rcdl::Image;
using rcdl::ImageView;
using rcdl::PixelFormat;
using rcdl::PreprocBackend;

constexpr std::uint8_t kPad = 114;
/// A crop of this side is the CPU's work on every chip: into a model's input of more than 160 it grows more
/// than 16 times, beyond every RGA core. (24 x 40 was too narrow for an RK3588's, not for an RK3576's.)
constexpr int kTiny = 10;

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

/// setInput() with one picture, no run, then RGA writes another: the run must read the second. And the
/// same with a run between the two, whose picture the CPU has read back.
int filledBefore(int rounds, const char* model) {
  Count c{"setInput, then RGA"}, d{"run, then RGA"}, f{"CPU preproc, then RGA"}, g{"rgaFill, then RGA"};
  if (rounds < 4) rounds = 4;
  rcdl::Engine engine(model), ref(model);
  const ImageView in = rcdl::engineInputView(engine, 0, PixelFormat::RGB888);
  if (in.fd < 0) return 0;
  std::vector<std::uint8_t> old(engine.inputPackedBytes(0));
  volatile std::uint8_t sink = 0;
  const auto results = [](rcdl::Engine& e) {
    std::vector<std::uint8_t> v;
    for (int i = 0; i < e.numOutputs(); ++i) {
      const auto* p = static_cast<const std::uint8_t*>(e.outputData(i));
      v.insert(v.end(), p, p + e.outputPackedBytes(i));
    }
    return v;
  };
  for (int r = 0; r < rounds; ++r) {
    Image src = Image::alloc(in.width, in.height, PixelFormat::RGB888);
    fill(src, 40000u + std::uint32_t(r));
    noise(old.data(), old.size(), std::uint32_t(r));
    if (r % 4 == 3) {  // (as in a letterbox of one's own: all of it grey, then the picture)
      rcdl::rgaFill(in, 0, 0, in.width, in.height, 0xFF000000u | std::uint32_t(r) * 0x030507u);
    } else if (r % 4 == 2) {
      Image before = Image::alloc(in.width, in.height, PixelFormat::RGB888);
      fill(before, 50000u + std::uint32_t(r));
      rcdl::cvtColor(in, before.view(), PreprocBackend::Cpu);
    } else {
      engine.setInput(0, old.data(), old.size());
    }
    if (r % 4 == 1) engine.infer();
    const auto* p = static_cast<const std::uint8_t*>(in.data);
    for (std::size_t k = 0; r % 4 == 1 && k < in.bytes(); k += 64) sink = p[k];
    ImageView dev = in;
    dev.data = nullptr;
    rcdl::cvtColor(dev, src.deviceView(), PreprocBackend::Rga);
    engine.infer();
    const std::vector<std::uint8_t> want = inMemory(src.deviceView());
    ref.setInput(0, want.data(), want.size());
    ref.infer();
    (r % 4 == 3 ? g : r % 4 == 2 ? f : r % 4 ? d : c).add(results(engine), results(ref));
  }
  (void)sink;
  std::printf("%-22s filled by %s\n", g.name, rcdl::rgaHwFillUsable(in) ? "RGA, which shows nothing about the cache" : "the CPU");
  return c.print() + d.print() + f.print() + g.print();
}

/// `filled` for an input of any type: its bytes as an RGBA picture, which RGA copies as they are. librknnrt
/// reads a float input with the CPU, so what the CPU has cached must go.
int anyInput(int rounds, const char* model) {
  Count c{"setInput, then RGA"}, d{"run, then RGA"}, f{"failed run, then RGA"};
  // (tests/test_letterbox.py puts a library in front of librknnrt whose rknn_run() fails while RKNN_RUN_FAILS is set)
  const int kinds = std::getenv("RKNN_RUN_CAN_FAIL") != nullptr ? 3 : 2;
  rcdl::Engine engine(model), ref(model);
  const std::size_t bytes = engine.inputBytes(0);
  int w = 0, h = 0;
  for (int x = 80; x <= 1280; x += 16) {  // (what does not fill a row stays as it is)
    const int y = static_cast<int>(std::min<std::size_t>(bytes / 4 / std::size_t(x), 4096));
    if (y >= 2 && x * y > w * h) w = x, h = y;
  }
  if (engine.inputFd(0) < 0 || w == 0) return std::printf("the input has no dma-buf, or is too small for RGA\n"), 1;
  ImageView in = rcdl::hostView(engine.inputData(0), w, h, PixelFormat::RGBA8888);
  in.data = nullptr;  // (for RGA alone)
  in.fd = engine.inputFd(0);
  in.no_fd_sync = true;
  const auto content = [&](std::uint32_t seed) {
    std::vector<std::uint8_t> v(bytes);
    std::uint32_t x = seed * 2654435761u + 1u;
    const auto next = [&] { return x ^= x << 13, x ^= x >> 17, x ^= x << 5; };
    const std::size_t n = std::size_t(w) * std::size_t(h) * 4;
    if (engine.inputType(0) == rcdl::TensorType::Float32) {
      for (std::size_t k = 0; k < n; k += 4) {
        const float f = float(int(next() % 2001) - 1000) / 1000.0f;
        std::memcpy(v.data() + k, &f, 4);
      }
    } else {
      noise(v.data(), n, seed);
    }
    return v;
  };
  const auto others = [&](rcdl::Engine& e) {
    for (int i = 1; i < e.numInputs(); ++i) {
      const std::vector<std::uint8_t> zero(e.inputPackedBytes(i));
      e.setInput(i, zero.data(), zero.size());
    }
  };
  const auto results = [](rcdl::Engine& e) {
    std::vector<std::uint8_t> v;
    for (int i = 0; i < e.numOutputs(); ++i) {
      const auto* p = static_cast<const std::uint8_t*>(e.outputData(i));
      v.insert(v.end(), p, p + e.outputPackedBytes(i));
    }
    return v;
  };
  others(engine);
  others(ref);
  volatile std::uint8_t sink = 0;
  int same = 0;
  for (int r = 0; r < rounds; ++r) {
    const std::vector<std::uint8_t> old = content(2u * std::uint32_t(r)), now = content(2u * std::uint32_t(r) + 1u);
    Image src = Image::alloc(w, h, PixelFormat::RGBA8888);
    src.syncStart(true, true);
    std::memcpy(src.view().data, now.data(), src.bytes());
    src.syncEnd(true, true);
    if (r % kinds == 2) {  // a new context, whose fd nobody has asked for before the run fails
      const std::unique_ptr<rcdl::Engine> e = engine.dup();
      others(*e);
      e->setInput(0, old.data(), old.size());
      ::setenv("RKNN_RUN_FAILS", "1", 1);
      bool failed = false;
      try {
        e->infer();
      } catch (const std::exception&) {
        failed = true;
      }
      ::unsetenv("RKNN_RUN_FAILS");
      if (!failed) return std::printf("the run did not fail\n"), 1;
      ImageView dev = in;
      dev.fd = e->inputFd(0);
      rcdl::cvtColor(dev, src.deviceView(), PreprocBackend::Rga);
      e->infer();
      ref.setInput(0, now.data(), now.size());
      ref.infer();
      f.add(results(*e), results(ref));
      continue;
    }
    engine.setInput(0, old.data(), old.size());
    std::vector<std::uint8_t> before;
    if (r % kinds) {
      engine.infer();
      before = results(engine);
      const auto* p = static_cast<const std::uint8_t*>(engine.inputData(0));
      for (std::size_t k = 0; k < bytes; k += 64) sink = p[k];
    }
    rcdl::cvtColor(in, src.deviceView(), PreprocBackend::Rga);
    engine.infer();
    ref.setInput(0, now.data(), now.size());
    ref.infer();
    const std::vector<std::uint8_t> want = results(ref);
    same += r % kinds && before == want;
    (r % kinds ? d : c).add(results(engine), want);
  }
  (void)sink;
  if (same == d.rounds) return std::printf("the result does not depend on the input\n"), 1;
  return c.print() + d.print() + (kinds > 2 ? f.print() : 0);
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

/// A task that crops boxes with the CPU: its result for box `b` of a picture, as floats.
struct Task {
  std::string name;
  int every;  // of how many rounds one is run
  std::function<std::vector<float>(const ImageView&, int)> run;
};

/// The engines behind the tasks: "" leaves one out.
class Tasks {
 public:
  Tasks(const char* classifier, char** more, int n) {
    list.push_back({"reidPreprocess", 1, [](const ImageView& v, int b) {
                      std::vector<float> f;
                      const auto [x, y] = at(v, b);
                      rcdl::reidPreprocess(v, x, y, x + 120, y + 240, 128, 256, rcdl::ReidConfig(), f);
                      return f;
                    }});
    if (classifier != nullptr) {  // (any model of one output; the boxes are too small for RGA, see kTiny)
      embedder_ = std::make_unique<rcdl::ImageEmbedder>(engine(classifier));
      list.push_back({"ImageEmbedder", 5, [this](const ImageView& v, int b) {
                        const auto [x, y] = at(v, b);
                        return embedder_->embed(v, x, y, x + float(kTiny), y + float(kTiny));
                      }});
    }
    const auto given = [&](int i) { return i < n && more[i][0] != '\0'; };
    if (given(0)) {
      face_ = std::make_unique<rcdl::FaceRecognizer>(engine(more[0]));
      list.push_back({"FaceRecognizer", 10, [this](const ImageView& v, int b) {
                        const auto [x, y] = at(v, b);
                        const float five[10] = {x + 35, y + 50, x + 85, y + 52, x + 60, y + 80, x + 40, y + 105, x + 82, y + 107};
                        return face_->embed(v, five);
                      }});
    }
    if (given(1) && given(2)) {
      rcdl::Engine& first = engine(more[1]);
      live_ = std::make_unique<rcdl::FaceLiveness>(first, &engine(more[2]));
      list.push_back({"FaceLiveness", 10, [this](const ImageView& v, int b) {
                        const auto [x, y] = at(v, b);
                        std::vector<float> all;
                        for (const auto& p : live_->probabilities(v, x, y, x + 90, y + 110)) all.insert(all.end(), p.begin(), p.end());
                        return all;
                      }});
    }
    if (given(3)) {
      body_ = std::make_unique<rcdl::WholeBodyEstimator>(engine(more[3]));
      list.push_back({"WholeBodyEstimator", 10, [this](const ImageView& v, int b) {
                        const auto [x, y] = at(v, b);
                        std::vector<float> all;
                        for (const rcdl::Keypoint& k : body_->estimate(v, x, y, x + 120, y + 240)) all.insert(all.end(), {k.x, k.y, k.score});
                        return all;
                      }});
    }
  }
  std::vector<Task> list;

 private:
  static std::pair<float, float> at(const ImageView& v, int b) {
    return {float(40 + b * 150 % (v.width - 200)), float(20 + b * 60 % (v.height - 300))};
  }
  rcdl::Engine& engine(const char* path) {
    engines_.push_back(std::make_unique<rcdl::Engine>(path));
    return *engines_.back();
  }
  std::vector<std::unique_ptr<rcdl::Engine>> engines_;
  std::unique_ptr<rcdl::ImageEmbedder> embedder_;
  std::unique_ptr<rcdl::FaceRecognizer> face_;
  std::unique_ptr<rcdl::FaceLiveness> live_;
  std::unique_ptr<rcdl::WholeBodyEstimator> body_;
};

std::vector<std::uint8_t> bytesOf(const std::vector<float>& f) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(f.data());
  return std::vector<std::uint8_t>(p, p + f.size() * sizeof(float));
}

/// Crops of one picture that RGA wrote, against the same picture in plain memory: one box alone, and
/// several under one CpuReads.
int boxes(int rounds, const Tasks& tasks) {
  int wrong = 0;
  constexpr int kBoxes = 4;
  Image from = Image::alloc(1280, 720, PixelFormat::BGR888), src = Image::alloc(1280, 720, PixelFormat::BGR888);
  for (const Task& t : tasks.list) {
    const std::string one_name = t.name + ", one", many_name = t.name + ", many";
    const std::string own_name = t.name + ", own sync";
    Count one{one_name.c_str()}, many{many_name.c_str()}, own{own_name.c_str()};
    long most = 0, single = 0;
    for (int r = 0; r < std::max(4, rounds / t.every); ++r) {
      const Held held(src, r % 4 >= 2);
      ImageView plain = from.view();
      plain.fd = -1;
      const auto written = [&](std::uint32_t seed) {  // `from` anew, and RGA's copy of it in `src`
        fill(from, seed);
        fill(src, seed + 1u);  // (the old picture stays in the cache)
        rcdl::cvtColor(src.deviceView(), from.deviceView(), PreprocBackend::Rga);
      };
      written(40000u + 4u * std::uint32_t(r));
      g_sync_fd = src.fd();
      g_syncs = 0;
      const std::vector<float> got = t.run(src.view(), r % kBoxes);
      single = std::max(single, g_syncs);
      one.add(bytesOf(got), bytesOf(t.run(plain, r % kBoxes)));
      // A caller that synchronises by itself as well, and writes half of the picture before the call.
      written(41000u + 4u * std::uint32_t(r));
      src.syncStart(true, true);
      const std::size_t half = src.bytes() / 2;
      noise(plain.bytePtr() + half, half, std::uint32_t(r));
      std::memcpy(src.view().bytePtr() + half, plain.bytePtr() + half, half);
      own.add(bytesOf(t.run(src.view(), r % kBoxes)), bytesOf(t.run(plain, r % kBoxes)));
      src.syncEnd(true, true);
      own.add(inMemory(src.deviceView()), packed(plain));
      written(40002u + 4u * std::uint32_t(r));
      g_syncs = 0;
      std::vector<std::vector<float>> all;
      {
        const rcdl::CpuReads once(src.view());
        for (int b = 0; b < kBoxes; ++b) all.push_back(t.run(src.view(), b));
      }
      most = std::max(most, g_syncs);
      g_sync_fd = -1;
      for (int b = 0; b < kBoxes; ++b) many.add(bytesOf(all[std::size_t(b)]), bytesOf(t.run(plain, b)));
    }
    // Three calls make one: what the CPU wrote goes out, the cache is dropped, the end.
    std::printf("%-22s synchronisation calls: one box %ld, %d boxes %ld\n", t.name.c_str(), single, kBoxes, most);
    wrong += one.print() + many.print() + own.print() + (most == 3 && single == 3 ? 0 : 1);
  }
  return wrong;
}

/// What TrackingPipeline does with its detections: under one CpuReads, crops RGA makes and crops it
/// refuses take turns on the same picture. Against the same calls one by one on a clean copy.
int mixed(int rounds, const char* model) {
  Count c{"RGA and CPU crops mixed"};
  rcdl::Engine engine(model);
  rcdl::ImageEmbedder emb(engine);
  Image from = Image::alloc(1280, 720, PixelFormat::BGR888), src = Image::alloc(1280, 720, PixelFormat::BGR888);
  int by_rga[2] = {}, by_cpu[2] = {};  // [1]: the tiny ones
  for (int r = 0; r < std::max(4, rounds / 10); ++r) {
    const Held held(src, r % 4 >= 2);
    fill(from, 60000u + std::uint32_t(r));
    Image clean = Image::alloc(1280, 720, PixelFormat::BGR888);
    rcdl::cvtColor(clean.deviceView(), from.deviceView(), PreprocBackend::Rga);
    fill(src, std::uint32_t(r));  // (the old picture stays in the cache)
    rcdl::cvtColor(src.deviceView(), from.deviceView(), PreprocBackend::Rga);
    const auto run = [&](const ImageView& v, int b) {
      const float x = 30.0f + 140.0f * float(b), y = 40.0f + 30.0f * float(b);
      std::vector<float> f = b % 2 ? emb.embed(v, x, y, x + float(kTiny), y + float(kTiny)) : emb.embed(v, x, y, x + 220, y + 400);
      ++(emb.lastBackend() == PreprocBackend::Rga ? by_rga : by_cpu)[b % 2];
      return bytesOf(f);
    };
    std::vector<std::vector<std::uint8_t>> got;
    {
      const rcdl::CpuReads once(src.view());
      for (int b = 0; b < 6; ++b) got.push_back(run(src.view(), b));
    }
    for (int b = 0; b < 6; ++b) c.add(got[std::size_t(b)], run(clean.view(), b));
  }
  std::printf("%-22s 220x400: RGA %d, CPU %d; %dx%d: RGA %d, CPU %d\n", "crops made by", by_rga[0], by_cpu[0], kTiny, kTiny,
              by_rga[1], by_cpu[1]);
  return c.print() + (by_rga[0] > 0 && by_cpu[1] > 0 ? 0 : 1);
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
void cost(const Tasks& tasks) {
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
  // Crops from a 1080p picture that a device has mapped, inference included.
  Image src = Image::alloc(1920, 1080, PixelFormat::BGR888);
  fill(src, 7);
  const Held held(src, true);
  for (const Task& t : tasks.list)
    for (const int n : {1, 10, 30}) {
      if (n == 30 && t.every > 1) continue;  // (with a model it takes long, and 10 say the same)
      std::vector<double> ms[3];
      const int rounds = std::max(15, 60 / t.every);
      for (int r = 0; r < rounds; ++r)
        for (int k = 0; k < 3; ++k) {
          ImageView v = src.view();
          if (k == 0) v.fd = -1;
          const auto start = std::chrono::steady_clock::now();
          {
            std::unique_ptr<rcdl::CpuReads> once;
            if (k == 2) once = std::make_unique<rcdl::CpuReads>(v);
            for (int b = 0; b < n; ++b) t.run(v, b);
          }
          ms[k].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
      for (auto& m : ms) std::sort(m.begin(), m.end());
      const double none = ms[0][std::size_t(rounds / 2)], each = ms[1][std::size_t(rounds / 2)], all = ms[2][std::size_t(rounds / 2)];
      std::printf("cost %-18s %2d boxes  no sync %.2f ms, one for each box %.2f ms (%+.1f %%), one for all %.2f ms (%+.1f %%)\n",
                  t.name.c_str(), n, none, each, 100 * (each / none - 1), all, 100 * (all / none - 1));
    }
}

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) return std::printf("RGA is not available\n"), 2;
  if (argc > 3 && std::strcmp(argv[1], "input") == 0) {
    try {
      return anyInput(std::max(4, std::atoi(argv[2])), argv[3]) ? 1 : 0;
    } catch (const std::exception& e) {
      return std::printf("%s\n", e.what()), 1;
    }
  }
  const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 200;
  int wrong = 0;
  try {
    wrong += seamHeap(rounds);
    if (argc > 2 && argv[2][0] != '\0') {
      wrong += seamInput(rounds, argv[2]);
      wrong += filledBefore(rounds, argv[2]);
      wrong += firstPicture(std::max(1, rounds / 20), argv[2]);
    }
    wrong += source(rounds);
    const Tasks tasks(argc > 2 && argv[2][0] != '\0' ? argv[2] : nullptr, argv + 4, argc - 4);
    wrong += boxes(rounds, tasks);
    if (argc > 2 && argv[2][0] != '\0') wrong += mixed(rounds, argv[2]);
    if (argc > 3 && argv[3][0] != '\0') wrong += decoded(rounds, argv[3]);
    cost(tasks);
  } catch (const std::exception& e) {
    std::printf("%s\n", e.what());
    return 1;
  }
  std::printf("the border's blit was made to fail %ld times\n", g_failed);
  std::printf("jobs that no RGA core scales as far as: %ld\n", g_too_far);
  if (g_failed == 0 || g_too_far != 0) return 1;
  return wrong ? 1 : 0;
}

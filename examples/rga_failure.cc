// RGA stops working: who reports it, and who does the work instead?
//
//   ./rga_failure [classifier model] [EdgeSAM encoder] [EdgeSAM decoder]      exit 0: as documented
//
// Every RGA job of this process can be made to fail before it reaches the driver. Then:
//   PreprocBackend::Rga   raises rcdl::Error; the CPU must not do the work without a word;
//   PreprocBackend::Auto  the CPU does it, the picture is the CPU path's, and `used` says so.
// With only the grey border's job failing, both give a right picture: the CPU adds the border, or
// does the whole picture where it cannot (the NPU's input). `used` is then who scaled the picture.

#include <sys/ioctl.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <errno.h>

#include <rga/im2d.hpp>

#include "rcdl/rcdl.h"

namespace {
bool g_fail_all = false, g_fail_grey = false;
long g_failed = 0;
}  // namespace

// In the place of libc's: RGA's job requests (librga's old and new interface) fail on demand.
extern "C" int ioctl(int fd, unsigned long req, ...) noexcept {
  using Fn = int (*)(int, unsigned long, void*);
  static const Fn real = reinterpret_cast<Fn>(::dlsym(RTLD_NEXT, "ioctl"));
  va_list ap;
  va_start(ap, req);
  void* arg = va_arg(ap, void*);
  va_end(ap);
  const unsigned type = (req >> 8) & 0xff, nr = req & 0xff;
  if (g_fail_all && (req == 0x5017 || req == 0x5018 || (type == 'r' && (nr == 5 || nr == 6)))) {
    ++g_failed;
    errno = EIO;
    return -1;
  }
  return real(fd, req, arg);
}

// In the place of librga's: the border's job alone (its source is the only square one here, and it
// goes over the whole canvas).
IM_API IM_STATUS improcess(rga_buffer_t src, rga_buffer_t dst, rga_buffer_t pat, im_rect srect, im_rect drect,
                           im_rect prect, int acquire_fence_fd, int* release_fence_fd, im_opt_t* opt, int usage) {
  using Fn = IM_STATUS (*)(rga_buffer_t, rga_buffer_t, rga_buffer_t, im_rect, im_rect, im_rect, int, int*, im_opt_t*,
                           int);
  static const Fn real =
      reinterpret_cast<Fn>(::dlsym(RTLD_NEXT, "_Z9improcess12rga_buffer_tS_S_7im_rectS0_S0_iPiP6im_opti"));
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
using Bytes = std::vector<std::uint8_t>;

constexpr std::uint8_t kPad = 114;
int g_wrong = 0;

void line(const std::string& name, const char* fails, const char* backend, const std::string& got, bool good) {
  std::printf("%-34s %-7s %-5s %-30s %s\n", name.c_str(), fails, backend, got.c_str(), good ? "ok" : "WRONG");
  g_wrong += !good;
}

enum class Want { Error, Cpu, BorderByCpu };

/// `op(backend, &used)` does the operation and returns its result.
using Op = std::function<Bytes(PreprocBackend, PreprocBackend*)>;

void check(const std::string& name, const char* fails, PreprocBackend backend, const Op& op, Want want, const Bytes& cpu,
           const Bytes& hw) {
  const long before = g_failed;
  g_fail_all = std::strcmp(fails, "all") == 0;
  g_fail_grey = !g_fail_all;
  PreprocBackend used = PreprocBackend::Auto;
  std::string got;
  bool good = false;
  try {
    const Bytes r = op(backend, &used);
    g_fail_all = g_fail_grey = false;
    const bool right = r == cpu || (want == Want::BorderByCpu && r == hw);
    got = std::string(right ? "right picture" : "OTHER PICTURE") + ", used " + rcdl::backendName(used);
    good = right && used == (want == Want::BorderByCpu ? PreprocBackend::Rga : PreprocBackend::Cpu) && want != Want::Error;
  } catch (const rcdl::Error&) {
    got = "rcdl::Error";
    good = want == Want::Error;
  }
  g_fail_all = g_fail_grey = false;
  if (g_failed == before && fails[0] != '-') got += ", no job failed", good = false;
  line(name, fails, rcdl::backendName(backend), got, good);
}

/// All RGA jobs failing: an error with Rga, the CPU's result with Auto (`no_cpu`: an error too).
void broken(const std::string& name, const Op& op, bool no_cpu = false) {
  PreprocBackend used;
  const Bytes cpu = no_cpu ? Bytes() : op(PreprocBackend::Cpu, &used);
  check(name, "all", PreprocBackend::Rga, op, Want::Error, cpu, cpu);
  check(name, "all", PreprocBackend::Auto, op, no_cpu ? Want::Error : Want::Cpu, cpu, cpu);
  op(PreprocBackend::Rga, &used);  // (and it works again; throws if not)
}

/// Only the border's job failing. `whole`: the CPU has to make the whole picture then.
void borderless(const std::string& name, const Op& op, bool whole = false) {
  PreprocBackend used;
  const Bytes cpu = op(PreprocBackend::Cpu, &used), hw = op(PreprocBackend::Rga, &used);
  for (PreprocBackend b : {PreprocBackend::Rga, PreprocBackend::Auto}) check(name, "border", b, op, whole ? Want::Cpu : Want::BorderByCpu, cpu, hw);
}

/// What is in memory, copied out by RGA.
Bytes inMemory(ImageView v) {
  v.data = nullptr;
  Image out = Image::alloc(v.width, v.height, v.format);
  const bool a = g_fail_all, g = g_fail_grey;
  g_fail_all = g_fail_grey = false;
  rcdl::rgaCopy(out.deviceView(), v);
  g_fail_all = a, g_fail_grey = g;
  out.syncStart(true, false);
  const std::size_t row = std::size_t(v.width) * 3;
  Bytes r(row * std::size_t(v.height));
  for (int y = 0; y < v.height; ++y) std::memcpy(r.data() + std::size_t(y) * row, out.view().bytePtr() + std::size_t(y) * out.view().rowBytes(), row);
  out.syncEnd(true, false);
  return r;
}

void picture(Image& img) {
  img.syncStart(true, true);
  auto* p = static_cast<std::uint8_t*>(img.view().data);
  for (std::size_t i = 0; i < img.bytes(); ++i) p[i] = std::uint8_t(40 + (i / 1021) % 90 + (i % 61));
  img.syncEnd(true, true);
}

}  // namespace

int main(int argc, char** argv) {
  if (!rcdl::rgaAvailable()) return std::printf("RGA is not available\n"), 2;
  try {
    Image rgb = Image::alloc(1088, 612, PixelFormat::RGB888), nv12 = Image::alloc(1088, 612, PixelFormat::NV12);
    picture(rgb);
    picture(nv12);
    Image heap = Image::alloc(640, 640, PixelFormat::RGB888);
    Bytes host(640 * 640 * 3);

    std::unique_ptr<rcdl::Engine> engine;
    if (argc > 1 && argv[1][0] != '\0') engine = std::make_unique<rcdl::Engine>(argv[1]);
    struct Dst {
      const char* name;
      ImageView view;
    };
    std::vector<Dst> dsts{{"dma-buf", heap.view()}, {"dma-buf by fd", heap.deviceView()},
                          {"plain memory", rcdl::hostView(host.data(), 640, 640, PixelFormat::RGB888)}};
    if (engine) {
      dsts.push_back({"NPU input", rcdl::engineInputView(*engine, 0, PixelFormat::RGB888)});
      if (dsts.back().view.fd < 0) dsts.pop_back();
    }
    for (const Dst& d : dsts) {
      const auto out = [&d]() -> Bytes {
        if (d.view.fd >= 0) return inMemory(d.view);
        return Bytes(d.view.bytePtr(), d.view.bytePtr() + d.view.bytes());
      };
      for (const Image* src : {&rgb, &nv12}) {
        const std::string to = std::string(src == &rgb ? " RGB -> " : " NV12 -> ") + d.name;
        const auto flush = [&] {  // (the driver does not sync its own buffers by fd: the engine does)
          if (engine && d.view.fd == engine->inputFd(0)) engine->infer();
        };
        const Op letterbox = [&](PreprocBackend b, PreprocBackend* used) {
          rcdl::letterbox(d.view, src->deviceView(), kPad, b, {}, used);
          flush();
          return out();
        };
        broken("letterbox" + to, letterbox);
        borderless("letterbox" + to, letterbox, engine && d.view.fd >= 0 && d.view.fd == engine->inputFd(0));
        broken("resize" + to, [&](PreprocBackend b, PreprocBackend* used) {
          rcdl::resize(d.view, src->deviceView(), b, {}, used);
          flush();
          return out();
        });
      }
    }
    {  // so flat that nothing of it is left: the border is all there is, and too low for RGA to paint
      Image flat = Image::alloc(2720, 2, PixelFormat::RGB888);
      picture(flat);
      Image low = Image::alloc(640, 16, PixelFormat::RGB888);
      const Op op = [&](PreprocBackend b, PreprocBackend* used) {
        rcdl::letterbox(low.view(), flat.deviceView(), kPad, b, {}, used);
        return inMemory(low.view());
      };
      PreprocBackend used;
      const Bytes cpu = op(PreprocBackend::Cpu, &used);
      check("letterbox, nothing but border", "-", PreprocBackend::Rga, op, Want::Cpu, cpu, cpu);
    }
    Image same = Image::alloc(1088, 612, PixelFormat::RGB888);
    broken("cvtColor NV12 -> RGB", [&](PreprocBackend b, PreprocBackend* used) {
      rcdl::cvtColor(same.view(), nv12.deviceView(), b, {}, used);
      return inMemory(same.view());
    });

    if (engine) {
      const auto bytes = [](const std::vector<float>& v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
        return Bytes(p, p + v.size() * sizeof(float));
      };
      // A picture with an address can be cropped by the CPU; a decoded frame by fd alone cannot.
      for (const bool by_fd : {false, true}) {
        const ImageView src = by_fd ? nv12.deviceView() : rgb.view();
        const std::string of = by_fd ? " crop of a frame" : " crop of a picture";
        const Op classify = [&](PreprocBackend b, PreprocBackend* used) {
          rcdl::ClsConfig cfg;
          cfg.top_k = 0;
          rcdl::ClsPreproc pre;
          pre.backend = b;
          rcdl::Classifier c(*engine, cfg, pre);
          std::vector<float> v;
          for (const rcdl::ClsResult& r : c.classify(src)) v.push_back(float(r.class_id)), v.push_back(r.score);
          *used = c.lastBackend();
          return bytes(v);
        };
        const Op embed = [&](PreprocBackend b, PreprocBackend* used) {
          rcdl::EmbedPreproc pre;
          pre.backend = b;
          rcdl::ImageEmbedder e(*engine, rcdl::EmbedConfig(), pre);
          const std::vector<float> v = e.embed(src, 100, 50, 700, 500);
          *used = e.lastBackend();
          return bytes(v);
        };
        broken("Classifier" + of, classify, by_fd);
        broken("ImageEmbedder" + of, embed, by_fd);
      }
    }
    if (argc > 3) {
      rcdl::Engine encoder(argv[2]), decoder(argv[3]);
      rcdl::PromptableSegmenter seg(encoder, decoder);
      const Op set = [&](PreprocBackend b, PreprocBackend* used) {
        seg.setImage(rgb.deviceView(), b);
        *used = seg.lastBackend();
        const auto* p = static_cast<const std::uint8_t*>(encoder.outputData(0));
        return Bytes(p, p + encoder.outputPackedBytes(0));
      };
      broken("PromptableSegmenter", set);
      borderless("PromptableSegmenter", set);
    }

    // No choice of backend: always the CPU, or the CPU where RGA cannot.
    {
      const auto both = [](const char* name, const std::function<Bytes()>& op, bool fails) {
        const Bytes want = op();
        g_fail_all = true;
        std::string got;
        bool good = false;
        try {
          good = op() == want;
          got = good ? "right" : "OTHER PICTURE";
          good = good && !fails;
        } catch (const rcdl::Error&) {
          got = "rcdl::Error";
          good = fails;
        }
        g_fail_all = false;
        line(name, "all", "-", got, good);
      };
      both("reidPreprocess", [&] {
        std::vector<float> v;
        rcdl::reidPreprocess(rgb.view(), 100, 50, 400, 500, 128, 256, rcdl::ReidConfig(), v);
        const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
        return Bytes(p, p + v.size() * sizeof(float));
      }, false);
      both("rgaFill", [&] {
        picture(heap);
        rcdl::rgaFill(heap.view(), 101, 51, 300, 200, 0xFF102030u);
        return inMemory(heap.view());
      }, false);
      both("rgaDrawRects, auto", [&] {
        picture(heap);
        rcdl::rgaDrawRect(heap.view(), 101, 51, 300, 200, 0xFF102030u);
        return inMemory(heap.view());
      }, false);
      both("rgaCopy", [&] {
        rcdl::rgaCopy(same.deviceView(), rgb.deviceView());
        return Bytes();
      }, true);
      Image low = Image::alloc(640, 640, PixelFormat::RGB888, 0, 0, rcdl::DmaBuf::Heap::SystemDma32);
      if (rcdl::rgaHwFillUsable(low.view())) {
        both("rgaDrawRects, rga", [&] {
          rcdl::rgaDrawRect(low.view(), 101, 51, 300, 200, 0xFF102030u, 2, PreprocBackend::Rga);
          return Bytes();
        }, true);
      }
    }
  } catch (const std::exception& e) {
    std::printf("%s\n", e.what());
    return 1;
  }
  std::printf("%ld RGA jobs were made to fail, %d results not as documented\n", g_failed, g_wrong);
  return g_wrong || g_failed == 0 ? 1 : 0;
}

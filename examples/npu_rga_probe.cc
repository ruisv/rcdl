// SPDX-License-Identifier: Apache-2.0
//
// RGA -> NPU without a copy: RGA converts and scales an NV12 frame straight
// into memory the NPU reads, and an rcdl::npu::Conv2d with PixelInput reads
// those pixels in place as the first layer of a network. No CPU pass touches
// the image between the source frame and the first layer's output.
//
// RGA is reached one of two ways (--rga):
//   /dev/videoN  a mainline kernel's V4L2 RGA driver (rockchip-rga);
//   librga       a vendor kernel's /dev/rga through librga (builds with RGA).
// The frame is shared one of two ways (--frame):
//   export  the NPU allocates it and exports a dma-buf that RGA writes, for an
//           NPU driver that cannot import scattered foreign pages;
//   import  RGA writes a dma-heap buffer (rcdl::DmaBuf, the memory RGA and the
//           video decoder use on a vendor kernel) and the NPU imports it
//           (builds with RGA).
//
//   npu_rga_probe [--rga /dev/videoN|librga] [--frame import|export]
//                 [--format rgb24|rgbx] [--src WxH] [--dst WxH] [--frames N]
//                 [--check N] [--core N] [--colorspace default|601|709]
//
// The first --check frames are verified: the NPU's output must equal the CPU
// reference computed on the bytes RGA actually wrote (bit-exact), and RGA's
// colour conversion is compared with the usual YCbCr matrices (the source is
// declared as --colorspace; "default" leaves it to the driver, which for
// librga means rcdl's default, BT.601 limited range). The other frames run
// back to back for timing: RGA job, NPU job, and the two together.
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#ifdef RCDL_HAVE_RGA
#include "rcdl/core/dma_buf.h"
#include "rcdl/preproc/image.h"
#include "rcdl/preproc/rga.h"
#endif

#ifndef V4L2_PIX_FMT_RGBX32
#define V4L2_PIX_FMT_RGBX32 v4l2_fourcc('X', 'B', '2', '4')
#endif

using rcdl::Error;
using rcdl::npu::Buffer;
using rcdl::npu::Conv2d;
using rcdl::npu::Conv2dDesc;
using rcdl::npu::Device;

namespace {

double nowUs() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

[[noreturn]] void sysFail(const std::string& what) {
  throw Error(-errno, what + ": " + std::strerror(errno));
}

void xioctl(int fd, unsigned long req, void* arg, const char* what) {
  int r;
  do r = ioctl(fd, req, arg);
  while (r < 0 && errno == EINTR);
  if (r < 0) sysFail(what);
}

/// One RGA job set up for a fixed format pair: an NV12 source the CPU fills
/// (`y`, `uv`, rows of `src_bpl` bytes) and a destination dma-buf of
/// `dst_size` bytes in rows of `dst_bpl`.
struct Rga {
  uint8_t* y = nullptr;
  uint8_t* uv = nullptr;
  uint32_t src_bpl = 0, dst_bpl = 0, dst_size = 0;
  virtual ~Rga() = default;
  /// Brackets the CPU's writes into the source.
  virtual void beginSourceWrite() {}
  virtual void endSourceWrite() {}
  /// Converts the source into the dma-buf `dst_fd` and waits.
  virtual void run(int dst_fd, size_t dst_len) = 0;
};

/// The V4L2 memory-to-memory RGA driver: the source in an MMAP buffer.
struct RgaM2m : Rga {
  int fd = -1;
  uint8_t* src_map = nullptr;
  size_t src_len = 0;

  RgaM2m(const std::string& node, int sw, int sh, int dw, int dh, uint32_t dst_fourcc, int dst_bpp,
         const std::string& colorspace) {
    fd = open(node.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) sysFail("open " + node);
    v4l2_capability cap{};
    xioctl(fd, VIDIOC_QUERYCAP, &cap, "VIDIOC_QUERYCAP");
    std::printf("rga: %s (%s, %s)\n", node.c_str(), reinterpret_cast<char*>(cap.driver),
                reinterpret_cast<char*>(cap.card));

    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    f.fmt.pix_mp.width = sw;
    f.fmt.pix_mp.height = sh;
    f.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
    f.fmt.pix_mp.num_planes = 1;
    f.fmt.pix_mp.plane_fmt[0].bytesperline = sw;
    if (colorspace == "601" || colorspace == "709") {
      // Video: limited range, the matrix of the standard.
      f.fmt.pix_mp.colorspace = colorspace == "601" ? V4L2_COLORSPACE_SMPTE170M : V4L2_COLORSPACE_REC709;
      f.fmt.pix_mp.ycbcr_enc = colorspace == "601" ? V4L2_YCBCR_ENC_601 : V4L2_YCBCR_ENC_709;
      f.fmt.pix_mp.quantization = V4L2_QUANTIZATION_LIM_RANGE;
    }
    xioctl(fd, VIDIOC_S_FMT, &f, "S_FMT source");
    std::printf("source colorspace %u ycbcr_enc %u quantization %u (as the driver kept them)\n",
                f.fmt.pix_mp.colorspace, f.fmt.pix_mp.ycbcr_enc, f.fmt.pix_mp.quantization);
    src_bpl = f.fmt.pix_mp.plane_fmt[0].bytesperline;

    f = {};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    f.fmt.pix_mp.width = dw;
    f.fmt.pix_mp.height = dh;
    f.fmt.pix_mp.pixelformat = dst_fourcc;
    f.fmt.pix_mp.num_planes = 1;
    f.fmt.pix_mp.plane_fmt[0].bytesperline = dw * dst_bpp;
    xioctl(fd, VIDIOC_S_FMT, &f, "S_FMT destination");
    if (f.fmt.pix_mp.pixelformat != dst_fourcc) throw Error(-1, "RGA refused the destination format");
    dst_bpl = f.fmt.pix_mp.plane_fmt[0].bytesperline;
    dst_size = f.fmt.pix_mp.plane_fmt[0].sizeimage;

    v4l2_requestbuffers rb{};
    rb.count = 1;
    rb.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    rb.memory = V4L2_MEMORY_MMAP;
    xioctl(fd, VIDIOC_REQBUFS, &rb, "REQBUFS source");
    v4l2_plane pl{};
    v4l2_buffer b{};
    b.type = rb.type;
    b.memory = rb.memory;
    b.index = 0;
    b.m.planes = &pl;
    b.length = 1;
    xioctl(fd, VIDIOC_QUERYBUF, &b, "QUERYBUF source");
    src_len = pl.length;
    void* p = mmap(nullptr, src_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, pl.m.mem_offset);
    if (p == MAP_FAILED) sysFail("mmap source");
    src_map = static_cast<uint8_t*>(p);
    y = src_map;
    uv = src_map + size_t(src_bpl) * sh;

    rb = {};
    rb.count = 1;
    rb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    rb.memory = V4L2_MEMORY_DMABUF;
    xioctl(fd, VIDIOC_REQBUFS, &rb, "REQBUFS destination (DMABUF)");

    int t = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    xioctl(fd, VIDIOC_STREAMON, &t, "STREAMON source");
    t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    xioctl(fd, VIDIOC_STREAMON, &t, "STREAMON destination");
  }
  ~RgaM2m() override {
    if (src_map) munmap(src_map, src_len);
    if (fd >= 0) close(fd);
  }

  void run(int dst_fd, size_t dst_len) override {
    v4l2_plane sp{}, dp{};
    v4l2_buffer s{}, d{};
    s.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    s.memory = V4L2_MEMORY_MMAP;
    s.index = 0;
    s.m.planes = &sp;
    s.length = 1;
    sp.bytesused = uint32_t(src_len);
    d.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    d.memory = V4L2_MEMORY_DMABUF;
    d.index = 0;
    d.m.planes = &dp;
    d.length = 1;
    dp.m.fd = dst_fd;
    dp.length = uint32_t(dst_len);
    xioctl(fd, VIDIOC_QBUF, &d, "QBUF destination");
    xioctl(fd, VIDIOC_QBUF, &s, "QBUF source");
    pollfd pf{fd, POLLIN, 0};
    if (poll(&pf, 1, 2000) <= 0) throw Error(-1, "RGA job timed out");
    xioctl(fd, VIDIOC_DQBUF, &d, "DQBUF destination");
    xioctl(fd, VIDIOC_DQBUF, &s, "DQBUF source");
    if (d.flags & V4L2_BUF_FLAG_ERROR) throw Error(-1, "RGA flagged the job as failed");
  }
};

#ifdef RCDL_HAVE_RGA
/// librga on a vendor kernel: the source is an NV12 rcdl::Image (dma-heap
/// system), the job one rcdl::rgaResize (scale + colour conversion, RGA3).
struct RgaLib : Rga {
  rcdl::Image src;
  rcdl::ImageView dst;
  rcdl::YuvColorSpace yuv;

  RgaLib(int sw, int sh, int dw, int dh, bool rgbx, const std::string& colorspace) {
    if (!rcdl::rgaAvailable()) throw Error(-1, "librga is not usable on this board");
    std::string ver = rcdl::rgaVersion();  // several lines: fold them onto one
    for (char& ch : ver)
      if (ch == '\n') ch = ' ';
    while (!ver.empty() && ver.back() == ' ') ver.pop_back();
    std::printf("rga: librga (%s)\n", ver.c_str());
    if (colorspace == "709") yuv = {rcdl::YuvRange::kStudioToFull, rcdl::YuvMatrix::kBt709};
    else if (colorspace != "default" && colorspace != "601")
      throw Error(-1, "librga takes --colorspace default, 601 or 709");
    std::printf("source colorspace: %s limited range\n", colorspace == "709" ? "BT.709" : "BT.601");
    src = rcdl::Image::alloc(sw, sh, rcdl::PixelFormat::NV12);
    const rcdl::ImageView v = src.view();
    y = v.bytePtr();
    uv = v.bytePtr() + v.uvOffset();
    src_bpl = uint32_t(v.rowBytes());
    dst.width = dw;
    dst.height = dh;
    dst.wstride = dw;
    dst.hstride = dh;
    dst.format = rgbx ? rcdl::PixelFormat::RGBA8888 : rcdl::PixelFormat::RGB888;
    dst_bpl = uint32_t(dst.rowBytes());
    dst_size = uint32_t(dst.bytes());
  }
  void beginSourceWrite() override { src.syncStart(false, true); }
  void endSourceWrite() override { src.syncEnd(false, true); }
  void run(int dst_fd, size_t dst_len) override {
    dst.fd = dst_fd;
    dst.size = dst_len;
    rcdl::rgaResize(dst, src.deviceView(), yuv);
  }
};
#endif

uint8_t clampQ(int64_t v) { return uint8_t(std::min<int64_t>(127, std::max<int64_t>(-128, v)) + 128); }
uint8_t clamp8(double v) { return uint8_t(std::min(255.0, std::max(0.0, std::round(v)))); }

}  // namespace

int main(int argc, char** argv) {
#ifdef RCDL_HAVE_RGA
  // A vendor kernel has /dev/rga and no V4L2 RGA.
  const bool vendor = access("/dev/rga", F_OK) == 0;
#else
  const bool vendor = false;
#endif
  std::string rga_node = vendor ? "librga" : "/dev/video0", format = "rgb24", colorspace = "default";
  std::string frame_mode;
  int sw = 1280, sh = 720, dw = 640, dh = 640, frames = 200, check = 5, core = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(2);
      return argv[++i];
    };
    auto wh = [&](int& w, int& h) {
      if (std::sscanf(next().c_str(), "%dx%d", &w, &h) != 2) std::exit(2);
    };
    if (a == "--rga") rga_node = next();
    else if (a == "--frame") frame_mode = next();
    else if (a == "--format") format = next();
    else if (a == "--src") wh(sw, sh);
    else if (a == "--dst") wh(dw, dh);
    else if (a == "--frames") frames = std::atoi(next().c_str());
    else if (a == "--check") check = std::atoi(next().c_str());
    else if (a == "--colorspace") colorspace = next();
    else if (a == "--core") core = std::atoi(next().c_str());
    else {
      std::fprintf(stderr,
                   "usage: %s [--rga /dev/videoN|librga] [--frame import|export] [--format rgb24|rgbx] "
                   "[--src WxH] [--dst WxH] [--frames N] [--check N] [--core N] "
                   "[--colorspace default|601|709]\n",
                   argv[0]);
      return 2;
    }
  }
  const bool rgbx = format == "rgbx";
  const int bpp = rgbx ? 4 : 3;
  const bool use_librga = rga_node == "librga";
  if (frame_mode.empty()) frame_mode = use_librga ? "import" : "export";
  if (frame_mode != "import" && frame_mode != "export") {
    std::fprintf(stderr, "--frame takes import or export\n");
    return 2;
  }
  try {
    Device dev = Device::open();
    std::unique_ptr<Rga> rga_owner;
    if (use_librga) {
#ifdef RCDL_HAVE_RGA
      rga_owner = std::make_unique<RgaLib>(sw, sh, dw, dh, rgbx, colorspace);
#else
      throw Error(-1, "this build has no librga (--rga librga needs a build with RGA)");
#endif
    } else {
      rga_owner = std::make_unique<RgaM2m>(rga_node, sw, sh, dw, dh,
                                           rgbx ? V4L2_PIX_FMT_RGBX32 : V4L2_PIX_FMT_RGB24, bpp, colorspace);
    }
    Rga& rga = *rga_owner;
    if (rga.dst_bpl % bpp) throw Error(-1, "destination stride is not a whole number of pixels");
    const int stride_px = int(rga.dst_bpl / bpp);
    std::printf("source NV12 %dx%d (stride %u), destination %s %dx%d (stride %d px, %u bytes)\n", sw, sh,
                rga.src_bpl, format.c_str(), dw, dh, stride_px, rga.dst_size);

    // The frame RGA writes and the NPU reads.
    const size_t frame_bytes = (size_t(rga.dst_size) + 4095) / 4096 * 4096;
    std::unique_ptr<Buffer> frame;
    int frame_fd = -1;
#ifdef RCDL_HAVE_RGA
    rcdl::DmaBuf heap_frame;
#endif
    if (frame_mode == "export") {
      // Allocated by the NPU and exported.
      frame = std::make_unique<Buffer>(dev, frame_bytes, Buffer::kCacheable, 1u << core);
      frame->syncToDevice();  // no dirty lines from the driver's zeroing over RGA's output
      frame_fd = frame->exportFd();
    } else {
#ifdef RCDL_HAVE_RGA
      // Allocated where RGA and the decoder allocate, and imported by the NPU.
      heap_frame = rcdl::DmaBuf::alloc(frame_bytes, rcdl::DmaBuf::Heap::System);
      frame = std::make_unique<Buffer>(Buffer::import(dev, heap_frame.fd()));
      frame_fd = ::fcntl(heap_frame.fd(), F_DUPFD_CLOEXEC, 0);
#else
      throw Error(-1, "--frame import needs a build with RGA (rcdl::DmaBuf)");
#endif
    }
    std::printf("frame: %s, %zu bytes at NPU address 0x%llx\n",
                frame_mode == "export" ? "NPU buffer, exported to RGA" : "dma-heap system, imported by the NPU",
                frame_bytes, (unsigned long long)frame->dmaAddr());

    // First layer of a detector: 3x3 stride 2, 3 -> 16 channels, x / 255.
    Conv2dDesc d;
    d.in_h = dh;
    d.in_w = dw;
    d.in_c = 3;
    d.out_c = 16;
    d.kernel_h = d.kernel_w = 3;
    d.stride = 2;
    d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = 1;
    d.input = {1.0f / 255.0f, 0};
    d.weight = {0.01f, 128};
    d.output = {0.05f, 60};
    d.pixels.enabled = true;
    d.pixels.channels = bpp;
    d.pixels.stride = stride_px;
    for (int c = 0; c < 3; ++c) d.pixels.std[c] = 255.f;
    std::mt19937 rng(7);
    std::vector<uint8_t> w(size_t(d.out_c) * 9 * 3);
    for (auto& v : w) v = uint8_t(68 + rng() % 121);
    std::vector<int32_t> bias(d.out_c);
    for (auto& v : bias) v = int32_t(rng() % 2001) - 1000;
    Conv2d conv(dev, d, w.data(), bias.data(), core);
    conv.bindInput(frame.get());
    const auto& rq = conv.requant();
    const auto& pc = conv.pixelConvert();
    const int OH = d.outH(), OW = d.outW(), OC = d.out_c;
    std::vector<uint8_t> out(size_t(OH) * OW * OC);

    double rga_us = 0, npu_us = 0, both_us = 0, rga_min = 1e30, npu_min = 1e30, both_min = 1e30;
    int bad_frames = 0;
    double worst_rgb = 0;
    uint8_t* const Y = rga.y;
    uint8_t* const UV = rga.uv;
    for (int f = 0; f < frames; ++f) {
      // A moving test card: gradients plus a square that walks across (the
      // timing frames reuse the last one).
      if (f <= check) {
        rga.beginSourceWrite();
        for (int y = 0; y < sh; ++y)
          for (int x = 0; x < sw; ++x) {
            const bool box = std::abs(x - (f * 37) % sw) < 80 && std::abs(y - sh / 2) < 80;
            Y[size_t(y) * rga.src_bpl + x] = box ? 235 : uint8_t(16 + (x * 219) / sw);
          }
        for (int y = 0; y < sh / 2; ++y)
          for (int x = 0; x < sw / 2; ++x) {
            UV[size_t(y) * rga.src_bpl + 2 * x] = uint8_t(16 + (y * 2 * 224) / sh);
            UV[size_t(y) * rga.src_bpl + 2 * x + 1] = uint8_t(240 - (x * 2 * 224) / sw);
          }
        rga.endSourceWrite();
      }

      const double t0 = nowUs();
      rga.run(frame_fd, frame_bytes);
      const double t_rga = nowUs() - t0;
      conv.run();
      const double t_npu = conv.lastNpuUs();
      const double t_both = nowUs() - t0;
      if (f >= check) {
        rga_us += t_rga;
        npu_us += t_npu;
        both_us += t_both;
        rga_min = std::min(rga_min, t_rga);
        npu_min = std::min(npu_min, t_npu);
        both_min = std::min(both_min, t_both);
        continue;  // timing frames: no CPU work between jobs
      }
      conv.readOutput(out.data());

      // Reference on what RGA wrote (read through the frame's CPU mapping).
      frame->syncFromDevice();
      const uint8_t* img = frame->as<const uint8_t>();
      if (!img) throw Error(-1, "the frame has no CPU mapping");
      std::vector<uint8_t> q(size_t(dh) * dw * 3);
      for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
          for (int c = 0; c < 3; ++c) {
            int64_t prod = int64_t(img[size_t(y) * rga.dst_bpl + size_t(x) * bpp + c]) * pc.scale[c];
            if (pc.shift[c]) prod += int64_t(1) << (pc.shift[c] - 1);
            q[(size_t(y) * dw + x) * 3 + c] = clampQ((prod >> pc.shift[c]) + pc.offset[c]);
          }
      size_t mismatch = 0;
      for (int oy = 0; oy < OH; ++oy)
        for (int ox = 0; ox < OW; ++ox)
          for (int oc = 0; oc < OC; ++oc) {
            int64_t s = bias[oc];
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = oy * 2 - 1 + ky;
              if (iy < 0 || iy >= dh) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = ox * 2 - 1 + kx;
                if (ix < 0 || ix >= dw) continue;
                for (int ic = 0; ic < 3; ++ic)
                  s += int64_t(q[(size_t(iy) * dw + ix) * 3 + ic] - d.input.zero_point) *
                       (w[((size_t(oc) * 3 + ky) * 3 + kx) * 3 + ic] - d.weight.zero_point);
              }
            }
            const int64_t prod = (s >> rq.truncate) * int64_t(rq.scale);
            const uint8_t ref = clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset);
            mismatch += out[(size_t(oy) * OW + ox) * OC + oc] != ref;
          }
      bad_frames += mismatch != 0;

      // RGA's conversion against the usual YCbCr matrices, nearest source
      // pixel, away from the box edges (scaling filters differ there). Mean
      // absolute error per matrix; the one RGA uses comes out near 1.
      struct Matrix { const char* name; double ky, y0, rv, gu, gv, bu; bool full; };
      static const Matrix mats[] = {
          {"601-limited", 1.164, 16, 1.596, 0.392, 0.813, 2.017, false},
          {"601-full", 1.0, 0, 1.402, 0.344, 0.714, 1.772, true},
          {"709-limited", 1.164, 16, 1.793, 0.213, 0.533, 2.112, false},
          {"709-full", 1.0, 0, 1.5748, 0.1873, 0.4681, 1.8556, true},
      };
      double mae[4] = {0, 0, 0, 0};
      size_t samples = 0;
      for (int y = 8; y < dh - 8; y += 7)
        for (int x = 8; x < dw - 8; x += 7) {
          const int sx = x * sw / dw, sy = y * sh / dh;
          const bool near_box = std::abs(sx - (f * 37) % sw) < 100 && std::abs(sy - sh / 2) < 100;
          if (near_box) continue;
          ++samples;
          for (int m = 0; m < 4; ++m) {
            const Matrix& M = mats[m];
            const double Yv = M.ky * (Y[size_t(sy) * rga.src_bpl + sx] - M.y0);
            const double U = (UV[size_t(sy / 2) * rga.src_bpl + (sx / 2) * 2] - 128.0);
            const double V = (UV[size_t(sy / 2) * rga.src_bpl + (sx / 2) * 2 + 1] - 128.0);
            const uint8_t rgb[3] = {clamp8(Yv + M.rv * V), clamp8(Yv - M.gu * U - M.gv * V),
                                    clamp8(Yv + M.bu * U)};
            for (int c = 0; c < 3; ++c)
              mae[m] += std::abs(double(img[size_t(y) * rga.dst_bpl + size_t(x) * bpp + c]) - rgb[c]) / 3.0;
          }
        }
      int best = 0;
      for (int m = 1; m < 4; ++m)
        if (mae[m] < mae[best]) best = m;
      const double worst = mae[best] / double(samples);
      worst_rgb = std::max(worst_rgb, worst);
      if (f == 0) {
        std::printf("RGA colour conversion, mean |error| per matrix:");
        for (int m = 0; m < 4; ++m) std::printf(" %s %.2f", mats[m].name, mae[m] / double(samples));
        std::printf("\n");
      }
      if (f == 0 || mismatch)
        std::printf("frame %d: npu vs reference on RGA's bytes: %zu / %zu differ\n", f, mismatch,
                    out.size());
    }
    close(frame_fd);
    const int timed = std::max(1, frames - check);
    std::printf("%d checked frame(s): %d not bit-exact; RGA vs closest matrix, mean |error| %.2f\n", check,
                bad_frames, worst_rgb);
    std::printf("%d timed frames: rga %.0f us (min %.0f), npu %.0f us (min %.0f), rga+npu %.0f us (min %.0f)\n",
                frames - check, rga_us / timed, rga_min, npu_us / timed, npu_min, both_us / timed, both_min);
    const bool pass = bad_frames == 0;
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

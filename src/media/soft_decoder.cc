#include "soft_decoder.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "rcdl/core/dma_buf.h"
#include "rcdl/core/status.h"

#include "frame_copies.h"
#include "stream_start.h"

#if RCDL_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
}
#endif

namespace rcdl::detail {

void packNv12Chroma(const std::uint8_t* u, const std::uint8_t* v, int width, std::uint8_t* uv) {
  for (int i = 0; i < width; ++i) {
    uv[2 * i] = u[i];
    uv[2 * i + 1] = v[i];
  }
}

void packNv15(const std::uint16_t* y, int width, std::uint8_t* out) {
  const auto put = [&out](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
    out[0] = std::uint8_t(a);
    out[1] = std::uint8_t((a >> 8 & 3) | b << 2);
    out[2] = std::uint8_t((b >> 6 & 15) | c << 4);
    out[3] = std::uint8_t((c >> 4 & 63) | d << 6);
    out[4] = std::uint8_t(d >> 2);
    out += 5;
  };
  int i = 0;
  for (; i + 4 <= width; i += 4) put(y[i], y[i + 1], y[i + 2], y[i + 3]);
  if (i < width) {
    const auto at = [&](int k) { return y[std::min(i + k, width - 1)]; };
    put(at(0), at(1), at(2), at(3));
  }
}

#if RCDL_HAVE_FFMPEG

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kReady = 2;  // pictures that wait for receive()
constexpr auto kSayAfter = std::chrono::seconds(2);  // no room for so long: tell why
constexpr auto kAskedLately = std::chrono::milliseconds(500);

const AVCodec* findDecoder(VideoCodec codec) {
  // By name: FFmpeg's own "av1" only drives hardware, and there may be decoders for this VPU too.
  switch (codec) {
    case VideoCodec::VP8: return avcodec_find_decoder_by_name("vp8");
    case VideoCodec::VP9: return avcodec_find_decoder_by_name("vp9");
    case VideoCodec::AV1: {
      const AVCodec* c = avcodec_find_decoder_by_name("libdav1d");
      return c != nullptr ? c : avcodec_find_decoder_by_name("libaom-av1");
    }
    default: return nullptr;
  }
}

int alignUp(int v, int a) { return (v + a - 1) / a * a; }

}  // namespace

std::string softDecoderName(VideoCodec codec) {
  const AVCodec* c = findDecoder(codec);
  return c != nullptr ? c->name : "";
}

struct SoftDecoder::Impl {
  VideoDecConfig cfg;

  std::atomic<unsigned> resets{0};  // all that began
  std::mutex dec_mu_;  // the three below, taken before mu_
  AVCodecContext* ctx = nullptr;
  AVPacket* packet = nullptr;
  AVFrame* picture = nullptr;
  FrameCopies pool;
  std::vector<std::uint16_t> row_;
  KeyPictureSearch key_search;
  bool key_fed = false;  // before a key picture there is nothing to decode, and nothing is damaged

  mutable std::mutex mu_;
  std::optional<Clock::time_point> waiting;  // since when feed() has had no room
  Clock::time_point asked{};                 // when it was last called without room
  bool said = false;                         // it was because of the caller's frames, and that was reported
  std::condition_variable ready_cv;
  struct Picture {
    std::shared_ptr<DmaBuf> buf;
    ImageView view;
    std::uint64_t pts;
  };
  std::deque<Picture> ready;
  int width = 0, height = 0, hor_stride = 0, ver_stride = 0;
  bool eos_fed = false, eos_seen = false, any_fed = false, any_out = false;
  std::uint64_t frames = 0, first_index = 0;
  DmaBuf::Heap heap = DmaBuf::Heap::System;
  std::atomic<std::uint64_t> dropped{0};
  // Pictures that wait or that the caller holds. Shared: a frame may be let go after the decoder.
  std::shared_ptr<std::atomic<int>> out = std::make_shared<std::atomic<int>>(0);

  ~Impl() {
    av_frame_free(&picture);
    av_packet_free(&packet);
    avcodec_free_context(&ctx);
  }

  bool room() const {
    return ready.size() < kReady && out->load() < int(kReady) + std::max(1, cfg.extra_buffers);
  }

  // It is no error, the caller may only be slow. But one that never lets go waits for ever.
  void sayWaiting() {
    const int held = out->load() - int(ready.size());
    if (!ready.empty() || said) {
      waiting.reset();
      return;
    }
    const auto now = Clock::now();
    if (!waiting || now - asked > kAskedLately) waiting = now;  // (nobody waited in between)
    asked = now;
    if (now - *waiting < kSayAfter) return;
    said = true;
    std::fprintf(stderr, "RCDL VideoDecoder: no free frame buffer: %d frames are held and extra_buffers is %d. "
                 "Release frames, or set extra_buffers to as many as you keep.\n", held, cfg.extra_buffers);
  }

  std::shared_ptr<DmaBuf> buffer(std::size_t bytes) {
    try {
      return pool.get(bytes, heap);
    } catch (const Error&) {
      if (heap == DmaBuf::Heap::System) throw;
    }
    // As for the VPU's frames: without that heap, the ordinary one.
    auto b = pool.get(bytes, DmaBuf::Heap::System);
    std::lock_guard<std::mutex> lock(mu_);
    heap = DmaBuf::Heap::System;
    return b;
  }

  // One packet, or null for the end of the stream. Everything it gives is ready afterwards.
  void decode(const AVPacket* p) {
    bool bad = false;
    int ret = avcodec_send_packet(ctx, p);
    if (ret == AVERROR(ENOMEM)) throw Error(ret, "VideoDecoder: no memory for the software decoder");
    if (ret < 0 && ret != AVERROR_EOF) bad = true;
    for (;;) {
      ret = avcodec_receive_frame(ctx, picture);
      if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
      if (ret < 0) {
        // One broken packet can be reported by both calls: it was one picture.
        if (bad) break;
        bad = true;
        continue;
      }
      if ((picture->flags & AV_FRAME_FLAG_CORRUPT) != 0 || picture->decode_error_flags != 0) {
        ++dropped;
      } else {
        deliver();
      }
      av_frame_unref(picture);
    }
    if (bad) ++dropped;
  }

  void deliver() {
    const bool gray = picture->format == AV_PIX_FMT_GRAY8 || picture->format == AV_PIX_FMT_GRAY10LE;
    const bool deep = picture->format == AV_PIX_FMT_YUV420P10LE || picture->format == AV_PIX_FMT_GRAY10LE;
    if (!gray && !deep && picture->format != AV_PIX_FMT_YUV420P && picture->format != AV_PIX_FMT_YUVJ420P)
      throw Error(-1, "VideoDecoder: the stream has changed to a format that is not 4:2:0 with 8 or 10 bit");
    const int w = picture->width, h = picture->height;
    // Whole blocks of 64 samples: a row length that RGA, NPU and encoder all take.
    const int pixels = alignUp(w, 64), rows = alignUp(h, 16);
    const int stride = deep ? pixels / 4 * 5 : pixels;
    const std::size_t luma = std::size_t(stride) * std::size_t(rows);
    std::shared_ptr<DmaBuf> buf = buffer(luma + luma / 2);

    auto* y = static_cast<std::uint8_t*>(buf->data());
    std::uint8_t* uv = y + luma;
    const int cw = (w + 1) / 2, ch = (h + 1) / 2;
    buf->syncStart(/*read=*/false, /*write=*/true);
    for (int r = 0; r < h; ++r) {
      const std::uint8_t* s = picture->data[0] + std::ptrdiff_t(r) * picture->linesize[0];
      if (deep) {
        packNv15(reinterpret_cast<const std::uint16_t*>(s), w, y + std::size_t(r) * std::size_t(stride));
      } else {
        std::memcpy(y + std::size_t(r) * std::size_t(stride), s, std::size_t(w));
      }
    }
    if (deep) row_.assign(std::size_t(2 * cw), 512);
    for (int r = 0; r < ch; ++r) {
      std::uint8_t* d = uv + std::size_t(r) * std::size_t(stride);
      if (gray && !deep) {
        std::memset(d, 128, std::size_t(2 * cw));
        continue;
      }
      if (!gray) {
        const std::uint8_t* u = picture->data[1] + std::ptrdiff_t(r) * picture->linesize[1];
        const std::uint8_t* v = picture->data[2] + std::ptrdiff_t(r) * picture->linesize[2];
        if (!deep) {
          packNv12Chroma(u, v, cw, d);
          continue;
        }
        for (int i = 0; i < cw; ++i) {
          row_[std::size_t(2 * i)] = reinterpret_cast<const std::uint16_t*>(u)[i];
          row_[std::size_t(2 * i + 1)] = reinterpret_cast<const std::uint16_t*>(v)[i];
        }
      }
      packNv15(row_.data(), 2 * cw, d);
    }
    buf->syncEnd(/*read=*/false, /*write=*/true);

    Picture p;
    p.view.width = w;
    p.view.height = h;
    p.view.format = deep ? PixelFormat::Unknown : PixelFormat::NV12;  // (as the VPU's 10 bit pictures)
    p.view.wstride = stride;
    p.view.hstride = rows;
    p.view.fd = buf->fd();
    p.view.size = buf->size();
    p.view.below4g = buf->below4G();
    if (cfg.codec != VideoCodec::VP8) {  // (VP8 says nothing of its levels)
      if (picture->color_range == AVCOL_RANGE_JPEG) p.view.yuv_range = YuvRange::kAsIs;
      if (picture->color_range == AVCOL_RANGE_MPEG) p.view.yuv_range = YuvRange::kStudioToFull;
      if (picture->colorspace == AVCOL_SPC_BT709) p.view.yuv_matrix = YuvMatrix::kBt709;
      if (picture->colorspace == AVCOL_SPC_BT470BG || picture->colorspace == AVCOL_SPC_SMPTE170M)
        p.view.yuv_matrix = YuvMatrix::kBt601;
    }
    if (p.view.yuv_range == YuvRange::kAuto) p.view.yuv_range = cfg.yuv.range;
    if (p.view.yuv_matrix == YuvMatrix::kAuto) p.view.yuv_matrix = cfg.yuv.matrix;
    p.pts = picture->pts == AV_NOPTS_VALUE ? 0 : std::uint64_t(picture->pts);
    ++*out;
    p.buf = std::shared_ptr<DmaBuf>(buf.get(), [buf, n = out](DmaBuf*) mutable {
      buf.reset();
      --*n;
    });

    std::lock_guard<std::mutex> lock(mu_);
    width = w;
    height = h;
    hor_stride = stride;
    ver_stride = rows;
    ready.push_back(std::move(p));
    ready_cv.notify_all();
  }
};

SoftDecoder::SoftDecoder(const VideoDecConfig& cfg, std::uint64_t first_index) : impl_(std::make_unique<Impl>()) {
  Impl& s = *impl_;
  s.cfg = cfg;
  s.first_index = first_index;
  s.heap = cfg.pool_heap;
  const AVCodec* codec = findDecoder(cfg.codec);
  if (codec == nullptr) throw Error(-1, std::string("VideoDecoder: no software decoder for ") + codecName(cfg.codec));
  s.ctx = avcodec_alloc_context3(codec);
  s.packet = av_packet_alloc();
  s.picture = av_frame_alloc();
  if (s.ctx == nullptr || s.packet == nullptr || s.picture == nullptr)
    throw Error(-1, "VideoDecoder: no memory for the software decoder");
  s.ctx->pkt_timebase = AVRational{1, 1000000};
  // One thread. Threads inside a picture gain nothing for VP8 and make dav1d several times slower
  // with the streams that come here; threads for whole pictures would hold back as many pictures.
  s.ctx->thread_count = 1;
  const int ret = avcodec_open2(s.ctx, codec, nullptr);
  if (ret < 0) throw Error(ret, std::string("VideoDecoder: the software decoder ") + codec->name + " does not open");
}

SoftDecoder::~SoftDecoder() = default;

bool SoftDecoder::feed(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us, int timeout_ms) {
  Impl& s = *impl_;
  const unsigned resets = s.resets.load();
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {  // (nothing tells when the caller lets go of a frame, hence the short sleeps)
    {
      std::lock_guard<std::mutex> lock(s.mu_);
      if (s.eos_fed) return true;  // after the end, until reset(): of no use to anyone
      if (s.room()) {
        s.waiting.reset();
        break;
      }
      s.sayWaiting();
    }
    if (Clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::lock_guard<std::mutex> dec(s.dec_mu_);
  if (s.resets.load() != resets) return false;  // of the stream before that reset(): not taken
  if (!s.key_fed && !s.key_search.found(s.cfg.codec, data, size)) return true;
  s.key_fed = true;
  const int ret = av_new_packet(s.packet, int(size));
  if (ret < 0) throw Error(ret, "VideoDecoder: no memory for a packet");
  std::memcpy(s.packet->data, data, size);
  s.packet->pts = std::int64_t(pts_us);
  {
    std::lock_guard<std::mutex> lock(s.mu_);
    s.any_fed = true;
  }
  try {
    s.decode(s.packet);
  } catch (...) {
    av_frame_unref(s.picture);
    av_packet_unref(s.packet);
    throw;
  }
  av_packet_unref(s.packet);
  return true;
}

bool SoftDecoder::receive(VideoFrame& out, int timeout_ms) {
  Impl& s = *impl_;
  std::unique_lock<std::mutex> lock(s.mu_);
  s.ready_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return !s.ready.empty() || s.eos_fed; });
  if (s.ready.empty()) {
    if (!s.eos_fed || s.eos_seen) return false;
    s.eos_seen = true;
    if (s.any_fed && !s.any_out)
      throw Error(-1, std::string("VideoDecoder: the ") + codecName(s.cfg.codec) +
                          " stream ended and not one picture came out: it is damaged");
    return false;
  }
  Impl::Picture p = std::move(s.ready.front());
  s.ready.pop_front();
  s.any_out = true;
  const std::uint64_t index = s.first_index + s.frames++;
  lock.unlock();
  out = VideoFrame::adopt(std::move(p.buf), p.view, p.pts, index);
  return true;
}

void SoftDecoder::endOfStream() {
  Impl& s = *impl_;
  std::lock_guard<std::mutex> dec(s.dec_mu_);
  {
    std::lock_guard<std::mutex> lock(s.mu_);
    if (s.eos_fed) return;
  }
  s.decode(nullptr);
  std::lock_guard<std::mutex> lock(s.mu_);
  s.eos_fed = true;
  s.ready_cv.notify_all();
}

void SoftDecoder::reset() {
  Impl& s = *impl_;
  ++s.resets;
  std::lock_guard<std::mutex> dec(s.dec_mu_);
  avcodec_flush_buffers(s.ctx);
  s.key_fed = false;
  std::lock_guard<std::mutex> lock(s.mu_);
  s.ready.clear();
  s.waiting.reset();
  s.eos_fed = s.eos_seen = s.any_fed = s.any_out = false;
}

int SoftDecoder::width() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->width; }
int SoftDecoder::height() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->height; }
int SoftDecoder::horStride() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->hor_stride; }
int SoftDecoder::verStride() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->ver_stride; }
bool SoftDecoder::ended() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->eos_seen; }
DmaBuf::Heap SoftDecoder::poolHeap() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->heap; }
std::uint64_t SoftDecoder::frames() const { std::lock_guard<std::mutex> lock(impl_->mu_); return impl_->frames; }
std::uint64_t SoftDecoder::dropped() const { return impl_->dropped; }

#else  // !RCDL_HAVE_FFMPEG

std::string softDecoderName(VideoCodec) { return ""; }
struct SoftDecoder::Impl {};
SoftDecoder::SoftDecoder(const VideoDecConfig&, std::uint64_t) { throw Error(-1, "VideoDecoder: built without FFmpeg"); }
SoftDecoder::~SoftDecoder() = default;
bool SoftDecoder::feed(const std::uint8_t*, std::size_t, std::uint64_t, int) { return false; }
bool SoftDecoder::receive(VideoFrame&, int) { return false; }
void SoftDecoder::endOfStream() {}
void SoftDecoder::reset() {}
int SoftDecoder::width() const { return 0; }
int SoftDecoder::height() const { return 0; }
int SoftDecoder::horStride() const { return 0; }
int SoftDecoder::verStride() const { return 0; }
bool SoftDecoder::ended() const { return true; }
DmaBuf::Heap SoftDecoder::poolHeap() const { return DmaBuf::Heap::System; }
std::uint64_t SoftDecoder::frames() const { return 0; }
std::uint64_t SoftDecoder::dropped() const { return 0; }

#endif

}  // namespace rcdl::detail

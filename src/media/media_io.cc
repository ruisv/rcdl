#include "rcdl/media/media_io.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "rcdl/core/status.h"

#if RCDL_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
}
#endif

namespace rcdl {

#if RCDL_HAVE_FFMPEG

namespace {

using Clock = std::chrono::steady_clock;
constexpr AVRational kMicros{1, 1000000};
constexpr int kMaxSkipForKey = 600;  // packets to wait for a key frame (20 s at 30 fps)

std::string avError(int e) {
  char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
  av_strerror(e, buf, sizeof buf);
  return buf;
}

std::string scheme(const std::string& url) {
  const auto p = url.find("://");
  if (p == std::string::npos) return "";
  std::string s = url.substr(0, p);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

/// The URL as it may be shown, without what may be secret in it: the user and password
/// (rtsp://user:pass@host/..., split at the last '@' before the path, as libavformat does), the
/// values of the query (srt://host:port?passphrase=..., ?token=...) and an RTMP stream key
/// (rtmp://host/app/key).
std::string redact(const std::string& url) {
  const auto p = url.find("://");
  if (p == std::string::npos) return url;
  const std::string sc = url.substr(0, p);
  std::size_t host = p + 3;
  const std::size_t end = url.find_first_of("/?#", host);
  const std::size_t at = url.rfind('@', end == std::string::npos ? std::string::npos : end - 1);
  std::string out = url.substr(0, host);
  if (at != std::string::npos && at > host) {  // (udp://@group:port has none)
    out += "***@";
    host = at + 1;
  }
  std::string rest = url.substr(host);
  const std::size_t q = rest.find('?');
  std::string path = rest.substr(0, q);
  if ((sc == "rtmp" || sc == "rtmps" || sc == "rtmpt") && std::count(path.begin(), path.end(), '/') >= 2)
    path = path.substr(0, path.rfind('/') + 1) + "***";
  out += path;
  if (q != std::string::npos) {
    // key=value&key=value: the keys stay (they say what was asked for), the values go
    std::string query = rest.substr(q + 1), masked;
    std::size_t i = 0;
    while (i <= query.size()) {
      const std::size_t amp = std::min(query.find('&', i), query.size());
      const std::string part = query.substr(i, amp - i);
      const std::size_t eq = part.find('=');
      masked += (masked.empty() ? "" : "&") + (eq == std::string::npos ? part : part.substr(0, eq + 1) + "***");
      i = amp + 1;
    }
    out += "?" + masked;
  }
  return out;
}

bool networkScheme(const std::string& s) {
  static const char* kNet[] = {"rtsp", "rtsps", "rtmp", "rtmps", "rtmpt", "srt", "udp", "rtp", "tcp", "http", "https",
                               "hls", "mmsh", "mmst"};
  for (const char* n : kNet)
    if (s == n) return true;
  return false;
}

bool toCodec(AVCodecID id, VideoCodec* out) {
  switch (id) {
    case AV_CODEC_ID_H264: *out = VideoCodec::H264; return true;
    case AV_CODEC_ID_HEVC: *out = VideoCodec::H265; return true;
    case AV_CODEC_ID_VP8: *out = VideoCodec::VP8; return true;
    case AV_CODEC_ID_VP9: *out = VideoCodec::VP9; return true;
    case AV_CODEC_ID_AV1: *out = VideoCodec::AV1; return true;
    case AV_CODEC_ID_MJPEG: *out = VideoCodec::MJPEG; return true;
    default: return false;
  }
}

AVCodecID toAvCodec(VideoCodec c) {
  switch (c) {
    case VideoCodec::H264: return AV_CODEC_ID_H264;
    case VideoCodec::H265: return AV_CODEC_ID_HEVC;
    case VideoCodec::VP8: return AV_CODEC_ID_VP8;
    case VideoCodec::VP9: return AV_CODEC_ID_VP9;
    case VideoCodec::AV1: return AV_CODEC_ID_AV1;
    case VideoCodec::MJPEG: return AV_CODEC_ID_MJPEG;
  }
  return AV_CODEC_ID_NONE;
}

bool annexB(const std::uint8_t* p, std::size_t n) {
  return (n >= 4 && p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 1) || (n >= 3 && p[0] == 0 && p[1] == 0 && p[2] == 1);
}

/// The NAL units of an Annex-B buffer: (offset of the start code, offset of the payload).
std::vector<std::pair<std::size_t, std::size_t>> nalUnits(const std::uint8_t* p, std::size_t n) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  for (std::size_t i = 0; i + 3 <= n;) {
    if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
      const std::size_t start = (i > 0 && p[i - 1] == 0) ? i - 1 : i;
      out.emplace_back(start, i + 3);
      i += 3;
    } else {
      ++i;
    }
  }
  return out;
}

/// The parameter-set NAL units (SPS / PPS, or VPS / SPS / PPS) of an Annex-B access unit.
std::vector<std::uint8_t> parameterSets(VideoCodec codec, const std::uint8_t* p, std::size_t n) {
  std::vector<std::uint8_t> out;
  const auto units = nalUnits(p, n);
  for (std::size_t k = 0; k < units.size(); ++k) {
    const std::size_t end = k + 1 < units.size() ? units[k + 1].first : n;
    const std::size_t pay = units[k].second;
    if (pay >= end) continue;
    const int type = codec == VideoCodec::H264 ? (p[pay] & 0x1f) : ((p[pay] >> 1) & 0x3f);
    const bool ps = codec == VideoCodec::H264 ? (type == 7 || type == 8) : (type >= 32 && type <= 34);
    if (ps) out.insert(out.end(), p + units[k].first, p + end);
  }
  return out;
}

/// Does this access unit carry its own parameter sets in front?
bool hasParameterSets(VideoCodec codec, const std::uint8_t* p, std::size_t n) {
  if (codec != VideoCodec::H264 && codec != VideoCodec::H265) return true;
  return !parameterSets(codec, p, std::min<std::size_t>(n, 4096)).empty();
}

}  // namespace

bool mediaIoAvailable() noexcept { return true; }

// ---------------------------------------------------------------------------
// MediaReader
// ---------------------------------------------------------------------------

struct MediaReader::Impl {
  std::string url;
  MediaReaderConfig cfg;
  MediaInfo info;
  bool network = false;

  AVFormatContext* fmt = nullptr;
  AVBSFContext* bsf = nullptr;
  AVPacket* pkt = nullptr;
  int stream = -1;
  AVRational tb{1, 1};
  std::vector<std::uint8_t> ps;  // Annex-B parameter sets from the container, fed before the first frame

  std::unique_ptr<VideoDecoder> dec;
  std::atomic<bool> stopped{false};
  Clock::time_point deadline;

  bool need_key = true;   // after opening: skip to the first key frame (a live stream joins mid-GOP)
  int skipped = 0;        // (packets skipped waiting for it)
  bool need_ps = true;    // and put the parameter sets in front of it if it has none
  bool source_done = false;
  std::vector<std::uint8_t> au;
  std::int64_t au_pts = -1;
  bool have_au = false;
  std::atomic<std::uint64_t> n_reconnects{0}, n_packets{0}, n_frames{0};
  mutable std::mutex err_mu;
  std::string last_error;
  void fail(const std::string& e) {
    std::lock_guard<std::mutex> lk(err_mu);
    last_error = e;
  }

  // stop(), or the configuration's interrupt
  bool halted() const { return stopped.load() || (cfg.interrupt && cfg.interrupt()); }
  static int interrupt(void* self) {
    auto* s = static_cast<Impl*>(self);
    return s->halted() || Clock::now() > s->deadline ? 1 : 0;
  }
  void arm(int ms) { deadline = Clock::now() + std::chrono::milliseconds(ms > 0 ? ms : 3600 * 1000); }

  ~Impl() { close(); }

  void close() noexcept {
    if (bsf != nullptr) av_bsf_free(&bsf);
    if (fmt != nullptr) avformat_close_input(&fmt);
    if (pkt != nullptr) av_packet_free(&pkt);
  }

  void open() {
    pkt = av_packet_alloc();
    RCDL_REQUIRE(pkt != nullptr, "MediaReader: out of memory");
    fmt = avformat_alloc_context();
    RCDL_REQUIRE(fmt != nullptr, "MediaReader: out of memory");
    fmt->interrupt_callback.callback = &Impl::interrupt;
    fmt->interrupt_callback.opaque = this;

    AVDictionary* opts = nullptr;
    for (const auto& [k, v] : cfg.options) av_dict_set(&opts, k.c_str(), v.c_str(), 0);
    auto fill = [&](const char* k, const std::string& v) {
      if (cfg.options.find(k) == cfg.options.end()) av_dict_set(&opts, k, v.c_str(), 0);
    };
    const std::string sc = scheme(url);
    if (network) {
      const std::string us = std::to_string(std::int64_t(cfg.timeout_ms) * 1000);
      if (sc == "rtsp" || sc == "rtsps") {
        fill("timeout", us);  // (the socket's; rtsp has no rw_timeout)
        if (cfg.low_latency) fill("rtsp_transport", "tcp");  // (UDP drops packets: a broken picture until the next key frame)
      } else {
        fill("rw_timeout", us);
      }
      if (cfg.low_latency) {
        // (not AVFMT_FLAG_NOBUFFER: it throws away the packets read while probing the stream,
        // the first key frame among them, and the first picture then waits a whole GOP. Those
        // packets come out first instead, and the reader is back at the live edge a few frames on.)
        fill("max_delay", "500000");
        fill("analyzeduration", "1000000");
      }
    }
    arm(cfg.timeout_ms);
    int r = avformat_open_input(&fmt, url.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    // (the interrupt callback ends a wait past the timeout as it ends a stop: say which)
    auto why = [&](int e) {
      return e == AVERROR_EXIT && !halted() ? "no answer in " + std::to_string(cfg.timeout_ms) + " ms" : avError(e);
    };
    if (r < 0) {
      fmt = nullptr;  // (freed by avformat_open_input)
      throw Error(-1, "MediaReader: cannot open " + redact(url) + ": " + why(r));
    }
    arm(cfg.timeout_ms);
    r = avformat_find_stream_info(fmt, nullptr);
    if (r < 0) throw Error(-1, "MediaReader: " + redact(url) + ": no stream information: " + why(r));
    stream = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream < 0) throw Error(-1, "MediaReader: " + redact(url) + " has no video stream");
    for (unsigned i = 0; i < fmt->nb_streams; ++i)
      if (int(i) != stream) fmt->streams[i]->discard = AVDISCARD_ALL;  // (audio, data: not demuxed)

    AVStream* st = fmt->streams[stream];
    const AVCodecParameters* par = st->codecpar;
    tb = st->time_base;
    VideoCodec codec;
    if (!toCodec(par->codec_id, &codec))
      throw Error(-1, "MediaReader: " + redact(url) + ": its video is " + avcodec_get_name(par->codec_id) +
                          "; RCDL decodes H.264, H.265, VP8, VP9, AV1 and MJPEG, each where the chip has it");
    info.url = redact(url);
    info.container = fmt->iformat != nullptr && fmt->iformat->name != nullptr ? fmt->iformat->name : "";
    info.codec = codec;
    info.width = par->width;
    info.height = par->height;
    const AVRational fr = st->avg_frame_rate.num > 0 ? st->avg_frame_rate : st->r_frame_rate;
    info.fps = fr.num > 0 && fr.den > 0 ? av_q2d(fr) : 0.0;
    info.duration_s = fmt->duration > 0 ? double(fmt->duration) / AV_TIME_BASE : 0.0;
    info.live = network && ((sc != "http" && sc != "https" && sc != "hls") || info.duration_s <= 0);
    info.yuv_range = par->color_range == AVCOL_RANGE_JPEG   ? YuvRange::kAsIs
                     : par->color_range == AVCOL_RANGE_MPEG ? YuvRange::kStudioToFull
                                                            : YuvRange::kAuto;
    info.yuv_matrix = par->color_space == AVCOL_SPC_BT709 ? YuvMatrix::kBt709
                      : (par->color_space == AVCOL_SPC_BT470BG || par->color_space == AVCOL_SPC_SMPTE170M)
                          ? YuvMatrix::kBt601
                          : YuvMatrix::kAuto;
    ps.clear();
    if (par->extradata != nullptr && par->extradata_size > 0 && annexB(par->extradata, std::size_t(par->extradata_size)))
      ps.assign(par->extradata, par->extradata + par->extradata_size);

    // MP4 / MKV carry H.264 / H.265 length-prefixed, with the parameter sets in the header
    // (avcC / hvcC): the bitstream filter makes Annex-B of them, parameter sets in front of
    // every key frame. An Annex-B source (RTSP, MPEG-TS, a raw stream) goes through untouched.
    const char* filter = codec == VideoCodec::H264 ? "h264_mp4toannexb" : codec == VideoCodec::H265 ? "hevc_mp4toannexb" : nullptr;
    if (filter != nullptr) {
      const AVBitStreamFilter* f = av_bsf_get_by_name(filter);
      RCDL_REQUIRE(f != nullptr, (std::string("MediaReader: FFmpeg lacks the ") + filter + " filter").c_str());
      RCDL_REQUIRE(av_bsf_alloc(f, &bsf) == 0, "MediaReader: out of memory");
      avcodec_parameters_copy(bsf->par_in, par);
      bsf->time_base_in = tb;
      r = av_bsf_init(bsf);
      if (r < 0) throw Error(-1, std::string("MediaReader: ") + filter + ": " + avError(r));
      if (ps.empty() && bsf->par_out->extradata != nullptr && annexB(bsf->par_out->extradata, std::size_t(bsf->par_out->extradata_size)))
        ps.assign(bsf->par_out->extradata, bsf->par_out->extradata + bsf->par_out->extradata_size);
    }
    info.extradata = ps;
    need_key = need_ps = true;
    skipped = 0;
  }

  // The next access unit from the demuxer (filtered), or false when the source has no more:
  // its end, an error, or a live source silent past the timeout.
  bool nextPacket(MediaPacket& out) {
    for (;;) {
      if (halted()) return false;
      if (bsf != nullptr) {
        const int r = av_bsf_receive_packet(bsf, pkt);
        if (r == 0) {
          if (take(out)) return true;
          continue;
        }
        if (r != AVERROR(EAGAIN) && r != AVERROR_EOF) throw Error(-1, "MediaReader: bitstream filter: " + avError(r));
      }
      arm(cfg.timeout_ms);
      const int r = av_read_frame(fmt, pkt);
      if (r == AVERROR(EAGAIN)) continue;
      if (r < 0) {
        fail(r == AVERROR_EOF    ? "end of stream"
             : halted()          ? "stopped"
             : r == AVERROR_EXIT ? "no data for " + std::to_string(cfg.timeout_ms) + " ms"
                                 : avError(r));
        return false;
      }
      if (pkt->stream_index != stream) {
        av_packet_unref(pkt);
        continue;
      }
      ++n_packets;
      if (bsf != nullptr) {
        const int s = av_bsf_send_packet(bsf, pkt);  // (takes the packet)
        if (s < 0) {
          av_packet_unref(pkt);
          throw Error(-1, "MediaReader: bitstream filter: " + avError(s));
        }
        continue;
      }
      if (take(out)) return true;
    }
  }

  // pkt as a MediaPacket (unreferenced either way); false to skip it.
  bool take(MediaPacket& out) {
    const bool key = (pkt->flags & AV_PKT_FLAG_KEY) != 0 || info.codec == VideoCodec::MJPEG;
    // A stream that refreshes by slices (intra refresh) marks no key frame at all: after a
    // while, decode from where it is, and the picture builds up as the refresh sweeps across.
    if (need_key && !key && ++skipped <= kMaxSkipForKey) {
      av_packet_unref(pkt);
      return false;
    }
    need_key = false;
    skipped = 0;
    const std::int64_t ts = pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
    out.pts_us = ts != AV_NOPTS_VALUE ? av_rescale_q(ts, tb, kMicros) : -1;
    out.key = key;
    out.data.clear();
    if (need_ps && !ps.empty() && !hasParameterSets(info.codec, pkt->data, std::size_t(pkt->size)))
      out.data = ps;  // (the parameter sets came out of band: an RTSP stream's SDP)
    need_ps = false;
    out.data.insert(out.data.end(), pkt->data, pkt->data + pkt->size);
    av_packet_unref(pkt);
    return true;
  }

  // The source is gone (a live one) or at its end (a file): open it again, or start it over.
  // False: not to be had again.
  bool again() {
    if (halted()) return false;
    if (!info.live) {
      if (!cfg.loop) return false;
      arm(cfg.timeout_ms);
      if (av_seek_frame(fmt, stream, 0, AVSEEK_FLAG_BACKWARD) < 0) {
        close();
        open();
      } else if (bsf != nullptr) {
        av_bsf_flush(bsf);
      }
      need_key = need_ps = true;
      skipped = 0;
      return true;
    }
    for (int attempt = 0; cfg.reconnect < 0 || attempt < cfg.reconnect; ++attempt) {
      for (int waited = 0; waited < cfg.reconnect_delay_ms && !halted(); waited += 50)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (halted()) return false;
      close();
      try {
        open();
        ++n_reconnects;
        return true;
      } catch (const Error& e) {
        fail(e.what());
        close();  // (and again, after the delay)
      }
    }
    return false;
  }
};

MediaReader::MediaReader(const std::string& url, const MediaReaderConfig& cfg) : impl_(std::make_unique<Impl>()) {
  avformat_network_init();
  impl_->url = url;
  impl_->cfg = cfg;
  impl_->network = networkScheme(scheme(url));
  impl_->open();
  VideoDecConfig dc = cfg.decoder;
  dc.codec = impl_->info.codec;
  // Each packet is one whole access unit (the demuxer's parser saw to it): the decoder needs
  // no splitter, and does not wait for the next frame's first bytes to finish this one.
  dc.split_parse = false;
  // What the container says of the YUV, for frames whose stream says nothing (what was set
  // in the configuration first).
  if (dc.yuv.range == YuvRange::kAuto) dc.yuv.range = impl_->info.yuv_range;
  if (dc.yuv.matrix == YuvMatrix::kAuto) dc.yuv.matrix = impl_->info.yuv_matrix;
  // A file can wait for its first picture, and is then in order from the start on.
  if (!dc.fast_first_frame && dc.codec == VideoCodec::H264) dc.fast_first_frame = impl_->info.live;
  impl_->dec = std::make_unique<VideoDecoder>(dc);
}

MediaReader::~MediaReader() = default;

const MediaInfo& MediaReader::info() const noexcept { return impl_->info; }

bool MediaReader::read(VideoFrame& out) {
  Impl& s = *impl_;
  for (;;) {
    if (s.halted()) return false;
    if (s.dec->receive(out, 0)) {
      ++s.n_frames;
      return true;
    }
    if (s.have_au) {
      const std::uint64_t pts = std::uint64_t(std::max<std::int64_t>(0, s.au_pts));
      if (s.dec->feed(s.au.data(), s.au.size(), pts, 10)) {
        s.have_au = false;
      } else if (s.dec->receive(out, 10)) {  // (back-pressure: take a frame out first)
        ++s.n_frames;
        return true;
      }
      continue;
    }
    if (s.source_done) {
      s.dec->feedEndOfStream();  // (once; again only while the decoder's input is full)
      if (s.dec->receive(out, 20)) {
        ++s.n_frames;
        return true;
      }
      if (s.dec->endOfStream() || s.halted()) return false;
      continue;
    }
    MediaPacket p;
    if (s.nextPacket(p)) {
      s.au = std::move(p.data);
      s.au_pts = p.pts_us;
      s.have_au = true;
      continue;
    }
    if (!s.again()) s.source_done = true;
  }
}

bool MediaReader::readPacket(MediaPacket& out) {
  Impl& s = *impl_;
  for (;;) {
    if (s.halted() || s.source_done) return false;
    if (s.nextPacket(out)) return true;
    if (!s.again()) s.source_done = true;
  }
}

void MediaReader::stop() noexcept { impl_->stopped = true; }
std::uint64_t MediaReader::reconnects() const noexcept { return impl_->n_reconnects; }
std::string MediaReader::lastError() const {
  std::lock_guard<std::mutex> lk(impl_->err_mu);
  return impl_->last_error;
}
std::uint64_t MediaReader::packets() const noexcept { return impl_->n_packets; }
std::uint64_t MediaReader::frames() const noexcept { return impl_->n_frames; }
std::uint64_t MediaReader::dropped() const noexcept { return impl_->dec ? impl_->dec->framesDropped() : 0; }
bool MediaReader::usesSoftware() const noexcept { return impl_->dec && impl_->dec->usesSoftware(); }

// ---------------------------------------------------------------------------
// MediaWriter
// ---------------------------------------------------------------------------

namespace {

bool isLocalFile(const std::string& url) {
  const char* protocol = avio_find_protocol_name(url.c_str());
  return protocol != nullptr && std::strcmp(protocol, "file") == 0;
}

}  // namespace

struct MediaWriter::Impl {
  std::string url;
  MediaWriterConfig cfg;
  VideoCodec codec;
  std::vector<std::uint8_t> extradata;
  int width = 0, height = 0;
  double fps = 0;
  AVFormatContext* oc = nullptr;
  AVStream* st = nullptr;
  bool header = false, closed = false;
  std::int64_t step_us = 33333;  // one frame
  std::int64_t offset_us = 0;    // source time + offset = the file's
  std::int64_t last_in = -1, max_in = -1, last_out = -1, last_dts = -1;
  std::uint64_t n_packets = 0;
  std::string no_header;  // a file whose first write failed: why
  std::string not_open;   // a file that could not be opened, so far: why
  std::mutex mu;          // write() and close() may come from two threads
  Clock::time_point deadline;
  bool gone = false;  // it was too slow once: nothing waits for it again

  static int interrupt(void* self) {
    auto* s = static_cast<Impl*>(self);
    if (!s->gone && Clock::now() > s->deadline) s->gone = true;
    return s->gone ? 1 : 0;
  }
  void arm() { deadline = Clock::now() + std::chrono::milliseconds(cfg.timeout_ms); }
  std::string why(int r) const {
    return gone ? "no progress for " + std::to_string(cfg.timeout_ms) + " ms" : avError(r);
  }

  ~Impl() {
    try {
      finish();
    } catch (...) {
    }
  }

  void makeContext() {
    std::string format = cfg.format;
    if (format.empty()) {
      const std::string sc = scheme(url);
      if (sc == "rtsp" || sc == "rtsps") format = "rtsp";
      else if (sc == "rtmp" || sc == "rtmps") format = "flv";
      else if (sc == "srt" || sc == "udp" || sc == "tcp") format = "mpegts";
    }
    const int r = avformat_alloc_output_context2(&oc, nullptr, format.empty() ? nullptr : format.c_str(), url.c_str());
    if (r < 0 || oc == nullptr)
      throw Error(-1, "MediaWriter: no container for " + redact(url) + (format.empty() ? "" : " (" + format + ")") +
                          ": " + avError(r));
    if (cfg.timeout_ms > 0 && !isLocalFile(url)) {
      oc->interrupt_callback.callback = &Impl::interrupt;
      oc->interrupt_callback.opaque = this;
    }
    st = avformat_new_stream(oc, nullptr);
    RCDL_REQUIRE(st != nullptr, "MediaWriter: out of memory");
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = toAvCodec(codec);
    st->codecpar->width = width;
    st->codecpar->height = height;
    st->time_base = kMicros;
    if (fps > 0) st->avg_frame_rate = st->r_frame_rate = av_d2q(fps, 100000);
  }

  /// Frees the context. -> what closing the output said.
  int dropContext() {
    const int c = oc->pb != nullptr && !(oc->oformat->flags & AVFMT_NOFILE) ? avio_closep(&oc->pb) : 0;
    avformat_free_context(oc);
    oc = nullptr;
    return c;
  }

  void writeHeader(const std::uint8_t* first, std::size_t n) {
    if (!no_header.empty()) throw Error(-1, no_header);
    if (oc == nullptr) makeContext();
    if (extradata.empty() && (codec == VideoCodec::H264 || codec == VideoCodec::H265))
      extradata = parameterSets(codec, first, n);
    if (!extradata.empty() && st->codecpar->extradata == nullptr) {
      st->codecpar->extradata = static_cast<std::uint8_t*>(av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
      RCDL_REQUIRE(st->codecpar->extradata != nullptr, "MediaWriter: out of memory");
      std::memcpy(st->codecpar->extradata, extradata.data(), extradata.size());
      st->codecpar->extradata_size = int(extradata.size());
    }
    AVDictionary* opts = nullptr;
    for (const auto& [k, v] : cfg.options) av_dict_set(&opts, k.c_str(), v.c_str(), 0);
    if (!(oc->oformat->flags & AVFMT_NOFILE)) {
      const int r = avio_open2(&oc->pb, url.c_str(), AVIO_FLAG_WRITE, &oc->interrupt_callback, &opts);
      if (r < 0) {
        av_dict_free(&opts);
        const std::string text = "MediaWriter: cannot open " + redact(url) + ": " + why(r);
        if (isLocalFile(url)) not_open = text;
        throw Error(-1, text);
      }
    }
    const int r = avformat_write_header(oc, &opts);
    av_dict_free(&opts);
    not_open.clear();
    if (r < 0) {
      // libavformat cannot use the context again: the next key frame to a network stream begins with
      // a new one. A file is given up, its error is close()'s too.
      const std::string text = "MediaWriter: " + redact(url) + ": cannot write the header: " + why(r);
      if (isLocalFile(url)) no_header = text;
      dropContext();
      throw Error(-1, text);
    }
    header = true;
  }

  void finish() {
    if (closed) return;
    closed = true;
    if (!no_header.empty()) throw Error(-1, no_header);
    if (oc == nullptr) return;
    int r = 0;
    arm();
    if (header) r = av_write_trailer(oc);
    // A file: any write that failed, and what the system says only at the end (a quota, a network
    // file system). Of a network stream only what the trailer met: a server may hang up first.
    const bool file = !(oc->oformat->flags & AVFMT_NOFILE) && isLocalFile(url);
    if (r >= 0 && file && oc->pb != nullptr) r = std::min(oc->pb->error, 0);
    const int c = dropContext();
    if (r >= 0 && gone) r = c < 0 ? c : AVERROR_EXIT;
    if (r >= 0 && file) r = std::min(c, 0);
    if (!not_open.empty()) throw Error(-1, not_open);
    if (r < 0) throw Error(-1, "MediaWriter: " + redact(url) + ": cannot finish: " + why(r));
  }
};

MediaWriter::MediaWriter(const std::string& url, VideoCodec codec, int width, int height, double fps,
                         const std::vector<std::uint8_t>& extradata, const MediaWriterConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
  avformat_network_init();
  Impl& s = *impl_;
  s.url = url;
  s.cfg = cfg;
  s.codec = codec;
  s.extradata = extradata;
  s.width = width;
  s.height = height;
  s.fps = fps;
  if (fps > 0) s.step_us = std::max<std::int64_t>(1, std::int64_t(1e6 / fps + 0.5));
  s.makeContext();
}

MediaWriter::~MediaWriter() = default;

void MediaWriter::write(const std::uint8_t* data, std::size_t size, std::int64_t pts_us, bool key) {
  Impl& s = *impl_;
  std::lock_guard<std::mutex> lk(s.mu);
  RCDL_REQUIRE(!s.closed, "MediaWriter::write after close");
  RCDL_REQUIRE(data != nullptr && size > 0, "MediaWriter::write given an empty packet");
  s.arm();
  if (!s.header) {
    if (!key) return;  // (nothing could decode it)
    s.writeHeader(data, size);
  }
  // The source's time to the file's: zero at the first packet. A source that starts over (a
  // file looping, a live source reconnected, counting from zero again) would collapse the
  // file's time onto its last packet: its key frame is put one frame after the last instead,
  // and the time counts on from there.
  const std::int64_t in = pts_us >= 0 ? pts_us : s.last_in >= 0 ? s.last_in + s.step_us : 0;
  if (s.last_in < 0)
    s.offset_us = -in;
  else if (key && in <= s.max_in)
    s.offset_us = s.last_out + s.step_us - in;
  const std::int64_t us = std::max<std::int64_t>(0, in + s.offset_us);
  s.last_in = in;
  s.max_in = std::max(s.max_in, in);
  s.last_out = std::max(s.last_out, us);
  AVPacket* pkt = av_packet_alloc();
  RCDL_REQUIRE(pkt != nullptr && av_new_packet(pkt, int(size)) == 0, "MediaWriter: out of memory");
  std::memcpy(pkt->data, data, size);
  const std::int64_t t = av_rescale_q(us, kMicros, s.st->time_base);
  // (an encoder of ours makes no B-frames: decode order is presentation order; a packet whose
  // time does not move on, in the container's time base, is put one tick on)
  const std::int64_t dts = s.last_dts >= 0 && t <= s.last_dts ? s.last_dts + 1 : t;
  pkt->pts = dts;
  pkt->dts = dts;
  s.last_dts = dts;
  pkt->stream_index = s.st->index;
  if (key) pkt->flags |= AV_PKT_FLAG_KEY;
  const int r = av_interleaved_write_frame(s.oc, pkt);
  av_packet_free(&pkt);
  if (r < 0) throw Error(-1, "MediaWriter: " + redact(s.url) + ": " + s.why(r));
  ++s.n_packets;
}

void MediaWriter::close() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->finish();
}
std::uint64_t MediaWriter::packets() const noexcept { return impl_->n_packets; }

#else  // !RCDL_HAVE_FFMPEG

namespace {
[[noreturn]] void noFfmpeg() {
  throw Error(-1, "RCDL was built without FFmpeg (libavformat): containers and network streams are not available");
}
}  // namespace

bool mediaIoAvailable() noexcept { return false; }
struct MediaReader::Impl {};
MediaReader::MediaReader(const std::string&, const MediaReaderConfig&) { noFfmpeg(); }
MediaReader::~MediaReader() = default;
const MediaInfo& MediaReader::info() const noexcept {
  static const MediaInfo none;
  return none;
}
bool MediaReader::read(VideoFrame&) { noFfmpeg(); }
bool MediaReader::readPacket(MediaPacket&) { noFfmpeg(); }
void MediaReader::stop() noexcept {}
std::uint64_t MediaReader::reconnects() const noexcept { return 0; }
std::string MediaReader::lastError() const { return ""; }
std::uint64_t MediaReader::packets() const noexcept { return 0; }
std::uint64_t MediaReader::frames() const noexcept { return 0; }
std::uint64_t MediaReader::dropped() const noexcept { return 0; }
bool MediaReader::usesSoftware() const noexcept { return false; }
struct MediaWriter::Impl {};
MediaWriter::MediaWriter(const std::string&, VideoCodec, int, int, double, const std::vector<std::uint8_t>&,
                         const MediaWriterConfig&) {
  noFfmpeg();
}
MediaWriter::~MediaWriter() = default;
void MediaWriter::write(const std::uint8_t*, std::size_t, std::int64_t, bool) { noFfmpeg(); }
void MediaWriter::close() {}
std::uint64_t MediaWriter::packets() const noexcept { return 0; }

#endif  // RCDL_HAVE_FFMPEG

}  // namespace rcdl

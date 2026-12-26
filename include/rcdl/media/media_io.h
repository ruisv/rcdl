#pragma once

// Video in any container and from the network, decoded by the board's VPU;
// encoded video out into any container or onto the network.
//
// FFmpeg's libavformat does what it is good at — containers (MP4, MKV, MPEG-TS,
// MOV, FLV, WebM, raw streams), network protocols (RTSP, RTMP, HLS, SRT, HTTP,
// UDP / TCP), timestamps, muxing. Pixels go through FFmpeg only for streams the
// VPU cannot decode (VideoDecConfig::software_fallback).
// The compressed packets go to RCDL's own MPP decoder, whose frames land in
// dma-bufs that RGA and the NPU take as they are (VideoDecoder, VideoFrame). The
// other way, VideoEncoder's packets go to libavformat to be muxed or streamed.
//
//   rcdl::MediaReader cam("rtsp://user:pass@camera/stream");   // or "street.mp4"
//   rcdl::VideoFrame f;
//   while (cam.read(f)) pipeline.process(f.view());            // VPU -> RGA -> NPU, no copy
//
// Built when FFmpeg's libraries are found (RCDL_HAVE_FFMPEG); without them the
// classes exist and throw rcdl::Error when constructed.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/media/video_codec.h"
#include "rcdl/media/video_frame.h"

namespace rcdl {

/// Is this build able to read and write through FFmpeg?
bool mediaIoAvailable() noexcept;

/// What a MediaReader found in its source.
struct MediaInfo {
  std::string url;          ///< what was opened, without its secrets (user:password@, query values, an RTMP stream key)
  std::string container;    ///< the demuxer: "rtsp", "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm", "mpegts", "h264" ...
  VideoCodec codec = VideoCodec::H264;
  int width = 0;
  int height = 0;
  double fps = 0;           ///< the stream's frame rate, when it says one; 0 otherwise
  double duration_s = 0;    ///< 0 for a live source, or when the container does not say
  bool live = false;        ///< a network source with no end (RTSP, RTMP, SRT, UDP, TCP, a live HLS / HTTP stream)
  YuvRange yuv_range = YuvRange::kAuto;    ///< what the container says of the levels (frames also carry the stream's own)
  YuvMatrix yuv_matrix = YuvMatrix::kAuto;
  std::vector<std::uint8_t> extradata;     ///< the parameter sets (SPS / PPS, VPS), Annex-B, when the container has them
};

struct MediaReaderConfig {
  /// The decoder: output format, buffer pool, heap. Its codec is the stream's.
  VideoDecConfig decoder;
  /// Passed to libavformat as they are ("rtsp_transport": "udp", "probesize": "500000",
  /// "user_agent": ...). RCDL's own defaults below fill in what is not given here.
  std::map<std::string, std::string> options;
  /// How long opening may take, and how long a live source may stay silent before it counts as
  /// gone (then reconnected).
  int timeout_ms = 10000;
  /// Live sources: hand each packet on as it arrives (no demuxer buffering, RTSP over TCP unless
  /// `options` says otherwise). Off: libavformat's defaults.
  bool low_latency = true;
  /// Live sources: times to open the source again after it is gone (-1: without end, 0: never),
  /// waiting `reconnect_delay_ms` between attempts. A file is never reopened.
  int reconnect = -1;
  int reconnect_delay_ms = 1000;
  /// Files: start again from the beginning at the end.
  bool loop = false;
  /// Polled by the reading thread while it opens the source and while it waits for data: true
  /// gives up as stop() does, and also stops an open still in progress (the constructor then
  /// throws), which stop() cannot reach.
  std::function<bool()> interrupt;
};

/// One compressed access unit of the video stream: Annex-B for H.264 / H.265 (start codes,
/// parameter sets in front of key frames), one frame for the others.
struct MediaPacket {
  std::vector<std::uint8_t> data;
  std::int64_t pts_us = -1;  ///< presentation time in microseconds, -1 when unknown
  bool key = false;
};

/// A video source: a file in any container, or a network stream; its video decoded by the VPU.
///
/// Not thread-safe: one thread reads. The frames are the decoder's own buffers — hold few at a
/// time (VideoDecConfig::extra_buffers says how many may be out), and let them go before the
/// reader. A frame says what its YUV is (ImageView::yuv_range / yuv_matrix): the stream's
/// own colour description, else the container's, else the defaults.
class MediaReader {
 public:
  explicit MediaReader(const std::string& url, const MediaReaderConfig& cfg = MediaReaderConfig());
  ~MediaReader();
  MediaReader(const MediaReader&) = delete;
  MediaReader& operator=(const MediaReader&) = delete;

  const MediaInfo& info() const noexcept;

  /// The next decoded frame. Waits for it as long as the source takes to give one (a live
  /// source silent past `timeout_ms` is reconnected, as the config says). False at the end: a
  /// file without `loop`, a live source gone and not got back, or after stop().
  bool read(VideoFrame& out);

  /// The next compressed packet of the video stream, not decoded: to remux it (MediaWriter), or
  /// to decode it elsewhere. Do not mix with read() on one reader.
  bool readPacket(MediaPacket& out);

  /// Makes a read() in another thread return false soon, and every later one at once.
  void stop() noexcept;

  /// Times the source was opened again after it was lost.
  std::uint64_t reconnects() const noexcept;
  /// Why the source last ended or failed to open again ("end of stream", "no data for 10000 ms",
  /// "Connection refused" ...); empty when it never has.
  std::string lastError() const;
  /// Video packets taken from the source, and frames decoded from them.
  std::uint64_t packets() const noexcept;
  std::uint64_t frames() const noexcept;
  /// Pictures left out because they came out damaged, see VideoDecoder::framesDropped(). Like the
  /// others it counts over reconnects and loops, and stays readable after the end or an error.
  std::uint64_t dropped() const noexcept;
  /// Is the video decoded in software, see VideoDecConfig::software_fallback? Known from the first frame on.
  bool usesSoftware() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct MediaWriterConfig {
  /// The muxer: "mp4", "matroska", "mpegts", "flv", "rtsp" ... Empty: from the URL (an
  /// extension, or rtsp:// / rtmp:// / srt://).
  std::string format;
  /// Passed to libavformat as they are ("movflags": "+faststart", "rtsp_transport": "tcp").
  std::map<std::string, std::string> options;
  /// How long opening, one write() or close() may wait for the network; then it throws, and the
  /// writer is of no more use. 0: without end. Files are not concerned.
  int timeout_ms = 0;
};

/// Encoded video into a file or onto the network: VideoEncoder's packets (or MediaReader's,
/// to remux without decoding), timestamped, in any container libavformat writes.
class MediaWriter {
 public:
  /// `extradata`: the codec's parameter sets (VideoEncoder::extraData()); empty: taken from the
  /// first key frame's own.
  MediaWriter(const std::string& url, VideoCodec codec, int width, int height, double fps,
              const std::vector<std::uint8_t>& extradata = {}, const MediaWriterConfig& cfg = MediaWriterConfig());
  ~MediaWriter();  ///< close()s
  MediaWriter(const MediaWriter&) = delete;
  MediaWriter& operator=(const MediaWriter&) = delete;

  /// One access unit, in decode order (no B-frames: decode order is presentation order).
  /// `pts_us` in microseconds; the first is time zero, -1 is one frame after the last. Packets
  /// before the first key frame are dropped (nothing could decode them). A key frame whose time
  /// goes back (a source that started over: a file looping, a live source reconnected) is put
  /// one frame after the last packet, and the time after it counts on from there.
  void write(const std::uint8_t* data, std::size_t size, std::int64_t pts_us, bool key);
  void write(const MediaPacket& p) { write(p.data.data(), p.data.size(), p.pts_us, p.key); }
  /// Finishes the file (an MP4's index) or ends the stream. Throws when a local file could not be
  /// written in full, also if a write() said so before. Of a network stream it reports what fails
  /// while the last data is sent, not how the connection ends: a server may hang up first.
  /// Idempotent: only the first call throws. The destructor closes without a word.
  void close();

  std::uint64_t packets() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rcdl

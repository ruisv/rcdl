#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rcdl/core/dma_buf.h"
#include "rcdl/media/video_frame.h"
#include "rcdl/preproc/image.h"

namespace rcdl {

/// Compression formats the RK3588 VPU handles through MPP's `rk_mpi` API.
/// Decode covers all of these; encode covers H264, H265 and MJPEG.
enum class VideoCodec {
  H264,
  H265,
  VP8,
  VP9,
  AV1,
  MJPEG,
};
const char* codecName(VideoCodec c) noexcept;

/// Was this build linked against MPP? False means every class below throws.
///
/// Compile-time only: it says the library is there, not that the VPU answered.
/// A real probe needs a context, so the decoder/encoder constructors are where a
/// missing or busy /dev/mpp_service surfaces, as an rcdl::Error naming it.
inline bool mppAvailable() noexcept {
#if defined(RCDL_HAVE_MPP) && RCDL_HAVE_MPP
  return true;
#else
  return false;
#endif
}
/// Guess the codec from a file extension (".h264"/".264", ".h265"/".hevc", ...).
/// Returns false when the extension says nothing.
bool codecFromExtension(const std::string& path, VideoCodec* out) noexcept;

// ===========================================================================
// Decoder
// ===========================================================================

struct VideoDecConfig {
  VideoCodec codec = VideoCodec::H264;
  /// Output pixel format. NV12 is the VPU's native 8-bit output and the only
  /// one RGA consumes without an extra pass; NV21/YUV420P are converted by MPP.
  PixelFormat format = PixelFormat::NV12;
  /// Let MPP's parser split the fed bytes into access units, so `feed()` accepts
  /// arbitrary chunks of an H.264 or H.265 stream. With this off, and with VP8,
  /// VP9 and AV1 always, the caller must feed exactly one access unit per call.
  bool split_parse = true;
  /// Decode frames into dma-bufs RCDL allocated (an MPP *external* buffer
  /// group), rather than MPP's internal pool.
  ///
  /// Both give a dma-buf fd, so zero-copy to RGA works either way. External
  /// buys control: the heap is ours, the count is ours, and the buffers can
  /// outlive the decoder. It is the default because the pipelines size the pool
  /// against their own queue depth. Falls back to the internal pool, with the
  /// same external API, if the group cannot be committed.
  bool external_buffers = true;
  /// Frames in the pool at the start. 0 => a few, plus extra_buffers. A stream that needs more
  /// (up to 16 reference pictures, and those waiting for their place in display order) gets more
  /// while it is decoded, also when it only runs slowly for want of them.
  int buffer_count = 0;
  /// How many decoded frames a consumer may hold at once. Holding more can stall the decoder:
  /// the pool grows for the stream's sake, not for frames that are not let go (except after the end of the stream).
  int extra_buffers = 4;
  /// dma-heap the external pool is allocated from. `System` is right for the
  /// hardware path (VPU, RGA3 and NPU all sit behind IOMMUs). `SystemDma32`
  /// keeps every frame below 4 GB physical, which is what the RGA2 core needs
  /// to write it — the hardware colour fill / rectangle overlay
  /// (rgaDrawRects with PreprocBackend::Rga). Frames from that pool carry
  /// ImageView::below4g. Falls back to `System` when the heap is missing.
  DmaBuf::Heap pool_heap = DmaBuf::Heap::System;
  /// Hand every picture out as soon as it is decoded, i.e. in DECODING order: with B-pictures
  /// that is not the order they are shown in. Off: display order. A stream without B-pictures
  /// comes out the same and as early either way.
  bool immediate_out = false;
  /// Give the first picture out at once, before the decoder knows that none comes in front of it.
  /// Not set: on for H.264, off for H.265 (where waiting costs nothing); a MediaReader switches
  /// it off for files and leaves it on for live sources. On, the start of an unusual H.264
  /// stream (pictures shown before its first key frame) can come out of order. Off, H.264 waits
  /// for as many pictures as the stream may reorder, at the start and at every key frame:
  /// one or two when the stream says how many, else up to the size of its reference buffer.
  std::optional<bool> fast_first_frame;
  /// Decode in software (FFmpeg's libavcodec, on the CPU) what the VPU cannot: monochrome AV1; on
  /// the RK3588 VP9 below 64 pixels in width or up to 64 in height, AV1 up to 64 in either, and VP8
  /// above 1920 wide or 8160 blocks of 16x16; on the RK3576 all VP8. Chosen at the first key picture, with one line on
  /// stderr; the frames are the same kind (NV12, or the VPU's packed 10 bit) in dma-bufs. Off, or
  /// in a build without FFmpeg or without a decoder for it, such a stream is an error.
  bool software_fallback = true;
  /// What a frame's YUV is taken as when the stream itself says nothing (no colour
  /// description in an H.264 / H.265 VUI): each part left kAuto is the consumer's default,
  /// studio-swing BT.601, except for MJPEG, which is full-range BT.601 (JFIF). What the stream
  /// says wins. MediaReader fills this in from the container.
  YuvColorSpace yuv;
};

/// Hardware H.264/H.265/VP9/AV1 decoder on the VPU, through MPP's `rk_mpi`.
///
/// DECOUPLED feed/drain, for the same reason every hardware decoder needs it:
/// with B-frames, the display-order frame for an access unit is generally not
/// ready when that unit is fed. Feed bytes on one side, drain frames in display
/// order on the other, and flush the reorder tail at end of stream.
///
/// INFO CHANGE is the part that is easy to get wrong and is handled here: the
/// first frames tell the decoder the real resolution and the buffer size the
/// stream needs (including the horizontal/vertical stride alignment the VPU
/// writes with, which is NOT the display size). MPP signals this by returning a
/// frame with the info-change flag set; the decoder must then size and commit
/// its buffer group and acknowledge with `MPP_DEC_SET_INFO_CHANGE_READY` before
/// any picture arrives. Until that happens `width()`/`height()` report 0.
///
/// THREADING: one thread may feed while another drains — that is the intended
/// use and what the async video pipeline does. Two threads must not both drain.
class VideoDecoder {
 public:
  explicit VideoDecoder(const VideoDecConfig& cfg = VideoDecConfig());
  ~VideoDecoder();

  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;

  /// Queue compressed bytes. With `split_parse` these may be any chunk of an H.264 or H.265
  /// stream; without it, and for VP8, VP9 and AV1, exactly one access unit. Blocks up to
  /// `timeout_ms` when the decoder's input queue is full and returns false if it
  /// stays full — that is back-pressure, not an error: drain frames and retry.
  bool feed(const std::uint8_t* data, std::size_t size, std::uint64_t pts_us = 0,
            int timeout_ms = 20);
  bool feed(const std::vector<std::uint8_t>& data, std::uint64_t pts_us = 0,
            int timeout_ms = 20) {
    return feed(data.data(), data.size(), pts_us, timeout_ms);
  }

  /// Drain one decoded frame in display order. `timeout_ms == 0` is
  /// non-blocking. Returns false on timeout or at end of stream.
  bool receive(VideoFrame& out, int timeout_ms = 0);

  /// Feed one access unit and wait briefly for a frame. Convenience for
  /// low-latency streams with no reorder; the tail still needs flush().
  bool decode(const std::uint8_t* data, std::size_t size, VideoFrame& out);

  /// Signal end of stream once (idempotent), then drain what is left — call
  /// until it returns false. Waits for each picture as long as the decoder has not reported its
  /// end, at most about 5 s in which the VPU has done nothing for it (another program may keep the
  /// VPU busy); longer only while it adds buffers or its input is full. To wait less, feedEndOfStream() and receive() with a timeout.
  bool flush(VideoFrame& out);
  /// Queue the end-of-stream marker without draining, for a split feed/drain
  /// thread pair. Idempotent.
  void feedEndOfStream();

  /// May the decoder add frame buffers only to be faster? Yes, unless told otherwise. A program that
  /// takes pictures more slowly than the VPU can make them gains nothing from it, and pays with
  /// memory and memory bandwidth; it can say so here, at any time and from any thread. Buffers
  /// that the stream cannot go on without are added all the same, and none is given back.
  /// reset() keeps the setting.
  void growForSpeed(bool on) noexcept;

  /// Discard queued input and buffered frames without ending the stream — for
  /// seeking. Frames already handed out stay valid. Another thread may be in feed() meanwhile: the
  /// data it holds then still belongs to the old stream. No picture of it comes out after reset(),
  /// whether that feed() returns true or false (not taken); what is fed after reset() is decoded.
  void reset();

  /// Resolution reported by the stream. 0 until the first info-change.
  int width() const noexcept;
  int height() const noexcept;
  /// Row stride (pixels) and plane height the VPU actually writes with — both
  /// are aligned up from the display size and are what `VideoFrame::view()`
  /// carries. 0 until the first info-change.
  int widthStride() const noexcept;
  int heightStride() const noexcept;
  VideoCodec codec() const noexcept;
  /// Is this stream decoded in software (VideoDecConfig::software_fallback)? Known once its first
  /// key picture has been fed.
  bool usesSoftware() const noexcept;
  std::uint64_t framesDecoded() const noexcept;
  /// Pictures not handed out because the decoder marked them as damaged: their data was broken, or
  /// a picture they refer to is missing. Counted over reset() like framesDecoded(); may be read
  /// from any thread. More than 0 says that data was lost, not how many pictures suffered, and 0
  /// does not prove that every picture is right: the hardware does not notice all broken data,
  /// least of all in H.265, and pictures that refer to a broken one are often handed out, wrong,
  /// until the next key picture. A picture that never arrived is not counted itself.
  std::uint64_t framesDropped() const noexcept;
  bool endOfStream() const noexcept;
  /// True when frames come from an RCDL-allocated buffer group (see
  /// VideoDecConfig::external_buffers) — false if it fell back to MPP's pool.
  bool usingExternalBuffers() const noexcept;
  /// The heap the current external pool was allocated from (what
  /// VideoDecConfig::pool_heap asked for, or `System` after a fallback).
  /// Meaningless while usingExternalBuffers() is false.
  DmaBuf::Heap poolHeap() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ===========================================================================
// Encoder
// ===========================================================================

/// Rate-control mode. CBR is the safe default for a fixed-bandwidth sink; VBR
/// spends bits where they matter; FIXQP pins quality and lets the bitrate move.
enum class RcMode { Cbr, Vbr, FixQp, AvBr };

struct VideoEncConfig {
  VideoCodec codec = VideoCodec::H264;
  int width = 0;
  int height = 0;
  /// Input format. NV12 is what the VPU decoder emits and what RGA converts
  /// into cheapest; the packed RGB formats are accepted and converted by the VPU.
  /// For MJPEG see JpegEncConfig for the input formats and minimum block count.
  PixelFormat format = PixelFormat::NV12;
  int fps = 30;
  /// Target in kbit/s for CBR, VBR and AVBR, from 2 through 104857. FIXQP ignores this field.
  /// MJPEG: MPP 1.1.0 does not keep to it (CBR and AVBR give quality 49, VBR the starting one);
  /// use FIXQP with `qp` as the quality.
  int bitrate_kbps = 4000;
  /// I-frame interval in frames. 0 => fps * 2.
  int gop = 0;
  RcMode rc = RcMode::Cbr;
  /// FIXQP / MJPEG quality: 1 (best) .. 51 for H.264/H.265 QP, or 1..99 for the
  /// MJPEG quantization factor. 0 => a sane default per codec.
  int qp = 0;
  /// H.264 profile: 66 baseline, 77 main, 100 high. Ignored for other codecs.
  int profile = 100;
  /// What the input's YUV is, written into the stream (H.264 / H.265 VUI: the full-range flag
  /// and the colour description) so that a player, or MediaReader, reads it back as it was.
  /// kAuto adds nothing to the encoder's own (studio swing, no matrix). For a decoded frame, its view's
  /// yuv_range / yuv_matrix. RGB input is converted into this.
  YuvColorSpace yuv;
};

/// Hardware H.264 / H.265 / MJPEG encoder on the VPU, through MPP's `rk_mpi`.
///
/// Same decoupled model as the decoder, and for the same reason: a rate
/// controller may buffer a frame and emit nothing, so "one frame in, one packet
/// out" is not a contract any encoder keeps.
///
/// An input ImageView with a dma-buf fd (a decoded VideoFrame, an RGA
/// destination or an Image) is read in place when the encoder accepts its
/// layout. MJPEG uses an encoder-owned buffer when the JPEG unit needs a
/// different format or row stride. Host-only input always uses that buffer.
///
/// The elementary stream is the concatenation of the packets in order.
/// `extraData()` returns the SPS/PPS (H.264) or VPS/SPS/PPS (H.265) header for
/// containers that want it out of band; it is also prepended to the first
/// keyframe packet, so writing packets back to back yields a playable file.
///
/// THREADING: as for the decoder — one feeder, one drainer.
class VideoEncoder {
 public:
  explicit VideoEncoder(const VideoEncConfig& cfg);
  ~VideoEncoder();

  VideoEncoder(const VideoEncoder&) = delete;
  VideoEncoder& operator=(const VideoEncoder&) = delete;

  /// Queue one frame. Returns false when the encoder's input queue is full —
  /// back-pressure, not an error: drain packets and retry. `timeout_ms` is the wait for room;
  /// true means that the frame was taken and will be encoded once, and that its pixels may be
  /// reused, except when nobody drains: with 8 packets waiting, one more frame is taken and
  /// is read only after a packet was received.
  bool feed(const ImageView& frame, std::uint64_t pts_us = 0, int timeout_ms = 20);
  /// Drain one compressed packet. `timeout_ms == 0` is non-blocking. False: nothing yet, or a
  /// picture that could not be encoded. That one has no packet, there is no exception, and the
  /// next picture is a key picture. So do not count packets to find the frame of one: feed and
  /// receive in turns (encode()) where every packet needs its frame's time. Known case: H.264 at
  /// 2 Mbit/s and more, pictures of nothing but random bytes at full contrast in luma and chroma.
  bool receive(std::vector<std::uint8_t>& out, int timeout_ms = 0);
  /// Feed one frame and wait briefly for a packet. May return empty; the tail
  /// still needs flush().
  std::vector<std::uint8_t> encode(const ImageView& frame, std::uint64_t pts_us = 0);
  /// End of stream, then drain — call until it returns false. Pictures that failed are left out.
  bool flush(std::vector<std::uint8_t>& out);
  void feedEndOfStream();

  /// Codec header bytes (SPS/PPS or VPS/SPS/PPS). Empty for MJPEG.
  const std::vector<std::uint8_t>& extraData() const noexcept;
  /// True when the most recently drained packet was a keyframe.
  bool lastPacketWasKeyframe() const noexcept;

  VideoCodec codec() const noexcept;
  int width() const noexcept;
  int height() const noexcept;
  std::uint64_t framesEncoded() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rcdl

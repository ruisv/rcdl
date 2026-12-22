// A camera or a video file in, detections out, and optionally the annotated
// video out into a file or onto the network.
//
//   ./stream_detect <model.rnpu|.rknn> <file or URL> [--frames N] [--record out.mp4] [--conf C]
//
//   rtsp://... / .mp4 / .mkv ... ──libavformat──> packets ──VPU──> NV12 dma-buf
//       ──RGA──> NPU input ──NPU──> boxes ──> (outlines on the frame ──VPU──> MediaWriter)
//
// The source is anything MediaReader opens: an RTSP camera, an MP4, an SRT
// stream ... A live source is read as it arrives and reconnected when it
// drops; Ctrl-C ends the run. FFmpeg touches only the packets: the frame the
// VPU decodes is the one RGA letterboxes into the NPU's input, the one the
// boxes are drawn on and the one the VPU encodes. `--record` writes any
// container its extension names (.mp4, .mkv, .ts), or streams to a URL
// (rtsp://, rtmp://, srt://).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/rcdl.h"

namespace {

std::atomic<rcdl::MediaReader*> g_source{nullptr};
void onSignal(int) {
  if (rcdl::MediaReader* s = g_source.load()) s->stop();  // (read() returns false soon)
}

double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model> <file or URL> [--frames N] [--record out.mp4] [--conf C]\n", argv[0]);
    return 1;
  }
  try {
    const std::string model = argv[1], url = argv[2];
    std::string record;
    long max_frames = 0;
    float conf = 0.25f;
    for (int i = 3; i < argc; ++i) {
      const std::string opt = argv[i];
      RCDL_REQUIRE(i + 1 < argc, "an option without its value (see usage)");
      if (opt == "--frames") max_frames = std::atol(argv[++i]);
      else if (opt == "--record") record = argv[++i];
      else if (opt == "--conf") conf = static_cast<float>(std::atof(argv[++i]));
      else RCDL_REQUIRE(false, "unknown option (see usage)");
    }

    rcdl::Engine engine(model);
    rcdl::PipelineConfig pcfg;
    pcfg.detect.conf_thresh = pcfg.ltrb.conf_thresh = conf;
    rcdl::DetectionPipeline pipe(engine, pcfg);

    rcdl::MediaReader source(url);
    g_source = &source;
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    const rcdl::MediaInfo& info = source.info();
    std::printf("source: %s\n        %s, %s %dx%d, %.2f fps%s\n", info.url.c_str(), info.container.c_str(),
                rcdl::codecName(info.codec), info.width, info.height, info.fps, info.live ? ", live" : "");

    std::unique_ptr<rcdl::VideoEncoder> enc;
    std::unique_ptr<rcdl::MediaWriter> out;
    std::vector<std::uint8_t> pkt;
    // One packet comes out per frame fed, in order (the encoder makes no B-frames): each takes
    // the time of the frame it encodes.
    std::deque<std::int64_t> fed;
    auto put = [&]() {
      const std::int64_t pts = fed.empty() ? 0 : fed.front();
      if (!fed.empty()) fed.pop_front();
      out->write(pkt.data(), pkt.size(), pts, enc->lastPacketWasKeyframe());
    };

    long frames = 0, dets_total = 0;
    double infer_ms = 0;
    std::int64_t last_src = -1, last_pts = -1, frame_us = 33333;
    const auto t0 = std::chrono::steady_clock::now();
    auto report = t0;
    rcdl::VideoFrame frame;
    while ((max_frames == 0 || frames < max_frames) && source.read(frame)) {
      if (frames == 0)
        std::printf("frames: %dx%d %s, %s / %s\n", frame.width(), frame.height(), rcdl::formatName(frame.format()),
                    rcdl::yuvRangeName(frame.view().yuv_range), rcdl::yuvMatrixName(frame.view().yuv_matrix));
      const auto t = std::chrono::steady_clock::now();
      const std::vector<rcdl::Detection> dets = pipe.process(frame.view());
      infer_ms += msSince(t);
      dets_total += static_cast<long>(dets.size());
      ++frames;

      if (!record.empty()) {
        if (!enc) {
          rcdl::VideoEncConfig ecfg;
          ecfg.width = frame.width();
          ecfg.height = frame.height();
          ecfg.format = frame.format();
          ecfg.yuv = {frame.view().yuv_range, frame.view().yuv_matrix};  // (said in the recording too)
          ecfg.fps = info.fps > 0 ? std::max(1, static_cast<int>(info.fps + 0.5)) : 30;
          frame_us = 1000000 / ecfg.fps;
          enc = std::make_unique<rcdl::VideoEncoder>(ecfg);
          out = std::make_unique<rcdl::MediaWriter>(record, ecfg.codec, ecfg.width, ecfg.height, double(ecfg.fps),
                                                    enc->extraData());
        }
        std::vector<rcdl::RectSpec> rects;
        for (const rcdl::Detection& d : dets) {
          rcdl::RectSpec r;
          r.x = static_cast<int>(d.x1);
          r.y = static_cast<int>(d.y1);
          r.w = static_cast<int>(d.x2) - r.x;
          r.h = static_cast<int>(d.y2) - r.y;
          r.abgr = 0xff00ff00u;
          r.thickness = 3;
          if (r.w >= 4 && r.h >= 4) rects.push_back(r);
        }
        if (!rects.empty()) frame.makeWritable();  // (the decoder predicts from the buffer it gave)
        rcdl::rgaDrawRects(frame.view(), rects.data(), rects.size(), rcdl::PreprocBackend::Cpu);
        // The frame's time, in microseconds from the first frame: its source's steps. A source
        // that starts over (reconnected, counting from zero again) goes on a frame later.
        const auto src_pts = static_cast<std::int64_t>(frame.ptsUs());
        const std::int64_t pts = last_pts < 0           ? 0
                                 : src_pts > last_src ? last_pts + (src_pts - last_src)
                                                      : last_pts + frame_us;
        last_src = src_pts;
        last_pts = pts;
        while (!enc->feed(frame.view(), static_cast<std::uint64_t>(pts), 20))
          if (enc->receive(pkt, 5)) put();
        fed.push_back(pts);
        while (enc->receive(pkt, 0)) put();
      }
      frame.reset();  // (back to the decoder)

      if (msSince(report) >= 2000 || frames == 1) {
        const double s = msSince(t0) / 1000.0;
        std::printf("%6ld frames  %5.1f fps  detect %5.1f ms/frame  %4.1f boxes/frame  reconnects %llu\n", frames,
                    frames / s, infer_ms / frames, double(dets_total) / frames,
                    static_cast<unsigned long long>(source.reconnects()));
        report = std::chrono::steady_clock::now();
      }
    }
    g_source = nullptr;
    if (enc) {
      while (enc->flush(pkt)) put();
      out->close();
      std::printf("recorded %llu packets to %s\n", static_cast<unsigned long long>(out->packets()), record.c_str());
    }
    if (!source.lastError().empty()) std::printf("source: %s\n", source.lastError().c_str());
    std::printf("%ld frames, %.1f fps overall\n", frames, frames / (msSince(t0) / 1000.0));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

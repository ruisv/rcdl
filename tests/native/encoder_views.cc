// Exercise the encoder's source checks with the MPP stand-in in test_jpeg_formats.py.
#include <cassert>
#include <string>
#include <vector>

#include "media/jpeg_input.h"
#include "rcdl/core/status.h"
#include "rcdl/media/video_codec.h"

int main() {
  using namespace rcdl;
  for (auto fmt : {PixelFormat::RGBA8888, PixelFormat::BGRA8888, PixelFormat::NV21})
    assert(detail::jpegUnitFormat(detail::Soc::Unknown, fmt) == PixelFormat::NV12);

  VideoEncConfig cfg;
  cfg.width = 71;
  cfg.height = 53;
  cfg.format = PixelFormat::RGB888;
  cfg.codec = VideoCodec::MJPEG;
  VideoEncoder enc(cfg);
  std::vector<unsigned char> rgb(imageBytes(cfg.format, 80, 64));
  auto rejected = [&](ImageView src, const char* why) {
    try {
      enc.feed(src, 0);
    } catch (const Error& e) {
      return std::string(e.what()).find(why) != std::string::npos;
    }
    return false;
  };
  auto src = hostView(rgb.data(), cfg.width, cfg.height, cfg.format, 80, 64);
  src.size = rgb.size() - 1;
  assert(rejected(src, "source buffer"));
  src.fd = 123;
  src.data = nullptr;
  assert(rejected(src, "source buffer"));
  src.size = rgb.size();
  src.wstride = cfg.width - 1;
  assert(rejected(src, "source strides"));
  src.wstride = 80;
  src.hstride = cfg.height - 1;
  assert(rejected(src, "source strides"));
}

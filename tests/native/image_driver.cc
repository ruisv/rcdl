// Test driver for rcdl::llm's image helpers (src/llm/image.cc), used by
// tests/test_llm_image.py. Pure logic (no NPU), builds anywhere with zlib:
//
//   c++ -std=c++17 -O2 -I include -I src/llm src/llm/image.cc src/core/status.cc \
//       -DRCDL_HAVE_ZLIB=1 tests/native/image_driver.cc -lz -o image_driver
//
// commands:
//   b64 FILE          read the text in FILE (data URI or base64) -> "OK <hex>" or "ERR <msg>"
//   decode FILE       read encoded image bytes -> "OK <w> <h>\n" + RGB bytes, or "ERR <msg>"
//   resize IN OUT H W OH OW  raw RGB (H x W x 3) -> the OH x OW bicubic resize in OUT
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "rcdl/llm/image.h"

using rcdl::llm::RgbImage;

static std::vector<std::uint8_t> readBytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static int fail(const std::string& msg) {
  std::printf("ERR %s\n", msg.c_str());
  return 0;
}

int main(int argc, char** argv) {
  try {
    if (argc < 3) return 2;
    const std::string cmd = argv[1];
    if (cmd == "b64") {
      const auto raw = readBytes(argv[2]);
      const std::string text(raw.begin(), raw.end());
      std::vector<std::uint8_t> out;
      try {
        out = rcdl::llm::decodeBase64(text);
      } catch (const std::exception& e) {
        return fail(e.what());
      }
      std::printf("OK ");
      for (const std::uint8_t b : out) std::printf("%02x", b);
      std::printf("\n");
      return 0;
    }
    if (cmd == "decode") {
      const auto raw = readBytes(argv[2]);
      RgbImage img;
      try {
        img = rcdl::llm::decodeImage(raw.data(), raw.size());
      } catch (const std::exception& e) {
        return fail(e.what());
      }
      std::printf("OK %d %d\n", img.width, img.height);
      std::fwrite(img.rgb.data(), 1, img.rgb.size(), stdout);
      return 0;
    }
    if (cmd == "resize") {
      if (argc != 8) return 2;
      const std::string in = argv[2], out = argv[3];
      const int h = std::atoi(argv[4]), w = std::atoi(argv[5]);
      const int oh = std::atoi(argv[6]), ow = std::atoi(argv[7]);
      RgbImage src;
      src.width = w;
      src.height = h;
      src.rgb = readBytes(in);
      if (src.rgb.size() != size_t(w) * size_t(h) * 3) return fail("input size mismatch");
      const RgbImage dst = rcdl::llm::resizeBicubic(src, oh, ow);
      std::ofstream f(out, std::ios::binary);
      f.write(reinterpret_cast<const char*>(dst.rgb.data()), std::streamsize(dst.rgb.size()));
      std::printf("OK %d %d\n", dst.width, dst.height);
      return 0;
    }
    return 2;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

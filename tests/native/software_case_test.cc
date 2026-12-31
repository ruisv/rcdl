// Host unit test of softwareCase() in src/media/stream_start.h: which VP9 sizes the VPU is not asked to decode.
#include <cstdio>
#include <cstdint>
#include <vector>

#include "../../src/media/stream_start.h"

using rcdl::VideoCodec;
using rcdl::detail::Soc;

// The first bytes of a key picture of profile 0: all that is read of it.
static std::vector<std::uint8_t> vp9Key(int width, int height) {
  std::vector<bool> bits;
  const auto put = [&](std::uint32_t v, int n) { while (n-- > 0) bits.push_back(v >> n & 1); };
  put(2, 2);         // frame marker
  put(0, 2);         // profile 0
  put(0, 1);         // a new picture,
  put(0, 1);         // a key picture,
  put(1, 1);         // that is shown
  put(0, 1);         // error resilience
  put(0x498342, 24);  // sync code
  put(1, 3);         // BT.601
  put(0, 1);         // studio range
  put(std::uint32_t(width - 1), 16);
  put(std::uint32_t(height - 1), 16);
  put(0, 40);
  std::vector<std::uint8_t> out((bits.size() + 7) / 8);
  for (std::size_t i = 0; i < bits.size(); ++i) out[i / 8] = std::uint8_t(out[i / 8] | bits[i] << (7 - i % 8));
  return out;
}

int main() {
  int bad = 0;
  const struct { int width, height; bool rk3588; } sizes[] = {
      {640, 368, false}, {66, 66, false}, {64, 66, false}, {64, 65, false}, {640, 65, false},
      {640, 64, true},   {640, 57, true}, {640, 56, true}, {64, 64, true},  {63, 640, true}};
  for (const auto& s : sizes) {
    const auto key = vp9Key(s.width, s.height);
    for (const Soc chip : {Soc::Rk3588, Soc::Rk3576}) {
      const auto c = rcdl::detail::softwareCase(VideoCodec::VP9, chip, key.data(), key.size());
      const bool want = chip == Soc::Rk3588 && s.rk3588;
      if (bool(c) == want && c.width == s.width && c.height == s.height) continue;
      ++bad;
      std::printf("%dx%d on the %s: %s (%s)\n", s.width, s.height, rcdl::detail::socName(chip),
                  c ? "software" : "VPU", c.reason.c_str());
    }
  }
  if (bad == 0) std::puts("all right");
  return bad != 0;
}

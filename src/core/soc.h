// Which Rockchip chip this board has, read from the device tree. Internal.
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>

namespace rcdl::detail {

/// Unknown: a chip not listed here, or no readable device tree (a container may
/// hide /proc/device-tree). Callers then do what they do on an RK3588.
enum class Soc { Unknown, Rk3588, Rk3576, Rk356x };

/// The chip named in a device tree's root `compatible`: NUL-separated
/// "vendor,name" strings, the board's first and the chip's last
/// ("friendlyelec,nanopc-t6", "rockchip,rk3588"). Only the "rockchip," entries
/// count, by prefix: an RK3588S board may say rk3588s, rk3588 or both.
inline Soc socFromCompatible(const std::string& compatible) {
  Soc found = Soc::Unknown;
  for (std::size_t at = 0; at < compatible.size();) {
    std::size_t end = compatible.find('\0', at);
    if (end == std::string::npos) end = compatible.size();
    const std::string one = compatible.substr(at, end - at);
    const auto is = [&](const char* prefix) { return one.rfind(prefix, 0) == 0; };
    if (is("rockchip,rk3588")) found = Soc::Rk3588;
    else if (is("rockchip,rk3576")) found = Soc::Rk3576;
    else if (is("rockchip,rk3566") || is("rockchip,rk3568") || is("rockchip,rk3562")) found = Soc::Rk356x;
    at = end + 1;
  }
  return found;
}

/// This board's chip, read once.
inline Soc soc() noexcept {
  static const Soc s = []() noexcept {
    try {
      std::string text;
      if (std::FILE* f = std::fopen("/proc/device-tree/compatible", "rb")) {
        char buf[1024];
        text.assign(buf, std::fread(buf, 1, sizeof(buf), f));
        std::fclose(f);
      }
      return socFromCompatible(text);
    } catch (...) {
      return Soc::Unknown;
    }
  }();
  return s;
}

inline const char* socName(Soc s) noexcept {
  switch (s) {
    case Soc::Rk3588: return "RK3588";
    case Soc::Rk3576: return "RK3576";
    case Soc::Rk356x: return "RK356x";
    default: return "unknown chip";
  }
}

/// NPU cores: three on an RK3588 (and where the chip is not known), two on an
/// RK3576, one on an RK356x.
inline int npuCores(Soc s) noexcept { return s == Soc::Rk3576 ? 2 : s == Soc::Rk356x ? 1 : 3; }

}  // namespace rcdl::detail

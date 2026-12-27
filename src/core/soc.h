// Which Rockchip chip this board has, read from the device tree or from the NPU's own entry in sysfs. Internal.
#pragma once

#include <dirent.h>

#include <cstddef>
#include <cstdio>
#include <string>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace rcdl::detail {

/// Unknown: a chip not listed here, or neither a readable device tree nor an NPU
/// device. Callers then do what they do on an RK3588.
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

/// The NPU device's own `compatible` ("rockchip,rk3576-rknpu") out of its uevent file, "" without
/// one. Docker hides /proc/device-tree unless told otherwise, but not this.
/// Found by the content, not the device's name; and only the first string counts: a device lists the
/// most specific one first, a board its chip last. `devices`: /sys/bus/platform/devices.
inline std::string npuDeviceCompatible(const std::string& devices) {
  std::string found;
  DIR* d = ::opendir(devices.c_str());
  if (d == nullptr) return found;
  while (const dirent* e = found.empty() ? ::readdir(d) : nullptr) {
    if (e->d_name[0] == '.') continue;
    std::FILE* f = std::fopen((devices + "/" + e->d_name + "/uevent").c_str(), "rb");
    if (f == nullptr) continue;
    char line[512];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      std::string one = line;
      if (one.rfind("OF_COMPATIBLE_0=", 0) != 0) continue;
      one.erase(0, one.find('=') + 1);
      while (!one.empty() && (one.back() == '\n' || one.back() == '\r')) one.pop_back();
      const std::string npu = "-rknpu";  // (the vendor's kernel; mainline has "-rknn-core...")
      if (one.rfind("rockchip,rk", 0) == 0 &&
          ((one.size() > npu.size() && one.compare(one.size() - npu.size(), npu.size(), npu) == 0) ||
           one.find("-rknn-core") != std::string::npos))
        found = one;
      break;
    }
    std::fclose(f);
  }
  ::closedir(d);
  return found;
}

/// The chip by the device tree's root `compatible` file, or by the NPU device where that says nothing.
inline Soc socFrom(const std::string& compatible_file, const std::string& devices) {
  std::string text;
  if (std::FILE* f = std::fopen(compatible_file.c_str(), "rb")) {
    char buf[1024];
    text.assign(buf, std::fread(buf, 1, sizeof(buf), f));
    std::fclose(f);
  }
  const Soc tree = socFromCompatible(text);
  return tree != Soc::Unknown ? tree : socFromCompatible(npuDeviceCompatible(devices));
}

/// Chip named by an Android board/SoC property (case-insensitive substring),
/// e.g. ro.board.platform="rk3576" or ro.soc.model="RK3576".
inline Soc socFromBoardName(const std::string& name) {
  std::string lower;
  lower.reserve(name.size());
  for (unsigned char c : name) {
    lower.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? c + 32 : c));
  }
  if (lower.find("rk3576") != std::string::npos) return Soc::Rk3576;
  if (lower.find("rk3588") != std::string::npos) return Soc::Rk3588;
  if (lower.find("rk356") != std::string::npos) return Soc::Rk356x;
  return Soc::Unknown;
}

/// This board's chip, read once.
inline Soc soc() noexcept {
  static const Soc s = []() noexcept {
    try {
      const Soc found = socFrom("/proc/device-tree/compatible", "/sys/bus/platform/devices");
      if (found != Soc::Unknown) return found;
#if defined(__ANDROID__)
      // Android 10+ SELinux (untrusted_app, enforcing) denies the device-tree
      // "compatible" node (sysfs_dev). Fall back to exported system properties
      // (ro.board.platform / ro.soc.model / ro.product.board are readable by
      // app domains) so unprivileged processes still detect RK3576 vs RK3588.
      for (const char* key : {"ro.board.platform", "ro.soc.model", "ro.product.board"}) {
        char value[PROP_VALUE_MAX] = {0};
        if (__system_property_get(key, value) > 0) {
          const Soc named = socFromBoardName(value);
          if (named != Soc::Unknown) return named;
        }
      }
#endif
      return found;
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

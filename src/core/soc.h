// Which Rockchip chip this board has, read from the device tree or from the NPU's own entry in sysfs. Internal.
#pragma once

#include <dirent.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace rcdl::detail {

/// Unknown: neither a readable device tree nor an NPU device, or no Rockchip chip
/// in them. Callers then do what they do on an RK3588. Other: a Rockchip chip that
/// is not listed here; RCDL's own NPU stack refuses it.
enum class Soc { Unknown, Rk3588, Rk3576, Rk356x, Other };

/// The chip named in a device tree's root `compatible`: NUL-separated
/// "vendor,name" strings, the board's first and the chip's last
/// ("friendlyelec,nanopc-t6", "rockchip,rk3588"). Only the "rockchip," entries
/// count, by prefix: an RK3588S board may say rk3588s, rk3588 or both, and the
/// RK3588's J, M and S2 and the RK3576's J, M and S begin with their names too.
/// The RK3582 and the RK3583 are RK3588s with some cores switched off. A name that
/// is listed counts before one that is not. `name`: the chip's, without the vendor.
inline Soc socFromCompatible(const std::string& compatible, std::string* name = nullptr) {
  Soc found = Soc::Unknown;
  for (std::size_t at = 0; at < compatible.size();) {
    std::size_t end = compatible.find('\0', at);
    if (end == std::string::npos) end = compatible.size();
    const std::string one = compatible.substr(at, end - at);
    const auto is = [&](const char* prefix) { return one.rfind(prefix, 0) == 0; };
    Soc s = Soc::Unknown;
    if (is("rockchip,rk3588") || is("rockchip,rk3582") || is("rockchip,rk3583")) s = Soc::Rk3588;
    else if (is("rockchip,rk3576")) s = Soc::Rk3576;
    else if (is("rockchip,rk3566") || is("rockchip,rk3567") || is("rockchip,rk3568") || is("rockchip,rk3562")) s = Soc::Rk356x;
    else if (is("rockchip,") && (found == Soc::Unknown || found == Soc::Other)) s = Soc::Other;
    if (s != Soc::Unknown) {
      found = s;
      if (name) *name = one.substr(9);
    }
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

/// A device-tree property's bytes ("" when it cannot be read).
inline std::string readProperty(const std::string& path) {
  std::string text;
  if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
    char buf[1024];
    text.assign(buf, std::fread(buf, 1, sizeof(buf), f));
    std::fclose(f);
  }
  return text;
}

/// The chip by the device tree's root `compatible` file, or by the NPU device where that says nothing.
/// `name`: as in socFromCompatible.
inline Soc socFrom(const std::string& compatible_file, const std::string& devices, std::string* name = nullptr) {
  const Soc tree = socFromCompatible(readProperty(compatible_file), name);
  return tree != Soc::Unknown ? tree : socFromCompatible(npuDeviceCompatible(devices), name);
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

/// This board's chip and its name there, read once. RCDL_SOC names another one
/// ("rk3588", "rk3576"): for bringing RCDL up on a new chip only, a wrong one
/// hangs the NPU.
struct Board {
  Soc soc = Soc::Unknown;
  std::string name;
};
inline const Board& board() noexcept {
  static const Board b = []() noexcept {
    Board r;
    try {
      const char* e = std::getenv("RCDL_SOC");
      r.soc = e && *e ? socFromCompatible("rockchip," + std::string(e), &r.name)
                      : socFrom("/proc/device-tree/compatible", "/sys/bus/platform/devices", &r.name);
#if defined(__ANDROID__)
      if (r.soc == Soc::Unknown && !(e && *e)) {
        for (const char* key : {"ro.board.platform", "ro.soc.model", "ro.product.board"}) {
          char value[PROP_VALUE_MAX] = {0};
          if (__system_property_get(key, value) > 0) {
            r.soc = socFromBoardName(value);
            if (r.soc != Soc::Unknown) {
              r.name = value;
              break;
            }
          }
        }
      }
#endif
    } catch (...) {
    }
    return r;
  }();
  return b;
}
inline Soc soc() noexcept { return board().soc; }

inline const char* socName(Soc s) noexcept {
  switch (s) {
    case Soc::Rk3588: return "RK3588";
    case Soc::Rk3576: return "RK3576";
    case Soc::Rk356x: return "RK356x";
    case Soc::Other: return "unlisted Rockchip chip";
    default: return "unknown chip";
  }
}

/// NPU cores: three on an RK3588 (and where the chip is not known), two on an
/// RK3576, one on an RK356x. `cells`: the `nvmem-cell-names` of the NPU's node
/// (NUL-separated). An RK3588 with a cell "cores" there is one whose third core is
/// off (RK3583, and any RK3582 like it): the driver then runs cores 0 and 1 only.
inline int npuCores(Soc s, const std::string& cells = {}) noexcept {
  if (s != Soc::Rk3588) return s == Soc::Rk3576 ? 2 : s == Soc::Rk356x ? 1 : 3;
  for (std::size_t at = 0; at < cells.size();) {
    std::size_t end = cells.find('\0', at);
    if (end == std::string::npos) end = cells.size();
    if (cells.compare(at, end - at, "cores") == 0) return 2;
    at = end + 1;
  }
  return 3;
}

/// The NPU cores of this board, read once.
inline int boardNpuCores() noexcept {
  static const int n = []() noexcept {
    try {
      return npuCores(soc(), readProperty("/proc/device-tree/npu@fdab0000/nvmem-cell-names"));
    } catch (...) {
      return npuCores(soc());
    }
  }();
  return n;
}

}  // namespace rcdl::detail

// Host unit test of src/core/soc.h: the chip named by a device tree's root `compatible`.
#include <cstdio>
#include <string>

#include "soc.h"

using rcdl::detail::Soc;

static int bad = 0;
static void expect(const char* what, const std::string& compatible, Soc want, int cores) {
  const Soc got = rcdl::detail::socFromCompatible(compatible);
  if (got == want && rcdl::detail::npuCores(got) == cores) return;
  ++bad;
  std::printf("%s: got %s, %d cores\n", what, rcdl::detail::socName(got), rcdl::detail::npuCores(got));
}

int main() {
  const std::string nul(1, '\0');
  expect("RK3588 board", "friendlyelec,nanopc-t6" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3);
  expect("RK3588S named as such", "vendor,board" + nul + "rockchip,rk3588s" + nul, Soc::Rk3588, 3);
  expect("RK3576 board", "friendlyelec,nanopi-r76s" + nul + "rockchip,rk3576" + nul, Soc::Rk3576, 2);
  expect("no NUL at the end", "vendor,board" + nul + "rockchip,rk3576", Soc::Rk3576, 2);
  expect("RK3568", "vendor,board" + nul + "rockchip,rk3568" + nul, Soc::Rk356x, 1);
  expect("RK3566", "vendor,board" + nul + "rockchip,rk3566" + nul, Soc::Rk356x, 1);
  expect("a board whose own name says another chip", "vendor,rk3576-like" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3);
  expect("another vendor's chip", "raspberrypi,5-model-b" + nul + "brcm,bcm2712" + nul, Soc::Unknown, 3);
  expect("nothing readable", "", Soc::Unknown, 3);
  return bad != 0;
}

// Host unit test of src/core/soc.h: the chip named by a device tree's root `compatible`, or by the NPU
// device in sysfs where the tree says nothing (made-up files, in the directory given as argument).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "soc.h"

using rcdl::detail::Soc;

static int bad = 0;
static void expect(const char* what, const std::string& compatible, Soc want, int cores, const char* chip = nullptr,
                   const std::string& cells = {}) {
  std::string name;
  const Soc got = rcdl::detail::socFromCompatible(compatible, &name);
  const int n = rcdl::detail::npuCores(got, cells);
  if (got == want && n == cores && (!chip || name == chip)) return;
  ++bad;
  std::printf("%s: got %s (%s), %d cores\n", what, rcdl::detail::socName(got), name.c_str(), n);
}

struct Node {
  const char *name, *first, *second;  // the entry's name and its compatible strings (second: or null)
};
// `tree`: the compatible file's content, null: no such file. Beside `nodes` there is always an SD controller.
static void files(const std::string& dir, const char* what, const std::string* tree, std::vector<Node> nodes, Soc want) {
  namespace fs = std::filesystem;
  static int n = 0;
  const fs::path at = fs::path(dir) / std::to_string(n++);
  nodes.push_back({"fe2c0000.mmc", "rockchip,rk3568-dw-mshc", "rockchip,rk3288-dw-mshc"});
  for (const Node& d : nodes) {
    fs::create_directories(at / "devices" / d.name);
    std::ofstream u(at / "devices" / d.name / "uevent");
    u << "DRIVER=x\nOF_NAME=y\nOF_FULLNAME=/y@0\nOF_COMPATIBLE_0=" << d.first << "\n";
    if (d.second) u << "OF_COMPATIBLE_1=" << d.second << "\n";
    u << "OF_COMPATIBLE_N=" << (d.second ? 2 : 1) << "\nMODALIAS=of:NyT(null)C" << d.first << "\n";
  }
  fs::create_directories(at / "devices" / "rknpu_dev.9.auto");
  std::ofstream(at / "devices" / "rknpu_dev.9.auto" / "uevent") << "MODALIAS=platform:rknpu_dev\n";
  if (tree) std::ofstream(at / "compatible", std::ios::binary) << *tree;
  const Soc got = rcdl::detail::socFrom((at / "compatible").string(), (at / "devices").string());
  if (got == want) return;
  ++bad;
  std::printf("%s: got %s, not %s\n", what, rcdl::detail::socName(got), rcdl::detail::socName(want));
}

int main(int argc, char** argv) {
  const std::string nul(1, '\0');
  expect("RK3588 board", "friendlyelec,nanopc-t6" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3);
  expect("RK3588S named as such", "vendor,board" + nul + "rockchip,rk3588s" + nul, Soc::Rk3588, 3);
  expect("RK3588 variants: RK3588S2", "vendor,board" + nul + "rockchip,rk3588s2" + nul, Soc::Rk3588, 3, "rk3588s2");
  expect("RK3588J", "vendor,board" + nul + "rockchip,rk3588j" + nul, Soc::Rk3588, 3);
  expect("RK3588M", "vendor,board" + nul + "rockchip,rk3588m" + nul, Soc::Rk3588, 3);
  expect("RK3582 as Linux names it", "radxa,e52c" + nul + "rockchip,rk3582" + nul + "rockchip,rk3588s" + nul, Soc::Rk3588, 3);
  expect("RK3582 alone", "vendor,board" + nul + "rockchip,rk3582" + nul, Soc::Rk3588, 3, "rk3582");
  expect("RK3583: the driver leaves the third core out", "vendor,board" + nul + "rockchip,rk3583" + nul, Soc::Rk3588, 2, "rk3583",
         "specification_serial_number" + nul + "cores" + nul);
  expect("an RK3588 with other cells", "vendor,board" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3, "rk3588",
         "leakage" + nul + "opp-info" + nul + "specification_serial_number" + nul);
  expect("a cell of that name on an RK3576 changes nothing", "vendor,board" + nul + "rockchip,rk3576" + nul, Soc::Rk3576, 2, nullptr, "cores" + nul);
  expect("Rockchip's own RK3576S board", "rockchip,rk3576s-evb1-v10" + nul + "rockchip,rk3576s" + nul, Soc::Rk3576, 2, "rk3576s");
  expect("RK3576J", "vendor,board" + nul + "rockchip,rk3576j" + nul, Soc::Rk3576, 2);
  for (const char* other : {"rk3572", "rk3572s", "rk3528", "rk3399", "rk3668", "rk3688", "rv1126b"})
    expect(other, "vendor,board" + nul + "rockchip," + other + nul, Soc::Other, 3, other);
  expect("Rockchip's own board with an unlisted chip", "rockchip,rk3572s-evb1-v10" + nul + "rockchip,rk3572s" + nul, Soc::Other, 3, "rk3572s");
  expect("a board name of Rockchip's before a listed chip", "rockchip,some-kit" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3, "rk3588");
  expect("a name after a listed chip", "rockchip,rk3588" + nul + "rockchip,some-kit" + nul, Soc::Rk3588, 3, "rk3588");
  expect("RK3567", "vendor,board" + nul + "rockchip,rk3567" + nul, Soc::Rk356x, 1);
  expect("RK3576 board", "friendlyelec,nanopi-r76s" + nul + "rockchip,rk3576" + nul, Soc::Rk3576, 2);
  expect("no NUL at the end", "vendor,board" + nul + "rockchip,rk3576", Soc::Rk3576, 2);
  expect("RK3568", "vendor,board" + nul + "rockchip,rk3568" + nul, Soc::Rk356x, 1);
  expect("RK3566", "vendor,board" + nul + "rockchip,rk3566" + nul, Soc::Rk356x, 1);
  expect("a board whose own name says another chip", "vendor,rk3576-like" + nul + "rockchip,rk3588" + nul, Soc::Rk3588, 3);
  expect("another vendor's chip", "raspberrypi,5-model-b" + nul + "brcm,bcm2712" + nul, Soc::Unknown, 3);
  expect("nothing readable", "", Soc::Unknown, 3);
  for (const auto& [name, want] : {std::pair<const char*, Soc>{"rk3576", Soc::Rk3576}, {"RK3588S", Soc::Rk3588},
                                   {"rk3588_box", Soc::Rk3588}, {"rk356x", Soc::Rk356x}, {"RK3568", Soc::Rk356x},
                                   {"rk3399", Soc::Unknown}, {"", Soc::Unknown}})  // (Android's properties)
    if (rcdl::detail::socFromBoardName(name) != want) ++bad, std::printf("%s: another chip\n", name);
  if (argc > 1) {
    const std::string d = argv[1], t88 = "vendor,board" + nul + "rockchip,rk3588" + nul, t88s = "vendor,board" + nul + "rockchip,rk3588s" + nul,
                      t76 = "vendor,board" + nul + "rockchip,rk3576" + nul, other = "raspberrypi,5-model-b" + nul + "brcm,bcm2712" + nul, empty;
    const Node npu88{"fdab0000.npu", "rockchip,rk3588-rknpu", nullptr}, npu76{"27700000.npu", "rockchip,rk3576-rknpu", nullptr};
    files(d, "tree RK3588", &t88, {npu88}, Soc::Rk3588);
    files(d, "tree RK3588S, no NPU device", &t88s, {}, Soc::Rk3588);
    files(d, "tree RK3576, no NPU device", &t76, {}, Soc::Rk3576);
    files(d, "the tree goes first", &t76, {npu88}, Soc::Rk3576);
    files(d, "no tree, RK3588 and RK3588S", nullptr, {npu88}, Soc::Rk3588);
    files(d, "no tree, RK3576", nullptr, {npu76}, Soc::Rk3576);
    files(d, "empty tree, RK3576", &empty, {npu76}, Soc::Rk3576);
    files(d, "no tree, a node with another name", nullptr, {{"27700000.accelerator", "rockchip,rk3576-rknpu", nullptr}}, Soc::Rk3576);
    files(d, "no tree, somebody else's .npu beside it", nullptr,
          {{"10000000.npu", "vendor,rk3588-rknpu", nullptr}, {"20000000.npu", "rockchip,rk3588-other", nullptr}, npu76}, Soc::Rk3576);
    files(d, "no tree, only somebody else's .npu", nullptr, {{"10000000.npu", "vendor,npu", nullptr}}, Soc::Unknown);
    files(d, "no tree, the first of two names", nullptr, {{"27700000.npu", "rockchip,rk3576-rknpu", "rockchip,rk3588-rknpu"}}, Soc::Rk3576);
    files(d, "no tree, mainline's name", nullptr, {{"fdab0000.npu", "rockchip,rk3588-rknn-core", nullptr}}, Soc::Rk3588);
    files(d, "no tree, RK3568", nullptr, {{"fde40000.npu", "rockchip,rk3568-rknpu", "rockchip,rknpu"}}, Soc::Rk356x);
    files(d, "no tree, RK3562", nullptr, {{"ff300000.npu", "rockchip,rk3562-rknpu", nullptr}}, Soc::Rk356x);
    files(d, "no tree, an NPU that names no chip", nullptr, {{"fde40000.npu", "rockchip,rknpu", nullptr}}, Soc::Unknown);
    files(d, "nothing at all", nullptr, {}, Soc::Unknown);
    files(d, "another vendor's board", &other, {}, Soc::Unknown);
    if (rcdl::detail::socFrom(d + "/none", d + "/none") != Soc::Unknown) ++bad, std::printf("no directories: not unknown\n");
  }
  return bad != 0;
}

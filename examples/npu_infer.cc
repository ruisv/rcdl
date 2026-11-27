// SPDX-License-Identifier: Apache-2.0
//
// Runs a network compiled for the open NPU backend (scripts/npu_compile.py)
// on a file of RGB images and writes every output, without librknnrt.
//
//   npu_infer model.rnpu images.u8 out.u8 [--count N] [--core N] [--repeat N]
//                                         [--dump DIR] [--separate] [--no-pack]
//
// images.u8 holds RGB888 images at the model's input size, back to back.
// --core 3 splits every layer across all three NPU cores.
// out.u8 receives, per image, every output in order as quantized uint8
// NCHW; out.u8.txt gives one line per output: "channels height width scale
// zero_point". --repeat N runs the first image N more times for the timing.
// --dump DIR writes every tensor of the first image to DIR/t<id>.u8 (uint8
// NCHW; npu_compile.py --names says which is which). --separate recomputes
// the first image layer by layer, each layer its own submission, before the
// dump (to tell a layer's fault from the chain's). --no-pack keeps the
// narrow layers plain (Conv2dDesc::pack_rows off).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "rcdl/npu/device.h"
#include "rcdl/npu/network.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s model.rnpu images.u8 out.u8 [--count N] [--core N] [--repeat N]\n", argv[0]);
    return 2;
  }
  int count = -1, core = 0, repeat = 0;
  std::string dump;
  bool separate = false, pack = true;
  for (int i = 4; i < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--separate" || a == "--no-pack") {
      (a == "--separate" ? separate : pack) = a == "--separate";
      --i;
      continue;
    }
    if (i + 1 >= argc) break;
    if (a == "--count") count = std::atoi(argv[i + 1]);
    else if (a == "--core") core = std::atoi(argv[i + 1]);
    else if (a == "--repeat") repeat = std::atoi(argv[i + 1]);
    else if (a == "--dump") dump = argv[i + 1];
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  try {
    rcdl::npu::Device dev = rcdl::npu::Device::open();
    rcdl::npu::Network net(dev, argv[1], core, true, pack);
    const size_t img_bytes = size_t(net.inputHeight()) * net.inputWidth() * 3;
    std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", argv[2]);
      return 1;
    }
    const size_t total = size_t(f.tellg()) / img_bytes;
    f.seekg(0);
    const size_t n = count < 0 ? total : std::min(total, size_t(count));
    {
      std::FILE* h = std::fopen((std::string(argv[3]) + ".txt").c_str(), "w");
      for (int o = 0; o < net.outputCount(); ++o) {
        const auto s = net.outputShape(o);
        const auto q = net.outputQuant(o);
        std::fprintf(h, "%d %d %d %.9g %d\n", s[0], s[1], s[2], q.scale, q.zero_point);
      }
      std::fclose(h);
    }
    std::FILE* out = std::fopen(argv[3], "wb");
    std::printf("%s: %d layers, %d NPU tasks %s, %d outputs, input %dx%d, %zu images\n", argv[1],
                net.layerCount(), net.taskCount(),
                core == rcdl::npu::kAllCores ? "in one job of all three cores" : "in one submission",
                net.outputCount(), net.inputWidth(), net.inputHeight(), n);
    std::vector<uint8_t> img(img_bytes), first;
    double sum = 0, best = 1e30;
    for (size_t i = 0; i < n; ++i) {
      f.read(reinterpret_cast<char*>(img.data()), std::streamsize(img_bytes));
      if (i == 0) first = img;
      net.run(img.data());
      sum += net.lastNpuUs();
      best = std::min(best, net.lastNpuUs());
      for (int o = 0; o < net.outputCount(); ++o) {
        const std::vector<uint8_t> raw = net.outputRaw(o);
        std::fwrite(raw.data(), 1, raw.size(), out);
      }
      if (i == 0 && separate) net.profileLayers(0);
      if (i == 0 && !dump.empty())
        for (int t = 0; t < net.tensorCount(); ++t) {
          const std::vector<uint8_t> raw = net.tensorRaw(t);
          std::FILE* d = std::fopen((dump + "/t" + std::to_string(t) + ".u8").c_str(), "wb");
          if (d) {
            std::fwrite(raw.data(), 1, raw.size(), d);
            std::fclose(d);
          }
        }
    }
    std::fclose(out);
    if (n) std::printf("npu per image: mean %.0f us, min %.0f us\n", sum / double(n), best);
    if (repeat > 0 && !first.empty()) {
      sum = 0;
      best = 1e30;
      double hw = 0;
      std::vector<double> times;
      for (int i = 0; i < repeat; ++i) {
        net.run(first.data());
        sum += net.lastNpuUs();
        hw += net.lastHwUs();
        best = std::min(best, net.lastNpuUs());
        times.push_back(net.lastNpuUs());
      }
      std::sort(times.begin(), times.end());
      std::printf("npu, first image %d more times: mean %.0f us, min %.0f us, median %.0f us, p90 %.0f us "
                  "(driver time mean %.0f us)\n",
                  repeat, sum / repeat, best, times[times.size() / 2], times[times.size() * 9 / 10], hw / repeat);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

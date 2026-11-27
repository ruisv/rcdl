// SPDX-License-Identifier: Apache-2.0
//
// Runs an image classifier compiled for the open NPU backend
// (scripts/npu_compile.py) on a file of RGB images, without librknnrt.
//
//   npu_classify model.rnpu images.u8 [--labels labels.txt] [--logits out.f32]
//                [--count N] [--core N] [--repeat N] [--profile N] [--profile-chain N] [--no-fuse]
//                [--no-pack]
//
// images.u8 holds RGB888 images at the model's input size, back to back.
// --labels gives the class index of each, one per line, for top-1 / top-5.
// --logits writes the dequantized outputs, float32, one row per image.
// --repeat N runs the first image N more times for the timing.
// --core 3 splits every layer across all three NPU cores. --profile N
// times every layer on its own, N runs each. --profile-chain N
// times what each layer adds to the chain (N runs of every prefix).
// --no-fuse keeps every max pool a layer of its own. --no-pack keeps the
// narrow layers plain (Conv2dDesc::pack_rows off).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "rcdl/npu/device.h"
#include "rcdl/npu/network.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s model.rnpu images.u8 [--labels F] [--logits F] [--count N] [--core N] "
                 "[--repeat N]\n",
                 argv[0]);
    return 2;
  }
  std::string labels_path, logits_path;
  int count = -1, core = 0, repeat = 0, profile = 0, profile_chain = 0;
  bool fuse = true, pack = true;
  for (int i = 3; i < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--no-fuse" || a == "--no-pack") {
      (a == "--no-fuse" ? fuse : pack) = false;
      --i;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "%s needs a value\n", a.c_str());
      return 2;
    }
    if (a == "--labels") labels_path = argv[i + 1];
    else if (a == "--logits") logits_path = argv[i + 1];
    else if (a == "--count") count = std::atoi(argv[i + 1]);
    else if (a == "--core") core = std::atoi(argv[i + 1]);
    else if (a == "--repeat") repeat = std::atoi(argv[i + 1]);
    else if (a == "--profile") profile = std::atoi(argv[i + 1]);
    else if (a == "--profile-chain") profile_chain = std::atoi(argv[i + 1]);
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  try {
    rcdl::npu::Device dev = rcdl::npu::Device::open();
    rcdl::npu::Network net(dev, argv[1], core, fuse, pack);
    const size_t img_bytes = size_t(net.inputHeight()) * net.inputWidth() * 3;
    std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", argv[2]);
      return 1;
    }
    const size_t total = size_t(f.tellg()) / img_bytes;
    f.seekg(0);
    const size_t n = count < 0 ? total : std::min(total, size_t(count));
    std::vector<int> labels;
    if (!labels_path.empty()) {
      std::ifstream lf(labels_path);
      for (int v; lf >> v;) labels.push_back(v);
    }
    std::FILE* lo = logits_path.empty() ? nullptr : std::fopen(logits_path.c_str(), "wb");
    std::printf("%s: %d layers, %d NPU tasks %s, input %dx%d, %zu images\n", argv[1],
                net.layerCount(), net.taskCount(),
                core == rcdl::npu::kAllCores ? "in one job of all three cores" : "in one submission",
                net.inputWidth(), net.inputHeight(), n);

    std::vector<uint8_t> img(img_bytes), first;
    size_t top1 = 0, top5 = 0;
    double npu_sum = 0, npu_min = 1e30;
    for (size_t i = 0; i < n; ++i) {
      f.read(reinterpret_cast<char*>(img.data()), std::streamsize(img_bytes));
      if (i == 0) first = img;
      net.run(img.data());
      npu_sum += net.lastNpuUs();
      npu_min = std::min(npu_min, net.lastNpuUs());
      const std::vector<float> out = net.output();
      if (lo) std::fwrite(out.data(), sizeof(float), out.size(), lo);
      if (i < labels.size()) {
        std::vector<int> idx(out.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return out[a] > out[b]; });
        top1 += idx[0] == labels[i];
        top5 += std::find(idx.begin(), idx.begin() + 5, labels[i]) != idx.begin() + 5;
      }
    }
    if (lo) std::fclose(lo);
    if (!labels.empty() && n > 0)
      std::printf("top-1 %.2f%%  top-5 %.2f%%  (%zu labelled)\n", 100.0 * double(top1) / double(n),
                  100.0 * double(top5) / double(n), n);
    if (n) std::printf("npu per image: mean %.0f us, min %.0f us\n", npu_sum / double(n), npu_min);
    if (repeat > 0 && !first.empty()) {
      double sum = 0, best = 1e30;
      for (int i = 0; i < repeat; ++i) {
        net.run(first.data());
        sum += net.lastNpuUs();
        best = std::min(best, net.lastNpuUs());
      }
      std::printf("npu, first image %d more times: mean %.0f us, min %.0f us\n", repeat, sum / repeat, best);
    }
    if (profile > 0) {
      const std::vector<double> us = net.profileLayers(profile);
      double total = 0;
      for (double v : us) total += std::max(v, 0.0);
      std::printf("per layer, each submitted alone (%d runs):\n", profile);
      for (int i = 0; i < net.layerCount(); ++i)
        std::printf("  %2d  %7.0f us  %5.1f%%  %s%s\n", i, us[size_t(i)], 100.0 * std::max(us[size_t(i)], 0.0) / total,
                    net.describeLayer(i).c_str(), us[size_t(i)] < 0 ? "  FAILED" : "");
      std::printf("  sum %.0f us\n", total);
    }
    if (profile_chain > 0) {
      const std::vector<double> us = net.profileChain(profile_chain);
      double total = 0;
      for (double v : us) total += v;
      std::printf("per layer, as part of the chain (driver time, median of %d runs per prefix):\n", profile_chain);
      for (int i = 0; i < net.layerCount(); ++i)
        std::printf("  %2d  %7.0f us  %5.1f%%  %s\n", i, us[size_t(i)], 100.0 * us[size_t(i)] / total,
                    net.describeLayer(i).c_str());
      std::printf("  sum %.0f us\n", total);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

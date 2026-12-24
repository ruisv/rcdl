// SPDX-License-Identifier: Apache-2.0
//
// Runs a model compiled by scripts/rnpu on the open NPU backend, inputs and
// outputs as .npy files (scripts/rnpu/check.py drives it against
// onnxruntime's outputs):
//
//   npu_run model.rnpu [--core N] [--repeat N] [--profile | --profile-all] [--no-fuse] [--no-pack] [--swap N] [--out PREFIX] in0.npy ...
//
// --core 3 runs on all three cores. --swap N changes the buffers of the first input N times
// (Model::swapInput), with a run before each; the one not used in the end holds zeros.
//
// writes PREFIX0.npy, PREFIX1.npy, ... (float32, the ONNX output shapes).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/model.h"

namespace {

struct Npy {
  std::string descr;
  std::vector<int64_t> shape;
  std::vector<char> data;
};

Npy readNpy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(path + ": not .npy");
  uint32_t hlen = 0;
  if (magic[6] == 1) {
    uint16_t h;
    f.read(reinterpret_cast<char*>(&h), 2);
    hlen = h;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string h(hlen, ' ');
  f.read(&h[0], hlen);
  Npy n;
  const size_t d = h.find("'descr':");
  const size_t q1 = h.find('\'', d + 8), q2 = h.find('\'', q1 + 1);
  n.descr = h.substr(q1 + 1, q2 - q1 - 1);
  if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error(path + ": fortran order");
  const size_t s = h.find('(', h.find("'shape':")), e = h.find(')', s);
  std::stringstream ss(h.substr(s + 1, e - s - 1));
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (tok.find_first_not_of(' ') != std::string::npos) n.shape.push_back(std::stoll(tok));
  n.data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return n;
}

void writeNpy(const std::string& path, const std::vector<int64_t>& shape, const float* data, size_t n) {
  std::string sh = "(";
  for (int64_t d : shape) sh += std::to_string(d) + ",";
  if (shape.size() > 1) sh.pop_back();
  sh += ")";
  std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': " + sh + ", }";
  while ((10 + h.size() + 1) % 64) h += ' ';
  h += '\n';
  std::ofstream f(path, std::ios::binary);
  f.write("\x93NUMPY\x01\x00", 8);
  const uint16_t hl = uint16_t(h.size());
  f.write(reinterpret_cast<const char*>(&hl), 2);
  f.write(h.data(), std::streamsize(h.size()));
  f.write(reinterpret_cast<const char*>(data), std::streamsize(n * sizeof(float)));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.rnpu [--core N] [--repeat N] [--profile] [--out PREFIX] in0.npy ...\n",
                 argv[0]);
    return 2;
  }
  int core = 0, repeat = 1, swaps = 0;
  bool profile = false, fuse = true, pack = true;
  int profile_top = 30, segment = -1;
  std::string prefix = "out";
  std::vector<std::string> inputs;
  for (int k = 2; k < argc; ++k) {
    const std::string a = argv[k];
    if (a == "--core" && k + 1 < argc) core = std::atoi(argv[++k]);
    else if (a == "--repeat" && k + 1 < argc) repeat = std::atoi(argv[++k]);
    else if (a == "--profile") profile = true;
    else if (a == "--profile-all") profile = true, profile_top = 1 << 20;
    else if (a == "--profile-segment" && k + 1 < argc) segment = std::atoi(argv[++k]);
    else if (a == "--no-fuse") fuse = false;
    else if (a == "--no-pack") pack = false;
    else if (a == "--swap" && k + 1 < argc) swaps = std::atoi(argv[++k]);
    else if (a == "--out" && k + 1 < argc) prefix = argv[++k];
    else inputs.push_back(a);
  }
  try {
    rcdl::npu::Device dev = rcdl::npu::Device::open();
    rcdl::npu::Model m(dev, argv[1], core == 3 ? rcdl::npu::kAllCores : core, fuse, pack);
    std::printf("%s; %.1f MB of NPU tensors, %.1f MB of CPU ones\n", m.summary().c_str(),
                double(m.npuBytes()) / 1048576.0, double(m.cpuArenaBytes()) / 1048576.0);
    if (int(inputs.size()) != m.inputCount()) {
      std::fprintf(stderr, "the model takes %d inputs, %zu given\n", m.inputCount(), inputs.size());
      return 2;
    }
    for (int i = 0; i < m.inputCount(); ++i) {
      Npy n = readNpy(inputs[size_t(i)]);
      const auto& info = m.inputInfo(i);
      if (n.shape != info.shape) {
        std::fprintf(stderr, "input %d (%s): shape differs from the model's\n", i, info.name.c_str());
        return 2;
      }
      const bool u8 = n.descr == "|u1" || n.descr == "u1";
      if (info.u8 != u8 || (!u8 && n.descr != "<f4")) {
        std::fprintf(stderr, "input %d (%s): expected %s, got %s\n", i, info.name.c_str(), info.u8 ? "uint8" : "float32",
                     n.descr.c_str());
        return 2;
      }
      const std::vector<decltype(n.data)::value_type> zeros(i == 0 && swaps > 0 ? n.data.size() : 0);
      for (int k = 0; i == 0 && k < swaps; ++k) {
        if (k < 2) m.setInput(i, (k + swaps) % 2 ? zeros.data() : n.data.data(), n.data.size());
        m.run();
        if (!m.swapInput(i)) {
          std::fprintf(stderr, "input 0 has no second buffer\n");
          return 2;
        }
      }
      if (i > 0 || swaps < 2) m.setInput(i, n.data.data(), n.data.size());
    }
    std::vector<double> t;
    for (int r = 0; r < std::max(1, repeat); ++r) {
      m.run();
      t.push_back(m.lastRunUs());
    }
    std::vector<double> s = t;
    std::sort(s.begin(), s.end());
    double mean = 0;
    for (double v : t) mean += v;
    mean /= double(t.size());
    std::printf("run: mean %.3f ms, min %.3f, median %.3f (npu %.3f ms of the last)\n", mean / 1e3, s.front() / 1e3,
                s[s.size() / 2] / 1e3, m.lastNpuUs() / 1e3);
    if (profile) std::printf("%s", m.profile(profile_top).c_str());
    if (segment >= 0) std::printf("%s", m.profileSegment(segment).c_str());
    for (int i = 0; i < m.outputCount(); ++i) {
      const auto& info = m.outputInfo(i);
      size_t n = 1;
      for (int64_t d : info.shape) n *= size_t(d);
      writeNpy(prefix + std::to_string(i) + ".npy", info.shape, m.outputData(i), n);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "npu_run: %s\n", e.what());
    return 1;
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Exercise the actual model loader and CPU kernels without opening a device.
// The graph must contain only host operations and layout conversions.
#include "rcdl/npu/model.h"
#include "cpu_ops.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace rcdl::npu {
namespace regs { [[noreturn]] void fieldOverflow(const char*, unsigned) { std::abort(); } }
Device Device::open(const std::string&, int) { return Device{}; }
Buffer::Buffer(const Device&, size_t size, uint32_t, uint32_t) : size_(size) {
  map_ = std::aligned_alloc(64, (size + 63) / 64 * 64);
  if (!map_) throw std::bad_alloc();
}
Buffer::Buffer(Buffer&& b) noexcept : size_(b.size_), map_(std::exchange(b.map_, nullptr)) {}
Buffer::~Buffer() { std::free(map_); }
int Buffer::exportFd() const { std::abort(); }
Buffer Buffer::small(const Device& dev, size_t size, uint32_t mask) { return Buffer(dev, size, kCacheable, mask); }
const char* last = nullptr;
size_t bytes = 0;
void Buffer::syncToDevice(size_t off, size_t len) const {
  if (off > size_ || (len != SIZE_MAX && len > size_ - off)) std::abort();
  last = static_cast<char*>(map_) + off;
  bytes = len == SIZE_MAX ? size_ - off : len;
}
void Buffer::syncFromDevice(size_t, size_t) const {}
int64_t Device::submit(const Buffer&, uint32_t, uint32_t, uint32_t) const { std::abort(); }
int64_t Device::submitAllCores(const Buffer&, const uint32_t*, const uint32_t*, bool, uint32_t) const { std::abort(); }
}  // namespace rcdl::npu

int main(int argc, char** argv) try {
  using namespace rcdl::npu;
  if (argc != 5) return 2;
  cpu::setThreads(std::stoi(argv[2]));
  Model model(Device::open(), argv[1]);
  size_t n = 1;
  for (auto d : model.inputInfo(0).shape) n *= size_t(d);
  std::vector<float> input(n);
  std::cin.read(reinterpret_cast<char*>(input.data()), std::streamsize(n * sizeof(float)));
  if (!std::cin) throw std::runtime_error("missing input");
  model.setInput(0, input.data(), n * sizeof(float));
  const int runs = std::stoi(argv[3]);
  for (int k = 0; k < runs; ++k) {
    model.run();
    if (runs > 2) std::cerr << model.lastRunUs() << '\n';
  }
  if (!last || !bytes) throw std::runtime_error("no upload");
  std::cout.write(last, std::streamsize(bytes));
  for (int k = 0; k < model.outputCount(); ++k) {
    auto v = model.output(k);
    std::cout.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
  }
  if (std::string(argv[4]) != "-") model.dumpTensors(argv[4]);
  std::cerr << model.profile();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

// SPDX-License-Identifier: Apache-2.0
//
// A convolution with an addend, its commands made once and its buffers changed after (src/npu/conv.cc,
// patchAddresses): the words that hold the addend's address move with it, and no other word changes.
// No device: the buffers are ordinary memory at made-up addresses.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"

static bool g_rk3576 = false;

namespace rcdl::npu {
namespace regs { [[noreturn]] void fieldOverflow(const char*, unsigned) { std::abort(); } }
Device Device::open(const std::string&, int) {
  Device d;
  d.rk3576_ = g_rk3576, d.cores_ = g_rk3576 ? 2 : 3;
  return d;
}
Buffer::Buffer(const Device&, size_t size, uint32_t, uint32_t) : size_(size) {
  static std::atomic<uint64_t> next{0x10000000};
  map_ = std::aligned_alloc(4096, (size + 4095) / 4096 * 4096);
  if (!map_) throw std::bad_alloc();
  dma_addr_ = next.fetch_add((size + 8191) / 4096 * 4096);
}
Buffer::Buffer(Buffer&& b) noexcept : size_(b.size_), map_(std::exchange(b.map_, nullptr)) { dma_addr_ = b.dma_addr_; }
Buffer::~Buffer() { std::free(map_); }
Buffer Buffer::small(const Device& dev, size_t size, uint32_t mask) { return Buffer(dev, size, kCacheable, mask); }
int Buffer::exportFd() const { std::abort(); }
void Buffer::syncToDevice(size_t, size_t) const {}
void Buffer::syncFromDevice(size_t, size_t) const {}
int64_t Device::submit(const Buffer&, uint32_t, uint32_t, uint32_t) const { std::abort(); }
int64_t Device::submitAllCores(const Buffer&, const uint32_t*, const uint32_t*, bool, uint32_t) const { std::abort(); }
}  // namespace rcdl::npu

int main() {
  using namespace rcdl::npu;
  int bad = 0;
  for (const bool rk3576 : {false, true})
    for (const bool fp16 : {true, false})
      for (const int hw : {8, 200}) {  // (one task, and several)
        g_rk3576 = rk3576;
        const Device dev = Device::open();
        Conv2dDesc d;
        d.in_h = d.in_w = hw, d.in_c = d.out_c = 64, d.kernel_h = d.kernel_w = 3;
        d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = 1;
        d.fp16 = fp16, d.add = true;
        d.input = d.weight = d.output = d.addend = {1.f, 0};
        const std::vector<uint8_t> w(size_t(64) * 64 * 9 * 2, 0);
        const std::vector<int32_t> b(64, 0);
        Conv2d c(dev, d, w.data(), b.data());
        const size_t bytes = size_t(hw) * size_t(hw) * 128 + 4096;
        const Buffer in(dev, bytes), out(dev, bytes), one(dev, bytes), two(dev, bytes);
        c.bindInput(&in), c.bindOutput(&out), c.bindAddend(&one);
        const std::vector<uint64_t> before = c.regcmdWords();
        c.bindAddend(&two);
        const std::vector<uint64_t> after = c.regcmdWords();
        int moved = 0;
        for (size_t k = 0; k < before.size(); ++k) {
          if (before[k] == after[k]) continue;
          const uint32_t from = uint32_t(before[k] >> 16), to = uint32_t(after[k] >> 16);
          const uint32_t a = uint32_t(one.dmaAddr());
          if (from >= a && from < a + bytes && to - uint32_t(two.dmaAddr()) == from - a) {
            ++moved;
            continue;
          }
          std::printf("rk35%s %s %d: register 0x%04x changed from 0x%x to 0x%x\n", rk3576 ? "76" : "88", fp16 ? "fp16" : "int8", hw,
                      unsigned(before[k] & 0xffff), from, to);
          ++bad;
        }
        if (moved < c.taskCount()) std::printf("rk35%s: %d words moved for %d tasks\n", rk3576 ? "76" : "88", moved, c.taskCount()), ++bad;
      }
  return bad != 0;
}

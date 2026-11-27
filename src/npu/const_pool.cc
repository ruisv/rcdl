// SPDX-License-Identifier: Apache-2.0
#include "const_pool.h"

#include <map>
#include <mutex>
#include <utility>

namespace rcdl::npu::detail {

namespace {

constexpr size_t kChunk = size_t(4) << 20, kOwn = size_t(1) << 20, kAlign = 256;

struct Current {
  std::weak_ptr<Buffer> chunk;
  size_t used = 0;
};

std::mutex g_mutex;
std::map<std::pair<const void*, uint32_t>, Current> g_current;  // (device, core mask) -> its open chunk

}  // namespace

ConstSlice constAlloc(const Device& dev, size_t bytes, uint32_t core_mask) {
  ConstSlice s;
  s.size_ = bytes;
  if (bytes > kOwn) {
    s.chunk_ = std::make_shared<Buffer>(dev, bytes, Buffer::kCacheable, core_mask);
    return s;
  }
  const size_t need = (bytes + kAlign - 1) / kAlign * kAlign;
  std::lock_guard<std::mutex> lock(g_mutex);
  Current& c = g_current[{dev.identity(), core_mask}];
  std::shared_ptr<Buffer> chunk = c.chunk.lock();
  if (!chunk || c.used + need > chunk->size()) {
    chunk = std::make_shared<Buffer>(dev, kChunk, Buffer::kCacheable, core_mask);
    c.chunk = chunk;
    c.used = 0;
  }
  s.chunk_ = chunk;
  s.off_ = c.used;
  c.used += need;
  return s;
}

}  // namespace rcdl::npu::detail

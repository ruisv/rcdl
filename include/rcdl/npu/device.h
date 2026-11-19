// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend, device layer: the NPU driven directly through the
// vendor rknpu DRM driver, without librknnrt. A Device is an open DRM node;
// a Buffer is NPU-visible memory with a CPU mapping; submit() runs a list of
// task descriptors (register-command programs) and blocks until it is done.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace rcdl::npu {

namespace detail {
struct Fd;
}

class Buffer;

class Device {
 public:
  /// Opens the NPU. `path` = a /dev/dri node; empty = find the node whose DRM
  /// driver is "rknpu" (render nodes first, then primary nodes).
  static Device open(const std::string& path = "");

  const std::string& path() const { return path_; }
  /// Driver version as MAJOR*10000 + MINOR*100 + PATCH (0.9.8 -> 908).
  uint32_t driverVersion() const { return drv_version_; }
  bool iommu() const { return iommu_; }

  /// Runs `task_count` descriptors from `tasks` (an array of abi::Task) on the
  /// core in `core_mask` (1, 2 or 4: one core). Blocks until the last task's
  /// interrupt. Every buffer the tasks touch must have been created with this
  /// core in its mask. Returns the hardware time the driver reports, in
  /// nanoseconds (0 when the driver does not report it).
  int64_t submit(const Buffer& tasks, uint32_t task_count, uint32_t core_mask = 1,
                 uint32_t timeout_ms = 2000) const;

  /// Raw driver action (abi::kAct*); returns the value the driver reported.
  uint32_t action(uint32_t act, uint32_t value = 0) const;

  int fd() const;

 private:
  Device() = default;
  std::shared_ptr<detail::Fd> fd_;
  std::string path_;
  uint32_t drv_version_ = 0;
  bool iommu_ = false;
  friend class Buffer;
};

/// NPU memory. Cacheable: call syncToDevice() after the CPU writes and
/// syncFromDevice() before the CPU reads what the NPU wrote. A buffer the NPU
/// will write must get one syncToDevice() before its first use: the driver
/// zeroes new memory through a cached mapping without cleaning it, and those
/// dirty lines can later land on top of the NPU's output.
class Buffer {
 public:
  enum Flags : uint32_t {
    kCacheable = 1u << 1,
    kKernelMapping = 1u << 3,  // required for task descriptor arrays
  };

  Buffer(const Device& dev, size_t size, uint32_t flags = kCacheable,
         uint32_t core_mask = 1);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept;
  Buffer& operator=(Buffer&& o) noexcept;

  void* data() const { return map_; }
  template <typename T>
  T* as() const { return static_cast<T*>(map_); }
  size_t size() const { return size_; }
  /// Address the NPU sees (IOVA when the IOMMU is on). Always < 4 GiB.
  uint32_t dmaAddr() const { return static_cast<uint32_t>(dma_addr_); }
  uint64_t objAddr() const { return obj_addr_; }

  void syncToDevice(size_t offset = 0, size_t len = SIZE_MAX) const;
  void syncFromDevice(size_t offset = 0, size_t len = SIZE_MAX) const;

 private:
  void sync(uint32_t dir, size_t offset, size_t len) const;
  void release() noexcept;

  std::shared_ptr<detail::Fd> fd_;
  uint32_t handle_ = 0;
  uint32_t flags_ = 0;
  uint64_t obj_addr_ = 0;
  uint64_t dma_addr_ = 0;
  size_t size_ = 0;
  void* map_ = nullptr;
};

}  // namespace rcdl::npu

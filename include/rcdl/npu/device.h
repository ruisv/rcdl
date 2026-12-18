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
  /// `domain`: the NPU address space (0..15) this handle's buffers live in
  /// and its jobs run in. The NPU addresses 4 GB at a time; the driver keeps
  /// several such spaces and switches to a job's before running it, so a
  /// program and every buffer it touches must come from one Device. A driver
  /// build that does not create address spaces on demand refuses a new one
  /// at the first allocation. Work in two address spaces takes turns: a call
  /// for one waits for the jobs running in the other (the driver gives up
  /// after six seconds), so keep each space's jobs short or on one thread.
  static Device open(const std::string& path = "", int domain = 0);
  int domain() const { return domain_; }

  const std::string& path() const { return path_; }
  /// Driver version as MAJOR*10000 + MINOR*100 + PATCH (0.9.8 -> 908).
  uint32_t driverVersion() const { return drv_version_; }
  bool iommu() const { return iommu_; }
  /// True when the NPU is an RK3576 (its compute-register map differs from the RK3588's).
  bool isRk3576() const { return rk3576_; }
  /// Compute cores this NPU has: 3 on an RK3588, 2 on an RK3576.
  int coreCount() const { return rk3576_ ? 2 : 3; }

  /// Runs `task_count` descriptors from `tasks` (an array of abi::Task) on the
  /// core in `core_mask` (one bit: 1, 2 or 4; RK3576 has cores 0 and 1).
  /// Blocks until the last task's interrupt. Every buffer the tasks touch must
  /// have been created with this core in its mask. Returns the hardware time
  /// the driver reports, in nanoseconds (0 when the driver does not report it).
  int64_t submit(const Buffer& tasks, uint32_t task_count, uint32_t core_mask = 1,
                 uint32_t timeout_ms = 2000) const;

  /// Runs descriptors [task_start, task_start + task_count) of `tasks` on one
  /// core: a closed chain inside a larger descriptor array.
  int64_t submitRange(const Buffer& tasks, uint32_t task_start, uint32_t task_count,
                      uint32_t core_mask = 1, uint32_t timeout_ms = 2000) const;

  /// One job on all cores (three on an RK3588, two on an RK3576): core c runs
  /// counts[c] descriptors from index starts[c] of `tasks`, each core's list
  /// a closed chain; every core needs at least one task. With `wait` false the call returns once the
  /// driver has queued the job. The driver starts a job of all three cores
  /// only when each of them has finished the job queued before it, so jobs
  /// queued back to back run one after another, layer after layer, with no
  /// return to the CPU in between; waiting on the last waits for all.
  /// Returns the driver's hardware time of a waited job, in nanoseconds.
  int64_t submitAllCores(const Buffer& tasks, const uint32_t starts[3], const uint32_t counts[3], bool wait,
                         uint32_t timeout_ms = 2000) const;

  /// Raw driver action (abi::kAct*); returns the value the driver reported.
  uint32_t action(uint32_t act, uint32_t value = 0) const;

  int fd() const;
  /// What tells this device's open driver handle apart (copies share it).
  const void* identity() const { return fd_.get(); }

 private:
  Device() = default;
  std::shared_ptr<detail::Fd> fd_;
  std::string path_;
  uint32_t drv_version_ = 0;
  bool iommu_ = false;
  bool rk3576_ = false;
  int domain_ = 0;
  friend class Buffer;
};

/// NPU memory. Cacheable: call syncToDevice() after the CPU writes and
/// syncFromDevice() before the CPU reads what the NPU wrote. A buffer the NPU
/// will write must get one syncToDevice() before its first use: the driver
/// zeroes new memory through a cached mapping without cleaning it, and those
/// dirty lines can later land on top of the NPU's output.
///
/// A Buffer can also wrap a dma-buf that another device or allocator owns
/// (import()), and any Buffer can be handed to another device as a dma-buf
/// (exportFd()): that is how a frame goes from a decoder or RGA to the NPU
/// without a copy.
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

  /// Makes a dma-buf (from V4L2, a DRM driver, udmabuf, a dma-heap...) usable
  /// by the NPU in place. The Buffer keeps its own reference to the dma-buf,
  /// maps it for the CPU through the dma-buf when the exporter allows that
  /// (data() is null otherwise), and syncs through DMA_BUF_IOCTL_SYNC, whole
  /// buffer only. Import a given dma-buf once per Device, and never one this
  /// Device exported: the driver hands out one handle per dma-buf, so the two
  /// Buffers would share it. Only into address space 0 (Device::open's
  /// `domain`): the driver maps an imported dma-buf where the NPU happens to
  /// be and accounts it to space 0. With Devices of other address spaces in
  /// the process, import while no other thread runs NPU work on them.
  ///
  /// Whether this works depends on the driver build. The vendor kernel's
  /// rknpu maps foreign pages through the NPU's IOMMU and imports a dma-heap
  /// buffer, scattered or contiguous, cached or not. A build that keeps a
  /// private IOMMU domain per core and does not map foreign pages into it
  /// accepts only a physically contiguous dma-buf, and refuses a scattered one
  /// with ERANGE: allocate on the NPU and exportFd() it to the producer instead.
  static Buffer import(const Device& dev, int dmabuf_fd);

  /// A buffer of at most 128 KB cut, at a page boundary, from a block that the
  /// device's small buffers share; a larger `size` gets a buffer of its own.
  /// For command lists and the like, which a model has hundreds of: the kernel
  /// keeps the addresses of freed ranges of up to 32 pages for reuse, and the
  /// rknpu driver does not release them when a large allocation finds no room
  /// between them, so hundreds of small buffers can leave other programs
  /// without an address range for a big one. It has no driver object of its
  /// own: it cannot be exported, nor hold task descriptors.
  static Buffer small(const Device& dev, size_t size, uint32_t core_mask = 1);

  /// A new dma-buf fd for this buffer (caller closes it), for another device
  /// to read or write it in place. Before a device first writes it, call
  /// syncToDevice() once (see the class comment). The rknpu driver's
  /// dma-bufs ignore DMA_BUF_IOCTL_SYNC: a CPU that writes through the
  /// exported fd's mapping must still call syncToDevice() on this Buffer.
  int exportFd() const;

  bool imported() const { return dmabuf_fd_ >= 0; }
  void* data() const { return map_; }
  template <typename T>
  T* as() const { return static_cast<T*>(map_); }
  size_t size() const { return size_; }
  uint32_t flags() const { return flags_; }
  /// The NPU address space it is mapped in (its Device's): a program and all
  /// the buffers it touches must share one.
  int domain() const { return domain_; }
  /// Address the NPU sees (IOVA when the IOMMU is on). Always < 4 GiB.
  uint32_t dmaAddr() const { return static_cast<uint32_t>(dma_addr_); }
  uint64_t objAddr() const { return obj_addr_; }

  void syncToDevice(size_t offset = 0, size_t len = SIZE_MAX) const;
  void syncFromDevice(size_t offset = 0, size_t len = SIZE_MAX) const;

 private:
  Buffer() = default;
  void sync(uint32_t dir, size_t offset, size_t len) const;
  void release() noexcept;

  std::shared_ptr<detail::Fd> fd_;
  uint32_t handle_ = 0;
  uint32_t flags_ = 0;
  uint64_t obj_addr_ = 0;
  uint64_t dma_addr_ = 0;
  size_t size_ = 0;
  void* map_ = nullptr;
  int dmabuf_fd_ = -1;  // imported: our reference to the dma-buf
  int domain_ = 0;
  size_t counted_ = 0;  // what it added to the process's count of NPU memory
  std::shared_ptr<Buffer> block_;  // small(): the block it is cut from, at base_
  size_t base_ = 0;
};

}  // namespace rcdl::npu

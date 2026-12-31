// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/device.h"

#include "../core/soc.h"

#include <fcntl.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

#include "rcdl/core/status.h"
#include "regs.h"
#include "rknpu_abi.h"

namespace rcdl::npu {

namespace detail {
struct Fd {
  int fd = -1;
  explicit Fd(int f) : fd(f) {}
  // The block small buffers are cut from, alive while any of them is.
  std::mutex small_mutex;
  std::weak_ptr<Buffer> small_block;
  size_t small_used = 0;
  int domain = 0;  // the NPU address space its Device works in
  ~Fd() {
    if (fd < 0) return;
    if (domain) {
      // Leave the NPU in address space 0, where a process that knows of no other expects it
      // (the driver keeps the last job's).
      abi::Action a{abi::kActSetIommuDomainId, 0};
      ::ioctl(fd, abi::kIoctlAction, &a);
    }
    ::close(fd);
  }
};
}  // namespace detail

namespace {

constexpr size_t kPage = 4096;
// The largest range, in pages, whose address the kernel keeps after it is
// freed (IOVA_RANGE_CACHE_MAX_SIZE: 2^5 pages).
constexpr size_t kKeptPages = 32;
constexpr size_t kSmallBlock = size_t(1) << 20;
// NPU memory this process holds (for the message when an allocation fails:
// the NPU addresses 4 GB at once).
std::atomic<size_t> g_npu_bytes{0}, g_npu_buffers{0};
size_t heldBytes(size_t size) { return std::max(size, (kKeptPages + 1) * kPage); }

[[noreturn]] void sysFail(const std::string& what) {
  const int e = errno;
  std::ostringstream os;
  os << "RCDL npu: " << what << ": " << std::strerror(e) << " (errno " << e << ")";
  throw Error(-e, os.str());
}

int xioctl(int fd, unsigned long req, void* arg) {
  int r;
  do {
    r = ::ioctl(fd, req, arg);
  } while (r < 0 && (errno == EINTR || errno == EAGAIN));
  return r;
}

std::string drmDriverName(int fd) {
  char name[64] = {};
  abi::DrmVersion v{};
  v.name = name;
  v.name_len = sizeof(name) - 1;
  if (xioctl(fd, abi::kDrmIoctlVersion, &v) < 0) return {};
  return std::string(name, std::min(v.name_len, sizeof(name) - 1));
}

}  // namespace

namespace regs {
void fieldOverflow(const char* field, uint32_t value) {
  std::ostringstream os;
  os << "RCDL npu: value " << value << " (0x" << std::hex << value
     << ") does not fit register field " << field;
  throw Error(-1, os.str());
}
}  // namespace regs

// ---------------------------------------------------------------- Device ----

namespace {

/// Does /dev/dri/`node` belong to the NPU, as far as sysfs says? For a node that may not be opened.
bool isNpuNode(const std::string& node) {
  std::ifstream f("/sys/class/drm/" + node.substr(node.rfind('/') + 1) + "/device/uevent");
  for (std::string line; std::getline(f, line);)
    if (::strcasecmp(line.c_str(), "DRIVER=rknpu") == 0) return true;
  return false;
}

}  // namespace

Device Device::open(const std::string& path, int domain) {
  if (domain < 0 || domain > 15) throw Error(-1, "RCDL npu: an address space is 0..15");
  // The register maps are the RK3588's and the RK3576's. On another chip every job
  // times out and the driver resets the NPU, so say what is wrong instead.
  const rcdl::detail::Soc chip = rcdl::detail::soc();
  if (chip == rcdl::detail::Soc::Rk356x || chip == rcdl::detail::Soc::Other)
    throw Error(-1, "RCDL npu: RCDL's own NPU stack (.rnpu models and LLMs) runs on the RK3588 and the RK3576 only, and this chip is \"" +
                        rcdl::detail::board().name + "\". Use an .rknn model compiled for this chip" +
                        (chip == rcdl::detail::Soc::Other ? ", or a later version of RCDL if one supports it." : "."));
  std::vector<std::string> candidates;
  if (!path.empty()) {
    candidates.push_back(path);
  } else {
    for (int i = 128; i < 192; ++i) candidates.push_back("/dev/dri/renderD" + std::to_string(i));
    for (int i = 0; i < 16; ++i) candidates.push_back("/dev/dri/card" + std::to_string(i));
  }
  std::string denied;  // the NPU's node, or, when no sysfs says which that is, the first one refused
  bool denied_npu = false;
  int denied_errno = 0;
  for (const auto& p : candidates) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
      const int e = errno;
      if ((e == EACCES || e == EPERM) && !denied_npu) {
        denied_npu = isNpuNode(p);
        if (denied_npu || denied.empty()) denied = p, denied_errno = e;
      }
      errno = e;
      if (!path.empty() && !denied.empty()) break;
      if (!path.empty()) sysFail("open " + p);
      continue;
    }
    if (drmDriverName(fd) != "rknpu") {
      ::close(fd);
      if (!path.empty()) throw Error(-1, "RCDL npu: " + p + " is not an rknpu DRM node");
      continue;
    }
    Device d;
    d.fd_ = std::make_shared<detail::Fd>(fd);
    d.path_ = p;
    try {
      d.drv_version_ = d.action(abi::kActGetDrvVersion);
      d.iommu_ = d.action(abi::kActGetIommuEn) != 0;
    } catch (const Error&) {
      if (!path.empty()) throw;
      continue;  // (a node that does not answer: the next candidate)
    }
    d.domain_ = domain;
    d.fd_->domain = domain;
    d.rk3576_ = chip == rcdl::detail::Soc::Rk3576;
    d.cores_ = rcdl::detail::boardNpuCores();
    return d;
  }
  if (!denied.empty())
    throw Error(-denied_errno,
                "RCDL npu: no permission to open " + denied + (denied_npu || !path.empty() ? ", the NPU" : "") + " (" +
                    std::strerror(denied_errno) +
                    "). The user must be in the group that owns it, `render` or `video` on most systems; a container "
                    "needs the device passed to it");
  throw Error(-1,
              "RCDL npu: no rknpu DRM node found under /dev/dri "
              "(is the rknpu kernel module loaded?)");
}

int Device::fd() const { return fd_ ? fd_->fd : -1; }

uint32_t Device::action(uint32_t act, uint32_t value) const {
  abi::Action a{act, value};
  if (xioctl(fd(), abi::kIoctlAction, &a) < 0) sysFail("rknpu action " + std::to_string(act));
  return a.value;
}

int64_t Device::submit(const Buffer& tasks, uint32_t task_count, uint32_t core_mask,
                       uint32_t timeout_ms) const {
  if (task_count == 0) throw Error(-1, "RCDL npu: submit with no tasks");
  int core = 0;
  while (core < coreCount() && core_mask != 1u << core) ++core;
  if (core == coreCount())
    throw Error(-1, "RCDL npu: submit runs on one core (a mask of 1 << 0 .. " + std::to_string(coreCount() - 1) + ")");
  if (tasks.size() < task_count * sizeof(abi::Task))
    throw Error(-1, "RCDL npu: task buffer smaller than task_count descriptors");
  if (!(tasks.flags() & Buffer::kKernelMapping))  // (the driver reads it through that mapping, unchecked)
    throw Error(-1, "RCDL npu: a task buffer needs Buffer::kKernelMapping");

  abi::Submit s{};
  // Without the driver's ping-pong mode, as the vendor runtime submits: the
  // command processor then fetches a task only once the one before it is
  // done. With it, the next task's register writes overlap the running
  // task. That is harmless for registers, which have two groups, but not
  // for a lookup-table load, which writes the table itself: it rewrote the
  // table under a layer still using it. Ping-pong saved no more than run-to-
  // run noise (median 0.3% on YOLOv8n, 0.7% on ResNet18, NPU at 1 GHz).
  s.flags = abi::kJobPc;
  s.timeout = timeout_ms;
  s.task_start = 0;
  s.task_number = task_count;
  s.task_obj_addr = tasks.objAddr();
  s.core_mask = core_mask;
  s.fence_fd = -1;
  s.iommu_domain_id = uint32_t(domain_);
  // One core runs everything: its slot is its own index.
  s.subcore_task[core] = {0, task_count};
  if (xioctl(fd(), abi::kIoctlSubmit, &s) < 0) {
    const int e = errno;
    std::ostringstream os;
    os << "RCDL npu: submit of " << task_count << " task(s) on core mask " << core_mask
       << " failed: " << std::strerror(e) << " (errno " << e << "), " << s.task_counter
       << " task(s) completed";
    throw Error(-e, os.str());
  }
  return s.hw_elapse_time;
}

int64_t Device::submitAllCores(const Buffer& tasks, const uint32_t starts[3], const uint32_t counts[3], bool wait,
                               uint32_t timeout_ms) const {
  const int ncores = coreCount();
  uint32_t total = 0;
  for (int c = 0; c < ncores; ++c) {
    if (counts[c] == 0) throw Error(-1, "RCDL npu: every core of an all-core job needs a task");
    if (tasks.size() < (size_t(starts[c]) + counts[c]) * sizeof(abi::Task))
      throw Error(-1, "RCDL npu: task buffer smaller than the descriptors a core runs");
    total += counts[c];
  }
  if (!(tasks.flags() & Buffer::kKernelMapping))
    throw Error(-1, "RCDL npu: a task buffer needs Buffer::kKernelMapping");
  abi::Submit s{};
  s.flags = abi::kJobPc | (wait ? 0u : abi::kJobNonBlock);  // no ping-pong: see submit()
  // When a job is queued, the driver soft-resets the NPU if a job running
  // on one of its cores is older than `timeout` -- compared in
  // microseconds although the field is milliseconds. A queued job's value
  // is that window: 60000 gives the jobs of one run 60 ms to be queued.
  s.timeout = wait ? timeout_ms : 60000;
  s.task_start = 0;
  s.task_number = total;
  s.task_obj_addr = tasks.objAddr();
  s.core_mask = (1u << ncores) - 1u;
  s.fence_fd = -1;
  s.iommu_domain_id = uint32_t(domain_);
  // With three cores (RK3588) the driver reads slots 2, 3 and 4; with two
  // (RK3576, RK3583) slots 0 and 1.
  for (int c = 0; c < ncores; ++c)
    s.subcore_task[(ncores == 3 ? 2 : 0) + c] = {starts[c], counts[c]};
  if (xioctl(fd(), abi::kIoctlSubmit, &s) < 0) {
    const int e = errno;
    std::ostringstream os;
    os << "RCDL npu: all-core submit of " << counts[0] << "+" << counts[1]
       << (ncores == 3 ? "+" + std::to_string(counts[2]) : std::string()) << " task(s) failed: "
       << std::strerror(e) << " (errno " << e << ")";
    throw Error(-e, os.str());
  }
  return wait ? s.hw_elapse_time : 0;
}

// ---------------------------------------------------------------- Buffer ----

Buffer::Buffer(const Device& dev, size_t size, uint32_t flags, uint32_t core_mask)
    : fd_(dev.fd_), flags_(flags) {
  if (size == 0) throw Error(-1, "RCDL npu: zero-sized buffer");
  abi::MemCreate c{};
  const size_t pages = (size + kPage - 1) / kPage;
  c.flags = flags | abi::kMemZeroing;
  if (dev.iommu()) c.flags |= abi::kMemNonContiguous | abi::kMemIommu;
  // Past the ranges the kernel keeps after they are freed: see small().
  c.size = std::max(pages, dev.iommu() ? kKeptPages + 1 : pages) * kPage;
  c.core_mask = core_mask;
  c.iommu_domain_id = dev.domain();
  if (xioctl(fd_->fd, abi::kIoctlMemCreate, &c) < 0)
    sysFail("allocate " + std::to_string(size) + " bytes of NPU memory (" +
            std::to_string(g_npu_bytes.load() >> 20) + " MB in " + std::to_string(g_npu_buffers.load()) +
            " buffers held already" +
            (dev.domain() ? "; address space " + std::to_string(dev.domain()) +
                                ": the NPU driver must create address spaces on demand (the board's own "
                                "driver does, and RCDL's driver module from 0.5.1 on)"
                          : std::string()) +
            ")");
  domain_ = dev.domain();
  counted_ = heldBytes(pages * kPage);
  g_npu_bytes += counted_;
  ++g_npu_buffers;
  handle_ = c.handle;
  obj_addr_ = c.obj_addr;
  dma_addr_ = c.dma_addr;
  size_ = pages * kPage;
  if (dma_addr_ > 0xffffffffull) {
    release();
    throw Error(-1, "RCDL npu: buffer landed above the NPU's 32-bit address space");
  }

  abi::MemMap m{};
  m.handle = handle_;
  if (xioctl(fd_->fd, abi::kIoctlMemMap, &m) < 0) {
    const int e = errno;
    release();
    errno = e;
    sysFail("map NPU buffer");
  }
  void* p = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_->fd,
                   static_cast<off_t>(m.offset));
  if (p == MAP_FAILED) {
    const int e = errno;
    release();
    errno = e;
    sysFail("mmap NPU buffer");
  }
  map_ = p;
}

Buffer Buffer::small(const Device& dev, size_t size, uint32_t core_mask) {
  if (!dev.iommu() || size == 0 || size > kKeptPages * kPage) return Buffer(dev, size, kCacheable, core_mask);
  const size_t bytes = (size + kPage - 1) / kPage * kPage;
  std::lock_guard<std::mutex> lock(dev.fd_->small_mutex);
  std::shared_ptr<Buffer> block = dev.fd_->small_block.lock();
  if (!block || dev.fd_->small_used + bytes > block->size()) {
    block = std::make_shared<Buffer>(dev, kSmallBlock, kCacheable, (1u << dev.coreCount()) - 1u);
    dev.fd_->small_block = block;
    dev.fd_->small_used = 0;
  }
  Buffer b;
  b.fd_ = dev.fd_;
  b.flags_ = kCacheable;
  b.domain_ = dev.domain();
  b.base_ = dev.fd_->small_used;
  b.dma_addr_ = block->dma_addr_ + b.base_;
  b.size_ = bytes;
  b.map_ = static_cast<uint8_t*>(block->map_) + b.base_;
  b.block_ = std::move(block);
  dev.fd_->small_used += bytes;
  return b;
}

Buffer Buffer::import(const Device& dev, int dmabuf_fd) {
  if (dmabuf_fd < 0) throw Error(-1, "RCDL npu: import of an invalid dma-buf fd");
  // The driver maps an imported dma-buf into whichever address space the NPU
  // is in at that moment, and unmaps it from space 0.
  if (dev.domain() != 0) throw Error(-1, "RCDL npu: a dma-buf is imported into address space 0 only");
  {
    // The NPU stays in the address space of the last job, this process's or one that has
    // ended: put it in 0 first (waits for jobs running in another; a driver without
    // address spaces refuses the action, and has only the one).
    abi::Action a{abi::kActSetIommuDomainId, 0};
    xioctl(dev.fd(), abi::kIoctlAction, &a);
  }
  Buffer b;
  b.fd_ = dev.fd_;
  b.flags_ = kCacheable;
  abi::DrmPrimeHandle ph{};
  ph.fd = dmabuf_fd;
  if (xioctl(b.fd_->fd, abi::kDrmIoctlPrimeFdToHandle, &ph) < 0) sysFail("import dma-buf into the NPU");
  b.handle_ = ph.handle;
  b.counted_ = kPage;  // (counted as a buffer; its pages are the exporter's)
  g_npu_bytes += b.counted_;
  ++g_npu_buffers;
  // MEM_CREATE on an existing handle only reports the object: its size and
  // the address the NPU's IOMMU mapped it at.
  abi::MemCreate c{};
  c.handle = ph.handle;
  if (xioctl(b.fd_->fd, abi::kIoctlMemCreate, &c) < 0) sysFail("query imported dma-buf");
  b.obj_addr_ = c.obj_addr;
  b.dma_addr_ = c.dma_addr;
  b.size_ = c.size;
  if (b.dma_addr_ > 0xffffffffull)
    throw Error(-1, "RCDL npu: imported dma-buf mapped above the NPU's 32-bit address space");
  b.dmabuf_fd_ = ::fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
  if (b.dmabuf_fd_ < 0) sysFail("dup dma-buf fd");
  // The dma-buf's own size (the GEM object is page-rounded).
  const off_t end = ::lseek(b.dmabuf_fd_, 0, SEEK_END);
  if (end > 0 && size_t(end) < b.size_) b.size_ = size_t(end);
  ::lseek(b.dmabuf_fd_, 0, SEEK_SET);
  void* p = ::mmap(nullptr, b.size_, PROT_READ | PROT_WRITE, MAP_SHARED, b.dmabuf_fd_, 0);
  if (p != MAP_FAILED) b.map_ = p;
  return b;
}

int Buffer::exportFd() const {
  if (!fd_ || !handle_) throw Error(-1, "RCDL npu: export of an empty buffer");
  abi::DrmPrimeHandle ph{};
  ph.handle = handle_;
  ph.flags = abi::kDrmCloexec | abi::kDrmRdwr;
  ph.fd = -1;
  if (xioctl(fd_->fd, abi::kDrmIoctlPrimeHandleToFd, &ph) < 0) sysFail("export NPU buffer as dma-buf");
  return ph.fd;
}

Buffer::~Buffer() { release(); }

Buffer::Buffer(Buffer&& o) noexcept { *this = std::move(o); }

Buffer& Buffer::operator=(Buffer&& o) noexcept {
  if (this != &o) {
    release();
    fd_ = std::move(o.fd_);
    handle_ = std::exchange(o.handle_, 0);
    flags_ = o.flags_;
    obj_addr_ = std::exchange(o.obj_addr_, 0);
    dma_addr_ = std::exchange(o.dma_addr_, 0);
    size_ = std::exchange(o.size_, 0);
    map_ = std::exchange(o.map_, nullptr);
    dmabuf_fd_ = std::exchange(o.dmabuf_fd_, -1);
    block_ = std::move(o.block_);
    base_ = std::exchange(o.base_, 0);
    domain_ = o.domain_;
    counted_ = std::exchange(o.counted_, 0);
  }
  return *this;
}

void Buffer::release() noexcept {
  if (map_ && !block_) ::munmap(map_, size_);
  map_ = nullptr;
  if (fd_ && handle_) {
    if (counted_) {
      g_npu_bytes -= counted_;
      --g_npu_buffers;
      counted_ = 0;
    }
    abi::MemDestroy d{};
    d.handle = handle_;
    d.obj_addr = obj_addr_;
    xioctl(fd_->fd, abi::kIoctlMemDestroy, &d);
  }
  handle_ = 0;
  if (dmabuf_fd_ >= 0) ::close(dmabuf_fd_);
  dmabuf_fd_ = -1;
  block_.reset();  // (the last one frees the block)
  fd_.reset();
}

void Buffer::sync(uint32_t dir, size_t offset, size_t len) const {
  if (dmabuf_fd_ >= 0) {
    // The exporter keeps the caches: end of CPU writes cleans them, start of
    // CPU reads invalidates them (the whole dma-buf either way).
    abi::DmaBufSync s{};
    s.flags = dir == abi::kSyncToDevice
                  ? (abi::kDmaBufSyncEnd | abi::kDmaBufSyncRead | abi::kDmaBufSyncWrite)
                  : (abi::kDmaBufSyncStart | abi::kDmaBufSyncRead | abi::kDmaBufSyncWrite);
    if (xioctl(dmabuf_fd_, abi::kDmaBufIoctlSync, &s) < 0) sysFail("sync imported dma-buf");
    return;
  }
  if (!(flags_ & kCacheable) || !fd_) return;
  if (offset >= size_) return;
  if (len > size_ - offset) len = size_ - offset;
  if (block_) return block_->sync(dir, base_ + offset, len);
  abi::MemSync s{};
  s.flags = dir;
  s.obj_addr = obj_addr_;
  s.offset = offset;
  s.size = len;
  if (xioctl(fd_->fd, abi::kIoctlMemSync, &s) < 0) sysFail("sync NPU buffer");
}

void Buffer::syncToDevice(size_t offset, size_t len) const {
  sync(abi::kSyncToDevice, offset, len);
}
void Buffer::syncFromDevice(size_t offset, size_t len) const {
  sync(abi::kSyncFromDevice, offset, len);
}

}  // namespace rcdl::npu

// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/device.h"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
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
  ~Fd() {
    if (fd >= 0) ::close(fd);
  }
};
}  // namespace detail

namespace {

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

Device Device::open(const std::string& path) {
  std::vector<std::string> candidates;
  if (!path.empty()) {
    candidates.push_back(path);
  } else {
    for (int i = 128; i < 192; ++i) candidates.push_back("/dev/dri/renderD" + std::to_string(i));
    for (int i = 0; i < 16; ++i) candidates.push_back("/dev/dri/card" + std::to_string(i));
  }
  for (const auto& p : candidates) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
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
    d.drv_version_ = d.action(abi::kActGetDrvVersion);
    d.iommu_ = d.action(abi::kActGetIommuEn) != 0;
    return d;
  }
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
  if (core_mask != 1 && core_mask != 2 && core_mask != 4)
    throw Error(-1, "RCDL npu: submit runs on one core (mask 1, 2 or 4)");
  if (tasks.size() < task_count * sizeof(abi::Task))
    throw Error(-1, "RCDL npu: task buffer smaller than task_count descriptors");

  abi::Submit s{};
  s.flags = abi::kJobPc | abi::kJobPingPong;
  s.timeout = timeout_ms;
  s.task_start = 0;
  s.task_number = task_count;
  s.task_obj_addr = tasks.objAddr();
  s.core_mask = core_mask;
  s.fence_fd = -1;
  // One core runs everything: its slot is its own index (0, 1 or 2).
  const int core = core_mask == 1 ? 0 : core_mask == 2 ? 1 : 2;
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

// ---------------------------------------------------------------- Buffer ----

Buffer::Buffer(const Device& dev, size_t size, uint32_t flags, uint32_t core_mask)
    : fd_(dev.fd_), flags_(flags) {
  if (size == 0) throw Error(-1, "RCDL npu: zero-sized buffer");
  abi::MemCreate c{};
  c.flags = flags | abi::kMemZeroing;
  if (dev.iommu()) c.flags |= abi::kMemNonContiguous | abi::kMemIommu;
  c.size = size;
  c.core_mask = core_mask;
  if (xioctl(fd_->fd, abi::kIoctlMemCreate, &c) < 0)
    sysFail("allocate " + std::to_string(size) + " bytes of NPU memory");
  handle_ = c.handle;
  obj_addr_ = c.obj_addr;
  dma_addr_ = c.dma_addr;
  size_ = c.size;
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
  }
  return *this;
}

void Buffer::release() noexcept {
  if (map_) ::munmap(map_, size_);
  map_ = nullptr;
  if (fd_ && handle_) {
    abi::MemDestroy d{};
    d.handle = handle_;
    d.obj_addr = obj_addr_;
    xioctl(fd_->fd, abi::kIoctlMemDestroy, &d);
  }
  handle_ = 0;
  fd_.reset();
}

void Buffer::sync(uint32_t dir, size_t offset, size_t len) const {
  if (!(flags_ & kCacheable) || !fd_) return;
  if (offset >= size_) return;
  if (len > size_ - offset) len = size_ - offset;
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

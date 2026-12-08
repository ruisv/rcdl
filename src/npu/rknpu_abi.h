// SPDX-License-Identifier: Apache-2.0
//
// Userspace ABI of the vendor RKNPU DRM driver (rknpu 0.9.x on RK3588), as
// RCDL uses it. Only the structures and request numbers are restated here;
// the layout is fixed by the driver and checked by the static_asserts below.
#pragma once

#include <sys/ioctl.h>

#include <cstddef>
#include <cstdint>

namespace rcdl::npu::abi {

// rknpu_mem_create.flags
enum : uint32_t {
  kMemNonContiguous = 1u << 0,
  kMemCacheable = 1u << 1,
  kMemWriteCombine = 1u << 2,
  kMemKernelMapping = 1u << 3,
  kMemIommu = 1u << 4,
  kMemZeroing = 1u << 5,
  kMemDma32 = 1u << 7,
};

// rknpu_mem_sync.flags
enum : uint32_t { kSyncToDevice = 1u << 0, kSyncFromDevice = 1u << 1 };

// rknpu_submit.flags
enum : uint32_t { kJobPc = 1u << 0, kJobNonBlock = 1u << 1, kJobPingPong = 1u << 2 };

// rknpu_action.flags
enum : uint32_t {
  kActGetHwVersion = 0,
  kActGetDrvVersion = 1,
  kActGetFreq = 2,
  kActReset = 6,
  kActGetIommuEn = 18,
  kActPowerOn = 20,
  kActPowerOff = 21,
  kActGetIommuDomainId = 24,
  kActSetIommuDomainId = 25,
};

struct MemCreate {
  uint32_t handle;
  uint32_t flags;
  uint64_t size;
  uint64_t obj_addr;
  uint64_t dma_addr;
  uint64_t sram_size;
  int32_t iommu_domain_id;
  uint32_t core_mask;
};

struct MemMap {
  uint32_t handle;
  uint32_t reserved;
  uint64_t offset;
};

struct MemDestroy {
  uint32_t handle;
  uint32_t reserved;
  uint64_t obj_addr;
};

struct MemSync {
  uint32_t flags;
  uint32_t reserved;
  uint64_t obj_addr;
  uint64_t offset;
  uint64_t size;
};

/// One hardware task: a register-command list the PC (program controller)
/// fetches and executes. The driver programs PC_DATA_ADDR / PC_DATA_AMOUNT /
/// INT_MASK from these fields; `regcfg_amount` counts the 64-bit command
/// words *excluding* the 4-word PC tail every list ends with.
struct Task {
  uint32_t flags;
  uint32_t op_idx;
  uint32_t enable_mask;
  uint32_t int_mask;
  uint32_t int_clear;
  uint32_t int_status;
  uint32_t regcfg_amount;
  uint32_t regcfg_offset;
  uint64_t regcmd_addr;
} __attribute__((packed));

struct SubcoreTask {
  uint32_t task_start;
  uint32_t task_number;
};

struct Submit {
  uint32_t flags;
  uint32_t timeout;  // ms
  uint32_t task_start;
  uint32_t task_number;
  uint32_t task_counter;
  int32_t priority;
  uint64_t task_obj_addr;
  uint32_t iommu_domain_id;
  uint32_t reserved;
  uint64_t task_base_addr;
  int64_t hw_elapse_time;
  uint32_t core_mask;
  int32_t fence_fd;
  SubcoreTask subcore_task[5];
};

struct Action {
  uint32_t flags;
  uint32_t value;
};

// struct drm_version, for identifying the driver behind a DRM node.
struct DrmVersion {
  int version_major;
  int version_minor;
  int version_patchlevel;
  size_t name_len;
  char* name;
  size_t date_len;
  char* date;
  size_t desc_len;
  char* desc;
};

// struct drm_prime_handle: dma-buf fd <-> GEM handle on this DRM file.
struct DrmPrimeHandle {
  uint32_t handle;
  uint32_t flags;  // DRM_CLOEXEC | DRM_RDWR for export
  int32_t fd;
};
constexpr uint32_t kDrmCloexec = 02000000;  // O_CLOEXEC
constexpr uint32_t kDrmRdwr = 02;           // O_RDWR

// struct dma_buf_sync (linux/dma-buf.h), restated so old sysroots build.
struct DmaBufSync {
  uint64_t flags;
};
enum : uint64_t {
  kDmaBufSyncRead = 1u << 0,
  kDmaBufSyncWrite = 2u << 0,
  kDmaBufSyncStart = 0u << 2,
  kDmaBufSyncEnd = 1u << 2,
};
constexpr unsigned long kDmaBufIoctlSync = _IOW('b', 0, DmaBufSync);

static_assert(sizeof(DrmPrimeHandle) == 12, "drm_prime_handle layout");
static_assert(sizeof(MemCreate) == 48, "rknpu_mem_create layout");
static_assert(sizeof(MemMap) == 16, "rknpu_mem_map layout");
static_assert(sizeof(MemDestroy) == 16, "rknpu_mem_destroy layout");
static_assert(sizeof(MemSync) == 32, "rknpu_mem_sync layout");
static_assert(sizeof(Task) == 40, "rknpu_task layout");
static_assert(sizeof(Submit) == 104, "rknpu_submit layout");
static_assert(sizeof(Action) == 8, "rknpu_action layout");

// DRM_IOWR(DRM_COMMAND_BASE + n, T): type 'd', driver commands start at 0x40.
constexpr unsigned long kDrmIoctlVersion = _IOWR('d', 0x00, DrmVersion);
constexpr unsigned long kDrmIoctlPrimeHandleToFd = _IOWR('d', 0x2d, DrmPrimeHandle);
constexpr unsigned long kDrmIoctlPrimeFdToHandle = _IOWR('d', 0x2e, DrmPrimeHandle);
constexpr unsigned long kIoctlAction = _IOWR('d', 0x40 + 0x00, Action);
constexpr unsigned long kIoctlSubmit = _IOWR('d', 0x40 + 0x01, Submit);
constexpr unsigned long kIoctlMemCreate = _IOWR('d', 0x40 + 0x02, MemCreate);
constexpr unsigned long kIoctlMemMap = _IOWR('d', 0x40 + 0x03, MemMap);
constexpr unsigned long kIoctlMemDestroy = _IOWR('d', 0x40 + 0x04, MemDestroy);
constexpr unsigned long kIoctlMemSync = _IOWR('d', 0x40 + 0x05, MemSync);

// PC interrupt bits (PC_INTERRUPT_MASK). The driver compares the status it
// sees with the task's int_mask, pairwise per block.
enum : uint32_t {
  kIntCnaFeature = 0x3u << 0,
  kIntCnaWeight = 0x3u << 2,
  kIntCnaCsc = 0x3u << 4,
  kIntCore = 0x3u << 6,
  kIntDpu = 0x3u << 8,
  kIntPpu = 0x3u << 10,
  kIntClearAll = 0x1ffff,
};

}  // namespace rcdl::npu::abi

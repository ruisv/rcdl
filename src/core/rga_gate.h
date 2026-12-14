// Freeing a dma-buf that RGA has mapped, without RGA then using its old address.
//
// The Rockchip IOMMU driver has a hole. Freeing a dma-buf removes its mapping, and
// the driver drops the translations the RGA cores' IOMMUs still cache for it, but
// only from an IOMMU whose runtime-PM usage count is not zero. After a job that count
// goes to zero at once, while the IOMMU is powered down by a kernel worker, usually
// within 20 us but milliseconds later when the worker's CPU is busy with interrupts.
// A buffer freed in between keeps its cached translations, and if the next job comes
// before the power-down, they are used: the next buffer gets the same I/O address, and
// RGA reads or writes the freed buffer's physical pages instead. Measured on RK3588S
// and RK3588 with a new destination for every job: 1 to 10 of 10,000 jobs left 64 KB
// blocks of the destination untouched, what they should have held having gone to pages
// the kernel had taken back.
//
// So a buffer is freed only while no RGA job of this process runs and the IOMMUs are
// powered down (their runtime_status in sysfs): the next job powers them up, which
// clears the cache.
#pragma once

#include <cstddef>

namespace rcdl::detail {

/// Held around every im2d call that submits a job.
class RgaJob {
 public:
  RgaJob();
  ~RgaJob();
  RgaJob(const RgaJob&) = delete;
  RgaJob& operator=(const RgaJob&) = delete;
};

/// Held while buffers RGA may have mapped are freed: waits for the jobs that are
/// running, keeps new ones out, and waits for the IOMMUs to power down. Free of charge
/// in a process that has run no RGA job. Nests; never take it inside an RgaJob.
class RgaPause {
 public:
  RgaPause() noexcept;
  ~RgaPause();
  RgaPause(const RgaPause&) = delete;
  RgaPause& operator=(const RgaPause&) = delete;

 private:
  bool held_ = false;
};

/// Close a dma-buf fd under an RgaPause, without waiting for the jobs in flight: while
/// there are any the fd is put aside, and closed with the others when the last of them
/// ends, or once 16 of them or 64 MB have gathered.
void closeDmaBuf(int fd, std::size_t bytes) noexcept;

}  // namespace rcdl::detail

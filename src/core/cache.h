#pragma once
// Writing the CPU's cache out by address, for buffers whose fd knows no synchronisation.
#include <cstddef>
#include <cstdint>

namespace rcdl::detail {

/// What the CPU has written to `rows` rows of `row` bytes, `stride` apart, goes to memory, where hardware
/// reads and writes. A clean by whole cache lines: it never drops anything, so the neighbours at the edges
/// lose nothing, and the lines stay in the cache. arm64 Linux allows it to every program, in containers
/// too; on cores where it traps the instruction because of an erratum, the kernel carries it out instead.
/// The memory must be mapped.
inline void writeOutCache(const void* p, std::size_t row, std::size_t rows, std::size_t stride) noexcept {
#if defined(__aarch64__)
  if (p == nullptr || row == 0) return;
  std::uint64_t ctr;
  asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
  const std::uintptr_t line = std::uintptr_t(4) << ((ctr >> 16) & 15);  // DminLine: the smallest data cache line
  for (std::size_t y = 0; y < rows; ++y) {
    const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(p) + y * stride;
    for (std::uintptr_t a = at & ~(line - 1); a < at + row; a += line) asm volatile("dc cvac, %0" : : "r"(a) : "memory");
  }
  asm volatile("dsb sy" : : : "memory");  // done before any device is told to start
#else
  (void)p, (void)row, (void)rows, (void)stride;
#endif
}

}  // namespace rcdl::detail

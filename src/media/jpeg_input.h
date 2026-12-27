// What the VPU's JPEG encoding unit can read. Internal.
//
// MPP does not refuse the other formats: it logs a line, codes the bytes as YUV420P and reports success.
#pragma once

#include <cstddef>

#include "../core/soc.h"
#include "rcdl/preproc/image.h"

namespace rcdl::detail {

/// The format a picture in `f` goes to the unit in: `f` itself where the unit reads it, else NV12.
/// Of RCDL's eight formats the RK3588's unit (the RK356x has the same) reads NV12, YUV420P, RGBA8888
/// and BGRA8888. On RK3576 use NV12, NV21 or YUV420P. Direct GRAY8 input there can time out
/// and reset the JPEG encoder even though MPP lists it as supported.
inline PixelFormat jpegUnitFormat(Soc soc, PixelFormat f) noexcept {
  switch (f) {
    case PixelFormat::RGB888:
    case PixelFormat::BGR888:
      return PixelFormat::NV12;
    case PixelFormat::RGBA8888:
    case PixelFormat::BGRA8888:
      // If chip identification is unavailable, use the common input format.
      return soc == Soc::Rk3588 || soc == Soc::Rk356x ? f : PixelFormat::NV12;
    case PixelFormat::GRAY8:
      return PixelFormat::NV12;
    case PixelFormat::NV21:
      return soc == Soc::Rk3576 ? f : PixelFormat::NV12;
    default:
      return f;
  }
}

/// Whether the unit can read rows this far apart in `f`, a format it reads. The RK3588's counts in 8
/// pixels, which are 32 bytes in RGBA: MPP rounds another stride, and every row is then shifted a bit more.
inline bool jpegUnitStride(Soc soc, PixelFormat f, std::size_t row_bytes) noexcept {
  const bool rgba = f == PixelFormat::RGBA8888 || f == PixelFormat::BGRA8888;
  return !rgba || soc == Soc::Rk3576 || row_bytes % 32 == 0;
}

}  // namespace rcdl::detail

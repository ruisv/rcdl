#include "rcdl/backend/output_reader.h"

#include <cmath>
#include <cstring>

#include "rcdl/backend/engine.h"
#include "rcdl/core/status.h"

namespace rcdl {

const char* tensorFormatName(TensorFormat fmt) noexcept {
  switch (fmt) {
    case TensorFormat::NCHW: return "NCHW";
    case TensorFormat::NHWC: return "NHWC";
    case TensorFormat::NC1HWC2: return "NC1HWC2";
    default: return "UNDEFINED";
  }
}

std::size_t elementSize(TensorType type) noexcept {
  switch (type) {
    case TensorType::Float32: return 4;
    case TensorType::Float16: return 2;
    case TensorType::Int8: return 1;
    case TensorType::Uint8: return 1;
    case TensorType::Int16: return 2;
    case TensorType::Uint16: return 2;
    case TensorType::Int32: return 4;
    case TensorType::Uint32: return 4;
    case TensorType::Int64: return 8;
    case TensorType::Bool: return 1;
    case TensorType::BFloat16: return 2;
    case TensorType::Int4: return 1;  // packed; treated as one byte per element upper bound
    default: return 0;
  }
}

const char* dtypeName(TensorType type) noexcept {
  switch (type) {
    case TensorType::Float32: return "f32";
    case TensorType::Float16: return "f16";
    case TensorType::Int8: return "i8";
    case TensorType::Uint8: return "u8";
    case TensorType::Int16: return "i16";
    case TensorType::Uint16: return "u16";
    case TensorType::Int32: return "i32";
    case TensorType::Uint32: return "u32";
    case TensorType::Int64: return "i64";
    case TensorType::Bool: return "bool";
    case TensorType::BFloat16: return "bf16";
    case TensorType::Int4: return "i4";
    default: return "?";
  }
}

std::uint16_t floatToHalf(float f) noexcept {
  // Round-to-nearest-even, with the subnormal and overflow cases the flow
  // tensors actually reach; this is the inverse of halfToFloat().
  std::uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = x & 0x7FFFFFu;

  if (((x >> 23) & 0xFFu) == 0xFFu) {  // inf / nan
    return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  }
  if (exp >= 0x1F) return static_cast<std::uint16_t>(sign | 0x7C00u);  // overflow -> inf
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);            // underflow -> 0
    mant |= 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
    const std::uint32_t sub = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1);
    const std::uint32_t half = 1u << (shift - 1);
    return static_cast<std::uint16_t>(
        sign | (sub + ((rem > half || (rem == half && (sub & 1))) ? 1 : 0)));
  }
  const std::uint32_t out = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
  const std::uint32_t rem = mant & 0x1FFFu;
  return static_cast<std::uint16_t>(
      sign | (out + ((rem > 0x1000u || (rem == 0x1000u && (out & 1))) ? 1 : 0)));
}

float halfToFloat(std::uint16_t h) noexcept {
  // IEEE 754 binary16 -> binary32, handling subnormals / inf / nan.
  std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t mant = h & 0x3FFu;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // subnormal: normalise
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3FFu;
      bits = sign | ((127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

void dequantizeToFloat(const TensorInfo& attr, const void* src, float* dst,
                       std::size_t n) {
  const bool affine = attr.qnt_type == QuantType::Affine;
  const bool dfp = attr.qnt_type == QuantType::Dfp;
  const float scale = affine ? attr.scale : (dfp ? std::ldexp(1.0f, -attr.fl) : 1.0f);
  const float zp = affine ? static_cast<float>(attr.zp) : 0.0f;
  switch (attr.type) {
    case TensorType::Float32:
      std::memcpy(dst, src, n * sizeof(float));
      return;
    case TensorType::Float16: {
      const auto* p = static_cast<const std::uint16_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = halfToFloat(p[k]);
      return;
    }
    case TensorType::Int8: {
      const auto* p = static_cast<const std::int8_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Uint8: {
      const auto* p = static_cast<const std::uint8_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Int16: {
      const auto* p = static_cast<const std::int16_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Uint16: {
      const auto* p = static_cast<const std::uint16_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Int32: {
      const auto* p = static_cast<const std::int32_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Uint32: {
      const auto* p = static_cast<const std::uint32_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = (static_cast<float>(p[k]) - zp) * scale;
      return;
    }
    case TensorType::Int64: {
      const auto* p = static_cast<const std::int64_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = static_cast<float>(p[k]);
      return;
    }
    case TensorType::Bool: {
      const auto* p = static_cast<const std::uint8_t*>(src);
      for (std::size_t k = 0; k < n; ++k) dst[k] = p[k] ? 1.0f : 0.0f;
      return;
    }
    default:
      throw Error(-1, std::string("RCDL: dequantizeToFloat: unsupported tensor type ") +
                          dtypeName(attr.type));
  }
}

namespace {

// Width (innermost spatial dim) of a tensor in its own layout — the axis
// w_stride pads. Mirrors the helper Engine uses when it de-pads a row, so the
// "are the rows packed?" test below agrees with the gather that would run.
int widthOf(const TensorInfo& a) noexcept {
  if (a.n_dims == 4) {
    if (a.fmt == TensorFormat::NHWC) return static_cast<int>(a.dims[2]);
    return static_cast<int>(a.dims[3]);  // NCHW and friends
  }
  return a.n_dims > 0 ? static_cast<int>(a.dims[a.n_dims - 1]) : 1;
}

}  // namespace

const float* outputAsFloat(const Engine& engine, int out_idx, std::vector<float>& scratch,
                           std::vector<int>& shape) {
  shape = engine.outputShape(out_idx);  // range-checks out_idx (throws rcdl::Error)
  const TensorInfo& attr = engine.outputAttr(out_idx);

  // FAST PATH: the runtime already wrote logical row-major float32 with no row
  // padding, so the decoder can read the device buffer in place. A 640x640
  // YOLO head is ~10^5-10^6 elements per frame; skipping the gather here is the
  // difference between ~10 ms and ~1 ms of post-processing.
  const bool packed_rows =
      attr.w_stride == 0 || static_cast<int>(attr.w_stride) == widthOf(attr);
  if (attr.type == TensorType::Float32 && packed_rows) {
    return static_cast<const float*>(engine.outputData(out_idx));
  }

  // SLOW PATH: int8-affine / fp16 / stride-padded. Engine::outputAsFloat already
  // de-pads rows and dequantizes, so this only owns the destination storage.
  scratch.resize(attr.n_elems);
  engine.outputAsFloat(out_idx, scratch.data(), scratch.size());
  return scratch.data();
}

QuantParams quantParams(const TensorInfo& attr) noexcept {
  QuantParams q;
  // Only the affine-asymmetric int8/uint8 case gives a decoder a usable
  // (scale, zero_point) to threshold in the quantized domain; DFP and float
  // encodings report is_affine = false so callers fall back to dequantizing.
  q.is_affine = attr.qnt_type == QuantType::Affine &&
                (attr.type == TensorType::Int8 || attr.type == TensorType::Uint8);
  q.scale = attr.scale;
  q.zero_point = attr.zp;
  return q;
}

}  // namespace rcdl

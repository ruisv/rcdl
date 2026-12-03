#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rcdl {

/// Element type of a model tensor. The values are librknnrt's
/// (rknn_tensor_type), so a number from either runtime means the same type.
enum class TensorType : int {
  Float32 = 0,
  Float16 = 1,
  Int8 = 2,
  Uint8 = 3,
  Int16 = 4,
  Uint16 = 5,
  Int32 = 6,
  Uint32 = 7,
  Int64 = 8,
  Bool = 9,
  Int4 = 10,
  BFloat16 = 11,
};

/// Memory layout of a model tensor (librknnrt's rknn_tensor_format values).
enum class TensorFormat : int {
  NCHW = 0,
  NHWC = 1,
  NC1HWC2 = 2,  ///< librknnrt's native layout (channels in blocks)
  Undefined = 3,
};

/// How a tensor's values are quantized (librknnrt's rknn_tensor_qnt_type values).
enum class QuantType : int {
  None = 0,
  Dfp = 1,     ///< dynamic fixed point: q / 2^fl
  Affine = 2,  ///< affine asymmetric: (q - zp) * scale
};

constexpr int kMaxTensorDims = 16;

/// What a model says about one of its inputs or outputs: the same fields as
/// librknnrt's rknn_tensor_attr, so code written against that reads the same,
/// whichever runtime runs the model (an .rknn through librknnrt, an .rnpu on
/// the open backend).
struct TensorInfo {
  std::uint32_t index = 0;
  std::string name;
  std::uint32_t n_dims = 0;
  std::uint32_t dims[kMaxTensorDims] = {};  ///< in `fmt`'s order
  std::uint32_t n_elems = 0;
  std::uint32_t size = 0;              ///< bytes, packed
  std::uint32_t size_with_stride = 0;  ///< bytes, with each row padded to w_stride
  std::uint32_t w_stride = 0;          ///< elements per row in the device buffer (0: unpadded)
  std::uint32_t h_stride = 0;
  TensorFormat fmt = TensorFormat::Undefined;
  TensorType type = TensorType::Float32;
  QuantType qnt_type = QuantType::None;
  std::int8_t fl = 0;      ///< Dfp: fractional bits
  std::int32_t zp = 0;     ///< Affine: zero point
  float scale = 1.0f;      ///< Affine: scale

  /// dims[0 .. n_dims).
  std::vector<int> shape() const { return std::vector<int>(dims, dims + n_dims); }
};

/// "NCHW", "NHWC", "NC1HWC2" or "UNDEFINED".
const char* tensorFormatName(TensorFormat fmt) noexcept;

}  // namespace rcdl

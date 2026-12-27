// SPDX-License-Identifier: Apache-2.0
//
// Encoded images in, RGB888 pixels out, and Pillow's bicubic resize: the
// image side shared by rcdl-cli's --image and the StartLux-Decision models'
// base64 request images.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rcdl::llm {

/// An 8-bit RGB image, H x W x 3, row-major.
struct RgbImage {
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgb;
};

/// Decodes a complete encoded image into RGB888: JPEG (a build with MPP; the
/// VPU decodes baseline only), PNG (non-interlaced: 8-bit RGB / gray+alpha /
/// RGBA, and 1, 2, 4 or 8-bit gray or palette; a build with zlib), or PPM P6.
/// Alpha is dropped. Throws rcdl::Error with a reason for an unreadable image
/// and for one past 64 megapixels or 32768 pixels a side.
RgbImage decodeImage(const std::uint8_t* data, std::size_t size);

/// Reads `path` and decodes it with decodeImage().
RgbImage loadImage(const std::string& path);

/// Pillow's Image.BICUBIC, the same pixels (a = -0.5, support 2.0, antialiased when downscaling,
/// fixed point 22 bits): the resize Hugging Face's processor applies.
RgbImage resizeBicubic(const RgbImage& src, int out_h, int out_w);

/// A base64 string or a data URI ("data:image/png;base64,...") -> the encoded
/// image bytes, as StartLux-Decision's /v1/systemone "images" takes them.
/// Strict like Python's base64.b64decode(validate=True): only the alphabet
/// and the trailing padding; ASCII whitespace in the payload is ignored.
/// Throws rcdl::Error on anything else.
std::vector<std::uint8_t> decodeBase64(const std::string& text);

}  // namespace rcdl::llm

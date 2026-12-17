// SPDX-License-Identifier: Apache-2.0
//
// CPU kernels for vision encoders that run on the NPU in pieces (rcdl.llm.vision): the steps a
// compiled piece cannot take because they depend on the image's patch grid.
#pragma once

namespace rcdl::llm {

/// LFM3-VL's gated depthwise convolution, between two of its encoder's NPU pieces:
/// z = c * conv(bx), with conv a 3 x 3 depthwise convolution (zero padding, no bias) over an
/// image's gh x gw patch grid. A row is a patch, in merge-block order (the grid's 2 x 2 blocks
/// row by row, each block's four patches row by row), its channels contiguous: bx, c and z are
/// [gh * gw][channels]; taps is [9][channels], the kernel row by row. gh and gw are even. Runs on
/// the fast cores.
void visionGatedConv(const float* bx, const float* c, const float* taps, int gh, int gw, int channels,
                     float* z);

}  // namespace rcdl::llm

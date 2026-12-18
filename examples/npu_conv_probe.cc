// SPDX-License-Identifier: Apache-2.0
//
// Open-NPU convolution probe: runs quantized convolutions on the NPU through
// rcdl::npu (no librknnrt) and compares every output value with CPU
// references. Exit status 0 = every case matched.
//
//   npu_conv_probe [--device /dev/dri/renderDN] [--core 0|1|2|3] [--iters N]
//                  [--case NAME] [--dump-regcmd] [--heap NAME|none]
//
// References, per output value:
//   hw-floor  the programmed requantization, product shifted down (floor)
//   hw-round  the same with round-half-up
//   float     round(acc * in_scale * w_scale / out_scale) + zero point
// A case passes when the NPU equals one of the two hw references everywhere,
// is within 1 of the float reference, and gives the same bytes twice.
//
// Image-input cases ("rgb...") hand the NPU raw 8-bit pixels and let its input
// converter normalise them; their hw references apply the programmed pixel
// conversion with a floor or a round-half-up shift, and the float reference
// (normalised in floating point) may be 2 away. "...dmabuf" cases put the
// image in memory another allocator made, import it and run on it in place:
// a dma-heap buffer (--heap, default "system", the heap RGA and the decoders
// write into on a vendor kernel), else a udmabuf. A driver that refuses the
// import gets the reverse direction: the NPU allocates and exports the frame.
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/device.h"

using rcdl::npu::Conv2d;
using rcdl::npu::Conv2dDesc;
using rcdl::npu::Device;

namespace {

struct Case {
  const char* name;
  int h, w, c, oc, k, stride, pad;
  bool depthwise;
  int izp, wzp, ozp;
  bool identity = false;  // w = I (1x1), bias 0, scales 1: output == input
  int pix = 0;             // image input with this many bytes per pixel (3, 4)
  int pix_stride = 0;      // pixels per image row in memory; 0 = w
  int norm = 0;            // image normalisation: 0 = x / 255, 1 = ImageNet mean/std
  bool dmabuf = false;     // the image lives in an imported foreign dma-buf
  int perch = 0;           // per-channel weights: 1 = scales, 2 = scales and zero points
  bool relu = false;       // fused ReLU
  int add = 0;             // fused addend with this zero point + 1 (0 = none)
  int act = 0;             // lookup-table activation (rcdl::npu::Activation): 2 sigmoid, 3 SiLU, 4.. the others
  int big = 1;             // weight scales times this (activations past the table)
  int kh = 0;              // kernel height when not k (k is the width)
  int sy = 0;              // vertical stride when not stride
  int deconv = 0;          // a transposed convolution of this stride (k must equal it)
  int prelu = 0;           // a PReLU, one slope per output channel (Conv2dDesc::prelu)
  int regions = 0;         // an average pool's factors per output row / column (Conv2dDesc::row_scale)
  int post = 0;            // act(x) * 0.678 - 0.229 in the output converter (Conv2dDesc::post_mul, post_add)
};

// Transposed convolutions (ConvTranspose, kernel == stride): the YOLO
// segmentation proto (64 -> 64, 2x2 over 80x80), DB heads, depth heads.
std::vector<Case> deconvCases() {
  std::vector<Case> v;
  auto add = [&](const char* name, int h, int w, int c, int oc, int k, bool relu = false, int kh = 0) {
    Case cs{name, h, w, c, oc, k, 1, 0, false, 110, 125, 100};
    cs.deconv = k;
    cs.relu = relu;
    if (kh) {  // one axis: 1 x k along the row (kh 1), or kh x 1 down the columns (k 1)
      cs.kh = kh;
      cs.sy = kh;
    }
    v.push_back(cs);
  };
  add("deconv2_proto", 80, 80, 64, 64, 2);
  add("deconv2_small", 12, 20, 32, 48, 2, true);
  add("deconv2_oc24", 40, 40, 96, 24, 2);
  add("deconv4_c64", 22, 22, 64, 48, 4);
  add("deconv4_48_3", 128, 128, 48, 3, 4);  // (a pixel shuffle's shape)
  add("deconv4_48_3_small", 16, 16, 48, 3, 4);
  add("deconv4_48_8", 16, 16, 48, 8, 4);
  add("deconv4_48_16", 16, 16, 48, 16, 4);
  add("deconv4_48_24", 16, 16, 48, 24, 4);
  add("deconv2_48_1", 16, 16, 48, 1, 2);  // (a DB head's last)
  add("deconv2_48_3", 16, 16, 48, 3, 2);
  add("deconv2_48_4", 16, 16, 48, 4, 2);
  add("deconv2_48_6", 16, 16, 48, 6, 2);
  add("deconv2_48_7", 16, 16, 48, 7, 2);
  add("deconv2_48_12", 16, 16, 48, 12, 2);
  add("deconv2_48_20", 16, 16, 48, 20, 2);
  // a pixel shuffle in two: along the row, then down the columns
  add("deconv1x4_48_12", 16, 32, 48, 12, 4, false, 1);
  add("deconv4x1_12_3", 16, 64, 12, 3, 1, false, 4);
  add("deconv2_tall", 160, 40, 32, 32, 2);
  return v;
}

// One token through a language model's linear layers (its decode step): a
// 1x1 input, K -> N, symmetric per-channel weights and a symmetric input.
std::vector<Case> tokenCases() {
  static std::deque<std::string> names;  // (the cases point into it)
  std::vector<std::pair<int, int>> kn;
  for (int k : {1024, 2048, 3584})
    for (int n : {16, 1024, 3584, 8192}) kn.push_back({k, n});
  kn.push_back({1024, 8224});  // (GDN's in_proj, merged)
  kn.push_back({1024, 7168});  // (MLP gate | up)
  kn.push_back({1024, 8191});  // (a block of the vocabulary head)
  std::vector<Case> v;
  for (auto [k, n] : kn) {
    names.push_back("m1_" + std::to_string(k) + "_" + std::to_string(n));
    Case cs{names.back().c_str(), 1, 1, k, n, 1, 1, 0, false, 128, 128, 128};
    cs.perch = 1;
    v.push_back(cs);
  }
  return v;
}

const Case kCases[] = {
    {"identity_1x1", 8, 8, 16, 32, 1, 1, 0, false, 128, 128, 128, true},
    {"3x3_s1_sym", 32, 32, 16, 32, 3, 1, 1, false, 128, 128, 128},
    {"3x3_s1_asym", 32, 32, 16, 32, 3, 1, 1, false, 100, 140, 90},
    {"nonsquare", 24, 40, 32, 64, 3, 1, 1, false, 110, 120, 70},
    {"3x3_s2", 64, 64, 16, 32, 3, 2, 1, false, 100, 140, 90},
    {"1x1", 40, 40, 64, 64, 1, 1, 0, false, 120, 130, 100},
    {"odd_channels", 20, 20, 48, 40, 3, 1, 1, false, 90, 125, 110},
    {"ic48", 20, 20, 48, 32, 3, 1, 1, false, 90, 125, 110},
    {"oc40", 20, 20, 32, 40, 3, 1, 1, false, 90, 125, 110},
    {"oc48", 20, 20, 32, 48, 3, 1, 1, false, 90, 125, 110},
    {"oc24", 20, 20, 32, 24, 3, 1, 1, false, 90, 125, 110},
    {"ic80", 20, 20, 80, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic96", 20, 20, 96, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic112", 20, 20, 112, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic176", 20, 20, 176, 32, 3, 1, 1, false, 90, 125, 110},
    {"ic24_1x1", 40, 40, 24, 32, 1, 1, 0, false, 90, 125, 110},
    {"ic48_1x1", 40, 40, 48, 32, 1, 1, 0, false, 90, 125, 110},
    {"rgb_stem", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 60},
    {"depthwise", 32, 32, 32, 32, 3, 1, 1, true, 100, 140, 90},
    // Depthwise kernels taller than the input (a text-line classifier's
    // 5x5 on 3 rows; the padding supplies the rest).
    {"dw5_short_48", 3, 96, 48, 48, 5, 1, 2, true, 100, 140, 90},
    {"dw5_short_88", 3, 96, 88, 88, 5, 1, 2, true, 100, 140, 90},
    {"dw5_short_32", 3, 96, 32, 32, 5, 1, 2, true, 100, 140, 90},
    {"dw5_h2_200", 2, 96, 200, 200, 5, 1, 2, true, 100, 140, 90},
    {"dw5_h4_48", 4, 96, 48, 48, 5, 1, 2, true, 100, 140, 90},
    {"dw3_h1_48", 1, 96, 48, 48, 3, 1, 1, true, 100, 140, 90},
    {"conv5_short", 3, 96, 32, 32, 5, 1, 2, false, 100, 140, 90},
    {"dw3_48_32x32", 32, 32, 48, 48, 3, 1, 1, true, 100, 140, 90},
    {"dw3_48_8x96", 8, 96, 48, 48, 3, 1, 1, true, 100, 140, 90},
    {"dw3_48_4x32", 4, 32, 48, 48, 3, 1, 1, true, 100, 140, 90},
    {"dw3_48_4x8", 4, 8, 48, 48, 3, 1, 1, true, 100, 140, 90},
    {"dw3_16_4x96", 4, 96, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw3_64_4x96", 4, 96, 64, 64, 3, 1, 1, true, 100, 140, 90},
    // OSNet's 16-channel depthwise layers (64x32), per channel.
    {"dw3_16_64x32", 64, 32, 16, 16, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 1},
    {"dw3_16_64x32_t", 64, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw3_32_64x32", 64, 32, 32, 32, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 1},
    {"dw16s_8x32", 8, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_16x32", 16, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_32x32", 32, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_48x32", 48, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_56x32", 56, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_63x32", 63, 32, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_64x16", 64, 16, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_64x8", 64, 8, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_128x16", 128, 16, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_32x64", 32, 64, 16, 16, 3, 1, 1, true, 100, 140, 90},
    {"dw16s_64x32_p0", 64, 32, 16, 16, 3, 1, 0, true, 100, 140, 90},
    {"dw16s_64x32_k1", 64, 32, 16, 16, 1, 1, 0, true, 100, 140, 90},
    {"c16s_64x32", 64, 32, 16, 16, 3, 1, 1, false, 100, 140, 90},
    {"dw3_96_4x96", 4, 96, 96, 96, 3, 1, 1, true, 100, 140, 90},
    // Weights too big for one task (split by output channels) with an addend.
    {"add_1x1_1792_896", 15, 15, 1792, 896, 1, 1, 0, false, 100, 128, 90, false, 0, 0, 0, false, 0, false, 120},
    {"add_1x1_1024_512", 15, 15, 1024, 512, 1, 1, 0, false, 100, 128, 90, false, 0, 0, 0, false, 0, false, 120},
    {"add_1x1_2048_1024", 8, 8, 2048, 1024, 1, 1, 0, false, 100, 128, 90, false, 0, 0, 0, false, 0, false, 120},
    {"noadd_1x1_1792_896", 15, 15, 1792, 896, 1, 1, 0, false, 100, 128, 90},
    {"dwc8", 4, 32, 8, 8, 3, 1, 1, true, 100, 140, 90},
    {"dwc24", 4, 32, 24, 24, 3, 1, 1, true, 100, 140, 90},
    {"dwc40", 4, 32, 40, 40, 3, 1, 1, true, 100, 140, 90},
    {"dwc56", 4, 32, 56, 56, 3, 1, 1, true, 100, 140, 90},
    {"dwc72", 4, 32, 72, 72, 3, 1, 1, true, 100, 140, 90},
    {"dwc80", 4, 32, 80, 80, 3, 1, 1, true, 100, 140, 90},
    {"dwc104", 4, 32, 104, 104, 3, 1, 1, true, 100, 140, 90},
    {"dwc112", 4, 32, 112, 112, 3, 1, 1, true, 100, 140, 90},
    {"dwc120", 4, 32, 120, 120, 3, 1, 1, true, 100, 140, 90},
    {"dwc136", 4, 32, 136, 136, 3, 1, 1, true, 100, 140, 90},
    {"dwc144", 4, 32, 144, 144, 3, 1, 1, true, 100, 140, 90},
    {"dwc152", 4, 32, 152, 152, 3, 1, 1, true, 100, 140, 90},
    {"dwc160", 4, 32, 160, 160, 3, 1, 1, true, 100, 140, 90},
    {"dwc168", 4, 32, 168, 168, 3, 1, 1, true, 100, 140, 90},
    {"dwc176", 4, 32, 176, 176, 3, 1, 1, true, 100, 140, 90},
    {"dwc184", 4, 32, 184, 184, 3, 1, 1, true, 100, 140, 90},
    {"dwc192", 4, 32, 192, 192, 3, 1, 1, true, 100, 140, 90},
    {"dwc208", 4, 32, 208, 208, 3, 1, 1, true, 100, 140, 90},
    {"dwc240", 4, 32, 240, 240, 3, 1, 1, true, 100, 140, 90},
    {"dwc256", 4, 32, 256, 256, 3, 1, 1, true, 100, 140, 90},
    {"split_rows", 80, 80, 64, 64, 3, 1, 1, false, 100, 140, 90},
    {"yolo_stem_640", 640, 640, 3, 16, 3, 2, 1, false, 0, 128, 60},
    // ResNet18 shapes: weights streamed through the convolution buffer
    // (more than eleven banks), short inputs, the strided 1x1 shortcut, the
    // global average pool as a 7x7 depthwise and the classifier as a 1x1.
    {"stream_7x7_512", 7, 7, 512, 512, 3, 1, 1, false, 90, 125, 110},
    {"stream_14x14_256", 14, 14, 256, 256, 3, 1, 1, false, 90, 125, 110},
    {"stream_s2_256_512", 14, 14, 256, 512, 3, 2, 1, false, 90, 125, 110},
    {"stream_rows_56_256", 56, 56, 128, 256, 3, 1, 1, false, 90, 125, 110},
    {"1x1_s2_64_128", 56, 56, 64, 128, 1, 2, 0, false, 90, 125, 110},
    {"gap_7x7_512", 7, 7, 512, 512, 7, 1, 0, true, 90, 128, 110},
    {"fc_512_1000", 1, 1, 512, 1000, 1, 1, 0, false, 90, 125, 110},
    {"h1_1x1", 1, 16, 32, 32, 1, 1, 0, false, 90, 125, 110},
    {"h2_3x3", 2, 8, 32, 32, 3, 1, 1, false, 90, 125, 110},
    {"h3_3x3", 3, 5, 48, 40, 3, 1, 1, false, 90, 125, 110},
    // Per-channel weights: scales, then scales and zero points (asymmetric).
    {"pc_3x3", 32, 32, 64, 64, 3, 1, 1, false, 90, 128, 110, false, 0, 0, 0, false, 1},
    {"pc_3x3_zp", 32, 32, 64, 64, 3, 1, 1, false, 90, 128, 110, false, 0, 0, 0, false, 2},
    {"pc_oc40", 20, 20, 48, 40, 3, 1, 1, false, 90, 128, 110, false, 0, 0, 0, false, 2},
    {"pc_depthwise", 32, 32, 32, 32, 3, 1, 1, true, 100, 128, 90, false, 0, 0, 0, false, 2},
    {"pc_stream_7x7_512", 7, 7, 512, 512, 3, 1, 1, false, 90, 128, 110, false, 0, 0, 0, false, 1},
    {"pc_fc_512_1000", 1, 1, 512, 1000, 1, 1, 0, false, 90, 128, 110, false, 0, 0, 0, false, 1},
    {"pc_rows_80", 80, 80, 64, 64, 3, 1, 1, false, 100, 128, 90, false, 0, 0, 0, false, 2},
    // Fused ReLU, and the residual add (Conv + Add + ReLU) of a ResNet block.
    {"relu_3x3", 32, 32, 64, 64, 3, 1, 1, false, 90, 125, 30, false, 0, 0, 0, false, 0, true},
    {"pc_relu_3x3", 56, 56, 64, 64, 3, 1, 1, false, 0, 128, 0, false, 0, 0, 0, false, 1, true},
    {"add_3x3", 32, 32, 64, 64, 3, 1, 1, false, 90, 125, 110, false, 0, 0, 0, false, 0, false, 111},
    {"add_relu_3x3", 32, 32, 64, 64, 3, 1, 1, false, 90, 125, 0, false, 0, 0, 0, false, 0, true, 1},
    {"pc_add_relu_56", 56, 56, 64, 64, 3, 1, 1, false, 0, 128, 0, false, 0, 0, 0, false, 1, true, 1},
    {"pc_add_relu_rows", 80, 80, 64, 64, 3, 1, 1, false, 0, 128, 0, false, 0, 0, 0, false, 2, true, 1},
    {"pc_add_1x1_s2", 56, 56, 64, 128, 1, 2, 0, false, 0, 128, 0, false, 0, 0, 0, false, 1, true, 128},
    {"pc_add_relu_7x7_512", 7, 7, 512, 512, 3, 1, 1, false, 0, 128, 0, false, 0, 0, 0, false, 1, true, 1},
    // Sigmoid and SiLU through the DPU lookup table.
    {"silu_3x3", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 3},
    {"lut_hardswish", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 4},
    {"lut_hardsigmoid", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 5},
    {"lut_leaky", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 6},
    {"lut_gelu", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 7},
    {"lut_tanh", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 8},
    {"lut_mish", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 9},
    {"lut_elu", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 10},
    {"lut_relu6", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 11},
    {"se_hardsigmoid_1x1", 1, 1, 48, 192, 1, 1, 0, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 5},
    // ... a learnable affine block after a hard swish, in the output converter
    {"hswish_post", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 4, 1, 0, 0, 0, 0, 0, 1},
    {"hswish_post_pc", 20, 24, 48, 40, 1, 1, 0, false, 110, 128, 60, false, 0, 0, 0, false, 1, false, 0, 4, 1, 0, 0, 0, 0, 0, 1},
    {"lut_leaky_big", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 6, 16},
    // LeakyReLU in the BN stage (PReLU mode): per channel, depthwise, wide.
    {"leaky_pc", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 6},
    {"leaky_dw", 32, 32, 64, 64, 3, 1, 1, true, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 6},
    {"leaky_1x1_256", 20, 20, 256, 128, 1, 1, 0, false, 110, 128, 60, false, 0, 0, 0, false, 1, false, 0, 6},
    // PReLU, a slope per channel (Real-ESRGAN's), in the same BN stage.
    {"prelu_pc_3x3_64", 32, 32, 64, 64, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 0, 1, 0, 0, 0,
     1},
    {"prelu_pc_1x1_40", 20, 24, 48, 40, 1, 1, 0, false, 110, 128, 60, false, 0, 0, 0, false, 1, false, 0, 0, 1, 0, 0, 0,
     1},
    // ... slopes in [-1.5, 1.5]: the BS stage split; per tensor and per channel.
    {"prelu_neg_3x3_64", 32, 32, 64, 64, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0, 0,
     2},
    {"prelu_neg_pc_3x3_64", 32, 32, 64, 64, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 0, 1, 0, 0,
     0, 2},
    {"prelu_neg_pc_1x1_40", 20, 24, 48, 40, 1, 1, 0, false, 110, 128, 60, false, 0, 0, 0, false, 2, false, 0, 0, 1, 0,
     0, 0, 2},
    // ... on an image (Real-ESRGAN's first layer: RGB, 3 x 3, 64 channels).
    {"prelu_neg_rgb", 64, 64, 3, 64, 3, 1, 1, false, 0, 128, 20, false, 3, 0, 0, false, 1, false, 0, 0, 1, 0, 0, 0, 2},
    {"prelu_rgb", 64, 64, 3, 64, 3, 1, 1, false, 0, 128, 20, false, 3, 0, 0, false, 0, false, 0, 0, 1, 0, 0, 0, 1},
    // One input channel (OSNet x0.25's gates, 1 -> 16 over 1 x 1; a 3 x 3
    // over a one-channel map).
    {"c1_1x1_16", 1, 1, 1, 16, 1, 1, 0, false, 100, 140, 90},
    {"c1_1x1_8x8", 8, 8, 1, 16, 1, 1, 0, false, 100, 140, 90},
    {"c1_3x3_2", 16, 16, 1, 2, 3, 1, 1, false, 100, 140, 90},
    // Factors per output row / column (an average pool that excludes the
    // padding: PP-LiteSeg's 3 x 3, stride 2, over 128 x 128): the tasks
    // split where they change, each with its own multipliers.
    {"region_dw_3x3s2", 32, 32, 64, 64, 3, 2, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_dw_3x3s2_128", 128, 128, 128, 128, 3, 2, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1,
     0, 0, 0, 0, 1},
    {"region_dw_pc_3x3s1", 31, 33, 48, 48, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 1, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_conv_3x3s2", 32, 32, 32, 48, 3, 2, 1, false, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_dw_3x3s1", 31, 33, 48, 48, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_dw_pc_3x3s2", 32, 32, 48, 48, 3, 2, 1, true, 100, 140, 90, false, 0, 0, 0, false, 1, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_dw_3x3s1_32", 32, 32, 48, 48, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 1},
    {"region_rows_3x3s1", 32, 32, 48, 48, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 2},
    {"region_cols_3x3s1", 32, 32, 48, 48, 3, 1, 1, true, 100, 140, 90, false, 0, 0, 0, false, 0, false, 0, 0, 1, 0, 0,
     0, 0, 3},
    {"lut_silu_big", 32, 32, 16, 32, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 3, 16},
    {"se_sigmoid_1x1", 1, 1, 48, 192, 1, 1, 0, false, 90, 128, 20, false, 0, 0, 0, false, 0, false, 0, 2},
    {"pc_silu_3x3", 32, 32, 32, 64, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"pc_silu_big", 32, 32, 32, 64, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3, 6},
    {"pc_sigmoid_1x1", 20, 20, 64, 80, 1, 1, 0, false, 90, 128, 0, false, 0, 0, 0, false, 1, false, 0, 2},
    {"pc_silu_s2_rows", 80, 80, 32, 64, 3, 2, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"pc_rgb_silu_stem", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 20, false, 3, 0, 0, false, 1, false, 0, 3},
    // The YOLOv8 first layer after space-to-depth: a 2x2 stride-1 over 12
    // channels, row-split, with and without SiLU.
    {"k2_small", 40, 40, 12, 16, 2, 1, 0, false, 0, 128, 60, false, 0, 0, 0, false, 1},
    {"k2_silu_small", 40, 40, 12, 16, 2, 1, 0, false, 0, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"k2_rows", 321, 321, 12, 16, 2, 1, 0, false, 0, 128, 60, false, 0, 0, 0, false, 1},
    {"k2_silu_rows", 321, 321, 12, 16, 2, 1, 0, false, 0, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"k3_silu_rows_12", 200, 200, 12, 16, 3, 1, 1, false, 0, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"k4_rows_12", 200, 200, 12, 16, 4, 1, 0, false, 0, 128, 60, false, 0, 0, 0, false, 1},
    // image input: the NPU reads the pixels and normalises them itself
    {"rgb_yolo", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 60, false, 3, 0, 0},
    {"rgb_imagenet", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 60, false, 3, 0, 1},
    {"rgb_asym_w", 64, 64, 3, 32, 3, 1, 1, false, 0, 140, 90, false, 3, 0, 1},
    {"rgb_1x1", 64, 64, 3, 16, 1, 1, 0, false, 0, 128, 60, false, 3, 0, 1},
    {"rgba", 64, 64, 4, 16, 3, 2, 1, false, 0, 128, 60, false, 4, 0, 1},
    {"rgbx", 64, 64, 3, 32, 3, 2, 1, false, 0, 128, 60, false, 4, 0, 1},
    {"rgb_stride80", 50, 70, 3, 16, 3, 1, 0, false, 0, 128, 60, false, 3, 80, 1},
    {"rgb_stride70", 50, 70, 3, 16, 3, 1, 1, false, 0, 128, 60, false, 3, 0, 1},
    {"rgb_640", 640, 640, 3, 16, 3, 2, 1, false, 0, 128, 60, false, 3, 0, 0},
    {"rgb_resnet_stem", 224, 224, 3, 64, 7, 2, 3, false, 0, 128, 60, false, 3, 0, 1},
    // Rows of 1554 / 924 bytes (518 / 308 RGB pixels, not whole 16-byte
    // cells) in several row tasks, each starting at an aligned row: a ViT
    // patch embedding's 2x2 space-to-depth copy, and a padded 3x3.
    {"rgb_518_s2d", 518, 518, 3, 12, 2, 2, 0, false, 0, 128, 60, false, 3, 0, 1},
    {"rgb_308_s2d", 308, 308, 3, 12, 2, 2, 0, false, 0, 128, 60, false, 3, 0, 1},
    {"rgb_518_3x3", 518, 518, 3, 16, 3, 1, 1, false, 0, 128, 60, false, 3, 0, 1},
    {"pc_rgb_resnet_stem", 224, 224, 3, 64, 7, 2, 3, false, 0, 128, 60, false, 3, 0, 1, false, 2},
    {"rgb_dmabuf", 64, 64, 3, 16, 3, 2, 1, false, 0, 128, 60, false, 3, 0, 1, true},
    {"rgbx_640_dmabuf", 640, 640, 3, 16, 3, 2, 1, false, 0, 128, 60, false, 4, 0, 0, true},
    // Non-square kernels and different strides across and down.
    {"k2x3_s1x2", 40, 40, 32, 32, 3, 2, 1, false, 90, 125, 110, false, 0, 0, 0, false, 0, false, 0, 0, 1, 2, 1},
    {"k5x3_s4x2", 64, 48, 32, 32, 3, 2, 1, false, 90, 125, 110, false, 0, 0, 0, false, 0, false, 0, 0, 1, 5, 4},
    {"k1x3_s1", 20, 24, 48, 32, 3, 1, 1, false, 90, 125, 110, false, 0, 0, 0, false, 0, false, 0, 0, 1, 1, 0},
    // Row packing (Conv2dDesc::pack_rows): the YOLOv8n narrow layers (the
    // 16 -> 32 one stays plain), a narrow output under 16 channels, both
    // sides narrow and strided, a multi-task one, an odd height (plain).
    {"pack_16_16_160", 160, 160, 16, 16, 3, 1, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"yolo_16_32_s2", 320, 320, 16, 32, 3, 2, 1, false, 90, 128, 20, false, 0, 0, 0, false, 1, false, 0, 3},
    {"pack_16_16_s2", 64, 64, 16, 16, 3, 2, 1, false, 100, 140, 90},
    {"pack_8_8", 32, 32, 8, 8, 3, 1, 1, false, 100, 140, 90, false, 0, 0, 0, false, 2},
    {"pack_16_8_1x1", 40, 40, 16, 8, 1, 1, 0, false, 100, 140, 90},
    {"pack_relu_rows", 200, 120, 16, 16, 3, 1, 1, false, 90, 125, 30, false, 0, 0, 0, false, 0, true},
    {"pack_odd_h", 31, 32, 16, 16, 3, 1, 1, false, 100, 140, 90},
};

const float kImageNetMean[4] = {123.675f, 116.28f, 103.53f, 127.5f};
const float kImageNetStd[4] = {58.395f, 57.12f, 57.375f, 64.0f};

// A udmabuf: memfd pages exported as a dma-buf, standing in for a frame
// another device wrote. Returns -1 when /dev/udmabuf is not there.
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#ifndef MFD_ALLOW_SEALING
#define MFD_ALLOW_SEALING 0x0002U
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#endif
#ifndef F_SEAL_SHRINK
#define F_SEAL_SHRINK 0x0002
#endif
struct UdmabufCreate {
  uint32_t memfd;
  uint32_t flags;
  uint64_t offset;
  uint64_t size;
};
constexpr unsigned long kUdmabufCreate = _IOW('u', 0x42, UdmabufCreate);

int makeUdmabuf(size_t size) {
  const int mfd = int(syscall(SYS_memfd_create, "npu-probe", MFD_CLOEXEC | MFD_ALLOW_SEALING));
  if (mfd < 0) return -1;
  int fd = -1;
  if (ftruncate(mfd, off_t(size)) == 0 && fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK) == 0) {
    const int dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (dev >= 0) {
      UdmabufCreate c{uint32_t(mfd), 0x01 /* UDMABUF_FLAGS_CLOEXEC */, 0, size};
      fd = ioctl(dev, kUdmabufCreate, &c);
      close(dev);
    }
  }
  close(mfd);
  return fd;
}

// A dma-heap buffer (/dev/dma_heap/NAME), the memory RGA, the video decoder
// and rcdl::DmaBuf use on a vendor kernel. Returns -1 when the heap is absent
// or cannot allocate the size.
struct DmaHeapAlloc {
  uint64_t len;
  uint32_t fd;
  uint32_t fd_flags;
  uint64_t heap_flags;
};
constexpr unsigned long kDmaHeapAlloc = _IOWR('H', 0x0, DmaHeapAlloc);

std::string g_heap = "system";  // --heap; "none" skips dma-heap

int makeHeapDmabuf(size_t size) {
  if (g_heap.empty() || g_heap == "none") return -1;
  const int heap = open(("/dev/dma_heap/" + g_heap).c_str(), O_RDWR | O_CLOEXEC);
  if (heap < 0) return -1;
  DmaHeapAlloc a{size, 0, O_RDWR | O_CLOEXEC, 0};
  const int r = ioctl(heap, kDmaHeapAlloc, &a);
  close(heap);
  return r < 0 ? -1 : int(a.fd);
}

/// Output element i's factor (Conv2dDesc::row_scale x col_scale), 1 without.
float regionFactor(const Conv2dDesc& d, size_t i) {
  const size_t px = i / size_t(d.out_c);
  const size_t y = px / size_t(d.outW()), x = px % size_t(d.outW());
  return (d.row_scale.empty() ? 1.f : d.row_scale[y]) * (d.col_scale.empty() ? 1.f : d.col_scale[x]);
}

template <typename T, typename A = int64_t>
std::vector<A> accumulate(const Conv2dDesc& d, const std::vector<T>& in,
                          const std::vector<uint8_t>& w, const std::vector<int32_t>& b) {
  const int OH = d.outH(), OW = d.outW(), OC = d.out_c, C = d.in_c, KH = d.kernel_h, KW = d.kernel_w;
  const int izp = d.input.zero_point;
  std::vector<A> acc(size_t(OH) * OW * OC);
  for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox)
      for (int oc = 0; oc < OC; ++oc) {
        const int wzp = d.weight_zero_points.empty() ? d.weight.zero_point : d.weight_zero_points[oc];
        A s = A(b[oc]);
        // A transposed convolution: the convolution over the input with
        // deconv - 1 zeros between pixels, padded by k - 1.
        auto at = [&](int o, int k, int stride, int pad, int K, int ds) {
          if (!d.deconv) return o * stride - pad + k;
          const int z = o - (K - 1) + k;
          return z < 0 || z % ds ? -1 : z / ds;
        };
        for (int ky = 0; ky < KH; ++ky) {
          const int iy = at(oy, ky, d.strideH(), d.pad_top, KH, d.deconvH());
          if (iy < 0 || iy >= d.in_h) continue;
          for (int kx = 0; kx < KW; ++kx) {
            const int ix = at(ox, kx, d.stride, d.pad_left, KW, d.deconv);
            if (ix < 0 || ix >= d.in_w) continue;
            const T* px = &in[(size_t(iy) * d.in_w + ix) * C];
            if (d.depthwise) {
              s += A(px[oc] - izp) * (w[(size_t(ky) * KW + kx) * C + oc] - wzp);
            } else {
              const uint8_t* wk = &w[((size_t(oc) * KH + ky) * KW + kx) * C];
              for (int ic = 0; ic < C; ++ic) s += A(px[ic] - izp) * (wk[ic] - wzp);
            }
          }
        }
        acc[(size_t(oy) * OW + ox) * OC + oc] = s;
      }
  return acc;
}

uint8_t clampQ(int64_t v) { return uint8_t(std::min<int64_t>(127, std::max<int64_t>(-128, v)) + 128); }

// Round x / d to nearest, ties to even (the RK3576 PReLU stage's arithmetic).
int64_t rdivEven(int64_t x, int64_t d) {
  const bool neg = x < 0;
  const uint64_t ax = neg ? uint64_t(-x) : uint64_t(x);
  uint64_t q = ax / uint64_t(d), r = ax % uint64_t(d);
  if (2 * r > uint64_t(d) || (2 * r == uint64_t(d) && (q & 1))) ++q;
  return neg ? -int64_t(q) : int64_t(q);
}

struct Ref {
  std::string name;
  std::vector<int64_t> acc;
};

bool g_pack = true;  // --no-pack: Conv2dDesc::pack_rows off

bool runCase(const Device& dev, const Case& cs, int core, int iters, bool dump, bool diag) {
  Conv2dDesc d;
  d.in_h = cs.h;
  d.in_w = cs.w;
  d.in_c = cs.c;
  d.out_c = cs.depthwise ? cs.c : cs.oc;
  const int kh = cs.kh ? cs.kh : cs.k;
  d.kernel_h = kh;
  d.kernel_w = cs.k;
  d.stride = cs.stride;
  d.stride_h = cs.sy;
  d.pack_rows = g_pack;
  d.pad_top = d.pad_bottom = d.pad_left = d.pad_right = cs.pad;
  d.depthwise = cs.depthwise;
  d.deconv = cs.deconv;
  if (cs.deconv) {  // (sy: the deconvolution's vertical stride when it differs)
    d.deconv_h = cs.sy;
    d.stride_h = 0;
  }
  if (cs.post) d.post_mul = 0.678f, d.post_add = -0.229f;
  if (cs.regions) {  // kh / (window rows inside the map), kw / (columns inside); 2: rows only, 3: columns only
    for (int y = 0; y < d.outH() && cs.regions != 3; ++y) {
      int n = 0;
      for (int i = 0; i < d.kernel_h; ++i) n += unsigned(y * d.strideH() - d.pad_top + i) < unsigned(d.in_h);
      d.row_scale.push_back(float(d.kernel_h) / float(n));
    }
    for (int x = 0; x < d.outW() && cs.regions != 2; ++x) {
      int n = 0;
      for (int j = 0; j < d.kernel_w; ++j) n += unsigned(x * d.stride - d.pad_left + j) < unsigned(d.in_w);
      d.col_scale.push_back(float(d.kernel_w) / float(n));
    }
  }
  d.input = {0.05f, cs.izp};
  d.weight = {0.01f, cs.wzp};

  std::mt19937 rng(0x5eed ^ (cs.h * 131 + cs.c * 7 + cs.oc + cs.pix * 1009 + cs.pix_stride));
  std::uniform_int_distribution<int> u8(0, 255);

  // The input as the NPU is handed it (NHWC, or the raw image), and the
  // quantized tensor the convolution is defined on (NHWC uint8, per rounding
  // variant of the pixel conversion) plus its unrounded float version.
  std::vector<uint8_t> in;
  std::vector<double> qf;
  const int stride = cs.pix_stride ? cs.pix_stride : cs.w;
  if (cs.pix) {
    d.pixels.enabled = true;
    d.pixels.channels = cs.pix;
    d.pixels.stride = cs.pix_stride;
    float lo = 1e30f, hi = -1e30f;
    for (int c = 0; c < cs.c; ++c) {
      d.pixels.mean[c] = cs.norm ? kImageNetMean[c] : 0.f;
      d.pixels.std[c] = cs.norm ? kImageNetStd[c] : 255.f;
      lo = std::min(lo, (0.f - d.pixels.mean[c]) / d.pixels.std[c]);
      hi = std::max(hi, (255.f - d.pixels.mean[c]) / d.pixels.std[c]);
    }
    lo = std::min(lo, 0.f);
    const float scale = (hi - lo) / 255.f;
    d.input = {scale, int(std::lround(-lo / scale))};
    in.resize(size_t(cs.h) * stride * cs.pix);
    for (auto& v : in) v = uint8_t(u8(rng));
    qf.resize(size_t(cs.h) * cs.w * cs.c);
    for (int y = 0; y < cs.h; ++y)
      for (int x = 0; x < cs.w; ++x)
        for (int c = 0; c < cs.c; ++c) {
          const double v = (in[(size_t(y) * stride + x) * cs.pix + c] - d.pixels.mean[c]) / d.pixels.std[c];
          qf[(size_t(y) * cs.w + x) * cs.c + c] = v / d.input.scale + d.input.zero_point;
        }
  } else {
    in.resize(size_t(cs.h) * cs.w * cs.c);
    for (auto& v : in) v = uint8_t(u8(rng));
    qf.assign(in.begin(), in.end());
  }

  const size_t wcount = cs.depthwise ? size_t(kh) * cs.k * cs.c : size_t(d.out_c) * kh * cs.k * cs.c;
  std::vector<uint8_t> w(wcount);
  std::uniform_int_distribution<int> wd(std::max(0, cs.wzp - 60), std::min(255, cs.wzp + 60));
  for (auto& v : w) v = uint8_t(wd(rng));
  std::vector<int32_t> bias(d.out_c, 0);
  std::vector<int32_t> zero_bias(d.out_c, 0);
  if (cs.perch) {
    // Channel scales spread over 8x and, for perch 2, zero points per
    // channel; the weights are redrawn around each channel's zero point.
    std::uniform_real_distribution<float> sd(0.25f, 2.0f);
    std::uniform_int_distribution<int> zd(cs.wzp - 30, cs.wzp + 30);
    d.weight_scales.resize(d.out_c);
    for (auto& v : d.weight_scales) v = 0.01f * sd(rng);
    if (cs.perch == 2) {
      d.weight_zero_points.resize(d.out_c);
      for (auto& v : d.weight_zero_points) v = zd(rng);
      const int per = cs.depthwise ? 1 : kh * cs.k * cs.c;
      for (size_t i = 0; i < w.size(); ++i) {
        const int oc = cs.depthwise ? int(i % cs.c) : int(i / per);
        std::uniform_int_distribution<int> wz(std::max(0, d.weight_zero_points[oc] - 60),
                                              std::min(255, d.weight_zero_points[oc] + 60));
        w[i] = uint8_t(wz(rng));
      }
    }
  }
  if (cs.identity) {
    for (int oc = 0; oc < d.out_c; ++oc)
      for (int ic = 0; ic < cs.c; ++ic) w[size_t(oc) * cs.c + ic] = uint8_t(cs.wzp + (oc == ic));
  }

  // Pick the bias spread and output scale from the accumulator statistics so
  // the outputs use most of the uint8 range.
  auto acc0 = accumulate<double, double>(d, qf, w, zero_bias);
  double mean = 0, sq = 0;
  for (double a : acc0) mean += a;
  mean /= double(acc0.size());
  for (double a : acc0) sq += (a - mean) * (a - mean);
  const double sigma = std::sqrt(sq / double(acc0.size())) + 1.0;
  std::uniform_int_distribution<int> bd(-int(sigma), int(sigma));
  if (cs.identity) {
    d.input.scale = d.weight.scale = 1.0f;
    d.output = {1.0f, cs.ozp};
  } else {
    for (auto& v : bias) v = bd(rng);
    d.output = {float(3.5 * sigma * d.input.scale * d.weight.scale / 127.0), cs.ozp};
  }

  d.relu = cs.relu;
  if (cs.prelu)
    for (int c = 0; c < d.out_c; ++c) {
      // prelu 1: 0 .. 0.99, BN's shift 14; 2: -1.5 .. 1.5 (Real-ESRGAN's
      // reach -1.45), the BS stage split (Requant::slope_shift). PRELU_LO /
      // PRELU_HI to probe another range.
      const float lo = std::getenv("PRELU_LO") ? std::strtof(std::getenv("PRELU_LO"), nullptr) : cs.prelu == 2 ? -1.5f : 0.0f;
      const float hi = std::getenv("PRELU_HI") ? std::strtof(std::getenv("PRELU_HI"), nullptr) : cs.prelu == 2 ? 1.5f : 0.99f;
      d.prelu.push_back(lo + (hi - lo) * float(c % 9) / 8.f);
    }
  if (cs.act) {
    d.activation = rcdl::npu::Activation(cs.act);
    using A = rcdl::npu::Activation;
    if (d.activation == A::kHardSigmoid) d.act_alpha = 0.2f, d.act_beta = 0.5f;
    if (d.activation == A::kLeakyRelu) d.act_alpha = 0.1f;
    if (d.activation == A::kElu) d.act_alpha = 1.0f;
    if (d.activation == A::kClip) d.act_alpha = 0.0f, d.act_beta = 6.0f;
    if (cs.big > 1) {
      for (auto& v : d.weight_scales) v *= float(cs.big);
      d.weight.scale *= float(cs.big);
    }
    // The real values the accumulators stand for, and an output range for
    // the function of them.
    const double sr = sigma * d.input.scale * (d.weight_scales.empty() ? d.weight.scale : d.weight_scales[0]) * cs.big;
    if (cs.act == 2 || cs.act == int(rcdl::npu::Activation::kHardSigmoid))
      d.output = {1.0f / 255.0f, 0};
    else if (cs.act == int(rcdl::npu::Activation::kTanh))
      d.output = {2.0f / 255.0f, 128};
    else
      d.output = {float(std::max(1.0, 3.5 * sr) / 230.0), cs.ozp};
  }
  std::vector<uint8_t> addend;
  if (cs.add) {
    d.add = true;
    d.addend = {d.output.scale * 1.3f, cs.add - 1};
    addend.resize(size_t(d.outH()) * d.outW() * d.out_c);
    for (auto& v : addend) v = uint8_t(u8(rng));
  }

  Conv2d conv(dev, d, w.data(), bias.data(), core);
  const auto& rq = conv.requant();
  if (cs.add) conv.setAddend(addend.data());

  std::vector<Ref> refs;
  if (cs.pix) {
    const auto& pc = conv.pixelConvert();
    for (int rounded = 0; rounded < 2; ++rounded) {
      std::vector<uint8_t> q(size_t(cs.h) * cs.w * cs.c);
      for (int y = 0; y < cs.h; ++y)
        for (int x = 0; x < cs.w; ++x)
          for (int c = 0; c < cs.c; ++c) {
            const int64_t px = in[(size_t(y) * stride + x) * cs.pix + c];
            int64_t prod = px * int64_t(pc.scale[c]);
            if (rounded && pc.shift[c]) prod += int64_t(1) << (pc.shift[c] - 1);
            q[(size_t(y) * cs.w + x) * cs.c + c] = clampQ((prod >> pc.shift[c]) + pc.offset[c]);
          }
      refs.push_back({rounded ? "cvt-round" : "cvt-floor", accumulate(d, q, w, bias)});
    }
    if (stride > cs.w) {
      // Diagnostic: the bytes past the image width in each row read as pixels
      // (the convolution on a stride-wide image, its first w columns kept).
      Conv2dDesc dw = d;
      dw.in_w = stride;
      dw.pad_right = 0;
      std::vector<uint8_t> q(size_t(cs.h) * stride * cs.c);
      for (int y = 0; y < cs.h; ++y)
        for (int x = 0; x < stride; ++x)
          for (int c = 0; c < cs.c; ++c) {
            const int64_t px = in[(size_t(y) * stride + x) * cs.pix + c];
            int64_t prod = px * int64_t(pc.scale[c]);
            if (pc.shift[c]) prod += int64_t(1) << (pc.shift[c] - 1);
            q[(size_t(y) * stride + x) * cs.c + c] = clampQ((prod >> pc.shift[c]) + pc.offset[c]);
          }
      const auto wide = accumulate(dw, q, w, bias);
      std::vector<int64_t> acc(size_t(d.outH()) * d.outW() * d.out_c);
      const int OWw = dw.outW();
      for (int y = 0; y < d.outH(); ++y)
        for (int x = 0; x < d.outW(); ++x)
          for (int oc = 0; oc < d.out_c; ++oc)
            acc[(size_t(y) * d.outW() + x) * d.out_c + oc] = wide[(size_t(y) * OWw + x) * d.out_c + oc];
      refs.push_back({"stride-as-data", std::move(acc)});
    }
  } else {
    refs.push_back({"", accumulate(d, in, w, bias)});
  }
  const std::vector<int64_t> acc_raw = refs.back().acc;  // (the accumulator, for the mismatch report)
  const auto accf = accumulate<double, double>(d, qf, w, bias);

  if (dump) {
    auto words = conv.regcmdWords();
    std::printf("  regcmd (%zu words):\n", words.size());
    for (uint64_t x : words) std::printf("    %016llx\n", (unsigned long long)x);
  }

  // Run: from a host pointer (copied into the convolution's own buffer), or
  // in place from an imported foreign dma-buf.
  const size_t n_out = size_t(d.outH()) * d.outW() * d.out_c;
  std::vector<uint8_t> out(n_out), out2(n_out);
  std::unique_ptr<rcdl::npu::Buffer> shared;
  std::string how;
  if (cs.dmabuf) {
    const size_t bytes = (conv.inputBytes() + 4095) / 4096 * 4096;
    // A frame another device wrote: try importing a dma-heap buffer, then a
    // udmabuf. A driver that cannot map scattered foreign pages into the NPU's
    // address space refuses (ERANGE); then the NPU allocates the frame and
    // exports it instead, the direction a decoder or RGA would use with such a
    // driver.
    std::string src;
    int fd = makeHeapDmabuf(bytes);
    if (fd >= 0) {
      src = "dma-heap " + g_heap;
    } else if ((fd = makeUdmabuf(bytes)) >= 0) {
      src = "udmabuf";
    }
    if (fd >= 0) {
      try {
        shared = std::make_unique<rcdl::npu::Buffer>(rcdl::npu::Buffer::import(dev, fd));
        how = src + " imported";
      } catch (const rcdl::Error& e) {
        if (e.code() != -ERANGE) throw;
        src += " refused (ERANGE), ";
      }
      close(fd);  // an imported Buffer holds its own reference
    } else if (g_heap != "none") {
      src = "no " + g_heap + " buffer (heap absent or allocation failed), no udmabuf, ";
    }
    void* map = nullptr;
    int efd = -1;
    if (shared) {
      map = shared->data();
      if (!map) throw rcdl::Error(-1, src + " has no CPU mapping");
      std::memcpy(map, in.data(), conv.inputBytes());
      shared->syncToDevice();
    } else {
      shared = std::make_unique<rcdl::npu::Buffer>(dev, bytes, rcdl::npu::Buffer::kCacheable, rcdl::npu::coreMaskOf(core, dev));
      shared->syncToDevice();
      efd = shared->exportFd();
      // Write through the exported dma-buf, as a foreign producer would.
      map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, efd, 0);
      if (map == MAP_FAILED) throw rcdl::Error(-errno, "mmap of the exported NPU buffer failed");
      struct { uint64_t flags; } sync{0 /* START */ | 3 /* RW */};
      ioctl(efd, _IOW('b', 0, uint64_t), &sync);
      std::memcpy(map, in.data(), conv.inputBytes());
      sync.flags = 4 /* END */ | 3;
      ioctl(efd, _IOW('b', 0, uint64_t), &sync);
      munmap(map, bytes);
      close(efd);
      if (!std::getenv("PROBE_NO_OWNER_SYNC")) shared->syncToDevice();
      how = src + "npu buffer exported";
    }
    conv.bindInput(shared.get());
    conv.run();
    conv.readOutput(out.data());
    conv.run();
    conv.readOutput(out2.data());
  } else {
    conv.run(in.data(), out.data());
    conv.run(in.data(), out2.data());
  }
  const bool deterministic = out == out2;
  // A row-packed convolution must give exactly what the plain one gives.
  const bool packed = conv.inputRowPack() > 1 || conv.outputRowPack() > 1;
  size_t plain_diff = 0;
  if (packed) {
    Conv2dDesc pd = d;
    pd.pack_rows = false;
    Conv2d plain(dev, pd, w.data(), bias.data(), core);
    std::vector<uint8_t> ref(n_out);
    plain.run(in.data(), ref.data());
    for (size_t i = 0; i < n_out; ++i) plain_diff += out[i] != ref[i];
  }

  // Every reference goes to the BS stage's output: the accumulator shifted
  // down by the truncation and, per channel, multiplied with a floor or a
  // round-half-up shift (each reference becomes two). Then the addend, with
  // a floor or a round-half-up converter, and the ReLU.
  // (A lookup-table layer always takes the per-channel multiplier.)
  if (rq.mul.empty())
    for (Ref& r : refs)
      for (auto& v : r.acc) v >>= rq.truncate;
  if (!rq.mul.empty()) {
    std::vector<Ref> split;
    for (const Ref& r : refs)
      // (floor, half up, half to even: a tie in the BS stage, measured, goes
      // to even: 2832 * 2560 / 2^14 = 442.5 gave 442)
      for (int rounded = 0; rounded < 3; ++rounded) {
        static const char* bs_names[] = {"bs-floor", "bs-round", "bs-even"};
        Ref o{r.name + (r.name.empty() ? "" : "+") + bs_names[rounded], r.acc};
        for (size_t i = 0; i < n_out; ++i) {
          // (a split PReLU shifts a negative value 14 further: Requant;
          // factors per output row / column take their set's multipliers)
          int64_t mul = rq.mul[i % d.out_c];
          if (!d.row_scale.empty() || !d.col_scale.empty()) {
            const float f = regionFactor(d, i);
            const size_t k = size_t(std::find(rq.set_factor.begin(), rq.set_factor.end(), f) - rq.set_factor.begin());
            mul = rq.set_mul.at(k)[i % d.out_c];
          }
          const int64_t v = (o.acc[i] >> rq.truncate) * mul;
          const unsigned sh = v < 0 ? rq.bs_neg_shift : rq.bs_shift;
          int64_t q = (v + (rounded && sh ? (int64_t(1) << (sh - 1)) : 0)) >> sh;
          if (rounded == 2 && sh && (v & ((int64_t(1) << sh) - 1)) == (int64_t(1) << (sh - 1)) && (q & 1)) --q;
          o.acc[i] = q;
        }
        split.push_back(std::move(o));
      }
    refs = std::move(split);
  }
  if (cs.add) {
    std::vector<Ref> split;
    for (const Ref& r : refs)
      // The hardware rounds this converter half to even (measured); floor and
      // half up stay as references that show the difference.
      for (int mode = 0; mode < 3; ++mode) {
        static const char* names[] = {"ew-floor", "ew-round", "ew-even"};
        Ref o{r.name + (r.name.empty() ? "" : "+") + names[mode], r.acc};
        const unsigned sh = rq.add_shift;
        for (size_t i = 0; i < n_out; ++i) {
          const int64_t a = (int64_t(addend[i]) - 128 + rq.add_offset) * int64_t(rq.add_scale);
          int64_t q = a >> sh;  // floor
          if (sh) {
            const int64_t rem = a - (q << sh), half = int64_t(1) << (sh - 1);
            if (mode == 1 && rem >= half) ++q;                                  // half up
            if (mode == 2 && (rem > half || (rem == half && (q & 1)))) ++q;     // half to even
          }
          o.acc[i] += q;
        }
        split.push_back(std::move(o));
      }
    refs = std::move(split);
  }
  if (cs.relu)
    for (Ref& r : refs)
      for (auto& v : r.acc) v = std::max<int64_t>(v, 0);
  if (cs.prelu) {
    // a PReLU per channel: negatives times round(alpha_c 2^14) >> slope_shift
    std::vector<Ref> split;
    const unsigned ss = rq.slope_shift;
    for (const Ref& r : refs)
      for (int bnr = 0; bnr < 2; ++bnr) {
        Ref o{r.name + (bnr ? "+prelu-round" : "+prelu-floor"), r.acc};
        for (size_t i = 0; i < o.acc.size(); ++i)
          if (o.acc[i] < 0) {
            const int64_t m =
                std::min<int64_t>(32767, std::lround(std::ldexp(double(d.prelu[i % size_t(d.out_c)]), 14)));
            o.acc[i] = (o.acc[i] * m + (bnr && ss ? int64_t(1) << (ss - 1) : 0)) >> ss;
          }
        split.push_back(std::move(o));
      }
    refs = std::move(split);
  } else if (cs.act && rq.prelu_mul) {
    // int8 PReLU in the BN stage: negatives times prelu_mul >> prelu_shift,
    // floor or half up.
    std::vector<Ref> split;
    for (const Ref& r : refs)
      for (int bnr = 0; bnr < 2; ++bnr) {
        Ref o{r.name + (bnr ? "+prelu-round" : "+prelu-floor"), r.acc};
        for (auto& v : o.acc)
          if (v < 0)
            v = (v * int64_t(rq.prelu_mul) + (bnr && rq.prelu_shift ? int64_t(1) << (rq.prelu_shift - 1) : 0)) >>
                rq.prelu_shift;
        split.push_back(std::move(o));
      }
    refs = std::move(split);
  } else if (cs.act) {
    // BN multiply (floor / half up), table interpolation (floor / half up),
    // and the table output saturated to int16 or not.
    const rcdl::npu::LutTable& T = conv.lutTable();
    auto lutEval = [&](int64_t x, bool round_interp) -> int64_t {
      auto interp = [&](const std::vector<int16_t>& t, int64_t off) -> int64_t {
        const int64_t idx = off >> 5, frac = off & 31;
        if (idx >= 512) return t[512];
        const int64_t dt = int64_t(t[size_t(idx) + 1]) - t[size_t(idx)];
        return t[size_t(idx)] + ((dt * frac + (round_interp ? 16 : 0)) >> 5);
      };
      if (x < -16384) return T.le[0] + (((x + 16384) * int64_t(T.le_uflow_scale)) >> T.le_uflow_shift);
      if (x <= 0) return interp(T.le, x + 16384);
      if (x <= 16384) return interp(T.lo, x);
      return T.lo[512] + (((x - 16384) * int64_t(T.lo_oflow_scale)) >> T.lo_oflow_shift);
    };
    std::vector<Ref> split;
    for (const Ref& r : refs) {
      if (r.name.find("bs-floor") != std::string::npos) continue;  // BS rounds half up (measured)
      for (int bnr = 0; bnr < 2; ++bnr)
        for (int ir = 0; ir < 2; ++ir)
          for (int sat = 0; sat < 2; ++sat) {
            Ref o{r.name + (bnr ? "+bn-round" : "+bn-floor") + (ir ? "+lut-round" : "+lut-floor") +
                      (sat ? "+sat16" : ""),
                  r.acc};
            for (auto& v : o.acc) {
              const int64_t u =
                  (v * int64_t(rq.bn_mul) + (bnr && rq.bn_shift ? int64_t(1) << (rq.bn_shift - 1) : 0)) >>
                  rq.bn_shift;
              int64_t y = lutEval(u, ir != 0);
              if (sat) y = std::min<int64_t>(32767, std::max<int64_t>(-32768, y));
              v = y;
            }
            split.push_back(std::move(o));
          }
    }
    refs = std::move(split);
  }
  auto mOf = [&](int oc) {
    return double(d.input.scale) * (cs.perch ? d.weight_scales[oc] : d.weight.scale) / d.output.scale;
  };
  // mismatches[ref][0 = requant floor, 1 = half up, 2 = half to even]
  std::vector<std::array<size_t, 3>> mis(refs.size(), {0, 0, 0});
  size_t worst_float = 0, first_bad = SIZE_MAX;
  for (size_t i = 0; i < n_out; ++i) {
    for (size_t r = 0; r < refs.size(); ++r) {
      const int64_t a = refs[r].acc[i];
      const int64_t prod = a * int64_t(rq.scale);
      const uint8_t hf = clampQ((prod >> rq.shift) + rq.offset);
      const uint8_t hr =
          clampQ(((prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift) + rq.offset);
      mis[r][0] += out[i] != hf;
      {
        int64_t q = prod >> rq.shift;
        if (rq.shift) {
          const int64_t rem = prod - (q << rq.shift), half = int64_t(1) << (rq.shift - 1);
          if (rem > half || (rem == half && (q & 1))) ++q;
        }
        mis[r][2] += out[i] != clampQ(q + rq.offset);
      }
      if (out[i] != hr) {
        ++mis[r][1];
        if (r == refs.size() - 1 && first_bad == SIZE_MAX) first_bad = i;
      }
    }
    double y = accf[i] * mOf(int(i % d.out_c)) * regionFactor(d, i);  // in output steps
    if (cs.add) y += (double(addend[i]) - d.addend.zero_point) * d.addend.scale / d.output.scale;
    if (cs.relu) y = std::max(y, 0.0);
    if (cs.prelu && y < 0) y *= double(d.prelu[i % size_t(d.out_c)]);
    if (cs.act) {
      const double xr = y * d.output.scale;  // the convolution's real value
      const double sg = 1.0 / (1.0 + std::exp(-xr));
      double f = xr * sg;
      switch (cs.act) {
        case 2: f = sg; break;
        case 4: f = xr * std::min(1.0, std::max(0.0, xr / 6 + 0.5)); break;
        case 5: f = std::min(1.0, std::max(0.0, 0.2 * xr + 0.5)); break;
        case 6: f = xr >= 0 ? xr : 0.1 * xr; break;
        case 7: f = 0.5 * xr * (1 + std::erf(xr / std::sqrt(2.0))); break;
        case 8: f = std::tanh(xr); break;
        case 9: f = xr * std::tanh(std::log1p(std::exp(xr))); break;
        case 10: f = xr >= 0 ? xr : std::exp(xr) - 1; break;
        case 11: f = std::min(6.0, std::max(0.0, xr)); break;
        default: break;
      }
      y = (f * d.post_mul + d.post_add) / d.output.scale;
    }
    const uint8_t fr = clampQ(std::llround(y) + d.output.zero_point - 128);
    const size_t ferr = size_t(std::abs(int(out[i]) - int(fr)));
    if (diag && (cs.act || cs.prelu) && ferr > worst_float)
      std::printf("  [diag] i=%zu oc=%zu acc=%.0f real=%.4f npu=%u float=%u model=%lld\n", i, i % d.out_c, accf[i],
                  accf[i] * mOf(int(i % d.out_c)) * d.output.scale, out[i], fr, (long long)refs.back().acc[i]);
    worst_float = std::max(worst_float, ferr);
  }
  size_t saturated = 0;
  for (uint8_t v : out) saturated += (v == 0 || v == 255);

  double wall_us = 0, npu_us = 0, npu_min = 1e30;
  if (iters > 0) {
    std::vector<uint8_t> tmp(n_out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      if (cs.dmabuf) {
        conv.run();
        conv.readOutput(tmp.data());
      } else {
        conv.run(in.data(), tmp.data());
      }
      npu_us += conv.lastNpuUs();
      npu_min = std::min(npu_min, conv.lastNpuUs());
    }
    wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
              iters;
    npu_us /= iters;
  }

  // RK3576: the output stage clamps the requantized value at 0 before adding
  // its offset, so the backend adds lift_acc to the accumulator and lowers the
  // offset by lift_out. Model that exactly on the plain path.
  bool lift_exact = false;
  if (rq.lift_out != 0 && rq.truncate == 0 && !cs.act && !cs.prelu) {
    if (cs.add && rq.mul.empty() && rq.lift_acc != 0) {
      // Fused addend converted into the BS output unit (EW stage rounds half
      // to even, measured), then the accumulator lift and the output converter.
      for (int ew_mode = 0; ew_mode < 3 && !lift_exact; ++ew_mode) {
        size_t bad = 0;
        for (size_t i = 0; i < n_out; ++i) {
          const int64_t a = (int64_t(addend[i]) - 128 + rq.add_offset) * int64_t(rq.add_scale);
          const unsigned sh = rq.add_shift;
          int64_t qa = a >> sh;
          if (sh) {
            const int64_t rem = a - (qa << sh), half = int64_t(1) << (sh - 1);
            if (ew_mode == 1 && rem >= half) ++qa;
            if (ew_mode == 2 && (rem > half || (rem == half && (qa & 1)))) ++qa;
          }
          const int64_t prod = (acc_raw[i] + rq.lift_acc + qa) * int64_t(rq.scale);
          int64_t q = (prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift;
          if (q < 0) q = 0;
          if (cs.relu && q < rq.lift_out) q = rq.lift_out;
          q += rq.offset - rq.lift_out;
          if (out[i] != clampQ(q)) ++bad;
        }
        if (bad == 0) { lift_exact = true; if (diag) std::printf("  hw-lift-add (ew mode %d)\n", ew_mode); }
        else if (diag && ew_mode == 2) std::printf("  hw-lift-add mismatches %zu / %zu\n", bad, n_out);
      }
    } else if (!cs.add && rq.mul.empty() && rq.lift_acc != 0) {
      size_t bad = 0;
      for (size_t i = 0; i < n_out; ++i) {
        const int64_t prod = (acc_raw[i] + rq.lift_acc) * int64_t(rq.scale);
        int64_t q = (prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift;
        if (q < 0) q = 0;
        if (cs.relu && q < rq.lift_out) q = rq.lift_out;
        q += rq.offset - rq.lift_out;
        if (out[i] != clampQ(q)) ++bad;
      }
      lift_exact = bad == 0;
      if (diag && !lift_exact) std::printf("  hw-lift mismatches %zu / %zu\n", bad, n_out);
    } else if (!cs.add && !rq.set_factor.empty() && rq.set_mul.size() == rq.set_factor.size() &&
               rq.lift_acc_set.size() == rq.set_factor.size()) {
      for (int bs_mode = 0; bs_mode < 3 && !lift_exact; ++bs_mode) {
        size_t bad = 0;
        for (size_t i = 0; i < n_out; ++i) {
          const int oc = int(i % size_t(d.out_c));
          const float f = regionFactor(d, i);
          const size_t k = size_t(std::find(rq.set_factor.begin(), rq.set_factor.end(), f) - rq.set_factor.begin());
          if (k >= rq.set_mul.size() || size_t(oc) >= rq.set_mul[k].size() ||
              size_t(oc) >= rq.lift_acc_set[k].size()) { ++bad; continue; }
          const int64_t a = acc_raw[i] + rq.lift_acc_set[k][size_t(oc)];
          const int64_t v0 = a * int64_t(rq.set_mul[k][size_t(oc)]);
          const unsigned sh = rq.bs_shift;
          int64_t v;
          if (bs_mode == 0) v = v0 >> sh;
          else if (bs_mode == 1) v = (v0 + (sh ? (int64_t(1) << (sh - 1)) : 0)) >> sh;
          else {
            int64_t q = v0 >> sh;
            if (sh) {
              const int64_t rem = v0 - (q << sh), half = int64_t(1) << (sh - 1);
              if (rem > half || (rem == half && (q & 1))) ++q;
            }
            v = q;
          }
          const int64_t prod = v * int64_t(rq.scale);
          int64_t q = (prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift;
          if (q < 0) q = 0;
          if (cs.relu && q < rq.lift_out) q = rq.lift_out;
          q += rq.offset - rq.lift_out;
          if (out[i] != clampQ(q)) ++bad;
        }
        if (bad == 0) { lift_exact = true; if (diag) std::printf("  hw-lift-region (bs mode %d)\n", bs_mode); }
        else if (diag && bs_mode == 0) std::printf("  hw-lift-region mismatches %zu / %zu\n", bad, n_out);
      }
    } else if (!cs.add && !rq.mul.empty() && rq.lift_acc_ch.size() == size_t(d.out_c)) {
      for (int bs_mode = 0; bs_mode < 3; ++bs_mode) {
        size_t bad = 0;
        for (size_t i = 0; i < n_out; ++i) {
          const int oc = int(i % size_t(d.out_c));
          const int64_t a = acc_raw[i] + rq.lift_acc_ch[size_t(oc)];
          const int64_t v0 = a * int64_t(rq.mul[size_t(oc)]);
          const unsigned sh = rq.bs_shift;
          int64_t v;
          if (bs_mode == 0) v = v0 >> sh;
          else if (bs_mode == 1) v = (v0 + (sh ? (int64_t(1) << (sh - 1)) : 0)) >> sh;
          else {
            int64_t q = v0 >> sh;
            if (sh) {
              const int64_t rem = v0 - (q << sh), half = int64_t(1) << (sh - 1);
              if (rem > half || (rem == half && (q & 1))) ++q;
            }
            v = q;
          }
          const int64_t prod = v * int64_t(rq.scale);
          int64_t q = (prod + (rq.shift ? (int64_t(1) << (rq.shift - 1)) : 0)) >> rq.shift;
          if (q < 0) q = 0;
          if (cs.relu && q < rq.lift_out) q = rq.lift_out;
          q += rq.offset - rq.lift_out;
          if (out[i] != clampQ(q)) ++bad;
        }
        if (bad == 0) { lift_exact = true; if (diag) std::printf("  hw-lift-pc (bs mode %d)\n", bs_mode); break; }
        if (diag && bs_mode == 0) std::printf("  hw-lift-pc mismatches %zu / %zu\n", bad, n_out);
      }
    }
  }
  bool prelu_exact = false;
  if (cs.prelu) {
    // RK3576 int8 PReLU (BN-stage PReLU with the vendor's fixed-point path):
    //   P = acc * C (C Q14 per-channel, 1.0 per-tensor)
    //   P >= 0: a = rdivEven(P, 2^14)
    //   P <  0: T = rdivEven(P, 2^16); a = rdivEven(T * slope_q14, 2^12)
    //   out = rdivEven(a * scale, 2^shift) + offset
    size_t bad = 0;
    for (size_t i = 0; i < n_out; ++i) {
      const size_t oc = i % size_t(d.out_c);
      const int64_t mul = rq.mul.empty() ? 16384 : int64_t(rq.mul[oc]);
      const int64_t sl = std::max<int64_t>(
          -32768, std::min<int64_t>(32767, std::lround(std::ldexp(double(d.prelu[oc]), 14))));
      const int64_t P = acc_raw[i] * mul;
      int64_t a;
      if (P >= 0)
        a = rdivEven(P, int64_t(1) << 14);
      else {
        const int64_t T = rdivEven(P, int64_t(1) << 16);
        a = rdivEven(T * sl, int64_t(1) << 12);
      }
      const int64_t q = rdivEven(a * int64_t(rq.scale), int64_t(1) << rq.shift);
      if (out[i] != clampQ(q + rq.offset)) ++bad;
    }
    prelu_exact = bad == 0;
    if (diag && !prelu_exact) std::printf("  hw-prelu mismatches %zu / %zu\n", bad, n_out);
  }
  bool exact = false;
  std::string matched;
  for (size_t r = 0; r < refs.size(); ++r)
    for (int k = 0; k < 3; ++k)
      if (mis[r][k] == 0) {
        exact = true;
        if (!matched.empty()) matched += ",";
        static const char* fin[] = {"floor", "round", "even"};
        matched += refs[r].name + (refs[r].name.empty() ? "" : "+") + fin[k];
      }
  if (!exact && lift_exact) {
    exact = true;
    matched = "hw-lift";
  }
  if (!exact && prelu_exact) {
    exact = true;
    matched = "hw-prelu";
  }
  const size_t float_tol = cs.pix ? 2 : 1;
  const bool pass = exact && worst_float <= float_tol && deterministic && plain_diff == 0;
  if (cs.act) std::printf("[bn %u>>%u] ", rq.bn_mul, rq.bn_shift);
  char geo[48], pack[64] = "";
  if (kh == cs.k && d.strideH() == cs.stride)
    std::snprintf(geo, sizeof geo, "k%d s%d", cs.k, cs.stride);
  else
    std::snprintf(geo, sizeof geo, "k%dx%d s%dx%d", kh, cs.k, d.strideH(), cs.stride);
  if (conv.inputRowPack() > 1 || conv.outputRowPack() > 1) {
    const Conv2dDesc& n = conv.npuDesc();
    std::snprintf(pack, sizeof pack, " pack%d:%d(k%dx%d s%d)", conv.inputRowPack(), conv.outputRowPack(), n.kernel_h,
                  n.kernel_w, n.strideH());
  }
  std::printf("%-15s %4dx%-4d c%-3d->%-3d %s p%d%s%s%s  tasks %-3d  rq %u>>%u%+d t%u  ", cs.name, cs.h, cs.w, cs.c,
              d.out_c, geo, cs.pad, cs.depthwise ? " dw" : "", cs.pix ? (cs.pix == 4 ? " px4" : " px3") : "", pack,
              conv.taskCount(), rq.scale, rq.shift, rq.offset, rq.truncate);
  if (exact) {
    std::printf("exact (%s)", matched.c_str());
  } else {
    std::printf("mismatch");
    for (size_t r = 0; r < refs.size(); ++r)
      std::printf(" %s%sfloor %zu round %zu even %zu", refs[r].name.c_str(), refs[r].name.empty() ? "" : ":",
                  mis[r][0], mis[r][1], mis[r][2]);
    std::printf(" / %zu", n_out);
  }
  if (packed) std::printf("  %s", plain_diff ? "PACKED != PLAIN" : "== plain");
  std::printf("  |npu-float|<=%zu  sat %.1f%%  %s%s", worst_float, 100.0 * double(saturated) / double(n_out),
              deterministic ? "" : "NONDETERMINISTIC ", pass ? "PASS" : "FAIL");
  if (iters > 0) std::printf("  npu %.0f us (min %.0f), run %.0f us", npu_us, npu_min, wall_us);
  if (!how.empty()) std::printf("  [%s]", how.c_str());
  std::printf("\n");
  if (cs.pix && (diag || dump)) {
    const auto& pc = conv.pixelConvert();
    std::printf("  pixel convert:");
    for (int c = 0; c < cs.pix; ++c)
      std::printf(" [%u>>%u%+d]", pc.scale[c], pc.shift[c], pc.offset[c]);
    std::printf("  input q scale %g zp %d\n", d.input.scale, d.input.zero_point);
  }
  if (!pass && diag) {
    const auto& acc = refs.back().acc;
    // Where do the NPU values agree with the reference? Per 16-channel group
    // and per output row; plus how many were never written (zeroed memory
    // reads back as 128) and whether the second run differed.
    const int OH = d.outH(), OW = d.outW(), OC = d.out_c;
    std::vector<size_t> g_ok((OC + 15) / 16), g_n((OC + 15) / 16), r_ok(OH), r_n(OH);
    size_t untouched = 0, differ = 0;
    for (int y = 0; y < OH; ++y)
      for (int x = 0; x < OW; ++x)
        for (int oc = 0; oc < OC; ++oc) {
          const size_t i = (size_t(y) * OW + x) * OC + oc;
          const int64_t prod = (acc[i] >> rq.truncate) * int64_t(rq.scale);
          const uint8_t hr = clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset);
          const bool ok = std::abs(int(out[i]) - int(hr)) <= 1;
          g_ok[oc / 16] += ok; ++g_n[oc / 16];
          r_ok[y] += ok; ++r_n[y];
          untouched += out[i] == 128;
          differ += out[i] != out2[i];
        }
    std::printf("  within 1 of hw-round by channel group:");
    for (size_t g = 0; g < g_ok.size(); ++g) std::printf(" %zu%%", 100 * g_ok[g] / g_n[g]);
    std::printf("\n  by output row:");
    for (int y = 0; y < OH; ++y) std::printf(" %zu", 100 * r_ok[y] / r_n[y]);
    std::printf("\n  values == 128: %zu / %zu, run1 != run2: %zu\n", untouched, n_out, differ);
    std::printf("  y=0 x=0..3 oc=0..7 npu/ref:");
    for (int x = 0; x < 4; ++x)
      for (int oc = 0; oc < 8; ++oc) {
        const size_t i = size_t(x) * OC + oc;
        const int64_t prod = (acc[i] >> rq.truncate) * int64_t(rq.scale);
        std::printf(" %u/%u", out[i], clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset));
      }
    std::printf("\n");
    // By output column too (border columns show padding / stride problems).
    std::vector<size_t> c_ok(OW), c_n(OW);
    for (int y = 0; y < OH; ++y)
      for (int x = 0; x < OW; ++x)
        for (int oc = 0; oc < OC; ++oc) {
          const size_t i = (size_t(y) * OW + x) * OC + oc;
          const int64_t prod = (acc[i] >> rq.truncate) * int64_t(rq.scale);
          const uint8_t hr = clampQ(((prod + (int64_t(1) << (rq.shift - 1))) >> rq.shift) + rq.offset);
          c_ok[x] += std::abs(int(out[i]) - int(hr)) <= 1; ++c_n[x];
        }
    std::printf("  by output column:");
    for (int x = 0; x < OW; ++x) std::printf(" %zu", 100 * c_ok[x] / c_n[x]);
    std::printf("\n");
  }
  if (!pass && first_bad != SIZE_MAX) {
    const size_t px = first_bad / d.out_c, oc = first_bad % d.out_c;
    std::printf("  first mismatch at y=%zu x=%zu oc=%zu: npu %u, acc %lld (raw %lld, mul %u)\n", px / d.outW(),
                px % d.outW(), oc, out[first_bad], (long long)refs.back().acc[first_bad],
                (long long)acc_raw[first_bad], rq.mul.empty() ? 0u : rq.mul[oc]);
  }
  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  std::string device_path, only;
  int core = 0, iters = 0;
  bool dump = false, diag = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--device") device_path = next();
    else if (a == "--core") core = std::atoi(next().c_str());
    else if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--case") only = next();
    else if (a == "--dump-regcmd") dump = true;
    else if (a == "--diag") diag = true;
    else if (a == "--heap") g_heap = next();
    else if (a == "--no-pack") g_pack = false;
    else {
      std::fprintf(stderr, "usage: %s [--device PATH] [--core N] [--iters N] [--case NAME] [--dump-regcmd] "
                   "[--heap NAME|none] [--no-pack]\n",
                   argv[0]);
      return 2;
    }
  }
  try {
    Device dev = Device::open(device_path);
    const uint32_t v = dev.driverVersion();
    std::printf("npu: %s, rknpu driver %u.%u.%u, iommu %s, core %d\n", dev.path().c_str(), v / 10000,
                (v / 100) % 100, v % 100, dev.iommu() ? "on" : "off", core);
    int failed = 0, ran = 0;
    std::vector<Case> cases(std::begin(kCases), std::end(kCases));
    for (const Case& cs : deconvCases()) cases.push_back(cs);
    for (const Case& cs : tokenCases()) cases.push_back(cs);
    for (const Case& cs : cases) {
      if (!only.empty() && only != cs.name) continue;
      ++ran;
      try {
        if (!runCase(dev, cs, core, iters, dump, diag)) ++failed;
      } catch (const std::exception& e) {
        ++failed;
        std::printf("%-15s ERROR %s\n", cs.name, e.what());
      }
    }
    std::printf("%d/%d passed\n", ran - failed, ran);
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

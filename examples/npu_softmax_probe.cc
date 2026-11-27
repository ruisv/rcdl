// SPDX-License-Identifier: Apache-2.0
//
// The DPU's min / max across channels (DATA_CUBE_HEIGHT.MINMAX_CTL), the
// first stage of a softmax on the NPU (the vendor runtime's attention takes
// each query's maximum over its keys this way). Feeds K channels of M pixels
// of fp16 and prints what one atom of output holds against each pixel's
// maximum, overall and per lane (channel mod 8).
//
//   npu_softmax_probe [--core N] [--minmax V] [--fmt 0x...] [--rdma 0x...] [--fmode 0x...]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/eltwise.h"

using namespace rcdl::npu;

int main(int argc, char** argv) {
  int core = 0, K = 200, M = 128;
  uint32_t minmax = 7, fmt = 0x24000001, rdma = 0x17841, fmode = 0, pend = 0xfbff, shift = 0x40000000;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    const uint32_t v = uint32_t(std::strtoul(argv[i + 1], nullptr, 0));
    if (a == "--core") core = int(v);
    else if (a == "--minmax") minmax = v;
    else if (a == "--fmt") fmt = v;
    else if (a == "--rdma") rdma = v;
    else if (a == "--fmode") fmode = v;
    else if (a == "--pend") pend = v;
    else if (a == "--shift") shift = v;
    else if (a == "--k") K = int(v);
    else if (a == "--m") M = int(v);
  }
  try {
    Device dev = Device::open();
    DpuOpDesc d;
    d.c = K, d.h = 1, d.w = M;
    d.data_format = fmt;
    d.rdma_mode = rdma;
    // SURF_LEN: the vendor runtime writes 16 for 128 pixels and 9 for 68,
    // ceil(W / 8) (fmode 0 = that).
    d.feature_mode = fmode ? fmode : 0x020001e5u | (uint32_t((M + 7) / 8) << 9);
    d.minmax = minmax;
    d.offset_pend = pend;
    d.out_shift = shift;
    d.out_scale = 1;
    d.reduce = true;
    DpuOp op(dev, d, core);
    Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core));
    Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 3.f);
    uint16_t* ip = in.as<uint16_t>();
    std::vector<float> x(size_t(K) * M);
    const int G = (K + 7) / 8;
    for (int c = 0; c < G * 8; ++c)
      for (int m = 0; m < M; ++m) {
        const float v = c < K ? fromHalf(toHalf(nd(rng) - (m % 3) * 5.f)) : -60000.f;
        ip[(size_t(c / 8) * M + m) * 8 + c % 8] = toHalf(v);
        if (c < K) x[size_t(c) * M + m] = v;
      }
    uint16_t* op_ = out.as<uint16_t>();
    for (size_t k = 0; k < op.outputBytes() / 2; ++k) op_[k] = 0x7e00;
    in.syncToDevice();
    out.syncToDevice();
    op.bindInput(&in);
    op.bindOutput(&out);
    op.run();
    out.syncFromDevice();
    int ok_all = 0, ok_lane = 0;
    for (int m = 0; m < M; ++m) {
      float mx = -1e30f, lane[8];
      for (int j = 0; j < 8; ++j) lane[j] = -1e30f;
      for (int c = 0; c < K; ++c) mx = std::max(mx, x[size_t(c) * M + m]), lane[c % 8] = std::max(lane[c % 8], x[size_t(c) * M + m]);
      int a = 1, l = 1;
      for (int j = 0; j < 8; ++j) {
        const float got = fromHalf(op_[size_t(m) * 8 + j]);
        a &= got == mx;
        l &= got == lane[j];
      }
      ok_all += a, ok_lane += l;
      if (m < 3) {
        std::printf("px %d: max %g lanes", m, mx);
        for (int j = 0; j < 8; ++j) std::printf(" %g", lane[j]);
        std::printf("\n      got");
        for (int j = 0; j < 8; ++j) std::printf(" %g(0x%04x)", fromHalf(op_[size_t(m) * 8 + j]), op_[size_t(m) * 8 + j]);
        std::printf("\n");
      }
    }
    // Packed: one value per pixel, pixel m at element m.
    int ok_packed = 0;
    for (int m = 0; m < M; ++m) {
      float mx = -1e30f;
      for (int c = 0; c < K; ++c) mx = std::max(mx, x[size_t(c) * M + m]);
      ok_packed += fromHalf(op_[m]) == mx;
    }
    std::printf("minmax %u fmt 0x%x rdma 0x%x fmode 0x%x: every lane = the max on %d/%d pixels, lane max on %d/%d, "
                "packed max on %d/%d\n", minmax, fmt, rdma, fmode, ok_all, M, ok_lane, M, ok_packed, M);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

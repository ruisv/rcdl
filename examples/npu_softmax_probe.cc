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
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../src/npu/half.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/eltwise.h"

using namespace rcdl::npu;

// A softmax over the channels of [K][1][M] fp16 (each pixel's K values),
// stage by stage:
//   mx = max over the channels (DPU MINMAX_CTL, packed: one value per pixel)
//   d  = conv(mx; -1) + x        (the packed values read as one-element pixels)
//   e  = exp(d) through the table (a 1x1 depthwise convolution: d / 2, e^(2t);
//        its integers in steps of 2^-14)
//   z  = conv(e; 2^-14)          the sums (16 channels)
//   r  = 1 / z: 0x7800 - bits(z) (int16), then three Newton steps r (2 - z r)
//   p  = conv(r; 2^-14 / 8 on each of its 8 equal lanes) * e
// With `masked`, every third channel is -inf: an attention's mask.
int runSoftmax(const Device& dev, int K, int M, int core, bool masked) {
  std::mt19937 rng(11 + K + M);
  std::normal_distribution<float> nd(0.f, 3.f);
  const int G = (K + 7) / 8;
  auto buf = [&](size_t n) {
    Buffer b(dev, n + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
    b.syncToDevice();
    return b;
  };
  Buffer X = buf(size_t(G) * 16 * M);
  std::vector<float> x(size_t(K) * M);
  uint16_t* xp = X.as<uint16_t>();
  for (int c = 0; c < G * 8; ++c)
    for (int m = 0; m < M; ++m) {
      const float n = fromHalf(toHalf(nd(rng) + (m % 5) * 4.f - 8.f));
      const float v = c >= K ? 0.f : masked && c % 3 == 1 ? -INFINITY : n;  // (what a layer leaves in a last group's other lanes)
      xp[(size_t(c / 8) * M + m) * 8 + c % 8] = toHalf(v);
      if (c < K) x[size_t(c) * M + m] = v;
    }
  X.syncToDevice();
  auto conv = [&](int ic, int oc, float w, bool dw, bool add, bool mul, bool packed, Activation act = Activation::kNone,
                  float alpha = 0.f, float step = 0.f) {
    Conv2dDesc d;
    d.fp16 = true;
    d.in_h = 1, d.in_w = M, d.in_c = ic, d.out_c = oc;
    d.kernel_h = d.kernel_w = 1;
    d.depthwise = dw;
    d.add = add, d.add_mul = mul;
    d.packed_input = packed;
    d.activation = act, d.act_alpha = alpha, d.lut_out_step = step;
    std::vector<uint16_t> wv(dw ? size_t(oc) : size_t(oc) * ic, toHalf(w));
    std::vector<float> bias(size_t(oc), 0.f);
    return Conv2d(dev, d, reinterpret_cast<const uint8_t*>(wv.data()), reinterpret_cast<const int32_t*>(bias.data()),
                  core);
  };
  DpuOpDesc md;
  md.c = K, md.h = 1, md.w = M;
  md.data_format = 0x48000002, md.rdma_mode = 0x17841, md.minmax = 7, md.offset_pend = 0xfbff, md.out_scale = 1;
  md.out_shift = 0x40000000, md.reduce = true;
  DpuOp omax(dev, md, core);
  Buffer MX = buf(omax.outputBytes());
  Conv2d csub = conv(1, K, -1.f, false, true, false, true);
  Buffer D = buf(csub.outputBytes());
  Conv2d cexp = conv(K, K, 0.5f, true, false, false, false, Activation::kExp, 2.f, 1.f / 16384.f);
  Buffer E = buf(cexp.outputBytes());
  Conv2d csum = conv(K, 16, 1.f / 16384.f, false, false, false, false);
  Buffer Z = buf(csum.outputBytes());
  DpuOpDesc rd;
  rd.c = 8, rd.h = 1, rd.w = M;
  rd.data_format = 0x24000001, rd.rdma_mode = 0xf821, rd.bs_cfg = 0x42, rd.bs_mul = 0xffff0000;
  rd.bn_cfg = 0x20050, rd.bn_alu = 0x7800, rd.out_scale = 1;
  DpuOp orcp(dev, rd, core);
  std::vector<Buffer> R;
  for (int i = 0; i < 4; ++i) R.push_back(buf(size_t(16) * M));
  Buffer T = buf(size_t(16) * M);
  std::vector<DpuOp> newton;
  for (int it = 0; it < 3; ++it) {
    DpuOpDesc a;
    a.c = 8, a.h = 1, a.w = M, a.operand = true, a.ew_cfg = 0x108003c4;
    a.bs_cfg = 0x42, a.bs_mul = 0xbc000000;  // -z * r
    DpuOpDesc b = a;
    b.bs_cfg = 0x20050, b.bs_mul = 0, b.bs_alu = 0x40000000;  // (t + 2) * r
    newton.emplace_back(dev, a, core);
    newton.emplace_back(dev, b, core);
  }
  Conv2d cout = conv(8, K, 1.f / 131072.f, false, true, true, false);  // (8 equal lanes of r: 2^-14 / 8 each)
  Buffer Pb = buf(cout.outputBytes());
  omax.bindInput(&X), omax.bindOutput(&MX);
  csub.bindInput(&MX), csub.bindAddend(&X), csub.bindOutput(&D);
  cexp.bindInput(&D), cexp.bindOutput(&E);
  csum.bindInput(&E), csum.bindOutput(&Z);
  orcp.bindInput(&Z), orcp.bindOutput(&R[0]);
  for (int it = 0; it < 3; ++it) {
    newton[size_t(2 * it)].bindInput(&Z), newton[size_t(2 * it)].bindOperand(&R[size_t(it)]);
    newton[size_t(2 * it)].bindOutput(&T);
    newton[size_t(2 * it + 1)].bindInput(&T), newton[size_t(2 * it + 1)].bindOperand(&R[size_t(it)]);
    newton[size_t(2 * it + 1)].bindOutput(&R[size_t(it + 1)]);
  }
  cout.bindInput(&R[3]), cout.bindAddend(&E), cout.bindOutput(&Pb);
  omax.run();
  csub.run();
  cexp.run();
  csum.run();
  orcp.run();
  for (auto& o : newton) o.run();
  cout.run();
  for (Buffer* b : {&MX, &D, &E, &Z, &R[0], &R[3], &Pb}) b->syncFromDevice();
  const uint16_t* mx = MX.as<const uint16_t>();
  const uint16_t *dp = D.as<const uint16_t>(), *ep = E.as<const uint16_t>(), *zp = Z.as<const uint16_t>();
  const uint16_t *r0 = R[0].as<const uint16_t>(), *r3 = R[3].as<const uint16_t>(), *pp = Pb.as<const uint16_t>();
  double e_mx = 0, e_d = 0, e_e = 0, e_z = 0, e_r0 = 0, e_r = 0, e_p = 0, dot = 0, na = 0, nb = 0;
  auto at = [&](int c, int m) { return (size_t(c / 8) * M + m) * 8 + c % 8; };
  // (the maxima packed, one value a pixel; on an RK3576 one atom)
  const auto maxAt = [&](int m) { return double(fromHalf(mx[dev.isRk3576() ? m * 8 : m])); };
  for (int m = 0; m < M; ++m) {
    double mxv = -1e30, z = 0;
    for (int c = 0; c < K; ++c) mxv = std::max(mxv, double(x[size_t(c) * M + m]));
    if (std::fabs(maxAt(m) - mxv) > e_mx && std::getenv("SM_DIAG")) std::printf("  max: m %d got %g want %g\n", m, maxAt(m), mxv);
    e_mx = std::max(e_mx, std::fabs(maxAt(m) - mxv));
    double zn = 0;
    for (int c = 0; c < K; ++c) {
      const double dv = fromHalf(dp[at(c, m)]);
      if (std::isfinite(x[size_t(c) * M + m])) e_d = std::max(e_d, std::fabs(dv - (x[size_t(c) * M + m] - maxAt(m))));
      e_e = std::max(e_e, std::fabs(fromHalf(ep[at(c, m)]) / 16384.0 - std::exp(dv)));
      zn += fromHalf(ep[at(c, m)]) / 16384.0;
      z += std::exp(x[size_t(c) * M + m] - mxv);
    }
    const double zv = fromHalf(zp[size_t(m) * 8]);
    e_z = std::max(e_z, std::fabs(zv - zn) / zn);
    e_r0 = std::max(e_r0, std::fabs(fromHalf(r0[size_t(m) * 8]) * zv - 1.0));
    e_r = std::max(e_r, std::fabs(fromHalf(r3[size_t(m) * 8]) * zv - 1.0));
    for (int c = 0; c < K; ++c) {
      const double want = std::exp(x[size_t(c) * M + m] - mxv) / z, got = fromHalf(pp[at(c, m)]);
      if (std::fabs(got - want) > e_p && std::getenv("SM_DIAG"))
        std::printf("  worst so far: c %d m %d got %g want %g (e %g r %g)\n", c, m, got, want,
                    fromHalf(ep[at(c, m)]) / 16384.0, fromHalf(r3[size_t(m) * 8]));
      e_p = std::max(e_p, std::fabs(got - want));
      dot += got * want, na += got * got, nb += want * want;
    }
  }
  const double cs = dot / std::sqrt(na * nb + 1e-300);
  const bool ok = cs > 0.9999 && e_p < 0.01;  // (false for a NaN as well)
  std::printf("softmax K %3d M %4d%s | max %.1e  x-max %.1e  exp %.1e  sum %.1e  1/z %.3f -> %.1e | p max|err| %.2e "
              "cos %.7f  %s\n", K, M, masked ? " masked" : "", e_mx, e_d, e_e, e_z, e_r0, e_r, e_p, cs, ok ? "PASS" : "FAIL");
  return ok;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--softmax") {
    const int core = argc > 2 ? std::atoi(argv[2]) : 0;
    Device dev = Device::open();
    int ok = 0, n = 0;
    struct Shape {
      int K, M;
      bool masked = false;
    };
    std::vector<Shape> shapes = {{196, 128}, {196, 196}, {64, 400}, {400, 50}, {13, 7}, {145, 145}, {5, 40}, {8, 30}, {625, 300}, {64, 3000}, {196, 196, true}, {13, 7, true}, {8, 30, true}};
    if (argc > 4) shapes = {{std::atoi(argv[3]), std::atoi(argv[4]), argc > 5}};
    for (const auto& [K, M, masked] : shapes) {
      ++n;
      try {
        ok += runSoftmax(dev, K, M, core, masked);
      } catch (const std::exception& e) {
        std::printf("softmax K %d M %d ERROR %s\n", K, M, e.what());
      }
    }
    std::printf("%d/%d passed\n", ok, n);
    return ok == n ? 0 : 1;
  }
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
    Buffer in(dev, op.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
    Buffer out(dev, op.outputBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 3.f);
    uint16_t* ip = in.as<uint16_t>();
    std::vector<float> x(size_t(K) * M);
    const int G = (K + 7) / 8;
    for (int c = 0; c < G * 8; ++c)
      for (int m = 0; m < M; ++m) {
        const float v = c < K ? fromHalf(toHalf(nd(rng) - (m % 3) * 5.f)) : 0.f;  // (what a layer leaves in a last group's other lanes)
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
    // Aligned: an atom per pixel, the maximum in lane 0.
    int ok_lane0 = 0;
    for (int m = 0; m < M; ++m) {
      float mx = -1e30f;
      for (int c = 0; c < K; ++c) mx = std::max(mx, x[size_t(c) * M + m]);
      ok_lane0 += fromHalf(op_[size_t(m) * 8]) == mx;
    }
    std::printf("lane 0 of each atom = the max on %d/%d pixels\n", ok_lane0, M);
    // Packed: one value per pixel, pixel m at element m.
    int ok_packed = 0;
    for (int m = 0; m < M; ++m) {
      float mx = -1e30f;
      for (int c = 0; c < K; ++c) mx = std::max(mx, x[size_t(c) * M + m]);
      ok_packed += fromHalf(op_[m]) == mx;
    }
    std::printf("minmax %u fmt 0x%x rdma 0x%x fmode 0x%x: every lane = the max on %d/%d pixels, lane max on %d/%d, "
                "packed max on %d/%d\n", minmax, fmt, rdma, fmode, ok_all, M, ok_lane, M, ok_packed, M);
    // Stage 2 (--ecfg V): x + the packed maximum through the EW stage, the
    // operand read one value per pixel (ERDMA_CFG V), broadcast over the
    // channels if the hardware does that.
    const char* ecfg = std::getenv("ECFG");
    if (ecfg) {
      DpuOpDesc e;
      e.c = K, e.h = 1, e.w = M;
      e.ew_cfg = 0x108202c0;  // + the operand
      e.operand = true;
      e.packed_operand = true;
      e.erdma_cfg = uint32_t(std::strtoul(ecfg, nullptr, 0));
      DpuOp add(dev, e, core);
      Buffer y(dev, add.tensorBytes() + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
      y.syncToDevice();
      add.bindInput(&in);
      add.bindOperand(&out);
      add.bindOutput(&y);
      add.run();
      const uint16_t* yp = y.as<const uint16_t>();
      int good = 0, total = 0;
      for (int c = 0; c < K; ++c)
        for (int m = 0; m < M; ++m) {
          const float want = x[size_t(c) * M + m] + fromHalf(op_[m]);
          const float got = fromHalf(yp[(size_t(c / 8) * M + m) * 8 + c % 8]);
          good += std::fabs(got - want) <= 1e-3f * std::max(1.f, std::fabs(want));
          ++total;
        }
      std::printf("ERDMA_CFG 0x%x: x + max(pixel) on %d/%d elements; first: got %g want %g\n", e.erdma_cfg, good, total,
                  fromHalf(yp[0]), x[0] + fromHalf(op_[0]));
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

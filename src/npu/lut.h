// SPDX-License-Identifier: Apache-2.0
//
// The DPU's lookup table (LUT): an activation function applied in the EW
// stage, the way the vendor runtime runs a convolution followed by SiLU
// ("ConvExSwish") or by a sigmoid. Two 513-entry tables of int16 cover the
// input range: LE from -16384 to 0 and LO from 0 to 16384, in steps of 32
// (index select 5), values between entries interpolated. Past either end the
// output follows a slope from the last entry. The tables live in the DPU and
// stay loaded across tasks; a DPU-only task writes them.
//
// The tables here are RCDL's own: each function sampled over [-8, 8] (an
// input step of 2^-11), with a fixed output step per function. A layer maps
// its accumulator onto the input step and the output step onto its own
// quantization, so every layer with the same function shares one table.
#pragma once

#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "regs.h"

namespace rcdl::npu::detail {

enum LutFunction : int { kLutNone = 0, kLutSigmoid = 1, kLutSilu = 2 };

using LutSpec = LutTable;

constexpr int kLutEntries = 513;
constexpr int kLutStart = -16384, kLutEnd = 16384, kLutIndexSelect = 5;

/// Samples f over [-8, 8] (an input step of 2^-11) with output step
/// out_step; past 8 the output follows `hi_slope`, below -8 `lo_slope`,
/// both in real units per real unit.
inline LutSpec makeLut(const std::function<double(double)>& f, double out_step, double lo_slope, double hi_slope) {
  LutSpec s;
  s.in_step = 8.0 / 16384.0;  // 2^-11: [-16384, 16384] is [-8, 8]
  s.out_step = out_step;
  s.le.resize(kLutEntries);
  s.lo.resize(kLutEntries);
  for (int i = 0; i < kLutEntries; ++i) {
    const double xe = (kLutStart + (i << kLutIndexSelect)) * s.in_step;
    const double xo = (i << kLutIndexSelect) * s.in_step;
    s.le[i] = int16_t(std::lround(std::fmax(-32768.0, std::fmin(32767.0, f(xe) / s.out_step))));
    s.lo[i] = int16_t(std::lround(std::fmax(-32768.0, std::fmin(32767.0, f(xo) / s.out_step))));
  }
  // A slope of k real units per real unit is k * in_step / out_step table
  // units per input unit: scale / 2^13.
  auto slope = [&](double k, uint32_t& scale, uint32_t& shift) {
    const double v = k * s.in_step / s.out_step;
    if (v <= 0) return;
    shift = 13;
    scale = uint32_t(std::min(65535.0, std::round(v * 8192.0)));
  };
  slope(lo_slope, s.le_uflow_scale, s.le_uflow_shift);
  slope(hi_slope, s.lo_oflow_scale, s.lo_oflow_shift);
  return s;
}

inline LutSpec makeLut(int fn) {
  if (fn == kLutSilu)  // SiLU tops out near 8: 2^-12; past 8 it is x to within 0.003
    return makeLut([](double x) { return x / (1.0 + std::exp(-x)); }, 1.0 / 4096.0, 0.0, 1.0);
  return makeLut([](double x) { return 1.0 / (1.0 + std::exp(-x)); }, 1.0 / 32768.0, 0.0, 0.0);
}

/// Every table a process has asked for, by id (sigmoid and SiLU first).
struct LutRegistry {
  struct Entry {
    int act;
    float a, b;
    double step;  // the output step it was built with
    LutSpec spec;
    std::vector<float> table;  // Activation::kTable's values
  };
  std::mutex m;
  std::deque<Entry> e;  // stable addresses
  LutRegistry() {
    e.push_back({-1, 0, 0, 0, LutSpec()});
    e.push_back({int(Activation::kSigmoid), 0, 0, 1.0 / 32768.0, makeLut(kLutSigmoid)});
    e.push_back({int(Activation::kSilu), 0, 0, 1.0 / 4096.0, makeLut(kLutSilu)});
  }
  static LutRegistry& get() {
    static LutRegistry r;
    return r;
  }
};

/// The function, default output step and slopes past [-8, 8] of an
/// activation the table runs; false for one it does not.
inline bool lutFunction(Activation act, float a, float b, std::function<double(double)>& f, double& step, double& lo,
                        double& hi) {
  using A = Activation;
  const double i12 = 1.0 / 4096.0, i15 = 1.0 / 32768.0;
  lo = 0.0, hi = 1.0, step = i12;
  switch (act) {
    case A::kSigmoid:
      f = [](double x) { return 1.0 / (1.0 + std::exp(-x)); }, step = i15, hi = 0.0;
      return true;
    case A::kSilu:
      f = [](double x) { return x / (1.0 + std::exp(-x)); };
      return true;
    case A::kHardSwish:
      f = [](double x) { return x * std::fmin(1.0, std::fmax(0.0, x / 6.0 + 0.5)); };
      return true;
    case A::kHardSigmoid:
      f = [a, b](double x) { return std::fmin(1.0, std::fmax(0.0, a * x + b)); }, step = i15, hi = 0.0;
      return true;
    case A::kLeakyRelu:
      f = [a](double x) { return x >= 0 ? x : a * x; }, lo = a;
      return true;
    case A::kGelu:  // a = 1: the tanh form
      if (a == 1.f)
        f = [](double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); };
      else
        f = [](double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); };
      return true;
    case A::kTanh:
      f = [](double x) { return std::tanh(x); }, step = i15, hi = 0.0;
      return true;
    case A::kMish:
      f = [](double x) { return x * std::tanh(std::log1p(std::exp(x))); };
      return true;
    case A::kElu:
      f = [a](double x) { return x >= 0 ? x : a * (std::exp(x) - 1.0); };
      return true;
    case A::kExp:  // e^(a x) for x in [-8, 0] (a softmax's, after its maximum); 1 = 2^14 steps
      f = [a](double x) { return std::exp(double(a) * std::min(x, 0.0)); }, step = 1.0 / 16384.0, hi = 0.0;
      return true;
    case A::kClip:  // [a, b] within [-8, 8]
      f = [a, b](double x) { return std::fmin(double(b), std::fmax(double(a), x)); }, hi = 0.0;
      return true;
    default:
      return false;
  }
}

/// The table id of an activation (0: it needs none). `out_step` (an fp16
/// layer's, a power of two) replaces the function's default output step:
/// fp16 holds the table's integers, so a layer whose values reach past
/// 65504 steps takes a coarser one.
inline int lutIdFor(Activation act, float a, float b, double out_step = 0, const std::vector<float>* table = nullptr) {
  using A = Activation;
  if (act == A::kNone || act == A::kRelu) return kLutNone;
  if (out_step == 0) {
    if (act == A::kSigmoid) return kLutSigmoid;
    if (act == A::kSilu) return kLutSilu;
  }
  std::function<double(double)> f;
  double step, lo, hi;
  std::vector<float> values;
  if (act == A::kTable) {
    // values at the table's own points, -8 + k / 64
    if (!table || table->size() != 1025) throw Error(-1, "RCDL npu lut: a kTable activation needs its 1025 values");
    values = *table;
    f = [values](double x) {
      const long k = std::lround((x + 8.0) * 64.0);
      return double(values[size_t(std::min(1024L, std::max(0L, k)))]);
    };
    step = 1.0 / 4096.0, lo = std::max(0.f, a), hi = std::max(0.f, b);
  } else if (!lutFunction(act, a, b, f, step, lo, hi)) {
    return kLutNone;
  }
  if (out_step > 0) step = out_step;
  LutRegistry& r = LutRegistry::get();
  std::lock_guard<std::mutex> lk(r.m);
  for (size_t i = 1; i < r.e.size(); ++i)
    if (r.e[i].act == int(act) && r.e[i].a == a && r.e[i].b == b && r.e[i].step == step && r.e[i].table == values)
      return int(i);
  r.e.push_back({int(act), a, b, step, makeLut(f, step, lo, hi), values});
  return int(r.e.size() - 1);
}

inline const LutSpec& lutSpec(int fn) {
  LutRegistry& r = LutRegistry::get();
  std::lock_guard<std::mutex> lk(r.m);
  return r.e.at(size_t(fn)).spec;
}

/// The DPU-only task that writes a function's tables: the vendor runtime's
/// 1x1x16 pass-through (it needs a task for the register writes to run in)
/// reading and writing `scratch`, then both tables. Ends with the 4-word PC
/// tail. With fn kLutNone it writes no table: a no-op task (what a core
/// with nothing to do in a job of all three cores runs).
///
/// The table is written when the command processor fetches this task, not
/// when the task runs. It goes anywhere in a chain because a submission
/// runs without the driver's ping-pong mode (Device::submit): the processor
/// fetches a task only once the one before is done. With ping-pong on, a
/// load fetched during a layer that uses the table rewrote it under that
/// layer (the vendor runtime, which also submits without ping-pong, loads a
/// table before every layer that needs one).
inline std::vector<uint64_t> lutUploadWords(int fn, uint32_t scratch) {
  using namespace regs;
  std::vector<uint64_t> r;
  auto emit = [&](uint32_t reg, uint32_t value) {
    r.push_back((uint64_t(targetOf(reg) + 1) << 48) | (uint64_t(value) << 16) | reg);
  };
  emit(REG_DPU_S_POINTER, 0xe);
  emit(REG_DPU_RDMA_RDMA_S_POINTER, 0xe);
  emit(REG_DPU_FEATURE_MODE_CFG, 0x1e5);  // input from memory, output to memory
  emit(REG_DPU_DATA_FORMAT, 0);
  emit(REG_DPU_OFFSET_PEND, 0);
  emit(REG_DPU_DST_BASE_ADDR, scratch);
  emit(REG_DPU_DST_SURF_STRIDE, 0x10);
  emit(REG_DPU_DATA_CUBE_WIDTH, 0);
  emit(REG_DPU_DATA_CUBE_HEIGHT, 0);
  emit(REG_DPU_DATA_CUBE_NOTCH_ADDR, 0);
  emit(REG_DPU_DATA_CUBE_CHANNEL, 0xf000f);
  emit(REG_DPU_BS_CFG, 0x53);  // every stage bypassed
  emit(REG_DPU_BS_ALU_CFG, 0);
  emit(REG_DPU_BS_MUL_CFG, 0);
  emit(REG_DPU_BS_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_BS_OW_CFG, 0x2);
  emit(REG_DPU_BS_OW_OP, 0);
  emit(REG_DPU_WDMA_SIZE_0, 0xf);
  emit(REG_DPU_WDMA_SIZE_1, 0);
  emit(REG_DPU_BN_CFG, 0x53);
  emit(REG_DPU_BN_ALU_CFG, 0);
  emit(REG_DPU_BN_MUL_CFG, 0);
  emit(REG_DPU_BN_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_EW_CFG, 0x383);
  emit(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
  emit(REG_DPU_EW_CVT_SCALE_VALUE, 1);
  emit(REG_DPU_EW_RELUX_CMP_VALUE, 0);
  emit(REG_DPU_OUT_CVT_OFFSET, 0);
  emit(REG_DPU_OUT_CVT_SCALE, 1);
  emit(REG_DPU_OUT_CVT_SHIFT, 0);
  for (uint32_t reg = REG_DPU_EW_OP_VALUE_0; reg <= REG_DPU_EW_OP_VALUE_7; reg += 4) emit(reg, 0);
  emit(REG_DPU_SURFACE_ADD, 0x10);
  r.push_back((uint64_t(TARGET_DPU + 1) << 48) | 0x40c4);
  for (uint32_t reg = REG_DPU_LUT_ACCESS_CFG; reg <= REG_DPU_LUT_LO_SLOPE_SHIFT; reg += 4) emit(reg, 0);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH, 0);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, 0);
  emit(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, 0xf);
  emit(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, scratch);
  emit(REG_DPU_RDMA_RDMA_BRDMA_CFG, 0);
  emit(REG_DPU_RDMA_RDMA_BS_BASE_ADDR, 0);
  emit(REG_DPU_RDMA_RDMA_NRDMA_CFG, 0);
  emit(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, 0);
  emit(REG_DPU_RDMA_RDMA_ERDMA_CFG, 1);
  emit(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
  emit(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
  emit(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, 0x7801);
  emit(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, 0);
  emit(REG_DPU_RDMA_RDMA_SURF_NOTCH, 0);
  emit(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
  emit(REG_DPU_RDMA_RDMA_WEIGHT, 0x1010101);
  emit(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, 0);
  if (fn != kLutNone) {
    const LutSpec& s = lutSpec(fn);
    // Write access (bit 17), table 0 = LE, 1 = LO, from address 0.
    emit(REG_DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_CFG_LUT_ACCESS_TYPE(1) | DPU_LUT_ACCESS_CFG_LUT_TABLE_ID(0));
    for (int16_t v : s.le) emit(REG_DPU_LUT_ACCESS_DATA, uint32_t(int32_t(v)));
    emit(REG_DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_CFG_LUT_ACCESS_TYPE(1) | DPU_LUT_ACCESS_CFG_LUT_TABLE_ID(1));
    for (int16_t v : s.lo) emit(REG_DPU_LUT_ACCESS_DATA, uint32_t(int32_t(v)));
  }
  emit(REG_PC_BASE_ADDRESS, 0);
  emit(REG_PC_REGISTER_AMOUNTS, 0);
  r.push_back(0x0041000000000000ull);
  r.push_back((uint64_t(0x81) << 48) | (uint64_t(0x18) << 16) | REG_PC_OPERATION_ENABLE);  // DPU + DPU_RDMA
  return r;
}

/// The LUT registers of a task that applies function `fn`.
inline void emitLutConfig(std::vector<uint64_t>& r, int fn) {
  using namespace regs;
  auto emit = [&](uint32_t reg, uint32_t value) {
    r.push_back((uint64_t(targetOf(reg) + 1) << 48) | (uint64_t(value) << 16) | reg);
  };
  const LutSpec& s = lutSpec(fn);
  emit(REG_DPU_LUT_ACCESS_CFG, 0);
  emit(REG_DPU_LUT_ACCESS_DATA, 0);
  emit(REG_DPU_LUT_CFG, DPU_LUT_CFG_LUT_HYBRID_PRIORITY(1) | DPU_LUT_CFG_LUT_OFLOW_PRIORITY(1) |
                            DPU_LUT_CFG_LUT_LO_LE_MUX(2));
  emit(REG_DPU_LUT_INFO, DPU_LUT_INFO_LUT_LO_INDEX_SELECT(kLutIndexSelect) |
                             DPU_LUT_INFO_LUT_LE_INDEX_SELECT(kLutIndexSelect));
  emit(REG_DPU_LUT_LE_START, uint32_t(kLutStart));
  emit(REG_DPU_LUT_LE_END, 0);
  emit(REG_DPU_LUT_LO_START, 0);
  emit(REG_DPU_LUT_LO_END, uint32_t(kLutEnd));
  emit(REG_DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SCALE_LUT_LE_SLOPE_UFLOW_SCALE(s.le_uflow_scale));
  emit(REG_DPU_LUT_LE_SLOPE_SHIFT, DPU_LUT_LE_SLOPE_SHIFT_LUT_LE_SLOPE_UFLOW_SHIFT(s.le_uflow_shift));
  emit(REG_DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SCALE_LUT_LO_SLOPE_OFLOW_SCALE(s.lo_oflow_scale));
  emit(REG_DPU_LUT_LO_SLOPE_SHIFT, DPU_LUT_LO_SLOPE_SHIFT_LUT_LO_SLOPE_OFLOW_SHIFT(s.lo_oflow_shift));
}

}  // namespace rcdl::npu::detail

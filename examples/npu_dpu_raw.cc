// SPDX-License-Identifier: Apache-2.0
//
// One DPU task with every register given: a tool for finding out what a
// register setting does to the data (the transpose mode, a reduction, a
// conversion) before a layer is built on it.
//
//   npu_dpu_raw IN_BYTES OUT_BYTES [0xREG=0xVALUE ...] [--core N] [--fill i16|i8]
//
// The input is filled with its element indices (16-bit by default, 8-bit
// with --fill i8), the output with 0xff bytes; the source and destination
// addresses (DPU_RDMA SRC_BASE_ADDR 0x5018, DPU DST_BASE_ADDR 0x4020) point
// at them unless given. Registers start from a bypassed 16-bit copy of the
// whole input as one surface of 8 channels; each 0xREG=0xVALUE replaces one.
// The output's bytes go to stdout's file named by NPU_DPU_RAW_OUT
// (default dpu_raw_out.bin) for a script to decode.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/npu/regs.h"
#include "../src/npu/rknpu_abi.h"
#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

using namespace rcdl::npu;
using namespace rcdl::npu::regs;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: npu_dpu_raw IN_BYTES OUT_BYTES [0xREG=0xVALUE ...] [--core N] [--fill i16|i8]\n");
    return 2;
  }
  const size_t in_bytes = std::strtoul(argv[1], nullptr, 0), out_bytes = std::strtoul(argv[2], nullptr, 0);
  int core = 0;
  bool fill8 = false;
  std::map<uint32_t, uint32_t> set;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--core" && i + 1 < argc) {
      core = std::atoi(argv[++i]);
    } else if (a == "--fill" && i + 1 < argc) {
      fill8 = std::string(argv[++i]) == "i8";
    } else if (const size_t eq = a.find('='); eq != std::string::npos) {
      set[uint32_t(std::strtoul(a.substr(0, eq).c_str(), nullptr, 0))] =
          uint32_t(std::strtoul(a.substr(eq + 1).c_str(), nullptr, 0));
    }
  }
  try {
    Device dev = Device::open();
    Buffer in(dev, in_bytes + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
    Buffer out(dev, out_bytes + 4096, Buffer::kCacheable, coreMaskOf(core, dev));
    if (fill8)
      for (size_t k = 0; k < in_bytes; ++k) in.as<uint8_t>()[k] = uint8_t(k);
    else
      for (size_t k = 0; k < in_bytes / 2; ++k) in.as<uint16_t>()[k] = uint16_t(k);
    std::memset(out.as<uint8_t>(), 0xff, out_bytes + 4096);
    in.syncToDevice();
    out.syncToDevice();
    // A bypassed 16-bit copy: one surface, in_bytes / 16 pixels in a row.
    const uint32_t px = uint32_t(in_bytes / 16);
    std::vector<std::pair<uint32_t, uint32_t>> regs = {
        {REG_DPU_S_POINTER, 0xe}, {REG_DPU_RDMA_RDMA_S_POINTER, 0xe},
        {REG_DPU_FEATURE_MODE_CFG, 0x1e5}, {REG_DPU_DATA_FORMAT, 0x48000002}, {REG_DPU_OFFSET_PEND, 0},
        {REG_DPU_DST_BASE_ADDR, out.dmaAddr()}, {REG_DPU_DST_SURF_STRIDE, px << 4},
        {REG_DPU_DATA_CUBE_WIDTH, px - 1}, {REG_DPU_DATA_CUBE_HEIGHT, 0}, {REG_DPU_DATA_CUBE_NOTCH_ADDR, 0},
        {REG_DPU_DATA_CUBE_CHANNEL, 0x70007}, {REG_DPU_BS_CFG, 0x53}, {REG_DPU_BS_ALU_CFG, 0},
        {REG_DPU_BS_MUL_CFG, 0}, {REG_DPU_BS_RELUX_CMP_VALUE, 0}, {REG_DPU_BS_OW_CFG, 0x2}, {REG_DPU_BS_OW_OP, 0},
        {REG_DPU_WDMA_SIZE_0, 7}, {REG_DPU_WDMA_SIZE_1, px - 1}, {REG_DPU_BN_CFG, 0x53}, {REG_DPU_BN_ALU_CFG, 0},
        {REG_DPU_BN_MUL_CFG, 0}, {REG_DPU_BN_RELUX_CMP_VALUE, 0}, {REG_DPU_EW_CFG, 0x383},
        {REG_DPU_EW_CVT_OFFSET_VALUE, 0}, {REG_DPU_EW_CVT_SCALE_VALUE, 1}, {REG_DPU_EW_RELUX_CMP_VALUE, 0},
        {REG_DPU_OUT_CVT_OFFSET, 0}, {REG_DPU_OUT_CVT_SCALE, 0x10001}, {REG_DPU_OUT_CVT_SHIFT, 0},
        {REG_DPU_SURFACE_ADD, px << 4},
        {REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH, px - 1}, {REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, 0},
        {REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, 7}, {REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, in.dmaAddr()},
        {REG_DPU_RDMA_RDMA_BRDMA_CFG, 0}, {REG_DPU_RDMA_RDMA_BS_BASE_ADDR, 0}, {REG_DPU_RDMA_RDMA_NRDMA_CFG, 0},
        {REG_DPU_RDMA_RDMA_BN_BASE_ADDR, 0}, {REG_DPU_RDMA_RDMA_ERDMA_CFG, 1}, {REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0},
        {REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0}, {REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, 0x17849},
        {REG_DPU_RDMA_RDMA_SRC_DMA_CFG, 0}, {REG_DPU_RDMA_RDMA_SURF_NOTCH, 0}, {REG_DPU_RDMA_RDMA_PAD_CFG, 0},
        {REG_DPU_RDMA_RDMA_WEIGHT, 0x1010101}, {REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, 0},
    };
    for (auto& [r, v] : regs)
      if (auto it = set.find(r); it != set.end()) {
        v = it->second;
        set.erase(it);
      }
    for (auto& [r, v] : set) regs.emplace_back(r, v);  // (any others given, after the usual ones)
    TaskCommands t;
    for (auto& [r, v] : regs) t.words.push_back((uint64_t(targetOf(r) + 1) << 48) | (uint64_t(v) << 16) | r);
    t.words.push_back((uint64_t(0x101) << 48) | REG_PC_BASE_ADDRESS);
    t.words.push_back((uint64_t(0x101) << 48) | REG_PC_REGISTER_AMOUNTS);
    t.words.push_back(0x0041000000000000ull);
    t.words.push_back((uint64_t(0x81) << 48) | (uint64_t(0x18) << 16) | REG_PC_OPERATION_ENABLE);
    t.enable_mask = 0x18;
    t.int_mask = abi::kIntDpu;
    Program prog(dev, core);
    prog.append({t});
    prog.run();
    out.syncFromDevice();
    const char* path = std::getenv("NPU_DPU_RAW_OUT") ? std::getenv("NPU_DPU_RAW_OUT") : "dpu_raw_out.bin";
    FILE* f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    std::fwrite(out.as<uint8_t>(), 1, out_bytes, f);
    std::fclose(f);
    size_t written = 0;
    for (size_t k = 0; k < out_bytes; ++k) written += out.as<uint8_t>()[k] != 0xff;
    std::printf("ok: %zu of %zu output bytes written\n", written, out_bytes);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

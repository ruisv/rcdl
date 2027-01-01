// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "cpu_ops.h"
#include "cpu_opt.h"
#include "dyn_weights.h"
#include "half.h"
#include "layout.h"
#include "mpack.h"
#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/eltwise.h"
#include "rcdl/npu/pool.h"
#include "rcdl/npu/program.h"
#include "pool_node.h"
#include "shared_buffers.h"

namespace rcdl::npu {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu model: " + msg); }

double nowUs() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr size_t kProfileRuns = 32;  // profile(): the median of this many runs

constexpr int64_t kMaxSide = int64_t(1) << 26;  // of an NPU tensor or layer: products and sums of them stay in range

/// A number of the file within [lo, hi].
int64_t within(const mpack::Value& v, int64_t lo, int64_t hi, const char* what) {
  const int64_t i = v.asInt();
  if (i < lo || i > hi) fail(std::string(what) + ": " + std::to_string(i) + " is out of range");
  return i;
}
int side(const mpack::Value& v, const char* what) { return int(within(v, 1, kMaxSide, what)); }
int small(const mpack::Value& v, const char* what) { return int(within(v, -65535, 65535, what)); }

QuantParam quantOf(const mpack::Value& v) {
  QuantParam q;
  q.scale = float(v[0].asFloat());
  q.zero_point = small(v[1], "a zero point");
  return q;
}

// What loading freed (the tree, the indices built on the way) goes back to
// the system when the loader returns: glibc keeps freed allocations under
// its mmap threshold, a heap full of holes the model never fills again.
struct TrimOnExit {
#if defined(__GLIBC__)
  ~TrimOnExit() { ::malloc_trim(0); }
#endif
};

// A model file's bytes while the model loads: mapped (else read). The parsed
// tree's large blobs (the weights) point into them, and nothing needs them
// once the model has loaded (the NPU holds its weights, the CPU its own copy
// of the constants), so a model costs its NPU buffers and no second copy.
class FileBytes {
 public:
  explicit FileBytes(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
      ::close(fd);
      fail("cannot read " + path);
    }
    size_ = size_t(st.st_size);
    if (size_) {
      void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
      if (m != MAP_FAILED) {
        map_ = m;
      } else {  // (a file system that cannot map it)
        copy_.resize(size_);
        size_t got = 0;
        while (got < size_) {
          const ssize_t r = ::read(fd, copy_.data() + got, size_ - got);
          if (r <= 0) {
            ::close(fd);
            fail("cannot read " + path);
          }
          got += size_t(r);
        }
      }
    }
    ::close(fd);
  }
  ~FileBytes() {
    if (map_) ::munmap(map_, size_);
  }
  FileBytes(const FileBytes&) = delete;
  FileBytes& operator=(const FileBytes&) = delete;
  const char* data() const { return map_ ? static_cast<const char*>(map_) : copy_.data(); }
  size_t size() const { return size_; }

 private:
  void* map_ = nullptr;
  size_t size_ = 0;
  std::vector<char> copy_;
};

}  // namespace

struct Model::Impl {
  Device dev;
  int core = 0;
  std::vector<std::string> names;  // each file tensor's (dumpTensors)
  std::vector<cpu::Tensor> cpu;  // one per file tensor (the CPU ones)
  // NPU tensors: [C/16][H][W][16] int8 in the buffer of `root`, from
  // channel `off`; a raw one holds an input image as fed.
  struct NpuTensor {
    bool on = false, raw = false;
    bool f16 = false;  // [C/8][H][W][8] fp16 (else [C/16][H][W][16] int8)
    int ca() const { return f16 ? 8 : 16; }  // channels per 16-byte atom
    int c = 0, h = 0, w = 0, root = -1, off = 0;
    QuantParam q;
    size_t raw_bytes = 0;
  };
  std::vector<NpuTensor> npu;
  std::vector<Buffer*> bufs;                  // per root tensor (shared by tensors whose lives do not overlap)
  std::vector<std::unique_ptr<Buffer>> pool;  // the buffers themselves
  struct In {
    int tensor;
    bool u8, raw;
  };
  std::vector<In> ins;
  std::map<int, std::unique_ptr<Buffer>> spare;  // swapInput(): the other buffer of an input's tensor
  std::vector<int> outs;
  std::map<size_t, size_t> input_transposes;  // omitted tensor -> model input, for explicit dumpTensors()
  std::set<int> const_tensors;  // of `cpu`: the file's values, nothing writes them
  std::vector<ModelTensorInfo> in_info, out_info;
  struct NpuOp {
    std::string what;
    std::unique_ptr<Conv2d> conv;
    std::unique_ptr<Pool2d> pool;
    std::unique_ptr<Add> add;
    std::unique_ptr<Upsample> up;
    std::unique_ptr<DpuOp> dpu;
    int in = -1, in2 = -1, out = -1;
    bool dpu_channel_operand = false;  // NpuDpu: in2 is BN's per-channel multiplier
    // A product of two activations: the weights are [off, off + K*N) of CPU
    // tensor dyn_w ([K][N]), repacked before every run.
    int dyn_w = -1;
    size_t dyn_off = 0;
    int dyn_k = 0, dyn_n = 0;
    float dyn_scale = 1.f;  // (attention's 1 / sqrt(d), folded into the repack)
    // B's layout: rows dyn_stride elements apart (0: N, or K transposed);
    // dyn_t: B is [N][K] as stored (keys by their features: the weights as
    // they are), else [K][N].
    size_t dyn_stride = 0;
    bool dyn_t = false;
    // A depthwise convolution's run-time weights: one per channel, [off, off + C).
    bool dyn_dw = false;
    // Run-time bias: [off, off + out_c) of CPU tensor dyn_b (-1: none).
    int dyn_b = -1;
    size_t dyn_b_off = 0;
    // Where the NPU's layout takes its weights from in the CPU tensor (past
    // dyn_off): runs of consecutive 16-bit weights whose sources are evenly
    // spaced (a row of a group of input channels), a negative source for
    // padding. One parallel pass per run of the model.
    struct DynRun {
      uint32_t dst = 0, len = 0;
      int64_t src = -1, stride = 1;
    };
    std::vector<DynRun> dyn_runs;
    // Run-time weights read from the NPU's own fp16 tensor (no conversion to
    // floats between): that tensor, its scale, and each weight's place in it
    // as a 16-bit index, -1 for padding. Empty: through the CPU tensor.
    int dyn_npu = -1;
    std::vector<int32_t> dyn_at;
    std::vector<detail::WeightPiece> dyn_pieces;  // (dyn_at in blocks)
    size_t dyn_lo = 0, dyn_hi = 0;                // ... and the elements it reads lie in
    std::vector<TaskCommands> commands() const {
      if (conv) return conv->commands();
      if (pool) return pool->commands();
      if (add) return add->commands();
      if (dpu) return dpu->commands();
      return up->commands();
    }
  };
  std::vector<NpuOp> ops;
  struct Step {
    std::string what;
    cpu::Kernel kernel;
    std::vector<int> ops;  // an NPU segment: indices into `ops`
    std::vector<cpu::Tensor*> in, out;  // a CPU step's tensors (RCDL_NPU_POISON checks them)
    std::vector<int> dyn;               // an NPU segment's ops with run-time weights
    std::vector<int> prep;              // an NPU segment's ops needing a CPU input repack first
    std::vector<int> dyn_from;          // ... and the NPU tensors they are read from (directly)
    int from_npu = -1;                  // a NpuToCpu step's NPU tensor, and whether it is whole and in rows
    cpu::Tensor* to_cpu = nullptr;
    int whole_npu = -1;                 // the NPU tensor of a NpuToCpu step that brings all of it over in its own scale
    bool whole_rows = false;            // ... in rows ([H W][C], else [C][H W])
    int int8_npu = -1;                  // a NpuToCpu step of a whole int8 tensor, one step for all channels
    const mpack::Value* node = nullptr;  // a CPU step's node (while the model loads, null after)
    std::unique_ptr<Program> prog;
    double us = 0;
    double dyn_us = 0;  // of `us`: repacking the run-time weights on the CPU
    std::array<float, kProfileRuns> us_runs{}, dyn_runs{};  // the last runs', a ring
  };
  std::vector<Step> steps;
  cpu::Floats arena;  // the CPU tensors that share storage
  size_t arena_bytes = 0;
  double run_us = 0, npu_us = 0;
  uint64_t runs = 0;  // how many the rings hold (past kProfileRuns they wrap)

  explicit Impl(const Device& d) : dev(d) {}

  int rootOf(int t) const { return npu[size_t(t)].root < 0 ? t : npu[size_t(t)].root; }
  size_t offsetBytes(int t) const {
    const NpuTensor& T = npu[size_t(t)];
    return T.raw ? 0 : size_t(T.off / T.ca()) * 16 * size_t(T.h) * size_t(T.w);
  }
  Buffer* buf(int t) const { return bufs[size_t(rootOf(t))]; }
  size_t plainBytes(int t) const {
    const NpuTensor& T = npu[size_t(t)];
    return T.raw ? T.raw_bytes : size_t((T.c + T.ca() - 1) / T.ca()) * 16 * size_t(T.h) * size_t(T.w);
  }

  /// To call before the CPU writes NPU tensor t. A part of a larger tensor (a
  /// Concat) can share its first and last cache line with parts the NPU writes:
  /// these lines must come from memory first, or the values of an earlier run
  /// go back with them. (Everything between is written whole.)
  std::function<void()> ownLines(int t) const {
    if (npu[size_t(t)].root < 0) return [] {};
    return ownLines(buf(t), offsetBytes(t), offsetBytes(t) + plainBytes(t));
  }
  static std::function<void()> ownLines(const Buffer* b, size_t a, size_t e) {
    constexpr size_t line = 64;
    const bool head = a % line != 0, tail = e % line != 0 && (!head || e / line != a / line);
    return [=] {
      if (head) b->syncFromDevice(a / line * line, line);
      if (tail) b->syncFromDevice(e / line * line, line);
    };
  }

  /// Where in a shared buffer the values of a tensor with a buffer of its own go,
  /// and the factor that turns its unit (fp16) into the shared one.
  struct Place {
    int root = -1;
    size_t off = 0;
    float gain = 1.f;
  };
  cpu::Kernel toPlace(int t, const Place& at) const {
    const Buffer *from = buf(t), *to = bufs[size_t(at.root)];
    const size_t bytes = plainBytes(t), off = at.off;
    const float gain = at.gain;
    const auto own = ownLines(to, off, off + bytes);
    return [=] {
      from->syncFromDevice(0, bytes);
      own();
      const uint8_t* s = from->as<const uint8_t>();
      uint8_t* d = to->as<uint8_t>() + off;
      if (gain == 1.f) {
        std::memcpy(d, s, bytes);
      } else {
        const __fp16* x = reinterpret_cast<const __fp16*>(s);
        __fp16* y = reinterpret_cast<__fp16*>(d);
        for (size_t k = 0; k < bytes / 2; ++k) y[k] = __fp16(float(x[k]) * gain);
      }
      to->syncToDevice(off, bytes);
    };
  }

  /// A run-time-weight convolution's weights from its CPU tensor: [K][N]
  /// there (or [N][K], dyn_t), rows dyn_stride apart, [N][K] fp16 (OHWI of a
  /// 1x1) for the convolution.
  // loadDynWeights() from the NPU's tensor itself.
  void loadDynDirect(NpuOp& L) {
    const NpuTensor& T = npu[size_t(L.dyn_npu)];
    const uint8_t* base = buf(L.dyn_npu)->as<const uint8_t>() + offsetBytes(L.dyn_npu);
    const size_t each = T.f16 ? 2 : 1;
    // (when it lies together, and fits the cache)
    if (L.dyn_hi - L.dyn_lo <= 2 * L.dyn_at.size() && (L.dyn_hi - L.dyn_lo) * each <= (256u << 10)) detail::readAhead(base + L.dyn_lo * each, (L.dyn_hi - L.dyn_lo) * each);
    uint16_t* w = L.conv->weights16();
    // (split over the threads only when it is the segment's one operator: else each has a head)
    cpu::parallelFor(int64_t(L.dyn_pieces.size()), [&](int64_t a, int64_t e) {
      const detail::WeightPiece* p = L.dyn_pieces.data() + a;
      if (T.f16)
        detail::fillWeights(p, size_t(e - a), L.dyn_at.data(), detail::HalfSource{reinterpret_cast<const uint16_t*>(base), L.dyn_scale * T.q.scale}, w);
      else
        detail::fillWeights(p, size_t(e - a), L.dyn_at.data(),
                            detail::Int8Source{reinterpret_cast<const int8_t*>(base), T.q.scale, L.dyn_scale, T.q.zero_point - 128}, w);
    }, 2048);
    L.conv->syncWeights();
    if (L.dyn_b >= 0) loadDynBias(L);
  }

  void loadDynBias(NpuOp& L) {
    // (a mask of -inf would make inf - inf in fp16: at -30000 at most)
    const float* b = cpu[size_t(L.dyn_b)].ptr() + L.dyn_b_off;
    float* d = L.conv->biasesF32();
    for (int k = 0; k < L.dyn_n; ++k) d[k] = std::max(b[k], -30000.f);
    L.conv->syncBiases();
  }

  /// (once) each NPU-layout weight's source, as runs: weight (n, k) of
  /// [N][K] is B[n * st + k] stored as [N][K] (dyn_t), else B[k * st + n].
  static std::vector<NpuOp::DynRun> dynRuns(const NpuOp& L) {
    const std::vector<int32_t> order = L.conv->weightOrder16();
    const size_t K = size_t(L.dyn_k);
    const size_t st = L.dyn_stride ? L.dyn_stride : (L.dyn_t ? K : size_t(L.dyn_n));
    std::vector<NpuOp::DynRun> runs;
    if (order.size() > size_t(UINT32_MAX)) fail("run-time weights: too many");
    for (size_t k = 0; k < order.size(); ++k) {
      int64_t src = -1;
      if (order[k] >= 0) {
        if (L.dyn_dw) {  // (depthwise 1x1: the index is the channel)
          src = order[k];
        } else {
          const size_t n = size_t(order[k]) / K, c = size_t(order[k]) % K;
          src = int64_t(L.dyn_t ? n * st + c : c * st + n);
        }
      }
      if (!runs.empty()) {
        NpuOp::DynRun& r = runs.back();
        const bool pad = src < 0, rpad = r.src < 0;
        if (pad && rpad) {
          ++r.len;
          continue;
        }
        if (!pad && !rpad) {
          if (r.len == 1) {  // (the second weight sets the spacing)
            r.stride = src - r.src;
            ++r.len;
            continue;
          }
          if (src == r.src + r.stride * int64_t(r.len)) {
            ++r.len;
            continue;
          }
        }
      }
      NpuOp::DynRun n;
      n.dst = uint32_t(k);
      n.len = 1;
      n.src = src;
      runs.push_back(n);
    }
    runs.shrink_to_fit();
    return runs;
  }

  void loadDynWeights(NpuOp& L) {
    if (!L.dyn_at.empty()) return loadDynDirect(L);  // (read from the NPU's tensor: no floats)
    const float* B = cpu[size_t(L.dyn_w)].ptr() + L.dyn_off;
    if (L.dyn_runs.empty()) L.dyn_runs = dynRuns(L);
    uint16_t* w = L.conv->weights16();
    const NpuOp::DynRun* runs = L.dyn_runs.data();
    const float s = L.dyn_scale;
    cpu::parallelFor(int64_t(L.dyn_runs.size()), [&](int64_t a, int64_t e) {
      for (int64_t k = a; k < e; ++k) {
        const NpuOp::DynRun& r = runs[k];
        uint16_t* o = w + r.dst;
        if (r.src < 0) {
          std::memset(o, 0, size_t(r.len) * sizeof(uint16_t));
          continue;
        }
        const float* b = B + r.src;
        if (r.stride == 1)
          for (uint32_t j = 0; j < r.len; ++j) o[j] = toHalf(b[j] * s);
        else
          for (uint32_t j = 0; j < r.len; ++j) o[j] = toHalf(b[int64_t(j) * r.stride] * s);
      }
    }, 128);
    L.conv->syncWeights();
    if (L.dyn_b >= 0) loadDynBias(L);
  }

  // An int8 NPU tensor brought over, elementwise operators of one value per
  // channel (an Add or Mul by constants per channel, a BatchNormalization, an
  // activation), and the result taken back as int8: each output integer is a
  // function of the input integer and its channel, so a table of 256 per
  // channel, computed by the operators' own kernels and the conversion's own
  // rounding, maps one NPU tensor to the other (the same integers, PP-OCR's
  // detector after its first deconvolution).
  void tabulateInt8() {
    if (std::getenv("RCDL_NPU_NO_TABLE") || std::getenv("RCDL_NPU_DUMP") || std::getenv("RCDL_NPU_POISON")) return;
    static const char* const kUnary[] = {"Relu", "LeakyRelu", "Sigmoid", "HardSigmoid", "HardSwish", "Tanh", "Clip",
                                         "Abs", "Neg", "Elu", "Mish", "Softplus", "Gelu"};
    auto readersOf = [&](cpu::Tensor* t, Step** only) {
      int r = 0;
      for (Step& s : steps) {
        const int k = int(std::count(s.in.begin(), s.in.end(), t));
        r += k;
        if (k) *only = &s;
      }
      const int ti = int(t - cpu.data());
      for (const NpuOp& o : ops) r += o.dyn_w == ti || o.dyn_b == ti;
      return r + int(std::find(outs.begin(), outs.end(), ti) != outs.end());
    };
    for (size_t i = 0; i < steps.size(); ++i) {
      Step& c = steps[i];
      if (c.int8_npu < 0 || c.out.size() != 1) continue;
      const NpuTensor TI = npu[size_t(c.int8_npu)];
      cpu::Tensor* from = c.out[0];
      const size_t C = size_t(TI.c), HW = size_t(TI.h) * TI.w;
      if (from->shape.size() != 4 || from->numel() != C * HW) continue;
      std::vector<Step*> chain;
      Step* end = nullptr;
      for (size_t at = i + 1; at < steps.size(); ++at) {
        Step* u = nullptr;
        if (readersOf(from, &u) != 1 || u != &steps[at] || !u->node || u->ops.size()) break;
        const std::string op = (*u->node)["op"].asStr();
        if (op == "CpuToNpu") {
          const int o = int((*u->node)["out"][0].asInt());
          const NpuTensor& TO = npu[size_t(o)];
          if (TO.f16 || TO.raw || TO.c != TI.c || TO.h != TI.h || TO.w != TI.w || (*u->node).getInt("rows", 0) ||
              (*u->node).getInt("at", -1) >= 0 || u->in.size() != 1 || u->in[0] != from)
            break;
          end = u;
          break;
        }
        if (u->out.size() != 1 || u->out[0]->numel() != from->numel() || u->out[0]->shape != from->shape) break;
        bool ok = false;
        if (u->in.size() == 1) ok = std::any_of(std::begin(kUnary), std::end(kUnary), [&](const char* k) { return op == k; });
        else {
          // every other input a constant of one value per channel at most
          ok = op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "BatchNormalization" || op == "Clip";
          for (size_t k = 0; k < u->in.size() && ok; ++k) {
            cpu::Tensor* t = u->in[k];
            if (t == from) continue;
            if (!t) continue;  // (an input left out)
            const std::vector<int64_t>& s = t->shape;
            const size_t n = t->numel();
            // ([C] is a value per channel to a BatchNormalization alone: the others spread it over the last axis)
            const bool per = n == 1 || (n == C && ((s.size() == 1 && op == "BatchNormalization") || (s.size() >= 3 && s[s.size() - 1] == 1 && s[s.size() - 2] == 1 &&
                                                               s[s.size() - 3] == int64_t(C))));
            ok = per && const_tensors.count(int(t - cpu.data())) != 0;
          }
          ok = ok && std::count(u->in.begin(), u->in.end(), from) == 1;
          // (one operand of a Sub or Div, the other the tensor: either order)
        }
        if (!ok) break;
        chain.push_back(u);
        from = u->out[0];
      }
      if (!end || chain.empty()) continue;
      const int o = int((*end->node)["out"][0].asInt());
      const NpuTensor TO = npu[size_t(o)];
      Buffer *bi = buf(c.int8_npu), *bo = buf(o);
      const size_t oi = offsetBytes(c.int8_npu), oo = offsetBytes(o), bytes = (C + 15) / 16 * 16 * HW;
      if (bi == bo && oi != oo && oi < oo + bytes && oo < oi + bytes) continue;  // (overlapping, not the same place)
      // Every integer of every channel through the operators, as a [1, C, 1, 256] tensor.
      cpu::Tensor cur, nxt;
      cur.shape = {1, int64_t(C), 1, 256};
      cur.data.resize(C * 256);
      for (size_t ch = 0; ch < C; ++ch)
        for (int q = -128; q < 128; ++q)
          cur.data[ch * 256 + size_t(q + 128)] = float(q - (TI.q.zero_point - 128)) * TI.q.scale;
      for (size_t k = 0; k < chain.size(); ++k) {
        nxt.shape = cur.shape;
        nxt.data.assign(C * 256, 0.f);
        std::vector<cpu::Tensor*> in = chain[k]->in;
        cpu::Tensor* x = k == 0 ? c.out[0] : chain[k - 1]->out[0];
        for (cpu::Tensor*& t : in)
          if (t == x) t = &cur;
        cpu::build(*chain[k]->node, in, {&nxt})();
        std::swap(cur.data, nxt.data);
      }
      // ... and through the conversion's own rounding
      std::vector<int8_t> q8((C + 15) / 16 * 256 * 16);
      for (size_t g = 0; g < (C + 15) / 16; ++g)
        layout::floatToInt8(cur.data.data() + g * 16 * 256, q8.data() + g * 256 * 16, 256,
                            int(std::min<size_t>(16, C - g * 16)), 0, 256, 1.f / TO.q.scale, TO.q.zero_point);
      std::vector<int8_t> tab(C * 256);
      for (size_t ch = 0; ch < C; ++ch)
        for (size_t q = 0; q < 256; ++q) tab[ch * 256 + q] = q8[((ch / 16) * 256 + q) * 16 + ch % 16];
      const int8_t pad = int8_t(TO.q.zero_point - 128);
      const size_t G = (C + 15) / 16, nb = (HW + 1023) / 1024;
      const auto own = ownLines(o);
      c.kernel = [=] {
        bi->syncFromDevice(oi, bytes);
        own();
        const int8_t* src = bi->as<const int8_t>() + oi;
        int8_t* dst = bo->as<int8_t>() + oo;
        cpu::parallelFor(int64_t(G * nb), [&](int64_t a, int64_t e) {
          for (int64_t k = a; k < e; ++k) {
            const size_t g = size_t(k) / nb, p0 = (size_t(k) % nb) * 1024, p1 = std::min(HW, p0 + 1024);
            const size_t n = std::min<size_t>(16, C - g * 16);
            const int8_t* t = tab.data() + g * 16 * 256;
            for (size_t p = p0; p < p1; ++p) {
              const int8_t* s_ = src + (g * HW + p) * 16;
              int8_t* d = dst + (g * HW + p) * 16;
              if (n == 16)
                for (size_t j = 0; j < 16; ++j) d[j] = t[j * 256 + uint8_t(s_[j] ^ 0x80)];
              else
                for (size_t j = 0; j < 16; ++j) d[j] = j < n ? t[j * 256 + uint8_t(s_[j] ^ 0x80)] : pad;
            }
          }
        }, 4);
        bo->syncToDevice(oo, bytes);
      };
      c.int8_npu = -1;  // (no table of tabulateUnary's on top)
      c.what += " (to the NPU again through a table per channel)";
      for (Step* s : chain) {
        s->kernel = [] {};
        s->what += " (in the table)";
      }
      end->kernel = [] {};
      end->what += " (in the table)";
    }
  }

  // An elementwise operator of one input right after an int8 NpuToCpu, the only
  // reader of its result: a table of its 256 values, looked up as the tensor
  // comes over (the same floats, its kernel computed the table).
  void tabulateUnary() {
    if (std::getenv("RCDL_NPU_NO_TABLE") || std::getenv("RCDL_NPU_DUMP") || std::getenv("RCDL_NPU_POISON")) return;
    static const char* const kOps[] = {"Sigmoid", "HardSigmoid", "HardSwish", "Relu", "LeakyRelu", "Tanh", "Exp",
                                       "Log", "Sqrt", "Abs", "Neg", "Elu", "Softplus", "Mish", "Gelu", "Clip"};
    for (size_t i = 0; i + 1 < steps.size(); ++i) {
      Step& c = steps[i];
      if (c.int8_npu < 0 || c.out.size() != 1) continue;
      cpu::Tensor* y = c.out[0];
      const int yi = int(y - cpu.data());
      if (std::find(outs.begin(), outs.end(), yi) != outs.end()) continue;
      Step* u = nullptr;
      int readers = 0;
      for (Step& s : steps) {
        readers += int(std::count(s.in.begin(), s.in.end(), y));
        if (std::find(s.in.begin(), s.in.end(), y) != s.in.end()) u = &s;
      }
      for (const NpuOp& o : ops) readers += o.dyn_w == yi || o.dyn_b == yi;
      // (the very next step: the result's block of the CPU tensors' arena is
      // its own only from that step on)
      // Additions and multiplications by one constant number before the
      // operator (a last layer's bias) are part of it: the steps that follow
      // one another, each read by the next alone.
      std::vector<Step*> chain;  // (numbers: each with the operand that is not one)
      cpu::Tensor* from = y;
      bool linked = readers == 1 && u == &steps[i + 1];
      while (linked && u->node && u->in.size() == 2 && u->out.size() == 1 && !u->ops.size()) {
        const std::string op = (*u->node)["op"].asStr();
        if (op != "Add" && op != "Sub" && op != "Mul" && op != "Div") break;
        cpu::Tensor* k = u->in[0] == from ? u->in[1] : u->in[0];
        const int ki = int(k - cpu.data());
        const bool constant = k != from && k->numel() == 1 && from->numel() != 1 && const_tensors.count(ki) != 0;
        if (!constant || u->out[0]->numel() != from->numel() || std::find(outs.begin(), outs.end(), int(u->out[0] - cpu.data())) != outs.end()) break;
        chain.push_back(u);
        from = u->out[0];
        // the one step that reads it, right behind
        Step* nx = nullptr;
        int rd = 0;
        for (Step& s : steps) {
          const int c_ = int(std::count(s.in.begin(), s.in.end(), from));
          rd += c_;
          if (c_) nx = &s;
        }
        const int fi = int(from - cpu.data());
        for (const NpuOp& o : ops) rd += o.dyn_w == fi || o.dyn_b == fi;
        const size_t at = i + 1 + chain.size();
        linked = rd == 1 && at < steps.size() && nx == &steps[at];
        u = nx;
      }
      if (!linked || !u || !u->node || u->in.size() != 1 || u->out.size() != 1) continue;
      const std::string op = (*u->node)["op"].asStr();
      if (std::none_of(std::begin(kOps), std::end(kOps), [&](const char* k) { return op == k; })) continue;
      cpu::Tensor* z = u->out[0];
      if (z->numel() != y->numel() || (op == "Clip" && (*u->node)["in"].list.size() != 1)) continue;
      // the operator over every int8 value, by its own kernel
      const NpuTensor& T = npu[size_t(c.int8_npu)];
      cpu::Tensor tx, ty;
      tx.shape = ty.shape = {1, 256};
      tx.data.resize(256);
      ty.data.resize(256);
      for (int q = -128; q < 128; ++q) tx.data[size_t(q + 128)] = float(q - (T.q.zero_point - 128)) * T.q.scale;
      cpu::Tensor number;
      number.shape = {1, 1};
      for (Step* s : chain) {
        const bool left = s->in[0]->numel() == 1;
        number.data = {s->in[left ? 0 : 1]->ptr()[0]};
        cpu::build(*s->node, left ? std::vector<cpu::Tensor*>{&number, &tx} : std::vector<cpu::Tensor*>{&tx, &number}, {&ty})();
        tx.data = ty.data;
      }
      cpu::build(*u->node, {&tx}, {&ty})();
      const std::vector<float> tab(ty.data.begin(), ty.data.end());
      Buffer* b = buf(c.int8_npu);
      const size_t off = offsetBytes(c.int8_npu);
      const size_t HW = size_t(T.h) * T.w, C = size_t(T.c), G = (C + 15) / 16, nb = (HW + 1023) / 1024;
      c.kernel = [=] {
        b->syncFromDevice();
        const int8_t* raw = b->as<const int8_t>() + off;
        float* Z = z->ptr();
        cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
          for (int64_t k = a; k < e; ++k) {
            const size_t g = size_t(k) / nb, k0 = (size_t(k) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
            const int n = int(std::min<size_t>(16, C - g * 16));
            const int8_t* r = raw + g * HW * 16;
            for (int j = 0; j < n; ++j) {
              float* d = Z + (g * 16 + size_t(j)) * HW;
              for (size_t p = k0; p < k1; ++p) d[p] = tab[size_t(int(r[p * 16 + size_t(j)]) + 128)];
            }
          }
        }, 4);
      };
      c.what += " (with its " + op + ")";
      u->kernel = [] {};
      u->what += " (looked up)";
      for (Step* s : chain) {
        s->kernel = [] {};
        s->what += " (looked up)";
      }
    }
  }

  /// Operators that only move values about.
  static bool moves(const std::string& op) {
    static const char* const kMoves[] = {"Reshape", "Identity", "Transpose", "Gather", "Slice", "Split", "Squeeze", "Unsqueeze", "Flatten"};
    return std::any_of(std::begin(kMoves), std::end(kMoves), [&](const char* k) { return op == k; });
  }
  static bool noDirect() {
    return std::getenv("RCDL_NPU_NO_DIRECT") || std::getenv("RCDL_NPU_DUMP") || std::getenv("RCDL_NPU_POISON");
  }

  // Which run-time weights read the NPU's tensor itself: those whose CPU tensor is an NPU tensor
  // brought over whole (dyn_source: which), with nothing but moves in between (a transposition,
  // a slice of queries, keys and values computed together). Where each value comes from is found
  // by sending the numbers of the elements down the same steps, once. Steps nothing else reads
  // then go. Called with every step built and the run-time weights known.
  void directDynWeights(const std::vector<int>& dyn_source) {
    std::map<const cpu::Tensor*, size_t> made;  // (which step writes a CPU tensor)
    for (size_t i = 0; i < steps.size(); ++i)
      for (const cpu::Tensor* t : steps[i].out) made[t] = i;
    std::set<size_t> candidates;  // steps that may have lost their readers
    std::map<int, std::vector<int>> users;
    for (size_t k = 0; k < ops.size(); ++k)
      if (ops[k].dyn_w >= 0 && !ops[k].dyn_dw && dyn_source[size_t(ops[k].dyn_w)] >= 0) users[ops[k].dyn_w].push_back(int(k));
    for (const auto& [y, us] : users) {
      const int src = dyn_source[size_t(y)];
      const NpuTensor& T = npu[size_t(src)];
      std::vector<size_t> chain;  // from the conversion on
      for (const cpu::Tensor* t = &cpu[size_t(y)];;) {
        const auto it = made.find(t);
        if (it == made.end()) break;
        chain.insert(chain.begin(), it->second);
        const Step& s = steps[it->second];
        if (s.whole_npu == src) break;
        t = s.in.at(0);
      }
      if (chain.empty() || steps[chain[0]].whole_npu != src) continue;
      cpu::Tensor* first = steps[chain[0]].out.at(0);
      const size_t N = first->numel(), M = size_t(T.h) * T.w, C = size_t(T.c), A = size_t(T.ca());
      if (N != M * C || N >= (size_t(1) << 24)) continue;  // (a float holds every number below 2^24)
      for (size_t e = 0; e < N; ++e) first->ptr()[e] = float(e);
      for (size_t i = 1; i < chain.size(); ++i) steps[chain[i]].kernel();
      const float* from = cpu[size_t(y)].ptr();
      const size_t ny = cpu[size_t(y)].numel();
      const bool rows = steps[chain[0]].whole_rows;
      std::vector<std::vector<int32_t>> tables;
      bool ok = true;
      for (int k : us) {
        const NpuOp& L = ops[size_t(k)];
        const std::vector<int32_t> order = L.conv->weightOrder16();
        const size_t K = size_t(L.dyn_k), st = L.dyn_stride ? L.dyn_stride : (L.dyn_t ? K : size_t(L.dyn_n));
        std::vector<int32_t> at(order.size(), -1);
        for (size_t i = 0; i < order.size() && ok; ++i) {
          if (order[i] < 0) continue;
          const size_t n = size_t(order[i]) / K, c = size_t(order[i]) % K;
          const size_t pos = L.dyn_off + (L.dyn_t ? n * st + c : c * st + n);
          if (pos >= ny) {
            ok = false;
            break;
          }
          const size_t e = size_t(from[pos]), pixel = rows ? e / C : e % M, ch = rows ? e % C : e / M;
          at[i] = int32_t((ch / A) * M * A + pixel * A + ch % A);
        }
        tables.push_back(std::move(at));
      }
      if (!ok) continue;
      for (size_t i = 0; i < us.size(); ++i) {
        NpuOp& L = ops[size_t(us[i])];
        L.dyn_at = std::move(tables[i]);
        L.dyn_pieces = detail::weightPieces(L.dyn_at, int32_t(A));
        L.dyn_npu = src;
        L.dyn_lo = size_t(-1);
        for (int32_t a : L.dyn_at)
          if (a >= 0) L.dyn_lo = std::min(L.dyn_lo, size_t(a)), L.dyn_hi = std::max(L.dyn_hi, size_t(a) + 1);
        if (L.dyn_hi == 0) L.dyn_lo = 0;
      }
      candidates.insert(chain.begin(), chain.end());
      for (Step& s : steps) {
        bool uses = false;
        for (int k : s.dyn) uses = uses || (ops[size_t(k)].dyn_npu == src && !ops[size_t(k)].dyn_at.empty());
        if (uses && std::find(s.dyn_from.begin(), s.dyn_from.end(), src) == s.dyn_from.end()) s.dyn_from.push_back(src);
      }
    }
    // The steps left without a reader, the last first.
    std::set<const cpu::Tensor*> read;
    for (int o : outs) read.insert(&cpu[size_t(o)]);
    for (const NpuOp& L : ops) {
      if (L.dyn_w >= 0 && L.dyn_at.empty()) read.insert(&cpu[size_t(L.dyn_w)]);
      if (L.dyn_b >= 0) read.insert(&cpu[size_t(L.dyn_b)]);
    }
    std::vector<char> gone(steps.size(), 0);
    for (size_t i = steps.size(); i-- > 0;) {
      const Step& s = steps[i];
      if (candidates.count(i) && std::none_of(s.out.begin(), s.out.end(), [&](const cpu::Tensor* t) { return read.count(t) != 0; }))
        gone[i] = 1;
      else read.insert(s.in.begin(), s.in.end());
    }
    size_t at = 0;
    std::vector<Step> left;
    for (Step& s : steps)
      if (!gone[at++]) left.push_back(std::move(s));
    steps = std::move(left);
  }

  // [1, W, C] -> [1, C, W] -> fp16 [C/8, W, 8] is a rows upload.
  // Only plain model inputs have storage guaranteed to survive until the
  // second step (and to remain available for an explicit tensor dump).
  void fuseInputTranspose(const mpack::Value& inputs, const std::vector<int>& readers,
                          const std::vector<int>& slices, const std::vector<int>& writers) {
    if (std::getenv("RCDL_NPU_NO_FUSE") || std::getenv("RCDL_NPU_DUMP") ||
        std::getenv("RCDL_NPU_POISON") || std::getenv("RCDL_NPU_NO_REUSE")) return;
    for (size_t i = 1; i < steps.size(); ++i) {
      Step& a = steps[i - 1];
      Step& b = steps[i];
      if (!a.node || !b.node || a.node + 1 != b.node || (*a.node)["op"].asStr() != "Transpose" ||
          (*b.node)["op"].asStr() != "CpuToNpu") continue;
      if (a.in.size() != 1 || !a.in[0] || a.out.size() != 1 || b.in != a.out || b.out.size() != 1) continue;
      const int x = int(a.in[0] - cpu.data());
      const size_t y = size_t(a.out[0] - cpu.data()), z = size_t(b.out[0] - cpu.data());
      if (npu[y].on || readers[y] != 1 || std::find(outs.begin(), outs.end(), x) != outs.end()) continue;
      if (std::none_of(inputs.list.begin(), inputs.list.end(), [x](const mpack::Value& in) {
            return in["tensor"].asInt() == x && in["layout"].asStr() == "plain" && in["dtype"].asStr() == "f32";
          })) continue;
      const auto& n = *b.node;
      const NpuTensor& t = npu[z];
      // Unit scale only: the two kernels otherwise divide by the scale
      // and multiply by its reciprocal, which need not round alike.
      if (!t.on || !t.f16 || t.raw || t.root >= 0 || t.off || slices[z] || writers[z] != 1 ||
          t.q.scale != 1.f || t.q.zero_point != 0 || t.h != 1 || n.getInt("rows", 0) ||
          n.getInt("at", -1) != -1 || n.has("pc_scale") || n.has("pc_zp")) continue;
      if ((*a.node)["perm"].ints() != cpu::Shape{0, 2, 1} || a.in[0]->shape != cpu::Shape{1, t.w, t.c} ||
          cpu[y].shape != cpu::Shape{1, t.c, t.w} || cpu[z].shape != cpu[y].shape) continue;
      input_transposes[y] = size_t(x);
      a.kernel = [] {};
      a.what += " (fused into rows upload)";
      b.kernel = cpuToNpu(a.in[0], int(z), true);
      b.what += " (rows from input)";
    }
  }

  // Fuses decomposed RMSNorm subgraphs:
  //   Pow(x, 2) -> ReduceMean(last) -> Add(eps) -> Sqrt -> Div(num, .)
  //     -> [Mul(x, r) -> Mul(., w) [-> CpuToNpu(rows, f16)]]
  // into a single NEON + multithreaded kernel placed at the last step of the
  // matched chain (so all preceding steps become no-ops and the final output's
  // arena/NPU lifetime is preserved identically).
  void fuseRmsNorm() {
    if (std::getenv("RCDL_NPU_NO_FUSE") || std::getenv("RCDL_NPU_DUMP") || std::getenv("RCDL_NPU_POISON")) return;
    auto readersOf = [&](cpu::Tensor* t) {
      int r = 0;
      for (const Step& s : steps) r += int(std::count(s.in.begin(), s.in.end(), t));
      const int ti = int(t - cpu.data());
      for (const NpuOp& o : ops) r += (o.dyn_w == ti) + (o.dyn_b == ti);
      return r + int(std::find(outs.begin(), outs.end(), ti) != outs.end());
    };
    auto isConstScalar = [&](cpu::Tensor* t, float* val) {
      if (!t || t->numel() != 1) return false;
      const int ti = int(t - cpu.data());
      if (const_tensors.count(ti) == 0) return false;
      if (val) *val = t->ptr()[0];
      return true;
    };
    auto opOf = [](const Step& s) -> std::string {
      return (s.node && s.ops.empty()) ? (*s.node)["op"].asStr() : std::string();
    };

    for (size_t i = 0; i + 4 < steps.size(); ++i) {
      Step& s0 = steps[i];      // Pow(x, 2)
      Step& s1 = steps[i + 1];  // ReduceMean(last)
      Step& s2 = steps[i + 2];  // Add(eps)
      Step& s3 = steps[i + 3];  // Sqrt
      Step& s4 = steps[i + 4];  // Div(num, sqrt)
      if (opOf(s0) != "Pow" || opOf(s1) != "ReduceMean" || opOf(s2) != "Add" || opOf(s3) != "Sqrt" || opOf(s4) != "Div")
        continue;
      if (s0.in.size() != 2 || s0.out.size() != 1 || s1.in.size() != 1 || s1.out.size() != 1 ||
          s2.in.size() != 2 || s2.out.size() != 1 || s3.in.size() != 1 || s3.out.size() != 1 ||
          s4.in.size() != 2 || s4.out.size() != 1)
        continue;
      float exp_v = 0.f;
      if (!isConstScalar(s0.in[1], &exp_v) || exp_v != 2.f) continue;
      cpu::Tensor* x = s0.in[0];
      cpu::Tensor* t0 = s0.out[0];
      if (!x || x->shape.empty() || x->shape.back() <= 0 || t0->numel() != x->numel()) continue;
      const size_t D = size_t(x->shape.back());
      const size_t M = x->numel() / D;
      if (M == 0 || M * D != x->numel()) continue;

      // ReduceMean on last axis only.
      const auto axes = (*s1.node)["axes"].ints();
      const int64_t last_ax = int64_t(x->shape.size()) - 1;
      if (s1.in[0] != t0 || axes.size() != 1 || (axes[0] != last_ax && axes[0] != -1)) continue;
      cpu::Tensor* t1 = s1.out[0];
      // One value per row, in x's shape with its last axis 1 (kept by ReduceMean), so that the
      // Mul(x, factor) below broadcasts it along each row as the fused kernel does.
      auto perRow = [&](const cpu::Tensor* t) {
        return t->shape.size() == x->shape.size() && t->shape.back() == 1 &&
               std::equal(x->shape.begin(), x->shape.end() - 1, t->shape.begin());
      };
      if (t1->numel() != M || !perRow(t1)) continue;

      // Add(t1, eps) in either order.
      float eps = 0.f;
      bool add_ok = false;
      if (s2.in[0] == t1 && isConstScalar(s2.in[1], &eps)) add_ok = true;
      else if (s2.in[1] == t1 && isConstScalar(s2.in[0], &eps)) add_ok = true;
      if (!add_ok || eps <= 0.f) continue;
      cpu::Tensor* t2 = s2.out[0];
      if (t2->numel() != M) continue;

      // Sqrt(t2)
      if (s3.in[0] != t2) continue;
      cpu::Tensor* t3 = s3.out[0];
      if (t3->numel() != M) continue;

      // Div(num, t3)
      float num = 0.f;
      if (!isConstScalar(s4.in[0], &num) || s4.in[1] != t3) continue;
      cpu::Tensor* t4 = s4.out[0];
      if (t4->numel() != M || !perRow(t4)) continue;

      // All intermediates t0..t3 must have a single reader (the next step).
      if (readersOf(t0) != 1 || readersOf(t1) != 1 || readersOf(t2) != 1 || readersOf(t3) != 1) continue;

      // Check optional extension: Mul(x, t4) -> Mul(., w)
      bool has_norm = false;
      cpu::Tensor* w = nullptr;
      cpu::Tensor* t6 = nullptr;
      if (i + 6 < steps.size() && opOf(steps[i + 5]) == "Mul" && opOf(steps[i + 6]) == "Mul") {
        Step& s5 = steps[i + 5];
        Step& s6 = steps[i + 6];
        if (s5.in.size() == 2 && s5.out.size() == 1 && s6.in.size() == 2 && s6.out.size() == 1 && readersOf(t4) == 1) {
          const bool m1_ok = ((s5.in[0] == x && s5.in[1] == t4) || (s5.in[1] == x && s5.in[0] == t4)) &&
                             s5.out[0]->numel() == x->numel();
          cpu::Tensor* t5 = s5.out[0];
          if (m1_ok && readersOf(t5) == 1) {
            cpu::Tensor* cand_w = s6.in[0] == t5 ? s6.in[1] : (s6.in[1] == t5 ? s6.in[0] : nullptr);
            if (cand_w && cand_w != t5 && cand_w->numel() == D && !cand_w->shape.empty() &&
                cand_w->shape.back() == int64_t(D) && s6.out[0]->numel() == x->numel()) {
              has_norm = true;
              w = cand_w;
              t6 = s6.out[0];
            }
          }
        }
      }

      // Check optional extension: CpuToNpu(t6 -> @npu, rows=1, f16=true, at<0)
      if (has_norm && i + 7 < steps.size() && opOf(steps[i + 7]) == "CpuToNpu" && readersOf(t6) == 1) {
        Step& s7 = steps[i + 7];
        const mpack::Value& n7 = *s7.node;
        const int out_t = int(n7["out"][0].asInt());
        const NpuTensor T = npu[size_t(out_t)];
        if (s7.in.size() == 1 && s7.in[0] == t6 && n7.getInt("rows", 0) != 0 && n7.getInt("at", -1) < 0 &&
            T.f16 && size_t(T.c) == D && size_t(T.h) * size_t(T.w) == M) {
          Buffer* b = buf(out_t);
          const size_t off = offsetBytes(out_t);
          const size_t bytes = plainBytes(out_t);
          const float inv_s = 1.f / T.q.scale;
          const auto own = ownLines(out_t);
          s7.kernel = [=] {
            own();
            const float* X = x->ptr();
            const float* W = w->ptr();
            uint16_t* dst = reinterpret_cast<uint16_t*>(b->as<uint8_t>() + off);
            cpu::parallelFor(int64_t((M + 31) / 32), [&](int64_t a, int64_t e) {
              const size_t m0 = size_t(a) * 32, m1 = std::min(M, size_t(e) * 32);
              cpu_opt::rmsNormToNpuF16Rows(X, W, dst, M, D, m0, m1, eps, num, inv_s);
            }, 1);
            b->syncToDevice(off, bytes);
          };
          s7.what = "RmsNormToNpu -> " + s7.what.substr(s7.what.find("-> ") + 3);
          for (size_t k = i; k < i + 7; ++k) {
            steps[k].kernel = [] {};
            steps[k].what += " (fused RmsNormToNpu)";
          }
          i += 7;
          continue;
        }
      }

      if (has_norm) {
        Step& s6 = steps[i + 6];
        s6.kernel = [=] {
          const float* X = x->ptr();
          const float* W = w->ptr();
          float* Y = t6->ptr();
          cpu::parallelFor(int64_t(M), [&](int64_t a, int64_t e) {
            cpu_opt::rmsNormRows(X, W, Y, D, size_t(a), size_t(e), eps, num);
          }, std::max<int64_t>(1, 32768 / int64_t(D)));
        };
        s6.what = "RmsNorm -> " + s6.what.substr(s6.what.find("-> ") + 3);
        for (size_t k = i; k < i + 6; ++k) {
          steps[k].kernel = [] {};
          steps[k].what += " (fused RmsNorm)";
        }
        i += 6;
        continue;
      }

      // 5-step RmsScale: r = num / sqrt(mean(x^2) + eps)
      s4.kernel = [=] {
        const float* X = x->ptr();
        float* R = t4->ptr();
        if (R == X) {
          std::vector<float> tmp(M);
          cpu::parallelFor(int64_t(M), [&](int64_t a, int64_t e) {
            cpu_opt::rmsScaleRows(X, tmp.data(), D, size_t(a), size_t(e), eps, num);
          }, std::max<int64_t>(1, 32768 / int64_t(D)));
          std::memcpy(R, tmp.data(), M * sizeof(float));
        } else {
          cpu::parallelFor(int64_t(M), [&](int64_t a, int64_t e) {
            cpu_opt::rmsScaleRows(X, R, D, size_t(a), size_t(e), eps, num);
          }, std::max<int64_t>(1, 32768 / int64_t(D)));
        }
      };
      s4.what = "RmsScale -> " + s4.what.substr(s4.what.find("-> ") + 3);
      for (size_t k = i; k < i + 4; ++k) {
        steps[k].kernel = [] {};
        steps[k].what += " (fused RmsScale)";
      }
      i += 4;
    }
  }

  // Fuses NpuToCpu(rows, f16, whole) immediately followed by elementwise Add/Mul
  // with a same-shape CPU tensor (e.g. residual h + MatMul_out, SwiGLU gate * up),
  // eliminating the intermediate fp32 write and re-read.
  void fuseNpuToCpuBinary() {
    if (std::getenv("RCDL_NPU_NO_FUSE") || std::getenv("RCDL_NPU_DUMP") || std::getenv("RCDL_NPU_POISON")) return;
    auto readersOf = [&](cpu::Tensor* t) {
      int r = 0;
      for (const Step& s : steps) r += int(std::count(s.in.begin(), s.in.end(), t));
      const int ti = int(t - cpu.data());
      for (const NpuOp& o : ops) r += (o.dyn_w == ti) + (o.dyn_b == ti);
      return r + int(std::find(outs.begin(), outs.end(), ti) != outs.end());
    };
    for (size_t i = 0; i + 1 < steps.size(); ++i) {
      Step& c = steps[i];
      Step& u = steps[i + 1];
      if (c.from_npu < 0 || !c.to_cpu || !u.node || !u.ops.empty()) continue;
      if (c.what.find("(read by its") != std::string::npos) continue;
      const NpuTensor T = npu[size_t(c.from_npu)];
      if (!T.f16) continue;
      const std::string op = (*u.node)["op"].asStr();
      if (op != "Add" && op != "Mul") continue;
      // An addition of the scaled value: with a power-of-two scale (the compiler's fp16 scales) the
      // product is exact, so whether the compiler fuses the two the sum is the unfused one.
      int ex = 0;
      if (op == "Add" && std::frexp(T.q.scale, &ex) != 0.5f) continue;
      if (u.in.size() != 2 || u.out.size() != 1) continue;
      cpu::Tensor* tmp = c.to_cpu;
      cpu::Tensor* other = u.in[0] == tmp ? u.in[1] : (u.in[1] == tmp ? u.in[0] : nullptr);
      cpu::Tensor* dst = u.out[0];
      if (!other || other == tmp || other->numel() != tmp->numel() || dst->numel() != tmp->numel()) continue;
      if (readersOf(tmp) != 1) continue;
      Buffer* b = buf(c.from_npu);
      const size_t off = offsetBytes(c.from_npu);
      const size_t sync_bytes = plainBytes(c.from_npu);
      const size_t HW = size_t(T.h) * size_t(T.w), C = size_t(T.c);
      const float s = T.q.scale;
      const int64_t min_blk = std::max<int64_t>(1, int64_t(8192 / std::max<size_t>(1, 32 * C)));
      const bool is_add = (op == "Add");
      u.kernel = [=] {
        b->syncFromDevice(off, sync_bytes);
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(b->as<const uint8_t>() + off);
        const float* A = other->ptr();
        float* Y = dst->ptr();
        cpu::parallelFor(int64_t((HW + 31) / 32), [&](int64_t a, int64_t e) {
          for (int64_t k = a; k < e; ++k) {
            const size_t m0 = size_t(k) * 32, m1 = std::min(HW, m0 + 32);
            if (is_add) cpu_opt::rowsHalfToFloatBinOp<cpu_opt::BinOp::kAdd>(raw, A, Y, HW, C, m0, m1, s);
            else cpu_opt::rowsHalfToFloatBinOp<cpu_opt::BinOp::kMul>(raw, A, Y, HW, C, m0, m1, s);
          }
        }, min_blk);
      };
      u.what = (is_add ? "NpuToCpuAdd -> " : "NpuToCpuMul -> ") + u.what.substr(u.what.find("-> ") + 3);
      c.kernel = [] {};
      c.from_npu = -1;
      c.to_cpu = nullptr;
      c.what += is_add ? " (fused NpuToCpuAdd)" : " (fused NpuToCpuMul)";
      ++i;
    }
  }

  // The rows layout (a linear layer's tokens): the CPU tensor is [h*w][c]
  // row-major, channels innermost, instead of [c][h][w].
  // `at`: the rows go to elements [at, at + c*h*w) of the CPU tensor (one
  // head of a batched product).
  // `pc`: a scale and a zero point (uint8 domain) per channel, empty for the
  // tensor's own.
  cpu::Kernel npuToCpu(int t, cpu::Tensor* y, bool rows = false, long slice = -1, std::vector<float> pc_scale = {},
                       std::vector<float> pc_zp = {}) {
    const size_t at = slice >= 0 ? size_t(slice) : 0;
    Impl& p = *this;
  const NpuTensor T = p.npu[size_t(t)];
  Buffer* b = p.buf(t);
  const size_t off = p.offsetBytes(t);
  const size_t sync_bytes = p.plainBytes(t);
  if (slice >= 0 ? y->numel() < at + size_t(T.c) * T.h * T.w : y->numel() != size_t(T.c) * T.h * T.w)
    fail("NpuToCpu: element counts differ");
  if (slice >= 0 && !rows) fail("NpuToCpu: a slice needs the rows layout");
  if (!pc_scale.empty()) {
    if (rows || T.f16 || pc_scale.size() != size_t(T.c) || pc_zp.size() != size_t(T.c))
      fail("NpuToCpu: a step per channel is for int8 channel tensors");
    for (float& z : pc_zp) z -= 128.f;  // as stored
    return [=] {
      b->syncFromDevice(off, sync_bytes);
      const int8_t* raw = b->as<const int8_t>() + off;
      float* Y = y->ptr();
      const size_t HW = size_t(T.h) * T.w, G = size_t(T.c + 15) / 16, nb = (HW + 1023) / 1024;
      cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const size_t g = size_t(i) / nb, k0 = (size_t(i) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
          layout::int8ToFloatPc(raw + g * HW * 16, Y + g * 16 * HW, HW, std::min(16, T.c - int(g) * 16), k0, k1,
                                pc_scale.data() + g * 16, pc_zp.data() + g * 16);
        }
      }, 4);
    };
  }
  if (rows)
    return [=] {
      b->syncFromDevice(off, sync_bytes);
      const size_t HW = size_t(T.h) * T.w, C = size_t(T.c);
      const uint8_t* base = b->as<const uint8_t>() + off;
      float* Y = y->ptr() + at;
      const float s = T.q.scale;
      const int zp = T.q.zero_point - 128;
      // Token m's channels sit in G atoms, one per channel group, HW atoms
      // apart: a block of 32 tokens, group by group.
      const int64_t min_blk = std::max<int64_t>(1, int64_t(8192 / std::max<size_t>(1, 32 * C)));
      cpu::parallelFor(int64_t((HW + 31) / 32), [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const size_t m0 = size_t(i) * 32, m1 = std::min(HW, m0 + 32);
          if (T.f16) layout::rowsHalfToFloat(reinterpret_cast<const uint16_t*>(base), Y, HW, C, m0, m1, s);
          else layout::rowsInt8ToFloat(reinterpret_cast<const int8_t*>(base), Y, HW, C, m0, m1, s, zp);
        }
      }, min_blk);
    };
  if (T.f16)
    return [=] {
      b->syncFromDevice(off, sync_bytes);
      const uint16_t* raw = reinterpret_cast<const uint16_t*>(b->as<const uint8_t>() + off);
      float* Y = y->ptr();
      const size_t HW = size_t(T.h) * T.w;
      const int G = (T.c + 7) / 8;
      // (blocks of 1024 pixels of a channel group, on all cores)
      const size_t nb = (HW + 1023) / 1024;
      cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const size_t g = size_t(i) / nb, k0 = (size_t(i) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
          layout::halfToFloat(raw + g * HW * 8, Y + g * 8 * HW, HW, std::min(8, T.c - int(g) * 8), k0, k1, T.q.scale);
        }
      }, 4);
    };
  return [=] {
    b->syncFromDevice(off, sync_bytes);
    const int8_t* raw = b->as<const int8_t>() + off;
    float* Y = y->ptr();
    const size_t HW = size_t(T.h) * T.w;
    const float s = T.q.scale;
    const int zp = T.q.zero_point - 128;
    const size_t G = size_t(T.c + 15) / 16;
    // (blocks of 1024 pixels of a channel group, on all cores)
    const size_t nb = (HW + 1023) / 1024;
    cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
      for (int64_t i = a; i < e; ++i) {
        const size_t g = size_t(i) / nb, k0 = (size_t(i) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
        layout::int8ToFloat(raw + g * HW * 16, Y + g * 16 * HW, HW, std::min(16, T.c - int(g) * 16), k0, k1, s, zp);
      }
    }, 4);
  };
}

  /// A max pool on the CPU from one NPU tensor to another, in their own layout
  /// and format: the maximum of the stored values is that of the real ones.
  cpu::Kernel npuPoolOnCpu(int in, int out, int k, int stride, int pad_top, int pad_left) {
    const NpuTensor X = npu[size_t(in)], Y = npu[size_t(out)];
    Buffer *bi = buf(in), *bo = buf(out);
    const size_t oi = offsetBytes(in), oo = offsetBytes(out), ni = plainBytes(in), no = plainBytes(out);
    const auto run = [=](auto zero) {
      using V = decltype(zero);
      constexpr int kLanes = 16 / int(sizeof(V));
      const V* x = reinterpret_cast<const V*>(bi->as<const uint8_t>() + oi);
      V* y = reinterpret_cast<V*>(bo->as<uint8_t>() + oo);
      const V least = sizeof(V) == 1 ? V(-128) : V(-std::numeric_limits<float>::infinity());
      cpu::parallelFor(int64_t((X.c + kLanes - 1) / kLanes) * Y.h, [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const int g = int(i / Y.h), oy = int(i % Y.h);
          const V* s = x + size_t(g) * X.h * X.w * kLanes;
          V* d = y + (size_t(g) * Y.h + oy) * Y.w * kLanes;
          const int y0 = std::max(oy * stride - pad_top, 0), y1 = std::min(oy * stride - pad_top + k, X.h);
          for (int ox = 0; ox < Y.w; ++ox, d += kLanes) {
            const int x0 = std::max(ox * stride - pad_left, 0), x1 = std::min(ox * stride - pad_left + k, X.w);
            V m[kLanes];
            std::fill(m, m + kLanes, least);
            for (int r = y0; r < y1; ++r)
              for (const V *v = s + (size_t(r) * X.w + x0) * kLanes, *end = v + (x1 - x0) * kLanes; v < end; v += kLanes)
                for (int c = 0; c < kLanes; ++c) m[c] = v[c] > m[c] ? v[c] : m[c];
            std::copy(m, m + kLanes, d);
          }
        }
      }, 4);
    };
    const auto own = ownLines(out);
    return [=] {
      bi->syncFromDevice(oi, ni);
      own();
      if (X.f16) run(__fp16(0));
      else run(int8_t(0));
      bo->syncToDevice(oo, no);
    };
  }

  cpu::Kernel cpuToNpu(const cpu::Tensor* x, int t, bool rows = false, long slice = -1) {
    const size_t at = slice >= 0 ? size_t(slice) : 0;
    Impl& p = *this;
  const NpuTensor T = p.npu[size_t(t)];
  Buffer* b = p.buf(t);
  const size_t off = p.offsetBytes(t);
  const size_t sync_bytes = p.plainBytes(t);
  if (slice >= 0 ? x->numel() < at + size_t(T.c) * T.h * T.w : x->numel() != size_t(T.c) * T.h * T.w)
    fail("CpuToNpu: element counts differ");
  if (slice >= 0 && !rows) fail("CpuToNpu: a slice needs the rows layout");
  const auto own = p.ownLines(t);
  if (rows)
    return [=] {
      own();
      const size_t HW = size_t(T.h) * T.w, C = size_t(T.c);
      uint8_t* base = b->as<uint8_t>() + off;
      const float* X = x->ptr() + at;
      const float inv = 1.f / T.q.scale;
      const int zp = T.q.zero_point;
      const int64_t min_blk = std::max<int64_t>(1, int64_t(8192 / std::max<size_t>(1, 32 * C)));
      cpu::parallelFor(int64_t((HW + 31) / 32), [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const size_t m0 = size_t(i) * 32, m1 = std::min(HW, m0 + 32);
          if (T.f16) layout::rowsFloatToHalf(X, reinterpret_cast<uint16_t*>(base), HW, C, m0, m1, inv);
          else layout::rowsFloatToInt8(X, reinterpret_cast<int8_t*>(base), HW, C, m0, m1, inv, zp);
        }
      }, min_blk);
      b->syncToDevice(off, sync_bytes);
    };
  if (T.f16)
    return [=] {
      own();
      uint16_t* raw = reinterpret_cast<uint16_t*>(b->as<uint8_t>() + off);
      const float* X = x->ptr();
      const size_t HW = size_t(T.h) * T.w;
      const int G = (T.c + 7) / 8;
      // (blocks of 1024 pixels of a channel group, on all cores)
      const size_t nb = (HW + 1023) / 1024;
      cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
        for (int64_t i = a; i < e; ++i) {
          const size_t g = size_t(i) / nb, k0 = (size_t(i) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
          layout::floatToHalf(X + g * 8 * HW, raw + g * HW * 8, HW, std::min(8, T.c - int(g) * 8), k0, k1, T.q.scale);
        }
      }, 4);
      b->syncToDevice(off, sync_bytes);
    };
  return [=] {
    own();
    int8_t* raw = b->as<int8_t>() + off;
    const float* X = x->ptr();
    const size_t HW = size_t(T.h) * T.w;
    const float inv = 1.f / T.q.scale;
    const int zp = T.q.zero_point;
    const size_t G = size_t(T.c + 15) / 16;
    // (blocks of 1024 pixels of a channel group, on all cores)
    const size_t nb = (HW + 1023) / 1024;
    cpu::parallelFor(int64_t(G) * int64_t(nb), [&](int64_t a, int64_t e) {
      for (int64_t i = a; i < e; ++i) {
        const size_t g = size_t(i) / nb, k0 = (size_t(i) % nb) * 1024, k1 = std::min(HW, k0 + 1024);
        layout::floatToInt8(X + g * 16 * HW, raw + g * HW * 16, HW, std::min(16, T.c - int(g) * 16), k0, k1, inv, zp);
      }
    }, 4);
    b->syncToDevice(off, sync_bytes);
  };
}

};

Model::Model(const Device& dev, const std::string& path, int core, bool fuse_pools, bool pack_rows) try
    : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  const TrimOnExit trim;  // (destroyed last: after the tree and the file's bytes)
  // The file's bytes and its tree live while the model loads: the weights go
  // to NPU buffers, the CPU's constants to its own memory, straight from the
  // file (Value::at), and both are gone when the constructor returns.
  const FileBytes bytes(path);
  if (bytes.size() < 8 || std::memcmp(bytes.data(), "RNPU", 4) != 0) fail(path + " is not an .rnpu file");
  uint32_t ver;
  std::memcpy(&ver, bytes.data() + 4, 4);
  if (ver > 4) fail(path + ": .rnpu format " + std::to_string(ver) + ", made by a newer compiler: update RCDL (this version reads formats 3 and 4)");
  if (ver < 3) fail(path + ": .rnpu format " + std::to_string(ver) + ": compile the model with scripts/rnpu (this version reads formats 3 and 4; 2 is Network's)");
  const mpack::Value file = mpack::Parser(bytes.data() + 8, bytes.size() - 8, ver == 4).parse();
  const mpack::Value& F = file;
  if (F.has("chips")) {  // (what the file was compiled for; without a list, these two)
    const std::string mine = p.dev.isRk3576() ? "rk3576" : "rk3588";
    bool listed = false;
    std::string all;
    for (const mpack::Value& c : F["chips"].list) {
      listed = listed || c.asStr() == mine;
      all += (all.empty() ? "" : ", ") + c.asStr();
    }
    if (!listed) fail(path + ": compiled for " + all + ", and this chip is an " + (p.dev.isRk3576() ? "RK3576" : "RK3588"));
  }
  const mpack::Value& T = F["tensors"];
  const size_t nt = T.size();
  p.cpu.resize(nt);
  p.npu.resize(nt);
  p.names.resize(nt);
  for (size_t t = 0; t < nt; ++t) {
    const mpack::Value& tv = T[t];
    cpu::Tensor& ct = p.cpu[t];
    p.names[t] = tv["name"].asStr();
    ct.shape = tv["shape"].ints();
    int64_t elements = 1;
    for (int64_t d : ct.shape) {
      if (d < 0 || (d > 0 && elements > cpu::kMaxElements / d) || d > cpu::kMaxElements) fail("tensor " + p.names[t] + ": a shape out of range");
      elements *= d;
    }
    if (tv["where"].asStr() == "npu") {
      Impl::NpuTensor& nt_ = p.npu[t];
      nt_.on = true;
      nt_.c = side(tv["c"], "an NPU tensor's channels");
      nt_.h = side(tv["h"], "an NPU tensor's height");
      nt_.w = side(tv["w"], "an NPU tensor's width");
      nt_.root = int(within(tv["root"], -1, int64_t(nt) - 1, "an NPU tensor's root"));
      nt_.off = int(within(tv["off"], 0, kMaxSide, "an NPU tensor's offset"));
      nt_.q = quantOf(tv["q"]);
      if (int64_t(nt_.h) * nt_.w > cpu::kMaxElements / (int64_t(nt_.off) + nt_.c + 15)) fail("tensor " + p.names[t] + ": a shape out of range");
      if (!(nt_.q.scale > 0) || !std::isfinite(nt_.q.scale)) fail("tensor " + p.names[t] + ": a scale that is not a positive number");
      nt_.f16 = tv.getStr("fmt", "i8") == "f16";
      if (nt_.off % nt_.ca()) fail("an NPU tensor at a channel offset that is not a whole number of atoms");
      continue;
    }
    if (tv.has("data")) {
      // A constant: its own copy (the file's bytes are gone once the model
      // has loaded).
      const mpack::Value::Span d = tv["data"].bytes();
      p.const_tensors.insert(int(t));
      if (d.size != ct.numel() * sizeof(float)) fail("tensor " + p.names[t] + ": data size");
      ct.data.resize(ct.numel());
      if (d.size) std::memcpy(ct.data.data(), d.data, d.size);
    }
    // Every other CPU tensor gets its storage below: the inputs and outputs
    // their own, the rest a place in the arena.
  }
  auto check = [&](int64_t id) -> int {
    if (id < 0 || size_t(id) >= nt) fail("a reference to a tensor that does not exist");
    return int(id);
  };
  for (size_t t = 0; t < nt; ++t)
    if (p.npu[t].on && p.npu[t].root >= 0 && (!p.npu[size_t(check(p.npu[t].root))].on || p.npu[size_t(p.npu[t].root)].root >= 0))
      fail("a malformed NPU tensor view");

  // Which CPU tensors hold their values already, as the nodes are gone through: 1, or 2 where
  // conversions have filled a part.
  std::vector<char> made(nt, 0);
  for (int t : p.const_tensors) made[size_t(t)] = 1;

  // Inputs. An image the NPU reads itself lives in an NPU buffer.
  for (const mpack::Value& iv : F["inputs"].list) {
    Impl::In in;
    in.tensor = check(iv["tensor"].asInt());
    in.u8 = iv["dtype"].asStr() == "u8";
    in.raw = iv["layout"].asStr() == "nhwc";
    if (made[size_t(in.tensor)] || p.npu[size_t(in.tensor)].on) fail("an input that is a constant, an NPU tensor or an input already");
    made[size_t(in.tensor)] = 1;
    cpu::Tensor* t = &p.cpu[size_t(in.tensor)];
    if (in.raw) {
      const size_t nb = t->numel() * (in.u8 ? 1 : 4);
      t->raw_f32 = !in.u8;
      t->data.clear();
      if (T[size_t(in.tensor)].getInt("npu_raw", 0)) {
        Impl::NpuTensor& r = p.npu[size_t(in.tensor)];
        r.raw = true;
        r.raw_bytes = nb;
      } else {
        t->raw.assign(nb, 0);
      }
    } else if (in.u8) {
      fail("a uint8 input that is not an image");
    }
    p.ins.push_back(in);
    ModelTensorInfo info;
    info.name = T[size_t(in.tensor)]["name"].asStr();
    // An input fed NHWC is the compiler's "<name>:raw": report the model's name.
    if (info.name.size() > 4 && info.name.compare(info.name.size() - 4, 4, ":raw") == 0)
      info.name.resize(info.name.size() - 4);
    info.shape = t->shape;
    info.u8 = in.u8;
    info.nhwc = in.raw;
    p.in_info.push_back(info);
  }
  for (const mpack::Value& ov : F["outputs"].list) {
    const int id = check(ov.asInt());
    if (p.npu[size_t(id)].on) fail("an output on the NPU (the compiler must convert it)");
    for (const Impl::In& in : p.ins)
      if (in.raw && in.tensor == id) fail("an output that is an image input as fed");
    p.outs.push_back(id);
    ModelTensorInfo info;
    info.name = T[size_t(id)]["name"].asStr();
    info.shape = p.cpu[size_t(id)].shape;
    p.out_info.push_back(info);
  }

  // Who reads each tensor: a max pool can take a convolution's output on the
  // fly only if nothing else needs that output in memory.
  std::vector<int> readers(nt, 0), slices(nt, 0);
  for (const mpack::Value& nv : F["nodes"].list)
    for (const mpack::Value& v : nv["in"].list)
      if (v.asInt() >= 0) ++readers[size_t(check(v.asInt()))];
  for (int o : p.outs) ++readers[size_t(o)];
  for (size_t t = 0; t < nt; ++t)
    if (p.npu[t].on && p.npu[t].root >= 0) ++slices[size_t(p.npu[t].root)];

  // NPU operators first: their sizes decide the buffers.
  std::vector<size_t> need(nt, 0);
  auto require = [&](int t, size_t b) { need[size_t(t)] = std::max(need[size_t(t)], b); };
  struct Pending {
    int op = -1;  // an NPU op, or
    const mpack::Value* node = nullptr;  // a CPU node / conversion, or
    int part = -1;  // the copy of an NPU tensor to its place in a shared buffer (toPlace)
  };
  std::vector<Pending> order;
  const std::vector<mpack::Value>& nodes = F["nodes"].list;
  for (size_t ni = 0; ni < nodes.size(); ++ni) {
    const mpack::Value& nv = nodes[ni];
    const std::string op = nv["op"].asStr();
    std::vector<int> in, out;
    for (const mpack::Value& v : nv["in"].list) in.push_back(v.asInt() < 0 ? -1 : check(v.asInt()));
    for (const mpack::Value& v : nv["out"].list) out.push_back(check(v.asInt()));
    // Values are read after they are made, and made once (in parts: by conversions of a slice each).
    // What follows (lives, shared memory, chains followed backwards) rests on it.
    auto wants = [&](int t, const char* what) {
      if (!p.npu[size_t(t)].on && !made[size_t(t)]) fail(op + ": " + what + " " + p.names[size_t(t)] + " is read before it is made");
    };
    for (int t : in)
      if (t >= 0) wants(t, "an input");
    for (const char* k : {"dyn_w", "dyn_b"})
      if (nv.has(k)) {
        const int t = check(nv[k].asInt());
        if (p.npu[size_t(t)].on || p.npu[size_t(t)].raw || !p.cpu[size_t(t)].raw.empty()) fail(op + ": run-time weights that are not a CPU tensor");
        wants(t, "the run-time weights");
        ++readers[size_t(t)];  // these CPU tensors need not appear in the input list
      }
    for (int t : out) {
      if (p.npu[size_t(t)].on) continue;
      const char how = op == "NpuToCpu" && nv.getInt("at", -1) >= 0 ? 2 : 1;
      if (made[size_t(t)] && (made[size_t(t)] != 2 || how != 2)) fail(op + ": " + p.names[size_t(t)] + " is made twice");
      made[size_t(t)] = how;
    }
    // (weights a kernel takes over as it is built)
    if (((op == "LSTM" || op == "GRU" || op == "RNN") || nv.getInt("w16", 0) != 0) && in.size() > 1 && in[1] >= 0 && !p.const_tensors.count(in[1]))
      fail(op + ": weights that are not constant");
    if (op == "NpuToCpu" || op == "CpuToNpu") {
      const bool to = op == "CpuToNpu";
      if (in.size() != 1 || out.size() != 1 || in[0] < 0) fail(op + ": one input and one output");
      const int n = to ? out[0] : in[0], c = to ? in[0] : out[0];
      if (!p.npu[size_t(n)].on || p.npu[size_t(n)].raw) fail(op + ": " + p.names[size_t(n)] + " is not an NPU tensor");
      if (p.npu[size_t(c)].on || p.npu[size_t(c)].raw || !p.cpu[size_t(c)].raw.empty()) fail(op + ": " + p.names[size_t(c)] + " is not a CPU tensor");
      if (nv.has("at")) within(nv["at"], -1, cpu::kMaxElements, "at");
    }
    if (op.rfind("Npu", 0) != 0 || op == "NpuToCpu") {
      Pending pd;
      pd.node = &nv;
      order.push_back(pd);
      if (op == "NpuToCpu") require(in.at(0), p.plainBytes(in[0]));
      continue;
    }
    for (int t : in)
      if (t < 0 || !(p.npu[size_t(t)].on || p.npu[size_t(t)].raw)) fail(op + ": an input that is not on the NPU");
    for (int t : out)
      if (!p.npu[size_t(t)].on) fail(op + ": an output that is not on the NPU");
    Impl::NpuOp L;
    L.in = in.at(0);
    L.in2 = in.size() > 1 ? in[1] : -1;
    L.out = out.at(0);
    const Impl::NpuTensor& X = p.npu[size_t(L.in)];
    const Impl::NpuTensor& Y = p.npu[size_t(L.out)];
    try {
      if (op == "NpuConv") {
        Conv2dDesc d;
        d.in_h = side(nv["in_h"], "in_h");
        d.in_w = side(nv["in_w"], "in_w");
        d.in_c = side(nv["in_c"], "in_c");
        d.out_c = side(nv["out_c"], "out_c");
        d.kernel_h = int(within(nv["kh"], 1, 16, "kh"));
        d.kernel_w = int(within(nv["kw"], 1, 16, "kw"));
        d.stride = int(within(nv["sw"], 1, 16, "sw"));
        d.stride_h = int(within(nv["sh"], 0, 16, "sh"));
        const mpack::Value& pads = nv["pads"];
        d.pad_top = small(pads[0], "pads");
        d.pad_bottom = small(pads[1], "pads");
        d.pad_left = small(pads[2], "pads");
        d.pad_right = small(pads[3], "pads");
        d.depthwise = nv["depthwise"].asInt() != 0;
        if (nv.has("deconv")) d.deconv = int(within(nv["deconv"], 0, 16, "deconv"));
        if (nv.has("dil")) {
          d.dilation_h = small(nv["dil"][0], "dil");
          d.dilation = small(nv["dil"][1], "dil");
        }
        if (nv.has("deconv_h")) d.deconv_h = int(within(nv["deconv_h"], 0, 16, "deconv_h"));
        d.relu = nv["relu"].asInt() != 0;
        const int act = int(nv["act"].asInt());
        if (act < 0 || act > int(Activation::kTable)) fail("NpuConv: unknown activation");
        if (act == int(Activation::kTable)) d.lut_table = nv["lut_table"].floats();
        d.activation = Activation(act);
        d.act_alpha = float(nv.getFloat("act_alpha", 0.0));
        d.act_beta = float(nv.getFloat("act_beta", 0.0));
        d.add = nv["add"].asInt() != 0;
        d.input = quantOf(nv["in_q"]);
        d.output = quantOf(nv["out_q"]);
        d.weight = quantOf(nv["w_q"]);
        if (d.add) d.addend = quantOf(nv["add_q"]);
        d.fp16 = nv.getInt("fp16", 0) != 0;
        d.add_mul = nv.getInt("add_mul", 0) != 0;
        d.add_min = nv.getInt("add_min", 0) != 0;
        d.bf16 = nv.getInt("bf16", 0) != 0;
        d.packed_input = nv.getInt("packed_input", 0) != 0;
        if (d.add && L.in2 < 0) fail("NpuConv: no addend");
        // A sum takes its addend as it is (its unit the output's); a product
        // has the addend's scale folded into its weights by the compiler.
        if (d.fp16 && d.add && (L.in2 < 0 || Y.q.scale != 1.f || (!d.add_mul && p.npu[size_t(L.in2)].q.scale != 1.f)))
          fail("NpuConv: an fp16 addend and output in unit scale");
        d.lut_out_step = float(nv.getFloat("lut_step", 0.0));
        if (nv.has("prelu")) d.prelu = nv["prelu"].floats();
        d.prelu_in_absmax = float(nv.getFloat("prelu_in_absmax", 0.0));
        d.post_mul = float(nv.getFloat("post_mul", 1.0));
        d.post_add = float(nv.getFloat("post_add", 0.0));
        if (nv.has("row_scale")) d.row_scale = nv["row_scale"].floats();
        if (nv.has("col_scale")) d.col_scale = nv["col_scale"].floats();
        d.weight_scales = nv["w_scales"].floats();
        for (int64_t v : nv["w_zps"].ints()) d.weight_zero_points.push_back(int(std::clamp<int64_t>(v, -1, 256)));  // (0..255: the layer checks)
        if (nv.has("pixels")) {
          const mpack::Value& px = nv["pixels"];
          d.pixels.enabled = true;
          const auto mean = px["mean"].floats(), sd = px["std"].floats();
          if (sd.size() < mean.size()) fail("NpuConv: a mean without its std");
          for (size_t k = 0; k < mean.size() && k < 4; ++k) {
            d.pixels.mean[k] = mean[k];
            d.pixels.std[k] = sd[k];
          }
          d.pixels.channels = small(px["channels"], "pixel channels");
          if (!X.raw) fail("a pixel-input convolution whose input is not an image");
        } else if (X.c != d.in_c || X.h != d.in_h || X.w != d.in_w) {
          fail("NpuConv: the input tensor's shape differs from the convolution's");
        }
        if (Y.c != d.out_c || Y.h != d.outH() || Y.w != d.outW())
          fail("NpuConv: the output tensor's shape differs from the convolution's");
        d.pack_rows = pack_rows && !nv.has("dyn_w");
        if (nv.has("dyn_w")) {
          L.dyn_w = check(nv["dyn_w"].asInt());
          for (const char* k : {"dyn_off", "dyn_stride", "dyn_b_off"})
            if (nv.has(k)) within(nv[k], 0, cpu::kMaxElements, k);
          L.dyn_off = size_t(nv.getInt("dyn_off", 0));
          L.dyn_scale = float(nv.getFloat("dyn_scale", 1.0));
          L.dyn_stride = size_t(nv.getInt("dyn_stride", 0));
          L.dyn_t = nv.getInt("dyn_t", 0) != 0;
          L.dyn_k = d.in_c;
          L.dyn_n = d.out_c;
          L.dyn_dw = d.depthwise;
          if (!d.fp16 || d.kernel_h != 1 || d.kernel_w != 1) fail("NpuConv: run-time weights need an fp16 1x1");
          const size_t rows = L.dyn_dw ? 1 : L.dyn_t ? size_t(L.dyn_n) : size_t(L.dyn_k);
          const size_t cols = L.dyn_dw ? size_t(d.out_c) : L.dyn_t ? size_t(L.dyn_k) : size_t(L.dyn_n);
          const size_t st = L.dyn_stride ? L.dyn_stride : cols;
          if (st < cols || p.cpu[size_t(L.dyn_w)].numel() < L.dyn_off + (rows - 1) * st + cols)
            fail("NpuConv: run-time weights past the end of their tensor");
          if (nv.has("dyn_b")) {
            L.dyn_b = check(nv["dyn_b"].asInt());
            L.dyn_b_off = size_t(nv.getInt("dyn_b_off", 0));
            if (p.cpu[size_t(L.dyn_b)].numel() < L.dyn_b_off + size_t(d.out_c))
              fail("NpuConv: run-time bias past the end of its tensor");
          }
        }
        // (read in place from the file: the sizes say how far)
        const mpack::Value::Span w = nv["weights"].bytes();
        const mpack::Value::Span b = nv["bias"].bytes();
        if (b.size != size_t(d.out_c) * 4) fail("NpuConv: bias size");
        const size_t w_need = size_t(d.out_c) * size_t(d.kernel_h) * size_t(d.kernel_w) *
                              size_t(d.depthwise ? 1 : d.in_c) * (d.fp16 ? 2 : 1);
        if (w.size != w_need) fail("NpuConv: weights size");
        std::vector<int32_t> bias(size_t(d.out_c));
        std::memcpy(bias.data(), b.data, b.size);
        // A max pool right after, alone in reading the output, runs in the
        // convolution's task when the convolution fits one task on one core.
        if (ni + 1 < nodes.size() && core != kAllCores && fuse_pools) {
          const mpack::Value& nx = nodes[ni + 1];
          // ... and its windows reach the last row and column: the unit cannot
          // be given fewer than the convolution writes, and a row it leaves
          // unread hangs a later pool (Pool2d's comment).
          const auto reaches = [](const PoolNode& n, int in, int before, int after) {
            const int out = (in + before + after - n.k) / n.stride + 1;
            return (out - 1) * n.stride - before + n.k >= in;
          };
          const bool pools = nx["op"].asStr() == "NpuPool" && nx["in"][0].asInt() == L.out && readers[size_t(L.out)] == 1 &&
                             slices[size_t(L.out)] == 0 && p.npu[size_t(L.out)].root < 0;
          const PoolNode n = pools ? poolOf(nx) : PoolNode{};
          if (pools && n.unit() && reaches(n, d.outH(), n.top, n.bottom) && reaches(n, d.outW(), n.left, n.right)) {
            Conv2dDesc fd = d;
            fd.max_pool.enabled = true;
            fd.max_pool.kernel = n.k;
            fd.max_pool.stride = n.stride;
            fd.max_pool.pad_top = n.top;
            fd.max_pool.pad_bottom = n.bottom;
            fd.max_pool.pad_left = n.left;
            fd.max_pool.pad_right = n.right;
            const int pool_out = check(nx["out"][0].asInt());
            try {
              L.conv = std::make_unique<Conv2d>(dev, fd, reinterpret_cast<const uint8_t*>(w.data), bias.data(), core);
              L.out = pool_out;
              ++ni;  // the pool is done
            } catch (const Error&) {
              L.conv.reset();  // does not fit one task: the pool stays an operator of its own
            }
          }
        }
        if (!L.conv)
          L.conv = std::make_unique<Conv2d>(dev, d, reinterpret_cast<const uint8_t*>(w.data), bias.data(), core);
        // fp16 through the table: the output holds its integers, the tensor's
        // scale says in what unit.
        if (d.fp16 && L.conv->lutTable().out_step > 0 &&
            std::fabs(double(Y.q.scale) / L.conv->lutTable().out_step - 1.0) > 1e-6)
          fail("NpuConv: an fp16 lookup-table output whose tensor scale is not the table's step");
        require(L.in, L.conv->inputBytes());
        require(L.out, L.conv->outputBytes());
        if (L.in2 >= 0) require(L.in2, L.conv->addendBytes());
      } else if (op == "NpuPool") {
        Pool2dDesc d;
        d.in_h = X.h;
        d.in_w = X.w;
        d.channels = X.c;
        const PoolNode n = poolOf(nv);
        d.kernel_h = d.kernel_w = n.k;
        d.stride = n.stride;
        d.pad_top = n.top;
        d.pad_bottom = n.bottom;
        d.pad_left = n.left;
        d.pad_right = n.right;
        d.quant = quantOf(nv["q"]);
        d.fp16 = X.f16;
        if (X.f16 != Y.f16 || (X.f16 && X.q.scale != Y.q.scale)) fail("NpuPool: input and output formats differ");
        if (Y.c != d.channels || Y.h != d.outH() || Y.w != d.outW()) fail("NpuPool: output shape");
        if (!n.unit()) {
          Pending pd;
          pd.node = &nv;
          order.push_back(pd);
          require(L.in, p.plainBytes(L.in));
          require(L.out, p.plainBytes(L.out));
          continue;
        }
        L.pool = std::make_unique<Pool2d>(dev, d, core);
        require(L.in, L.pool->inputBytes());
        require(L.out, L.pool->outputBytes());
      } else if (op == "NpuAdd") {
        AddDesc d;
        if (L.in2 < 0) fail("NpuAdd: two operands");
        for (int t : {L.in, L.in2})
          if (p.npu[size_t(t)].c != Y.c || p.npu[size_t(t)].h != Y.h || p.npu[size_t(t)].w != Y.w) fail("NpuAdd: operand and output shapes differ");
        d.h = Y.h;
        d.w = Y.w;
        d.c = Y.c;
        d.a = quantOf(nv["a_q"]);
        d.b = quantOf(nv["b_q"]);
        d.output = quantOf(nv["out_q"]);
        d.relu = nv["relu"].asInt() != 0;
        d.fp16 = X.f16;
        d.mul = nv.getInt("mul", 0) != 0;
        d.max = nv.getInt("max", 0) != 0;
        d.bf16_out = nv.getInt("bf16", 0) != 0;
        if (X.f16 != Y.f16) fail("NpuAdd: inputs and output in different formats");
        if (d.fp16) {  // scales: a sum needs one unit, a product's is theirs multiplied
          const Impl::NpuTensor& B = p.npu[size_t(L.in2)];
          const double want = d.mul ? double(X.q.scale) * B.q.scale : double(X.q.scale);
          if ((!d.mul && X.q.scale != B.q.scale) || std::fabs(double(Y.q.scale) / want - 1.0) > 1e-6)
            fail("NpuAdd: fp16 operand and output scales do not match");
        }
        L.add = std::make_unique<Add>(dev, d, core);
        for (int t : {L.in, L.in2, L.out}) require(t, L.add->tensorBytes());
      } else if (op == "NpuDpu") {
        // A DPU-only stage configured register by register (LayerNorm's
        // bit trick and Newton steps, softmax's reductions, conversions
        // between int8 and fp16), on tensors the CPU never reads.
        DpuOpDesc d;
        d.c = Y.c;
        d.h = Y.h;
        d.w = Y.w;
        d.data_format = uint32_t(nv["data_format"].asInt());
        d.rdma_mode = uint32_t(nv["rdma_mode"].asInt());
        d.bs_cfg = uint32_t(nv["bs_cfg"].asInt());
        d.bs_alu = uint32_t(nv["bs_alu"].asInt());
        d.bs_mul = uint32_t(nv["bs_mul"].asInt());
        d.bn_cfg = uint32_t(nv["bn_cfg"].asInt());
        d.bn_alu = uint32_t(nv["bn_alu"].asInt());
        d.bn_mul = uint32_t(nv["bn_mul"].asInt());
        d.ew_cfg = uint32_t(nv["ew_cfg"].asInt());
        d.out_scale = uint32_t(nv["out_scale"].asInt());
        d.out_shift = uint32_t(nv.getInt("out_shift", 0));
        d.feature_mode = uint32_t(nv.getInt("feature_mode", 0x1e5));
        d.minmax = uint32_t(nv.getInt("minmax", 0));
        d.offset_pend = uint32_t(nv.getInt("offset_pend", 0));
        d.reduce = nv.getInt("reduce", 0) != 0;
        // The registers that say how wide a value and how long a surface is written: those the
        // buffers are sized for (bits 29 .. 31, the output's precision: 0 int8, 1 .. 3 of 16 bits).
        const uint32_t made_of = d.data_format >> 29;
        if (Y.f16 ? made_of < 1 || made_of > 3 : made_of != 0) fail("NpuDpu: data_format does not fit the output tensor");
        if (d.feature_mode != 0x1e5u && d.feature_mode != 0x800001e5u) fail("NpuDpu: an unknown feature_mode");
        if (d.reduce) d.c = X.c;  // (the input's channels, reduced to one atom)
        // The second input: the EW stage's operand, or (bn_mul_operand) the
        // BN stage's multiplier per channel, a [1, C, 1, 1] fp16 tensor.
        d.bn_mul_operand = nv.getInt("bn_mul_operand", 0) != 0;
        d.operand = L.in2 >= 0 && !d.bn_mul_operand;
        if (d.bn_mul_operand && (L.in2 < 0 || !p.npu[size_t(L.in2)].f16 || p.npu[size_t(L.in2)].c < d.c ||
                                 p.npu[size_t(L.in2)].h * p.npu[size_t(L.in2)].w != 1))
          fail("NpuDpu: a per-channel multiplier is an fp16 [1, C, 1, 1] tensor");
        d.bs_ow_cfg = uint32_t(nv.getInt("bs_ow_cfg", 0x2));
        if (nv.has("bn_mul_pc")) d.bn_mul_pc = nv["bn_mul_pc"].floats();
        // int8 on one side: a conversion between an int8 network and fp16.
        d.int8_in = !X.f16;
        d.int8_out = !Y.f16;
        if ((d.int8_in && d.int8_out) || (L.in2 >= 0 && !p.npu[size_t(L.in2)].f16) || (d.reduce && (d.int8_in || d.int8_out)))
          fail("NpuDpu: 16-bit tensors, or a conversion between int8 and fp16");
        L.dpu = std::make_unique<DpuOp>(dev, d, core);
        require(L.in, L.dpu->tensorBytes());
        if (L.in2 >= 0) require(L.in2, d.bn_mul_operand ? size_t((d.c + 7) / 8) * 16 : L.dpu->tensorBytes());
        L.dpu_channel_operand = d.bn_mul_operand;
        require(L.out, L.dpu->outputBytes());
      } else if (op == "NpuUpsample") {
        UpsampleDesc d;
        d.h = X.h;
        d.w = X.w;
        d.c = X.c;
        d.fp16 = X.f16;
        if (X.f16 != Y.f16 || (X.f16 && X.q.scale != Y.q.scale)) fail("NpuUpsample: input and output formats differ");
        if (Y.c != X.c || Y.h != 2 * X.h || Y.w != 2 * X.w) fail("NpuUpsample: output shape");
        L.up = std::make_unique<Upsample>(dev, d, core);
        require(L.in, L.up->inputBytes());
        require(L.out, L.up->outputBytes());
      } else {
        fail("unknown NPU operator " + op);
      }
    } catch (const Error& e) {
      fail(op + " -> " + T[size_t(L.out)]["name"].asStr() + ": " + e.what());
    }
    {
      std::ostringstream os;
      os << op << " -> " << T[size_t(L.out)]["name"].asStr();
      if (L.conv) {
        const Conv2dDesc& d = L.conv->desc();
        os << " [" << (d.depthwise ? "dw " : "") << d.kernel_h << "x" << d.kernel_w << "/" << d.strideH() << "x"
           << d.stride << " " << d.in_c << "->" << d.out_c << " " << d.in_w << "x" << d.in_h
           << (d.pixels.enabled ? " pixels" : "") << (d.add ? " +add" : "") << (d.relu ? " relu" : "")
           << (d.activation > Activation::kRelu ? " act" + std::to_string(int(d.activation)) : std::string())
           << (d.max_pool.enabled ? " +pool" : "") << ", " << L.conv->taskCount() << " tasks]";
      } else {
        os << " [" << X.c << "x" << X.h << "x" << X.w << "]";
      }
      L.what = os.str();
    }
    Pending pd;
    pd.op = int(p.ops.size());
    p.ops.push_back(std::move(L));
    order.push_back(pd);
  }
  for (int o : p.outs)
    if (!made[size_t(o)]) fail("output " + p.names[size_t(o)] + " is made by no operator");
  for (const Pending& pd : order)
    if (pd.node && (*pd.node)["op"].asStr() == "CpuToNpu") require(check((*pd.node)["out"][0].asInt()), p.plainBytes(check((*pd.node)["out"][0].asInt())));
  for (const Impl::In& in : p.ins)
    if (p.npu[size_t(in.tensor)].raw) require(in.tensor, p.npu[size_t(in.tensor)].raw_bytes);

  // Tensors that share a buffer: what an operator writes past its own tensor
  // must not land on one written before it, and a part must hold the buffer's
  // unit. Files made by rcdl up to 0.13.0 can break both. Such a tensor gets a
  // buffer of its own, and its values are copied to their place. A file whose
  // values are lost, or a part of them never written, does not load.
  std::vector<Impl::Place> place(nt);
  {
    std::vector<shared::Write> writes, tensors;
    std::vector<shared::Read> reads;
    const auto lies = [&](int t) {
      shared::Write w;
      w.tensor = t;
      w.root = p.rootOf(t);
      w.begin = p.offsetBytes(t);
      w.own = w.end = w.begin + p.plainBytes(t);
      return w;
    };
    for (size_t t = 0; t < nt; ++t)
      if (p.npu[t].on) tensors.push_back(lies(int(t)));
    const auto reading = [&](int t) {
      if (t >= 0 && p.npu[size_t(t)].on && !p.npu[size_t(p.rootOf(t))].raw) reads.push_back({lies(t), writes.size()});
    };
    // What the CPU joins of maps it took from this very place, and puts back there: the same values.
    std::map<int, std::pair<shared::Write, size_t>> taken_from;  // CPU tensor -> where, and after how many writes
    std::map<int, std::vector<int>> joined;                      // CPU tensor -> its parts, along the channels
    const auto puts_back = [&](const mpack::Value& nv, const shared::Write& w) {
      std::vector<std::pair<size_t, size_t>> same;
      const Impl::NpuTensor& N = p.npu[size_t(w.tensor)];
      const auto parts = joined.find(int(nv["in"][0].asInt()));
      if (parts == joined.end() || nv.getInt("at", -1) >= 0 || nv.getInt("rows", 0) != 0) return same;
      const size_t atom = size_t(N.ca()), pixels = size_t(N.h) * size_t(N.w) * 16;
      size_t c = 0;
      for (int t : parts->second) {
        const std::vector<int64_t>& shape = p.cpu[size_t(t)].shape;
        if (shape.size() != 4) return std::vector<std::pair<size_t, size_t>>{};
        const auto at = taken_from.find(t);
        const size_t n = size_t(shape[1]), b = w.begin + c / atom * pixels;
        if (at != taken_from.end() && c % atom == 0 && at->second.first.root == w.root && at->second.first.begin == b) {
          const size_t e = b + n / atom * pixels;
          bool kept = true;
          for (size_t k = at->second.second; k < writes.size(); ++k)
            kept = kept && !(writes[k].root == w.root && writes[k].begin < e && b < writes[k].end);
          if (kept && b < e) same.emplace_back(b, e);
        }
        c += n;
      }
      return same;
    };
    std::vector<int> to_cpu;
    for (const Pending& pd : order) {
      if (pd.op >= 0) {
        const Impl::NpuOp& L = p.ops[size_t(pd.op)];
        reading(L.in);
        reading(L.in2);
        if (L.dyn_w >= 0)  // (its weights may come straight from an NPU tensor the CPU took earlier: directDynWeights)
          for (int t : to_cpu) reading(t);
      } else if ((*pd.node)["op"].asStr() == "NpuToCpu") {
        const mpack::Value& nv = *pd.node;
        to_cpu.push_back(int(nv["in"][0].asInt()));
        reading(to_cpu.back());
        if (nv.getInt("at", -1) < 0 && nv.getInt("rows", 0) == 0 && !nv.has("pc_scale") && p.npu[size_t(to_cpu.back())].on)
          taken_from[int(nv["out"][0].asInt())] = {lies(to_cpu.back()), writes.size()};
      } else if ((*pd.node)["op"].asStr() == "Concat" && (*pd.node).getInt("axis", 0) == 1) {
        std::vector<int>& parts = joined[int((*pd.node)["out"][0].asInt())];
        for (const mpack::Value& v : (*pd.node)["in"].list) parts.push_back(int(v.asInt()));
      }
      const int t = pd.op >= 0 ? p.ops[size_t(pd.op)].out : (*pd.node)["out"].list.empty() ? -1 : int((*pd.node)["out"][0].asInt());
      if (t < 0 || !p.npu[size_t(t)].on) continue;
      // (an RK3576 writes no more than whole atoms: measured on 112 files that break the rule)
      const Impl::NpuOp* L = pd.op >= 0 && !dev.isRk3576() ? &p.ops[size_t(pd.op)] : nullptr;
      const size_t bytes = !L ? p.plainBytes(t) : L->conv ? L->conv->outputBytes() : L->pool ? L->pool->outputBytes() :
                           L->add ? L->add->tensorBytes() : L->dpu ? L->dpu->outputBytes() : L->up->outputBytes();
      shared::Write w = lies(t);
      w.end = std::max(w.own, w.begin + bytes);
      if (pd.node && (*pd.node)["op"].asStr() == "CpuToNpu") w.same = puts_back(*pd.node, w);
      writes.push_back(w);
    }
    std::set<int> move;
    const shared::Write* clash[2];
    for (size_t k : shared::apart(writes, reads, tensors, clash)) move.insert(writes[k].tensor);
    const auto again = [&](int t, const std::string& what) {
      fail("tensor " + p.names[size_t(t)] + " " + what + ": a compiler fault of earlier versions; "
           "compile this model again with rcdl 0.13.1 or newer");
    };
    if (clash[0]) again(clash[0]->tensor, "shares its place with " + p.names[size_t(clash[1]->tensor)]);
    if (const shared::Read* r = shared::unwritten(writes, reads)) again(r->what.tensor, "is read where nothing was written");
    std::vector<char> written(nt, 0);
    for (const shared::Write& w : writes) written[size_t(w.tensor)] = 1;
    for (size_t t = 0; t < nt; ++t) {
      const Impl::NpuTensor& N = p.npu[t];
      if (!N.on || N.root < 0) continue;
      const Impl::NpuTensor& R = p.npu[size_t(N.root)];
      if (N.f16 == R.f16 && N.q.scale == R.q.scale && N.q.zero_point == R.q.zero_point) continue;
      if (!N.f16 || !R.f16 || !written[t]) again(int(t), "has another unit than " + p.names[size_t(N.root)]);
      move.insert(int(t));
    }
    for (int t : move) {
      Impl::NpuTensor& N = p.npu[size_t(t)];
      Impl::Place& at = place[size_t(t)];
      if (N.root < 0) again(t, "is written over parts of itself");
      at.root = N.root;
      at.off = p.offsetBytes(t);
      at.gain = N.q.scale / p.npu[size_t(N.root)].q.scale;
      require(at.root, at.off + p.plainBytes(t));
      N.root = -1;
      N.off = 0;
    }
    if (!move.empty()) {
      std::vector<Pending> with;
      for (const Pending& pd : order) {
        with.push_back(pd);
        const int t = pd.op >= 0 ? p.ops[size_t(pd.op)].out : (*pd.node)["out"].list.empty() ? -1 : int((*pd.node)["out"][0].asInt());
        if (t < 0 || place[size_t(t)].root < 0) continue;
        Pending copy;
        copy.part = t;
        with.push_back(copy);
      }
      order = std::move(with);
    }
  }

  // Each root NPU tensor needs its buffer from the step that first writes
  // it to the last that reads it (any of its slices): roots whose lives do
  // not overlap share one (steps run strictly in order, an NPU segment's
  // operators one after another). An image input keeps its own.
  std::vector<size_t> root_bytes(nt, 0);
  for (size_t t = 0; t < nt; ++t) {
    if (!p.npu[t].on && !p.npu[t].raw) continue;
    size_t& rb = root_bytes[size_t(p.rootOf(int(t)))];
    rb = std::max(rb, p.offsetBytes(int(t)) + need[t]);
  }
  std::vector<long> first(nt, -1), last(nt, -1);
  auto touch = [&](int t, long step) {
    if (t < 0 || !(p.npu[size_t(t)].on || p.npu[size_t(t)].raw)) return;
    const size_t r = size_t(p.rootOf(t));
    if (first[r] < 0 || step < first[r]) first[r] = step;
    last[r] = std::max(last[r], step);
  };
  // A constant converted to the NPU (a map x is multiplied by) goes over once,
  // now: nothing else may write where it lies, so its buffer is its own, and
  // the conversion is no step of a run.
  std::vector<int> root_writers(nt, 0);
  for (const Pending& pd : order) {
    if (pd.op >= 0) {
      const int o = p.ops[size_t(pd.op)].out;
      if (o >= 0) ++root_writers[size_t(p.rootOf(o))];
    } else if (pd.part >= 0) {
      ++root_writers[size_t(place[size_t(pd.part)].root)];
    } else {
      for (const mpack::Value& v : (*pd.node)["out"].list)
        if (v.asInt() >= 0 && p.npu[size_t(v.asInt())].on) ++root_writers[size_t(p.rootOf(int(v.asInt())))];
    }
  }
  // A constant is brought over once, for all runs, only into a buffer that nothing
  // else writes: a part beside it could be written over it in every run (toPlace, or
  // an operator's whole groups), and it would not come back.
  std::vector<char> once(nt, 0);
  for (const Pending& pd : order)
    if (pd.node && (*pd.node)["op"].asStr() == "CpuToNpu" && T[size_t((*pd.node)["in"][0].asInt())].has("data") &&
        (*pd.node).getInt("at", -1) < 0 && !p.npu[size_t((*pd.node)["out"][0].asInt())].raw) {
      const size_t r = size_t(p.rootOf(int((*pd.node)["out"][0].asInt())));
      once[r] = root_writers[r] == 1;
    }
  // (run-time weights may be read from the NPU tensor their CPU tensor was brought over from,
  // directDynWeights: which one, and it lives until then)
  std::vector<int> dyn_source(nt, -1);
  if (!Impl::noDirect()) {
    std::vector<const mpack::Value*> maker(nt, nullptr);
    std::vector<int> writers(nt, 0);
    for (const Pending& pd : order)
      if (pd.node)
        for (const mpack::Value& v : (*pd.node)["out"].list)
          if (v.asInt() >= 0) maker[size_t(v.asInt())] = pd.node, ++writers[size_t(v.asInt())];
    for (const Impl::NpuOp& L : p.ops) {
      if (L.dyn_w < 0) continue;
      for (int t = L.dyn_w; t >= 0 && writers[size_t(t)] == 1;) {
        const mpack::Value& nv = *maker[size_t(t)];
        const std::string op = nv["op"].asStr();
        if (op == "NpuToCpu") {
          if (nv.getInt("at", -1) < 0 && !nv.has("pc_scale")) dyn_source[size_t(L.dyn_w)] = int(nv["in"][0].asInt());
          break;
        }
        if (!Impl::moves(op)) break;
        bool constant = true;  // (a Gather's indices)
        for (size_t k = 1; k < nv["in"].list.size(); ++k) {
          const int64_t c = nv["in"][k].asInt();
          constant = constant && (c < 0 || p.const_tensors.count(int(c)) != 0);
        }
        if (!constant) break;
        t = int(nv["in"][0].asInt());
      }
    }
  }
  for (size_t i = 0; i < order.size(); ++i) {
    const Pending& pd = order[i];
    if (pd.op >= 0) {
      const Impl::NpuOp& L = p.ops[size_t(pd.op)];
      touch(L.in, long(i));
      touch(L.in2, long(i));
      touch(L.out, long(i));
      if (L.dyn_w >= 0) touch(dyn_source[size_t(L.dyn_w)], long(i));
    } else if (pd.part >= 0) {
      touch(pd.part, long(i));
      touch(place[size_t(pd.part)].root, long(i));
    } else {
      for (const mpack::Value& v : (*pd.node)["in"].list) touch(int(v.asInt()), long(i));
      for (const mpack::Value& v : (*pd.node)["out"].list) touch(int(v.asInt()), long(i));
    }
  }
  const uint32_t mask = coreMaskOf(core, dev);
  p.bufs.assign(nt, nullptr);
  struct Slot {
    size_t bytes = 0;
    long busy_until = -1;
  };
  std::vector<Slot> slots;
  std::vector<int> slot_of(nt, -1);
  std::vector<size_t> roots;
  for (size_t t = 0; t < nt; ++t)
    if ((p.npu[t].on || p.npu[t].raw) && p.rootOf(int(t)) == int(t) && first[t] >= 0) roots.push_back(t);
  std::sort(roots.begin(), roots.end(), [&](size_t a, size_t b) { return first[a] < first[b]; });
  const bool reuse = std::getenv("RCDL_NPU_NO_REUSE") == nullptr;  // debugging (dumps) wants every tensor kept
  for (size_t r : roots) {
    const size_t bytes = std::max<size_t>(4096, (root_bytes[r] + 4095) / 4096 * 4096);
    int best = -1;
    if (!p.npu[r].raw && reuse && !once[r])
      for (size_t k = 0; k < slots.size(); ++k) {
        if (slots[k].busy_until >= first[r] || slots[k].busy_until == LONG_MAX) continue;
        // The smallest slot that holds it, else the largest (it grows).
        const bool fits = slots[k].bytes >= bytes;
        if (best < 0) best = int(k);
        else {
          const bool bfits = slots[size_t(best)].bytes >= bytes;
          if ((fits && !bfits) || (fits && bfits && slots[k].bytes < slots[size_t(best)].bytes) ||
              (!fits && !bfits && slots[k].bytes > slots[size_t(best)].bytes))
            best = int(k);
        }
      }
    if (best < 0) {
      best = int(slots.size());
      slots.push_back({});
    }
    Slot& sl = slots[size_t(best)];
    sl.bytes = std::max(sl.bytes, bytes);
    sl.busy_until = p.npu[r].raw || once[r] ? LONG_MAX : last[r];
    slot_of[r] = best;
  }
  for (const Slot& sl : slots) {
    p.pool.push_back(std::make_unique<Buffer>(dev, sl.bytes, Buffer::kCacheable, mask));
    p.pool.back()->syncToDevice();  // no dirty zero lines over what the NPU writes
  }
  for (size_t r : roots) p.bufs[r] = p.pool[size_t(slot_of[r])].get();
  for (const Impl::In& in : p.ins)
    if (p.npu[size_t(in.tensor)].raw && !p.bufs[size_t(in.tensor)]) fail("input " + p.names[size_t(in.tensor)] + " is read by no operator");
  for (const Impl::In& in : p.ins)
    if (p.npu[size_t(in.tensor)].raw) p.cpu[size_t(in.tensor)].raw_ext = p.bufs[size_t(in.tensor)]->as<const uint8_t>();

  // CPU tensors the same way: inputs and outputs (and, debugging, every
  // tensor) hold their own values; the others share an arena of float
  // blocks, a block for each run of tensors whose lives do not overlap
  // (Paraformer's encoder: 2758 tensors, 3.4 GB each on its own).
  {
    std::vector<long> cf(nt, -1), cl(nt, -1);
    auto ctouch = [&](int t, long step) {
      if (t < 0 || p.npu[size_t(t)].on || p.npu[size_t(t)].raw) return;
      if (cf[size_t(t)] < 0 || step < cf[size_t(t)]) cf[size_t(t)] = step;
      cl[size_t(t)] = std::max(cl[size_t(t)], step);
    };
    for (size_t i = 0; i < order.size(); ++i)
      if (order[i].node) {
        for (const mpack::Value& v : (*order[i].node)["in"].list) ctouch(int(v.asInt()), long(i));
        for (const mpack::Value& v : (*order[i].node)["out"].list) ctouch(int(v.asInt()), long(i));
      } else if (order[i].op >= 0 && p.ops[size_t(order[i].op)].dyn_w >= 0) {
        ctouch(p.ops[size_t(order[i].op)].dyn_w, long(i));  // run-time weights: read before its segment
        if (p.ops[size_t(order[i].op)].dyn_b >= 0) ctouch(p.ops[size_t(order[i].op)].dyn_b, long(i));
      }
    std::vector<char> own(nt, 0);
    for (const Impl::In& in : p.ins) own[size_t(in.tensor)] = 1;
    for (int o : p.outs) own[size_t(o)] = 1;
    std::vector<size_t> pooled, apart;  // (in the arena; with memory of their own)
    size_t outside = 0;                 // (floats)
    for (size_t t = 0; t < nt; ++t) {
      cpu::Tensor& ct = p.cpu[t];
      if (p.npu[t].on || p.npu[t].raw || ct.ext || !ct.data.empty() || !ct.raw.empty()) continue;
      if (own[t] || cf[t] < 0) {
        apart.push_back(t);
        outside += ct.numel();
        continue;
      }
      pooled.push_back(t);
    }
    // A Reshape's (or Identity's) result is its input's values: both in one
    // block, for as long as either is read. Nothing writes a tensor once it
    // is read, so no copy is needed (the kernel sees the same address).
    std::vector<size_t> rep(nt);
    std::iota(rep.begin(), rep.end(), size_t(0));
    auto root = [&](size_t t) {
      while (rep[t] != t) t = rep[t] = rep[rep[t]];
      return t;
    };
    std::vector<char> in_pool(nt, 0);
    for (size_t t : pooled) in_pool[t] = 1;
    for (const Pending& pd : order) {
      if (pd.op >= 0 || !reuse || pd.node == nullptr) continue;
      const std::string op = (*pd.node)["op"].asStr();
      const bool cast = op == "Cast" && (*pd.node)["to"].asStr() != "int" && (*pd.node)["to"].asStr() != "bool";
      if (op != "Reshape" && op != "Identity" && !cast) continue;
      const int64_t a = (*pd.node)["in"][0].asInt(), b = (*pd.node)["out"][0].asInt();
      if (a < 0 || b < 0 || !in_pool[size_t(a)] || !in_pool[size_t(b)] ||
          p.cpu[size_t(a)].numel() != p.cpu[size_t(b)].numel())
        continue;
      const size_t ra = root(size_t(a)), rb = root(size_t(b));
      if (ra != rb) rep[rb] = ra;
    }
    for (size_t t : pooled) {  // the class lives while any of its tensors does
      const size_t r = root(t);
      if (r == t) continue;
      cf[r] = std::min(cf[r], cf[t]);
      cl[r] = std::max(cl[r], cl[t]);
    }
    // An element-wise operator writes over an operand nothing reads after it: each result comes
    // from the values at its own place, and memory is read and written once, not read twice.
    static const char* const kElementwise[] = {"Add", "Sub", "Mul", "Div", "Max", "Min", "Pow", "Where", "Softmax", "Relu", "LeakyRelu",
                                               "Sigmoid", "HardSigmoid", "HardSwish", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg", "Erf",
                                               "Sin", "Cos", "Gelu", "Clip", "Elu", "Mish", "Softplus", "Reciprocal"};
    for (size_t i = 0; i < order.size(); ++i) {
      if (order[i].op >= 0 || !reuse || order[i].node == nullptr) continue;
      const mpack::Value& nv = *order[i].node;
      const std::string op = nv["op"].asStr();
      if (std::none_of(std::begin(kElementwise), std::end(kElementwise), [&](const char* k) { return op == k; })) continue;
      const int64_t b = nv["out"][0].asInt();
      if (nv["out"].list.size() != 1 || b < 0 || !in_pool[size_t(b)]) continue;
      const size_t rb = root(size_t(b));
      if (cf[rb] != long(i)) continue;
      for (const mpack::Value& v : nv["in"].list) {
        const int64_t a = v.asInt();
        if (a < 0 || !in_pool[size_t(a)] || p.cpu[size_t(a)].numel() != p.cpu[size_t(b)].numel()) continue;
        const size_t ra = root(size_t(a));
        if (ra == rb || cl[ra] != long(i)) continue;
        rep[rb] = ra;
        cl[ra] = std::max(cl[ra], cl[rb]);
        break;
      }
    }
    std::vector<size_t> kept;
    for (size_t t : pooled)
      if (root(t) == t) kept.push_back(t);
    std::sort(kept.begin(), kept.end(), [&](size_t a, size_t b) { return cf[a] < cf[b]; });
    struct Block {
      size_t floats = 0;
      long busy_until = -1;
    };
    std::vector<Block> blocks;
    std::vector<int> block_of(nt, -1);
    for (size_t t : kept) {
      const size_t n = std::max<size_t>(p.cpu[t].numel(), 1);
      int best = -1;
      for (size_t k = 0; reuse && k < blocks.size(); ++k) {  // debugging: each its own block
        if (blocks[k].busy_until >= cf[t]) continue;
        const bool fits = blocks[k].floats >= n;
        if (best < 0) best = int(k);
        else {
          const bool bfits = blocks[size_t(best)].floats >= n;
          if ((fits && !bfits) || (fits && bfits && blocks[k].floats < blocks[size_t(best)].floats) ||
              (!fits && !bfits && blocks[k].floats > blocks[size_t(best)].floats))
            best = int(k);
        }
      }
      if (best < 0) {
        best = int(blocks.size());
        blocks.push_back({});
      }
      blocks[size_t(best)].floats = std::max(blocks[size_t(best)].floats, n);
      blocks[size_t(best)].busy_until = cl[t];
      block_of[t] = best;
    }
    size_t total = 0;
    std::vector<size_t> base(blocks.size());
    for (size_t k = 0; k < blocks.size(); ++k) {
      base[k] = total;
      total += (blocks[k].floats + 15) / 16 * 16;  // 64-byte aligned blocks
    }
    // (a damaged shape: an error here, not the system out of memory while the zeros are written)
    outside += total;
    if (double(outside) * sizeof(float) > double(sysconf(_SC_PHYS_PAGES)) * double(sysconf(_SC_PAGESIZE)))
      fail(path + ": its tensors need more memory than this machine has");
    for (size_t t : apart) p.cpu[t].data.assign(p.cpu[t].numel(), 0.f);
    p.arena.assign(total, 0.f);
    for (size_t t : pooled) p.cpu[t].ext = p.arena.data() + base[size_t(block_of[root(t)])];
    p.arena_bytes = total * sizeof(float);
  }

  // Bind the NPU operators; steps in file order, consecutive NPU operators
  // one segment (one submission).
  for (Impl::NpuOp& L : p.ops) {
    if (L.conv) {
      L.conv->bindInput(p.buf(L.in), p.offsetBytes(L.in));
      L.conv->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
      if (L.in2 >= 0) L.conv->bindAddend(p.buf(L.in2), p.offsetBytes(L.in2));
    } else if (L.pool) {
      L.pool->bindInput(p.buf(L.in), p.offsetBytes(L.in));
      L.pool->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
    } else if (L.add) {
      L.add->bindA(p.buf(L.in), p.offsetBytes(L.in));
      L.add->bindB(p.buf(L.in2), p.offsetBytes(L.in2));
      L.add->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
    } else if (L.dpu) {
      L.dpu->bindInput(p.buf(L.in), p.offsetBytes(L.in));
      if (L.in2 >= 0 && L.dpu_channel_operand)
        L.dpu->bindChannelOperand(p.buf(L.in2), p.offsetBytes(L.in2));
      else if (L.in2 >= 0)
        L.dpu->bindOperand(p.buf(L.in2), p.offsetBytes(L.in2));
      L.dpu->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
    } else {
      L.up->bindInput(p.buf(L.in), p.offsetBytes(L.in));
      L.up->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
    }
  }
  const bool one_by_one = std::getenv("RCDL_NPU_ONE_BY_ONE") != nullptr;  // debugging: each op its own submission
  auto needsPrep = [&](int op) {
    const Impl::NpuOp& o = p.ops[size_t(op)];
    return o.conv && o.conv->needsPrepare();
  };
  for (const Pending& pd : order) {
    if (pd.op >= 0) {
      const bool barrier = needsPrep(pd.op) ||
          (!p.steps.empty() && !p.steps.back().ops.empty() && needsPrep(p.steps.back().ops.back()));
      if (p.steps.empty() || p.steps.back().ops.empty() || one_by_one || barrier) {
        Impl::Step s;
        s.what = "npu";
        p.steps.push_back(std::move(s));
      }
      p.steps.back().ops.push_back(pd.op);
      if (needsPrep(pd.op)) p.steps.back().prep.push_back(pd.op);
      continue;
    }
    if (pd.part >= 0) {
      Impl::Step s;
      s.what = "copy -> " + p.names[size_t(pd.part)];
      s.kernel = p.toPlace(pd.part, place[size_t(pd.part)]);
      p.steps.push_back(std::move(s));
      continue;
    }
    const mpack::Value& nv = *pd.node;
    const std::string op = nv["op"].asStr();
    std::vector<cpu::Tensor*> in, out;
    for (const mpack::Value& v : nv["in"].list) in.push_back(v.asInt() < 0 ? nullptr : &p.cpu[size_t(check(v.asInt()))]);
    for (const mpack::Value& v : nv["out"].list) out.push_back(&p.cpu[size_t(check(v.asInt()))]);
    Impl::Step s;
    s.what = op;
    if (!nv["out"].list.empty()) s.what += " -> " + T[size_t(nv["out"][0].asInt())]["name"].asStr();
    s.in = in;
    s.out = out;
    s.node = &nv;
    s.out = out;
    try {
      if (op == "NpuToCpu")
        {
          s.kernel = p.npuToCpu(int(nv["in"][0].asInt()), out.at(0), nv.getInt("rows", 0) != 0, long(nv.getInt("at", -1)),
                                nv.has("pc_scale") ? nv["pc_scale"].floats() : std::vector<float>(),
                                nv.has("pc_zp") ? nv["pc_zp"].floats() : std::vector<float>());
          if (nv.getInt("at", -1) < 0 && !nv.has("pc_scale")) {
            s.whole_npu = int(nv["in"][0].asInt());
            s.whole_rows = nv.getInt("rows", 0) != 0;
          }
          if (nv.getInt("rows", 0) != 0 && nv.getInt("at", -1) < 0) {
            s.from_npu = int(nv["in"][0].asInt());
            s.to_cpu = out.at(0);
          }
          if (nv.getInt("rows", 0) == 0 && nv.getInt("at", -1) < 0 && !nv.has("pc_scale") &&
              !p.npu[size_t(nv["in"][0].asInt())].f16)
            s.int8_npu = int(nv["in"][0].asInt());
        }
      else if (op == "CpuToNpu")
        s.kernel = p.cpuToNpu(in.at(0), int(nv["out"][0].asInt()), nv.getInt("rows", 0) != 0, long(nv.getInt("at", -1)));
      else if (op == "NpuPool")
        s.kernel = p.npuPoolOnCpu(int(nv["in"][0].asInt()), int(nv["out"][0].asInt()), int(nv["k"].asInt()), int(nv["stride"].asInt()),
                                  int(nv["pads"].ints()[0]), int(nv["pads"].ints()[2]));
      else s.kernel = cpu::build(nv, in, out);
    } catch (const Error& e) {
      fail(s.what + ": " + e.what());
    }
    if (op == "CpuToNpu" && once[size_t(p.rootOf(int(nv["out"][0].asInt())))]) {
      s.kernel();
      continue;
    }
    p.steps.push_back(std::move(s));
  }
  int seg = 0;
  for (Impl::Step& s : p.steps) {
    if (s.ops.empty()) continue;
    for (int k : s.ops)
      if (p.ops[size_t(k)].dyn_w >= 0) s.dyn.push_back(k);
    s.prog = std::make_unique<Program>(dev, core);
    for (int k : s.ops) s.prog->append(p.ops[size_t(k)].commands());
    s.prog->compile();
    s.what = "npu segment " + std::to_string(seg++) + " (" + std::to_string(s.ops.size()) + " ops, " +
             std::to_string(s.prog->taskCount()) + " tasks)";
    if (s.ops.size() == 1) s.what += ": " + p.ops[size_t(s.ops[0])].what;
  }
  p.directDynWeights(dyn_source);
  p.tabulateInt8();
  p.tabulateUnary();
  p.fuseRmsNorm();
  p.fuseNpuToCpuBinary();
  p.fuseInputTranspose(F["inputs"], readers, slices, root_writers);
  for (Impl::Step& s : p.steps) s.node = nullptr;  // (the tree goes now)
} catch (const Error&) {
  throw;
} catch (const std::bad_alloc&) {
  fail(path + ": not enough memory to load it");
} catch (const std::exception& e) {
  fail(path + ": " + e.what());
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

int Model::inputCount() const { return int(p_->ins.size()); }
const ModelTensorInfo& Model::inputInfo(int i) const { return p_->in_info.at(size_t(i)); }
int Model::outputCount() const { return int(p_->outs.size()); }
const ModelTensorInfo& Model::outputInfo(int i) const { return p_->out_info.at(size_t(i)); }

void Model::setInput(int i, const void* data, size_t bytes) {
  Impl& p = *p_;
  const Impl::In& in = p.ins.at(size_t(i));
  cpu::Tensor& t = p.cpu[size_t(in.tensor)];
  const Impl::NpuTensor& nt = p.npu[size_t(in.tensor)];
  if (nt.raw) {
    if (bytes != nt.raw_bytes) fail("input " + std::to_string(i) + ": expected " + std::to_string(nt.raw_bytes) + " bytes");
    Buffer* b = p.bufs[size_t(in.tensor)];
    std::memcpy(b->data(), data, bytes);
    b->syncToDevice();
  } else if (in.raw) {
    if (bytes != t.raw.size()) fail("input " + std::to_string(i) + ": expected " + std::to_string(t.raw.size()) + " bytes");
    std::memcpy(t.raw.data(), data, bytes);
  } else {
    if (bytes != t.data.size() * sizeof(float))
      fail("input " + std::to_string(i) + ": expected " + std::to_string(t.data.size() * 4) + " bytes");
    std::memcpy(t.data.data(), data, bytes);
  }
}

void* Model::inputPointer(int i) {
  Impl& p = *p_;
  const Impl::In& in = p.ins.at(size_t(i));
  cpu::Tensor& t = p.cpu[size_t(in.tensor)];
  if (p.npu[size_t(in.tensor)].raw) return p.bufs[size_t(in.tensor)]->data();
  return in.raw ? static_cast<void*>(t.raw.data()) : static_cast<void*>(t.data.data());
}

int Model::inputFd(int i) {
  Impl& p = *p_;
  const Impl::In& in = p.ins.at(size_t(i));
  if (!p.npu[size_t(in.tensor)].raw) return -1;
  return p.bufs[size_t(in.tensor)]->exportFd();
}

bool Model::swapInput(int i) {
  Impl& p = *p_;
  const int t = p.ins.at(size_t(i)).tensor;
  if (!p.npu[size_t(t)].raw) return false;
  Buffer*& now = p.bufs[size_t(t)];
  const auto own = std::find_if(p.pool.begin(), p.pool.end(), [&](const auto& b) { return b.get() == now; });
  if (own == p.pool.end()) return false;
  if (p.spare.count(t) == 0) {
    for (size_t k = 0; k < p.npu.size(); ++k)
      if (int(k) != t && p.npu[k].on && p.buf(int(k)) == now) return false;
    for (const Impl::NpuOp& op : p.ops)
      if ((op.in == t && !op.conv) || op.in2 == t || op.dyn_npu == t) return false;
    for (const Impl::Step& s : p.steps)
      if (!s.prog && std::find(s.in.begin(), s.in.end(), &p.cpu[size_t(t)]) != s.in.end()) return false;
    // Every reader has to be found where it can be moved. (On the RK3576 a convolution may read
    // a copy with other rows instead, made from what it is bound to: needsPrepare().)
    for (const Impl::Step& s : p.steps) {
      if (!s.prog) continue;
      int reads = 0;
      for (int k : s.ops) {
        const Impl::NpuOp& op = p.ops[size_t(k)];
        if (op.in != t || op.conv->needsPrepare()) continue;
        const int n = Program::readsInput(p.dev, op.conv->commands(), now->dmaAddr(), now->size());
        if (n == 0) return false;
        reads += n;
      }
      if (s.prog->readsInput(now->dmaAddr(), now->size()) != reads) return false;
    }
    try {
      auto b = std::make_unique<Buffer>(p.dev, now->size(), Buffer::kCacheable, coreMaskOf(p.core, p.dev));
      if (b->domain() != now->domain()) return false;
      b->syncToDevice();
      p.spare[t] = std::move(b);
    } catch (const Error&) {
      return false;  // no memory for it: the model goes on with the one it has
    }
  }
  std::unique_ptr<Buffer>& other = p.spare[t];
  for (Impl::NpuOp& op : p.ops)
    if (op.in == t) op.conv->bindInput(other.get(), p.offsetBytes(t));
  for (Impl::Step& s : p.steps)
    if (s.prog) s.prog->moveInput(now->dmaAddr(), now->size(), other->dmaAddr());
  std::swap(*own, other);
  now = own->get();
  p.cpu[size_t(t)].raw_ext = now->as<const uint8_t>();
  return true;
}

void Model::run() {
  Impl& p = *p_;
  // Keep the clock up while this thread alternates between waiting for the
  // NPU and running CPU operators (cpu::setUtilMin); restored after.
  // The CPU operators also run on this thread: on the fast cores for the
  // run, the caller's affinity restored after.
  struct Clamp {
    bool on = cpu::runUtilMin() > 0 && cpu::setUtilMin(cpu::runUtilMin());
    cpu_set_t saved;
    bool pinned = false;
    Clamp() {
      if (!cpu::bigCores().empty() && sched_getaffinity(0, sizeof(saved), &saved) == 0)
        pinned = cpu::pinThread(cpu::bigCores());
      if (spin) cpu::setSpin(true);
    }
    bool spin = cpu::spinWanted();
    ~Clamp() {
      if (on) cpu::setUtilMin(0);
      if (pinned) sched_setaffinity(0, sizeof(saved), &saved);
      if (spin) cpu::setSpin(false);
    }
  } clamp;
  const cpu::KeepAwake awake;
  const double t0 = nowUs();
  for (const Impl::In& in : p.ins)  // what was written in place
    if (p.npu[size_t(in.tensor)].raw) p.bufs[size_t(in.tensor)]->syncToDevice();
  p.npu_us = 0;
  // Debugging: an operator that reads what it has not written sees NaN.
  static const bool poison = std::getenv("RCDL_NPU_POISON") != nullptr;
  static const bool poison_warn = poison && std::string(std::getenv("RCDL_NPU_POISON")) == "warn";
  if (poison) std::fill(p.arena.begin(), p.arena.end(), std::numeric_limits<float>::quiet_NaN());
  // Debugging: every NPU tensor but the inputs filled with a byte before the run. An operator
  // that reads what no other has written then gives results that depend on the byte.
  static const char* const fill = std::getenv("RCDL_NPU_FILL");
  if (fill) {
    std::vector<const Buffer*> keep;
    for (const Impl::In& in : p.ins) keep.push_back(p.buf(in.tensor));
    for (const auto& b : p.pool)
      if (std::find(keep.begin(), keep.end(), b.get()) == keep.end()) {
        std::memset(b->data(), std::atoi(fill), b->size());
        b->syncToDevice();
      }
  }
  // Debugging: print every step (NPU segment or CPU operator) before it runs,
  // so a run that hangs shows the last step it reached.
  static const bool trace = std::getenv("RCDL_NPU_TRACE") != nullptr;
  size_t step_i = 0;
  const size_t step_n = p.steps.size();
  for (Impl::Step& s : p.steps) {
    const double a = nowUs();
    if (trace) {
      std::fprintf(stderr, "rcdl trace: step %zu/%zu %s\n", step_i, step_n, s.what.c_str());
      std::fflush(stderr);
    }
    ++step_i;
    try {
      if (poison && !s.prog)
        for (size_t k = 0; k < s.in.size(); ++k) {
          const cpu::Tensor* t = s.in[k];
          if (!t || !t->ptr() || !t->raw.empty() || t->raw_ext) continue;
          for (size_t e = 0; e < t->numel(); ++e)
            if (std::isnan(t->ptr()[e])) {
              const std::string m = s.what + ": input " + std::to_string(k) + " holds NaN at " + std::to_string(e) +
                                    " of " + std::to_string(t->numel()) + " (RCDL_NPU_POISON)";
              if (!poison_warn) fail(m);
              std::fprintf(stderr, "%s\n", m.c_str());
              break;
            }
        }
      if (!s.dyn.empty()) {
        const double d0 = nowUs();
        for (int t : s.dyn_from) p.buf(t)->syncFromDevice(p.offsetBytes(t), p.plainBytes(t));
        // (one operator, a head of an attention, to a thread)
        cpu::parallelFor(int64_t(s.dyn.size()), [&](int64_t a, int64_t e) {
          for (int64_t k = a; k < e; ++k) p.loadDynWeights(p.ops[size_t(s.dyn[size_t(k)])]);
        }, 1);
        s.dyn_us = nowUs() - d0;
      }
      if (!s.prep.empty())
        for (int k : s.prep) p.ops[size_t(k)].conv->prepare();
      if (s.prog) s.prog->run();
      else s.kernel();
      if (poison && !s.prog && s.what.rfind("NpuToCpu", 0) != 0) {  // (a slice writes part of its tensor)
        // The first operator to make NaN from inputs without any read
        // memory it never wrote.
        auto has_nan = [](const cpu::Tensor* t) {
          if (!t || !t->ptr() || t->raw_f32 || !t->raw.empty() || t->raw_ext) return false;
          for (size_t k = 0; k < t->numel(); ++k)
            if (std::isnan(t->ptr()[k])) return true;
          return false;
        };
        bool in_nan = false;
        for (const cpu::Tensor* t : s.in) in_nan = in_nan || has_nan(t);
        for (const cpu::Tensor* t : s.out)
          if (!in_nan && has_nan(t)) {
            size_t k = 0;
            while (!std::isnan(t->ptr()[k])) ++k;
            std::ostringstream os;
            os << s.what << ": NaN from inputs without (RCDL_NPU_POISON), at " << k << " of " << t->numel();
            for (const cpu::Tensor* x : s.in)
              if (x && x->numel() == t->numel()) os << "; input " << x->ptr()[k];
            if (!poison_warn) fail(os.str());
            std::fprintf(stderr, "%s\n", os.str().c_str());
          }
      }
    } catch (const Error& e) {
      fail(s.what + ": " + e.what());
    }
    s.us = nowUs() - a;
    if (s.prog) p.npu_us += s.us;
  }
  p.run_us = nowUs() - t0;
  if (trace) {
    std::fprintf(stderr, "rcdl trace: done %zu steps\n", step_n);
    std::fflush(stderr);
  }
  for (Impl::Step& s : p.steps) {
    s.us_runs[p.runs % kProfileRuns] = float(s.us);
    s.dyn_runs[p.runs % kProfileRuns] = float(s.dyn_us);
  }
  ++p.runs;
  if (const char* dir = std::getenv("RCDL_NPU_DUMP")) dumpTensors(dir);
}

void Model::dumpTensors(const std::string& dir) const {
  // Every tensor of the last run as float32 .npy (NPU ones dequantized,
  // NCHW), named after the ONNX tensor ("/" and ":" replaced by "_").
  const Impl& p = *p_;
  for (size_t t = 0; t < p.cpu.size(); ++t) {
    std::string name = p.names[t];
    std::vector<float> v;
    std::vector<int64_t> shape;
    if (p.npu[t].on && p.buf(int(t))) {
      const Impl::NpuTensor& N = p.npu[t];
      Buffer* b = p.buf(int(t));
      b->syncFromDevice();
      const int8_t* raw = b->as<const int8_t>() + p.offsetBytes(int(t));
      const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(raw);
      const size_t HW = size_t(N.h) * N.w;
      v.resize(size_t(N.c) * HW);
      for (int c = 0; c < N.c; ++c)
        for (size_t k = 0; k < HW; ++k)
          v[size_t(c) * HW + k] =
              N.f16 ? fromHalf(raw16[size_t(c / 8) * HW * 8 + k * 8 + c % 8]) * N.q.scale
                    : float(int(raw[size_t(c / 16) * HW * 16 + k * 16 + c % 16]) + 128 - N.q.zero_point) * N.q.scale;
      shape = {1, N.c, N.h, N.w};
    } else if (auto it = p.input_transposes.find(t); it != p.input_transposes.end()) {
      // No fp16 round-trip and no writes into the shared arena.
      const float* x = p.cpu[it->second].ptr();
      shape = p.cpu[t].shape;
      v.resize(p.cpu[t].numel());
      const size_t C = size_t(shape[1]), W = size_t(shape[2]);
      for (size_t c = 0; c < C; ++c)
        for (size_t w = 0; w < W; ++w) v[c * W + w] = x[w * C + c];
    } else if (p.cpu[t].ext || !p.cpu[t].data.empty()) {
      v.assign(p.cpu[t].ptr(), p.cpu[t].ptr() + p.cpu[t].numel());
      shape = p.cpu[t].shape;
    } else {
      continue;
    }
    for (char& c : name)
      if (c == '/' || c == ':' || c == '@') c = '_';
    std::string sh = "(";
    for (int64_t d : shape) sh += std::to_string(d) + ",";
    if (shape.size() > 1) sh.pop_back();
    sh += ")";
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': " + sh + ", }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::ofstream f(dir + "/" + name + ".npy", std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t hl = uint16_t(h.size());
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(h.data(), std::streamsize(h.size()));
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
  }
}

const float* Model::outputData(int i) const { return p_->cpu[size_t(p_->outs.at(size_t(i)))].ptr(); }

std::vector<float> Model::output(int i) const {
  const cpu::Tensor& t = p_->cpu[size_t(p_->outs.at(size_t(i)))];
  return std::vector<float>(t.ptr(), t.ptr() + t.numel());
}

double Model::lastRunUs() const { return p_->run_us; }
double Model::lastNpuUs() const { return p_->npu_us; }

std::string Model::profile(int top) const {
  // Each step's median over the last runs: one run's time can be a large
  // outlier (a core waking up, a page fault).
  const size_t n = size_t(std::min<uint64_t>(p_->runs, kProfileRuns));
  auto median = [n](const std::array<float, kProfileRuns>& r) {
    if (!n) return 0.0;
    std::vector<float> v(r.begin(), r.begin() + long(n));
    std::nth_element(v.begin(), v.begin() + long(n / 2), v.end());
    return double(v[n / 2]);
  };
  struct Row {
    const Impl::Step* s;
    double us, dyn;
  };
  std::vector<Row> v;
  for (const Impl::Step& s : p_->steps) v.push_back({&s, median(s.us_runs), median(s.dyn_runs)});
  std::stable_sort(v.begin(), v.end(), [](const Row& a, const Row& b) { return a.us > b.us; });
  std::ostringstream os;
  for (size_t k = 0; k < v.size() && int(k) < top; ++k) {
    os << int(v[k].us) << " us  " << v[k].s->what << "\n";
    if (v[k].dyn > 0) os << int(v[k].dyn) << " us  (of which run-time weights on the CPU)\n";
  }
  return os.str();
}

std::string Model::profileSegment(int segment, int iters) const {
  Impl& p = *p_;
  int at = -1;
  const Impl::Step* step = nullptr;
  for (const Impl::Step& s : p.steps)
    if (!s.ops.empty() && ++at == segment) step = &s;
  if (!step) fail("no NPU segment " + std::to_string(segment));
  for (int k : step->dyn) p.loadDynWeights(p.ops[size_t(k)]);
  std::ostringstream os;
  double prev = 0;
  for (size_t i = 0; i < step->ops.size(); ++i) {
    Program prefix(p.dev, p.core);
    for (size_t j = 0; j <= i; ++j) prefix.append(p.ops[size_t(step->ops[j])].commands());
    prefix.compile();
    prefix.run();  // warm-up
    std::vector<double> t;
    for (int k = 0; k < std::max(1, iters); ++k) {
      prefix.run();
      t.push_back(p.core == kAllCores ? prefix.lastNpuUs() : prefix.lastHwUs());
    }
    std::nth_element(t.begin(), t.begin() + long(t.size() / 2), t.end());
    const double med = t[t.size() / 2];
    os << med - prev << " us  " << p.ops[size_t(step->ops[i])].what << "\n";
    prev = med;
  }
  return os.str();
}

size_t Model::cpuArenaBytes() const { return p_->arena_bytes; }

bool Model::quantized() const {
  for (const auto& t : p_->npu)
    if (t.on && !t.f16) return true;
  return false;
}

size_t Model::npuBytes() const {
  size_t n = 0;
  for (const auto& b : p_->pool) n += b->size();
  return n;
}

std::string Model::summary() const {
  std::map<std::string, int> ops;
  int segs = 0, npu_ops = 0, cpu_nodes = 0;
  for (const Impl::Step& s : p_->steps) {
    if (s.prog) {
      ++segs;
      npu_ops += int(s.ops.size());
    } else {
      ++cpu_nodes;
      ++ops[s.what.substr(0, s.what.find(' '))];
    }
  }
  std::ostringstream os;
  os << "npu: " << npu_ops << " ops in " << segs << " segments, cpu: " << cpu_nodes << " nodes (";
  bool first = true;
  for (const auto& kv : ops) {
    os << (first ? "" : ", ") << kv.first << " " << kv.second;
    first = false;
  }
  os << ")";
  return os.str();
}

}  // namespace rcdl::npu

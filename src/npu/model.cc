// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

#include "cpu_ops.h"
#include "mpack.h"
#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/eltwise.h"
#include "rcdl/npu/pool.h"
#include "rcdl/npu/program.h"

namespace rcdl::npu {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu model: " + msg); }

double nowUs() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

size_t align16(size_t v) { return (v + 15) / 16 * 16; }

QuantParam quantOf(const mpack::Value& v) {
  QuantParam q;
  q.scale = float(v[0].asFloat());
  q.zero_point = int(v[1].asInt());
  return q;
}

}  // namespace

struct Model::Impl {
  Device dev;
  int core = 0;
  mpack::Value file;
  std::vector<cpu::Tensor> cpu;  // one per file tensor (the CPU ones)
  // NPU tensors: [C/16][H][W][16] int8 in the buffer of `root`, from
  // channel `off`; a raw one holds an input image as fed.
  struct NpuTensor {
    bool on = false, raw = false;
    int c = 0, h = 0, w = 0, root = -1, off = 0;
    QuantParam q;
    size_t raw_bytes = 0;
  };
  std::vector<NpuTensor> npu;
  std::vector<std::unique_ptr<Buffer>> bufs;  // per root tensor
  struct In {
    int tensor;
    bool u8, raw;
  };
  std::vector<In> ins;
  std::vector<int> outs;
  std::vector<ModelTensorInfo> in_info, out_info;
  struct NpuOp {
    std::unique_ptr<Conv2d> conv;
    std::unique_ptr<Pool2d> pool;
    std::unique_ptr<Add> add;
    std::unique_ptr<Upsample> up;
    int in = -1, in2 = -1, out = -1;
    std::vector<TaskCommands> commands() const {
      if (conv) return conv->commands();
      if (pool) return pool->commands();
      if (add) return add->commands();
      return up->commands();
    }
  };
  std::vector<NpuOp> ops;
  struct Step {
    std::string what;
    cpu::Kernel kernel;
    std::vector<int> ops;  // an NPU segment: indices into `ops`
    std::unique_ptr<Program> prog;
    double us = 0;
  };
  std::vector<Step> steps;
  double run_us = 0, npu_us = 0;

  explicit Impl(const Device& d) : dev(d) {}

  int rootOf(int t) const { return npu[size_t(t)].root < 0 ? t : npu[size_t(t)].root; }
  size_t offsetBytes(int t) const {
    const NpuTensor& T = npu[size_t(t)];
    return T.raw ? 0 : size_t(T.off / 16) * 16 * size_t(T.h) * size_t(T.w);
  }
  Buffer* buf(int t) const { return bufs[size_t(rootOf(t))].get(); }
  size_t plainBytes(int t) const {
    const NpuTensor& T = npu[size_t(t)];
    return T.raw ? T.raw_bytes : align16(size_t(T.c)) * size_t(T.h) * size_t(T.w);
  }

  cpu::Kernel npuToCpu(int t, cpu::Tensor* y) {
    Impl& p = *this;
  const NpuTensor T = p.npu[size_t(t)];
  Buffer* b = p.buf(t);
  const size_t off = p.offsetBytes(t);
  if (y->numel() != size_t(T.c) * T.h * T.w) fail("NpuToCpu: element counts differ");
  return [=] {
    b->syncFromDevice();
    const int8_t* raw = b->as<const int8_t>() + off;
    float* Y = y->data.data();
    const size_t HW = size_t(T.h) * T.w;
    const float s = T.q.scale;
    const int zp = T.q.zero_point - 128;
    for (int c = 0; c < T.c; ++c) {
      const int8_t* src = raw + size_t(c / 16) * HW * 16 + c % 16;
      float* dst = Y + size_t(c) * HW;
      for (size_t k = 0; k < HW; ++k) dst[k] = float(int(src[k * 16]) - zp) * s;
    }
  };
}

  cpu::Kernel cpuToNpu(const cpu::Tensor* x, int t) {
    Impl& p = *this;
  const NpuTensor T = p.npu[size_t(t)];
  Buffer* b = p.buf(t);
  const size_t off = p.offsetBytes(t);
  if (x->numel() != size_t(T.c) * T.h * T.w) fail("CpuToNpu: element counts differ");
  return [=] {
    int8_t* raw = b->as<int8_t>() + off;
    const float* X = x->data.data();
    const size_t HW = size_t(T.h) * T.w;
    const float inv = 1.f / T.q.scale;
    const int zp = T.q.zero_point;
    const int C16 = (T.c + 15) / 16 * 16;
    for (int c = 0; c < C16; ++c) {
      int8_t* dst = raw + size_t(c / 16) * HW * 16 + c % 16;
      if (c >= T.c) {
        for (size_t k = 0; k < HW; ++k) dst[k * 16] = int8_t(zp - 128);
        continue;
      }
      const float* src = X + size_t(c) * HW;
      for (size_t k = 0; k < HW; ++k) {
        const int q = int(std::nearbyint(src[k] * inv)) + zp;
        dst[k * 16] = int8_t(std::min(255, std::max(0, q)) - 128);
      }
    }
    b->syncToDevice();
  };
}

};

Model::Model(const Device& dev, const std::string& path, int core) : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.core = core;
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bytes.size() < 8 || std::memcmp(bytes.data(), "RNPU", 4) != 0) fail(path + " is not an .rnpu file");
  uint32_t ver;
  std::memcpy(&ver, bytes.data() + 4, 4);
  if (ver != 3) fail(path + ": .rnpu format " + std::to_string(ver) + " (this runtime reads format 3)");
  p.file = mpack::Parser(bytes.data() + 8, bytes.size() - 8).parse();
  const mpack::Value& F = p.file;
  const mpack::Value& T = F["tensors"];
  const size_t nt = T.size();
  p.cpu.resize(nt);
  p.npu.resize(nt);
  for (size_t t = 0; t < nt; ++t) {
    const mpack::Value& tv = T[t];
    cpu::Tensor& ct = p.cpu[t];
    ct.shape = tv["shape"].ints();
    if (tv["where"].asStr() == "npu") {
      Impl::NpuTensor& nt_ = p.npu[t];
      nt_.on = true;
      nt_.c = int(tv["c"].asInt());
      nt_.h = int(tv["h"].asInt());
      nt_.w = int(tv["w"].asInt());
      nt_.root = int(tv["root"].asInt());
      nt_.off = int(tv["off"].asInt());
      nt_.q = quantOf(tv["q"]);
      if (nt_.off % 16) fail("an NPU tensor at a channel offset that is not a multiple of 16");
      continue;
    }
    if (tv.has("data")) {
      const std::string& d = tv["data"].asStr();
      if (d.size() != ct.numel() * sizeof(float)) fail("tensor " + tv["name"].asStr() + ": data size");
      ct.data.resize(ct.numel());
      std::memcpy(ct.data.data(), d.data(), d.size());
    } else {
      ct.data.assign(ct.numel(), 0.f);
    }
  }
  auto check = [&](int64_t id) -> int {
    if (id < 0 || size_t(id) >= nt) fail("a reference to a tensor that does not exist");
    return int(id);
  };
  for (size_t t = 0; t < nt; ++t)
    if (p.npu[t].on && p.npu[t].root >= 0 && (!p.npu[size_t(check(p.npu[t].root))].on || p.npu[size_t(p.npu[t].root)].root >= 0))
      fail("a malformed NPU tensor view");

  // Inputs. An image the NPU reads itself lives in an NPU buffer.
  for (const mpack::Value& iv : F["inputs"].list) {
    Impl::In in;
    in.tensor = check(iv["tensor"].asInt());
    in.u8 = iv["dtype"].asStr() == "u8";
    in.raw = iv["layout"].asStr() == "nhwc";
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
    info.shape = t->shape;
    info.u8 = in.u8;
    p.in_info.push_back(info);
  }
  for (const mpack::Value& ov : F["outputs"].list) {
    const int id = check(ov.asInt());
    if (p.npu[size_t(id)].on) fail("an output on the NPU (the compiler must convert it)");
    p.outs.push_back(id);
    ModelTensorInfo info;
    info.name = T[size_t(id)]["name"].asStr();
    info.shape = p.cpu[size_t(id)].shape;
    p.out_info.push_back(info);
  }

  // NPU operators first: their sizes decide the buffers.
  std::vector<size_t> need(nt, 0);
  auto require = [&](int t, size_t b) { need[size_t(t)] = std::max(need[size_t(t)], b); };
  struct Pending {
    int op = -1;  // an NPU op, or
    const mpack::Value* node = nullptr;  // a CPU node / conversion
  };
  std::vector<Pending> order;
  for (const mpack::Value& nv : F["nodes"].list) {
    const std::string op = nv["op"].asStr();
    std::vector<int> in, out;
    for (const mpack::Value& v : nv["in"].list) in.push_back(v.asInt() < 0 ? -1 : check(v.asInt()));
    for (const mpack::Value& v : nv["out"].list) out.push_back(check(v.asInt()));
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
        d.in_h = int(nv["in_h"].asInt());
        d.in_w = int(nv["in_w"].asInt());
        d.in_c = int(nv["in_c"].asInt());
        d.out_c = int(nv["out_c"].asInt());
        d.kernel_h = int(nv["kh"].asInt());
        d.kernel_w = int(nv["kw"].asInt());
        d.stride = int(nv["sw"].asInt());
        d.stride_h = int(nv["sh"].asInt());
        const auto pads = nv["pads"].ints();
        d.pad_top = int(pads[0]);
        d.pad_bottom = int(pads[1]);
        d.pad_left = int(pads[2]);
        d.pad_right = int(pads[3]);
        d.depthwise = nv["depthwise"].asInt() != 0;
        d.relu = nv["relu"].asInt() != 0;
        const int act = int(nv["act"].asInt());
        d.activation = act == 2 ? Activation::kSigmoid : act == 3 ? Activation::kSilu : Activation::kNone;
        d.add = nv["add"].asInt() != 0;
        d.input = quantOf(nv["in_q"]);
        d.output = quantOf(nv["out_q"]);
        d.weight = quantOf(nv["w_q"]);
        if (d.add) d.addend = quantOf(nv["add_q"]);
        d.weight_scales = nv["w_scales"].floats();
        for (int64_t v : nv["w_zps"].ints()) d.weight_zero_points.push_back(int(v));
        if (nv.has("pixels")) {
          const mpack::Value& px = nv["pixels"];
          d.pixels.enabled = true;
          const auto mean = px["mean"].floats(), sd = px["std"].floats();
          for (size_t k = 0; k < mean.size() && k < 4; ++k) {
            d.pixels.mean[k] = mean[k];
            d.pixels.std[k] = sd[k];
          }
          d.pixels.channels = int(px["channels"].asInt());
          if (!X.raw) fail("a pixel-input convolution whose input is not an image");
        } else if (X.c != d.in_c || X.h != d.in_h || X.w != d.in_w) {
          fail("NpuConv: the input tensor's shape differs from the convolution's");
        }
        if (Y.c != d.out_c || Y.h != d.outH() || Y.w != d.outW())
          fail("NpuConv: the output tensor's shape differs from the convolution's");
        const std::string& w = nv["weights"].asStr();
        const std::string& b = nv["bias"].asStr();
        if (b.size() != size_t(d.out_c) * 4) fail("NpuConv: bias size");
        std::vector<int32_t> bias(size_t(d.out_c));
        std::memcpy(bias.data(), b.data(), b.size());
        L.conv = std::make_unique<Conv2d>(dev, d, reinterpret_cast<const uint8_t*>(w.data()), bias.data(), core);
        require(L.in, L.conv->inputBytes());
        require(L.out, L.conv->outputBytes());
        if (L.in2 >= 0) require(L.in2, L.conv->addendBytes());
      } else if (op == "NpuPool") {
        Pool2dDesc d;
        d.in_h = X.h;
        d.in_w = X.w;
        d.channels = X.c;
        d.kernel_h = d.kernel_w = int(nv["k"].asInt());
        d.stride = int(nv["stride"].asInt());
        const auto pads = nv["pads"].ints();
        d.pad_top = int(pads[0]);
        d.pad_bottom = int(pads[1]);
        d.pad_left = int(pads[2]);
        d.pad_right = int(pads[3]);
        d.quant = quantOf(nv["q"]);
        if (Y.c != d.channels || Y.h != d.outH() || Y.w != d.outW()) fail("NpuPool: output shape");
        L.pool = std::make_unique<Pool2d>(dev, d, core);
        require(L.in, L.pool->inputBytes());
        require(L.out, L.pool->outputBytes());
      } else if (op == "NpuAdd") {
        AddDesc d;
        d.h = Y.h;
        d.w = Y.w;
        d.c = Y.c;
        d.a = quantOf(nv["a_q"]);
        d.b = quantOf(nv["b_q"]);
        d.output = quantOf(nv["out_q"]);
        d.relu = nv["relu"].asInt() != 0;
        L.add = std::make_unique<Add>(dev, d, core);
        for (int t : {L.in, L.in2, L.out}) require(t, L.add->tensorBytes());
      } else if (op == "NpuUpsample") {
        UpsampleDesc d;
        d.h = X.h;
        d.w = X.w;
        d.c = X.c;
        L.up = std::make_unique<Upsample>(dev, d, core);
        require(L.in, L.up->inputBytes());
        require(L.out, L.up->outputBytes());
      } else {
        fail("unknown NPU operator " + op);
      }
    } catch (const Error& e) {
      fail(op + " -> " + T[size_t(L.out)]["name"].asStr() + ": " + e.what());
    }
    Pending pd;
    pd.op = int(p.ops.size());
    p.ops.push_back(std::move(L));
    order.push_back(pd);
  }
  for (const Pending& pd : order)
    if (pd.node && (*pd.node)["op"].asStr() == "CpuToNpu") require(check((*pd.node)["out"][0].asInt()), p.plainBytes(check((*pd.node)["out"][0].asInt())));
  for (const Impl::In& in : p.ins)
    if (p.npu[size_t(in.tensor)].raw) require(in.tensor, p.npu[size_t(in.tensor)].raw_bytes);

  // One buffer per root NPU tensor, big enough for every slice's reach.
  std::vector<size_t> root_bytes(nt, 0);
  for (size_t t = 0; t < nt; ++t) {
    if (!p.npu[t].on && !p.npu[t].raw) continue;
    size_t& rb = root_bytes[size_t(p.rootOf(int(t)))];
    rb = std::max(rb, p.offsetBytes(int(t)) + need[t]);
  }
  const uint32_t mask = coreMaskOf(core);
  p.bufs.resize(nt);
  for (size_t t = 0; t < nt; ++t) {
    if ((!p.npu[t].on && !p.npu[t].raw) || p.rootOf(int(t)) != int(t)) continue;
    const size_t b = std::max<size_t>(4096, (root_bytes[t] + 4095) / 4096 * 4096);
    p.bufs[t] = std::make_unique<Buffer>(dev, b, Buffer::kCacheable, mask);
    p.bufs[t]->syncToDevice();  // no dirty zero lines over what the NPU writes
  }
  for (const Impl::In& in : p.ins)
    if (p.npu[size_t(in.tensor)].raw) p.cpu[size_t(in.tensor)].raw_ext = p.bufs[size_t(in.tensor)]->as<const uint8_t>();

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
    } else {
      L.up->bindInput(p.buf(L.in), p.offsetBytes(L.in));
      L.up->bindOutput(p.buf(L.out), p.offsetBytes(L.out));
    }
  }
  for (const Pending& pd : order) {
    if (pd.op >= 0) {
      if (p.steps.empty() || p.steps.back().ops.empty()) {
        Impl::Step s;
        s.what = "npu";
        p.steps.push_back(std::move(s));
      }
      p.steps.back().ops.push_back(pd.op);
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
    try {
      if (op == "NpuToCpu") s.kernel = p.npuToCpu(int(nv["in"][0].asInt()), out.at(0));
      else if (op == "CpuToNpu") s.kernel = p.cpuToNpu(in.at(0), int(nv["out"][0].asInt()));
      else s.kernel = cpu::build(nv, in, out);
    } catch (const Error& e) {
      fail(s.what + ": " + e.what());
    }
    p.steps.push_back(std::move(s));
  }
  int seg = 0;
  for (Impl::Step& s : p.steps) {
    if (s.ops.empty()) continue;
    s.prog = std::make_unique<Program>(dev, core);
    for (int k : s.ops) s.prog->append(p.ops[size_t(k)].commands());
    s.prog->compile();
    s.what = "npu segment " + std::to_string(seg++) + " (" + std::to_string(s.ops.size()) + " ops, " +
             std::to_string(s.prog->taskCount()) + " tasks)";
  }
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
    Buffer* b = p.bufs[size_t(in.tensor)].get();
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

void Model::run() {
  Impl& p = *p_;
  const double t0 = nowUs();
  p.npu_us = 0;
  for (Impl::Step& s : p.steps) {
    const double a = nowUs();
    if (s.prog) s.prog->run();
    else s.kernel();
    s.us = nowUs() - a;
    if (s.prog) p.npu_us += s.us;
  }
  p.run_us = nowUs() - t0;
}

const float* Model::outputData(int i) const { return p_->cpu[size_t(p_->outs.at(size_t(i)))].data.data(); }

std::vector<float> Model::output(int i) const { return p_->cpu[size_t(p_->outs.at(size_t(i)))].data; }

double Model::lastRunUs() const { return p_->run_us; }
double Model::lastNpuUs() const { return p_->npu_us; }

std::string Model::profile(int top) const {
  std::vector<const Impl::Step*> v;
  for (const Impl::Step& s : p_->steps) v.push_back(&s);
  std::stable_sort(v.begin(), v.end(), [](const Impl::Step* a, const Impl::Step* b) { return a->us > b->us; });
  std::ostringstream os;
  for (size_t k = 0; k < v.size() && int(k) < top; ++k) os << int(v[k]->us) << " us  " << v[k]->what << "\n";
  return os.str();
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

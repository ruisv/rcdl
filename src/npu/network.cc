// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/network.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
#include "rcdl/npu/eltwise.h"
#include "rcdl/npu/pool.h"
#include "rcdl/npu/program.h"

namespace rcdl::npu {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(-1, "RCDL npu network: " + msg); }

/// Little-endian reader over the .rnpu bytes (layout: scripts/npu_compile.py).
struct Reader {
  const std::vector<char>& b;
  size_t pos = 0;
  template <typename T>
  T get() {
    if (pos + sizeof(T) > b.size()) fail("truncated model file");
    T v;
    std::memcpy(&v, b.data() + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  int32_t i() { return get<int32_t>(); }
  float f() { return get<float>(); }
  template <typename T>
  std::vector<T> vec(size_t n) {
    std::vector<T> v(n);
    for (auto& x : v) x = get<T>();
    return v;
  }
};

constexpr uint32_t kKindConv = 1, kKindPool = 2, kKindAdd = 3, kKindUp = 4;

}  // namespace

struct Network::Impl {
  Device dev;
  int core = 0;
  struct Tensor {
    int h = 0, w = 0, c = 0;
    int root = -1;  // the tensor whose buffer holds this one
    int off = 0;    // channel offset in it, a multiple of 16
  };
  std::vector<Tensor> tensors;
  struct Layer {
    std::unique_ptr<Conv2d> conv;
    std::unique_ptr<Pool2d> pool;
    std::unique_ptr<Add> add;
    std::unique_ptr<Upsample> up;
    int in = -1, in2 = -1, out = -1;  // in2: the addend / Add's second input
  };
  std::vector<Layer> layers;
  std::vector<std::unique_ptr<Buffer>> buffers;  // per root tensor
  struct Output {
    int tensor;
    QuantParam q;
  };
  std::vector<Output> outputs;
  const Buffer* in_bound = nullptr;
  size_t in_offset = 0;
  std::unique_ptr<Program> prog;

  explicit Impl(const Device& d) : dev(d) {}

  size_t offsetBytes(int t) const {
    const Tensor& T = tensors[size_t(t)];
    return size_t(T.off / 16) * 16 * T.h * T.w;
  }
  const Buffer* buf(int t) const {
    if (t == 0 && in_bound) return in_bound;
    return buffers[size_t(tensors[size_t(t)].root)].get();
  }
  size_t off(int t) const { return t == 0 && in_bound ? in_offset : offsetBytes(t); }

  static std::vector<TaskCommands> commandsOf(const Layer& L) {
    if (L.conv) return L.conv->commands();
    if (L.pool) return L.pool->commands();
    if (L.add) return L.add->commands();
    return L.up->commands();
  }

  void bindAll() {
    for (Layer& L : layers) {
      if (L.conv) {
        L.conv->bindInput(buf(L.in), off(L.in));
        L.conv->bindOutput(buf(L.out), off(L.out));
        if (L.in2 >= 0) L.conv->bindAddend(buf(L.in2), off(L.in2));
      } else if (L.pool) {
        L.pool->bindInput(buf(L.in), off(L.in));
        L.pool->bindOutput(buf(L.out), off(L.out));
      } else if (L.add) {
        L.add->bindA(buf(L.in), off(L.in));
        L.add->bindB(buf(L.in2), off(L.in2));
        L.add->bindOutput(buf(L.out), off(L.out));
      } else {
        L.up->bindInput(buf(L.in), off(L.in));
        L.up->bindOutput(buf(L.out), off(L.out));
      }
    }
    prog = std::make_unique<Program>(dev, core);
    for (Layer& L : layers) prog->append(commandsOf(L));
    prog->compile();
  }
};

Network::Network(const Device& dev, const std::string& path, int core, bool fuse, bool pack_rows)
    : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  if (core < 0 || (core != kAllCores && core >= dev.coreCount()))
    fail("core must be 0 .. " + std::to_string(dev.coreCount() - 1) + " or kAllCores");
  p.core = core;
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r{bytes};
  if (bytes.size() < 8 || std::memcmp(bytes.data(), "RNPU", 4) != 0) fail(path + " is not an .rnpu file");
  r.pos = 4;
  if (r.get<uint32_t>() != 2) fail(path + ": unsupported .rnpu version (recompile it with scripts/npu_compile.py)");
  const uint32_t n_tensors = r.get<uint32_t>();
  auto check = [&](int t) {
    if (t < 0 || uint32_t(t) >= n_tensors) fail("a reference to a tensor that does not exist");
    return t;
  };
  for (uint32_t t = 0; t < n_tensors; ++t) {
    Impl::Tensor T;
    T.h = r.i();
    T.w = r.i();
    T.c = r.i();
    T.root = r.i();
    T.off = r.i();
    p.tensors.push_back(T);
  }
  for (const Impl::Tensor& T : p.tensors) {
    check(T.root);
    if (T.off % 16 || p.tensors[size_t(T.root)].root != T.root) fail("a malformed tensor view");
  }
  if (p.tensors[0].root != 0) fail("the image must be a tensor of its own");

  // Every layer as the file describes it, before any is built.
  struct Spec {
    uint32_t kind = 0;
    int in = -1, in2 = -1, out = -1;
    Conv2dDesc cd;
    std::vector<uint8_t> w;
    std::vector<int32_t> b;
    Pool2dDesc pd;
    AddDesc ad;
    UpsampleDesc ud;
  };
  const uint32_t n_layers = r.get<uint32_t>();
  std::vector<Spec> specs(n_layers);
  for (Spec& sp : specs) {
    sp.kind = r.get<uint32_t>();
    const int a = r.i(), b = r.i(), c = r.i();
    if (sp.kind == kKindAdd) {
      sp.in = check(a);
      sp.in2 = check(b);
      sp.out = check(c);
      AddDesc& d = sp.ad;
      d.h = r.i();
      d.w = r.i();
      d.c = r.i();
      d.a.scale = r.f();
      d.a.zero_point = r.i();
      d.b.scale = r.f();
      d.b.zero_point = r.i();
      d.output.scale = r.f();
      d.output.zero_point = r.i();
      r.f();
      r.i();
      d.relu = r.i() != 0;
      continue;
    }
    sp.in = check(a);
    sp.out = check(b);
    sp.in2 = c >= 0 ? check(c) : -1;
    if (sp.kind == kKindUp) {
      sp.ud.h = r.i();
      sp.ud.w = r.i();
      sp.ud.c = r.i();
    } else if (sp.kind == kKindPool) {
      Pool2dDesc& d = sp.pd;
      d.in_h = r.i();
      d.in_w = r.i();
      d.channels = r.i();
      d.kernel_h = d.kernel_w = r.i();
      d.stride = r.i();
      d.pad_top = r.i();
      d.pad_bottom = r.i();
      d.pad_left = r.i();
      d.pad_right = r.i();
      d.quant.scale = r.f();
      d.quant.zero_point = r.i();
    } else if (sp.kind == kKindConv) {
      Conv2dDesc& d = sp.cd;
      d.in_h = r.i();
      d.in_w = r.i();
      d.in_c = r.i();
      d.out_c = r.i();
      d.kernel_h = d.kernel_w = r.i();
      d.stride = r.i();
      d.pad_top = r.i();
      d.pad_bottom = r.i();
      d.pad_left = r.i();
      d.pad_right = r.i();
      d.pack_rows = pack_rows;
      d.depthwise = r.i() != 0;
      d.relu = r.i() != 0;
      d.add = r.i() != 0;
      const int act = r.i();
      d.activation = act == 2 ? Activation::kSigmoid : act == 3 ? Activation::kSilu : Activation::kNone;
      d.input.scale = r.f();
      d.input.zero_point = r.i();
      d.output.scale = r.f();
      d.output.zero_point = r.i();
      d.addend.scale = r.f();
      d.addend.zero_point = r.i();
      d.weight.scale = r.f();
      d.weight.zero_point = r.i();
      d.weight_scales = r.vec<float>(size_t(r.i()));
      d.weight_zero_points = r.vec<int32_t>(size_t(r.i()));
      const bool pixel = r.i() != 0;
      float mean[4], stdv[4];
      for (float& v : mean) v = r.f();
      for (float& v : stdv) v = r.f();
      const int pix_channels = r.i();
      if (pixel) {
        d.pixels.enabled = true;
        d.pixels.channels = pix_channels;
        for (int k = 0; k < 4; ++k) {
          d.pixels.mean[k] = mean[k];
          d.pixels.std[k] = stdv[k];
        }
      }
      sp.w = r.vec<uint8_t>(r.get<uint32_t>());
      sp.b = r.vec<int32_t>(size_t(d.out_c));
    } else {
      fail("unknown layer kind");
    }
  }
  const uint32_t n_out = r.get<uint32_t>();
  for (uint32_t k = 0; k < n_out; ++k) {
    Impl::Output o;
    o.tensor = check(r.i());
    o.q.scale = r.f();
    o.q.zero_point = r.i();
    p.outputs.push_back(o);
  }
  if (specs.empty() || specs.front().in != 0 || specs.front().kind != kKindConv)
    fail("the first layer must be a convolution reading the image");

  // A max pool can take a convolution's output on the fly only if nothing
  // else needs that output in memory: no other reader, not an output, and
  // no other tensor a slice of it.
  std::vector<int> readers(n_tensors, 0), slices(n_tensors, 0);
  for (const Spec& sp : specs) {
    ++readers[size_t(sp.in)];
    if (sp.in2 >= 0) ++readers[size_t(sp.in2)];
  }
  for (const Impl::Output& o : p.outputs) ++readers[size_t(o.tensor)];
  for (uint32_t t = 0; t < n_tensors; ++t)
    if (p.tensors[t].root != int(t)) ++slices[size_t(p.tensors[t].root)];

  std::vector<size_t> need(n_tensors, 0);  // bytes past each tensor's offset
  auto require = [&](int t, size_t bytes) { need[size_t(t)] = std::max(need[size_t(t)], bytes); };
  for (size_t l = 0; l < specs.size(); ++l) {
    Spec& sp = specs[l];
    Impl::Layer L;
    L.in = sp.in;
    L.in2 = sp.in2;
    L.out = sp.out;
    try {
      if (sp.kind == kKindPool) {
        L.pool = std::make_unique<Pool2d>(dev, sp.pd, core);
        require(L.in, L.pool->inputBytes());
        require(L.out, L.pool->outputBytes());
      } else if (sp.kind == kKindAdd) {
        L.add = std::make_unique<Add>(dev, sp.ad, core);
        for (int t : {L.in, L.in2, L.out}) require(t, L.add->tensorBytes());
      } else if (sp.kind == kKindUp) {
        L.up = std::make_unique<Upsample>(dev, sp.ud, core);
        require(L.in, L.up->inputBytes());
        require(L.out, L.up->outputBytes());
      } else {
        const Spec* next = l + 1 < specs.size() ? &specs[l + 1] : nullptr;
        // A fused pool needs its convolution in one task, on one core.
        if (fuse && core != kAllCores && next && next->kind == kKindPool && next->in == sp.out && readers[size_t(sp.out)] == 1 &&
            slices[size_t(sp.out)] == 0 && p.tensors[size_t(sp.out)].root == sp.out &&
            next->pd.kernel_h == next->pd.kernel_w) {
          Conv2dDesc fd = sp.cd;
          fd.max_pool.enabled = true;
          fd.max_pool.kernel = next->pd.kernel_h;
          fd.max_pool.stride = next->pd.stride;
          fd.max_pool.pad_top = next->pd.pad_top;
          fd.max_pool.pad_bottom = next->pd.pad_bottom;
          fd.max_pool.pad_left = next->pd.pad_left;
          fd.max_pool.pad_right = next->pd.pad_right;
          try {
            L.conv = std::make_unique<Conv2d>(dev, fd, sp.w.data(), sp.b.data(), core);
            L.out = next->out;
            ++l;  // the pool is done
          } catch (const Error&) {
            L.conv.reset();  // does not fit one task: the pool stays a layer of its own
          }
        }
        if (!L.conv) L.conv = std::make_unique<Conv2d>(dev, sp.cd, sp.w.data(), sp.b.data(), core);
        require(L.in, L.conv->inputBytes());
        require(L.out, L.conv->outputBytes());
        if (L.in2 >= 0) require(L.in2, L.conv->addendBytes());
      }
    } catch (const Error& e) {
      std::ostringstream os;
      os << "layer " << l << ": " << e.what();
      fail(os.str());
    }
    p.layers.push_back(std::move(L));
  }

  // One buffer per root, big enough for every slice's reach.
  std::vector<size_t> root_bytes(n_tensors, 0);
  for (uint32_t t = 0; t < n_tensors; ++t) {
    const size_t reach = p.offsetBytes(int(t)) + need[t];
    size_t& rb = root_bytes[size_t(p.tensors[t].root)];
    rb = std::max(rb, reach);
  }
  const uint32_t mask = coreMaskOf(core, dev);
  p.buffers.resize(n_tensors);
  for (uint32_t t = 0; t < n_tensors; ++t) {
    if (p.tensors[t].root != int(t)) continue;
    const size_t bytes = std::max<size_t>(4096, (root_bytes[t] + 4095) / 4096 * 4096);
    p.buffers[t] = std::make_unique<Buffer>(dev, bytes, Buffer::kCacheable, mask);
    p.buffers[t]->syncToDevice();  // no dirty zero lines over what the NPU writes
  }
  p.bindAll();
}

Network::~Network() = default;
Network::Network(Network&&) noexcept = default;
Network& Network::operator=(Network&&) noexcept = default;

int Network::inputHeight() const { return p_->tensors[0].h; }
int Network::inputWidth() const { return p_->tensors[0].w; }

void Network::run(const uint8_t* rgb) {
  Impl& p = *p_;
  if (p.in_bound) bindInput(nullptr);
  const Impl::Tensor& s = p.tensors[0];
  std::memcpy(p.buffers[0]->data(), rgb, size_t(s.h) * s.w * 3);
  p.buffers[0]->syncToDevice();
  run();
}

void Network::bindInput(const Buffer* buffer, size_t offset) {
  p_->in_bound = buffer;
  p_->in_offset = buffer ? offset : 0;
  p_->bindAll();
}

void Network::run() {
  Impl& p = *p_;
  p.prog->run();
  for (const Impl::Output& o : p.outputs) p.buf(o.tensor)->syncFromDevice();
}

int Network::outputCount() const { return int(p_->outputs.size()); }

std::array<int, 3> Network::outputShape(int i) const {
  const Impl::Tensor& T = p_->tensors[size_t(p_->outputs.at(size_t(i)).tensor)];
  return {T.c, T.h, T.w};
}

QuantParam Network::outputQuant(int i) const { return p_->outputs.at(size_t(i)).q; }

std::vector<uint8_t> Network::outputRaw(int i) const { return tensorRaw(p_->outputs.at(size_t(i)).tensor); }

int Network::tensorCount() const { return int(p_->tensors.size()); }

std::vector<uint8_t> Network::tensorRaw(int t) const {
  const Impl& p = *p_;
  if (t < 0 || size_t(t) >= p.tensors.size()) fail("no such tensor");
  p.buf(t)->syncFromDevice();
  const Impl::Tensor& T = p.tensors[size_t(t)];
  const int8_t* raw = p.buf(t)->as<const int8_t>() + p.off(t);
  std::vector<uint8_t> out(size_t(T.c) * T.h * T.w);
  for (int c = 0; c < T.c; ++c)
    for (int y = 0; y < T.h; ++y)
      for (int x = 0; x < T.w; ++x)
        out[(size_t(c) * T.h + y) * T.w + x] =
            uint8_t(int(raw[((size_t(c / 16) * T.h + y) * T.w + x) * 16 + c % 16]) + 0x80);
  return out;
}

std::vector<float> Network::output(int i) const {
  const QuantParam q = outputQuant(i);
  const std::vector<uint8_t> raw = outputRaw(i);
  std::vector<float> out(raw.size());
  for (size_t k = 0; k < raw.size(); ++k) out[k] = float(int(raw[k]) - q.zero_point) * q.scale;
  return out;
}

int Network::layerCount() const { return int(p_->layers.size()); }

std::string Network::describeLayer(int i) const {
  const Impl::Layer& L = p_->layers.at(size_t(i));
  std::ostringstream os;
  if (L.conv) {
    const Conv2dDesc& d = L.conv->desc();
    os << (d.depthwise ? "dwconv " : "conv ") << d.kernel_h << "x" << d.kernel_w << "/" << d.stride << " "
       << d.in_c << "->" << d.out_c << " " << d.in_w << "x" << d.in_h;
    if (d.pixels.enabled) os << " pixels";
    if (d.add) os << " +add";
    if (d.relu) os << " relu";
    if (d.activation == Activation::kSilu) os << " silu";
    if (d.activation == Activation::kSigmoid) os << " sigmoid";
    if (d.max_pool.enabled)
      os << " +maxpool " << d.max_pool.kernel << "x" << d.max_pool.kernel << "/" << d.max_pool.stride;
    if (L.conv->inputRowPack() > 1 || L.conv->outputRowPack() > 1) {
      const Conv2dDesc& n = L.conv->npuDesc();
      os << " [rows packed " << L.conv->inputRowPack() << ":" << L.conv->outputRowPack() << ", runs " << n.kernel_h
         << "x" << n.kernel_w << "/" << n.strideH() << "x" << n.stride << " " << n.in_c << "->" << n.out_c << "]";
    }
    os << " (" << L.conv->taskCount() << " task" << (L.conv->taskCount() > 1 ? "s" : "") << ")";
  } else if (L.pool) {
    const Pool2dDesc& d = L.pool->desc();
    os << "maxpool " << d.kernel_h << "x" << d.kernel_w << "/" << d.stride << " " << d.channels << " "
       << d.in_w << "x" << d.in_h;
  } else if (L.add) {
    const AddDesc& d = L.add->desc();
    os << "add " << d.c << " " << d.w << "x" << d.h << (d.relu ? " relu" : "");
  } else {
    const UpsampleDesc& d = L.up->desc();
    os << "upsample x2 " << d.c << " " << d.w << "x" << d.h;
  }
  return os.str();
}

std::vector<double> Network::profileLayers(int iters) {
  Impl& p = *p_;
  std::vector<double> us(p.layers.size(), 0.0);
  for (size_t i = 0; i < p.layers.size(); ++i) {
    try {
      Program one(p.dev, p.core);
      one.append(Impl::commandsOf(p.layers[i]));
      one.compile();
      one.run();  // warm-up
      for (int k = 0; k < iters; ++k) {
        one.run();
        us[i] += one.lastNpuUs();
      }
      us[i] /= std::max(1, iters);
    } catch (const Error&) {
      us[i] = -1;  // the layer's submission failed
    }
  }
  return us;
}

std::vector<double> Network::profileChain(int iters) {
  Impl& p = *p_;
  std::vector<double> us(p.layers.size(), 0.0);
  double prev = 0;
  for (size_t i = 0; i < p.layers.size(); ++i) {
    Program prefix(p.dev, p.core);
    for (size_t j = 0; j <= i; ++j) prefix.append(Impl::commandsOf(p.layers[j]));
    prefix.compile();
    prefix.run();  // warm-up
    std::vector<double> t;
    for (int k = 0; k < std::max(1, iters); ++k) {
      prefix.run();
      // On all cores the driver times only the last job: use wall time.
      t.push_back(p.core == kAllCores ? prefix.lastNpuUs() : prefix.lastHwUs());
    }
    std::nth_element(t.begin(), t.begin() + long(t.size() / 2), t.end());
    const double med = t[t.size() / 2];
    us[i] = med - prev;
    prev = med;
  }
  return us;
}

int Network::taskCount() const { return p_->prog->taskCount(); }
double Network::lastHwUs() const { return p_->prog->lastHwUs(); }
double Network::lastNpuUs() const { return p_->prog->lastNpuUs(); }

}  // namespace rcdl::npu

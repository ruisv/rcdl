// SPDX-License-Identifier: Apache-2.0
#include "rcdl/npu/network.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#include "rcdl/core/status.h"
#include "rcdl/npu/conv.h"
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

constexpr uint32_t kKindConv = 1, kKindPool = 2;

}  // namespace

struct Network::Impl {
  Device dev;
  int core = 0;
  struct Shape {
    int h, w, c;
  };
  std::vector<Shape> shapes;
  struct Layer {
    std::unique_ptr<Conv2d> conv;
    std::unique_ptr<Pool2d> pool;
    int in = -1, out = -1, add = -1;
  };
  std::vector<Layer> layers;
  std::vector<std::unique_ptr<Buffer>> tensors;
  int out_tensor = -1;
  float out_scale = 1.f;
  int out_zp = 0;
  const Buffer* in_bound = nullptr;
  size_t in_offset = 0;
  std::unique_ptr<Program> prog;

  explicit Impl(const Device& d) : dev(d) {}

  void bindAll() {
    for (Layer& L : layers) {
      const Buffer* in = L.in == 0 && in_bound ? in_bound : tensors[L.in].get();
      const size_t off = L.in == 0 && in_bound ? in_offset : 0;
      if (L.conv) {
        L.conv->bindInput(in, off);
        L.conv->bindOutput(tensors[L.out].get());
        if (L.add >= 0) L.conv->bindAddend(tensors[L.add].get());
      } else {
        L.pool->bindInput(in, off);
        L.pool->bindOutput(tensors[L.out].get());
      }
    }
    prog = std::make_unique<Program>(dev, core);
    for (Layer& L : layers) prog->append(L.conv ? L.conv->commands() : L.pool->commands());
    prog->compile();
  }
};

Network::Network(const Device& dev, const std::string& path, int core, bool fuse)
    : p_(std::make_unique<Impl>(dev)) {
  Impl& p = *p_;
  p.core = core;
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r{bytes};
  if (bytes.size() < 8 || std::memcmp(bytes.data(), "RNPU", 4) != 0) fail(path + " is not an .rnpu file");
  r.pos = 4;
  if (r.get<uint32_t>() != 1) fail(path + ": unsupported .rnpu version");
  const uint32_t n_tensors = r.get<uint32_t>();
  for (uint32_t t = 0; t < n_tensors; ++t) {
    const int h = r.i(), w = r.i(), c = r.i();
    p.shapes.push_back({h, w, c});
  }
  const uint32_t n_layers = r.get<uint32_t>();
  auto check = [&](int t) {
    if (t < 0 || uint32_t(t) >= n_tensors) fail("layer refers to a tensor that does not exist");
    return t;
  };
  // Every layer as the file describes it, before any is built.
  struct Spec {
    uint32_t kind = 0;
    int in = -1, out = -1, add = -1;
    Conv2dDesc cd;
    std::vector<uint8_t> w;
    std::vector<int32_t> b;
    Pool2dDesc pd;
  };
  std::vector<Spec> specs(n_layers);
  for (Spec& sp : specs) {
    sp.kind = r.get<uint32_t>();
    sp.in = check(r.i());
    sp.out = check(r.i());
    sp.add = r.i();
    if (sp.add >= 0) check(sp.add);
    if (sp.kind == kKindPool) {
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
      d.depthwise = r.i() != 0;
      d.relu = r.i() != 0;
      d.add = r.i() != 0;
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
        for (int c = 0; c < 4; ++c) {
          d.pixels.mean[c] = mean[c];
          d.pixels.std[c] = stdv[c];
        }
      }
      sp.w = r.vec<uint8_t>(r.get<uint32_t>());
      sp.b = r.vec<int32_t>(size_t(d.out_c));
    } else {
      fail("unknown layer kind");
    }
  }
  p.out_tensor = check(r.i());
  p.out_scale = r.f();
  p.out_zp = r.i();
  if (specs.empty() || specs.front().in != 0 || specs.front().kind != kKindConv)
    fail("the first layer must be a convolution reading the image");

  // How many layers read each tensor (a fused pool must be the only one).
  std::vector<int> readers(n_tensors, 0);
  for (const Spec& sp : specs) {
    ++readers[sp.in];
    if (sp.add >= 0) ++readers[sp.add];
  }
  std::vector<size_t> need(n_tensors, 0);
  for (size_t l = 0; l < specs.size(); ++l) {
    Spec& sp = specs[l];
    Impl::Layer L;
    L.in = sp.in;
    L.out = sp.out;
    L.add = sp.add;
    try {
      if (sp.kind == kKindPool) {
        L.pool = std::make_unique<Pool2d>(dev, sp.pd, core);
        need[L.in] = std::max(need[L.in], L.pool->inputBytes());
        need[L.out] = std::max(need[L.out], L.pool->outputBytes());
      } else {
        // A max pool that is the only reader of this convolution's output
        // runs in the same task, on the output as it leaves the DPU.
        const Spec* next = l + 1 < specs.size() ? &specs[l + 1] : nullptr;
        if (fuse && next && next->kind == kKindPool && next->in == sp.out && readers[sp.out] == 1 &&
            sp.out != p.out_tensor && next->pd.kernel_h == next->pd.kernel_w) {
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
        need[L.in] = std::max(need[L.in], L.conv->inputBytes());
        need[L.out] = std::max(need[L.out], L.conv->outputBytes());
        if (L.add >= 0) need[L.add] = std::max(need[L.add], L.conv->addendBytes());
      }
    } catch (const Error& e) {
      std::ostringstream os;
      os << "layer " << l << ": " << e.what();
      fail(os.str());
    }
    p.layers.push_back(std::move(L));
  }

  const uint32_t mask = 1u << core;
  for (uint32_t t = 0; t < n_tensors; ++t) {
    // At least the bytes the tensor's readers and writers touch, page-rounded.
    const size_t bytes = std::max<size_t>(4096, (need[t] + 4095) / 4096 * 4096);
    p.tensors.push_back(std::make_unique<Buffer>(dev, bytes, Buffer::kCacheable, mask));
    p.tensors.back()->syncToDevice();  // no dirty zero lines over what the NPU writes
  }
  p.bindAll();
}

Network::~Network() = default;
Network::Network(Network&&) noexcept = default;
Network& Network::operator=(Network&&) noexcept = default;

int Network::inputHeight() const { return p_->shapes[0].h; }
int Network::inputWidth() const { return p_->shapes[0].w; }

void Network::run(const uint8_t* rgb) {
  Impl& p = *p_;
  if (p.in_bound) bindInput(nullptr);
  const Impl::Shape& s = p.shapes[0];
  std::memcpy(p.tensors[0]->data(), rgb, size_t(s.h) * s.w * 3);
  p.tensors[0]->syncToDevice();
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
  p.tensors[p.out_tensor]->syncFromDevice();
}

std::vector<float> Network::output() const {
  const Impl& p = *p_;
  const Impl::Shape& s = p.shapes[p.out_tensor];
  const int8_t* raw = p.tensors[p.out_tensor]->as<const int8_t>();
  std::vector<float> out(size_t(s.h) * s.w * s.c);
  for (int y = 0; y < s.h; ++y)
    for (int x = 0; x < s.w; ++x)
      for (int c = 0; c < s.c; ++c) {
        const int v = int(raw[((size_t(c / 16) * s.h + y) * s.w + x) * 16 + c % 16]) + 0x80;
        out[(size_t(y) * s.w + x) * s.c + c] = float(v - p.out_zp) * p.out_scale;
      }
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
    if (d.max_pool.enabled) os << " +maxpool " << d.max_pool.kernel << "x" << d.max_pool.kernel << "/" << d.max_pool.stride;
    os << " (" << L.conv->taskCount() << " task" << (L.conv->taskCount() > 1 ? "s" : "") << ")";
  } else {
    const Pool2dDesc& d = L.pool->desc();
    os << "maxpool " << d.kernel_h << "x" << d.kernel_w << "/" << d.stride << " " << d.channels << " "
       << d.in_w << "x" << d.in_h;
  }
  return os.str();
}

std::vector<double> Network::profileLayers(int iters) {
  Impl& p = *p_;
  std::vector<double> us(p.layers.size(), 0.0);
  for (size_t i = 0; i < p.layers.size(); ++i) {
    const Impl::Layer& L = p.layers[i];
    Program one(p.dev, p.core);
    one.append(L.conv ? L.conv->commands() : L.pool->commands());
    one.compile();
    one.run();  // warm-up
    for (int k = 0; k < iters; ++k) {
      one.run();
      us[i] += one.lastNpuUs();
    }
    us[i] /= std::max(1, iters);
  }
  return us;
}
int Network::taskCount() const { return p_->prog->taskCount(); }
double Network::lastNpuUs() const { return p_->prog->lastNpuUs(); }

}  // namespace rcdl::npu

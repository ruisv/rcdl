#include "rcdl/backend/engine.h"
#include "rknn_session.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>

#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>

#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"
#include "rcdl/npu/model.h"
#include "rcdl/npu/program.h"
#include "../core/rga_gate.h"
#include "../core/soc.h"

namespace rcdl {

namespace {

std::vector<std::uint8_t> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  RCDL_REQUIRE(f.good(), ("cannot open model file: " + path).c_str());
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), {});
}

// Width (innermost spatial dim) of a tensor in its own layout; 1 when the
// layout has no spatial meaning (1-D / 2-D tensors).
int widthOf(const TensorInfo& a) {
  if (a.n_dims == 4) {
    if (a.fmt == TensorFormat::NHWC) return static_cast<int>(a.dims[2]);
    return static_cast<int>(a.dims[3]);  // NCHW and friends
  }
  return a.n_dims > 0 ? static_cast<int>(a.dims[a.n_dims - 1]) : 1;
}

// Number of "rows" of width elements: product of every dim except the width
// dim (and, for NHWC, times channels folds into the row).
std::size_t rowCount(const TensorInfo& a) {
  if (a.n_dims == 4) {
    if (a.fmt == TensorFormat::NHWC) return static_cast<std::size_t>(a.dims[0]) * a.dims[1];
    return static_cast<std::size_t>(a.dims[0]) * a.dims[1] * a.dims[2];
  }
  std::size_t rows = 1;
  for (std::uint32_t d = 0; d + 1 < a.n_dims; ++d) rows *= a.dims[d];
  return rows;
}

// Elements per row in packed vs strided layout (NHWC rows carry C per pixel).
std::size_t rowElems(const TensorInfo& a, int width) {
  if (a.n_dims == 4 && a.fmt == TensorFormat::NHWC) return static_cast<std::size_t>(width) * a.dims[3];
  return static_cast<std::size_t>(width);
}

bool endsWith(const std::string& s, const std::string& t) {
  return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

bool fileExists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

/// Whether an `.rknn` path should load the `.rnpu` beside it: RCDL_OPEN_NPU in the
/// environment, or, when that is not set at all, `open_npu` in the machine's
/// configuration file (/etc/rcdl/rcdl.conf, or the file RCDL_CONFIG names). The file
/// is `key = value` lines with `#` comments, read once a process.
bool openNpuWanted() {
  if (const char* e = std::getenv("RCDL_OPEN_NPU")) return *e && std::string(e) != "0";
  static const bool from_file = [] {
    const char* named = std::getenv("RCDL_CONFIG");
    std::ifstream f(named && *named ? named : "/etc/rcdl/rcdl.conf");
    bool on = false;
    for (std::string line; std::getline(f, line);) {
      const auto strip = [](std::string v) {
        const auto b = v.find_first_not_of(" \t\r"), e = v.find_last_not_of(" \t\r");
        return b == std::string::npos ? std::string() : v.substr(b, e - b + 1);
      };
      line = line.substr(0, line.find('#'));
      const auto eq = line.find('=');
      if (eq == std::string::npos || strip(line.substr(0, eq)) != "open_npu") continue;
      const std::string v = strip(line.substr(eq + 1));
      on = !v.empty() && v != "0" && v != "false" && v != "off" && v != "no";
    }
    return on;
  }();
  return from_file;
}

/// The model to load for `path`: its .rnpu sibling when the open runtime is wanted.
std::string resolveModel(const std::string& path) {
  if (openNpuWanted() && endsWith(path, ".rknn")) {
    const std::string alt = path.substr(0, path.size() - 5) + ".rnpu";
    if (fileExists(alt)) return alt;
  }
  return path;
}

int openCore(NpuCore c) {
  switch (c) {
    case NpuCore::Core1: return 1;
    case NpuCore::Core2: return 2;
    case NpuCore::Core01: return npu::kAllCores;  // (both of an RK3576's cores; see initOpen)
    case NpuCore::Core012:
    case NpuCore::All: return npu::kAllCores;
    case NpuCore::Auto:
    case NpuCore::Core0: return 0;
  }
  throw Error(-1, "RCDL: NpuCore mask " + std::to_string(int(c)) +
                      " cannot run an .rnpu model: one core, Core012 or All (Core01: one of the two)");
}

/// How many open engines of this process hold each core. An engine whose
/// core is left to the library (Auto) takes the one with the fewest, the
/// lowest of equals: librknnrt picks an idle core for every run, and a model
/// here is compiled for one core, so it picks when the engine is made. All
/// of them on core 0 left the other two idle however many engines ran at
/// once (YOLOv8n, three engines: 81 frames a second against 218 on a core
/// each). Core01, which on an RK3588 the open backend cannot split a model over,
/// takes one of the two the same way.
struct CoreLoad {
  std::mutex m;
  int live[3] = {0, 0, 0};
};
CoreLoad& coreLoad() {
  static CoreLoad l;
  return l;
}

int takeCore(int cores) {
  CoreLoad& l = coreLoad();
  std::lock_guard<std::mutex> lk(l.m);
  int best = 0;
  for (int c = 1; c < cores; ++c)
    if (l.live[c] < l.live[best]) best = c;
  ++l.live[best];
  return best;
}

void releaseCore(int core) {
  CoreLoad& l = coreLoad();
  std::lock_guard<std::mutex> lk(l.m);
  --l.live[core];
}

}  // namespace

struct Engine::Open {
  npu::Device dev = npu::Device::open();
  std::unique_ptr<npu::Model> model;
  // A float input of an int8 model shown as uint8, as librknnrt shows a
  // quantized model's input unless it is in float_inputs: bytes staged
  // here, each byte its value in float (the model's own normalization
  // follows, as librknnrt's does).
  std::vector<std::vector<std::uint8_t>> u8_stage;
  std::vector<char> stage_dirty;
  // An image input the NPU reads itself lives in an NPU buffer: its dma-buf,
  // exported once and owned here, as librknnrt owns its input memory's fd
  // (RGA then writes the frame into it in place).
  std::vector<int> in_fds;
  std::vector<int> spare_fds;  // the other buffers' (Engine::swapInput)
  int core = 0;        // the core (kAllCores: all three) the model runs on
  bool taken = false;  // it was takeCore()'s choice, to give back
  ~Open() {
    if (taken) releaseCore(core);
    const detail::RgaPause pause;  // RGA writes frames into these
    for (const std::vector<int>* fds : {&in_fds, &spare_fds})
      for (int fd : *fds)
        if (fd >= 0) ::close(fd);
    model.reset();  // the buffers live as long as the model's handles, whatever became of the fds
  }
  void flush(int i) {
    if (u8_stage[size_t(i)].empty() || !stage_dirty[size_t(i)]) return;
    const std::vector<std::uint8_t>& s = u8_stage[size_t(i)];
    auto* f = static_cast<float*>(model->inputPointer(i));
    for (size_t k = 0; k < s.size(); ++k) f[k] = float(s[k]);
    stage_dirty[size_t(i)] = 0;
  }
};

void Engine::initOpen(const std::string& path) {
  detail::requireCores(core_);
  open_ = std::make_unique<Open>();
  open_->core = openCore(core_);
  const int cores = open_->dev.coreCount();
  if (core_ == NpuCore::Auto || (core_ == NpuCore::Core01 && cores > 2)) {
    open_->core = takeCore(core_ == NpuCore::Auto ? cores : 2);
    open_->taken = true;
  }
  open_->model = std::make_unique<npu::Model>(open_->dev, path, open_->core);
  const npu::Model& m = *open_->model;
  auto fill = [](TensorInfo& a, const std::string& name, const std::vector<int64_t>& shape) {
    a = TensorInfo{};
    a.name = name;
    a.n_dims = static_cast<std::uint32_t>(std::min<size_t>(shape.size(), kMaxTensorDims));
    std::uint32_t n = 1;
    for (std::uint32_t d = 0; d < a.n_dims; ++d) {
      a.dims[d] = static_cast<std::uint32_t>(shape[d]);
      n *= a.dims[d];
    }
    a.n_elems = n;
  };
  inputs_.resize(size_t(m.inputCount()));
  open_->u8_stage.resize(size_t(m.inputCount()));
  open_->stage_dirty.assign(size_t(m.inputCount()), 0);
  const bool quantized = m.quantized();
  for (int i = 0; i < m.inputCount(); ++i) {
    const npu::ModelTensorInfo& info = m.inputInfo(i);
    Tensor& t = inputs_[size_t(i)];
    fill(t.attr, info.name, info.shape);
    t.attr.index = std::uint32_t(i);
    // (an image NHWC; a 4-D state or feature input fed as declared, --plain-inputs: NCHW)
    t.attr.fmt = info.shape.size() == 4 ? (info.nhwc ? TensorFormat::NHWC : TensorFormat::NCHW) : TensorFormat::Undefined;
    const bool want_float =
        std::find(float_inputs_.begin(), float_inputs_.end(), i) != float_inputs_.end();
    const bool staged = !info.u8 && quantized && info.nhwc && !want_float;  // (images only, as librknnrt)
    const bool u8 = info.u8 || staged;
    if (staged) open_->u8_stage[size_t(i)].assign(size_t(t.attr.n_elems), 0);
    t.attr.type = quantized ? TensorType::Int8 : TensorType::Float16;
    t.io = t.attr;
    t.io.type = u8 ? TensorType::Uint8 : TensorType::Float32;
    t.packed_bytes = size_t(t.attr.n_elems) * (u8 ? 1 : 4);
    t.attr.size = t.attr.size_with_stride = std::uint32_t(t.packed_bytes);
    t.attr.w_stride = info.shape.size() == 4 ? std::uint32_t(info.shape[info.nhwc ? 2 : 3]) : 0;
  }
  outputs_.resize(size_t(m.outputCount()));
  for (int i = 0; i < m.outputCount(); ++i) {
    const npu::ModelTensorInfo& info = m.outputInfo(i);
    Tensor& t = outputs_[size_t(i)];
    fill(t.attr, info.name, info.shape);
    t.attr.index = std::uint32_t(i);
    t.attr.fmt = TensorFormat::NCHW;
    t.attr.type = TensorType::Float32;
    t.attr.qnt_type = QuantType::None;
    t.attr.scale = 1.0f;
    t.io = t.attr;
    t.packed_bytes = size_t(t.attr.n_elems) * 4;
    t.attr.size = t.attr.size_with_stride = std::uint32_t(t.packed_bytes);
  }
}

// --- construction -------------------------------------------------------------

Engine::Engine(const std::string& path, const Options& opts) : path_(resolveModel(path)) {
  core_ = opts.core;
  float_inputs_ = opts.float_inputs;
  if (endsWith(path_, ".rnpu")) {
    // Before the device: on a machine without one, a wrong path is still a wrong path.
    if (::access(path_.c_str(), R_OK) != 0) throw Error(-1, "RCDL: cannot open model " + path_ + ": " + std::strerror(errno));
    initOpen(path_);
    return;
  }
  auto blob = readFile(path_);
  initRknn(blob.data(), blob.size(), opts);
}

Engine::Engine(const void* model_data, std::size_t model_size, const Options& opts)
    : path_("<memory>") {
  core_ = opts.core;
  float_inputs_ = opts.float_inputs;
  initRknn(model_data, model_size, opts);
}

Engine::Engine(Dup, const Engine& from, NpuCore core)
    : path_(from.path_), core_(core), float_inputs_(from.float_inputs_) {
  rk_ = std::make_unique<detail::RknnSession>(*from.rk_, core, float_inputs_, inputs_, outputs_);
}

void Engine::initRknn(const void* model_data, std::size_t model_size, const Options& opts) {
  rk_ = std::make_unique<detail::RknnSession>(model_data, model_size, path_ == "<memory>" ? std::string() : path_, opts,
                                              inputs_, outputs_);
}

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::dup(NpuCore core) const {
  if (open_) {
    Options o;
    o.core = core;
    o.float_inputs = float_inputs_;
    return std::make_unique<Engine>(path_, o);
  }
  // The duplicate binds its own I/O, so it has to be told the same thing about
  // which inputs are maps rather than image bytes.
  return std::unique_ptr<Engine>(new Engine(Dup{}, *this, core));
}

std::uint64_t Engine::handle() const noexcept { return rk_ ? rk_->handle() : 0; }

bool Engine::rknnSupported() noexcept { return detail::rknnBuilt(); }

int npuCoreCount() noexcept { return detail::boardNpuCores(); }

void detail::requireCores(NpuCore core) {
  if (core == NpuCore::Auto || core == NpuCore::All) return;
  const int n = npuCoreCount();
  if ((int(core) >> n) != 0)
    throw Error(-1, "RCDL: NpuCore mask " + std::to_string(int(core)) + " names a core this chip does not have (its NPU has " +
                        std::to_string(n) + (n == 1 ? " core)" : " cores)"));
}

// --- introspection ------------------------------------------------------------

int Engine::assignedCore() const noexcept { return open_ ? open_->core : -1; }

void Engine::checkInput(int i) const {
  RCDL_REQUIRE(i >= 0 && i < numInputs(), "input index out of range");
}
void Engine::checkOutput(int i) const {
  RCDL_REQUIRE(i >= 0 && i < numOutputs(), "output index out of range");
}

const TensorInfo& Engine::inputAttr(int i) const {
  checkInput(i);
  return inputs_[i].attr;
}
const TensorInfo& Engine::outputAttr(int i) const {
  checkOutput(i);
  return outputs_[i].attr;
}

std::vector<int> Engine::inputShape(int i) const { return inputAttr(i).shape(); }
std::vector<int> Engine::outputShape(int i) const { return outputAttr(i).shape(); }
std::string Engine::inputName(int i) const { return inputAttr(i).name; }
std::string Engine::outputName(int i) const { return outputAttr(i).name; }
TensorType Engine::inputType(int i) const {
  checkInput(i);
  return inputs_[i].io.type;
}
TensorType Engine::outputType(int i) const { return outputAttr(i).type; }
TensorFormat Engine::inputFormat(int i) const {
  checkInput(i);
  return inputs_[i].io.fmt;
}

std::size_t Engine::inputBytes(int i) const {
  checkInput(i);
  if (open_) return inputs_[i].packed_bytes;
  return inputs_[i].dev_bytes;
}
std::size_t Engine::inputPackedBytes(int i) const {
  checkInput(i);
  return inputs_[i].packed_bytes;
}
int Engine::inputWidthStride(int i) const {
  const auto& a = inputAttr(i);
  return a.w_stride ? static_cast<int>(a.w_stride) : widthOf(a);
}

// --- data path ------------------------------------------------------------------

void Engine::setInput(int i, const void* data, std::size_t bytes) {
  checkInput(i);
  Tensor& t = inputs_[i];
  RCDL_REQUIRE(data != nullptr, "setInput: null data");
  if (open_) {
    RCDL_REQUIRE(bytes == t.packed_bytes, "setInput: byte count is not inputPackedBytes(i)");
    if (!open_->u8_stage[size_t(i)].empty()) {
      std::memcpy(open_->u8_stage[size_t(i)].data(), data, bytes);
      open_->stage_dirty[size_t(i)] = 1;
      return;
    }
    open_->model->setInput(i, data, bytes);
    return;
  }
  const std::size_t dev_bytes = t.dev_bytes;
  if (bytes == dev_bytes) {
    std::memcpy(t.virt, data, bytes);
    rk_->inputWritten(i);
    return;
  }
  RCDL_REQUIRE(bytes == t.packed_bytes,
               "setInput: byte count is neither inputPackedBytes(i) nor inputBytes(i)");
  const int width = widthOf(t.attr);
  const int stride = inputWidthStride(i);
  const std::size_t elem = elementSize(t.io.type);
  const std::size_t src_row = rowElems(t.attr, width) * elem;
  const std::size_t dst_row = rowElems(t.attr, stride) * elem;
  if (src_row == dst_row) {
    std::memcpy(t.virt, data, bytes);
    rk_->inputWritten(i);
    return;
  }
  // Scatter packed rows into the padded device layout.
  const std::size_t rows = rowCount(t.attr);
  RCDL_REQUIRE(rows * dst_row <= dev_bytes, "setInput: strided layout exceeds device buffer");
  const auto* src = static_cast<const std::uint8_t*>(data);
  auto* dst = static_cast<std::uint8_t*>(t.virt);
  for (std::size_t r = 0; r < rows; ++r) {
    std::memcpy(dst + r * dst_row, src + r * src_row, src_row);
  }
  rk_->inputWritten(i);
}

void* Engine::inputData(int i) {
  checkInput(i);
  if (open_) {
    if (!open_->u8_stage[size_t(i)].empty()) {
      open_->stage_dirty[size_t(i)] = 1;  // written through the pointer
      return open_->u8_stage[size_t(i)].data();
    }
    return open_->model->inputPointer(i);
  }
  return inputs_[i].virt;
}
int Engine::inputFd(int i) const {
  checkInput(i);
  if (open_) {
    if (!open_->u8_stage[size_t(i)].empty()) return -1;  // staged bytes: RGA writes through inputData()
    if (open_->in_fds.empty()) open_->in_fds.assign(inputs_.size(), -2);
    int& fd = open_->in_fds[size_t(i)];
    if (fd == -2) fd = open_->model->inputFd(i);  // -1: not an NPU buffer
    return fd;
  }
  rk_->inputHandedOut(i);
  return inputs_[i].fd;
}

bool Engine::swapInput(int i) {
  checkInput(i);
  if (!open_) {
    // RknnSession::syncOutputs() now handles output cache maintenance on RK3576;
    // allow swapInput() there too (escape hatch: RCDL_RK3576_NO_SWAP_INPUT=1).
    static const bool rk3576_no_swap = std::getenv("RCDL_RK3576_NO_SWAP_INPUT") != nullptr;
    if (detail::soc() == detail::Soc::Rk3576 && rk3576_no_swap) return false;
    return rk_->swapInput(i, inputs_[size_t(i)]);
  }
  if (!open_->u8_stage[size_t(i)].empty() || !open_->model->swapInput(i)) return false;
  for (std::vector<int>* fds : {&open_->in_fds, &open_->spare_fds})
    if (fds->empty()) fds->assign(inputs_.size(), -2);
  std::swap(open_->in_fds[size_t(i)], open_->spare_fds[size_t(i)]);
  return true;
}

void Engine::infer() {
  if (open_) {
    for (int k = 0; k < int(inputs_.size()); ++k) open_->flush(k);
    open_->model->run();
    return;
  }
  rk_->run();
}

// librknnrt has no asynchronous run: its API reference lists rknn_wait() as supported on no chip. It
// starts a job for non_block = 1 all the same, and rknn_wait() then fails: nothing says when the
// buffers are free, and a program that ended while the job ran has left the NPU stuck until a reboot.
void Engine::inferAsync() { infer(); }

void Engine::wait(int) {}

const void* Engine::outputData(int i) const {
  checkOutput(i);
  if (open_) return open_->model->outputData(i);
  return outputs_[i].virt;
}
std::size_t Engine::outputBytes(int i) const {
  checkOutput(i);
  if (open_) return outputs_[i].packed_bytes;
  return outputs_[i].dev_bytes;
}
std::size_t Engine::outputPackedBytes(int i) const {
  checkOutput(i);
  return outputs_[i].packed_bytes;
}
int Engine::outputFd(int i) const {
  checkOutput(i);
  if (open_) return -1;
  return outputs_[i].fd;
}

void Engine::outputAsFloat(int i, float* dst, std::size_t n_floats) const {
  checkOutput(i);
  const Tensor& t = outputs_[i];
  RCDL_REQUIRE(n_floats == t.attr.n_elems, "outputAsFloat: destination must hold n_elems floats");
  if (open_) {
    std::memcpy(dst, open_->model->outputData(i), n_floats * sizeof(float));
    return;
  }
  const int width = widthOf(t.attr);
  const int stride = t.attr.w_stride ? static_cast<int>(t.attr.w_stride) : width;
  if (stride == width) {
    dequantizeToFloat(t.attr, t.virt, dst, n_floats);
    return;
  }
  // Padded rows: gather into a packed scratch buffer first.
  const std::size_t elem = elementSize(t.attr.type);
  const std::size_t src_row = rowElems(t.attr, stride) * elem;
  const std::size_t dst_row = rowElems(t.attr, width) * elem;
  const std::size_t rows = rowCount(t.attr);
  std::vector<std::uint8_t> packed(rows * dst_row);
  const auto* src = static_cast<const std::uint8_t*>(t.virt);
  for (std::size_t r = 0; r < rows; ++r) {
    std::memcpy(packed.data() + r * dst_row, src + r * src_row, dst_row);
  }
  dequantizeToFloat(t.attr, packed.data(), dst, n_floats);
}

std::vector<float> Engine::outputAsFloat(int i) const {
  checkOutput(i);
  std::vector<float> out(outputs_[i].attr.n_elems);
  outputAsFloat(i, out.data(), out.size());
  return out;
}

// --- diagnostics ----------------------------------------------------------------

long Engine::lastRunMicros() const {
  if (open_) return static_cast<long>(open_->model->lastRunUs());
  return rk_->lastRunMicros();
}

std::string Engine::perfDetail() const {
  if (open_) return open_->model->summary() + "\n" + open_->model->profile(50);
  return rk_->perfDetail();
}

std::string Engine::sdkVersion() const {
  if (open_) return "rcdl open npu";
  return rk_->sdkVersion();
}

std::string Engine::driverVersion() const {
  if (open_) {
    const uint32_t v = open_->dev.driverVersion();
    return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
  }
  return rk_->driverVersion();
}

}  // namespace rcdl

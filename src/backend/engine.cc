#include "rcdl/backend/engine.h"
#include "rknn_dl.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>

#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>

#include "rcdl/backend/custom_ops.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"
#include "rcdl/npu/model.h"
#include "rcdl/npu/program.h"

namespace rcdl {

namespace {

std::vector<std::uint8_t> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  RCDL_REQUIRE(f.good(), ("cannot open model file: " + path).c_str());
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), {});
}

// Width (innermost spatial dim) of a tensor in its own layout; 1 when the
// layout has no spatial meaning (1-D / 2-D tensors).
int widthOf(const rknn_tensor_attr& a) {
  if (a.n_dims == 4) {
    if (a.fmt == RKNN_TENSOR_NHWC) return static_cast<int>(a.dims[2]);
    return static_cast<int>(a.dims[3]);  // NCHW and friends
  }
  return a.n_dims > 0 ? static_cast<int>(a.dims[a.n_dims - 1]) : 1;
}

// Number of "rows" of width elements: product of every dim except the width
// dim (and, for NHWC, times channels folds into the row).
std::size_t rowCount(const rknn_tensor_attr& a) {
  if (a.n_dims == 4) {
    if (a.fmt == RKNN_TENSOR_NHWC) return static_cast<std::size_t>(a.dims[0]) * a.dims[1];
    return static_cast<std::size_t>(a.dims[0]) * a.dims[1] * a.dims[2];
  }
  std::size_t rows = 1;
  for (std::uint32_t d = 0; d + 1 < a.n_dims; ++d) rows *= a.dims[d];
  return rows;
}

// Elements per row in packed vs strided layout (NHWC rows carry C per pixel).
std::size_t rowElems(const rknn_tensor_attr& a, int width) {
  if (a.n_dims == 4 && a.fmt == RKNN_TENSOR_NHWC) return static_cast<std::size_t>(width) * a.dims[3];
  return static_cast<std::size_t>(width);
}

bool endsWith(const std::string& s, const std::string& t) {
  return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

bool fileExists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

/// The model to load for `path`: its .rnpu sibling under RCDL_OPEN_NPU=1.
std::string resolveModel(const std::string& path) {
  const char* e = std::getenv("RCDL_OPEN_NPU");
  if (e && *e && std::string(e) != "0" && endsWith(path, ".rknn")) {
    const std::string alt = path.substr(0, path.size() - 5) + ".rnpu";
    if (fileExists(alt)) return alt;
  }
  return path;
}

int openCore(NpuCore c) {
  switch (c) {
    case NpuCore::Core1: return 1;
    case NpuCore::Core2: return 2;
    case NpuCore::Core012:
    case NpuCore::All: return npu::kAllCores;
    default: return 0;
  }
}

/// How many open engines of this process hold each core. An engine whose
/// core is left to the library (Auto) takes the one with the fewest, the
/// lowest of equals: librknnrt picks an idle core for every run, and a model
/// here is compiled for one core, so it picks when the engine is made. All
/// of them on core 0 left the other two idle however many engines ran at
/// once (YOLOv8n, three engines: 81 frames a second against 218 on a core
/// each). Core01, which the open backend cannot split a model over, takes
/// one of the two the same way.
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
  int core = 0;        // the core (kAllCores: all three) the model runs on
  bool taken = false;  // it was takeCore()'s choice, to give back
  ~Open() {
    if (taken) releaseCore(core);
    for (int fd : in_fds)
      if (fd >= 0) ::close(fd);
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
  open_ = std::make_unique<Open>();
  open_->core = openCore(core_);
  if (core_ == NpuCore::Auto || core_ == NpuCore::Core01) {
    open_->core = takeCore(core_ == NpuCore::Auto ? 3 : 2);
    open_->taken = true;
  }
  open_->model = std::make_unique<npu::Model>(open_->dev, path, open_->core);
  const npu::Model& m = *open_->model;
  auto fill = [](rknn_tensor_attr& a, const std::string& name, const std::vector<int64_t>& shape) {
    std::memset(&a, 0, sizeof(a));
    std::strncpy(a.name, name.c_str(), sizeof(a.name) - 1);
    a.n_dims = static_cast<std::uint32_t>(std::min<size_t>(shape.size(), RKNN_MAX_DIMS));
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
    t.attr.fmt = info.shape.size() == 4 ? (info.nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW) : RKNN_TENSOR_UNDEFINED;
    const bool want_float =
        std::find(float_inputs_.begin(), float_inputs_.end(), i) != float_inputs_.end();
    const bool staged = !info.u8 && quantized && info.nhwc && !want_float;  // (images only, as librknnrt)
    const bool u8 = info.u8 || staged;
    if (staged) open_->u8_stage[size_t(i)].assign(size_t(t.attr.n_elems), 0);
    t.attr.type = quantized ? RKNN_TENSOR_INT8 : RKNN_TENSOR_FLOAT16;
    t.io_attr = t.attr;
    t.io_attr.type = u8 ? RKNN_TENSOR_UINT8 : RKNN_TENSOR_FLOAT32;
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
    t.attr.fmt = RKNN_TENSOR_NCHW;
    t.attr.type = RKNN_TENSOR_FLOAT32;
    t.attr.qnt_type = RKNN_TENSOR_QNT_NONE;
    t.attr.scale = 1.0f;
    t.io_attr = t.attr;
    t.packed_bytes = size_t(t.attr.n_elems) * 4;
    t.attr.size = t.attr.size_with_stride = std::uint32_t(t.packed_bytes);
  }
}

// --- construction -------------------------------------------------------------

Engine::Engine(const std::string& rknn_path, const Options& opts) : path_(resolveModel(rknn_path)) {
  if (endsWith(path_, ".rnpu")) {
    core_ = opts.core;
    float_inputs_ = opts.float_inputs;
    initOpen(path_);
    return;
  }
  auto blob = readFile(path_);
  init(blob.data(), blob.size(), opts);
}

Engine::Engine(const void* model_data, std::size_t model_size, const Options& opts)
    : path_("<memory>") {
  init(model_data, model_size, opts);
}

Engine::Engine(rknn_context dup_from, const std::string& path, NpuCore core,
               std::vector<int> float_inputs)
    : path_(path), core_(core), float_inputs_(std::move(float_inputs)) {
  rknn_context in = dup_from;
  RCDL_CHECK(rkdl::rknn_dup_context(&in, &ctx_));
  if (core_ != NpuCore::Auto) {
    RCDL_CHECK(rkdl::rknn_set_core_mask(ctx_, static_cast<rknn_core_mask>(core_)));
  }
  // The duplicate is its own context, so it needs its own registration.
  registerCustomOps(*this);
  setupIo();
}

void Engine::init(const void* model_data, std::size_t model_size, const Options& opts) {
  RCDL_REQUIRE(model_data != nullptr && model_size > 0, "empty model image");
  core_ = opts.core;
  float_inputs_ = opts.float_inputs;
  // rknn_init copies the model image (unless RKNN_FLAG_MODEL_BUFFER_ZERO_COPY),
  // so the caller's buffer may go away afterwards.
  RCDL_CHECK(rkdl::rknn_init(&ctx_, const_cast<void*>(model_data),
                       static_cast<std::uint32_t>(model_size), opts.init_flags, nullptr));
  if (core_ != NpuCore::Auto) {
    RCDL_CHECK(rkdl::rknn_set_core_mask(ctx_, static_cast<rknn_core_mask>(core_)));
  }
  // After init (the API needs a live context), before any run.
  if (opts.custom_ops) registerCustomOps(*this);
  setupIo();
}

void Engine::setupIo() {
  rknn_input_output_num io{};
  RCDL_CHECK(rkdl::rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)));
  inputs_.resize(io.n_input);
  outputs_.resize(io.n_output);

  for (std::uint32_t i = 0; i < io.n_input; ++i) {
    Tensor& t = inputs_[i];
    t.attr.index = i;
    RCDL_CHECK(rkdl::rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &t.attr, sizeof(t.attr)));
    t.io_attr = t.attr;
    // What the caller hands us: image bytes for quantized models, float32 for
    // float models. The runtime converts to the model's own encoding on the way
    // in (pass_through == 0).
    const bool as_float =
        std::find(float_inputs_.begin(), float_inputs_.end(), static_cast<int>(i)) !=
        float_inputs_.end();
    switch (t.attr.type) {
      case RKNN_TENSOR_INT8:
      case RKNN_TENSOR_UINT8:
        // Image bytes by default; FLOAT32 when the caller said this input is a
        // normalised map (EngineOptions::float_inputs), where the u8 path has
        // no negative range to put half the values in.
        t.io_attr.type = as_float ? RKNN_TENSOR_FLOAT32 : RKNN_TENSOR_UINT8;
        break;
      case RKNN_TENSOR_INT16:
        // A 16-bit quantized input cannot take image bytes, and asking the
        // caller for pre-quantized int16 would push the tensor's scale and
        // zero-point into every call site. Present float32 and let the runtime
        // quantize, exactly as it does for a float model. This is the precision
        // an OCR recognition head needs: the same PP-OCRv5 export in float16
        // comes out of the NPU with a flattened softmax and dropped characters.
      case RKNN_TENSOR_FLOAT16:
      case RKNN_TENSOR_FLOAT32:
        t.io_attr.type = RKNN_TENSOR_FLOAT32;
        break;
      default:
        break;  // keep as is (int32 inputs are rare; provide the model's type)
    }
    if (t.io_attr.fmt == RKNN_TENSOR_NC1HWC2 || t.io_attr.fmt == RKNN_TENSOR_UNDEFINED) {
      t.io_attr.fmt = RKNN_TENSOR_NHWC;
    }
    t.io_attr.pass_through = 0;

    const std::size_t model_elem = elementSize(t.attr.type);
    const std::size_t io_elem = elementSize(t.io_attr.type);
    RCDL_REQUIRE(model_elem > 0 && io_elem > 0, "unsupported input tensor type");
    std::size_t strided_elems =
        t.attr.size_with_stride ? t.attr.size_with_stride / model_elem : t.attr.n_elems;
    strided_elems = std::max<std::size_t>(strided_elems, t.attr.n_elems);
    t.packed_bytes = static_cast<std::size_t>(t.attr.n_elems) * io_elem;
    const std::size_t bytes = strided_elems * io_elem;

    t.mem = rkdl::rknn_create_mem(ctx_, static_cast<std::uint32_t>(bytes));
    RCDL_REQUIRE(t.mem != nullptr, "rknn_create_mem (input) failed");
    RCDL_CHECK(rkdl::rknn_set_io_mem(ctx_, t.mem, &t.io_attr));
  }

  for (std::uint32_t i = 0; i < io.n_output; ++i) {
    Tensor& t = outputs_[i];
    t.attr.index = i;
    RCDL_CHECK(rkdl::rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &t.attr, sizeof(t.attr)));
    // Keep the model's own encoding (int8 affine / fp16 / fp32) and the standard
    // NCHW layout; dequantisation is ours (outputAsFloat) and stays off the
    // critical path for decoders that can work on int8 directly.
    t.io_attr = t.attr;
    const std::size_t elem = elementSize(t.attr.type);
    RCDL_REQUIRE(elem > 0, "unsupported output tensor type");
    t.packed_bytes = static_cast<std::size_t>(t.attr.n_elems) * elem;
    const std::size_t bytes = std::max<std::size_t>(
        std::max<std::size_t>(t.attr.size_with_stride, t.attr.size), t.packed_bytes);
    t.mem = rkdl::rknn_create_mem(ctx_, static_cast<std::uint32_t>(bytes));
    RCDL_REQUIRE(t.mem != nullptr, "rknn_create_mem (output) failed");
    RCDL_CHECK(rkdl::rknn_set_io_mem(ctx_, t.mem, &t.io_attr));
  }
}

Engine::~Engine() {
  if (open_) return;
  for (auto& t : inputs_) {
    if (t.mem) rkdl::rknn_destroy_mem(ctx_, t.mem);
  }
  for (auto& t : outputs_) {
    if (t.mem) rkdl::rknn_destroy_mem(ctx_, t.mem);
  }
  if (ctx_) rkdl::rknn_destroy(ctx_);
}

std::unique_ptr<Engine> Engine::dup(NpuCore core) const {
  if (open_) {
    Options o;
    o.core = core;
    o.float_inputs = float_inputs_;
    return std::make_unique<Engine>(path_, o);
  }
  // The duplicate binds its own I/O, so it has to be told the same thing about
  // which inputs are maps rather than image bytes.
  return std::unique_ptr<Engine>(new Engine(ctx_, path_, core, float_inputs_));
}

// --- introspection ------------------------------------------------------------

int Engine::assignedCore() const noexcept { return open_ ? open_->core : -1; }

void Engine::checkInput(int i) const {
  RCDL_REQUIRE(i >= 0 && i < numInputs(), "input index out of range");
}
void Engine::checkOutput(int i) const {
  RCDL_REQUIRE(i >= 0 && i < numOutputs(), "output index out of range");
}

const rknn_tensor_attr& Engine::inputAttr(int i) const {
  checkInput(i);
  return inputs_[i].attr;
}
const rknn_tensor_attr& Engine::outputAttr(int i) const {
  checkOutput(i);
  return outputs_[i].attr;
}

std::vector<int> Engine::inputShape(int i) const {
  const auto& a = inputAttr(i);
  return std::vector<int>(a.dims, a.dims + a.n_dims);
}
std::vector<int> Engine::outputShape(int i) const {
  const auto& a = outputAttr(i);
  return std::vector<int>(a.dims, a.dims + a.n_dims);
}
std::string Engine::inputName(int i) const { return inputAttr(i).name; }
std::string Engine::outputName(int i) const { return outputAttr(i).name; }
rknn_tensor_type Engine::inputType(int i) const {
  checkInput(i);
  return inputs_[i].io_attr.type;
}
rknn_tensor_type Engine::outputType(int i) const { return outputAttr(i).type; }
rknn_tensor_format Engine::inputFormat(int i) const {
  checkInput(i);
  return inputs_[i].io_attr.fmt;
}

std::size_t Engine::inputBytes(int i) const {
  checkInput(i);
  if (open_) return inputs_[i].packed_bytes;
  return inputs_[i].mem->size;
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
  const std::size_t dev_bytes = t.mem->size;
  if (bytes == dev_bytes) {
    std::memcpy(t.mem->virt_addr, data, bytes);
    return;
  }
  RCDL_REQUIRE(bytes == t.packed_bytes,
               "setInput: byte count is neither inputPackedBytes(i) nor inputBytes(i)");
  const int width = widthOf(t.attr);
  const int stride = inputWidthStride(i);
  const std::size_t elem = elementSize(t.io_attr.type);
  const std::size_t src_row = rowElems(t.attr, width) * elem;
  const std::size_t dst_row = rowElems(t.attr, stride) * elem;
  if (src_row == dst_row) {
    std::memcpy(t.mem->virt_addr, data, bytes);
    return;
  }
  // Scatter packed rows into the padded device layout.
  const std::size_t rows = rowCount(t.attr);
  RCDL_REQUIRE(rows * dst_row <= dev_bytes, "setInput: strided layout exceeds device buffer");
  const auto* src = static_cast<const std::uint8_t*>(data);
  auto* dst = static_cast<std::uint8_t*>(t.mem->virt_addr);
  for (std::size_t r = 0; r < rows; ++r) {
    std::memcpy(dst + r * dst_row, src + r * src_row, src_row);
  }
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
  return inputs_[i].mem->virt_addr;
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
  return inputs_[i].mem->fd;
}

void Engine::infer() {
  if (open_) {
    for (int k = 0; k < int(inputs_.size()); ++k) open_->flush(k);
    open_->model->run();
    async_pending_ = false;
    return;
  }
  RCDL_CHECK(rkdl::rknn_run(ctx_, nullptr));
  async_pending_ = false;
}

void Engine::inferAsync() {
  if (open_) {  // runs to completion here; wait() then has nothing to wait for
    for (int k = 0; k < int(inputs_.size()); ++k) open_->flush(k);
    open_->model->run();
    return;
  }
  rknn_run_extend ext{};
  ext.non_block = 1;
  RCDL_CHECK(rkdl::rknn_run(ctx_, &ext));
  async_pending_ = true;
}

void Engine::wait(int timeout_ms) {
  if (open_ || !async_pending_) return;
  rknn_run_extend ext{};
  ext.non_block = 0;
  ext.timeout_ms = timeout_ms;
  RCDL_CHECK(rkdl::rknn_wait(ctx_, &ext));
  async_pending_ = false;
}

const void* Engine::outputData(int i) const {
  checkOutput(i);
  if (open_) return open_->model->outputData(i);
  return outputs_[i].mem->virt_addr;
}
std::size_t Engine::outputBytes(int i) const {
  checkOutput(i);
  if (open_) return outputs_[i].packed_bytes;
  return outputs_[i].mem->size;
}
std::size_t Engine::outputPackedBytes(int i) const {
  checkOutput(i);
  return outputs_[i].packed_bytes;
}
int Engine::outputFd(int i) const {
  checkOutput(i);
  if (open_) return -1;
  return outputs_[i].mem->fd;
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
    dequantizeToFloat(t.attr, t.mem->virt_addr, dst, n_floats);
    return;
  }
  // Padded rows: gather into a packed scratch buffer first.
  const std::size_t elem = elementSize(t.attr.type);
  const std::size_t src_row = rowElems(t.attr, stride) * elem;
  const std::size_t dst_row = rowElems(t.attr, width) * elem;
  const std::size_t rows = rowCount(t.attr);
  std::vector<std::uint8_t> packed(rows * dst_row);
  const auto* src = static_cast<const std::uint8_t*>(t.mem->virt_addr);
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
  rknn_perf_run pr{};
  if (rkdl::rknn_query(ctx_, RKNN_QUERY_PERF_RUN, &pr, sizeof(pr)) != RKNN_SUCC) return -1;
  return static_cast<long>(pr.run_duration);
}

std::string Engine::perfDetail() const {
  if (open_) return open_->model->summary() + "\n" + open_->model->profile(50);
  rknn_perf_detail pd{};
  if (rkdl::rknn_query(ctx_, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd)) != RKNN_SUCC || !pd.perf_data) {
    return "";
  }
  return std::string(pd.perf_data, pd.perf_data + pd.data_len);
}

std::string Engine::sdkVersion() const {
  if (open_) return "rcdl open npu";
  rknn_sdk_version v{};
  RCDL_CHECK(rkdl::rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)));
  return v.api_version;
}

std::string Engine::driverVersion() const {
  if (open_) {
    const uint32_t v = open_->dev.driverVersion();
    return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
  }
  rknn_sdk_version v{};
  RCDL_CHECK(rkdl::rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)));
  return v.drv_version;
}

}  // namespace rcdl

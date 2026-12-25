// The .rknn path of an Engine, through librknnrt (loaded at first use,
// rknn_dl.cc). Built only with Rockchip's rknn_api.h (RCDL_WITH_RKNN).
#include "rknn_session.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "rcdl/backend/output_reader.h"
#include "rcdl/core/status.h"
#include "../core/rga_gate.h"
#include "../core/soc.h"
#include "rknn_dl.h"

namespace rcdl::detail {

// rcdl's enums carry librknnrt's numbers, so a value converts by a cast.
static_assert(int(TensorType::Float32) == RKNN_TENSOR_FLOAT32 && int(TensorType::Float16) == RKNN_TENSOR_FLOAT16 &&
                  int(TensorType::Int8) == RKNN_TENSOR_INT8 && int(TensorType::Uint8) == RKNN_TENSOR_UINT8 &&
                  int(TensorType::Int16) == RKNN_TENSOR_INT16 && int(TensorType::Uint16) == RKNN_TENSOR_UINT16 &&
                  int(TensorType::Int32) == RKNN_TENSOR_INT32 && int(TensorType::Uint32) == RKNN_TENSOR_UINT32 &&
                  int(TensorType::Int64) == RKNN_TENSOR_INT64 && int(TensorType::Bool) == RKNN_TENSOR_BOOL,
              "TensorType and rknn_tensor_type disagree");
static_assert(int(TensorFormat::NCHW) == RKNN_TENSOR_NCHW && int(TensorFormat::NHWC) == RKNN_TENSOR_NHWC &&
                  int(TensorFormat::NC1HWC2) == RKNN_TENSOR_NC1HWC2 &&
                  int(TensorFormat::Undefined) == RKNN_TENSOR_UNDEFINED,
              "TensorFormat and rknn_tensor_format disagree");
static_assert(int(QuantType::None) == RKNN_TENSOR_QNT_NONE && int(QuantType::Dfp) == RKNN_TENSOR_QNT_DFP &&
                  int(QuantType::Affine) == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC,
              "QuantType and rknn_tensor_qnt_type disagree");
static_assert(int(NpuCore::Auto) == RKNN_NPU_CORE_AUTO && int(NpuCore::Core0) == RKNN_NPU_CORE_0 &&
                  int(NpuCore::Core1) == RKNN_NPU_CORE_1 && int(NpuCore::Core2) == RKNN_NPU_CORE_2 &&
                  int(NpuCore::Core01) == RKNN_NPU_CORE_0_1 && int(NpuCore::Core012) == RKNN_NPU_CORE_0_1_2 &&
                  int(NpuCore::All) == RKNN_NPU_CORE_ALL,
              "NpuCore and rknn_core_mask disagree");
static_assert(kMaxTensorDims == RKNN_MAX_DIMS, "kMaxTensorDims and RKNN_MAX_DIMS disagree");
static_assert(sizeof(rknn_context) == sizeof(std::uint64_t), "rknn_context is not 64 bits");
static_assert(RKNN_SUCC == 0 && RKNN_ERR_FAIL == -1 && RKNN_ERR_TIMEOUT == -2 && RKNN_ERR_DEVICE_UNAVAILABLE == -3 &&
                  RKNN_ERR_MALLOC_FAIL == -4 && RKNN_ERR_PARAM_INVALID == -5 && RKNN_ERR_MODEL_INVALID == -6 &&
                  RKNN_ERR_CTX_INVALID == -7 && RKNN_ERR_INPUT_INVALID == -8 && RKNN_ERR_OUTPUT_INVALID == -9 &&
                  RKNN_ERR_DEVICE_UNMATCH == -10 && RKNN_ERR_INCOMPATILE_PRE_COMPILE_MODEL == -11 &&
                  RKNN_ERR_INCOMPATILE_OPTIMIZATION_LEVEL_VERSION == -12 && RKNN_ERR_TARGET_PLATFORM_UNMATCH == -13,
              "rknnErrorName (core/status.cc) and librknnrt's codes disagree");

bool rknnBuilt() noexcept { return true; }

namespace {

/// Pins a context to its cores. (For one the chip does not have librknnrt
/// answers only "target platform unmatch": requireCores says more.)
void setCores(rknn_context ctx, NpuCore core) {
  requireCores(core);
  if (core == NpuCore::Auto) return;
  RCDL_CHECK(rkdl::rknn_set_core_mask(ctx, static_cast<rknn_core_mask>(core)));
}

TensorInfo toInfo(const rknn_tensor_attr& a) {
  TensorInfo t;
  t.index = a.index;
  t.name = a.name;
  t.n_dims = a.n_dims;
  for (std::uint32_t d = 0; d < a.n_dims && d < std::uint32_t(kMaxTensorDims); ++d) t.dims[d] = a.dims[d];
  t.n_elems = a.n_elems;
  t.size = a.size;
  t.size_with_stride = a.size_with_stride;
  t.w_stride = a.w_stride;
  t.h_stride = a.h_stride;
  t.fmt = static_cast<TensorFormat>(a.fmt);
  t.type = static_cast<TensorType>(a.type);
  t.qnt_type = static_cast<QuantType>(a.qnt_type);
  t.fl = a.fl;
  t.zp = a.zp;
  t.scale = a.scale;
  return t;
}

/// Whether the outputs are synced here instead of by librknnrt: see syncOutputs().
bool ownSync() { return soc() == Soc::Rk3576; }

/// The model again, for a further context: librknnrt wants it also when the weights are shared.
class ModelSource {
 public:
  ModelSource(const void* model, std::size_t size, const std::string& path) : size_(size), hash_(hashOf(model, size)) {
    // (held open, so the file may be renamed or deleted; what is no plain file, a pipe say, cannot be
    // read twice. O_NONBLOCK: opening a pipe again must not wait for a writer)
    if (!path.empty()) fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat st{};
    if (fd_ >= 0 && (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode))) {
      ::close(fd_);
      fd_ = -1;
    }
    if (fd_ < 0) bytes_.assign(static_cast<const char*>(model), size);
  }
  ~ModelSource() {
    if (fd_ >= 0) ::close(fd_);
  }
  ModelSource(const ModelSource&) = delete;
  ModelSource& operator=(const ModelSource&) = delete;

  /// Calls f(data, size). Throws when the file no longer holds the model: its weights would be
  /// taken from the first context, and its layers from the file.
  template <typename F>
  void with(F&& f) const {
    if (fd_ < 0) return f(bytes_.data(), bytes_.size());
    // Pages of its own, given back at once: from malloc, the size of a model stays with the process.
    // (Not the file mapped: cut short by somebody, it would end the process.)
    void* pages = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    RCDL_REQUIRE(pages != MAP_FAILED, "Engine::dup: no memory to read the model again");
    const std::size_t size = size_;
    const auto unmap = [size](char* p) { ::munmap(p, size); };
    const std::unique_ptr<char, decltype(unmap)> now(static_cast<char*>(pages), unmap);
    std::size_t have = 0;
    while (have < size_) {
      const ssize_t n = ::pread(fd_, now.get() + have, size_ - have, static_cast<off_t>(have));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      have += static_cast<std::size_t>(n);
    }
    RCDL_REQUIRE(have == size_ && hashOf(now.get(), size_) == hash_,
                 "Engine::dup: the model file has changed since it was loaded; load it as a new Engine");
    f(now.get(), size_);
  }

 private:
  static std::size_t hashOf(const void* p, std::size_t n) {
    return std::hash<std::string_view>{}(std::string_view(static_cast<const char*>(p), n));
  }
  std::size_t size_, hash_;
  int fd_ = -1;
  std::string bytes_;
};

/// A lock taken in order of arrival, nearly: whoever waits has `next_`, so a thread that runs one
/// inference after the other cannot take `now_` again and again before a copy gets it.
class Turn {
 public:
  void lock() {
    const std::lock_guard<std::mutex> first(next_);
    now_.lock();
  }
  void unlock() { now_.unlock(); }

 private:
  std::mutex next_, now_;
};

/// A librknnrt context. One that shares another's weights keeps that one alive: destroyed first,
/// it takes the weights along, and the next run of the other never ends on the NPU.
struct Context {
  rknn_context ctx = 0;
  std::shared_ptr<const Context> weights;     // whose weights these are, destroyed after this one; null: its own
  std::shared_ptr<const ModelSource> source;  // for further ones; null: rknn_dup_context makes them
  std::uint32_t flags = 0;                    // as given to rknn_init
  // Held by a run, by freeing its buffers, and by a copy made of this context: nothing says that librknnrt allows both
  // at once. Never two of these at a time.
  mutable Turn turn;
  Context() = default;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context() {  // (`weights` goes after this)
    if (ctx) rkdl::rknn_destroy(ctx);
  }
};

}  // namespace

struct RknnSession::Impl {
  std::shared_ptr<Context> held = std::make_shared<Context>();
  rknn_context& ctx = held->ctx;
  std::vector<rknn_tensor_mem*> mems;
  struct Input {
    rknn_tensor_attr attr;
    rknn_tensor_mem* now;
    rknn_tensor_mem* other;  // made by the first swapInput()
    bool out = false;        // its fd was asked for: hardware may write it
    bool dirty = false;      // setInput() has filled it, and nothing has written the cache out since
  };
  std::vector<Input> inputs;
  std::vector<rknn_tensor_mem*> outputs;
  bool custom_ops = true;

  ~Impl() {
    // Another Engine may be copying this context right now: every copy is made of the first.
    // Taken before the pause, so that RGA does not wait for that; let go before the context goes.
    std::unique_lock<Turn> alone(held->turn);
    const detail::RgaPause pause;  // RGA writes frames into the input buffers
    for (rknn_tensor_mem* m : mems)
      if (m) rkdl::rknn_destroy_mem(ctx, m);
    alone.unlock();
    held.reset();  // (inside the pause; `ctx` is gone with it)
  }

  /// After every run: the outputs, whoever wrote them, right for the CPU and in memory (outputFd()).
  /// librknnrt writes some of them with the CPU, and its own sync at the end of a run drops cache
  /// lines that have not reached the memory yet: now and then an output kept lines of the run
  /// before. So it is told not to (ownSync()), and first what is in the cache is written out, then
  /// the cache is dropped, for what the NPU wrote. Two calls: their order is the point.
  void syncOutputs() {
    if (!ownSync()) return;
    for (rknn_tensor_mem* mem : outputs) {
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, mem, RKNN_MEMORY_SYNC_TO_DEVICE));
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, mem, RKNN_MEMORY_SYNC_FROM_DEVICE));
    }
  }

  /// What setInput() wrote goes to memory before hardware can write the same buffer: written out
  /// later (librknnrt does that at the start of a run), it would come down over the new picture.
  void writeOut(Input& in) {
    RCDL_CHECK(rkdl::rknn_mem_sync(ctx, in.now, RKNN_MEMORY_SYNC_TO_DEVICE));
    in.dirty = false;
  }

  /// Before every run, for the inputs hardware may have written: librknnrt reads a float input with
  /// the CPU to convert it, which must not find an older picture in its cache. Written out first, for
  /// what the CPU wrote through inputData(). That is right only while no line is left from before the
  /// hardware wrote, but no worse than without it: librknnrt writes the input out at the start of a
  /// run anyway. Not for uint8 pictures, which it leaves to the NPU: 8 models on an RK3576 (one with its
  /// first operator on the CPU) and 7 on an RK3588S were right in every run without this, with the old
  /// picture still in the cache. All of them were pictures, so others are synchronised; and it would cost YOLOv8n about 0.05 ms of
  /// CPU time a picture and 0.3 to 0.4 % of its throughput.
  void syncInputs() {
    for (Input& in : inputs) {
      const rknn_tensor_attr& a = in.attr;
      const bool picture = a.type == RKNN_TENSOR_UINT8 && a.fmt == RKNN_TENSOR_NHWC && a.n_dims == 4 &&
                           (a.dims[3] == 1 || a.dims[3] == 3 || a.dims[3] == 4);
      if (!in.out || picture) continue;
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, in.now, RKNN_MEMORY_SYNC_TO_DEVICE));
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, in.now, RKNN_MEMORY_SYNC_FROM_DEVICE));
    }
  }

  /// Query every input and output, and bind each to a buffer of its own:
  /// the "zero-copy" path, reused by every run.
  void setupIo(const std::vector<int>& float_inputs, std::vector<EngineTensor>& ins,
               std::vector<EngineTensor>& outs) {
    rknn_input_output_num io{};
    RCDL_CHECK(rkdl::rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)));
    ins.assign(io.n_input, EngineTensor{});
    outs.assign(io.n_output, EngineTensor{});

    for (std::uint32_t i = 0; i < io.n_input; ++i) {
      rknn_tensor_attr attr{};
      attr.index = i;
      RCDL_CHECK(rkdl::rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)));
      rknn_tensor_attr io_attr = attr;
      // What the caller hands us: image bytes for quantized models, float32 for
      // float models. The runtime converts to the model's own encoding on the way
      // in (pass_through == 0).
      const bool as_float =
          std::find(float_inputs.begin(), float_inputs.end(), static_cast<int>(i)) != float_inputs.end();
      switch (attr.type) {
        case RKNN_TENSOR_INT8:
        case RKNN_TENSOR_UINT8:
          // Image bytes by default; FLOAT32 when the caller said this input is a
          // normalised map (EngineOptions::float_inputs), where the u8 path has
          // no negative range to put half the values in.
          io_attr.type = as_float ? RKNN_TENSOR_FLOAT32 : RKNN_TENSOR_UINT8;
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
          io_attr.type = RKNN_TENSOR_FLOAT32;
          break;
        default:
          break;  // keep as is (int32 inputs are rare; provide the model's type)
      }
      if (io_attr.fmt == RKNN_TENSOR_NC1HWC2 || io_attr.fmt == RKNN_TENSOR_UNDEFINED) io_attr.fmt = RKNN_TENSOR_NHWC;
      io_attr.pass_through = 0;

      EngineTensor& t = ins[i];
      t.attr = toInfo(attr);
      t.io = toInfo(io_attr);
      const std::size_t model_elem = elementSize(t.attr.type);
      const std::size_t io_elem = elementSize(t.io.type);
      RCDL_REQUIRE(model_elem > 0 && io_elem > 0, "unsupported input tensor type");
      std::size_t strided_elems = attr.size_with_stride ? attr.size_with_stride / model_elem : attr.n_elems;
      strided_elems = std::max<std::size_t>(strided_elems, attr.n_elems);
      t.packed_bytes = static_cast<std::size_t>(attr.n_elems) * io_elem;
      const std::size_t bytes = strided_elems * io_elem;

      rknn_tensor_mem* mem = rkdl::rknn_create_mem(ctx, static_cast<std::uint32_t>(bytes));
      RCDL_REQUIRE(mem != nullptr, "rknn_create_mem (input) failed");
      mems.push_back(mem);
      // New memory was zeroed through the CPU's cache: written out now, not over RGA's first picture.
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, mem, RKNN_MEMORY_SYNC_TO_DEVICE));
      RCDL_CHECK(rkdl::rknn_set_io_mem(ctx, mem, &io_attr));
      inputs.push_back({io_attr, mem, nullptr, false, false});
      t.virt = mem->virt_addr;
      t.dev_bytes = mem->size;
      t.fd = mem->fd;
    }

    for (std::uint32_t i = 0; i < io.n_output; ++i) {
      rknn_tensor_attr attr{};
      attr.index = i;
      RCDL_CHECK(rkdl::rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)));
      // Keep the model's own encoding (int8 affine / fp16 / fp32) and the standard
      // NCHW layout; dequantisation is ours (outputAsFloat) and stays off the
      // critical path for decoders that can work on int8 directly.
      EngineTensor& t = outs[i];
      t.attr = t.io = toInfo(attr);
      const std::size_t elem = elementSize(t.attr.type);
      RCDL_REQUIRE(elem > 0, "unsupported output tensor type");
      t.packed_bytes = static_cast<std::size_t>(attr.n_elems) * elem;
      const std::size_t bytes =
          std::max<std::size_t>(std::max<std::size_t>(attr.size_with_stride, attr.size), t.packed_bytes);
      rknn_tensor_mem* mem = rkdl::rknn_create_mem(ctx, static_cast<std::uint32_t>(bytes));
      RCDL_REQUIRE(mem != nullptr, "rknn_create_mem (output) failed");
      mems.push_back(mem);
      RCDL_CHECK(rkdl::rknn_set_io_mem(ctx, mem, &attr));
      // New memory was zeroed through the CPU's cache: no line of it may be written out over a result.
      RCDL_CHECK(rkdl::rknn_mem_sync(ctx, mem, RKNN_MEMORY_SYNC_TO_DEVICE));
      outputs.push_back(mem);
      t.virt = mem->virt_addr;
      t.dev_bytes = mem->size;
      t.fd = mem->fd;
    }
  }
};

RknnSession::RknnSession(const void* model, std::size_t size, const std::string& path, const EngineOptions& opts,
                         std::vector<EngineTensor>& in, std::vector<EngineTensor>& out)
    : impl_(std::make_unique<Impl>()) {
  RCDL_REQUIRE(model != nullptr && size > 0, "empty model image");
  // rknn_init copies the model image (unless RKNN_FLAG_MODEL_BUFFER_ZERO_COPY),
  // so the caller's buffer may go away afterwards.
  Context& c = *impl_->held;
  c.flags = opts.init_flags | (ownSync() ? RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE : 0u);
  RCDL_CHECK(rkdl::rknn_init(&c.ctx, const_cast<void*>(model), static_cast<std::uint32_t>(size), c.flags, nullptr));
  if (ownSync()) c.source = std::make_shared<const ModelSource>(model, size, path);
  setCores(impl_->ctx, opts.core);
  // After init (the API needs a live context), before any run.
  impl_->custom_ops = opts.custom_ops;
  if (opts.custom_ops) registerCustomOpsOn(impl_->ctx);
  impl_->setupIo(opts.float_inputs, in, out);
}

RknnSession::RknnSession(const RknnSession& from, NpuCore core, const std::vector<int>& float_inputs,
                         std::vector<EngineTensor>& in, std::vector<EngineTensor>& out)
    : impl_(std::make_unique<Impl>()) {
  Context& c = *impl_->held;
  const std::shared_ptr<Context>& f = from.impl_->held;
  // Always a copy of the first one, which stays as long as any copy does: nothing says that librknnrt
  // keeps the weights when what a copy was made of goes.
  c.weights = f->weights ? f->weights : f;
  if (f->source) {
    // Not rknn_dup_context: a context made by it does not keep the flags, so librknnrt would sync
    // the outputs again.
    c.source = f->source;
    c.flags = f->flags;
    rknn_init_extend first{};
    first.ctx = c.weights->ctx;
    c.source->with([&](const void* model, std::size_t size) {
      const std::lock_guard<Turn> alone(c.weights->turn);
      RCDL_CHECK(rkdl::rknn_init(&c.ctx, const_cast<void*>(model), static_cast<std::uint32_t>(size),
                                 c.flags | RKNN_FLAG_SHARE_WEIGHT_MEM, &first));
    });
  } else {
    rknn_context src = c.weights->ctx;
    const std::lock_guard<Turn> alone(c.weights->turn);
    RCDL_CHECK(rkdl::rknn_dup_context(&src, &c.ctx));
  }
  setCores(impl_->ctx, core);
  // The duplicate is its own context, so it needs its own registration.
  registerCustomOpsOn(impl_->ctx);
  impl_->setupIo(float_inputs, in, out);
}

RknnSession::~RknnSession() = default;

std::uint64_t RknnSession::handle() const noexcept { return impl_->ctx; }

bool RknnSession::swapInput(int i, EngineTensor& t) {
  Impl::Input& in = impl_->inputs.at(static_cast<std::size_t>(i));
  const std::lock_guard<Turn> alone(impl_->held->turn);  // (not while it is copied)
  if (in.dirty) impl_->writeOut(in);
  if (in.other == nullptr) {
    rknn_tensor_mem* mem = rkdl::rknn_create_mem(impl_->ctx, in.now->size);
    if (mem == nullptr) return false;
    impl_->mems.push_back(mem);
    RCDL_CHECK(rkdl::rknn_mem_sync(impl_->ctx, mem, RKNN_MEMORY_SYNC_TO_DEVICE));  // (as the first)
    if (rkdl::rknn_set_io_mem(impl_->ctx, mem, &in.attr) != 0) {
      RCDL_CHECK(rkdl::rknn_set_io_mem(impl_->ctx, in.now, &in.attr));
      impl_->mems.pop_back();  // (only now: nothing refers to it any more)
      rkdl::rknn_destroy_mem(impl_->ctx, mem);
      return false;
    }
    in.other = mem;
  } else {
    RCDL_CHECK(rkdl::rknn_set_io_mem(impl_->ctx, in.other, &in.attr));
  }
  std::swap(in.now, in.other);
  t.virt = in.now->virt_addr;
  t.fd = in.now->fd;
  return true;
}

void RknnSession::inputWritten(int i) {
  Impl::Input& in = impl_->inputs.at(static_cast<std::size_t>(i));
  in.dirty = true;
  if (!in.out) return;
  const std::lock_guard<Turn> alone(impl_->held->turn);  // (not while it is copied)
  impl_->writeOut(in);
}

void RknnSession::inputHandedOut(int i) {
  Impl::Input& in = impl_->inputs.at(static_cast<std::size_t>(i));
  in.out = true;
  if (!in.dirty) return;
  const std::lock_guard<Turn> alone(impl_->held->turn);  // (not while it is copied)
  impl_->writeOut(in);
}

void RknnSession::run() {
  const std::lock_guard<Turn> alone(impl_->held->turn);
  impl_->syncInputs();
  RCDL_CHECK(rkdl::rknn_run(impl_->ctx, nullptr));
  for (Impl::Input& in : impl_->inputs) in.dirty = false;  // (librknnrt has written them out)
  impl_->syncOutputs();
}

long RknnSession::lastRunMicros() const {
  rknn_perf_run pr{};
  if (rkdl::rknn_query(impl_->ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof(pr)) != RKNN_SUCC) return -1;
  return static_cast<long>(pr.run_duration);
}

std::string RknnSession::perfDetail() const {
  rknn_perf_detail pd{};
  if (rkdl::rknn_query(impl_->ctx, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd)) != RKNN_SUCC || !pd.perf_data) return "";
  return std::string(pd.perf_data, pd.perf_data + pd.data_len);
}

std::string RknnSession::sdkVersion() const {
  rknn_sdk_version v{};
  RCDL_CHECK(rkdl::rknn_query(impl_->ctx, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)));
  return v.api_version;
}

std::string RknnSession::driverVersion() const {
  rknn_sdk_version v{};
  RCDL_CHECK(rkdl::rknn_query(impl_->ctx, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)));
  return v.drv_version;
}

}  // namespace rcdl::detail

#include "rknn_dl.h"

#include <dlfcn.h>
#include <sys/resource.h>

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <type_traits>

#include "rcdl/core/status.h"

namespace rcdl {
namespace rkdl {
namespace {

struct Lib {
  void* handle = nullptr;
  std::string where, error;
#define RCDL_RKDL_FN(name) decltype(&::name) name = nullptr;
  RCDL_RKDL_FN(rknn_init)
  RCDL_RKDL_FN(rknn_destroy)
  RCDL_RKDL_FN(rknn_query)
  RCDL_RKDL_FN(rknn_run)
  RCDL_RKDL_FN(rknn_set_io_mem)
  RCDL_RKDL_FN(rknn_mem_sync)
  RCDL_RKDL_FN(rknn_create_mem)
  RCDL_RKDL_FN(rknn_create_mem_from_fd)
  RCDL_RKDL_FN(rknn_destroy_mem)
  RCDL_RKDL_FN(rknn_set_core_mask)
  RCDL_RKDL_FN(rknn_dup_context)
  RCDL_RKDL_FN(rknn_register_custom_ops)
  RCDL_RKDL_FN(rknn_custom_op_get_op_attr)
#undef RCDL_RKDL_FN
};

Lib& lib() {
  static Lib l;
  static std::once_flag once;
  std::call_once(once, [] {
    const char* env = std::getenv("RCDL_RKNNRT");
    const std::string path = env && *env ? env : "librknnrt.so";
    l.handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (l.handle == nullptr) {
      const char* e = ::dlerror();
      l.error = std::string("cannot load ") + path + (e ? std::string(": ") + e : std::string());
      return;
    }
    l.where = path;
    bool ok = true;
    auto sym = [&](const char* name, auto& fn) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(l.handle, name));
      if (fn == nullptr && name != std::string("rknn_dup_context") && name != std::string("rknn_set_core_mask") &&
          name != std::string("rknn_register_custom_ops") && name != std::string("rknn_custom_op_get_op_attr")) {
        ok = false;
        l.error += std::string(l.error.empty() ? "" : ", ") + "no " + name;
      }
    };
#define RCDL_RKDL_SYM(name) sym(#name, l.name);
    RCDL_RKDL_SYM(rknn_init)
    RCDL_RKDL_SYM(rknn_destroy)
    RCDL_RKDL_SYM(rknn_query)
    RCDL_RKDL_SYM(rknn_run)
    RCDL_RKDL_SYM(rknn_set_io_mem)
    RCDL_RKDL_SYM(rknn_mem_sync)
    RCDL_RKDL_SYM(rknn_create_mem)
    RCDL_RKDL_SYM(rknn_create_mem_from_fd)
    RCDL_RKDL_SYM(rknn_destroy_mem)
    RCDL_RKDL_SYM(rknn_set_core_mask)
    RCDL_RKDL_SYM(rknn_dup_context)
    RCDL_RKDL_SYM(rknn_register_custom_ops)
    RCDL_RKDL_SYM(rknn_custom_op_get_op_attr)
#undef RCDL_RKDL_SYM
    if (!ok) {
      l.error = path + ": " + l.error;
      ::dlclose(l.handle);
      l.handle = nullptr;
    }
  });
  return l;
}

template <class F>
F need(F fn, const char* name) {
  Lib& l = lib();
  if (l.handle == nullptr) {
    throw Error(-1, std::string("RCDL: an .rknn model needs Rockchip's librknnrt, ") + l.error +
                        " (install librknnrt.so, set RCDL_RKNNRT to its path, or run the model's .rnpu build on the "
                        "open NPU backend)");
  }
  if (fn == nullptr) throw Error(-1, std::string("RCDL: ") + l.where + " has no " + name);
  return fn;
}

}  // namespace

bool available() { return lib().handle != nullptr; }

std::string describe() {
  Lib& l = lib();
  return l.handle ? "librknnrt from " + l.where : l.error;
}

namespace {

/// librknnrt raises the thread that loads or duplicates a model to nice -19 (the driver does it, without
/// asking for a privilege) and leaves it there, also when the call fails. The thread is the caller's, and
/// what it starts inherits the value: this puts the old one back.
class CallerNice {
 public:
  CallerNice() {
    errno = 0;
    value_ = getpriority(PRIO_PROCESS, 0);
    known_ = errno == 0;
  }
  ~CallerNice() {
    const int e = errno;
    if (known_) setpriority(PRIO_PROCESS, 0, value_);
    errno = e;
  }
  CallerNice(const CallerNice&) = delete;
  CallerNice& operator=(const CallerNice&) = delete;

 private:
  int value_ = 0;
  bool known_ = false;
};

}  // namespace

int rknn_init(rknn_context* context, void* model, uint32_t size, uint32_t flag, rknn_init_extend* extend) {
  const CallerNice nice;
  const auto init = need(lib().rknn_init, "rknn_init");
  try {
    return init(context, model, size, flag, extend);
  } catch (const std::exception&) {
    // For some damaged files librknnrt 2.5.0 throws out of its C interface ("unexpected token") instead of returning a code.
    return RKNN_ERR_MODEL_INVALID;
  }
}
int rknn_destroy(rknn_context context) { return need(lib().rknn_destroy, "rknn_destroy")(context); }
int rknn_query(rknn_context context, rknn_query_cmd cmd, void* info, uint32_t size) {
  return need(lib().rknn_query, "rknn_query")(context, cmd, info, size);
}
int rknn_run(rknn_context context, rknn_run_extend* extend) { return need(lib().rknn_run, "rknn_run")(context, extend); }
int rknn_mem_sync(rknn_context ctx, rknn_tensor_mem* mem, rknn_mem_sync_mode mode) {
  return need(lib().rknn_mem_sync, "rknn_mem_sync")(ctx, mem, mode);
}
int rknn_set_io_mem(rknn_context ctx, rknn_tensor_mem* mem, rknn_tensor_attr* attr) {
  return need(lib().rknn_set_io_mem, "rknn_set_io_mem")(ctx, mem, attr);
}
rknn_tensor_mem* rknn_create_mem(rknn_context ctx, uint32_t size) {
  return need(lib().rknn_create_mem, "rknn_create_mem")(ctx, size);
}
rknn_tensor_mem* rknn_create_mem_from_fd(rknn_context ctx, int32_t fd, void* virt_addr, uint32_t size,
                                         int32_t offset) {
  return need(lib().rknn_create_mem_from_fd, "rknn_create_mem_from_fd")(ctx, fd, virt_addr, size, offset);
}
int rknn_destroy_mem(rknn_context ctx, rknn_tensor_mem* mem) {
  return need(lib().rknn_destroy_mem, "rknn_destroy_mem")(ctx, mem);
}
int rknn_set_core_mask(rknn_context context, rknn_core_mask core_mask) {
  return need(lib().rknn_set_core_mask, "rknn_set_core_mask")(context, core_mask);
}
int rknn_dup_context(rknn_context* context_in, rknn_context* context_out) {
  const CallerNice nice;
  return need(lib().rknn_dup_context, "rknn_dup_context")(context_in, context_out);
}
int rknn_register_custom_ops(rknn_context ctx, rknn_custom_op* op, uint32_t custom_op_num) {
  return need(lib().rknn_register_custom_ops, "rknn_register_custom_ops")(ctx, op, custom_op_num);
}
void rknn_custom_op_get_op_attr(rknn_custom_op_context* op_ctx, const char* attr_name, rknn_custom_op_attr* op_attr) {
  need(lib().rknn_custom_op_get_op_attr, "rknn_custom_op_get_op_attr")(op_ctx, attr_name, op_attr);
}

}  // namespace rkdl
}  // namespace rcdl

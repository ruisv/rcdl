#pragma once
// librknnrt, loaded when first used (dlopen) rather than linked: a system
// without it still loads RCDL and runs the open NPU backend's .rnpu models;
// only an .rknn model needs it, and fails with a message saying so.
//
// Where it comes from: RCDL_RKNNRT (a path to the library), else
// "librknnrt.so" by the loader's search (LD_LIBRARY_PATH, this library's
// RUNPATH, the system's directories).
//
// Same names and signatures as rknn_api.h, in rcdl::rkdl: the backend calls
// rkdl::rknn_run(...) where it called rknn_run(...).
#include <string>

#include "rknn_api.h"
#include "rknn_custom_op.h"

namespace rcdl {
namespace rkdl {

/// Whether librknnrt can be loaded (loads it on the first call). No throw.
bool available();
/// Where it was loaded from, or why it could not be.
std::string describe();

int rknn_init(rknn_context* context, void* model, uint32_t size, uint32_t flag, rknn_init_extend* extend);
int rknn_destroy(rknn_context context);
int rknn_query(rknn_context context, rknn_query_cmd cmd, void* info, uint32_t size);
int rknn_run(rknn_context context, rknn_run_extend* extend);
int rknn_wait(rknn_context context, rknn_run_extend* extend);
int rknn_set_io_mem(rknn_context ctx, rknn_tensor_mem* mem, rknn_tensor_attr* attr);
int rknn_mem_sync(rknn_context ctx, rknn_tensor_mem* mem, rknn_mem_sync_mode mode);
rknn_tensor_mem* rknn_create_mem(rknn_context ctx, uint32_t size);
rknn_tensor_mem* rknn_create_mem_from_fd(rknn_context ctx, int32_t fd, void* virt_addr, uint32_t size, int32_t offset);
int rknn_destroy_mem(rknn_context ctx, rknn_tensor_mem* mem);
int rknn_set_core_mask(rknn_context context, rknn_core_mask core_mask);
int rknn_dup_context(rknn_context* context_in, rknn_context* context_out);
int rknn_register_custom_ops(rknn_context ctx, rknn_custom_op* op, uint32_t custom_op_num);
void rknn_custom_op_get_op_attr(rknn_custom_op_context* op_ctx, const char* attr_name, rknn_custom_op_attr* op_attr);

}  // namespace rkdl
}  // namespace rcdl

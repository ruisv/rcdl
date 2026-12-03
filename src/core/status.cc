#include "rcdl/core/status.h"

#include <sstream>

namespace rcdl::detail {

// librknnrt's return codes (rknn_api.h), by number: the open backend and a
// build without that header name them too.
const char* rknnErrorName(int code) {
  switch (code) {
    case 0: return "RKNN_SUCC";
    case -1: return "RKNN_ERR_FAIL";
    case -2: return "RKNN_ERR_TIMEOUT";
    case -3: return "RKNN_ERR_DEVICE_UNAVAILABLE";
    case -4: return "RKNN_ERR_MALLOC_FAIL";
    case -5: return "RKNN_ERR_PARAM_INVALID";
    case -6: return "RKNN_ERR_MODEL_INVALID";
    case -7: return "RKNN_ERR_CTX_INVALID";
    case -8: return "RKNN_ERR_INPUT_INVALID";
    case -9: return "RKNN_ERR_OUTPUT_INVALID";
    case -10: return "RKNN_ERR_DEVICE_UNMATCH";
    case -11: return "RKNN_ERR_INCOMPATIBLE_PRE_COMPILE_MODEL";
    case -12: return "RKNN_ERR_INCOMPATIBLE_OPTIMIZATION_LEVEL_VERSION";
    case -13: return "RKNN_ERR_TARGET_PLATFORM_UNMATCH";
    default: return "";
  }
}

void check(int ret, const char* expr, const char* file, int line) {
  if (ret != 0) {
    std::ostringstream os;
    os << "RCDL: call failed (code " << ret;
    const char* name = rknnErrorName(ret);
    if (name[0] != '\0') os << " " << name;
    os << "): " << expr << "\n  at " << file << ":" << line;
    throw Error(ret, os.str());
  }
}

void require(bool cond, const char* msg, const char* file, int line) {
  if (!cond) {
    std::ostringstream os;
    os << "RCDL: " << msg << "\n  at " << file << ":" << line;
    throw Error(-1, os.str());
  }
}

}  // namespace rcdl::detail

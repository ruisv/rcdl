// A build without Rockchip's rknn_api.h (RCDL_WITH_RKNN off): no .rknn path.
// Every .rnpu model runs as ever; an .rknn one is refused with the way out.
#include "rcdl/backend/custom_ops.h"
#include "rcdl/core/status.h"
#include "rknn_session.h"

namespace rcdl {

const char* const kGridSampleOpType = "cstGridSample";

int registerCustomOps(Engine&) { return 0; }

namespace detail {

struct RknnSession::Impl {};

namespace {
[[noreturn]] void unbuilt() {
  throw Error(-1,
              "RCDL was built without the .rknn path (RCDL_WITH_RKNN off: no rknn_api.h at build time); "
              "compile the model to .rnpu with scripts/rnpu, or rebuild with Rockchip's header "
              "(scripts/fetch_sdk.sh)");
}
}  // namespace

RknnSession::RknnSession(const void*, std::size_t, const std::string&, const EngineOptions&, std::vector<EngineTensor>&,
                         std::vector<EngineTensor>&) {
  unbuilt();
}
RknnSession::RknnSession(const RknnSession&, NpuCore, const std::vector<int>&, std::vector<EngineTensor>&,
                         std::vector<EngineTensor>&) {
  unbuilt();
}
RknnSession::~RknnSession() = default;
std::uint64_t RknnSession::handle() const noexcept { return 0; }
bool RknnSession::swapInput(int, EngineTensor&) { return false; }
void RknnSession::inputWritten(int) {}
void RknnSession::inputHandedOut(int) {}
void RknnSession::run() { unbuilt(); }
long RknnSession::lastRunMicros() const { return -1; }
std::string RknnSession::perfDetail() const { return ""; }
std::string RknnSession::sdkVersion() const { return ""; }
std::string RknnSession::driverVersion() const { return ""; }
int registerCustomOpsOn(std::uint64_t) { return 0; }
bool rknnBuilt() noexcept { return false; }

}  // namespace detail
}  // namespace rcdl

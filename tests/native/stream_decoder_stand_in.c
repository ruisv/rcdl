// Stands in for MPP's stream decoder (LD_PRELOAD), without a VPU: its input is full until a reset makes room.
// It says on stderr what it is given ("put" and the packet's last byte) and when it is reset.
// What becomes of a put that waits for room when a reset comes: nothing (it is not taken), with STAND_IN=nok
// MPP_NOK, as from MPP when the reset takes away the room it had just seen, with STAND_IN=lands it is taken.
// STAND_IN=always: a reset makes no room, and a put gives up after 50 ms.
// STAND_IN=beside: a reset ends when the program says so meanwhile, or alone after two seconds.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <rockchip/rk_mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile int full = 1;
// For the test: a put waits for room; a reset is at work, and may end.
volatile int stand_in_waiting, stand_in_resetting, stand_in_go;

// Python loads its modules with RTLD_LOCAL: the library is not in the global scope, only its handle finds it.
static void* real(const char* name) {
  static void* lib;
  if (!lib) lib = dlopen("librockchip_mpp.so.1", RTLD_LAZY | RTLD_NOLOAD);
  return lib ? dlsym(lib, name) : NULL;
}
static int is(const char* what) { const char* v = getenv("STAND_IN"); return v && !strcmp(v, what); }

static MPP_RET put_packet(MppCtx ctx, MppPacket pkt) {
  if (full) {
    stand_in_waiting = 1;
    for (int ms = 0; full && ms < (is("always") ? 50 : 20000); ++ms) usleep(1000);
    stand_in_waiting = 0;
    if (full || !is("lands")) return !full && is("nok") ? MPP_NOK : MPP_ERR_BUFFER_FULL;
  }
  const size_t n = ((__typeof__(&mpp_packet_get_length))real("mpp_packet_get_length"))(pkt);
  const unsigned char* p = ((__typeof__(&mpp_packet_get_pos))real("mpp_packet_get_pos"))(pkt);
  if (n) fprintf(stderr, "put %d\n", p[n - 1]);
  return MPP_OK;
}
static MPP_RET get_frame(MppCtx ctx, MppFrame* f) { *f = NULL; return MPP_ERR_TIMEOUT; }
static MPP_RET reset(MppCtx ctx) {
  fputs("reset\n", stderr);
  if (is("beside")) {
    stand_in_resetting = 1;
    for (int ms = 0; !stand_in_go && ms < 2000; ++ms) usleep(1000);
    if (!stand_in_go) fputs("reset alone\n", stderr);
    return MPP_OK;
  }
  if (!is("always")) full = 0;
  usleep(30000);  // (the put that waits sees the room first)
  return MPP_OK;
}
static MPP_RET control(MppCtx ctx, MpiCmd cmd, MppParam p) { return MPP_OK; }
static MppApi api = {.decode_put_packet = put_packet, .decode_get_frame = get_frame, .reset = reset, .control = control};
MPP_RET mpp_create(MppCtx* c, MppApi** a) { *c = &api; *a = &api; return MPP_OK; }
MPP_RET mpp_init(MppCtx c, MppCtxType t, MppCodingType k) { return MPP_OK; }
MPP_RET mpp_destroy(MppCtx c) { return MPP_OK; }
MPP_RET mpp_check_support_format(MppCtxType t, MppCodingType k) { return MPP_OK; }

// Stands in for the VPU's JPEG decoder (LD_PRELOAD). MPP's packets, frames and buffers are the real ones, only
// the context is not, so no VPU is needed.
//
// It does not decode: its picture is 16 + (3 x + 5 y) % 200 in luma, and grey. But it is written as the core
// writes it: whole coded blocks, one after the other, into lines of the file's width aligned to 16.
// STAND_IN_CHIP=rk3576: a file with nothing behind its end is an error, always. That chip does it now and then.
// A file without its end is one on both chips.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <rockchip/rk_mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Python loads its modules with RTLD_LOCAL: the library is not in the global scope, only its handle finds it.
static void* real(const char* name) {
  static void* lib;
  if (!lib) lib = dlopen("librockchip_mpp.so.1", RTLD_LAZY | RTLD_NOLOAD);
  return lib ? dlsym(lib, name) : NULL;
}
#define MPP(name) ((__typeof__(&name))real(#name))

static int is76(void) { const char* c = getenv("STAND_IN_CHIP"); return c && !strcmp(c, "rk3576"); }

// --- the chip's name, where the library looks for it
FILE* fopen(const char* path, const char* mode) {
  static FILE* (*real_)(const char*, const char*);
  if (!real_) real_ = dlsym(RTLD_NEXT, "fopen");
  if (strcmp(path, "/proc/device-tree/compatible")) return real_(path, mode);
  return is76() ? fmemopen("rockchip,rk3576", 16, "rb") : fmemopen("rockchip,rk3588", 16, "rb");
}

static MppFrame ready;

static MPP_RET put_packet(MppCtx ctx, MppPacket pkt) {
  const unsigned char* d = MPP(mpp_packet_get_pos)(pkt);
  const size_t n = MPP(mpp_packet_get_length)(pkt);
  size_t at = 2;
  while (at + 9 < n && d[at + 1] != 0xC0) at += 2 + (d[at + 2] << 8 | d[at + 3]);
  if (at + 9 >= n) return MPP_NOK;
  const int h = d[at + 5] << 8 | d[at + 6], w = d[at + 7] << 8 | d[at + 8];
  int bw = 8, bh = 8;
  for (int c = 0; c < d[at + 9] && d[at + 9] > 1; ++c) {
    const int f = d[at + 11 + 3 * c];
    if (8 * (f >> 4) > bw) bw = 8 * (f >> 4);
    if (8 * (f & 15) > bh) bh = 8 * (f & 15);
  }
  MppFrame frame = NULL;
  MPP(mpp_meta_get_frame)(MPP(mpp_packet_get_meta)(pkt), KEY_OUTPUT_FRAME, &frame);
  MppBuffer buf = MPP(mpp_frame_get_buffer)(frame);
  unsigned char* p = MPP(mpp_buffer_get_ptr_with_caller)(buf, "stand-in");
  const int stride = (w + 15) & ~15, rows = (h + 15) & ~15;
  for (int by = 0; by < h; by += bh)
    for (int bx = 0; bx < w; bx += bw)
      for (int y = by; y < by + bh; ++y)
        for (int x = bx; x < bx + bw; ++x) p[(size_t)y * stride + x] = 16 + (3 * x + 5 * y) % 200;
  memset(p + (size_t)stride * rows, 128, (size_t)stride * rows / 2);
  MPP(mpp_frame_set_width)(frame, w);
  MPP(mpp_frame_set_height)(frame, h);
  MPP(mpp_frame_set_hor_stride)(frame, stride);
  MPP(mpp_frame_set_ver_stride)(frame, rows);
  MPP(mpp_frame_set_fmt)(frame, MPP_FMT_YUV420SP);
  MPP(mpp_frame_set_pts)(frame, MPP(mpp_packet_get_pts)(pkt));
  size_t end = n;
  while (end >= 2 && !(d[end - 2] == 0xFF && d[end - 1] == 0xD9)) --end;
  MPP(mpp_frame_set_errinfo)(frame, end < 2 || (is76() && end == n));
  ready = frame;
  return MPP_OK;
}
static MPP_RET get_frame(MppCtx ctx, MppFrame* f) { *f = ready; ready = NULL; return MPP_OK; }
static MPP_RET reset(MppCtx ctx) { return MPP_OK; }
static MPP_RET control(MppCtx ctx, MpiCmd cmd, MppParam p) { return MPP_OK; }
static MppApi api = {.decode_put_packet = put_packet, .decode_get_frame = get_frame, .reset = reset, .control = control};
MPP_RET mpp_create(MppCtx* c, MppApi** a) { *c = &api; *a = &api; return MPP_OK; }
MPP_RET mpp_init(MppCtx c, MppCtxType t, MppCodingType k) { return MPP_OK; }
MPP_RET mpp_destroy(MppCtx c) { return MPP_OK; }

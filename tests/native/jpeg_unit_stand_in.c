// Stands in for MPP's JPEG encoder (LD_PRELOAD), to see without a VPU what the unit would be given.
//
// Its "file" is the picture as the unit of STAND_IN_CHIP reads it: "width height\n", then Y, U and V (4:2:0,
// rounded up). As with MPP, a format the unit cannot read is no error: the bytes are taken for YUV420P.
// The rate limits are MPP's too: outside them its default of 2 Mbit/s is used, without an error.
// STAND_IN_LOSE: the number of a picture (from 0) that fails: its packet comes back without data. The first
// picture is a key picture, and so is one that the frame's metadata asks for.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <rockchip/rk_mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int refs; size_t size; unsigned char* p; } Buf;
typedef struct { int w, h, hs, vs, fmt, eos, idr; Buf* b; } Frame;
typedef struct { unsigned char* p; size_t len; int own, eos, key; } Pkt;
typedef struct { int mode, target, max, min; } Cfg;
static Cfg cfg;
static Pkt* ready[64];
static unsigned put, taken;

static int is76(void) { const char* c = getenv("STAND_IN_CHIP"); return c && !strcmp(c, "rk3576"); }
static unsigned char u8(double v) { return v < 0 ? 0 : v > 255 ? 255 : (unsigned char)(v + 0.5); }

// --- the chip's name, where the library looks for it
FILE* fopen(const char* path, const char* mode) {
  static FILE* (*real)(const char*, const char*);
  if (!real) real = dlsym(RTLD_NEXT, "fopen");
  if (strcmp(path, "/proc/device-tree/compatible")) return real(path, mode);
  return is76() ? fmemopen("rockchip,rk3576", 16, "rb") : fmemopen("rockchip,rk3588", 16, "rb");
}

// --- buffers: plain memory, no descriptor
MPP_RET mpp_buffer_group_get(MppBufferGroup* g, MppBufferType t, MppBufferMode m, const char* a, const char* c) { *g = (MppBufferGroup)&cfg; return MPP_OK; }
MPP_RET mpp_buffer_group_put(MppBufferGroup g) { return MPP_OK; }
MPP_RET mpp_buffer_get_with_tag(MppBufferGroup g, MppBuffer* b, size_t n, const char* t, const char* c) {
  Buf* x = calloc(1, sizeof *x); x->refs = 1; x->size = n; x->p = malloc(n); memset(x->p, 77, n); *b = x; return MPP_OK; }
MPP_RET mpp_buffer_put_with_caller(MppBuffer b, const char* c) { Buf* x = b; if (--x->refs == 0) { free(x->p); free(x); } return MPP_OK; }
void* mpp_buffer_get_ptr_with_caller(MppBuffer b, const char* c) { return ((Buf*)b)->p; }
int mpp_buffer_get_fd_with_caller(MppBuffer b, const char* c) { return -1; }
size_t mpp_buffer_get_size_with_caller(MppBuffer b, const char* c) { return ((Buf*)b)->size; }
MPP_RET mpp_buffer_sync_end_f(MppBuffer b, RK_S32 ro, const char* c) { return MPP_OK; }

// --- frames and packets
MPP_RET mpp_frame_init(MppFrame* f) { *f = calloc(1, sizeof(Frame)); return MPP_OK; }
MPP_RET mpp_frame_deinit(MppFrame* f) { Frame* x = *f; if (x && x->b) mpp_buffer_put_with_caller(x->b, 0); free(x); *f = NULL; return MPP_OK; }
void mpp_frame_set_width(MppFrame f, RK_U32 v) { ((Frame*)f)->w = v; }
void mpp_frame_set_height(MppFrame f, RK_U32 v) { ((Frame*)f)->h = v; }
void mpp_frame_set_hor_stride(MppFrame f, RK_U32 v) { ((Frame*)f)->hs = v; }
void mpp_frame_set_ver_stride(MppFrame f, RK_U32 v) { ((Frame*)f)->vs = v; }
void mpp_frame_set_fmt(MppFrame f, MppFrameFormat v) { ((Frame*)f)->fmt = v; }
void mpp_frame_set_pts(MppFrame f, RK_S64 v) {}
void mpp_frame_set_eos(MppFrame f, RK_U32 v) { ((Frame*)f)->eos = v; }
void mpp_frame_set_buffer(MppFrame f, MppBuffer b) { if (b) ++((Buf*)b)->refs; ((Frame*)f)->b = b; }
MppMeta mpp_frame_get_meta(MppFrame f) { return f; }  // (the keys that are used are fields of the frame and the packet)
MPP_RET mpp_meta_set_s32(MppMeta m, MppMetaKey k, RK_S32 v) { if (k == KEY_INPUT_IDR_REQ) ((Frame*)m)->idr = v; return MPP_OK; }
MPP_RET mpp_meta_get_s32(MppMeta m, MppMetaKey k, RK_S32* v) { if (k == KEY_OUTPUT_INTRA) *v = ((Pkt*)m)->key; return MPP_OK; }
MPP_RET mpp_packet_init(MppPacket* p, void* d, size_t n) { *p = calloc(1, sizeof(Pkt)); return MPP_OK; }
MPP_RET mpp_packet_deinit(MppPacket* p) { Pkt* x = *p; if (x) free(x->p); free(x); *p = NULL; return MPP_OK; }
void mpp_packet_set_length(MppPacket p, size_t n) {}
void* mpp_packet_get_pos(const MppPacket p) { return ((Pkt*)p)->p; }
size_t mpp_packet_get_length(const MppPacket p) { return ((Pkt*)p)->len; }
RK_U32 mpp_packet_get_eos(MppPacket p) { return ((Pkt*)p)->eos; }
MppMeta mpp_packet_get_meta(const MppPacket p) { return p; }

// --- the encoder
MPP_RET mpp_enc_cfg_init(MppEncCfg* c) { *c = (MppEncCfg)&cfg; return MPP_OK; }
MPP_RET mpp_enc_cfg_deinit(MppEncCfg c) { return MPP_OK; }
MPP_RET mpp_enc_cfg_set_s32(MppEncCfg c, const char* k, RK_S32 v) {
  if (!strcmp(k, "rc:mode")) cfg.mode = v;
  if (!strcmp(k, "rc:bps_target")) cfg.target = v;
  if (!strcmp(k, "rc:bps_max")) cfg.max = v;
  if (!strcmp(k, "rc:bps_min")) cfg.min = v;
  return MPP_OK; }
static int in(int v) { return v > 1024 && v < 100 * (1 << 20); }

static MPP_RET put_frame(MppCtx ctx, MppFrame frame) {
  Frame* f = frame; Pkt* k = calloc(1, sizeof *k); const char* lose = getenv("STAND_IN_LOSE");
  k->key = put == 0 || f->idr;
  const int lost = lose && put == (unsigned)atoi(lose);
  ready[put++ % 64] = k;
  if (!f->b) { k->eos = 1; return MPP_OK; }
  if (lost) return MPP_OK;
  const int w = f->w, h = f->h, cw = (w + 1) / 2, ch = (h + 1) / 2, s = f->hs, v = f->vs;
  const unsigned char* p = f->b->p; int fmt = f->fmt;
  const int rgba = fmt == MPP_FMT_RGBA8888 || fmt == MPP_FMT_BGRA8888;
  if (fmt != MPP_FMT_YUV420SP && fmt != MPP_FMT_YUV420P &&
      !(is76() ? fmt == MPP_FMT_YUV420SP_VU : rgba && s % 32 == 0)) fmt = MPP_FMT_YUV420P;
  k->p = malloc(64 + w * h + 2 * cw * ch); unsigned char* o = k->p + sprintf((char*)k->p, "%d %d\n", w, h);
  unsigned char *U = o + w * h, *V = U + cw * ch;
  #define AT(off) ((size_t)(off) < f->b->size ? p[off] : 0)
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    if (fmt == MPP_FMT_RGBA8888 || fmt == MPP_FMT_BGRA8888) {
      const int r = AT(y * s + 4 * x + (fmt == MPP_FMT_RGBA8888 ? 0 : 2)), g = AT(y * s + 4 * x + 1), b = AT(y * s + 4 * x + (fmt == MPP_FMT_RGBA8888 ? 2 : 0));
      o[y * w + x] = u8(0.299 * r + 0.587 * g + 0.114 * b);
      if (!(x & 1) && !(y & 1)) { U[y / 2 * cw + x / 2] = u8(128 - 0.168736 * r - 0.331264 * g + 0.5 * b); V[y / 2 * cw + x / 2] = u8(128 + 0.5 * r - 0.418688 * g - 0.081312 * b); }
      continue;
    }
    o[y * w + x] = AT(y * s + x);
    if ((x & 1) || (y & 1)) continue;
    const size_t c = (size_t)s * v, at = y / 2 * cw + x / 2;
    if (fmt == MPP_FMT_YUV420P) { U[at] = AT(c + y / 2 * (s / 2) + x / 2); V[at] = AT(c + (size_t)(s / 2) * (v / 2) + y / 2 * (s / 2) + x / 2); }
    else { const int vu = fmt == MPP_FMT_YUV420SP_VU; U[at] = AT(c + y / 2 * s + x / 2 * 2 + vu); V[at] = AT(c + y / 2 * s + x / 2 * 2 + !vu); }
  }
  k->len = V + cw * ch - k->p;
  return MPP_OK;
}
static MPP_RET get_packet(MppCtx ctx, MppPacket* p) { *p = taken < put ? ready[taken++ % 64] : NULL; return MPP_OK; }
static MPP_RET poll_(MppCtx ctx, MppPortType t, MppPollType w) { return MPP_OK; }
static MPP_RET control(MppCtx ctx, MpiCmd cmd, MppParam p) {
  if (cmd == MPP_ENC_SET_CFG) {
    if (cfg.mode != MPP_ENC_RC_MODE_FIXQP && !(in(cfg.target) && in(cfg.max) && in(cfg.min))) cfg.target = 2000000;
    if (getenv("STAND_IN_RATE")) fprintf(stderr, "rate %d %d %d\n", cfg.target, cfg.max, cfg.min);
  }
  return MPP_OK; }
static MppApi api = {.encode_put_frame = put_frame, .encode_get_packet = get_packet, .poll = poll_, .control = control};
MPP_RET mpp_create(MppCtx* c, MppApi** a) { *c = &cfg; *a = &api; return MPP_OK; }
MPP_RET mpp_init(MppCtx c, MppCtxType t, MppCodingType k) { return MPP_OK; }
MPP_RET mpp_destroy(MppCtx c) { return MPP_OK; }
MPP_RET mpp_check_support_format(MppCtxType t, MppCodingType k) { return MPP_OK; }

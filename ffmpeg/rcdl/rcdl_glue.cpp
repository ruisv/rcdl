/*
 * RCDL in FFmpeg: frames to RCDL image views, detection, RGA conversion and
 * drawing, and DRM_PRIME frames in RCDL's dma-bufs. See rcdl_glue.h.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "rcdl/rcdl.h"

extern "C" {
#include "libavutil/buffer.h"
#include "libavutil/error.h"
#include "libavutil/hwcontext_drm.h"
#include "libavutil/mem.h"
#include "libavutil/pixdesc.h"
#include "rcdl_glue.h"
}

namespace {

constexpr std::uint32_t fourcc(char a, char b, char c, char d) {
    return std::uint32_t(a) | (std::uint32_t(b) << 8) | (std::uint32_t(c) << 16) | (std::uint32_t(d) << 24);
}
// DRM's names count bits from the top of a little-endian word: DRM_FORMAT_RGB888
// is B, G, R in memory, which is RCDL's BGR888.
constexpr std::uint32_t kDrmNV12 = fourcc('N', 'V', '1', '2');
constexpr std::uint32_t kDrmNV21 = fourcc('N', 'V', '2', '1');
constexpr std::uint32_t kDrmYUV420 = fourcc('Y', 'U', '1', '2');
constexpr std::uint32_t kDrmRGB888 = fourcc('R', 'G', '2', '4');    // memory B G R
constexpr std::uint32_t kDrmBGR888 = fourcc('B', 'G', '2', '4');    // memory R G B
constexpr std::uint32_t kDrmABGR8888 = fourcc('A', 'B', '2', '4');  // memory R G B A
constexpr std::uint32_t kDrmARGB8888 = fourcc('A', 'R', '2', '4');  // memory B G R A
constexpr std::uint32_t kDrmXBGR8888 = fourcc('X', 'B', '2', '4');
constexpr std::uint32_t kDrmXRGB8888 = fourcc('X', 'R', '2', '4');
constexpr std::uint32_t kDrmR8 = fourcc('R', '8', ' ', ' ');
constexpr std::uint64_t kModLinear = 0;

rcdl::PixelFormat fromDrm(std::uint32_t f) {
    switch (f) {
    case kDrmNV12: return rcdl::PixelFormat::NV12;
    case kDrmNV21: return rcdl::PixelFormat::NV21;
    case kDrmYUV420: return rcdl::PixelFormat::YUV420P;
    case kDrmRGB888: return rcdl::PixelFormat::BGR888;
    case kDrmBGR888: return rcdl::PixelFormat::RGB888;
    case kDrmABGR8888: case kDrmXBGR8888: return rcdl::PixelFormat::RGBA8888;
    case kDrmARGB8888: case kDrmXRGB8888: return rcdl::PixelFormat::BGRA8888;
    case kDrmR8: return rcdl::PixelFormat::GRAY8;
    default: return rcdl::PixelFormat::Unknown;
    }
}

std::uint32_t toDrm(rcdl::PixelFormat f) {
    switch (f) {
    case rcdl::PixelFormat::NV12: return kDrmNV12;
    case rcdl::PixelFormat::NV21: return kDrmNV21;
    case rcdl::PixelFormat::YUV420P: return kDrmYUV420;
    case rcdl::PixelFormat::BGR888: return kDrmRGB888;
    case rcdl::PixelFormat::RGB888: return kDrmBGR888;
    case rcdl::PixelFormat::RGBA8888: return kDrmABGR8888;
    case rcdl::PixelFormat::BGRA8888: return kDrmARGB8888;
    case rcdl::PixelFormat::GRAY8: return kDrmR8;
    default: return 0;
    }
}

rcdl::PixelFormat fromAv(enum AVPixelFormat f) {
    switch (f) {
    case AV_PIX_FMT_NV12: return rcdl::PixelFormat::NV12;
    case AV_PIX_FMT_NV21: return rcdl::PixelFormat::NV21;
    case AV_PIX_FMT_YUV420P: case AV_PIX_FMT_YUVJ420P: return rcdl::PixelFormat::YUV420P;
    case AV_PIX_FMT_RGB24: return rcdl::PixelFormat::RGB888;
    case AV_PIX_FMT_BGR24: return rcdl::PixelFormat::BGR888;
    case AV_PIX_FMT_RGBA: case AV_PIX_FMT_RGB0: return rcdl::PixelFormat::RGBA8888;
    case AV_PIX_FMT_BGRA: case AV_PIX_FMT_BGR0: return rcdl::PixelFormat::BGRA8888;
    case AV_PIX_FMT_GRAY8: return rcdl::PixelFormat::GRAY8;
    default: return rcdl::PixelFormat::Unknown;
    }
}

void colours(const AVFrame *f, rcdl::ImageView *v) {
    v->yuv_range = f->color_range == AVCOL_RANGE_JPEG || f->format == AV_PIX_FMT_YUVJ420P ? rcdl::YuvRange::kAsIs
                   : f->color_range == AVCOL_RANGE_MPEG ? rcdl::YuvRange::kStudioToFull
                                                        : rcdl::YuvRange::kAuto;
    v->yuv_matrix = f->colorspace == AVCOL_SPC_BT709 ? rcdl::YuvMatrix::kBt709
                    : (f->colorspace == AVCOL_SPC_BT470BG || f->colorspace == AVCOL_SPC_SMPTE170M)
                        ? rcdl::YuvMatrix::kBt601
                        : rcdl::YuvMatrix::kAuto;
}

void say(char *err, size_t len, const std::string &what) {
    if (err && len) std::snprintf(err, len, "%s", what.c_str());
}

/// A frame as an RCDL view. A software frame whose planes are not where RCDL
/// expects them (one after the other, the chroma at the luma's stride) is
/// copied into `copy`, a dma-buf, once.
int view(const AVFrame *f, rcdl::ImageView *out, std::unique_ptr<rcdl::Image> *copy, std::string *why) {
    rcdl::ImageView v;
    v.width = f->width;
    v.height = f->height;
    if (f->format == AV_PIX_FMT_DRM_PRIME) {
        const auto *d = reinterpret_cast<const AVDRMFrameDescriptor *>(f->data[0]);
        if (!d || d->nb_objects != 1 || d->nb_layers != 1) {
            *why = "a DRM_PRIME frame in several objects or layers";
            return AVERROR(ENOSYS);
        }
        const AVDRMLayerDescriptor &l = d->layers[0];
        if (d->objects[0].format_modifier != kModLinear && d->objects[0].format_modifier != 0x00ffffffffffffffULL) {
            *why = "a compressed (AFBC) DRM_PRIME frame: ask the decoder for linear frames";
            return AVERROR(ENOSYS);
        }
        v.format = fromDrm(l.format);
        if (v.format == rcdl::PixelFormat::Unknown) {
            *why = "a DRM_PRIME frame of a format RCDL does not take";
            return AVERROR(ENOSYS);
        }
        const int bpp = rcdl::bytesPerPixel(v.format);
        const std::ptrdiff_t pitch = l.planes[0].pitch;
        if (l.planes[0].offset != 0 || pitch <= 0 || (bpp > 0 && pitch % bpp)) {
            *why = "a DRM_PRIME frame whose first plane is not at the start of its buffer";
            return AVERROR(ENOSYS);
        }
        v.wstride = int(bpp > 0 ? pitch / bpp : pitch);
        v.hstride = f->height;
        if (rcdl::isPlanarYuv(v.format)) {
            if (l.nb_planes < 2 || l.planes[1].object_index != 0 || l.planes[1].offset % pitch) {
                *why = "a DRM_PRIME frame whose chroma is not at a whole number of luma rows";
                return AVERROR(ENOSYS);
            }
            v.hstride = int(l.planes[1].offset / pitch);
        }
        v.fd = d->objects[0].fd;
        v.size = d->objects[0].size;
        colours(f, &v);
        *out = v;
        return 0;
    }
    v.format = fromAv(static_cast<AVPixelFormat>(f->format));
    if (v.format == rcdl::PixelFormat::Unknown) {
        *why = std::string("frames of ") + av_get_pix_fmt_name(static_cast<AVPixelFormat>(f->format));
        return AVERROR(ENOSYS);
    }
    colours(f, &v);
    const int bpp = rcdl::bytesPerPixel(v.format);
    const int ls = f->linesize[0];
    // (planar 4:2:0 is not a layout RGA reads on this SoC: it is copied, its chroma interleaved,
    // into NV12, which RGA takes exactly as it takes a decoder's frame)
    const bool to_nv12 = v.format == rcdl::PixelFormat::YUV420P;
    bool direct = !to_nv12 && ls > 0 && (bpp == 0 || ls % bpp == 0);
    int hs = f->height;
    if (direct && rcdl::isPlanarYuv(v.format)) {
        const std::ptrdiff_t gap = f->data[1] - f->data[0];
        direct = gap > 0 && gap % ls == 0;
        if (direct) hs = int(gap / ls);
        direct = direct && f->linesize[1] == ls;
        direct = direct && hs % 2 == 0;
    }
    if (direct) {
        v.data = f->data[0];
        v.wstride = bpp > 0 ? ls / bpp : ls;
        v.hstride = hs;
        v.size = rcdl::imageBytes(v.format, v.wstride, v.hstride);
        *out = v;
        return 0;
    }
    // (the planes elsewhere: into a dma-buf of RCDL's layout, row by row)
    const rcdl::PixelFormat cf = to_nv12 ? rcdl::PixelFormat::NV12 : v.format;
    if (!*copy || (*copy)->width() != f->width || (*copy)->height() != f->height || (*copy)->format() != cf)
        *copy = std::make_unique<rcdl::Image>(rcdl::Image::alloc(f->width, f->height, cf));
    rcdl::Image &img = **copy;
    rcdl::ImageView c = img.view();
    img.syncStart(false, true);
    auto *dst = static_cast<std::uint8_t *>(c.data);
    const std::size_t row = std::size_t(rcdl::isPlanarYuv(v.format) ? f->width : f->width * bpp);
    const std::size_t pitch = std::size_t(rcdl::isPlanarYuv(v.format) ? c.effWStride() : c.effWStride() * bpp);
    for (int r = 0; r < f->height; ++r) std::memcpy(dst + r * pitch, f->data[0] + std::ptrdiff_t(r) * ls, row);
    if (rcdl::isPlanarYuv(v.format)) {
        std::uint8_t *chroma = dst + pitch * std::size_t(c.effHStride());
        if (to_nv12) {
            for (int r = 0; r < f->height / 2; ++r) {
                const std::uint8_t *u = f->data[1] + std::ptrdiff_t(r) * f->linesize[1];
                const std::uint8_t *w = f->data[2] + std::ptrdiff_t(r) * f->linesize[2];
                std::uint8_t *d = chroma + r * pitch;
                for (int x = 0; x < f->width / 2; ++x) {
                    d[2 * x] = u[x];
                    d[2 * x + 1] = w[x];
                }
            }
        } else {
            for (int r = 0; r < f->height / 2; ++r)
                std::memcpy(chroma + r * pitch, f->data[1] + std::ptrdiff_t(r) * f->linesize[1], row);
        }
    }
    img.syncEnd(false, true);
    c.yuv_range = v.yuv_range;
    c.yuv_matrix = v.yuv_matrix;
    *out = c;
    return 0;
}

rcdl::PreprocBackend backendOf(int b) {
    return b == 1 ? rcdl::PreprocBackend::Rga : b == 2 ? rcdl::PreprocBackend::Cpu : rcdl::PreprocBackend::Auto;
}

rcdl::NpuCore coreOf(int core) {
    return core == 0 ? rcdl::NpuCore::Core0 : core == 1 ? rcdl::NpuCore::Core1 : core == 2 ? rcdl::NpuCore::Core2
                                                                                         : rcdl::NpuCore::Auto;
}

}  // namespace

struct RcdlDetector {
    std::unique_ptr<rcdl::Engine> engine;
    std::unique_ptr<rcdl::DetectionPipeline> pipe;
    std::vector<RcdlBox> boxes;
    std::unique_ptr<rcdl::Image> copy;
};

struct RcdlClassifier {
    std::unique_ptr<rcdl::Engine> engine;
    int classes = 0;
    int softmax = -1;  // (-1: not decided yet; 0: the model gives probabilities; 1: it gives logits)
    std::vector<float> scores;
    std::unique_ptr<rcdl::Image> copy, rgb;
};

extern "C" {

int ff_rcdl_format_supported(enum AVPixelFormat fmt) {
    return fmt == AV_PIX_FMT_DRM_PRIME || fromAv(fmt) != rcdl::PixelFormat::Unknown;
}

RcdlDetector *ff_rcdl_detector_open(const char *model, float conf, float iou, int core, char *err, size_t err_len) {
    try {
        auto d = std::make_unique<RcdlDetector>();
        rcdl::EngineOptions eo;
        eo.core = coreOf(core);
        d->engine = std::make_unique<rcdl::Engine>(model, eo);
        rcdl::PipelineConfig pc;
        pc.detect.conf_thresh = pc.ltrb.conf_thresh = conf;
        pc.detect.iou_thresh = pc.ltrb.iou_thresh = iou;
        d->pipe = std::make_unique<rcdl::DetectionPipeline>(*d->engine, pc);
        return d.release();
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return nullptr;
    }
}

void ff_rcdl_detector_close(RcdlDetector **det) {
    if (!det) return;
    delete *det;
    *det = nullptr;
}

void ff_rcdl_detector_input(const RcdlDetector *det, int *width, int *height) {
    *width = det->pipe->config().input_w;
    *height = det->pipe->config().input_h;
}

int ff_rcdl_detector_run(RcdlDetector *det, const AVFrame *frame, const RcdlBox **boxes, int *count, int *ran,
                         char *err, size_t err_len) {
    try {
        rcdl::ImageView v;
        std::string why;
        const int r = view(frame, &v, &det->copy, &why);
        if (r < 0) {
            say(err, err_len, "RCDL cannot read " + why);
            return r;
        }
        const std::vector<rcdl::Detection> dets = det->pipe->process(v);
        det->boxes.clear();
        for (const rcdl::Detection &d : dets) det->boxes.push_back({d.x1, d.y1, d.x2, d.y2, d.score, d.class_id});
        *boxes = det->boxes.data();
        *count = int(det->boxes.size());
        if (ran) *ran = det->pipe->lastBackend() == rcdl::PreprocBackend::Rga ? RCDL_RAN_RGA : RCDL_RAN_CPU;
        return 0;
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return AVERROR_EXTERNAL;
    }
}

RcdlClassifier *ff_rcdl_classifier_open(const char *model, int core, char *err, size_t err_len) {
    try {
        auto c = std::make_unique<RcdlClassifier>();
        rcdl::EngineOptions eo;
        eo.core = coreOf(core);
        c->engine = std::make_unique<rcdl::Engine>(model, eo);
        if (c->engine->numInputs() != 1 || c->engine->inputType(0) != rcdl::TensorType::Uint8) {
            say(err, err_len, "dnn_classify takes a classifier with one uint8 image input (a quantized model)");
            return nullptr;
        }
        c->classes = rcdl::classCountFromShape(c->engine->outputShape(0));
        c->scores.resize(std::size_t(c->classes));
        rcdl::engineInputView(*c->engine, 0, rcdl::PixelFormat::RGB888);  // (throws unless an image input)
        return c.release();
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return nullptr;
    }
}

void ff_rcdl_classifier_close(RcdlClassifier **cls) {
    if (!cls) return;
    delete *cls;
    *cls = nullptr;
}

void ff_rcdl_classifier_input(const RcdlClassifier *cls, int *width, int *height) {
    const rcdl::ImageView in = rcdl::engineInputView(*cls->engine, 0, rcdl::PixelFormat::RGB888);
    *width = in.width;
    *height = in.height;
}

int ff_rcdl_classifier_run(RcdlClassifier *c, const AVFrame *frame, int x, int y, int w, int h,
                           const float **probs, int *count, int *ran, char *err, size_t err_len) {
    try {
        *count = 0;
        rcdl::ImageView v;
        std::string why;
        const int r = view(frame, &v, &c->copy, &why);
        if (r < 0) {
            say(err, err_len, "RCDL cannot read " + why);
            return r;
        }
        int x0 = std::max(x, 0), y0 = std::max(y, 0);
        int x1 = std::min(x + w, frame->width), y1 = std::min(y + h, frame->height);
        if (rcdl::isPlanarYuv(v.format)) {  // (chroma comes in pairs: the box on even pixels)
            x0 &= ~1;
            y0 &= ~1;
            x1 &= ~1;
            y1 &= ~1;
        }
        if (x1 - x0 < 2 || y1 - y0 < 2) return 0;
        const rcdl::ImageView dst = rcdl::engineInputView(*c->engine, 0, rcdl::PixelFormat::RGB888);
        bool by_rga = false;
        try {
            rcdl::rgaCropResize(dst, v, x0, y0, x1 - x0, y1 - y0);
            by_rga = true;
        } catch (const rcdl::Error &) {
            // (RGA refused this box: below its smallest size, or scaled past 16x. The CPU takes
            // it from the frame, or from an RGB copy of a frame it cannot address by the box.)
        }
        if (!by_rga) {
            rcdl::ImageView src = v;
            if (!v.data || rcdl::bytesPerPixel(v.format) <= 0) {
                if (!c->rgb || c->rgb->width() != v.width || c->rgb->height() != v.height)
                    c->rgb = std::make_unique<rcdl::Image>(rcdl::Image::alloc(v.width, v.height, rcdl::PixelFormat::RGB888));
                src = c->rgb->view();
                rcdl::cvtColor(src, v, rcdl::PreprocBackend::Cpu);
            }
            rcdl::ImageView sub = src;
            sub.fd = -1;  // (the box starts inside the buffer: by its address)
            sub.data = src.bytePtr() + std::size_t(y0) * src.rowBytes() +
                       std::size_t(x0) * std::size_t(rcdl::bytesPerPixel(src.format));
            sub.width = x1 - x0;
            sub.height = y1 - y0;
            sub.wstride = src.effWStride();
            sub.hstride = sub.height;
            sub.size = 0;
            rcdl::resize(dst, sub, rcdl::PreprocBackend::Cpu);
        }
        c->engine->infer();
        float *s = c->scores.data();
        const int n = c->classes;
        c->engine->outputAsFloat(0, s, std::size_t(n));
        if (c->softmax < 0) c->softmax = rcdl::looksLikeProbabilities(s, n) ? 0 : 1;
        if (c->softmax) {
            const float top = *std::max_element(s, s + n);
            double sum = 0;
            for (int i = 0; i < n; ++i) sum += (s[i] = std::exp(s[i] - top));
            for (int i = 0; i < n; ++i) s[i] = float(s[i] / sum);
        }
        *probs = s;
        *count = n;
        if (ran) *ran = by_rga ? RCDL_RAN_RGA : RCDL_RAN_CPU;
        return 0;
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return AVERROR_EXTERNAL;
    }
}

int ff_rcdl_convert(AVFrame *dst, const AVFrame *src, int letterbox, int pad, int backend, int *ran, char *err,
                    size_t err_len) {
    try {
        rcdl::ImageView s, d;
        std::unique_ptr<rcdl::Image> scopy, dcopy;
        std::string why;
        int r = view(src, &s, &scopy, &why);
        if (r >= 0 && (r = view(dst, &d, &dcopy, &why)) >= 0 && dcopy) {
            why = "an output frame whose planes RCDL cannot write in place";
            r = AVERROR(ENOSYS);
        }
        if (r < 0) {
            say(err, err_len, "RCDL cannot take " + why);
            return r;
        }
        rcdl::PreprocBackend used = rcdl::PreprocBackend::Auto;
        if (letterbox)
            rcdl::letterbox(d, s, std::uint8_t(pad), backendOf(backend), rcdl::YuvColorSpace(), &used);
        else
            rcdl::resize(d, s, backendOf(backend), rcdl::YuvColorSpace(), &used);
        if (ran) *ran = used == rcdl::PreprocBackend::Rga ? RCDL_RAN_RGA : RCDL_RAN_CPU;
        return 0;
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return AVERROR_EXTERNAL;
    }
}

int ff_rcdl_draw_rects(AVFrame *frame, const int *xywh, int count, uint32_t abgr, int thickness, char *err,
                       size_t err_len) {
    try {
        rcdl::ImageView v;
        std::unique_ptr<rcdl::Image> copy;
        std::string why;
        int r = view(frame, &v, &copy, &why);
        if (r >= 0 && copy) {
            why = "a frame whose planes RCDL cannot draw on in place";
            r = AVERROR(ENOSYS);
        }
        if (r < 0) {
            say(err, err_len, "RCDL cannot draw on " + why);
            return r;
        }
        std::vector<rcdl::RectSpec> rects;
        for (int i = 0; i < count; ++i) {
            rcdl::RectSpec s;
            s.x = xywh[4 * i];
            s.y = xywh[4 * i + 1];
            s.w = xywh[4 * i + 2];
            s.h = xywh[4 * i + 3];
            s.abgr = abgr;
            s.thickness = thickness;
            if (s.w >= 2 && s.h >= 2) rects.push_back(s);
        }
        // (the CPU: one map and one cache sync a frame, measured faster than RGA for outlines)
        rcdl::rgaDrawRects(v, rects.data(), rects.size(), rcdl::PreprocBackend::Cpu);
        return 0;
    } catch (const std::exception &e) {
        say(err, err_len, e.what());
        return AVERROR_EXTERNAL;
    }
}

// ---- DRM_PRIME frames in RCDL's dma-bufs ----------------------------------

namespace {
struct PoolFrame {
    AVDRMFrameDescriptor desc;  // (first: the buffer's data is the descriptor)
    rcdl::Image *image;
};
struct PoolSpec {
    rcdl::PixelFormat format;
    int width, height;
};
void freePoolFrame(void *, uint8_t *data) {
    auto *p = reinterpret_cast<PoolFrame *>(data);
    delete p->image;
    av_free(p);
}
AVBufferRef *allocPoolFrame(void *opaque, size_t) {
    const auto *s = static_cast<const PoolSpec *>(opaque);
    auto *p = static_cast<PoolFrame *>(av_mallocz(sizeof(PoolFrame)));
    if (!p) return nullptr;
    try {
        p->image = new rcdl::Image(rcdl::Image::alloc(s->width, s->height, s->format));
    } catch (const std::exception &) {
        av_free(p);
        return nullptr;
    }
    const rcdl::ImageView v = p->image->deviceView();
    const int bpp = rcdl::bytesPerPixel(s->format);
    const std::ptrdiff_t pitch = std::ptrdiff_t(v.effWStride()) * (bpp > 0 ? bpp : 1);
    const std::ptrdiff_t rows = v.effHStride();
    AVDRMFrameDescriptor &d = p->desc;
    d.nb_objects = 1;
    d.objects[0].fd = v.fd;
    d.objects[0].size = v.bytes();
    d.objects[0].format_modifier = kModLinear;
    d.nb_layers = 1;
    AVDRMLayerDescriptor &l = d.layers[0];
    l.format = toDrm(s->format);
    l.nb_planes = 1;
    l.planes[0].object_index = 0;
    l.planes[0].offset = 0;
    l.planes[0].pitch = pitch;
    if (s->format == rcdl::PixelFormat::NV12 || s->format == rcdl::PixelFormat::NV21) {
        l.nb_planes = 2;
        l.planes[1] = {0, pitch * rows, pitch};
    } else if (s->format == rcdl::PixelFormat::YUV420P) {
        l.nb_planes = 3;
        l.planes[1] = {0, pitch * rows, pitch / 2};
        l.planes[2] = {0, pitch * rows + (pitch / 2) * (rows / 2), pitch / 2};
    }
    AVBufferRef *ref = av_buffer_create(reinterpret_cast<uint8_t *>(p), sizeof(*p), freePoolFrame, nullptr, 0);
    if (!ref) {
        delete p->image;
        av_free(p);
    }
    return ref;
}
void freePoolSpec(void *opaque) { delete static_cast<PoolSpec *>(opaque); }
}  // namespace

AVBufferPool *ff_rcdl_frame_pool(enum AVPixelFormat sw_format, int width, int height) {
    const rcdl::PixelFormat f = fromAv(sw_format);
    if (f == rcdl::PixelFormat::Unknown || toDrm(f) == 0) return nullptr;
    auto *spec = new PoolSpec{f, width, height};
    AVBufferPool *pool = av_buffer_pool_init2(sizeof(PoolFrame), spec, allocPoolFrame, freePoolSpec);
    if (!pool) delete spec;
    return pool;
}

}  // extern "C"

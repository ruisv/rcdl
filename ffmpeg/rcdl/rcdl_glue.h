/*
 * RCDL in FFmpeg: the C interface the filters and the DNN backend use. Its
 * implementation (rcdl_glue.cpp) is the one C++ file: it calls RCDL directly.
 *
 * Frames are taken as they come: a DRM_PRIME frame (the rkmpp decoder's, or
 * scale_rcdl's) by its dma-buf, so RGA and the NPU read the decoder's buffer
 * without a copy; a software frame (NV12, NV21, YUV420P, RGB24, BGR24, RGBA,
 * BGRA, GRAY8) by its pointers, copied once into a dma-buf only when its
 * planes do not lie one after the other. A YUV frame's colour range and
 * matrix (color_range, colorspace) say how it is converted.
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

#ifndef AVFILTER_RCDL_GLUE_H
#define AVFILTER_RCDL_GLUE_H

#include <stddef.h>
#include <stdint.h>

#include "libavutil/frame.h"
#include "libavutil/pixfmt.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Can RCDL read (and write) frames of this pixel format? DRM_PRIME included. */
int ff_rcdl_format_supported(enum AVPixelFormat fmt);

/** What ran: 0 RGA, 1 the CPU. */
enum { RCDL_RAN_RGA = 0, RCDL_RAN_CPU = 1 };

/* ---- detection (the DNN backend) ---------------------------------------- */

typedef struct RcdlDetector RcdlDetector;

typedef struct RcdlBox {
    float x1, y1, x2, y2;   /* in the frame's pixels */
    float score;
    int label;
} RcdlBox;

/**
 * A detection model (.rnpu, or .rknn on the vendor runtime) on the NPU:
 * letterbox by RGA (or the CPU where RGA cannot), the model, its head decoded
 * and NMS. `core`: -1 any, 0..2 that core. NULL on failure, `err` says why.
 */
RcdlDetector *ff_rcdl_detector_open(const char *model, float conf, float iou, int core,
                                    char *err, size_t err_len);
void ff_rcdl_detector_close(RcdlDetector **det);
/** The model's input size. */
void ff_rcdl_detector_input(const RcdlDetector *det, int *width, int *height);
/**
 * Detections on one frame. `*boxes` is owned by the detector and valid until
 * the next call; `*ran` (when not NULL) says who put the frame into the model's
 * input, RCDL_RAN_RGA or RCDL_RAN_CPU. 0, or a negative AVERROR with `err` filled.
 */
int ff_rcdl_detector_run(RcdlDetector *det, const AVFrame *frame, const RcdlBox **boxes,
                         int *count, int *ran, char *err, size_t err_len);

/* ---- classification (the DNN backend, dnn_classify) ---------------------- */

typedef struct RcdlClassifier RcdlClassifier;

/**
 * A classification model (one uint8 image input, one score vector out) on the
 * NPU. `core`: -1 any, 0..2 that core. NULL on failure, `err` says why.
 */
RcdlClassifier *ff_rcdl_classifier_open(const char *model, int core, char *err, size_t err_len);
void ff_rcdl_classifier_close(RcdlClassifier **cls);
/** The model's input size. */
void ff_rcdl_classifier_input(const RcdlClassifier *cls, int *width, int *height);
/**
 * Class probabilities for the (x, y, w, h) rectangle of `frame`, cropped and
 * stretched into the model's input by RGA (or the CPU where RGA cannot). The
 * rectangle is clipped to the frame; `*count` is 0 when nothing of it is left.
 * The model's scores are taken as probabilities when they already are
 * (non-negative, summing to 1, judged on the first box), otherwise passed
 * through a softmax. `*probs` is owned by the classifier and valid until the
 * next call. 0, or a negative AVERROR with `err` filled.
 */
int ff_rcdl_classifier_run(RcdlClassifier *cls, const AVFrame *frame, int x, int y, int w, int h,
                           const float **probs, int *count, int *ran, char *err, size_t err_len);

/* ---- RGA: scale, convert, draw ------------------------------------------ */

/**
 * `src` scaled (stretched, or letterboxed with `pad` grey when `letterbox`)
 * and converted into `dst`, which has its size and format and its buffers
 * already (a DRM_PRIME frame from ff_rcdl_frame_pool, or a software frame).
 * `backend`: 0 auto, 1 RGA only, 2 CPU only. 0 or a negative AVERROR.
 */
int ff_rcdl_convert(AVFrame *dst, const AVFrame *src, int letterbox, int pad, int backend,
                    int *ran, char *err, size_t err_len);

/**
 * Outlines `count` rectangles on `frame` in place (`xywh`, four ints each),
 * colour 0xAABBGGRR, `thickness` pixels. A DRM_PRIME frame is drawn in its
 * dma-buf. 0 or a negative AVERROR.
 */
int ff_rcdl_draw_rects(AVFrame *frame, const int *xywh, int count, uint32_t abgr, int thickness,
                       char *err, size_t err_len);

/* ---- DRM_PRIME frames of our own ----------------------------------------- */

/**
 * A pool of DRM_PRIME frames in RCDL's dma-bufs, `sw_format` laid out as RCDL
 * and RGA want it, for an AVHWFramesContext's `pool`. NULL on failure.
 */
AVBufferPool *ff_rcdl_frame_pool(enum AVPixelFormat sw_format, int width, int height);

#ifdef __cplusplus
}
#endif

#endif /* AVFILTER_RCDL_GLUE_H */

/*
 * drawbox_rcdl: outlines the frame's detected boxes (its detection side data,
 * from dnn_detect) on the frame, DRM_PRIME frames included: the hardware path
 * stays on the hardware, from the rkmpp decoder through dnn_detect to the
 * rkmpp encoder.
 *
 *   dnn_detect=dnn_backend=rcdl:model=yolo11n.rnpu,drawbox_rcdl=color=lime:thickness=3
 *
 * A frame that is not this filter's to write (a decoder's frames are its
 * reference pictures) is first copied, by RGA for a DRM_PRIME one.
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

#include "libavutil/detection_bbox.h"
#include "libavutil/hwcontext.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"

#include "filters.h"
#include "rcdl_glue.h"
#include "video.h"

typedef struct DrawboxRcdlContext {
    const AVClass *class;
    uint8_t rgba[4];
    int thickness;
    int *xywh;
    int room;
} DrawboxRcdlContext;

static const enum AVPixelFormat drawbox_rcdl_formats[] = {
    AV_PIX_FMT_DRM_PRIME,
    AV_PIX_FMT_NV12, AV_PIX_FMT_NV21,
    AV_PIX_FMT_RGB24, AV_PIX_FMT_BGR24, AV_PIX_FMT_RGBA, AV_PIX_FMT_BGRA, AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_NONE,
};

static int drawbox_rcdl_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink), *outl = ff_filter_link(outlink);
    AVHWFramesContext *in_frames, *out_frames;

    if (inlink->format != AV_PIX_FMT_DRM_PRIME)
        return 0;
    if (!inl->hw_frames_ctx)
        return AVERROR(EINVAL);
    // (DRM_PRIME frames out: copies, in dma-bufs of RCDL's, of the frames that come in)
    in_frames = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);
    out_frames = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_frames->format = AV_PIX_FMT_DRM_PRIME;
    out_frames->sw_format = in_frames->sw_format;
    out_frames->width = inlink->w;
    out_frames->height = inlink->h;
    out_frames->pool = ff_rcdl_frame_pool(in_frames->sw_format, inlink->w, inlink->h);
    if (!out_frames->pool)
        return AVERROR(EINVAL);
    return av_hwframe_ctx_init(outl->hw_frames_ctx);
}

static int drawbox_rcdl_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *avctx = inlink->dst;
    DrawboxRcdlContext *s = avctx->priv;
    AVFilterLink *outlink = avctx->outputs[0];
    const AVFrameSideData *sd;
    const AVDetectionBBoxHeader *header;
    AVFrame *frame = in;
    char err[512] = "";
    int n = 0, ret;

    if (in->format == AV_PIX_FMT_DRM_PRIME) {
        // Every DRM_PRIME frame out comes from this filter's pool, boxes or none.
        frame = ff_get_video_buffer(outlink, outlink->w, outlink->h);
        if (!frame) {
            av_frame_free(&in);
            return AVERROR(ENOMEM);
        }
        ret = av_frame_copy_props(frame, in);
        if (ret >= 0)
            ret = ff_rcdl_convert(frame, in, 0, 0, 0, NULL, err, sizeof(err));
        av_frame_free(&in);
        if (ret < 0) {
            av_log(avctx, AV_LOG_ERROR, "%s\n", err);
            av_frame_free(&frame);
            return ret;
        }
    } else if (av_frame_get_side_data(in, AV_FRAME_DATA_DETECTION_BBOXES)) {
        ret = ff_inlink_make_frame_writable(inlink, &frame);
        if (ret < 0) {
            av_frame_free(&frame);
            return ret;
        }
    }
    // (the boxes of the frame going out: `in` may be gone, its side data copied with it)
    sd = av_frame_get_side_data(frame, AV_FRAME_DATA_DETECTION_BBOXES);
    if (!sd)
        return ff_filter_frame(outlink, frame);

    header = (const AVDetectionBBoxHeader *)sd->data;
    if (header->nb_bboxes > (unsigned)s->room) {
        int *grown = av_realloc_array(s->xywh, header->nb_bboxes, 4 * sizeof(int));
        if (!grown) {
            av_frame_free(&frame);
            return AVERROR(ENOMEM);
        }
        s->xywh = grown;
        s->room = header->nb_bboxes;
    }
    for (unsigned i = 0; i < header->nb_bboxes; i++) {
        const AVDetectionBBox *b = av_get_detection_bbox(header, i);
        int *r = s->xywh + 4 * n++;
        r[0] = b->x;
        r[1] = b->y;
        r[2] = b->w;
        r[3] = b->h;
    }
    ret = ff_rcdl_draw_rects(frame, s->xywh, n,
                             (uint32_t)s->rgba[0] | ((uint32_t)s->rgba[1] << 8) | ((uint32_t)s->rgba[2] << 16) |
                                 ((uint32_t)s->rgba[3] << 24),
                             s->thickness, err, sizeof(err));
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "%s\n", err);
        av_frame_free(&frame);
        return ret;
    }
    return ff_filter_frame(outlink, frame);
}

static av_cold void drawbox_rcdl_uninit(AVFilterContext *avctx)
{
    DrawboxRcdlContext *s = avctx->priv;
    av_freep(&s->xywh);
}

#define OFFSET(x) offsetof(DrawboxRcdlContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption drawbox_rcdl_options[] = {
    { "color", "the outlines' colour", OFFSET(rgba), AV_OPT_TYPE_COLOR, { .str = "lime" }, .flags = FLAGS },
    { "thickness", "the outlines' width in pixels", OFFSET(thickness), AV_OPT_TYPE_INT, { .i64 = 3 }, 1, 64, FLAGS },
    { NULL },
};

AVFILTER_DEFINE_CLASS(drawbox_rcdl);

static const AVFilterPad drawbox_rcdl_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &drawbox_rcdl_filter_frame,
    },
};

static const AVFilterPad drawbox_rcdl_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &drawbox_rcdl_config_output,
    },
};

const FFFilter ff_vf_drawbox_rcdl = {
    .p.name         = "drawbox_rcdl",
    .p.description  = NULL_IF_CONFIG_SMALL("Outline the detected boxes, DRM_PRIME frames included, through RCDL"),
    .p.priv_class   = &drawbox_rcdl_class,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
    .priv_size      = sizeof(DrawboxRcdlContext),
    .uninit         = drawbox_rcdl_uninit,
    FILTER_INPUTS(drawbox_rcdl_inputs),
    FILTER_OUTPUTS(drawbox_rcdl_outputs),
    FILTER_PIXFMTS_ARRAY(drawbox_rcdl_formats),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

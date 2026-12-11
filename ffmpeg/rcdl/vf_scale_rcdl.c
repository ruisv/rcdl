/*
 * scale_rcdl: DRM_PRIME frames scaled and converted by the board's RGA
 * (Rockchip RK3588 and relatives), through RCDL. The rkmpp decoder's frames go
 * in as they are; the output frames are dma-bufs of RCDL's that the rkmpp
 * encoder, the dnn_detect filter (dnn_backend=rcdl) and hwdownload take.
 *
 *   scale_rcdl=w=1280:h=-2[:format=nv12|rgb24|bgr24|...][:letterbox=1:pad=114]
 *
 * Where RGA cannot do the job (a scale out of its range, a colour space it has
 * no mode for), the CPU does it, as RCDL does everywhere: `backend=rga` makes
 * that an error instead.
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

#include "libavutil/hwcontext.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "filters.h"
#include "rcdl_glue.h"
#include "scale_eval.h"
#include "video.h"

typedef struct ScaleRcdlContext {
    const AVClass *class;
    char *w_expr, *h_expr;
    enum AVPixelFormat format;  // the output frames' layout (NONE: the input's)
    int letterbox, pad, backend;
    int cpu_frames;             // (frames RGA could not take)
} ScaleRcdlContext;

static int scale_rcdl_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    ScaleRcdlContext *s = avctx->priv;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink), *outl = ff_filter_link(outlink);
    AVHWFramesContext *in_frames, *out_frames;
    int w, h, err;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "scale_rcdl takes DRM_PRIME frames (the rkmpp decoder's): "
                                    "for software frames use scale\n");
        return AVERROR(EINVAL);
    }
    in_frames = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    err = ff_scale_eval_dimensions(s, s->w_expr, s->h_expr, inlink, outlink, &w, &h);
    if (err < 0)
        return err;
    err = ff_scale_adjust_dimensions(inlink, &w, &h, SCALE_FORCE_OAR_DISABLE, 2, 1.f);
    if (err < 0)
        return err;
    outlink->w = w;
    outlink->h = h;
    if (inlink->sample_aspect_ratio.num && !s->letterbox)
        outlink->sample_aspect_ratio = av_mul_q((AVRational){ h * inlink->w, w * inlink->h },
                                                inlink->sample_aspect_ratio);
    else
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);
    out_frames = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_frames->format = AV_PIX_FMT_DRM_PRIME;
    out_frames->sw_format = s->format != AV_PIX_FMT_NONE ? s->format : in_frames->sw_format;
    out_frames->width = w;
    out_frames->height = h;
    out_frames->pool = ff_rcdl_frame_pool(out_frames->sw_format, w, h);
    if (!out_frames->pool) {
        av_log(avctx, AV_LOG_ERROR, "RCDL cannot make %s frames\n", av_get_pix_fmt_name(out_frames->sw_format));
        return AVERROR(EINVAL);
    }
    err = av_hwframe_ctx_init(outl->hw_frames_ctx);
    if (err < 0)
        return err;
    av_log(avctx, AV_LOG_VERBOSE, "%dx%d %s -> %dx%d %s%s\n", inlink->w, inlink->h,
           av_get_pix_fmt_name(in_frames->sw_format), w, h, av_get_pix_fmt_name(out_frames->sw_format),
           s->letterbox ? ", letterboxed" : "");
    return 0;
}

static int scale_rcdl_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *avctx = inlink->dst;
    ScaleRcdlContext *s = avctx->priv;
    AVFilterLink *outlink = avctx->outputs[0];
    char err[512] = "";
    int ran = RCDL_RAN_RGA, ret;
    AVFrame *out = ff_get_video_buffer(outlink, outlink->w, outlink->h);

    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }
    ret = av_frame_copy_props(out, in);
    if (ret >= 0)
        ret = ff_rcdl_convert(out, in, s->letterbox, s->pad, s->backend, &ran, err, sizeof(err));
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "%s\n", err);
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
    }
    if (ran == RCDL_RAN_CPU && !s->cpu_frames++)
        av_log(avctx, AV_LOG_VERBOSE, "RGA cannot take these frames: the CPU converts them\n");
    if (out->width != in->width || out->height != in->height)
        av_frame_side_data_remove_by_props(&out->side_data, &out->nb_side_data, AV_SIDE_DATA_PROP_SIZE_DEPENDENT);
    {
        // (RGB out of YUV: full range, and no YUV matrix any more)
        const AVPixFmtDescriptor *od =
            av_pix_fmt_desc_get(((AVHWFramesContext *)out->hw_frames_ctx->data)->sw_format);
        if (od && (od->flags & AV_PIX_FMT_FLAG_RGB)) {
            out->color_range = AVCOL_RANGE_JPEG;
            out->colorspace = AVCOL_SPC_RGB;
        }
    }
    av_frame_free(&in);
    return ff_filter_frame(outlink, out);
}

#define OFFSET(x) offsetof(ScaleRcdlContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption scale_rcdl_options[] = {
    { "w", "output width", OFFSET(w_expr), AV_OPT_TYPE_STRING, { .str = "iw" }, .flags = FLAGS },
    { "h", "output height", OFFSET(h_expr), AV_OPT_TYPE_STRING, { .str = "ih" }, .flags = FLAGS },
    { "format", "output frames' pixel layout (default: the input's)", OFFSET(format), AV_OPT_TYPE_PIXEL_FMT,
      { .i64 = AV_PIX_FMT_NONE }, -1, INT_MAX, FLAGS },
    { "letterbox", "keep the aspect ratio, padding the rest", OFFSET(letterbox), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1, FLAGS },
    { "pad", "the padding's grey level", OFFSET(pad), AV_OPT_TYPE_INT, { .i64 = 114 }, 0, 255, FLAGS },
    { "backend", "who scales", OFFSET(backend), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 2, FLAGS, .unit = "backend" },
        { "auto", "RGA, the CPU where RGA cannot", 0, AV_OPT_TYPE_CONST, { .i64 = 0 }, 0, 0, FLAGS, .unit = "backend" },
        { "rga",  "RGA only (an error where it cannot)", 0, AV_OPT_TYPE_CONST, { .i64 = 1 }, 0, 0, FLAGS, .unit = "backend" },
        { "cpu",  "the CPU", 0, AV_OPT_TYPE_CONST, { .i64 = 2 }, 0, 0, FLAGS, .unit = "backend" },
    { NULL },
};

AVFILTER_DEFINE_CLASS(scale_rcdl);

static const AVFilterPad scale_rcdl_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &scale_rcdl_filter_frame,
    },
};

static const AVFilterPad scale_rcdl_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &scale_rcdl_config_output,
    },
};

const FFFilter ff_vf_scale_rcdl = {
    .p.name         = "scale_rcdl",
    .p.description  = NULL_IF_CONFIG_SMALL("Scale and convert DRM_PRIME frames by RGA, through RCDL"),
    .p.priv_class   = &scale_rcdl_class,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
    .priv_size      = sizeof(ScaleRcdlContext),
    FILTER_INPUTS(scale_rcdl_inputs),
    FILTER_OUTPUTS(scale_rcdl_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_DRM_PRIME),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

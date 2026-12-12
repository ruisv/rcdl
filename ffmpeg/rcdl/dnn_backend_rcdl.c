/*
 * DNN backend on RCDL: detection and classification models on the board's
 * NPU (RK3588 and relatives), for the dnn_detect and dnn_classify filters.
 *
 *   dnn_detect=dnn_backend=rcdl:model=yolo11n.rnpu:labels=coco.txt:confidence=0.4,
 *   dnn_classify=dnn_backend=rcdl:model=resnet18.rknn:labels=imagenet.txt:target=person
 *
 * Detection: RCDL runs the whole of it, the frame into the model's input by
 * RGA (a DRM_PRIME frame by its dma-buf, without a copy), the model on the NPU,
 * the head decoded and NMS. The boxes go back to the filter in the SSD layout
 * ([1, 1, N, 7]: image, label, score, x0, y0, x1, y1 in [0, 1]), which turns
 * them into the frame's detection side data.
 *
 * Classification: each box of the frame's detection side data (those labelled
 * `target`, when it is set) is cropped by RGA straight into the model's input,
 * stretched to its size, and its class probabilities go to the filter, which
 * adds the best class to the box. A box is clipped to the frame rather than
 * skipped when it touches the frame's edge.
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

#include "dnn_backend_common.h"
#include "libavutil/avstring.h"
#include "libavutil/detection_bbox.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "../rcdl_glue.h"

typedef struct RCDLModel {
    DNNModel model;
    DnnContext *ctx;
    RcdlDetector *det;
    RcdlClassifier *cls;
    Queue *task_queue;
    float *ssd;      // the boxes in the SSD layout
    int ssd_boxes;   // room for this many
    int64_t frames, cpu_frames;  // (frames or boxes run, and those RGA could not take)
} RCDLModel;

#define OFFSET(x) offsetof(RCDLOptions, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM
static const AVOption dnn_rcdl_options[] = {
    { "score", "the model's own score threshold (the filter's confidence applies after it)",
      OFFSET(score), AV_OPT_TYPE_FLOAT, { .dbl = 0.1 }, 0.0, 1.0, FLAGS },
    { "iou", "the NMS overlap threshold", OFFSET(iou), AV_OPT_TYPE_FLOAT, { .dbl = 0.45 }, 0.0, 1.0, FLAGS },
    { "npu_core", "the NPU core: -1 any, 0, 1 or 2", OFFSET(npu_core), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 2, FLAGS },
    { NULL }
};

static int get_input_rcdl(DNNModel *model, DNNData *input, const char *input_name)
{
    RCDLModel *m = (RCDLModel *)model;
    int w, h;

    if (m->cls)
        ff_rcdl_classifier_input(m->cls, &w, &h);
    else
        ff_rcdl_detector_input(m->det, &w, &h);
    input->dt = DNN_UINT8;
    input->order = DCO_RGB;
    input->layout = DL_NHWC;
    input->dims[0] = 1;
    input->dims[1] = h;
    input->dims[2] = w;
    input->dims[3] = 3;
    input->scale = 0;
    input->mean = 0;
    return 0;
}

static void dnn_free_model_rcdl(DNNModel **model)
{
    RCDLModel *m;

    if (!model || !*model)
        return;
    m = (RCDLModel *)*model;
    if (m->cpu_frames)
        av_log(m->ctx, AV_LOG_VERBOSE, "%"PRId64" of %"PRId64" %s went into the model's input by the CPU "
               "(RGA could not take them)\n", m->cpu_frames, m->frames, m->cls ? "boxes" : "frames");
    while (m->task_queue && ff_queue_size(m->task_queue) != 0) {
        TaskItem *item = ff_queue_pop_front(m->task_queue);
        av_frame_free(&item->in_frame);
        av_frame_free(&item->out_frame);
        av_freep(&item);
    }
    ff_queue_destroy(m->task_queue);
    ff_rcdl_detector_close(&m->det);
    ff_rcdl_classifier_close(&m->cls);
    av_freep(&m->ssd);
    av_freep(model);
}

static DNNModel *dnn_load_model_rcdl(DnnContext *ctx, DNNFunctionType func_type, AVFilterContext *filter_ctx)
{
    RCDLModel *m;
    char err[512] = "";

    if (func_type != DFT_ANALYTICS_DETECT && func_type != DFT_ANALYTICS_CLASSIFY) {
        av_log(ctx, AV_LOG_ERROR, "the rcdl backend runs detection and classification models "
               "(the dnn_detect and dnn_classify filters)\n");
        return NULL;
    }
    m = av_mallocz(sizeof(*m));
    if (!m)
        return NULL;
    m->ctx = ctx;
    if (func_type == DFT_ANALYTICS_CLASSIFY)
        m->cls = ff_rcdl_classifier_open(ctx->model_filename, ctx->rcdl_option.npu_core, err, sizeof(err));
    else
        m->det = ff_rcdl_detector_open(ctx->model_filename, ctx->rcdl_option.score, ctx->rcdl_option.iou,
                                       ctx->rcdl_option.npu_core, err, sizeof(err));
    if (!m->det && !m->cls) {
        av_log(ctx, AV_LOG_ERROR, "%s: %s\n", ctx->model_filename, err);
        av_free(m);
        return NULL;
    }
    m->task_queue = ff_queue_create();
    if (!m->task_queue) {
        DNNModel *model = &m->model;
        dnn_free_model_rcdl(&model);
        return NULL;
    }
    m->model.get_input = &get_input_rcdl;
    m->model.filter_ctx = filter_ctx;
    m->model.func_type = func_type;
    return &m->model;
}

/* Every box of the frame (those labelled `target`, when it is set) through the classifier. */
static int classify_boxes(RCDLModel *m, const DNNModel *model, AVFrame *frame, const char *target)
{
    AVFrameSideData *sd = av_frame_get_side_data(frame, AV_FRAME_DATA_DETECTION_BBOXES);
    AVDetectionBBoxHeader *header;
    char err[512] = "";

    if (!sd || !sd->size)
        return 0;
    header = (AVDetectionBBoxHeader *)sd->data;
    for (uint32_t i = 0; i < header->nb_bboxes; i++) {
        AVDetectionBBox *bbox = av_get_detection_bbox(header, i);
        const float *probs = NULL;
        DNNData out = { 0 };
        int n = 0, ran = RCDL_RAN_RGA, ret;

        if (target && av_strncasecmp(bbox->detect_label, target, sizeof(bbox->detect_label)) != 0)
            continue;
        if (bbox->classify_count >= AV_NUM_DETECTION_BBOX_CLASSIFY)
            continue;
        ret = ff_rcdl_classifier_run(m->cls, frame, bbox->x, bbox->y, bbox->w, bbox->h, &probs, &n, &ran,
                                     err, sizeof(err));
        if (ret < 0) {
            av_log(m->ctx, AV_LOG_ERROR, "%s\n", err);
            return ret;
        }
        if (n == 0)
            continue;  // (nothing of the box inside the frame)
        m->frames++;
        if (ran == RCDL_RAN_CPU && !m->cpu_frames++)
            av_log(m->ctx, AV_LOG_VERBOSE, "RGA could not take box %u of a frame: the CPU put it into the model's input\n", i);
        out.data = (void *)probs;
        out.dims[0] = 1;
        out.dims[1] = 1;
        out.dims[2] = 1;
        out.dims[3] = n;
        out.dt = DNN_FLOAT;
        out.layout = DL_NONE;
        ret = model->classify_post_proc(frame, &out, i, model->filter_ctx);
        if (ret < 0)
            return ret;
    }
    return 0;
}

static int dnn_execute_model_rcdl(const DNNModel *model, DNNExecBaseParams *exec_params)
{
    RCDLModel *m = (RCDLModel *)model;
    DnnContext *ctx = m->ctx;
    const RcdlBox *boxes = NULL;
    char err[512] = "";
    TaskItem *task;
    DNNData out = { 0 };
    int n = 0, ran = RCDL_RAN_RGA, ret;

    ret = ff_check_exec_params(ctx, DNN_RCDL, model->func_type, exec_params);
    if (ret != 0)
        return ret;
    task = av_malloc(sizeof(*task));
    if (!task)
        return AVERROR(ENOMEM);
    // (one frame, run at once: the NPU is fast enough to keep a decoder's pace, and RCDL's
    // pipelines are where frames overlap)
    ret = ff_dnn_fill_task(task, exec_params, m, 0, 1);
    if (ret != 0) {
        av_freep(&task);
        return ret;
    }
    task->inference_todo = 1;
    task->inference_done = 0;
    ret = ff_queue_push_back(m->task_queue, task);
    if (ret < 0) {
        av_freep(&task);
        return ret;
    }

    if (m->cls) {
        if (!model->classify_post_proc) {
            av_log(ctx, AV_LOG_ERROR, "the classify filter gives no post-processing\n");
            return AVERROR(EINVAL);
        }
        ret = classify_boxes(m, model, task->in_frame, ((DNNExecClassificationParams *)exec_params)->target);
        if (ret < 0)
            return ret;
        task->inference_done++;
        return 0;
    }
    ret = ff_rcdl_detector_run(m->det, task->in_frame, &boxes, &n, &ran, err, sizeof(err));
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "%s\n", err);
        return ret;
    }
    m->frames++;
    if (ran == RCDL_RAN_CPU && !m->cpu_frames++)
        av_log(ctx, AV_LOG_VERBOSE, "RGA could not take frame %"PRId64": the CPU put it into the model's input\n",
               m->frames - 1);
    if (n > m->ssd_boxes) {
        float *grown = av_realloc_array(m->ssd, n, 7 * sizeof(float));
        if (!grown)
            return AVERROR(ENOMEM);
        m->ssd = grown;
        m->ssd_boxes = n;
    }
    for (int i = 0; i < n; i++) {
        float *d = m->ssd + 7 * i;
        const float w = task->in_frame->width, h = task->in_frame->height;
        d[0] = 0;
        d[1] = boxes[i].label;
        d[2] = boxes[i].score;
        d[3] = boxes[i].x1 / w;
        d[4] = boxes[i].y1 / h;
        d[5] = boxes[i].x2 / w;
        d[6] = boxes[i].y2 / h;
    }
    if (n > 0 && model->detect_post_proc) {
        out.data = m->ssd;
        out.dims[0] = 1;
        out.dims[1] = 1;
        out.dims[2] = n;
        out.dims[3] = 7;
        out.dt = DNN_FLOAT;
        out.layout = DL_NONE;
        ret = model->detect_post_proc(task->in_frame, &out, 1, model->filter_ctx);
        if (ret < 0)
            return ret;
    }
    task->inference_done++;
    return 0;
}

static DNNAsyncStatusType dnn_get_result_rcdl(const DNNModel *model, AVFrame **in, AVFrame **out)
{
    RCDLModel *m = (RCDLModel *)model;
    return ff_dnn_get_result_common(m->task_queue, in, out);
}

static int dnn_flush_rcdl(const DNNModel *model)
{
    return 0;  // (nothing waits: every frame ran in execute_model)
}

const DNNModule ff_dnn_backend_rcdl = {
    .clazz          = DNN_DEFINE_CLASS(dnn_rcdl),
    .type           = DNN_RCDL,
    .load_model     = dnn_load_model_rcdl,
    .execute_model  = dnn_execute_model_rcdl,
    .get_result     = dnn_get_result_rcdl,
    .flush          = dnn_flush_rcdl,
    .free_model     = dnn_free_model_rcdl,
};

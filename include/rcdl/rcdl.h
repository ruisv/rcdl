#pragma once

// Umbrella header for RCDL.
//
// Layers (see docs/CPP_API.md for the full map):
//   core/     Status · DmaBuf                    (Linux dma-heap / dma-buf)
//   backend/  Engine · output readers            (librknnrt -> rknn_*)
//   preproc/  Image · RGA letterbox / resize / cvtColor + CPU fallback (librga im2d) ·
//             fbank · iSTFT (speech front ends)
//   media/    VideoDecoder · VideoEncoder · Jpeg (librockchip_mpp)
//   tasks/    det · cls · pose · seg · obb · ocr · depth ... · VAD · wake word ·
//             ASR · voice commands · TTS · vocoder
//   tracks/   ByteTrack · ReID · path history · line and zone counting · overlay
//   pipeline/ sync / async detection · async video detection · tracking
//
// Not in here: llm/model.h and llm/sampler.h, the language models.

#include "rcdl/version.h"
#include "rcdl/core/status.h"
#include "rcdl/core/dma_buf.h"
#include "rcdl/backend/engine.h"
#include "rcdl/backend/output_reader.h"
#include "rcdl/preproc/geometry.h"
#include "rcdl/preproc/image.h"
#include "rcdl/preproc/rga.h"
#include "rcdl/preproc/letterbox_cpu.h"
#include "rcdl/preproc/letterbox.h"
#include "rcdl/preproc/draw.h"
#include "rcdl/media/video_frame.h"
#include "rcdl/media/video_codec.h"
#include "rcdl/media/jpeg_codec.h"
#include "rcdl/media/media_io.h"
#include "rcdl/backend/custom_ops.h"
#include "rcdl/tasks/detection.h"
#include "rcdl/tasks/detr.h"
#include "rcdl/tasks/box_score.h"
#include "rcdl/tasks/classification.h"
#include "rcdl/tasks/embedding.h"
#include "rcdl/tasks/pose.h"
#include "rcdl/tasks/rtmo.h"
#include "rcdl/tasks/obb.h"
#include "rcdl/tasks/instance_seg.h"
#include "rcdl/tasks/segmentation.h"
#include "rcdl/tasks/depth.h"
#include "rcdl/tasks/stereo.h"
#include "rcdl/tasks/ocr.h"
#include "rcdl/tasks/face.h"
#include "rcdl/tasks/features.h"
#include "rcdl/tasks/optical_flow.h"
#include "rcdl/tasks/promptable_seg.h"
#include "rcdl/tasks/superres.h"
#include "rcdl/tasks/wholebody.h"
#include "rcdl/tasks/open_vocab.h"
#include "rcdl/tasks/panoptic_drive.h"
#include "rcdl/preproc/fbank.h"
#include "rcdl/preproc/istft.h"
#include "rcdl/tasks/vad.h"
#include "rcdl/tasks/kws.h"
#include "rcdl/tasks/asr.h"
#include "rcdl/tasks/command.h"
#include "rcdl/tasks/vocoder.h"
#include "rcdl/tasks/tts.h"
#include "rcdl/tasks/kokoro.h"
#include "rcdl/tasks/audio_tag.h"
#include "rcdl/tasks/speaker.h"
#include "rcdl/tasks/video_tracker.h"
#include "rcdl/tracks/byte_tracker.h"
#include "rcdl/tracks/reid.h"
#include "rcdl/tracks/track_history.h"
#include "rcdl/tracks/counting.h"
#include "rcdl/tracks/overlay.h"
#include "rcdl/backend/engine_pool.h"
#include "rcdl/pipeline/detection_pipeline.h"
#include "rcdl/pipeline/async_detection_pipeline.h"
#include "rcdl/pipeline/async_video_detection_pipeline.h"
#include "rcdl/pipeline/tracking_pipeline.h"

#!/usr/bin/env bash
# Populate models/ with the .rknn files the examples, tests and benchmarks use.
#
# Published builds come from Hugging Face (the `hf` rows below) and are checked
# against the SHA-256 recorded here. HF_ENDPOINT points the download at a mirror.
# The rest are not published, and model_zoo/README.md says why for each. They
# come from a conversion host (RCDL_CONVERT_HOST + RCDL_CONVERT_MODELS) or an
# rknn_model_zoo checkout (RCDL_SRC_ZOO), configured in scripts/local.env
# (gitignored; see local.env.example). A published file the download cannot
# reach also falls back to the conversion host when one is configured. Anything
# left unavailable is reported as MISSING rather than silently skipped.
#
#   scripts/fetch_models.sh                       # stage everything available
#   scripts/fetch_models.sh yolov8n_rk3588.rknn   # only the files named
#   scripts/fetch_models.sh --list                # show the registry
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
[ -f "${PROJ}/scripts/local.env" ] && source "${PROJ}/scripts/local.env"
DEST="${RCDL_MODELS:-${PROJ}/models}"   # the same override the tests and examples honour
mkdir -p "${DEST}"

# name | source kind | where | sha256 (hf rows)
#   hf      : ${HF_ENDPOINT:-https://huggingface.co}/<repo>/resolve/main/<name>
#             (model_zoo/publish_hf.py uploads exactly these rows)
#   zoo     : ${RCDL_SRC_ZOO}/<path>          (rknn_model_zoo checkout; run its
#                                              download_model.sh first)
#   convert : ${RCDL_CONVERT_HOST}:${RCDL_CONVERT_MODELS}/<path>
# Each model's INPUT ORDER (rgb/bgr) and head family are recorded here so the
# examples and tests do not have to guess; see docs/MODELS.md for the table.
REGISTRY=(
  "yolov8n_rk3588.rknn|hf|ruisv/rcdl-yolo|ab1ce6a515812e072e4c486e25fa4277285a78c0eae98b3555b79e92ce530d7e"
  "yolo11n_rk3588.rknn|hf|ruisv/rcdl-yolo|2c85742eb4970c7b41ca43d5b0014d847b89540ff768a1f537deb738e1d11031"
  # YOLO26n: NMS-free head, and — the part that matters to the decoder — NO DFL,
  # so the box branch is 4 channels instead of 64 and postprocessing is half the
  # cost. Exported from the one2one branch (see docs/MODELS.md).
  "yolo26n_rk3588.rknn|hf|ruisv/rcdl-yolo|025d7827b1fe95d9125debc21ababb05d667562a1eecfb5d4dc3567886e3ae1b"
  "yolo26n-seg_rk3588.rknn|hf|ruisv/rcdl-yolo|1567e547f9522347192b3f63b94bdd690da5903181af081677859c2a9b7f83e0"
  # Pose needs the DECODER told which generation it is: YOLO26 dropped the
  # doubling in the keypoint offset (kpt_decode="cell_relative_whole").
  "yolo26n-pose_rk3588.rknn|hf|ruisv/rcdl-yolo|07259facc63d9a50b187ede0b2ed3a8588260def503fdc013e9731a7c2db74dc"
  # OBB: YOLO26 regresses the angle in RADIANS, so decode with angle_bias=0 and
  # angle_scale=1 (the v8 default is (sigmoid-0.25)*pi). Classification: the
  # softmax is IN the graph, so pass apply_softmax=False.
  "yolo26n-obb_rk3588.rknn|hf|ruisv/rcdl-yolo|020673a13a5ff7865cc643096ea9a7b49f1bc8ff9b778ea7c7db199fe181dcd2"
  "yolo26n-cls_rk3588.rknn|hf|ruisv/rcdl-yolo|371709695f2f1dd6fccf0261054ca7c29a6a5977f8a4c869b2fde9f1fb89bc85"
  "yolov8n-pose_rk3588.rknn|hf|ruisv/rcdl-yolo|fbc986f3762b9a62961aec95a7672534fb70aeca3edfce19140f16e5e7e267d7"
  "yolov8n-seg_rk3588.rknn|hf|ruisv/rcdl-yolo|56f08877116bc9b6446cb0e11545d9b9a4e9d6c1dbc49a026ed2eeea232ba243"
  "yolov8n-obb_rk3588.rknn|hf|ruisv/rcdl-yolo|9a39bbc383dbd798b84248a51ca608c9817d9444092ad0fd91cd09e4dbab6a52"
  "ppocrv4_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|339fa8840518b89f67b584b6de27c4d2983e6034b4b00d4ff67ec546a70d5dbc"
  "ppocrv4_rec_rk3588.rknn|hf|ruisv/rcdl-ppocr|842323890dcd1bb871b2b66a0e8ade617cc58832430b6fe0fbfc45dbf82532f5"
  # Text-line direction (0/180). BGR in, 48x192, softmax in the graph. It goes
  # between the detector and the recogniser: a CTC model fed an upside-down line
  # reads out confident nonsense rather than failing. See docs/MODELS.md.
  "ppocr_cls_rk3588.rknn|hf|ruisv/rcdl-ppocr|77f7cc59cd9705996a5d3012f320097255f22110627d6aa898df20966fd9c741"
  # PP-OCRv5 mobile detection. Measures identical to the v4 detector on the
  # sample page (same boxes, same text); kept as the newer alternative and
  # pinned by a parity test.
  "ppocrv5_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|96ca53204f6e5d1b991d9783861fee4276fb3df2d1e5ec14c7077a04b5cb6637"
  # PP-OCRv5 server recognition, exported to emit LOGITS: the 18385-way softmax
  # is the one op that does not survive this runtime's f16 path (it comes back
  # summing to 0.64-1.00 per step with no peak, where the simulator peaks at
  # 1.000), and CTC only needs the argmax. Decode with apply_softmax=True and
  # feed it RAW 0..255 — input_scale=1, input_shift=0. Reads the sample page at
  # mean 0.928 against the v4 build's 0.661. See docs/MODELS.md.
  "ppocrv5_server_rec_logits_rk3588.rknn|hf|ruisv/rcdl-ppocr|d8c20d0a810dbbc2bcb3607ff632bb37ab289bb025ed0117105d71a0cf6c3791"
  "ppseg_rk3588.rknn|convert|ppseg_rk3588.rknn"
  "retinaface_rk3588.rknn|convert|retinaface_rk3588.rknn"
  "resnet18_rk3588.rknn|convert|resnet18_rk3588.rknn"
  # Monocular depth. The 308x308 build is the one the tests use: it is 2.9x
  # faster than the native 518x518 build AND closer to the fp32 reference
  # (see docs/MODELS.md). The 518 build is kept for the native-resolution case.
  "depth_anything_v2_vits_308_rk3588.rknn|hf|ruisv/rcdl-depth-anything-v2-small|57827e44f48fbfd7bffea4dad86320888397cf9e4a5ebb9b322df56598bc0f65"
  "depth_anything_v2_vits_rk3588.rknn|hf|ruisv/rcdl-depth-anything-v2-small|6a9609d8eaed735efb1a39c820fc7009c469eac831d6eb80aa2bd98f4f2aef55"
  # Person ReID appearance vectors — what ImageEmbedder/EmbeddingBank and the
  # ReID side of ByteTrack consume. 512-d, crops squashed to 128x256 (NOT
  # letterboxed); see docs/MODELS.md.
  "osnet_x0_25_msmt17_rk3588.rknn|convert|osnet_x0_25_msmt17_rk3588.rknn"
  # XFeat sparse features, 640x480. Its input is NOT image bytes: the graph
  # starts after the reference's InstanceNorm, so open the Engine with
  # float_inputs=[0] (FeatureExtractor refuses otherwise). int8 measured
  # equivalent to the float ONNX on a known-warp match test; see docs/MODELS.md.
  "xfeat_640x480_i8_rk3588.rknn|hf|ruisv/rcdl-xfeat|f8fd597764f88df158f35f57b5cc7ad3bdc5a288a32388f9aa47360e0025b884"
  # x4 super-resolution, 128x128 tile. The fp16 build is the default: it
  # reproduces the float model to 63 dB where int8 manages 31 and over-sharpens.
  # int8 is ~1.6x faster and stays for when that trade is worth it.
  # Both take 0..255 (bytes for int8, FLOATS still in 0..255 for fp16) — the
  # /255 is inside the model. See docs/MODELS.md.
  "realesr_general_x4v3_128_fp16_rk3588.rknn|hf|ruisv/rcdl-superres|c722ca1019031fb1c5155204f4b666d49116869a4397951cfa7ba0e9c381330e"
  "realesr_general_x4v3_128_i8_rk3588.rknn|hf|ruisv/rcdl-superres|842f0a1b9fcec63f16167eb587ad44acc189488454e252156eed8d53d96e5caa"
  # Dense optical flow, 512x384, two frames in. Built with its GridSample nodes
  # declared as a CUSTOM OPERATOR (`cstGridSample`) — librknnrt 2.3.2 implements
  # that op nowhere, and a build without the declaration segfaults inside
  # rknn_init. RCDL registers the CPU kernel itself (backend/custom_ops.h).
  "neuflow_v2_512x384_fp16_rk3588.rknn|convert|neuflow_v2_512x384_fp16_rk3588.rknn"
  # Promptable segmentation (EdgeSAM): encode once at 1024x1024, then one
  # decoder pass per prompt. BOTH are float on measurement — the int8 encoder
  # keeps large shapes and loses small ones entirely, so it stays recipe-only
  # rather than shipping as a trap. See docs/MODELS.md.
  "edge_sam_3x_encoder_fp16_rk3588.rknn|convert|edge_sam_3x_encoder_fp16_rk3588.rknn"
  "edge_sam_3x_decoder_fp16_rk3588.rknn|convert|edge_sam_3x_decoder_fp16_rk3588.rknn"
  # Whole-body pose (RTMW): 133 keypoints for ONE person's box, top-down, so a
  # detector runs first and this runs once per person. Float on measurement —
  # the int8 build keeps easy crops and drops 111 of 133 joints on a hard one.
  # Input is float32 in 0..255 (ImageNet mean/std folded in); the head is SimCC,
  # two bins per input pixel. See docs/MODELS.md.
  "rtmw_s_133_256x192_fp16_rk3588.rknn|convert|rtmw_s_133_256x192_fp16_rk3588.rknn"
  # Open-vocabulary detection (YOLOE-11s). The vocabulary is a CONVERSION-time
  # parameter: the CLIP text encoder runs on the convert host and its output is
  # folded into the classification conv, so what lands here is an ordinary
  # 9-output LTRB head with one class channel per word — decoded by the same
  # code as every other YOLO. The `.labels.txt` beside each model is the only
  # runtime state (rcdl::LabelMap); load them together.
  "yoloe_11s_coco80_rk3588.rknn|convert|yoloe_11s_coco80_rk3588.rknn"
  "yoloe_11s_coco80_rk3588.labels.txt|convert|yoloe_11s_coco80_rk3588.labels.txt"
  # The same checkpoint with six words COCO has no class for at all. This is the
  # build that shows the vocabulary is load-bearing rather than decorative.
  "yoloe_11s_streetwear_rk3588.rknn|convert|yoloe_11s_streetwear_rk3588.rknn"
  "yoloe_11s_streetwear_rk3588.labels.txt|convert|yoloe_11s_streetwear_rk3588.labels.txt"
  # Panoptic driving (YOLOP): one inference, three heads — an anchor-BASED
  # detector plus drivable-area and lane-line masks. "_cut" because the
  # published export bakes the anchor decode into the graph with ScatterND;
  # that compiles cleanly into a tensor whose objectness and class columns are
  # never written. int8 is the build the tests and benchmarks use, because the
  # fp16 one takes float32 input and so cannot be letterboxed straight into the
  # NPU tensor. The trade it makes: every box and 0.905 drivable IoU kept, but a
  # third of the LANE mask lost (IoU 0.610 against fp16's 0.969). Take fp16 when
  # lane geometry is the point and a CPU input pass is affordable. See
  # docs/MODELS.md.
  "yolop_cut_640_fp16_rk3588.rknn|convert|yolop_cut_640_fp16_rk3588.rknn"
  "yolop_cut_640_i8_rk3588.rknn|convert|yolop_cut_640_i8_rk3588.rknn"
  # Face recognition (ArcFace R50). FLOAT for a DATA reason rather than an
  # accuracy one: int8 would need a calibration set of ALIGNED 112x112 crops —
  # calibrating this network on centre crops gives a different model whose
  # published accuracy does not apply — and this repo carries four faces, all
  # different people. fp16 needs no calibration set and reproduces the fp32 ONNX
  # to cosine 1.00000 on an identical crop. Input is float32 still in 0..255.
  "arcface_r50_112_fp16_rk3588.rknn|convert|arcface_r50_112_fp16_rk3588.rknn"
  # Open-vocabulary INSTANCE SEGMENTATION, from the same YOLOE checkpoint as the
  # detector above with the mask branch exported too: 13 outputs, which is the
  # yolov8n-seg layout, so InstanceSegmenter reads it with no changes at all.
  "yoloe_11s_coco80_seg_rk3588.rknn|convert|yoloe_11s_coco80_seg_rk3588.rknn"
  "yoloe_11s_coco80_seg_rk3588.labels.txt|convert|yoloe_11s_coco80_seg_rk3588.labels.txt"
  # YOLO semantic segmentation, the same 19 Cityscapes classes PP-LiteSeg has —
  # which is what makes the two checkable against each other. Exported as LOGITS
  # at [1,19,80,80]: ultralytics' ONNX export bakes the argmax in and returns a
  # [1,H,W] map, which cannot be scored and would need its own decode path.
  # Calibrated on dashcam frames rather than COCO — see docs/MODELS.md.
  "yolo26n_sem_640_i8_rk3588.rknn|convert|yolo26n_sem_640_i8_rk3588.rknn"
  "yolo26n_sem_640_fp16_rk3588.rknn|convert|yolo26n_sem_640_fp16_rk3588.rknn"
  # PP-OCRv6 medium recognition, 18710 classes, same logits export as v5 — the
  # softmax is out of the graph and applied on the CPU (apply_softmax=True, raw
  # 0..255 in). The most confident of the three recognisers here (0.930 on the
  # sample page against v5's 0.928 and v4's 0.661), and it agrees with v5 on the
  # one character v4 reads differently. Needs data/ppocr_keys_v6_18710.txt.
  "ppocrv6_medium_rec_logits_rk3588.rknn|hf|ruisv/rcdl-ppocr|c0388378c2979b605d1be7df7e0259f687edd18b22850517e99715eb143910e8"
  # PP-OCRv6 medium detection, 480x480. Converted from the ONNX PaddleOCR
  # PUBLISHES for v6, not from its Paddle inference model: paddle2onnx aborts on
  # the v6 PIR export, and going through it is unnecessary because upstream ships
  # ONNX (fix the dynamic shapes with onnxslim and that is the whole export).
  # Same int8 recipe and calibration set as the v4 and v5 detectors so the three
  # are comparable; decode it with PP-OCRv6's own DB thresholds (bin 0.2,
  # box 0.45, unclip 1.4) rather than the library defaults — see docs/MODELS.md.
  "ppocrv6_medium_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|e7d53a8e8deddcc8c829cd95f0fa139bb783824b1d25e004d5577781d7fda112"
  # SigLIP base/16 — the image half of an image-text pair. The TEXT tower runs on
  # the conversion host once per label set, exactly as YOLOE's does, so what
  # reaches the board is an ordinary image encoder and zero-shot classification
  # is a dot product against the table below. FLOAT: int8 destroys this network
  # (every label lands within noise of every other), which is what a ViT does
  # under PTQ. See docs/MODELS.md.
  "siglip_b16_224_fp16_rk3588.rknn|hf|ruisv/rcdl-siglip-b16|65440e89b95db838e124ebb10005519bd77b4c2ba7727f7e72ba9056ae67022a"
  "siglip_b16_224_text_coco80.npy|hf|ruisv/rcdl-siglip-b16|0cf7d3aeed35708dd0140f824ac6432ce51dd0a622daadd6eff787ed10bf48e8"
  "siglip_b16_224_labels.txt|hf|ruisv/rcdl-siglip-b16|bd17f1ee35d5f3c862a4894605855abbb9dda4b0621fdb0ac4c2c8c7bb7e730a"
  # --- speech: every graph is an fp16 build (int8 breaks these networks), and
  # every input is a computed tensor, so they all present as float32.
  # Silero VAD v6.2.3: one 32 ms chunk per call, LSTM state carried between
  # calls. The graph starts at the magnitude spectrum; the STFT runs on the CPU.
  "silero_vad_16k_fp16_rk3588.rknn|hf|ruisv/rcdl-silero-vad|72e0ec28a1e2f129cec0412331b072dce103a8e58d2c74ea950d9ba6932bd403"
  # Wake word (zipformer2 KWS, zh-en 3M): the streaming encoder, one 160 ms
  # chunk per call with 37 cache tensors fed back; the decoder + joiner are a
  # CPU table, and the token list is sherpa-onnx's.
  "kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn|convert|kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn"
  "kws_zipformer_zh_en_3m_decoder_joiner.npy|convert|kws_zipformer_zh_en_3m_decoder_joiner.npy"
  "kws_zipformer_zh_en_3m_tokens.txt|convert|kws_zipformer_zh_en_3m_tokens.txt"
  # Paraformer-large (zh) ASR: encoder, predictor and decoder as three graphs
  # with CIF on the CPU between the last two; up to 24 s per utterance. The
  # token list and am.mvn (the CMVN statistics) come from the same release.
  "paraformer_encoder_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|fa24193d3440021643fec49045286054bb1b90430f38de095a31bb74be738a87"
  "paraformer_predictor_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|eed1c2c99cbf70085875145cbb6242afb005e23eed2f3214a2f0d14302c5a9ef"
  "paraformer_decoder_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|a7a62c578a7f8468c830863e20ff7d23bb478a602474b59cad5372e3ae44e50e"
  "paraformer_tokens_8404.json|hf|ruisv/rcdl-paraformer|2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"
  "paraformer_am.mvn|hf|ruisv/rcdl-paraformer|29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"
  # SenseVoice-Small (zh / en / yue / ja / ko, with language, emotion and event
  # tags): an OPEN NPU BACKEND build (.rnpu, no .rknn), fp16, 166 LFR rows (about
  # 10 s), compiled from sherpa-onnx's export with --fix-input x_length=166.
  # tokens.txt is the export's; the am.mvn comes from its metadata
  # (scripts/sensevoice_mvn.py). FunASR Model License (attribution).
  "sensevoice_small_166_fp16.rnpu|convert|sensevoice/sensevoice_small_166_fp16.rnpu"
  # Moonshine v2 streaming small, English speech recognition (MIT): two OPEN
  # NPU BACKEND builds, fp16, from scripts/moonshine_export.py (transformers'
  # MoonshineStreaming, moonshine-ai/moonshine-streaming-small): the encoder
  # over a 10 s window (audio [1,160000] -> the decoder's cross-attention keys
  # and values) and one decoder step (128 tokens of cache); the tokens as a
  # JSON array. MoonshineAsr.
  "moonshine_s_enc_10s_fp16.rnpu|convert|moonshine/moonshine_s_enc_10s_fp16.rnpu"
  "moonshine_s_step_l128_fp16.rnpu|convert|moonshine/moonshine_s_step_l128_fp16.rnpu"
  "moonshine_s_tokens.json|convert|moonshine/moonshine_s_tokens.json"
  # Kokoro-82M v1.1-zh, Mandarin speech synthesis (Apache-2.0): five OPEN NPU
  # BACKEND builds, fp16, from scripts/kokoro_export.py (the text side for 128
  # symbols; pitch/energy and the decoder for 256 and 512 frames, --frames),
  # compiled with --plain-inputs --input-type f32 --sample each; its source
  # layer, token table and voices; the lexicons from scripts/kokoro_lexicon.py
  # (Mandarin: jieba's dictionary and pypinyin's readings, MIT; English, --en
  # --cmudict --context: misaki's US dictionaries, Apache-2.0, CMUdict,
  # BSD-2-Clause, and readings by context from ten public-domain books). KokoroTts.
  "kokoro_text_l128_fp16.rnpu|convert|kokoro/kokoro_text_l128_fp16.rnpu"
  "kokoro_f0n_t256_fp16.rnpu|convert|kokoro/kokoro_f0n_t256_fp16.rnpu"
  "kokoro_f0n_t512_fp16.rnpu|convert|kokoro/kokoro_f0n_t512_fp16.rnpu"
  "kokoro_dec_t256_fp16.rnpu|convert|kokoro/kokoro_dec_t256_fp16.rnpu"
  "kokoro_dec_t512_fp16.rnpu|convert|kokoro/kokoro_dec_t512_fp16.rnpu"
  "kokoro_source.npy|convert|kokoro/kokoro_source.npy"
  "kokoro_tokens.json|convert|kokoro/kokoro_tokens.json"
  "kokoro_lexicon_zh.txt|convert|kokoro/kokoro_lexicon_zh.txt"
  "kokoro_lexicon_en.txt|convert|kokoro/kokoro_lexicon_en.txt"
  "kokoro_voice_zf_001.npy|convert|kokoro/kokoro_voice_zf_001.npy"
  "kokoro_voice_zm_010.npy|convert|kokoro/kokoro_voice_zm_010.npy"
  "kokoro_voice_af_maple.npy|convert|kokoro/kokoro_voice_af_maple.npy"
  "sensevoice_tokens.txt|convert|sensevoice/sensevoice_tokens.txt"
  "sensevoice_am.mvn|convert|sensevoice/sensevoice_am.mvn"
  # CAM++ zh-en speaker embedding (3D-Speaker, Apache-2.0; sherpa-onnx's export):
  # an OPEN NPU BACKEND build, fp16, 300 frames (3 s) -> 192-d. SpeakerEmbedder.
  "campplus_zh_en_300_fp16.rnpu|convert|speaker/campplus_zh_en_300_fp16.rnpu"
  # MiniFASNet face liveness (Silent-Face-Anti-Spoofing, Apache-2.0): two OPEN NPU
  # BACKEND builds, fp16, 80x80 BGR -> 3 class probabilities (1: live). V2 sees
  # the face box widened 2.7x, V1SE 4.0x; FaceLiveness averages them.
  "minifasnet_v2_80_fp16.rnpu|convert|liveness/minifasnet_v2_80_fp16.rnpu"
  "minifasnet_v1se_80_fp16.rnpu|convert|liveness/minifasnet_v1se_80_fp16.rnpu"
  # Depth Anything V2 Metric Small (Apache-2.0, Small only): depth in METRES, an
  # OPEN NPU BACKEND build, fp16, 518. Indoor (Hypersim, up to 20 m) and outdoor
  # (Virtual KITTI, up to 80 m). DepthEstimator with normalize=False.
  "depth_anything_v2_metric_indoor_vits_518_fp16.rnpu|convert|depth/depth_anything_v2_metric_indoor_vits_518_fp16.rnpu"
  "depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu|convert|depth/depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu"
  # Lite Any Stereo V2 S (MIT, code and weights): a rectified pair -> the left
  # image's disparity. An OPEN NPU BACKEND build, fp16, two 640x384 RGB inputs,
  # from scripts/las2_export.py, compiled with --input-type u8,u8 --legal all.
  # StereoMatcher.
  "las2_s_640x384_fp16.rnpu|convert|stereo/las2_s_640x384_fp16.rnpu"
  # EdgeTAM (Apache-2.0, code and weights): video object tracking from a click
  # or a box. Five OPEN NPU BACKEND builds, fp16, from scripts/edgetam_export.py:
  # the frame encoder (1024x1024 RGB), the memory attention, the mask decoder
  # with 2 and with 3 prompt points, the memory encoder. VideoObjectTracker.
  "edgetam_enc_1024_fp16.rnpu|convert|edgetam/edgetam_enc_1024_fp16.rnpu"
  "edgetam_memattn_1024_fp16.rnpu|convert|edgetam/edgetam_memattn_1024_fp16.rnpu"
  "edgetam_dec_p2_fp16.rnpu|convert|edgetam/edgetam_dec_p2_fp16.rnpu"
  "edgetam_dec_p3_fp16.rnpu|convert|edgetam/edgetam_dec_p3_fp16.rnpu"
  "edgetam_memenc_1024_fp16.rnpu|convert|edgetam/edgetam_memenc_1024_fp16.rnpu"
  # EfficientAT mn10_as audio tagging (MIT; AudioSet's 527 classes): an OPEN NPU
  # BACKEND build, fp16, [1,1,128,1000] log-mel (10 s at 32 kHz) -> sigmoid
  # probabilities. The labels are AudioSet's class_labels_indices.csv
  # (the ontology is CC BY-SA 4.0). AudioTagger.
  "efficientat_mn10_as_1000_fp16.rnpu|convert|audio_tag/efficientat_mn10_as_1000_fp16.rnpu"
  "audioset_labels.csv|convert|audio_tag/audioset_labels.csv"
  # RF-DETR Nano detection (Apache-2.0, Roboflow; COCO's 91 category ids):
  # an OPEN NPU BACKEND build, fp16, 384x384 u8 rgb stretched (no letterbox),
  # ImageNet mean / std in the build -> boxes [1,300,4] (cx, cy, w, h in 0..1)
  # + logits [1,300,91]. Exported with the rfdetr package's
  # RFDETRNano().export(opset_version=17). DetrDetector.
  "rfdetr_nano_384_fp16.rnpu|convert|detr/rfdetr_nano_384_fp16.rnpu"
  # D-FINE Nano detection (Apache-2.0; COCO's 80 classes as contiguous indices):
  # an OPEN NPU BACKEND build, fp16, 640x640 u8 rgb stretched, x / 255 in the
  # build -> boxes [1,300,4] (cx, cy, w, h in 0..1) + logits [1,300,80].
  # Exported from transformers' DFineForObjectDetection
  # (ustc-community/dfine-nano-coco), opset 17, (pred_boxes, logits).
  # DetrDetector with coco_category_ids=False.
  "dfine_n_640_fp16.rnpu|convert|detr/dfine_n_640_fp16.rnpu"
  # RF-DETR-Seg Nano instance segmentation (Apache-2.0, Roboflow): an OPEN NPU
  # BACKEND build, fp16, 312x312 u8 rgb stretched, ImageNet mean / std in the
  # build -> boxes [1,100,4], logits [1,100,91] (COCO category ids), mask
  # logits [1,100,78,78]. RFDETRSegNano().export(opset_version=17).
  # DetrSegmenter.
  "rfdetr_seg_nano_312_fp16.rnpu|convert|detr/rfdetr_seg_nano_312_fp16.rnpu"
  # PP-DocLayout_plus-L document layout (Apache-2.0, PaddleOCR; RT-DETR-L, 20
  # classes: data/pp_doclayout_plus_l_labels.txt): an OPEN NPU BACKEND build,
  # fp16, 800x800 u8 rgb stretched, x / 255 in the build. From the published
  # ONNX (PaddlePaddle/PP-DocLayout_plus-L_onnx), cut before the
  # post-processing: --inputs image --outputs
  # p2o.pd_op.slice.85.0,p2o.pd_op.slice.86.0 -> boxes [1,300,4] + logits
  # [1,300,20]. DetrDetector with coco_category_ids=False.
  "pp_doclayout_plus_l_800_fp16.rnpu|convert|layout/pp_doclayout_plus_l_800_fp16.rnpu"
  # PP-DocLayout-S document layout (Apache-2.0, PaddleOCR; PicoDet-S, 23
  # classes: data/pp_doclayout_s_labels.txt): an OPEN NPU BACKEND build, fp16,
  # 480x480 u8 rgb stretched, ImageNet mean / std in the build. paddle2onnx
  # (opset 16) of the published inference model (PaddlePaddle/PP-DocLayout-S),
  # cut before its NMS: --inputs image --outputs
  # p2o.pd_op.multiply.10.0,p2o.pd_op.concat.4.0 -> boxes [1,4789,4] (x1, y1,
  # x2, y2 in input pixels) + scores [1,23,4789]. BoxScoreDetector.
  "pp_doclayout_s_480_fp16.rnpu|convert|layout/pp_doclayout_s_480_fp16.rnpu"
  # RTMO-s multi-person pose (Apache-2.0, OpenMMLab; body7, 17 COCO joints):
  # two OPEN NPU BACKEND builds, fp16, around an NMS on the CPU. From
  # mmdeploy's end2end.onnx of rtmo-s_8xb32-600e_body7-640x640 (batch fixed to
  # 1), split with onnx.utils.extract_model:
  #   dense: input -> y.3, y, onnx::Shape_1089, onnx::Shape_1117 (640x640 u8
  #          bgr letterboxed, raw 0..255: --mean 0,0,0 --std 1,1,1)
  #   dcc:   onnx::MatMul_1413, dets, onnx::Sub_1429 -> onnx::Concat_1618
  #          (8 rows: --shape 1,8,256 --shape 1,8,5 --shape 1,8,2
  #          --plain-inputs --input-type f32)
  # RtmoPoseEstimator.
  # PP-LCNet_x1_0_doc_ori document orientation (Apache-2.0, PaddleOCR): an OPEN
  # NPU BACKEND build, fp16, 224x224 u8 rgb (the classifier's 0.875 centre
  # crop), ImageNet mean / std in the build, softmax in the graph -> [1,4]:
  # class k is a page turned k x 90 degrees clockwise. paddle2onnx (opset 16)
  # of the published inference model. classifier(apply_softmax=False).
  "pp_lcnet_doc_ori_224_fp16.rnpu|convert|doc_ori/pp_lcnet_doc_ori_224_fp16.rnpu"
  # LVFace-T face recognition (bytedance, MIT code and weights; trained on
  # Glint360K): an OPEN NPU BACKEND build, fp16, 112x112 u8 rgb five-point
  # aligned (the ArcFace template), (x - 127.5) / 127.5 in the build -> [1,512].
  # The published ONNX (LVFace-T_Glint360K), batch fixed to 1.
  # face_recognizer().
  "lvface_t_112_fp16.rnpu|convert|face/lvface_t_112_fp16.rnpu"
  # PE-Core-S16-384 image-text embedding (Meta Perception Encoder, Apache-2.0):
  # an OPEN NPU BACKEND build of the image tower, fp16, 384x384 u8 rgb
  # stretched, (x - 127.5) / 127.5 in the build -> [1,512]. Exported from
  # facebookresearch/perception_models (CLIP.from_config("PE-Core-S16-384"),
  # .visual, opset 17). The text table: its text tower's unit vectors of
  # "a photo of a <name>." over the 80 COCO names of the labels file, the
  # SigLIP table's. embedder().
  "pe_core_s16_384_fp16.rnpu|convert|embedding/pe_core_s16_384_fp16.rnpu"
  "pe_core_s16_384_text_coco80.npy|convert|embedding/pe_core_s16_384_text_coco80.npy"
  "pe_core_s16_384_labels.txt|convert|embedding/pe_core_s16_384_labels.txt"
  "rtmo_s_dense_640_fp16.rnpu|convert|pose/rtmo_s_dense_640_fp16.rnpu"
  "rtmo_s_dcc_8_fp16.rnpu|convert|pose/rtmo_s_dcc_8_fp16.rnpu"
  # Matcha-TTS (zh-en) acoustic model: encoder + duration predictor (128
  # tokens) and the flow-matching decoder (512 frames). The embedding lookup is
  # a CPU table; tokens.txt and lexicon.txt are sherpa-onnx's, unchanged.
  "matcha_zh_en_enc_l128_fp16_rk3588.rknn|hf|ruisv/rcdl-matcha-tts|4f5c54ddb072fe75eb31f2e353f9cdc7fb1b2d39cd2f90c793b4545937da6428"
  "matcha_zh_en_dec_t512_fp16_rk3588.rknn|hf|ruisv/rcdl-matcha-tts|61ccf0521a39c080ffae1dcc5c9a8615b263e1395db95f6a249b531445ecad25"
  "matcha_zh_en_embedding.npy|hf|ruisv/rcdl-matcha-tts|9182b7072805adf33d8b4b893f16e196ff746f3c77b09d229849f3ce66c73ed0"
  "matcha_zh_en_tokens.txt|hf|ruisv/rcdl-matcha-tts|77fee8e5e5dd96b3547119e6159292c648e99e065c54c97777722e3ce710b9a4"
  "matcha_zh_en_lexicon.txt|hf|ruisv/rcdl-matcha-tts|599efdcdaff4df2a123ce988c2cb90abcd59b919ef609ce36eb587d68b7ca2c0"
  # Vocos 16 kHz vocoder: 256 mel frames in, log-magnitude + raw phase out;
  # exp/cos/sin and the inverse STFT run on the CPU.
  "vocos_16k_t256_fp16_rk3588.rknn|hf|ruisv/rcdl-vocos|c59eb3d008514ccfab1d05b303095fa322795977694766cd7bd0965c3e512a98"
)

if [ "${1:-}" = "--list" ]; then
  printf '%s\n' "${REGISTRY[@]}" | cut -d'|' -f1-3 | column -t -s'|'
  exit 0
fi

# Positional arguments narrow the run to the files named. (A plain string, not
# an associative array: macOS still ships bash 3.2.)
WANT=" $* "
for a in "$@"; do
  printf '%s\n' "${REGISTRY[@]}" | cut -d'|' -f1 | grep -qxF -- "${a}" \
    || { echo "not in the registry: ${a} (see --list)" >&2; exit 2; }
done

sha256_of() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# from_convert_host <name> <rel> — the maintainers' conversion host, if configured.
from_convert_host() {
  [ -n "${RCDL_CONVERT_HOST:-}" ] && [ -n "${RCDL_CONVERT_MODELS:-}" ] || return 1
  scp -q "${RCDL_CONVERT_HOST}:${RCDL_CONVERT_MODELS}/$2" "${DEST}/$1"
}

HF="${HF_ENDPOINT:-https://huggingface.co}"
missing=0
for entry in "${REGISTRY[@]}"; do
  IFS='|' read -r name kind rel sha <<<"${entry}"
  if [ "$#" -gt 0 ] && [[ "${WANT}" != *" ${name} "* ]]; then continue; fi
  out="${DEST}/${name}"
  if [ -s "${out}" ]; then
    if [ "${kind}" = hf ] && [ "$(sha256_of "${out}")" != "${sha}" ]; then
      echo "STALE  ${name}  — differs from the published build; delete it to refetch"
    else
      echo "   ok  ${name}"
    fi
    continue
  fi
  case "${kind}" in
    hf)
      if curl -fsSL --retry 3 -o "${out}.part" "${HF}/${rel}/resolve/main/${name}" \
          && [ "$(sha256_of "${out}.part")" = "${sha}" ]; then
        mv -f "${out}.part" "${out}" && echo "  got  ${name}  (${rel})"
      elif rm -f "${out}.part" && from_convert_host "${name}" "${name}"; then
        echo "  got  ${name}  (convert host; the download failed or did not match its SHA-256)"
      else
        echo "MISSING ${name}  — download from ${HF}/${rel} failed or did not match its SHA-256"
        missing=$((missing+1))
      fi ;;
    zoo)
      src="${RCDL_SRC_ZOO:-}/${rel}"
      if [ -n "${RCDL_SRC_ZOO:-}" ] && [ -s "${src}" ]; then
        cp "${src}" "${out}" && echo "  got  ${name}  (zoo)"
      else
        echo "MISSING ${name}  — set RCDL_SRC_ZOO and download it there (${rel})"; missing=$((missing+1))
      fi ;;
    convert)
      if [ -n "${RCDL_CONVERT_HOST:-}" ] && [ -n "${RCDL_CONVERT_MODELS:-}" ]; then
        scp -q "${RCDL_CONVERT_HOST}:${RCDL_CONVERT_MODELS}/${rel}" "${out}" \
          && echo "  got  ${name}  (convert host)" \
          || { echo "MISSING ${name}  — not on the convert host (${rel})"; missing=$((missing+1)); }
      else
        echo "MISSING ${name}  — not published (model_zoo/README.md says why); convert it, or set RCDL_CONVERT_HOST"
        missing=$((missing+1))
      fi ;;
  esac
done
echo ">> models/: $(ls -1 "${DEST}"/*.rknn 2>/dev/null | wc -l | tr -d ' ') staged, ${missing} missing"

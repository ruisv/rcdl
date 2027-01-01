#!/usr/bin/env bash
# Populate models/ with the .rknn and .rnpu files the examples, tests and benchmarks use.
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
#   scripts/fetch_models.sh                       # stage everything available (but NAMED_ONLY, below)
#   scripts/fetch_models.sh yolov8n_rk3588.rknn   # only the files named
#   scripts/fetch_models.sh qwen3.5-0.8b-w8       # a directory: all its files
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
  "yolov8n_rk3588.rnpu|hf|ruisv/rcdl-yolo|556567e9d56f82a12b9fbf089971c9a20a68beb377a50d54340a4a89a0742663"
  "yolo11n_rk3588.rknn|hf|ruisv/rcdl-yolo|2c85742eb4970c7b41ca43d5b0014d847b89540ff768a1f537deb738e1d11031"
  "yolo11n_rk3588.rnpu|hf|ruisv/rcdl-yolo|8d21ba9fced3b7f678c78f6f529ac3937689ec693c44d9db8dfabd56c6296f0b"
  # YOLO26n: NMS-free head, and — the part that matters to the decoder — NO DFL,
  # so the box branch is 4 channels instead of 64 and postprocessing is half the
  # cost. Exported from the one2one branch (see docs/MODELS.md).
  "yolo26n_rk3588.rknn|hf|ruisv/rcdl-yolo|025d7827b1fe95d9125debc21ababb05d667562a1eecfb5d4dc3567886e3ae1b"
  "yolo26n_rk3588.rnpu|hf|ruisv/rcdl-yolo|35c90a87e90ccdf46ac0e3a55da34651b41ede11c21f29b67243985571e9cea1"
  "yolo26n-seg_rk3588.rknn|hf|ruisv/rcdl-yolo|1567e547f9522347192b3f63b94bdd690da5903181af081677859c2a9b7f83e0"
  "yolo26n-seg_rk3588.rnpu|hf|ruisv/rcdl-yolo|ce0027eb92eee6df676fc289389cbcffe3d7b0f9edb8f7c7a7d164fc24850ba2"
  # Pose needs the DECODER told which generation it is: YOLO26 dropped the
  # doubling in the keypoint offset (kpt_decode="cell_relative_whole").
  "yolo26n-pose_rk3588.rknn|hf|ruisv/rcdl-yolo|07259facc63d9a50b187ede0b2ed3a8588260def503fdc013e9731a7c2db74dc"
  "yolo26n-pose_rk3588.rnpu|hf|ruisv/rcdl-yolo|937bc1fe8b5417a619a6a60cbcf31d350268a646191b643fc52b70e3b8139307"
  # OBB: YOLO26 regresses the angle in RADIANS, so decode with angle_bias=0 and
  # angle_scale=1 (the v8 default is (sigmoid-0.25)*pi). Classification: the
  # softmax is IN the graph, so pass apply_softmax=False.
  "yolo26n-obb_rk3588.rknn|hf|ruisv/rcdl-yolo|020673a13a5ff7865cc643096ea9a7b49f1bc8ff9b778ea7c7db199fe181dcd2"
  "yolo26n-obb_rk3588.rnpu|hf|ruisv/rcdl-yolo|d79757bb23de0a9117821d1e3b5cf61427bfcfec9a08f9128db51ffa3e60392f"
  "yolo26n-cls_rk3588.rknn|hf|ruisv/rcdl-yolo|371709695f2f1dd6fccf0261054ca7c29a6a5977f8a4c869b2fde9f1fb89bc85"
  "yolo26n-cls_rk3588.rnpu|hf|ruisv/rcdl-yolo|d9e6bf64541dc3d3169dacf233dade4d069c4359f98d282cf269df0771b3af93"
  "yolov8n-pose_rk3588.rknn|hf|ruisv/rcdl-yolo|fbc986f3762b9a62961aec95a7672534fb70aeca3edfce19140f16e5e7e267d7"
  "yolov8n-pose_rk3588.rnpu|hf|ruisv/rcdl-yolo|d6a6393a80903f79053bfbd6853ad70fd3618d6a5987fe0ba7f8711cc971375e"
  "yolov8n-seg_rk3588.rknn|hf|ruisv/rcdl-yolo|56f08877116bc9b6446cb0e11545d9b9a4e9d6c1dbc49a026ed2eeea232ba243"
  "yolov8n-seg_rk3588.rnpu|hf|ruisv/rcdl-yolo|b548e5b43b3ebf34706670276fa85ab530d4a9fa22be108866c6df07a18e5cbc"
  "yolov8n-obb_rk3588.rknn|hf|ruisv/rcdl-yolo|9a39bbc383dbd798b84248a51ca608c9817d9444092ad0fd91cd09e4dbab6a52"
  "yolov8n-obb_rk3588.rnpu|hf|ruisv/rcdl-yolo|32a7fd14a821c546877b87d4cf08a56da62c54ea386148281c6c69eca799ed58"
  "ppocrv4_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|339fa8840518b89f67b584b6de27c4d2983e6034b4b00d4ff67ec546a70d5dbc"
  "ppocrv4_det_rk3588.rnpu|hf|ruisv/rcdl-ppocr|19e6bad6ffc44a35a45151e04f7f5cd1d9044afab38bf20328f708310b96d18b"
  "ppocrv4_rec_rk3588.rknn|hf|ruisv/rcdl-ppocr|842323890dcd1bb871b2b66a0e8ade617cc58832430b6fe0fbfc45dbf82532f5"
  "ppocrv4_rec_rk3588.rnpu|hf|ruisv/rcdl-ppocr|f127ecb0443cd300d0c4583a735fc0546785064429ead55497ec27920777cb39"
  # Text-line direction (0/180). BGR in, 48x192, softmax in the graph. It goes
  # between the detector and the recogniser: a CTC model fed an upside-down line
  # reads out confident nonsense rather than failing. See docs/MODELS.md.
  "ppocr_cls_rk3588.rknn|hf|ruisv/rcdl-ppocr|77f7cc59cd9705996a5d3012f320097255f22110627d6aa898df20966fd9c741"
  "ppocr_cls_rk3588.rnpu|hf|ruisv/rcdl-ppocr|a7a5d7c3862eb9972fe873de383c9af614cc01c6f77cdf04cc289b5eac4d7e21"
  # PP-OCRv5 mobile detection. Measures identical to the v4 detector on the
  # sample page (same boxes, same text); kept as the newer alternative and
  # pinned by a parity test.
  "ppocrv5_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|96ca53204f6e5d1b991d9783861fee4276fb3df2d1e5ec14c7077a04b5cb6637"
  "ppocrv5_det_rk3588.rnpu|hf|ruisv/rcdl-ppocr|7b983b35fb04020214de3198a7c9efbfe0173fa92f169e83b23d53c2ad902224"
  # PP-OCRv5 server recognition, exported to emit LOGITS: the 18385-way softmax
  # is the one op that does not survive this runtime's f16 path (it comes back
  # summing to 0.64-1.00 per step with no peak, where the simulator peaks at
  # 1.000), and CTC only needs the argmax. Decode with apply_softmax=True and
  # feed it RAW 0..255 — input_scale=1, input_shift=0. Reads the sample page at
  # mean 0.928 against the v4 build's 0.661. See docs/MODELS.md.
  "ppocrv5_server_rec_logits_rk3588.rknn|hf|ruisv/rcdl-ppocr|d8c20d0a810dbbc2bcb3607ff632bb37ab289bb025ed0117105d71a0cf6c3791"
  "ppocrv5_server_rec_logits_rk3588.rnpu|hf|ruisv/rcdl-ppocr|7962a97b873471ccb49a18398888d0db5e6ee36d7adb638f24ebc4a9e32293ac"
  "ppseg_rk3588.rknn|convert|ppseg_rk3588.rknn"
  "retinaface_rk3588.rknn|convert|retinaface_rk3588.rknn"
  "resnet18_rk3588.rknn|convert|resnet18_rk3588.rknn"
  # Monocular depth. The 308x308 build is the one the tests use: it is 2.9x
  # faster than the native 518x518 build AND closer to the fp32 reference
  # (see docs/MODELS.md). The 518 build is kept for the native-resolution case.
  "depth_anything_v2_vits_308_rk3588.rknn|hf|ruisv/rcdl-depth-anything-v2-small|57827e44f48fbfd7bffea4dad86320888397cf9e4a5ebb9b322df56598bc0f65"
  "depth_anything_v2_vits_308_rk3588.rnpu|hf|ruisv/rcdl-depth-anything-v2-small|35dbd1a0eaec4e4749c7b414885bf9d41761efc30be02472b2cdb9bdd04cdb57"
  "depth_anything_v2_vits_rk3588.rknn|hf|ruisv/rcdl-depth-anything-v2-small|6a9609d8eaed735efb1a39c820fc7009c469eac831d6eb80aa2bd98f4f2aef55"
  "depth_anything_v2_vits_rk3588.rnpu|hf|ruisv/rcdl-depth-anything-v2-small|812180c2deab7fc39461e9e2f004be0ccc86072f1393a4a4d8de10f9cd4acd64"
  # Person ReID appearance vectors — what ImageEmbedder/EmbeddingBank and the
  # ReID side of ByteTrack consume. 512-d, crops squashed to 128x256 (NOT
  # letterboxed); see docs/MODELS.md.
  "osnet_x0_25_msmt17_rk3588.rknn|convert|osnet_x0_25_msmt17_rk3588.rknn"
  # XFeat sparse features, 640x480. Its input is NOT image bytes: the graph
  # starts after the reference's InstanceNorm, so open the Engine with
  # float_inputs=[0] (FeatureExtractor refuses otherwise). int8 measured
  # equivalent to the float ONNX on a known-warp match test; see docs/MODELS.md.
  "xfeat_640x480_i8_rk3588.rknn|hf|ruisv/rcdl-xfeat|f8fd597764f88df158f35f57b5cc7ad3bdc5a288a32388f9aa47360e0025b884"
  "xfeat_640x480_i8_rk3588.rnpu|hf|ruisv/rcdl-xfeat|8f7bbb9276043b46063e7a6b0347c6506a303fdbb2276e746b601c9e991a333e"
  # x4 super-resolution, 128x128 tile. The fp16 build is the default: it
  # reproduces the float model to 63 dB where int8 manages 31 and over-sharpens.
  # int8 is ~1.6x faster and stays for when that trade is worth it.
  # Both take 0..255 (bytes for int8, FLOATS still in 0..255 for fp16) — the
  # /255 is inside the model. See docs/MODELS.md.
  "realesr_general_x4v3_128_fp16_rk3588.rknn|hf|ruisv/rcdl-superres|c722ca1019031fb1c5155204f4b666d49116869a4397951cfa7ba0e9c381330e"
  "realesr_general_x4v3_128_fp16_rk3588.rnpu|hf|ruisv/rcdl-superres|be1ed4e6758ed79c4f625920987b1e75b322c640e3920735c69e3c003776b01f"
  "realesr_general_x4v3_128_i8_rk3588.rknn|hf|ruisv/rcdl-superres|842f0a1b9fcec63f16167eb587ad44acc189488454e252156eed8d53d96e5caa"
  "realesr_general_x4v3_128_i8_rk3588.rnpu|hf|ruisv/rcdl-superres|ee915b5a909f5d2bf1e0ac77783b83ac4fbf387ec814bcb433ff0ba6cf3ffd4e"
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
  "ppocrv6_medium_rec_logits_rk3588.rnpu|hf|ruisv/rcdl-ppocr|af259b5d99cc495d61d5db6aeb5e8c7e37cd6edabd5dd4879be4aaffaa650623"
  # PP-OCRv6 medium detection, 480x480. Converted from the ONNX PaddleOCR
  # PUBLISHES for v6, not from its Paddle inference model: paddle2onnx aborts on
  # the v6 PIR export, and going through it is unnecessary because upstream ships
  # ONNX (fix the dynamic shapes with onnxslim and that is the whole export).
  # Same int8 recipe and calibration set as the v4 and v5 detectors so the three
  # are comparable; decode it with PP-OCRv6's own DB thresholds (bin 0.2,
  # box 0.45, unclip 1.4) rather than the library defaults — see docs/MODELS.md.
  "ppocrv6_medium_det_rk3588.rknn|hf|ruisv/rcdl-ppocr|e7d53a8e8deddcc8c829cd95f0fa139bb783824b1d25e004d5577781d7fda112"
  "ppocrv6_medium_det_rk3588.rnpu|hf|ruisv/rcdl-ppocr|467f9a31ed9555a8eb272241be83f73389561dcc18f2ca81fe866514d5a602ff"
  # SigLIP base/16 — the image half of an image-text pair. The TEXT tower runs on
  # the conversion host once per label set, exactly as YOLOE's does, so what
  # reaches the board is an ordinary image encoder and zero-shot classification
  # is a dot product against the table below. FLOAT: int8 destroys this network
  # (every label lands within noise of every other), which is what a ViT does
  # under PTQ. See docs/MODELS.md.
  "siglip_b16_224_fp16_rk3588.rknn|hf|ruisv/rcdl-siglip-b16|65440e89b95db838e124ebb10005519bd77b4c2ba7727f7e72ba9056ae67022a"
  "siglip_b16_224_fp16_rk3588.rnpu|hf|ruisv/rcdl-siglip-b16|4e76f26c607cd5ef9967c436d84123adee0ba3f3972ebfd0ca8a0958c25a6737"
  "siglip_b16_224_text_coco80.npy|hf|ruisv/rcdl-siglip-b16|0cf7d3aeed35708dd0140f824ac6432ce51dd0a622daadd6eff787ed10bf48e8"
  "siglip_b16_224_labels.txt|hf|ruisv/rcdl-siglip-b16|bd17f1ee35d5f3c862a4894605855abbb9dda4b0621fdb0ac4c2c8c7bb7e730a"
  # EmbeddingGemma 2 text tower (google/embeddinggemma-2, Apache-2.0; not
  # published here): the 264 MB fp16 .rnpu of scripts/embeddinggemma2_export.py,
  # its 268 MB bf16 word-embedding table (uint16 storage bits) and the
  # tokenizer.json the zero-dependency scripts/embeddinggemma2_tokenizer.py
  # reads. Build them from the Hugging Face download (docs/MODELS.md,
  # "EmbeddingGemma 2's text tower on the board: a text-only semantic index");
  # these rows only fill from the conversion host.
  "embeddinggemma2/eg2_text_128_fp16.rnpu|convert|embeddinggemma2/eg2_text_128_fp16.rnpu"
  "embeddinggemma2/eg2_emb_table_bf16.npy|convert|embeddinggemma2/eg2_emb_table_bf16.npy"
  "embeddinggemma2/tokenizer.json|convert|embeddinggemma2/tokenizer.json"
  # --- speech: every graph is an fp16 build (int8 breaks these networks), and
  # every input is a computed tensor, so they all present as float32.
  # Silero VAD v6.2.3: one 32 ms chunk per call, LSTM state carried between
  # calls. The graph starts at the magnitude spectrum; the STFT runs on the CPU.
  "silero_vad_16k_fp16_rk3588.rknn|hf|ruisv/rcdl-silero-vad|72e0ec28a1e2f129cec0412331b072dce103a8e58d2c74ea950d9ba6932bd403"
  "silero_vad_16k_fp16_rk3588.rnpu|hf|ruisv/rcdl-silero-vad|61ab228971648333a2899a5273bb7ca1c2927f20d5a52e50cc9bf6c85c1dcd57"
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
  "paraformer_encoder_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|1a36cd8016fb135a045c56a0758a3980570db3cdef2fabd5ae69006afeb730bc"
  "paraformer_predictor_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|eed1c2c99cbf70085875145cbb6242afb005e23eed2f3214a2f0d14302c5a9ef"
  "paraformer_predictor_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|7ccf8c7716eec50c99cc5cb3d83362ed4470f9e67fae6eb9fe2b945d4cef0af0"
  "paraformer_decoder_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|a7a62c578a7f8468c830863e20ff7d23bb478a602474b59cad5372e3ae44e50e"
  "paraformer_decoder_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|19ddedff30b8b8014fbe79d283634ff26de3a71c55964b28f437fecd803143a6"
  "paraformer_encoder_t100_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|c98d2a62f61531e444198f3629ae902a23f474ad0e78ea56ca04a2515f5e611b"
  "paraformer_encoder_t100_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|c68b1b57a0bff58dfe87eb1f6dc4937017e5fd35dca4edacbfcd320beb34159a"
  "paraformer_predictor_t100_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|ccb879265d353cd48ea23dd7e54428669806389f4bba7499b0a5f6f22b853523"
  "paraformer_predictor_t100_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|934ad65aec35aded940f4e6fd947c26810ceae44005545ec87f7923541053044"
  "paraformer_decoder_t100_fp16_rk3588.rknn|hf|ruisv/rcdl-paraformer|dc934f47a5d30e15cbb3bb456afa5d298cbefdfe04ed5816fb068e842dce9965"
  "paraformer_decoder_t100_fp16_rk3588.rnpu|hf|ruisv/rcdl-paraformer|cac0405c0dced3a75d56fe25e5612cdf2374c696333d6e40ec5fd16b0264414e"
  "paraformer_tokens_8404.json|hf|ruisv/rcdl-paraformer|2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"
  "paraformer_am.mvn|hf|ruisv/rcdl-paraformer|29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"
  # SenseVoice-Small (zh / en / yue / ja / ko, with language, emotion and event
  # tags): an OPEN NPU BACKEND build (.rnpu, no .rknn), fp16, 166 LFR rows (about
  # 10 s), compiled from sherpa-onnx's export with --fix-input x_length=166.
  # tokens.txt is the export's; the am.mvn comes from its metadata
  # (scripts/sensevoice_mvn.py). FunASR Model License (attribution).
  "sensevoice_small_166_fp16.rnpu|hf|ruisv/rcdl-sensevoice|b19dec3ba4c7cf2e1975fb4babe82124c2928fd6f74c06a37b184218bed39727"
  # Moonshine v2 streaming small, English speech recognition (MIT): two OPEN
  # NPU BACKEND builds, fp16, from scripts/moonshine_export.py (transformers'
  # MoonshineStreaming, moonshine-ai/moonshine-streaming-small): the encoder
  # over a 10 s window (audio [1,160000] -> the decoder's cross-attention keys
  # and values) and one decoder step (128 tokens of cache); the tokens as a
  # JSON array. MoonshineAsr.
  "moonshine_s_enc_10s_fp16.rnpu|hf|ruisv/rcdl-moonshine|39fe5ebd1f157e43b082c56d4d6dab4ef77fd5860d01cb4f93c0697c138214b0"
  "moonshine_s_step_l128_fp16.rnpu|hf|ruisv/rcdl-moonshine|62c64699c73528c5c35459025c0672552be93b5f47f0c6ff86bb8d2ab5090e36"
  "moonshine_s_tokens.json|hf|ruisv/rcdl-moonshine|bdd04446cc657b88d41eb0fa7b43262bba749e9dd0d9a59b1094b9d9e83b98fe"
  # Kokoro-82M v1.1-zh, Mandarin speech synthesis (Apache-2.0): five OPEN NPU
  # BACKEND builds, fp16, from scripts/kokoro_export.py (the text side for 128
  # symbols; pitch/energy and the decoder for 256 and 512 frames, --frames),
  # compiled with --plain-inputs --input-type f32 --sample each; its source
  # layer, token table and voices; the lexicons from scripts/kokoro_lexicon.py
  # (Mandarin: jieba's dictionary and pypinyin's readings, MIT; English, --en
  # --cmudict --context: misaki's US dictionaries, Apache-2.0, CMUdict,
  # BSD-2-Clause, and readings by context from ten public-domain books). KokoroTts.
  "kokoro_text_l128_fp16.rnpu|hf|ruisv/rcdl-kokoro|9ce6d65b80acd57c218c4ba232de44e4cf9f83c9d4dfe0651304c89ec20b8864"
  "kokoro_f0n_t256_fp16.rnpu|hf|ruisv/rcdl-kokoro|e487fd17f67403f1e0b22e3be2802b11b719edce886725bbb0afee564990b80b"
  "kokoro_f0n_t512_fp16.rnpu|hf|ruisv/rcdl-kokoro|a80216741e4bbe7ae4d10250c89ab6236c95689ea2d0366aeb55cd7dda2b69f3"
  "kokoro_dec_t256_fp16.rnpu|hf|ruisv/rcdl-kokoro|8bdadcdeec2980e06e777eee97fec4a66402734a0e9a838fc9e7fe882cbcccfb"
  "kokoro_dec_t512_fp16.rnpu|hf|ruisv/rcdl-kokoro|4cdc89c7a5aff6bb0a3eafcd584dd66fe18c6a5af72bd633948f78dab615197e"
  "kokoro_source.npy|hf|ruisv/rcdl-kokoro|ccada83ca99305c8671404cfc79818593c3a6029c90243e337b2ba4ec75a660b"
  "kokoro_tokens.json|hf|ruisv/rcdl-kokoro|2f25d661cd366452640672f588e119c68a3fbcb7896606b5b3df53fa9e3011f1"
  "kokoro_lexicon_zh.txt|hf|ruisv/rcdl-kokoro|0984f942c4d9567149b2baa09f86c7cdbad8b339f667d2e99826ef693f24771f"
  "kokoro_lexicon_en.txt|hf|ruisv/rcdl-kokoro|887cdf19041d4cfd56771a73d9b62f4194689542b6486f4c0447171bd5518a54"
  "kokoro_voice_zf_001.npy|hf|ruisv/rcdl-kokoro|85189f1c41bba2bccb4535685b6d121bb9645fafc1644a09de00d63165b6143a"
  "kokoro_voice_zm_010.npy|hf|ruisv/rcdl-kokoro|9630602a11215a86a15eeed0e7284a08793234474e2d2b8318681852f5aec133"
  "kokoro_voice_af_maple.npy|hf|ruisv/rcdl-kokoro|44ed3dd43264deb473f89faa3314b489417d130ee59cea6b301b233682efa528"
  "sensevoice_tokens.txt|hf|ruisv/rcdl-sensevoice|f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"
  "sensevoice_am.mvn|hf|ruisv/rcdl-sensevoice|39af3ee01fbee3dadda70680077fc336ab7a3f9fec6a476e66ab2d54253fb306"
  # CAM++ zh-en speaker embedding (3D-Speaker, Apache-2.0; sherpa-onnx's export):
  # an OPEN NPU BACKEND build, fp16, 300 frames (3 s) -> 192-d. SpeakerEmbedder.
  "campplus_zh_en_300_fp16.rnpu|hf|ruisv/rcdl-campplus|03579a7fcf57b3408e9318c716d31336e558f67e19d5bf12ca2940ba38cfefc6"
  # MiniFASNet face liveness (Silent-Face-Anti-Spoofing, Apache-2.0): two OPEN NPU
  # BACKEND builds, fp16, 80x80 BGR -> 3 class probabilities (1: live). V2 sees
  # the face box widened 2.7x, V1SE 4.0x; FaceLiveness averages them.
  "minifasnet_v2_80_fp16.rnpu|hf|ruisv/rcdl-minifasnet|da1444041214ab51c8d7780611a0f6ea1ab5359ed2dedd3eac5af378b6dd25dc"
  "minifasnet_v1se_80_fp16.rnpu|hf|ruisv/rcdl-minifasnet|04610fc4b876ea6726a5663d84483b2e0eb472e6b87c6b3bf3f70e539b87c7aa"
  # Depth Anything V2 Metric Small (Apache-2.0, Small only): depth in METRES, an
  # OPEN NPU BACKEND build, fp16, 518. Indoor (Hypersim, up to 20 m) and outdoor
  # (Virtual KITTI, up to 80 m). DepthEstimator with normalize=False.
  "depth_anything_v2_metric_indoor_vits_518_fp16.rnpu|hf|ruisv/rcdl-depth-anything-v2-metric|7f9d949786bdbebd3e17c577c5646bca194d39197079d48e0808332f1eb16e08"
  "depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu|hf|ruisv/rcdl-depth-anything-v2-metric|ac7b6165443ef27e5f0d2fa4b4a6a05a2d3b0922db57f5a407f225336f1c52be"
  # Lite Any Stereo V2 S (MIT, code and weights): a rectified pair -> the left
  # image's disparity. An OPEN NPU BACKEND build, fp16, two 640x384 RGB inputs,
  # from scripts/las2_export.py, compiled with --input-type u8,u8 --legal all.
  # StereoMatcher.
  "las2_s_640x384_fp16.rnpu|hf|ruisv/rcdl-lite-any-stereo|0c247cc9da20727cd753354a7b9fd85f84438e77e5dc9a34f5efef51a7622dfd"
  # EdgeTAM (Apache-2.0, code and weights): video object tracking from a click
  # or a box. Five OPEN NPU BACKEND builds, fp16, from scripts/edgetam_export.py:
  # the frame encoder (1024x1024 RGB), the memory attention, the mask decoder
  # with 2 and with 3 prompt points, the memory encoder. VideoObjectTracker.
  "edgetam_enc_1024_fp16.rnpu|hf|ruisv/rcdl-edgetam|9013b4fdb22ed39b0262983cd6e12b5569f18b5fb950af0efd4638b90de89035"
  "edgetam_memattn_1024_fp16.rnpu|hf|ruisv/rcdl-edgetam|b912311daee3d0cffd6dd1c1086fcab689226242db63ee80a8343c4b61beaf17"
  "edgetam_dec_p2_fp16.rnpu|hf|ruisv/rcdl-edgetam|2a008593918c2c4c4750abd709af84046095affb2e5aea2312b3fe98d089f34f"
  "edgetam_dec_p3_fp16.rnpu|hf|ruisv/rcdl-edgetam|031dc772bf89620bba25d8f04dc402ec079148569f901a910960d660712c33da"
  "edgetam_memenc_1024_fp16.rnpu|hf|ruisv/rcdl-edgetam|9ddb62865b972ad0162aca3d5da1f98e37036e7d2d96192ab4823fa6f6fb95f7"
  # EfficientAT mn10_as audio tagging (MIT; AudioSet's 527 classes): an OPEN NPU
  # BACKEND build, fp16, [1,1,128,1000] log-mel (10 s at 32 kHz) -> sigmoid
  # probabilities. The labels are AudioSet's class_labels_indices.csv
  # (the ontology is CC BY-SA 4.0). AudioTagger.
  "efficientat_mn10_as_1000_fp16.rnpu|hf|ruisv/rcdl-efficientat|1dcfffc45ba1e5f57b04b8f8bb34df27866c3abb5465c972cd3020f356d92a26"
  "audioset_labels.csv|hf|ruisv/rcdl-efficientat|cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"
  # RF-DETR Nano detection (Apache-2.0, Roboflow; COCO's 91 category ids):
  # an OPEN NPU BACKEND build, fp16, 384x384 u8 rgb stretched (no letterbox),
  # ImageNet mean / std in the build -> boxes [1,300,4] (cx, cy, w, h in 0..1)
  # + logits [1,300,91]. Exported with the rfdetr package's
  # RFDETRNano().export(opset_version=17). DetrDetector.
  "rfdetr_nano_384_fp16.rnpu|hf|ruisv/rcdl-rf-detr|ac6abf41ef4fd5327ee00c4b91408647e56aeafb304580446d097b98b3194dc4"
  # D-FINE Nano detection (Apache-2.0; COCO's 80 classes as contiguous indices):
  # an OPEN NPU BACKEND build, fp16, 640x640 u8 rgb stretched, x / 255 in the
  # build -> boxes [1,300,4] (cx, cy, w, h in 0..1) + logits [1,300,80].
  # Exported from transformers' DFineForObjectDetection
  # (ustc-community/dfine-nano-coco), opset 17, (pred_boxes, logits).
  # DetrDetector with coco_category_ids=False.
  "dfine_n_640_fp16.rnpu|hf|ruisv/rcdl-d-fine|240b4873a14403b142f24ac8ff24e3b3b8f54f00cbee4f3faf3c7d4ebedac5c9"
  # RF-DETR-Seg Nano instance segmentation (Apache-2.0, Roboflow): an OPEN NPU
  # BACKEND build, fp16, 312x312 u8 rgb stretched, ImageNet mean / std in the
  # build -> boxes [1,100,4], logits [1,100,91] (COCO category ids), mask
  # logits [1,100,78,78]. RFDETRSegNano().export(opset_version=17).
  # DetrSegmenter.
  "rfdetr_seg_nano_312_fp16.rnpu|hf|ruisv/rcdl-rf-detr|dfdd9d0400f32dba60ce49521b4abc9413915e5833b1da1efdeb69fad3b3c506"
  # PP-DocLayout_plus-L document layout (Apache-2.0, PaddleOCR; RT-DETR-L, 20
  # classes: data/pp_doclayout_plus_l_labels.txt): an OPEN NPU BACKEND build,
  # fp16, 800x800 u8 rgb stretched, x / 255 in the build. From the published
  # ONNX (PaddlePaddle/PP-DocLayout_plus-L_onnx), cut before the
  # post-processing: --inputs image --outputs
  # p2o.pd_op.slice.85.0,p2o.pd_op.slice.86.0 -> boxes [1,300,4] + logits
  # [1,300,20]. DetrDetector with coco_category_ids=False.
  "pp_doclayout_plus_l_800_fp16.rnpu|hf|ruisv/rcdl-pp-doc|5dc6a0cc95c60733c8da5ab73e809512f5c5f5d9de20eb54a72c20f0296f12e2"
  # PP-DocLayout-S document layout (Apache-2.0, PaddleOCR; PicoDet-S, 23
  # classes: data/pp_doclayout_s_labels.txt): an OPEN NPU BACKEND build, fp16,
  # 480x480 u8 rgb stretched, ImageNet mean / std in the build. paddle2onnx
  # (opset 16) of the published inference model (PaddlePaddle/PP-DocLayout-S),
  # cut before its NMS: --inputs image --outputs
  # p2o.pd_op.multiply.10.0,p2o.pd_op.concat.4.0 -> boxes [1,4789,4] (x1, y1,
  # x2, y2 in input pixels) + scores [1,23,4789]. BoxScoreDetector.
  "pp_doclayout_s_480_fp16.rnpu|hf|ruisv/rcdl-pp-doc|50d30a50136bfee5656f21d99394e2a3b3a1697016f955f343b012dc3cbb1730"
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
  "pp_lcnet_doc_ori_224_fp16.rnpu|hf|ruisv/rcdl-pp-doc|bfbeebb4ca82631aad2582a7fa69d83f8bdb7677197ff0d43c1b960c59ab51c4"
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
  "pe_core_s16_384_fp16.rnpu|hf|ruisv/rcdl-pe-core|a58a995e5bb5e501f4bf4884ed319ab206d47315d85157e3ee3ab7a0680d88f0"
  "pe_core_s16_384_text_coco80.npy|hf|ruisv/rcdl-pe-core|d526860a43127e65d587a175bac933d6fc94f8346677dc7ca6eda6ee2e3aed47"
  "pe_core_s16_384_labels.txt|hf|ruisv/rcdl-pe-core|bd17f1ee35d5f3c862a4894605855abbb9dda4b0621fdb0ac4c2c8c7bb7e730a"
  "rtmo_s_dense_640_fp16.rnpu|convert|pose/rtmo_s_dense_640_fp16.rnpu"
  "rtmo_s_dcc_8_fp16.rnpu|convert|pose/rtmo_s_dcc_8_fp16.rnpu"
  # Matcha-TTS (zh-en) acoustic model: encoder + duration predictor (128
  # tokens) and the flow-matching decoder (512 frames). The embedding lookup is
  # a CPU table; tokens.txt and lexicon.txt are sherpa-onnx's, unchanged.
  "matcha_zh_en_enc_l128_fp16_rk3588.rknn|hf|ruisv/rcdl-matcha-tts|4f5c54ddb072fe75eb31f2e353f9cdc7fb1b2d39cd2f90c793b4545937da6428"
  "matcha_zh_en_enc_l128_fp16_rk3588.rnpu|hf|ruisv/rcdl-matcha-tts|23a0ed5d30b803a9f0d8398ed23cbc89fcd80a03fe2e502364f9b704642dd561"
  "matcha_zh_en_dec_t512_fp16_rk3588.rknn|hf|ruisv/rcdl-matcha-tts|61ccf0521a39c080ffae1dcc5c9a8615b263e1395db95f6a249b531445ecad25"
  "matcha_zh_en_dec_t512_fp16_rk3588.rnpu|hf|ruisv/rcdl-matcha-tts|717ef9185138f1aec53247848d6360311720e59b6bf7a4aae770c7414c0e4e77"
  "matcha_zh_en_embedding.npy|hf|ruisv/rcdl-matcha-tts|9182b7072805adf33d8b4b893f16e196ff746f3c77b09d229849f3ce66c73ed0"
  "matcha_zh_en_tokens.txt|hf|ruisv/rcdl-matcha-tts|77fee8e5e5dd96b3547119e6159292c648e99e065c54c97777722e3ce710b9a4"
  "matcha_zh_en_lexicon.txt|hf|ruisv/rcdl-matcha-tts|599efdcdaff4df2a123ce988c2cb90abcd59b919ef609ce36eb587d68b7ca2c0"
  # Vocos 16 kHz vocoder: 256 mel frames in, log-magnitude + raw phase out;
  # exp/cos/sin and the inverse STFT run on the CPU.
  "vocos_16k_t256_fp16_rk3588.rknn|hf|ruisv/rcdl-vocos|c59eb3d008514ccfab1d05b303095fa322795977694766cd7bd0965c3e512a98"
  "vocos_16k_t256_fp16_rk3588.rnpu|hf|ruisv/rcdl-vocos|40951ca8f98de3c73b694cd165a31d8be30c1be131d7970cfe49c7b560267ee6"
  # Qwen3.5-0.8B, a language-model directory (rcdl.llm.load("models/qwen3.5-0.8b-w8")):
  # python -m rcdl.llm.convert --precision w8, then draft_vocab, then the vision encoder
  # (rcdl.llm.vision export, scripts/rnpu --precision fp16 --sample, attach). model.json holds
  # every other file's SHA-256 too.
  "qwen3.5-0.8b-w8/model.json|hf|ruisv/rcdl-qwen3.5|63efb5b2ad9660020fde245567e93f5d4c0790749ce5828b1810ed1f56f0649a"
  "qwen3.5-0.8b-w8/weights.safetensors|hf|ruisv/rcdl-qwen3.5|0ea868ca9fe20528f1e3448fd891fbbb31e580eaa78a0a8bd7cd79d939904f1d"
  "qwen3.5-0.8b-w8/tokenizer.json|hf|ruisv/rcdl-qwen3.5|5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
  "qwen3.5-0.8b-w8/tokenizer_config.json|hf|ruisv/rcdl-qwen3.5|49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"
  "qwen3.5-0.8b-w8/draft_vocab.txt|hf|ruisv/rcdl-qwen3.5|087c6666d0a35770cfc9982eebda0883423f5be9e171f6fb078e193c45b167bc"
  "qwen3.5-0.8b-w8/vision_576.rnpu|hf|ruisv/rcdl-qwen3.5|cc0f5e81f20e450068219209510ff4b6df3c1f802840bcb94e35c0b82e71ce9c"
  "qwen3.5-0.8b-w8/vision_576.npz|hf|ruisv/rcdl-qwen3.5|d20c42fc63c1a9f53e03c84faa1a88693574899c36d5ad6f0365dc83f1f177e3"
  # Qwen3.5-2B, made the same way without the vision encoder (text only for now): python -m
  # rcdl.llm.convert --precision w8 --source Qwen/Qwen3.5-2B, then draft_vocab.
  "qwen3.5-2b-w8/model.json|hf|ruisv/rcdl-qwen3.5|8045c331a136e73dcca239e97263d473cb018c26cf1c1c1ad6d8aafaa9a3700f"
  "qwen3.5-2b-w8/weights.safetensors|hf|ruisv/rcdl-qwen3.5|78564384fca83489de661fa87bbf40fb336df8474cb94368090adb11d176a69a"
  "qwen3.5-2b-w8/tokenizer.json|hf|ruisv/rcdl-qwen3.5|5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
  "qwen3.5-2b-w8/tokenizer_config.json|hf|ruisv/rcdl-qwen3.5|49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"
  "qwen3.5-2b-w8/draft_vocab.txt|hf|ruisv/rcdl-qwen3.5|4846d40a897ac5e72ec1326426b07e232462eae7632c19a3ce43af2d69f24037"
  # LiquidAI's LFM3-1.7B and LFM3-VL-2B, and d1-2B: language-model directories under the LFM Open
  # License v1.0 (commercial use only below US$10 million in annual revenue), each with the LICENSE
  # and a NOTICE.md of what the conversion changed. python -m rcdl.llm.convert --precision w8
  # --source LiquidAI/<name>, then the vision encoder (rcdl.llm.vision export-lfm3, scripts/rnpu
  # --precision fp16 --sample, attach; d1: --patches 640 and attach --max-pixels 147456).
  "lfm3-1.7b-w8/model.json|hf|ruisv/rcdl-lfm3|c5b59a6a6a7389e8d1c04df35412f60d4f80612f6a417e091bf997c45320993b"
  "lfm3-1.7b-w8/weights.safetensors|hf|ruisv/rcdl-lfm3|565d53d7874ee41f0da3a9c933e447648d234a49f62f02d688ab75a8c48b9762"
  "lfm3-1.7b-w8/tokenizer.json|hf|ruisv/rcdl-lfm3|7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"
  "lfm3-1.7b-w8/tokenizer_config.json|hf|ruisv/rcdl-lfm3|bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457"
  "lfm3-1.7b-w8/chat_template.jinja|hf|ruisv/rcdl-lfm3|f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
  "lfm3-1.7b-w8/LICENSE|hf|ruisv/rcdl-lfm3|4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"
  "lfm3-1.7b-w8/NOTICE.md|hf|ruisv/rcdl-lfm3|8d5fcafa326e4f54084cf498234527577060eccdffd080953020f975e546dea8"
  "lfm3-vl-2b-w8/model.json|hf|ruisv/rcdl-lfm3|7f4fb68649c9815cc0a5d1ef1f696e49f5ac4e25918c7dc6a711b0839fbc5319"
  "lfm3-vl-2b-w8/weights.safetensors|hf|ruisv/rcdl-lfm3|e7b6ee0cd7006d3b989fbc4196a90edd788386b7eabcb08c454b8ba1ba262b42"
  "lfm3-vl-2b-w8/tokenizer.json|hf|ruisv/rcdl-lfm3|a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7"
  "lfm3-vl-2b-w8/tokenizer_config.json|hf|ruisv/rcdl-lfm3|0117c195c81c937dbef42e384fa2850aebd066d14b7ea8345cabfbb5c05e584c"
  "lfm3-vl-2b-w8/chat_template.jinja|hf|ruisv/rcdl-lfm3|f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
  "lfm3-vl-2b-w8/LICENSE|hf|ruisv/rcdl-lfm3|30adf9d6478191fb87f2424f63ba0728598335aaf99cd2848ef17e8e545fe94b"
  "lfm3-vl-2b-w8/NOTICE.md|hf|ruisv/rcdl-lfm3|6c7eccf4f6f876d208ef4828e58905132a5a089d239bdafc34c7930fb8afb4f4"
  "lfm3-vl-2b-w8/vision_576.npz|hf|ruisv/rcdl-lfm3|d6c5556fa70e0d90dd0d40d11bf1d15b10c57084c72719f5a6a276f08eb9ce3b"
  "lfm3-vl-2b-w8/vision_576_p0.rnpu|hf|ruisv/rcdl-lfm3|c386b78722ee10b81d379a9aef8ff9a2783bf7e6c9072967bd24daf398639746"
  "lfm3-vl-2b-w8/vision_576_p1.rnpu|hf|ruisv/rcdl-lfm3|bf4a6ca02083136c606866808f69a4289cb8bddabbe9edef97b9b68043d8bc68"
  "lfm3-vl-2b-w8/vision_576_p2.rnpu|hf|ruisv/rcdl-lfm3|5543af74f39d0dbe8c3ebd1f58a0835651f88c11d2e412721405955fec6d69f6"
  "lfm3-vl-2b-w8/vision_576_p3.rnpu|hf|ruisv/rcdl-lfm3|7177ef177fb740136bbeb746d471bfa6333f4898f5899aff1f58f5717ee75da2"
  "lfm3-vl-2b-w8/vision_576_p4.rnpu|hf|ruisv/rcdl-lfm3|17c6b832d9af595f84ec28f481c50596541c7debd96dac586434f7ed68cae464"
  "lfm3-vl-2b-w8/vision_576_p5.rnpu|hf|ruisv/rcdl-lfm3|9c82ba01d5819f431c09a54162d764600cb8b5d826533d645b81f030e187384b"
  "lfm3-vl-2b-w8/vision_576_p6.rnpu|hf|ruisv/rcdl-lfm3|ba879764923b30de62c9d63c03ab249d457329e19a61339c585f18b7a4f2f7d7"
  "lfm3-vl-2b-w8/vision_576_p7.rnpu|hf|ruisv/rcdl-lfm3|62c23b8d61e382da9bfd11ad0eec0b2d0c7e1bbeb8ce0496336a3ae3fd67034e"
  "lfm3-vl-2b-w8/vision_576_p8.rnpu|hf|ruisv/rcdl-lfm3|0fbe4f845d4533ea798766d8730e2d02b0b44ac09a97d7fe2f23662ea4c91db3"
  "d1-2b-w8/model.json|hf|ruisv/rcdl-d1|c867be000819f8738f930751f1193f00d56470fa438a22015b4f8641047cbadd"
  "d1-2b-w8/weights.safetensors|hf|ruisv/rcdl-d1|79fcab26423ffbcded7791a86a2de11627d11891ccd4f58c2d55933eeb6f87e0"
  "d1-2b-w8/tokenizer.json|hf|ruisv/rcdl-d1|a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7"
  "d1-2b-w8/tokenizer_config.json|hf|ruisv/rcdl-d1|594a96e4caedd07536a595b48f5dc84655bd672b715b6ac891ca3d503d439f76"
  "d1-2b-w8/chat_template.jinja|hf|ruisv/rcdl-d1|66f3050983faa01907ac9897dcb01827b669917badfb512e610449a9eab32041"
  "d1-2b-w8/calibration.json|hf|ruisv/rcdl-d1|e534464458f485d800fe6cc896ac241590bbc8cd54f5af08f7b3064b0d884d69"
  "d1-2b-w8/LICENSE|hf|ruisv/rcdl-d1|4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"
  "d1-2b-w8/NOTICE.md|hf|ruisv/rcdl-d1|d84a857076aaa30061544f039737ae8624941c4fc55e2b69f151e7a50e805087"
  "d1-2b-w8/vision_640.npz|hf|ruisv/rcdl-d1|c40d1ac1ddc1d3be354b41f131c34cb6c8e578d78a30419ca99b99a66e1467a0"
  "d1-2b-w8/vision_640_p0.rnpu|hf|ruisv/rcdl-d1|624eb35ccf35049ee9962ade93827ebe12bce30bc16270b1afdf8b659ec34a3f"
  "d1-2b-w8/vision_640_p1.rnpu|hf|ruisv/rcdl-d1|284ce7a26a78ac7c651bd43499fa4a9d2b1807e36413b3e226c667ccd49cc2d9"
  "d1-2b-w8/vision_640_p2.rnpu|hf|ruisv/rcdl-d1|28d37aebe7cb98773a4bdcc1a3c80970f00ec3d1a99e2c94b8aad45a4d76d3aa"
  "d1-2b-w8/vision_640_p3.rnpu|hf|ruisv/rcdl-d1|70d2865c82a971f538ab8e477fbeed02995a648e4f0d7394ffd9af90ee1ce11e"
  "d1-2b-w8/vision_640_p4.rnpu|hf|ruisv/rcdl-d1|a718d1e9f579f150f5d604a83fa3522952f2018dc980dcd27159a85bbe0dd8f6"
  "d1-2b-w8/vision_640_p5.rnpu|hf|ruisv/rcdl-d1|bb87e25aeafbccc9d9bf8465b9d9662042079bae17056e83c0ff5dc084d94408"
  "d1-2b-w8/vision_640_p6.rnpu|hf|ruisv/rcdl-d1|ef44e19e097df3e2d33a1866eb9dce7722efac2a44409b695679990b855e2622"
  "d1-2b-w8/vision_640_p7.rnpu|hf|ruisv/rcdl-d1|432e802437f99f1f903d9cdf9b5175b841ea3325aaf6265bc8ddec5fde31403f"
  "d1-2b-w8/vision_640_p8.rnpu|hf|ruisv/rcdl-d1|2583f124b3e8ec87dfc46eadcb6cf5e25df67a1684945b0f8beb3f8ba4807194"
  # PaddleOCR-VL-1.8, a document-recognition directory: python -m rcdl.llm.convert --precision w8
  # --source PaddlePaddle/PaddleOCR-VL-1.8, then the vision encoder (rcdl.llm.vision export-pocr
  # --patches 1024, scripts/rnpu --precision fp16 --ksplit-linear 2048 --sample, attach).
  "paddleocr-vl-1.8-w8/model.json|hf|ruisv/rcdl-paddleocr-vl|d660da60d2fdae887a5879dc2d20500d65b8501379a7ed48a0a58dd4c465de0f"
  "paddleocr-vl-1.8-w8/weights.safetensors|hf|ruisv/rcdl-paddleocr-vl|88e9752794715d0e57ebc105bea7d893dab813c339e7e146fadd245eec987ed4"
  "paddleocr-vl-1.8-w8/tokenizer.json|hf|ruisv/rcdl-paddleocr-vl|c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d"
  "paddleocr-vl-1.8-w8/tokenizer_config.json|hf|ruisv/rcdl-paddleocr-vl|60a639c9e6933f4b4f14fa53a57bc15eb3d14ea6909637577582c27975d37c23"
  "paddleocr-vl-1.8-w8/pocr_vision_1024.rnpu|hf|ruisv/rcdl-paddleocr-vl|bb60ac8e289cf4daaaa46aafbc792fad70abf232785751062ec9a4f9bc6e98a1"
  "paddleocr-vl-1.8-w8/pocr_vision_tables.npz|hf|ruisv/rcdl-paddleocr-vl|5f2fd19a80805b219a7f5defe0e33a65ccbe31053d31131efdb68370ede284cf"
  # MiniCPM5-2B, text and tool calls (OpenBMB, Apache-2.0).
  "minicpm5-2b-w8/LICENSE|hf|ruisv/rcdl-minicpm5|cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
  "minicpm5-2b-w8/NOTICE.md|hf|ruisv/rcdl-minicpm5|7e053141fc6dfa2d693dabcb9c12e9f3dc7e3a165f4540ef3be7fc104685b958"
  "minicpm5-2b-w8/chat_template.jinja|hf|ruisv/rcdl-minicpm5|bc1f78ef8a86b6bdf64a056cf89dd0ac506db4f198ab363d85168e2500ab44dd"
  "minicpm5-2b-w8/model.json|hf|ruisv/rcdl-minicpm5|653673c650168103f4c4368650115ebf2e9400a8c806a23a7e1345d6a5a857f8"
  "minicpm5-2b-w8/tokenizer.json|hf|ruisv/rcdl-minicpm5|3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"
  "minicpm5-2b-w8/tokenizer_config.json|hf|ruisv/rcdl-minicpm5|e9b1064649e771d7a8e15637c68b2d2749724877ba3648bd74a4ece31c26303b"
  "minicpm5-2b-w8/weights.safetensors|hf|ruisv/rcdl-minicpm5|cdd43e1e456bd88c12353e5925c0174bcb2cdbc90ff8926d6a46ff58a1a682b7"
  # StartLux Labs, CC BY-NC 4.0. Text-only decision models, fetched by explicit name.
  "startlux-decision-v1.1-0.8b-instant-w8/LICENSE|hf|ruisv/rcdl-startlux-decision|41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0"
  "startlux-decision-v1.1-0.8b-instant-w8/NOTICE|hf|ruisv/rcdl-startlux-decision|ec7d09e98f04667acf3a33358ee4e830f6ee3b41251af388035aec40d4e47fe2"
  "startlux-decision-v1.1-0.8b-instant-w8/NOTICE.md|hf|ruisv/rcdl-startlux-decision|7af1bcd53ddd4ce7156bf20775b77b5da7ae729d44cdc8e4ee8ad4cf69bc1409"
  "startlux-decision-v1.1-0.8b-instant-w8/decision_config.json|hf|ruisv/rcdl-startlux-decision|565e66d26f46baac1eeffae32a28c240f68e7cea26b67c245f07e610910d3e32"
  "startlux-decision-v1.1-0.8b-instant-w8/model.json|hf|ruisv/rcdl-startlux-decision|2baca43b6bf6b0fc0606af6300fcdbb755202294a7c8db5168482a5ff53b1b02"
  "startlux-decision-v1.1-0.8b-instant-w8/tokenizer.json|hf|ruisv/rcdl-startlux-decision|fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
  "startlux-decision-v1.1-0.8b-instant-w8/tokenizer_config.json|hf|ruisv/rcdl-startlux-decision|e611fbccc7c29ef3b1cafb1cb7ea548d189968632901d678fd62be68c47885de"
  "startlux-decision-v1.1-0.8b-instant-w8/weights.safetensors|hf|ruisv/rcdl-startlux-decision|5249c14bc560a7f2e60e43c9eabec42bb30cdf8a85ca75f6b029bc577dbc31f5"
  "startlux-decision-v1.1-2b-instant-w8/LICENSE|hf|ruisv/rcdl-startlux-decision|41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0"
  "startlux-decision-v1.1-2b-instant-w8/NOTICE|hf|ruisv/rcdl-startlux-decision|ec7d09e98f04667acf3a33358ee4e830f6ee3b41251af388035aec40d4e47fe2"
  "startlux-decision-v1.1-2b-instant-w8/NOTICE.md|hf|ruisv/rcdl-startlux-decision|bcb4e08165a8c2248f8b9e1bbf5caa11aa529d46ec7c3787e06362b73572dbc1"
  "startlux-decision-v1.1-2b-instant-w8/chat_template.jinja|hf|ruisv/rcdl-startlux-decision|273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
  "startlux-decision-v1.1-2b-instant-w8/decision_config.json|hf|ruisv/rcdl-startlux-decision|3bd3c0c3854b18be967c7a660d38b8340aa2b4c14648d8ce0260cd32f6e89c1a"
  "startlux-decision-v1.1-2b-instant-w8/model.json|hf|ruisv/rcdl-startlux-decision|4a23d1098cacf01b54a10228fced0e1715ab62dd4c5a257b239d720d43e2df40"
  "startlux-decision-v1.1-2b-instant-w8/tokenizer.json|hf|ruisv/rcdl-startlux-decision|5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
  "startlux-decision-v1.1-2b-instant-w8/tokenizer_config.json|hf|ruisv/rcdl-startlux-decision|49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"
  "startlux-decision-v1.1-2b-instant-w8/weights.safetensors|hf|ruisv/rcdl-startlux-decision|e1b2e01e6f28f56a7d622c063ea929320d70f68f053adc080648b6dbaea86615"
  "startlux-decision-v1.1-4b-autothink-w8/LICENSE|hf|ruisv/rcdl-startlux-decision|41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0"
  "startlux-decision-v1.1-4b-autothink-w8/NOTICE|hf|ruisv/rcdl-startlux-decision|ec7d09e98f04667acf3a33358ee4e830f6ee3b41251af388035aec40d4e47fe2"
  "startlux-decision-v1.1-4b-autothink-w8/NOTICE.md|hf|ruisv/rcdl-startlux-decision|0d00e207e6e2b2ad8a5865601208721e80fcdd8462eafa09fc8690ae7095ca9a"
  "startlux-decision-v1.1-4b-autothink-w8/chat_template.jinja|hf|ruisv/rcdl-startlux-decision|a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
  "startlux-decision-v1.1-4b-autothink-w8/decision_config.json|hf|ruisv/rcdl-startlux-decision|5ba79470a3ef74d009c428f9146138d738c7769fe5b94356a9636f802fe7f1de"
  "startlux-decision-v1.1-4b-autothink-w8/model.json|hf|ruisv/rcdl-startlux-decision|8d33aad676f5c5ed8842b3e29fd5a745ff17acc763fd0d8ee39d0b08f4383e2c"
  "startlux-decision-v1.1-4b-autothink-w8/tokenizer.json|hf|ruisv/rcdl-startlux-decision|5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
  "startlux-decision-v1.1-4b-autothink-w8/tokenizer_config.json|hf|ruisv/rcdl-startlux-decision|316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"
  "startlux-decision-v1.1-4b-autothink-w8/weights.safetensors|hf|ruisv/rcdl-startlux-decision|5ce60eba3fc8a9de2956173189bc64c33a4a90ff8e996f7191db565a36733d9e"
)

if [ "${1:-}" = "--list" ]; then
  printf '%s\n' "${REGISTRY[@]}" | cut -d'|' -f1-3 | column -t -s'|'
  exit 0
fi

# Positional arguments narrow the run to the files named, or to a directory's
# files (a language model's). (A plain string, not an associative array: macOS
# still ships bash 3.2.)
WANT=" $* "

# Fetched only when named, never by a run without arguments: models whose license forbids
# commercial use. StartLux-Decision: CC BY-NC 4.0 (StartLux Labs), attribution required.
NAMED_ONLY='startlux-decision-*'
known() {  # a name in the registry, or the directory of some
  # No `| grep -q` here: it stops reading at the first match, and pipefail then
  # reports the writer's SIGPIPE as "not found".
  local row name
  for row in "${REGISTRY[@]}"; do
    name="${row%%|*}"
    if [ "${name}" = "$1" ]; then return 0; fi
    case "${name}" in */*) if [ "${name%%/*}" = "${1%/}" ]; then return 0; fi ;; esac
  done
  return 1
}
for a in "$@"; do
  known "${a}" || { echo "not in the registry: ${a} (see --list)" >&2; exit 2; }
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
  if [ "$#" -gt 0 ] && [[ "${WANT}" != *" ${name} "* ]] && \
     { [[ "${name}" != */* ]] || [[ "${WANT}" != *" ${name%%/*} "* && "${WANT}" != *" ${name%%/*}/ "* ]]; }; then
    continue
  fi
  # shellcheck disable=SC2053  # (a pattern on purpose)
  if [ "$#" -eq 0 ] && [[ "${name}" == ${NAMED_ONLY} ]]; then
    echo " skip  ${name}  — non-commercial license; name it to fetch it"
    continue
  fi
  out="${DEST}/${name}"
  mkdir -p "$(dirname "${out}")"   # (a language model's files go in its directory)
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
echo ">> models/: $(ls -1 "${DEST}"/*.rknn "${DEST}"/*.rnpu 2>/dev/null | wc -l | tr -d ' ') models staged, ${missing} missing"

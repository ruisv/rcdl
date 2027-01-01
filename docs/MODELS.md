# Models

For language models, [download the converted model directory](LLM.md#quick-start) and pass it to
[`rcdl-cli -m`](LLM.md#rcdl-cli-without-python) or `rcdl.llm.load()`. Keep the tokenizer, model manifest,
weights and any vision files together. The Qwen3.5-0.8B W8 download includes a vision encoder.
The Qwen3.5-2B W8 download is text only.

[MiniCPM5-2B W8](https://huggingface.co/ruisv/rcdl-minicpm5) supports text chat and tool
calls with RCDL 0.14.0 or later. See the [download and server example](LLM.md#minicpm5-2b-w8).

[StartLux-Decision v1.1](https://huggingface.co/ruisv/rcdl-startlux-decision) takes text
or JSON and returns structured decisions. Use `rcdl-cli --decide` as shown in the
[decision guide](LLM.md#startlux-decision-v11). These models are licensed by
StartLux Labs for noncommercial use under CC BY-NC 4.0. Download by name.

## RKNN models

RCDL consumes finished `.rknn` files. The verified builds whose licences allow
it are published on Hugging Face, ready to load. The list, the download
commands, and the reason each other model is not published are in
[`model_zoo/README.md`](../model_zoo/README.md). Conversion from ONNX
(rknn-toolkit2: PTQ, `accuracy_analysis`, hybrid quantization) runs on an **x86
host** — the toolkit is x86-only, and the board carries only the runtime.

Where to get a model:

- The prebuilt builds above: `scripts/fetch_models.sh` fetches them into
  `models/` and checks each against its SHA-256.
- Rockchip's [rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo)
  ships download scripts and conversion examples for the YOLO family,
  RetinaFace, PP-OCR, PP-LiteSeg, ResNet and others. Its YOLO export — three
  scales of separate `box` / `cls` / `sum` tensors — is the layout the
  detection decoders here read.
- Anything else, convert yourself with
  [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2). A `.rknn` is
  compiled for one SoC, and the toolkit must not be newer than the runtime on
  the board.

This page is what you need to know to make a model work once you have it: the
table says how each verified model wants to be fed and decoded, and the notes
under it are the conversion and usage traps that were actually hit, each with
the measurement that exposed it.

## What the decoders need to be told

Two model properties are **not** discoverable from the `.rknn` file and must be
recorded per model. Getting either wrong degrades accuracy silently rather than
failing:

| Property | Where it goes | How to tell |
|---|---|---|
| **Input channel order** (`rgb` vs `bgr`) | `PipelineConfig::model_input` | A property of the export (`--input-order`). The rknn_model_zoo YOLO exports are **RGB**; an OpenCV-native build is usually BGR. Wrong order costs a few points of confidence and shifts marginal detections. |
| **Whether the activation is in the graph** | `apply_sigmoid` / `apply_softmax` | Run the model once and look at the raw head output: values in [0,1] that behave like probabilities mean the export folded the sigmoid in. `looksLikeProbabilities()` in `tasks/classification.h` does this check. |

Everything else — grid sizes, class count, DFL `reg_max`, strides, NCHW vs NHWC,
quantization scale and zero point — is read **from the model** at construction by
`resolveYoloHead()` and its siblings, which throw with the full output signature
printed when a model does not match the head they were asked for. A mismatched
model fails loudly instead of decoding garbage.

## Registry

Measured on RK3588 (librknnrt 2.3.2, driver 0.9.8), converted with
rknn-toolkit2 2.3.2 from the airockchip model zoo.

| Model | Task | Input | Order | Head layout |
|---|---|---|---|---|
| `yolov8n_rk3588.rknn` | detection | 640×640 u8 | rgb | 9 outputs: per scale `box[1,64,H,W]`, `cls[1,80,H,W]`, `sum[1,1,H,W]`, NCHW. **Sigmoid in-graph.** |
| `yolo11n_rk3588.rknn` | detection | 640×640 u8 | rgb | same as yolov8n |
| `yolo26n_rk3588.rknn` | detection | 640×640 u8 | rgb | 9 outputs, same shape as yolov8n except the box branch is **4 channels, not 64: this head has no DFL**. Exported from the NMS-free head's one2one branch |
| `rfdetr_nano_384_fp16.rnpu` | detection, DETR (RF-DETR Nano); open NPU backend only | 384×384 u8 | rgb, **stretched** | `boxes[1,300,4]` (cx, cy, w, h in 0..1) + `logits[1,300,91]` over **COCO category ids** (1 = person ... 90); no NMS. ImageNet mean / std in the build. `engine.detr_detector()` |
| `dfine_n_640_fp16.rnpu` | detection, DETR (D-FINE Nano); open NPU backend only | 640×640 u8 | rgb, **stretched** | `boxes[1,300,4]` + `logits[1,300,80]`, the 80 contiguous COCO indices; x / 255 in the build. `engine.detr_detector(coco_category_ids=False)` |
| `pp_doclayout_plus_l_800_fp16.rnpu` | document layout (PP-DocLayout_plus-L, RT-DETR-L); open NPU backend only | 800×800 u8 | rgb, **stretched** | `boxes[1,300,4]` + `logits[1,300,20]`, the 20 classes of `data/pp_doclayout_plus_l_labels.txt` (paragraph title, text, table, image, formula, header, footer, seal, chart ...); the published ONNX cut before its post-processing, x / 255 in the build. `engine.detr_detector(coco_category_ids=False)` |
| `pp_doclayout_s_480_fp16.rnpu` | document layout, fast (PP-DocLayout-S, PicoDet-S); open NPU backend only | 480×480 u8 | rgb, **stretched** | `boxes[1,4789,4]` (x1, y1, x2, y2 in input pixels) + `scores[1,23,4789]` probabilities over the 23 classes of `data/pp_doclayout_s_labels.txt`; the export cut before its NMS, which runs on the CPU (IoU 0.6). ImageNet mean / std in the build. `engine.box_score_detector()` |
| `rfdetr_seg_nano_312_fp16.rnpu` | instance seg, DETR (RF-DETR-Seg Nano); open NPU backend only | 312×312 u8 | rgb, **stretched** | `boxes[1,100,4]` + `logits[1,100,91]` (COCO category ids) + mask logits `[1,100,78,78]` over the whole input, resized bilinearly and kept where positive, within each box; no NMS. `engine.detr_segmenter()` |
| `grounding_dino_tiny_person_bus_fp16.rnpu` | phrase detection (GroundingDINO tiny, prompt `person` / `bus`); open NPU backend only, prompt fixed at export | 800×800 u8 | rgb, **stretched** | `logits[1,900,256]` (pre-sigmoid token logits) + `boxes[1,900,4]` (cx, cy, w, h in 0..1); a phrase scores as the largest sigmoid over its token span, read from `<stem>.prompt.txt`; no NMS; `text_thresh` 0.25, `box_thresh` 0.35. ImageNet mean / std in the build. `engine.grounding_dino_detector()` |
| `yolo26n-seg_rk3588.rknn` | instance seg | 640×640 u8 | rgb | 13 outputs, the v8-seg layout with 4-channel box branches. Prototypes are built from **all three scales**, not P3 alone |
| `yolo26n-pose_rk3588.rknn` | pose | 640×640 u8 | rgb | 9 outputs: per scale box(4), cls(1, sigmoid on the CPU), keypoints(51) raw. **Decode with `kpt_decode="cell_relative_whole"`** — see below |
| `yolo26n-obb_rk3588.rknn` | oriented boxes | 640×640 u8 | rgb | 9 outputs: per scale box(4), cls(15), angle(1). **The angle is in RADIANS** — decode with `angle_bias=0`, `angle_scale=1` |
| `yolo26n-cls_rk3588.rknn` | classification | 224×224 u8 | rgb | `[1,1000]` with the **softmax IN the graph** — pass `apply_softmax=False` |
| `rtmo_s_dense_640_fp16.rnpu` + `rtmo_s_dcc_8_fp16.rnpu` | multi-person pose, one stage (RTMO-s); open NPU backend only | 640×640 u8 | **bgr**, raw 0..255 | dense: `boxes[1,2000,4]` (x1, y1, x2, y2), `scores[1,2000,1]`, pose vectors `[1,2000,256]`, visibility `[1,2000,17]`; the NMS on the CPU; dcc: 8 kept rows (`[1,8,256]`, box + score `[1,8,5]`, anchor point `[1,8,2]`) → keypoints `[1,8,17,2]`. `rcdl.RtmoPoseEstimator(dense, dcc)` |
| `pp_lcnet_doc_ori_224_fp16.rnpu` | document orientation (PP-LCNet_x1_0_doc_ori); open NPU backend only | 224×224 u8 | rgb | `[1,4]` **softmax in-graph** — pass `apply_softmax=False`; class k = the page turned k × 90° clockwise (turn it back k × 90° counter-clockwise to read) |
| `lvface_t_112_fp16.rnpu` | face recognition (identity), LVFace-T; open NPU backend only | 112×112 u8 | rgb | `[1,512]` embedding, L2-normalised on read-out; the (x−127.5)/127.5 is in the build; the same five-point aligned crop as ArcFace. MIT weights, an alternative to ArcFace's non-commercial ones |
| `pe_core_s16_384_fp16.rnpu` | image embedding (image-text), PE-Core-S16-384; open NPU backend only | 384×384 u8 | rgb, **stretched** | `[1,512]`, unit length on read-out; the (x−127.5)/127.5 is in the build. Pair with `pe_core_s16_384_text_coco80.npy` + `pe_core_s16_384_labels.txt` (the text tower's vectors, computed off the board). Apache-2.0, a smaller alternative to SigLIP B/16 |
| `yolov8n-seg_rk3588.rknn` | instance seg | 640×640 u8 | rgb | 13 outputs: per scale `box(64)`, `cls(80)`, `sum(1)`, `mc(32)` + `proto[1,32,160,160]`, NCHW |
| `yolov8n-pose_rk3588.rknn` | pose | 640×640 u8 | rgb | 4 outputs: per scale **fused** `[1,65,H,W]` = 64 DFL + 1 class, plus `keypoints[1,17,3,8400]` f16. **Sigmoid applied on the CPU.** |
| `yolov8n-obb_rk3588.rknn` | oriented boxes | 640×640 u8 | rgb | 4 outputs: per scale **fused** `[1,79,H,W]` = 64 DFL + 15 DOTA classes, plus `angle[1,1,8400]` (sigmoid in-graph; decode as `(a − 0.25)·π`). **Class sigmoid on the CPU.** |
| `ppocrv4_det_rk3588.rknn` | text detection | DBNet probability map | — | thresholded map → contours → unclipped quads |
| `ppocrv4_rec_rk3588.rknn` | text recognition | CRNN | — | CTC greedy decode against `data/ppocr_keys_*.txt` |
| `ppocr_cls_rk3588.rknn` | text-line direction | 192×48 u8 | **bgr** | `[1,2]` f16, **softmax in-graph**: argmax is the label (0 upright / 1 rotated 180°), its value the score |
| `ppocrv5_det_rk3588.rknn` | text detection | 480×480 u8 | rgb | as the v4 detector; weaker than v4 on labelled pictures — see [which detector to take](#which-text-detector-to-take) |
| `ppocrv5_server_rec_logits_rk3588.rknn` | text recognition | 48×320 **f32** | rgb | `[1,40,18385]` f16 **logits** — the softmax is deliberately NOT in the graph. Decode with `apply_softmax=True`, feed raw 0..255. Needs `data/ppocr_keys_v5_18385.txt` |
| `ppocrv6_medium_rec_logits_rk3588.rknn` | text recognition | 48×320 **f32** | rgb | `[1,40,18710]` f16 logits, same export as v5. The most confident of the three. Needs `data/ppocr_keys_v6_18710.txt` |
| `ppocrv6_medium_det_rk3588.rknn` | text detection | 480×480 u8 | rgb | as the v4/v5 detectors, from the ONNX upstream **publishes** for v6. Decode with PP-OCRv6's own DB thresholds (`bin_thresh=0.2`, `box_thresh=0.45`, `unclip_ratio=1.4`), not the library defaults — see below |
| `siglip_b16_224_fp16_rk3588.rknn` | image embedding (image-text) | 224×224 **f32** | rgb | `[1,768]` f16, unit length. Pair with `siglip_b16_224_text_coco80.npy` + `..._labels.txt`. **Float on measurement — int8 names nothing** |
| `ppseg_rk3588.rknn` | semantic seg | 512×512 u8 | rgb | `[1,19,512,512]` NCHW int8 **logits** (PP-LiteSeg, Cityscapes 19 classes) — argmax on the CPU |
| `retinaface_rk3588.rknn` | face + 5 landmarks | 320×320 u8 | **bgr** | anchor-based SSD head: `boxes[1,4200,4]`, `scores[1,4200,2]` (**softmax in-graph**), `landmarks[1,4200,10]`. 4200 priors = `(40²+20²+10²)×2` from `steps {8,16,32}`, `min_sizes {{16,32},{64,128},{256,512}}`, variances `[0.1, 0.2]` |
| `resnet18_rk3588.rknn` | classification | 224×224 u8 | rgb | `[1,1000]`, softmax on the CPU |
| `depth_anything_v2_vits_308_rk3588.rknn` | monocular depth | 308×308 u8 | rgb | `[1,308,308]` int8 — **relative inverse depth (disparity, big = near)**, no activation. ImageNet mean/std baked into the `.rknn` preprocessing, so the NPU takes raw u8 RGB |
| `depth_anything_v2_vits_rk3588.rknn` | monocular depth | 518×518 u8 | rgb | as above at the network's native resolution; slower **and** less accurate — see below |
| `osnet_x0_25_msmt17_rk3588.rknn` | appearance embedding (person ReID) | 128×256 u8 | rgb | `[1,512]` int8, L2-normalised on read-out. Crops are **squashed, not letterboxed** — see below |
| `xfeat_640x480_i8_rk3588.rknn` | sparse local features | 640×480 **f32** | — (grey) | 3 outputs: `feats[1,64,60,80]`, `keypoints[1,65,60,80]`, `reliability[1,1,60,80]`, all int8 NCHW. **The input is a normalised map, not image bytes** — see below |
| `realesr_general_x4v3_128_fp16_rk3588.rknn` | ×4 super-resolution | 128×128 **f32** | rgb | `[1,3,512,512]` f16 NCHW in [0,1]. Input is float32 **still in 0..255** — the ÷255 is in the model |
| `realesr_general_x4v3_128_i8_rk3588.rknn` | ×4 super-resolution | 128×128 u8 | rgb | as above, int8. ~1.6× faster, 31 dB from the float model — see below |
| `neuflow_v2_512x384_fp16_rk3588.rknn` | dense optical flow | 512×384 ×2 **f32** | **bgr** | `[1,2,384,512]` f16 NCHW, pixels (+u right, +v down). Inputs are 0..255 BGR floats. **Needs a custom operator** — see below |
| `edge_sam_3x_encoder_fp16_rk3588.rknn` | promptable seg — encoder | 1024×1024 **f32** | rgb | `[1,256,64,64]` f16 embedding. Input is float32 in 0..255; SAM's mean/std are folded into the `.rknn` |
| `edge_sam_3x_decoder_fp16_rk3588.rknn` | promptable seg — decoder | embedding + 2 prompt points | — | `scores[1,4]`, `masks[1,4,256,256]` f16 logits. The embedding input is **NHWC** where the encoder's output is NCHW |
| `rtmw_s_133_256x192_fp16_rk3588.rknn` | whole-body pose (133 kpts) | 192×256 **f32** | rgb | `simcc_x[1,133,384]` + `simcc_y[1,133,512]` f16. Top-down: one person per inference. Input is float32 in 0..255 |
| `yoloe_11s_coco80_rk3588.rknn` | open-vocab detection | 640×640 u8 | rgb | 9 outputs, the yolov8n layout with `cls[1,80,H,W]`. The class axis is **80 words chosen at conversion time**; pair it with `yoloe_11s_coco80_rk3588.labels.txt` |
| `yoloe_11s_streetwear_rk3588.rknn` | open-vocab detection | 640×640 u8 | rgb | same head with `cls[1,6,H,W]` — six prompts COCO has no class for. Pair with its own `.labels.txt` |
| `yoloe_11s_coco80_seg_rk3588.rknn` | open-vocab instance seg | 640×640 u8 | rgb | the same checkpoint with the mask branch: 13 outputs, the yolov8n-seg layout. `InstanceSegmenter` reads it unchanged |
| `yolo26n_sem_640_i8_rk3588.rknn` | semantic seg | 640×640 u8 | rgb | `[1,19,80,80]` int8 **logits** (Cityscapes 19, the same taxonomy as PP-LiteSeg) — argmax on the CPU, `segToSource` upscales |
| `yolo26n_sem_640_fp16_rk3588.rknn` | semantic seg | 640×640 **f32** | rgb | the same, float. Reproduces its ONNX to 99.6% of pixels, but its float32 input is off the zero-copy path — see below |
| `yolop_cut_640_i8_rk3588.rknn` | panoptic driving | 640×640 u8 | rgb | 5 outputs: three **anchor-based** raw heads `[1,18,H,W]` (3 priors × (5 + 1 class), NCHW, **unactivated**) + `drivable[1,2,640,640]` + `lane[1,2,640,640]` (sigmoid in-graph). ImageNet mean/std baked in |
| `arcface_r50_112_fp16_rk3588.rknn` | face recognition (identity) | 112×112 **f32** | rgb | `[1,512]` f16 embedding, L2-normalised on read-out. Input is float32 **still in 0..255** — the (x−127.5)/127.5 is in the model. The crop is a **five-point warp**, not a box — see below |
| `yolop_cut_640_fp16_rk3588.rknn` | panoptic driving | 640×640 **f32** | rgb | the same 5 outputs, float. Keeps the lane mask the int8 build blurs — but its float32 input cannot be letterboxed straight into the NPU tensor, so it is off the zero-copy path. See below |

**YOLO26 needs no decoder changes, and that is the whole point of resolving the
head from the model.** Its box branch carries 4 channels where YOLOv8/YOLO11
carry 64, because the DFL is gone; `resolveYoloHead()` reads that off the
signature and reports `plain LTRB` instead of `DFL reg_max=16`. Measured on
`bus.jpg`, all three generations return the same five objects:

| model | detections | infer | postproc |
|---|---|---|---|
| YOLOv8n | 1 bus + 4 people, top score 0.887 | 26 ms | 13 ms |
| YOLO11n | 1 bus + 4 people, top score 0.948 | 33–37 ms | 13–18 ms |
| YOLO26n | 1 bus + 4 people, top score 0.924 | 36–38 ms | **6–8 ms** |

(Per frame over 30 frames after warm-up, two runs; postprocessing is CPU work
and shares the board, hence the ranges.)

Postprocessing roughly halves because there is no DFL to reduce — 8400 cells no
longer need a 4×16 softmax-and-sum each. Inference does **not** improve: YOLO11n
and YOLO26n both run slower than YOLOv8n on this NPU despite fewer FLOPs, which
is worth knowing before treating a newer generation as an upgrade.

The rest of the family follows, with one decoder change and two more export
traps of the same kind:

* **Instance segmentation** needed nothing new. Its prototype branch is built
  from all three feature scales rather than P3 alone, which only matters to the
  export patch. On `bus.jpg` v8n-seg finds the bus and all four people including
  the one cropped by the left edge (0.318); 26n-seg finds the bus and the three
  unambiguous people at 0.84–0.91 and leaves the edge case below threshold.
* **Pose** needed a new keypoint decode, and it is the sharpest trap here.
  YOLOv8/YOLO11 predict the joint offset in HALF cells — `(2*raw + grid) *
  stride` — and **YOLO26 dropped the doubling**: `(raw + grid + 0.5) * stride`.
  Nothing in the tensor says which. Decoded with the older formula, the joints
  land at roughly twice their distance from the cell centre: measured on the two
  clear people in `bus.jpg`, 16 of 16 confident joints sit inside their own
  person's box with `kpt_decode="cell_relative_whole"` and only **5 of 16** with
  `cell_relative` — a skeleton that still draws and is still wrong.
* **Oriented boxes** changed convention: v8 maps its angle through
  `(sigmoid(v) - 0.25) * pi` inside the graph, YOLO26 regresses **radians** and
  applies nothing, so `ObbConfig` gained `angle_scale` (pi for the older
  fraction-of-a-half-turn form, 1 for radians). Decoded with the wrong one the
  boxes still land on the objects, just rotated wrongly — and because rotated
  NMS merges by IoU, even the object COUNT changes. Checked against the
  framework's own angles for `obb.jpg`: all four aircraft agree within 0.12 rad
  with the right convention (comparing modulo pi/2, since RCDL regularises every
  box to w >= h and the reference does not), and the largest is 0.35 rad out
  with v8's.
* **Classification** puts its softmax in the graph, where ResNet-18 emits
  logits. Softmax it a second time and the ARGMAX survives — top-3 remains space
  shuttle, submarine, catamaran — while the score collapses from 0.939 to 0.003
  over 1000 classes. Nothing errors, and a test that only checked the predicted
  class would pass.
* Pose also splits its keypoint branch in two: `cv4` is a feature TRUNK, and the
  joints come from `cv4_kpts` on top of it (`cv4_sigma` is a training-only
  uncertainty). Exporting `cv4` yields its 85 channels, which look exactly like
  17 joints × 5 and decode into a plausible skeleton of nonsense.

Two things about the detection export, both of which produce a plausible-looking
model when got wrong:

* An NMS-free head (`end2end = True`) carries **two** sets of branches — the
  one2many `cv2`/`cv3` used in training and the `one2one_*` pair the model
  actually infers with. Exporting the former gives boxes from a head the
  deployed model does not use. RCDL's build takes the one2one branch and still
  runs NMS, which is a no-op on a duplicate-free head and costs nothing.
* The first attempt here was converted with an **ultralytics too old to know
  YOLO26** (8.3.167). It loaded the checkpoint without complaint into a
  v8-shaped graph, and both PyTorch and the resulting `.rknn` confidently
  reported a *refrigerator* on `bus.jpg`. The conversion chain was correct
  throughout; the source model was not. Check the framework can run the weights
  before converting them.

**PP-OCRv5: the detector ships, the recogniser cannot.** Both were converted
from the PaddleOCR 3.x mobile exports with the same recipes used for v4.

*Detection* is a straight non-regression: 480×480 int8, and on
`data/images/ocr.jpg` it finds the same 16 regions as the v4 build, which yield
the same 15 strings at the same mean confidence. No improvement is demonstrable
on one page, and on labelled pictures it is weaker than v4, see
[which detector to take](#which-text-detector-to-take).

*Recognition* is the interesting failure, and it is a hardware one:

| build | result on the 16 sample lines |
|---|---|
| Paddle fp32 (the original) | 16/16 exact, scores 0.95–0.999 |
| RKNN float16, **toolkit simulator** | matches the original, mean winning probability 0.9997 |
| RKNN float16, **on the NPU** | **1/16 exact**, mean 0.28, characters dropped mid-line |
| RKNN int8 | 0/16, mean 0.21 |
| RKNN int16 | `rknn_run` fails to submit at the first Conv on this driver |

The graph converts correctly — the simulator proves that — and the board still
gets it wrong: fed the identical input tensor, the NPU returns a flattened
softmax (peak 0.47 where the simulator has 1.00) and the argmax at the first
character collapses to the CTC blank. An 18385-class head in float16 is past
what this runtime keeps accurate, and neither quantization escape is open. So
**PP-OCRv4 remains the deployed recogniser**, and at the time this was written
the v5 build was not in the registry at all. This is the sharper form of a lesson already in this file: a model
that compiles, and even one that a simulator reproduces exactly, is not
therefore a model that works.

*(That verdict was later narrowed, and the correction is worth more than the
model — the failing piece is the softmax OP, not the network. See “PP-OCRv5
recognition: the softmax, not the model” below: with the softmax cut out of the
graph the v5 and v6 recognisers both run, and both are registered.)*

**The line crops are fed differently from everything else, and it matters.**
PP-OCR fits a line crop to the model's HEIGHT, caps the width at the input's,
anchors it top-left and pads the remainder — `ocrLineFitWidth()`. Both heads that
take a crop are fitted this way, the direction classifier and the recogniser.
Feed the classifier the centred letterbox the rest of the library uses and,
measured on the 16 lines of `data/images/ocr.jpg`, it drops from **16/16 orientations right (mean
confidence 0.98) to 9/16 upright and 11/16 rotated (0.78)**. Nothing errors; the
model is simply looking at a thin band of text between two thick bars, which is
not what it was trained on.

**The recogniser is fitted the same way, and its failure hides until the crop is
short.** A line wider than the input's aspect ratio (48×320 is 6.7:1, which most
page lines are) is capped at the full width, and there this fit and a plain
stretch are the *same operation* — which is why the whole sample page cannot tell
them apart, and why RCDL fed the recogniser a stretch for as long as it did. Cut
the leading 30% of each line instead (1.5:1 to 5.7:1, ground truth manufactured:
whatever comes back must be a prefix of the full line's reading) and the
difference appears:

| leading fraction of the line | aspect | `fit="pad"` | `fit="stretch"` |
|---|---|---|---|
| 50% | 2.5–9.6:1 | 15 of 15 | 14 of 15 |
| 30% | 1.5–5.7:1 | **15 of 15** | **10 of 15** |
| 20% | 1.0–3.8:1 | 13 of 15 | 8 of 15 |

(PP-OCRv4, the deployed recogniser. PP-OCRv6 is indifferent to the difference —
15/15, 15/15, 11/15 either way. A newer model absorbing a preprocessing error is
not a reason to keep making it.) `fit="pad"` is therefore the default;
`fit="stretch"` and `fit="letterbox"` remain available, and `TextRecognizer`'s
`fit_width` reports what the last crop actually occupied.

One consequence to know about: under a stretch a crop that is not a line at all —
the 17×73 vertical strip on this page — is squashed into an unreadable band and
comes back empty, while under the reference fit it becomes a thin sliver on a
black canvas and comes back with a *hallucinated* character. Neither is right; a
box taller than it is wide is a 90° line that the crop-and-warp step is supposed
to rotate upright, and the board tests skip it as an application would.

The model is `ch_ppocr_mobile_v2.0_cls`, exported to ONNX with paddle2onnx and
quantized int8 against 96 line crops cut out of the sample page by RCDL's own
PP-OCRv4 detector — both orientations, plus a brightness and a blur variant of
each. Validated against the **Paddle fp32 original on the same crops**: on a
held-out split (calibrate on 10 of the 16 lines, measure on the other 6) the
int8 build agrees with Paddle on **100% of labels with a probability MAE of
0.0000 (max 0.0003)**; over all 96 crops, 100% of labels and MAE 0.003. Both
agree with the intended orientation on every line except the 17×73 vertical
strip, which is a column of stacked glyphs rather than a text line and which
both score ~0.6 either way — below the 0.9 flip gate, which is the point of
having one.

**Why the head is in the pipeline at all**: a CTC recogniser fed an upside-down
line does not fail. On this page the rotated lines come back as the empty string
or a single stray bracket at score ≤ 0.6 — the content is gone, with nothing in
the result to say so. With the classifier in front, all of them read exactly as
they do upright.

**RetinaFace wants BGR.** The vendor's Python demo converts BGR→RGB before
inference, but the converted `.rknn` does not behave that way: fed RGB it finds
only one of the two faces in `zidane.jpg` (the second peaks at 0.129, below any
usable threshold); fed BGR it finds both at 0.995 and 0.949. It does not error
and the landmarks do not scatter — it just silently loses most of the recall.
This is exactly the class of thing the "input channel order" column exists for.

**OSNet crops are squashed, never letterboxed.** A ReID tower is trained on
detection crops resized straight to 128×256, aspect ratio thrown away. Feeding
it an aspect-preserving letterbox instead puts grey bars in an input that has
never seen any, and the failure is quiet: the vectors still come out unit-length
and still look like embeddings, they are just less separable. `ImageEmbedder`
squashes for this reason and returns no `LetterboxInfo` — an embedding has no
coordinates, so there is no geometry to invert.

Measured on the four people in `bus.jpg`, int8, 13.5 ms per crop (9.9 ms of it
NPU):

| Pair | Cosine |
|---|---|
| Different people | 0.38 – 0.47 |
| Same person, crop 4% tighter | 0.960 |
| Same person, from a 2× upscaled frame | 0.993 |

Against the fp32 ONNX on the same crops, the int8 vectors land at cosine 0.9922
(min 0.9874) and preserve the pairwise-similarity structure (Pearson 0.9928,
largest single similarity shifted by 0.027). As the header in `tasks/embedding.h`
warns, an int8 embedding is coarser than the float model's, so **any similarity
threshold must be measured with the same quantized model** rather than taken
from a paper.

**Depth-Anything-V2-Small emits disparity, not depth.** The head is relative
*inverse* depth: large values are near, the scale is arbitrary, and the only
sensible presentation is the per-frame min-max normalise `DepthConfig::normalize`
does by default. `DepthConfig::inverse` turns it back into a depth if you want
one; leave it off for visualisation, because disparity is what the network was
trained to be smooth in. There is no metric build of this model — do not read
its output as distance.

**The 308×308 build beats the native 518×518 one on both axes.** This is
counter-intuitive enough to be worth the measurement. Against the untouched fp32
ONNX run on the *identical* letterboxed input:

| Build | Frame (end to end) | NPU / CPU split | cosine vs fp32 | Spearman | normalised MAE |
|---|---|---|---|---|---|
| 518×518 | 963 ms | 681 / 252 ms | 0.9839 | 0.9717 | 0.080 |
| **308×308** | **330 ms** | **142 / 108 ms** | **0.9894** | **0.9951** | **0.059** |

The speed comes from ViT attention, which is quadratic in token count
(37² → 22² patches). The *accuracy* is the surprise: fewer, larger patches
quantize better here, so the smaller build is the one the tests and examples
use. The 518 build stays in the registry for anyone who needs the native
resolution.

Two further measured facts about this model:

* **A quarter of the frame is CPU, and it is the DPT head's upsamples.** Five
  `Resize` layers run on the CPU because they are `mode=linear` with
  `coordinate_transformation_mode=align_corners`, which RKNPU2 has no NPU
  implementation for. Rewriting them to `half_pixel` in the ONNX does move four
  of the five onto the NPU (330 → 290 ms), but it costs real accuracy —
  cosine 0.9894 → 0.9742, Spearman 0.9951 → 0.9648 — so **it is not what ships**.
  The fifth resize is a 1.75× scale that is structural to the DPT head at any
  input size, and no NPU path exists for it.
* **int8 compresses the top of the range.** On `bus.jpg` the fp32 reference
  spans [0.06, 8.51] where the NPU gives [0.00, 6.68]. Rank order is what
  survives quantization (Spearman 0.995), absolute values are not — another
  reason the decoder normalises per frame.

**The letterbox padding gets a depth too.** The model sees a square canvas, so a
non-square frame arrives padded, and the network happily predicts depth for the
grey bars. `DepthEstimator::postprocess(lb)` projects only the real image region
back onto the frame, which is why the normalised map does not reach 1.0 when the
brightest disparity landed in the padding.

**Note the pose and OBB exports differ structurally from detection**: they
concatenate the box and class channels into one tensor per scale, and they do
*not* fold the class sigmoid into the graph. That is not a quirk of one export —
it is what the vendor's own reference implementation reads — so the decoders
support both the fused and the separate-branch shapes and choose from the
model's output signature.

**XFeat's input is not an image, and the Engine has to be told.** The reference
graph starts with a channel mean and an InstanceNorm — a per-image, data-dependent
statistic, and exactly the thing int8 quantizes badly — so the exported graph
begins one step later and takes the normalised map, roughly ±3, as float. A
quantized RKNN input is normally presented to the runtime as u8 image bytes, and
that path has **no negative range at all**: half of this map would clip to the
zero point, and the head would still return keypoints that look like keypoints.
So the Engine is opened with `float_inputs = {0}` (Python: `float_inputs=[0]`),
and `FeatureExtractor` refuses to construct on an Engine that was not:

```python
engine = rcdl.Engine("models/xfeat_640x480_i8_rk3588.rknn", float_inputs=[0])
ex = engine.feature_extractor()
```

**int8 is measured equivalent to float here**, which is a per-model finding and
not a rule (see the PP-OCRv5 recogniser above for the opposite). Optical flow is
the standard cautionary tale for feature-space models in int8; this one is fine.
Scoring uses ground truth that can be *manufactured*: rotate a photograph 12°,
scale it 0.85 and shift it, and the correct correspondence for every keypoint is
where the warp puts it.

| Build | keypoints | matches | within 3 px | median error |
|---|---|---|---|---|
| ONNX float (CPU) | 4096 + 4096 | 2192 | 77.4% | 1.35 px |
| RKNN int8, toolkit simulator | 4096 + 4096 | 2022 | 77.5% | 1.34 px |
| **RKNN int8, on the NPU** | 4096 + 4096 | 2033 | **76.6%** | **1.36 px** |

Descriptors from the int8 build reach cosine 0.9978 (min 0.9910) against the
float model's, on the 3348 of 4096 keypoints both builds detected at the same
pixel. The control that makes the match count mean something: the same extractor
on two *different* scenes finds 69 mutual matches where the warped pair finds
2033.

Cost, on `bus.jpg` at 640×480:

| Stage | Time |
|---|---|
| extract (CPU preproc + NPU + CPU decode) | 56–85 ms, of which 35 ms is `rknn_run` |
| match, 4096 × 4096 × 64-d | 213–243 ms with 8 threads (824 ms single-threaded) |

**Matching, not inference, is the budget.** It is `O(|a|·|b|·64)` — about 10⁹
multiply-adds at the reference `top_k` of 4096 — so `XfeatConfig::top_k` is the
knob that decides whether a pair costs milliseconds or a quarter second. It is
not free accuracy-wise: dropping to `top_k = 1024` cut matching to 72 ms but the
known-warp agreement fell to 62.7%, because the highest-scoring points are also
the most repetitive ones.

**Dense optical flow is not in the registry, and the reason is the runtime.**
NeuFlow v2 converts cleanly (the toolkit's simulator reproduces the float ONNX to
0.03 px on known shifts), but its correlation lookups are `GridSample`, which
**librknnrt 2.3.2 on this board does not implement at all** — not on the NPU and
not on its CPU fallback list. The toolkit lowers the op as a generic CPU node
without complaint; the runtime then reports `Unsupport CPU op: GridSample` and
**`rknn_init` segfaults**, so this is not something a caller can catch. The
supported route is a custom operator (`rknn_register_custom_ops`, declared at
conversion time), which is a piece of work RCDL has not done yet.

**Super-resolution: the input is 0..255 in both builds, and one of them is
float.** The `÷255` is folded into the `.rknn` by the toolkit's `std_values`, so
a quantized build takes plain u8 bytes and a float build takes *float32 of the
same numbers*. Handing the float build 0..1 — the obvious guess — produces a
dark, low-contrast image that still looks like an upscale: **7.3 dB against the
reference, where the correct range gives 63.2 dB**. `SuperResolver` writes
whichever type the Engine reports, so this only bites callers driving the Engine
by hand.

**Judge it by edge energy, not PSNR.** Real-ESRGAN Compact is trained
perceptually: it invents plausible texture rather than the blur that minimises
squared error, so it scores *below* a bicubic resize on PSNR against the ground
truth while looking obviously sharper. Measured over six ×4 downscale/upscale
pairs:

| | vs the original (PSNR) | mean gradient magnitude |
|---|---|---|
| bicubic ×4 | 28.35 dB | 40.5 |
| **the model** | **24.55 dB** | **55.3** |
| the original | — | 62.3 |

So PSNR is the right tool for one job only — comparing a build against the float
model it came from — and that is where the two builds differ:

| build | agreement with the float ONNX | edge energy | one 128×128 tile |
|---|---|---|---|
| **fp16** (default) | **63.2 dB** | 55.3 (as the float model) | 70–82 ms |
| int8 | 31.5 dB | 66.4 — *past the original's 62.3* | 40–53 ms |

The int8 build's extra edge energy is not detail, it is quantization noise
landing on edges. It is registered because 1.6× matters for some uses, but the
default is fp16, and this is a per-model finding: XFeat's int8 build is
indistinguishable from its float one.

Tiling cost is linear and inference dominates: a 480×270 source is 15 tiles and
1237 ms in fp16 (796 ms int8) end to end.

**Optical flow needs an operator this runtime does not have, and that is worth
reading before converting any warping network.** NeuFlow v2 — like every
correlation-based flow model — warps features by the current estimate, which is
a `GridSample`. librknnrt 2.3.2 implements that op **nowhere**: not on the NPU,
and not on its own CPU fallback list. The toolkit lowers it to a generic CPU
node with one line in the conversion log, and the runtime then prints
`Unsupport CPU op: GridSample` and **segfaults inside `rknn_init`** — before a
caller has a handle to guard, so there is nothing to catch.

The supported route is a custom operator, and it is two halves:

* at conversion, the ONNX nodes are renamed to a `cst`-prefixed type and
  declared with the toolkit's `reg_custom_op` (which also wants a numpy
  implementation, for its own shape inference and simulation);
* at run time, `rknn_register_custom_ops` supplies the real kernel — which RCDL
  does for you in `backend/custom_ops.h`, unconditionally, because registering a
  type the model does not use costs nothing.

With the declaration the same graph loads cleanly; without the registration it
loads and fails at `rknn_run` with `has no custom delegate`, which is at least
an error. Two details cost an afternoon between them and are in the code: the
runtime returns operator attributes as **quoted text** (`"bilinear"`, and an int
attribute can arrive the same way), and it labels the sampling grid NCHW while
laying it out as ONNX defines it — so the shape, not the `fmt` field, says
whether the coordinate pairs are interleaved.

**Then the accuracy, which is where the simulator is not the board.** Flow can be
scored against manufactured ground truth: move a window across a photograph and
the answer is that constant; rotate the frame and the answer is a field that
varies across it but is still known at every pixel.

| | static pair | 2–16 px shifts | 3° rotation |
|---|---|---|---|
| ONNX float (CPU) | 0.026 px | 0.03–0.10 px | 0.145 px |
| RKNN fp16, toolkit simulator | 0.031 px | 0.04–0.08 px | 0.145 px |
| **RKNN fp16, on the NPU** | **0.105 px** | **0.10–0.13 px** | **0.751 px** |

The kernel is not the difference: dumped from a real call, RCDL's C++ GridSample
reproduces a numpy reference to 4.6e-06. The simulator simply does not model the
NPU's fp16 arithmetic, and a correlation-softmax over hundreds of candidates is
where that shows. A uniform shift barely notices — every pixel is displaced
alike — which is exactly why the rotation is in the test suite.

**It is correct, not fast: about 1.4 s a frame.** Each of the nine GridSample
calls sits between two NPU subgraphs, so the whole correlation volume (37 MB at
the 1/8 scale) crosses the CPU boundary every time. That is the price of the
capability on this runtime, not a property of the network.

**Promptable segmentation is two models, and the split is the API.** EdgeSAM's
encoder runs once per frame (~350 ms at 1024×1024) and every prompt after it is
a decoder pass (~140 ms) against the same embedding. A caller that re-encodes
per prompt pays three times over for nothing.

**Both halves are float, on measurement.** The int8 encoder converts and runs and
looks fine on large objects, and is not usable:

| prompt | float mask | int8 mask | IoU vs float |
|---|---|---|---|
| box around the bus | 28.7% of the frame | 15.8% | 0.53 |
| box around a person | 2.36% | 2.50% | 0.72 |
| box around another person | 5.23% | 4.67% | 0.82 |
| **a click** | **3.50%** | **0.07%** | **0.02** |

The click is the one that settles it: the mask does not degrade, it disappears.
An embedding feeding a second network is not a classifier — nothing downstream
re-normalises what quantization moved — so the int8 build stays recipe-only
rather than shipping as a trap. The fp16 encoder reproduces the float ONNX at
0.997–0.9997 mask IoU.

Three details the code carries so a caller does not have to:

* **The embedding has to be transposed between the two models.** The encoder
  emits `[1,256,64,64]` NCHW and the decoder's embedding input is reported NHWC.
  Passing the planar buffer straight across satisfies every shape check and
  produces masks that are simply wrong.
* **The prompt convention is SAM's**: a box is two points labelled 2 and 3, a
  click is one point labelled 1 (or 0 for background) padded with a `(0,0)` point
  labelled −1. That padding is why one fixed-shape export serves both.
* **The padding value is not arbitrary.** SAM pads with zero *after* its own
  normalisation, which corresponds to a pixel value at the channel mean (~124);
  RCDL's default 114 lands within a fifth of a standard deviation of that, so the
  band reads as neutral either way. RCDL also centres the image where SAM pins it
  top-left — the geometry goes through `LetterboxInfo` in both directions, so
  what changes is where the padding sits, not what the model sees of the object.

The check that makes the masks mean something is a **second model**: prompted
with yolov8n's bus box, EdgeSAM's mask agrees with yolov8n-seg's bus mask at
**IoU 0.944**, while filling only 74% of the prompt box — so it is segmenting the
bus, not returning the rectangle it was given.

**Whole-body pose is top-down, and its two conventions are both invisible in the
tensor.** RTMW is handed one person's box and returns the COCO-WholeBody 133 (17
body, 6 feet, 68 face, 21 per hand) as a SimCC pair — two 1-D distributions per
joint rather than a heatmap.

* **The crop** is the box padded by **1.25** and then grown to the model's 3:4
  aspect on whichever axis is short — never cropped to fit, because that is
  exactly where the hands and feet are. Measured on the same person, dropping the
  padding to 1.0 moves the median joint 1.7 px and costs score (0.794 → 0.777).
* **The split ratio is 2**: SimCC bins are two per input pixel. Decoding as one
  puts the whole skeleton at twice its offset inside the crop — still a person,
  smaller and in the corner.

**Float again, and for a third distinct reason.** The int8 build agrees with the
float one on easy crops (median 1.1–1.2 px) and collapses on hard ones: a
backlit person keeps **22 of 133** joints above threshold instead of 133, and a
partly-occluded one 65 of 131, with 95th-percentile errors of 10–70 px. A 1-D
argmax over 384 bins is a *decision*, and quantization noise moves decisions —
the same shape of failure as the semantic-segmentation argmax, not the graceful
blur that quantization gives a regression head.

The check that makes 133 points mean something is the plain pose head: the first
17 of the whole-body layout are the COCO body joints in the same order, so
yolov8n-pose — bottom-up, separately trained — answers the same question.
Measured on the largest person in `bus.jpg`: **median 5.2 px over 16 shared
joints on a 541 px person** (~1% of the diagonal). The other 116 are checked
structurally: the 68 face landmarks cluster within 4 px of the nose and each hand
cluster sits at its own wrist, which is what catches a mis-sliced layout that a
body-only comparison cannot see.

### Open-vocabulary detection is a conversion-time vocabulary

YOLOE is open-vocabulary because its classification branch compares an image
embedding against a CLIP **text** embedding of each prompt. That comparison is
the part that does not belong on an NPU: it needs a 600 MB text encoder and a
tensor of words. So the text encoder runs once on the conversion host and its
output is folded into the classification convolution. What reaches the board is
an ordinary anchor-free head with one class channel per word — **`resolveYoloHead`
reports the same `DFL reg_max=16` layout as yolov8n and the decoder needs no new
code at all.**

The consequence is that **the vocabulary is a conversion-time parameter, not a
runtime one**: different words mean a different `.rknn`. All that survives into
the runtime is the class_id → prompt mapping, which is `rcdl::LabelMap` (one
prompt per line, kept beside the model as `<model>.labels.txt`).

Because a stale labels file moves no box and changes no score — it only *renames*
every result, and a build with one word removed shifts every name after it by one
— `LabelMap::requireSize()` checks the table against the class count the model
declares. Use it; the failure it catches is otherwise invisible.

Two builds ship, from the same checkpoint:

| build | vocabulary | on `bus.jpg` |
|---|---|---|
| `..._coco80` | the COCO-80 names | 1 bus + 4 people, bus box within **IoU 0.906** of yolov8n's |
| `..._streetwear` | `sneakers`, `jeans`, `hoodie`, `sunglasses`, `license plate`, `street lamp` | **4 pairs of sneakers** (0.51–0.77), each at the feet of a person yolov8n found |

The second build is the one that shows the vocabulary is load-bearing rather
than decorative: `sneakers` is not a COCO class and no class id of the first
build can express it. Not every prompt works — `wheel`, `window`, `door` and
`tree` returned nothing at all on the same frame, so a vocabulary is worth
measuring on real frames before it is shipped.

int8 costs nothing measurable here. Against the float ONNX on `bus.jpg`, both
builds reproduce **every** detection with the same word at IoU > 0.7 (6/6 and
5/5); the int8 COCO build adds one spurious 6×20 px `tie` at 0.295.

### YOLOP: the published export compiles into a model that finds nothing

The published ONNX ends the detection branch with the decode itself — grid
arithmetic assembled out of `ScatterND` writes, producing one ready-made
`[1, 25200, 6]` tensor. It compiles without a single error, and what comes back
has its **objectness and class columns never written**: only the coordinate
columns carry data, so a detector reading it finds zero objects at every
threshold down to 0.01. Nothing reports a problem.

The usable build (`_cut`) stops the graph at the three head convolutions and
does the arithmetic on the CPU (`rcdl::decodeYoloV5Anchor`). It is cheap — three
small tensors, no dependency on how many objects are in the frame — and it was
checked against the published export's own in-graph decode at conversion time:
**max absolute difference 6.1e-05 over all 25200 candidates.**

The cut also has to happen before the *reshape* inside `Detect.forward`, which
permutes each head to `[1, na, H, W, no]`. The convolution's own output,
`[1, na*(5+nc), H, W]`, is what the decoder reads.

**This is the only anchor-BASED head in the library.** Everything else decodes
anchor-free LTRB, where a cell predicts distances to the four box edges. Here a
cell carries one prediction per prior box, and the box is an offset from the cell
times a multiplier on that prior — so **the priors are part of the model, not a
tuning knob**. Decoding the same tensors with unit priors on the board gives 128
boxes of median area 12 px² where the correct set gives 18 of median 3554 px²,
and none of them lands on a vehicle. The prior set is:

```
stride  8 : (3,9)   (5,11)  (4,20)
stride 16 : (7,18)  (6,39)  (12,31)
stride 32 : (19,50) (38,81) (68,157)      # model-input PIXELS, not stride units
```

The two segmentation outputs are ordinary 2-class logit volumes: decode them
with `Segmenter` bound to outputs 3 and 4, off the same inference.

**Quantization: the lane mask is what to measure, and the usual metric cannot
see it.** Running both shipped builds on the board over the same letterboxed
canvas — int8 through the normal path, fp16 fed a float tensor by hand:

| head | int8 vs fp16 agreement | int8 vs fp16 IoU |
|---|---|---|
| drivable area | 99.73% | 0.975 |
| lane lines | **99.76%** | **0.762** |

Those two lane numbers are the same mask. Pixel accuracy says the builds agree
almost perfectly; IoU says a quarter of the structure is somewhere else. Lane
lines are 1% of the frame, so agreement is dominated by the 99% that is
correctly *not* a lane. **On a sparse structure, score IoU, not agreement.**
Detection is insensitive by comparison: both builds find 18 vehicles, and 7 of 7
of yolov8n's vehicles on the same frame are matched at IoU 0.65–0.95.

**`quantized_algorithm="mmse"` is load-bearing for this model, and only the lane
head shows it.** Against the float ONNX on `cityscapes.png` — held out of the
calibration set, which is six dashcam frames plus brightness, mirror and zoom
variants:

| int8 build | drivable IoU | lane IoU | lane pixels (float: 4386) | components (float: 88) |
|---|---|---|---|---|
| default (`normal`) | 0.905 | **0.610** | 5327 | 68 |
| `mmse` | 0.982 | **0.814** | 4245 | 50 |

The default build's lane mask is not jittering at the boundary — dilating both
masks by a pixel only moves 0.610 to 0.639 — it paints 21% more lane pixels in
fewer connected components: thicker, blobbier, fewer distinct lines. `mmse`
costs about an hour of conversion time on this graph and lands within 3% of the
float model's lane pixel count. Detection and drivable area barely move either
way, so a model scored on boxes alone would have shipped the worse build.

(The simulator put the `mmse` lane IoU at 0.814 where the board measures 0.762
against fp16. Different comparison and different arithmetic — the board is the
number that counts. Same lesson as the PP-OCRv5 recogniser below.)

int8 is what the tests and benchmarks use, for a hardware reason rather than an
accuracy one: **the fp16 build's input is float32, so it cannot be letterboxed
straight into the NPU tensor** — `engineInputView` takes u8 image bytes, which is
the whole zero-copy VPU → RGA → NPU path. The fp16 build does run on the board,
fed a float32 tensor still in 0..255, and that is how the table above was
measured. If lane geometry is what a deployment needs rather than drivable area
and vehicles, take it and pay for the CPU input pass.

### A second image-text model: PE-Core-S16

Meta's Perception Encoder PE-Core-S16-384 (Apache-2.0, April 2025) is a
ViT-S/16 image tower at 384 with 2-D rotary positions and attention pooling.
Its fp16 build runs through the same `embedder()` as SigLIP, with a text
table its own text tower computed off the board for the same 80 COCO names.

Against the float model on 23 images (20 COCO, bus, bird, the space
shuttle), the embeddings agree to a cosine of 0.99991 on average (0.99981
at worst). Every image's best COCO name is the float model's.

It names bus.jpg `bus` (+0.30, next +0.23), bird.jpg `bird` and the shuttle
`airplane`.

It takes 167 ms on one core of an RK3588 and 143 ms on three. The rotary
positions and the per-head splits around them run on the CPU (90 conversions
each way). On the NPU's side the attention is ready for them, but the
compiler does not yet place a rotary embedding there.

### Face recognition: the crop is the model contract

An identity embedding is not computed on the detector's box. Every ArcFace-family
model is trained on a crop in a fixed canonical pose — the five landmarks mapped
onto a template so the eyes land on the same pixels for every face the network
ever sees. Hand it the bounding box instead and it still returns a 512-d unit
vector that still compares. It is just a worse one, and nothing says so.

That is now measured rather than asserted. Taking one face from `zidane.jpg`:

| what it is compared against | cosine |
|---|---|
| itself, rotated ±8°, scaled 0.85, dimmed, blurred, JPEG q40 | **0.980 – 0.999** |
| itself, **box-cropped instead of five-point aligned** | **0.493** |
| the three other (different) people in the samples | −0.10 – +0.08 |

LVFace-T (`lvface_t_112_fp16.rnpu`, ByteDance, ICCV 2025) takes the same crop
through the same `face_recognizer()`; its weights are MIT, where ArcFace's are
for non-commercial research. Its fp16 build agrees with the float model to a
cosine of 0.99994 on average over 15 aligned faces (0.99989 at worst). The
pairwise similarities move by at most 0.003. The four different people in the
samples score at most +0.08 against each other, and the same face through
those nuisances at least 0.996. It takes 20 ms on one core of an RK3588.

The box crop keeps enough to look plausible and loses half the identity. That is
why `FaceRecognizer` owns the warp instead of handing the caller a matrix: the
template, the output size, the channel order and whether the model wants bytes
or floats are all model contract, and a caller-side warp is where they get lost.
`faceAlignTransform()` is still public for a caller that wants to warp with
something else — `cv2.warpAffine` with that matrix agrees with the internal
resampler to cosine 0.982–0.999.

**Which is the more interesting number here, because it is larger than the
quantization error.** On an identical crop the fp16 build reproduces the fp32
ONNX to **cosine 1.00000** on all four faces. So on this network the choice of
*resampler* moves the embedding more than fp16 does — and it moves it most on
the small, low-resolution faces (0.982 on the `bus.jpg` pair against 0.9988 on
the large `zidane.jpg` ones), which is where a recognition system is already
weakest.

**Float for a data reason, not an accuracy one.** int8 would need a calibration
set of aligned 112×112 crops, and bcdl's experience is that this exact network
calibrated on centre crops is a different model whose published accuracy does
not apply. This repo carries four faces, all different people — not a
calibration set. fp16 needs none, so it is the build that can be made and
measured here; int8 stays open until there is licensed aligned-crop data.

**What is NOT established here.** The 0.980–0.999 figures come from *nuisance
transforms of one photograph*, which is the same identity by construction. They
are not two genuinely different pictures of one person — different pose,
lighting, expression, age — where published ArcFace cosines are far lower and
where an operating threshold would actually have to be chosen. This repo has no
such pair and cannot acquire one without redistributing photographs of an
identifiable person. What the numbers above do establish is that the embedding
separates identities, is stable under nuisance, and depends on the alignment.
Stage your own pairs (gitignored, never committed) to pick a threshold.

### A second semantic model, and what a calibration domain is worth

YOLO26n-sem predicts the **same 19 Cityscapes classes** as PP-LiteSeg, which is
the point: two independently trained models over one taxonomy can each check the
other, which no single model's "that looks like a street" ever can. On
`cityscapes.png` they label **92.1% of pixels identically**, road at IoU 0.967,
and their class mixes agree to within a point (road 41% both, vegetation 30%
against 31%). It is also **2.3x faster** — 21 ms of NPU against 45.

It is exported as LOGITS at `[1,19,80,80]`. Ultralytics' ONNX export bakes the
class reduction in and returns a `[1,H,W]` map, which is a sensible default and
the wrong one here: `Segmenter` already argmaxes a logit volume, so logits mean
PP-LiteSeg and this decode through the same path with no new code — and an
argmax inside the graph cannot be scored against anything. The usual argument for
baking it (an 80x smaller device-to-host copy) also disappears once the 8x
upsample is dropped: 19x80x80 is 121k values, smaller than the baked
full-resolution map, and `segToSource` does the upscale on the label map exactly
as it does for PP-LiteSeg.

**The calibration set is dashcam frames, not the COCO subset the other YOLO
builds use, and that choice is most of the accuracy.** bcdl measured an int8
build of this network agreeing with its float model on 61% of pixel decisions
while passing every per-tensor cosine gate — a dense 19-way argmax is a decision,
and one aggregate cosine cannot see a decision boundary move. Their fix was
calibration domain rather than bit width. Calibrated here on street scenes shot
from a car (`cityscapes.png` held out of that set):

| build | pixel agreement vs float | mIoU vs float | classes found |
|---|---|---|---|
| int8, dashcam calibration | **91.8%** | 0.746 | 10 of 11 |
| fp16 | 99.6% | 0.987 | 11 of 11 |

Read the mIoU next to the agreement: 91.8% of pixels is dominated by road and
building, and 0.746 mIoU is where the cost actually sits — on the thin and rare
classes, one of which int8 stops finding altogether. Worth putting beside the
cross-model number: int8 differs from its OWN float model by about as much
(8.2% of pixels) as PP-LiteSeg differs from it (7.9%). The quantization error on
this head is the size of the difference between two different networks.

int8 is what ships and what the tests use, because its u8 input is the zero-copy
VPU → RGA → NPU path and the fp16 build's float32 input is not — the same trade
as the YOLOP builds above, and `Segmenter` refuses the float build at
construction rather than quantizing the caller's frame behind their back.

### The open-vocabulary mask branch needed no decoder either

Exporting YOLOE's mask branch alongside the detection head gives 13 outputs,
which is exactly the yolov8n-seg layout, so `InstanceSegmenter` reads it with no
changes — the same result the detection build gave, one head further on. Checked
against a separately trained closed-vocabulary model on the same frame: all 5 of
yolov8n-seg's instances matched at **IoU 0.76–0.98**, with masks covering 32–86%
of their boxes.

### PP-OCRv5 recognition: the softmax, not the model

This one was written off twice before it was understood, and the correction is
worth more than the model. Two independently exported v5 recognisers — the
mobile one and the server one bcdl ships — each reproduced their Paddle reference
value-for-value in the toolkit simulator and then read **1 line of 16** on the
board, every line starting correctly and stopping after two or three characters.
The obvious reading was that an 18385-class head does not survive this runtime.

The obvious reading was too broad. Looking at the raw output rather than the
decoded text:

| head | classes | per-timestep sum | peak |
|---|---|---|---|
| PP-OCRv4 rec | 6625 | exactly 1.00 | confident |
| PP-OCRv5 rec | 18385 | **0.64 – 1.00** | **0.00 – 0.40** |

A softmax whose output does not sum to one is not a model that has learned the
wrong thing — it is an operator that has been computed wrong. **The failing piece
is the 18385-way softmax op**, not the network in front of it, and CTC decoding
never needed it: the argmax is invariant under softmax, which only changes what
the confidence MEANS.

So the export re-points the graph output at the softmax's input and emits
**logits**, which land in [-42, +23] and are comfortably inside f16. The softmax
moves to the CPU, for the score alone (`OcrRecConfig::apply_softmax`, a flag the
header already carried for exactly this case). On the sample page:

| recogniser | lines read | mean confidence | strings identical to v4 |
|---|---|---|---|
| PP-OCRv4 (default) | 15 of 16 | 0.661 | — |
| PP-OCRv5 server, logits | 15 of 16 | **0.928** | **15 of 16** |

The single disagreement is one character deep in a small-print ingredient list
(泛酸 against 泛醌). v5 is the more confident model and stays a registered
alternative rather than the default, because it is 88 ms against v4's 36 and
44 MB against v4's 8.

Feed it **raw 0..255** (`input_scale=1`, `input_shift=0`) in RGB: the mean/std is
folded into the `.rknn`, and `BoundRecognizer`'s default of `pixel/255` is for
builds that carry no normalization of their own.

**The general lesson is about where a lost cause gets declared.** "The board
cannot run this model" and "the board cannot run this one operator" look
identical from the decoded output, and only the second one is fixable. The
distinguishing evidence took one measurement — does each timestep still sum to
one — and it was available the whole time.

### An image-text pair with only one tower on the board

SigLIP is two towers, and only one of them has anything to do per frame: once
the label set is chosen the text side is a fixed table. So it runs on the
conversion host, exactly as YOLOE's CLIP text encoder does, and what reaches the
board is an ordinary image encoder. Zero-shot classification is then a dot
product against that table — `ImageEmbedder` plus `cosineSimilarity`, both of
which already existed.

The shipped table is COCO-80 through SigLIP's own prompt form (`a photo of a
{name}.`, which scores measurably better than a bare noun). Regenerating it for
another vocabulary is a host-side script, not a conversion.

| frame | top-3 |
|---|---|
| `bus.jpg` | **bus +0.092**, car +0.040, train +0.031 |
| `bird.jpg` | **bird +0.080**, kite +0.016, elephant +0.010 |
| `space_shuttle_224.jpg` | **airplane +0.055**, boat +0.034, car +0.021 |

**Float, and this is the sharpest int8 failure in this registry.** The int8 build
compiles, runs, and returns well-formed unit vectors — and every label lands
within noise of every other: `bus.jpg` comes back as `skateboard +0.005` with
`suitcase` and `handbag` a thousandth behind. Nothing errors, the vectors are
still unit length, and the whole embedding space has collapsed. This is what a
ViT does under PTQ, and it is what bcdl recorded for a 24-layer ViT-L. Both
builds exist; only fp16 is registered, and a board test pins the int8 contrast so
the claim stays checkable.

Because the float build's input is float32, `ImageEmbedder` now stages the crop
through a host buffer and widens it rather than refusing — one class serving both
input types, which matters precisely because the models that most need a float
build (image-text towers, ViTs) are the ones int8 ruins.

### Chinese-CLIP: the text side is a query, not a table

SigLIP's zero-shot table answers one vocabulary. When the search the caller
wants is free Chinese text against event snapshots — "没有戴安全帽的人" against
a gallery of crops — the vocabulary changes per query list, and Chinese-CLIP
ViT-B/16 (OFA-Sys, Apache-2.0, trained on ~200 million Chinese image-text
pairs) is the lightest pair of towers for it: the image tower
converts like any retrieval tower, and the text tower is 12 BERT-base layers
whose vectors come out as a table per query list, from
`scripts/chinese_clip_queries.py`, so the board keeps running exactly one
model — the same shape as SigLIP, except the table is generated, not shipped.

    python scripts/chinese_clip_export.py WEIGHTS OUT   # torch + transformers
    PYTHONPATH=scripts python -m rnpu OUT/chinese_clip_b16_image_224.onnx \
        chinese_clip_b16_image_224_fp16.rnpu --precision fp16 \
        --input-type u8 --shape 1,3,224,224 \
        --sample OUT/chinese_clip_b16_image_sample.npz
    PYTHONPATH=scripts python -m rnpu OUT/chinese_clip_b16_text_layers.onnx \
        chinese_clip_b16_text_layers_fp16.rnpu --precision fp16 \
        --plain-inputs --shape 1,52,768 \
        --sample OUT/chinese_clip_b16_text_sample.npz

The image tower is 184 MB fp16 and takes a squashed 224x224 u8 RGB frame into
`engine.embedder()` — no new task class, the SigLIP path unchanged. The text
build starts at the token embeddings (`[1,52,768]`, the word-embedding Gather
stays wherever the tokenizer runs, so the board needs no token-id input) and
is 176 MB fp16. Both compile clean: attention fused per head, softmax along
the token axis, no legalisation surprises. int8 is not part of this export —
the image tower is a ViT, and SigLIP's int8 collapse above is exactly its
failure mode.

Measured on an RK3588 (RCDL 0.13.0 bindings, 2026-12-31): the image tower
lands cosine 1.0000 against the f32 ONNX reference on four test frames at
102–129 ms each; the text tower lands 0.999–1.000 against its reference on
ten queries; the end-to-end search — board image vectors against board text
vectors — ranks `bus.jpg` under `一辆公交车` and `bird.jpg` under `一只鸟`.

The tokenizer no longer needs the host, and needs no torch anywhere:
`scripts/chinese_clip_tokenizer.py` re-implements BERT's basic + WordPiece
pipeline in pure python over the same vocab.txt — CJK chars spaced out,
lowercase, NFD accent stripping, punctuation split, greedy longest match —
byte-identical to transformers 4.57 on every query tested (Chinese, mixed
English, fullwidth, punctuation, digits). On the board it feeds the
word-embedding table (`emb_table.npy`, 61 MB fp32) into the fp16 tower
directly: ten queries encoded on-board in ~420 ms total, vectors cosine
0.9988–0.9993 against the host-built table, same top-1 on every image.
The host query-table script has the same torch-free path (`--vocab-txt` +
`--emb-table` + `--text-onnx`, onnxruntime for the tower), so a vocabulary
refresh is possible on any machine.

The W8 text build was tried and rejected (2026-01-01). The 12-layer tower
compiles to 92 MB int8 (`--precision int8 --int8-linear`, 58-query
calibration set from the same script, rknn-toolkit dataset format: one
`.npy` per line), but the embedding direction drifts: cosine against the
f32 reference is 0.63–0.70 (minmax), 0.65–0.71 with `--calib-method mse`,
and `--bias-correct 8` changes nothing — the same collapse class as SigLIP's
int8, 12 transformer layers of rounding accumulated into a unit-length
vector. Core retrieval survived (bus→公交车, bird→鸟) but two of four images
re-ordered their top-1, which a snapshot search cannot ship. The text tower
stays fp16 at 176 MB; on an 8 GB board the fp16 pair plus word-embedding
table (≈420 MB resident) fits, and the mixed `--fp16-ops` route exists but
its leave-one-out search alone took over 30 minutes without finishing —
not worth the compile for, at best, tens of MB saved.

### EmbeddingGemma 2: a text tower that runs, and an image side that is another model

The survey's next candidate after Chinese-CLIP was EmbeddingGemma 2
(google/embeddinggemma-2, Apache-2.0, 2026-09): a 740M-parameter omni embedder —
a 270M text tower (a 24-layer Gemma 4-style backbone of 130M plus a 262144×512
word-embedding table) with a 170M vision tower and a 300M audio tower, one
768-d space (Matryoshka 128/256/512/768). It was evaluated on 2027-01-01. The
outcome: the text tower converts and runs on the RK3588, the image side is not
a drop-in tower, and on our eight-image set the quality is at parity with
Chinese-CLIP — not enough to pay for the image-side port.

The text side is `scripts/embeddinggemma2_export.py`. It cuts the 24 layers
after the word-embedding Gather: inputs `inputs_embeds [1,128,512]` (the
embedding already looked up and scaled by sqrt(512)) and `attention_mask
[1,128]`, one output `embedding [1,768]` — the mean pool over valid tokens of
the final hidden state (the model projects each token, so pooling is linear;
normalise in numpy). Queries carry the instruction prefix
`task: search result | query: `; the Gemma SentencePiece tokenizer (262144)
adds bos/eos. The f32 graph is 548 MB and onnxruntime agrees with torch at
cosine 1.00000000 (max |d| 1e-4). An export needs a transformers with the
`embedding_gemma2` implementation (5.20.2 here; 4.57.6 has none), which is not
the version the rest of the registry is pinned to. The word-embedding table is
268 MB as raw bf16 bits (`uint16`, decoded by a shift), or 536 MB as f32. The
pure-python tokenizer and the text-encoding script are the next section.

On the RK3588 (RCDL 0.13.0 bindings, 192.168.111.3; re-checked on 0.15.0 in
the text-only section below with the same vectors): the fp16 build is 264 MB
(3,529 nodes, 496 NpuConv, 24 Softmax) and lands cosine 0.999999 against the
f32 reference on ten short queries, 0.999997–0.999998 on six long queries that
fill the 128-token window, no NaN, 132.8 ms per query (engine 132.6 + table
lookup 0.2; mean of 18 queries × 3 reps). The compiler warns that 17 of 48
activation tables have less than 6× fp16 headroom on the sample, and the model
card says to run bfloat16 or float32 and never float16; the tested inputs did
not overflow, but the fixed 128-token export was not tried beyond that. The
int8 build (`--precision int8 --int8-linear`, a 64-query domain calibration
set) is 135 MB and lands cosine 0.9596–0.9858 (mean 0.9758) — better than
Chinese-CLIP's int8 collapse but not free. It is not faster either (136.9 ms
per query: at hidden 512 and 128 tokens the tower is dominated by CPU
attention/PLE, not weight bandwidth), and on an 18-query × 8-image ranking it
shrinks the top-1 margins about twofold (two non-target queries change their
first image), so fp16 is the text build to keep.

The image side is what makes this a different model rather than a second
Chinese-CLIP. An image's vector is not the vision tower's output: the processor
turns an image into `<|image|>` soft tokens (266 for bus.jpg, 252–272 across
our eight frames), scatters them into `[<bos>, <|image|>…, <eoi>, <eos>]`, and
the same 24-layer text tower runs over the ~270-token sequence before mean
pooling. The board needs the Gemma 4 vision tower (170M, 16 layers of 16×16 patches, 2D
position ids, 3×3 spatial pooling) plus a text-tower forward over the image soft
tokens for every frame, a new preprocessing/task contract, and a fixed-grid
export (the pooling strips a data-dependent number of padded tokens). That port
was done as a feasibility check and is the next section but one: it works (host
cosine 1.0, board 0.99998) yet the two graphs run 13.5–17.4 s per frame on the
board, which no on-board search can pay for — so the verdict here stands.

Quality: host fp32, the same 18 Chinese queries × 8 images as the Chinese-CLIP
baseline (text with the query prefix, images through the processor; the
SentenceTransformers 6.3 path agrees with our manual pooling at cosine ≈ 1.0
for text and 0.9993 for the image). EmbeddingGemma 2 ranks the expected query
first for 8 of 8 images; by query→image top-1 it is 7/9 against Chinese-CLIP's
8/9 (EG2 misses 一辆公交车 by 0.007 and 一页英文论文 by 0.005, both to
space_shuttle_224.jpg), while by image→query top-1 on the strict label it is
8/8 against Chinese-CLIP's 6/8 (Chinese-CLIP picks a synonymous query for bird
and space_shuttle; semantically both rank a correct query first on all eight).
On this small, hand-built set the two are at parity, with EG2's margins often
narrower. That does not justify replacing the Chinese-CLIP fp16 pair (184+176
MB, one image tower at ~110 ms/frame) with EG2's two-stage image path.

Verdict: keep Chinese-CLIP for on-board image search. EmbeddingGemma 2's text
tower is a working text-only semantic index (evidence/message search): 264 MB
fp16 + 268 MB table, 133 ms per 128-token query, cosine 0.999999. Its
published MTEB/MMEB numbers are for the full model and were not re-run here.

### EmbeddingGemma 2's text tower on the board: a text-only semantic index

The text tower works without the image side. Two scripts close the loop:
`scripts/embeddinggemma2_tokenizer.py` is the zero-dependency board tokenizer,
and `scripts/embeddinggemma2_text.py` turns a list of texts into unit-length
768-d vectors — on the host through onnxruntime over `eg2_text_128.onnx`, or on
the board through `rcdl.Engine` over `eg2_text_128_fp16.rnpu`. It reads the
model's own `tokenizer.json` and the scaled f32 table or the 268 MB bf16-bit
table; query and document texts take the model card's prefixes
(`task: search result | query: ` / `title: none | text: `), and each vector is
the mean pool over valid tokens, L2-normalised.

The tokenizer re-implements the fast tokenizer's pipeline: added tokens first
(24 specials including `<bos>`, `<eos>`, `<|image|>`), ASCII space -> U+2581,
BPE over the 514,906 merges (one pair per step, the best rank, leftmost on
ties), byte fallback `<0xXX>` for characters with no vocabulary entry, then
`<bos> + ids + <eos>`. Truncation follows the post-processor: it keeps the
special tokens (`<bos> + first 126 + <eos>` at the 128-token window), and the
padding mask marks the real tokens. Against transformers 5.20.2 on 664 texts
— every query and calibration line in this work plus mixed Chinese/English,
punctuation, digits, fullwidth, emoji, tabs/newlines, special tokens and
500-character texts — ids, no-special ids, truncation and pad/mask are all
zero mismatches. On the RK3588 the same 18-query set is 0 id / 0 mask
mismatches at 0.19 ms per text; parsing tokenizer.json (32 MB, 262,144 vocab,
514,906 merges) takes 1.8 s once at startup.

Board E2E (192.168.111.3, RCDL 0.13.0 bindings, `rcdl.Engine` over the fp16
.rnpu + bf16 table): 8 Chinese queries and 24 candidate documents (a hand-built
set with close negatives; the gold document is unique per query) encode in
142.4 ms/query and 137.1 ms/document, tokenizer and lookup included, and are
L2-normalised. Against the host fp32 ONNX reference the vectors agree at cosine
0.999996–0.999999; `rcdl.EmbeddingBank` over the 24 board document vectors
returns the gold document at top-1 for 8 of 8 queries (the host f32 does too),
the top-3 sets are identical, the largest score difference is 6.8e-4 and the
smallest top-1 margin is 0.0637 (host) vs 0.0636 (board). The dataset is small
and hand-built — it shows the pipeline works end to end, not that the model
beats another one.

Re-checked on the RCDL 0.15.0 runtime (the board's `/home/linaro/mm-gd-src`
build, built from 0.15.0 source; the 0.13.0 bindings were what the first
Chinese-CLIP/EG2 runs used and are not the current release): the same 8
queries and 24 documents encode in 138.7 ms/query and 135.1 ms/document,
tokenizer 0 mismatches, retrieval still 8/8 at top-1, and the vectors are
bit-identical to the 0.13.0 run (max |Δ| 0.0). In a same-window A/B on 18
queries × 3 reps the tower takes 140.3 ms/query on 0.15.0 vs 149.0 ms on
0.13.0, both cosine 0.999998–0.999999 against the f32 reference. The board is
shared: another session's `cmake --build -j8` on the same 8 cores pushed a
0.15.0 reading to 320 ms, so the figures above are from a load-2.6 window.
The Chinese-CLIP board E2E re-run on 0.15.0 reproduces its 0.13.0 output:
10 queries in 405 ms (~40 ms each), query-table cosine 0.9988–0.9993, image
tower 100.9–103.3 ms, same top-1 labels. The `.rnpu` format (3/4) is read by
both runtimes; no recompilation was needed.

    # board, documents (queries use --kind query):
    python3 scripts/embeddinggemma2_text.py docs.npy --kind document \
        --tokenizer tokenizer.json --emb-table eg2_emb_table_bf16.npy \
        --rnpu eg2_text_128_fp16.rnpu --rnpu-lib <site-packages> \
        --queries-file docs.txt

The export is fixed at 128 tokens and the tower is the fp16 build (see above);
texts longer than that are cut at the window (the model's own 8K context would
need a longer export and a re-run of the fp16 range check). One run of the
script encodes however many texts are given; the board work directory
/home/linaro/eg2 holds tokenizer.json, the table, the .rnpu and the verification
scripts.

### EmbeddingGemma 2's image side: a vision tower plus the text tower over soft tokens

The image side of EmbeddingGemma 2 was ported as a feasibility check, though it
is not taken for on-board image search. An image's vector is the SAME text tower
run over the image's soft tokens: the Gemma 4 vision tower (16 layers, 16×16
patches, 2-D axial RoPE, 3×3 spatial pooling) turns the image into 280 tokens in
the text tower's 512-d space, the processor's `<|image|>` boundary tokens and the
280 soft tokens go into the text tower, and its mean pool is the vector.

Two graphs, because the text tower over image tokens is longer than the short
text window (284 tokens vs 128):

  eg2_vision_280.onnx   pixel_values [1,2520,768] f32 (the processor's output:
                        2520 = 280·3·3 patch pixels; pads are zero) +
                        image_position_ids [1,2520,2] f32 (integer patch positions,
                        -1 = pad) -> soft [1,280,512] f32 (one vector per 3×3 patch
                        group, scaled by sqrt(768), projected 768->512) and
                        soft_mask [1,280] f32 (1 for a group the reference pooler
                        keeps: 266 for bus.jpg).
  eg2_text_284.onnx     inputs_embeds [1,284,512] + attention_mask [1,284] ->
                        [1,768] (mean pool over valid tokens; position_ids =
                        cumsum(mask)-1).

The f32 graphs are 671.7 MB and 548.6 MB; the fp16 `.rnpu` builds are 358 MB
(3,492 NpuConv) and 264 MB (3,620 NpuConv). The token ids are BOS=2,
BOI(`<|image|>`)=255,999, EOI(`<image|>`)=258,882, EOS=1; the pipeline assembles
`[<bos>, <|image|>, the valid soft tokens, padding slots (mask 0), <image|>, <eos>]`
and mean-pools. Two scripts drive it: `scripts/embeddinggemma2_image_export.py`
(export + a built-in ORT-vs-torch check) and `scripts/embeddinggemma2_image.py`
(run it on the host through onnxruntime or on the board through `rcdl.Engine`;
`--inputs` with the processor's tensors, or `--images` with a built-in PIL
preprocessing).

Host onnxruntime over the two graphs vs the full model (EmbeddingGemma2Model over
the processor's output) is cosine 1.00000000 on bus.jpg and 1.0 on all eight eval
images. On the RK3588 (RCDL 0.15.0) the fp16 builds land cosine min 0.999981 /
mean 0.99999 on the same eight, norm 1, no NaN — the chain is numerically sound.
But each image takes 13.5–17.4 s: the 358 MB vision tower in fp16 on the board's
CPU/PL path plus the 284-token text tower. That is two orders of magnitude over
Chinese-CLIP's ~110 ms image tower, so on-board image search keeps Chinese-CLIP
fp16 and EmbeddingGemma 2 stays the text-only semantic index of the last section.
The compiler warns that several activation tables have less than 6× fp16 headroom
on the sample, so the sample must carry the widest range the model will see or a
further input gives NaN.

    # host export (needs a transformers with gemma4 + embedding_gemma2, 5.20.2 here)
    python3 scripts/embeddinggemma2_image_export.py WEIGHTS_DIR OUT_DIR --image bus.jpg
    # board run (processor tensors as .npz, or --images for PIL preprocessing)
    python3 scripts/embeddinggemma2_image.py img8.npy \
        --vision-graph eg2_vision_280_fp16.rnpu --text-graph eg2_text_284_fp16.rnpu \
        --emb-table eg2_emb_table_bf16.npy --inputs bus.jpg.npz bird.jpg.npz ...

The ONNX and the fp16 `.rnpu` graphs are large and are not in this repository; the
converts are run from the conversion host. The processor's input tensors for the
eight eval images are produced by a generator script (`make_img_inputs.py`, not
committed).
### Three recognisers, and what they disagree about

`ppocrv6_medium_rec` needed the same treatment as v5 — its softmax is 18710-way,
further past what this runtime's f16 path will do — and comes out the most
confident of the three:

| recogniser | classes | lines read | mean confidence |
|---|---|---|---|
| PP-OCRv4 (default) | 6625 | 15 of 16 | 0.661 |
| PP-OCRv5 server | 18385 | 15 of 16 | 0.928 |
| PP-OCRv6 medium | 18710 | 15 of 16 | **0.930** |

What makes this more than a confidence ranking is *where* they differ. Without a
ground-truth transcription, the available evidence is agreement between models
trained separately: **v5 and v6 agree with each other on the one character v4
reads differently** (泛醌 against v4's 泛酸). Normalising the two conventions v6
uses — ASCII parentheses where v4/v5 emit full-width ones, and a space inside
`OEM ODM` — v6 and v5 agree on **16 of 16 lines**.

v4 stays the default: 36 ms and 8 MB against v6's 40 MB. Point `RCDL_OCR_REC` at
a newer one when the page is harder than the model is fast.

### The v6 detector, and the export route that was never needed

An earlier note here recorded the v6 detector as blocked upstream: `paddle2onnx`
aborts with SIGABRT on `PP-OCRv6_medium_det_infer` while converting the same
release's recogniser fine. That was true and beside the point — **for v6,
PaddleOCR publishes ONNX directly**. There is no Paddle step to crash: take the
published `inference.onnx`, fix its fully dynamic shapes with `onnxslim`
(`--input-shapes x:1,3,480,480`), and the export is done. The graph already ends
in `Sigmoid`, so it is a probability map, decoded with `apply_sigmoid=false` like
the others. Quantized int8 with the same ImageNet mean/std and the same 20-image
calibration set as the v4 and v5 builds, it is 17.8 MB against v4's 2.4.

On `data/images/ocr.jpg` it is another non-regression: the same 16 regions, the
same 15 strings out of the v4 recogniser. What it adds is a lesson about where a
model's post-processing configuration lives:

| | `bin_thresh` | `box_thresh` | `unclip_ratio` |
|---|---|---|---|
| RCDL `OcrDetConfig` defaults (v4-era) | 0.3 | 0.6 | 1.5 |
| **PP-OCRv6's own `inference.yml`** | **0.2** | **0.45** | **1.4** |

Both settings find all 16 regions — the map is that unambiguous — but the boxes
are not the same size, and the tighter defaults hand the recogniser a crop a few
pixels smaller, which reads its last character differently (泛酸 against 泛醌 on
the ingredient line). **The DB thresholds ship with the weights**, so the
registry records v6's next to the model and the board test decodes it both ways.

The v6 recogniser in the registry predates this route and works as it is, so it
stays; the published ONNX is the place to start from for both halves next time —
note that it, too, ends in the softmax that has to come out of the graph.

### Which text detector to take

**PP-OCRv6 medium for quality, PP-OCRv4 for speed.** Measured on the 500 street
photographs of the ICDAR 2015 test set (2077 readable words, hmean at IoU 0.5,
the whole detection call on an RK3588 with the performance governor):

| Detector (int8, 480×480) | `.rnpu`: hmean | `.rnpu`: time | `.rknn`: hmean | `.rknn`: time |
|---|---|---|---|---|
| **PP-OCRv6 medium** | **0.364** | 55 ms | **0.357** | 58 ms |
| PP-OCRv4 | 0.233 | 21 ms | 0.224 | 22 ms |
| PP-OCRv5 mobile | 0.205 | 21 ms | 0.131 | 27 ms |

The values are low because small, distant words are shrunk with the picture to
480×480. Scanned pages are easier: there all three find the same regions on the
sample page. Quantisation is not what limits them, an fp16 build is at most
0.01 better.

### DETR without NMS: RF-DETR, D-FINE and document layout

Three builds share one decoder (`engine.detr_detector()`): RF-DETR Nano
(Apache-2.0, a DINOv2 backbone at 384), D-FINE Nano (Apache-2.0, HGNetv2 at
640) and PP-DocLayout_plus-L (Apache-2.0, RT-DETR-L at 800, 20 layout
classes). Each answers 300 queries; a (query, class) pair above the
threshold is a detection, and nothing is suppressed. All three are trained
on images **stretched** to the square input, so the detector stretches too
(RGA or the CPU, straight into the NPU's input tensor) and scales the
normalised boxes back to the source.

They are open-backend fp16 builds. Against each float ONNX model on the same
stretched images, detections at score 0.5 matched by class and IoU 0.5:

| Build | Images | F1 against float | Median score difference | One core / three (RK3588) |
|---|---|---|---|---|
| `rfdetr_nano_384_fp16.rnpu` | 20 COCO | 0.983 | 0.0014 | 130 / 101 ms |
| `dfine_n_640_fp16.rnpu` | 20 COCO | 0.998 | 0.0012 | 73 / 49 ms |
| `pp_doclayout_plus_l_800_fp16.rnpu` | 20 rendered pages + `ocr.jpg` | 1.000 | 0.0001 | 409 / 249 ms |
| `pp_doclayout_s_480_fp16.rnpu` (NMS, below) | 20 rendered pages + `ocr.jpg` | 0.992 | 0.0016 | 19 / 9 ms |
| `rfdetr_seg_nano_312_fp16.rnpu` (masks: mean IoU 0.994 to float) | 20 COCO | 0.988 | — | 209 / 159 ms |

Every unmatched detection scores within 0.03 of the threshold. Times are
medians of 20 runs with the default governors (CPU schedutil, NPU on demand).
They include the CPU's part, which here is the decoders' deformable-attention
sampling (GridSample) and, in RF-DETR, the reshapes between windowed and
global attention.

The class spaces differ. RF-DETR emits COCO's category ids (91 slots,
11 unused); the detector maps them to the 80 contiguous indices by default.
D-FINE and the layout model emit contiguous indices already, so create
their detectors with `coco_category_ids=False`. The layout model is the
published ONNX cut before PaddleDetection's post-processing (`--inputs image
--outputs p2o.pd_op.slice.85.0,p2o.pd_op.slice.86.0`: the sigmoid-ed
`cx, cy, w, h` boxes and the class logits).

PP-DocLayout-S is the fast layout model: PicoDet-S at 480, 23 classes, a
dense head whose decode is in the graph. Its export is cut before the NMS,
and `engine.box_score_detector()` thresholds the boxes and runs the NMS per
class on the CPU (IoU 0.6, the export's own value), on the boxes scaled back
to the image as PaddleDetection does. In its row above, both sides ran the
same threshold and NMS (on the boxes in the input's pixels).

### GroundingDINO: phrase detection with the prompt baked in

GroundingDINO (IDEA-Research's tiny build, Apache-2.0: Swin-T backbone,
900 queries, 256 text tokens, 800×800) scores each query against the **tokens
of a text prompt** rather than a fixed class list. RCDL runs it on the open
NPU backend as `engine.grounding_dino_detector()`. Its text tower is BERT, so
the export runs the text tower once on the host and folds the prompt's text
features, token mask, position ids and text self-attention mask into an
image-only graph (`pixel_values[1,3,800,800]` → `logits[1,900,256]`,
`pred_boxes[1,900,4]`); a different prompt is a new export. The token span of
each phrase cannot be recovered from the file, so the exporter writes it as
`<stem>.prompt.txt` (`<begin> <end> <label>` per line) beside the model, and
the detector refuses a sidecar whose spans do not fit the model's token count.

The image is stretched, as trained; a phrase scores as the largest sigmoid
among its tokens, and becomes a detection when it reaches both `text_thresh`
(0.25) and `box_thresh` (0.35). No NMS. On `bus.jpg` with the prompt
`person bus` the fp16 `.rnpu` returns the float model's 5 detections
(4 person, 1 bus; boxes IoU 0.9928–0.9970, within 1 px, scores within 0.062).
Of the 48 deformable-attention `GridSample` nodes and the fusion attention's
reshape / transpose traffic, much stays on the CPU: on an RK3588 with one NPU
core one 800×800 frame takes about 4.45 s (6.8 s before the export's attention
rewrite; NPU under 1.3 s). It is an end-to-end conversion, not a real-time
build; [`model_zoo/grounding_dino/`](../model_zoo/grounding_dino/README.md)
has the export, compile and optimization steps.

### RTMO: one-stage pose in two builds

RTMO-s (Apache-2.0, OpenMMLab) scores a box and a 256-wide pose vector for
each of 2000 anchors, keeps the best by NMS, and only then decodes each kept
vector into 17 joints. Its decoder is a gated attention over the joints, then
x and y bin distributions placed around the box. The published export does
all of it in one graph whose size after the NMS depends on the picture.
RCDL splits it at the NMS into two fixed-shape builds:

- the dense network;
- the decoder for 8 kept people at a time.

The NMS runs on the CPU between them (`rcdl.RtmoPoseEstimator`). In
onnxruntime, the split reproduces the export's 201 people on 20 COCO images
exactly.

As fp16 builds on the open NPU backend, against the float export on those
images, the two agree:

- at F1 0.996 on people at 0.3 or more;
- at a mean keypoint OKS of 0.998.

Joints the model marks unseen (an ankle outside the picture) are guesses, and
may move.

On an RK3588 with the default governors, the dense build takes 55 ms on one
core and 28 ms on three. Each batch of 8 people takes 8 ms on one core and
5 ms on three. Decoding all 2000 anchors instead of the kept ones took over a
second.

## Speech

The voice pipeline's networks, as registered in `scripts/fetch_models.sh`. Every
one is a fixed-shape, batch-1 **fp16** build. RK3588's NPU offers int8 or fp16
and no int16, and on another integer NPU int8 was measured to lose the
vocoder's phase, the VAD's quiet frequency bins and the TTS decoder's mel; fp16
needs no calibration set either. On the NPU each build reproduces its float
ONNX to a cosine of 0.9998 or better per output, except the wake-word
encoder's single step at 0.9935 at worst, whose streaming accuracy the board
test checks instead. Every input is a computed tensor rather than image bytes,
so all of them are fed as float32. The task classes bind inputs
and outputs by tensor name or shape, never by position alone, and check the
shapes at construction. Everything around the networks — feature extraction,
decoding, search, CIF, the text front end, the iSTFT — runs on the CPU, with no
third-party dependency. How each class is used is in
[`API.md`](API.md#voice-pipeline).

| Model | Task | NPU graph | CPU around it |
|---|---|---|---|
| `silero_vad_16k_fp16_rk3588.rknn` | voice activity (Silero VAD v6.2.3) | `mag [1,129,4]` + LSTM `h`, `c` `[1,128]` → `prob [1,1]`, `h_out`, `c_out`; one 32 ms chunk per call | 64-sample context + 512 + 64 reflected, 4 periodic-Hann frames of 256 (hop 128), \|FFT\|; segmenting |
| `kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn` | wake word (sherpa-onnx zipformer2 KWS, zh-en 3M) | `x [1,29,80]` fbank + `pad_mask [1,72]` + 37 caches (`cached_*`, `embed_states`) → `encoder_out [1,4,320]` + `new_<cache>` for each; 160 ms per call | Kaldi fbank (Povey window, samples in [-1,1]); decoder + joiner from `kws_zipformer_zh_en_3m_decoder_joiner.npy`; modified beam search over the keyword graph; tokens from `kws_zipformer_zh_en_3m_tokens.txt` |
| `paraformer_encoder_fp16_rk3588.rknn` | speech recognition, encoder (Paraformer-large, zh) | `[1,400,560]` LFR features → `[1,400,512]`; one utterance of up to 24 s | fbank (Hamming, ×32768) → LFR 7/6 → CMVN from `paraformer_am.mvn` |
| `sensevoice_small_166_fp16.rnpu` | speech recognition, multilingual (SenseVoice-Small: zh, en, yue, ja, ko) with language / emotion / audio-event tags; open NPU backend only | `[1,166,560]` LFR features, `language` [1], `text_norm` [1] → `[1,170,25055]` logits (four tag rows, then one per LFR row); about 10 s | fbank (Hamming, ×32768) → LFR 7/6 → CMVN from `sensevoice_am.mvn`; CTC on the CPU (`rcdl.SenseVoiceAsr`) |
| `moonshine_s_enc_10s_fp16.rnpu` + `moonshine_s_step_l128_fp16.rnpu` | speech recognition, English (Moonshine v2 streaming small); open NPU backend only | encoder: audio `[1,160000]` (10 s, zero padded) → cross-attention `cross_k`, `cross_v` `[10,8,500,64]`; step: `token`, `pos`, `self_mask [1,1,1,128]`, `self_k`, `self_v [10,8,128,64]`, `cross_mask [1,1,1,500]`, `cross_k`, `cross_v` → `logits [1,32768]`, `new_k`, `new_v [10,8,1,64]` | raw samples, no features; greedy from `<s>` to `</s>` with the cache on the CPU; the cross mask hides the padding; `moonshine_s_tokens.json` (SentencePiece, byte fallback) |
| `kokoro_text_l128_fp16.rnpu` + `kokoro_f0n_t{256,512}_fp16.rnpu` + `kokoro_dec_t{256,512}_fp16.rnpu` | speech synthesis, Mandarin and English (Kokoro-82M v1.1-zh, 24 kHz); open NPU backend only | text: `ids [1,128]`, `tokens [1]`, `style [1,128]` → `dur [1,128]`, `d [1,128,640]`, `t_en [1,512,128]`; f0n: `en [1,640,T]`, `frames [1]`, `style` → `f0`, `n [1,2T]`; decoder: `asr [1,512,T]`, `f0`, `n`, `style`, `har [1,22,120T+1]`, `frames` → `x [1,22,120T+1]` (T = 256 or 512 frames of 25 ms) | phonemes from `KokoroFrontend` (`kokoro_lexicon_zh.txt`, for English `kokoro_lexicon_en.txt`), ids from `kokoro_tokens.json`, a voice `kokoro_voice_*.npy` (`[510,256]`); durations, the harmonic source (`kokoro_source.npy`) and the inverse STFT on the CPU (`rcdl.KokoroTts`) |
| `campplus_zh_en_300_fp16.rnpu` | speaker embedding (CAM++ zh-en, 3D-Speaker); open NPU backend only | `[1,300,80]` fbank → `[1,192]`; a 3 s window, longer audio windowed and averaged | fbank (Povey window, samples in [-1, 1]) minus the recording's mean per bin (`rcdl.SpeakerEmbedder`) |
| `minifasnet_v2_80_fp16.rnpu`, `minifasnet_v1se_80_fp16.rnpu` | face liveness (MiniFASNet, Silent-Face-Anti-Spoofing); open NPU backend only | 80×80 u8 **bgr** → `[1,3]` softmax (class 1: live) | the face box widened 2.7× / 4.0× about its centre and moved inside the frame, resized as cv2.resize (`rcdl.FaceLiveness`) |
| `depth_anything_v2_metric_indoor_vits_518_fp16.rnpu`, `..._outdoor_...` | metric depth in **metres** (Depth Anything V2 Metric Small: indoor up to 20 m, outdoor up to 80 m); open NPU backend only | 518×518 u8 rgb → `[1,1,518,518]` metres | ImageNet mean / std in the model; `depth_estimator(normalize=False)` keeps metres |
| `las2_s_640x384_fp16.rnpu` | stereo disparity (Lite Any Stereo V2 S); open NPU backend only | `left`, `right` 640×384 u8 RGB (NHWC; the ImageNet normalisation inside) | `disparity [1,1,384,640]`, input pixels, up to 192 | a rectified pair stretched onto the inputs; `StereoMatcher` returns it in source pixels; depth = f·B/d. Middlebury 2014 (8 scenes at 640 wide): end-point error 1.655 px, as the float model's; 0.026 px from it on average |
| `edgetam_enc_1024_fp16.rnpu`, `edgetam_memattn_1024_fp16.rnpu`, `edgetam_dec_p2_fp16.rnpu`, `edgetam_dec_p3_fp16.rnpu`, `edgetam_memenc_1024_fp16.rnpu` | video object tracking (EdgeTAM); open NPU backend only | encoder: 1024×1024 u8 RGB → `vision [1,256,64,64]`, `hr0 [1,32,256,256]`, `hr1 [1,64,128,128]`; memory attention: `vision`, `memory [1,3648,64]`, `mem_mask [1,1,3648]` → features; decoders: features, `hr0`, `hr1`, `coords [1,P,2]`, `labels [1,P,5]`, `no_mem [1,1]` (P 2: a click or a tracked frame; 3: a box) → `masks [1,4,256,256]`, `iou`, `obj_ptr [1,4,256]`, `score`; memory encoder: `vision`, `mask [1,1,1024,1024]` → `memory [1,512,64]` | `VideoObjectTracker` keeps the memory: the prompted frame, the 6 latest, 16 object pointers. Against the reference predictor on its own frames (two videos, 25 frames each): mask IoU 0.988 and 0.995 on average |
| `efficientat_mn10_as_1000_fp16.rnpu` | audio event tagging (EfficientAT mn10_as, AudioSet's 527 classes); open NPU backend only | `[1,1,128,1000]` log-mel (10 s at 32 kHz) → `[1,527]` sigmoid probabilities | 16 kHz upsampled ×2; pre-emphasis 0.97, centred STFT (1024, Hann 800, hop 320), Kaldi mel 0–15 kHz, (log(x + 1e-5) + 4.5) / 5 (`rcdl.AudioTagger`); names from `audioset_labels.csv` |
| `paraformer_predictor_fp16_rk3588.rknn` | speech recognition, CIF predictor | `[1,400,512]` → alphas `[1,401]` + hidden `[1,401,512]` | continuous integrate-and-fire, tail weight at the true end of speech |
| `paraformer_decoder_fp16_rk3588.rknn` | speech recognition, decoder (8404 tokens) | context `[1,400,512]`, token count `[1]`, bias `[1,1,512]` (zeros), acoustic embeddings `[1,100,512]` → logits `[1,100,8404]` | argmax; `paraformer_tokens_8404.json` |
| `paraformer_{encoder,predictor,decoder}_t100_fp16_rk3588.rknn` | the same three stages for a 6 s window | `[1,100,560]` → … → logits `[1,40,8404]` | `ParaformerAsr.from_files` adds them when they are beside the 24 s stages: short utterances run on them, 3–4× faster, same text on the reference clips |
| `matcha_zh_en_enc_l128_fp16_rk3588.rknn` | speech synthesis, text encoder + duration predictor (Matcha-TTS zh-en) | `x_emb [1,192,128]`, `x_mask [1,1,128]` → `mu_x [1,80,128]`, `logw [1,1,128]` | text front end (`matcha_zh_en_tokens.txt`, `matcha_zh_en_lexicon.txt`), embedding lookup from `matcha_zh_en_embedding.npy`, durations and length regulation, decoder noise |
| `matcha_zh_en_dec_t512_fp16_rk3588.rknn` | speech synthesis, decoder (three flow-matching steps compiled in) | `mu_y`, `y_mask [1,1,512]`, `z` → `mel [1,80,512]` (8.2 s) | pause shortening (`scale_silence`) |
| `vocos_16k_t256_fp16_rk3588.rknn` | vocoder (Vocos 16 kHz) | `mels [1,80,256]` → `log_mag`, raw `phase`, each `[1,513,256]` | exp + clip, cos/sin, centred iSTFT (n_fft 1024, hop 256); 32-frame overlap per side makes the chunk seams exact |

Three choices in these graphs are not about speed and carry over to any
rebuild:

- **The STFT, the vocoder's cos/sin and Matcha's token lookup sit outside the
  graph.** Each is a range a reduced-precision graph cannot hold: power spectra
  span ~5000, raw phase spans ±42 rad, and token ids run to 2190, which fp16
  cannot even represent exactly above 2048 (a quantized build squeezes them
  into 256 levels).
- **Matcha's decoder needs its masked GroupNorm and an attention bias past the
  valid frames.** Exported as published, a fixed 512-frame graph lets the
  padding leak into the speech: the padded output is off by up to ~10 log-mel.
- **The KWS encoder's int64 `processed_lens` becomes a float `pad_mask`**, and
  its softplus is rewritten as `relu(s) + log(1 + exp(−|s|))`; the cache length
  advances 8 per chunk at the embedding rate.

The VAD, Paraformer, Matcha and Vocos builds are published on Hugging Face
(`ruisv/rcdl-silero-vad`, `rcdl-paraformer`, `rcdl-matcha-tts`, `rcdl-vocos`) and
`scripts/fetch_models.sh` downloads them; the wake-word build is not, for the
licence reason in the table below. [`model_zoo/speech/`](../model_zoo/speech/)
builds all of them.

### What RK3588 needs on top: four things a clean conversion gets wrong

Each of these converts without a warning, and three of them run correctly, so
only a profile or a transcript shows them:

- **An NPU-less operator puts a graph on the CPU 18 times over.** RK3588's NPU
  has no `Sin`, and Matcha's decoder applies `sin²(αx)` (its SnakeBeta
  activation) in every feed-forward block of all three flow-matching steps:
  18 CPU round trips took 515 ms of the 955 ms decoder. `sin²` has period π, so
  the shipped graph folds the input onto [0, π/2] with nested `Abs`, which is
  exact and needs no rounding, and evaluates a degree-9 polynomial there. The
  decoder drops to 253 ms on the NPU and its mel is unchanged (cosine 0.99977
  against the float ONNX either way). The measured input range is ±5.8, and the
  fold covers ±4π.
- **`Max(constant, x)` is a CPU operator; `Relu` is not.** The wake-word
  encoder's front-end activations were four of them, 9 ms of CPU per 160 ms
  chunk. They are rewritten exactly as `Relu(x − c) + c`.
- **Paraformer's encoder overflows fp16 and returns empty transcripts.** Its 49
  SANM blocks add into one residual stream that passes 500 000 in the last third
  of the encoder, and one feed-forward output reaches 89 000 on its own; fp16
  stops at 65 504, so the encoder output is NaN and CIF counts zero tokens.
  Every block reads the stream through a LayerNorm, which does not care about
  scale, so the shipped encoder carries the stream at 1/32: one multiply where
  it enters, one on every attention branch, and each feed-forward's last weight
  and bias scaled. A power of two is exact, the float output is unchanged
  bit for bit, and the four reference clips transcribe exactly as FunASR does.
- **Four-dimensional float inputs are presented NHWC.** The wake-word encoder's
  `embed_states [1,128,3,19]` and its six `cached_nonlin_attn` caches arrive as
  `[N,H,W,C]` at the runtime, while the graph's outputs come back NCHW. The task
  classes transpose on the way in, so a cache fed back unchanged stays
  consistent; code driving the Engine by hand has to do the same.

Licences, which decide what may be redistributed:

| Model | Terms |
|---|---|
| Paraformer-large contextual (FunASR) | The model card declares **Apache-2.0**; FunASR's model licence adds that redistributions keep the attribution and the model name. Trained on undisclosed in-house audio |
| sherpa-onnx KWS zipformer zh-en 3M | Released by the k2-fsa project as an archive with no model-specific licence, and nothing says what the zh-en model was trained on. **Unresolved** — check the data terms before redistributing |
| Silero VAD v6.2.3 | **MIT** for the code and the published weights. Training data undisclosed |
| Matcha-TTS zh-en | The model card declares **Apache-2.0**; the Matcha-TTS code is MIT. The training data is not disclosed, and the author's earlier zh-en model was trained with a recipe built on the Baker corpus (BZNSYP, non-commercial); whether it is in this one is not stated. Check before a commercial build |
| Vocos 16 kHz (published with Matcha-TTS zh-en) | The model card declares **Apache-2.0**; the Vocos code is MIT. Training data undisclosed |

## Measured performance

RK3588S, single-frame latency unless stated:

| Workload | Result |
|---|---|
| ResNet-18 int8, one NPU core | 4.0 ms |
| ResNet-18 int8, three pinned contexts | 707 fps aggregate |
| Detection pipeline, ResNet-18 canvas, synchronous | 99 fps |
| Same, `AsyncDetectionPipeline` with 3 workers | 481 fps (4.86×) |
| 1080p H.264 decode | 324 fps |
| 4K H.265 decode | 244 fps |
| 1080p H.264 encode from decoded dma-bufs | 197 fps |
| decode → encode → decode luma PSNR | 47.2 dB |
| JPEG decode (810×1080) | 4.1 ms; matches libjpeg to 0.02 mean luma |
| YOLOv8n 640, full VPU → RGA → NPU → overlay → VPU per frame | 26.9 ms (37.2 fps); post-processing is 4.1 ms of that, down from 29.9 ms before the score-sum pre-filter |
| PP-LiteSeg 2048×1024 → 512×512 → full-res label map | 77 ms (dominated by the CPU upscale of the label map, not the NPU) |
| Depth-Anything-V2-Small 308×308, frame → depth in source pixels | 330 ms (142 ms NPU, 108 ms CPU — the CPU part is the DPT head's `align_corners` upsamples, see above) |
| Same at the native 518×518 | 963 ms |
| OSNet x0.25 ReID, detection box → 512-d vector | 13.5 ms per crop (9.9 ms NPU) |
| XFeat 640×480, frame → 4096 features + descriptors | 56–85 ms (35 ms NPU); matching a 4096-pair is another 213–243 ms |
| Real-ESRGAN Compact ×4, one 128×128 tile → 512×512 | 70–82 ms fp16, 40–53 ms int8; a 480×270 → 1920×1080 upscale is 15 tiles |
| NeuFlow v2 512×384, two frames → a dense field | ~1.4 s, nearly all of it the nine CPU GridSample round trips |
| EdgeSAM 1024×1024, encode a frame | 350–450 ms |
| EdgeSAM, one prompt against that embedding | 140–165 ms |
| RTMW whole-body, one person (crop + 133 keypoints) | 23–47 ms |
| ArcFace R50, one face (five-point warp + 512-d embedding) | 32 ms (31.5 ms NPU) |
| YOLO26n-sem 640, frame → full-res label map | 37 ms (21 ms NPU) — PP-LiteSeg is 86 ms (45 ms NPU) |
| YOLOE-11s seg, frame → instances + masks | 34 ms NPU, masks on top |
| SigLIP base/16, frame → 768-d embedding | 96 ms (fp16) |
| PP-OCRv6 medium rec, one line | 40 ms; v5 server 88 ms; v4 36 ms |
| PP-OCRv6 medium det 480×480, frame → 16 regions | 62 ms NPU against v4's 42 — 17.8 MB against 2.4, and the same regions on this page |
| YOLOE-11s 640 open-vocab, frame → detections | 62 ms (49 ms NPU) — the vocabulary size does not change it |
| YOLOP 640, one inference → 18 boxes + two full-frame masks | 160 ms preprocess+infer (126 ms NPU) + 20 ms for the anchor decode and the second mask |
| Silero VAD, one 32 ms chunk | 0.83 ms (real-time factor 0.026) |
| Wake word (zipformer KWS), one 160 ms chunk | 34 ms, 25 ms of it NPU (real-time factor 0.21) |
| Paraformer-large, one 2.7–3.9 s utterance → text | 0.76 s, 0.50 s of it the encoder, on the 24 s window; 153–178 ms on the 6 s window (`_t100`, see the speech table) |
| Matcha-TTS zh-en + Vocos, one sentence → 3.3 s of 16 kHz audio | 0.90 s (real-time factor 0.27); the 512-frame decoder is 0.23 s of NPU per call |
| Vocos alone, 3 s of mel → waveform | 53 ms (26 ms NPU) |

## Bringing your own model

1. Convert it on an x86 host for your SoC, and put the `.rknn` on the board.
2. Run `model_info model.rknn` and compare the output signature with the row of
   the closest model above. The task classes read grids, class counts and
   strides from the model and throw, printing the full signature, when it does
   not fit the head they were asked for.
3. Decide the two things the file does not carry — the **input channel order**
   and **where the activation lives** — and pass them to the task's config.
4. Contributing it back: add the row to the table above, and a board test that
   skips cleanly when the model is absent (`tests/board_models.py::require_model`),
   so the suite stays green on a machine that has only some of the models.

## A note on class-name tables

`segmentation.h` ships **VOC-21** names and palette, but `ppseg_rk3588.rknn` is a
**Cityscapes-19** model — the label indices are correct either way (argmax is
argmax), but the names and colours will not match that model. Pass your own
table rather than trusting `vocClassName()` for a model that is not VOC-trained.
The same caution applies to `cocoClassName()` for any detector not trained on
COCO, and to the DOTA-15 names for OBB.

# Model zoo

RCDL runs compiled models: `.rnpu` files on its own NPU runtime, and `.rknn`
files on Rockchip's librknnrt. This directory is about getting them: which
builds are published ready to load, what each one's licence allows, and the
model cards those downloads carry.

We tested these models on Rockchip boards. The model cards name the boards we used.
The `.rnpu` builds come from RCDL's compiler (`scripts/rnpu`) and need nothing
but RCDL and the board's NPU kernel driver; the first ten repos carry one beside
each `.rknn`, and the other thirteen have only `.rnpu`. The `.rknn` files were
built with rknn-toolkit2 2.3.2, so they need librknnrt 2.3.2 or newer. The
language models (`rcdl-qwen3.5`, `rcdl-minicpm5`, `rcdl-startlux-decision`, `rcdl-lfm3`, `rcdl-d1`, `rcdl-paddleocr-vl`) are directories of
converted weights for RCDL's own engine, with their vision encoders as `.rnpu`.
How to feed and decode each model, and the conversion traps behind each build,
are in [`docs/MODELS.md`](../docs/MODELS.md).

## Prebuilt models on Hugging Face

| repo | what is in it | licence |
|---|---|---|
| [`ruisv/rcdl-yolo`](https://huggingface.co/ruisv/rcdl-yolo) | YOLOv8n · YOLO11n · YOLO26n: detection, instance segmentation, pose, oriented boxes, classification | **AGPL-3.0** |
| [`ruisv/rcdl-ppocr`](https://huggingface.co/ruisv/rcdl-ppocr) | PP-OCR v4 · v5 · v6: text detection, direction and recognition, with their dictionaries | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-small`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-small) | Depth-Anything-V2-Small, 308×308 and 518×518 | Apache-2.0 |
| [`ruisv/rcdl-siglip-b16`](https://huggingface.co/ruisv/rcdl-siglip-b16) | SigLIP base/16 image tower, plus a COCO-80 text table for zero-shot classification | Apache-2.0 |
| [`ruisv/rcdl-xfeat`](https://huggingface.co/ruisv/rcdl-xfeat) | XFeat sparse features, 640×480 | Apache-2.0 |
| [`ruisv/rcdl-superres`](https://huggingface.co/ruisv/rcdl-superres) | Real-ESRGAN Compact ×4, fp16 and int8 | BSD-3-Clause |
| [`ruisv/rcdl-silero-vad`](https://huggingface.co/ruisv/rcdl-silero-vad) | Silero VAD v6, 16 kHz voice activity | MIT |
| [`ruisv/rcdl-paraformer`](https://huggingface.co/ruisv/rcdl-paraformer) | Paraformer-large Chinese speech recognition: encoder, predictor, decoder, vocabulary, CMVN | FunASR Model License (attribution) |
| [`ruisv/rcdl-matcha-tts`](https://huggingface.co/ruisv/rcdl-matcha-tts) | Matcha-TTS zh-en acoustic model, with its embedding table, tokens and lexicon | Apache-2.0, data undisclosed |
| [`ruisv/rcdl-vocos`](https://huggingface.co/ruisv/rcdl-vocos) | Vocos 16 kHz vocoder, paired with Matcha | Apache-2.0 |
| [`ruisv/rcdl-kokoro`](https://huggingface.co/ruisv/rcdl-kokoro) | Kokoro-82M v1.1-zh speech synthesis, Mandarin and English: five builds, voices, lexicons | Apache-2.0 (lexicons: MIT, BSD-2-Clause) |
| [`ruisv/rcdl-sensevoice`](https://huggingface.co/ruisv/rcdl-sensevoice) | SenseVoice-Small multilingual speech recognition, with language, emotion and event tags | FunASR Model License (attribution) |
| [`ruisv/rcdl-moonshine`](https://huggingface.co/ruisv/rcdl-moonshine) | Moonshine v2 streaming small, English speech recognition: encoder and decoder step | MIT |
| [`ruisv/rcdl-campplus`](https://huggingface.co/ruisv/rcdl-campplus) | CAM++ zh-en speaker embedding | Apache-2.0 |
| [`ruisv/rcdl-efficientat`](https://huggingface.co/ruisv/rcdl-efficientat) | EfficientAT mn10_as, 527 AudioSet sound classes | MIT (class names CC BY-SA 4.0) |
| [`ruisv/rcdl-rf-detr`](https://huggingface.co/ruisv/rcdl-rf-detr) | RF-DETR Nano detection and RF-DETR-Seg Nano instance segmentation | Apache-2.0 |
| [`ruisv/rcdl-d-fine`](https://huggingface.co/ruisv/rcdl-d-fine) | D-FINE Nano detection | Apache-2.0 |
| [`ruisv/rcdl-pp-doc`](https://huggingface.co/ruisv/rcdl-pp-doc) | PP-DocLayout_plus-L and PP-DocLayout-S document layout, PP-LCNet document orientation | Apache-2.0 |
| [`ruisv/rcdl-pe-core`](https://huggingface.co/ruisv/rcdl-pe-core) | PE-Core-S16-384 image tower, plus a COCO-80 text table for zero-shot classification | Apache-2.0 |
| [`ruisv/rcdl-depth-anything-v2-metric`](https://huggingface.co/ruisv/rcdl-depth-anything-v2-metric) | Depth Anything V2 Metric Small, indoor and outdoor, depth in metres | Apache-2.0 |
| [`ruisv/rcdl-lite-any-stereo`](https://huggingface.co/ruisv/rcdl-lite-any-stereo) | Lite Any Stereo V2 S stereo matching, 640×384 | MIT |
| [`ruisv/rcdl-minifasnet`](https://huggingface.co/ruisv/rcdl-minifasnet) | MiniFASNet V2 and V1SE face liveness | Apache-2.0 |
| [`ruisv/rcdl-edgetam`](https://huggingface.co/ruisv/rcdl-edgetam) | EdgeTAM video object tracking: five builds | Apache-2.0 |
| [`ruisv/rcdl-qwen3.5`](https://huggingface.co/ruisv/rcdl-qwen3.5) | Qwen3.5-0.8B (with its vision encoder) and Qwen3.5-2B (text) language models (int8): directories for `rcdl.llm.load` | Apache-2.0 |
| [`ruisv/rcdl-minicpm5`](https://huggingface.co/ruisv/rcdl-minicpm5) | MiniCPM5-2B W8 for chat, thinking and tool calls. Requires RCDL 0.14.0 or later. | Apache-2.0 |
| [`ruisv/rcdl-startlux-decision`](https://huggingface.co/ruisv/rcdl-startlux-decision) | StartLux-Decision v1.1 text decisions, 0.8B / 2B Instant and 4B AutoThink. Download by name. | **CC BY-NC 4.0, noncommercial use only** |
| [`ruisv/rcdl-lfm3`](https://huggingface.co/ruisv/rcdl-lfm3) | LFM3-1.7B and LFM3-VL-2B language models (int8), LFM3-VL-2B with its vision encoder: directories for `rcdl.llm.load` | **LFM Open License v1.0** (commercial use only below US$10 million in annual revenue) |
| [`ruisv/rcdl-d1`](https://huggingface.co/ruisv/rcdl-d1) | d1-2B decision model (int8) with its vision encoder: a directory for `rcdl.llm.d1.Decider` | **LFM Open License v1.0** (as above) |
| [`ruisv/rcdl-paddleocr-vl`](https://huggingface.co/ruisv/rcdl-paddleocr-vl) | PaddleOCR-VL-1.8 document recognition (int8) with its vision encoder: a directory for `rcdl.llm.load` | Apache-2.0 (as its model card states) |

Each repo's model card lists its files, the measured speed and accuracy on the
board, a working snippet and what to know before deploying. The card sources are
in [`hf/`](hf/).

### Getting them

The download script checks files against the recorded SHA-256 digests. It skips
StartLux-Decision unless you request a specific model. Those weights require
attribution and are for noncommercial use only.

```bash
scripts/fetch_models.sh                          # default downloads
scripts/fetch_models.sh startlux-decision-v1.1-0.8b-instant-w8  # CC BY-NC 4.0
scripts/fetch_models.sh yolov8n_rk3588.rknn      # just the files named
```

Without a checkout, use plain `curl` (or `hf download`):

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
hf download ruisv/rcdl-ppocr --local-dir ppocr
```

Both honour `HF_ENDPOINT`. Where huggingface.co is slow or unreachable, point it
at a mirror, for example `export HF_ENDPOINT=https://hf-mirror.com`.

**Keep the file names.** The tests, examples and benchmarks look models up by
these exact names. The suffixes say which build a file is (`_fp16`, `_i8`,
`_logits`, an input size), and those builds differ in how they must be fed.

## What each verified model's licence allows

The licence on a repository is often not the licence on its weights. A checkpoint
also inherits restrictions from the weights it was fine-tuned from and from the
data it was trained on. The table is grouped by what you may do with the compiled
file (`.rknn`, or `.rnpu` for RCDL's own NPU runtime). Where no upstream source answers the question, the model is not
published: silence is not permission.

| what you may do with the compiled file | models | published |
|---|---|---|
| **Redistribute, including commercially** | PP-OCR v4/v5/v6 (Apache-2.0 on code and every model card) · Depth-Anything-V2 **Small** (Apache-2.0 on code and weights) · SigLIP base/16 (Apache-2.0) · XFeat (weights committed in the Apache-2.0 repo) · Real-ESRGAN Compact (BSD-3-Clause, weights released by the copyright holder) · Silero VAD v6.2.3 (MIT on code and weights) · Paraformer-large (FunASR Model License: use, modify and share, keeping the source, authors and model name) | yes |
| **Redistribute, with attribution** | SenseVoice-Small (FunASR Model License, as Paraformer: keep the source, authors and model name) | yes |
| **Redistribute, including commercially** | Kokoro-82M v1.1-zh speech synthesis (Apache-2.0 on code and weights; its Mandarin voices from a professional dataset its owner granted, its English ones synthetic, as the model card says), with its lexicon from jieba's dictionary (MIT) and pypinyin's readings (MIT) and misaki's frontend rules (Apache-2.0), its English lexicon from misaki's US dictionaries (Apache-2.0) and the CMU Pronouncing Dictionary (BSD-2-Clause, its notice at the head of the file) and a table of readings by context drawn from public-domain books · CAM++ zh-en speaker embedding (3D-Speaker, Apache-2.0) · MiniFASNet V2 / V1SE face liveness (Silent-Face-Anti-Spoofing, Apache-2.0 on code and weights; its training data's terms are not stated) · Depth-Anything-V2 Metric **Small**, indoor and outdoor (Apache-2.0; the Base / Large metric models are non-commercial) · EfficientAT mn10_as audio tagging (MIT on code and weights; trained on AudioSet; the class names are AudioSet's ontology, CC BY-SA 4.0) · RF-DETR Nano detection and RF-DETR-Seg Nano instance segmentation (Apache-2.0 on code and weights, Roboflow; its DINOv2 backbone Apache-2.0; trained on COCO) · D-FINE Nano detection (Apache-2.0 on code and weights; trained on COCO) · PP-DocLayout_plus-L and PP-DocLayout-S document layout, PP-LCNet document orientation (Apache-2.0, PaddleOCR) · PE-Core-S16-384 image-text embedding (Apache-2.0 on code and weights, Meta) · Moonshine v2 streaming small English speech recognition (MIT; Moonshine's non-English models are under another licence) · Lite Any Stereo V2 S stereo matching (MIT on code and weights) · EdgeTAM video object tracking (Apache-2.0 on code and weights) · Qwen3.5-0.8B and Qwen3.5-2B language models and the 0.8B's vision encoder (Apache-2.0 on the weights, Alibaba's Qwen team) · PaddleOCR-VL-1.8 document recognition and its vision encoder (Apache-2.0 as its model card states, PaddlePaddle; the repository has no LICENSE file of its own) | yes, `.rnpu` |
| **Redistributable, with one thing worth checking** | Matcha-TTS zh-en and its Vocos vocoder: the cards declare Apache-2.0, but the training data is undisclosed, and the author's earlier zh-en model was trained with a recipe built on the Baker corpus (BZNSYP, non-commercial). Check before a commercial build | yes |
| **Redistribute; commercial use only below a revenue threshold** | LFM3-1.7B, LFM3-VL-2B and d1-2B (Liquid AI, LFM Open License v1.0): a legal entity with annual revenue of US$10 million or more (counting the entities it controls, is controlled by or shares control with) needs a license from Liquid AI for commercial use; non-profits may use them for research. A copy must carry the license, and changed files must say so: each directory has the `LICENSE` and a `NOTICE.md` of what the conversion changed | yes |
| **Redistribute under copyleft** | YOLOv8n, YOLO11n, YOLO26n and their seg / pose / obb / cls variants (Ultralytics, **AGPL-3.0**): software that ships them falls under AGPL-3.0; a closed or commercial product needs Ultralytics' Enterprise licence | yes |
| **Not yet checked to the end** | RTMW-s (Apache-2.0, trained on a mix of datasets) · LVFace-T (MIT code and weights, trained on Glint360K, a face dataset released for research) · RTMO-s (Apache-2.0, OpenMMLab; trained on Body7, seven pose datasets whose terms differ) · RetinaFace (MIT code, trained on WIDER FACE) · ResNet-18 (ImageNet) | not yet |
| **Non-commercial** | StartLux-Decision v1.1 (StartLux Labs, CC BY-NC 4.0) · PP-LiteSeg and YOLO26n-sem (trained on **Cityscapes**, which bars commercial use of models trained on it; YOLO26n-sem is also AGPL-3.0) · YOLOP (MIT code, but **BDD100K** limits commercial use) · ArcFace R50 (InsightFace weights are non-commercial research only) · YOLOE-11s (AGPL-3.0, and its vocabulary is embedded with Apple's MobileCLIP text encoder, whose weights are licensed for **non-commercial research only**) | no |
| **Unresolved** | sherpa-onnx KWS zipformer zh-en 3M (the wake word; released with no model licence and no word on its training data) · NeuFlow v2 (Apache-2.0 code; trained on FlyingThings3D, whose terms are research-only and silent about trained models) · OSNet (MIT code; every ReID-useful checkpoint is trained on MSMT17 or Market-1501 under academic-only terms) · EdgeSAM (the upstream repository states no licence at all) | no |

Unpublished models stay convertible: the input contract and the conversion notes
for each one are in [`docs/MODELS.md`](../docs/MODELS.md).

**RCDL itself is Apache-2.0, and that does not change any of the above.** It is a
general-purpose runtime that loads any `.rknn` or `.rnpu`; the terms in this table
apply to the weights and the compiled files.

## Text embedding models (converted by script, not published here)

Two text-side models are converted by the repository's own scripts instead of
being published as builds: `google/embeddinggemma-2` (Apache-2.0 as its model
card states; the text tower is 264 MB fp16 `.rnpu` + a 268 MB bf16
word-embedding table + `tokenizer.json`) and OFA-Sys
`chinese-clip-vit-base-patch16` (Apache-2.0; image tower 184 MB, text tower
176 MB). Neither is prebuilt in `models/`; the `embeddinggemma2/*` rows in
`scripts/fetch_models.sh` only fill from the conversion host. Otherwise run
`scripts/embeddinggemma2_export.py` / `scripts/chinese_clip_export.py` against
the Hugging Face download and compile with `scripts/rnpu` — steps and measured
numbers are in `docs/MODELS.md` ("EmbeddingGemma 2's text tower on the board:
a text-only semantic index" and "Chinese-CLIP: the text side is a query, not a
table"). EmbeddingGemma 2's image side is not converted: it needs the Gemma 4
vision tower and the text tower again over image soft tokens.

## Speech models

Voice activity, Paraformer recognition and Matcha + Vocos synthesis are
published above, and so are SenseVoice-Small (multilingual recognition with
language, emotion and audio-event tags), Moonshine (English recognition),
Kokoro (synthesis), CAM++ (speaker embedding) and EfficientAT (sound events),
which run on RCDL's own NPU runtime only (`.rnpu`). The wake-word model is not
published: its licence is unresolved. How to
build every speech graph for RK3588, the wake word included, and the four things
a clean conversion gets wrong there, is in [`speech/`](speech/).

## Layout

```
model_zoo/
  README.md          this page
  hf/<repo>/README.md  the model card published as that Hugging Face repo's README
  publish_hf.py      uploads a repo's files and card, then checks every byte arrived
  speech/            fp16 RK3588 builds of the speech models, and the rewrites they need
  npu_open/          models for the experimental open NPU backend (no librknnrt): ResNet18
```

The list of published files and their SHA-256 sums lives in one place, the
registry in [`scripts/fetch_models.sh`](../scripts/fetch_models.sh), and both the
fetch script and `publish_hf.py` read it.

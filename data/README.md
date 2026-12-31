# data/

Small assets the board tests and examples use, committed so results are
reproducible without depending on anything board-specific. Both roots are
env-overridable: `RCDL_IMAGES`, and `RCDL_MODELS` for the (gitignored) `models/`
directory alongside this one.

## images/

| file | used by | what it is |
|------|---------|------------|
| `bus.jpg` | detection, instance seg, pose, tracking | Ultralytics COCO sample — 1 bus + 4 people, the pinned expectation in `tests/test_detection_board_py.py` |
| `zidane.jpg` | pose, face | two large clear faces and two people, so keypoints and landmarks are easy to judge by eye |
| `ocr.jpg` | OCR | a Chinese product label, 16 text lines including one vertical and one rotated |
| `obb.jpg` | oriented boxes | DOTA aerial scene — planes and a parking row of vehicles |
| `cityscapes.png` | semantic segmentation | the PP-LiteSeg sample street scene (2048×1024) |
| `bird.jpg` | classification | ImageNet sample |
| `space_shuttle_224.jpg` | classification | ImageNet sample, already 224x224 — the pinned expectation is class **812**, "space shuttle" |

**`obb.jpg` is a progressive JPEG**, which the VPU's JPEG core cannot decode
(it does baseline and extended-sequential Huffman only). Read that one with
OpenCV; `rcdl::JpegDecoder` will decline it and say so via `lastError()`.

## OCR character dictionary

`ppocr_keys_v1_6625.txt` — `blank` + PaddleOCR's `ppocr_keys_v1.txt` (6623
entries) + a trailing space = **6625 classes**, which is exactly the channel
count of the `ppocrv4_rec` recognition model. That equality is not incidental:
`TextRecognizer` uses the dictionary size to work out which axis of a
`[1,T,C]` / `[1,C,T]` output is the class axis, so a mismatched dictionary is
detected rather than silently producing garbage text.

Other PP-OCR versions use different tables (v5 is 18385 classes, v6 is 18710);
add the matching one if you deploy those models.

## audio/ — speech samples for ASR

Four utterances from the **AISHELL-1** test set (16 kHz mono PCM16, 2.7–3.9 s),
with their reference transcripts in `transcripts.tsv` (`file<TAB>text`). Used by
`tests/test_asr_board_py.py`, which expects the Paraformer build to transcribe
all four exactly. Clips 2–4 end on a character that only the CIF tail weight
fires, so they also catch a CIF that loses it. AISHELL-1 is released under the
Apache License 2.0 (OpenSLR SLR33), so the clips ship with the repo.

## kws/ — keyword-spotting reference

`kws_encoder_ref.npz` (`encoder_out`, 92 × 320): the float KWS encoder's output
for `audio/aishell1_test_1.wav`, streamed chunk by chunk as on the board.
`tests/test_kws_board_py.py` checks the NPU build against it; the wake words
themselves are synthesised on the board with `TextToSpeech`.

## vad/ — VAD reference

`silero_ref.npz` (`probs`): the float Silero VAD v6.2.3 ONNX's speech
probability for each 512-sample chunk of the signal `tests/test_vad_board_py.py`
builds from `audio/` (0.5 s silence, clip 1, 1.2 s, clip 3, 1.2 s). The NPU build
is checked against it.

## tts/ — vocoder inputs and references

Two Matcha-TTS (zh-en) mel spectrograms, `matcha_mel_00.npy` (80 × 136, one
chunk) and `matcha_mel_36.npy` (80 × 245, two chunks), with the float Vocos
output for each (`vocos_float_*.wav`, 16 kHz PCM16) and the sentences in
`texts.tsv`. Used by `tests/test_vocoder_board_py.py`, which checks the NPU
Vocos build against the float waveforms and runs the result back through
Paraformer. The mels are the acoustic model's output on sherpa-onnx's own front
end (punctuation tokens, sentence split, noise scale 1.0), so they are what the
vocoder sees in deployment.

`frontend_ref.json` holds 100 sentences with the token ids sherpa-onnx's own
front end produces for them (from its debug log); `tests/test_tts_frontend.py`
requires `MatchaFrontend` to reproduce every one. `matcha_ref_00.npz` and
`matcha_ref_36.npz` hold, per sentence, the token ids, the durations and the
float acoustic model's mel with the decoder noise off, which
`tests/test_tts_board_py.py` compares the NPU build against.

## speaker/ — speaker embedding reference

`campplus_zh_en_ref.npz` (`clip1`, `clip3`): the float CAM++ zh-en model's
(3D-Speaker, through sherpa-onnx's ONNX export) unit embeddings of
`audio/aishell1_test_1.wav` and `aishell1_test_3.wav`, computed from
`SpeakerEmbedder`'s own front-end features, windowed and averaged as it does.
`tests/test_speaker_board_py.py` checks the NPU build against them.

## face/ — liveness reference

`minifasnet_ref.npz` (`boxes`, `probs_a`, `probs_b`): the two faces RetinaFace
finds in `images/zidane.jpg`, and the float MiniFASNet V2 (2.7x) and V1SE (4.0x)
ONNX models' class probabilities for their crops, cut by the original rule and
resized with cv2.resize. `tests/test_liveness_board_py.py` checks the NPU builds
against them.

## depth/ — metric depth reference

`da2_metric_outdoor_ref.npz` (`depth_7`): the float Depth Anything V2 Metric
Outdoor Small ONNX model's depth in metres for `images/bus.jpg` resized to
518 × 518 with cv2.resize (INTER_LINEAR), every 7th pixel.
`tests/test_metric_depth_board_py.py` checks the NPU build against it.

## audio_tag/ — audio tagging reference

`efficientat_ref.npz` (`mel_40`, `probs`): AISHELL-1 clip 1 upsampled to 32 kHz
by `rcdl.upsample2x` and padded to 10 s; EfficientAT's own front end
(AugmentMelSTFT, eval mode) on it, every 40th frame, and the float mn10_as
model's 527 probabilities. `tests/test_audio_tag.py` checks `audio_mel`,
`tests/test_audio_tag_board_py.py` the NPU build.

## detr/ — RF-DETR reference

`rfdetr_nano_bus_ref.npz` (`dets`, rows x1, y1, x2, y2, score, class index):
`images/bus.jpg` stretched to 384 x 384 by OpenCV's bilinear resize (what
RCDL's CPU resize does), the float RF-DETR Nano ONNX on it, decoded by
`rcdl.decode_detr` at 0.5. `dfine_n_bus_ref.npz`: the same for D-FINE Nano at
640 x 640 (x / 255, its 80 contiguous classes). `tests/test_detr_board_py.py`
checks the NPU builds against them. `pp_doclayout_plus_l_page_ref.npz`: the
same for PP-DocLayout_plus-L at 800 x 800 (x / 255, 20 classes) on
`images/doc_page.jpg`, a page rendered for this test (made-up text in
DejaVu / Ubuntu fonts; its picture is `images/obb.jpg`).
`pp_doclayout_s_page_ref.npz`: PP-DocLayout-S on the same page at 480 x 480
(ImageNet mean / std), decoded by `rcdl.decode_box_scores` (0.5, NMS IoU 0.6);
`tests/test_box_score_board_py.py`.

`rfdetr_seg_nano_bus_ref.npz` (`boxes`, `logits`, `masks`): the float
RF-DETR-Seg Nano's rows for the five queries that pass 0.5 on
`images/bus.jpg` stretched to 312 x 312 by OpenCV, its 78 x 78 mask logits
among them.

## grounding_dino/ — GroundingDINO reference

`grounding_dino_tiny_person_bus_bus_ref.npz` (`dets`, rows x1, y1, x2, y2,
score, phrase index): the float GroundingDINO tiny (prompt `person bus`,
spans `1 2 person`, `3 4 bus`) on `images/bus.jpg` resized to 800 x 800 and
normalised to ImageNet mean / std, decoded at `box_thresh` 0.35 /
`text_thresh` 0.25; the boxes are in bus.jpg's pixels (810 x 1080), the phrase
index 0 is person and 1 bus. 4 people and 1 bus.
`model_zoo/grounding_dino/export_onnx.py --verify-tensors` writes the model's
own pixels and raw outputs; `tests/test_grounding_dino_board_py.py` checks the
`.rnpu` build against this file.

`mm_gd_tiny_person_bus_bus_ref.npz` (`dets`, same row shape): the same for
MM-Grounding-DINO (`openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det`,
Apache-2.0, the same prompt, spans, size and thresholds — its contrastive head
is the token match scaled by `1/sqrt(d_model)` with a learned bias, which the
exporter folds in). `tests/test_mm_grounding_dino_board_py.py` checks the
`.rnpu` build against this file. `mm_gd_tiny_person_bus_multi_ref.npz` holds
the float ONNX's inputs and raw outputs for the three-image regression
(`in0..2`, `out0_i` logits, `out1_i` boxes for `bus.jpg`, `bird.jpg`,
`zidane.jpg`, with an `images` name array); the same board test checks the
board's `zidane.jpg` and `bird.jpg` detections against it.

## coco_labels.txt

The 80 COCO classes of RCDL's detection models, in index order, one a line
(`rcdl.coco_class_name()`): the labels file of FFmpeg's `dnn_detect` filter
(`ffmpeg/README.md`).

## pp_doclayout_plus_l_labels.txt

PP-DocLayout_plus-L's 20 layout classes in index order, from its published
`inference.yml` (Apache-2.0).

## pp_doclayout_s_labels.txt

PP-DocLayout-S's 23 layout classes in index order, from its published
`inference.yml` (Apache-2.0).

## pose/ — RTMO reference

`rtmo_s_ref.npz` (`<image>_dets` x1, y1, x2, y2, score; `<image>_kpts` x, y,
visibility per joint): `images/zidane.jpg` and `images/bus.jpg` letterboxed to
640 x 640 by RCDL's CPU letterbox (BGR, pad 114), the float RTMO-s export
(end2end, its own NMS) on them, people at 0.3 or more, mapped back to source
pixels. `tests/test_rtmo_board_py.py`.

## doc_ori/ — document orientation reference

`pp_lcnet_doc_ori_page_ref.npz` (`probs`, 4 x 4): `images/doc_page.jpg` turned
0, 90 clockwise, 180 and 90 counter-clockwise, centre-cropped by
`rcdl.center_crop_box` (0.875) and OpenCV's bilinear resize to 224 x 224, the
float PP-LCNet_x1_0_doc_ori on each. `tests/test_doc_orientation_board_py.py`.

## face/lvface_t_ref.npz — LVFace reference

`crops` (2 x 112 x 112 x 3, RGB): the two faces of `images/zidane.jpg`, found
by RetinaFace and warped onto the five-point ArcFace template by OpenCV;
`embeddings`: the float LVFace-T's unit vectors for them.
`tests/test_lvface_board_py.py`.

## embedding/ — PE-Core reference

`pe_core_s16_bus_ref.npz` (`embedding`): `images/bus.jpg` stretched to 384 x
384 by OpenCV's bilinear resize (what the ImageEmbedder's CPU path does), the
float PE-Core-S16-384 image tower on it, unit length.
`tests/test_pe_core_board_py.py`.

## audio/librispeech_1272-128104-0000.wav

One LibriSpeech dev-clean utterance (speaker 1272, "Mister Quilter is the
apostle of the middle classes ..."), 16 kHz mono, 5.9 s. LibriSpeech is by
Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, from
LibriVox recordings, under CC BY 4.0. `tests/test_moonshine_board_py.py`.

## stereo/

`stereo_left.jpg`, `stereo_right.jpg`: one rectified pair from Lite Any
Stereo's repository (assets/Explorer_HD2K_SN28883284_20-42-06.png, its two
halves), each resized to 640 x 384, under its MIT licence:

> Copyright (c) 2025 Junpeng Jing
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

`las2_s_ref.npz`: the float ONNX model's disparity for the pair
(`scripts/las2_export.py`), averaged over 4 x 4 blocks.
`tests/test_stereo_board_py.py`.


## tts/

`kokoro_ref.npz`: Kokoro-82M v1.1-zh's own output (the kokoro package's
KModel, Apache-2.0, its harmonic source's noise off) for one Mandarin and
one English sentence of ours: the phonemes (misaki's, Apache-2.0), each
token's frames and the log-mel spectrum of the speech (80 bands, float16).
`kokoro_g2p_zh.tsv`: 30 Mandarin sentences of ours and misaki's phonemes
for them (ZHG2P, version 1.1). `kokoro_g2p_en.tsv`: 36 English sentences of
ours and misaki's phonemes for them (its English G2P, American, no
fallback). `tests/test_kokoro_board_py.py`.

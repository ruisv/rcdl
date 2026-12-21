# RCDL on-board benchmark

Every task on RCDL's own NPU runtime (the `.rnpu` builds), on two boards: an
RK3588S (BSP kernel 6.1.118) and an RK3588 (BSP kernel 6.1.141), both with NPU
driver 0.9.8 and RCDL from the 0.3.0 conda packages, each model on one NPU core
(the default). Regenerate with

```bash
python benchmarks/bench.py --figures --json benchmarks/results.json \
    --board RK3588S --markdown benchmarks/RESULTS.md
```

(`PYTHONPATH=build:python` in front from a source build). A second board's
columns come from its own `--json`, merged without running anything again:
`bench.py --rows benchmarks/results.json --board RK3588S --compare
RK3588=benchmarks/results_rk3588.json --markdown benchmarks/RESULTS.md`.
`--runtime rknn` runs the `.rknn` builds on librknnrt instead.

**How it was timed.** The CPU governor was `performance` for the run and the
process was pinned to the four A76 cores (`taskset -c 4-7`). The boards default
to `schedutil`, which clocks the CPU down while it waits for the NPU; under it
the rows that alternate NPU and CPU work measured up to about four times these
numbers, and different ones on every run, while the result column did not move.
The NPU stayed at its 1 GHz top clock either way.

`--figures` also draws one annotated check image per task into
`benchmarks/figures/` (the gallery in the README). They come out of the SAME run
as the numbers, so a figure cannot end up describing a different build from the
row beside it; a task whose figure fails to draw is re-measured without it
rather than dropped from the table. The figures here are the RK3588S's; the
RK3588's came out the same apart from the timings that four captions print.

**`infer` is the model run** as the runtime times it: on RCDL's runtime the
whole graph, its NPU segments and any CPU operators between them (on librknnrt,
`RKNN_QUERY_PERF_RUN`). **`e2e` is the whole task** — preprocessing, inference
and post-processing — because that is what a caller waits for, and for several
heads here the post-processing is the larger half. Both are medians over the
same nine runs, after a warm-up of at least a second, so they are what a steady
stream costs rather than a best case. A task built from several models (speech
recognition and synthesis, video tracking) has no single `infer`; its `e2e` is
one call: one clip, one sentence, one tracked frame.

**The `result` column is the point.** A model that got faster and stopped finding
the bus should not look like an improvement, so every row states what it actually
produced, and wherever there is a right answer it says how close the result
came: a reference transcript, a known motion, the float model's output. Both
boards produced the same result on every row. A model that is not staged is
reported as skipped rather than dropped (put it in `models/`; see
`docs/MODELS.md`).

<!-- BENCH:BEGIN -->
| task | infer ms (RK3588S) | e2e ms (RK3588S) | infer ms (RK3588) | e2e ms (RK3588) | model MB | result |
|---|---|---|---|---|---|---|
| det | 12.47 | 15.1 | 12.47 | 15.9 | 3.1 | 1 bus, 4 person |
| det_yolo11 | 15.15 | 17.8 | 15.14 | 17.8 | 2.9 | 1 bus, 4 person |
| det_yolo26 | 16.05 | 18.7 | 16.00 | 18.6 | 3.0 | 1 bus, 4 person |
| det_rfdetr | 131.41 | 132.7 | 130.35 | 131.6 | 186.3 | 1 bus, 4 person |
| det_dfine | 76.46 | 79.8 | 82.76 | 87.0 | 9.8 | 1 bus, 4 person |
| cls | 3.15 | 3.4 | 3.13 | 3.4 | 11.3 | 812:0.956, 404:0.009, 627:0.004 |
| cls_yolo26 | 1.35 | 1.6 | 1.33 | 1.6 | 2.9 | 812:0.988, 405:0.004, 867:0.002 |
| instance_seg | 16.73 | 38.8 | 20.34 | 45.2 | 3.4 | 5 instances |
| instance_seg_rfdetr | 211.42 | 214.4 | 210.16 | 213.0 | 81.3 | 5 instances: 1 bus, 4 person |
| semantic_seg | 17.87 | 45.1 | 16.37 | 33.2 | 8.0 | 2048x1024 map, 11 classes present |
| semantic_seg_yolo26 | 13.62 | 23.6 | 11.61 | 19.2 | 1.6 | 2048x1024 map, 10 classes present |
| pose | 13.59 | 16.4 | 13.51 | 16.6 | 3.4 | 4 people, 44 joints over 0.5 |
| pose_rtmo | 57.20 | 64.9 | 56.67 | 64.3 | 23.1 | 4 people, 44 joints over 0.5 |
| obb | 11.56 | 15.8 | 11.29 | 15.3 | 3.1 | 30 rotated boxes |
| depth | 100.11 | 103.5 | 113.34 | 116.6 | 37.4 | 810x1080 disparity [0.00,0.96] |
| depth_metric | 574.69 | 579.5 | 565.32 | 570.0 | 81.5 | 810x1080 metres [4.2, 38.1]; nearest bus 12.5 m, person 9.6 m; median difference from the float model 0.10% |
| stereo | 207.59 | 211.9 | 192.41 | 196.6 | 24.4 | 640x384 disparity, 1-99% range 0.3-17.4 px |
| ocr | 24.41 | 206.3 | 21.35 | 203.3 | 7.6 | 16 boxes, 15 lines read |
| ocr_v6 | 69.30 | 367.2 | 68.04 | 363.0 | 53.5 | 16 boxes, 15 lines read |
| doc_layout | 415.18 | 417.4 | 408.68 | 411.2 | 94.3 | 1 figure_title, 1 formula, 1 formula_number, 1 header, 1 image, 1 number, 4 paragraph_title, 4 text |
| doc_layout_fast | 19.56 | 21.6 | 19.27 | 21.4 | 2.8 | 1 header, 1 image, 3 paragraph_title, 4 text |
| doc_orientation | 2.76 | 3.2 | 2.81 | 3.2 | 3.4 | 4/4 turns read right, top scores 0.93, 0.93, 0.93, 0.93 |
| face | 2.17 | 3.9 | 2.14 | 3.7 | 0.5 | 2 faces, best 0.998 |
| reid | 3.42 | 3.7 | 3.38 | 3.7 | 0.7 | 4 crops, cross-similarity max 0.447 |
| features | 17.54 | 47.2 | 16.51 | 45.7 | 0.8 | 4096+4096 features, 1986 matches (+206 ms to match) |
| superres | 52.56 | 58.9 | 50.97 | 56.9 | 2.4 | 128x128 -> 512x512, 1 tile(s) |
| flow | 271.02 | 280.1 | 280.43 | 289.7 | 58.8 | 512x384 field, EPE 0.039 px vs an 8 px shift |
| promptable_seg | 171.03 | 242.1 | 162.22 | 227.8 | 37.0 | box -> 28.7% of the frame @ 0.969 (encode 186 ms + prompt 56 ms) |
| wholebody | 11.33 | 12.8 | 11.27 | 12.7 | 31.7 | 133/133 keypoints over 0.3, one person |
| face_recognition | 21.19 | 21.9 | 20.99 | 21.7 | 107.8 | 4 faces, worst cross-identity similarity 0.065 |
| face_recognition_lvface | 18.07 | 19.0 | 18.46 | 19.4 | 59.1 | 4 faces, worst cross-identity similarity 0.145 |
| liveness | 0.77 | 2.3 | 0.75 | 2.2 | 1.8 | 2 faces, live scores 0.48, 0.94 (on the reference boxes: 0.57, 0.98; the float models: 0.57, 0.98) |
| zero_shot | 169.59 | 170.9 | 166.79 | 168.1 | 69.1 | bus -> bus, bird -> bird, space_shuttle -> airplane |
| video_tracking | — | 897.5 | — | 882.6 | 167.2 | box on frame 0, 10 frames from memory: IoU with the known motion min 0.943, mean 0.949 |
| open_vocab | 31.78 | 34.5 | 31.19 | 33.9 | 9.3 | 80 prompts -> 1 bus, 4 person, 1 stop sign, 1 tie |
| open_vocab_prompts | 30.98 | 33.7 | 29.15 | 31.7 | 9.3 | 6 prompts -> 4 sneakers, 1 sunglasses |
| open_vocab_seg | 48.36 | 79.0 | 40.56 | 66.1 | 10.0 | 80 prompts -> 1 bus, 4 person, 1 stop sign, 1 tie |
| panoptic_drive | 65.10 | 78.0 | 63.86 | 75.8 | 7.8 | 18 vehicles, drivable 21.2%, lane 1.7% of the frame |
| asr_sensevoice | — | 377.8 | — | 365.1 | 481.1 | en [en HAPPY Speech] 1/17 words wrong; zh [zh] 0/14 characters wrong: 有时候人生是计划赶不上变化的， |
| asr_moonshine | — | 818.4 | — | 758.9 | 441.8 | 0/17 words wrong: Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel. |
| tts_kokoro | — | 2495.5 | — | 2480.9 | 320.6 | 5.6 s of speech in 2496 ms (real-time factor 0.44); Moonshine hears 0/12 words wrong; zh: SenseVoice hears 今天天气很好，我们去公园散步吧。 (0/14 wrong) |
| speaker | 41.65 | 45.5 | 37.55 | 41.2 | 14.8 | same voice, two sentences: >= 0.869; a Kokoro voice against any other voice: <= 0.272 |
| audio_tag | 26.11 | 111.3 | 25.46 | 108.8 | 9.8 | speech -> Speech 0.81; 1 kHz tone -> Beep, bleep 0.86; white noise -> Static 0.47 |
| vlm | — | 1840.1 | — | 1733.2 | 1004.9 | 42 tokens in 1.8 s: A man in a beige coat stands beside a large bus ... |
| llm_tools | — | 6696.8 | — | 6466.0 | 1961.0 | get_weather({"city": "Hangzhou", "date": "tomorrow"}), then 24 tokens, 6.7 s |
| doc_parse | — | 30161.1 | — | 28431.9 | 1404.1 | 14 elements, 11 read, 30 s; 1 figure_title, 1 formula, 1 formula_number, 1 header, 1 image, 1 number, 4 paragraph_title, 4 text |
<!-- BENCH:END -->

Reading the table:

* **Post-processing still decides several rows.** `instance_seg` spends more
  than half of its time assembling masks; `features` spends ~200 ms matching
  4096 against 4096 descriptors, against ~18 ms of model run; `ocr`'s `e2e` is
  16 crops through the recogniser, one inference each, which is why one number
  there is eight times the other (its `infer` is the detector's).
* **The slowest rows are large float models, and their time is the model's.**
  `depth_metric` (a ViT-S at 518 x 518), `doc_layout` (RT-DETR-L at 800 x 800),
  `instance_seg_rfdetr` and `zero_shot` run in fp16 and spend almost all of
  `e2e` inside the model run. `video_tracking` runs four of its five models per
  frame (frame encoder, memory attention, a mask decoder, memory encoder) on one
  core; spread over the three cores (`core=NpuCore.ALL`) a tracked frame took
  about 490 ms on the RK3588. `promptable_seg` is an encoder that runs once per frame plus
  a decoder that runs once per prompt, and the split is the whole point of that
  head.
* **`wholebody` is per PERSON**, not per frame — top-down, unlike `pose` and
  `pose_rtmo`, which answer for everybody in one pass.
* **Newer is not faster on this NPU.** YOLO11n and YOLO26n both run slower than
  YOLOv8n here (15 and 16 ms against 12.5) while finding the same 1 bus + 4
  people.
* **`panoptic_drive` is ONE inference and three decoders** — an anchor-based
  detector plus two full-frame masks — so `infer` is a single model run and the
  gap to `e2e` covers the anchor decode and both mask projections.
* **The vocabulary size does not change what `open_vocab` costs**: YOLOE's text
  comparison happened at conversion time, so the board runs an ordinary LTRB
  head, and 80 prompts cost what 6 do. The `result` column is the interesting
  part — the six-prompt build finds `sneakers`, which COCO has no class for.
* **The speech rows are measured against what was said.** SenseVoice gets one
  word of LibriSpeech's 17 wrong (`Quiter` for `Quilter`) and the Mandarin clip
  right; Moonshine gets all 17. Kokoro speaks 5.6 s in 2.5 s, and what it says is
  read back by the other two: every word, in both languages. `speaker` keeps
  each voice together across sentences (0.87 and above) and apart from the
  others (0.27 at most); `audio_tag` names speech, a pure tone and white noise.
* **The language-model rows** (`vlm`, `llm_tools`, `doc_parse`) were added with
  RCDL 0.11.0's packages, one run each rather than a median of nine: `e2e` is the
  time from the question to the reply's last token (for `doc_parse`, from the page
  to its Markdown), on the NPU's three cores, and there is no single `infer`. The
  `result` is the reply itself; their figures show it. `doc_parse` reads 11 of
  the page's 14 elements (not the image, the header and the page number), each
  with a vision encoder run of about 2 s.
* Model size is the `.rnpu` on disk (for a language model, its directory). Float
  builds store their weights as fp16, hence the large speech models (SenseVoice
  481 MB, Moonshine's two parts 442 MB, Kokoro's five 321 MB).

The accuracy numbers behind the `result` strings — what each build was measured
against, and why several ship float rather than int8 — are in
[`docs/MODELS.md`](../docs/MODELS.md).

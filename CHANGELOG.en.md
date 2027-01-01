# Changelog

[中文](CHANGELOG.md)

All notable changes to RCDL are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Chinese-CLIP ViT-B/16 Chinese text-to-image search (export and query-table scripts).** `scripts/chinese_clip_export.py` exports OFA-Sys/chinese-clip-vit-base-patch16 (Apache-2.0) as two ONNX models: the image tower (RGB squashed to 224×224, the ImageNet-style mean/std folded in, output `[1,512]`) and the 12 transformer layers of the text tower (the input is the token embeddings ALREADY looked up, `[1,52,768]` — the word-embedding `Gather` stays wherever the tokenizer runs, while the embeddings module's position and token-type tables and its LayerNorm stay in the graph; it takes the `[CLS]` position and projects). cn_clip's encoder runs without an attention mask, so the padding rows are part of what the reference saw — keep them. The fp16 builds are 184 MB and 176 MB (attention fused per head, softmax along the token axis, no legalisation surprises; the image tower is a ViT, so like SigLIP there is no int8 build). `scripts/chinese_clip_queries.py` encodes a Chinese query list on the host into an `[N,512]` unit-length table (`.npy` with a labels sidecar); the board searches it with the existing `engine.embedder()` and `EmbeddingBank` — no new task class. Measured on an RK3588 (RCDL 0.13.0 bindings): the image tower lands cosine 1.0000 against the f32 ONNX reference (4 frames, 102–129 ms each), the text tower 0.999–1.000 (10 queries), and the end-to-end search ranks `bus.jpg` under 「一辆公交车」 and `bird.jpg` under 「一只鸟」. The tokenizer is now on the board, torch-free: `scripts/chinese_clip_tokenizer.py` re-implements BERT's BasicTokenizer + WordPiece in pure python (same vocab.txt, zero dependencies), byte-identical to transformers 4.57 on 15 queries covering Chinese, mixed English, fullwidth, punctuation and digits; measured on the RK3588 with zero id mismatches, and the full board-side pipeline (tokenize → word-embedding lookup → fp16 tower) runs ~40 ms per query with cosine 0.9988–0.9993 against the host-built table and unchanged top-1. `scripts/chinese_clip_queries.py` gains a torch-free path (`--vocab-txt`/`--emb-table`/`--text-onnx`, the tower through onnxruntime) whose table agrees with the torch path at cosine 1.000000. The W8 text build was evaluated and rejected: the 92 MB int8 build (`--precision int8 --int8-linear`, a 58-query domain calibration set) drifts to cosine 0.63–0.70 vs the f32 reference (minmax; 0.65–0.71 with mse, `--bias-correct` no change) — 12 transformer layers of rounding accumulated into a unit-length vector, SigLIP's int8 collapse class again; core retrieval survives but 2 of 4 images re-order their top-1, which a snapshot search cannot ship, so the text tower stays fp16 (176 MB). The export script carries a built-in check against the transformers reference (the cross-modal similarity matrix agrees to 2.7e-5); transformers 4.57's `get_text_features` reads `pooler_output`, which is None for this checkpoint (built without a pooler), so the scripts compute the reference themselves under cn_clip's argmax/`[CLS]` semantics. Steps and the measured numbers are in `docs/MODELS.md` under "Chinese-CLIP: the text side is a query, not a table".
- **EmbeddingGemma 2 evaluated (image search keeps Chinese-CLIP).** `google/embeddinggemma-2` (Apache-2.0; 740M: 270M text tower, 170M vision, 300M audio; 768-d) was assessed and the new `scripts/embeddinggemma2_export.py` exports its text tower as ONNX: inputs `inputs_embeds [1,128,512]` (already scaled by sqrt(512)) and `attention_mask [1,128]`, output `[1,768]` mean-pooled over valid tokens (normalise in numpy); 548 MB f32, onnxruntime vs torch cosine 1.00000000; needs a transformers with `embedding_gemma2` (5.20.2 here; 4.57.6 has none). On an RK3588 (RCDL 0.13.0 bindings): the fp16 `.rnpu` is 264 MB, cosine 0.999999 vs the f32 reference on ten short queries and 0.999997–0.999998 on six long queries filling the 128-token window, no NaN, 132.8 ms/query; int8 (`--precision int8 --int8-linear`, 64-query domain calibration) is 135 MB with cosine 0.9596–0.9858 (mean 0.9758), 136.9 ms/query and roughly half the top-1 margins — not adopted. The model card warns against float16 (activation range); the compiler flagged 17 of 48 activation tables with under 6× headroom on the sample, yet the tested inputs (≤128 tokens) did not overflow. The image embedding is not a single tower: it needs the Gemma 4 vision tower (170M) plus the same text tower over ~270 image soft tokens, a new pipeline that was not ported. Quality (host fp32, 18 Chinese queries × 8 images, the Chinese-CLIP baseline on the same set): query→image top-1 7/9 for EG2 vs 8/9 for Chinese-CLIP (the two misses by 0.005–0.007), image→query on the strict label 8/8 vs 6/8 (both semantically 8/8). Verdict: keep Chinese-CLIP fp16 for on-board image search; the EG2 text tower is a candidate for a text-only semantic index (the pure-python tokenizer and the text-encoding scripts are the next entry). Numbers and steps: `docs/MODELS.md`, "EmbeddingGemma 2: a text tower that runs, and an image side that is another model".
- **EmbeddingGemma 2's text tower on the board: a text-only semantic index.** `scripts/embeddinggemma2_tokenizer.py` is a zero-dependency pure-python implementation of the model's Gemma tokenizer (reads tokenizer.json: the 24 added tokens are split out first, ASCII space -> U+2581, 514,906 BPE merges with `<0xXX>` byte fallback, `<bos>+ids+<eos>`, post-processor-style truncation that keeps the special tokens, right-padded mask); it matches transformers 5.20.2 on 664 texts (Chinese, English, mixed, punctuation, digits, fullwidth, emoji, whitespace, special tokens, long texts) with zero id / truncation / pad / mask mismatches; on the RK3588 18 queries give 0 mismatches at 0.19 ms/text and tokenizer.json loads in 1.8 s at startup. `scripts/embeddinggemma2_text.py` encodes a text list: pure-python tokenizer -> uint16 bf16-bit word-embedding table lookup (×sqrt(512), or the scaled f32 table) -> text tower (onnxruntime on the host, `rcdl.Engine` on the board) -> mean pool over valid tokens -> L2-normalised [N,768] `.npy` + labels; `--kind query|document|plain` applies the model card's instruction prefixes. On board .3 (fp16 264 MB `.rnpu` + 268 MB table, RCDL 0.13.0): 8 Chinese queries and 24 candidate documents (with close negatives) encode in 142.4 ms/query and 137.1 ms/document including tokenizer and lookup; cosine 0.999996–0.999999 against the host f32 reference; `rcdl.EmbeddingBank` returns the gold document at top-1 for 8/8 queries (host f32 too), identical top-3 sets, largest score difference 6.8e-4, smallest top-1 margin 0.0637 (host) / 0.0636 (board). Limits: the export is fixed at 128 tokens (longer texts are cut at the window); the test set is a small hand-built one and only shows the pipeline works. **Re-checked on the board's RCDL 0.15.0 runtime** (`/home/linaro/mm-gd-src`, built from 0.15.0 source; the first runs used the 0.13.0 bindings): the same 8 queries × 24 documents encode in 138.7 ms/query and 135.1 ms/document, the tokenizer has 0 mismatches, retrieval is still 8/8 at top-1, and the vectors are bit-identical to the 0.13.0 run (max |Δ| 0.0); in a same-window A/B (18 queries × 3 reps) the tower takes 140.3 ms/query on 0.15.0 vs 149.0 ms on 0.13.0, both cosine 0.999998–0.999999 (another session's `cmake --build -j8` on the same 8 cores pushed one 0.15.0 reading to 320 ms; the numbers here are from a load-2.6 window); the Chinese-CLIP board E2E re-run on 0.15.0 reproduces its 0.13.0 output (10 queries in 405 ms ≈ 40 ms each, cosine 0.9988–0.9993, image tower 100.9–103.3 ms, same top-1 labels); the `.rnpu` format (3/4) is read by both runtimes, no recompilation needed. Steps and numbers: `docs/MODELS.md`, "EmbeddingGemma 2's text tower on the board: a text-only semantic index".
- **`TextEmbedder` text-tower task class and Python binding (in-repo).** `include/rcdl/tasks/embedding.h` / `src/tasks/embedding.cc` add `rcdl::TextEmbedder`: construction checks the engine has exactly two float32 inputs (`[1,seq,hidden]` token embeddings + `[1,seq]` attention mask) and resolves `dim/seq/hidden`; `embed()` runs the engine and decodes the mean-pooled output (`outputAsFloat` + `decodeEmbedding`) with optional L2 normalisation. The word-embedding `Gather` and the tokenizer stay with the caller; the C++ side holds no tokenizer format and no 262144-word vocabulary. `src/python/rcdl_py.cc` binds `TextEmbedder` (`engineFrom`/`keep_alive`, `floatData`/`elemCount`, `gil_scoped_release`); `python/rcdl` exports it and adds `Engine.text_embedder()` and `rcdl.embed_text()` (feed the looked-up, sqrt(hidden)-scaled `[1,seq,hidden]` embeddings plus the mask, get back a unit-length `[dim]` vector). In-repo tests: `tests/test_embeddinggemma2.py` (a synthetic tokenizer.json for the BPE one-best-merge-per-step / byte fallback / added tokens / special-preserving truncation / right-padded mask, the real tokenizer.json against the transformers 5.20.2 reference ids, the bf16 table decode and the prefix pipeline; on Windows run with `--noconftest` — the repo conftest uses POSIX `pthread_sigmask`) and `tests/test_embeddinggemma2_board_py.py` (token ids -> table lookup -> TextEmbedder -> EmbeddingBank top-1 vs the host f32 reference), with `tests/fixtures/embeddinggemma2_text_ref.npz` and `embeddinggemma2_tokenizer.json`. A 0.15.0 source build on the board (`/dev/shm/eg2-src` from this repo's tar, the 0.15.0 runtime's nanobind headers) links `rcdl_py` with TextEmbedder with 0 errors and runs `pytest` 16 passed. `scripts/fetch_models.sh` registers `embeddinggemma2/*` (convert rows); `model_zoo/README.md` gains "Text embedding models (converted by script, not published here)".
- **EmbeddingGemma 2's image side (vision tower + long-context text tower over soft tokens) exported and verified on the board (image search keeps Chinese-CLIP).** New `scripts/embeddinggemma2_image_export.py` exports the Gemma 4 vision tower `eg2_vision_280.onnx` (`pixel_values [1,2520,768]` + `image_position_ids [1,2520,2]` -> soft `[1,280,512]` + `soft_mask [1,280]`, 671.7 MB; the forward derived from transformers 5.20.2's `modeling_gemma4` `pixel_position_ids` / `masked_fill` / `one_hot` weighted pooling) and a long-context text tower `eg2_text_284.onnx` (`inputs_embeds [1,284,512]` + `attention_mask [1,284]` -> `[1,768]`, `position_ids=cumsum(mask)-1`, mean pool, 548.6 MB). `scripts/embeddinggemma2_image.py` runs the two graphs (`--inputs` with the processor's tensors, `--images` with a PIL preprocess); the soft tokens go into `[<bos>,<|image|>,…,<image|>,<eos>]` (BOS=2/BOI=255999/EOI=258882/EOS=1, padding slots mask 0). Host onnxruntime over the two graphs vs the full model is cosine 1.00000000 on bus.jpg and all eight eval images; the board fp16 builds (vision 358 MB, 3,492 NpuConv; text 264 MB, 3,620 NpuConv) land cosine min 0.999981 / mean 0.99999 on the eight, norm 1, no NaN. But each image takes 13.5–17.4 s on the board (the 358 MB vision tower plus the 284-token text tower on the CPU/PL path), two orders of magnitude over Chinese-CLIP's ~110 ms image tower — so on-board image search keeps Chinese-CLIP fp16 and EG2 stays the text-only index. The compiler warns several activation tables have under 6× fp16 headroom, so the sample must carry the widest range the model will see. Steps and numbers: `docs/MODELS.md`, "EmbeddingGemma 2's image side: a vision tower plus the text tower over soft tokens".
- **GroundingDINO phrase detection with the prompt baked in at export.** `GroundingDinoDetector` (`include/rcdl/tasks/grounding_dino.h`) and Python's `engine.grounding_dino_detector()` run the image side of GroundingDINO tiny: the text tower (BERT) runs once on the host at export, its text features, token mask and position ids folded into the graph, so the on-board model has one image input and two outputs (`logits[1,900,256]`, `boxes[1,900,4]`); another prompt is another export. Each phrase's token span is written beside the model by the exporter as `<stem>.prompt.txt` (`<begin> <end> <label>`), and the detector checks the spans fit the model's token count; a phrase scores as its largest token probability inside the span and is kept when it reaches both `text_thresh` (0.25) and `box_thresh` (0.35), with no NMS. Pure function `decodeGroundingDino` / `rcdl.decode_grounding_dino`; export script `model_zoo/grounding_dino/export_onnx.py` (casts the `F.grid_sample` grid to float32, a finite floor for padded tokens, constant mask resizes written as constants instead of `Resize` nodes); steps in `model_zoo/grounding_dino/README.md`. The export rewrites two attention forwards into mathematically equivalent forms (no pre-softmax global-max shift or all-empty mask, deformable attention accumulated level by level); the graph goes from 5,817 to 6,238 nodes (`Concat` 204→138, `ReduceMax` 13→1). On an RK3588 the 800×800 fp16 build takes about 4.45 s per frame on one NPU core (6.8 s before the rewrite; restricting the compiler's `unroll_batch` to the graph's own input batch, putting the deformable-attention point axis ahead of the queries in the export, and hoisting the offsets and bilinear weights out of `buildGridSample`'s channel loop brought it down to 5.34 / 5.0 / 4.45 s; the v7 build has 5,362 nodes, with ~1.25 s on the NPU); on `bus.jpg` its 5 detections (4 person, 1 bus) match the float model's (IoU 0.9928–0.9970, scores within 0.0621), and 14 of the 15 standard and extreme test images match in full (`bird.jpg` has one fp16 boundary extra, `person 0.398`).

## [0.15.0] - 2026-12-30

### Added

- **Qwen3-VL support** (RK3588, W4). `convert.py` converts `Qwen3VLForConditionalGeneration`; the vision encoder is exported with its DeepStack features, for C++, Python and `rcdl-cli --image`, with one or several images. We tested Qwen3-VL-4B-Instruct on an RK3588 with 8 GB. Converted weights are not provided: [convert them yourself](docs/LLM.md#qwen3-vl). W4 is experimental and needs calibrated GPTQ weights that you prepare; the RK3576 does not run W4, use W8 there. From [#16](https://github.com/ruisv/rcdl/pull/16) (thanks to crouchggj).
- **Sage-Decision-1.5 support.** `SageDecider` (`include/rcdl/llm/sage.h`) loads a converted Sage-Decision-1.5 folder and answers named `choice` / `noul` / `score` questions with the prompt, answer-symbol codebook, temperature scaling and response JSON of the reference `inference.py`; a request may carry images. `convert.py` converts the Qwen3.5 backbone and records the prompt attention and decision constants in `model.json`'s `decision` block; `rcdl-cli --decide` selects it.
- **Qwen-Audio-3.1-Jev-Tiny support.** `JevDecider` (`include/rcdl/llm/jev.h`) runs the Whisper log-mel front end, the audio encoder/adaptor and the decision heads on the CPU and the Qwen3.5 text backbone on the NPU. `convert.py` writes the audio weights to `audio.safetensors` and records the `audio` block in `model.json`. Both the SDK's simple request and the Transformers decision-pipeline request are accepted; `rcdl-cli --decide` selects it.
- **Unlimited-SVG support.** `UnlimitedSvgGenerator` (`include/rcdl/llm/unlimited_svg.h`) turns one image into SVG text greedily: the vision towers (SAM ViT-B, CLIP ViT-L/14, projector) and the text prefill linears can run in float16 on the NPU using the `vision_npu/` and `text_npu/` graphs, with a float32 CPU fallback. `convert.py` converts the DeepSeek-V2-style MoE text model and vision towers, and `python -m rcdl.llm.unlimited_svg_npu` exports the NPU graphs. The tokenizer adds DeepSeek's Split splitting, weight reading supports BF16, and `rcdl-cli --image ... -p "SVG:"` generates up to 4096 tokens by default. This entry and the ones on Sage-Decision-1.5 and Qwen-Audio-3.1-Jev-Tiny come from [#17](https://github.com/ruisv/rcdl/pull/17) (thanks to Smaug175).
- **Paths, short-term prediction, line and zone counting, without a model of their own (C++ and Python).** `TrackHistory` keeps the way each object has come, limited by points and by time, so memory does not grow in a long run. `LineCounter` counts crossings of a line by direction and class; `ZoneCounter` reports who enters and leaves a polygon, who is inside, and for how long. A shaking box is not counted twice, and an object that crosses between two frames is counted. `ByteTracker.predict(ahead_s)` gives each box a moment ahead at its present speed: useful up to about a second with a fixed camera, about a third of a second with a moving one. `Overlay` draws paths, lines, zones and counts on a decoded frame (`frame.draw_overlay()`) or a numpy image (`rcdl.draw_overlay()`), each object always in the same colour. See `docs/API.md`; `examples/track_count.py` is a complete program.
- **Tracking can use each frame's time.** With `tracker.process_frame(frame, time_us=frame.pts_us)` (C++: `TrackingPipeline::processAt()`, `ByteTracker::updateAt()`) objects move by the time that has really passed. Pass it for a camera, a network stream, or whenever frames are dropped: positions after a gap are better. Without it the results are exactly what they were. A frame without a time counts as one frame.
- **Language models: `Model.reply()` and `rcdl.llm.client.reply()`.** The answer as it is written, with the thinking apart from the text and with stop texts; at the end the complete message (tool calls included), why it ended, and the token counts, including those from the cache and those spent thinking. It can be cancelled from any thread.
- **Language models: a long prompt can be cancelled while it is being read.** `reply.cancel()`, a batch job's `close()`, and the new argument `cancelled=` of `generate_ids()` and the streaming methods stop reading after the current block at most (64 tokens by default). Before, the whole prompt was read first. Other conversations and complete saved prefixes are not affected. In C++: `Model::feedCancellable()` and `feedMixedCancellable()`. With a model split over two boards by `front`, a read that is under way finishes first.
- **Language model server: when the client disconnects, its generation ends**, also while the prompt is being read, with or without streaming or `--sequences`. Before, only a streaming request noticed, at its next write.
- `rcdl.llm.serve --write-timeout SECONDS` (30 by default) closes the connection of a client that stops receiving. Such a client used to hold the model, and every other request had to wait.
- **ROS 2: `track_counter`, a node that counts at lines and in zones.** It takes tracks on `tracks` (from the `tracker` node, or any `Detection2DArray` with ids), publishes each event on `track_events` and the counts by class on `track_counts` (new messages `rcdl_msgs/TrackEvent` and `TrackCounts`); the service `~/reset` starts from zero. When it is held up and loses tracks messages, the log warns and `messages_lost` in `track_counts` says how many. It needs neither the NPU nor frames. `vision.launch.py` has the new arguments `line:=`, `zone:=` and `paths:=`. The existing messages, action and topics are unchanged.
- **ROS 2: `tracker` can use the frames' stamps and publish predictions.** `use_stamps:=true` is for cameras, network streams and dropped frames, off by default; with `predict_ahead` above 0 it publishes on `predicted_tracks` where the tracks will be so many seconds later. `overlay` can draw paths (`draw_paths`) and counts (`draw_counts`), both off by default.
- `rcdl.Error`, RCDL's own exception. It is a `RuntimeError`, so an existing `except RuntimeError` still works. `.code` is the error code of the layer below (`RKNN_ERR_*`, `MPP_ERR_*` and so on), or -1 for RCDL's own checks.
- Names of pixel formats, video codecs and rate-control modes are read in any case, so `MediaReader.info["codec"]` can be given to `VideoDecoder` as it is. The same holds for the ROS parameters `format` and `model_input`.
- Python: `studio_range` also takes `"studio"`, `"full"` and `"auto"` beside `True`, `False` and `None`: pass on a frame's `frame.yuv_range` as it is.
- Python: `VideoFrame.reset()`, the same as `release()`, under its C++ name. `JpegEncoder.encode()` without `fmt` takes the format the encoder was made for; it always assumed `nv12` and failed for an encoder of another format. C++ has `JpegEncoder::format()`.
- The documentation and the headers say which classes only one thread at a time may use, and what may run at the same time.
- **A time limit for `MediaWriter`**: `timeout_ms` (`MediaWriterConfig::timeout_ms` in C++) says how long opening, one `write()` or `close()` may wait for the network; after that it raises an error, and the writer is of no more use. A peer that took the connection and then did not read used to hold the program for ever. The default, 0, is as before; files are not concerned.
- **An `.rnpu` file records which version of the compiler made it** (the field `compiler`). The format number is the same: 0.14.0 reads new files, and this version reads all earlier ones. For a newer format the error now says to update RCDL, for one that is too old to compile the model again with `scripts/rnpu`. A file can also list the chips it is for (`chips`) and is refused on another; the compiler does not write that list yet.
- `.rnpu` compiler: with `fp16`, a note when the sample comes close to where an activation's table ends, and a warning for a file that the runtime would refuse because of a limit of the chip.

### Changed

- **W4 language models load about ten times faster and read long prompts faster, with results identical to the bit.** The weights are packed with NEON on several threads, without a temporary copy of about 3.6 GB: on one RK3588 with 8 GB, with the file in the cache, loading Qwen3-VL-4B went from 33–35 s to 3.2–3.3 s. From [#16](https://github.com/ruisv/rcdl/pull/16) (thanks to crouchggj).
- **`.rnpu` transformer models that run on all three NPU cores of an RK3588 are faster.** Existing model files need no conversion. We compared every published model: the outputs are identical, except that Depth Anything V2 metric indoor (ViT-S) differs by up to 0.005 when its input is random noise; three cores now give the same result as one core. Linear layers over a sequence of tokens read the same memory in another shape, so that the weights are fetched fewer times. On an RK3588 (vendor kernel 6.1, CPU at its highest clock) the image encoders of Qwen3.5-0.8B and LFM3-VL and Depth Anything V2 (518) take 16% less time, SigLIP 9%; of 27 models measured none got slower and a few stayed the same. On one core and on the RK3576 this changes nothing. `RCDL_NPU_FOLD_ROWS=0` switches it off.
- **Language models that compute attention on the NPU read long prompts a little faster, with results identical to the bit.** On an RK3588S, MiniCPM5-2B (W8) takes 2.4% less time for a prompt; generating is as fast as before.
- **RCDL's own NPU runtime refuses a Rockchip chip it does not know, with a clear message.** It used to treat it as an RK3588: jobs timed out and the driver reset the NPU. The RK3582 and the RK3583 count as RK3588s; an RK3583 whose third core is off runs on two cores (none of these has been tested).
- `.rnpu` models: a set of cores that cannot run one (cores 0 and 2, for example) is an error now. It used to run on core 0 without a word.
- **Without permission to use the VPU, or without the device, the error says so**: it names the device node, the group the user has to be in, and that a container needs the device passed to it. It used to be no more than `mpp_init failed: MPP_NOK`. This goes for `VideoDecoder`, `VideoEncoder`, `JpegEncoder` and `JpegDecoder`.
- **On the RK3588, VP9 with 64 rows is decoded in software**; "Fixed" says why. The software decoder gives `nv12` only: with another format asked for, with `software_fallback` off, or in a build without FFmpeg, such a stream is an error now.
- **`rcdl.llm.serve` takes the end of a client's input for a disconnect.** A client that closes its sending side right after the request (`shutdown(SHUT_WR)`, `nc -N` for example) used to get its answer; now the request is cancelled. Keep the sending side open until the answer has arrived, as the usual HTTP clients (`curl`, `requests`, `openai`) do.
- **ROS 2 `overlay` draws tracks in other colours**, those of `rcdl.track_color`; neighbouring ids are easier to tell apart. The colours of detections are the same.
- `python -m rcdl.llm.front` warns on standard error when it listens on the network: the connection has no password and is not encrypted.
- **C++ programs have to be compiled again after the update.** `EnginePool`, `VideoAsyncConfig`, `MediaWriterConfig`, `Conv2dDesc` and `npu::Device` have new members. An old program that uses them (that includes `AsyncVideoDetectionPipeline` and `MediaWriter`, also without a configuration of its own) and runs with the new library reads and writes memory outside of its objects. Python programs are not affected.
- **RK3576: the video pipeline is faster with `.rnpu` models.** YOLOv8n (int8) goes from 163 to 171 frames a second on 1080p H.264 and from 130 to 143 on 4K H.265; YOLO11n from 146 to 152 and from 120 to 123 (vendor kernel, CPU fixed at its highest clock). Two threads now prepare pictures at the same time, one for each of the chip's RGA cores, and the default is two contexts instead of three, one for each NPU core, which also saves one model's memory. An `.rknn` model and other chips keep three: an `.rknn` is slower with two. `AsyncVideoDetectionPipeline` and `engine.video_detector()` have a new `letterbox_threads`: 0, the default, is two threads on an RK3576 (for the RK3588 see the next item) and otherwise one, as before; each further thread holds one more decoded picture. Results still come in display order. `workers=3, letterbox_threads=1` gives the former settings. From [#19](https://github.com/ruisv/rcdl/pull/19) (thanks to crouchggj).
- **RK3588: the video pipeline is faster on 4K with `.rnpu` models.** Two threads now prepare pictures by default: on 4K H.265, YOLOv8n (int8) goes from 149 to 195 frames a second and YOLO11n from 141 to 174; 1080p is level. Each frame takes more CPU time, at 4K 32 % more for YOLOv8n and 79 % more for YOLO11n; `letterbox_threads=1` saves it. An `.rknn` model gains nothing from two threads and stays at one. Prompted by [#19](https://github.com/ruisv/rcdl/pull/19) (thanks to crouchggj).
- **RK3576: the next picture can be prepared during a run of an `.rknn` model too.** YOLOv8n (int8) goes from 100 to 103 frames a second on 1080p H.264. `swap_input()` (C++: `Engine::swapInput()`) always returned `False` for an `.rknn` there, because results had been wrong at times; the cause was fixed in 0.13.0, and this is now verified. The video pipeline uses it by itself; `prepared=0` saves the second input buffer. From [#19](https://github.com/ruisv/rcdl/pull/19) (thanks to crouchggj).
- **The number of contexts of asynchronous pipelines and of `EnginePool` may be 0**, which is the new default: three, or two for an `.rnpu` model on an RK3576. With more contexts than cores, the next one taken is on the core with the least work. From [#19](https://github.com/ruisv/rcdl/pull/19) (thanks to crouchggj).
- **RK3576: `.rnpu` models with a `Softmax` are slightly faster on both cores, with results identical to the bit.** The maximum inside `Softmax` is now divided between the cores; of 12 models measured 11 are 0.5 % to 2.8 % faster and one is level, for example Depth Anything V2 (indoor, 518) from 480.8 to 467.1 ms and SigLIP from 65.9 to 64.9 ms. Existing model files need no conversion. From [#20](https://github.com/ruisv/rcdl/pull/20) (thanks to crouchggj).
- **Compiling `.rnpu` files yourself (`fp16`): a residual sum goes into the convolution or linear layer before it**, which saves one pass through the memory. On all cores, EdgeSAM's image encoder goes from 70.3 to 64.3 ms on an RK3588 and from 101.4 to 93.3 ms on an RK3576, PP-OCRv6 recognition from 10.5 to 10.0 ms and from 15.5 to 14.7 ms; Depth Anything V2 and RF-DETR are 1 % to 2 % faster; D-FINE, YOLO11n and YOLO26n stay about the same. Outputs change by about a rounding; the accuracy is the same on average. Published models are unchanged; to use this, update `scripts/rnpu` and compile again. From [#18](https://github.com/ruisv/rcdl/pull/18) (thanks to crouchggj).
- **Compiling `.rnpu` files yourself (`fp16`): linear layers over more than 2048 input channels run in slices by default**. `--ksplit-linear` was off and is now 2048. On all cores, a layer of 4304 → 1152 over 1024 tokens goes from 52.5 to 7.4 ms on an RK3588 and from 30.4 to 9.2 ms on an RK3576. The slices' sums are rounded to `fp16`: such a layer's error goes from 4.4e-4 to 5.4e-4, still that of an ordinary convolution. A layer over fewer than 64 tokens stays whole. `--ksplit-linear 0` gives the former behaviour. Published models are unchanged; the image encoders of Qwen3.5 and LFM3-VL change by this little when you compile them again. Prompted by [#18](https://github.com/ruisv/rcdl/pull/18) (thanks to crouchggj).
- **Compiling `.rnpu` files yourself (`fp16`): large convolutions are faster.** Ten of them with kernels from 5×5 to 11×11, on all cores, take 38 % to 55 % less time on an RK3576 and 8 % to 86 % less on an RK3588. A convolution whose weights do not fit the NPU's convolution buffer already ran in slices of its input channels; the slices are now smaller, 96 channels instead of 128 for a 7×7 over 512. On all cores, a 7×7 layer of 512 → 512 over 16×16 goes from 5.0 to 2.6 ms on an RK3588 and from 10.8 to 5.8 ms on an RK3576; its error goes from 5.7e-4 to 6.1e-4. From [#18](https://github.com/ruisv/rcdl/pull/18) (thanks to crouchggj).

### Fixed

- **The known limitation stated in 0.14.0 is gone: Spark-X2.6-4B could give wrong results for input past 512 tokens.** The scratch buffer of its sliding-window attention left out the partial groups at both ends of the window, and neighbouring rows overwrote each other without an error. Only models with a window of 512 are affected; LFM3, LFM3-VL and d1 have one of 256 and are not. Folders converted before stay valid.
- **A program that calls `fork()` after it used the NPU could hang or crash in the child.** The child does not have the parent's CPU worker threads, but the runtime still waited for them, at exit too. Python's `multiprocessing` does this with the start method `fork`. The child now makes workers of its own, also when the `fork()` falls into the first inference. The NPU device and a loaded model still cannot be shared between processes: load the model in the child. All earlier versions have this fault.
- **A damaged `.rnpu` file is now refused when it is loaded.** Many of its values were not compared with each other, for example a `Concat` whose inputs together hold more than its output, and loading or running the file read and wrote outside its buffers: a crash, or memory changed without a word. Now every operator's shapes, axes, attributes and constants must fit its output and its buffers when the model loads, else an error names the operator; a file that needs more memory than the machine has is an error as well. Indices the model computes itself (`GatherElements`, `ReverseSequence`) can only be checked as it runs, and one out of range is an error. All published model files load as before; none has to be converted again.
- **`fp16`: an activation far past the range of the conversion's sample could turn a result into `nan`.** A lookup table's output ends at 65504 steps, and the NPU writes what goes past it as infinity; one operator later on the CPU it was `nan`. The CPU now takes the table's last value there, for files already converted too. All other results stay the same to the bit.
- **In int8 models a constant of one axis minus, or divided by, a convolution's output could come out wrong without an error.** That is `c - x` and `c / x` with `c` of shape `[C]` and `x` of shape `[1, C, H, W]`, when the width happens to equal the number of channels: by ONNX's rule `c` lies along the width, and the runtime took it for one value per channel. No published model has this. Updating RCDL is enough; a model converted again with the new compiler is right on older runtimes too.
- **Video and JPEG: a program that gets signals could be given a picture that was not finished, or none at all.** Rockchip's kernel driver ends its wait for the hardware at a signal and reports success; the signal of a timer, a profiler or a child that ended does that when it lands on one of MPP's own threads. Those threads take no signals any more, the program's own threads do. The program's own signal mask stays as it is, and the signals of a crash still arrive. What the known limits of 0.13.1 advised, blocking the signals before making a codec, is not needed any more and does no harm.
- **`ffmpeg-rcdl`: its `rkmpp` decoders and encoders had the same fault.** It is repaired as well; update the `ffmpeg-rcdl` package.
- **C++: when one thread was in `feed()` while another called `VideoDecoder::reset()`, H.265 could stand still for a long time, and `feed()` could fail with `decode_put_packet failed: MPP_NOK` for no reason** (a known limit of 0.13.1). The two can now run at the same time: data that `feed()` holds when `reset()` begins belongs to the old stream and gives no picture after `reset()`; when `feed()` returns false, it has not taken the data.
- **A 4:1:1 JPEG whose width is 1 to 16 more than a multiple of 32 had wrong luma in its first 16 columns** (a known limit of 0.13.1). It is right now.
- **RK3576: of JPEGs of only a few hundred bytes, an intact one was refused now and then** (a known limit of 0.13.1). That does not happen any more; a file that is cut off is still refused.
- **VP9 with 64 rows could come out wrong on the RK3588, without an error.** At this height the VPU goes wrong when it predicts from other pictures; whether it does depends on what it decoded just before. VP9 with fewer rows was decoded in software already, and now it is with 64 too. The RK3576 is not affected.
- **Video encoder: after a picture that failed, the next one is now always a key picture.** After some failures there was none, and the pictures that followed referred to one that did not exist, up to the next regular key picture.
- **When a picture had failed, `VideoEncoder.flush()` ended there, and pictures encoded after it were lost.** It now leaves the failed one out and goes on to the end. The ROS 2 encoder node no longer counts failed pictures in the number it reports at the end.
- **A damaged H.264 stream may need more frame buffers than the old limit, and decoding would then stand still.** The limit is now what the decoder can hold at most: 40 for H.264 and 30 for the other formats, with `extra_buffers` on top (it was 26 for all). Only a stream that would stand still otherwise gets there; the number at the start and the memory of intact streams stay as they were. At the limit, or without memory, `receive()` raises a clear error.
- **Python: other threads go on during `MediaWriter.close()` (also at the end of a `with`, and when the object is collected) and `VideoDecoder.reset()`**; on a slow network the whole program used to stand still. `write()` and `close()` of a `MediaWriter` may come from different threads, in C++ too.
- MJPEG: when there were bytes between two images that belong to neither, the second image got the time of those bytes. It now has the time of its own first byte.
- `to_numpy()` of a JPEG of an odd width decoded to `yuv420p` left one byte per chroma row unset at the end of the array. It is 128 now.
- **Errors name the cause.** Without permission to use the NPU, the error gives the device node, the groups to join and what a container needs. A wrong path of an `.rnpu` model is reported as a file that cannot be opened; on a machine without an NPU it was reported as a missing NPU.
- **`rcdl.llm.serve --sequences`: with both stop texts and log probabilities, an answer could carry the log probabilities of a few tokens too many.** They belonged to tokens generated behind the stop text and never handed out. The text was always right; without `--sequences` the problem did not occur.

The following concern only models **you compile yourself with `scripts/rnpu`**, in 0.14.0 and all earlier versions. The models we publish are not affected. If your model has the structure described, update `scripts/rnpu` in the repository and compile it again.

- **Some constants were laid along the wrong axis, and the results were wrong without an error.** ONNX lines a constant up with a tensor's last axes: on a `[1, C, H, W]` map a `[C]` lies along the width and a `[C, 1]` along the height. The compiler took them for one value per channel, which goes wrong when the width or the height happens to equal the number of channels: in an addition, subtraction, multiplication or division after a convolution, in `PRelu`, `Max`, `Min` and the scale and bias of a `LayerNormalization`; with `fp16` also in an addition or multiplication after a linear layer over tokens, when there are as many rows as features. PyTorch exports normally write `[C, 1, 1]`, which was right. A `LayerNormalization` scale smaller than the axes it normalises, which ONNX allows, did not load before and does now.
- **`fp16`: results could be wrong without an error where a `Transpose`, `Split` or `Concat` follows an activation computed by a lookup table.** On the NPU the outputs of `Sigmoid`, `Tanh`, `HardSwish`, GELU and the like are counted in steps of the table. The compiler took them for the values themselves, thousands of times too large or `nan`, in these cases: a product, a sum or a `Softmax` after a transpose; an activation's output used directly as attention's Q; a piece from a `Split` joined with other tensors by a `Concat`. 0.13.1 and 0.14.0 notice part of them and stop (`a fault of this compiler`); for the rest they wrote a wrong file. Every operator now states what it needs of its inputs (unit, number format, layout) and these models compile correctly; the finished file is checked once more before it is written, and if something does not fit, the compiler stops with an error.
- **A linear layer directly next to a convolution or a similar operator could give wrong results without an error.** On the NPU a linear layer takes a tensor's last axis as its channels, a convolution, a pooling or a `Resize` the second one; where both used the same tensor, the compiler did not convert it. This concerns `fp16` (and `int8` with `--int8-linear`) and models in which a `MatMul` on a `[1, C, H, W]` or `[1, C, L]` tensor is next to such an operator. With axes of different sizes compiling or loading usually failed; with equal ones the results were wrong. The compiler now keeps the layout of every tensor and converts where it has to.
- **`fp16`: a `LayerNormalization` over very small values (the largest about 0.03 or less) gave nothing but `nan`.** Its sums now use bf16, which has the range.
- **A `Softmax` below opset 13 whose `axis` is not the last one could be wrong in `fp16`** (there it runs over all axes from `axis` on). A `MatMul` of integers no longer goes to the NPU in `fp16`, which holds integers exactly only up to 2048.
- **`fp16`: two forms of a batch of 2 to 8 gave wrong values without an error.** A constant with a part for each element, joined to the batch by a `Concat`: every element got the first one's part. And a run-time operand with fewer dimensions whose first one is as long as the batch: it was taken apart as if it were the batch.
- **`fp16`: some tensors the compiler makes itself had lost their range**, by which it chooses the precision. 0.13.1 repaired that for a batch that is taken apart; now the smallest variance of a `LayerNorm`, the steps of a patch embedding with a large kernel, of a large average pooling and of a channel-wise normalisation, and the model's inputs have theirs too.
- **Some models that did not compile, or whose file did not run, do now**: with `int8` a convolution or transposed convolution over a batch of more than 1 (a transposed one with `fp16` too, over a batch of more than 8); a vector of 2 to 8 values times a constant matrix; a `Split` of a transposed tensor; a `Softmax` or `Concat` over a piece from a `Split`; a convolution without `kernel_shape` followed by a `BatchNormalization` or a multiplication per channel (`cpu` precision); `--equalize` on a model with 1-D convolutions.
- **Language models: `npu_core=` now applies to the image encoder as well.** Only the language part ran on the given core; the encoder always used all of them. From [#20](https://github.com/ruisv/rcdl/pull/20) (thanks to crouchggj).
- `.rnpu` compiler: a model with two or more nodes without names that have to be divided (two wide `MatMul`s, for example) failed to compile with `two nodes with same node name`.
- C++: on an RK3576, a program that uses `npu::Conv2d` with `add` directly and binds another buffer for the addend also changed an unrelated register. `.rnpu` models are not affected. From [#20](https://github.com/ruisv/rcdl/pull/20) (thanks to crouchggj).

### Known limits

- **A picture that `VideoEncoder` cannot encode has no data, and there is no exception**: `receive()` returns `None` (false in C++), and the next picture is a key picture. One case is known: H.264 at 2 Mbit/s and more, with pictures whose luma and chroma are nothing but random numbers at full contrast. The pictures after them are complete. Earlier versions do the same. Where every packet needs the time of its frame, feed one and receive one instead of counting packets.
- **The RK3588 decodes no H.265 without colour** (4:0:0, luma only): the chip reports an error for each picture, and `VideoDecoder` raises an error that says that not one picture came out. Use ordinary 4:2:0, which carries black-and-white pictures too. The RK3576 decodes it. Earlier versions are the same.
- **`VideoEncoder` does not keep to `bitrate_kbps` for MJPEG.** With the MPP that is installed with RCDL, every picture has quality 49 under CBR (the default) and AVBR on an RK3588. On an RK3576, CBR gives 49 from the second picture on, with some at 99 in between when the bit rate is high, and AVBR gives 1 from the second picture on, which is hardly usable. VBR gives every picture the starting quality (80 unless you set it). For CBR and AVBR the reason is that MPP 1.1.0 has the upper and lower limit of the MJPEG quality the wrong way round. For a definite quality use `rc="fixqp"` and give it as `qp` (1 to 99): every picture then has it. H.264, H.265 and single JPEGs are not affected. Earlier versions do the same.
- The three of 0.14.0 (fixed QP, AV1 with `aq-mode` on the RK3576, the film grain of HDR AV1) and "Interlaced video" of 0.13.1 still apply.
- The two `fp16` limits stated in 0.13.1 still apply: an average pooling right behind an activation comes out too large or too small as a whole, and a product of two tensors that itself passes 65,504 gives infinite values. The notes of 0.13.1 say how to avoid them.

## [0.14.0] - 2026-12-28

### Added
- **A `rcdl-cli` command line tool without Python, with C++ tokenizers and chat templates.** `rcdl::llm::Tokenizer` (`include/rcdl/llm/tokenizer.h`) reads a Hugging Face `tokenizer.json` — ByteLevel BPE, Metaspace and byte-fallback BPE, NFC normalization (Unicode 16 tables), added tokens — for the model families RCDL converts; `rcdl::llm::ChatFormat` (`include/rcdl/llm/chat_format.h`) renders conversations in the dialect `model.json` names (qwen3.5, qwen3, qwen2.5, qwen3-instruct, lfm3, paddleocr_vl, minicpm, nanbeige, spark), with thinking and tools, byte for byte what `_chatfmt.py` renders. `rcdl-cli`, installed with the C++ package `librcdl`, does single turns, interactive multi-turn chat, raw completion, streaming output, sampling, speculative decoding, and `--show-prompt` / `--tokenize` without loading the model. See `docs/LLM.md`.
- **Images in `rcdl-cli` and a C++ `VisionEncoder`.** `rcdl::llm::VisionEncoder` (`include/rcdl/llm/vision.h`) prepares an image the way the model's processor does (smart_resize, Pillow's bicubic resize, patches, position and rotary tables) and runs the model directory's `.rnpu` vision encoder through the NPU, returning the rows `Model::feedMixed` takes; it implements Qwen3.5's and StartLux-Decision's vision towers. `--image` takes one or more images: JPEG decoded on the VPU (in an MPP build), PNG (in a build with zlib) or PPM. The vision export supports 2,048-patch encoders (Qwen3.5-2B and StartLux-Decision 0.8B / 2B / 4B, at most 524,288 pixels) and reads only the tower's weights.
- **StartLux-Decision models.** `convert.py` converts a StartLux-Decision folder, copies `decision_config.json` and records the prompt attention in `model.json`; `StartLuxDecider::decide` (`include/rcdl/llm/startlux.h`) answers a `/v1/systemone` request (a state, `choice` / `noul` / `score` questions, letter read-out, knock-out above 26 options) with the reference package's answer JSON. Instant folders (0.8B, 2B) read the prompt with bidirectional attention in the global layers (`Model::encode` state `-2`); AutoThink folders (4B) write a thought when unsure and mix the two read-outs. A request may carry up to 8 images. `rcdl-cli --decide` runs them. `--space-split L`, in `rcdl-cli` and in `python -m rcdl.llm.serve`, puts the layers from `L` on in a second NPU address space, for weights that do not fit one.
- **MiniCPM5-2B, Nanbeige4.3-3B and Spark-X2.6-4B.** `convert.py` accepts `LlamaForCausalLM` (MiniCPM5), `NanbeigeForCausalLM` (looped layers with shared weights and a KV cache per pass) and `Spark2_5ForCausalLM` (sliding and full attention, partial RoPE, head gates, GELU); the engine gains looped layers, blockwise Hadamard online rotation for widths that are not a power of two, GELU MLP and the configurations they need; the tokenizer adds Spark's CJK / punctuation / Digits splits, and the Python and C++ chat templates add the minicpm, nanbeige and spark dialects. Such a folder keeps the checkpoint's license, notice and source; `--license FILE` adds a license that the checkpoint does not carry. A folder with looped layers or a GELU MLP has format version 2, which earlier versions of RCDL refuse; every other folder stays at version 1. The first implementations of this and the three entries above came from [#12](https://github.com/ruisv/rcdl/pull/12) (thanks to Smaug175).

### Changed
- **W8 language models read and write the NPU's tensors with fewer trips to memory; the results are the same to the bit**. Four rows, a whole cache line, are handled at a time, and the norms, the rotations and the residual sum are done in the same pass. `Timing::io_ms` now includes these steps. From [#15](https://github.com/ruisv/rcdl/pull/15) (thanks to crouchggj).
- **`Model::encode` (d1) does less work on the CPU, with the same results to the bit.** It takes the attention's rows in groups and leaves out what the wanted positions do not need. From [#13](https://github.com/ruisv/rcdl/pull/13) (thanks to crouchggj).

### Fixed
- **SoC detection on Android 10+ with SELinux.** When the device-tree `compatible` node cannot be read, the chip is taken from `ro.board.platform` / `ro.soc.model` / `ro.product.board`. Contributed with [#12](https://github.com/ruisv/rcdl/pull/12); **RCDL on Android is untested by us**: we only checked the chip names it recognizes, on Linux.
- **Python left out tokens of a language model that only `tokenizer_config.json` lists.** Qwen3.5 has seven, all for speech (such as `<|audio_start|>`): written out in a text they were split into pieces. Ordinary text is not affected. Python now reads what Hugging Face's transformers and the C++ tokenizer read.
- **Without permission to open the NPU, the error says so.** RCDL's own NPU runtime said it found no device; it now names the device and the groups the user has to be in.
- **Compiling `.rnpu` models.** Version 0.13.1 could reject some fp16 graphs that add a constant after splitting or pooling an activation. The compiler now runs the addition on the CPU when the input scale requires it. Update `scripts/rnpu` and recompile affected models.
- **JPEG and MJPEG encoding.** On RK3588, `nv21`, `gray8`, `rgb888` and `bgr888` could yield broken images. On RK3576, RGB input could corrupt the image and `gray8` could time out. RCDL now converts these inputs to full-range BT.601 NV12 using RGA or the CPU.
- MPP may allocate too little room for the header or image data of a tiny JPEG. JPEG and MJPEG encoders now reject sizes that cover only one or two 16×16 blocks, including 16×16, 16×32 and 32×16.
- **Video bitrate.** MPP could silently fall back to 2 Mbit/s above about 98.7 Mbit/s, or at 16 kbit/s or less with VBR and AVBR. CBR, VBR and AVBR now accept 2 through 104857 kbit/s and reject other targets when the encoder is created. FIXQP ignores the target.
- In a source build, `rcdl-cli` and the examples now load the library beside them first. An older `librcdl` in the build environment could prevent these programs from starting.

### Known limits

- **Fixed QP for H.264 and H.265.** In this release and 0.13.1, the keyframe QP submitted to the driver may differ from the requested value. With the packaged MPP, requesting 26 sends 24 for H.264 and 22 for H.265. Avoid 1 for H.264 and 1 through 3 for H.265, which send a value outside the 0–51 range. We verified the driver requests. The QP in the final bitstream has yet to be checked. JPEG and MJPEG use a separate path.
- **AV1 decoding on RK3576.** Some streams encoded by libaom in good mode with `aq-mode=1` or `2` can show speckles, blocks or changes in brightness without a decoder error. Use the default setting when encoding. For existing files, use FFmpeg with libdav1d to decode on the CPU and transcode to H.264.
- On RK3576, HDR AV1 playback may omit film grain. This particular issue does not affect ordinary SDR video.
- The [other known limits in 0.13.1](#0131---2026-12-27) still apply.

## [0.13.1] - 2026-12-27

### Fixed

- **Some convolutions and poolings in an `.rnpu` model you compiled yourself gave wrong results without an error, or made the NPU time out.** All earlier versions have the fault. **If you compiled `.rnpu` files of your own with 0.13.0 or older, update RCDL and `scripts/rnpu` in the repository, and compile them again.** That is the safest way, and you need not check your models against the list below. The models we publish are not affected and need no new download. For the convolutions and poolings below, updating RCDL is enough; what does need compiling again are the four points about `Concat`, the product of two activations, the difference or maximum of an activation's output, and `Transpose` operators that cancel out.
  - **A convolution with an odd number of output channels** (RK3588, `int8` and `fp16`, on one core or several): with a kernel larger than 1x1 and more than 32 input channels that leave 1 to 16 over when divided by 32, the last group of output channels (up to 32 with `int8`, up to 16 with `fp16`) was wrong. A 3x3 convolution from 48 to 55 channels is an example; with `fp16` a single output channel is enough.
  - **A `MaxPool` right after a convolution** (`int8`, on one NPU core, which is the default): the runtime puts such a pool into the convolution's task. After a depthwise convolution the results were wrong on an RK3588; on an RK3576 they were wrong or the NPU stopped and the inference failed with `Connection timed out`. After a convolution with an addition and then an activation other than ReLU (LeakyReLU, HardSwish or Sigmoid, for example) they were wrong on an RK3588, and on an RK3576 they were wrong or the NPU stopped. On an RK3576 it also stopped with an odd number of groups of 16 output channels (16, 48 or 80 channels, for example). The pool now runs on its own in these cases.
  - **A convolution with a large kernel and many channels on an RK3576** (`int8` and `fp16`, on one core or both): the NPU stopped and the inference failed with `Connection timed out`. The NPU takes 32 kernels at a time with `int8` and 16 with `fp16`, and their weights pass piece by piece through a buffer of 192 KB. When such a group takes more than 128 KB, a later group may never be in the buffer as a whole, for example with `int8` in a 3x3 convolution from 640 to 64 channels or a 5x5 one from 192 to 208. The same happened in a transposed convolution whose kernel is as large as its stride, such as a 2x2 one from 1344 to 64. Such a convolution is now computed in several tasks, which is somewhat slower. Groups of exactly 144, 160 or 192 KB do not have the problem and run as before.
  - **A `MaxPool` whose stride is larger than its window** (RK3588 and RK3576, `int8` and `fp16`, on one core or several), such as 2x2 with a stride of 3: the NPU stopped and the inference failed with `Connection timed out`, or the results were wrong without an error, and a pooling after it could be wrong too. Such a pooling now runs on the CPU and gives the result ONNX defines.
  - **A `MaxPool` with a window larger than 8** (RK3588 and RK3576, `int8` and `fp16`): the NPU stopped, or the results were wrong without an error. It now runs on the CPU. Poolings with a stride of 1 that keep the size, such as the windows of 9 and 13 in YOLOv3-SPP and YOLOv4, are not affected: the compiler writes them as several 5x5 poolings, which have always run on the NPU. A `MaxPool` with a padding above 7 used to fail when the model was loaded; it now runs on the CPU as well.
  - **A convolution whose weights take about a multiple of 64 KB on an RK3576** (from 128 KB on, `int8` and `fp16`, on one core or both): when the last group of kernels is not full (fewer than 32 with `int8`, 16 with `fp16`), it takes more room in the NPU's buffer than its weights have, and what is over overwrote weights still in use. Some output channels could be wrong, differently in each run, without an error. A 3x5 convolution from 104 to 63 channels, a 3x3 one from 104 to 210, or, on both cores, a 5x5 one from 48 to 325, all in `fp16`, are examples. The last group is now computed on its own. A single group that cannot be divided further, such as an `int8` 5x5 convolution from 784 to 10 channels, gave wrong results before; loading it now fails with an error: split the layer by its input channels into two convolutions and add their outputs.
  - **A convolution with an odd number of output channels on several cores of an RK3588** (`int8` and `fp16`), with any number of input channels: the NPU stores an even number of kernels, and when the weights were kept in its buffer for the next rows of the picture, the last kernel could take a piece of 32 KB more than was counted. Part of the output channels was then wrong from some row on, without an error, for example in an `fp16` 3x5 convolution from 192 to 109 channels on three cores. On one core, which is the default, only the fault of the first point occurs.
  - **A convolution with a very large kernel on an RK3588** (`int8` and `fp16`, on one core or several): when a group of 32 (`int8`) or 16 (`fp16`) kernels takes more than about 320 KB, the NPU could stop, as described above for the RK3576, for example in an `int8` 7x1 convolution from 1552 to 66 channels. It is now computed in several tasks.
  - **A `PReLU` after an `int8` convolution on an RK3576** (on one core or both): where a positive sum of the convolution passed about 520,000 (2^19, in steps of the input times steps of the weights), the results were wrong without an error, by a few percent up to more than 90 percent of the largest value. Large kernels, many input channels and mostly positive weights make it likely; the smallest example is a 5x5 convolution with 16 input channels. Negative sums are not affected.
  - **A very large `int8` depthwise convolution on an RK3576, a `GlobalAveragePool` included** (on one core or both): with kernel height x kernel width x channels above 98,304 the NPU stopped and the inference failed with `Connection timed out`, for example in a global average over 512 or more channels of a 14x14 map. EfficientNet-B0, GhostNet and MobileNetV3-Large at 224x224 all did so in `int8`, because their squeeze-and-excite blocks have such a pooling over 672 channels. Just below that limit, with a number of channels that is not a multiple of 64, such as a 7x7 convolution over 2000 channels, the results were wrong without an error. Each weight takes two bytes in the buffer, and all weights of a task must fit in it at once. Such a layer is now computed in several tasks, each with a part of the channels. `fp16` and the RK3588 do not have the problem. We still recommend `fp16` for these three networks: 8 bits are not enough for them, and in our test the error with `int8` reached 19 (GhostNet) to 58 percent (EfficientNet-B0) of the largest output.
  - **A convolution with a large kernel, few output channels and a wide feature map, on both cores of an RK3576**: with more than 192 KB for a group of kernels and 17 to 31 (`int8`) or 9 to 15 (`fp16`) output channels the NPU stopped, or the results were wrong without an error, for example in an `int8` 9x1 convolution from 688 to 31 channels. On one core it was right.
  - **Wrong results of a `Concat`, without an error** (both chips, mostly `fp16`, seldom `int8`). The parts of a `Concat` share one buffer, and the compiler or the NPU could write a part to the wrong place, over another one, or not at all. The error is sometimes only 2 to 3 percent of the largest value and easy to miss.
    - **Which models to compile again**: those whose ONNX has a `Concat` with an input that went through a `Reshape`, `Transpose`, `Slice`, `Split` or `LayerNormalization`, or whose inputs are used in more than one `Concat`. With `Transpose`, `LayerNormalization` and `Transpose` before the `Concat`, for example, 25 of 40 `fp16` models of random sizes were wrong.
    - **What happens with old files**: where the fault can be seen in the file, loading now fails and asks you to compile the model again (`compile this model again`); this includes a few files that happened to give right results. A few others still give wrong results without a message, because the file does not show the fault: 33 of 697 and 2 of 301 in two test series, all of them random models that the old and the new compiler make differently.
    - **What updating RCDL puts right**: on an RK3588, a part whose channels do not fill the group the NPU writes at a time (1 to 8 above a multiple of 16 in `fp16`, for example) and that was written after the part behind it, whose first channels were then wrong (with `int8` only if the part comes from a depthwise convolution, or from a `MaxPool` after a convolution); in `fp16`, an activation's output that went into the `Concat` in the wrong unit, thousands of times off; and with an odd picture size, a few values left over from the run before at the border between a part computed on the CPU and one computed on the NPU. RCDL corrects these when it loads the file, in some cases at the cost of one more copy.
  - **A product of two activations on the NPU that leaves the range of `fp16`** (both chips, `fp16` only, rare), for example when the output of a SiLU goes through a `Split` or `Slice` straight into another SiLU, without a convolution between them: infinite values in the results, without an error. Such a product is now computed on the CPU. Such a model has to be compiled again; loading does not recognise an old file.
  - **The difference, maximum or minimum (`Sub`, `Max`, `Min`) of an activation's output and another result** (both chips, `fp16` only): where the activation does not come right after a convolution (but after a residual addition or a `Slice`, for example), and its output goes through a `Split`, `Slice`, `MaxPool`, `Resize` or `Concat` before it meets the result of a convolution, the values could be wrong by a factor of several thousand, without an error. Such an operation is now computed on the CPU.
  - **In `int8`, a `MaxPool` or `Resize` behind a pair of `Transpose` operators that cancel out, with its output in a `Concat`** (both chips): this part was read with the wrong scale, without an error. The further apart the ranges of the `Concat`'s parts, the larger the error: in our tests 2% to 11% of the output's largest value where they are similar, and over 90% where they differ by a factor of 10.
  - **An `int4` convolution in the C++ interface** (`Conv2dDesc::int4`, RK3588, on one core or several): with more than 32 input channels and a number of output channels that is 1 or 2 more than a multiple of 4 (1, 2, 17 or 66, for example), the last group of up to 64 output channels was wrong. `.rnpu` models do not use `int4`.
- **Some models compiled to an `.rnpu` file that failed to load**, in earlier versions as well: in `int8`, an `AveragePool` that does not count its padding (`count_include_pad=0`, the ONNX default) followed directly by an activation other than ReLU, and a convolution with very small values added to a tensor with very large ones; in `fp16`, an activation whose output goes above about 900, and a `LayerNormalization` over the last axis of a 4-D tensor followed by a slice along axis 1, a convolution or a pooling. Swin and MobileViT in `fp16` are examples. If the dimensions of the tensor happened to be equal, the last form gave wrong results without an error. These operators now run on the CPU or on their own. The compiler also checks shapes, units and formats before it writes a file, and stops with an error if the runtime could not load the result. Updating `scripts/rnpu` in the repository is enough. MobileViTv2 now loads in `int8` too, but compile it as `fp16`: 8 bits are not enough for it. In our test of the 0.5 size the error reached 26 percent of the largest output, and onnxruntime's own `int8` version was further off.
- **On an RK3588, YOLOv8 and YOLO11 exported with the box decoding and compiled to an `int8` `.rnpu` failed to load**, with `does not fit register field` or `a single input row does not fit the convolution buffer`. The map of the box decoding is as wide as there are positions (8400 for a 640x640 input), more than the 2047 the NPU takes at once, and `int8` convolutions with up to 16 output channels were not divided by columns. Now they are, and the files need not be compiled again. The RK3576 and `fp16` never had the problem. For `int8` we still recommend the export without the box decoding, and decoding on the CPU: with it, the score of single boxes was off by up to 0.44 on four pictures at 640x640 (0.41 on the RK3588), and the boxes by less than 8 pixels (counting boxes with a score above 0.25).
- **`ffmpeg-rcdl` could lose pictures while decoding, or stop in the middle.** When the hardware gave no picture for more than 0.1 seconds, because other programs were using it for example, the decoder took that for the end once the whole stream had been sent: the last pictures were missing, without an error. In the middle of a stream it stopped with `Internal bug, should not have happened`. With `-stream_loop` only the first round of a file came out. It now waits until the hardware has given everything, and ends with an error only after 5 seconds without any progress, or 60 while the program still holds pictures. All earlier versions have this fault; it concerns only the `*_rkmpp` decoders of `ffmpeg-rcdl`.
- **`ffmpeg-rcdl` could not decode H.264 that uses 16 reference pictures**, such as 1080p from x264's `veryslow` preset: it stopped partway. The same happened when a filter kept more than a dozen pictures, as `reverse` does. The decoder used 16 picture buffers at most; it now adds more when they run out, and takes the memory only when it is needed.
- `scripts/fetch_models.sh FILE` often refused a file that is in its list with `not in the registry`. Without arguments, or with a directory such as `qwen3.5`, it worked.
- **When you compile an `.rnpu` as fp16 yourself, a model with a batch of more than one could give wrong results, without a warning.** In a model with very large values (above 32768), such as the attention scores of a vision transformer, the compiler lost the range of these tensors when it split the batch into single images, and put operators on the NPU that have to stay on the CPU. The split tensors now keep the range. Models with a batch of 1 are not affected, and the published models need no new download. Update `scripts/rnpu` in the repository and compile again. Thanks to @SuperSivan ([#14](https://github.com/ruisv/rcdl/pull/14)).
- **A grey JPEG came out with foreign colours, without a warning.** The hardware writes only the luma of a grey JPEG, but RCDL handed the picture out as complete NV12, its colour part being whatever the buffer held before: the colours of the picture before it, or a green tint. Grey JPEG files and grey MJPEG video or cameras are affected, through `JpegDecoder`, `VideoDecoder("mjpeg")` and `MediaReader` alike. The luma was always right; colour JPEGs and `gray8` output are not affected. The colour part is now neutral. All earlier versions have this fault.
- **JPEG decoding to `yuv420p` gave wrong colours throughout.** MPP does not convert to it, it only labels the picture `yuv420p`. Only programs that ask for `format="yuv420p"` themselves are affected (`JpegDecoder`, `VideoDecoder("mjpeg")`, `MediaReader` on MJPEG), not the default NV12. The CPU now converts it. In addition, `VideoFrame.to_numpy()` misplaced the colour part of a `yuv420p` picture whose width is not a multiple of 16; that is fixed too. All earlier versions have this fault.
- **One picture was missing at the end of interlaced H.264, without a warning.** Deinterlacing makes two pictures of each frame; when the stream was ended right after the last data, the last picture the decoder had made never came out of `VideoDecoder`. It does now. The pictures before it are not affected, nor is progressive video.
- **On a full disk `MediaWriter` could crash the program, or lose data without a word.** When the header of an MP4 or MOV could not be written, the first `write()` raised and the next one crashed (segmentation fault). An error that a quota or a network file system reports only as the file is closed was not passed on by `close()`. Now `close()` raises whenever a local file was not written in full, also when a `write()` said so before; network streams behave as they did. The destructor (in Python, an object that is collected) still says nothing, so call `close()` yourself or use `with`. `close()` now also raises when the folder of the file does not exist; it said nothing before.

### Known limits

- **When you compile an `.rnpu` as `fp16` yourself, an average pooling right behind an activation comes out too large or too small as a whole, without a warning.** This holds for `GlobalAveragePool`, a `ReduceMean` over height and width, and `AveragePool`. The error is a fixed factor that depends on the size of the map or window: behind a Sigmoid, HardSigmoid or Tanh about 4% at 14x14 and up to 10% at 15x15, and up to 19% if all outputs of the activation are below about 0.46 in magnitude; behind a SiLU, HardSwish, GELU or Softplus at most about 2.5%. Where height and width are both powers of two (8x8 or 16x16, for example) the result is right. Older versions have the fault too; a later version will fix it. If the average covers the whole map and height and width are even, put an `AveragePool` of 2x2 with a stride of 2 between the activation and the average: the mean stays the same and the error is gone. Otherwise compile as `int8`. In the models we publish such an average is off by 0.25% at most, and they need no new download.
- **When you compile an `.rnpu` as `fp16` yourself, a multiplication of two tensors whose product itself passes 65,504 (816 x 270, for example) gives infinite values, without a warning.** 65,504 is the largest value `fp16` holds. Older versions have the fault too; a later one will repair it. This is not the product of two activations described above, which is fixed: there the product itself was small, and the NPU's internal integers left the range; here the product itself is too large, and compiling again does not help. Compile such a model as `int8`, or scale one of the factors down (divide it by 16, for example) and multiply it back in the weights of the convolution behind the multiplication, or outside the model.
- **A 4:1:1 JPEG whose width is 1 to 16 more than a multiple of 32 has wrong luma in its first 16 columns**, 333, 641 or 1000 pixels wide, for example, without an error. 4:1:1 is rare and mostly comes from old cameras; the usual 4:2:0, 4:2:2 and 4:4:4 are not affected. There is no way around it in this version: decode such files with another library, OpenCV for example. Earlier versions have the same fault, and the next one will not.
- **RK3576: of JPEGs of only a few hundred bytes, an intact one is refused now and then.** `decode()` reports a failure, about once in a thousand; the same file usually decodes when it is given again. With 64 zero bytes added behind the file it did not happen in sixteen thousand tries. Earlier versions do the same.
- **Interlaced video**, in earlier versions as well:
  - With deinterlacing, the content of a stream's last frame does not come out: the last picture shows the frame before it.
  - When one `VideoDecoder` decodes a progressive stream after an interlaced one and a `reset()`, two pictures are missing, and a stream of a single frame raises an error. Make a new decoder for the new stream.
- **When a signal reaches one of the video library's threads, an encoder can give wrong or empty packets without an error, and a decoder no pictures at all.** Rockchip's kernel driver ends its wait early at a signal but reports success, so an unfinished picture is taken for a finished one. It happens only when the signal goes to MPP's own threads: a profiler that signals each thread, for example, or a signal to the whole process that its main thread blocks, so that another thread gets it. In most programs the main thread takes the signals, and they are not affected. All earlier versions have this fault; 1.0.0 will repair it. Until then, block these signals in the thread that makes the `VideoEncoder`, `VideoDecoder`, `JpegDecoder` or `MediaReader`, before it makes it, and restore them afterwards: MPP's threads keep the mask they were started with. Use `signal.pthread_sigmask()` in Python and `pthread_sigmask()` in C++.
- **C++: when one thread is in `feed()` while another calls `VideoDecoder::reset()`, H.265 can stand still for a long time (more than 20 seconds seen), and `feed()` can fail with `decode_put_packet failed: MPP_NOK` for no reason.** 0.13.0 does the same; 1.0.0 will repair it. Until then, call both from one thread; a mutex of your own is not enough, `reset()` can wait for it just as long. It has not been seen in the tests with Python.

## [0.13.0] - 2026-12-25

**Mostly fixes:** the decoder no longer stops, loses pictures or gives them out of order, and several cases that returned wrong results without a word are cured. The video library `rockchip-mpp` moves to build 2 with it.

**C++ programs have to be recompiled:** `VideoDecConfig`, `AsyncConfig` and `ImageView` have new fields. Python programs need no change.

### Added
- **Streams the VPU cannot decode are decoded on the CPU.** On an RK3588 these are VP9 below 64 pixels in width or height, AV1 up to 64 (pictures that small could come out wrong without an error), and VP8 above 1920 wide or 8160 blocks of 16x16; on an RK3576 all VP8; and on both monochrome AV1 with 8 or 10 bits. `VideoDecoder` and `MediaReader` now use FFmpeg's libavcodec for them. The frames are still dma-bufs in NV12 (with 10 bits, in the VPU's packed layout) that RGA, the NPU and the encoder take as they are, with the same order, times, `reset()`, `flush()` and count of dropped pictures. The choice is made at the first key picture; one line on stderr gives the reason, and `uses_software` (C++: `usesSoftware()`) tells. `software_fallback=False` forbids it and makes such a stream an error, as it is in a build without FFmpeg. It takes one CPU core: on an RK3588, VP8 at 3840x2160 ran at about 43 pictures a second, monochrome AV1 at 1080p at about 100 (77 with 10 bits). Streams the VPU can decode go the way they did.
- **How many pictures were left out because they were damaged can be read.** `VideoDecoder.frames_dropped` (C++: `framesDropped()`) and `MediaReader.dropped` (`dropped()`): pictures the decoder marks as wrong, because their data was broken or a reference is missing, have always been left out without a word; now they are counted, and what is handed out has not changed. The count goes on over `reset()`, reconnects and loops, stays readable after the end or an error, and may be read from another thread. More than 0 says that data was lost, not how many pictures suffered; 0 does not prove that every picture is right: the hardware does not notice all broken data, least of all in H.265, and pictures that refer to a broken one are often handed out until the next key picture; for AV1 and VP9 with the new `rockchip-mpp` these are marked and counted too.
- **The installation guide now has a Chinese version**, [`docs/INSTALL.zh.md`](docs/INSTALL.zh.md), and says how to update.

### Changed
- **The conda packages no longer come for Python 3.9**; 3.10 to 3.14 are supported. conda-forge has no OpenCV for 3.9 that goes with the current OpenCV and FFmpeg, and the 3.9 package of 0.12.1 cannot be installed for the same reason.
- **`VideoDecoder` now gives pictures in display order.** Until now, pictures of H.264 / H.265 streams with B-pictures came out in decoding order, although the documentation said display order: of 125 pictures, 20 (H.264) to 62 (H.265) were earlier than the one before them. That upset tracking, recording and everything that goes by the frame number, and `MediaReader`, `decode_video`, the detection pipelines and the ROS 2 decoder node did the same. A picture now waits for those shown before it, so streams with B-pictures come a little later: with a picture every 20 ms, up to 68 ms (H.264) and 85 ms (H.265). The last one or two come from `flush()` after `feed_end_of_stream()`; a program that only calls `receive()` and never ends the stream does not get them. Streams without B-pictures, as most cameras send, keep their order and their latency. On an RK3576 pictures were missing as well: of an H.265 test stream of 90 pictures 0.12.1 lost 17, and now all are there. For the old behaviour use `VideoDecoder(immediate_out=True)` (C++: `VideoDecConfig::immediate_out`, whose default was true and is now false) and sort by `pts_us` yourself.
- **The video detection pipeline is faster: the NPU no longer waits for the letterbox.** Every NPU context has two input buffers; while all contexts are busy, the next picture is scaled ahead, for the context that will probably be free first. On an RK3588S (CPU at its highest clock, 3 workers) YOLOv8n on a 1080p H.264 file goes from about 196 to about 233 pictures a second. The detections are the same. So is the latency of a live source such as a camera as long as the NPU keeps up, because nothing is scaled ahead while a context is free. When it does not, and pictures queue, results come a little later: with 20% more pictures than it can take, the median went from 143 to 147 ms (3 workers) and from 349 to 355 ms (1 worker). It costs one more input buffer per context (1.2 MB at 640×640); `prepared=0` (C++: `AsyncConfig::prepared`) turns it off. Without memory for it, and for an `.rknn` model on the RK3576, the pipeline runs as before. In a loop of your own you can use the new `Engine::swapInput()` (Python: `swap_input()`).
- **New option `fast_first_frame` (C++ and Python).** Whether an H.264 key frame comes out without waiting for the pictures behind it. On by default for H.264 in `VideoDecoder`; `MediaReader` switches it off for files and leaves it on for live sources. Off for H.265, where that costs no latency.

### Fixed
- **`rcdl.llm.serve`: after a client broke off a streamed reply, a later request that begins with the same text could get a wrong reply.** The generation that was broken off saved its context only after it had let go of the model. The next request could be using the model by then, so the saved context could hold that request's state. This concerns mainly streams of `/v1/completions`: a chat normally saves its context before the reply. With `--sequences` it does not happen. A test shows the save running beside the next request; the wrong reply is derived from the code, we have not seen one. The generation now ends before the model is let go.
- **`rcdl.llm.router`: now and then the next turn of a conversation went to another board.** The router noted which board has a conversation only after it had passed on the whole reply, so a client that sent the next turn at once could be faster. The other board does not have the conversation's context and had to process the whole prompt again: the reply started slowly, but it was right. The board is now noted before the reply is passed on.
- **RCDL's own NPU runtime: a Pad in `wrap` mode that cuts one end (a negative amount) and fills the other gave wrong values without an error.** The filling was taken from the whole input, not from what the cut leaves. The other modes were right.
- **RCDL's own NPU runtime: a program could crash, or stay slow, when two threads ran an `.rnpu` model for the first time at the same moment.** When two `Engine`s, each on a thread of its own, began their first inference together, the worker threads of the CPU operators were started twice. It could only happen at a process's first inferences; a small program made to start both at once crashed 17 times in 400. Where it did not crash, the extra threads kept taking CPU time until the program ended, which slows small models with many CPU operators: silero_vad, begun on three contexts at once, was about 40% slower in 3 of 8 starts. The outputs were not affected, as checked with silero_vad and resnet18. They are started once now.
- **The program crashed (segmentation fault) when `/dev/rga` was missing or not permitted.** For example for a user who is not in the group `video`, or in a container without this device: the first question to RGA crashed, so `rcdl.rga_version()`, `rcdl.rga_available()`, and `letterbox()`, `cvt_color()` and the detection pipelines with default settings all ran into it. The crash is inside librga (1.10.6). RCDL now checks first that it can open the device. If not, `rga_available()` is `False`, the default settings use the CPU, and `backend="rga"` raises an error that says why.
- **In a Docker container the chip was not recognised, and an RK3576 was taken for an RK3588.** Docker hides `/proc/device-tree` by default, so RCDL could not read which chip it runs on and went on as on an RK3588. On an RK3576, `.rnpu` models then used the wrong register layout, which makes the NPU time out and reset; `.rknn` models went without this version's cure for the output cache; and `npu_core_count()` was 3 instead of 2. Where the device tree gives no answer, the chip is now read from the NPU device's entry in `/sys`, in the ROS 2 launch files too. Nothing changes outside containers. Video and JPEG in a container need further Docker options, because MPP reads the device tree itself: see [Install](docs/INSTALL.md#in-a-docker-container).
- **After an error in an LLM call, the calling thread stayed on one CPU core.** For example when the other board of a two-board setup went away: `feed()`, `decode_batch()`, `token_logits()` and speculative decoding keep the thread on one big core while they run, and did not put it back after an error. That thread, and every thread and program it started later, then ran on this one core only, and slower. The thread now gets its CPU cores back after an error too. Versions 0.4.0 to 0.12.1 have the fault, on chips with 8 cores (RK3588, RK3576); a model loaded with `pin_threads=False` is not affected.
- **After loading an `.rknn` model, the calling thread kept almost the highest priority (nice -19).** When an `Engine` loads or `dup()`s an `.rknn` model, Rockchip's runtime sets the calling thread to nice -19, also when loading fails, and does not put it back. Every thread and program started from it later had that priority too, and took CPU time from other programs. The old value is now put back after loading, also one you set yourself. A program that needs a high priority should set it itself. `.rnpu` models are not affected.
- **`.rknn` models on the RK3576 now and then returned part of the previous run's result.** librknnrt writes some of the outputs with the CPU and at the end of a run drops the cache of them; what had not reached the memory yet was lost, and the data of the run before stayed there, without an error. It happens with the official interface alone, without RCDL, in our tests 0.5 to 6 times in a thousand runs of YOLOv8n. `Engine` now switches that step off, writes the cache out first and drops it then. Programs that call `rknn_run` themselves through `Engine::handle()` have to do the same, see `engine.h`. For this, `dup()` reads the model file again on this chip: it raises if the file has changed since it was loaded, while renaming or deleting it does no harm; of a model given as bytes, RCDL keeps one copy until the last `Engine` is gone. The price depends on how a program uses the inputs and outputs. For YOLOv8n with librknnrt 2.5.0: with `Engine`, RGA writing the input, outputs not read by the CPU and fixed clocks (about 69 runs a second), about 1 % fewer runs, or 0.13 ms more for each; with a program of our own that calls the rknn API directly, writes the input and reads all outputs with the CPU, without fixed clocks (about 45 runs a second), 3.0 % ± 1.1 and 5.6 % ± 2.1 fewer in two measurements. One `dup()` of YOLOv8n takes 45 ms instead of about 25 (29 ms for a model given as bytes); loaded by path the memory stays practically the same, given as bytes it is about 7 MB more, however many `Engine`s there are. Only the RK3576 is changed: the same tests on an RK3588S did not show the fault. `.rnpu` models are not affected. Which file to take and how to change over: [documentation](docs/OPEN_NPU.md#which-model-file).
- **`.rknn` models: a run could use old data when other hardware wrote a float input directly.** With `input_fd()` (C++: `inputFd()`) handed to RGA or other hardware to write a float input, librknnrt may read that input with the CPU, whose cache still holds what was there before, without an error. With the previous content in the cache, about 280 of 300 runs of silero_vad were wrong on an RK3576, and 96 of 100 on an RK3588S. Inputs whose fd has been asked for are now synchronised before every run, uint8 pictures excepted. Inputs written with `set_input()` are not affected. Nor are uint8 picture inputs: none of the models we tested on both chips ever went wrong, so nothing changes for them, speed included.
- **Two pictures could mix when the CPU had written a model's input and RGA or other hardware wrote the next one with no run in between.** Part of the CPU's picture was still in the cache and came down over the new one later, without an error. The CPU's `letterbox()`, `resize()` and `cvtColor()` straight into a model's input did it with `.rknn` and `.rnpu` alike, and so did `rgaFill()` where RGA cannot fill and the CPU does; `set_input()` with `.rknn` only. In tests that use just this order, nearly every result was wrong, on an RK3588S and on an RK3576. What the CPU writes now goes to memory at once. RCDL cannot see what your own code writes through `inputData()` in C++: before hardware writes the same input, use `setInput()` instead, or run the model in between.
- **C++: `inferAsync()` never worked with `.rknn` models, and a program that then ended could leave the NPU stuck.** librknnrt has no asynchronous inference: its API reference lists `rknn_wait()` as supported on no chip. So `wait()` raised every time, while the job might still be running; once, after such a program had ended, every job on the NPU timed out until the board was restarted. `inferAsync()` is now the same as `infer()`: it returns when the outputs are there and raises if the run fails, and `wait()` returns at once. Runs of `.rknn` models are therefore not asynchronous (those of `.rnpu` never were). To keep working during a run, call `infer()` in a thread of its own; to run several at a time, use `dup()` or a detection pipeline.
- **`.rknn` models: one thread may now call `dup()` on an `Engine` while another runs inference on it.** Nothing kept the two apart before, and librknnrt's documentation does not say that they may overlap; we have not seen a failure from it. Now one waits for the other, and inference on different `Engine`s runs in parallel as before. Duplicates are always made of the first `Engine`, which RCDL keeps inside until the last duplicate is gone: it may be destroyed first, and its duplicates used and duplicated further. Other Python threads now keep running during `dup()`.
- **When the CPU and RGA worked on the same dma-buf one after the other, the CPU could use old pixels from its cache.** Three cases. With `Auto`, when RGA cannot do an operation and the CPU scales instead, a source that hardware had just written was read as it was (the crops for classification and embeddings too). When the CPU scaled the picture for promptable segmentation, the pixels it had just written could be dropped again. And when RGA cannot paint the grey border of a letterbox and the CPU adds it, the cache lines the border shares with the picture were not brought up to date first. The CPU path now writes the cache back and then drops it before it reads, so nothing is lost that you wrote without calling `syncEnd()`. The NPU's input buffers cannot be synchronised from outside; there the CPU does the whole picture. Pictures in plain memory are not affected, and decoded frames without a CPU address yet (handed straight to a detector or classifier) were always right; it takes a picture with both an fd and a CPU address, such as `Image::view()` or a decoded frame whose pixels you have read. With default settings only the edges of `rgaFill()` meet it directly (the CPU fills where RGA cannot, which is common on buffers from the `system` heap); the others only when RGA cannot do the operation, when it fails, or when you ask for the CPU. Python's `DmaBuf.write()` and `read()` needed `sync_start()` / `sync_end()` from you, which no document said; they now do it themselves.
- **C++: face recognition, liveness, whole-body keypoints and the ReID crop could read old pixels and return a wrong result without any sign.** `FaceRecognizer`, `FaceLiveness`, `WholeBodyEstimator` and `reidPreprocess(ImageView)` crop with the CPU, but did not synchronise the cache before reading. Affected are C++ programs that hand them a dma-buf picture that RGA or other hardware has just written (`Image::view()`, for example) without calling `syncStart()` themselves. With one buffer written again and again on an RK3588S, the result for a single box was wrong in 115 of 200 ReID crops, 10 of 20 face embeddings, 20 of 20 liveness checks and 15 of 20 whole-body estimates. Versions 0.1.0 to 0.12.1 have the fault (`FaceLiveness` exists since 0.3.0). Pictures in plain memory (a `cv::Mat`, a Python array) are not affected and cost nothing more. Every call now synchronises the cache first, which takes about 0.4 ms for a 1080p BGR picture. That always covers the whole buffer, so for many boxes of one picture hold the new `CpuReads` over the loop, and it happens once: see the [C++ API](docs/CPP_API.md#cache-discipline-in-one-rule). `TrackingPipeline` and the ROS face node do so already.
- **Two boards: `serve_front()` on the front board left its port open when it ended with an error.** Starting it again in the same process then failed because the port was in use. The port is now closed, and the calling thread gets its CPU cores back.
- **Video detection pipeline: after a picture failed on the NPU, `pts_us` and `frame_index` of every later one were off by one.** When `next()` / `try_next()` raised, the time and number of that picture stayed behind, and a program that read on matched the boxes to the picture before. They are taken away with it now, and after the exception `frame_index` is that of the picture that failed.
- **The Python `Engine` lacked `input_fd()` and `output_fd()`, which the documentation lists.** It has them now.
- **RCDL's own NPU runtime: destroying an `Engine` could free its input buffer while RGA still held the old address translation.** The fix in 0.9.0 kept RGA away only while the file descriptor was closed, but the buffer is not freed before the model is destroyed, a moment later. If another pipeline in the same process was using RGA, its next job could then touch freed memory. The model is now destroyed while RGA is kept away as well. librknnrt was not affected.
- **H.265: a whole picture was lost when a chunk ended inside a start code or in the two bytes behind it.** Reading a file in blocks of a fixed size and passing them to `feed()` was enough; the fault is in how MPP splits the stream (MPP 1.1.0). `feed()` now keeps those last bytes, six at most, for the front of the next chunk, which adds no latency, and hands them over at the end of the stream.
- **The decoder came to a stand for good on AV1, VP9 and other streams that need many buffers.** The pool was sized by the buffers MPP had in use, not by those the stream needs. With the default settings, the AV1 (libaom, SVT-AV1, rav1e) and VP9 streams we tried stopped after one to five pictures and `feed()` took nothing more, in `VideoDecoder` and `MediaReader` alike; so did H.264 with 16 reference pictures, common at small sizes and with x264's slow presets, and ordinary streams with B-pictures while the caller held as many frames as `extra_buffers` allows; interlaced H.264 coded in fields with 5 reference pictures stopped after one picture as well. The pool now grows as far as the stream needs, up to 26 buffers beside `extra_buffers`; when there is no memory for one, or the limit does not help either, `receive()` raises a clear error instead of waiting without end. If the decoder is short of a buffer as the stream ends, `flush()` waits for the last pictures and does not report the end too early, however many frames you hold (the last pictures used to be lost without a word). `buffer_count` is only where the pool starts. Ordinary progressive streams without B-pictures take as much memory as before; interlaced H.264 fed faster than it is decoded usually takes 2 to 6 more buffers (about 4 MB each at 1080i; more if the stream declares more reference pictures, up to 21 in all with 16) and is faster for it. With B-pictures the pool also grows when the want of buffers only slows the decoder down, to the pictures the stream says it keeps (at 8K no more than 5 for H.264 and 6 for H.265 are counted), plus the one being decoded and `extra_buffers`: usually from 5 buffers to 9 (about 20 MB to 36 MB at 1080p, 79 MB to 142 MB at 4K), and to 21 with 16 reference pictures (about 90 MB at 1080p, 340 MB at 4K). On an RK3588S (CPU and memory clocks fixed), a 1080p file with B-pictures decoded as fast as it goes rises from 166 to 773 pictures a second in H.264 and from 57 to 934 in H.265; the detection pipeline on 4K with B-pictures goes from about 107 to about 147. VP9 and AV1 do not say how many pictures they keep: fed faster than they are decoded, they may use 13 or 14 buffers (about 220 MB at 4K), and H.264 or H.265 after a change of size more, up to 21. The detection pipeline adds buffers for speed only while the NPU has to wait for the decoder; a program of yours that takes pictures more slowly than the VPU makes them can save that memory with the new `VideoDecoder.grow_for_speed(False)` (C++: `growForSpeed`).
- **Memory and file descriptors grew without end with streams that change their picture size again and again.** With every change the former set of frame buffers was kept until the decoder was destroyed; VP9 with spatial layers changes its size three times a picture, and used up 1024 file descriptors after some 60 pictures. The buffers of a former size are now freed soon after neither you nor the decoder uses them any more (not with `external_buffers=False`, where MPP allocates them).
- **The ROS 2 decoder node lost the last pictures when it was deactivated or the stream's format changed.** It now takes them out first, in a few milliseconds as a rule; when another program keeps the VPU busy it waits about 2 s for them, and an error in the decoder at that moment no longer leaves the node without pictures.
- **A stream that cannot be decoded is now an error that says so.** A codec the chip lacks is refused when the decoder is made, and the chip is named (it used to say only `mpp_init failed: MPP_NOK (-1)`). AV1 and VP9 that are not 4:2:0, or have 12 bits, are refused and named at the first `feed()`, or, when the stream only changes to that later, after its last good picture. Any other stream that had a key picture and ends without giving one picture is an error too (not MJPEG: there `frames_dropped` counts the images that were refused). Those streams, and that case, used to look like an ordinary end; AV1 in 4:2:2 with 8 bits even gave wrong pictures. No input at all, or an end before the first key picture, still is one; with H.265 that end never came, and `MediaReader` did not return. It now comes after 2 seconds.
- **`decode_video` reads VP8, VP9 and AV1 from `.ivf`, and AV1 from `.obu`, picture by picture.** It used to cut such files into blocks of 64 KB, although the decoder needs whole pictures there, and took every `.ivf` for AV1. The file is read one picture at a time and no longer whole (except `.obu`); if it is cut off, the pictures before that still come, with a warning. A raw VP8 or VP9 file, in which nothing says where a picture ends, is now an error.
- **While the VPU was busy, `flush()` said "nothing more" too early and the last pictures were lost.** It waited 300 ms, but a hanging job of another program keeps the VPU for half a second; of a short stream not one picture might come, without an error and without being counted. It now waits until the decoder reports the end, or until the VPU has done nothing for it for 5 seconds. Nor does it say so before the first picture when the buffers take long to allocate (8K, little memory).
- **`MediaReader` never returned at the end of streams whose end MPP does not report.** Five seconds after the last input in which the VPU did nothing for it are now the end; if pictures had come, one line on stderr says so.
- **A build from source in a conda environment could load the system's MPP.** It was linked with the environment's `rockchip-mpp` and `librga` packages, but at run time looked first where librknnrt is, in `/usr/lib`, and some images keep MPP there too. It now looks first where those two were linked from, then in conda's `lib`, and only then where librknnrt is. Without the two packages in the environment, the system's are used as before.
- **When you hold more frames than `extra_buffers` and decoding stands still for 2 seconds because of it, one line on stderr says so**, with both numbers. It is no error: decoding goes on when frames are released.

### Known limits
- **A grey JPEG is decoded with foreign colours, without a warning**, and **JPEG decoding to `yuv420p` gives wrong colours throughout**. Earlier versions do the same; fixed in 0.13.1. Until then use `JpegDecoder("gray8")` for grey files, and the default NV12 otherwise.
- **`ffmpeg-rcdl` stops in the middle of some undamaged H.264 streams** with `Internal bug, should not have happened`: those that use 16 reference pictures, such as 1080p from x264's `veryslow` preset. FFmpeg's `rkmpp` decoder uses 16 picture buffers at most, which is not enough. `VideoDecoder` and `MediaReader` do not have this fault. Fixed in 0.13.1.
- **Very small `.rknn` models run about 1 microsecond slower on one context.** On an RK3588S silero_vad takes about 185 µs a run, 0.6% more than with 0.12.1 (366 paired rounds, 95% interval 0.34% to 0.84%). A small part comes from this version's fixes (a lock, and the check of the input cache); we did not find the rest. Everything else in the same comparison is level or faster, or differs by less than 0.5%.
- **The NPU driver of the vendor's kernel can restart the whole board when a job times out and it resets the NPU.** The fault is in the kernel driver, and RCDL cannot prevent it. Ordinary inference does not time out.
- **An `.rnpu` you compile yourself as fp16 with a batch of 2 to 8 can give wrong results or crash the program in two cases:** the graph joins a constant that has its own part for each image (a class token for each, for example) with a Concat; or an input with fewer dimensions has a first one that happens to equal the batch. The compiler gives no warning, and older versions have the fault too. Compile with a batch of 1 for now. None of the models we publish is affected. The fix will come in `scripts/rnpu`: updating the repository is enough, no new package is needed.
- **When you compile an `.rnpu` yourself, an Add, Sub, Mul or Div after a convolution with a constant of shape `[C]`, `[C,1]` or `[1,C,1]` gives wrong results, without a warning, if the picture's width or height happens to equal the number of channels C.** The compiler takes the constant for one value per channel, where ONNX lines it up with the width or the height. With fp16 the same happens to an Add or Mul after a linear layer with as many rows as features, and in an int8 model to `c - x` and `c / x` between two convolutions (c of shape `[C]`, width equal to the number of channels). Constants of shape `[C,1,1]` or `[1,C,1,1]`, as PyTorch normally exports them, and single numbers are right. Older versions have the fault too; this fix will come in `scripts/rnpu` as well.
- When you compile an `.rnpu` as fp16 yourself, a linear layer (a MatMul by a constant) on a 4-D tensor right next to an operator that works channels-first, such as a convolution, pooling, Resize, Pad, Slice or a Softmax over axis 1, can give wrong results. Most such models are refused when they are loaded, but not when the shapes happen to agree, for example C = H = W (older versions too). Compare the output of models you convert yourself with onnxruntime first.
- When you compile an `.rnpu` as fp16 yourself, the output of a Sigmoid, Tanh or HardSwish that goes through a Transpose and then into a multiplication, as in the gates of sequence models, gives wrong results, by a factor of up to about a thousand, without a warning; after a MatMul an addition is affected too (older versions too). The fix will come in `scripts/rnpu`.
- When you compile an `.rnpu` as fp16 yourself, a LayerNorm whose input values are all very small (below about 0.03) gives only NaN (older versions too). The fix will come in `scripts/rnpu`.
- **When you compile an `.rnpu` as `fp16` yourself, an average pooling right behind an activation comes out too large or too small as a whole, without a warning.** This holds for `GlobalAveragePool`, a `ReduceMean` over height and width, and `AveragePool`. The error is a fixed factor that depends on the size of the map or window: behind a Sigmoid, HardSigmoid or Tanh about 4% at 14x14 and up to 10% at 15x15, and up to 19% if all outputs of the activation are below about 0.46 in magnitude; behind a SiLU, HardSwish, GELU or Softplus at most about 2.5%. Where height and width are both powers of two (8x8 or 16x16, for example) the result is right. Older versions have the fault too, and 0.13.1 does not fix it yet. If the average covers the whole map and height and width are even, put an `AveragePool` of 2x2 with a stride of 2 between the activation and the average: the mean stays the same and the error is gone. Otherwise compile as `int8`. In the models we publish such an average is off by 0.25% at most, and they need no new download.
- **Some forms in an `.rnpu` you compiled yourself give wrong results without an error, or make the NPU time out** (`Connection timed out`). Older versions have the fault too; 0.13.1 fixes it. Update RCDL and `scripts/rnpu` in the repository, and compile your models again; the models we publish are not affected and need no new download. Until you update, compare the results for a few real inputs with onnxruntime. The forms to look for:
  - A `Concat` with an input that went through a `Reshape`, `Transpose`, `Slice`, `Split` or `LayerNormalization`, that comes straight from a depthwise convolution or an activation, or that is used in more than one `Concat`; also a tensor joined with its own activation, such as `Concat(Sigmoid(x), x)`.
  - In `fp16`, a product of two activations with no convolution between them; or a `Sub`, `Max` or `Min` of a convolution's result and an activation's output that went through a `Split`, `Slice`, `MaxPool`, `Resize` or `Concat`.
  - In `int8`, a `MaxPool` or `Resize` behind a pair of `Transpose` operators that cancel out, with its output in a `Concat`.
  - A `MaxPool` whose stride is larger than its window, whose window is larger than 8, or that comes right after an `int8` convolution.
  - A convolution whose number of output channels is odd or not a multiple of 32 (16 in `fp16`), or one with a large kernel and many input channels.
  - In `int8` on an RK3576: a `PReLU` after a convolution, and a very large depthwise convolution or global average (kernel height x kernel width x channels near or above 98,304, such as 512 channels on a 14x14 map).
- A stream without a key picture whose first picture hangs in the VPU for more than 2 seconds may end without a picture and without an error.
- For damaged video streams see the known limits of `rockchip-mpp` below.

### `rockchip-mpp` 1.1.0, build 2

The conda package `rockchip-mpp` is still 1.1.0, now with 147 patches for wrong pictures, missing pictures, stalls, and crashes on damaged streams. It comes with rcdl 0.13.0; its build string ends in `_2` (`conda list rockchip-mpp`). Programs that use MPP directly get it too in that environment. An MPP that came with the system is not touched.

Decoding is not slower: for H.264, H.265, VP9 and AV1 (1080p, 4K and four streams of 1080p) no loss against the original was measured. The exception is interlaced H.264 coded in fields on the RK3588; see "Changes in behaviour".

#### Fixed: intact streams

Most of these gave wrong or missing pictures without an error.

- **VP9, RK3588**: streams cut into 2 or more rows and 4 or more columns of tiles came out all wrong, from 720p to 8K. Encoders often cut large pictures this way.
- **VP9**: error resilient pictures (common in WebRTC) were wrong after a change of size; pictures after an intra-only one, which you meet when joining a stream midway, were wrong or missing; streams with spatial layers lost pictures; and now and then a few were missing at the end.
- **VP9, RK3576**: very narrow or very flat pictures were wrong, and an intact VP9 stream was spoilt while another program decoded a stream with errors.
- **AV1**: streams with super-resolution, or whose size changes on the way, were wrong; pictures that wait long to be shown were lost; after a key frame that is hidden first and shown later (a forward key frame), pictures could be wrong without a mark. Common encoders do not write such key frames by default.
- **AV1, RK3588**: with an odd width or height the last row and column were wrong. For about 2 seconds after AV1 with compressed output (AFBC), AV1 with ordinary output was wrong and timed out, in other programs too.
- **AV1, RK3576**: film grain was left out, and streams with rare settings such as loop filter deltas were wrong.
- **H.264**: no more pictures came after the frame numbers start again (MMCO5), and streams with gaps in the frame numbers were wrong.
- **H.264, RK3588**: interlaced streams had wrong pixels now and then, more often beside other decoding; decoding interlaced streams could also stop for good.
- **H.265, RK3588**: pictures wider than 8192 were wrong. **RK3576**: pictures were lost when a picture has several slices with different reference lists. On both chips, pictures came out that the stream says not to show.
- **Streams passed in blocks**: a picture was lost when a start code lay across two blocks, in H.265, AVS, AVS2, MPEG-2 and H.263. H.264 as in MP4 (with length prefixes) lost its last picture, and never reported the end, when the last packet carried the end mark.
- **AVS, AVS2**: ordinary AVS streams were wrong and lacked their last two pictures; AVS2 lost pictures; 4K AVS2 was wrong while interlaced H.264 was decoded beside it.
- **Encoding**: low-delay output stopped at more than 8 slices a picture. JPEG encoding on the RK3576 with rotation or flipping gave an empty shell or an unturned picture and still reported success; setting it is now an error.
- **Dynamic HDR data**: a picture you kept showed the data of later ones, and a program could crash. Every picture now has its own.
- **Compressed output**: the buffer size or stride reported could be wrong; every interlaced H.264 picture carried an error mark; 10-bit streams reported a format change again and again.

#### Fixed: damaged streams and lost packets

- AV1, AVS and interlaced H.264 with lost packets made MPP abort the whole program after a while; and when the border between two AV1 pictures was lost, no more pictures came. Decoding now goes on.
- Damaged streams no longer make the decoder read or write outside its buffers, wait for ever, or use up the memory. This covers the faults we found, in all formats it decodes.
- Pictures whose references are missing no longer go to the hardware. Joining an AV1 stream midway used to give wrong, unmarked pictures this way.
- After a damaged AV1 packet has been refused, the intact packets that follow are no longer refused with it.

#### Changes in behaviour

- **Pictures that cannot be decoded come out marked.** Their `errinfo` has `MPP_FRAME_ERR_UNSUPPORT` and the log gives the reason; they have no content and must not be used. These are VP9 and AV1 in 4:2:2, 4:4:4 or 12 bits, monochrome AV1, H.264 in 4:2:2 with MBAFF, and H.264 with slice groups or redundant pictures; on the RK3588 also VP8 above 1920 wide or 8160 macroblocks, and, in very small VP9 (below 64 in width or height) and AV1 (up to 64), the pictures that refer to others. Look at `errinfo` and `discard` before you use a picture. rcdl does, and decodes some of these on the CPU.
- **AV1 and VP9: after a picture has failed, those that refer to it, directly or not, are marked too**, usually until the next key picture. Most of them used to pass for good. rcdl does not hand out marked pictures, so a live stream with losses stays at its last good picture instead of showing broken ones.
- **VP9 with spatial layers gives only the largest layer of each time**, as libvpx does.
- **AV1 on the RK3576 has its film grain**, as in software.
- **Interlaced H.264 on the RK3588 waits until the field before is written.** A stream coded entirely in fields takes 1.6–2.5% longer; streams without fields do not wait.
- **Where compressed output does not fit, ordinary output is given**, with a line in the log: on the RK3588 for AV1 with super-resolution, or with a width not a multiple of 16 or a height not a multiple of 8, and for AVS2; and for interlaced H.264. Go by the format that the format change reports; do not take it for granted that it is compressed.
- **Ordinary and compressed output can be switched within a stream.** The change takes effect where no earlier picture is referred to any more; with open GOPs and AVS2 that may be only after a reset or with a new stream. Go by the stride each picture reports.
- Dynamic HDR data belongs to its picture; do not use it after `mpp_frame_deinit`.

#### Switches

| Switch | Default | What it does |
|---|---|---|
| `base:vp9_all_layers=1` | off | gives every layer of layered VP9 |
| `base:disable_film_grain=1` | off | leaves out the film grain of AV1 |
| `base:disable_error=1` | off | decodes on when a reference is broken; now works for AV1 and VP9 too |
| `base:dis_err_clr_mark=1` | off | together with the one above: no error marks, not even on pictures that cannot be decoded |
| environment `allow_small_inter=1` | off | RK3588: sends very small VP9 and AV1 to the hardware as before; the pictures are often wrong |
| environment `h264d_field_wait=0` | 1 | RK3588: interlaced H.264 does not wait for the field before; a little faster, pictures can be wrong |

#### Known limits

- In damaged H.264, H.265, VP9, AV1 and AVS2 streams, a wrong picture can still come out unmarked now and then.
- On the RK3588 with the vendor's 6.1 kernel, a damaged AV1 stream can make the kernel restart the whole board while it resets the decoder. The fault is in the kernel and MPP cannot prevent it; we did not test damaged AV1 on the RK3588.
- RK3588: H.265 with 12 bits, or with different bit depths for luma and chroma, gives no pictures, only a line in the log; VP9 that is 8256 wide is not decoded, and its pictures are marked.
- Compressed H.265 output reports a vertical offset of 4 rows, but the picture starts at row 0: do not add the offset.
- If you call MPP directly, give the frame info (`MPP_DEC_SET_FRAME_INFO`) before the first packet or at a format change. Given again after the first packet and before the first picture, it can stop the decoder.
- Programs that call MPP directly should give the encoder uncached output buffers, or write the buffer back themselves, when they use temporal layers or long-term references. Otherwise, on the RK3576, some packets of the stream can be damaged, mostly without an error. rcdl and `ffmpeg-rcdl` with their default settings are not affected. The buffers MPP allocates itself are uncached, provided the program can open `system-uncached` in `/dev/dma_heap`.

## [0.12.1] - 2026-12-22

### Changed
- **Large language models: short prompts and d1's decisions are faster, with bit-identical results.** The end of a prompt that does not fill a block of 64 tokens now runs as 16, 32 or 48 rows instead of being padded to 64; the weights are shared, and memory grows by about 16–29 MB. Reading several boxes from d1 is vectorized. At fixed clocks, on RK3588S d1 encodes 17 / 80 / 407 tokens in 82 / 193 / 914 ms instead of 107 / 223 / 946, and finds 16 boxes in a picture in 1.85 s instead of 1.99–2.04; on RK3576 Qwen3.5-0.8B reads 16 / 80 tokens in 108 / 397 ms instead of 146 / 430. A last part of 1, 2 or more than 48 tokens takes about as long as before. From [#11](https://github.com/ruisv/rcdl/pull/11) (thanks to crouchggj).

### Fixed
- **Video encoding: a frame that was not finished within `feed()`'s timeout was encoded twice, or freed while MPP still read it.** MPP gives the same error for "input full" and for "taken, not finished yet", and RCDL took both for the first. Encoding 4K could stall at the default 20 ms already: after a few frames `feed()` took no more; or the stream got a frame too many. With shorter timeouts often no frame got in at all, and `timeout_ms=0` hung. True now means that the frame was taken and is encoded once, and `flush()` no longer loses the end-of-stream marker when the output queue is full. Streams are otherwise unchanged.

## [0.12.0] - 2026-12-21

### Added
- **RCDL's own NPU stack runs on the RK3576.** The RK3588's `.rnpu` files work as they are, on one core or on both; nothing is compiled again. Checked on one board with the 80 models we compiled (detection, segmentation, OCR, faces, speech, depth, vision transformers and others): every run of a model gives the same output, and both cores the same as one, to the bit; 23,535 NPU operators of 79 of them were also recomputed one by one in floating point, and come as close as on the RK3588. YOLOv8n takes 10.9 ms on one core and 7.1 ms on both (librknnrt 12.3 and 9.0 ms), ResNet-18 3.7 and 2.3 ms (3.4 and 2.6 ms), SigLIP 86 and 67 ms. The RK3588's results are unchanged to the bit. See the RK3576 section of `docs/OPEN_NPU.md`. The first implementation came from [#6](https://github.com/ruisv/rcdl/pull/6) (thanks to Smaug175).
- **Language models run on the RK3576.** `rcdl.llm` runs the same model directories there, on both cores or on one: Qwen3.5-0.8B (images and speculative decoding included), Qwen3.5-2B, LFM3-1.7B, LFM3-VL-2B, d1-2B and PaddleOCR-VL-1.8. After prompts of 100 and 1500 tokens the six models' logits equal the RK3588's to the bit. The 0.8B generates 17.4 tokens/s (26.0 speculatively) and the 2B 8.2; prompts are read at about 210 and 160 tokens/s, limited by the CPU (pinned clocks). For this RCDL's NPU stack gained the float32 output of int8 convolutions on the RK3576; the vision encoders use all the cores the chip has by default, not a fixed three; and the working buffers start on cache lines, with the same results to the bit on both chips. See "On an RK3576" in `docs/LLM.md`.
- **`npuCoreCount()` (Python: `rcdl.npu_core_count()`).** How many NPU cores this board's chip has: three on an RK3588, two on an RK3576, one on an RK356x.

### Changed
- **`.rnpu`: the CPU steps use less memory bandwidth, and are faster on both chips.** CPU tensors start on a cache line; the conversions between the NPU's layout and the CPU's, the transposes and the matrix products work in small blocks; an element-wise operator writes over an operand nothing reads after it; an attention's run-time weights are read from the NPU's tensor also where a transposition or slice lies between, or the tensor is int8; and Softmax, Sigmoid and Exp take `exp` four values at a time, equal to the C library's for every float. Every model's results are the same to the bit. On one core of an RK3588, SenseVoice takes 212 ms (314 before), Moonshine's encoder 266 ms (340), D-FINE 68 ms (76) and Depth-Anything V2 S at 308 93 ms (97).
- **Language models load 5 to 9 times faster.** Weights are packed in NEON on several threads, straight from the mapped file instead of a copy, and int8 layers that provably cannot overflow are no longer scanned weight by weight. With the files in the page cache, on an RK3588S Qwen3.5-0.8B loads in 1.0 s (9 s before) and d1-2B in 1.9 s (18 s); on an RK3576 they load in 1.5 s (7.5 s) and 3.1 s (15.5 s). The bytes the NPU gets are the same, and so are the results; `.rnpu` models' weights are packed the same way. New: `load(..., load_head=False)` leaves out the output layer over the whole vocabulary, about 260 MB of NPU memory, for programs that decide and generate no text (d1's `Decider`). From [#10](https://github.com/ruisv/rcdl/pull/10) (thanks to crouchggj).
- **Opening an `.rnpu` model on a chip that is not supported says so.** RCDL's own NPU stack supports the RK3588 / RK3588S and the RK3576. On an RK356x it used to send the NPU the RK3588's registers; the job timed out after about two seconds, the NPU was reset, and the error did not say that the chip was the problem. It now fails at once, names the chip, and points to an `.rknn` compiled for it.
- **Language models: prompts and d1's decisions faster, their CPU work in NEON.** The Hadamard rotations of `w8` models, LFM3 and d1's sandwich norms, the RMS factors and RoPE (its cosines and sines in a table made at load, only for the pairs that turn) run in NEON, and attention writes the rows' queries, keys and values to the cache on several threads. On an RK3588S at pinned clocks, d1's 39 text requests take 20.0 s (25.5 s before), LFM3-1.7B's 4,096-token prompt 9.9 s (12.3 s), Qwen3.5-2B's and 0.8B's 10.7 s and 7.6 s (11.8 s and 8.5 s); generating is as fast or 1–4% faster. Every rounding of the new kernels is the old code's (where the compiler fused a multiply and an add, they say so), so every model's results are the same to the bit. From [#8](https://github.com/ruisv/rcdl/pull/8) (thanks to crouchggj).
- **`.rnpu`: fewer, faster CPU steps.** At load, the chain an exporter makes of RMSNorm (`Pow`, `ReduceMean`, `Add`, `Sqrt`, `Div`, then the multiplications by the factor and by the weight and the fp16 conversion for the NPU) becomes one step, and a whole fp16 conversion one pass with the addition or multiplication right after it; the CPU's additions, subtractions, multiplications and divisions run in NEON, fp16 rows are converted four at a time, and a conversion syncs the cache over its own tensor only. The fused kernels do each step's arithmetic in the same order, so the results are the same to the byte (the 72 models we compiled, 100 pictures through four vision encoders). On an RK3588S at pinned clocks, d1's and LFM3-VL's vision encoders take 414 and 350 ms an image (447 and 381 ms before). `RCDL_NPU_NO_FUSE=1` turns the two fusions off. From [#9](https://github.com/ruisv/rcdl/pull/9) (thanks to crouchggj).

### Fixed
- **Boxes drawn on a decoded frame left smears in the frames after it.** `VideoFrame.draw_rects` wrote into the buffer the decoder had handed out, and an H.264, H.265, VP8, VP9 or AV1 decoder still predicts later frames from it, so the boxes were carried along with the motion (the README's "annotated video out" example did this). The detector's input was affected too. The frame now gets a dma-buf of its own, copied by RGA, before the first drawing, and the decoder has its buffer back; programs need no change, though `frame.fd` differs afterwards. Code that writes to a frame's fd itself calls the new `VideoFrame::makeWritable()` first (Python: `frame.make_writable()`), and so does C++ code that calls `rgaDrawRects` on `frame.view()`; the examples `stream_detect` and `video_det_demo` now do. JPEG pictures, the ROS overlay and FFmpeg's `drawbox_rcdl` were not affected.
- **RK3576: the async detection pipelines failed with their default settings.** `EnginePool`, `AsyncDetectionPipeline` and `video_detector()` make three contexts by default and pin each to an NPU core, and the third went to core 2, which an RK3576 does not have: loading failed with `RKNN_ERR_TARGET_PLATFORM_UNMATCH`. Contexts now go round the cores the chip has. The ROS `streams.launch.py` and `npu_core:=3`, and `npu_bench`'s defaults, are fixed the same way, and choosing a core the chip lacks now says how many it has. 1080p H.264 → YOLOv8n runs at 77.9 fps with the default three workers (59.1 with two).
- **RK3576: RGA ran on one of its two cores and refused work the hardware can do.** An RK3576 has two RGA2 cores, no RGA3, and an IOMMU for both. Every job was pinned to the first core, and on a board with more than 4 GB of memory the hardware fill, GRAY8 and scale ratios beyond 8x were refused on ordinary buffers, by the RK3588's limits. Both cores are now used (their output is the same to the byte): four threads scaling 1080p NV12 to 640x360 go from about 600 to about 1160 a second, and those operations run on the hardware. Nothing changes on an RK3588. See section 3 of `docs/RGA.md`.
- **RGA: GRAY8 converted to RGB or YUV came out in the wrong colours.** RGA2 takes a GRAY8 source's luma for its chroma as well: a grey of 64 became RGB (0, 133, 0), with success reported. On an RK3588 it happened with both buffers below 4 GB: ones from `system-dma32`, or any buffer on a board with at most 4 GB of memory. The CPU now does these conversions, and asking for `rga` explicitly is an error. GRAY8 to GRAY8 and RGB or NV12 to GRAY8 are not affected.

## [0.11.0] - 2026-12-21

### Added
- **Document recognition: PaddleOCR-VL-1.8, its vision encoder and decoder both on the NPU.** The 0.9B recognizer of PaddleOCR's document parser reads one element of a page at a time (a block of text, a table, a formula, a chart, a seal), the task as the prompt (`OCR:`, `Table Recognition:` and the others in `rcdl.llm.ocr.PROMPTS`). `rcdl.llm.convert` takes its checkpoint: its ERNIE-4.5-0.3B decoder runs on the dense models' engine, which gains three switches (a vocabulary head of its own, attention without query and key norms, contiguous sections of the 3-D RoPE); every other model's results and conversion come out bit for bit the same. The vision encoder (SigLIP-400M and its projector) is made with `python -m rcdl.llm.vision export-pocr` (torch only), the NPU compiler (fp16, `--ksplit-linear 2048`) and `attach`. Images are resized as the model's own processor resizes them (PaddleOCR's smart_resize and Pillow's bicubic: with the same Pillow, the pixel values are HF's to the bit), to at most 200,704 pixels by default. `rcdl.llm.ocr.otsl_to_html` turns a table's OTSL into HTML. On 145 elements cut from OmniDocBench pages and 76 more tables, against HF's float32 model at the same pixel budget: `w8` reads text at an NED of 0.0524 (float32: 0.0536), formulas at 0.1758 (0.1784) and tables at a TEDS of 0.9750 (0.9769), its replies identical to float32's for 96.3% of the text, 95.0% of the formulas and 86.1% of the tables. On an RK3588S at pinned clocks the vision encoder takes 2.0 s an image (llama.cpp on the CPU: 23 to 44 s), the first token of a reply comes after 2.2 to 2.3 s, and `w8` generates 49 to 54 tokens a second. A converted `w8` model with its 1,024-patch encoder is on Hugging Face, in `ruisv/rcdl-paddleocr-vl` (1.40 GB). See "Document recognition" in `docs/LLM.md`.
- **Document recognition: whole pages.** `rcdl.llm.ocr.DocParser(model, layout).parse(page)` finds a page's elements with PP-DocLayout_plus-L (`ruisv/rcdl-pp-doc`), reads each with PaddleOCR-VL in reading order and joins them as Markdown (titles, paragraphs, formulas between `$$`, tables as HTML); every element's class, score, box and text come back too. The reading order is a recursive XY cut: columns of text before bands, two columns with gaps that happen to line up still read column by column, a grid of pictures and captions row by row, old Chinese books in vertical writing right to left, page by page. Headers, footers and page numbers stay out of the Markdown, and charts and seals are not read by default (as in PaddleOCR-VL's own pipeline). The parts are pure functions (`filter_layout`, `xy_cut`, `reading_order`, `to_markdown`) with tests that need nothing but numpy. On 50 pages of OmniDocBench v1.6, five from each of its ten sources, scored with its own end-to-end evaluation: text edit distance 0.071, formulas 0.053, tables TEDS 0.864, reading order 0.191. On an RK3588S a page held 16 elements on average and took 60 s. See "Whole pages" in `docs/LLM.md`.
- **NPU compiler: `--ksplit-linear K`.** In fp16, a linear layer over more than K input channels runs as slices of K / 2 inputs or fewer, each adding the one before in its EW stage. Whole, such a layer's weights pass through the convolution buffer again for every narrow band of tokens it has room for: SigLIP's MLP (4,304 → 1,152) over 1,024 tokens goes from 51.5 ms to 7.6 ms, PaddleOCR-VL's vision encoder from 3.2 s to 2.0 s. The partial sums are rounded to fp16 between slices, so the results change slightly (that layer's relative error 2.1e-4 → 3.6e-4); without the option the compiler's output is the same to the byte. A layer with an activation after it gets the activation as a depthwise convolution of its own.
- **Language model server: sampling defaults on the server.** `rcdl.llm.serve` takes `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty` and `--repetition-penalty`: a request that does not set these fields gets them, and a request's own values come first; without them it is greedy with no penalties, as before. They are for clients that cannot send sampling parameters (some agent frameworks): a long greedy reply can fall into repeating itself, and Qwen's suggested settings all carry a `presence_penalty`, which costs tool calls, though (the 2B on BFCL v3: 75.0% → 71.8%; see `docs/LLM.md`). Suggested in [#5](https://github.com/ruisv/rcdl/issues/5).
- **Language models: OpenAI's `developer` role.** Clients written for OpenAI's newer models send it in place of `system`. The server used to answer 400 (`each message needs a role of system, user, assistant or tool`); a developer message is now the system message, in Python's `chat` and the rest too, and like a system message it comes first for Qwen3.5. Reported in [#5](https://github.com/ruisv/rcdl/issues/5).

### Changed
- **`.rnpu` models take less memory once loaded, and less while they load.** The loader used to read the whole file into memory and parse it into a tree, and kept the tree (every weight in it) for as long as the model lived; a format-4 file had each large blob copied once more while it was parsed, and the indices of run-time weights read straight from the NPU took 8 bytes a weight. The file is now mapped, the weights go from the mapping into the NPU's buffers, the CPU's constants get a copy of their own, the tree goes once the model has loaded and the memory goes back to the system, and the run-time weights' indices are kept as runs. Every `.rnpu` model gains about its file's size. PaddleOCR-VL's vision encoder (0.92 GB): after loading and one image, the process holds 1.44 GB instead of 2.94 GB, and the load is about 1 s faster. The results are the same to the bit.
- **Language models: prompts 1.5 to 2 times faster on Qwen3.5-2B, LFM3 and d1.** Their `mlp.down` has many inputs (6144 on the 2B, 7680 on LFM3 and d1), and beside one group of its weights the NPU's convolution buffer had a single bank left for the inputs: a block of 64 tokens went through in a dozen and more column bands (13 on the 2B, 16 on LFM3 and d1), each reading the layer's weights again. In `w8` models the layer is now split along its inputs into slices of at most 2048, one band each, and the slices' float32 sums are added on the CPU: the results are the same to the bit. On an RK3588S at pinned clocks, the 2B's 4,096- and 16,384-token prompts take 11.7 s and 54.0 s (19.2 s and 83.7 s before), LFM3-1.7B's 512- and 8,192-token prompts 1.4 s and 26.7 s (2.7 s and 50.3 s), d1 decides twice as fast, and the 0.8B's prompts are 1–3% faster. Generating takes about 1% longer a token (a few more NPU tasks a layer). `fp16` layers are not split: their partial sums could only be written in fp16, which would change the results. From [#7](https://github.com/ruisv/rcdl/pull/7) (thanks to crouchggj).

### Fixed
- **Language model server: a chat request without `messages`, or with something other than an array of message objects there, dropped the connection.** It is now a 400.

## [0.10.1] - 2026-12-18

### Added
- **Qwen3.5-2B ready to download (text).** `ruisv/rcdl-qwen3.5` has a `qwen3.5-2b-w8/` (W8, with MTP speculative decoding and its draft vocabulary, 1.96 GB), and `scripts/fetch_models.sh qwen3.5-2b-w8` fetches and checks it; 0.10.0 loads it already. It calls tools better than the 0.8B and knows more: 75.0% of BFCL v3's 1240 questions (the 0.8B 63.8%); 71 right calls of 100 when the questions share one list of 14,858 tokens of tools, as an agent's requests do (the 0.8B 63); MMLU / C-Eval 57.6% / 61.0% (the 0.8B 43.2% / 51.4%). W8's perplexity is 0.31% above float32's. On an RK3588S at pinned clocks: 20.4 tokens/s with speculative decoding, 233 tokens/s for a 512-token prompt. Its context is as cheap as the 0.8B's (14 KiB of keys and values a token): 32,768 tokens fed at once take about 3.6 minutes, and later requests with the same system prompt and tools feed only what is new. Its vision encoder (24 layers) compiled in float16 has a cosine of only 0.994 to 0.9995 with float32's and is not included: for images, use the 0.8B. See "Which model" in `docs/LLM.md`.

### Fixed
- **Language models: prompts of some lengths came out wrong without speculative decoding.** With two blocks in flight (the default), the odd blocks run on a second thread. When the last block had two rows and the model had no two-row pass (speculative decoding off, or a model without an MTP layer: LFM3 and d1), that block took NPU buffers the first thread was still using, and prompts of 66, 194, 322 ... tokens (an odd multiple of 64, plus 2) came out with logits off by 20 and more. It dates from 0.4.1. Qwen3.5 decodes speculatively by default and was not affected; LFM3-1.7B, LFM3-VL-2B and d1-2B were at those lengths, and so was `llm_run` without `--spec`. With the fix, LFM3-1.7B `w8` scores 52.4% / 44.0% on MMLU / C-Eval (0.10.0 gave 52.2% / 43.6%); the guide's MMLU / C-Eval figures for Qwen3.5-0.8B were measured with `llm_run` too: `w8` scores 43.2% / 51.4% (the guide gave 50.6% on C-Eval), `fp16` 43.2% / 51.8% (it gave 43.8% / 51.6%). Such a block now uses the second thread's own buffers; a new board test covers these lengths.
- **Language models: generating after a long context was slower than before 0.10.0.** The attention's inner function that scores a tile of 16 keys is called from three attention paths since 0.10.0 (global, sliding-window and d1's masked attention), and the compiler stopped inlining it: at 16K positions each generated token spent about 8% longer in attention (about 15.3 → 16.6 ms at pinned clocks), and generating after a 16K–32K context took 2–4% longer overall; short contexts were not affected. It is now always inlined: the speed is back, the results bit for bit the same.

## [0.10.0] - 2026-12-17

### Added
- **LiquidAI's LFM3 models (optional, LFM Open License v1.0).** `rcdl.llm.convert` takes LFM3-1.7B and LFM3-VL-2B checkpoints, to `fp16` or `w8` (int8, with Hadamard rotations). The engine gains short convolution layers, sliding-window attention (in a ring buffer, bit for bit what a full-length cache gives), per-head output gates, sandwich norms and per-layer RoPE; the chat format `lfm3` (thinking off by default, XML tool calls). On an RK3588S at pinned clocks, `w8`: 15.3 tokens/s generating and 187 tokens/s on a 512-token prompt (llama.cpp Q8_0 on the same board: 13.2 / 85); it keeps that speed over 10 minutes of generation, where llama.cpp heats the board and drops to 9.5. `w8`'s perplexity is 0.02% lower than float32's; MMLU / C-Eval 52.2% / 43.6% (float32: 52.6% / 44.6%). **The license is not Apache-2.0:** a company with annual revenue over US$10 million needs a license from Liquid AI for commercial use; the converter copies the `LICENSE` into the model directory and writes a `NOTICE.md` of what it changed (`--source` names the checkpoint). Ready-made `w8` models are on Hugging Face: `ruisv/rcdl-lfm3` (LFM3-1.7B, LFM3-VL-2B) and `ruisv/rcdl-d1`; `scripts/fetch_models.sh lfm3-1.7b-w8` fetches and checks one. See `docs/LLM.md`.
- **LFM3-VL's vision encoder on the NPU.** `python -m rcdl.llm.vision export-lfm3` (torch only) → the NPU compiler → `attach`. Its 3 x 3 convolutions work on the image's grid of patches, so the encoder runs on the NPU in float16 in nine pieces, the convolutions between them on the CPU over the grid (C++, `rcdl_py.llm_vision_conv`): one compiled encoder takes any aspect ratio. 0.38 s per image at 147,456 pixels (llama.cpp's on the CPU: about 2.3 s); its rows have a cosine of 0.9996 to 0.9998 with float32's, and given an image `fp16` writes the same 64 tokens as float32.
- **d1: decisions in one forward pass.** `rcdl.llm.d1.Decider(model).decide(state, questions, media)`: named questions about a state (text, JSON or pictures) — yes or no, one or several options, a level, a text, number or date read from the state, an estimate, boxes — answered with calibrated probabilities and values and no generated text, in the shapes of LiquidAI's `system_one`. The prompt is d1's own runner's, token for token; on our request set of 177 questions `fp16` gives float32's answer to every one. On an RK3588S at pinned clocks, `w8`: 1.3 s for a decision about a 180-token state with one question. New in the engine: `Model::encode` (a whole sequence through each layer in turn, d1's set mask on the global attention layers; two blocks in flight as for a prompt, the CPU working on one while the NPU runs the other, with the same results to the bit) and `Model::tokenLogits`; `rcdl.llm.convert` takes d1-2B.

### Changed
- **A faster first token in conversations with images.** Text and image rows go into the model as one prompt (`Model::feedMixed`, Python `LlmModel.feed_mixed`), not in separate runs that each take at least a whole block; every row's numbers are bit for bit those of the separate runs.

### Fixed
- **Language models: text failed with tokenizers 1.0.** The tokenizers package's 1.0 moved `encode`, `decode` and the vocabulary to a compiled tokenizer, and `rcdl.llm` failed with `'tokenizers.Tokenizer' object has no attribute 'encode'` (a new environment gets 1.0, with 0.9.0 too). It now takes the compiled tokenizer when there is one, so 0.x and 1.x both work. 1.0's encodings carry no character offsets, which d1 needs to read a value off the state: they are worked out from the tokens' bytes, the same as 0.x's on every token of our request set's prompts and of 2,000 texts of mixed scripts.
- **Vision language models: images wider than about 144:1 failed.** `smart_resize` (Hugging Face's algorithm) clamps the shorter side up to 32, which can push the area past `max_pixels`: 50×9000 became 32×5120, 640 patches, more than the encoder's 576, and the request failed with `past the encoder's 576 patches`. The longer side is now trimmed to fit (and the shorter one too when `max_pixels` is under 2048): 50×9000 becomes 32×4608, 144 tokens. Sizes that fit are resized exactly as Hugging Face resizes them (checked over about 4.1 million sizes). For an encoder of fewer than 256 patches, `vision.attach` no longer writes a `min_pixels` above `max_pixels`. Fix from [#4](https://github.com/ruisv/rcdl/pull/4) (thanks to crouchggj).
- **Vision language models: with more than 16 images in a request, or several requests with images queued under `--sequences`, images were lost before they reached the model**, and the request failed with `negative ids stand for images given in chat messages`. The model caches the last 16 images, and a prompt's images were taken from that cache only at prefill. `chat_ids` now returns ids that carry their images (`images`), and a generation takes them from there, also while it waits in a `Batcher` queue; the cache still holds 16 and only serves ids passed as a plain list (taken from it at `submit`). On the RK3588S with 0.8B W8, one request with 20 images, and 4 requests with 6 images each sent at once (`--sequences 2`), failed before and work now; the replies sent at once are the same as each sent alone. Under the server's threads, `Model`'s lazily made members (the tokenizer, the grammars' token table, the vision encoder) are made once. From [#4](https://github.com/ruisv/rcdl/pull/4).
- **LLM server: a request's error after a streamed reply had started** (such as the one above) wrote a second HTTP 400 response into the event stream, and the client got no `[DONE]`. It is now an `error` event in the stream, then `[DONE]`, as the engine's errors already were.
- **LLM server: images only as data: URLs.** An `image` part, or a path in an `image_url`, was opened by the server as a file of the machine it runs on; it is now a 400. A data: URL that holds no readable image is a 400 too (the connection used to drop).

## [0.9.0] - 2026-12-14

### Added
- **The language-model server: structured output and log probabilities.** `response_format` takes `json_object` and `json_schema`, and llama.cpp's `grammar` field takes a GBNF grammar: the reply is constrained token by token, sampled only from the tokens that keep it a possible match, so it always parses; with thinking on, the constraint starts after the thinking block. A JSON Schema may use `type`, `enum`, `const`, `properties` with `required`, `items`, `anyOf` / `oneOf` and `$ref`; properties come in the schema's order. The constraint costs 10–15% of the generation speed. `logprobs` / `top_logprobs` (on `/v1/completions`, `logprobs` 0–5) return each token's log probability, bytes and most likely alternatives in OpenAI's shape, from the model's own distribution (before temperature, penalties, bias and grammar). A request that asks for them is decoded one token a step, without the speculative step (26 against 43 tokens/s). Python: `grammar=` and `logprobs=` on `generate_ids` / `chat` (the results in `last_logprobs`), `rcdl.llm.json_grammar(schema)` and `json_object_grammar()`. The grammar engine is ported from bllm (GBNF as llama.cpp has it, including tokens that hold half a UTF-8 character).
- **ffmpeg-rcdl: an `rcdl` backend for `dnn_classify`.** After a `dnn_detect`, it classifies the boxes found (only those labelled `target`, such as `target=person`, when set): RGA crops each box straight from the decoded frame into the classifier's input, stretched to its size, the NPU runs it, and the best class is added to the box (`labels=`, `confidence=`). The model has one image input and one score vector out (logits or probabilities, judged on the first box). A box RGA cannot take, such as one below its smallest size, is cropped and scaled by the CPU. A box touching the frame's edge is clipped to the frame, where FFmpeg's OpenVINO backend skips the whole frame. Board tests: the bus and person boxes get classes and the other boxes do not; wherever a box's class does not depend on how it is resampled, it is the class the same model gives the same pixels on RCDL's side.

- **Speech recognition: a 6 s window for short utterances.** Paraformer ran on a fixed 24 s window, so a one-second command cost what 24 s did. `paraformer_*_t100_fp16_rk3588` (`.rknn` and `.rnpu`) is the same model built for a 6 s window (100 frames, 40 tokens). `ParaformerAsr.from_files` adds it when its files are beside the 24 s stages (`windows=False` leaves it out); each utterance runs on the smallest window it fits, and one that fires all of the short window's tokens runs again on the long one. C++: `ParaformerAsr::addWindow`, `windows()`, `lastWindow()`. On RK3588S a 3 s utterance went from 605–656 to 153–178 ms on librknnrt and from 401–436 to 109–136 ms on the open runtime, with the reference clips' transcripts unchanged (each equal to FunASR's). In the voice assistant with a language model, the time from the end of a request to the first audio of the reply went from 1.84 s to 1.23 s (librknnrt) and 1.02 s (open runtime), at default clocks. `scripts/fetch_models.sh` fetches the new files from Hugging Face; the export and conversion are in `model_zoo/speech/` (`export_paraformer.py` and `check_paraformer.py` gained `--frames` and `--tokens`).
- **ROS 2: the detector node takes several frames at once (`contexts`).** The `detector` has a new parameter, `contexts` (default 1, `decoder:=yolo`): inside, the node runs the library's `AsyncDetectionPipeline`; the callback only letterboxes a frame into a free NPU context and lets go of it, inference and decoding overlap over the contexts, and the results still go out in the frames' order. Measured: one 1080p stream peaks at 151.2 frames a second instead of 52.5 (RK3588S, `contexts:=3`); four streams (RK3588, `contexts:=2`) at 176.8 instead of 152.8, more than the library's own asynchronous pipeline (170.3). `benchmark.py` gained `--contexts`.

- **The language-model server: several requests generating together.** `rcdl.llm.serve --sequences N` (2–4): a new request's prompt is read on its own, then each step takes one token of each request through the model at once (the new `decode_batch`: the weights read once); a request alone still uses the speculative step. On RK3588S at default clocks with 0.8B W8: four together make 76 tokens/s in all, one alone 28 without speculation and 36 with it; four chat requests sent at once 57 tokens/s in all, against 24 one at a time. Each request gets the reply it gets alone (greedy: the same tokens; a batched step's logits are each sequence's alone, to the bit), and a single request is as fast as before. C++: `LoadOptions::sequences`, `Model::use`, `decodeBatch`, `llm::logprobs`; Python: `load(sequences=)`, `Model.use`, `rcdl.llm.batch.Batcher`, `LlmModel.decode_batch`, `LlmSampler.pick(logits)`. Each sequence more costs a context's memory (about 180 MB at 8192).

### Changed
- `EnginePool` (and `AsyncDetectionPipeline`, which uses it), when not pinning, gives the contexts it duplicates from an existing Engine that Engine's core (it was always `NpuCore::Auto`), as the path constructor keeps `base.core`.

### Fixed
- **RGA writing host memory now and then left a few dozen stale bytes at the start or end of the image.** A destination in ordinary memory (a numpy array, a buffer from `new` / `malloc`, a `cv::Mat`: an `ImageView` without a dma-buf fd) used to be written by RGA through its virtual address. Such a buffer shares its first and last cache lines with other data (malloc aligns to 16 bytes, a line is 64), and if another thread wrote that data while RGA was working, the driver's cache maintenance after the job wrote the CPU's old copy of the line back over RGA's result. Nothing reported an error; a small patch of old pixels appeared at the start or end of an image once in a while. With a second thread writing the neighbouring bytes, letterbox, resize, cvtColor, cropResize and copy came out wrong on every job (on both boards). RGA now writes only dma-bufs and the CPU copies the pixels into the host buffer, leaving each row's padding alone; every job now matches what the same op writes into a dma-buf, byte for byte. It is also faster, since the driver no longer imports the user pages on every call: letterboxing 1280×720 NV12 into 640×640 NV12 went from 2.26 to 1.73 ms (RK3588S) and 1.91 to 1.44 ms (RK3588). New check program: `rga_host_dst`.
- **On an older RGA kernel driver, a failed or timed-out job could end in a kernel warning (`__mmdrop`) or a hang.** A job that carries a host buffer's virtual address makes the driver hold a reference to the process's `mm_struct`; drivers before 1.3.7 drop it twice after a synchronous job fails or times out, which can free the page tables of a process that is still running. The entry above took the address out of destinations, and now sources carry none either: a source in host memory is copied into a dma-buf first (for `cropResize`, only the rectangle that is read). No RGA job carries a user address any more, so the library cannot trigger this on any driver version. Reported in [#3](https://github.com/ruisv/rcdl/pull/3) (thanks to mrtian2016). Updating the driver to 1.3.7 or later is still worth doing (`sudo cat /sys/kernel/debug/rkrga/driver_version` shows yours), since the bug affects every program on the board that uses RGA. Host sources are faster for it too: letterboxing 1080p NV12 into 640×640 RGB went from 3.10 to 2.56 ms (RK3588S) and 3.10 to 2.55 ms (RK3588), a crop of a 1080p frame into 224×224 from 1.25 to 0.55 ms and 1.20 to 0.49 ms, and with seven threads working on 1080p host frames the throughput is 2.4 and 2.9 times what it was. The pixels are unchanged. Each thread keeps one more staging buffer, for sources (up to 16 MB). New check program: `rga_host_src`.
- **With a new dma-buf for every job, now and then a few 64 KB blocks came back unwritten or misread, RGA's output having gone into freed memory.** The cause is in Rockchip's IOMMU kernel driver. When a buffer is freed, the driver drops the address translations the IOMMU caches for it only if the IOMMU's usage count is above zero. That count goes to zero as soon as an RGA job ends, while the power-down, which clears the cache, is done by a kernel worker a little later: usually within 20 µs, but after milliseconds when its CPU is busy with disk interrupts. A buffer freed in between leaves its old translations behind, and a next job that starts before the power-down uses them, reaching physical pages the kernel has already taken back. Nothing reports an error. With a new destination for every job it happened 1 to 10 times in 10,000 (on both boards), and never with buffers that are reused. The library now frees a dma-buf only while no RGA job of the process runs and the IOMMUs are powered down (`DmaBuf`, `Image`, an `Engine`'s input buffers, the decoders' pictures); since then 880,000 jobs on the two boards went without an error, including several threads, two processes and a busy disk. A program that allocates a buffer for every job loses up to 5% of its throughput on one thread and 12% on four; one that reuses its buffers pays nothing. Other programs on the board that use RGA are not covered by this fix; `docs/RGA.md` §7.2 says what to do about them. New check program: `rga_fresh_dst`.
- **`VideoEncoder` now and then reported a full input queue as an error** (`encode_put_frame failed: MPP_NOK (-1)`). MPP's encoder returns `MPP_NOK`, not the `BUFFER_FULL` its decoder uses, when an input timeout runs out with no free slot, or when in non-blocking mode its two-frame input queue does not drain within 10 ms. It is now back-pressure like `BUFFER_FULL`: `feed()` returns false, and the caller takes the packets out and feeds again.

### Documentation
- **The wake-word encoder's output on librknnrt changes with memory load**, now in the wake-word section of `docs/API.md`. With fixed inputs and another process streaming through memory, 18 of 20 runs differed from the first, and the lowest per-frame cosine on the test clip fell from 0.997 to 0.960 (RK3588, librknnrt 2.3.2). Under the same load the open runtime (`.rnpu`) gives the same output every run, and so do the other 46 `.rknn` builds in the registry on librknnrt. When voice runs on the same board as a language model, run the wake word on the open runtime. Its board test uses a wider bound on librknnrt.

## [0.8.0] - 2026-12-11

### Added
- **Containers and network streams: `MediaReader` / `MediaWriter`.** FFmpeg's libavformat demuxes and speaks the network protocols (MP4, MKV, MPEG-TS, MOV, FLV, WebM; RTSP, RTMP, HLS, SRT, HTTP, UDP, TCP); the board's VPU decodes the video, and the frames are the same dma-buf `VideoFrame`s that RGA takes straight into the NPU. No pixel passes through FFmpeg. A live source is read with low latency (RTSP over TCP; the first key frame read while probing is kept, so the first frame comes about 20 ms after opening) and is opened again when it drops (`reconnect`, `reconnects`, `last_error`); `stop()` from another thread ends a waiting read, and C++'s `MediaReaderConfig::interrupt` an open in progress too. `read_packet()` gives the compressed access units (Annex-B, parameter sets in front of key frames) to remux or forward; `MediaWriter` writes `VideoEncoder`'s packets, or read ones, into any container or onto the network; when the source's time goes back (a file looping, a live source reconnected and counting from zero again) it writes on from the last frame, and the recording's timeline does not collapse. Python's `decode_video` takes container files and URLs too. A URL's user and password, the values of its query (an SRT passphrase, a token) and an RTMP stream key appear neither in `info` nor in error messages. FFmpeg is linked privately and no RCDL header carries its types; without libavformat the classes exist and throw when constructed (`media_io_available()`). Board tests: every frame from MP4, MKV and MPEG-TS byte-identical to the elementary stream's; a dropped live stream got back; encoded video written to three containers and read back; remuxing without decoding; a real RTSP camera (2560×1440 H.264 and 640×360 H.265).
- **Frames carry what their stream signals of their colours.** `ImageView` gains `yuv_range` and `yuv_matrix`: a decoded frame's come from the H.264 / H.265 VUI, and from the container where the stream says nothing (`VideoFrame.yuv_range`, `.yuv_matrix`; `VideoDecConfig::yuv` may give them), a JPEG's and an MJPEG frame's are full-range BT.601, a V4L2 camera's are its driver's quantization and Y'CbCr encoding. Preprocessing converts by the frame's own by default (`YuvRange::kAuto`, `YuvMatrix::kAuto`; in Python `studio_range=None`, `matrix="auto"`); an image that says nothing is still studio-swing BT.601. In Python the tasks' entry points for numpy images (`process`, `classify`, `embed` ...) take `studio_range=` and `matrix=` too, to say what a copy in host memory is; `process_frame` takes the frame's own. `VideoEncoder` writes its input's range and matrix into the stream's VUI (`VideoEncConfig::yuv`; `studio_range=`, `matrix=` in Python), so a full-range camera's picture encoded again reads back full range; the `stream_detect` example and the ROS `video_encoder` node write the frames' own.
- **ffmpeg-rcdl: the board's hardware in FFmpeg.** `ffmpeg/`: patches and sources for FFmpeg 9.1, and the conda package `ffmpeg-rcdl` (the programs `ffmpeg-rcdl` and `ffprobe-rcdl`, FFmpeg's libraries linked in statically, so they live beside any other FFmpeg); `ffmpeg/build.sh` builds them on the board as well. It enables FFmpeg's own rkmpp decoders and encoders (DRM_PRIME frames: dma-bufs) and adds three things: an `rcdl` backend for `dnn_detect` (a detection model on the NPU; the frame goes into the model's input by RGA, the result becomes the frame's detection side data), `drawbox_rcdl` (boxes drawn on DRM_PRIME frames) and `scale_rcdl` (RGA scaling and colour conversion). One command: a camera's RTSP stream in, hardware decode, detection on the NPU, boxes, hardware encode, MP4 out, and the frames never leave the hardware's buffers. Board tests: the detections are RCDL's `DetectionPipeline`'s, frame by frame (from hardware-decoded DRM_PRIME frames and from software-decoded ones); every one of 30 frames comes out with its boxes; `scale_rcdl`'s output is RCDL's RGA conversion to the bit; a camera's main stream (2560×1440) runs through the whole chain in real time. The programs are LGPL v3 (FFmpeg's rkmpp needs version3).
- **ROS 2: `video_source` takes container files and network streams** (`path:=rtsp://...`, `.mp4` ...): a live stream is published frame by frame as it arrives, reconnected when it drops, and retried until the camera answers, and a deactivation does not wait for an open in progress to time out; `fps` defaults to -1, the file's own rate. A frame's colour signal crosses processes in `rcdl_msgs/FrameRef` (new fields `yuv_range`, `yuv_matrix`), and the `camera` node gives what its driver says.

### Changed
- **The YUV defaults of preprocessing are now "what the image says"** (they were studio swing, BT.601, always). Many cameras, and Rockchip's own sample streams, are full range, and were expanded a second time, clipping the blacks and the whites; now they are converted as their streams say. Calls that pass a `YuvRange` / `studio_range` are unchanged.
- **CPU preprocessing is faster, bit-identical.** A YUV → RGB downscale converts only the source pixels the output blends, not the whole frame first; rounding is one FCVTAS instruction (it was a call to libm's `lround`, three per pixel); rows go to the cores in small chunks as they come free (the RK3588's little cores run at about half the speed of its big ones, and equal shares kept the big ones waiting). A 2560×1440 frame letterboxed to 640×640 went from 24–36 ms to 4–6 ms (RK3588S, schedutil). Full-range BT.709 (what IP cameras send) has no RGA mode and takes this path: YOLO11n on a camera's main stream went from 57 to 36 ms a frame.
- ROS 2: `rcdl_msgs/FrameRef` has two more fields, which changes the message's type hash: nodes of the new and older versions do not exchange frames.
- `rcdl/media/video_codec.h` no longer trips `-Wundef` in programs built without RCDL's compile definitions.

### Fixed
- **Detection: the boxes above a threshold changed with the threshold.** A quantized model often gives neighbouring anchors exactly equal scores; which of them NMS kept depended on the sort, and the sort on what else had passed the threshold: one frame at thresholds 0.1 and 0.25 gave different boxes above 0.25 on about one frame in ten (16 of the people sample's 150). Ties now go by the model's anchor order, and what is above a threshold no longer depends on it (detection and oriented boxes).

## [0.7.0] - 2026-12-10

### Added
- **ROS 2: every node is a managed (lifecycle) node.** The C++ and the Python nodes implement configure / activate / deactivate / cleanup / shutdown: configure reads the parameters and loads the model (or opens the camera, the file), activate starts taking frames, deactivate stops, cleanup lets go of the model and the device. With `autostart:=true` (the default) a node moves itself to active as it starts, as before; with `autostart:=false` it waits for a lifecycle manager or `ros2 lifecycle set`. `vision.launch.py` takes `autostart` too.
- **ROS 2: more task nodes.** `semantic_segmenter` (a class per pixel, mono8), `obb_detector` (rotated boxes, the angle in `bbox.center.theta`), `face_detector` (RetinaFace's boxes and five landmarks; with an identity model and a directory of photos, people's names), `text_reader` (PP-OCR: detect, cut out and turn upright, optionally turn over, read; a new message `rcdl_msgs/TextLineArray`), `stereo_matcher` (disparity from a stereo pair, depth with a focal length and a baseline); `detector` and `segmenter` take `decoder:=detr` (RF-DETR, RF-DETR-Seg). The board tests compare every frame with the library's own results: all the same.
- **ROS 2: JPEG transport.** `video_encoder codec:=jpeg` publishes JPEG images on the standard `image/compressed` topic (rviz, rqt_image_view and Foxglove show it as it is); `video_decoder` takes that topic too, and gives dma-buf frames again.
- **ROS 2: several streams.** `streams.launch.py`: N videos, each decoded and detected on (a process a stream, the detectors spread over the NPU's three cores); `benchmark.py --streams N` measures it. Four 1080p streams with YOLO11n on an RK3588 board: 155.8 frames a second together, as the same kind of pipeline without ROS does (a decoder and a `DetectionPipeline` per stream: 159.3); the library's `AsyncVideoDetectionPipeline` does 169.3.
- **ROS 2: the benchmarks updated** (`docs/ROS2.md`): the new graphs (semantic segmentation, oriented boxes, faces, RF-DETR), several streams, a graph split into processes (as fast as in one: 54.5 against 54.7 frames a second); the search for the peak halves its step twice once it overshoots. A 30-minute stress run, too: with subscribers that hold every frame or crash started and killed over and over beside it, the publisher kept 30 frames a second, its memory and descriptors unchanged.
- **ROS 2: `stereo.launch.py` for a stereo pair; an `npu_core` parameter on every model node.**
- **ROS 2 Lyrical.** The three packages build and pass their tests on RoboStack's ROS 2 Lyrical; conda packages `ros-lyrical-rcdl-*` are published beside Jazzy's.
- **A ROS 2 from apt.** The guide now says how to build RCDL and the three packages from source against Ubuntu 24.04's Jazzy from packages.ros.org, with the system's compiler and libraries throughout; the board tests pass there.

### Fixed
- **Video decoder: MJPEG decoded not a single frame.** `VideoDecoder`'s MJPEG mode handed the byte stream to MPP's stream parser, and MPP decodes JPEG only one whole image a packet with the output buffer given in advance, so nothing ever came out (`video_source` with an `.mjpeg` file and `decode_video` too, though the docs listed MJPEG). An MJPEG byte stream is now cut into whole images by the JPEG segment structure (an EXIF thumbnail's markers are not taken for the image's), and each goes through `JpegDecoder`; a frame's pts is the one fed with its image's first byte. `JpegDecoder::decode` has an overload with a pts. Python's `decode_video` knows the `.mjpeg` / `.mjpg` extensions.
- **ROS 2: a node remapped onto another node's plain image topic got no images.** With `transport:=auto` a node looked for plain-image publishers under the topic's name before remapping, so after a remap (`-r image:=/cam/image_raw`) it found none and never subscribed. It looks under the remapped name now.
- **ROS 2: a component container could fail to load further components once frames flowed.** In `component_container_mt`, with a model node at full load, its frame subscription stays ready but cannot be taken, the multi-threaded executor spins, and the container's load service goes unserved (measured: the second of four streams never loaded). The launch files now use isolated containers (see Changed) and load the frame source last; `streams.launch.py` gives every stream its own container.

### Changed
- **ROS 2: the launch files use isolated containers** (each node an executor and a thread of its own: Jazzy's `component_container_isolated`, Lyrical's `component_container --isolated`). In a multi-threaded container the executor spins on a frame that is ready while its model node is still busy: a detection graph measured 39 frames a second there, 54 isolated (RK3588S board). `RCDL_ROS_CONTAINER=single|multi` picks another kind.
- ROS 2: when ROS shuts down (Ctrl-C) a node takes its lifecycle to `finalized`; Lyrical no longer warns "LifecycleNode is not shut down" as each node exits.
- ROS 2: `rcdl_transport`'s `FramePublisher` and `FrameSubscriber` take any node (`rclcpp::node_interfaces::NodeInterfaces`: a plain node or a lifecycle node); the constructors taking `rclcpp::Node*` stay.
- ROS 2: the three packages' CMake links targets (`rclcpp::rclcpp`, `${msgs_TARGETS}`) instead of `ament_target_dependencies`, which Lyrical has dropped.
- ROS 2: `audio_capture.py` takes `wait_for`: nodes to be active before a recording plays (`voice.launch.py` waits for the chat node's model to load; otherwise the recording's first request could go unanswered).
- ROS 2: `benchmark.py` has graphs for semantic segmentation, oriented boxes, faces and RF-DETR.
- ROS 2: `vision.launch.py` takes `task:=semantic`, `obb`, `face` and `text`; `overlay` draws a rotated box as the upright rectangle around it.
- `rcdl/rcdl.h` includes every task's header (DETR, stereo, RTMO, box-and-score detection, Kokoro, audio tagging, speaker and video tracking were missing).

## [0.6.0] - 2026-12-10

### Added
- **ROS 2: segmentation, pose, depth, tracking and classification nodes.** `segmenter`, `pose_estimator`, `depth_estimator`, `tracker`, `classifier` (C++ components). Frames go from their dma-buf through RGA straight into the NPU's input; results are standard messages (`vision_msgs` detections and classifications, `sensor_msgs/Image` masks and depth), poses a new `rcdl_msgs/PoseDetectionArray`. Board tests compare every frame with the library's Python API: the same boxes, joints, tracks, classes and mask pixels, a bit-identical depth map. The segmenter assembles masks only while somebody subscribes to them, and gives boxes alone otherwise.
- **ROS 2: a V4L2 camera node, `camera`.** The camera's capture buffers are exported as dma-bufs (`VIDIOC_EXPBUF`) and published as the frames themselves: nothing is copied for NV12, NV21, BGR, RGB and grey; MJPEG is decoded by the hardware JPEG decoder into a dma-buf; YUYV is converted to NV12 by the CPU. A frame's stamp is the driver's capture time. Tested with the kernel's virtual test camera (vivid) in every format but MJPEG, with the same picture in each.
- **ROS 2: speech and language model nodes** (Python): `audio_capture.py` (a microphone or a recording), `audio_player.py` (a loudspeaker or `.wav` files), `wake_word.py`, `speech_recognizer.py`, `speech_synthesizer.py`, `chat.py` (a sentence at a time on a topic, and a cancellable action `chat`); new message `rcdl_msgs/Audio` and action `rcdl_msgs/action/Chat`. `voice.launch.py` is a whole voice assistant: wake word → recognition → language model → synthesis a sentence at a time → playback, not listening while it speaks.
- **ROS 2: `vision.launch.py`** (any vision task behind a video file or a camera, with boxes drawn, one process per node if wanted) and **`benchmark.py`** (graphs measured the way ros2_benchmark does: a fixed input rate and the peak throughput, latency mean / median / p95 / max, CPU); the two boards' results are in `docs/ROS2.md`, "Benchmarks".
- **ROS 2: every inference node reports on `/diagnostics`** its frame rate, time a frame, latency from stamp to result, and the frames taken without a copy, as plain images, or lost.

### Fixed
- **Instance segmentation: `full_frame_masks=False` lost a row or two and a column or two at the edges.** A mask is cropped to its box on the model's canvas and then scaled back to the source, and the scaling still samples from inside the box for a pixel or two past it; the window was cut at the box's whole pixels and dropped those (hundreds of pixels a person in a 720p video). The window now covers what the scaling reaches, the same pixels as the full-frame mask.
- **Preprocessing: the CPU fallback when RGA refuses needed a CPU pointer.** An image given by its dma-buf descriptor alone (a decoded frame, a camera's buffer) in a shape RGA refuses (a 308 × 308 depth model input, for one) failed under `auto` with "src needs a CPU pointer". The CPU path now maps the dma-buf for the call (its cache synchronised). `process_frame` with Depth Anything 308 works in Python too.

- **ROS 2: `video_source` paused at every loop.** It closed its decoder at the end of the file and made a new one, and since 0.5.2 closing waits for the frames out to come back (up to a second): a 2-second stream played in a loop took a decode-and-detect graph from 46.8 frames a second to 36. H.264, H.265 and MJPEG now loop in the same decoder, fed from the start again.

### Changed
- ROS 2: `detector` takes a `model_input` parameter; `overlay` colours a tracked detection by its track's number.
- ROS 2: the model nodes run the thread that handles their frames on the fast cores (RK3588's four A76). The runtime keeps the NPU's part there, and the decoding on the CPU after it went where the scheduler put it: on a board with a desktop session the segmentation node took 40 to 44 ms a frame (72 on the slow cores alone), and a steady 40 now.

## [0.5.3] - 2026-12-09

### Added
- **NPU kernel driver module: from boot on.** `kernel/rknpu-rcdl/npu-install.sh install` installs the module for the running kernel and a systemd service that takes the NPU from the kernel's own driver before every ordinary service; `status`, `disable` / `enable`, `rearm` and `uninstall` manage it. The service never fails the boot; a take that did not finish (the kernel went down, the board hung and was power cycled) is not tried again at the next boot until `rearm`; on a kernel with rknpu as a module it waits for that driver to bind first (otherwise the NPU stays at 200 MHz and never powers down: measured). Several reboots on each of two boards, then the full test suite and the tests across system sleep with the NPU taken at boot. See "From boot on" in `docs/NPU_DRIVER.md`.
- **The open runtime as a machine's default: `/etc/rcdl/rcdl.conf`.** With `open_npu = 1` there, programs on the machine load the `.rnpu` beside an `.rknn` path without `RCDL_OPEN_NPU`; the variable, when set, decides. `RCDL_CONFIG` names another file.

### Changed
- **`docs/NPU_DRIVER.md`: system sleep measured on the second board.** The RK3588 board went through a real suspend to idle and a real suspend to RAM with the module loaded (only `pm_test` before); on both boards programs that keep their models loaded were run across the sleeps (both runtimes, one and two address spaces, the module and the board's own driver), their outputs unchanged to the bit. No code had to change.

## [0.5.2] - 2026-12-09

### Fixed
- **Video decoder: an MPP assertion when a stream is closed half way.** A `VideoDecoder` destroyed in the middle of a stream (a node shut down, a file abandoned) still has pictures decoded and not fetched, and one perhaps being decoded; MPP's slot bookkeeping then asserted (`mpp_buf_slot: Assertion ...`), and sometimes the process aborted. The decoder now takes and releases the pictures it has ready, then waits for the decoder's threads to drop the rest, before it is destroyed. Met in the package validation of 0.5.1, in the ROS graph test (now and then, at shutdown).
- **ROS 2: two exceptions at node shutdown.** The timer of `FrameSubscriber` asked the graph for the topic's publishers after the node was shut down, and the `rcl node's context is invalid` exception aborted the process; the last flush of `video_encoder` could throw too once the node could no longer publish. Both now end quietly.
- **ROS 2: `video_source` waits for its frames before it closes the decoder.** The decoder is no longer destroyed while subscribers hold frames from it: the source waits for them to come back (up to 1 s after a stream played to its end, 0.3 s at shutdown), and what still is not back the publisher lets go of.

### Added
- **`rcdl_transport::FramePublisher::forget()`**: lets go of every frame the publisher keeps for its subscribers, for a source about to take its frames' buffers back (a decoder it is closing).

### Changed
- The ROS board tests discover on the local machine only (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`), so another machine on the network running the same graph no longer disturbs them; they interrupt the launcher once at shutdown, and check that no node crashed or asserted.

## [0.5.1] - 2026-12-09

### Added
- **The NPU kernel driver module makes address spaces of its own.** The NPU addresses 4 GB at a
  time and the driver switches address spaces between jobs. The vendor's code makes a new one with
  two kernel functions that are not exported to modules, so this module could not (in 0.5.0,
  `LoadOptions::address_space_split` worked with the board's own driver only). It now makes an
  unmanaged IOMMU domain with an IOVA allocator of its own, and maps that domain's objects through
  the driver's own allocation path. A model split over two address spaces gives, on both boards,
  the bits it gives in one and under the vendor driver, at the same speed; a switch no longer
  writes a log line.
- **`docs/NPU_DRIVER.md` completed**: changes 11 to 18, limitations, troubleshooting and what was
  validated.

### Fixed
- **The NPU kernel driver module: a kernel crash around system sleep.** The system's sleep turns
  the NPU's power domains off and on by itself, and the module did not lower the clock first as it
  does before a power-down: the kernel failed while the domains came back (the board did not wake,
  or rebooted). The suspend now lowers the clock, and the resume sets the read margin and the clock
  again. Measured on the RK3588S board: three suspends to idle and two to RAM with the module
  loaded, the NPU's results unchanged after each.
- **The NPU kernel driver module: the rest of the review.** An imported dma-buf goes to address
  space 0 in the kernel (it was mapped wherever the last job left the NPU); the timeout counts from
  when the NPU got the job and reads the running job under its lock, and a blocking job found timed
  out is no longer cleaned up twice; the module refuses to take the NPU while a program has the
  kernel driver's device node open; the hold over a hand-over keeps the NPU's supplies on with the
  domains; when the hold cannot be taken at unload the NPU is not given back (it stays without a
  driver until a reboot); with no working clock rate known at load the NPU is not powered down;
  the probe's error path powers off without the wait for the IOMMU that could only time out, and
  gives the IOMMU group's reference back; unloading no longer detaches domains the device is not
  in (a kernel warning).

## [0.5.0] - 2026-12-08

### Added
- **ROS 2 support: three packages in `ros/`** (Jazzy; the guide is `docs/ROS2.md`). The hardware
  video decoder and encoder (MPP), RGA and the NPU as standard ROS 2 nodes, with frames that are
  not copied between them: a frame stays in the dma-buf the decoder wrote, and nodes in one
  process and **in different processes on one board** are handed that same buffer.
  - **`rcdl_transport`**: `FramePublisher` / `FrameSubscriber` / `FramePool` (C++). A small
    `rcdl_msgs/FrameRef` goes out on `<topic>/rcdl`; the buffer itself reaches a subscriber in the
    same process as the frame object, and one in another process as the dma-buf's file descriptor
    over a Unix socket of the publisher's (`SCM_RIGHTS`), given back when the subscriber lets go.
    The plain `sensor_msgs/Image` topic is there as well (pixels copied only while somebody
    subscribes), and a subscriber falls back to it when no RCDL publisher on its board offers the
    frames: rviz, rosbag and any camera driver work unchanged.
  - **`rcdl_ros`**'s nodes, all components: `video_source` (a stream file through the hardware
    decoder), `video_decoder` (a compressed video topic), `video_encoder` (to
    `sensor_msgs/CompressedImage` and a file), `detector` (NPU detection as
    `vision_msgs/Detection2DArray`, the library's own results on every frame), `image_converter`
    (RGA resize and colour conversion), `overlay` (detection boxes drawn); `detect.launch.py`
    (decode, detect, overlay, encode, in one process or one per node); the tool `frame_bench`;
    in Python, `rcdl_ros.frames.FrameSubscriber` (frames as numpy arrays in an rclpy node,
    without a copy) and the example node `frame_info.py`.
  - Measured (RK3588S, default governors): a frame's hop between two processes takes 0.8 ms at
    640 x 640, 1080p and 4K alike, and 0.2 ms of the publisher's CPU; a standard
    `sensor_msgs/Image` over Fast DDS takes 22 / 24 / 101 ms and 7.7 ms (1080p). H.264 1080p
    decoded with YOLO11n on every frame: 55 frames/s with the nodes in one process, 54 with one
    process each, 51.5 for the library's own pipeline without ROS.
  - conda packages: `ros-jazzy-rcdl-msgs`, `ros-jazzy-rcdl-transport`, `ros-jazzy-rcdl-ros` and
    the collection `ros-jazzy-rcdl`, beside RoboStack's ROS 2 in one environment. `librcdl` and
    `rcdl` do not depend on ROS: without ROS, installing is what it was.
- **Language models: several boards.** Three ways to use them, described with their numbers in
  the "Several boards" section of `docs/LLM.md` (measured on an RK3588S and an RK3588 on gigabit
  Ethernet, Qwen3.5-0.8B `w8`, pinned clocks).
  - **`python -m rcdl.llm.router`: one address in front of several boards** (the standard library
    only). Every board runs `rcdl.llm.serve`; the router offers the same OpenAI-compatible
    endpoints. A conversation's next turn goes to the board that answered its last one (which
    holds its context), a new conversation to the board with the fewest requests in flight, a
    board that cannot be reached is left out for a while and its requests go to the others, and
    `/health` reports every board. Two boards answer two conversations at once at 65.3 tokens/s
    in all (one board: 32.9).
  - **`rcdl.llm.client`: a small client for an OpenAI-compatible server** (`stream_chat` /
    `chat`, the standard library only); `examples/voice_assistant.py --llm http://host:port` uses
    it to keep the language model on another board. With speech models running without pause on
    the same board, generation fell from 29.7 to 18.3 tokens/s; on two boards it keeps its speed.
  - **One model over two boards.** A front board runs the first layers (`python -m
    rcdl.llm.front MODEL_DIR`; in C++ `LoadOptions::front_layers` and `Model::serveFront()`;
    `llm_run MODEL_DIR front`); the other runs the rest, the head, sampling, the draft layer and
    the saved contexts (`load(..., front="host:port")`, `serve --front`, `LoadOptions::front`),
    and gets from the front board, over TCP, each block's rows after its layers. The results are
    those of one board, bit for bit (logits, speculative decoding's tokens, sampled text for a
    seed; a saved context's front part is kept on the front board). A prompt's blocks are in
    flight on both boards at once: a prompt of 2048 / 8000 tokens takes 2.1 s / 8.9 s instead of
    3.9 s / 17.3 s. Generation keeps its speed (28.7 against 29.3 tokens/s a token at a time,
    40.9 against 40.9 speculative), a token spending about 0.25 ms on the network. Each board
    holds only its own layers' weights in NPU memory. When the front board goes away, the request
    fails with a message that says so, and the next request connects again.
  - **A how-to for the clocks under the default governors.** When one model generates over two
    boards, each board waits for the other about half of the time and the default governors
    clock it down: 19.1 tokens/s a token at a time (one board: 29.2), 26.8 speculative (one
    board: 36.1); with the CPU, memory and NPU clocks held on both boards, 28.7 / 40.9. RCDL does
    not change a board's governors; the guide gives the commands to look at, hold and restore
    them, and a systemd unit that does it, for the user to decide. Reading a prompt is not
    affected.
- **Open NPU backend: a second NPU address space.** The NPU addresses 4 GB at a time, and the
  kernel driver can switch address spaces between jobs. `npu::Device::open(path, domain)` opens a
  handle whose buffers and jobs live in the given address space; `LoadOptions::
  address_space_split` (`llm_run --space-split L`) puts a language model's weights from layer L
  on in a second one, with the same results bit for bit, the same generation speed and long
  prompts about 2% slower. It needs a kernel driver that creates address spaces on demand (the
  board's own does; this repository's driver module does not yet, and says so at the first
  allocation).

### Fixed
- **Language models: a conversation's next turn no longer reads the conversation again.** The
  chat template writes the last reply into the next prompt without its thinking block (an empty
  one when thinking is off), so the context after a reply is not a start of the next prompt, and
  a recurrent state cannot be cut back: the next turn was fed from its beginning. The context is
  now saved just before each reply starts (`generate_ids(keep_at=...)`, `Model.turn_length()`;
  `chat`, `stream_chat` and the server use it), and the next turn reads only the last reply and
  the new message: for a 950-token conversation, the next turn starts answering after 0.25 s
  instead of 2.0 s.
- **Language models: Qwen3.5's system prompt is now cached on its own.** Its template requires a
  question after the system message, so rendering the system message alone failed and
  `system_length()` always returned 0; it now takes what two prompts with different questions
  share. A new conversation with the same system prompt no longer reads it again.
- **The NPU kernel driver module: two kinds of submit no longer stall or crash the kernel.**
  (1) A submit whose task buffer has no kernel mapping (made without `RKNPU_MEM_KERNEL_MAPPING`),
  or whose task index lies past the buffer, now returns `EINVAL`; the first was a NULL
  dereference in the kernel (it still is in the board's own driver), the second a read past the
  buffer. (2) A submit into an address space the driver does not have returns `EINVAL` in about
  0.1 s; it used to sleep, uninterruptibly, three times its timeout, and counted the address
  space's users below zero, after which every switch waited out its six seconds.
- **Open NPU backend: guards in the runtime.** `Device::submit()` refuses a task buffer without a
  kernel mapping (`Buffer::kKernelMapping`) instead of handing it to the driver. `Buffer::import()`
  puts the NPU in address space 0 before importing (the driver maps an imported dma-buf where the
  NPU happens to be, which may be another space that an earlier process left), and refuses to
  import into any other. A `Device` of a second address space leaves the NPU in space 0 when it
  closes. `Conv2d` checks that a bound buffer lives in its own address space. Destroying an
  imported buffer no longer counts the process's NPU memory below zero. When the NPU's node is
  looked for, a node that does not answer no longer fails the search.

## [0.4.1] - 2026-12-07

### Changed
- **Language models: long prompts 2.3-11x faster, short ones about 1.5x, decoding 2-57% faster.**
  A prompt of 64 / 512 / 2048 / 8192 / 16384 / 32768 tokens fed in one go takes 0.13 s / 0.95 s /
  4.0 s / 18.5 s / 42 s / 1.75 min instead of 0.19 s / 1.59 s / 9.2 s / 70 s / 238 s / 19 min, and
  decoding after it runs at 29.2 / 28.1 / 24.4 / 21.3 / 16.6 tokens/s instead of 28.7 / 26.8 /
  19.8 / 17.1 / 10.5 (RK3588S, default governors; after 64 and 2048 tokens one figure each). The
  changes:
  - Attention on the CPU runs as small matrix products: the key / value cache in tiles of 16
    positions (keys transposed), 4 query vectors x 16 keys (or 16 dims) accumulated in registers;
    a prompt block converts each span to float32 once for 16 rows, and a decode step reads the
    float16 tiles directly. Once a prompt block's context reaches 1024 tokens, its attention's two
    matrix products (the scores and the weighted values) run on the NPU in float16, the softmax
    staying on the CPU; the NPU reads a copy of the key / value cache kept in its own layout
    (`LoadOptions::npu_attention`; Python `load(..., npu_attention=False)` turns it off and saves
    the copy's NPU memory, about 14 KiB per token in use).
  - A prompt of more than one block runs two blocks at once, a layer apart, so that one block's
    CPU work overlaps the other's NPU work, with bit-identical results (`LoadOptions::overlap`;
    Python `load(..., overlap=False)` feeds one block at a time).
  - The Gated DeltaNet's convolution is vectorised across channels, and a token's state update
    and the next token's row sums share one pass (the sums in the same order); silu and sigmoid
    (the recurrence, SwiGLU, attention's gate) use a vectorised exponential; the NPU's inputs and
    outputs are converted with NEON, SwiGLU and the down projection's input quantisation in one
    pass; a prompt's blocks before its last no longer compute the head.
  - Accuracy: a block and a token at a time still give bit-identical results within 1024 tokens of
    context, and agree within float16's rounding beyond. `fp16` stays +0.001% from float32's
    perplexity on the 512- and the 32K-token windows; `w8` is +0.07% on the 32K windows (+0.11%
    before) and +0.23% on the 512-token windows (+0.13% before): a tenth of a percent either way
    from the faster exponential and the order of the sums, which `w8`'s int8 activations turn into
    rounding flips. MMLU / C-Eval (500 questions each): `w8` 43.2% / 50.6% (45.0% / 51.2% before),
    `fp16` 43.8% / 51.6% (43.0% / 52.0%), each within a standard error (2.2 points).

## [0.4.0] - 2026-12-06

### Added
- **Language models: `rcdl.llm`**, the first family Qwen3.5 (text, a hybrid of Gated DeltaNet
  and gated attention), verified at 0.8B. Every linear layer runs on the NPU's three cores; the
  Gated DeltaNet's recurrence, attention, the norms and the residual stream run on the CPU in
  float32. A prompt goes in blocks of 64 tokens, generation a token at a time.
  `python -m rcdl.llm.convert` turns the checkpoint as published on Hugging Face into a model
  directory (numpy only), in two precisions: `fp16`, and `w8` (int8 weights with a scale per
  output channel, int8 activations with a scale per token; the residual stream and three layers'
  inputs rotated by Hadamard transforms, at no extra weight bytes). Python: `rcdl.llm.load(dir)`
  with `chat` / `stream_chat` / `generate` / `perplexity`, the chat template rendered in Python
  (byte for byte the checkpoint's Jinja template, in the tests), tokenizing with the `tokenizers`
  package, a conversation's next turn feeding only its new tokens, and a context of 8192 tokens by default
  (`max_context`; 14 KiB of key / value cache per token); C++: `rcdl/llm/model.h`,
  `rcdl/llm/sampler.h`; the `llm_run` tool. Against transformers' float32 model (WikiText-2, 8160
  targets): perplexity −0.002% in `fp16`, +0.13% in `w8` (rkllm 1.3.1 W8A8 on the same board:
  +2.94%); 500 questions each of MMLU / C-Eval, `w8` 45.0% / 51.2% (float32 43.4% / 51.6%, rkllm
  39.0% / 47.6%). On RK3588S `w8` generates 28.9 tokens/s (pinned clocks; 28.3 under the default
  governors), rkllm 23.4 on the same board (12.4). **Speculative decoding**: the model's own
  multi-token-prediction (MTP) layer drafts a token each step, run through the model together with
  the current one (two rows, one read of the weights); when the model's own choice is the draft,
  a step yields two tokens. The output is the same as decoding a token at a time, token by token
  (sampled: the same distribution); a rejected draft is undone through a second copy of the Gated
  DeltaNet's state, without copying; a draft vocabulary (`python -m rcdl.llm.draft_vocab`, from the
  model's own replies to built-in prompts) lets a draft read only the head's rows for common
  tokens. `w8` averages 38.2 tokens/s on chat prompts (1.63× rkllm). Guide: `docs/LLM.md`
  (Chinese: `LLM.zh.md`).
- **`python -m rcdl.llm.serve`: an OpenAI-compatible HTTP server** (Python standard library
  only): `/v1/chat/completions` (streaming, thinking as `reasoning_content`, tool calls as
  `tool_calls`), `/v1/completions`, `/v1/models`; a conversation's next turn reuses the context.
  In Python, `chat_message(..., tools=...)` returns the parsed `tool_calls` as well.
  Sampling in Python and the server: temperature, top-k, top-p, min-p, repetition, presence and
  frequency penalties (OpenAI's, over the reply) and `logit_bias`; a request for what the server
  does not do (`n` above 1, `logprobs`, JSON mode, more tokens than the context holds) gets a 400
  before any reply.
  **The voice assistant talks to a language model**: `examples/voice_assistant.py --llm DIR`
  answers what is not a command in a sentence or two, and keeps the conversation for the session.
  It feeds the system prompt once at start and speaks the reply a sentence at a time, each as
  soon as the model has written it: from the end of a request to the first audio 1.84 s under the
  default governors (3.0 s when the whole reply was written first).
- **A converted Qwen3.5-0.8B ready to download**: `w8` with its draft vocabulary and vision
  encoder, one directory on Hugging Face (`ruisv/rcdl-qwen3.5`), fetched by
  `scripts/fetch_models.sh qwen3.5-0.8b-w8` (which now takes a directory's name) with every
  file's SHA-256 checked; `model.json` lists the SHA-256 of the draft vocabulary and the encoder
  too. The board tests find it in `models/` without `RCDL_LLM_MODEL`. The converter now gives the
  same bytes on any CPU (one exponential computed in float64: numpy's float32 one rounds
  differently on x86 and ARM).
- **Language models: prompts 1.65× faster** (a 512-token prompt at 322 tokens/s with pinned
  clocks, from 195; 2048 tokens at 243, from 151), the results the same to the bit: the work
  between the NPU's layers (norms, activations, rotations, getting the NPU's inputs and outputs
  ready) is shared out by rows over the four big cores, the Gated DeltaNet's recurrence reads its
  state for four rows at a time, and attention converts each cached key and value once for the
  query heads that share it.
- **Language models: a prefix cache, one NPU core.** `Model::save()` / `restore()` (Python `save()` /
  `restore()`) keep and bring back a whole context (recurrent states, key / value cache, draft
  layer); `rcdl.llm.Model` uses them to keep the last few contexts (at the end of every
  generation and of a chat's system prompt), and a prompt that starts with one continues from it;
  `serve` keeps 8. Of one conversation's saves only the last two are kept (a reply generated again
  resumes from the earlier one), besides those at a system prompt, so a long conversation does not
  pile up copies of its key / value cache. `npu_core` runs a model on one NPU core: a step of a language model is about a
  hundred short NPU jobs, and on a core shared with a vision model each waits behind its jobs;
  on cores of their own neither waits.
- **Language models read images** (Qwen3.5), at their own aspect ratio: an image is resized the
  way Hugging Face's image processor resizes it (sides a multiple of 32, at most 384 x 384's
  worth of pixels) and goes through the checkpoint's vision encoder, compiled once for the NPU
  over 576 patches, a smaller image's padding masked out of the attention (`python -m
  rcdl.llm.vision export` to ONNX, `scripts/rnpu` with the export's sample, then `attach` into the
  model directory). Its rows enter the language model at interleaved multimodal rotary positions
  (`Model::feedEmbeddings()`), from `image` / `image_url` parts of chat messages and data: URLs
  through `serve`. Against Hugging Face's model in float32 on five photos of four shapes, the
  prompts' ids and positions are the same, the encoder's rows have a mean cosine similarity of
  0.9995 to 0.9997, and in `fp16` the 64-token descriptions of three are the same token for token
  (the other two parting where float32's top two logits are 0.006 and 0.021 apart).
- **Open NPU backend: int8 convolutions with their float32 accumulators out**
  (`Conv2dDesc::float_output`): the integer sums of the int8 products written as float32 (bit for
  bit below 2^24), with no requantization; the reader multiplies by the scales. A language
  model's per-token activation scales thus stay out of the command stream. `npu_linear_probe`
  has a matching `w` precision, checked bit for bit against the integer sums.
- **Models for the own runtime on Hugging Face.** The ten existing repos now
  carry the `.rnpu` build beside each `.rknn` (30 of them), and thirteen new repos
  have `.rnpu` only: Kokoro speech synthesis (with its voices and Mandarin and
  English lexicons, and the notices of the sources those come from), SenseVoice,
  Moonshine, CAM++, EfficientAT, RF-DETR and RF-DETR-Seg, D-FINE, PP-DocLayout (L
  and S) with PP-LCNet document orientation, PE-Core, Depth Anything V2 Metric
  (indoor and outdoor), Lite Any Stereo V2, MiniFASNet and EdgeTAM. An `.rnpu`
  needs nothing but RCDL and the board's NPU kernel driver.
  `scripts/fetch_models.sh` downloads them and checks each against its SHA-256
  (30 `.rnpu` rows, 40 files for the new models); `model_zoo/publish_hf.py` keeps
  `.rnpu` files and the lexicons over 10 MB in LFS. Every repo has a model card in
  English and Chinese, whose code was run unchanged on the board in a fresh
  environment from the public channel.
- **`npu_linear_probe`** runs a series of linear layers (one token and short
  sequences, fp16 and int8, on one core or all three) in the given order in one
  process and checks each against a CPU reference: fp16 within one ULP of the
  exact result plus one float32 rounding of its accumulation, int8 within one
  output step. `--time` reports each layer's NPU time and the bandwidth at which
  it reads its weights. Whatever ran before must not change a layer's result;
  that is how the first fix below was found.

### Fixed
- **Open NPU backend: a convolution split by output channels over the three cores now and then
  got one group of channels wrong.** Core 0 used to fetch the input for all three (as the vendor
  runtime programs such a split), and about one job in 2600 got a group of channels wrong on
  core 1 or 2 (32 in int8, 16 in fp16), a different one each time: with fp16, int8 and float32
  outputs, and in linear layers over one token and over 64. Each core now fetches its own input:
  no error in 31200 jobs since, and no slower at pinned clocks. Existing builds' outputs are
  unchanged bit for bit.
- **Open NPU backend: a convolution task of 8192 output channels left the NPU
  in a bad state.** With its channels aligned to the DPU's groups (16 in fp16,
  32 in int8), such a task computes correctly, but later jobs hang (the driver
  times out and resets the NPU) or compute wrong values until a reboot. A task
  now computes at most 8176 (fp16) or 8160 (int8) channels; a wider convolution
  runs as consecutive runs of whole groups (on all cores, each core's share in
  runs), with bit-identical results. Depthwise and transposed convolutions and
  those with row or column factors of 8192 channels or more are refused. The
  compiler cut very wide linear layers into 8176 channels, which int8 aligns to
  exactly 8192, so it hit this too. A convolution of 8224 outputs on one core,
  which could not be built before (its register field overflowed), now runs.
- **A convolution's weight buffer is allocated at its actual size**, not twice
  that: weights take half the NPU memory and half the 4 GB address space they
  did. The outputs of existing builds are bit-identical.

## [0.3.1] - 2026-12-03

### Fixed
- **`Engine.label_map()` could not find the labels on the own NPU runtime.** With
  no path it stripped only an `.rknn` suffix to find `<model>.labels.txt`, so with
  an `.rnpu` opened directly, or under `RCDL_OPEN_NPU=1`, open-vocabulary
  detection needed the path spelled out. An `.rknn` and an `.rnpu` now share the
  labels file beside them; a new board test covers both builds.

### Changed
- **The benchmark and its check figures run on the own NPU runtime.**
  `benchmarks/bench.py` opens the `.rnpu` beside each model by default
  (`--runtime rknn` for librknnrt), and the size column is the file actually
  loaded. On the own runtime `infer` is a model run as the runtime times it (its
  NPU segments and the CPU operators between them), the median over the same
  runs as `e2e`; warm-up lasts at least a second, so the governors have caught up
  with the load. `--compare` and `--rows` put another board's timings in the same
  table.
- **Check figures for the new tasks**: DETR detection (RF-DETR, D-FINE) and DETR
  instance segmentation, document layout (both models) and orientation,
  one-stage multi-person pose (RTMO), metric depth, stereo depth, LVFace face
  recognition, face liveness, PE-Core zero-shot classification, EdgeTAM video
  object tracking, and five speech tasks (SenseVoice, Moonshine, Kokoro, CAM++,
  EfficientAT). Wherever there is a right answer, the figure and the result
  column say how close the result came: speech recognition against the reference
  text, Kokoro's speech read back on the board by Moonshine and SenseVoice, video
  tracking against a known motion, metric depth and liveness against the float
  models. `benchmarks/RESULTS.md` now gives an RK3588S and an RK3588 board's
  numbers, and the README gallery has 33 pictures.

## [0.3.0] - 2026-12-03

### Added
- **Guides to the own NPU stack, in English and Chinese.**
  `docs/NPU_COMPILER.md` (the compiler and quantizer: every option, the
  quantization methods, mixed precision, verification, worked examples),
  `docs/NPU_RUNTIME.md` (the runtime: architecture, the `.rnpu` file format,
  using it from C++ and Python, environment variables, debugging) and
  `docs/NPU_DRIVER.md` (the kernel driver), each with a `.zh.md` Chinese
  version; `docs/OPEN_NPU.md` is the overview, also in Chinese
  (`OPEN_NPU.zh.md`). The READMEs list the three parts.
- **The NPU kernel driver, open: `kernel/rknpu-rcdl`** (GPL-2.0). Rockchip's
  rknpu 0.9.8 source with RCDL's fixes, as a module (`rknpu_rcdl.ko`) that
  takes the NPU over from the driver the board booted with and gives it back
  (`npu-swap.sh take` / `back`); RCDL's runtime and librknnrt run on it
  unchanged. Built without the vendor's devfreq, it now sets the NPU's SRAM
  read margin and clock again at every power-up itself, so the NPU powers
  off when idle as with the vendor driver (before, the first job after a
  real power-down could take a board down, and the module kept the NPU on).
  Also: a hand-over that leaves no leaked power reference (taken only from an
  idle driver, powered off before it is given back), job timeouts compared
  in the right unit, IOVA allocation that flushes the cache of freed ranges
  instead of running dry. Verified on an RK3588S board (6.1.118, driver built
  in) and an RK3588 board (6.1.141, driver as a module): every build's
  outputs bit-identical to the vendor driver's, 722 and 531 power-ups each
  followed by a correct job, the test suites on both runtimes as under the
  vendor driver. Guide: `docs/NPU_DRIVER.md` (Chinese: `NPU_DRIVER.zh.md`).
- **Speech synthesis: `KokoroTts`** (Kokoro-82M v1.1-zh, Apache-2.0) on the
  open NPU backend in fp16: Mandarin or English text in, 24 kHz speech out, in any of
  the model's voices (`scripts/kokoro_export.py` writes them; two Mandarin
  and one English by default). The front end is our own
  (`KokoroFrontend`): jieba's dictionary (MIT) with pypinyin's readings
  (MIT) as a lexicon (`scripts/kokoro_lexicon.py`), the text cut over it
  as jieba does, misaki's tone sandhi and erhua (Apache-2.0, ported); on
  230 sentences 1.6% of its symbols differ from misaki's own. The model is
  three fixed-shape builds: the text side over 128 symbols, then pitch and
  energy and the decoder for 256 or 512 frames of 25 ms (a sentence runs
  on the shorter pair that holds it), with the CPU between them for the
  durations, the harmonic source and the inverse STFT. Against the
  PyTorch model on the same phonemes, 99.1% of the tokens get the same
  frames (none more than one apart) and the log-mel spectrum is 0.23 apart
  after alignment; speech recognition hears both alike (SenseVoice: 0.93%
  of characters wrong in either; Moonshine: 1.04% of words). On an RK3588:
  a 4.3 s sentence in 0.94 s on three NPU cores, 1.3 s on one. With the
  English lexicon (`kokoro_lexicon_en.txt`: misaki's US dictionaries,
  Apache-2.0, then the CMU Pronouncing Dictionary, BSD-2-Clause, for the
  names they lack) the front end reads English as misaki's English G2P
  does (ported: the, to, a by the next word, capitals and proper nouns,
  -s / -ed / -ing on their stems, numbers, years and money, hyphenated and
  joined words), without its spaCy tagger: a word misaki reads by its use
  (live, read, use, that) takes the reading its neighbours pick, from a
  table drawn from ten public-domain books tagged as misaki tags them (on
  the books held out of it, 97.6% of such words read as misaki reads them,
  93.9% by the default alone); a word in no dictionary is read as the
  words it is made of, else letter by letter (misaki hands those to
  espeak-ng, GPL, which we neither ship nor link). On 120 sentences (20
  everyday, 100 from Wikipedia) 4.6% of the symbols differ from misaki's
  with espeak-ng, the everyday ones not at all; read back by Moonshine,
  8.0% of the words are wrong against 6.9% from misaki's symbols, the
  difference in names. Text without Chinese is read as English, Latin
  words within Mandarin as English; without the English lexicon they are
  left out, as the model's own Mandarin pipeline does. The lexicon takes
  31 MB of memory.
- **Video object tracking: `VideoObjectTracker`** (EdgeTAM, Apache-2.0) on
  the open NPU backend in fp16: a click or a box on one frame, the object's
  mask on that frame and every later one, and whether it is there at all.
  EdgeTAM's predictor grows its memory with the video; here it is five
  fixed-shape builds (`scripts/edgetam_export.py`: frame encoder, memory
  attention over 7 memory slots and 16 object pointers with absent ones
  masked, mask decoders for 2 and 3 prompt points, memory encoder with its
  spatial perceiver) and the memory kept by the tracker. Built from the
  exported models, the tracker gives the reference predictor's masks (two
  videos, 25 frames each, IoU 1.000); the NPU builds on the same frames,
  0.988 and 0.995 on average. On an RK3588: 870 ms a tracked frame on one
  NPU core, 490 on all three.
- **Stereo depth: `StereoMatcher`** (Lite Any Stereo V2 S, MIT) on the open
  NPU backend in fp16: a rectified pair in, the left image's disparity out, in
  source pixels at the source size (`rcdl.match_stereo`), and metric depth
  from it with the camera's focal length and baseline
  (`rcdl.disparity_to_depth`). `scripts/las2_export.py` is the repository's
  export with the correlation volume written in 4-D operators the NPU has
  (the right features moved a column at a time, a product per disparity, a
  channel sum per 8), so the whole model runs on the NPU. On Middlebury 2014
  (8 scenes at 640 wide) its end-point error is the float model's, 1.655 px.
  On an RK3588: 194 ms a pair on one NPU core, 98 ms on three.
- **`MoonshineAsr`: English speech recognition** (Moonshine v2 streaming
  small, MIT) on the open NPU backend in fp16, from raw samples. The model
  becomes two fixed-shape builds (`scripts/moonshine_export.py`): the encoder
  over a 10 s window, which gives every decoder layer's cross-attention keys
  and values, and one decoder step with a 128-token cache the CPU keeps
  between steps. Greedy decoding to `</s>`; a longer recording is cut at the
  quietest 20 ms of each window's last 2 s. On LibriSpeech and SenseVoice's
  English test clips the NPU builds give the float model's transcripts to
  the character. On an RK3588: 357 ms for the window, 17.5 ms a token (a
  5.9 s sentence in 0.8 s). SentencePiece decoding now keeps byte-fallback
  pieces (`<0x41>`) as their bytes.
- **Open NPU backend: dilated convolutions on the NPU.** The convolution
  engine's atrous fields (CONV_CON3, the dilation less one: measured) take a
  dilated convolution's taps apart, its tasks and column bands sized by the
  window the taps span; a 1-D one padded past the register's 15 (11 taps 5
  apart: 25) gets the rest of its padding from a depthwise copy first. They
  ran on the CPU: Kokoro's generator has 16, most of its 13.6 s on one core.
- **Open NPU backend: 1-D transposed convolutions of any stride.** One the
  deconvolution mode does not take (strides other than 2, 4 and 8,
  depthwise) is its output phases: each an ordinary convolution, all of
  them the channels of one (the padding's offset folded into their taps),
  then interleaved. A transposed convolution is worth bringing its input
  over to the NPU for, as an LSTM is.
- **Open NPU backend: 1-D sequences past 2047 positions.** A per-channel
  scale or shift over a long row (with any chain of elementwise operators
  after it as its table) runs as a convolution in column bands, and the
  DPU's sum or product of two such rows in column bands of its own (its
  cube width is 13 bits). An activation by itself over such a row stays on
  the CPU: in a table every value is rounded to the output's step, which
  wav2vec2's feature encoder does not stand. With the dilated and
  transposed convolutions above, the model zoo's MMS-TTS decoder runs in
  1.5 s instead of 4.3 and its DeepLabV3 in 124 ms instead of 323 (fp16, one
  core, the same results).
- **Open NPU backend: a group normalisation with a scale and shift made at
  run time** (AdaIN: one plus gamma and beta from a style vector) is still
  one NPU convolution, the CPU folding them into its per-channel
  coefficients.
- **Open NPU backend: recurrent layers over padded sequences.** LSTM, GRU
  and RNN take their sequence lengths at run time (ONNX's sequence_lens: a
  reverse direction starts at its sequence's last step, the output is zero
  past it). The CPU kernels compute the input's part of every gate in one
  matrix product and run both directions at once: a bidirectional LSTM
  over 512 steps of 640 inputs, 256 hidden, 951 to 104 ms on one core.
- **Open NPU backend: models whose activations would not fit in memory at
  once** compile: the planner's per-tensor statistics of the sample are
  computed inside the graph (only the numbers come out of onnxruntime),
  where every tensor used to be kept (Kokoro's decoder, thousands of maps of
  61441 positions: 15 GB and killed, now 1.9 GB). The same numbers, so the
  same builds.
- **.rnpu format 4: a weight repeated is stored once.** A model that runs
  one layer's weights many times (ALBERT, twelve times) writes each large
  blob once and refers back to it; a model without repeats is still format
  3, byte for byte.
- **Open NPU backend: attention over more than 2047 queries on the NPU.**
  The scores' softmax runs over one row of pixels, whose width was the
  convolution's 11-bit register; a convolution reading the row's maxima
  back (packed fp16 pixels) now runs in column bands like any other, so the
  row takes up to the DPU's 8191 (EdgeTAM's 64 x 64 queries: its memory
  attention 1108 to 615 ms on one core). On all three cores a convolution
  with too few kernels to give each core a group of them (a depthwise one:
  the softmax's exponentials) runs its column bands on the three instead
  (that memory attention 382 to 293 ms, the same bytes).
- **Open NPU backend: more convolutions on the NPU.** A transposed
  convolution with a BatchNorm folded into it was left on the CPU, the
  folded weights having no recorded shape; it now takes the NPU's form (a
  feature pyramid's 2x up-steps). A kernel past 16 taps along one axis, at
  stride 1 there (SegNeXt's 1 x 21 and 21 x 1 depthwise strips), is two
  convolutions added. `--input-type` takes one type per image input
  (`u8,u8`, a stereo pair), and `--legal all` asks one build for every
  operator the NPU can be given, as `RNPU_LEGAL=all` does.
- **Open NPU backend: a few rows against large constant weights on the CPU
  read them in fp16.** A MatMul by a constant [K, N] matrix of 256K values or
  more, against 16 rows or fewer in all, is marked; where it runs on the CPU
  its weights are kept in fp16 and read as dot products, half the memory
  traffic (Moonshine's decoder step: 40.6 to 16.7 ms, its 512 x 32768 logits
  6.8 to 1.4 ms).
- **A second image-text model: PE-Core-S16-384** (Meta Perception Encoder,
  Apache-2.0) through the plain `embedder()`, its image tower on the open NPU
  backend in fp16, with a COCO-80 text table its text tower computed off the
  board. Against the float model on 23 images: embedding cosine 0.99991 on
  average, the same best COCO name on every image. 167 / 143 ms on one /
  three cores of an RK3588: its rotary positions still run on the CPU.
- **`DetrSegmenter`: DETR instance segmentation** (RF-DETR-Seg Nano), on the
  open NPU backend in fp16: `DetrDetector`'s decode with each query's 78 x 78
  mask logits resized bilinearly to the image and kept where positive, within
  its box (`InstanceMask`, as the YOLO segmenters give). Against the float
  model on 20 COCO images: detections at F1 0.988, masks at a mean IoU of
  0.994. On an RK3588, one core / three: 209 / 159 ms. Pure:
  `decode_detr_seg`.
- **Face recognition with MIT weights** (LVFace-T): the same five-point
  aligned crop through the same `face_recognizer()`, on the open NPU backend
  in fp16, as an alternative to ArcFace R50, whose weights are for
  non-commercial research. Against the float model on 15 aligned faces: mean
  embedding cosine 0.99994, pairwise similarities within 0.003; 20 ms on one
  core of an RK3588.
- **Document orientation** (PP-LCNet_x1_0_doc_ori): a page turned 0, 90,
  180 or 270 degrees, through the plain `classifier(apply_softmax=False)`, on
  the open NPU backend in fp16. Against the float model on 21 pages each turned
  four ways: top-1 the same on all 84, probabilities within 0.0005; 3.2 / 1.3
  ms on one / three cores of an RK3588.
- **`RtmoPoseEstimator`: one-stage multi-person pose** (RTMO-s, 17 COCO
  joints), on the open NPU backend in fp16. RTMO's export decodes the joints
  of the people its NMS keeps, in a graph whose size depends on the picture;
  it is split at the NMS into two fixed-shape builds, the dense network and
  the joint decoder for 8 people at a time, with the NMS on the CPU between
  them. Against the float export on 20 COCO images: F1 0.996 on people at 0.3
  or more, mean keypoint OKS 0.998. On an RK3588, one core / three: 55 / 28
  ms, and 8 / 5 ms per 8 people. Pure: `rtmo_grid`, `rtmo_select`.
- **`BoxScoreDetector`: fast document layout** (PP-DocLayout-S, PicoDet-S,
  23 classes), on the open NPU backend in fp16: a dense head decoded in the
  graph, its export cut before the NMS, which runs per class on the CPU. The
  image is stretched onto the 480 x 480 input. Against the float model on 21
  document pages the detections agree at F1 0.992; 19 / 9 ms on one / three
  cores of an RK3588. Pure: `decode_box_scores`.
- **`DetrDetector`: DETR-family detection, no NMS** (RF-DETR Nano, D-FINE
  Nano, and PP-DocLayout_plus-L for document layout: titles, text, tables,
  figures, formulas, headers ... 20 classes), on the open NPU backend in fp16. The model answers 300 queries, a
  box and class logits each; every (query, class) pair above the threshold is
  a detection. The image is stretched onto the input as these models are
  trained, by RGA or the CPU straight into the NPU's input tensor. RF-DETR's
  COCO category ids come back as the 80 indices the other COCO models use.
  Against the float models on 20 COCO images (score 0.5, IoU 0.5), the
  builds' detections agree at F1 0.983 (RF-DETR) and 0.998 (D-FINE), each
  unmatched detection within 0.03 of the threshold; PP-DocLayout_plus-L
  at 1.000 on 21 document pages. On an RK3588 (default governors), one core
  / all three: RF-DETR Nano 130 / 101 ms, D-FINE Nano 73 / 49 ms,
  PP-DocLayout_plus-L 409 / 249 ms. Pure:
  `decode_detr`, `coco_category_to_index`.
- **Open NPU backend: a ViT's fused projection behind a redundant cast, and
  a patch embedding with a margin (fp16).** A Cast after a Gather to the type
  the tensor already has is dropped (LVFace casts Q, K and V float to float,
  which hid the fused projection's Gather from the attention planner: 112
  conversions each way, Q, K and V on the CPU); elsewhere such a cast stays,
  as one inside a spelled-out LayerNorm keeps it in float32 on the CPU. A
  patch embedding whose stride leaves rows and columns no patch reads (9 x 9
  over 112) has them cut off before the image is cut into patches. LVFace-T:
  30 to 20 ms on one core.
- **Open NPU backend: a sum of two units on the NPU (fp16).** A table's
  output, and a product with it, is kept in the table's step; a gated form
  past its reach in real units. A sum of two such maps (YOLOX's residual
  sums of SiLUs, in RTMO) went to the CPU, and the concats after it; the
  operand of the finer step is now converted to the coarser one by an
  identity depthwise convolution on the NPU. RTMO's dense build: 39 to 26
  conversions, 63 to 55 ms on one core of an RK3588.
- **Open NPU backend: patch embeddings past the NPU's stride, and a 2 x 2
  stem pool, on the NPU (fp16).** A convolution whose kernel equals its
  stride past 7 (a ViT's 16 x 16 patch embedding) is compiled as the image
  cut into patches (one copy on the CPU) and a 1 x 1 convolution on the NPU
  (RF-DETR: 136 to 130 ms); a max pool in ceil mode at stride 1, where ceil
  mode changes nothing (HGNetv2's stem in D-FINE), is no longer left to the
  CPU.
- **Open NPU backend: transformers and speech graphs move onto the NPU.**
  In fp16 builds the compiler now places these on the NPU:
  - linear layers over token sequences (MatMul / Gemm by constant weights),
    with their bias and ReLU;
  - products of two activations (attention's scores and values), one
    convolution per head, the second operand loaded as its weights before
    every run;
  - 1-D convolutions, with a zero Pad before them folded into their padding;
  - additions and multiplications of two NPU tensors;
  - a BatchNormalization or per-channel scale after an addition;
  - lookup-table activations (SiLU, sigmoid, HardSwish, GELU, tanh,
    Mish…), max pooling and 2x nearest upsampling, all of them in fp16.
    The DPU writes a table's integers, so such a tensor carries its step as a
    scale. The next convolution folds that scale into its weights, and a
    conversion to the CPU applies it. Each layer's step comes from the
    sample's range, so fp16 cannot overflow. In a concatenation that mixes
    units, the scaled members are copied in with a gain.
  - `x * Clip(x + 3, 0, 6) / 6` is recognised as HardSwish (YOLOP), in int8
    builds too.
  - transposed convolutions (ConvTranspose) whose kernel equals their stride,
    in int8 and fp16, through the NPU's own deconvolution mode. These are the
    YOLO segmentation protos, PP-OCR's DB heads and the Depth-Anything and
    EdgeSAM upsamplers, and they are bit-exact against the reference in
    int8.
  - the tanh form of GELU (`gelu_pytorch_tanh`, SigLIP), exported as nine
    elementwise nodes, becomes one GELU that runs in its linear layer's
    lookup table;
  - linear layers with 3072 input channels (a ViT's MLP output) and token
    rows wider than 2047 pixels (folded into a height and a width);
  - with `--int8-linear`, the linear layers of an int8 model's transformer,
    and in any model the attention products (in fp16 of their own).

  - LayerNorm over a token sequence's channels (fp16), in about 17 NPU
    tasks: the mean and the sum of squares by convolutions, 1/√ by the
    int16 bit trick and two Newton steps on the DPU (no lookup table, no
    range to calibrate); the sums in bf16 where the sample's values need
    its range, in fp16 and its finer mantissa where they do not; cosine
    0.999998 or better against float on every shape tried;
  - a transformer's residual sum where only one operand comes from the NPU
    (the other converted once), so the residual stream stays there;
  - attention: the scores, their softmax and the values, per head, in one
    NPU segment for all heads (fp16). The softmax takes each query's
    maximum with the DPU's reduction across channels, exponentiates through
    the lookup table, sums with a convolution and takes 1/x by the int16
    bit trick and three Newton steps: cosine 0.9999998 against float on
    every shape tried. A scale and a constant mask per key fold into the
    scores (Paraformer's). The heads are read where their projections
    leave them: Q as channel slices of its token tensor on the NPU, K and V
    repacked from its CPU copy, each head's values written straight into the
    merged token tensor, so the Split / Reshape / Transpose around attention
    no longer run, on the CPU or anywhere;
  - a token tensor split along its features (channel views), and a token
    tensor's activation or product / sum with one constant number;
  - a token tensor times one value per token (a mask the CPU makes from a
    length: Paraformer's decoder), as a 1 -> K convolution of the mask with
    the tensor multiplied in its EW stage;
  - linear layers past 8191 outputs (Paraformer's 8404-token vocabulary), in
    slices of 8176 written into one output;
  - fp16 operators on a batch of B > 1 (NeuFlow's two frames): each one that
    treats the batch's elements on their own runs B times with batch 1,
    split at its input and joined at its output;
  - convolutions whose rows do not fit beside their streamed weights, in
    narrower column bands (NeuFlow's 3x3 384 -> 192 and 6x6 stride-2
    convolutions);
  - with `--int8-linear`, a transformer's LayerNorms, attention heads and
    residual stream in an int8 model. The DPU converts between int8 and
    fp16 on its own: the stored integers to fp16 in one task, and fp16 back
    to int8 by combining two fp16 surfaces into one int8 one. The fp16
    LayerNorm and attention run between int8 tensors. The residual stream
    stays in fp16, so int8 rounding never touches it (its outliers are what
    int8 handles worst), and each sum adds `ls * s * (q - zp)`, the layer
    scale applied per channel by the DPU. A LayerNorm whose output only the
    CPU reads hands it over in fp16, unrounded. A ViT's fused `qkv`
    projection (Reshape to `[1, M, 3, H, d]`, Transpose, Gather) is read in
    place like separate Q, K and V ones, so none of those nodes run. In
    Depth-Anything the CPU's share went from 458 nodes to 81: no LayerNorm,
    Gather or residual sum is left, and 41 conversions remain of 237.
  - a group normalisation exported elementwise (Matcha's decoder, masked
    by its frames). The CPU computes only each group's mean and variance,
    two passes over its values (`GroupNormCoef`). They become a scale and
    shift per channel, which a depthwise 1x1 convolution applies on the NPU
    as run-time weights and bias, with the Mish after it in its lookup table;
  - any chain of elementwise operators on one tensor whose other operands
    are constant numbers, as one lookup table of its values
    (`Activation::kTable`): Matcha's SnakeBeta, whose sin² is exported as
    Abs, Clip, Sub and a polynomial, runs in the convolution before it. The
    compiler samples the chain at the table's 1025 points, its input scaled
    by a power of two to the range where the function still changes;
  - attention whose mask the run computes (Matcha's, from its frames'
    lengths), one value per key for every query: each head's scores take it
    as their convolution's run-time bias;
  - a 1-D transposed convolution whose kernel passes its stride (Matcha's
    upsampler: kernel 4, stride 2, padding 1), in the NPU's deconvolution
    mode on one row with the padding as it is (`Conv2dDesc::deconv_h` = 1);
  - in int8 builds, a per-channel scale and shift with its activation after
    an NPU tensor (YOLOP's BatchNormalization and LeakyReLU after a Concat):
    one depthwise convolution, which quantizes once as the CPU round trip it
    replaces did (YOLOP int8: 13 NPU segments -> 3, 165 -> about 110 ms);
    the mean of a large map in int8 too;
  - an fp16 convolution whose weights do not fit the convolution buffer
    whole (RTMW's 7 x 7 over 512 channels on an 8 x 6 map): over slices of
    its input channels that do, each adding the one before in its EW stage
    (RTMW: 41 -> 17 ms);
  - convolutions and max pools with `auto_pad` SAME_UPPER / SAME_LOWER (an
    even kernel padded at one end: PP-OCRv6's detector, 235 -> 102 ms);
  - an int8 PReLU with one slope per channel in [-2, 2), in the
    convolution's BN stage (its slopes round(a * 2^14) as int16 read from
    memory), bit-exact, on the image too. With a slope outside [0, 1) the
    BS stage takes the slope's 2^14 off the negative values before BN
    multiplies them, as the vendor runtime does: it scales the accumulator
    up to 2^L units per output step with a multiplier per channel, a
    negative value shifted 14 further, and the output converter takes the
    2^L off. Multiplied first and shifted after, a negative slope times a
    negative value saturates;
  - a pixel shuffle (`DepthToSpace`) as two transposed convolutions of one
    axis each, weights 0 / 1: along the row, then down the columns (a
    deconvolution with a stride of 1 along the row now runs too). One 4 x 4
    deconvolution costs as a convolution over its output, so the halves
    take 1/8 of its time. A nearest Resize of 4 or 8 is a chain of 2x ones
    (PP-OCRv6's detector, its FPN's: 85 -> 75 ms);
  - an AveragePool as a depthwise convolution; one whose windows tile the
    map past the stride of 7 as two (PP-LiteSeg's 8 x 8: 4 x 4, then 2 x 2);
    a global average over a map of 16 x 16 or less whose window does not
    fit the buffer through the 4 x 4 means (PP-LiteSeg's 1024 channels).
    One that excludes the padding its windows reach (PP-LiteSeg's 3 x 3,
    stride 2) takes a factor per output row and column, kh over the rows it
    counts and kw over the columns (`Conv2dDesc::row_scale` / `col_scale`):
    the tasks split where a factor changes, each reading its own
    multipliers per channel. PP-LiteSeg's backbone and pooling pyramid run
    on the NPU: 62 -> 19 ms with the CPU changes below, at cosine 0.99622
    against float (0.99611 before);
  - in int8, a per-channel or scalar scale and the constant added after it
    (PP-LCNetV3's learnable affine blocks, w x + b) alone, as a depthwise
    1 x 1 convolution, when an NPU op makes its input and NPU ops read its
    output: the CPU's round trip quantizes at the same two places, so the
    results are identical, without the two conversions. PP-OCRv4 / v5's
    detectors: 70 -> 41 ms. Bias
    correction (`--calib-method mse --bias-correct 8`) raised their cosine
    on one image (0.987 -> 0.994 and 0.934 -> 0.980) and is not used: over
    the COCO images with text, outside every calibration set, the overlap
    of their text regions with float's does not change for v4 (150 images,
    +0.013, 95 % interval -0.032 to 0.056) and falls for v5 (200 images,
    0.392 -> 0.341, -0.087 to -0.016). Real-ESRGAN takes it (0.99836 ->
    0.99924; closer to float on 40 of 40 such images); YOLO26n-obb and PP-OCRv6's
    detector lose with it and keep their ranges. Bias correction is not
    safe for every model: YOLOv8n's AP falls from 0.406 to 0.301 with it
    and YOLO26n's from 0.430 to 0.419, so no YOLO build takes it. YOLO26's int8 builds take MSE ranges alone (bias
    correction costs them): worst output against float, YOLO26n 0.900 ->
    0.938, pose 0.978 -> 0.992, seg 0.561 -> 0.585, the semantic one
    0.9963 -> 0.9989. These are cosines on one sample each, the one the
    settings were picked on, not a task's accuracy over a test set.
    Box AP over 471 COCO val2017 images outside every calibration set, the
    same pipeline for all, int8 / librknnrt's int8 / float: YOLOv8n 0.408 /
    0.409 / 0.411, YOLO11n 0.428 / 0.428 / 0.436, YOLO26n 0.428 / 0.428 /
    0.440. YOLO26n's MSE ranges change its AP by 0.001 (95 % interval
    -0.007 to 0.007): the cosine they gained is no accuracy gained;
  - in int8, w x + b after a hard swish (PP-LCNetV3's learnable affine
    blocks) in the activation's output converter, one quantization instead
    of two (`Conv2dDesc::post_mul` / `post_add`). The converter's offset is
    whole steps; what b loses to that is a known constant, taken out of the
    biases of the convolutions that read the tensor. PP-OCRv4 / v5's
    detectors: 38 -> 33 ms, and closer to float: over the COCO images with
    text, outside every calibration set, their text regions overlap float's
    by 0.80 (0.67 before; 288 images, +0.10 to +0.16) and 0.51 (0.40; 378
    images, +0.09 to +0.14) in a set no setting was chosen on. Without
    the bias correction of that constant they do not improve (v5's falls by
    0.003);
  - an int8 convolution of one input channel (as two, the second's weights
    zero: a one-channel tensor fills its 16-channel atom anyway), but for a
    squeeze-and-excitation's gate, whose int8 sigmoid the CPU's product
    would take (OSNet x0.25's: 0.0009 of cosine);
  - in fp16, a map's mean over any size as means of equal blocks, each axis
    its own factor of 2 to 7, where the 4 x 4 cascade does not divide it
    (12 x 80, 3 x 80): PP-OCRv6's medium recognizer 41-45 -> 22-23 ms. It
    picks float's class on 99.88 % of steps (99.92 % before; 60 images).
    Not in int8: every stage requantizes, and PP-OCRv6's detector then led
    to other text on the test page;
  - a LayerNorm whose normalised value several affines read (Depth-Anything's
    taps for its head: a block's norm1 and the shared final norm) as one
    LayerNorm per affine, so each runs on the NPU with its own gamma and
    beta; Relu(Relu(x)) as one. Depth-Anything (308): 71 CPU nodes -> 55;
  - in int8, a half-pixel linear Resize by an even factor as a nearest
    one, then a depthwise [1/2, 1, ..., 1, 1/2] / s filter down the columns
    and along the rows, with a factor on the first and last s / 2 rows and
    columns (they read padding): exact (`RNPU_BILINEAR=0` keeps them on the
    CPU). Not a model output's: the CPU's own resize costs less than
    converting the int8 one;
  - an int8 elementwise maximum (the EW ALU's) and product (the EW
    multiplier, each input as its integers) of two NPU tensors;
  - PP-LiteSeg's fusion blocks: a channel mean as a 1 x 1 convolution of
    1 / C; a channel maximum as maxima of 16-channel halves down to 16, then
    four rounds of the maximum with a copy whose channels a 0 / 1
    convolution permutes (channel c takes c ^ s); the convolution over the
    four one-channel maps as four convolutions summed; and the gate as a
    convolution of C outputs, its weights repeated, with 1 - gate as the
    same negated (sigmoid(-z) = 1 - sigmoid(z)). PP-LiteSeg runs as one NPU
    segment, its output's x8 resize on the CPU: 19 -> 17 ms (best of 20),
    cosine 0.99615 against float;
    Real-ESRGAN runs on the NPU alone in int8 too: 197 -> 34 ms on one
    core, 19 ms on three, at cosine 0.99836 against float (0.99783 with its
    PReLUs and tail on the CPU); fp16 61 -> 56 ms;
  - a squeeze-and-excitation block (EdgeSAM's RepViT): the mean over a
    map larger than 16 x 16 as means of 4 x 4 (depthwise, stride 4) down to
    one window, and x times its gate per channel as one DPU task whose BN
    stage reads the gate from its tensor (`DpuOpDesc::bn_mul_operand`,
    `DpuOp::bindChannelOperand`). A ReduceMean over the two spatial axes is
    a global average pool. EdgeSAM's encoder went from 183 CPU nodes in 59
    segments to 9 in 2;
  - the transpose of a CPU tensor only it reads into tokens (EdgeSAM's
    decoder takes its image embedding [1, C, H, W] as [1, HW, C]) costs
    nothing: the tensor goes to the NPU as it is;
  - a GELU, SiLU, Mish or HardSwish whose outputs pass what a lookup
    table holds in fp16 (NeuFlow's MLP, in the hundreds) as x times its
    gate: the gate, bounded by 1, from the table in an identity depthwise
    convolution, then times x on the DPU, in real units;
  - fp16 operators on a batch also unroll a MatMul by constant weights and a
    Reshape that keeps the batch as its first axis, so NeuFlow's
    cross-attention MLP runs per frame on the NPU;
  - a per-pixel mask on a channel-first tensor ([1, C, T] by [1, 1, T]),
    like the per-token one; a token tensor times or plus a constant per
    feature; a Reshape between two shapes of one token tensor ([M, K] and
    [1, M, K]) costs nothing;
  - a ViT's patch embedding on the image (kernel == stride, past the NPU's
    stride of 7: Depth-Anything's 14x14): the space-to-depth stem's 2x2
    copy into 12 channels, then a 7x7 stride-7 convolution with the weights
    rearranged.

  Multiplications by all-ones constants and additions of all-zeros ones (a
  fixed-length export's masks) are folded away.

  A LayerNorm exported below opset 17 (mean, subtract, square, mean, add,
  square root, divide or multiply by its reciprocal, scale, shift) becomes
  one LayerNormalization. One over the channels of `[1, C, L]` or
  `[1, C, H, W]` (EdgeSAM's LayerNorm2d, Matcha's encoder) becomes a
  LayerNormalization between two transposes, which cost nothing on the NPU:
  `[1, H, W, C]` and `[1, C, H, W]` are the same NPU tensor.

  New layer options: an fp16 convolution adds or multiplies a second tensor
  in its EW stage (`Conv2dDesc::add`, `add_mul`), runs in bf16
  (`Conv2dDesc::bf16`) or reads one packed fp16 value per pixel
  (`Conv2dDesc::packed_input`); `DpuOp` runs a DPU stage configured register
  by register, a reduction across channels included, converts between int8
  and fp16 (`DpuOpDesc::int8_in`, `int8_out`) and multiplies by a value per
  channel from memory (`DpuOpDesc::bn_mul_pc`); `Activation::kExp`.

  A token sequence `[..., M, K]` is K channels of M pixels on the NPU.
  It converts to and from the CPU without a transpose, and a `Transpose`
  between `[1, M, K]` and `[1, K, M]` costs nothing.

  During a run the CPU work moves to the fast cores and idle worker threads
  spin. Waiting for the NPU between CPU operators otherwise put that work on
  a slow core at a lowered clock under `schedutil`. `RCDL_NPU_SPIN=0` and
  `RCDL_NPU_BIG_CORES=0` turn these off.

  Attention's K and V, the run-time weights of its products, go from the
  CPU's copy straight into the NPU's weight layout in one pass on all cores
  (`Conv2d::weightOrder16`, `weights16`, `syncWeights`; a run-time bias:
  `biasesF32`, `syncBiases`). They used to be
  converted once and then repacked on one thread. That repacking was 116 ms
  of Paraformer's encoder's 508 ms on one core and is 24 ms now. A profile
  (`npu_run --profile-all`) shows it on a line of its own.

  The CPU fallbacks got faster too. A channel tensor's conversion between
  the CPU's float layout and the NPU's int8 or fp16 one runs on all cores,
  a block of pixels transposed at a time (NEON): PP-OCRv4's detector 33.5 ->
  25.5 ms, v5's 34.6 -> 25.6, v6's 72.7 -> 70.6, Depth-Anything (308) 115.4
  -> 110.9, YOLOP int8 104.5 -> 102.2 and fp16 117.8 -> 114.4, NeuFlow 347.5
  -> 331.2 (RK3588S, one core, schedutil; medians of five alternating runs of
  20 each). The token (rows) layout's conversions go by blocks of 32 tokens,
  too, and a softmax splits over every line of its axis, not only the outer
  blocks (NeuFlow's upsampling softmax ran on one core). A transposition
  whose last axis changes goes by 16 x 16 blocks (EdgeSAM's 4096 x 256: 7.9
  ms -> 0.9). Reductions, global pools, slices and the remaining transposes
  split over the outputs (each output still sums its inputs in order), an
  embedding fed as a many-channel image is normalised by blocks, and a
  Reshape shares its input's storage. Outputs are byte-identical in all of
  it. Together, against the runtime before them, five alternating runs (one
  core, schedutil): EdgeSAM's decoder 75.8 -> 47.5 ms and encoder 172.5 ->
  164.9, PP-OCRv6's detector 71.6 -> 57.6, NeuFlow 320 -> 269, Depth-Anything
  (518) 540 -> 515 and (308) 110.6 -> 102.9, Matcha 79.7 -> 76.2; the
  Paraformer encoder and Vocos show no separable change. A
  parallel job splits into four chunks per worker, which claim them as they
  finish: a slow core (an A55, or an A76 the governor has not clocked up)
  takes fewer. A linear Resize is two passes (along the rows, then down
  the columns), and a pool window inside the map skips the border checks
  (PP-LiteSeg's x8 output 12.5 -> 3.5 ms, its 3 x 3 pools 9.7 -> 4-5 ms).
  Elementwise operators run on all cores
  (a broadcast one over rows, each chunk starting from its own row), and a
  Concat or Split whose blocks are a few values (NeuFlow's coordinates: one
  value per row, 248K rows) copies them in a loop instead of a call per
  block, on all cores.

  NeuFlow's cross-attention of its two frames, a MatMul of two batched
  tensors, unrolls per frame and runs on the NPU (339 -> 328 ms on one core,
  248 -> 233 ms on three). On 20 pairs of COCO images and their translation
  its fp16 build is 0.003 pixels from float (end-point error; 0.013 at most).

  The fp16 speech, flow and segmentation models are compiled on real inputs
  (a run of their pipeline on real audio, text and images), not random
  ones: a lookup table's output step and what stays on the CPU for fp16's
  range come from the sample's values. On a real utterance four of
  Paraformer's encoder attentions pass 32768 and stay on the CPU; on random
  ones they had looked safe.

  On the board, under `schedutil`:
  - ArcFace went from 310 ms to 63 ms;
  - YOLOP went from 1.2 s to 0.12 s in fp16 and from 650 ms to 110 ms in
    int8;
  - SigLIP went from 1.5 s to 0.12 s on one NPU core and 0.076 s on three
    (librknnrt's build: 0.18 s and 0.12 s);
  - EdgeSAM's encoder runs in 0.175 s, its decoder went from 0.66 s to
    0.077 s, and Paraformer's decoder from 0.49 s to 0.063 s (0.047 s on
    three cores), at cosine 0.999998 against float on a real utterance;
  - NeuFlow went from 1.39 s to 0.33 s;
  - Depth-Anything (308x308, int8, `--int8-linear`) went from 3.3 s to
    0.125 s on one core, at cosine 0.9998 against float (librknnrt's build:
    0.995);
  - Paraformer's encoder (400 frames) went from 4.6 s to 0.44 s on one core
    and 0.29 s on three (librknnrt's build: 0.46 s and 0.40 s);
  - Matcha's decoder (512 frames) went from 4.1 s to 0.088 s, at cosine
    1.000000 against float, and its encoder runs in 15 ms; Vocos in 23 ms;
  - Real-ESRGAN fp16 is now one NPU submission.
- **Fixed: a float past int32 after scaling quantized to the opposite end**
  (a huge positive value to -128) where the open backend converts a tensor
  for the NPU: it saturates now.
- **Fixed: the open backend's CPU pool took one job at a time without
  saying so.** A second thread's job posted over a running one crashed its
  workers (the asynchronous video pipeline's stages, once their tensor
  conversions went to the pool). A caller that finds the pool busy runs its
  job on its own thread.
- **Fixed: an open-NPU convolution over the whole input's width writing
  fewer output columns** (a column band of factors per column) skipped no
  output columns at each line's end.
- **Fixed: an open-NPU deconvolution with an odd number of output
  channels.** The NPU's DECONV mode writes them wrong (3 and 7 are; 4, 6,
  8, 12, 16, 20 and 24 are exact, int8 and fp16). `Conv2d` adds a zero
  channel, which lands in the padding of the same output atom.
- **Open NPU backend: zero-copy image input through the Engine.**
  `Engine::inputFd()` returns the dma-buf of an `.rnpu` model's image
  input. RGA then writes a frame straight into the memory the NPU reads.

- **Open NPU backend: the compiler quantizes better than min / max.**
  These are compile-time options, chosen per model:
  - `--calib-method mse` sets each activation's range to the one of least
    uint8 quantization error on its histogram.
  - `--bias-correct N` removes the mean error that quantization adds to each
    convolution's output, channel by channel:
    1. It simulates the planned int8 network in onnxruntime. Every tensor
       the NPU holds in int8 is fake-quantized with its scale and zero point,
       and every NPU convolution gets its int8 weights.
    2. It measures each convolution's mean output error per channel over N
       calibration inputs and subtracts it from the bias.
    3. It works layer by layer, each convolution depth measured with the
       ones before it corrected. Correcting all at once diverges.
  - `--sensitivity N` ranks the NPU operators by what keeping each one in
    float would buy.

  On the board, PP-OCRv5's text detector goes from cosine 0.934 to 0.980
  against the float model (librknnrt's build: 0.905). RetinaFace goes from
  0.986 to 0.989, its scores on a hard false-positive candidate now match
  the float model's, and it ships as int8 again: 3.1 ms per frame, where
  the fp16 build it needed took 17 ms. `docs/OPEN_NPU.md` describes the backend's
  architecture, the compiler and its quantization options, debugging, the
  measured hardware rules, and how to extend it.
- **Open NPU backend: every model in the registry runs without librknnrt.**
  All 47 models `scripts/fetch_models.sh` lists compile with `scripts/rnpu`
  and run through `Engine` on the open backend (`RCDL_OPEN_NPU=1` swaps each
  `.rknn` for the `.rnpu` beside it): the int8 detectors, segmenters, pose,
  OCR and super-resolution models, the fp16 ones, the ViT / SAM / SigLIP /
  Depth-Anything transformers, NeuFlow and every speech graph. Against the
  float model each is at least as close as librknnrt's own build on the same
  input (fp16 and CPU graphs at cosine 0.9999 or better; YOLOP int8, for
  one, 0.9952 on its drivable-area mask against librknnrt's 0.9932).
  On an RK3588S board (vendor kernel 6.1.118, rknpu 0.9.8) the whole board
  test suite passes on the open backend as it does on librknnrt 2.3.2: 746
  passed, 8 skipped, each way. Where an int8 build cannot match the float
  model, the model is built as fp16 or keeps the layer on the CPU.
  What it took:
  - fp16 convolutions over channels whose row no longer fits one convolution
    buffer line (2048 64-byte entries: a 1x1 over 1024 channels, 80 wide)
    run in column bands, as the vendor runtime does; they were silently
    wrong.
  - Weights streamed through the convolution buffer are no longer shared
    across the three cores (the result changed from run to run).
  - A task of more than 52 input rows (a narrow 16-channel map fits 64 in a
    bank) wrapped the convolution buffer's row ring (FEATURE_GRAINS): its
    first output rows came out wrong, differently each run. The ring now
    holds the task's rows and the kernel's, as the vendor runtime sets it.
  - A max pool larger than 5x5 at stride 1 compiles to a cascade of 5x5
    pools, exactly equal (YOLOP's 13x13 pool hung the NPU).
  - int8 LeakyReLU runs in the DPU's BN stage as a PReLU, bit-exact, in
    place of the lookup table.
  - Memory: the CPU tensors share one arena by lifetime and constants stay
    where the file put them (the Paraformer encoder's load drops from
    3.4 GB to 0.6 GB), and a layer allocates buffers of its own only when it
    runs unbound (a 640x640 layer held 13-50 MB of NPU memory it never used).
  - The compiler gains `--equalize` (cross-layer equalization), `--float-outputs`,
    `.npz` samples for models with several inputs, and keeps on the CPU any
    fp16 tensor the sample drives past half of fp16's range.
  - `Engine` shows an int8 model's float input as uint8 unless it is in
    `float_inputs`, as librknnrt does, and names inputs as the ONNX model does.
  - Debugging: `RCDL_NPU_POISON=1` fills the CPU arena with NaN before each
    run and names the first operator that reads what it never wrote.
- **Open NPU backend: any ONNX model, compiled by RCDL's own compiler and
  run as a graph of NPU segments and CPU operators.** `scripts/rnpu`
  (`PYTHONPATH=scripts python3 -m rnpu model.onnx out.rnpu ...`) fixes the
  input shapes, runs the model once in onnxruntime to learn every tensor's
  shape, folds everything the static shapes make constant (Shape and all
  that hangs off it, BatchNormalization into the convolution before it), and
  places each operator: int8 on the NPU where it can run there
  (convolutions with their ReLU, sigmoid, SiLU and residual addition fused,
  max pools, global average pools, additions, nearest x2 upsampling,
  concatenation and splitting along channels as views of one buffer), on the
  CPU in float32 otherwise, converting tensors where the two meet. The input
  contract is rknn-toolkit2's (an image input fed NHWC, u8 or float32, with
  its mean / std inside the model), so a compiled model stands in for its
  `.rknn`. Quantization comes from the model's QDQ nodes (onnxruntime's
  static quantization; the ReLUs its quantizer folds into a zero point are
  put back) or from RCDL's own calibration (min / max or percentile) on a
  list of images. `rcdl::npu::Model` (`include/rcdl/npu/model.h`) loads the
  result (`.rnpu` format 3), every shape static, the CPU operators
  (`src/npu/cpu_ops.cc`: about 80 ONNX operators, elementwise with
  broadcasting, reductions, softmax, normalizations, MatMul / Gemm / Conv /
  ConvTranspose on a blocked, threaded GEMM, pools, the data-movement
  operators, Resize, GridSample, LSTM / GRU) built once at load time.
  `examples/npu_run` runs one on `.npy` inputs and `python3 -m rnpu.check`
  compares it with onnxruntime. Measured on the board (RK3588S, BSP kernel
  6.1.118, rknpu 0.9.8): ResNet-18, Real-ESRGAN Compact, OSNet and
  Depth-Anything-V2-Small compiled for the CPU alone reproduce onnxruntime
  (cosine 1.000000); compiled for int8, ResNet-18 runs as one NPU submission
  and YOLOv8n as three, both against the float model at the cosines int8
  gives (0.9995; 0.983 to 0.9997 per output).
- **Open NPU backend, first step (experimental): one quantized convolution
  on the RK3588 NPU without librknnrt.** `rcdl::npu::Device` / `Buffer` talk
  to the rknpu DRM driver directly (allocation, cache sync, task submission);
  `rcdl::npu::Conv2d` compiles a per-tensor uint8 convolution (any kernel
  size, stride, padding, depthwise, channel counts that are not multiples of
  16 or 32, inputs that need several tasks) into NPU register commands and
  runs it. The tiling, weight packing and register sequence are ported from
  Mesa's rocket driver (MIT; notice in `src/npu/conv.cc` and the register
  database `src/npu/registers.xml`); `scripts/gen_npu_regs.py` generates
  `src/npu/regs.h` from that database. `examples/npu_conv_probe` checks 21
  shapes, up to the 640×640 first layer of YOLOv8n, against a CPU reference:
  every output byte equals the requantization the hardware is programmed
  with (round half up), on all three cores, and alongside librknnrt in the
  same process or another one. Configure with `-DRCDL_NPU_ONLY=ON` to build
  just this part, with no librknnrt, RGA, MPP or Python. Not yet wired into
  `Engine` or the pipelines.
- **Open NPU backend: the first layer reads the image itself.**
  `Conv2dDesc::pixels` (`PixelInput`) makes a convolution take interleaved
  8-bit pixels (RGB888, RGBA8888 or RGBX8888, rows any whole number of
  pixels apart) and normalise
  them, `(x - mean) / std` per channel, in the NPU's input converter, the way
  the vendor runtime feeds a model's first layer: no CPU pass over the image,
  and on the YOLOv8n 640×640 stem the NPU time drops by about half against
  padding three channels to sixteen. `Buffer::import()` / `Buffer::exportFd()`
  move frames between the NPU and other devices as dma-bufs, and
  `Conv2d::bindInput()` points a compiled convolution at one in place.
  `examples/npu_rga_probe` runs the chain on a mainline kernel: the V4L2 RGA
  driver converts an NV12 frame into memory the NPU exported, and the NPU's
  first-layer output is bit-exact against a CPU reference on what RGA wrote.
  `scripts/npu_regcmd_decode.py` turns register-command dumps into register
  and field names, and diffs two of them.
- **Open NPU backend on the vendor kernel.** On an RK3588S board with the
  vendor BSP kernel (rknpu 0.9.8), `npu_conv_probe` passes all 32 cases on
  all three cores, including while librknnrt runs a detector on all three
  cores in another process. That driver imports dma-heap buffers (`system`,
  `system-dma32`, the uncached heaps, `cma`), so the NPU reads a frame RGA or
  the decoder wrote in place. The probe's `dmabuf` cases now take their frame
  from a dma-heap (`--heap`, default `system`), then a udmabuf, then an
  NPU-exported buffer, and say which one ran. `examples/npu_rga_probe` gains a
  librga backend (`--rga librga`, the default where `/dev/rga` exists) and
  `--frame import|export`. librga converts a 1280×720 NV12 frame into a
  640×640 RGB888 or RGBX buffer that the NPU imports or exported, and the
  first-layer output is bit-exact against a CPU reference either way. At a
  fixed 800 MHz NPU clock, the pixel-input 640×640 stem takes about 1.38 ms
  of NPU time, against 1.56 ms for librknnrt 2.3.2 running the same layer.
- **Open NPU backend: the convolutions ResNet18 is made of.** Weights larger
  than the convolution buffer are streamed through it, as a 3×3 512→512
  layer's 2.36 MB needs. Inputs can be as short as one row, so the classifier
  runs as a 1×1 convolution and global average pooling as a 7×7 depthwise.
  Weights can be quantized per output channel (`Conv2dDesc::weight_scales`,
  `weight_zero_points`). A ReLU can be fused into the convolution, and so
  can a residual addition (`Conv2dDesc::add`, Conv + Add + ReLU) that reads
  the other tensor in place. `Conv2d::bindOutput()` and `bindAddend()` keep
  tensors in NPU memory from one layer to the next. `npu_conv_probe` checks
  59 cases, bit-exact on all three cores. The hardware rounds half up in the
  per-channel multiplier and the output converter, and half to even in the
  addend's converter.
- **Open NPU backend: max pooling, and whole networks in one submission.**
  `rcdl::npu::Pool2d` runs max pooling on the NPU's pooling unit (PPU).
  Padding takes no part in the maximum, as in ONNX. `rcdl::npu::Program`
  chains the tasks of any number of layers (`Conv2d::commands()`,
  `Pool2d::commands()`) into one NPU submission with every tensor left in NPU
  memory, the way the vendor runtime runs a network. `examples/npu_layer_probe`
  checks five pooling shapes and a seven-layer ResNet-style chain: a
  pixel-input first layer, a max pool, a basic block, and a downsampling
  block whose shortcut carries the addition. It is bit-exact at every layer
  on all three cores.
- **Open NPU backend: ResNet18 end to end, without librknnrt.**
  - `scripts/npu_compile.py` compiles a QDQ ONNX model, as onnxruntime's
    static quantization writes it, into an `.rnpu` file. It fuses
    Conv + ReLU and Conv + Add + ReLU, folds the input normalisation into the
    pixel-input first layer, and maps global average pooling and Gemm onto
    convolutions.
  - `rcdl::npu::Network` loads the file and runs the whole network as one NPU
    submission, with every tensor left in NPU memory.
  - `examples/npu_classify` runs it over a file of images.
  - `model_zoo/npu_open/` holds the ResNet18 export, quantization and
    evaluation scripts.

  On 3,925 Imagenette validation images (1000-way ImageNet), ResNet18 int8
  scores 78.19% top-1 against the float model's 77.99%, and librknnrt 2.3.2
  scores 77.76% on the same ONNX. NPU time is 3.94 ms per image against
  librknnrt's 3.90 ms (NPU at 1 GHz).
- **Open NPU backend: ResNet18 in 3.14 ms, 20% under librknnrt.** The
  compiler runs a stride-2 first layer with a kernel of 5 or more as a 2×2
  space-to-depth copy of the image (3 → 12 channels) followed by a stride-1
  convolution, which computes
  the same integers: the ResNet18 logits are bit-identical on every
  validation image. The image's 3 channels fill only 3 of the 16 lanes the
  convolution engine reads per pixel; 12 fill most of them, and the first
  layer drops from 1.31 ms to 0.64 ms. `--no-stem-s2d` keeps the plain
  layer. A convolution whose padding is as tall as its kernel no longer
  loses its later row tasks.
- **Open NPU backend: a max pool fused into the convolution before it,
  ResNet18 in 2.94 ms (25% under librknnrt's 3.90 ms).**
  `Conv2dDesc::max_pool` runs the pool in the convolution's own task, on the
  output as it leaves the DPU, so that output never goes to memory.
  `rcdl::npu::Network` fuses a max pool that alone reads a convolution's
  output whenever the convolution fits one task (`npu_classify --no-fuse`
  keeps them apart). The DPU's output mode is two enables: one sends the
  output on the fly to the pooling unit, the other writes it to memory. On
  ResNet18 the fused first layer takes no longer than the convolution alone,
  and the logits stay bit-identical.
- **Open NPU backend: sigmoid and SiLU, element-wise addition, nearest
  upsampling.** `Conv2dDesc::activation` runs a sigmoid or SiLU in the
  DPU's lookup table, fused into the convolution (the vendor runtime's
  ConvExSwish). The tables are RCDL's own, sampled over [-8, 8]. A
  `Program` loads one with a task of its own before the first convolution
  that needs it, and every layer with the same function shares it.
  `rcdl::npu::Add` adds two tensors in place (a residual that comes after
  an activation, like YOLO's C2f bottleneck). `rcdl::npu::Upsample` doubles
  a tensor through the DPU read DMA's unpooling. Measured on the board:
  table interpolation rounds down, the BN-stage multiply rounds half up,
  and the output converter rounds half to even, which only shows when a
  value lands exactly halfway. `npu_conv_probe` (65 cases) and
  `npu_layer_probe` (16) are bit-exact on all three cores.
- **Open NPU backend: YOLOv8n end to end, without librknnrt, 25% under
  librknnrt's time at librknnrt's accuracy.**
  - `scripts/npu_compile.py` (`.rnpu` format 2) compiles the rknn_model_zoo
    export of YOLOv8: SiLU (Sigmoid + Mul) and sigmoid fused into their
    convolutions, residual additions after an activation as `Add` layers,
    nearest upsampling, and the SPPF max pools. Concat and Split cost
    nothing: their inputs and outputs are channel slices of one buffer, and
    the tensors they join share one quantization. A bias is requantized when
    that changes its convolution's input scale. Sigmoid outputs keep the
    full [0, 1] range (scale 1/255) whatever the calibration saw. The
    score-sum branch (ReduceSum, Clip) runs as a 1×1 convolution.
  - `rcdl::npu::Network` loads networks with several outputs and tensors
    that are slices of one buffer. `examples/npu_infer` writes every output
    of every image, and can dump every tensor of the first one.
  - A stride-1 max pool too wide for the pooling unit (YOLO's 5×5 on a
    20×20 map) runs as balanced column tasks instead of hanging the NPU.
  - `model_zoo/npu_open/yolov8/` prepares letterboxed COCO images,
    quantizes with onnxruntime (percentile calibration) and scores the
    board's outputs with pycocotools.

  On 500 COCO val2017 images YOLOv8n scores 0.3998 mAP50-95 (float 0.4001,
  librknnrt 2.3.2 0.3941). It runs as one NPU submission of 165 tasks;
  librknnrt runs it as 50. NPU time is 12.6 ms per image against
  librknnrt's 16.1–19.3 ms (RK3588S, NPU core 0 at 1 GHz, CPU governor
  `performance`).
- **Open NPU backend: narrow layers pack two rows into 32 channels; YOLOv8n
  in 11.0 ms on one core and 4.25 ms on three.**
  - The NPU computes 32 channels at a time, so a 16-channel output costs as
    much as a 32-channel one. Read with a line stride of two rows and a
    channel-surface stride of one row, a 16-channel tensor is a 32-channel
    tensor of half the height, in the same bytes.
  - `Conv2dDesc::pack_rows` (on by default) runs a convolution with a
    narrow output (16 channels or fewer) as the equivalent convolution over
    that view: 32 channels, half the rows, a taller kernel and stride, the
    weights rewritten when it is built, the tensors untouched. A narrow
    input is packed along with it. YOLOv8n's 3×3/2 stem becomes a 5×3
    kernel with a vertical stride of 4; the C2f bottleneck's 16→16 3×3
    layers become 32→32 3×3.
  - The DPU writes the second 16 channels one row down: a surface stride of
    one row, and a one-row notch after each line.
  - The convolution engine reads a packed input in its feature DMA's
    GROUP_LINE_OFF mode (measured). By default the DMA fetches lines in
    groups of four that must be contiguous, and its line stride steps from
    one group to the next. In that mode the line stride is per line, and
    the surface stride counts from the end of the first line. The vendor
    runtime uses the mode to read a narrower window of a tensor.
  - An input packed on its own does not pay, so the output decides. A
    16→32 stride-2 SiLU layer went from 694 to 712 µs: its DPU output is the
    bound either way.
  - `Conv2d` also takes non-square kernels and different strides across and
    down (`Conv2dDesc::stride_h`).
  - Measured on an RK3588S board (rknpu 0.9.8, NPU at 1 GHz, DDR at
    2112 MHz, CPU governor `performance`):
    - On one core, YOLOv8n's stem drops from 1834 to 1014 µs, and each
      16-channel 3×3 layer from 440 to 241 µs.
    - The whole network drops from 12.27 to 11.03 ms on one core, and from
      4.66 to 4.25 ms on three.
    - librknnrt 2.3.2 under the same clocks takes 16.1–16.7 ms, and
      16.2–16.4 ms in its three-core mode.
  - Outputs are bit-identical to the plain layout: 500 YOLOv8n images, on
    one core and on three.
  - `npu_conv_probe` compares every packed case byte for byte with the same
    convolution unpacked. `--no-pack` runs every case plain, and
    `npu_infer` and `npu_classify` take it too.
  - The DDR clock scales on demand, and that spreads NPU times. Earlier
    numbers in this log left it free.
- **Open NPU backend: the three NPU cores share operands and keep in step
  in hardware; a whole network runs as one job. YOLOv8n in 4.7 ms, ResNet18
  in 1.45 ms on three cores.**
  - CNA_CONV_CON2 bits 28..30 (reserved in the register database) make core
    0 fetch an operand for all three cores (measured). The value 0x20 shares
    the weights: cores 1 and 2 pointed at all-zero weights still compute
    exactly. The value 0x50 shares the input.
  - A convolution split by rows now shares its weights, and one split by
    output channels its input. Each core gets the same number of tasks, and
    every core reads each shared operand once.
  - The cores' k-th shared tasks run together: none goes past one before
    every core has reached its own, input reads included. That barrier lets
    a whole network run as one job of the three cores, with no return to the
    driver between layers.
  - Layers that cannot share wait behind a barrier of their own: a tiny
    shared 1x1 convolution on each core. That covers additions, pools,
    upsampling, and convolutions whose output cannot be split evenly. So do
    convolutions with a fused addend: the DPU's read DMA does not wait at
    the barrier, and a core read addend rows another core had not yet
    written (5 runs in 1,000 on ResNet18 before this).
  - The vendor runtime uses the same bits, with the same split rules. It
    runs ResNet18's 19 middle convolutions as one job this way.
  - Measured on an RK3588S board (rknpu 0.9.8, NPU at 1 GHz, CPU governor
    `performance`):
    - YOLOv8n drops from 5.8 ms to 4.69–4.80 ms. librknnrt's own three-core
      mode takes 16.3 ms.
    - ResNet18 drops from 1.82 ms to 1.44–1.46 ms. librknnrt's own
      three-core mode takes 1.93–2.02 ms.
  - Outputs are bit-identical to one core: 500 YOLOv8n images, 3,925
    ResNet18 images, and every intermediate tensor over 4,000 ResNet18 and
    300 YOLOv8n runs.
  - `npu_layer_probe --core 3` checks both kinds of sharing and the barrier.
  - A job that hangs can leak the driver's NPU address space. The test board
    needed a reboot after deliberately hung experiments.
- **Open NPU backend: weight-heavy convolutions split across the cores by
  output channels; ResNet18 on three cores in 1.82 ms, level with
  librknnrt's 1.79 ms.**
  - Split by rows, each core reads all the weights. A convolution whose
    weights are larger than its input, or whose output has fewer than three
    rows, now gives each core a run of whole 32-kernel groups instead, at
    full height. ResNet18's 3x3 512-channel convolutions drop from 249 µs to
    112 µs each, and its classifier runs on all three cores.
  - The vendor runtime makes the same choice for ResNet18: rows for layer1,
    output channels for layer3 and layer4.
  - Outputs stay bit-identical, on 3,925 ResNet18 images and on 500 YOLOv8n
    images (YOLOv8n's time does not change: 5.8 ms).
- **Open NPU backend: every layer split across all three NPU cores; YOLOv8n
  in 5.8 ms, ResNet18 in 2.25 ms.** `kAllCores` (`--core 3` in the
  examples) builds a layer, a `Program` or a `Network` for all three cores.
  - Convolutions and additions split their output rows into three bands, one
    per core.
  - Max pools and upsampling split their 16-channel surfaces. The pooling
    unit mishandles bands shorter than it expects: a 4-row band of a 3x3/2
    pool hangs it, and a 6-row band under a 7x7 window writes past the
    tensor.
  - Each layer runs as one job of the three cores. `Device::submitAllCores()`
    queues the jobs without waiting, and the driver starts each one only
    when all three cores have finished the one before. A network therefore
    goes from layer to layer without returning to the CPU, and the call waits
    only on the last job.
  - A core with nothing to do in a layer runs a no-op task. A job for one
    core, queued after a job for three, would start as soon as that core is
    free.
  - Each core loads its own lookup table and reloads its own weights.
  - On an RK3588S board (rknpu 0.9.8, NPU at 1 GHz, CPU governor
    `performance`), YOLOv8n drops from 12.66 ms to 5.81 ms, against
    librknnrt's 16.1–19.3 ms. librknnrt's own three-core mode runs it in
    16.3 ms, because it keeps every convolution that loads a table on one
    core. ResNet18 drops from 2.98 ms to 2.25 ms: its small late layers stream
    their weights, and every band streams all of them.
  - Outputs are bit-identical to one core: all 500 YOLOv8n evaluation
    images, and all 3,925 ResNet18 images.
  - Queuing 77 jobs takes CPU time. Under the `schedutil` governor YOLOv8n
    takes 8.9 ms per image.
- **Open NPU backend: a per-layer profile of the chained network.**
  `Network::profileChain()` (`npu_classify --profile-chain N`) times what
  each layer adds to the chain: the driver's time for layers 0..i, minus
  that for layers 0..i-1. Timing each layer in a submission of its own
  (`--profile`) charges it a submission and a table load. That made
  YOLOv8n's layers sum to 30.6 ms against 12.6 ms for the network. The
  chained profile sums to 12.56 ms. `Program::lastHwUs()` and
  `Network::lastHwUs()` give the driver's own time for a submission, and
  `npu_infer --repeat` prints it.
- **Open NPU backend: a lookup table loaded in the middle of a submission
  corrupted results.** Submissions used the driver's ping-pong mode, in
  which the command processor fetches the next task while one still runs.
  Registers have two groups, so that is safe for them. A table load is not
  safe: it writes the table itself, and so rewrote it under a layer still
  using it. Submissions now run without ping-pong, as the vendor runtime's
  do, and a table can be loaded anywhere in a chain. Measured speed is the
  same within noise. `npu_layer_probe` checks chains that switch tables
  (SiLU, sigmoid, back to SiLU) against each layer run alone.
- **Open NPU backend: a chained task whose register list has an odd length
  hung its submission.** The previous task's tail told the command
  processor to fetch one register pair too few, so the processor never
  reached that task's operation enable. The amount now follows the driver's
  formula.
- **`npu_run --profile`** reports each step's median over the repeats (the last
  32), not the last repeat's time: one run's step can be a large outlier (a
  12 ms Add where the others take 0.2 ms).
- **Engines of the open backend spread over the NPU's cores.** An engine
  whose core was left to the library (`NpuCore.AUTO`) ran on core 0, and so
  did every other, however many there were: three engines at once gave 81
  YOLOv8n frames a second where a core each gives 218. The engine now takes
  the core with the fewest engines of its process (the first still core 0),
  and three AUTO engines give 216 (YOLO11n 69 -> 187, ResNet18 341 -> 950;
  RK3588S, default governors).
  `Engine.assigned_core` says which. The choice is made when the engine is
  made, and only within a process.
- **Wide linear layers are split by input columns** (fp16 builds; `RNPU_WIDE=0`
  turns it off). A layer of 1536 columns or more had its weights read again for
  every few tokens, as they do not fit beside its input in the NPU's buffer;
  groups of about 512 columns keep theirs, and their results are added. One
  core, RK3588S, fixed clocks: Paraformer's encoder 434.8 -> 377.0 ms and
  decoder 62.9 -> 55.6, SigLIP 124.3 -> 90.9. The outputs' cosine to the float
  model is unchanged (SigLIP 0.999955 -> 0.999951).
- **Open NPU backend: linear layers that onnxsim wrote as Gemms are linear
  layers on the tokens again** (fp16 builds): the activation is fused, a wide
  layer's weights are split, and nothing goes to the CPU between. Vocos 20.1 to
  12.6 ms, Matcha's decoder 73.7 to 67.9 (RK3588S).
- **Open NPU backend: an int8 model's output activation by itself is looked up
  on the CPU** as its integers come over, instead of an NPU convolution of its
  own: YOLOP's two sigmoids over 640 x 640 x 2 took 13.9 ms each, 94.5 to 64.1
  ms in all (RK3588S).
- **Open NPU backend: YOLOv5's Focus (four Slices by 2 and a Concat before a
  convolution) is compiled as one convolution of stride 2 in int8 builds**, so
  the NPU reads the image itself: YOLOP 98.1 to 94.9 ms.
- **Open NPU backend: int8 operators between two NPU tensors run as a table**
  of 256 integers per channel (an Add of constants per channel, a
  BatchNormalization, an activation), and a bias before an activation joins its
  table: the same integers, computed by the same kernels. PP-OCRv4 and v5's
  detectors 23.4 to 20.6 ms (RK3588S).
- **`RCDL_NPU_KEEP_AWAKE=1`**: a thread of idle priority keeps the CPU that takes
  the NPU's interrupts from its deep idle state while a model runs. Models in
  many NPU segments wait for an interrupt after each: the keyword spotter 8.6 to
  5.9 ms, OSNet 3.9 to 2.9 (medians, RK3588S, performance governor). Off by
  default: it takes a CPU's idle time while a model runs.
- **fp16 on the open backend: operators the NPU has no unit for, written with
  the ones it has.** Dilated and grouped convolutions, transposed ones of any
  kernel at strides of 1, 2, 4 and 8, padded average pools, linear Resizes by 2,
  Pads of edges and reflections, slices along rows and columns, LRN, a Max or
  Min of two maps, Where, Mod, reductions, Trilu, a softmax over channels, the
  elementwise functions in a table, and more. A rewriting is kept only if the
  NPU takes all of it and nothing that ran there moves to the CPU. By default
  those that take at most a tenth longer than the CPU's own operator (measured
  over maps of 40 to 160 pixels a side, RK3588S); `RNPU_LEGAL=all` also takes the slower ones
  and `0` none. Of 463 models of one operator with random shapes and parameters
  (101 operators), 299 ran wholly on the NPU and were right by default, 393 with
  all (94 operators); 134 cases are kept in `tests/test_rnpu_npu_nodes.py`. Hardmax,
  ArgMax and ArgMin over channels too, with `RNPU_LEGAL=all` (ties go to the
  first), LSTMs and GRUs step by step (forward, one sequence, no initial state)
  and GatherElements by constant indices.
- **The open backend runs 129 of the 172 operators ONNX's own node tests cover
  in full, and 1307 of the 1488 tests that apply** (91 and 783 before), on its
  CPU kernels. Operators the standard defines by others (Attention,
  RMSNormalization, RotaryEmbedding, GroupNormalization, the losses, ...) are
  expanded; new are TopK, ScatterElements, ScatterND, GatherND, OneHot, Einsum,
  LRN, CumProd, Det, ReverseSequence, MaxUnpool, BitShift and the bitwise ones,
  QuantizeLinear and DequantizeLinear as operators of their own, the integer
  convolutions and products, pooling over three dimensions and Sum, Max, Min and
  Mean of any number of inputs. `tests/test_rnpu_onnx_nodes.py` keeps them so.
- **A Pad by nothing is dropped, and an elementwise operator after an int8
  tensor is looked up** (open backend). torch exports an AveragePool with a Pad
  of no rows or columns: OSNet had two, copied on the CPU and cutting the NPU's
  segments there (5.16 -> 2.92 ms, the same bits). A one-input operator (Sigmoid,
  HardSigmoid, ...) that alone reads an int8 tensor converted for the CPU is a
  table of its 256 values, looked up as the tensor comes over, the same bits;
  `RCDL_NPU_NO_TABLE=1` turns it off.
- **Attention's K and V reach the NPU without a pass through floats.** The
  open backend read them as the CPU's floats, converted from the NPU's fp16 and
  back, to write them as a convolution's weights. A K or V that only the NPU
  reads now goes from the NPU's tensor to the weights, the same bits: eight
  models are 2-9 % faster (Paraformer's encoder 359.4 -> 339.8 ms, its decoder
  56.7 -> 51.8, EdgeSAM's decoder 48.5 -> 44.6, Matcha's encoder 9.1 -> 8.4; one
  core, RK3588S, fixed clocks) and all 49 builds' outputs are bit for bit the
  same. `RCDL_NPU_NO_DIRECT=1` turns it off.
- **Attention scores that are large only below zero run on the NPU** (fp16). The
  compiler kept every tensor past 32768 on the CPU; a score of -59546 gives its
  key probability zero whatever its value, and only a large positive one
  overflows. Four of Paraformer's encoder's fifty layers had their attention on
  the CPU for it: 379.0 -> 359.4 ms. Inputs scaled up to five times, noise and
  constants give no NaN, and the same cosine as before.
- `npu_run --profile-segment N`: the time of each operator of an NPU segment,
  from running its first k operators.
- **YOLO11n's and YOLO26n's attention runs on the NPU** (`--int8-linear`): the
  compiler rewrites the PSA block (the convolution that makes Q, K and V of
  both heads has its channels reordered so each is one run, the values
  unchanged) as the attention over tokens the planner takes. Test images
  (4,409 of COCO val2017): AP unchanged (yolo11n -0.0001, 95 % interval
  -0.0009 to +0.0009; yolo26n +0.0002, -0.0015 to +0.0016). One core, five
  alternating runs: 18.3 -> 15.6 ms and 22.6 -> 16.5 ms.
- **`--pc-outputs`: a step and zero point per channel for an int8 convolution
  whose output only the CPU reads**, folded into the channel multipliers and
  the bias, and undone on the CPU; the convolution stays int8 on the NPU.
  YOLOv8n-pose uses it: its keypoints' and box's outputs shared one step.
  Test images (4,409): AP 0.4804 -> 0.4924 (+0.0120, 95 % interval +0.0100 to
  +0.0139), at no measurable time.
- **YOLOv8n is quantized by this compiler** (percentile ranges, 20 calibration
  images) instead of an external QDQ model. No test set was left unused for
  it: on the 451 dev images outside the QDQ model's calibration set it scores
  -0.0027 AP against that model (95 % interval -0.0070 to +0.0020); the
  MSE-range build, on 4,235 such test images, -0.0015 (-0.0025 to -0.0004).
- **The open backend's ResNet18 is quantized by this compiler** (MSE ranges,
  20 ImageNet calibration images) instead of an external QDQ model calibrated
  on 200 Imagenette training images. On the 3,925 labelled Imagenette
  validation images (1000-way, a tie at the maximum shared equally between
  the classes): top-1 78.25 % against the QDQ build's 78.22 % (difference
  +0.03 points, 95 % interval -0.24 to +0.32), float 77.99 %, librknnrt 77.86 %
  from the same ONNX. Differences this small are not a gain.

- **Open NPU backend, fp16: a large fully connected layer the CPU runs reads
  its weights in fp16** (converted once at load): half the memory traffic of a
  layer that only streams them. ArcFace R50 (its 25088 -> 512 layer, 51 MB of
  fp32 weights) runs in 20.7 ms instead of 21.6 (RK3588S, fixed clocks, one
  core); its embeddings of 150 faces stay as close to the float model's.
  `RNPU_W16=0` keeps fp32 weights.

- **`--int8-gates`: an int8 build's squeeze-and-excitation products by their
  gate on the NPU** (through fp16 and back), instead of the CPU, where the maps
  are large enough for the round trip to cost more than the extra rounding.
  PP-OCRv4's detector, whose RSE blocks gate maps of up to 96 x 120 x 120,
  runs in 19.5 ms instead of 20.7 (RK3588S, fixed clocks, one core) and
  in 9 NPU segments instead of 18; its 0.3 masks agree with the default
  build's on 99.9 % of the pixels and find the same number of text regions.

- **`--lut-once` (fp16): the lookup table loaded once a run.** The NPU's
  table holds one function at a time, and a model that alternates hard swishes
  and squeeze-and-excitation gates reloaded it before nearly every layer. With
  the option a small hard sigmoid runs without the table (the EW stage's
  minimum with ones, then its ReLU: `Conv2dDesc::add_min`) and every hard
  swish shares one table step. PP-OCR's fp16 direction classifier goes from
  125 to 103 NPU tasks and from 0.90 to 0.86 ms (RK3588S, fixed clocks), its
  predictions the same on all 160 test images.

- **`--npu-until TENSOR`: the NPU takes a model's head, the CPU the rest.**
  Every NPU segment costs a submission and an interrupt; a streaming keyword
  spotter whose many small operators cut its NPU work into 94 segments ran
  slower than on the CPU alone. With its convolutional front end on the NPU
  and the encoder on the CPU it runs in 4.7 ms instead of 9.2 (RK3588S, fixed
  clocks, one core), its outputs as close to the float model's.

- **`--int8-se16`: an int8 build's squeeze-and-excitation blocks in fp16 on
  the NPU.** The block's input goes to fp16 on the NPU, its mean, the gate's
  two small convolutions and hard sigmoid and the product are computed in
  fp16, and the result is quantized once, where the CPU's float product was
  quantized before: the map no longer goes to the CPU and back, and the gate
  is not quantized. PP-OCRv6's detector runs in one NPU segment and in 52.8 ms
  instead of 55.6 (RK3588S, fixed clocks, one core); on 120 synthetic pages of
  known text its F1 (0.865) and end-to-end character error rate (8.4 %) are
  as good as the default build's.

- **`--fp16-ops N`: mixed precision for int8 builds.** The compiler ranks the
  NPU's convolutions by how much accuracy a float copy of each would buy
  (leave-one-out in a fake-quantized simulation, as `--sensitivity` prints)
  and computes the first N in fp16 between their int8 input and output: no
  weight quantization and an fp16 sum there, the tensors around them as they
  were.

- **Open NPU backend: models cut like rknn-toolkit2 does, and every input as
  declared.** `--inputs` / `--outputs` compile the part of a model between
  two sets of tensors (a decoder's noise as an input in place of its
  `RandomNormalLike`, a detection head cut before its TopK);
  `--plain-inputs` feeds 4-D state and cache tensors as the model declares
  them; a calibration list may name one file per input on a line.
  `--fix-input NAME=V` holds an input at a constant: a length that must
  equal the padded size (SenseVoice-Small's, whose mask comes from
  `Range(0, length)`), so the shapes it makes are static.
- **`--gate-step-max STEP`: precise GELU / SiLU where their outputs are
  large.** The NPU's lookup table truncates its interpolated outputs to whole
  steps, and a table whose outputs reach the hundreds needs coarse steps: a
  bias every later sum adds up. Past STEP the activation is computed as x
  times its gate (a bounded table in fine steps, the product on the DPU).
  MobileSAM's encoder: cosine to the float model 0.99888 → 0.99991, two
  more operations per activation.

- **`AudioTagger`: what is in a recording** (EfficientAT mn10_as, AudioSet's
  527 classes: speech, music, animals, alarms, ...), on the open NPU backend
  in fp16, about 17 ms for 10 s of audio. Its front end is EfficientAT's own,
  rewritten (pre-emphasis, centred STFT, Kaldi mel, log), within 2.2e-5 of
  the original; 16 kHz audio is upsampled by 2 with a windowed sinc. On
  AISHELL-1 clip 1 its probabilities are the float model's to 0.002 (Speech
  first, 0.81).
- **Metric depth in metres**: Depth Anything V2 Metric Small, indoor (up to
  20 m) and outdoor (up to 80 m), on the open NPU backend in fp16, through
  `depth_estimator(normalize=False)`. The outdoor build matches the float
  model on `bus.jpg` to cosine 0.999999 (median relative error 0.09%).
- **`FaceLiveness`: is it a live face or a photo?** (MiniFASNet V2 and V1SE,
  Silent-Face-Anti-Spoofing), on the open NPU backend in fp16, about 1.2 ms
  a model: each sees the face box widened 2.7x / 4.0x as the original
  crops it, the two live probabilities averaged. Against the float models on
  the faces in `zidane.jpg`, every probability within 0.004.
  `FaceRecognizer.run_transform` runs a model on any affine crop.
- **`SpeakerEmbedder`: who is speaking** (CAM++ zh-en, 3D-Speaker), on the
  open NPU backend in fp16: 16 kHz audio to a unit 192-d voice embedding,
  compared by dot product. A 3 s window: shorter audio is repeated to fill
  it, longer audio embedded in windows and averaged. Its embeddings of the
  AISHELL-1 clips are the float model's to cosine 0.99997; two sentences in
  the TTS's one voice score 0.89 against each other and at most 0.10 against
  the clips' speakers.
- **`SenseVoiceAsr`: multilingual speech recognition with language, emotion
  and audio-event tags** (SenseVoice-Small: Chinese, English, Cantonese,
  Japanese, Korean), on the open NPU backend in fp16. One model and CTC on
  the CPU: the Paraformer front end (fbank, LFR 7/6, CMVN), `language` and
  `itn` chosen per call, about 10 s per call (segment longer audio with a VAD).
  On the four AISHELL-1 clips in `data/audio` it transcribes every character
  (about 370 ms a clip); every frame's argmax is the float model's.
  `scripts/sensevoice_mvn.py` writes the `am.mvn` from the export's metadata;
  `ctc_collapse`, `sentencepiece_text` and `sensevoice_tags` are the pure steps.

- **RCDL no longer needs librknnrt to load.** Rockchip's runtime is loaded
  when an `.rknn` model first needs it (`dlopen`), and no RCDL library or
  program depends on it any more: without it RCDL imports and the open NPU
  backend runs `.rnpu` models, and an `.rknn` model fails with a message
  saying what to install. `RCDL_RKNNRT` names the library's path. (The build
  still uses `rknn_api.h`.)

### Changed
- **The changelog is in Chinese first.** `CHANGELOG.md` is the Chinese
  version and `CHANGELOG.en.md` the English one; release notes carry both.
- **Breaking (C++): RCDL's headers no longer include Rockchip's
  `rknn_api.h`, and building RCDL no longer needs it.** A model's tensors are
  described by RCDL's own `rcdl::TensorInfo` (`backend/tensor.h`), whichever
  runtime runs the model; `rknn_api.h` is needed only to build the `.rknn`
  path (`RCDL_WITH_RKNN`, on when the header is found: `scripts/fetch_sdk.sh`).
  Without it RCDL builds whole and runs `.rnpu` models, and refuses an
  `.rknn` one with the way out. Migrating C++ code:
  - `rknn_tensor_attr` → `rcdl::TensorInfo` (same field names; `name` is a
    `std::string`; `shape()` gives `dims[0 .. n_dims)`);
  - `rknn_tensor_type` / `RKNN_TENSOR_UINT8` … → `rcdl::TensorType` /
    `TensorType::Uint8` …; `rknn_tensor_format` / `RKNN_TENSOR_NHWC` … →
    `rcdl::TensorFormat` / `TensorFormat::NHWC` …;
    `RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC` / `_DFP` / `_NONE` →
    `rcdl::QuantType::Affine` / `Dfp` / `None`; `get_format_string()` →
    `rcdl::tensorFormatName()`. The numbers are librknnrt's, so a cast
    converts either way;
  - `Engine::inputAttr()` / `outputAttr()` return `const TensorInfo&`,
    `inputType()` / `outputType()` a `TensorType`, `inputFormat()` a
    `TensorFormat`; `Engine::handle()` is the `rknn_context` as a
    `std::uint64_t` (0 for an `.rnpu` model);
  - `dtypeName()`, `elementSize()`, `dequantizeToFloat()` and
    `quantParams()` take the RCDL types;
  - an application that calls librknnrt itself includes `rknn_api.h`
    itself; RCDL's CMake package no longer finds it for you.
  The Python API is unchanged.

### Fixed
- **`python -m rnpu.trace` on a model with a 4-D input** stopped with an
  `AttributeError` (the input contract it shares with the compiler reads
  `--plain-inputs`, an option it did not have); it now takes
  `--plain-inputs` like the compiler.
- **int8 calibration of a model that holds an `inf` by design.** RT-DETR
  fills the anchors it masks out with `inf`; the percentile and mse methods
  then failed ("range not finite") and minmax took an infinite range.
  Ranges are now taken over the finite values. Every other build compiles
  to the same bytes as before.
- **Open NPU backend: a sequence transposed into a group normalisation.**
  A [1, T, C] tensor made on the CPU and transposed to [1, C, T] for a
  group normalisation was taken as the same NPU tensor read as tokens,
  which the normalisation reads as channels: wrong values (and no shape
  error when T equals C). The transpose stays a real one there.
- **Open NPU backend: a convolution's operand over a long row.** In column
  bands of a one-row map, where the line notch is cleared (past its 13
  bits), the operand's surface notch was cleared with it: from the third
  group of channels on, the operand was read from the wrong columns (a
  frame mask times 32 channels or more over 12000 positions or more).
- **Open NPU backend: a split of a table's product read its integers as
  values.** In fp16 a sigmoid (or any table) writes integers times its step,
  and a product with it, x sigmoid(x), carries that step. The compiler
  planned splits, concats, pools, upsamplings and sums before the passes
  that give those steps, so a split of x sigmoid(x) (RF-DETR's C2f blocks)
  kept real units and the convolution after it read values 4096 times too
  large, past fp16's range. Their units are now derived again, to a fixed
  point, once the later passes have run.
- **Open NPU backend: a batch through a Linear whose bias comes first stayed
  on the CPU.** A batch of 2 to 8 is unrolled through per-element operators;
  an Add(bias, x W), the constant first as some exports write a Linear, was
  not unrolled, and everything after it ran on the CPU for the whole batch
  (RF-DETR's windowed attention, 4 windows: 290 to 136 ms on one core of an
  RK3588, default governors).
- **Open NPU backend, all three cores: a model of many steps ran out of NPU
  addresses.** Each step that waits for the one before got a barrier of three
  new 1 x 1 convolutions, each with buffers of its own (135 KB of addresses
  apiece); RF-DETR's 1200 steps made 14878 buffers and the allocation failed.
  The barrier's tasks are built once per program (690 buffers).
- **Open NPU backend: a 4-D input compiled with `--plain-inputs` was
  reported as NHWC.** The Engine marked every 4-D input of an `.rnpu` model
  NHWC, so a task reading its logical shape took a [1, 1, 128, 1000] mel
  input for [1, 1000, 1, 128]; and a quantized model's 4-D float input was
  presented as uint8 even when it was not an image. Inputs fed as declared
  are now NCHW, and only images take the uint8 presentation.
- **Open NPU backend: graphs of published models that broke the compiler or
  the runtime** (each now with a test against onnxruntime):
  - integer tensors (token ids, TopK's indices) could be held on the NPU,
    where fp16 rounds 49406 to 49408: they stay on the CPU;
  - a node split per element of a batch took the whole of a constant along
    that batch (a streaming encoder's frame counter [1..6]); unnamed nodes
    split that way had the same name;
  - a linear layer split along its inputs wrote Split's sizes as an input,
    which opset 12 does not have;
  - the check for slower operator forms converted an attention mask of
    -inf to an integer;
  - a LayerNorm whose input is a lookup table's output took it as its
    addend in the table's units;
  - a pool or convolution whose windows leave the last rows unread counted
    2^30 output rows;
  - an image whose rows are not whole 16-byte cells, under a stride-2
    convolution padded by one, cannot be read by the NPU's tasks: the CPU
    converts it instead;
  - 1-D convolutions over long sequences (wav2vec2's 64000 columns) passed
    the 11-bit input and output widths of a column band and the 13-bit
    notch of a one-row output.
- **Open NPU backend: a max pool could hang the NPU, or leave it to hang the
  next one.** A pool whose last window leaves the input's last row unread left
  that row in the pooling unit, and the next pool timed out (a 5x5 pool by 2
  over 80 rows, then a 3x3 one); the unit is now given only the rows its
  windows reach. Pools by a stride of 2 hung past an output width of 33 to 80
  columns, depending on the kernel (5x5 at 33, 3x3 at 80), and a 2x2 one was
  wrong at 129: they are split into tasks of at most 32 columns. A max pool
  fused into the convolution before it is fused only when its windows reach
  every row and column.
- **Open NPU backend, fp16: an operator run by the lookup table and read by a
  convolution lost precision with many channels** (Softsign, Tanh, Sigmoid,
  Erf: about 0.3% of the output's range over 128 channels). The table's
  output is in steps the reader folds into its weights, and steps of 2^-15
  put weights near 0.1 among fp16's subnormal numbers; such a table now has
  steps of 2^-12, which roughly thirds the error.
- **Open NPU backend, `RNPU_LEGAL=all`: a linear Resize by 4 or 8 with half
  pixels computed another result** (the interpolation's kernel was cut short).
- **Open NPU backend: a ConvTranspose or DepthToSpace of a kernel and stride of
  3, 5, 6 or 7 computed another result.** The NPU's deconvolution mode takes
  strides of 2, 4 and 8 and treats any other as 1, without an error: the planner
  leaves those to the CPU and the runtime refuses them (a pixel shuffle by 3
  among them).
- **Open NPU backend: a Transpose of a map or of tokens that a convolution or a
  linear layer reads the other way round was refused at run time.**
- **Open NPU backend: an fp16 softmax over the channels of more than 2047
  pixels compiled, and the run refused it;** it stays on the CPU.
- **Open NPU backend: results that were wrong without a word.** The standard's
  tests found: a 4-D input with a batch above one had only its first image
  converted; an LSTM, GRU or RNN whose first output is left out wrote past the
  one value it was given; attributes that were ignored (IsInf's directions, a
  ConvTranspose's output shape, an LSTM's peepholes and sequence lengths,
  SpaceToDepth's CRD mode, Upsample's floor, a Resize's antialiasing, a
  BatchNormalization's training mode); integers divided as floats; and a
  QuantizeLinear or DequantizeLinear on its own taken for a mark and dropped.
  Each is computed now or refused.
- **Open NPU backend: running models left other programs without room for
  a big buffer.** A model made hundreds of NPU buffers of at most 128 KB, whose
  addresses the kernel keeps for reuse after they are freed. The vendor driver
  does not give them up when a large allocation finds no room between them, so
  after a few speech models librknnrt's NeuFlow (497 MB) could not load until a
  reboot. Command lists and the like are now cut from shared 1 MB blocks, and
  other small buffers are just past that size: 50 runs over five models leave
  the address space as it was.
- **Open NPU backend: an occasional crash in a CPU operator's worker
  thread** (once in a few full test runs, in the text recognizer's
  softmax). A worker woken for one job could claim a chunk of the next one
  with the last one's counters and count it done. The caller then returned
  while other workers still ran its kernel over what it had freed. Workers
  now claim chunks under the pool's lock, for the job they woke for only.
- **Open NPU backend: a conversion between int8 and fp16 of a tensor whose
  channels are not a multiple of 16 wrote past its fp16 tensor.** It moves
  whole int8 surfaces (88 channels as 96); its tensors are now that large.
- **Open NPU backend: an fp16 convolution that multiplies by its addend took
  the addend in unit scale.** An addend holding a lookup table's integers
  (its unit a power of two) gave a product that many times off. Its unit now
  goes into the weights.
- **Open NPU backend: an image whose rows are not whole 16-byte cells read
  its rows shifted past the first row task** (518 RGB pixels: 1554 bytes per
  row, the second task starting at row 42). A task's input address must be
  16-byte aligned. Such an image's row tasks now start at aligned rows,
  and a convolution on it that would need an odd start row is not row-packed.
- **Open NPU backend: a model holds a few hundred NPU buffers, not
  thousands.** A layer's weights, biases and slopes are slices of shared 4 MB
  buffers, and a layer builds a command chain of its own only when it runs
  on its own (in a model the program takes its commands). Paraformer's
  encoder went from 4500 NPU mappings to 800. With thousands per model, two
  speech pipelines loaded at once left the NPU's address space too
  fragmented for a 4 MB buffer (`dma map fail`).
- **Open NPU backend:** an int8 ReduceSum over channels goes to the NPU (as a
  1x1 convolution of ones) only where its output has a quantization: a QDQ
  model's score sum, unquantized, stopped the compiler (YOLOv8n's export).
- The fast cores a run pins its CPU work to are those within a quarter of
  the fastest. An RK3588S can boot with its two big clusters at capacities
  1024 and 1002, and taking only the 1024s put five spinning threads on two
  cores: Paraformer's encoder took 1.8 s instead of 0.78 s.
- **Open NPU backend:** a convolution whose weights are replaced at run time
  reallocated its weight buffer when the size was not a whole number of
  pages. The compiled commands still pointed at the old buffer, and the NPU
  hung.
- **Open NPU backend:** a CPU Gemm with `transB` transposed the weight matrix
  with strided reads on every run. ArcFace's 25088 → 512 layer took 322 ms;
  it now computes dot products of the rows.

## [0.2.1] - 2026-11-30

### Changed
- **The conda packages no longer bring `librknnrt`.** Rockchip changed its
  license with 2.5.0, and the new one does not clearly allow passing the
  library on. RCDL now uses the board image's `librknnrt.so` (`/usr/lib`), or
  one you put in the environment's `lib`; 2.3.2 or newer. An `import rcdl` that
  cannot find the library says where to get it. A C++ application built against
  `librcdl` also needs Rockchip's `rknn_api.h`, which RCDL's headers include and
  the `librknnrt` package used to bring. See `docs/INSTALL.md`.
- **Works with librknnrt 2.5.0.** The whole board suite passes on it
  (RK3588S, driver 0.9.8, librga 1.10.6) as it does on 2.3.2, with the published
  models, which stay 2.3.2 builds. `scripts/fetch_sdk.sh` now fetches the 2.5.0
  headers by default. Converting YOLO26 or YOLOE with rknn-toolkit2 2.5.0 needs
  a fusion rule turned off; `docs/INSTALL.md` has the line.

### Fixed
- **`TextToSpeech` looped forever on a NaN sample.** Its pause shortening
  scanned for quiet samples with comparisons that a NaN fails both ways, so
  it never moved past one. A sample that is not provably quiet now counts as
  sound.
- **`find_package(rcdl)` did not link in an environment whose OpenCV has fewer
  modules than the build's** (a headless OpenCV: `cannot find -lopencv_cvv`).
  The config now drops the modules the environment does not have.

## [0.2.0] - 2026-11-26

### Added
- **Speech: a whole voice pipeline on the NPU.** Wake word (`KeywordSpotter`,
  sherpa-onnx's open-vocabulary zipformer transducer, so a new wake word is a
  line of text), voice activity detection (`SileroVad` + `VadSegmenter`),
  Chinese speech recognition (`ParaformerAsr`, three stages with CIF on the
  CPU), closed-set voice commands matched in pinyin (`CommandMatcher`), and
  speech synthesis (`TextToSpeech`: Matcha-TTS + the `VocosVocoder`), in C++
  and Python. The networks are fp16 builds on the NPU; the Kaldi fbank / LFR /
  CMVN front end, the inverse STFT, the keyword search, CIF and the TTS text
  front end run on the CPU with no third-party dependency, and each is pinned
  against a numpy or sherpa-onnx reference by a test that needs no model.
  `examples/voice_assistant.{py,cc}` runs wake word → listen → recognise →
  command → spoken reply on a recording, or on a session it synthesises itself.
  Ported from BCDL with the same tests; the model registry, inputs and
  outputs are in `docs/MODELS.md`. Measured on an RK3588S board: wake word at a
  real-time factor of 0.21, one utterance recognised in 0.76 s, one sentence
  synthesised at a real-time factor of 0.27. The reference clips transcribe
  exactly as FunASR does, and a synthesised sentence transcribes back to its
  own text.
- **`model_zoo/speech/`: how the eight speech graphs are built for RK3588**, as
  fp16 with rknn-toolkit2. It includes a fixed-shape three-stage Paraformer
  export with CIF left to the CPU, and the rewrites RK3588 needs on top:
  - Matcha's `sin²` folded onto an NPU polynomial. `Sin` has no NPU kernel, and
    18 CPU round trips were half of the decoder's time: 955 ms became 253 ms.
  - The wake-word encoder's `Max(constant, x)` rewritten as `Relu`.
  - Paraformer's residual stream carried at 1/32. At full scale it passes fp16's
    range, and the encoder returns NaN and empty transcripts without an error.

  `find_overflow.py` finds that last kind of problem before conversion.
- **Prebuilt models on Hugging Face.** The verified builds whose licences
  allow redistribution are published ready to load, each repo with a model
  card that gives the measured speed and accuracy on the board, a working
  snippet, and the decoder settings that cannot be read from the file:
  `ruisv/rcdl-yolo` (YOLOv8n, YOLO11n and YOLO26n detection, segmentation,
  pose, oriented boxes and classification; AGPL-3.0), `ruisv/rcdl-ppocr`
  (PP-OCR v4/v5/v6 with their dictionaries), `ruisv/rcdl-depth-anything-v2-small`,
  `ruisv/rcdl-siglip-b16`, `ruisv/rcdl-xfeat` and `ruisv/rcdl-superres`; and
  for speech `ruisv/rcdl-silero-vad`, `ruisv/rcdl-paraformer`,
  `ruisv/rcdl-matcha-tts` and `ruisv/rcdl-vocos`. The wake-word model is the
  one speech network not published: upstream states no licence for it.
- **`model_zoo/`**: which models are published, what each verified model's
  licence allows and why the rest are not published (pretrained weights or
  training data with non-commercial terms, or no licence stated upstream), and
  the model-card sources. `model_zoo/publish_hf.py` uploads a repo file by file
  and reads back every size and SHA-256.

### Fixed
- **`examples/xfeat_demo` did not build against OpenCV 5.1**, which removed the
  `cv::Mat_ << a, b, ...` comma initialiser that 5.0 only deprecated. The demo's
  synthetic warp is now written element by element and builds on 4.x, 5.0 and
  5.1.

### Changed
- **`scripts/fetch_models.sh` downloads the published builds from Hugging Face**
  and checks each against the SHA-256 in its registry, so it now works without
  a conversion host. It takes file names to fetch only those, honours
  `HF_ENDPOINT` (a mirror) and `RCDL_MODELS`, and reports a local file that
  differs from the published build.
- The quick start downloads its model and test image first, and the README,
  `docs/INSTALL.md`, `docs/MODELS.md` and `models/README.md` point at the
  published models instead of saying the repository distributes no weights.
- **Supported SoCs are stated as RK3588 / RK3588S, RK3576 and RK356x**, the
  RKNPU2 runtime's platforms, with testing so far on RK3588 / RK3588S only. The
  prebuilt models are RK3588 builds; another SoC needs `.rknn` files compiled
  for it.
- The README describes RCDL as what it now is, a general AI framework for the
  RK3588 NPU covering vision and speech, with the speech tasks in the task and
  performance tables. It also gains a section index, the install steps for a
  board without conda (Miniforge) and for an existing environment, and a
  community section with the RCDL chat group.

## [0.1.1] - 2026-09-20

### Fixed
- **RGA-backed `letterbox` / `resize` / `cropResize` into a YUV destination did
  not reach the hardware.** librga 1.10.6 validates the *source* buffer's
  colour-space field against a whitelist that the `IM_RGB_TO_YUV_*` values are
  not on, and the library wrote the legacy mode on both buffers, so every
  RGB → NV12 job was refused with `src unsupported color space mode` before a
  core was picked: `PreprocBackend::Rga` threw and `::Auto` fell back to the CPU
  without saying so. The mode now goes on the destination buffer only, which is
  pixel-identical for YUV → RGB. `cvtColor` was never affected —
  `imcvtcolor()` takes the mode as a call argument — which is why the existing
  RGB → NV12 coverage, all of it on the CPU backend through `cvt_color`, missed
  this. Covered now by `test_rga_letterbox_into_nv12`, which asserts both that
  `backend="rga"` runs and that `backend="auto"` does not quietly degrade.

  **This affects the published 0.1.0 packages**, and not only on a board whose
  image carries librga 1.10.6: the conda packages bring that librga with them,
  so a 0.1.0 install hits it whatever the board image ships. Upgrade if you
  letterbox, resize or crop-resize into an NV12 (or any YUV) destination —
  under the default `auto` backend the symptom is silent: correct pixels at CPU
  speed. `cvtColor` / `cvt_color` was never affected.
- `rga_probe` case 8 asserted that RGB → YUV BT.709 succeeds on RGA3, which
  contradicted the colour-matrix table in `docs/RGA.md` and made every run
  report a spurious `<-- unexpected`. The expectation now matches the measured
  behaviour, and the case additionally covers the one configuration that does
  perform the conversion (RGA2 with dma32 buffers, colour-space mode on the
  destination buffer only).

### Changed
- **The RGA colour-matrix table in `docs/RGA.md` §5 is re-measured on librga
  1.10.6**, against a float reference over the full component cube, with
  per-cell error figures instead of a blanket "±1 LSB" (BT.601 limited
  YUV → RGB actually peaks at 1.05, so a `max <= 1` assertion on hardware
  output flakes). Three corrections: BT.709 full range is missing from the
  legacy `IM_*` enum in *both* directions rather than being a core or memory
  limitation; RGB → YUV BT.709 limited is performed by RGA2 with dma32 buffers,
  and is kept on the CPU because it lands 3 LSB out, not because no core
  accepts it; and RGA2 and RGA3 disagree on YUV → RGB BT.709 limited, with RGA3
  the accurate one. The section also now records which buffer may carry the
  colour-space mode, and that `imcheck` and `improcess` do not agree about it.
- **README rewritten for users**: install first, runnable quick starts (image
  detection, video in / annotated video out, C++ with `find_package`), a task
  table with entry points and verified models, where to get models, and a
  collapsed gallery. New [`docs/INSTALL.md`](docs/INSTALL.md): board
  requirements, permissions, conda and source installs, troubleshooting.
  `docs/MODELS.md` and `models/README.md` now say where models come from and how
  to bring your own, instead of describing the maintainers' staging workflow.
- The development roadmap is no longer published in `docs/`; the repository's
  documentation is user documentation.

## [0.1.0] - 2026-09-18

First release.

### Added
- **conda packages** on `https://mirrors.ruis.ai/conda` (linux-aarch64): `rcdl`
  (Python bindings, 3.9–3.14) and `librcdl` (`librcdl.so`, headers,
  `find_package(rcdl)`), plus the Rockchip userspace libraries they link —
  `librknnrt` 2.3.2, `librga` 1.10.6 and `rockchip-mpp` 1.1.0 — so an
  environment needs nothing from the board image but the kernel drivers. The
  full board test suite passes against the installed packages exactly as it
  does against a source build.
- **RGA core pinning.** Every RGA op now pins the core it runs on — the RGA3
  cores for resize / convert / letterbox / copy, RGA2 for colour fill, GRAY8
  and scale ratios beyond 8× — instead of leaving the choice to the driver's
  load balancer. The two generations resample differently (78% of bytes, up to
  147 LSB, on a 1080p → 640×360 blit), so a frame that could land on either was
  not reproducible; and on a stock kernel a job the balancer put on RGA2 failed
  at map time on any buffer above 4 GB. `imconfig`'s scheduler setting is
  thread-local, so pipeline workers do not interfere. Boards with one family
  (RK356x) get the one they have.
- **Memory below 4 GB for the RGA2 core.** `DmaBuf::Heap::SystemDma32` /
  `SystemUncachedDma32` (the `system-dma32` dma-heaps), `DmaBuf::below4G()`,
  `ImageView::below4g` (set by `Image::alloc` and the video decoder), and
  `VideoDecConfig::pool_heap` (Python: `VideoDecoder(pool_heap=
  "system-dma32")`, `VideoDecoder.pool_heap`, `VideoFrame.below_4g`). An
  RGA2-only op — colour fill, GRAY8, a wide ratio — runs on the hardware only
  when both buffers are flagged; `rgaCanHandle()` says no otherwise, up front,
  and `rgaHwFillUsable(dst)` answers per buffer. The ordinary heap is no longer
  probed on a board with more than 4 GB, so the one-time failed job and its
  page of kernel log are gone.
- **Batched box overlay.** `rgaDrawRects(dst, rects, n, backend, &used)` with
  `RectSpec {x, y, w, h, abgr, thickness}`, and `VideoFrame.draw_rects(boxes,
  color, thickness, backend)` in Python. The CPU path maps the frame once and
  syncs the cache once for all boxes (0.3 ms for 20 boxes on 1080p, where the
  old per-band map + sync cost milliseconds); `PreprocBackend::Rga` submits
  `imrectangleArray` runs on RGA2 (measured slower — about 0.5 ms per box —
  and needing a dma32 pool). Both backends produce identical bytes: clipped
  first, even-snapped on 4:2:0, solid when too small for an outline, painted in
  order, colour in BT.601 studio range with the hardware's integer matrix.
  `tests/test_rga_overlay_py.py` pins this against a numpy reference.
- `rga_probe` example: which heap the fill reaches, whether the core mask is
  honoured and per thread, fill colour on NV12, `imrectangleArray` cost by
  count, RGA3 vs RGA2 resampling, GRAY8 and 12× scaling on dma32 buffers.
- `video_det_demo --overlay cpu|rga`, and its report names the pool heap and
  the overlay backend that ran.

### Changed
- The CPU colour fill on 4:2:0 destinations now writes BT.601 **studio**-range
  values with the classic 8-bit integer coefficients (pure red → Y=82 Cb=90
  Cr=240), matching the hardware fill byte for byte; it wrote full-range before.
  `rgaDrawRect()` closes an outline at the frame edge instead of dropping the
  band that ran off it, and gains a `backend` parameter.
- `rgaCanHandle()` accepts GRAY8 and ratios in 1/16..1/8 and 8..16 when both
  buffers are below 4 GB; rejected outright before.

### Fixed
- `core/dma_buf.cc` did not compile against a sysroot without
  `<linux/dma-heap.h>` — the conda-forge one, with 4.18 kernel headers: the
  fallback definitions used `__u64` / `__u32` without including
  `<linux/types.h>`. Found by building the conda package, which is the first
  build that ever took that branch.
- Box overlays spent milliseconds per frame mapping the frame and syncing the
  whole buffer once per band. Also documented (docs/RGA.md §3.5): under the
  `schedutil` governor the CPU stages that follow an NPU wait run at a low
  clock, which on this board made postproc + overlay read 15 ms instead of 1.7.

- **BT.709 colour matrix** for YUV conversions. `YuvMatrix { kBt601, kBt709 }`
  and `YuvColorSpace { range, matrix }` (in `preproc/geometry.h`) replace the
  bare `YuvRange` parameter of `letterbox` / `resize` / `cvtColor` and their
  RGA and CPU variants. A `YuvRange` still converts implicitly and means
  BT.601, so existing calls compile and behave as before. `DetectionPipelineConfig`,
  the classifier and the embedder preproc configs gain `yuv_matrix`; Python
  `letterbox` / `cvt_color` / `VideoFrame.letterbox` gain `matrix="bt601"|"bt709"`,
  and `DetectionPipeline` / `Engine.detector()` gain `studio_range` and `matrix`.
  RGA runs YUV → RGB in BT.709 limited range (±1 LSB of the reference);
  `rgaCanHandle()` rejects BT.709 full range and BT.709 RGB → YUV, which librga
  or this board's driver cannot do, so `Auto` sends them to the CPU path, which
  implements all four matrix/range combinations.
- Project skeleton: CMake build (`librcdl.so`, examples, nanobind module,
  `find_package(rcdl)` export), conda env spec, workstation → board workflow
  scripts, leak-scan pre-commit hook.
- `rcdl::Engine` — loads an `.rknn`, binds zero-copy I/O tensors
  (`rknn_create_mem` + `rknn_set_io_mem`), runs inference, dequantizes outputs
  (int8 affine / DFP / fp16 / fp32), pins contexts to NPU cores, duplicates
  contexts (`rknn_dup_context`) for multi-core throughput.
- `rcdl::DmaBuf` — RAII dma-heap buffer with explicit CPU cache sync; the
  shared buffer type for NPU / RGA / VPU zero-copy.
- Examples: `model_info`, `npu_bench`, `dma_buf_probe`.
- Python: `rcdl.Engine` (numpy in/out), `rcdl.DmaBuf`, `rcdl.dequantize`.
- `rcdl::Image` / `rcdl::ImageView` — the dma-buf-backed image descriptor every
  hardware unit consumes by fd, plus `engineInputView()` so a preproc op can
  write straight into the NPU's bound input tensor.
- `preproc/rga` — RGA (im2d) hardware preprocessing: `rgaLetterbox` (crop +
  scale + colour convert + border fill in one `improcess`), `rgaResize`,
  `rgaCvtColor`, `rgaCropResize`, `rgaCopy`, `rgaFill`, `rgaDrawRect`, with
  `rgaCanHandle()` exposing the RGA3 constraints (scale range, minimum size,
  stride alignment) without throwing.
- `preproc/letterbox_cpu` — the guarded CPU fallback (bilinear with the OpenCV
  pixel-center convention, BT.601 conversions, OpenMP row loop), and
  `preproc/letterbox` — the backend-agnostic `letterbox` / `resize` /
  `cvtColor` that use RGA when the hardware accepts the request and the CPU
  otherwise.
- `tasks/detection` — per-class NMS, the fused single-tensor YOLO decoder, and
  the anchor-free LTRB multi-scale decoder with CPU-side DFL reduction. Handles
  both deployed export conventions (NCHW vs NHWC branch tensors, sigmoid inside
  or outside the graph) and resolves the head layout — grids, class count,
  `reg_max`, strides, channel order — from the model's own output signature
  (`resolveYoloHead`), so a mismatched model fails loudly instead of decoding
  garbage.
- `pipeline/DetectionPipeline` — synchronous streaming detection with zero
  per-frame allocation: RGA letterboxes the source frame directly into the NPU
  input dma-buf, then infer, then decode. Per-stage profiling.
- Example `det_demo` — detect on an image, draw boxes, report the per-stage
  latency breakdown.
- Python: `rcdl.Engine.detector()`, `rcdl.DetectionPipeline`, `rcdl.detect`,
  `rcdl.letterbox`, `rcdl.cvt_color`, `rcdl.decode`, `rcdl.decode_yolo_ltrb`,
  `rcdl.nms`, `rcdl.compute_letterbox`, `rcdl.rga_available`, COCO class names.
- Tests: numpy decode/NMS oracles (`test_detection.py`), preprocessing
  reference + RGA/CPU agreement (`test_letterbox.py`), and the on-board
  end-to-end detection check (`test_detection_board_py.py`).
- `media/VideoDecoder` — hardware H.264 / H.265 / VP9 / AV1 decode on the VPU
  through MPP, decoupled feed/drain with reorder support. Frames are decoded
  into an **external buffer group of RCDL-allocated dma-bufs**, so
  `VideoFrame::view()` carries an fd that RGA and the NPU import directly:
  decode → letterbox → infer with no copy anywhere. Handles the info-change
  renegotiation (the stream's real size and stride are only known after the
  first frames) and falls back to MPP's internal pool if an external group
  cannot be committed. *Measured on RK3588: 1080p H.264 at 324 fps and 4K
  H.265 at 244 fps, every frame carrying a dma-buf fd.*
- `media/VideoEncoder` — H.264 / H.265 / MJPEG encode, CBR/VBR/FixQP rate
  control, SPS/PPS extradata, and zero-copy input: an `ImageView` with a
  dma-buf fd is wrapped and read in place. *Measured: 1080p H.264 encode at
  197 fps straight from decoded frames, decode→encode→decode luma PSNR 47.2 dB.*
- `media/VideoFrame` — RAII handle over a decoded frame that returns its buffer
  to the decoder's pool on destruction, with an explicit CPU-access window
  (`beginCpuRead`/`endCpuRead`) for the cases that must read the pixels.
- `media/JpegCodec` — hardware JPEG encode/decode over the same `rk_mpi` path.
- `backend/EnginePool` — N `rknn_dup_context` duplicates sharing one model's
  weights, one per NPU core, leased out under RAII.
- `pipeline/AsyncDetectionPipeline` — overlaps preprocessing, inference and
  decoding across the three NPU cores and returns results in submission order.
  The letterbox runs on the calling thread, straight into the leased context's
  own input dma-buf, so the source frame is fully consumed when `submit()`
  returns and needs no lifetime rule. *Measured on ResNet-18: 481 fps vs 99 fps
  synchronous — a 4.86x speed-up — with results byte-identical to the
  synchronous pipeline and in order.*
- The LTRB detection decoder now uses the export's **score-sum branch** as a
  pre-filter. Every class score is non-negative, so the per-cell sum bounds the
  maximum from above and a cell below the confidence threshold can be skipped
  without reading its class channels — which is the whole cost of the decode
  (8400 cells x 80 classes, strided by H*W). *Measured on YOLOv8n at 640:
  post-processing 29.9 → 4.1 ms/frame, and the full VPU → RGA → NPU → overlay →
  VPU pipeline 14.4 → 37.2 fps, with byte-identical detections.*
- `pipeline/TrackingPipeline` — detect-and-track in one call, with an optional
  second Engine for ReID-gated association. Takes a decoded `VideoFrame`
  directly (no copy on the geometry-only path; a CPU window is opened only when
  appearance crops must be read). *Verified: 3 objects keep 3 stable ids across
  a 24-frame panning sequence.*
- `tracks/ByteTracker` — ByteTrack with a constant-velocity Kalman filter,
  Hungarian association, the low-score rescue pass, BoT-SORT appearance fusion
  and BoostTrack++ similarity, plus `tracks/reid` embedding primitives.
- Examples: `video_decode`, `video_roundtrip`, `jpeg_roundtrip`,
  `video_det_demo` (VPU → RGA → NPU → overlay → VPU), `async_bench`,
  `async_check`.
- Python: `rcdl.VideoDecoder` / `VideoEncoder` / `VideoFrame` / `JpegEncoder` /
  `JpegDecoder` / `decode_video`, `rcdl.ByteTracker`, `reid_preprocess`, and
  `DetectionPipeline.process_frame()` for the zero-copy path from a decoded
  frame.
- `docs/RGA.md` — the measured RGA constraints, including two that are not in
  the vendor documentation (see below).

- Task heads (M4), each a pure decode function plus a thin `Engine`-bound class
  that resolves the model's real output layout at construction and throws with
  the full signature printed when it does not match:
  `tasks/classification` (stable softmax, top-k, torchvision centre-crop
  geometry), `tasks/embedding` (L2 / cosine / euclidean, `EmbeddingBank`),
  `tasks/pose` (COCO-17 keypoints + skeleton), `tasks/instance_seg` (prototype
  masks, cropped and un-letterboxed to source pixels), `tasks/segmentation`
  (argmax label map, optional confidence, palette), `tasks/obb` (rotated boxes,
  rotated IoU and NMS), `tasks/depth` (affine / inverse-depth handling,
  colorization).
  *Verified against real models on RK3588*: instance seg finds the same
  1 bus + 4 people as detection with 32–63% mask coverage per box; PP-LiteSeg
  resolves a Cityscapes street scene into 11 classes (road 41%, vegetation 31%);
  pose puts all 17 keypoints on the right body parts; OBB finds 4 planes and
  ~24 vehicles at a consistent angle; YOLOv8n and YOLO11n independently agree on
  `bus.jpg`.
- The pose and OBB decoders handle **both** deployed export shapes: the
  separate `(box, cls[, sum])` branches per scale, and the **fused**
  `[1, 4*reg_max + nc, H, W]` tensor the vendor's own pose/OBB exports produce
  (with the class sigmoid left on the CPU, unlike the detection export).
- Python bindings for the whole task layer — classification, embeddings +
  `EmbeddingBank`, instance seg, semantic seg, depth — with the Engine-bound
  classes exposed as `Engine.classifier()` / `.embedder()` /
  `.instance_segmenter()` / `.segmenter()` / `.depth_estimator()` and numpy
  helpers `classify` / `embed` / `segment_instances` / `segment` /
  `estimate_depth` alongside `detect`. Masks, label maps and depth maps come
  back as correctly-shaped numpy arrays.
- Examples: `cls_demo`, `seg_demo` (picks the instance or semantic path from the
  model's output signature), `depth_demo`.
- `docs/API.md`, `docs/CPP_API.md`, `docs/MODELS.md`.
- pip wheel via scikit-build-core, validated on the board: the installed
  package (not the build tree) reports RGA and MPP available and runs detection
  end to end.
- **Monocular depth now has a model.** `DepthEstimator` had a decoder, a numpy
  oracle and no network to run: Depth-Anything-V2-Small (ViT-S, DPT head) is
  converted to int8 at 308×308 and 518×518 and registered in
  `scripts/fetch_models.sh`. Verified against the untouched fp32 ONNX on the
  identical letterboxed input — cosine 0.9894, Spearman 0.9951 — and the
  308×308 build turns out to be both 2.9× faster and *more* accurate than the
  network's native 518×518 resolution. See `docs/MODELS.md` for the numbers,
  the disparity-not-depth convention, and why the `align_corners` upsamples in
  the DPT head stay on the CPU.
- **`TrackingPipeline` is now bound to Python** — `Engine.tracker(reid=...)`,
  `rcdl.track()`, `process_frame()` for the zero-copy video path, plus
  `has_reid` / `last_embed_count` / `letterbox` / `profile`. It was the one
  pipeline class the module did not expose, which is also why its ReID half had
  never been exercised: `ByteTracker` alone left the caller to write the crop,
  embed and association loop by hand.
- **Appearance embeddings now have a model too.** `ImageEmbedder`,
  `EmbeddingBank` and the ReID side of the tracker had the same problem depth
  did — a decoder, a numpy oracle and nothing to run. OSNet x0.25 (MSMT17
  person ReID, 512-d) is converted to int8, calibrated on person crops cut from
  COCO images by the project's own detector, and registered. On `bus.jpg` it
  scores 0.960 / 0.993 for the same person re-cropped and rescaled against
  0.38–0.47 for different people, and matches the fp32 ONNX at cosine 0.9922.
- **On-board assertions for pose, OBB, OCR, faces, depth and ReID**
  (`tests/test_tasks_board_py.py`, 23 end-to-end tests). These five heads
  previously had numpy oracles only, which pin the decode maths but cannot see
  a changed *model contract* — a fused output layout, a channel order, an
  activation applied in the wrong place. Every one of this project's silent
  failures so far has been in that gap. The new tests pin what the hardware
  actually returns: pose keypoints must fall inside their own person's box,
  parked vehicles in the DOTA scene must share an orientation and rotated NMS
  must leave no duplicates, RetinaFace landmarks must be ordered eyes → nose →
  mouth, the OCR lines must match exact strings, and the depth map must put the
  road nearer than the sky and stay consistent when the letterbox padding
  changes. ReID is checked on the property a tracker depends on — the margin
  between same-person and different-person similarity — and through
  `EmbeddingBank` retrieval end to end. Tracking is checked on a synthetic pan,
  where the right answer is knowable — every object is present in every frame,
  so any id beyond the object count is association failing rather than the
  scene changing — in both the geometry-only and ReID modes.
- `rcdl::AsyncVideoDetectionPipeline` — compressed video in, detections out,
  with VPU decode, RGA letterbox and N-context NPU inference each on their own
  thread and results in decode order. `submit()` takes arbitrary chunks of an
  elementary stream (MPP's parser splits them) and reports back-pressure as a
  return value rather than a wait, which is what keeps a single-threaded driver
  from deadlocking against its own bounded queues. Bound in Python as
  `Engine.video_detector()`, with the GIL released around every stage, so a
  Python caller that only pumps bytes gets the C++ throughput: **72–97 fps on
  1080p H.264 → YOLOv8n against 23–28 fps frame-at-a-time, a 3.1–3.7x speed-up
  over six runs**, and per-frame detections identical to the synchronous path. Example:
  `video_det_async` (`--sync` measures both in one run).
- `rcdl::TextAngleClassifier` + `decodeTextOrientation()` — PP-OCR's 0°/180°
  text-line direction head, the piece whose absence made rotated text decode
  *wrong* rather than merely unsupported: measured on the sample page, all 16
  lines rotated 180° come back from the recogniser as the empty string or a
  single stray bracket, with nothing in the result to say the content was lost.
  With the classifier in front they read exactly as they do upright. The flip
  gate is asymmetric on purpose (only class 1 above the threshold flips),
  because flipping an upright line is the one outcome worse than not
  classifying it. Bound in Python as `Engine.text_angle_classifier()`, with
  `ocrLineFitWidth()` exposing the reference preprocessing — fit the crop to the
  model's HEIGHT, cap the width, anchor top-left, pad the rest, which is NOT the
  centred letterbox the rest of the library uses and is worth 16/16 orientations
  right against 9/16. Model: `ppocr_cls_rk3588.rknn` (`ch_ppocr_mobile_v2.0_cls`,
  192×48 BGR, int8), calibrated on line crops cut by RCDL's own detector and
  checked against the Paddle fp32 original — 100% label agreement on a held-out
  split, probability MAE 0.0000.
- `ppocrv5_det_rk3588.rknn` — the PP-OCRv5 mobile detector, kept as the newer
  build with a parity test rather than a claimed improvement: on the sample page
  it finds the same 16 regions as the v4 detector and they yield the same 15
  strings. Its recogniser counterpart is deliberately **not** in the registry —
  correct in the toolkit's simulator and wrong on the NPU (1/16 lines exact in
  float16, 0/16 in int8, int16 refuses to run), so PP-OCRv4 stays the deployed
  recogniser. See `docs/MODELS.md` for the table.
- `Engine` now presents an **int16** quantized input as float32 rather than
  handing the caller raw int16, so a 16-bit model's scale and zero-point do not
  leak into every call site. (The only int16 model built so far cannot run on
  this driver, which is how the mapping came to be needed and why it is not
  demonstrated end to end.)
- `similarityTransform()` / `faceAlignTransform()` / `arcFaceTemplate()` — the
  5-point face alignment an identity embedding is computed on. Written as a
  single complex quotient rather than a Procrustes SVD, because that form
  **cannot represent a reflection**: a mirrored fit matches five landmarks as
  well as the correct one and would silently embed the wrong face. Bound in
  Python (`face_align_transform`, feed the (2,3) result to `cv2.warpAffine`).
  *Verified on the four faces in the sample images: the fit's own residual is
  1.3–7.3 px mean, the detector re-finds every aligned crop at 0.99–1.00, and
  the eyes and mouth corners land on the template's rows.* The identity model
  itself is not in the registry — it needs same-person face pairs to set a threshold first.
- `yolo26n_rk3588.rknn` — a current-generation detector, added with **no
  decoder changes**, which is what the head-resolution design was for: YOLO26's
  box branch has 4 channels instead of 64 (no DFL), and `resolveYoloHead()`
  switches to the plain-LTRB path from the model's signature alone. All three
  generations now return the same 1 bus + 4 people on `bus.jpg`, pinned by a
  cross-generation test that also asserts the resolved layout, and
  postprocessing drops to 6–8 ms against 13 (v8n) and 13–18 (11n) — inference
  does not improve, at 36–38 ms against 26.
- `yolo26n-seg_rk3588.rknn` and `yolo26n-pose_rk3588.rknn`, and with them
  `KeypointDecode::kCellRelativeWhole` — the one piece of the YOLO26 family that
  did need code. YOLOv8/YOLO11 predict a keypoint offset in HALF cells and
  YOLO26 dropped the doubling; nothing in the tensor distinguishes them, and the
  older formula puts every joint at twice its distance from the cell centre —
  still a skeleton, still drawable, still wrong. Measured over one model with
  both formulas: 16/16 confident joints inside their own person's box with the
  new mode, 5/16 with the old one, which is what the board test asserts.
- `yolo26n-obb_rk3588.rknn` and `yolo26n-cls_rk3588.rknn` complete the YOLO26
  family, with `ObbConfig::angle_scale` for the one convention change that
  needed code: YOLO26 regresses the oriented-box angle in **radians**, where
  YOLOv8 emitted a fraction of a half-turn through an in-graph sigmoid. Decoded
  with the wrong one the boxes still sit on the objects, just rotated — and
  rotated NMS then merges a different set, so the count changes too. The
  classifier needs no code but does need `apply_softmax=False`: its softmax is
  in the graph, and a second one leaves the argmax intact while flattening the
  score from 0.939 to 0.003. Both are pinned against the framework's own
  outputs.
- `tasks/features` — XFeat sparse local features: `xfeatPreprocess` (channel-mean
  grey + resize + InstanceNorm), `decodeXfeat` (softmax over the 65 logits with
  the 65th as the reject bin, scatter to full resolution, square-window NMS,
  top-k, **bicubic** descriptor sampling with the dense map normalised before and
  each descriptor after), `FeatureExtractor`, and `matchFeatures` — mutual
  nearest neighbour with a cosine floor, OpenMP over one pass that keeps both
  directions instead of materialising the similarity matrix. With
  `xfeat_640x480_i8_rk3588.rknn`, `xfeat_demo` and Python bindings
  (`Engine.feature_extractor()`, `extract_features`, `match_features`,
  `decode_xfeat`, `xfeat_preprocess`).
  This is the first head that answers a question about *two* frames, and the only
  one whose ground truth can be manufactured: rotate a photograph by a known
  amount and every correspondence has an exact right answer. *Verified on the
  board: 76.6% of 2033 matches within 3 px of where a 12°/0.85 warp puts them
  (median 1.36 px), against 77.4% / 1.35 px for the float ONNX on CPU — and 69
  matches, not 2033, between two different scenes.*
- `EngineOptions::float_inputs` (Python: `Engine(..., float_inputs=[0])`) — name
  the inputs whose tensor is a normalised **map** rather than image bytes, and
  they are presented to the runtime as float32 instead of u8. XFeat is the case:
  its input is an InstanceNorm output, roughly ±3, and the u8 path a quantized
  model normally takes has no negative range at all, so half of it would clip to
  the zero point while the head went on returning keypoints that look like
  keypoints. `FeatureExtractor` checks `inputType()` and refuses to construct on
  an Engine that was opened the ordinary way.
- `tasks/superres` — ×4 super-resolution by tiling a fixed-size upscaler:
  `planTiles` (coverage with the last tile flush against the far edge rather
  than overhanging), `tileWeight` (a cross-fade that is never zero, so the
  normalized blend needs no border case) and `SuperResolver`, which reads the
  scale factor and tile size off the model's own shapes. With
  `realesr_general_x4v3_128_fp16_rk3588.rknn` and its int8 sibling, `sr_demo`
  and Python bindings (`Engine.upscaler()`, `upscale`, `plan_tiles`,
  `tile_weight`).
  Two things here produce a plausible picture when they are wrong, so both are
  pinned by tests: the tensor wants **0..255 in both builds** — bytes for int8,
  floats still in 0..255 for fp16, because the ÷255 is inside the model, and
  feeding 0..1 measures 7.3 dB against the reference instead of 63.2 — and the
  model is RGB where every image entry point here is BGR.
  *The registry keeps fp16 as the default on measurement: it reproduces the
  float model at 63.2 dB where int8 manages 31.5 and over-sharpens past the
  original (edge energy 66.4 against the original's 62.3), for 1.6× the speed.
  Judge this family by edge energy, not PSNR — it is trained perceptually and
  scores below a bicubic resize on PSNR while looking obviously sharper.*
- `backend/custom_ops` — CPU kernels for operators librknnrt does not implement,
  registered on every Engine (`EngineOptions::custom_ops`, on by default;
  `rknn_register_custom_ops` needs a live context, so it happens during
  construction and again for every `dup()`).
  The op that forced this is `GridSample`, which librknnrt 2.3.2 has neither on
  the NPU nor on its own CPU fallback list: the toolkit lowers such a node to a
  generic CPU node with one line in the log, and the runtime then **segfaults
  inside `rknn_init`** — nothing a caller can catch. Converted with the node
  declared as a custom operator instead, the same graph loads, and a missing
  registration downgrades to an error at `rknn_run`.
  Two undocumented details are handled in the kernel because both silently
  produce a plausible field: the runtime returns operator attributes as **quoted
  text** (an int attribute can arrive as `"1"`), and it labels the sampling grid
  NCHW while laying it out as ONNX defines it, so the shape and not the format
  field decides whether coordinate pairs are interleaved.
- `tasks/optical_flow` — dense two-frame flow: `decodeFlow` (planar or
  interleaved, with the model->source pixel scale that is otherwise applied
  silently), `flowColorize` (Middlebury wheel, normalised by the field's own 99th
  percentile so one fast object cannot flatten the frame), `flowEndpointError`,
  `flowPreprocess` and `OpticalFlowEstimator`. With
  `neuflow_v2_512x384_fp16_rk3588.rknn`, `flow_demo` and Python bindings
  (`Engine.flow_estimator()`, `estimate_flow`, `decode_flow`, `flow_colorize`,
  `flow_endpoint_error`, `flow_preprocess`).
  *Verified against manufactured ground truth — move a window across a
  photograph and the correct field is that constant: 0.10-0.13 px endpoint error
  on 0-16 px shifts. The suite also scores a 3 degree ROTATION, where the true
  field varies across the frame: 0.751 px on the NPU against 0.145 px for both
  the float ONNX and the toolkit's simulator. The kernel is not the gap — dumped
  from a real call it matches a numpy reference to 4.6e-06 — the simulator simply
  does not model fp16 arithmetic, and a uniform shift cannot see the difference.*
  Each GridSample sits between two NPU subgraphs, so a frame costs about 1.4 s:
  this head is correct, not fast.
- `benchmarks/bench.py` + `benchmarks/RESULTS.md` — every registered model timed
  on the board, with the numbers regenerable rather than quoted from a session.
  Two columns and the second is the point: `infer` is the NPU alone, `e2e` is the
  whole task, because for several heads here the post-processing is the larger
  half (instance segmentation spends three quarters of its time assembling masks;
  XFeat spends ~190 ms matching against ~44 ms of inference). A third column says
  what each model actually FOUND, so a build that got faster and stopped finding
  the bus cannot read as an improvement. Regeneration replaces only the table and
  leaves the prose that explains it.
- **PP-OCRv6 medium detection** (`ppocrv6_medium_det_rk3588.rknn`), which also
  removes the blocker recorded against it here. `paddle2onnx` aborts with SIGABRT
  on the v6 Paddle export — but for v6 upstream **publishes ONNX directly**, so
  that step was never needed: fix the fully dynamic shapes with `onnxslim` and
  the export is done. Same int8 recipe and 20-image calibration set as the v4 and
  v5 detectors, so the three are comparable.
  *Finds the same 16 regions as v4 and v5 on the sample page and leads to the
  same 15 strings — a non-regression, which is all one page can show. What it
  also shows is that **the DB thresholds ship with the weights**: v6's own are
  `bin 0.2 / box 0.45 / unclip 1.4` against this library's `0.3 / 0.6 / 1.5`,
  both find all 16 regions, and the tighter defaults hand the recogniser a crop a
  few pixels smaller that reads its last character differently. Registered with
  the thresholds recorded next to it; 17.8 MB.*
- **`TextRecognizer` is now fed PP-OCR's own fit, and that is a behaviour
  change**: `fit="pad"` — scale the crop to the model's height, cap the width
  there, anchor it left and pad the remainder — is the default in place of
  `fit="stretch"`. It is the same rule `ocrLineFitWidth()` already applied to the
  direction classifier, and the same rule PaddleOCR's `resize_norm_img` applies.
  *Why it went unnoticed: for any crop WIDER than the input's aspect ratio (48x320
  is 6.7:1, which most page lines are) the width cap makes the two identical, so
  a page of long lines cannot tell them apart. Cut each line of the sample page to
  its leading 30% (1.5:1 to 5.7:1) and PP-OCRv4, the deployed recogniser, decodes
  15 of 15 of them to a prefix of the full line under the reference fit against 10
  of 15 under a stretch; at 20% it is 13 against 8. PP-OCRv6 is indifferent to the
  difference, which is not a reason to keep making it. `fit="stretch"` and
  `fit="letterbox"` remain available and `fit_width` reports what the last crop
  occupied.*
- **SigLIP base/16 — an image-text pair with one tower on the board**
  (`siglip_b16_224_fp16_rk3588.rknn` plus a precomputed text table and its label
  list). Same split as YOLOE: once the label set is chosen the text side is a
  fixed table, so it runs on the conversion host and the board gets an ordinary
  image encoder. Zero-shot classification is then a dot product against that
  table — `ImageEmbedder` and `cosineSimilarity`, both of which already existed.
  *Measured: `bus.jpg` -> `bus` at +0.092 against a runner-up of +0.040,
  `bird.jpg` -> `bird` at +0.080, `space_shuttle_224.jpg` -> `airplane`. Float,
  and this is the sharpest int8 failure in the registry: the int8 build compiles,
  runs, returns well-formed UNIT vectors, and puts every label within a
  thousandth of every other — `bus.jpg` comes back `skateboard +0.005`. The
  entire embedding space collapses with nothing reporting it, which is what a ViT
  does under PTQ. A board test pins that contrast so the claim stays checkable.*
- **`ImageEmbedder` accepts float-input models**, staging the crop through a host
  buffer instead of refusing. The models that most need a float build — image-text
  towers, ViTs — are exactly the ones int8 ruins, so the class that exists to turn
  an image into a vector should not be the thing that cannot drive them.
- **PP-OCRv6 medium recognition** (`ppocrv6_medium_rec_logits_rk3588.rknn`,
  `data/ppocr_keys_v6_18710.txt`), exported the same way v5 had to be — its
  softmax is 18710-way, further past what this runtime's f16 path will do.
  *The most confident of the three recognisers (0.930 against v5's 0.928 and v4's
  0.661), but the useful result is WHERE they differ: with no ground-truth
  transcription, agreement between separately trained models is the only evidence
  available, and v5 and v6 agree with each other on the one character v4 reads
  differently. Normalising v6's two conventions — ASCII parentheses and a space
  inside `OEM ODM` — they agree on 16 of 16 lines. v4 stays the default at 36 ms
  and 8 MB against v6's 40 MB. The v6 DETECTOR is absent for an upstream reason:
  paddle2onnx aborts with SIGABRT on it while converting the same release's
  recogniser fine.*
- **PP-OCRv5 recognition now works, and the earlier "this runtime cannot run it"
  was wrong** — `ppocrv5_server_rec_logits_rk3588.rknn`, with
  `data/ppocr_keys_v5_18385.txt`. Two independently exported v5 recognisers had
  each reproduced their Paddle reference exactly in the simulator and then read 1
  line of 16 on the board, which read as a property of an 18385-class head. It
  was narrower than that: the per-timestep distributions came back summing to
  0.64-1.00 with no peak, where the 6625-class v4 head sums to exactly 1.00. A
  softmax whose output does not sum to one is a mis-computed OPERATOR, not a
  mis-trained model — and CTC never needed it, since argmax is invariant under
  softmax. The export now emits LOGITS (range -42..+23, comfortably inside f16)
  and the softmax moves to the CPU for the score alone, via the
  `OcrRecConfig::apply_softmax` flag the header already carried for this case.
  *Reads 15 of 16 lines identically to the v4 recogniser at mean confidence 0.928
  against v4's 0.661; the one difference is a single character deep in a
  small-print ingredient list. It stays an alternative rather than the default:
  88 ms against 36, and 44 MB against 8. The lesson is about where a lost cause
  gets declared — "cannot run this model" and "cannot run this one operator" look
  identical from the decoded text, only the second is fixable, and telling them
  apart took one measurement that was available the whole time.*
- **A second semantic-segmentation model and an open-vocabulary mask branch**,
  both of which decode through existing code. `yolo26n_sem_640_{i8,fp16}` predicts
  the same 19 Cityscapes classes as PP-LiteSeg, so the two check each other:
  they label 92.1% of pixels identically with road at IoU 0.967, and it is 2.3x
  faster (21 ms of NPU against 45). `yoloe_11s_coco80_seg` adds YOLOE's mask
  branch, giving the 13-output yolov8n-seg layout that `InstanceSegmenter` reads
  unchanged — all 5 of yolov8n-seg's instances matched at IoU 0.76-0.98.
  *The semantic model is exported as LOGITS rather than the baked `[1,H,W]` class
  map ultralytics' ONNX export produces by default: an argmax inside the graph
  cannot be scored, and the copy-size argument for baking it disappears once the
  8x upsample is dropped too. Its calibration set is dashcam frames rather than
  the COCO subset the other YOLO builds use, and that choice is most of the
  accuracy — bcdl measured this network's int8 build agreeing with float on 61%
  of pixel decisions with a general stand-in; on street scenes it reaches 91.8%,
  with mIoU 0.746 showing where the cost really sits (the thin and rare classes,
  one of which int8 stops finding). Worth stating plainly: int8 differs from its
  own float by about as much as PP-LiteSeg differs from it.*
- **`yolo_head_classes()` answers for instance-seg heads too** — an
  open-vocabulary SEG build carries four tensors per scale instead of three, and
  a caller asking how many classes a model declares should not have to know
  which head family answers. It now falls back to the instance-seg resolver.
- **Check figures** — `benchmarks/bench.py --figures` draws one annotated image
  per task into `benchmarks/figures/`, and the README leads with the gallery.
  They exist because a timing table cannot be checked: a row reading `22 ms` and
  `18 vehicles` is perfectly consistent with eighteen boxes in the sky. Drawing
  happens in the SAME run that produces the numbers, so a figure cannot end up
  describing a different build from the row beside it, and a task whose figure
  throws is re-measured without it rather than dropped from the table.
  Several figures are about a contrast rather than a picture — the
  open-vocabulary one names a class COCO does not have, the face-recognition one
  shows the ALIGNED crops because the canonical pose is the model's contract, and
  the flow and feature ones use a known warp so every match has an exact right
  answer.
  *One OpenCV 5 behaviour change is baked into the text drawing: glyph advance
  now depends on stroke thickness (the same string measures 456 px at thickness 1
  and 496 px at thickness 2+), so the usual "fat black stroke behind a thin
  coloured one" outline renders the halo ~9% wider than the fill it is supposed
  to sit behind, leaving a ghost of the last few characters. The outline is drawn
  by repeating one thickness at 1 px offsets instead.*
- `tasks/face` — **identity embeddings** (`FaceRecognizer`, `FaceRecogConfig`),
  completing the face stack: RetinaFace finds the face and its five landmarks,
  `faceAlignTransform` puts them on the ArcFace template, and this returns the
  512-d unit vector that `cosineSimilarity` / `EmbeddingBank` already consume.
  With `arcface_r50_112_fp16_rk3588.rknn`, `Engine.face_recognizer()` and
  `rcdl.embed_face()`. The class owns the WARP, unlike the OCR crop it otherwise
  resembles, and reads `inputType(0)` to feed u8 or float32-in-0..255.
  *Why it owns the warp is measured, not asserted: the same face box-cropped
  instead of five-point aligned scores 0.493 against its aligned self, while
  rotation, scale, brightness, blur and JPEG q40 all stay in 0.980-0.999 and the
  four different people in the samples sit between -0.10 and +0.08. A box crop
  returns a well-formed unit vector with half the identity gone and nothing in
  the output says so. Float for a DATA reason: int8 needs a calibration set of
  aligned crops, which this repo cannot supply, while fp16 needs none and
  reproduces the fp32 ONNX to cosine 1.00000 on an identical crop — so on this
  network the choice of RESAMPLER (0.982-0.999 between the internal warp and
  cv2.warpAffine) moves the embedding more than the quantization does. Not
  established: an operating threshold, which would need two genuinely different
  photographs of one person.*
- `tasks/open_vocab` — open-vocabulary detection (YOLOE) with **no new decode**.
  The text side of YOLOE runs on the conversion host: a CLIP text embedding per
  prompt is folded into the classification convolution, so what reaches the board
  is an ordinary anchor-free LTRB head with one class channel per word and
  `DetectionPipeline` reads it unchanged. The vocabulary is therefore a
  conversion-time parameter, and the only runtime state is `rcdl::LabelMap`
  (class_id → prompt, `fromFile`/`fromList`, and `requireSize` against the class
  count the model declares). With `yoloe_11s_coco80_rk3588.rknn` and
  `yoloe_11s_streetwear_rk3588.rknn`, plus `Engine.label_map()` /
  `DetectionPipeline.num_classes` on the Python side.
  *`requireSize` is a hard check rather than a warning because the failure it
  catches is invisible: a labels file from a different build moves no box and
  changes no score, it only renames every result. Verified two ways — the COCO
  build agrees with yolov8n about where the bus is (IoU 0.906), and the
  six-prompt build finds four pairs of `sneakers`, a word COCO has no class for
  at all, each at the feet of a person yolov8n found. int8 reproduces every
  detection of the float model with the same word (6/6 and 5/5 at IoU > 0.7).*
- `tasks/panoptic_drive` — the library's first **anchor-based** detection head:
  `decodeYoloV5Anchor`, `AnchorDetector`, `AnchorDetectConfig` and `Anchor`
  (priors in model-input pixels). A cell predicts, per prior box, an offset from
  the cell and a multiplier on that prior's size — arithmetic the anchor-free
  LTRB decoder cannot express. With `yolop_cut_640_i8_rk3588.rknn`, whose two
  segmentation outputs (drivable area, lane lines) are ordinary 2-class logit
  volumes decoded by `Segmenter` bound to outputs 3 and 4 off the same inference,
  and Python bindings (`Engine.anchor_detector()`, `decode_yolov5_anchor`).
  *The `_cut` in the model name is the whole story: the published export bakes
  the decode into the graph out of `ScatterND` writes, which compiles without an
  error into a tensor whose objectness and class columns are never written — a
  detector reading it finds zero objects at any threshold. Cutting the graph at
  the three head convolutions and doing the arithmetic on the CPU reproduces the
  reference decode to 6.1e-05 over all 25200 candidates. On the board: all 7 of
  yolov8n's vehicles matched on a street frame at IoU 0.65-0.95, drivable area
  22% of the pixels and entirely below the horizon. The priors are part of the
  model, not a knob — decoding the same tensors with unit priors gives 114 boxes
  of median area 12 px² against the correct set's 18 of ~3000, matching nothing.
  The quantization result needs the right metric to see at all: on the board the
  int8 and fp16 builds agree on 99.76% of LANE pixels at an IoU of 0.762,
  because lane lines are 1% of the frame and agreement is dominated by the 99%
  that is correctly not a lane. Only that number moves —
  `quantized_algorithm="mmse"` lifts the lane IoU against the float ONNX from
  0.610 to 0.814 (drivable 0.905 to 0.982) while detection barely shifts, so a
  build scored on boxes alone would have shipped the worse one. int8 is what the
  tests use because the fp16 build takes float32 input and so cannot be
  letterboxed straight into the NPU tensor.*
- `tasks/wholebody` — top-down whole-body pose: one person's box in, the
  COCO-WholeBody 133 keypoints out (17 body, 6 feet, 68 face, 21 per hand).
  `cropGeometry` (the box padded by 1.25 and then GROWN to the model's aspect,
  never cropped to fit — that is where the hands and feet are), `decodeSimcc`
  (a 1-D argmax per axis at two bins per input pixel), `bodyPart`/`bodyPartRange`
  and `WholeBodyEstimator`. With `rtmw_s_133_256x192_fp16_rk3588.rknn`,
  `wholebody_demo` and Python bindings (`Engine.wholebody_estimator()`,
  `estimate_wholebody`, `crop_geometry`, `decode_simcc`, `body_part*`).
  The cost model is the inverse of `tasks/pose.h`'s: one inference per person
  (~25 ms) rather than one per frame, so a detector runs first.
  *Verified against the plain pose head — the first 17 of the layout are the COCO
  body joints in order, so a separately-trained bottom-up model answers the same
  question: median 5.2 px over 16 shared joints on a 541 px person. The other 116
  are checked structurally, since a mis-sliced layout would pass a body-only
  comparison: the 68 face landmarks land within 4 px of the nose and each hand
  cluster at its own wrist. Float on measurement — the int8 build matches on easy
  crops (median 1.1 px) and keeps 22 of 133 joints on a hard one.*
- `tasks/promptable_seg` — SAM-family segmentation: prompt with a click or a box,
  get the mask of whatever is there, with no class list anywhere. `encodeBoxPrompt`
  / `encodePointPrompt` (SAM's labels: 2 and 3 for a box's corners, 1/0 for a
  click padded with the `-1` point that lets one fixed-shape export serve both),
  `maskFromLogits` (projects a decoder logit map through the letterbox onto the
  source frame, so the padding never contributes) and `PromptableSegmenter`.
  With `edge_sam_3x_{encoder,decoder}_fp16_rk3588.rknn`, `sam_demo` and Python
  bindings (`Engine.prompt_segmenter()`, `prompt_mask`, `encode_box_prompt`,
  `encode_point_prompt`, `mask_from_logits`).
  The encoder/decoder split is visible in the API on purpose: encoding a frame
  costs ~350 ms and each prompt against that embedding ~140 ms.
  *Verified against a second model instead of against its own prompt: given
  yolov8n's bus box, the mask agrees with yolov8n-seg's bus mask at IoU 0.944
  while filling only 74% of the prompt box. Both halves ship float on
  measurement — the int8 encoder keeps large shapes (IoU 0.53-0.82) but a click
  that returns 3.5% of the frame in float returns 0.07% in int8, so the head
  refuses an int8 encoder rather than running one.*
  One trap is handled in the code because nothing else would catch it: the
  encoder emits the embedding NCHW and the decoder's input for it is reported
  NHWC, so it is transposed on the way across.
- `rcdl::floatToHalf` beside the existing `halfToFloat` (Python:
  `rcdl.float_to_half`) — the direction a CPU kernel writes in when the graph
  around it carries fp16. It sits on a hardware path, so it is checked against
  numpy's own conversion over 8k values including subnormals, the largest
  normal, and overflow to infinity, rather than a handful of spot values.

### Fixed

- The two OCR line-crop paths asked RGA for blits the hardware refuses. A crop
  fitted into a 320×48 recogniser input can land in a rectangle 11 px wide, and
  librga's `imcheck` **accepts** that and then fails at submit — an ioctl and a
  page of driver log per crop, before `PreprocBackend::Auto` falls back to the
  CPU and produces the right answer anyway. Measured on RK3588: a destination
  rectangle 32, 48, 64 or 80 px wide fails and 96 px works, so the recogniser and
  the direction classifier now go straight to the CPU below that, where a crop
  that small belongs regardless. *`docs/RGA.md`'s minimum-size row said "rejected
  → CPU"; that was the intent and not the behaviour, and it now says so — the
  measured boundary is not a simple minimum (a 320×80 source scaled up into
  320×96 works, an 80×128 source into the same destination does not), which is
  why the rule is applied where it is known rather than inside `rgaCanHandle()`.*

- `VideoDecoder` treated `MPP_NOK` from `decode_get_frame` as fatal. MPP returns
  it with a null frame to mean "nothing ready yet", so the frame pointer — not
  the return code — is the signal. The old rule happened to work at 1080p and
  killed every 4K H.265 stream.
- Rotated IoU ran its Sutherland–Hodgman clip in float32. When two boxes share
  an edge, every vertex on it has a signed distance of zero and rounding decides
  which side it falls on, so the polygon self-crossed and its area became
  unrelated to either box: `rotatedIoU(box, box)` returned **−39.6** for a
  rotated box instead of 1.0. Boxes in general position were unaffected, which
  is why a randomized cross-check would not have found it. The clip now runs in
  double.
- `scripts/sync.sh` never copied the root Markdown files to the board. They are
  whitelisted in `.gitignore` with `!/README*.md`, but rsync's gitignore filter
  does not honour those negations the way git does — which stayed invisible
  until a board-side `pip install .` failed with "Readme file not found".
- `PreprocBackend::Auto` fell through to an exception when RGA accepted a
  request at `imcheck` time and then refused it at submit. It now falls back to
  the CPU on a run-time refusal as well as a pre-flight one.
- The RGA letterbox painted its border with the **CPU**, and no ordering of that
  write is safe. Before the blit, librga's destination import discards it and
  the bands come back with 64-, 128- or 192-byte runs of stale content; after
  the blit, the band edge lands mid-cache-line and the fill's read-modify-write
  puts stale bytes back over pixels the hardware just wrote. Because the
  destination is normally the NPU's input tensor, reused every frame, both
  variants feed the model the previous frame's pixels — silently, since the
  boxes stay plausible. Measured on a 16-frame clip letterboxed 816x1088 →
  640x640, three runs of the same bytes disagreed on **7 to 16 of 16 frames**
  (boxes ~1 px, scores ~0.005); the same clip on a square canvas, which needs no
  border, was identical every time. The border is now **blitted by RGA** from a
  flat-grey source allocated once per format/pad/size: every write to the
  destination comes from one engine, in order, and the same three runs are now
  identical on every frame. Costs one extra RGA op (about +0.4 ms/frame at
  640x640: 2.39 ms to 2.8-2.9 ms of letterbox per frame).
  The CPU band fill remains the fallback for a destination RGA will not take.
  The hardware colour fill is still probed once on a private scratch buffer
  rather than by attempting it on a live destination (a rejected fill damages
  what it was pointed at).
- The RGA letterbox left a one-pixel band of the canvas unwritten when
  `dst - scaled == 1`, and did not even-align its destination rectangle for
  4:2:0 destinations. Since the destination is normally the NPU's input tensor,
  reused every frame, that band fed the model the previous frame's pixels.

### Known hardware limitations (RK3588, measured)

- **RGA colour fill is unusable when the board has more than 4 GB of RAM.** The
  driver routes `imfill` to the RGA2 core, which has no IOMMU and cannot map
  pages above 4 GB. `rgaFill()` falls back to a CPU fill after the first
  failure, and the letterbox paints only its border bands. See `docs/RGA.md`.
- **RGA3 scales within [1/8, 8], not the [1/16, 16] `imcheck` accepts** — the
  wider range belongs to RGA2, so a ratio outside the narrower window is routed
  there and fails at submit. `PreprocBackend::Auto` rejects it up front and also
  catches a run-time refusal.
- **Row strides must be aligned for RGA**: 16 pixels for 3-byte packed RGB and
  for YUV luma, 4 for 4-byte packed RGB. Images RCDL allocates always are; a
  foreign buffer (a `cv::Mat` over an 810-pixel-wide JPEG) may not be and takes
  the CPU path.
- **GRAY8 is refused by RGA on this board** in every direction, and falls back
  to the CPU.
- **MPP does not decode MJPEG through its streaming API.** JPEG is forced onto
  MPP's "advanced" path, where the caller must attach the destination frame to
  the packet's metadata (`KEY_OUTPUT_FRAME`) and the input packet must itself be
  backed by an `MppBuffer`. Without both, `decode_get_frame` returns
  `MPP_NOK` with a null frame forever and no info-change is ever raised.
  `JpegDecoder` therefore parses the JFIF `SOFn` header itself to size the
  output buffer before decoding — which also lets it reject progressive,
  arithmetic and lossless JPEG with an accurate reason (`lastError()`) instead
  of a guess. Baseline 4:2:0, 4:2:2, 4:4:4 and grayscale all decode and come
  back as NV12.

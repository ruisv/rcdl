# SAM 2.1 (hiera base+) — promptable segmentation

Meta's Segment Anything Model 2.1, hiera base+ — point at a thing, get its
mask. RCDL runs it as the same two-model split every promptable segmenter
here uses (`PromptableSegmenter`, `examples/sam_demo.cc`):

  * an ENCODER, once per frame: image [1,3,1024,1024] float 0..255 →
    `high_res_feats_0` [1,32,256,256], `high_res_feats_1` [1,64,128,128],
    `image_embed` [1,256,64,64];
  * a DECODER, once per prompt: the three encoder features + two prompt
    points → `iou_predictions` [1,3], `masks` [1,3,256,256] logits.

The prompt convention is SAM's and it is shared with the EdgeSAM builds: a box
is two points labelled 2 and 3, a click is one point labelled 1 (or 0 for
background) padded with a (0,0) point labelled −1. The decoder answers with
three masks (SAM 2 dropped SAM 1's fourth slot), each with its own predicted
IoU; `multimask` picks the best.

## Source files and licence

The weights are Meta's `sam2.1_hiera_base_plus` checkpoint (SAM 2.1 research
licence — **non-commercial**; check it before shipping, this is not the model
zoo's usual Apache-2.0). The ONNX pair this integration builds from is the
X-AnyLabeling-flavoured export (`vietanhdev/sam2.1_hiera_base_plus_20260221`):
encoder + decoder, normalisation done in Python around them, the decoder's
prompt axes left dynamic.

## Export

    python model_zoo/sam2/export_onnx.py \
        --encoder SAM21_DIR/sam2.1_hiera_base_plus.encoder.onnx \
        --decoder SAM21_DIR/sam2.1_hiera_base_plus.decoder.onnx \
        --out-dir D:/rcdl-sam21/onnx [--verify] [--sample data/images/bus.jpg]

Upstream pair → compilable graphs (see the script's docstring for each step):
the encoder is topologically sorted (the exporter emitted nodes out of order,
subgraphs included), its two If nodes are inlined (the conditions are constant
at the fixed input; verified equal to the source at cosine 1.000000 on all
three outputs), renamed, dead-pruned; the decoder's prompt tensors are frozen
to [1,2,2] / [1,2] and its mask-memory inputs (`mask_input` zeros,
`has_mask_input` 0) are folded into constants, so it takes five inputs. The
decoder rewrite also verifies at cosine 1.000000.

## Compile (open NPU backend, .rnpu)

The encoder's ONNX input is the NORMALISED image — the ImageNet mean/std are
not in the graph. The compiler folds them from raw 0..255 floats, exactly the
contract `PromptableSegmenter` feeds:

    PYTHONPATH=scripts python -m rnpu sam21_hiera_base_plus_encoder.onnx \
        sam21_hiera_base_plus_encoder_fp16.rnpu --input-type f32 --precision fp16 \
        --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
        --sample data/images/bus.jpg --ref enc_ref.npz

The decoder's five inputs are computed tensors, not images — feed them in the
ONNX order (NCHW) with `--plain-inputs`:

    PYTHONPATH=scripts python -m rnpu sam21_hiera_base_plus_decoder.onnx \
        sam21_hiera_base_plus_decoder_fp16.rnpu --precision fp16 --plain-inputs \
        --sample dec_in.npz --ref dec_ref.npz

`dec_in.npz` holds `in0`..`in4` (embed, the two high-res features, coords,
labels); build it by running the exported encoder in onnxruntime on the
letterboxed sample. Board check: `python -m rnpu.check model.rnpu ref.npz`
against `npu_run`.

## Two decoder builds: the default pair, and one with memory

`export_onnx.py --points 6 --keep-mask-memory` writes a second decoder,
`sam21_hiera_base_plus_decoder_mem.onnx`: the prompt tensors freeze to six
slots (the cosmoedge contract's width — the task's two-point prompt rides in
the first two, the rest stay the `(0,0)`/`-1` pad the prompt encoder reads as
nothing), and `mask_input` [1,1,256,256] / `has_mask_input` [1] stay REAL
inputs instead of folding to zeros. Compile it with the same `--plain-inputs`
line (its sample npz carries `in0`..`in6`), stage as
`sam21_hiera_base_plus_decoder_mem_fp16.rnpu`, and the task wires it by name:
`PromptableSegmenter.setMemoryMask(lowResLogits())` conditions the next
prompt on a previous answer (SAM 2's image-side mask memory), and
`clearMemoryMask()` drops it. Verify covers both paths in onnxruntime: the
no-memory run at cosine 1.000000 against the source decoder, and the
`has_mask_input=1` run accepted with the output visibly changing.

## Know before you go

* **The 1024 encoder is heavy.** The base+ hiera at 1024×1024 is a 264 MB
  graph, ~2.4 G params of conv stack; on RK3588 the fp16 encoder is seconds a
  frame, not EdgeSAM's 350 ms. Measured on two RK3588 boards without static
  simplification: **6.3–7.5 s a frame**; `--sim` brings it to **5.1 s** (NPU
  segment ~3.1 s of it — the hiera attention stack runs on the CPU: hundreds
  of CPU nodes beside hundreds of NPU convolutions). The decoder is **56–278 ms** a
  prompt depending on the board (NPU 28–136 ms). The three encoder outputs
  reproduce the float graph at cos 0.999989–0.999997; the decoder at
  0.999999; the full chain (identical input, board encoder → board decoder)
  at binary mask IoU **0.999+** against the onnxruntime chain.
* **Ambiguous prompts amplify encoder error.** The decoder's attention turns
  sub-0.001 % embedding differences into visibly different mask boundaries
  when the click is genuinely ambiguous (a single click mid-scene): two
  near-identical encodings can answer with masks at binary IoU ~0.6. With a
  decisive prompt (a box, or several clicks) the same chain reproduces at
  IoU 0.999+. Feed it prompts that say what you want.
* **Where the 5.1 s goes (fp16 build, `npu_run --profile` on RK3588):** the
  NPU takes 3.13 s (86 segments — the conv stack plus every qkv/proj/MLP
  projection as 1×1 linears), the **CPU the remaining ~2.0 s** (706 nodes:
  the window attention's dynamic matmuls, softmax, head transposes, and the
  NpuToCpu/CpuToNpu DMAs around them). The compiler's fused NPU `attention`
  unit cannot take over: a dynamic matmul is NPU-legal only up to **batch
  64** (`_matmul_dyn` in scripts/rnpu/npu.py), and windowed attention's
  batch is windows × heads — thousands. So the attention stack stays CPU in
  every variant tried: full int8 is worse overall (its conv legalization
  collapses to CPU float, 14.5 s total, embedding cos 0.772 — matching the
  earlier small-object measurement), `--ksplit-linear` changes nothing
  (the CPU matmuls are dynamic, not linears), and folding the qkv bias via
  a Gemm rewrite only adds reshapes and DMAs. The remaining levers are
  model-level: a smaller checkpoint or a lower input resolution, both
  ~linear in compute.
* **For latency-sensitive interactive and video use, EdgeSAM stays the
  default.** SAM 2.1 is expected to buy quality (occlusion, thin structures)
  at encoder-time cost, but this repository has not yet run a labelled quality
  comparison proving that gain; its current tests establish plumbing and
  numerical parity, not semantic superiority.
* **The task handles both generations.** `PromptableSegmenter` detects a
  SAM-2-shaped pair by the decoder's high-resolution-feature inputs and wires
  five inputs; a SAM-1-shaped pair (EdgeSAM) keeps the plain three-input path.
  The embedding / feature NCHW→NHWC transposition is per tensor, by name.
* **The decoder is prompt-shape frozen.** The public task API accepts one box
  or one click. With `--points 6` the graph's wider prompt tensors are filled
  with `(0,0)/-1` padding; this is not yet an API for arbitrary multi-point or
  box-plus-negative-click combinations.

## On-board task tests, and why the cosmoedge `.rknn` package is not it

`tests/test_tasks_board_py.py` carries SAM 2.1 cases for the 1024 pair (box
prompt vs the instance segmenter; a point and its three nestings), for the
separate memory decoder (memory participates; a new image drops both the old
answer and the memory), and for the optional 512 pair. The 512 case checks the
`orig_im_size` canvas wiring on a non-square image and compares its bus-box
mask with the 1024 pair, so it needs no unrelated segmentation model. Cases
skip when their model is not staged under `models/`; the 512 pair is
recognised under either the `sam21_hiera_base_plus_512_*` or `bp512_*` names.
The earlier 1024 cases found one real bug before passing: the head resolved
the decoder's outputs by fixed index, EdgeSAM's order, and refused SAM 2.1's
masks-first pair.

On 2027-01-01, RK3588 `192.168.111.3`, this branch built with Python, RKNN and
FFmpeg enabled (optional RGA/MPP disabled because that board's system headers
are older than these sources) gives **6 passed** for `pytest -k sam21` with
the registry's `yolov8n-seg_rk3588.rknn` staged (SHA-256
`56f08877…` matches `scripts/fetch_models.sh`). That comparison is SAM bus
mask IoU **0.945** against YOLOv8n-seg, with SAM covering 29.7 % of the frame.
The board's system `librknnrt` is 1.4.0 and lacks `rknn_mem_sync`, so the
`.rknn` comparison was run with `RCDL_RKNNRT=/home/linaro/rcdl-sam21/librknnrt.so`
(2.3.0) for that process only; the system library was not replaced. On the
same board the memory decoder's displaced click differs with memory on/off
(XOR fraction 0.081), same-click self-refinement is IoU 0.952, and the
512-vs-1024 bus mask is IoU 0.896.

The cosmoedge production package `prod_RK3588_6000001_SAM2_V1.0.0`
(`sam2_encoder.rknn` / `sam2_decoder.rknn`) is a **different model, not an
alternative build**: a sam2_hiera_**tiny** export from the Meta checkpoint
through `forward_image` (conv_s0/s1 projections), whose outputs share nothing
with this hiera base+ export (cos ≈ 0.02 between the two embeddings of the
same image), with an NHWC float32 encoder input and a six-point decoder —
the task can wire a six-slot graph, but its public API still supplies only a
box or one click in two slots. The package is also a `.rknn` compiled by a
toolkit newer than the librknnrt 2.0.0b0 these boards ship, so its decoder
does not even load there (`rknn_set_io_mem` fails). RCDL's route is the
`.rnpu` compiled from this directory's ONNX, which the task wires and the
board tests cover.

## RKNN2 adaptation: converting this pair with toolkit 2.5.0

The same ONNX (after `--sim`) also converts to the RKNN2 stack
(rknn-toolkit2 → `.rknn`, board side rknn-toolkit-lite2 + `librknnrt`),
validated with **toolkit 2.5.0 / librknnrt 2.5.0 / lite2 2.5.0** — no
version downgrade needed, provided one converter bug is routed around.

* **The crash and the real trigger.** Converting the `_sim` encoder crashes
  toolkit 2.5.0 in the `fuse_ops` pass
  (`_p_convert_rs_elements_rs_to_rs_gather_elements`, reduce.py:7059) with
  `ValueError: inputs or 'outputs' must be set!`. The suspicion falls on the
  swin `Reshape→Transpose→Reshape` window patterns, but they are innocent:
  the trigger is a **`MatMul(x, W) + Add(const bias)`** pair — the qkv/proj
  projections, 99 of them. Folding mean/std via `config()`, or baking the
  normalization in as an elementwise Mul/Add or a 1×1 Conv, all crash the
  same way; a graph whose projections are fused `Gemm`s (e.g. a sam2-src
  export) never does.
* **The fix: `gemmify2.py`.** Rewrites each `MatMul+Add` into
  `Reshape(x→2D) → Gemm(x2D, W, b) → Reshape(→3D)`, shape-inferred, verified
  at cos 1.00000000 against the original in onnxruntime. After the rewrite
  toolkit 2.5.0 builds the encoder cleanly, with or without mean/std
  folding. `conv_test.py` / `conv_test_ms.py` are the smoke scripts
  (without / with mean/std config; edit the paths in them for your run).
* **Board results, same model same input (RK3588, NPU core0, fp16,
  raw [0,255] RGB in for both stacks):**

  | stage | RCDL `.rnpu` | RKNN2 `.rknn` (2.5.0) |
  |---|---|---|
  | encoder | **5114 ms** (median, `--sim` build) | 7219.8 ms (median, n=10) |
  | decoder (mem build) | **76.5 ms** | 158.7 ms (median, n=20) |

  Accuracy is equivalent (RKNN2 vs onnxruntime fp32: encoder cos ≥
  0.999867, decoder cos ≥ 0.999953), so the gap is speed only. The decoder
  must be fed with `data_format='nhwc'` or the 4-D NCHW inputs
  transposed — the lite2 default silently answers otherwise.
  `rknn2_bench.py` loads a `.rknn` over lite2, auto-transposes, checks
  cosines against a reference npz, and times it.
* **Runtime note.** lite2 dlopens `/usr/lib/librknnrt.so` by absolute path —
  `LD_LIBRARY_PATH` and env tricks do not redirect it; the system library
  must be swapped (back up and restore around the run). Check the version
  you actually deployed (`strings librknnrt.so | grep 'librknnrt version'`)
  — the runtime used on the boards here reported **2.3.0** with the 2.5.0
  toolkit, and that combination loads and runs the `.rknn`s correctly
  (earlier attempts against 1.4.0 through eval_perf also executed them).
  The board-side `eval_perf` needs a `rknn_server` whose protocol matches
  (ship the one from `rknpu2/runtime/Linux/rknn_server/aarch64/`).
* **Where RKNN2's 8 s goes (`eval_perf` per-layer, perf_debug):** RKNN2
  *does* run the window attention on the NPU — `exSDPAttention`,
  `exWindow`, `exNorm` — which RCDL's compiler refuses (batch > 64). What
  it pays instead is a **giant per-block Transpose after each qkv**
  (`attn/qkv/MatMul_output_0_2d_mm_tp`): 452 ms on the NPU or 384/373/301/
  289 ms on the CPU for the first blocks, ~24 of them — the head reshuffle
  moves the whole [tokens, 3·heads·D] tensor per block. Summed: NPU ~6.4 s
  + CPU ~1.4 s. An export that lays qkv out per-head (fold the head swap
  into the projection weights) would delete most of that; RCDL reaches
  5.1 s without it because it never materialises the transpose, it keeps
  the attention on the CPU instead.

## The real lever: a 512-input re-export (`export_sam2_ckpt.py`)

The speed question was answered by shrinking the input, not by shaving the
1024 graph. SAM 2.1's absolute pos embed interpolates in `forward`, so the
same checkpoint runs at any square input — `export_sam2_ckpt.py` builds the
model straight from the Meta checkpoint with `model.image_size=512` (one hydra
override; `PromptEncoder` derives its sizes from it) and exports the pair at
any fixed size:

```
python export_sam2_ckpt.py --ckpt sam2.1_hiera_base_plus.pt \
    --config configs/sam2.1/sam2.1_hiera_b+.yaml --img-size 512 \
    --out-dir out --tag bp512
```

The wrapper keeps the X-AnyLabeling contract: the encoder takes the
NORMALISED image and returns the fpn's three maps (the 32/64-channel
high-res pair is the mask decoder's own `conv_s0`/`conv_s1` 1×1 projections
applied here, `image_embed` gets `no_mem_embed` added — exactly what
`SAM2ImagePredictor` does), the decoder takes the memory inputs plus
coords in its declared coordinate frame and an `orig_im_size` vector and
folds them itself. `PromptableSegmenter` already maps prompts into the
letterboxed encoder canvas, so it feeds `[inputWidth(), inputHeight()]` as
`orig_im_size`; feeding the source image's dimensions there would scale the
coords a second time on a non-square image.
Verified against the official predictor on the same image and the same
6-slot prompt: cosine 0.99999999999, iou identical.

Two things differ from the 1024 chain:

* torch 2.13 exports `nn.Linear` as a proper `Gemm` (bias fused) —
  **`gemmify2.py` is not needed**; the 2.5.0 fuse_ops crash never triggers.
* `onnxsim` needs **two rounds** (each round folds the shape machinery the
  previous one exposed); `export_sam2_ckpt.py` now applies them by default
  (`--sim-rounds 2`, or 0 for the raw graph). After round 2 the 512 encoder
  is 934 nodes, Mod and Shape both gone. The script saves a reference npz
  after simplification, plus `*_enc_bench.npz` /
  `*_dec_bench.npz` with inputs and outputs in model order (`in0..inK`,
  `out0..`).

Compile the exported pair and stage it under `models/` for the task tests:

```
PYTHONPATH=scripts python -m rnpu out/bp512_encoder.onnx bp512_encoder_fp16.rnpu \
    --input-type f32 --precision fp16 \
    --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
    --sample out/bp512_enc_bench.npz --ref out/bp512_enc_ref.npz
PYTHONPATH=scripts python -m rnpu out/bp512_decoder_mem.onnx bp512_decoder_mem_fp16.rnpu \
    --precision fp16 --plain-inputs \
    --sample out/bp512_dec_bench.npz --ref out/bp512_dec_ref.npz
mkdir -p models
cp bp512_encoder_fp16.rnpu models/sam21_hiera_base_plus_512_encoder_fp16.rnpu
cp bp512_decoder_mem_fp16.rnpu models/sam21_hiera_base_plus_512_decoder_mem_fp16.rnpu
```

The 512 decoder's eight inputs are, in order, `image_embed`,
`high_res_feats_0`, `high_res_feats_1`, `mask_input`, `has_mask_input`,
`point_coords`, `point_labels`, `orig_im_size`. The task wires all eight;
`orig_im_size` is `[512, 512]` (the encoder canvas). The board test finds the
pair under either the `bp512_*` names or the longer
`sam21_hiera_base_plus_512_*` staging names.

Board results (RK3588 192.168.111.3, NPU core0, fp16, same image):

| config | stage | RCDL `.rnpu` | RKNN2 `.rknn` (rt 2.3.0) | vs base+ @1024 |
|---|---|---|---|---|
| base+ @1024 (baseline) | enc | 5114 ms | 7219.8 ms | 1× |
| base+ @1024 | dec | 76.5 ms | 158.7 ms | 1× |
| **base+ @512** | enc | **1000.5 ms** | **1169.1 ms** | **RCDL 5.1× / RKNN2 6.2×** |
| **base+ @512** | dec | **14.2 ms** | **23.2 ms** | RCDL 5.4× / RKNN2 6.8× |
| **hiera_small @1024** | enc | **2891.5 ms** | **3670.9 ms** | RCDL 1.76× / RKNN2 2.0× |
| **hiera_small @1024** | dec | **55.5 ms** | **94.3 ms** | RCDL 1.4× / RKNN2 1.7× |

Numerical parity to each resolution's float graph is `.rnpu` cos ≥ 0.999886
(encoder) / 0.999999 (decoder); `.rknn` cos ≥ 0.9994 / 0.99968. Those numbers
are numerical parity, not semantic quality. A **task-level** run through
`PromptableSegmenter` on RK3588 `192.168.111.3` (Release; Python/RKNN enabled,
optional RGA/MPP disabled) measured on `bus.jpg`, warm, three-run medians:

| config | encode | box prompt | all three masks projected | encode + box |
|---|---:|---:|---:|---:|
| base+ @512 | 973.2 ms | 23.4 ms | 25.4 ms | **996.5 ms** |
| base+ @1024 | 5226.7 ms | 60.6 ms | 24.8 ms | **5287.1 ms** |

The same task call gives a 512-vs-1024 binary mask IoU of **0.8964** on that
one bus box (scores 0.890 / 0.978). That is one sample, not a labelled
quality benchmark: small-object, thin-structure and ambiguous-prompt quality
still need a labelled comparison. For a still image the encoder runs once and
each prompt is ~14–23 ms; at ~1 fps it is not a video-rate replacement for
EdgeSAM.

The head-reshuffle rewrite stays a paper option: at 512 the RKNN2 encoder
already sits 14 % behind RCDL (the transposes shrink with the token count),
so folding them into the weights is only worth it if a hard-1024
requirement ever comes back.

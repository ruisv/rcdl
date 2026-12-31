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

## Know before you go

* **The encoder is heavy.** The base+ hiera at 1024×1024 is a 264 MB graph,
  ~2.4 G params of conv stack; on RK3588 the fp16 encoder is seconds a frame,
  not EdgeSAM's 350 ms. Measured on two RK3588 boards: **6.3–7.5 s a frame**
  (NPU segment ~3.3 s of it — the hiera attention stack runs on the CPU: 741
  CPU nodes beside 529 NPU convolutions). The decoder is **56–278 ms** a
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
* **For anything interactive, EdgeSAM stays the default**; SAM 2.1 buys
  quality (occlusion, thin structures) at encoder-time cost.
* **The task handles both generations.** `PromptableSegmenter` detects a
  SAM-2-shaped pair by the decoder's high-resolution-feature inputs and wires
  five inputs; a SAM-1-shaped pair (EdgeSAM) keeps the plain three-input path.
  The embedding / feature NCHW→NHWC transposition is per tensor, by name.
* **The decoder is prompt-shape frozen.** Two points is the task's width: a
  box, or a click and its pad. Multi-point prompts (SAM 2's six-point form)
  are a different export, not a flag here.

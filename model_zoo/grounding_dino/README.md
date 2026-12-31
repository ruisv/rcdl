# GroundingDINO (phrase detection, open vocabulary at export)

GroundingDINO answers a fixed set of 900 queries, each a box and one logit per
**token of a text prompt** — not per class. A phrase of the prompt scores as
the largest token probability inside its token span, so what it finds is
whatever the prompt names: `person`, `bus`, `traffic light`, `red helmet` ...

RCDL runs the tiny build (`IDEA-Research/grounding-dino-tiny`, Apache-2.0,
HuggingFace's `GroundingDinoForObjectDetection`: Swin-T backbone, 900 queries,
256 text tokens, 800×800 input) with its own NPU runtime. The task class is
`GroundingDinoDetector` (`engine.grounding_dino_detector()` in Python), see
[`docs/API.md`](../../docs/API.md) and [`docs/CPP_API.md`](../../docs/CPP_API.md).

## The prompt is baked at export

GroundingDINO's text tower is BERT. A board NPU runtime takes image bytes, not
token ids, and BERT is a poor fit for it besides. So the text tower runs **once,
on the conversion host**, and the exported model is the image side only —
backbone, feature enhancer, decoder and both heads — with the prompt's text
features, token mask, position ids and text self-attention mask folded in as
constants:

```
inputs   pixel_values   [1, 3, 800, 800]  float32  RGB, ImageNet mean / std
outputs  logits         [1, 900, 256]     float32  pre-sigmoid token similarities
         pred_boxes     [1, 900, 4]       float32  cx, cy, w, h in 0..1 of the input
```

A different prompt is a different export (a new `.rnpu`), exactly as YOLOE's
vocabulary is a conversion-time parameter.

The token span of each phrase — where in the 256-token sequence its wordpieces
sit — depends on the BERT tokenizer and cannot be recovered from the model
file, so the exporter writes it beside the model as `<stem>.prompt.txt`:

```
# GroundingDINO prompt: <begin> <end> <label> (token span, end exclusive)
1 2 person
3 4 bus
```

For `person bus` the caption is `person. bus.`, tokenized
`[CLS] person . bus . [SEP]`: `person` is token 1, `bus` token 3. RCDL reads
this sidecar (`GroundingDinoPrompt::fromFile`), checks every span lies inside
the model's token count, and scores each phrase over exactly its span — the
run of wordpieces before the closing separator, as GroundingDINO's own
`get_phrases_from_posmap` does.

## Export the ONNX

On a host with `torch`, `transformers` (≥ 4.45 for
`GroundingDinoForObjectDetection`), `onnx`, `onnxruntime` (a build with CPU
`GridSample`, e.g. 1.32) and `numpy`:

```bash
python model_zoo/grounding_dino/export_onnx.py \
    --model IDEA-Research/grounding-dino-tiny \
    --labels person bus \
    --out grounding_dino_tiny_person_bus.onnx \
    --verify-image data/images/bus.jpg \
    --verify-tensors grounding_dino_tiny_person_bus_bus_ref.npz
```

The script prints the caption, each phrase's token span, checks that the
image-only wrapper reproduces the stock HuggingFace model bit for bit
(`< 1e-3` on both outputs) and, with `--verify-image`, the detections on one
image. With `--verify-tensors` it saves the float model's inputs and raw
outputs for the board's reference (`data/grounding_dino/` keeps the one for
`bus.jpg` and `person bus`: 4 people and 1 bus at the default thresholds).

Two things about the export are worth knowing, both handled in the script:

- **Deformable attention's sampling grid.** HuggingFace builds the grid in
  float64. ONNX Runtime's CPU `GridSample` and the NPU take float32, and opset
  17 calls the mode `bilinear` where PyTorch 2.9 writes `linear`. The export
  casts the grid to the value's dtype and normalises the mode name; without
  this the graph compiles and stops at its first deformable layer.
- **Padded tokens.** The stock contrastive head fills padded token positions
  with `-inf`. The decoder never reads them (a phrase's span ends before
  padding), but `-inf` constants in a graph compiled to fp16 invite overflow,
  so the export uses a finite floor (`-1e4`). The two-stage proposal top stage
  is unchanged: it takes the maximum over valid tokens only.

The script also writes the result of a constant all-ones mask resize
(`F.interpolate`) as a constant instead of a `Resize` node. Left as nodes,
`scripts/rnpu` folds them through ONNX's reference implementation, whose
Python loop spends minutes on an 800×800 mask.

## Compile for the open NPU backend

```bash
PYTHONPATH=scripts python3 -m rnpu grounding_dino_tiny_person_bus.onnx \
    grounding_dino_tiny_person_bus_fp16.rnpu \
    --shape 1,3,800,800 --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
    --precision fp16 --sample data/images/bus.jpg \
    --ref ref_bus.npz
```

The mean / std are the ImageNet values in 0–255 units: the input is RGB u8
NHWC, normalised inside the build. (`--bgr` is not set: `bus.jpg` and the
normalised pixels are RGB, as `model_input="rgb888"` in RCDL states.)

The compiled model is fp16: 5,817 nodes, 1,348 convolutions, 48 `GridSample`
(deformable attention) and the reshape / transpose traffic of a DETR family
model. `--sample` feeds the float model in onnxruntime and `--ref` keeps its
outputs, for `rnpu.check` on the board (see
[`docs/NPU_COMPILER.md`](../../docs/NPU_COMPILER.md)). On a host CPU the
compile takes a couple of minutes; most of it is the one onnxruntime run that
measures activation ranges.

Place the `.rnpu` in `models/` with the sidecar beside it under the **same
stem**:

```
models/grounding_dino_tiny_person_bus_fp16.rnpu
models/grounding_dino_tiny_person_bus_fp16.prompt.txt
```

## On the board

```python
import cv2, rcdl

det = rcdl.Engine("models/grounding_dino_tiny_person_bus_fp16.rnpu") \
          .grounding_dino_detector()          # prompt from the sidecar beside the model
img = cv2.imread("bus.jpg")
for d in rcdl.detect_grounding_dino(det, img):
    print(det.prompt.label(d.class_id), d.score, d.x1, d.y1, d.x2, d.y2)
```

`grounding_dino_detector()` defaults to the sidecar `<model stem>.prompt.txt`;
pass a `GroundingDinoPrompt` or a path to override it. Defaults:
`box_thresh=0.35`, `text_thresh=0.25`, `max_dets=300`, `model_input="rgb888"`.
The image is **stretched** to 800×800 (no letterbox, as the model is trained)
and boxes come back in source pixels. There is no NMS — a DETR-family head.

`tests/test_grounding_dino_board_py.py` is the board test: the 5 detections on
`bus.jpg` against the float model's (`data/grounding_dino/grounding_dino_tiny_person_bus_bus_ref.npz`),
IoU > 0.97 and score within 0.03, on one core and on all three.

### Measured on RK3588

RK3588 (8 cores, RKNPU driver, `--precision fp16`, one NPU core, RCDL 0.15.0
build, 2026-12-31, `bus.jpg` 810×1080):

| | |
|---|---|
| `.rnpu` (fp16) | 6.8 s per frame, warm |
| detections on `bus.jpg` | 5 (4 person, 1 bus), the float model's 5 |
| IoU to the float boxes | 0.997 – 0.999 |
| score difference vs float | ≤ 0.008 |
| box difference vs float | ≤ 0.7 px |

A second RK3588 board (kernel 6.1 with the DRM `rknpu` driver, same `.rnpu`
build, three `rknn3_transfer_proxy` processes and the cosmo engine running)
reproduces the same 5 detections (IoU 0.997 – 0.999, scores within 0.008,
boxes within 0.7 px) at 9 – 10 s per frame on one core and 9.2 s on all three:
the host CPU, not the NPU, sets the pace.

The CPU side dominates: the NPU part is under a second, and the 48
deformable-attention `GridSample` nodes with their surrounding scatter /
gather / reshape / transpose traffic stay on the CPU. Raw logits and boxes of
low-scoring queries can differ more than the kept detections: the two-stage
proposal topk swaps queries that sit on its cut-off, far below the thresholds.
This is a conversion to test the task end to end, not a real-time build.

## Tests

- `tests/test_grounding_dino.py` — the C++ pure decoder and prompt parser
  against a numpy oracle (compiles `tests/native/grounding_dino_driver.cc`,
  runs anywhere with a C++17 compiler).
- `tests/test_grounding_dino_py.py` — the same through the compiled Python
  module (`decode_grounding_dino`, `GroundingDinoPrompt`).
- `tests/test_grounding_dino_board_py.py` — the board test above, skipped
  without the `.rnpu` build (`RCDL_GROUNDING_DINO_MODEL` overrides the path).

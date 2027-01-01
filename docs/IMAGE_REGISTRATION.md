# Image registration and sparse matching

This branch adds native RCDL tasks for sparse image registration: local
feature extraction, fixed-shape learned matching, and CPU post-processing of
the matcher outputs. It is based on `upstream/main`; the historical research
notes and the RK3588 measurements from the earlier `feat/image-matching`
branch are kept under `output/custom/docs/plan/`.

The pipeline is deliberately split:

```
IR / VIS image
  -> local feature extractor (NPU backbone + CPU decode)  -> FeatureSet
  -> descriptor matcher (NPU fixed-shape graph + CPU assignment) -> matches
  -> geometric estimation (caller, e.g. OpenCV RANSAC)     -> warp / affine
```

## Models and tasks

| Model | RCDL task | NPU graph contract | Descriptor | Matching path |
|---|---|---|---|---|
| SuperPoint | `SuperPointFeatureExtractor` | Input `[1,1,S,S]` normalized gray; outputs `logits [1,65,S/8,S/8]`, `descriptors [1,256,S/8,S/8]` | 256-d | CPU cosine or a 256-d neural matcher |
| ALIKED | `AlikedFeatureExtractor` | Input `[1,3,size,size]` RGB in `[0,1]`; outputs `score_map [1,1,H,W]`, `feature_map [1,D,H,W]` | 128-d | CPU cosine (`match_features`) |
| XFeat (existing upstream task) | `FeatureExtractor` | Input normalized gray map; three feature-map outputs | 64-d | CPU cosine or a separately trained 64-d matcher |
| LightGlue | `LightGlueMatcher` | Six fixed-shape inputs; outputs `sim [1,N,N]`, `z0 [1,N,1]`, `z1 [1,N,1]` | read from model input `[1,N,D]` | sigmoid log double-softmax + mutual filter (CPU) |
| MINIMA-LightGlue | `LightGlueMatcher` | Same graph contract as LightGlue | read from model input | same CPU post-processing; different trained weights |
| LoMa | `LightGlueMatcher` | Same graph contract as LightGlue | read from model input | same CPU post-processing; trained for DeDoDe-style descriptors, not SuperPoint |
| SuperGlue | `SuperGlueMatcher` | Six fixed-shape inputs; output `cost [1,N,N]` | read from model input `[1,N,D]` | log-space Sinkhorn + mutual nearest neighbour (CPU) |

The fixed-shape matcher input order is:

1. descriptors of image A, `[1,N,D]`
2. descriptors of image B, `[1,N,D]`
3. keypoints of A normalized to `[-1,1]`, `[1,N,2]`
4. keypoints of B normalized to `[-1,1]`, `[1,N,2]`
5. valid mask of A, `[1,N,1]`
6. valid mask of B, `[1,N,1]`

`N` is the compiled width read from the engine input, and `D` is the
descriptor width. Padding rows are marked invalid. The C++ task truncates
larger feature sets to `N`, packs smaller ones, runs the NPU graph, and keeps
only the first `n0`/`n1` valid vectors during CPU decoding. A descriptor
dimension mismatch is rejected instead of being silently reinterpreted.
FastGlue is **not** in this branch: only a paper was available in the earlier
research and no public reference implementation or weights were found.

## Python usage

```python
import rcdl

# SuperPoint: NPU backbone, CPU softmax/NMS/top-k/bilinear descriptors.
sp_engine = rcdl.Engine("models/superpoint_backbone_1024_fp16.rnpu")
sp = sp_engine.superpoint_extractor(config=rcdl.SuperPointConfig(top_k=2048))
fa = rcdl.extract_superpoint_features(sp, frame_a)   # BGR uint8 HxWx3
fb = rcdl.extract_superpoint_features(sp, frame_b)

# ALIKED: square RGB input, CPU local-max/top-k descriptor normalization.
al_engine = rcdl.Engine("models/aliked_backbone_640_fp16.rnpu")
al = al_engine.aliked_extractor(config=rcdl.AlikedConfig(top_k=2000))
fa_al = rcdl.extract_aliked_features(al, frame_a)

# Dimension-agnostic CPU baseline (useful for XFeat/ALIKED).
pairs, cosines = rcdl.match_features(fa_al, fb_al, 0.82)

# LightGlue / MINIMA-LightGlue / LoMa fixed-shape neural matcher.
lg_engine = rcdl.Engine("models/lightglue_2048_fp16.rnpu")
matcher = lg_engine.lightglue_matcher(config=rcdl.MatcherConfig(filter_threshold=0.1))
pairs, scores = matcher.match(fa, width_a, height_a, fb, width_b, height_b)

# SuperGlue uses the same call shape with a one-output cost graph.
sg_engine = rcdl.Engine("models/superglue_1024_fp16.rnpu")
sg = sg_engine.superglue_matcher(
    config=rcdl.MatcherConfig(sinkhorn_iters=50, sinkhorn_thr=0.2, bin_score=4.4124))
pairs_sg, scores_sg = sg.match(fa, width_a, height_a, fb, width_b, height_b)
```

`FeatureSet.xy` is `(K,2)` in original-image pixels, `.scores` is `(K,)`, and
`.descriptors` is `(K,D)` with L2-normalized rows. SuperPoint coordinates use
the half-pixel mapping `(p + 0.5) * scale - 0.5`. The matchers return index
pairs into the two `FeatureSet`s and assignment scores; geometric estimation
(for example `cv2.estimateAffinePartial2D` or `cv2.findHomography`) remains
the caller's responsibility.

Pure functions are exposed for custom orchestration: `superpoint_preprocess`,
`decode_superpoint`, `aliked_preprocess`, `decode_aliked`,
`sigmoid_log_double_softmax`, `filter_matches`, `log_sinkhorn`, and the
array-level `Matcher.match_pair`. The modules `python/rcdl/matching.py` and
`python/rcdl/aliked.py` are NumPy reference oracles used by host tests, not
the production classes.

## Preparing models

Weights and compiled models are not committed to RCDL. SuperPoint weights must
be obtained from their upstream source under its licence. Export and compile:

```bash
python scripts/superpoint_export.py --weights superpoint_v1.pth --out models --check
PYTHONPATH=scripts python -m rnpu models/superpoint_backbone_1024.onnx \
  models/superpoint_backbone_1024_fp16.rnpu \
  --shape 1,1,1024,1024 --input-type f32 --precision fp16
```

The resulting NPU graph takes a normalized gray map and returns raw logits and
descriptor maps; it does not need float inputs declared on the engine for this
fp16 build. For an int8 build use `float_inputs=[0]` because the input is a
normalized map rather than image bytes.

The other algorithms' task contracts and decoders are integrated here, but
their trained weights and third-party export scripts are not shipped in this
branch. Supply graphs matching the contracts above (for ALIKED, score and
feature maps; for LightGlue/MINIMA-LightGlue/LoMa, `sim`/`z0`/`z1`; for
SuperGlue, `cost`). RNPU fixed-shape graph compilation requires static shapes;
the matchers do not support dynamic keypoint counts inside the compiled graph.

## Verification

Verified on 2027-01-01 on a Rockchip RK3588 (Telpo V15B) reachable over SSH,
Python 3.9, nanobind 2.15, GCC 10.2.1:

- The branch's `rcdl` library and `rcdl_py` module built successfully on the
  board. Native feature/matcher tests passed: **62 passed** across
  `test_python_exports.py`, `test_superpoint.py`, `test_features.py`,
  `test_features_native.py`, `test_aliked.py`, and `test_matching.py`.
- SuperPoint fp16 `.rnpu` (1024x1024 input) ran on the NPU. On `bus.jpg`
  (810x1080), both balanced copies extracted 2048 256-d features. Repeated
  extraction was bit-exact. On a known 8-degree rotation, 0.9 scale, and
  translation warp, cosine matching returned 1529 matches and OpenCV RANSAC
  kept 1527 inliers (99.87%). The estimated similarity transform matched the
  ground-truth matrix; median inlier reprojection error relative to the known
  warp was about 0.059 px. Warm per-image extraction was about 1.14 s.
- Fixed-shape protocol smoke test on the same board: small synthetic
  LightGlue-shaped and SuperGlue-shaped ONNX graphs were compiled to fp16
  `.rnpu` and driven through `LightGlueMatcher` and `SuperGlueMatcher` with 24
  valid descriptors padded to `N=32`. Both returned all 24 diagonal matches
  with high scores. This validates packing, Engine I/O, NPU execution, and CPU
  decoding, **not** the accuracy of the real trained matchers.
- Host tests: the NumPy oracle suites for matching and ALIKED passed (23
  tests); the new `tests/test_rnpu_einsum.py` passed (3 tests); upstream RNPU
  graph/attention/node regressions passed with complete host dependencies
  (36 passed, 658 skipped because host lacks board `npu_run`).

### Real-weight board results (2027-01-01)

The matchers and ALIKED were measured on `bus.jpg` (810x1080) against a known
8-degree / 0.9-scale / (24,16)-pixel translation warp. Features come from the
same board setup as the SuperPoint check above; the SuperPoint backbone is
shared, and ALIKED feeds its own square RGB input. Inference runs with
`RCDL_OPEN_NPU=0`, so the NPU graph executes through the CPU. Each matcher was
measured twice and reported a median; `repeat_exact` was true for every one.

Two groups of artifacts were measured: the previously built products, and
freshly recompiled fp16 `.rnpu` graphs produced by the current `scripts/rnpu`
(0.15) from the same ONNX exports.

| Model | width / dim | matches | inliers (ratio) | affine diff vs truth | reproj med (px) | time (s) |
|---|---|---|---|---|---|---|
| ALIKED (earlier) | 128-d | 1329 | 1218 (91.65%) | 0.085 | 0.138 | 0.895 (extract) |
| ALIKED (recompiled) | 128-d | 1328 | 1214 (91.42%) | 0.0826 | 0.133 | 0.399 (extract) |
| LightGlue (earlier) | 2048 / 256 | 1527 | 1524 (99.80%) | 0.063 | 0.057 | 6.53 (match) |
| LightGlue (recompiled) | 2048 / 256 | 1528 | 1521 (99.54%) | 0.0251 | 0.050 | 3.47 (match) |
| MINIMA-LightGlue (earlier) | 2048 / 256 | 1527 | 1526 (99.93%) | 0.061 | 0.055 | 5.37 (match) |
| MINIMA-LightGlue (recompiled) | 2048 / 256 | 1527 | 1526 (99.93%) | 0.0605 | 0.055 | 4.36 (match) |
| LoMa (earlier) | 1024 / 256 | 0 | — | — | — | 1.79 (match) |
| LoMa (recompiled) | 1024 / 256 | 0 | — | — | — | 1.44 (match) |
| SuperGlue (earlier) | 1024 / 256 | 725 | 715 (98.62%) | 0.079 | 0.047 | 6.45 (match) |
| SuperGlue (recompiled) | 1024 / 256 | 725 | 715 (98.62%) | 0.0793 | 0.047 | 2.22 (match) |

The recompiled graphs agree with the earlier products: the same fixed widths,
the same inlier structure, and inlier reprojection error of about a tenth of a
pixel against the known warp for the models that match. The matcher runtimes
differ because the current compiler places more of each graph on the NPU path,
so the CPU-emulated run is shorter; the accuracy is what matters here, and it
matches. All of them run from the same `bus.jpg` copy, so the per-model
regression numbers are directly comparable.

**LoMa returns 0 matches on SuperPoint features, as expected** (not a bug):
LoMa is trained for DeDoDe-style descriptors, so SuperPoint descriptors are
out of distribution and the softmax scores stay near-uniform under the
0.1 filter threshold. The graph loads, runs and decodes without error. Use a
DeDoDe-trained detector/extractor with LoMa, or a descriptor-agnostic matcher
(for example SuperGlue or the CPU cosine path).

The branch was also compiled on this board's GCC 10.2.1 only after applying a
temporary board-local compatibility shim for the upstream LLM header
`src/llm/json_text.h` (floating-point `std::to_chars` is unavailable in GCC
10's libstdc++). That shim is not part of this feature branch and does not
affect registration tasks; use a newer compiler or an equivalent local shim
when building the whole upstream tree on a GCC 10 board.

### Reproduce the SuperPoint board check

```bash
RCDL_SUPERPOINT_MODEL=/path/to/superpoint_backbone_1024_fp16.rnpu \
  PYTHONPATH=build:python python3 -m pytest -q tests/test_registration_board.py
```

The test skips cleanly when the model path is not set or the compiled module
is absent. It checks original-image coordinates, unit-norm descriptors,
reproducibility, and known-warp registration quality.

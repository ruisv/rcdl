# RGA — the 2-D engine, and what it will and will not do

RCDL's rule is that **RGA does every resize, colour-space conversion and
letterbox**, and the CPU paths in `preproc/letterbox_cpu.h` exist only as a
guarded fallback. This page is what we measured on RK3588 while making that
true: the constraints that decide when RGA is used, one hardware limitation
that forced a design change, and the accuracy relationship between the two
backends.

Everything here was measured on an RK3588S board — Linux 6.1, librga 2.2.0
(`RGA_api v1.10.4`, hardware `RGA_2_Enhance RGA_3`), 16 GB of RAM.

## 1. The one call that matters

```c++
rcdl::LetterboxInfo lb = rcdl::letterbox(dst, src, /*pad=*/114);
```

`dst` is normally not a scratch canvas at all — it is the NPU's input tensor:

```c++
rcdl::ImageView in = rcdl::engineInputView(engine, 0, rcdl::PixelFormat::RGB888);
rcdl::letterbox(in, decoded_frame.view());   // NV12 dma-buf -> RGB888 tensor
engine.infer();
```

`Engine` allocated that tensor with `rknn_create_mem` and bound it once with
`rknn_set_io_mem`, so it is a dma-buf. `engineInputView()` hands RGA its fd, and
a single `improcess()` crops, scales, converts NV12 → RGB888 and lands the
result in the buffer the NPU is about to read. **No intermediate canvas, no CPU
copy, no per-frame allocation.** That is the whole reason the preproc layer is
shaped the way it is.

`improcess(src, dst, pat, srect, drect, prect, ...)` is what makes it one pass:
`srect` is the crop, `drect` is where it lands (so scaling and centring are the
same operation), and the format difference between the two buffers is the colour
conversion.

## 2. When RGA is used, and when it is not

`PreprocBackend::Auto` (the default) asks `rgaCanHandle()` — which runs librga's
own `imcheck` — and falls back to the CPU when the answer is no. The RGA3
constraints that trigger that:

| Constraint | Value | What happens outside it |
|---|---|---|
| Scale factor | 1/8 .. 8 (RGA3; 1/16 .. 16 on RGA2 with low buffers, §3.1) | rejected → CPU |
| Minimum source for a scaled op | 68 × 2 (documented) | **not** rejected — see below |
| Maximum dimension | 8192 | rejected → CPU |
| YUV row stride | 16-byte aligned | rejected → CPU |
| YUV width/height | even | rejected → CPU |

`rcdl::Image::alloc()` and `strideAlign()` apply the 16-pixel YUV alignment for
you, so buffers RCDL allocates are always acceptable; a buffer from somewhere
else may not be.

**The minimum-size row is the one `imcheck` does not enforce**, and it is worth
knowing before trusting `rgaCanHandle()` on small rectangles. Measured on this
board with a scaled RGB888 blit, a destination rectangle 32, 48, 64 or 80 px
wide is *accepted by the check* and then fails at SUBMIT — `Failed to call
RockChipRga interface`, an ioctl and a page of driver log per call — while 96 px
wide works. The op still produces the right answer, because `PreprocBackend::Auto`
falls back to the CPU after the failure; what it costs is the wasted submit and
the noise. OCR hits this on every short line crop, so the two line-crop paths in
the Python layer go straight to the CPU below 96 px rather than asking.

The rule was not pushed into `rgaCanHandle()` because the measured boundary is
not a simple minimum: a 320×80 source scaled *up* into a 320×96 destination
works, while an 80×128 source scaled into the same destination does not. Encoding
half a rule there would trade a loud failure for a silent slowdown on shapes that
do work.

Ask before you commit, without an exception:

```c++
std::string why;
if (!rcdl::rgaCanHandle(dst, src, &why)) { /* why says which rule it broke */ }
```

To know which backend actually ran on a given frame — the thing to check when a
frame is unexpectedly slow — pass the out-parameter, or read
`DetectionPipeline::lastBackend()`:

```c++
rcdl::PreprocBackend used;
rcdl::letterbox(dst, src, 114, rcdl::PreprocBackend::Auto, range, &used);
```

It names the backend that scaled the picture: RGA also when the CPU only had to
add the grey border, the CPU when it made the whole picture, which on the NPU's
input it does whenever RGA cannot paint the border (§7).

## 3. Two generations of core, and the 4 GB line

RK3588 has **two RGA3 cores and one RGA2 core**, and they are not
interchangeable. Rockchip's own numbers, confirmed by the driver's
`/sys/kernel/debug/rkrga/hardware` on this board:

| | RGA3 (×2) | RGA2 (×1) |
|---|---|---|
| MMU | 40-bit IOMMU — all memory | **32-bit — nothing above 4 GB physical** |
| Input / output | 68×2 .. 8176×8176 / 8128×8128 | 2×2 .. 8192×8192 / **4096×4096** |
| Scale | 1/8 .. 8 | 1/16 .. 16 |
| Row stride | 16-byte aligned | 4-byte aligned |
| Only here | AFBC | **colour fill**, ROP, palette, GRAY8 (YCbCr400), YUV planar, mosaic |

An **RK3576** is different: it has **two RGA2 cores and no RGA3**, and both sit
behind an IOMMU that maps all memory. Nothing in §3.1 applies there: colour fill,
GRAY8 output and scale ratios up to 16× run from ordinary `system` buffers (measured on a
16 GB board, on buffers the driver reports above 4 GB). The two cores give the same
bytes (six kinds of job, 20 runs each), so RCDL lets a job run on either; from
several threads, 1080p NV12 → 640×360 RGB goes from about 600 to about 1160 a
second. RCDL tells the chips apart by the device tree; where that cannot be read (a
container that hides it), an RK3576 is treated as in §3.1, on one core.

Two consequences shape everything below, on an RK3588.

### 3.1 What the 4 GB line does

**Symptom.** Every `imfill` fails, on any pixel format, from malloc or from
the `system` dma-heap:

```
IM_STATUS 0: Failed to call RockChipRga interface
rga: RGA_MMU unsupported memory larger than 4G!
rga: scheduler core[4] unsupported mm_flag[0x0]!
```

Colour fill is RGA2's feature, RGA2 cannot map a page above 4 GB, and on a
16 GB board that is where a `system` allocation lands. The same wall stops
GRAY8 and any scale ratio beyond 8×. There is no bounce buffer, kernel option
or device-tree property that changes this; Rockchip's FAQ (Q4.5) says exactly
that colour fill and YUV planar "must allocate memory within 4G", from the
`system-dma32` dma-heap.

**What RCDL does.** The buffer carries the fact:

- `DmaBuf::Heap::SystemDma32` allocates from `/dev/dma_heap/system-dma32`,
  and a `DmaBuf`, `Image` or `ImageView` from it says so (`below4G()` /
  `ImageView::below4g`). `VideoDecConfig::pool_heap = SystemDma32` puts the
  whole decoder pool there, and every frame it hands out is flagged (Python:
  `VideoDecoder(pool_heap="system-dma32")`, `VideoFrame.below_4g`).
- An op that needs RGA2 runs on the hardware **only when both buffers are
  flagged** (or the board has no memory above 4 GB at all, or is an RK3576 — the
  cases where the ordinary heap is probed, once, on a private scratch buffer). Otherwise
  `rgaCanHandle()` answers no up front and the `Auto` backend takes the CPU
  path, without a failed ioctl and a page of kernel log per frame. The
  hardware fill goes the same way: `rgaHwFillUsable(dst)` is per buffer, and
  `rgaFill()` writes with the CPU when it is false.
- The NPU's input tensors are allocated by the RKNN runtime and are never
  low, so nothing that targets them can use the fill — which is why the
  letterbox border is a **blit** (§3.3), not a fill.

The dma32 heap is the low quarter of a 16 GB board and shared with the kernel
and CMA: it is the heap for the few buffers that need it, not a default.

### 3.2 The driver load-balances, so RCDL pins the core

Left to itself the driver gives a job both cores can do to whichever is free —
and the two **do not resample the same way** (Rockchip FAQ Q2.22: the sampling
phase differs, the picture shifts). Measured here, a 1080p NV12 frame scaled
to 640×360 on RGA3 and again on RGA2 differed in **78% of its bytes, by up to
147 LSB**, while two RGA3 runs were identical. A pipeline whose frames landed
on either core would therefore not be reproducible — the same non-determinism
§3.3 fought, from the other side.

So every op in `preproc/rga.cc` pins the core it wants right before it
submits: RGA3 for resize / convert / letterbox / copy, RGA2 for fill, GRAY8 and
the wide ratios. `imconfig(IM_CONFIG_SCHEDULER_CORE, …)` is **thread-local**
(measured: a fill from a fresh thread ran while the main thread was pinned to
RGA3), so the async pipeline's workers do not interfere. A board without one
family (RK356x has only RGA2) gets the one it has.

This is also what makes RCDL work on a stock kernel: without the pin, the
driver can hand a copy or a 1/4 downscale to RGA2 because RGA2 was idle,
discover at map time that the buffer is above 4 GB, and fail — a kernel patch
that re-routes such jobs is one answer, the pin is the one that ships with the
library.

### 3.3 The letterbox border is a blit, because a CPU fill is not reproducible

With the hardware fill out of reach for NPU tensors, the obvious substitute is
to paint the letterbox border with the CPU. **Do not**, and this is the
sharpest measurement in this document, because the failure is invisible.

Setup: a 16-frame 816x1088 H.264 clip, decoded on the VPU, letterboxed by RGA
into a 640x640 NPU input tensor (so padX = 80, padY = 0), YOLOv8n. The same
clip, the same bytes, the same process, run three times:

| border | frames whose detections changed between runs |
|---|---|
| CPU fill after the blit | **7 to 16 of 16** (boxes moving ~1 px, scores ~0.005) |
| CPU fill before the blit | **16 of 16** |
| no border fill at all | 0 of 16 |
| square canvas, so no border at all | 0 of 16 |
| **grey source blitted by RGA** | **0 of 16** |

The decoded frames are bit-identical across runs (checked), RGA's letterbox is
bit-identical when repeated on one frame, and `rknn_run` is bit-identical on one
input. Only the CPU border is not, and it does not merely corrupt the border: a
band edge lands mid-cache-line, so filling it is a **read-modify-write of a
line the hardware just wrote**, and whichever of the two writebacks lands second
wins. Filling before the blit loses the band instead — librga's cache
maintenance on import discards the CPU's writes — which is the same effect from
the other side. There is no order that is safe.

So `rgaLetterbox()` paints the border with **RGA**: a small flat-grey source
(allocated once per format/pad/size, CPU-written once, thereafter read-only) is
stretched over the whole canvas, and the image blit lands on top of it. Every
write to the destination then comes from one engine, in order. It costs one
extra RGA op — letterboxing 1080p into a 640x640 canvas went from 2.39 ms/frame
to 2.8-2.9 ms across four runs, so about **+0.4 ms/frame** — and buys a pipeline
whose output does not depend on timing.
On an RK3576, whose RGA2 cores reach every page, an RGB or BGR canvas is filled
with the colour fill instead, still before the image blit and on the same
engine: the same bytes without a source to read.
The CPU band fill remains as the fallback for a destination RGA will not take as
a blit target, which is not the NPU-input path.

Worth stating plainly, because it is the reusable lesson: **the bug was not that
results were wrong, it was that they were not the same twice.** Nothing failed,
no ioctl returned an error, and every box looked reasonable. It surfaced only
when a new test compared two runs of the same clip frame by frame.

### 3.4 The box overlay is CPU work, and that is the measurement talking

Drawing detection outlines on the decoded frame *can* go to the hardware now
(`rgaDrawRects(..., PreprocBackend::Rga)`, on a dma32 pool), and it is the
slower choice:

| 1080p NV12, outlines 2 px | 5 boxes | 20 boxes |
|---|---|---|
| CPU — one `mmap`, one cache sync, all boxes | 0.25–0.45 ms | **0.3 ms** |
| RGA2 — `imrectangleArray`, one submit per colour run | 0.8–1.8 ms | 3.2–13.7 ms |

Each outline is four fill jobs on the one RGA2 core, at roughly 0.13 ms of
fixed cost per job. The CPU cost is almost all the cache sync of the frame,
which is paid once — the earlier implementation mapped the frame and synced
the whole buffer *per band*, forty times for ten boxes, and that is what made
the CPU look slow.

The frame has to be a copy of the decoder's (`VideoFrame::makeWritable()`, which
`draw_rects` calls): the decoder predicts later frames from its own buffer, and
boxes drawn there smear into them.

Writing the overlay with the CPU is not the §3.3 hazard: nothing else writes
the copy meanwhile, the sync window invalidates the lines before the
CPU touches them and flushes them before the encoder reads. Measured, the same
clip encoded twice with CPU overlays gives the same bitstream.

Both backends produce the **same bytes**: the rectangle is clipped to the frame
first, snapped outward to even pixels on 4:2:0 with the thickness rounded up
to even, drawn solid when too small for an outline, painted in the order
given, and the colour is converted with the BT.601 studio-range integer
matrix the hardware uses (pure red is Y=82 Cb=90 Cr=240). On an RK3576 the hardware's
colour can be one step off that (pure red is Y=81).
`tests/test_rga_overlay_py.py` pins this against a numpy reference on both
backends.

### 3.5 A note on the clock

A synchronous pipeline spends most of a frame waiting on the NPU, and under
the `schedutil` governor the CPU cores clock down while it waits — so the CPU
stages that follow start slow. On this board, `video_det_demo` at 816×1088:

| governor | postproc | overlay (CPU) | end to end |
|---|---|---|---|
| schedutil | 12.4 ms | 2.7 ms | 53 ms |
| performance | 1.4 ms | 0.26 ms | 21.5 ms |

The overlay did not get faster; the clock did. Before optimising a CPU stage
that runs right after a hardware wait, check the governor.

### 3.6 Alternatives measured, and why they are not the default

Rockchip's guide and FAQ suggest three more levers. Each was measured here
before deciding against it; the numbers are the reason, and they are the ones
to re-check on a different kernel or librga.

| lever | what the docs say | measured on this board | verdict |
|---|---|---|---|
| **Import once, wrap by handle** (`importbuffer_fd` + `wrapbuffer_handle`, FAQ Q1.10–11) | per-call import is "time-consuming"; keep a buffer pool | 1080p NV12 → 640×640 blit: 2.07 ms by fd, 2.12 ms by handle; 8 outlines: 5.8 vs 5.4 ms | no gain — driver 1.3.x already caches the mapping; per-call fd stays, and no handle lifetime to get wrong. Importing on every call costs about 0.5 ms an op instead (§7.1) |
| Skipping `imcheck` before the op | — | 2.11 vs 2.12 ms | free; keep the check, its error names the offending view |
| Partial cache sync (`DMA_BUF_IOCTL_SYNC_PARTIAL`, a Rockchip kernel extension) | sync only the rows an overlay touched | `ENOTTY` on this kernel | not available; a whole-frame sync is ~0.2 ms anyway |
| **Encoder OSD** (`MPP_ENC_SET_OSD_DATA_CFG`) | the VPU blends up to 8 regions at encode time, frame untouched | 8 regions, 16-pixel granularity, palette-indexed bitmaps the CPU has to write per box (a 400×300 box is 120 KB against ~6 KB of outline bands) | wrong tool for per-frame boxes; right for a static logo or timestamp |
| Splitting a blit across both RGA3 cores | — | one blit is hardware-bound at ~2 ms per 1080p frame | halves latency, not throughput: the async pipeline already keeps both cores busy with different frames |

### 3.7 `rga_probe`

`./build/rga_probe` runs the measurements this section rests on — which heap
the fill reaches, whether the core mask is honoured and per thread, the fill
colour on NV12, `imrectangleArray` cost by count, RGA3 vs RGA2 resampling,
GRAY8 and 12× scaling on dma32 buffers — and prints them. Run it on a new
board or kernel before trusting any of the above there.

## 4. RGA and the CPU fallback do not resample identically

They agree to **±1 LSB on band-limited content and disagree substantially on
content that aliases**, because they are different filters:

- **RGA pre-filters when it shrinks** — it averages the pixels it is about to
  discard, like `INTER_AREA`.
- **The CPU path is bilinear point-sampling**, matching
  `cv2.resize(..., INTER_LINEAR)`.

Measured, 1280×720 source, `max` / `mean` absolute difference per channel:

| Content | → 640×640 | → 416×416 | → 320×320 | → 224×224 |
|---|---|---|---|---|
| Linear ramp | 1 / 0.12 | 1 / 0.09 | 1 / 0.12 | 1 / 0.17 |
| Band-limited (smooth) | 2 / 0.31 | 3 / 0.36 | 3 / 0.50 | 5 / 0.67 |
| Aliasing (32-px checkerboard) | 128 / 2.24 | 219 / 4.74 | 187 / 6.52 | 255 / 10.69 |

Neither is wrong. RGA's answer is arguably the better *picture*; the CPU's is
the one that reproduces the preprocessing the models were **quantization-
calibrated** with, which is why it stays the reference and the numpy oracle in
`tests/test_letterbox.py`.

The practical consequence for detection, measured end to end on `bus.jpg` with
YOLOv8n (`tests/test_detection_board_py.py` pins this):

- **The same objects are found either way** — one bus and four people, same
  classes, same count.
- **Well-conditioned boxes agree to ~1.5 px** and their scores to ~0.02.
- **Marginal detections do not.** A person cut off at the frame edge scores
  0.28 through RGA against 0.47 through the CPU, and an occluded person's top
  edge differs by ~70 px even at 0.73 confidence. Those are exactly the cases
  where the model is already unsure of an object's extent, so a small change in
  input pixels has leverage.

**Scaling up, RGA also moves the picture.** Fitting a shift to its output
against `cv2.resize(..., INTER_LINEAR)` (a 960×540 photograph, both boards
here, librga 2.1.0 and 2.2.0 alike): to 1024×576 the best fit is the picture
moved about one output pixel right and down, to 1920×1080 about two (one
source pixel); mean difference ~4 LSB, up to ~160 on edges. Shrinking to
480×270 it is a quarter pixel the other way. The CPU path matches OpenCV to
1 LSB in all three. Tasks whose output is geometry at the pixel level default
to the CPU for this reason: `VideoObjectTracker` (EdgeTAM's mask of a small
object agreed with the reference predictor at IoU 0.98 through the CPU, 0.89
through RGA) and `StereoMatcher` (disparity 0.06 px from the float model's
through the CPU, 0.10 through RGA, on a pair scaled to twice the input).

So: trust the object set, and the boxes of things the detector is confident and
unambiguous about. If your task turns on the precise extent of partly-visible
objects — or on a few LSB of preprocessing generally — force
`PreprocBackend::Cpu`, which reproduces the calibration-time preprocessing, and
pay the CPU cost knowingly.

## 5. Studio vs full range

Video is **studio-swing** NV12 (Y in [16,235]); models are calibrated on
full-range pixels. Getting this wrong costs about 14% of contrast, which is the
kind of error that shows up as slightly-low confidence scores rather than as an
obvious failure.

`YuvRange::kStudioToFull` selects limited range on the RGA path
(`IM_YUV_TO_RGB_BT601_LIMIT`) and the expanding matrix on the CPU path.
`YuvRange::kAsIs` treats the source as already full-range — correct for a frame
RCDL itself produced, and what makes an NV12 → RGB → NV12 round-trip
self-consistent.

Not all video is studio swing. Many cameras send **full range** (an IP camera's
H.264 usually does, and says so in its stream), and so do Rockchip's own sample
streams; expanding those again clips the blacks and the whites. So the default
is `YuvRange::kAuto`: what the image itself says. A decoded frame's `ImageView`
carries what its stream signals (`yuv_range`, `yuv_matrix`: the H.264 / H.265
VUI, a container's colour fields, a V4L2 camera's quantization and Y'CbCr
encoding; a JPEG is full-range BT.601); an image that says nothing (a numpy
array, a stream without the flags) is studio-swing BT.601, the old default.

### The colour matrix

The range is half of it; the other half is the matrix. SD video and JPEG are
**BT.601**; HD video (H.264 / H.265 at 720p and above) normally signals
**BT.709**. Reading a BT.709 frame with the BT.601 matrix does not change
contrast — it shifts hue and saturation, by up to ~30 LSB on saturated colour.

Both halves travel together as `YuvColorSpace { YuvRange range; YuvMatrix
matrix; }`, which every preproc entry point takes; `YuvMatrix::kAuto` (the
default) is likewise the image's own, BT.601 when it says nothing. A bare
`YuvRange` converts to it and means BT.601. The task configs carry a
`yuv_matrix` field next to `yuv_range`, both `kAuto` by default; in Python it
is `matrix="auto" | "bt601" | "bt709"` next to `studio_range=None | True |
False`.

RGA does not cover every combination. Measured on RK3588 (librga 1.10.6)
against a float reference, over a test image that walks the whole 16×16×16
component cube and is constant within every 2×2 block so that 4:2:0
subsampling contributes no error of its own:

| | BT.601 limited | BT.601 full | BT.709 limited | BT.709 full |
|---|---|---|---|---|
| YUV → RGB | RGA, ±1.1 | RGA, ±0.8 | RGA, ±1.0 | CPU — no mode in im2d |
| RGB → YUV | RGA, ±1.0 | RGA, ±0.9 | CPU — RGA2 only, ±3 | CPU — no mode in im2d |

`rgaCanHandle()` answers no for the CPU cells, so `PreprocBackend::Auto` takes
the CPU path up front instead of paying a failed ioctl; `PreprocBackend::Rga`
throws. The CPU path implements all four in both directions. For the
detection hot path (decoded HD NV12 → RGB888 at studio swing) BT.709 stays on
the hardware.

A full-range BT.709 camera therefore lands on the CPU. For a downscale (any
video frame into a model's input) the CPU converts only the source pixels the
output blends, four per output pixel, rather than the whole frame first, with
bit-identical results. A 2560×1440 frame letterboxed to 640×640 RGB takes
4–6 ms that way, against 24–36 ms converting the whole frame and about 6 ms
on RGA for the modes it has (RK3588S, schedutil governor). Rows are handed to
the cores in small chunks as they come free, because the four little cores
run at about half the speed of the four big ones. An RGA pass in
BT.601 full range followed by a 3×3 BT.601 → BT.709 correction of its output
would be faster still. Both conversions are linear in full range, so it is
exact for every colour that stays inside [0, 255] in BT.601. It is wrong where
BT.601 clips a saturated colour that BT.709 does not, by up to 40 LSB, and
that is why it is not used.

Four things behind that table are worth knowing before changing it:

- **The legacy enum has no BT.709 full-range entry in either direction.**
  `IM_YUV_TO_RGB_*` and `IM_RGB_TO_YUV_*` each stop at `BT709_LIMIT`, which is
  what puts those two cells on the CPU — not a core or a memory problem.
- **The newer full-CSC form does not rescue them.** Setting per-buffer
  `IM_YUV_BT709_FULL_RANGE` / `IM_RGB_FULL` spaces instead of a legacy mode,
  YUV → RGB BT.709 full is refused by the hardware itself (`coef[0x400] with
  integer parts greater than 0 are not supported`). RGB → YUV BT.709 full *does*
  run that way, on RGA2 with dma32 buffers, within 0.56 LSB — accurate enough to
  enable, but it needs the full-CSC form, so it is measured and not wired up.
- **RGB → YUV BT.709 limited is not "no core accepts the job"** (what an
  earlier measurement recorded). RGA2 with both buffers in dma32 performs it;
  it is kept on the CPU because it lands 3 LSB from the reference, where every
  cell the library does use stays within ~1.
- **The two cores do not agree on YUV → RGB BT.709 limited.** RGA3 is within
  0.99 LSB, RGA2 within 1.38 (165 of 12288 samples past 1 LSB). Pin BT.709
  conversions to RGA3 where the buffers allow it.

The ±1 LSB in the table is a rounding bound, not an exact one: BT.601 limited
YUV → RGB peaks at 1.05, so a test asserting `max <= 1` on hardware output will
flake. Assert `<= 2`.

### Which buffer carries the mode

The legacy mode travels on the `rga_buffer_t`, and librga 1.10.6 validates the
**source** buffer's `color_space_mode` against a whitelist that the
`IM_RGB_TO_YUV_*` values are not on. An RGB → YUV job that carries the mode on
the source is therefore refused with `src unsupported color space mode` before
any core sees it, whatever the heap and whatever the core mask. The same job
with the mode on the **destination alone** runs, and YUV → RGB is indifferent —
destination-only produces pixel-identical output to writing it on both. So:
write the legacy CSC mode on the destination buffer only.

`rgaCvtColor()` sidesteps all of this because `imcvtcolor()` takes the mode as
a call argument rather than off the buffers.

On an **older librga** (1.10.4 was the previous measurement here) the source
field was not validated and writing the mode on both buffers worked. Writing it
on the destination alone is the safe choice for both: the YUV → RGB and
RGB → YUV bits sit at different positions in the one `color_space_mode` word
and librga combines the two buffers' values, so destination-only presents the
same combined mode that writing on both used to — it just has nothing on the
source for a newer library to reject. Measured on 1.10.6; on 1.10.4 this
follows from the combining behaviour rather than from a fresh measurement.

## 6. Strides are in pixels, and they are not the width

`ImageView::wstride` is a **pixel** stride (librga's convention, not a byte
stride) and `hstride` a row count. Both default to width/height, and both are
routinely larger than that in practice:

- an NPU input tensor's `w_stride` is aligned up (read it via
  `Engine::inputWidthStride`, which `engineInputView` does for you);
- a VPU-decoded frame's `hor_stride`/`ver_stride` are aligned up from the display
  size — reading its rows at `width` instead of `hor_stride` is the classic way
  to get a sheared picture.

Always go through `effWStride()` / `effHStride()` / `rowBytes()` / `uvOffset()`
rather than recomputing from `width`.

## 7. Cache discipline

RGA reads and writes DRAM through an IOMMU without snooping the CPU caches.

- A buffer the **CPU wrote** must be flushed before an RGA op reads it.
- A buffer an **RGA op wrote** must be invalidated before the CPU reads it.
- A buffer that only ever moves between hardware units (VPU → RGA → NPU) needs
  **neither**, and paying for it per frame is exactly the cost worth avoiding.

The RGA wrappers therefore do not touch caches for fd-backed views — the caller
owns that, via `DmaBuf::syncStart()/syncEnd()` or the free functions
`dmaBufSyncStart(fd, ...)` / `dmaBufSyncEnd(fd, ...)`. The CPU paths do it
themselves, since with `Auto` a caller cannot know which side runs: they write
the cache back, drop it, and only then read. While that runs, no other thread
may write to the same buffer with the CPU. In C++, hold a `CpuReads` over a loop
that crops many boxes from one picture: it synchronises once instead of once per
box ([C++ API](CPP_API.md#cache-discipline-in-one-rule)). The Engine syncs its inputs and
outputs around a run.

The NPU driver's own buffers (`Engine::inputFd()`, `outputFd()`) accept
`DMA_BUF_IOCTL_SYNC` and do nothing. `engineInputView()` marks them; an `ImageView`
you build over such an fd yourself needs `no_fd_sync = true`. When the CPU has to paint the border on
such an input, it therefore does the whole picture instead of adding to RGA's.
Do not read an input back with the CPU after RGA wrote it. The CPU and other
hardware may take turns in writing it, with or without a run in between:
`setInput()` and the preproc functions write the cache out when they are done.
Fill such an input (`rgaFill()`) before RGA writes the picture into it, not after:
where the CPU does the filling, it may put back old pixels where the two touch.
Your own code that writes through `inputData()` does not: use `setInput()`, or run
the model before hardware writes that input.

### 7.1 RGA never gets a host address

An image without a dma-buf fd — a numpy array, a `cv::Mat`, anything from
`malloc` — is not handed to RGA by its virtual address, on either side. RGA
reads and writes dma-bufs, and the CPU copies between them and the host buffer.
A source is copied in first, for a crop only the rectangle that is read. A
destination is copied out row by row, leaving each row's padding (or the rest of
a larger image the view is a window into) alone.

**The destination: writing by address corrupts it.** This is a measurement, and
like §3.3 the failure is silent. `malloc` aligns to 16 bytes and a cache line is
64, so a host buffer shares its first and last lines with other data. If the CPU
writes that data while the job is running, the driver's cache maintenance after
the job cleans and invalidates the partially-owned line, writing the CPU's old
copy of it back over what RGA
wrote. `./build/rga_host_dst` letterboxes, resizes, converts, crops and copies
from 1280×720 NV12 into such a buffer while a second thread writes the bytes
just outside it:

| | RK3588S, kernel 6.1.118 | RK3588, kernel 6.1.141 |
|---|---|---|
| by address (0.8.0), neighbours written | every job wrong: 64–72 bytes, at the two ends | every job wrong, same bytes |
| by address, no neighbour writes | 0 of 2000 | — |
| by address, both ends on a line boundary | 0 of 3000 | — |
| through a dma-buf (now) | 0 of 300 per op | 0 of 300 per op |

librga 1.10.6 on both. In a real program the neighbouring data is whatever
`malloc` put next to the buffer, so the patch of old bytes showed up once in a
while rather than every time.

**Both sides: a failed job with a user address can take the system down.** A job
that carries one makes the kernel driver hold a reference to the process's
`mm_struct`. RGA drivers before 1.3.7 (1.3.3 to 1.3.5 read in source) drop that
reference twice when a synchronous job fails or times out: once when the request
ends and once more on the error path of the submit. The kernel can then free the page tables of a
process that is still running — `WARNING: ... __mmdrop` in the log, usually when
the program exits, or a hang. The driver fixed it in December 2024
([`3fd340d98872`](https://github.com/rockchip-linux/kernel/commit/3fd340d98872),
"avoid multiple drop 'current->mm'"); reported in
[#3](https://github.com/ruisv/rcdl/pull/3). Check yours with
`sudo cat /sys/kernel/debug/rkrga/driver_version`, and update the kernel if it is
older: that protects every program on the board, not only this library. A job
whose buffers are all dma-bufs takes no such reference, so this library does not
trigger it on any driver version.

Importing the address as a handle for the length of the call
(`importbuffer_virtualaddr`) avoids the reference too. It was measured and not
used: importing and releasing both buffers costs about 0.5 ms an op, dma-bufs
included, and the driver shares one import between two threads whose views start
at the same address, so a full image failed while another thread was reading its
top rows.

**The copy costs less than what it replaces**, importing the user pages on every
call:

| from 1280×720 NV12 to a host destination (schedutil) | RK3588S, by address → staged | RK3588 |
|---|---|---|
| letterbox to 360×270 RGB | 1.41 → 1.14 ms | 1.16 → 1.02 ms |
| letterbox to 640×640 NV12 | 2.26 → 1.73 ms | 1.91 → 1.44 ms |
| cvtColor to 1280×720 RGB | 2.48 → 1.77 ms | 2.28 → 1.74 ms |
| copy to a 1280×720 NV12 | 1.53 → 1.04 ms | 1.44 → 1.01 ms |

| from a host source to a dma-buf (performance governor, big cores) | RK3588S, by address → staged | RK3588 |
|---|---|---|
| letterbox 1920×1080 NV12 to 640×640 RGB | 3.10 → 2.56 ms | 3.10 → 2.55 ms |
| letterbox 1920×1080 BGR to 640×640 RGB | 4.20 → 3.40 ms | 4.58 → 3.35 ms |
| letterbox 3840×2160 BGR to 640×640 RGB | 16.65 → 12.73 ms | 17.00 → 10.86 ms |
| a 600×400 crop of 1920×1080 NV12 to 224×224 RGB | 1.25 → 0.55 ms | 1.20 → 0.49 ms |
| copy of a 1920×1080 NV12 | 1.76 → 1.27 ms | 1.80 → 1.26 ms |

With seven threads letterboxing and cropping 1080p host frames at once, the
staged source gives 2.4 times the throughput on the RK3588S and 2.9 times on the
RK3588.

Each thread keeps its two staging buffers (up to 16 MB each) for the next call.
The fastest path is still a dma-buf (`rcdl::Image`, a decoded frame, an NPU input
tensor), which needs neither the stage nor the copy. `./build/rga_host_src`
checks that a host source gives the same bytes as the same picture in a dma-buf,
over random formats, sizes, paddings and crops, and prints what the copy costs on
your board.

### 7.2 Freeing a buffer RGA has used

Allocate RGA's buffers once and use them again. That is the fast way (allocating,
clearing and mapping a 1 MB dma-buf costs more than many an RGA job), and on the
kernels measured here it is also the safe one, because freeing a buffer has a trap.

Freeing a dma-buf removes its mapping, and the Rockchip IOMMU driver then has to
drop the address translations the RGA core still caches for it. It does so only
for an IOMMU whose runtime-PM usage count is above zero
(`pm_runtime_get_if_in_use` in `rk_iommu_zap_iova`). After a job the count goes to
zero at once, while the IOMMU is powered down, which also clears its cache, by a
kernel worker: usually within 20 µs, but milliseconds later when that worker's CPU
is busy, with disk interrupts for one. A buffer freed in between keeps its cached
translations. If the next job starts before the power-down, they are used: the next
buffer gets the same I/O address, and RGA reads or writes the pages of the freed one,
which the kernel may have given to anybody. Nothing reports an error.

`./build/rga_fresh_dst` allocates a new 959 KB destination for every resize and
frees it afterwards:

| wrong results | RK3588S, kernel 6.1.118 | RK3588, kernel 6.1.141 |
|---|---|---|
| freed right away (before) | 55 of 320,000 | 51 of 160,000 |
| the same, with `power/control` of the two IOMMUs set to `on` | 0 of 120,000 | — |
| freed by the library (now) | 0 of 360,000 | 0 of 520,000 |

A wrong result had whole 64 KB blocks of the destination untouched. The last row
includes runs on 1, 4 and 8 threads, with a second process using RGA, and with
the disk kept busy.

The library now frees a dma-buf only while none of its RGA jobs runs and the IOMMUs
in front of the RGA cores are down, which it reads from sysfs. This covers `DmaBuf`
and `Image`, the input buffers of an `Engine` and the pictures of the decoders. With
jobs in flight on other threads a freed buffer is put aside and freed with others
when they end, at the latest when 16 of them or 64 MB have gathered. A program that
allocates a buffer for every job pays up to 5% of its throughput on one thread and
12% on four. One that reuses its buffers pays nothing.

What the library cannot cover is a buffer freed by other code in the process, or
another program on the board. If you have those, keep the IOMMUs' usage count above
zero; as root, and again after every boot:

```bash
for d in /sys/bus/platform/devices/*.rga/supplier:platform:*.iommu; do
  echo on > "/sys/bus/platform/devices/${d##*supplier:platform:}/power/control"
done
```

## 8. Format map

| `rcdl::PixelFormat` | RGA format | Notes |
|---|---|---|
| `RGB888` | `RK_FORMAT_RGB_888` | what an `--input-order rgb` model wants |
| `BGR888` | `RK_FORMAT_BGR_888` | what `cv::imread` gives you |
| `RGBA8888` / `BGRA8888` | `RK_FORMAT_RGBA_8888` / `RK_FORMAT_BGRA_8888` | |
| `GRAY8` | `RK_FORMAT_YCbCr_400` | 8-bit luma; **not** `RK_FORMAT_Y4`, which is 4 bits. As a source only to `GRAY8`: RGA2 takes the luma for the chroma as well (grey 64 → RGB 0, 133, 0; measured on RK3588 and RK3576), so RCDL converts GRAY8 to RGB or YUV with the CPU. RGA2 only — on an RK3588 needs both buffers below 4 GB (§3.1) |
| `NV12` | `RK_FORMAT_YCbCr_420_SP` | the VPU's native output |
| `NV21` | `RK_FORMAT_YCrCb_420_SP` | |
| `YUV420P` | `RK_FORMAT_YCbCr_420_P` | |

## 9. Reproducing these numbers

```bash
python - <<'PY'
import numpy as np, rcdl
img = ...                                   # HxWx3 uint8 BGR
hw, lb, _ = rcdl.letterbox(img, 640, 640, src_fmt="bgr888", dst_fmt="rgb888", backend="rga")
sw, _,  _ = rcdl.letterbox(img, 640, 640, src_fmt="bgr888", dst_fmt="rgb888", backend="cpu")
d = np.abs(hw.astype(np.int16) - sw.astype(np.int16))
print(rcdl.rga_version(), d.max(), d.mean())
PY
```

`pytest tests/test_letterbox.py -s` prints the same comparison across scales and
content types, and skips cleanly on a board without RGA.

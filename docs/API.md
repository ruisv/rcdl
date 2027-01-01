# Python API

```python
import rcdl
```

The compiled core (`rcdl_py`) exchanges raw buffers; the `rcdl` package adds the
numpy shaping. Everything that touches hardware releases the GIL, so a Python
thread pool over several `Engine`s really does run concurrently on the three NPU
cores.

Pixel formats and codecs are lower-case tokens — `"rgb888"`, `"bgr888"`,
`"rgba8888"`, `"bgra8888"`, `"gray8"`, `"nv12"`, `"nv21"`, `"yuv420p"`;
`"h264"`, `"h265"`, `"vp9"`, `"av1"`, `"mjpeg"` — and they **round-trip**: a
value read off an object (`frame.format`, `decoder.codec`) can be passed
straight back in. They are read in any case, so `reader.info["codec"]`
(`"H264"`) works as well.

---

## Inference

```python
e = rcdl.Engine("models/yolov8n_rk3588.rknn")          # optionally core=rcdl.NpuCore.CORE_0
outs = e.infer(np.zeros(e.input_shape(0), np.uint8))   # -> list of float32 arrays
```

`Engine` binds its I/O tensors once as dma-bufs (`rknn_create_mem` +
`rknn_set_io_mem`) and reuses them, so `infer()` allocates nothing and copies
nothing inside the runtime. Outputs come back dequantized.

| | |
|---|---|
| `Engine(path, core=NpuCore.AUTO, init_flags=0, float_inputs=())` | load an `.rnpu` or `.rknn` (`init_flags`: librknnrt's, an `.rknn` only) |
| `.dup(core)` | a second context sharing the weights, optionally on another core. For an `.rknn` on the RK3576 it reads the model file again, and raises if the file has changed since it was loaded. Other threads may be in `.infer()` meanwhile. |
| `.infer(inputs)` / `.run()` / `.output(i)` | run; `set_input` + `run` + `output` for the explicit form |
| `.input_shape(i)` `.output_shape(i)` `.input_dtype(i)` `.output_quant(i)` | introspection |
| `.input_fd(i)` `.output_fd(i)` | the dma-buf fds, for hardware hand-off. Not for the CPU: the NPU driver's buffers accept `DMA_BUF_IOCTL_SYNC` and do nothing; use `.set_input()` and `.output()` |
| `.swap_input(i)` | change input `i`'s buffer for a second one, and back the next time, so that hardware can write the next picture while `.run()` reads the other ([how](#two-input-buffers)); `False` if the model does not read this input in place, or there is no memory for it. Not during `.run()` |
| `.last_run_micros()` `.perf_detail()` `.sdk_version()` `.driver_version()` | diagnostics |

<a id="two-input-buffers"></a>**Writing the next picture during a run.** `.set_input(i)` and
`.input_fd(i)` always mean the buffer that the next `.run()` reads, and that a run going on is
reading now. So take both fds beforehand, and during a run write only through the one that is not in
use:

```python
fd = [engine.input_fd(0)]
engine.swap_input(0)
fd.append(engine.input_fd(0))    # in use now: fd[1]
# thread A: engine.run()         # thread B: hardware (RGA, a camera) writes a picture into fd[0]
# when both are done:
engine.swap_input(0)             # the next run() reads fd[0], and fd[1] is free
```

Never call `.set_input()` during `.run()`: it writes into the picture being read, and the result is a
mixture of two, without an error. The detection pipelines do all this by themselves.

**`.rnpu` or `.rknn`?** On an RK3576 take the `.rnpu`; an `.rknn` needs version 0.13.0 or newer there,
since older ones could return part of the previous run's output. Reasons, cost and how to change over:
[Which model file](OPEN_NPU.md#which-model-file) ([中文](OPEN_NPU.zh.md#which-model-file)).

`float_inputs` names inputs whose tensor is a normalised **map** rather than
image bytes — XFeat's InstanceNorm output is the case in this repo. Those are
handed to the runtime as float32; the u8 path a quantized model normally uses has
no negative range, so half of such a map would clip to the zero point and the
model would still return plausible-looking results. Heads that need it check and
refuse rather than run.

Three cores at once — this is the throughput idiom, not `NpuCore.ALL`:

```python
engines = [rcdl.Engine(path, core=c) for c in
           (rcdl.NpuCore.CORE_0, rcdl.NpuCore.CORE_1, rcdl.NpuCore.CORE_2)]
```

---

## Preprocessing

RGA does the work when it can and the CPU when it cannot; the third return value
tells you which ran, which is the first thing to check when a frame is slow.

```python
img, lb, backend = rcdl.letterbox(bgr, 640, 640, src_fmt="bgr888", dst_fmt="rgb888")
img, backend     = rcdl.cvt_color(nv12, "nv12", "bgr888")
lb               = rcdl.compute_letterbox(1280, 720, 640, 640)
rcdl.rga_available(), rcdl.rga_version()
rcdl.npu_core_count()          # 3 on an RK3588, 2 on an RK3576, 1 on an RK356x
```

`backend` is `"auto"` (default), `"rga"` (raise if the hardware refuses) or
`"cpu"`. For a YUV source or destination, `studio_range` (`True`: studio swing,
`False`: full range; or a frame's own `yuv_range`: `"studio"`, `"full"`,
`"auto"`) and `matrix` (`"bt601"` or `"bt709"`) describe the YUV side. Left at
their defaults (`None`, `"auto"`) they are what the image says: a decoded
`VideoFrame` carries what its stream signals (`frame.yuv_range`,
`frame.yuv_matrix`, from the H.264 / H.265 VUI or the container; JPEG and MJPEG
are full-range BT.601), a numpy array says nothing and is taken as studio-swing
BT.601. The tasks' entry points for numpy images (`process`, `classify`,
`embed`, ...) take the same `studio_range=` and `matrix=`, to say what such a
copy is; their `process_frame` takes the frame's own. `"auto"` runs BT.709 full
range (what IP cameras send) and any BT.709 RGB → YUV on the CPU: RGA has no
mode for them. `lb` is the 7-tuple `(scale, pad_x, pad_y, src_w, src_h, dst_w,
dst_h)` that post-processing inverts. See `docs/RGA.md` for the constraints that
decide the fallback and for how the two backends differ.

---

### Buffers you share with hardware

`DmaBuf.alloc(size, heap)` is memory the NPU, RGA and the VPU can use directly
(`.fd`). `.write(data, offset)` and `.read(n, offset)` keep the CPU's cache
right. If you map `.fd` yourself (`mmap`), or work on a decoded frame's, put
every CPU access between `sync_start()` and `sync_end()` (for an fd of your own,
`DMA_BUF_IOCTL_SYNC`): a write that was not ended can be lost when hardware
reads the buffer, and also when a device only lets go of it.

## Detection

```python
det = rcdl.Engine("models/yolov8n_rk3588.rknn").detector(model_input="rgb888")
for d in rcdl.detect(det, bgr_image):
    print(rcdl.coco_class_name(d.class_id), d.score, d.x1, d.y1, d.x2, d.y2)
```

Boxes come back in **original-image pixels**, already un-letterboxed. The head
layout — grids, class count, DFL `reg_max`, channel order, strides — is read
from the model; a model that does not match raises at construction.

```python
det.head            # "yolo-ltrb" | "single-tensor"
det.head_layout     # what the resolver read out of the model
det.backend         # which preproc ran on the last frame
det.letterbox       # geometry of the last frame
det.profile         # (preproc_ms, infer_ms, postproc_ms, frames), per frame
```

The decoders are also usable as pure functions on numpy arrays, with no Engine —
this is the path the tests pin:

```python
rcdl.decode(tensor, lb, num_classes=80, apply_sigmoid=True)
rcdl.decode_yolo_ltrb(cls_list, box_list, grids, strides, lb, reg_max=16)
rcdl.nms(boxes_n6, iou_thresh=0.45, max_dets=300)
```

### RF-DETR (queries, no NMS)

```python
det = rcdl.Engine("models/rfdetr_nano_384_fp16.rnpu").detr_detector(conf_thresh=0.5)
for d in rcdl.detect_detr(det, bgr_image):
    print(rcdl.coco_class_name(d.class_id), d.score, d.x1, d.y1, d.x2, d.y2)
```

A DETR-family model answers a fixed set of queries (300 for RF-DETR), each a
box and one logit per class, and nothing overlaps by construction: there is no
NMS, every (query, class) pair whose sigmoid passes `conf_thresh` is a
detection. The image is **stretched** onto the model input, as RF-DETR is
trained (no letterbox), so boxes scale straight back to the source. RF-DETR's
classes are COCO's category ids (1 = person ... 90, 11 unused);
`coco_category_ids=True` (the default) returns the 80 contiguous indices every
other COCO model in RCDL uses. `det.num_queries`, `det.num_classes`,
`det.backend`; `det.process_frame(frame)` takes a decoded video frame.
`engine.detr_segmenter()` is the same with instance masks (RF-DETR-Seg):
use it with `rcdl.segment_instances(seg, img)`; each `InstanceMask` holds the
mask within its box, from the model's mask logits resized bilinearly and
kept where positive (pure: `rcdl.decode_detr_seg`).
D-FINE's 80 classes are already the contiguous indices: create its detector
with `coco_category_ids=False`. So is document layout analysis
(PP-DocLayout_plus-L): its 20 class names, in index order, are in
`data/pp_doclayout_plus_l_labels.txt`.

### Decoded boxes and scores, then NMS (PP-DocLayout-S)

```python
det = rcdl.Engine("models/pp_doclayout_s_480_fp16.rnpu").box_score_detector()
names = open("data/pp_doclayout_s_labels.txt").read().split()
for d in rcdl.detect_boxes(det, bgr_page):
    print(names[d.class_id], d.score, d.x1, d.y1, d.x2, d.y2)
```

For a dense head whose decode is in the graph, the export cut before its
NMS: boxes `[1, N, 4]` (x1, y1, x2, y2 in input pixels) and class
probabilities `[1, C, N]` or `[1, N, C]`. The image is stretched onto the
input; boxes at or above `conf_thresh` (0.5) go through greedy NMS per class
(`iou_thresh`, 0.6). `det.num_boxes`, `det.num_classes`. Pure:
`rcdl.decode_box_scores(boxes, scores, model_w, model_h, img_w, img_h)`.

### RTMO (one-stage multi-person pose)

```python
est = rcdl.RtmoPoseEstimator(rcdl.Engine("models/rtmo_s_dense_640_fp16.rnpu"),
                             rcdl.Engine("models/rtmo_s_dcc_8_fp16.rnpu"), conf_thresh=0.3)
for p in rcdl.estimate_pose(est, bgr_image):
    print(p.box.score, [(k.x, k.y, k.score) for k in p.keypoints])
```

RTMO's export split in two at its NMS: the dense build scores every anchor;
the NMS keeps people at or above `conf_thresh` (IoU 0.65, at most 50); the
decoder turns the kept ones into 17 COCO joints, 8 at a time. The image is
letterboxed (BGR, pad 114) as in `detector()`; poses come back as
`PoseDetection`s in source pixels, each joint's score its visibility.
`est.num_anchors`, `est.batch_rows`, `est.letterbox`; `process_frame(frame)`.
Pure: `rcdl.rtmo_grid(w, h)`, `rcdl.rtmo_select(boxes, scores)`.
Pure: `rcdl.decode_detr(boxes, logits, img_w, img_h, conf_thresh=0.5)`,
`rcdl.coco_category_to_index(id)`.

---

## Video (VPU)

```python
for frame in rcdl.decode_video("clip.h264", max_frames=300):
    dets = det.process_frame(frame)     # RGA reads the VPU's buffer directly
```

`decode_video` yields `VideoFrame`s that still live in the decoder's dma-bufs,
so **each is only valid until the next iteration** — hand it to
`process_frame`, or copy what you need with `to_numpy()`. It takes an
elementary stream (`.h264`, `.h265`, `.mjpeg` ...), a file in a container
(`.mp4`, `.mkv`, `.ts` ...) or a network stream (`rtsp://` ...); the last two
through `MediaReader` below. VP8, VP9 and AV1 are read from `.ivf`, and AV1 also
from `.obu`; a raw VP8 or VP9 file is an error, since nothing in it says where a
picture ends.

| | |
|---|---|
| `VideoDecoder(codec="h264", format="nv12", external_buffers=True, buffer_count=0, extra_buffers=4, immediate_out=False, fast_first_frame=None, pool_heap="system", software_fallback=True)` | `.feed(bytes)` / `.receive(timeout_ms)` / `.flush()` / `.reset()`, `.grow_for_speed(on)`, `.pool_heap`, `.frames_decoded`, `.frames_dropped`, `.uses_software` |
| `VideoFrame` | `.width .height .width_stride .height_stride .fd .format .pts_us .below_4g .yuv_range .yuv_matrix`, `.to_numpy()`, `.letterbox(w, h)`, `.draw_rects(boxes, color, thickness=2, backend="auto")`, `.make_writable()`, `.release()` (the same as `.reset()`) |
| `VideoEncoder(width, height, codec="h264", bitrate_kbps=4000, rc="cbr", studio_range=None, matrix="auto")` | `.feed_frame(frame)` (zero copy) / `.feed(array, w, h)` / `.receive()` / `.flush()` / `.extra_data` / `.last_packet_was_keyframe` |
| `JpegEncoder(w, h, format="nv12", quality=80)` / `JpegDecoder()` | `.encode(array)` / `.encode_frame(frame)` / `.decode(bytes)` |

`feed()` returning `False` is **back-pressure, not an error**: drain and retry.

**Pictures come in display order.** In a stream with B-pictures some therefore
wait for others that are shown before them, one or two picture times in most
streams, and the last ones come out only after `feed_end_of_stream()`, from
`flush()`. A stream without B-pictures, as most cameras send, waits for nothing.

`flush()` returns `None` when the decoder has reported the end of the stream. If
another program keeps the VPU busy it waits for that, at most about 5 seconds
in which the VPU has done nothing for this decoder (longer only while it still
adds buffers, or while the decoder's input is full); after that the stream
counts as ended too, with a line on stderr if pictures had come out. `receive(timeout_ms)` keeps to its own
timeout as before, also after the end was fed. Where a program must
stop quickly, use `feed_end_of_stream()` and `receive()`, as `MediaReader` and
the ROS 2 decoder node do.

`immediate_out=True` hands every picture out as soon as it is decoded, in
decoding order: sort by `pts_us` yourself. `fast_first_frame` is about H.264's
key frames: on (the default), the first picture comes at once; off, the decoder
waits there too, for as many pictures as the stream may reorder, which puts
even a stream in order whose first pictures are shown before its key frame.

`feed()` takes chunks of H.264, H.265 and MJPEG of any size, cut anywhere; of
VP8, VP9 and AV1 it takes one whole access unit at a time, as a container or an
IVF file has them. An H.264 or H.265 picture is known to be complete once the start of the next one has been fed; if you have whole access
units and want each picture without waiting for the next, use
`split_parse=False`. `pts_us` belongs to the pictures that begin in the chunk.

The decoder starts with a few buffers and adds more when the stream needs them,
to go on at all or to go on at full speed: up to 26 for an intact stream, and up to
40 (H.264) or 30 (the others) for a damaged one that would stand still otherwise.
The `extra_buffers`, which is how many frames you may hold at once, come on top.
If there is no memory for one it needs, `receive()` raises an error. A progressive stream without B-pictures
usually keeps the buffers it started with; if you hold several of its frames and decode a file as
fast as it goes, a larger `buffer_count` makes that much faster. So it does for VP9 and
AV1, which do not say how many pictures they keep: with `buffer_count=24` an RK3588S (CPU
at its highest clock) decoded a 1080p VP9 file at about 1380 instead of 1010 pictures per
second, an AV1 file at about 280 instead of 260. If you take
pictures more slowly than the VPU makes them, `grow_for_speed(False)` (C++: `growForSpeed`; on
by default) keeps the decoder from adding buffers that only make it faster; `reset()` keeps
the setting. The detection pipeline sets it by itself.

**Which streams are decoded, and by what:**

| Stream | RK3588 | RK3576 |
|---|---|---|
| H.264 and H.265, 4:2:0 with 8 or 10 bits | VPU | VPU |
| MJPEG | VPU | VPU |
| VP8 | VPU; **software** above 1920 wide or 8160 blocks of 16x16 | **software** |
| VP9, 4:2:0 with 8 or 10 bits | VPU; **software** below 64 pixels in width, or up to 64 in height | VPU |
| AV1, 4:2:0 with 8 or 10 bits | VPU; **software** up to 64 pixels in width or height | VPU |
| AV1, monochrome with 8 or 10 bits | **software** | **software** |
| VP9 and AV1 in 4:2:2, 4:4:0, 4:4:4 or with 12 bits | refused by `feed()` | refused by `feed()` |

H.264 and H.265 in other formats are not looked at beforehand: 4:4:4 and
12 bits are not supported, and some 4:2:2 streams come out in a layout that has
no name here (`format` is `"unknown"`), which RCDL cannot process further. Other
chips have not been checked.

**Software** means FFmpeg's libavcodec, on one CPU core.
The choice is made at the first key picture. One line on stderr then says so,
with the reason, and `uses_software` is true (`MediaReader` has it too). The
frames are of the same kind: dma-bufs that RGA, the NPU and the encoder take,
in NV12, or in the VPU's packed layout for 10 bits; a monochrome picture gets
neutral chroma. Only `format="nv12"` is possible. `software_fallback=False` forbids it;
such a stream is then an error, as it is in a build without FFmpeg or without a
decoder for it (AV1 needs libdav1d or libaom in libavcodec; the conda packages
have them). On an RK3588, VP8 at 3840x2160 ran at about 43 pictures a second
and monochrome AV1 at 1920x1080 at about 100 (77 with 10 bits), each on one
core; a stream with more data is slower.

A stream that changes in the middle to one the VPU cannot decode gives all its
pictures up to there and then an error from `receive()` or `flush()`: if
software can decode it, a new decoder takes over from that key picture, or the
same one after `reset()`. A stream that began in software stays there.

Any other format the chip cannot decode is an error that names it: from the
constructor for a codec it lacks, from `feed()` for AV1 and VP9 that are not
4:2:0 with 8 or 10 bits (from `receive()` or `flush()` when the stream only
changes to that later). A stream that had a key
picture and ends without giving one picture is an error too, from `flush()`,
`receive()` or `MediaReader`.

`frames_dropped` counts the pictures that were not handed out because the
decoder marked them as damaged: their data was broken, or a picture they refer
to is missing. It goes on counting over `reset()`, like `frames_decoded`, and
may be read from any thread. More than 0 says that data was lost, not how much
of the video suffered; and 0 does not prove that every picture is right. The
hardware does not notice all broken data, least of all in H.265; pictures that
refer to a broken one are often handed out, wrong, until the next key picture
(for AV1 and VP9 with `rockchip-mpp` 1.1.0 build 2 those are marked, left out and
counted too);
and a picture that never arrived is not counted itself. Pictures that are left
out at the very start of a stream, because they need earlier ones or are shown
before its first key picture, are no damage and are not counted. An intact
stream can give a count when it uses something the chip cannot decode, or has
single fields without their partner.

A picture that the encoder could not encode has no packet: `receive()` returns
`None`, without an exception, and the next picture is a key picture. The one
known case is H.264 at 2 Mbit/s and more with pictures of nothing but random
bytes, at full contrast in luma and chroma; the pictures after them are complete.
So do not count packets to find the frame of one: where every packet needs its
frame's time, feed and receive in turns.

`VideoEncoder`'s `studio_range` and `matrix` say what its input's YUV is, and
are written into the stream (the VUI), so the encoded video reads back as it
was: for a camera's frames, `studio_range=frame.yuv_range, matrix=frame.yuv_matrix`.
Left out, the stream says studio swing.

**A decoded frame is read-only until it has a buffer of its own.** The decoder
predicts the next frames from the very buffer it hands out, so whatever is
written there is carried along into them, as smears that follow the motion.
`frame.make_writable()` copies the frame once, with RGA, into another dma-buf
(`frame.fd` changes); call it before writing to the fd yourself.
`draw_rects` does it for you.

`frame.draw_rects(boxes, colors)` paints box outlines on the
decoded frame — `boxes` are `(x1, y1, x2, y2)` in frame pixels, `colors` one
`(r, g, b)` or one per box — so the annotated frame can go straight to
`VideoEncoder.feed_frame()`, by fd. The default backend is the CPU
(one map and one cache sync per frame, measured faster than the hardware);
`backend="rga"` draws on the RGA2 core and needs the frames below 4 GB, i.e.
`VideoDecoder(pool_heap="system-dma32")`. Either way the bytes are the same;
see `docs/RGA.md` §3.

```python
dec = rcdl.VideoDecoder(codec="h264")
while not dec.feed(chunk):
    f = dec.receive(5)
    ...
```

Two things the decoder tells you that are worth checking once:
`decoder.using_external_buffers` (frames are in RCDL's own dma-bufs) and
`frame.width_stride` vs `frame.width` — **the VPU pads rows**, and reading them
at the width is the classic way to get a sheared picture. `to_numpy()` removes
the padding unless you pass `keep_stride=True`.

### Containers and network streams

`MediaReader` opens what FFmpeg's libavformat opens — MP4, MKV, MPEG-TS, MOV,
FLV, WebM, and RTSP, RTMP, HLS, SRT, HTTP, UDP and TCP streams — and gives its
video to `VideoDecoder`. libavformat takes the packets out of the container or
off the network, and the VPU decodes them; only what the VPU cannot decode is
decoded by FFmpeg on the CPU (see above). Either way the frames are the same
dma-buf `VideoFrame`s as above.

```python
cam = rcdl.MediaReader("rtsp://user:password@camera/stream")
print(cam.info)          # codec, size, fps, live, container, yuv_range, yuv_matrix ...
for frame in cam:        # each frame as it arrives
    dets = det.process_frame(frame)
```

A live source is read with low latency (RTSP over TCP, packets handed on as
they come, the first picture at the first key frame) and is **opened again
when it drops** (`reconnect=-1`: without end; `cam.reconnects`,
`cam.last_error` say what happened, `cam.dropped` counts damaged pictures that
were left out, like `frames_dropped` above, and `cam.uses_software` says whether
the CPU decodes). `cam.stop()` from another thread ends a
waiting read. A file plays once, or over and over with `loop=True`. Options
for libavformat go in `options={"rtsp_transport": "udp", ...}`.
`read_packet()` gives the compressed access units instead (Annex-B, parameter
sets in front of key frames): to record or forward a stream without decoding
it. Do not mix it with frame reads on one reader.

`MediaWriter` is the other way: encoded packets (from `VideoEncoder`, or from
`read_packet()`) into a file or onto the network.

```python
enc = rcdl.VideoEncoder(1920, 1080, codec="h264", fps=30)
with rcdl.MediaWriter("out.mp4", "h264", 1920, 1080, 30.0) as out:
    ...
    out.write(packet, pts_us, enc.last_packet_was_keyframe)
```

The container comes from the extension (`.mp4`, `.mkv`, `.ts`, `.flv` ...)
or the scheme (`rtsp://`, `rtmp://`, `srt://`), or `format="mpegts"`. Packets
before the first key frame are dropped; `close()` finishes the file (an MP4's
index). Packets go in decode order, which is presentation order for
`VideoEncoder`'s (it makes no B-frames). A key frame whose time goes back (a
source that started over: a file looping, a camera reconnected) is put a frame
after the last packet, and the time goes on from there. `timeout_ms` limits how
long opening, one `write()` or `close()` waits for the network (0: without end);
after that it raises, and the writer is of no more use.

A frame from a reader holds on to the reader (its buffer is the reader's
decoder's): letting the reader go does not invalidate frames still held.

| | |
|---|---|
| `MediaReader(url, options={}, timeout_ms=10000, low_latency=True, reconnect=-1, reconnect_delay_ms=1000, loop=False, format="nv12", extra_buffers=4, pool_heap="system", immediate_out=False, fast_first_frame=None, software_fallback=True)` | iterate, `.read()`, `.read_packet()`, `.stop()`, `.info`, `.frames .packets .reconnects .last_error .dropped .uses_software` |
| `MediaWriter(url, codec="h264", width, height, fps=30.0, extradata=b"", format="", options={}, timeout_ms=0)` | `.write(bytes, pts_us, key)`, `.close()`, `.packets`, a context manager |
| `media_io_available()` | whether this build has FFmpeg's libavformat |

What may be secret in a URL is never repeated: `info["url"]` and the error
messages show `rtsp://***@host/...` for a user and password, `?passphrase=***`
for the values of the query, and `rtmp://host/app/***` for an RTMP stream key.

### Compressed video straight to detections

`engine.video_detector()` puts the whole path — VPU decode, RGA letterbox, NPU
inference across three contexts — behind two calls, all of it C++ threads with
the GIL released. Python never touches a frame, so a driver that only pumps
bytes runs at the C++ speed: **about 233 fps on 1080p H.264 → YOLOv8n** (RK3588S,
`.rnpu`, 3 workers, CPU at its highest clock).

```python
p = engine.video_detector(codec="h264")            # detector kwargs also apply
for chunk in chunks:                               # H.264 / H.265: any size
    while not p.submit(chunk) and not p.finished:
        while (d := p.try_next()) is not None:     # make room, then retry
            use(d, p.frame_index)
    while (d := p.try_next()) is not None:
        use(d, p.frame_index)
p.finish()
while (d := p.next()) is not None:                 # the reorder tail
    use(d, p.frame_index)
```

`submit()` returning `False` is **back-pressure**, not an error, and it is a
return value rather than a wait on purpose: every queue inside is bounded and
only `next()` empties the last one, so a single-threaded driver that blocked in
`submit()` would deadlock against its own pipeline. Offer the same bytes again
after draining; `.finished` tells you when `False` means "closed" instead.

| | |
|---|---|
| `engine.video_detector(codec="h264", workers=0, queue_depth=2, prepared=-1, letterbox_threads=0, immediate_out=False, fast_first_frame=None, **detector_kwargs)` | `.submit(bytes, timeout_ms=20)` / `.next()` / `.try_next()` / `.finish()` |
| result metadata | `.frame_index .pts_us .letterbox .finished` |
| stream | `.width .height .frames_decoded .using_external_buffers .workers .head` |
| `.profile` | `(decode_ms, preproc_ms, infer_ms, postproc_ms, frames)`, per frame |

While every NPU context is busy, one waiting frame is letterboxed ahead, into a
second input buffer of the context that will probably be free first, so the NPU goes on
without waiting for it. A frame that finds a free context, as from a live camera
the NPU keeps up with, goes there directly. When the NPU does not keep up, frames queue
and results come a little later than without (measured with 3 workers: 147 ms instead
of 143, with 20% more frames than they could take). `prepared=-1`, the default, means one; `prepared=0` turns this off and saves those buffers
(1.2 MB for each context at 640×640).

`workers=0` is three NPU contexts, or two for an `.rnpu` model on an RK3576, which has two cores. `letterbox_threads=0` is two
threads on an RK3576, and on an RK3588 for an `.rnpu` model, and one elsewhere: two RGA cores then prepare
two frames at the same time. On an RK3588 that takes YOLOv8n int8 on 4K H.265 from 149 to 195 fps, with a third
more CPU time for each frame; at 1080p there is no difference. `letterbox_threads=1` keeps the CPU time down.
Frames stay in display order whatever the number, and each further thread holds one more decoded frame.

A raw elementary stream carries no timestamps, so `.pts_us` is 0 on one —
`.frame_index` is what identifies a frame there.

---

## Sparse features and matching

```python
e  = rcdl.Engine("models/xfeat_640x480_i8_rk3588.rknn", float_inputs=[0])
ex = e.feature_extractor()                       # config=rcdl.XfeatConfig()

fa = rcdl.extract_features(ex, frame_a)          # BGR uint8 HxWx3
fb = rcdl.extract_features(ex, frame_b)
pairs, cosines = rcdl.match_features(fa, fb)     # (M,2) indices, (M,) scores
```

`fa.xy` is `(N,2)` in the ORIGINAL frame's pixels, `fa.scores` `(N,)`, and
`fa.descriptors` `(N,64)` with L2-normalised rows — so a dot product *is* the
cosine, and `pairs`/`cosines` drop straight into `cv2.findHomography`.

`match_features` is mutual nearest neighbour with a cosine floor
(`min_cossim=0.82`): a pair survives only if each side is the other's best, which
is what makes it usable on repeated texture without a ratio test. It costs
`O(|a|·|b|·64)`, so `XfeatConfig.top_k` (4096 by default) is the knob that
decides whether a pair costs milliseconds or a quarter second — see
`docs/MODELS.md` for the measured trade-off.

The decoder is also available as a pure function on the three raw maps —
`rcdl.decode_xfeat(feats, keypoints, reliability, config, scale_x, scale_y)` —
with `rcdl.xfeat_preprocess(bgr, in_w, in_h)` producing the input the model
wants. `float_inputs=[0]` above is not optional: see the Inference section.

### Sparse registration tasks

The native tasks cover more sparse detectors and learned matchers. All return
keypoints in **original-image pixels**, with L2-normalized descriptor rows:

```python
# NPU CNN backbone + CPU decoder
e_sp = rcdl.Engine("models/superpoint_backbone_1024_fp16.rnpu")
sp = e_sp.superpoint_extractor(config=rcdl.SuperPointConfig(top_k=2048))
fa = rcdl.extract_superpoint_features(sp, frame_a)       # D=256

e_al = rcdl.Engine("models/aliked_backbone_640_fp16.rnpu")
al = e_al.aliked_extractor(config=rcdl.AlikedConfig(top_k=2000))
fa_al = rcdl.extract_aliked_features(al, frame_a)        # D=128

# Dimension-agnostic CPU baseline
pairs, cosines = rcdl.match_features(fa_al, fb_al, 0.82)

# Fixed-shape NPU matcher: LightGlue / MINIMA-LightGlue / LoMa use the same class
e_lg = rcdl.Engine("models/lightglue_2048_fp16.rnpu")
lg = e_lg.lightglue_matcher(config=rcdl.MatcherConfig(filter_threshold=0.1))
pairs, scores = lg.match(fa, width_a, height_a, fb, width_b, height_b)

# SuperGlue has one cost output; assignment stays on the CPU
e_sg = rcdl.Engine("models/superglue_1024_fp16.rnpu")
sg = e_sg.superglue_matcher(config=rcdl.MatcherConfig(sinkhorn_thr=0.2))
pairs_sg, scores_sg = sg.match(fa, width_a, height_a, fb, width_b, height_b)
```

`MatcherConfig` holds `N` (fixed-width documentation default 2048),
`filter_threshold` (LightGlue family), `sinkhorn_iters` / `sinkhorn_thr` and
`bin_score` (SuperGlue). The width actually used by a native matcher is read
from its compiled `[1,N,D]` descriptor input, which must match the model's
fixed graph. A descriptor dimension mismatch raises rather than running with
the wrong weights. `match_pair` is the array-level entry point; raw outputs can
be post-processed with `sigmoid_log_double_softmax`, `filter_matches` and
`log_sinkhorn`.

ALIKED's model takes a 640x640 RGB `[0,1]` map, not image bytes; SuperPoint
takes a normalized grayscale map. The model artifacts are not bundled. Export
SuperPoint with `scripts/superpoint_export.py`; contracts, preparation steps,
verified measurements and limitations are in
[`docs/IMAGE_REGISTRATION.md`](IMAGE_REGISTRATION.md).

---

## Whole-body pose

```python
det = rcdl.Engine("models/yolov8n_rk3588.rknn").detector()
wb  = rcdl.Engine("models/rtmw_s_133_256x192_fp16_rk3588.rknn").wholebody_estimator()

for d in rcdl.detect(det, frame):
    if rcdl.coco_class_name(d.class_id) != "person":
        continue
    kp = rcdl.estimate_wholebody(wb, frame, (d.x1, d.y1, d.x2, d.y2))   # (133, 3)
    b, e = rcdl.body_part_range(rcdl.BodyPart.LEFT_HAND)                # 91, 112
    fingers = kp[b:e]
```

Top-down: **one inference per person** (~25 ms), so a detector runs first — the
opposite cost model to `pose_estimator()`, which gives 17 joints for everybody in
one pass. Use this one when the face and the fingers matter.

`kp[i]` is `(x, y, score)` in source pixels; a joint below `kpt_thresh` keeps its
score and comes back at `(-1, -1)` rather than as a guess. `rcdl.body_part(i)`
and `rcdl.body_part_range(part)` slice the 133 into body / feet / face / hands,
and the first 17 are the COCO body joints in the usual order.

The pieces are separately available: `rcdl.crop_geometry(x1, y1, x2, y2)` is the
rect the model is actually shown (the box padded by 1.25, then grown to the
model's aspect), and `rcdl.decode_simcc(simcc_x, simcc_y, crop)` turns raw
outputs into keypoints. Both conventions are load-bearing — see `docs/MODELS.md`.

---

## Promptable segmentation

```python
enc = rcdl.Engine("models/edge_sam_3x_encoder_fp16_rk3588.rknn")
dec = rcdl.Engine("models/edge_sam_3x_decoder_fp16_rk3588.rknn")
sam = enc.prompt_segmenter(dec)

sam.set_image(frame.reshape(-1), w, h, "bgr888")   # ~350 ms, once per frame
m = sam.box(x1, y1, x2, y2)                        # ~140 ms per prompt
m = sam.point(cx, cy)                              # or a click
m.mask, m.score, m.bbox, m.area                    # (H,W) uint8 0/1, in SOURCE pixels
every = sam.masks()                                # all four nestings, best first
```

`rcdl.prompt_mask(sam, img, box=(...))` is the one-shot convenience form; it
re-encodes every call, which is exactly what you do **not** want in a loop over
prompts on one frame.

The mask is a plain `(H, W)` uint8 array over the source frame, so it composes
with anything: `img[m.mask.astype(bool)]`, `cv2.findContours`, a paste onto a new
background. Prompts are in source pixels — a detector's box goes in unchanged,
which is the usual way to turn boxes into silhouettes.

Both models are float here on measurement, and the head refuses an int8 encoder
rather than running one; `docs/MODELS.md` has the numbers, including what a
click returns when the encoder is quantized (0.07% of the frame instead of 3.5%).

---

## Optical flow

```python
e   = rcdl.Engine("models/neuflow_v2_512x384_fp16_rk3588.rknn")
est = e.flow_estimator()
field = rcdl.estimate_flow(est, frame_a, frame_b)   # (H, W, 2) float32, source pixels
speed = np.hypot(field[..., 0], field[..., 1])
viz   = rcdl.flow_colorize(field)                   # Middlebury wheel, (H, W, 3) BGR
```

`field[y, x]` is the displacement of that pixel between the two frames, **+u
right, +v down** — the OpenCV convention, so splitting it into x/y maps feeds
`cv2.remap` directly. `rcdl.flow_endpoint_error(a, b)` is the standard metric
between two fields.

This model carries an operator librknnrt does not implement, and the `Engine`
registers RCDL's CPU kernel for it at construction (`custom_ops=True`, the
default). Each such call crosses the CPU/NPU boundary, so a frame takes about
1.4 s: correct, not fast. `docs/MODELS.md` has the measurements and what a build
without the custom-operator declaration does instead (it segfaults `rknn_init`).

The pieces are also available on their own: `rcdl.flow_preprocess(bgr, w, h)`
formats one frame, and `rcdl.decode_flow(tensor, channels_first=True, scale_x=1,
scale_y=1)` turns a raw output tensor into a field.

---

## Stereo depth

```python
e = rcdl.Engine("models/las2_s_640x384_fp16.rnpu")
m = e.stereo_matcher()
disp  = rcdl.match_stereo(m, left_bgr, right_bgr)      # DepthMap, source pixels
depth = rcdl.disparity_to_depth(disp, focal_px, baseline_m)   # metres; 0: no match
```

Lite Any Stereo V2 S (MIT) on the open NPU backend, fp16: a **rectified** pair,
the two images one size, in; the left image's disparity out — how many pixels
to the left each of its points lies in the right image. With the camera's focal
length (pixels, from its calibration) and baseline, depth is `f * B / d`: metric,
in the baseline's units, with no scale to guess (unlike `depth_estimator`).

Both images are stretched onto the 640 x 384 input, so `match_stereo` gives the
disparity back at the source size and in source pixels (`rcdl.decode_disparity`
does the same for a map the caller ran). The model's correlation looks up to 192
input pixels apart. On an RK3588: 194 ms a pair on one NPU core, 98 ms on three.
`scripts/las2_export.py` exports the model (its correlation volume written in
4-D operators the NPU has); `docs/MODELS.md` has the build and its accuracy.

---

## Video object tracking

```python
t = rcdl.VideoObjectTracker.from_files(
    "models/edgetam_enc_1024_fp16.rnpu", "models/edgetam_memattn_1024_fp16.rnpu",
    "models/edgetam_dec_p2_fp16.rnpu", "models/edgetam_dec_p3_fp16.rnpu",
    "models/edgetam_memenc_1024_fp16.rnpu")
m = t.start(first_frame, point=(x, y))         # or box=(x1, y1, x2, y2), source pixels
for frame in frames:
    m = t.track(frame)                          # TrackedMask: .data (h, w) 0/1, .present, .iou
```

EdgeTAM (Apache-2.0) on the open NPU backend, fp16: one click or box on the
first frame, then the object's mask on every later one, in source pixels. What
carries it is a memory: each segmented frame is encoded into 512 tokens, and the
next frame attends to the prompted frame's, the six latest frames' and the
object pointers of the fifteen latest. The tracker keeps that memory; the five
builds (`scripts/edgetam_export.py`) are the frame encoder, the memory attention,
the mask decoder for a click (and for tracked frames), the mask decoder for a
box, and the memory encoder. `.present` is false where the model judges the
object gone (occluded, out of frame); the mask is then empty. One prompt a
track: `start()` again begins a new one.

Frames are stretched to 1024 x 1024 on the CPU by default (`backend="auto"` for
RGA, whose upscaling moves the picture by about a source pixel: `docs/RGA.md`
§4). On an RK3588, through this class: 870 ms a tracked frame with every build
on one NPU core, 490 ms on all three (`from_files(..., core=rcdl.NpuCore.ALL)`);
the prompted frame 330 / 190 ms. The memory attention (4096 queries against
the frame itself and against up to 3648 memory tokens) is most of it.

---

## Super-resolution

```python
sr = rcdl.Engine("models/realesr_general_x4v3_128_fp16_rk3588.rknn").upscaler(overlap=16)
big = rcdl.upscale(sr, frame)                    # BGR uint8 in, BGR uint8 out
sr.scale, sr.tile, sr.last_tile_count            # 4, 128, tiles the last call ran
```

The model upscales one fixed tile; `SuperResolver` cuts the image into
overlapping tiles, runs each, and cross-fades them back together — cost is
linear in `last_tile_count`, and each tile is a whole inference (70–82 ms in
fp16 on this NPU). `overlap=0` butt-joints the tiles, which is only useful for
seeing the seam the cross-fade exists to remove.

`rcdl.plan_tiles(w, h, tile_w, tile_h, overlap)` and `rcdl.tile_weight(i, len,
ramp)` expose the geometry and the fade on their own.

Judge the result by sharpness, not PSNR: this family is trained perceptually and
scores *below* a bicubic resize against the ground truth while looking better.
See `docs/MODELS.md`, which also covers why the int8 build is not the default.

---

## Tracking

```python
cfg = rcdl.ByteTrackConfig()
cfg.track_buffer = 30
tracker = rcdl.ByteTracker(cfg)
for frame in rcdl.decode_video("clip.h264"):
    for t in tracker.update(det.process_frame(frame)):
        print(t.track_id, t.x1, t.y1, t.x2, t.y2)
```

Pass appearance vectors alongside the detections to switch on ReID-gated
association (`update(dets, embeddings)`, one entry per detection, empty entries
meaning geometry-only). `rcdl.reid_preprocess`, `rcdl.normalize_embedding` and
`rcdl.cosine_similarity` are the primitives.

`TrackingPipeline` is detect-and-track as one object, which is what most callers
want — it is `tracker.update(det.process(...))` with the buffers reused:

```python
det = rcdl.Engine("yolov8n_rk3588.rknn")
tracks = det.tracker()                       # geometry only
for frame in rcdl.decode_video("clip.h264"):
    for t in tracks.process_frame(frame):    # zero-copy: RGA reads the VPU buffer
        print(t.track_id, t.x1, t.y1, t.x2, t.y2)
```

Hand it a second Engine holding an appearance model and association gains a ReID
term, which is what holds identities through the occlusions and crossings that
motion alone loses:

```python
reid = rcdl.Engine("osnet_x0_25_msmt17_rk3588.rknn")
tracks = det.tracker(reid=reid, reid_min_score=0.5, reid_max_crops=32)
for t in rcdl.track(tracks, frame_bgr):
    ...
print(tracks.last_embed_count)   # crops embedded on that frame
```

`reid_min_score` and `reid_max_crops` are cost knobs with teeth: the appearance
model runs **once per crop**, so on a crowded frame it, not the detector, sets
the frame time. `last_embed_count` is the term to watch. The crop size comes
from the ReID Engine's own input shape, and crops are squashed to it rather than
letterboxed — see `docs/MODELS.md`.

With ReID on, `process_frame` maps the decoded frame so the CPU can read the
crops; geometry-only tracking never touches it.

**A camera, or frames left out? Pass the frame's time.** By default the tracker
takes every call for one step of the same length. A camera's frames do not come
evenly, a network stream loses some, and a slow model skips some; the objects
then seem to jump. With the time, each track is moved by what has really passed:

```python
cfg = rcdl.ByteTrackConfig()
cfg.frame_rate = 25                              # the stream's
tracks = det.tracker(track_config=cfg)
for frame in rcdl.MediaReader("rtsp://camera/stream"):
    for t in tracks.process_frame(frame, time_us=frame.pts_us):
        ...
```

`rcdl.track(tracks, img, time_us=...)` and `ByteTracker.update(dets, time_us=...)`
take it too. With even times at `frame_rate` the result is the same as without.
A frame without a time counts as one frame, and so does one whose time has not
advanced (a file that starts over, a camera that reconnects). No time is a number
below 0; `frame.pts_us` is 0 for a frame that came without one, so a 0 after later
times is taken for none as well. A lost track is kept for `track_buffer / 30`
seconds, one second by default; after a hole longer than that, or a jump of the
clock, the objects get new ids.

### Prediction

```python
for p in tracks.tracker.predict(0.2):       # 0.2 s after the last frame; n frames are n / fps
    print(p.track_id, p.x1, p.y1, p.x2, p.y2, p.vx, p.vy, p.spread_x, p.spread_y)
```

`predict(ahead_s, include_lost=False)` says where each active track will be if it
goes on as it moves now: to aim ahead of a moving object, or to make up for the
time detection takes. `vx`, `vy` are pixels per second of the box's centre, right
only if `frame_rate` is the stream's. With `include_lost`, tracks being kept
without a match are predicted as well (`unseen_s` above 0). The box moves and keeps
about its size: letting it grow or shrink on made predictions no better.

How far ahead it is any use depends on how steadily things move in the picture:

- fixed camera, people walking: better than "it stays where it is" up to a second
  (farther was not measured);
- moving or hand-held camera: up to about a third of a second. At one second it is
  hardly better than no prediction, sometimes worse;
- something that stops or turns is missed until it has done so: the filter knows a
  constant speed and nothing else.

Made-up tracks 100 pixels high, noise of 2 pixels, 30 frames a second of which 40%
are dropped (`tests/test_track_prediction.py`); mean error in pixels:

| motion | ahead | stays where it is | `predict` | `predict`, times not passed |
|---|---|---|---|---|
| straight | 0.1 / 0.33 / 1 s | 8.0 / 26 / 78 | 2.5 / 3.8 / 7.9 | 5.7 / 17 / 52 |
| turning, a circle in 7 s | 0.1 / 0.33 / 1 s | 7.4 / 24 / 68 | 3.4 / 10 / 48 | 6.4 / 21 / 83 |
| 1.5 s going, 1.5 s standing | 0.1 / 0.33 / 1 s | 4.7 / 13 / 35 | 3.5 / 9.2 / 38 | 5.2 / 16 / 55 |

`spread_x`, `spread_y` are the filter's own idea of how far off the centre may be.
Take them as a wide bound, not as a measured error: with a fixed camera the truth is
usually many times closer.

### Paths, lines and zones

These take tracks and times, not pictures, and need no model of their own. Tracks
from another tracker do too: `rcdl.Track(track_id, x1, y1, x2, y2, score, class_id)`.
Call each `update` once per frame, also when there are no tracks.
[`examples/track_count.py`](../examples/track_count.py) is all of it in one program.

```python
history = rcdl.TrackHistory(max_points=64, max_age_s=2.0)
line = rcdl.LineCounter((0, 540), (1920, 540))
zone = rcdl.ZoneCounter([(600, 600), (1300, 600), (1500, 1000), (400, 1000)])

for frame in source:
    now = tracks.process_frame(frame, time_us=frame.pts_us)
    history.update(now, frame.pts_us)
    for c in line.update(now, frame.pts_us):
        print(c.track_id, c.direction, c.x, c.y, c.time_us)      # "in" or "out"
    for e in zone.update(now, frame.pts_us):
        print(e.track_id, e.type, e.time_us, e.dwell_s)          # "entered", "left" ...

    overlay = rcdl.Overlay()
    overlay.add_paths(history)
    overlay.add_line(line)
    overlay.add_zone(zone)
    frame.draw_overlay(overlay)          # makes the frame writable itself, like draw_rects

print(line.counts.in_, line.counts.out, line.counts_by_class)
print(zone.counts, zone.inside())
```

An object is one point of its box: the middle of the lower edge, where it stands on
the ground (`anchor="center"`: the middle of the box). Between two sightings it is
taken to have moved straight, so a fast one is counted although no frame shows it on
the line.

| | |
|---|---|
| `TrackHistory(anchor="bottom_center", max_points=64, max_age_s=2.0)` | `.update(tracks, time_us)`, `.path(id)` (`x y time_us gap`, oldest first), `.ids()`, `.now_us`, `.reset()` |
| `LineCounter(a, b, anchor="bottom_center", margin=0.05, forget_after_s=2.0)` | `.update()` gives crossings (`track_id class_id direction x y time_us`); `.counts` (`in_ out`), `.counts_by_class`, `.reset()` |
| `ZoneCounter(polygon, anchor="bottom_center", margin=0.05, forget_after_s=2.0)` | `.update()` gives events (`track_id class_id type time_us dwell_s x y`); `.inside()`, `.counts`, `.counts_by_class`, `.reset()` |
| `Overlay()` | `.add_paths(history)`, `.add_path(path, color)`, `.add_line(line)`, `.add_zone(zone)`, `.add_text(text, x, y)`, `.clear()` |
| `frame.draw_overlay(overlay)`, `rcdl.draw_overlay(img, overlay, fmt="bgr888")` | draw it with the CPU, on a decoded frame or in place on a numpy image |
| `rcdl.track_color(id)` | the `(r, g, b)` a track is drawn in; for `draw_rects` |

- **Direction.** "in" is from the right side of the line to its left, looking from `a`
  to `b`: upwards over a line drawn from left to right. The overlay's arrow shows it.
  Swap the points to turn it round. Going round the line's end is no crossing.
- **Boxes shake.** A track has changed sides only when it is `margin` box sizes (the
  square root of the box's area) beyond the border, so one that stands on it is not
  counted over and over. A track starts on the side it is first seen on, however
  close, so an object first seen standing on a line can count once, when its box shifts
  beyond the margin. Keep that much room between a line and the picture's edge.
- **Zones** have four events. "entered" and "left" are crossings of the border;
  "appeared" is a track that was inside when first seen, "vanished" one that was lost
  inside. `entered + appeared - left - vanished` is always `inside`. `dwell_s` comes
  with "left" and "vanished". The polygon may be concave; its edges must not cross.
- **Lost tracks.** One that is missing is waited for, for `forget_after_s`; set it
  longer than the tracker's buffer (`track_buffer / 30` seconds). A hole in the stream
  longer than that ends every stay where the track was last seen, and a path does not
  reach over a hole longer than `max_age_s`: a clock that jumps makes no long dwell
  times. When the tracker finds an object again under a new id, it is a new object
  here, and a crossing in between is not counted.
- **Classes.** A track counts as the class it was detected as most often so far.
- **The camera moves?** Paths, lines and zones are places in the picture, not in the
  world.
- After `reset()` of the tracker ids start at 1 again: reset these with it.

---

## Face recognition

```python
det = rcdl.Engine("models/retinaface_rk3588.rknn").face_detector()
rec = rcdl.Engine("models/arcface_r50_112_fp16_rk3588.rknn").face_recognizer()

vecs = []
for f in rcdl.detect_faces(det, frame):
    lm = np.array(f.landmarks, np.float32)          # 5 points, source pixels
    vecs.append(rcdl.embed_face(rec, frame, lm))    # (512,) unit length

same = float(np.dot(vecs[0], vecs[1]))              # cosine: > ~0.5 same person
```

`embed_face` does the **five-point warp itself**, and that is the entry point to
prefer. The crop is the model's contract — template, size, channel order, and
(for a float build) values still scaled 0..255 rather than 0..1 — and a
caller-side warp is where those get lost silently. Measured: the same face
box-cropped instead of aligned scores 0.493 against its aligned self, where
nuisance transforms of the same photo stay above 0.98. See `docs/MODELS.md`.

`rcdl.face_align_transform(landmarks)` is still there for a caller that wants to
warp with `cv2.warpAffine` or RGA, and `recognizer.embed_aligned(crop)` takes the
result. Vectors are unit length, so `rcdl.cosine_similarity` is a dot product and
`EmbeddingBank` indexes them like any other appearance vector.

---

## Open-vocabulary detection

```python
e      = rcdl.Engine("models/yoloe_11s_streetwear_rk3588.rknn")
labels = e.label_map()               # <model>.labels.txt, checked against the model
det    = e.detector(num_classes=len(labels))

for d in rcdl.detect(det, frame):
    print(labels.name(d.class_id), d.score)                    # "sneakers" 0.77
```

There is **no open-vocabulary decoder**, and that is the point. YOLOE's text
comparison happens on the conversion host, where the CLIP text encoder folds one
embedding per prompt into the classification convolution; what reaches the board
is an ordinary LTRB head with one class channel per word, read by the same
`DetectionPipeline` as every other YOLO here.

So the vocabulary is chosen when the model is converted, not when it runs.
`LabelMap` is the only runtime state — and `require_size()` is worth calling,
because a labels file from a different build does not move a box or change a
score, it silently renames every result.

---

## Panoptic driving

```python
e = rcdl.Engine("models/yolop_cut_640_i8_rk3588.rknn")         # 5 outputs

cfg = rcdl.AnchorDetectConfig()                                # priors default to YOLOP's
cfg.num_classes, cfg.conf_thresh = 1, 0.35
det   = e.anchor_detector(cfg, output_base=0)                  # outputs 0,1,2
drive = e.segmenter(num_classes=2, output_index=3)
lane  = e.segmenter(num_classes=2, output_index=4)

drivable = rcdl.segment(drive, frame)                          # ONE inference
vehicles = det.postprocess(drive.letterbox)                    # ... three decoders
lanes    = lane.postprocess(drive.letterbox)
```

One inference feeds three heads, so exactly one of them runs the preprocessing
(`process`) and the other two decode what is already in the engine
(`postprocess`), using the letterbox geometry that inference used.

This is the library's only **anchor-based** detector: a cell predicts, per prior
box, an offset from the cell and a multiplier on that prior's size. The priors
are part of the model — `AnchorDetectConfig` defaults to YOLOP's, and decoding
with the wrong ones gives plausible-looking boxes of the wrong size rather than
an error. `rcdl.decode_yolov5_anchor()` is the Engine-free entry point.

---

## Voice pipeline

Five pieces make a voice-controlled robot, and all of their networks run on
the NPU. RCDL takes and returns 16 kHz PCM; capturing from a microphone and
playing to a speaker stay in your code.

```
 mic ──> KeywordSpotter ──wake──> VadSegmenter ──utterance──> ParaformerAsr ──text──> CommandMatcher
         (always on)               (until silence)             (one pass)              (pinyin match)
                                                                                            │
 speaker <──────────────────────────── TextToSpeech <────────── reply text <────────────────┘
```

| piece | job | NPU | CPU |
|---|---|---|---|
| `KeywordSpotter` | listens for the wake word, all the time | streaming encoder, one 160 ms chunk per call | fbank, decoder + joiner, keyword search |
| `VadSegmenter` (`SileroVad`) | after the wake word, cuts out one whole utterance | Silero, one 32 ms chunk per call | STFT magnitude, segmenting |
| `ParaformerAsr` | utterance → Chinese text | encoder, predictor, decoder | fbank + LFR + CMVN, CIF, argmax |
| `SenseVoiceAsr` | recording → text in zh / en / yue / ja / ko, with language, emotion and event tags | one model (open NPU backend) | fbank + LFR + CMVN, CTC |
| `MoonshineAsr` | recording → English text | an encoder and a decoder step (open NPU backend) | raw samples; greedy decoding, the cache on the CPU |
| `SpeakerEmbedder` | recording → unit voice embedding (who is speaking) | CAM++ (open NPU backend) | fbank, mean normalisation, windows averaged |
| `AudioTagger` | recording → AudioSet's 527 sound classes (speech, music, a dog, a siren ...) | EfficientAT (open NPU backend) | ×2 upsampling, log-mel, windows (max) |
| `CommandMatcher` | text → one of your commands, or "not a command" | — | pinyin edit distance |
| `TextToSpeech` | reply text → speech | Matcha encoder + decoder, Vocos | text front end, length regulation, iSTFT |

Every network is a fixed-shape fp16 build, and every one of its inputs is a
computed tensor — mels, caches, LSTM state, embeddings, noise — so they are fed
as float32. These networks do not survive int8: the vocoder's phase, the VAD's
quiet bins and the TTS decoder's mel are all lost to it.

**Try it first.** [`examples/voice_assistant.py`](../examples/voice_assistant.py)
(and its C++ twin [`voice_assistant.cc`](../examples/voice_assistant.cc)) runs
the whole loop. With no argument it synthesises a short session in the robot's
own voice — speech without the wake word, two commands, one request that is not
a command — so it runs on a board with no microphone and no recordings:

```bash
python examples/voice_assistant.py            # or: ./build/voice_assistant
python examples/voice_assistant.py my.wav     # your own 16 kHz mono recording
```

It prints each event — the wake word, what was heard, the command it matched —
with the time taken, and writes every reply to a `.wav`.

**Getting the models.** The speech models are converted from their upstream
checkpoints to fp16 `.rknn` with rknn-toolkit2 on an x86 host;
[`docs/MODELS.md`](MODELS.md) lists each one's inputs, outputs and companion
files. Put them in `models/` under the names `scripts/fetch_models.sh --list`
shows. The tests that need a model that is not there skip rather than fail.

The loop is short; the parts that matter:

```python
awake = False
for block in mic_blocks():                      # any length; float32 or int16, 16 kHz mono
    if not awake:
        if kws.feed(block):                     # the wake word
            awake = True; vad.reset()
        continue
    for seg in vad.feed(block):                 # one whole utterance
        m = matcher.match(asr.transcribe(seg.pcm).text)
        play(tts.synthesize(f"好的，{m.command}。" if m else "没听懂，请再说一遍。").pcm)
        awake = False; kws.reset()              # back to sleep on a fresh stream
        break
```

**Audio in.** 16 kHz, mono, float in [-1, 1] or int16 (int16 is rescaled, not
cast). Resample other rates before RCDL (`ffmpeg -i in.wav -ar 16000 -ac 1
out.wav`, or your audio driver). Any block size works. `KeywordSpotter`,
`SileroVad` and `VadSegmenter` keep state between calls, so give each stream its
own objects and feed them in order. `reset()` starts a new stream, and
`flush()` ends one: without it, a wake word or utterance in the last fraction
of a second of a recording is never reported.

**Your wake word.** A wake word is a line of the model's tokens — pinyin
initials and toned finals — so changing it needs no training. Write the
phrases one per line as `你好小车 @你好小车`, then let sherpa-onnx's tool turn
them into tokens:

```bash
pip install sherpa-onnx
sherpa-onnx-cli text2token --tokens models/kws_zipformer_zh_en_3m_tokens.txt \
    --tokens-type ppinyin keywords_raw.txt keywords.txt
# keywords.txt:  n ǐ h ǎo x iǎo ch ē @你好小车
```

Choose three or four syllables that do not occur in everyday speech or in your
commands; a short or common phrase wakes the robot by mistake. English wake
words need the CMU-style lexicon (`en.phone`) from the upstream model package
and `--tokens-type phone+ppinyin`.

**Tuning.**

| if… | change |
|---|---|
| the wake word is missed | lower `KwsConfig.keywords_threshold` (0.25), or add `#0.15` to that line only |
| it wakes on similar phrases | raise the threshold, or `:0.5` to lower that line's boost |
| a command is cut in two at a pause | raise `VadConfig.min_silence_ms` (300) |
| the robot answers too slowly | lower `min_silence_ms` — it is most of the delay: the end of speech is declared about that long after the speaker stops |
| commands are rejected | add the phrasings people actually use as more entries; `CommandMatcher(..., max_distance=0.5)` |
| other speech is taken as a command | lower `max_distance` |
| replies are too fast or slow | `MatchaConfig.length_scale` (> 1 slower) |
| pauses in replies sound long or clipped | `TextToSpeechConfig.silence_scale` (0.2; 1 keeps the model's) |

**Things to know.**

- **The robot hears itself.** Stop feeding the microphone to the VAD and the
  spotter while a reply plays, or use echo cancellation in your audio stack.
- **Chinese.** Recognition and synthesis are Chinese; synthesis drops Latin
  words (write 无线网, not WiFi) and reads digits out (35% → 百分之三十五).
- **Limits.** One utterance is at most 24 s (`VadConfig.max_speech_s` cuts at
  20 s). One reply sentence is at most ~8 s; longer text is split into
  sentences automatically.
- **Measure on your robot.** Before relying on the pipeline, record a hundred
  real commands on your robot, with its motors running, and run them through
  the example.

---

## Speech recognition (Paraformer)

One 16 kHz mono utterance in, text out, in a single forward pass — Paraformer is
non-autoregressive, so there is no decoding loop. The build is three compiled
stages with continuous integrate-and-fire (CIF) on the CPU between the last two:
fbank → LFR → CMVN → **encoder** → **predictor** → CIF → **decoder** → argmax.

```python
asr = rcdl.ParaformerAsr.from_files(
    "models/paraformer_encoder_fp16_rk3588.rknn",
    "models/paraformer_predictor_fp16_rk3588.rknn",
    "models/paraformer_decoder_fp16_rk3588.rknn",
    "models/paraformer_tokens_8404.json",
    "models/paraformer_am.mvn")
r = asr.transcribe(pcm)          # float32 in [-1, 1] (or int16), 16 kHz mono
print(r.text, r.truncated)

# the front end and CIF on their own (no model needed):
feats = rcdl.Fbank().compute(pcm)                  # (frames, 80) Kaldi log-mel
lfr = rcdl.lfr_stack(feats, 7, 6)                  # (ceil(frames/6), 560)
emb, n = rcdl.cif_integrate(alphas, hidden, valid_frames)
```

**One utterance at a time, at most `asr.max_seconds` (24 s).** Longer input is
truncated and `r.truncated` is set — split long audio with a VAD first. There is
no resampler: resample to 16 kHz before calling.

**A short window for short utterances.** The 24 s window costs the same for a
one-second command as for a long sentence. `paraformer_*_t100_fp16_rk3588` is
the same model built for 6 s (100 frames, 40 tokens). `from_files` adds it when
its files are beside the 24 s ones (`windows=False` leaves it out), and each
utterance then runs on the smallest window it fits. An utterance that fires all
40 of the short window's tokens runs again on the long one. On RK3588S a 3 s
utterance takes 153–178 ms instead of 605–656 (librknnrt), or 109–136 instead of
401–436 (the open runtime), with the same text on the reference clips.
`asr.windows` lists the windows' frames, `asr.last_window` says which one the last
call used, and `asr.add_window(enc, pred, dec)` adds a window from Engines.

The front end reproduces `torchaudio.compliance.kaldi.fbank` (dither 0) — to
~1e-5 of a float64 reference, ~2e-4 of torchaudio's own float32 — and FunASR's
LFR bit for bit, because a model trained on those features transcribes worse,
silently, on features that are merely similar.

- **`FbankConfig`** — `sample_rate`, `num_mel_bins`, `frame_length_ms`,
  `frame_shift_ms`, `preemphasis`, `remove_dc_offset`, `low_freq`, `high_freq`,
  `input_scale` (float PCM is multiplied by this, 32768 by default, because
  Kaldi works on int16-scale samples; icefall / k2 models want 1), `window`
  (`"hamming"`, torchaudio's and FunASR's, or `"povey"`, Kaldi's default).
- **`Fbank(config=FbankConfig())`** — `.compute(pcm) -> (frames, num_mel_bins)`,
  `.num_frames(samples)`, `.frame_length`, `.frame_shift`, `.fft_size`.
- **`lfr_stack(feats, lfr_m=7, lfr_n=6) -> np.ndarray`** — low-frame-rate
  stacking, bit-exact with FunASR.
- **`Cmvn`** — `dim`, `shift`, `scale`, `.apply(feats)`;
  **`load_kaldi_cmvn(path)`** / **`parse_kaldi_cmvn(text)`** read an `am.mvn`.
- **`CifConfig`** — `threshold` (1.0), `tail_threshold` (0.45), `max_tokens`.
- **`cif_integrate(alphas, hidden, valid_frames, config=CifConfig())`** →
  `((max_tokens, D) embeddings, token count)`. The tail weight is placed at frame
  `valid_frames`, the true end of speech. A fixed-shape predictor graph can only
  put it at the end of its padding, where masking the padding deletes it — and
  then any utterance whose last character needed the tail loses it.
- **`load_token_list(path) -> list[str]`** — a JSON array (`tokens.json`) or one
  token per line; **`argmax_tokens(logits)`**; **`tokens_to_text(ids, vocab)`**
  (drops `<specials>`, glues `@@` pieces, spaces Latin words).
- **`AsrResult`** — `text`, `token_ids`, `feature_frames`, `truncated`.
- **`ParaformerConfig`** — `fbank`, `lfr_m`, `lfr_n`, `cif`.
- **`FaceLiveness(model_a, model_b=None, config=None)`** — passive face
  liveness (MiniFASNet V2 and V1SE, open NPU backend): is the face a live
  person or a photo / screen? `liveness_score(liveness, img, box)` gives the
  models' mean probability of their live class for a FaceDetector box
  (x1, y1, x2, y2); `liveness_probabilities` each model's three. Each model
  sees the box widened about its centre (`config.scale_a` 2.7, `scale_b` 4.0)
  and moved inside the frame, resized to 80 × 80 BGR. One frame and no
  challenge: pair it with a blink or a head turn where spoofing matters.
  `liveness_crop_box` and `crop_resize_transform` are its pure steps;
  `FaceRecognizer.run_transform(img, w, h, fmt, m)` runs any such crop.
- **`AudioTagger(model, labels=None, config=None)`** — what is in a
  recording, as independent probabilities over AudioSet's 527 classes
  (EfficientAT mn10_as, open NPU backend). `AudioTagger.from_files(model,
  labels_csv)`; `.probabilities(pcm, sample_rate=16000)` gives all 527,
  `.top(pcm, k=5)` the k most probable as (name, probability). 16 kHz audio
  is upsampled to 32 kHz; a recording shorter than 10 s is padded with
  silence, a longer one tagged in 10 s windows 5 s apart (each class keeps its
  highest probability). Pure steps: `upsample2x`, `audio_mel` (EfficientAT's
  front end), `load_audioset_labels`.
- **`SpeakerEmbedder(model, config=None)`** — CAM++, one model (open NPU
  backend). `SpeakerEmbedder.from_file(model)`; `.embed(pcm)` gives a unit
  embedding of `.dim` values: the dot product of two is their cosine, high for
  one speaker (calibrate the threshold on your audio: about 0.3 to 0.5 for
  CAM++ on clean speech). A recording shorter than `.window_seconds` is
  repeated to fill the window; a longer one is embedded in windows half a
  window apart and the unit embeddings averaged. `.features(pcm)` gives the
  front end's (frames, 80) features; `mean_normalize_frames` and
  `window_starts` are its pure steps.
- **`MoonshineAsr(encoder, decoder, vocab, config=None)`** — English speech
  recognition with Moonshine v2 streaming small (MIT): raw 16 kHz samples, no
  features. `MoonshineAsr.from_files(encoder, decoder, tokens_json)`;
  `.transcribe(pcm)` gives the text. The encoder runs once over a 10 s
  window; the decoder step then runs once a token, greedy from `<s>` to `</s>`
  (at most 128 tokens and 6.5 a second of audio), with the keys and values of
  the tokens so far kept on the CPU. A longer recording is cut into windows at
  the quietest 20 ms of each window's last 2 s (`rcdl.quiet_cut`); segments
  from a VAD are better still. `.decode_window(pcm)` gives one window's token
  ids.
- **`SenseVoiceAsr(model, vocab, cmvn, config=None)`** — SenseVoice-Small, one
  model (open NPU backend, `.rnpu`), CTC decoding on the CPU.
  `SenseVoiceAsr.from_files(model, tokens, cmvn)` takes the compiled model, the
  export's `tokens.txt` and an `am.mvn` (`scripts/sensevoice_mvn.py` writes it
  from the export's metadata). `transcribe(pcm, language="auto", itn=True)`
  returns a `SenseVoiceResult`: `text`, `language`, `emotion`, `event`,
  `token_ids`, `feature_frames`, `truncated`. `language` is "auto", "zh", "en",
  "yue", "ja" or "ko"; `itn` adds punctuation and written-form numbers. The
  registered build holds about 10 s: segment longer audio with a VAD. The pure
  steps are `ctc_collapse`, `sentencepiece_text` and `sensevoice_tags`.
- **`ParaformerAsr(encoder, predictor, decoder, vocab, cmvn, config=None)`** —
  three `Engine`s; also `ParaformerAsr.from_files(encoder, predictor, decoder,
  tokens, cmvn, config=None)`. `.transcribe(pcm)`,
  `.transcribe_features(feats)`, `.features(pcm)`, `.max_seconds`,
  `.max_frames`, `.feature_dim`, `.max_tokens`, `.vocab_size`. The stages are
  matched by tensor shape, and a token list whose size disagrees with the
  decoder is refused.

### Voice activity detection (Silero VAD)

Finds where speech starts and stops in a 16 kHz stream and hands each utterance
to the recogniser whole. Silero VAD v6 runs on the NPU, one call per 32 ms
chunk; `VadSegmenter` turns its probabilities into utterances.

```python
vad = rcdl.SileroVad("models/silero_vad_16k_fp16_rk3588.rknn")
seg = rcdl.VadSegmenter(vad)                 # VadConfig(): 0.5, 250 ms on, 300 ms off
for block in mic_blocks():                   # float32 or int16, any length
    for s in seg.feed(block):                # utterances that closed in this block
        print(s.start / 16000, asr.transcribe(s.pcm).text)
for s in seg.flush(): ...                    # end of stream

segs = seg.segments(recording)               # a whole recording at once
p = vad.probabilities(recording)             # one probability per 512 samples
```

The `VadConfig` defaults were chosen on noisy sessions (AISHELL-1 utterances
with MUSAN noise at 10 and 0 dB SNR) and on noise alone: no false segments on
pure noise, and the end of speech declared a median 0.36 s after the speaker
stops.

- **`SileroVad(engine_or_path)`** — `.probability(chunk)` (512 samples →
  float), `.probabilities(pcm)` (whole recording from a reset), `.reset()`,
  `.chunk` (512), `.sample_rate` (16000). Stateful: the LSTM state and the
  previous chunk's last 64 samples carry over, so one object reads one stream,
  in order.
- **`VadConfig`** — `threshold` (0.5), `neg_threshold` (−1 = same as
  threshold; lower it for hysteresis), `min_speech_ms` (250), `min_silence_ms`
  (300), `speech_pad_ms` (30), `max_speech_s` (20 — the recogniser's window is
  24 s).
- **`VadSegmenter(vad, config=None)`** — `.feed(pcm)`, `.flush()`,
  `.segments(pcm)`, `.reset()`, `.in_speech`, `.last_probability`. A segment
  opens after `min_speech_ms` at or above `threshold` and closes after
  `min_silence_ms` below `neg_threshold`; the end of speech is therefore
  declared about `min_silence_ms` after the speaker stops.
- **`VadSegment`** — `start`, `end` (samples since the last reset, padding
  included), `pcm`.

The model's STFT runs on the CPU and the NPU takes the magnitude spectrum.
Inside the graph, squaring the real and imaginary parts puts the power at a
range of ~5000, where a quantized build loses every quiet frequency bin and
the probability sags in the middle of a sentence.

### Keyword spotting (wake word)

Listens continuously for a wake word, then the VAD and recogniser take over.
The model is sherpa-onnx's open-vocabulary zipformer transducer (zh-en, 3M
parameters): a wake word is a line of tokens, not a trained model. The encoder
runs on the NPU, one 160 ms chunk per call; the decoder, joiner and keyword
search run on the CPU and follow sherpa-onnx's KeywordSpotter step for step.

```python
kws = rcdl.KeywordSpotter("models/kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn",
                          "models/kws_zipformer_zh_en_3m_decoder_joiner.npy",
                          "models/kws_zipformer_zh_en_3m_tokens.txt",
                          "n ǐ h ǎo x iǎo ch ē @你好小车\n"
                          "x iǎo ch ē x iǎo ch ē @小车小车\n")
for block in mic_blocks():                   # float32 or int16, any length
    for d in kws.feed(block):
        print(d.keyword, d.start, d.end)     # seconds since reset()
```

A keyword line is the model's tokens — pinyin initials and toned finals for
Chinese, ARPAbet phones for English — then optional `:boost` and
`#threshold` for that line, then `@phrase`. sherpa-onnx's `text2token` tool
(`pip install sherpa-onnx`) writes these lines from plain text.

- **`KeywordSpotter(encoder, decoder_joiner, tokens, keywords=None,
  config=None)`** — `keywords` is the text of the lines or a path to a file.
  `.feed(pcm)`, `.flush()` (end of stream: a wake word in the last ~0.3 s
  is only seen after it), `.set_keywords(text)`, `.load_keywords(path)`, `.keywords`,
  `.reset()`, `.encode(pcm)` (encoder output of a whole recording, for tests),
  `.token_id(token)`. Streaming: one object reads one stream, in order.
- **`KwsConfig`** — `keywords_score` (1.0, the boost per matched token),
  `keywords_threshold` (0.25, the mean per-token probability a detection
  needs), `num_trailing_blanks` (1), `max_active_paths` (4): sherpa-onnx's
  defaults. Raise the threshold for fewer false wake-ups, lower it for more
  recall.
- **`KwsDetection`** — `keyword`, `index` (its line), `start`, `end`,
  `tokens`.

**Run the encoder on the open runtime when other work shares the board.** On
librknnrt (the `.rknn`), this model's output changes from run to run while
other processes stream through memory, even with identical inputs. On RK3588
with librknnrt 2.3.2, another process copying 64 MB buffers made 18 of 20 runs
differ. The lowest per-frame cosine against the float model on a test clip
fell from 0.997 to 0.960. A large language model generating on the same board
is exactly that kind of load, and so are several engines of this model at once.
With nothing else running, on random inputs, runs that differed out of 2400:

| Engines of this model at once | librknnrt (`.rknn`) | open runtime (`.rnpu`) |
|---|---|---|
| 1 | 2 | 0 |
| 3 | 93 | 0 |
| 4 | 467 | 0 |

The open runtime (`RCDL_OPEN_NPU=1` with the `.rnpu` beside the `.rknn`, see
[Which model file](OPEN_NPU.md#which-model-file)) also gave the same output in all of 4800 runs
under memory load.

*What it does to the wake word.* In a small test (900 clips heard: two
synthesised phrases, clean and with noise, and ordinary speech; under memory
load, or four spotters at once) librknnrt's encoder output differed in 866, and
the same keywords were reported in all of them; 4 times the reported times moved.
Phrases close to the threshold were not tested.

*Other models on librknnrt.* Always the same output: the other 46 `.rknn` builds
in the registry under memory load, 20 runs each; and with four engines at once,
2400 runs each, ResNet-18, YOLO11n, ArcFace R50, Silero VAD and the three parts of
Paraformer (`t100`). This is about the RK3588; for the
RK3576 see [Which model file](OPEN_NPU.md#which-model-file).

### Voice commands (closed set)

A robot taking spoken commands needs to know *which* command was said, not a
perfect transcript. `CommandMatcher` compares recogniser text with a fixed list
in toneless pinyin, which absorbs homophones (打开灯 → 大开灯, 出发 → 处罚) and
a stray trailing particle (前进 → 前进了), and rejects speech that is not a
command. Pure CPU, a few µs per call.

```python
m = rcdl.CommandMatcher(["前进", "后退", "左转", "右转", "打开灯", "关灯"])
r = m.match(asr.transcribe(pcm).text)    # e.g. "大开灯"
if r:                                    # r.index >= 0
    print(r.index, r.command, r.distance)   # 4 打开灯 0.0
```

- **`to_pinyin(text) -> list[str]`** — one toneless syllable per CJK character
  (most common reading, ü as `v`); an ASCII letter run is one lower-cased token;
  a digit run is read as a Chinese number (`"90"` → `jiu shi`); full-width
  letters/digits fold to ASCII; everything else is dropped.
- **`CommandMatcher(commands, max_distance=0.5)`** — distance is the
  syllable-level edit distance divided by the command's syllable count; ties go
  to the closer length, then the earlier command. Latin words are only ever
  compared with Latin words ("you" is not 右). `.match(text) -> CommandMatch`,
  `.distances(text) -> list[float]`, `.commands`, `.max_distance`, `len()`.
- **`CommandMatch`** — `index` (-1 = rejected), `nearest` (closest command even
  when rejected; -1 for text with no pinyin), `distance`, `command`; truthy when
  accepted. Several phrasings of one intent are several entries.

### Speech synthesis back end (Vocos)

Mel spectrogram in, waveform out: Vocos on the NPU, the inverse STFT on the CPU.
It is the second half of a non-autoregressive TTS — pair it with an acoustic
model that emits 80-bin log-mels at 16 kHz / hop 256, such as Matcha-TTS zh-en.

```python
voc = rcdl.VocosVocoder("models/vocos_16k_t256_fp16_rk3588.rknn")
pcm = voc.synthesize(mel)        # (80, frames) float32 log-mel -> float32 PCM, 16 kHz

# the inverse STFT on its own (no model needed):
ist = rcdl.Istft()               # n_fft 1024, hop 256, centred, periodic Hann
wav = ist.compute(real, imag)    # (frames, 513) each
wav = ist.compute_polar(mag, cos, sin)   # (513, frames) each — Vocos's layout
```

The build takes 256 frames (4.1 s); longer mels are cut into chunks that
overlap by 32 frames and the seams are exact.

- **`IstftConfig`** — `n_fft` (power of two), `hop_length`, `center`.
- **`Istft(config=IstftConfig())`** — `.compute(real, imag)`,
  `.compute_polar(mag, cos, sin)`, `.num_samples(frames)` (`(frames - 1) * hop`
  centred), `.bins`. Matches `torch.istft` with a periodic Hann window; DC and
  Nyquist imaginary parts are ignored.
- **`VocosConfig`** — `stft`, `context` (overlap per side, ≥ 27 for exact
  seams), `pad_value` (log-mel for frames past either end, −16),
  `max_magnitude` (100), `sample_rate`.
- **`VocosVocoder(engine_or_path, config=None)`** — `.synthesize(mel)` takes
  `(num_mels, frames)` or `(1, num_mels, frames)`; `.num_mels`,
  `.chunk_frames`, `.body_frames`, `.sample_rate`. The model must output
  `log_mag` and `phase` (bound by name): `exp`/`cos`/`sin` are done on the CPU,
  because a quantising compiler's `cos`/`sin` ruin the phase.

### Speech synthesis (Matcha-TTS + Vocos)

Chinese text in, 16 kHz speech out, every network on the NPU. Non-autoregressive:
each sentence is one encoder pass, one decoder pass (three flow-matching steps
compiled into it) and one or two vocoder chunks.

```python
tts = rcdl.TextToSpeech.from_files(
    "models/matcha_zh_en_enc_l128_fp16_rk3588.rknn",
    "models/matcha_zh_en_dec_t512_fp16_rk3588.rknn",
    "models/matcha_zh_en_embedding.npy",
    "models/vocos_16k_t256_fp16_rk3588.rknn",
    "models/matcha_zh_en_tokens.txt",
    "models/matcha_zh_en_lexicon.txt")
r = tts.synthesize("好的，马上出发。")      # r.pcm float32, r.sample_rate 16000

# or stage by stage:
fe = rcdl.MatchaFrontend("models/matcha_zh_en_tokens.txt", "models/matcha_zh_en_lexicon.txt")
for ids in fe.encode(text):                  # one id list per sentence
    m = acoustic.synthesize(ids)             # MatchaAcoustic -> m.mel (80, frames)
    pcm = vocoder.synthesize(m.mel)
```

- **`MatchaFrontend(tokens, lexicon, config=MatchaFrontendConfig())`** —
  `.encode(text) -> list[list[int]]`, `.sentences(text)`,
  `MatchaFrontend.read_numbers(text)`, `.vocab_size`, `.lexicon_size`.
  Reproduces sherpa-onnx's lexicon front end for this model id for id
  (punctuation folding, sentence split/merge, longest-match lexicon lookup, the
  closing punctuation token). Digits are read out first (`90` → 九十, `12.6` →
  十二点六, `35%` → 百分之三十五, `2026年` → 二零二六年). Latin words are dropped —
  the lexicon has no English.
- **`MatchaFrontendConfig`** — `min_words` (5), `max_words` (20).
- **`MatchaConfig`** — `noise_scale` (1.0; 0 makes the output deterministic),
  `length_scale` (> 1 is slower), `seed`.
- **`MatchaAcoustic(encoder, decoder, embedding, config=None)`** —
  `.synthesize(ids) -> MatchaResult` (`mel` `(80, frames)`, `frames`,
  `durations`, `truncated`), `.seed(n)`, `.max_tokens` (128), `.max_frames`
  (512 = 8.2 s), `.num_mels`, `.vocab_size`. Longer input is truncated and
  flagged. The token embedding is looked up on the CPU from the `.npy`.
- **`TextToSpeech(frontend, acoustic, vocoder, tts_config=None)`** /
  **`.from_files(..., config=None, tts_config=None)`** — `.synthesize(text) ->
  TtsResult` (`pcm`, `sample_rate`, `sentences`, `truncated`). Sentences are
  synthesised separately and concatenated, then every pause of 0.2 s or more
  keeps `TextToSpeechConfig.silence_scale` of its length (0.2, sherpa-onnx's
  default; 1 keeps the model's pauses, which run long at punctuation).
- **`scale_silence(pcm, sample_rate, scale, min_pause_s=0.2, level=0.01)`** —
  that pause shortening on its own (`|x| <= level` counts as silence); matches
  sherpa-onnx sample for sample.

### Speech synthesis (Kokoro, 24 kHz)

Mandarin or English text in, 24 kHz speech out, in any of Kokoro-82M v1.1-zh's voices
(open NPU backend, fp16). One pass per sentence: no sampling loop and no
separate vocoder; the CPU rounds the durations, makes the harmonic source
from the predicted pitch and runs the inverse STFT.

```python
tts = rcdl.KokoroTts.from_files(
    "models/kokoro_text_l128_fp16.rnpu",
    ["models/kokoro_f0n_t256_fp16.rnpu", "models/kokoro_f0n_t512_fp16.rnpu"],
    ["models/kokoro_dec_t256_fp16.rnpu", "models/kokoro_dec_t512_fp16.rnpu"],
    "models/kokoro_source.npy", "models/kokoro_tokens.json",
    "models/kokoro_lexicon_zh.txt", "models/kokoro_voice_zf_001.npy",
    lexicon_en="models/kokoro_lexicon_en.txt")   # optional: English
r = tts.synthesize("今天天气很好，我们去公园散步吧。")   # r.pcm float32, r.sample_rate 24000
tts.set_voice("models/kokoro_voice_zm_010.npy")
tts.set_voice("models/kokoro_voice_af_maple.npy")
r = tts.synthesize("The weather is lovely today. Let's meet at 3 pm.")

# or stage by stage:
fe = rcdl.KokoroFrontend("models/kokoro_lexicon_zh.txt")
ps = fe.phonemes("我们下午三点见面。")      # misaki's symbols: 我3ㄇㄣ5/ㄒ压4ㄨ3/ㄙㄢ1ㄉ言3/ㄐ言4ㄇ言4.
r = tts.speak(ps)                           # one chunk -> KokoroResult
```

- **`KokoroFrontend(lexicon, lexicon_en="")`** — `.phonemes(text)`,
  `.english(text)`, `.chunks(text, max_symbols)` (sentences first, then
  commas, then words), `.lexicon_size`. misaki's ZHG2P (version 1.1) as
  Kokoro was trained on: digits read out, punctuation folded, the text cut
  into words over jieba's dictionary (its most probable route; jieba's HMM
  for words it lacks is not reproduced), each word's pinyin from the
  lexicon, then misaki's (PaddleSpeech's) merges, tone sandhi (不, 一,
  neutral and third tones) and erhua. With `lexicon_en`, text without
  Chinese is read as English and Latin words within Mandarin too, as
  misaki's English G2P reads them (American; its spaCy tagger replaced by a
  table of neighbouring words; a word in no dictionary read as its known
  parts, else spelled); without it, Latin words are dropped.
- **`KokoroAcoustic(text, f0n, decoder, source, tokens)`** — `f0n` and
  `decoder` one build each or a list, a pair per number of frames;
  `.synthesize(phonemes, voice, config=None) -> KokoroResult` (`pcm`,
  `sample_rate` 24000, `durations` per token, `truncated`), `.max_tokens`
  (128, two of them the boundary tokens), `.max_frames` (512 = 12.8 s).
  `KokoroAcoustic.load_voice(path)` reads a voice table (`[510, 256]`: row
  n - 1 for n phonemes).
- **`KokoroConfig`** — `speed` (1.0; > 1 faster), `seed` (1; 0 turns the
  harmonic source's noise off: deterministic, quieter consonants).
- **`KokoroTts(frontend, acoustic, tokens, voice)`** / **`.from_files(text,
  f0n, decoder, source, tokens, lexicon, voice, lexicon_en="")`** — `.synthesize(text,
  config=None) -> KokoroTtsResult` (`pcm`, `sample_rate`, `chunks`,
  `truncated`), `.speak(phonemes)`, `.set_voice(path)`. A chunk that would
  pass the frames of the longest build is read in two halves, cut at a word.
- **`kokoro_frames(dur, speed)`**, **`kokoro_harmonic_source(f0, w, b,
  seed)`**, **`kokoro_stft(x)`**, **`kokoro_istft(x, frames)`** — the CPU's
  steps on their own (numpy-tested against the model's torch code).

---

## Errors

A model, a device or a vendor library that fails raises `rcdl.Error`, a
`RuntimeError`. `e.code` is the error code of the layer below (`RKNN_ERR_*`,
`MPP_ERR_*`, RGA's `IM_STATUS`, or a negative `errno` of the open NPU backend)
and -1 for RCDL's own checks. A wrong argument is a `ValueError` or a
`TypeError`. Test the type and the code, not the text.

The text carries the vendor's message and, for the preprocessing layer, a
description of both buffers:

```
RCDL: RGA letterbox failed: Unsupported function: src unsupport width stride 810,
bgr888 width stride should be 16 aligned! (IM_STATUS -1)
  src 810x1080 BGR888 ws=810 hs=1080 fd=-1
  dst 640x640 RGB888 ws=640 hs=640 fd=31
```

That is deliberate: the failures in this stack are almost always a buffer whose
shape the hardware will not take, so the message names the rule and both shapes.

---

See `docs/CPP_API.md` for the C++ surface, `docs/RGA.md` for the preprocessing
constraints and `docs/MODELS.md` for what each model expects.

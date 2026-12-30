"""Board tests for AsyncVideoDetectionPipeline — compressed video in, detections out.

These need the board: MPP decodes the stream, RGA letterboxes it and the NPU
runs the model. They skip cleanly without the module, without the codec
bindings, or without the detection model.

    PYTHONPATH=build:python pytest -s tests/test_video_pipeline_py.py

WHY THE STREAM IS SYNTHESISED HERE instead of read from disk. A detection test
needs a clip with things in it, and the sample elementary streams staged for the
codec tests contain no COCO object at all — every frame of them decodes to zero
detections, which cannot tell a working pipeline from a broken one. So the test
encodes its own stream, on the same VPU, from the image whose contents the rest
of the suite already pins: `bus.jpg`, one bus and four people, panned a few
pixels per frame. The right answer is then knowable frame by frame.

The binding surface these tests assume
--------------------------------------
    engine.video_detector(codec="h264", **detector_kwargs) -> AsyncVideoDetectionPipeline
        .submit(data: bytes, timeout_ms=20) -> bool   # False = back-pressure OR finished
        .next() -> [Detection] | None                 # blocks; decode order
        .try_next() -> [Detection] | None             # never blocks
        .finish() -> None
        .finished -> bool          .pts_us -> int      .frame_index -> int
        .width .height .frames_decoded -> int          .workers -> int
        .letterbox -> (scale, pad_x, pad_y)            .head -> str
        .profile -> (decode_ms, preproc_ms, infer_ms, postproc_ms, frames)
"""

import mmap
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

import board_models as bm

FRAMES = 16          # frames encoded into the test stream
PAN_STEP = 8         # pixels the scene moves per frame
CHUNK = 64 * 1024    # feed granularity; any size is legal (MPP splits the stream)


@pytest.fixture(scope="module")
def rcdl():
    return pytest.importorskip("rcdl", reason="rcdl module not importable (build on the board)")


def need(mod, *names):
    for n in names:
        if not hasattr(mod, n):
            pytest.skip(f"{n} is not in this build")
    if not mod.mpp_available():
        pytest.skip("this build has no MPP (VPU codecs)")


def bgr_to_nv12(img):
    """BGR HxWx3 -> NV12 (H*3/2)xW, the encoder's native input.

    Via OpenCV's I420 conversion and then an interleave, rather than a hand-
    rolled colour matrix: the point of the test is the pipeline, so the pixels
    should come from a conversion someone else already got right.
    """
    import cv2
    h, w = img.shape[:2]
    i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h]
    u = i420[h:h + h // 4].reshape(h // 2, w // 2)
    v = i420[h + h // 4:].reshape(h // 2, w // 2)
    nv12 = np.empty((h * 3 // 2, w), np.uint8)
    nv12[:h] = y
    uv = nv12[h:].reshape(h // 2, w)
    uv[:, 0::2] = u   # NV12 is U,V interleaved (NV21 is the other order)
    uv[:, 1::2] = v
    return nv12


def panning_frames(img, frames=FRAMES, step=PAN_STEP):
    """`img` on a 16-aligned canvas, moving `step` px left per frame.

    The canvas is padded rather than resized so the pixels the detector sees are
    the pixels the rest of the suite pins, and both dimensions are multiples of
    16 because that is what the encoder's stride wants.
    """
    import cv2
    h, w = img.shape[:2]
    cw, ch = (w + 15) // 16 * 16, (h + 15) // 16 * 16
    canvas = cv2.copyMakeBorder(img, 0, ch - h, 0, cw - w, cv2.BORDER_REPLICATE)
    for i in range(frames):
        m = np.float32([[1, 0, -i * step], [0, 1, 0]])
        yield cv2.warpAffine(canvas, m, (cw, ch), borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def stream(rcdl):
    """A real H.264 elementary stream of the panning bus scene, encoded on the VPU."""
    need(rcdl, "VideoEncoder")
    img = bm.load_bgr("bus.jpg")
    frames = list(panning_frames(img))
    h, w = frames[0].shape[:2]
    # A high bitrate on purpose: this stream is a test fixture, and compression
    # artefacts would show up as detection differences that have nothing to do
    # with the pipeline under test.
    enc = rcdl.VideoEncoder(width=w, height=h, codec="h264", format="nv12", fps=30,
                            bitrate_kbps=20000, gop=FRAMES)
    packets = []
    for i, f in enumerate(frames):
        nv12 = bgr_to_nv12(f)
        assert enc.feed(nv12, w, h, "nv12", i * 33333, 200), "the encoder refused a frame"
        while (p := enc.receive(0)) is not None:
            packets.append(p)
    while (p := enc.flush()) is not None:
        packets.append(p)
    data = b"".join(packets)
    if not data:
        pytest.skip("the VPU encoder produced no packets")
    return data, w, h


def sync_reference(rcdl, engine, data, max_frames=FRAMES):
    """The same stream through the synchronous path: decode a frame, detect, release.

    This is the oracle. It shares no code with the async pipeline beyond the
    decoder and the detector themselves, so agreeing with it means the threading,
    the frame hand-off and the reordering are all right.
    """
    dec = rcdl.VideoDecoder(codec="h264")
    pipe = engine.detector()
    out, fed = [], 0
    while len(out) < max_frames:
        frame = dec.receive(5)
        if frame is None and fed >= len(data):
            frame = dec.flush()
        if frame is None:
            if fed >= len(data):
                break
            n = min(CHUNK, len(data) - fed)
            if dec.feed(data[fed:fed + n], 0, 20):
                fed += n
            continue
        out.append(pipe.process_frame(frame))
        frame.release()
    return out


def async_run(pipe, data, max_frames=FRAMES):
    """The documented driver loop: push bytes, pull results, never block on both."""
    out = []
    fed = 0
    while fed < len(data) and len(out) < max_frames:
        n = min(CHUNK, len(data) - fed)
        if pipe.submit(data[fed:fed + n]):
            fed += n
        elif pipe.finished:
            break
        # Draining is what makes room for the next chunk — see the class docs.
        while len(out) < max_frames and (d := pipe.try_next()) is not None:
            out.append(d)
    pipe.finish()
    while len(out) < max_frames and (d := pipe.next()) is not None:
        out.append(d)
    return out


def same_detection(a, b, eps=1e-3):
    return (a.class_id == b.class_id and abs(a.score - b.score) <= eps
            and abs(a.x1 - b.x1) <= eps and abs(a.y1 - b.y1) <= eps
            and abs(a.x2 - b.x2) <= eps and abs(a.y2 - b.y2) <= eps)


@pytest.mark.parametrize("models", ["yolov8n_rk3588.rknn", "yolov8n_rk3588.rnpu"])
@pytest.mark.parametrize("prepared, workers, letterbox_threads",
                         [(-1, 3, 1), (0, 3, 1), (2, 3, 1), (1, 1, 1), (-1, 0, 0), (-1, 3, 2), (2, 3, 4), (0, 1, 2)])
def test_async_video_matches_the_synchronous_path_frame_by_frame(rcdl, stream, models, prepared, workers,
                                                                letterbox_threads):
    """Every frame, every box: the overlapped pipeline must decode to the same thing.

    Three stages run concurrently on different frames and three NPU contexts
    take turns, so the ways this can go wrong are all silent ones: a frame
    letterboxed into the buffer another frame is inferring on, results returned
    out of order, a recycled buffer read after it went back to the decoder. Each
    of those still yields plausible boxes. Only a frame-by-frame comparison
    against the synchronous path catches them.
    """
    need(rcdl, "AsyncVideoDetectionPipeline", "VideoDecoder")
    model = bm.require_model(models)
    data, w, h = stream

    engine = rcdl.Engine(model)
    expected = sync_reference(rcdl, engine, data)
    assert len(expected) >= FRAMES - 2, f"the reference only decoded {len(expected)} frames"

    pipe = engine.video_detector(codec="h264", prepared=prepared, workers=workers,
                                 letterbox_threads=letterbox_threads)
    got = async_run(pipe, data, max_frames=len(expected))

    assert len(got) == len(expected), (
        f"async returned {len(got)} frames, the synchronous path {len(expected)}")
    assert pipe.width == w and pipe.height == h
    for i, (a, e) in enumerate(zip(got, expected)):
        assert len(a) == len(e), (
            f"frame {i}: {len(a)} detections async vs {len(e)} sync — "
            f"async {[(d.class_id, round(d.score, 3)) for d in a]}, "
            f"sync {[(d.class_id, round(d.score, 3)) for d in e]}")
        for j, (da, de) in enumerate(zip(a, e)):
            assert same_detection(da, de), (
                f"frame {i} detection {j}: async {da} vs sync {de}")


def one_input_only(rcdl, engine):
    """An .rknn on the RK3576 has one input buffer (Engine::swapInput). By chip and runtime, not by the file's name."""
    return rcdl.npu_core_count() == 2 and engine.sdk_version() != "rcdl open npu"


@pytest.mark.parametrize("models", ["yolov8n_rk3588.rknn", "yolov8n_rk3588.rnpu"])
def test_a_second_input_buffer_is_read_and_the_first_one_kept(rcdl, models):
    """swap_input(): what was written before a swap is still there after two, and each run reads its own."""
    model = bm.require_model(models)
    e, ref = (rcdl.Engine(model)._e for _ in range(2))  # (without the copying of the Python class)
    size = e.input_packed_bytes(0)
    a, b = (np.random.default_rng(k).integers(0, 256, size, np.uint8) for k in (1, 2))

    def outputs(engine):
        engine.infer()
        return [engine.output_float(i).copy() for i in range(engine.num_outputs)]
    want = []
    for x in (a, b):
        ref.set_input(0, x)
        want.append(outputs(ref))
    assert any((p != q).any() for p, q in zip(*want))
    e.set_input(0, a)
    fds = [e.input_fd(0)]
    if one_input_only(rcdl, e):  # refused, and nothing has changed: the picture, the buffer, the next ones
        for turn in (0, 1, 0, 1):
            assert e.swap_input(0) is False and e.input_fd(0) == fds[0]
            assert all((p == q).all() for p, q in zip(outputs(e), want[turn])), turn
            e.set_input(0, (b, a)[turn])
        return
    assert e.swap_input(0)
    fds.append(e.input_fd(0))
    e.set_input(0, b)
    for turn in (1, 0, 1, 0):
        assert e.input_fd(0) == fds[turn]
        assert all((p == q).all() for p, q in zip(outputs(e), want[turn])), turn
        assert e.swap_input(0)
    assert fds[0] != fds[1]


@pytest.mark.parametrize("models", ["yolov8n_rk3588.rknn", "yolov8n_rk3588.rnpu"])
def test_the_next_picture_written_during_a_run(rcdl, models):
    """The pattern in the documentation of swap_input(): every run gives its own picture's result."""
    model = bm.require_model(models)
    engine, ref = rcdl.Engine(model), rcdl.Engine(model)
    size = ref._e.input_packed_bytes(0)
    pictures = [np.random.default_rng(k).integers(0, 256, size, np.uint8) for k in range(3)]

    def outputs(e):
        return [e.output_raw(i) for i in range(e.num_outputs)]
    want = []
    for x in pictures:
        ref._e.set_input(0, x)
        ref.run()
        want.append(outputs(ref))
    fd = [engine.input_fd(0)]
    if one_input_only(rcdl, engine):  # the pattern stops at the first swap; one picture after the other works
        assert engine.swap_input(0) is False and engine.input_fd(0) == fd[0]
        for n in range(60):
            engine._e.set_input(0, pictures[n % 3])
            engine.run()
            assert outputs(engine) == want[n % 3], n
        return
    assert engine.swap_input(0)
    fd.append(engine.input_fd(0))
    maps = [mmap.mmap(f, size) for f in fd]  # (the CPU in the place of other hardware)
    used = 1
    maps[used][:] = pictures[0].tobytes()
    for n in range(60):
        run = threading.Thread(target=engine.run)
        run.start()
        for _ in range(4):  # all the time the run takes, and at last the right one
            maps[1 - used][:] = pictures[(n + 2) % 3].tobytes()
        maps[1 - used][:] = pictures[(n + 1) % 3].tobytes()
        run.join()
        assert outputs(engine) == want[n % 3], n
        assert engine.swap_input(0)
        used = 1 - used


def test_async_video_finds_the_bus_scene_in_every_frame(rcdl, stream):
    """The scene is known: one bus and four people, in every frame of the pan.

    Agreeing with the synchronous path proves the plumbing, not that the
    plumbing carries a picture. This is the assertion that the frames arriving
    at the NPU are the frames that were encoded — a pipeline feeding it stale or
    garbage buffers would agree with nothing.
    """
    need(rcdl, "AsyncVideoDetectionPipeline")
    model = bm.require_model("yolov8n_rk3588.rknn")
    data, _, _ = stream

    engine = rcdl.Engine(model)
    pipe = engine.video_detector(codec="h264", conf_thresh=0.35)
    frames = async_run(pipe, data)
    assert len(frames) >= FRAMES - 2, f"only {len(frames)} frames came out"

    # Measured over the 16-frame pan at conf 0.35: the bus is found in every
    # frame at 0.82-0.91, four people in the first three frames and three from
    # there on — the fourth is at the right edge and the pan carries it out. So
    # "one bus and at least two people, every frame" is the floor that is
    # actually true, and the full four-person scene is pinned on frame 0, where
    # it matches what the rest of the suite asserts about `bus.jpg`.
    for i, dets in enumerate(frames):
        classes = [d.class_id for d in dets]
        assert classes.count(5) == 1, f"frame {i}: expected exactly one bus, got {classes}"
        assert classes.count(0) >= 2, f"frame {i}: expected >= 2 people, got {classes}"
        bus = max(d.score for d in dets if d.class_id == 5)
        assert bus > 0.7, f"frame {i}: the bus scored only {bus:.2f}"
    first = [d.class_id for d in frames[0]]
    assert first.count(0) == 4 and first.count(5) == 1, (
        f"frame 0 is the unpanned scene and should be 1 bus + 4 people, got {first}")


def test_results_carry_the_decoder_timestamps_in_order(rcdl, stream):
    """pts and frame index travel beside the detections, in decode order.

    The decoded buffer is recycled the moment it has been letterboxed, so these
    two numbers are the only thing tying a result back to its frame — a caller
    muxing boxes into an output stream has nothing else to key on. They are
    carried in a FIFO alongside the detector's own reorder buffer, which is
    exactly the kind of pairing that breaks silently under load.
    """
    need(rcdl, "AsyncVideoDetectionPipeline")
    model = bm.require_model("yolov8n_rk3588.rknn")
    data, _, _ = stream

    engine = rcdl.Engine(model)
    pipe = engine.video_detector(codec="h264")
    seen = []
    fed = 0
    while fed < len(data):
        n = min(CHUNK, len(data) - fed)
        if pipe.submit(data[fed:fed + n]):
            fed += n
        elif pipe.finished:
            break
        while (d := pipe.try_next()) is not None:
            seen.append((pipe.frame_index, pipe.pts_us))
    pipe.finish()
    while pipe.next() is not None:
        seen.append((pipe.frame_index, pipe.pts_us))

    assert len(seen) >= FRAMES - 2
    indices = [i for i, _ in seen]
    assert indices == list(range(len(indices))), f"frame indices out of order: {indices}"
    pts = [p for _, p in seen]
    assert pts == sorted(pts), f"timestamps out of order: {pts}"
    # And note what the pts is NOT: a raw Annex-B elementary stream carries no
    # container timestamps, so however the encoder was stamped, every frame comes
    # back with pts 0 here. The decode index is the key that actually identifies
    # a frame on this input; the pts only becomes meaningful when the bytes come
    # from a demuxer that sets it.
    assert all(p == pts[0] for p in pts), (
        f"a raw elementary stream has no timestamps, but these vary: {pts}")


def test_back_pressure_is_a_return_value_not_a_deadlock(rcdl, stream):
    """A driver that only feeds must be REFUSED, not blocked.

    This is the regression that shaped the API. Every queue in the pipeline is
    bounded and the last one is drained only by the caller, so if submit() waited
    indefinitely for the decoder to accept bytes, a single-threaded driver would
    stall the whole chain against itself: no input taken until frames move, no
    frames until a context frees, no context until results are drained, and the
    only thread that can drain is the one parked in submit(). Feeding without
    ever draining must therefore terminate — with submit() saying no.

    The feed loop deliberately RE-FEEDS the stream rather than stopping at its
    end: one 16-frame clip is swallowed whole without back-pressure ever being
    reached, so a test that fed it once would pass without exercising the thing
    it exists to check. It also runs on a worker thread with a join timeout,
    because the failure being guarded against is a *hang*, and a hang inside the
    test process reports nothing.
    """
    need(rcdl, "AsyncVideoDetectionPipeline")
    import threading
    model = bm.require_model("yolov8n_rk3588.rknn")
    data, _, _ = stream

    engine = rcdl.Engine(model)
    pipe = engine.video_detector(codec="h264")
    outcome = {}

    def feed_without_draining():
        fed = refused = 0
        for i in range(400):  # bounded WORK; the join below bounds the time
            off = (i * CHUNK) % len(data)
            if pipe.submit(data[off:off + CHUNK], 50):
                fed += 1
            else:
                refused = i + 1
                break
        outcome["fed"] = fed
        outcome["refused"] = refused

    driver = threading.Thread(target=feed_without_draining, daemon=True)
    driver.start()
    driver.join(90)
    assert not driver.is_alive(), (
        "submit() has not returned in 90 s of feeding without draining — back-pressure is "
        "blocking again, which is the deadlock this API shape exists to prevent")
    assert outcome["refused"], (
        f"the pipeline accepted {outcome['fed']} chunks without ever pushing back; either it "
        "is buffering without bound or this test is no longer reaching the condition")

    # And the refusal must be recoverable: drain, and it takes bytes again.
    assert pipe.next() is not None, "nothing to drain, so that was not back-pressure"
    while pipe.try_next() is not None:
        pass
    assert pipe.submit(data[:CHUNK], 500), "still refusing after a drain"


def test_the_same_stream_detects_identically_on_every_run(rcdl, stream):
    """Same bytes, same pipeline, twice: not one box may move.

    This is the test that found the letterbox border bug, and it is pinned at
    this layer because that is where it was invisible. Nothing errored, no ioctl
    failed and every box looked reasonable — but the CPU-painted pad band was a
    read-modify-write of cache lines the RGA blit had just written, so the same
    clip gave different boxes on different runs: 7 to 16 of these 16 frames,
    ~1 px and ~0.005 of score. The border is painted by RGA now (docs/RGA.md
    §3.1) and the runs agree exactly.

    A padded source is what exercises it: this stream's 816x1088 frames letterbox
    into 640x640 with an 80 px band on each side. An aspect-matched source has no
    border and never showed the problem.
    """
    need(rcdl, "VideoDecoder")
    model = bm.require_model("yolov8n_rk3588.rknn")
    data, _, _ = stream

    engine = rcdl.Engine(model)
    first = sync_reference(rcdl, engine, data)
    second = sync_reference(rcdl, engine, data)
    assert len(first) == len(second) >= FRAMES - 2
    assert first[0], "the reference found nothing at all — check the model and the stream"
    for i, (a, b) in enumerate(zip(first, second)):
        assert len(a) == len(b), f"frame {i}: {len(a)} detections then {len(b)}"
        for j, (da, db) in enumerate(zip(a, b)):
            assert same_detection(da, db, eps=0.0), (
                f"frame {i} detection {j} moved between two identical runs: {da} vs {db}")


def test_profile_reports_every_stage(rcdl, stream):
    """The per-stage service times are what say which unit bounds the stream."""
    need(rcdl, "AsyncVideoDetectionPipeline")
    model = bm.require_model("yolov8n_rk3588.rknn")
    data, _, _ = stream

    engine = rcdl.Engine(model)
    pipe = engine.video_detector(codec="h264")
    frames = async_run(pipe, data)
    decode_ms, preproc_ms, infer_ms, postproc_ms, counted = pipe.profile
    assert counted == len(frames)
    assert decode_ms > 0 and preproc_ms > 0 and infer_ms > 0 and postproc_ms > 0
    # Nothing here is a performance claim, only that the numbers are of the
    # right kind: a per-frame stage cost above a second means the profile is
    # accumulating something other than one frame's work.
    for name, v in (("decode", decode_ms), ("preproc", preproc_ms), ("infer", infer_ms),
                    ("postproc", postproc_ms)):
        assert v < 1000.0, f"{name} reported {v:.1f} ms/frame"
    assert pipe.workers == (rcdl.npu_core_count() if rcdl.npu_core_count() > 1 else 3)
    assert pipe.head == "yolo-ltrb"


# ---------------------------------------------------------------------------
# When something fails
# ---------------------------------------------------------------------------

BOTH = pytest.mark.parametrize("models", ["yolov8n_rk3588.rknn", "yolov8n_rk3588.rnpu"])

FAIL = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <string.h>
/* The calls [first, last] of a kind, counted from 0 by arm(), fail before they reach the driver.
   Kinds: 1, NPU memory of `size` bytes; 2, a job for the NPU; 3, a job for RGA. */
static int kind_, first_, last_, seen_;
static unsigned long size_;
void arm(int kind, unsigned long size, int first, int last) { seen_ = 0; size_ = size; first_ = first; last_ = last; __sync_synchronize(); kind_ = kind; }
int seen(void) { return seen_; }
int ioctl(int fd, unsigned long req, ...) {
  static int (*real)(int, unsigned long, void*);
  va_list ap; va_start(ap, req); void* arg = va_arg(ap, void*); va_end(ap);
  if (!real) real = (int (*)(int, unsigned long, void*))dlsym(RTLD_NEXT, "ioctl");
  const unsigned type = (req >> 8) & 0xff, nr = req & 0xff;
  unsigned long bytes = 0;
  int kind = 0;
  if (type == 'd' && nr == 0x42) { memcpy(&bytes, (char*)arg + 8, 8); if (bytes == size_) kind = 1; }
  if (type == 'd' && nr == 0x41) kind = 2;
  if (req == 0x5017 || req == 0x5018 || (type == 'r' && (nr == 5 || nr == 6))) kind = 3;
  if (kind && kind == kind_) {
    const int n = __sync_fetch_and_add(&seen_, 1);
    if (n >= first_ && n <= last_) { errno = kind == 1 ? ENOMEM : EIO; return -1; }
  }
  return real(fd, req, arg);
}
"""

HEAD = """
import ctypes, os, sys, time, numpy as np, rcdl
shim = ctypes.CDLL(os.environ["LD_PRELOAD"])
shim.arm.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_int, ctypes.c_int]
ALL = 1 << 30
data, engine = open(sys.argv[1], "rb").read(), rcdl.Engine(sys.argv[2])
def key(dets): return [(d.class_id, d.score, d.x1, d.y1, d.x2, d.y2) for d in dets]
def one_input_only(rcdl, engine): return rcdl.npu_core_count() == 2 and engine.sdk_version() != "rcdl open npu"
def feed(p):
    assert p.submit(data, 5000)
    p.finish()
def results(p):
    feed(p)
    out = {}
    while (d := p.next()) is not None: out[p.frame_index] = key(d)
    return out
"""


def with_failures(tmp_path, stream, models, code):
    """Runs `code` in a process of its own, in which calls of the kernel can be made to fail."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler")
    model = bm.require_model(models)
    (tmp_path / "fail.c").write_text(FAIL)
    subprocess.run([cc, "-shared", "-fPIC", "-o", tmp_path / "fail.so", tmp_path / "fail.c", "-ldl"], check=True)
    (tmp_path / "v.h264").write_bytes(stream[0])
    r = subprocess.run([sys.executable, "-c", HEAD + code, str(tmp_path / "v.h264"), str(model)], capture_output=True,
                       text=True, timeout=90, env=dict(os.environ, LD_PRELOAD=str(tmp_path / "fail.so")))
    assert r.returncode == 0 and "fine" in r.stdout, (r.returncode, r.stdout[-600:], r.stderr[-1500:])


@BOTH
def test_without_memory_for_a_second_input_it_goes_on_with_one(rcdl, stream, models, tmp_path):
    need(rcdl, "AsyncVideoDetectionPipeline")
    with_failures(tmp_path, stream, models, """
size = os.lseek(engine.input_fd(0), 0, 2)
img = np.random.default_rng(1).integers(0, 256, engine.input_shape(0), np.uint8)
before = [o.copy() for o in engine.infer(img)]
shim.arm(1, size, 0, ALL)
for _ in range(2):
    fd = engine.input_fd(0)
    assert engine.swap_input(0) is False and engine.input_fd(0) == fd
if one_input_only(rcdl, engine):   # no second one is asked for, so none can be missing: the pipeline runs with one
    assert shim.seen() == 0
    assert all((a == b).all() for a, b in zip(before, engine.infer(img)))
    shim.arm(1, size, ALL, ALL)   # (its workers have inputs of their own to make)
    want = results(engine.video_detector(codec="h264"))
    assert results(engine.video_detector(codec="h264")) == want and len(want) == 16
    print("fine"); sys.exit()
assert shim.seen() >= 2, "the call that should have failed was not made"
assert all((a == b).all() for a, b in zip(before, engine.infer(img)))
shim.arm(1, size, ALL, ALL)
want = results(engine.video_detector(codec="h264"))   # the last three of these are the second inputs
n = shim.seen()
assert len(want) == 16 and n >= 3
shim.arm(1, size, n - 3, ALL)
p = engine.video_detector(codec="h264")
assert shim.seen() == n
assert results(p) == want
print("fine")
""")


@BOTH
@pytest.mark.parametrize("workers", [1, 3])
def test_a_picture_that_fails_on_the_npu_takes_no_other_with_it(rcdl, stream, models, workers, tmp_path):
    """One error, for that picture; the ones prepared behind it come, each with its own number."""
    need(rcdl, "AsyncVideoDetectionPipeline")
    with_failures(tmp_path, stream, models, f"""
want = results(engine.video_detector(codec="h264", prepared=0))
shim.arm(2, 0, ALL, ALL)
engine.infer(np.zeros(engine.input_shape(0), np.uint8))
jobs = shim.seen()   # of one picture
p = engine.video_detector(codec="h264", workers={workers}, prepared=1)
shim.arm(2, 0, 5 * jobs, 5 * jobs)
feed(p)
got, failed = {{}}, []
while True:
    try:
        d = p.next()
    except Exception as e:
        assert "worker failed" in str(e), e
        failed.append(p.frame_index)
        continue
    if d is None: break
    got[p.frame_index] = key(d)
assert len(failed) == 1, failed
assert sorted(list(got) + failed) == sorted(want), (sorted(got), failed)
assert all(got[i] == want[i] for i in got), [i for i in got if got[i] != want[i]]
print("fine")
""")


@BOTH
@pytest.mark.parametrize("call", ["next", "try_next"])
@pytest.mark.parametrize("workers, which", [(1, "three in a row"), (3, "three in a row"), (1, "the last")])  # (one: its last job is the last picture's)
def test_several_failures_and_one_at_the_end(rcdl, stream, models, workers, call, which, tmp_path):
    need(rcdl, "AsyncVideoDetectionPipeline")
    with_failures(tmp_path, stream, models, f"""
want = results(engine.video_detector(codec="h264", prepared=0))
shim.arm(2, 0, ALL, ALL)
engine.infer(np.zeros(engine.input_shape(0), np.uint8))
jobs = shim.seen()   # of one picture
last = {which == "the last"}
p = engine.video_detector(codec="h264", workers={workers}, prepared=1)
if last: shim.arm(2, 0, (len(want) - 1) * jobs, ALL)
else: shim.arm(2, 0, 5 * jobs, 5 * jobs + 2)   # (a picture ends with its first failed job)
feed(p)
got, failed, end = {{}}, [], time.time() + 30
while time.time() < end:
    try:
        d = p.{call}()
    except Exception as e:
        assert "worker failed" in str(e), e
        failed.append(p.frame_index)
        continue
    if d is not None: got[p.frame_index] = key(d)
    elif {call == "next"} or len(got) + len(failed) >= len(want): break   # (try_next(): None is "not yet" as well)
    else: time.sleep(0.001)
assert p.next() is None
assert failed == [max(want)] if last else len(failed) == 3, failed
assert sorted(list(got) + failed) == sorted(want), (sorted(got), failed)
assert all(got[i] == want[i] for i in got), [i for i in got if got[i] != want[i]]
print("fine")
""")


@BOTH
@pytest.mark.parametrize("workers, threads", [(1, 1), (3, 1), (1, 2), (3, 2), (3, 4)])
def test_an_error_of_the_letterbox_is_raised_and_the_engine_still_works(rcdl, stream, models, workers, threads, tmp_path):
    need(rcdl, "AsyncVideoDetectionPipeline")
    with_failures(tmp_path, stream, models, f"""
want = results(engine.video_detector(codec="h264", prepared=0))
kw = dict(codec="h264", workers={workers}, prepared=1, backend="rga", letterbox_threads={threads})
shim.arm(3, 0, ALL, ALL)
assert results(engine.video_detector(**kw)) == want
jobs = shim.seen()
assert jobs >= 16
shim.arm(3, 0, jobs // 2, ALL)
p = engine.video_detector(**kw)
feed(p)
try:
    while p.next() is not None: pass
    raise SystemExit("no error")
except RuntimeError as e:
    assert "pipeline thread failed" in str(e), e
assert p.finished
del p
shim.arm(0, 0, ALL, ALL)
assert results(engine.video_detector(**kw)) == want
print("fine")
""")


@BOTH
@pytest.mark.parametrize("threads", [1, 3])
def test_it_can_be_destroyed_with_pictures_prepared(rcdl, stream, models, threads, tmp_path):
    need(rcdl, "AsyncVideoDetectionPipeline")
    with_failures(tmp_path, stream, models, f"""
want = results(engine.video_detector(codec="h264", prepared=0))
for i in range(24):
    p = engine.video_detector(codec="h264", workers=(1, 3)[i % 2], prepared=2, reorder_depth=64,
                              letterbox_threads={threads})
    assert p.submit(data * 3, 5000)
    time.sleep(0.02 + 0.006 * i)
    del p
assert results(engine.video_detector(codec="h264")) == want
print("fine")
""")

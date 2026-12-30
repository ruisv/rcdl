"""VideoDecoder: every picture, in display order, however the stream is cut up.

Needs the VPU and the `ffmpeg` program with libx264 / libx265 (and, for hidden pictures, libsvtav1 /
libaom-av1 / libvpx): it makes the streams, and its own decoder says what the pictures must be.
Decoding is exact in all these formats, so the comparison is too.
"""
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

import board_models as bm

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")
if not hasattr(rcdl, "VideoDecoder"):
    pytest.skip("built without MPP", allow_module_level=True)

FFMPEG = shutil.which("ffmpeg")
FFMPEG_IN_RCDL = getattr(rcdl, "media_io_available", lambda: False)()
W, H, FRAMES = 640, 368, 60
LIB = {"h264": "libx264", "h265": "libx265"}
AUD = {"h264": b"\x00\x00\x00\x01\x09", "h265": b"\x00\x00\x00\x01\x46"}

KINDS = {
    "p": ("bframes=0:keyint=20:min-keyint=20",) * 2,
    "b": ("bframes=3:b-pyramid=normal:b-adapt=0:keyint=20:min-keyint=20:scenecut=0",
          "bframes=3:b-pyramid=1:b-adapt=0:keyint=20:min-keyint=20:scenecut=0:open-gop=0"),
    "open-gop": ("bframes=3:b-pyramid=normal:b-adapt=0:keyint=20:min-keyint=20:scenecut=0:open-gop=1",
                 "bframes=3:b-pyramid=1:b-adapt=0:keyint=20:min-keyint=20:scenecut=0:open-gop=1"),
    "16-refs": ("bframes=3:b-pyramid=normal:ref=16:level=51:keyint=250:scenecut=0", None),
}
_made = {}


def run(*args, data=None):
    return subprocess.run([FFMPEG, "-v", "error", *args], input=data, check=True, timeout=180,
                          stdout=subprocess.PIPE).stdout


def encode(codec, kind):
    params = "aud=1:log-level=error:" if codec == "h265" else "aud=1:"
    return ("-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25", "-frames:v", str(FRAMES), "-pix_fmt", "yuv420p",
            "-c:v", LIB[codec], "-preset", "veryfast", f"-{LIB[codec][3:]}-params", params + KINDS[kind][codec == "h265"])


def make(codec, kind):
    """(elementary stream, its pictures in display order as NV12 bytes)"""
    if FFMPEG is None:
        pytest.skip("the ffmpeg program is not on PATH")
    if (codec, kind) not in _made:
        lib = LIB[codec]
        if lib not in run("-hide_banner", "-encoders").decode():
            pytest.skip(f"ffmpeg has no {lib}")
        demux = "h264" if codec == "h264" else "hevc"
        es = run(*encode(codec, kind), "-f", demux, "-")
        raw = run("-f", demux, "-i", "-", "-pix_fmt", "nv12", "-fps_mode", "passthrough", "-f", "rawvideo", "-", data=es)
        size = W * H * 3 // 2
        _made[codec, kind] = es, [raw[i:i + size] for i in range(0, len(raw), size)]
        assert len(_made[codec, kind][1]) == FRAMES
    return _made[codec, kind]


def starts(es, codec):
    """Where each access unit begins."""
    at, out = es.find(AUD[codec]), []
    while at >= 0:
        out.append(at)
        at = es.find(AUD[codec], at + 1)
    assert len(out) == FRAMES
    return out


def pump(dec, chunks):
    """Feeds the chunks, ends the stream and returns all pictures."""
    out = []

    def take(f):
        if f is not None:
            out.append(f.to_numpy().tobytes())
            f.release()
        return f is not None

    for c in chunks:
        until = time.monotonic() + 10
        while not dec.feed(c):
            take(dec.receive(5))
            assert time.monotonic() < until, f"stands still after {len(out)} pictures"
        while take(dec.receive(0)):
            pass
    dec.feed_end_of_stream()
    while take(dec.flush()):
        pass
    return out


def same(got, want):
    where = {p: i for i, p in enumerate(want)}
    assert got == want, f"{len(got)} of {len(want)} pictures, as displayed: {[where.get(p, '?') for p in got]}"


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("kind", ["p", "b", "open-gop"])
@pytest.mark.parametrize("fast_first_frame", [None, False])
def test_pictures_come_in_display_order(codec, kind, fast_first_frame):
    es, want = make(codec, kind)
    chunks = [es[i:i + 4096] for i in range(0, len(es), 4096)]
    same(pump(rcdl.VideoDecoder(codec=codec, fast_first_frame=fast_first_frame), chunks), want)


def test_immediate_out_gives_decoding_order():
    es, want = make("h264", "b")
    got = pump(rcdl.VideoDecoder(codec="h264", immediate_out=True), [es])
    assert got != want and sorted(got) == sorted(want)


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("cut", range(0, 8))
def test_a_chunk_may_end_anywhere_in_a_start_code(codec, cut):
    """Every chunk ends `cut` bytes into an access unit: inside its start code or just behind it."""
    es, want = make(codec, "p")
    at = [0] + [s + cut for s in starts(es, codec)[1:]] + [len(es)]
    same(pump(rcdl.VideoDecoder(codec=codec), [es[a:b] for a, b in zip(at, at[1:])]), want)


def test_single_bytes():
    es, want = make("h265", "p")
    end = starts(es, "h265")[3]
    head = [es[i:i + 1] for i in range(end)]
    same(pump(rcdl.VideoDecoder(codec="h265"), head + [es[end:]]), want)


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("split_parse", [True, False])
def test_whole_access_units_are_not_held_back(codec, split_parse):
    """Picture by picture. Split off, a picture comes without anything behind it; with the
    parser at work, as soon as the next access unit has shown where it ends."""
    es, want = make(codec, "p")
    at = starts(es, codec) + [len(es)]
    dec = rcdl.VideoDecoder(codec=codec, split_parse=split_parse)
    out = []
    for i, (a, b) in enumerate(zip(at, at[1:])):
        assert dec.feed(es[a:b], timeout_ms=1000)
        due = i if split_parse else i + 1
        until = time.monotonic() + 2
        while len(out) < due and time.monotonic() < until:
            f = dec.receive(20)
            if f is not None:
                out.append(f.to_numpy().tobytes())
                f.release()
        assert len(out) >= due, f"after access unit {i} only {len(out)} pictures"
    same(out + pump(dec, []), want)


@pytest.mark.parametrize("tail", [b"\x00", b"\x00\x00\x00", b"\x00\x00\x01", b"\x00\x00\x00\x01\x02\x01"])
def test_the_last_picture_comes_whatever_follows_it(tail):
    es, want = make("h265", "b")
    same(pump(rcdl.VideoDecoder(codec="h265"), [es + tail]), want)


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_reset_leaves_nothing_behind(codec):
    """Bytes and pictures of the stream before must not get into the one after."""
    es, want = make(codec, "b")
    dec = rcdl.VideoDecoder(codec=codec)
    cut = starts(es, codec)[30] + 5
    assert dec.feed(es[:cut], timeout_ms=1000)
    f = dec.receive(1000)
    assert f is not None
    f.release()
    dec.reset()
    same(pump(dec, [es]), want)


@pytest.mark.parametrize("buffers", [0, 1, 6])
@pytest.mark.parametrize("codec,kind", [("h264", "b"), ("h264", "16-refs"), ("h265", "b"), ("h265", "open-gop")])
def test_a_small_pool_does_not_stand_still(codec, kind, buffers):
    """The stream needs more buffers than there are: 16 reference pictures, or pictures waiting to be shown."""
    es, want = make(codec, kind)
    dec = rcdl.VideoDecoder(codec=codec, buffer_count=buffers, extra_buffers=1, fast_first_frame=False)
    same(pump(dec, [es[i:i + 4096] for i in range(0, len(es), 4096)]), want)


def ivf_packets(ivf):
    at, out = 32, []
    while at < len(ivf):
        size = int.from_bytes(ivf[at:at + 4], "little")
        out.append(ivf[at + 12:at + 12 + size])
        at += 12 + size
    return out


def hidden_in(packet):
    """How many pictures of an AV1 packet, which shows one, are decoded and not shown at once."""
    at, n = 0, -1
    while at < len(packet):  # OBU_FRAME_HEADER and OBU_FRAME
        kind, at = packet[at] >> 3 & 15, at + 1 + (packet[at] >> 2 & 1)
        size = shift = 0
        while True:
            size |= (packet[at] & 127) << shift
            shift, at = shift + 7, at + 1
            if not packet[at - 1] & 128:
                break
        n, at = n + (kind in (3, 6)), at + size
    return n


# (Hidden pictures of VP8 and VP9 take two passes, which not every ffmpeg can do.)
STREAMS = {
    "av1-svt": ("av1", "libsvtav1", "-preset", "10", "-crf", "40"),
    "av1-aom": ("av1", "libaom-av1", "-cpu-used", "8", "-crf", "40", "-b:v", "0", "-lag-in-frames", "25"),
    "vp9": ("vp9", "libvpx-vp9", "-cpu-used", "5", "-crf", "40", "-b:v", "0", "-lag-in-frames", "25"),
    "vp8": ("vp8", "libvpx", "-cpu-used", "5", "-b:v", "600k", "-lag-in-frames", "25"),
}


def make_ivf(name):
    """(codec, IVF file, its pictures)"""
    if FFMPEG is None:
        pytest.skip("the ffmpeg program is not on PATH")
    codec, lib, *options = STREAMS[name]
    if codec == "vp8" and b"rk3576" in open("/proc/device-tree/compatible", "rb").read():
        pytest.skip("the RK3576 has no VP8 decoder")
    if name not in _made:
        if lib not in run("-hide_banner", "-encoders").decode():
            pytest.skip(f"ffmpeg has no {lib}")
        ivf = run("-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25", "-frames:v", str(FRAMES), "-pix_fmt", "yuv420p",
                  "-c:v", lib, *options, "-f", "ivf", "-")
        raw = run("-f", "ivf", "-i", "-", "-pix_fmt", "nv12", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
                  data=ivf)
        size = W * H * 3 // 2
        _made[name] = codec, ivf, [raw[i:i + size] for i in range(0, len(raw), size)]
        assert len(_made[name][2]) == FRAMES
        assert codec != "av1" or sum(map(hidden_in, ivf_packets(ivf))) > 0
    return _made[name]


@pytest.mark.parametrize("name", STREAMS)
@pytest.mark.parametrize("extra", [1, 4])
def test_many_references_and_hidden_pictures(name, extra):
    """AV1 and VP9 keep up to eight reference pictures, AV1 often some that are shown much later."""
    codec, ivf, want = make_ivf(name)
    same(pump(rcdl.VideoDecoder(codec=codec, extra_buffers=extra), ivf_packets(ivf)), want)


@pytest.mark.parametrize("name", STREAMS)
def test_a_file_with_hidden_pictures(tmp_path, name):
    if not getattr(rcdl, "media_io_available", lambda: False)():
        pytest.skip("built without FFmpeg (libavformat)")
    _, ivf, want = make_ivf(name)
    (tmp_path / "v.ivf").write_bytes(ivf)
    same([f.to_numpy().tobytes() for f in rcdl.MediaReader(str(tmp_path / "v.ivf"))], want)


@pytest.mark.parametrize("name", ["h264", "av1-svt"])
@pytest.mark.parametrize("fed", range(4, 13))
def test_the_end_waits_for_a_buffer(name, fed):
    """The decoder may be short of a buffer just as the stream ends: flush() must not call that the end."""
    if name == "h264":
        es, want = make("h264", "16-refs")
        at = starts(es, "h264")
        dec = rcdl.VideoDecoder(codec="h264", buffer_count=4, extra_buffers=1, immediate_out=True)
        assert len(pump(dec, [es[:at[fed]]])) == fed
    else:
        codec, ivf, want = make_ivf(name)
        packets = ivf_packets(ivf)[:fed]
        same(pump(rcdl.VideoDecoder(codec=codec, buffer_count=4, extra_buffers=1), packets), want[:fed])


def test_no_memory_for_another_buffer_is_an_error():
    """The pool has to grow and cannot: a clear error, not a wait without end."""
    es, _ = make("h264", "16-refs")
    code = """if 1:
        import os, resource, sys, time, rcdl
        dec = rcdl.VideoDecoder(codec="h264", buffer_count=4, extra_buffers=1, fast_first_frame=False)
        es = sys.stdin.buffer.read()
        until, used = time.monotonic() + 20, 0
        try:
            for i in range(0, len(es), 4096):
                while not dec.feed(es[i:i + 4096]):
                    f = dec.receive(5)
                    if f is not None:
                        f.release()
                    if dec.width and not used:   # the first buffers are there: from now on no new file descriptor
                        used = max(map(int, os.listdir("/proc/self/fd")))
                        resource.setrlimit(resource.RLIMIT_NOFILE, (used, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
                    assert time.monotonic() < until, "stands still"
            while dec.flush() is not None:
                pass
        except RuntimeError as e:
            print(e)
    """
    p = subprocess.run([sys.executable, "-c", code], input=es, capture_output=True, timeout=60)
    assert b"frame buffers" in p.stdout, (p.stdout[-300:], p.stderr[-300:])


def pictures_of_file(path, codec):
    """What FFmpeg's own software decoder makes of this very file, in display order as NV12 bytes."""
    raw = run("-c:v", "h264" if codec == "h264" else "hevc", "-i", path, "-pix_fmt", "nv12", "-fps_mode", "passthrough",
              "-f", "rawvideo", "-")
    size = W * H * 3 // 2
    return [raw[i:i + size] for i in range(0, len(raw), size)]


def same_or_keep(got, want, path):
    """same(), but a failure leaves the file and both sets of pictures behind (in RCDL_TEST_KEEP)."""
    if got != want:
        root = os.environ.get("RCDL_TEST_KEEP") or os.path.join(tempfile.gettempdir(), "rcdl-failed-tests")
        os.makedirs(root, exist_ok=True)
        kept = tempfile.mkdtemp(prefix="order-", dir=root)
        shutil.copy(path, kept)
        for name, pictures in ("got.nv12", got), ("want.nv12", want):
            with open(os.path.join(kept, name), "wb") as f:
                f.writelines(pictures)
        wrong = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
        print(f"kept in {kept}; pictures that differ: {wrong}")
    same(got, want)


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_a_file_keeps_order_and_times(tmp_path, codec):
    """The reference is made from the file itself: a second encoding need not be the same video."""
    if not getattr(rcdl, "media_io_available", lambda: False)():
        pytest.skip("built without FFmpeg (libavformat)")
    make(codec, "open-gop")  # (skips without ffmpeg or the encoder)
    box = str(tmp_path / "v.mkv")
    run("-y", *encode(codec, "open-gop"), box)
    want = pictures_of_file(box, codec)
    assert len(want) == FRAMES and len(set(want)) == FRAMES
    got, pts = [], []
    for f in rcdl.MediaReader(box):
        got.append(f.to_numpy().tobytes())
        pts.append(f.pts_us)
    same_or_keep(got, want, box)
    assert pts == sorted(pts) and len(set(pts)) == len(pts)


def frame_buffers(frame):
    """The inodes of all dma-bufs of this process that are as big as the frame's."""
    size, found = os.lseek(frame.fd, 0, os.SEEK_END), set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            if "dmabuf" in os.readlink(f"/proc/self/fd/{fd}") and os.lseek(int(fd), 0, os.SEEK_END) == size:
                found.add(os.fstat(int(fd)).st_ino)
        except OSError:
            pass
    return found


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("kind", ["p", "b"])
@pytest.mark.parametrize("hold", [0, 4])
def test_ordinary_streams_keep_their_buffers(codec, kind, hold):
    """Fed as fast as the decoder takes it, with as many frames held as were asked for. The pool
    starts with one more than those: enough without B-pictures. With them some wait for their turn or are
    kept for reference, and the pool grows by as many as that takes, and no further."""
    es, want = make(codec, kind)
    dec = rcdl.VideoDecoder(codec=codec, extra_buffers=4)
    held, first, n = [], None, 0

    def take(f):
        nonlocal first, n
        if f is None:
            return False
        first, n = first or frame_buffers(f), n + 1
        held.append(f)
        while len(held) > hold:
            held.pop(0).release()
        return True

    for _ in range(5):
        for i in range(0, len(es), 4096):
            while not dec.feed(es[i:i + 4096]):
                take(dec.receive(5))
    dec.feed_end_of_stream()
    while True:
        f = dec.flush()
        if f is None:
            break
        last = frame_buffers(f)
        take(f)
    more = len(last) - len(first)  # (a number: a failed test would keep its frames, and the next one count them)
    held.clear()
    assert n == 5 * len(want) and more <= (6 + hold if kind == "b" else 0)


@pytest.mark.parametrize("codec,kind", [("h264", "b"), ("h265", "b"), ("h264", "16-refs")])
def test_the_end_comes_out_whatever_the_caller_holds(codec, kind):
    """More frames held than extra_buffers says: at the end of the stream that must not cost a picture."""
    es, want = make(codec, kind)
    dec = rcdl.VideoDecoder(codec=codec, extra_buffers=1, fast_first_frame=False)
    held, got = [], []
    until = time.monotonic() + 20
    for i in range(0, len(es), 4096):
        while not dec.feed(es[i:i + 4096]):
            assert time.monotonic() < until, "stands still"
            f = dec.receive(5)
            if f is not None:
                got.append(f.to_numpy().tobytes())
                f.release()
    dec.feed_end_of_stream()
    while (f := dec.flush()) is not None:
        got.append(f.to_numpy().tobytes())
        held.append(f)  # from here on every one is kept
    assert dec.end_of_stream
    same(got, want)


def test_the_size_may_change_and_change_back():
    """Two streams of different sizes in turn, each with 16 reference pictures: the buffers of each are its own."""
    es, want = make("h264", "16-refs")
    args = [a.replace(f"{W}x{H}", "320x192") for a in encode("h264", "16-refs")]
    small = run(*args, "-f", "h264", "-")
    raw = run("-f", "h264", "-i", "-", "-pix_fmt", "nv12", "-fps_mode", "passthrough", "-f", "rawvideo", "-", data=small)
    size = 320 * 192 * 3 // 2
    little = [raw[i:i + size] for i in range(0, len(raw), size)]
    dec = rcdl.VideoDecoder(codec="h264", buffer_count=4, extra_buffers=1, fast_first_frame=False)
    same(pump(dec, [es, small, es, small]), want + little + want + little)


def test_an_interlaced_stream_may_get_smaller():
    """Interlaced H.264 goes through the deinterlacer, which holds pictures back. At a change of the
    size, and above all to a smaller one, those must still come: a patched MPP once dropped one at every
    change to a smaller size, when the buffers are the caller's, as here. (It then gives one picture more than
    at the end of the stream; so the parts are compared with each other, too.)"""
    if FFMPEG is None or "libx264" not in run("-hide_banner", "-encoders").decode():
        pytest.skip("needs the ffmpeg program with libx264")

    def part(w, h, frames):
        return run("-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=25", "-frames:v", str(frames), "-pix_fmt", "yuv420p",
                   "-c:v", "libx264", "-preset", "fast", "-bf", "0", "-flags", "+ilme+ildct", "-x264-params", "tff=1",
                   "-f", "h264", "-")

    def sizes(chunks):
        return [len(p) for p in pump(rcdl.VideoDecoder(codec="h264"), chunks)]

    parts = [part(1280, 720, 5), part(640, 368, 4), part(320, 256, 5), part(1280, 720, 3), part(320, 256, 4)]
    alone = [sizes([p]) for p in parts]
    assert all(alone)
    together = [(size, len(list(same_size))) for size, same_size in itertools.groupby(sizes(parts * 3))]
    assert [size for size, _ in together] == [a[0] for a in alone * 3]
    more = [n - len(a) for (_, n), a in zip(together, alone * 3)]
    assert more[-1] == 0 and min(more) >= 0 and len(set(more[:-1])) == 1, f"pictures more than alone: {more}"


def test_a_full_pool_is_no_error_while_pictures_come():
    """As many buffers as there can be, all in use, and a caller who is slow: that is no stand-still."""
    es, want = make("h264", "16-refs")
    dec = rcdl.VideoDecoder(codec="h264", buffer_count=30, extra_buffers=4)
    held, n = [], 0
    for i in range(0, len(es), 4096):
        while not dec.feed(es[i:i + 4096]):
            f = dec.receive(5)
            if f is not None:
                held, n = held[-3:] + [f], n + 1
                if n % 20 == 10:
                    time.sleep(2.5)
    while dec.flush() is not None:
        n += 1
    assert n == len(want)


def test_a_caller_that_keeps_every_picture_is_told_in_the_end():
    """All buffers there can be, every one with the caller: an error, and only after 5 s without a job of the VPU."""
    if FFMPEG is None or "libx264" not in run("-hide_banner", "-encoders").decode():
        pytest.skip("needs the ffmpeg program with libx264")
    es = run("-f", "lavfi", "-i", "testsrc2=s=320x192:r=25", "-frames:v", "90", "-pix_fmt", "yuv420p", "-c:v", "libx264",
             "-x264-params", "bframes=0", "-f", "h264", "-")
    dec, held = rcdl.VideoDecoder(codec="h264", extra_buffers=1), []
    dec.feed(es)
    with pytest.raises(RuntimeError, match="takes all 64 frame buffers"):
        while True:
            began = time.monotonic()
            frame = dec.flush()
            assert frame is not None, f"ended after {len(held)} pictures"
            held.append(frame)
    assert 4.9 < time.monotonic() - began < 7 and len(held) > 40


def damaged(es, codec, at):
    """The stream with the data of access unit `at` overwritten from its middle on."""
    b = starts(es, codec) + [len(es)]
    mid = (b[at] + b[at + 1]) // 2
    return es[:mid] + bytes(0x55 ^ (i * 37 & 0x7F) | 1 for i in range(b[at + 1] - mid)) + es[b[at + 1]:]


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_pictures_without_their_reference_are_counted(codec):
    es, want = make(codec, "p")
    b = starts(es, codec)
    dec = rcdl.VideoDecoder(codec=codec)
    assert pump(dec, [es]) == want and dec.frames_dropped == 0
    dec.reset()
    same(pump(dec, [es[:b[25]] + es[b[26]:]]), want[:25] + want[40:])  # 25 is lost, 40 is the next key picture
    assert dec.frames_dropped == 14 and dec.frames_decoded == FRAMES + 45
    dec.reset()
    assert dec.frames_dropped == 14
    assert pump(dec, [es]) == want and dec.frames_dropped == 14


def test_a_damaged_picture_is_counted():
    # (H.264: in H.265 the hardware notices few of them)
    es, want = make("h264", "p")
    dec = rcdl.VideoDecoder(codec="h264")
    got = pump(dec, [damaged(es, "h264", 25)])
    assert dec.frames_dropped > 0 and len(got) + dec.frames_dropped == FRAMES


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("first", [0, 15])
def test_an_intact_stream_drops_nothing(codec, first):
    """Also one that is joined at a later key picture of open groups, with pictures that need earlier ones."""
    es, want = make(codec, "open-gop")
    begin = starts(es, codec) + [len(es)]
    key = [i for i in range(FRAMES) if is_key(es[begin[i]:begin[i + 1]], codec)]
    at = min(k for k in key if k >= first)
    dec = rcdl.VideoDecoder(codec=codec)
    got = pump(dec, [es[begin[at]:]])
    assert dec.frames_dropped == 0, (key, at, len(got), dec.frames_dropped)
    assert set(got) <= set(want)


def is_key(au, codec):
    kinds = [au[m + 3] for m in range(len(au) - 4) if au[m:m + 3] == b"\0\0\1"]
    return any(k & 31 == 7 for k in kinds) if codec == "h264" else any(16 <= k >> 1 & 63 <= 21 for k in kinds)


def test_a_reader_counts_damaged_pictures(tmp_path):
    if not FFMPEG_IN_RCDL:
        pytest.skip("built without FFmpeg")
    es, want = make("h264", "p")
    name = tmp_path / "damaged.h264"
    b = starts(es, "h264")
    name.write_bytes(es[:b[25]] + es[b[26]:])
    reader = rcdl.MediaReader(str(name))
    n = sum(1 for _ in reader)
    assert (n, reader.frames, reader.dropped) == (45, 45, 14)
    assert reader.read() is None and reader.dropped == 14  # (readable after the end)


@pytest.mark.parametrize("codec", ["h264", "h265", "vp8", "vp9", "av1"])
def test_a_format_the_chip_lacks_is_named(codec):
    chip = open("/proc/device-tree/compatible", "rb").read()
    if codec == "vp8" and b"rk3576" in chip:
        with pytest.raises(RuntimeError, match="RK3576's VPU does not decode VP8"):
            rcdl.VideoDecoder(codec=codec, software_fallback=False)
    elif b"rk3576" in chip or b"rk3588" in chip:
        rcdl.VideoDecoder(codec=codec)
    else:
        pytest.skip("neither an RK3588 nor an RK3576")


def av1_encoder():
    out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "libaom-av1" not in out:
        pytest.skip("this ffmpeg has no libaom")


@pytest.mark.parametrize("pix_fmt, name", [("gray", "monochrome"), ("gray10le", "monochrome"), ("yuv444p", "4:4:4"),
                                           ("yuv422p", "4:2:2"), ("yuv422p10le", "4:2:2"), ("yuv420p12le", "12 bit"),
                                           ("yuv420p", ""), ("yuv420p10le", "")])
def test_an_av1_format_that_mpp_refuses_is_named(tmp_path, pix_fmt, name):
    """MPP gives no picture and no error for these. (The decoder names what it finds in the sequence header.)"""
    av1_encoder()
    obu, mkv = str(tmp_path / "v.obu"), str(tmp_path / "v.mkv")
    run("-y", "-f", "lavfi", "-i", "testsrc2=s=640x368:r=30", "-frames:v", "3", "-pix_fmt", pix_fmt, "-strict", "-2",
        "-c:v", "libaom-av1", "-cpu-used", "8", mkv)
    run("-y", "-i", mkv, "-c", "copy", obu)
    es = open(obu, "rb").read()
    if name:
        with pytest.raises(RuntimeError, match=f"stream is .*{name}.* cannot be decoded on the RK"):
            rcdl.VideoDecoder(codec="av1", software_fallback=False).feed(es)
        if FFMPEG_IN_RCDL:
            with pytest.raises(RuntimeError, match=f"stream is .*{name}"):
                list(rcdl.MediaReader(mkv, software_fallback=False))
    else:
        assert rcdl.VideoDecoder(codec="av1").feed(es)
        assert not FFMPEG_IN_RCDL or len(list(rcdl.MediaReader(mkv))) == 3


@pytest.mark.parametrize("pix_fmt, name", [("yuv422p", "4:2:2, 8 bit"), ("yuv444p", "4:4:4, 8 bit"), ("yuv440p", "4:4:0, 8 bit"),
                                           ("gbrp", "4:4:4, 8 bit"), ("yuv422p10le", "4:2:2, 10 bit"),
                                           ("yuv420p12le", "4:2:0, 12 bit"), ("yuv420p", ""), ("yuv420p10le", "")])
def test_a_vp9_format_the_vpu_lacks_is_named(pix_fmt, name):
    if FFMPEG is None or "libvpx-vp9" not in run("-hide_banner", "-encoders").decode():
        pytest.skip("no ffmpeg program with libvpx-vp9")
    packets = ivf_packets(run("-f", "lavfi", "-i", "testsrc2=s=640x368:r=30", "-frames:v", "3", "-pix_fmt", pix_fmt,
                              "-strict", "-2", "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-f", "ivf", "-"))
    dec = rcdl.VideoDecoder(codec="vp9")
    if name:
        with pytest.raises(RuntimeError, match=f"VP9 stream is {name}, which cannot be decoded on the RK"):
            dec.feed(packets[0])
    else:
        assert dec.feed(packets[0])


def ends(codec, data):
    dec, n = rcdl.VideoDecoder(codec=codec), 0
    if data:
        while not dec.feed(data):
            n += dec.receive(5) is not None
    dec.feed_end_of_stream()
    until = time.monotonic() + 10
    while not dec.end_of_stream:
        assert time.monotonic() < until, "the end never comes"
        n += dec.flush() is not None
    return n


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_a_stream_without_one_picture_is_an_error(codec, tmp_path):
    es, _ = make(codec, "p")
    # The first picture's data, all of it overwritten behind the slice header's first bytes; nothing else.
    units = [i for i in range(len(es) - 4) if es[i:i + 3] == b"\0\0\1"] + [len(es)]
    key = next(k for k, i in enumerate(units) if (es[i + 3] & 31 == 5 if codec == "h264" else 16 <= es[i + 3] >> 1 & 63 <= 21))
    slices = es[units[key]:units[key] + 5]
    with pytest.raises(RuntimeError, match=f"{codec.upper()} stream ended and not one picture"):
        ends(codec, slices + b"\xff" * 200)  # (and no parameter sets)
    assert ends(codec, es[:units[key + 1]]) == 1
    # The same for a caller that takes None for the end, and after a reset() behind a good stream.
    dec = rcdl.VideoDecoder(codec=codec)
    for good in (False, True):
        if good:
            dec.reset()
            assert len(pump(dec, [es])) > 10
            dec.reset()
        assert dec.feed(slices + b"\xff" * 200)
        with pytest.raises(RuntimeError, match="ended and not one picture"):
            while dec.flush() is not None:
                pass


@pytest.mark.parametrize("codec", ["h264", "h265", "vp9", "av1"])
def test_an_end_with_nothing_to_give_is_none(codec):
    """No input at all; and an end before the first key picture, as when a live stream is left early."""
    assert ends(codec, b"") == 0
    assert ends(codec, b"\x55" * 300) == 0
    if codec in ("h264", "h265"):
        es, _ = make(codec, "p")
        units = [i for i in range(len(es) - 4) if es[i:i + 3] == b"\0\0\1"]
        later = next(i for i in units[8:] if (es[i + 3] & 31 == 1 if codec == "h264" else es[i + 3] >> 1 & 63 <= 9))
        sets = next(i for i in units if i > later and (es[i + 3] & 31 == 7 if codec == "h264" else es[i + 3] >> 1 & 63 == 32))
        assert ends(codec, es[later:sets]) == 0


HOLDS = """
import sys, time, rcdl
dec, es, held = rcdl.VideoDecoder(codec="h264"), open(sys.argv[1], "rb").read(), []
until, at = time.monotonic() + 4, 0
while time.monotonic() < until and at < len(es):
    at += 4096 if dec.feed(es[at:at + 4096]) else 0
    f = dec.receive(5)
    if f is not None:
        held.append(f)
print("HELD", len(held))
"""


def test_a_caller_that_holds_too_many_is_told(tmp_path):
    es, _ = make("h264", "p")
    (tmp_path / "v.h264").write_bytes(es * 3)
    r = subprocess.run([sys.executable, "-c", HOLDS, str(tmp_path / "v.h264")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "HELD 5" in r.stdout, r.stdout + r.stderr
    assert r.stderr.count("5 frames are held and extra_buffers is 4") == 1, r.stderr


TWO_THREADS = """
import random, sys, threading, time, rcdl
es, codec, rounds = open(sys.argv[1], "rb").read(), sys.argv[2], int(sys.argv[3])
rnd, out, waits, errors, longest = random.Random(1), 0, 0, [], 0

def feed(dec, stop, at, size):
    global waits
    try:
        while not stop.is_set():
            if dec.feed(es[at:at + size], timeout_ms=20):
                at = at + size if at + size < len(es) else 0
            else:
                waits += 1
    except Exception as e:
        errors.append(e)

for i in range(rounds):
    dec, stop, held = rcdl.VideoDecoder(codec=codec), threading.Event(), []
    t = threading.Thread(target=feed, args=(dec, stop, 0, rnd.choice((700, 4096, 65536))))
    t.start()
    for part in range(3):
        for _ in range(rnd.randrange(1, 30)):
            f = dec.receive(5)
            if f is not None:
                out += 1
                held = (held + [f])[-rnd.randrange(1, 5):]
        if part < 2:
            t0 = time.monotonic()
            dec.reset()  # (while the other thread feeds, or waits in feed())
            longest = max(longest, time.monotonic() - t0)
    if i % 2:
        del dec          # the thread that feeds has the last hold of it now
    stop.set()
    t.join(5)
    assert not t.is_alive(), "feed() never came back"
    dec = f = None
assert not errors, errors[0]
print("ROUNDS", rounds, "PICTURES", out, "WAITS", waits, "RESET", longest)
"""


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_two_threads_with_reset_and_an_early_end(codec, tmp_path):
    """One thread feeds and one receives, a stream with B-pictures; then the decoder still works as ever."""
    es, want = make(codec, "b")
    (tmp_path / "v").write_bytes(es)
    r = subprocess.run([sys.executable, "-c", TWO_THREADS, str(tmp_path / "v"), codec, "200"], capture_output=True, text=True,
                       timeout=150)
    assert r.returncode == 0 and "ROUNDS 200" in r.stdout, r.stdout + r.stderr[-3000:]
    pictures, waits = int(r.stdout.split()[3]), int(r.stdout.split()[5])
    assert pictures > 1000 and waits > 50, r.stdout  # (or it has not tried what it is for)
    assert float(r.stdout.split()[7]) < 1, r.stdout  # (2 ms; seconds when the thread that feeds does not let it in)
    same(pump(rcdl.VideoDecoder(codec=codec), [es]), want)


HELD_BY_FEED = """
import random, sys, threading, time, rcdl
es, codec, rounds = open(sys.argv[1], "rb").read(), sys.argv[2], int(sys.argv[3])
mark = b"\\0\\0\\0\\1" + {"h264": b"\\x09", "h265": b"\\x46"}[codec]
at = [i for i in range(len(es)) if es.startswith(mark, i)] + [len(es)]
units = [es[a:b] for a, b in zip(at, at[1:])]
assert len(units) > 20
rnd, dec, log, out, resets, stop = random.Random(2), rcdl.VideoDecoder(codec=codec), [], [], [], threading.Event()

def feed():
    n = 0
    while not stop.is_set():
        t = time.monotonic()
        ok = dec.feed(units[n % len(units)], pts_us=n * 1000, timeout_ms=20)
        log.append((n, ok, t, time.monotonic()))
        n += 1  # (a refused one is not given again)

def take(ms):
    f = dec.receive(ms)
    if f is not None:
        out.append((f.pts_us // 1000, len(resets)))
    return f is not None

t = threading.Thread(target=feed)
t.start()
for i in range(rounds):
    for _ in range(rnd.randrange(1, 12)):
        take(5)
    if i % 3 == 0:
        time.sleep(0.03)  # (the input is full, and feed() waits for room)
    a = time.monotonic()
    dec.reset()
    resets.append((a, time.monotonic()))
time.sleep(0.05)
stop.set()
t.join(10)
assert not t.is_alive()
dec.feed_end_of_stream()
while take(1000):
    pass
fed = {n: (ok, a, b) for n, ok, a, b in log}
held = taken = 0
for n, (ok, a, b) in fed.items():
    held += any(a < c < b for c, d in resets)
    taken += ok and any(a < c < b for c, d in resets)
for n, after in out:
    ok, a, b = fed[n]  # (called shortly before reset(), feed() may begin behind it)
    assert ok, f"picture {n} was refused and came out"
    assert after == 0 or a > resets[after - 1][0] - 0.003, f"picture {n} was held when reset {after} began, and came out behind it"
numbers = [n for n, _ in out]
assert len(set(numbers)) == len(numbers), "a picture came twice"
last = [n for n, (ok, a, b) in fed.items() if ok and a > resets[-1][1]]
assert set(last) <= set(numbers), f"lost behind the last reset: {sorted(set(last) - set(numbers))[:9]} of {len(last)}"
print("HELD", held, "TAKEN", taken, "OUT", len(out), "LAST", len(last))
"""


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_what_feed_holds_during_a_reset_is_of_the_old_stream(codec, tmp_path):
    """Key pictures only, each with its own time: none that feed() held when reset() began comes out behind it, none
    comes twice, and all that is fed after it does come."""
    if FFMPEG is None:
        pytest.skip("no ffmpeg program")
    name, more = {"h264": ("libx264", ["-x264-params", "keyint=1:aud=1"]), "h265": ("libx265", ["-x265-params", "keyint=1:aud=1:log-level=error"])}[codec]
    es = run("-f", "lavfi", "-i", "testsrc2=s=640x368:r=25", "-frames:v", "40", "-pix_fmt", "yuv420p", "-c:v", name, "-preset", "ultrafast",
             *more, "-f", {"h264": "h264", "h265": "hevc"}[codec], "-")
    (tmp_path / "v").write_bytes(es)
    r = subprocess.run([sys.executable, "-c", HELD_BY_FEED, str(tmp_path / "v"), codec, "150"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "HELD" in r.stdout, r.stdout + r.stderr[-3000:]
    assert int(r.stdout.split()[1]) > 30, r.stdout  # (or it has not tried what it is for)


def test_a_stream_that_changes_its_size_often_keeps_no_old_buffers():
    """The buffers of a former size are let go when nobody holds a frame in one of them."""
    if FFMPEG is None or "libvpx-vp9" not in run("-hide_banner", "-encoders").decode():
        pytest.skip("no ffmpeg program with libvpx-vp9")

    def one(w, h):
        ivf = run("-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=30", "-frames:v", "3", "-pix_fmt", "yuv420p",
                  "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-f", "ivf", "-")
        return ivf_packets(ivf)

    def buffers():
        n = 0
        for fd in os.listdir("/proc/self/fd"):
            try:
                n += "dmabuf" in os.readlink("/proc/self/fd/" + fd)
            except OSError:
                pass
        return n

    sizes = [(320, 256), (192, 128), (640, 368)]
    streams = [one(*s) for s in sizes]
    dec, before, seen, most, held = rcdl.VideoDecoder(codec="vp9"), buffers(), [], 0, []

    def take(f):
        if f is not None:
            seen.append((f.width, f.height))
            if not held:
                held.extend((f, f.to_numpy().copy()))
        return f is not None

    for i in range(60):
        for p in streams[i % 3]:
            until = time.monotonic() + 5
            while not dec.feed(p):
                take(dec.receive(5))
                assert time.monotonic() < until, f"stands still after {len(seen)} pictures"
            while take(dec.receive(0)):
                pass
        most = max(most, buffers() - before)
    dec.feed_end_of_stream()
    while take(dec.flush()):
        pass
    assert seen == [sizes[i % 3] for i in range(60) for _ in range(3)]
    assert np.array_equal(held[0].to_numpy(), held[1])  # (its buffer is still its own)
    assert most < 200, most  # (they were kept for good, about ten more with every change)


SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
/* RCDL_TEST_SLOW=vpu:MS, every wait for a job of the VPU late, as when another program's jobs hang in the
   unit; job<N>:MS, only the N-th of them; heap:MS, every frame buffer slow to get; noend, MPP does not report the end of a stream; nomark, not
   but for the mark that its last pictures bear; iep, the deinterlacer fails every time;
   none:N, no frame buffer is ever free and the fifth job takes nine seconds; there is memory for N of them. */
static const char* want(const char* what) {
  const char* v = getenv("RCDL_TEST_SLOW");
  return v && !strncmp(v, what, strlen(what)) ? v + strlen(what) : NULL;
}
int ioctl(int fd, unsigned long req, ...) {
  static int (*real)(int, unsigned long, void*);
  va_list ap; va_start(ap, req); void* arg = va_arg(ap, void*); va_end(ap);
  if (!real) real = (int (*)(int, unsigned long, void*))dlsym(RTLD_NEXT, "ioctl");
  const char kind = (req >> 8) & 0xff;
  static int waits;
  const int waiting = kind == 'v' && arg && (*(unsigned*)arg & ~0xffu) == 0x300; /* MPP_CMD_POLL_* */
  const char* job = want("job");
  const char* ms = waiting ? (job ? (++waits == atoi(job) ? strchr(job, ':') + 1 : NULL) : want("vpu:")) : kind == 'H' && (req & 0xff) == 0 ? want("heap:") : NULL;
  if (ms) usleep(atoi(ms) * 1000);
  static int iep = -1; /* the deinterlacer's file: the one that asks for client type 28 */
  struct { unsigned cmd, flag, size, offset; unsigned long long data; }* r = arg;
  if (kind == 'v' && r && r->cmd == 0x100 && *(unsigned*)(size_t)r->data == 28) iep = fd;
  else if (kind == 'v' && fd == iep && want("iep")) return -1;
  static int jobs, made;
  if (want("none:") && waiting && ++jobs == 5) sleep(9);
  if (want("none:") && kind == 'H' && (req & 0xff) == 0 && ++made > atoi(want("none:"))) { errno = ENOMEM; return -1; }
  return real(fd, req, arg);
}
unsigned mpp_frame_get_eos(void* frame) {
  static unsigned (*real)(void*);
  if (!real) real = (unsigned (*)(void*))dlsym(dlopen("librockchip_mpp.so.1", RTLD_NOW | RTLD_NOLOAD), "mpp_frame_get_eos");
  static void* (*buffer)(void*);
  if (!buffer) buffer = (void* (*)(void*))dlsym(dlopen("librockchip_mpp.so.1", RTLD_NOW | RTLD_NOLOAD), "mpp_frame_get_buffer");
  return want("noend") || (want("nomark") && !buffer(frame)) ? 0 : real(frame);
}
int mpp_buffer_group_unused(void* group) {
  static int (*real)(void*);
  if (!real) real = (int (*)(void*))dlsym(dlopen("librockchip_mpp.so.1", RTLD_NOW | RTLD_NOLOAD), "mpp_buffer_group_unused");
  return want("none:") ? 0 : real(group);
}
"""


def shimmed(tmp_path, slow, code, bframes=0, frames=6, codec="h264"):
    """What `code` printed on stdout and stderr, with RCDL_TEST_SLOW=slow. `aus`: the stream's access units."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None or FFMPEG is None:
        pytest.skip("needs a C compiler and the ffmpeg program")
    (tmp_path / "slow.c").write_text(SHIM)
    subprocess.run([cc, "-shared", "-fPIC", "-o", tmp_path / "slow.so", tmp_path / "slow.c", "-ldl"], check=True)
    params = f"bframes={bframes}:" + ("sliced-threads=0:aud=1" if codec == "h264" else "aud=1:log-level=error")
    es = run("-f", "lavfi", "-i", "testsrc2=s=320x192:r=25", "-frames:v", str(frames), "-pix_fmt", "yuv420p", "-c:v",
             LIB[codec], f"-{LIB[codec][3:]}-params", params, "-f", "h264" if codec == "h264" else "hevc", "-")
    name = tmp_path / f"v.{codec}"
    name.write_bytes(es)
    head = ("import os, sys, time, rcdl\nes = open(sys.argv[1], 'rb').read(); "
            f"A = {AUD[codec]}\n"
            "aus = [A + a for a in es.split(A)[1:]]\ndef slow(): os.environ['RCDL_TEST_SLOW'] = sys.argv[2]\n")
    r = subprocess.run([sys.executable, "-c", head + code, str(name), slow], capture_output=True, text=True,
                       timeout=60, env=dict(os.environ, LD_PRELOAD=f"{tmp_path / 'slow.so'} {os.environ.get('LD_PRELOAD', '')}"))
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout.split(), r.stderr


COUNT = """
n, t = 0, time.monotonic()
while (p := d.flush()) is not None:
    n += 1; p.release()
print(n, time.monotonic() - t, d.end_of_stream)
"""


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("slow", ["vpu:800", "job5:3000", "job9:3000"])
@pytest.mark.parametrize("reader", [False, True])
def test_the_end_waits_as_long_as_the_vpu_works(tmp_path, codec, slow, reader):
    """Of B-pictures several are decoded before one comes out: silence, but no end. Nor is one long stall,
    also when a reader has fed everything and only the last pictures are missing."""
    if reader and not FFMPEG_IN_RCDL:
        pytest.skip("needs a build with FFmpeg")
    code = ("slow(); print(sum(1 for _ in rcdl.MediaReader(sys.argv[1])))" if reader else
            f"d = rcdl.VideoDecoder(codec='{codec}'); slow(); d.feed(es)" + COUNT)
    out, err = shimmed(tmp_path, slow, code, bframes="5:b-adapt=0", frames=10, codec=codec)
    assert out[0] == "10" and "taken for ended" not in err, (out, err[-600:])


@pytest.mark.parametrize("slow, length", [("job2:4000", 6), ("job9:3000", 20)])
def test_a_stream_joined_without_an_idr_picture_waits_as_long(tmp_path, slow, length):
    """H.264 with open groups, from its second group on: pictures come, though no IDR picture was ever fed.
    The stall comes right after the first of them, when all of a short stream is in, or later."""
    code = """
def types(a):
    return [a[i + 3] & 31 for i in range(len(a) - 3) if a[i:i + 3] == b"\\0\\0\\1"]
first = next(i for i, a in enumerate(aus) if i and 6 in types(a) and 7 in types(a))
assert not any(5 in types(a) for a in aus[first:])
d = rcdl.VideoDecoder(codec="h264"); slow(); d.feed(b"".join(aus[first:][:LENGTH]))
""".replace("LENGTH", str(length)) + COUNT
    kind = "3:b-adapt=0:open-gop=1:keyint=10:min-keyint=10:scenecut=0"
    calm, _ = shimmed(tmp_path, "none", code, kind, 30)
    out, err = shimmed(tmp_path, slow, code, kind, 30)
    assert int(calm[0]) >= length - 5 and out[0] == calm[0] and out[2] == "True" and "taken for ended" not in err, (calm, out, err[-600:])


def test_flush_waits_for_a_busy_vpu(tmp_path):
    """None from flush() is the end, not a pause: the pictures of a VPU that others keep busy were lost."""
    out, err = shimmed(tmp_path, "vpu:400", "d = rcdl.VideoDecoder(codec='h264'); slow(); d.feed(es)" + COUNT)
    assert out[0] == "6" and out[2] == "True" and "did not report" not in err


def test_flush_waits_while_the_buffers_are_made(tmp_path):
    out, _ = shimmed(tmp_path, "heap:120", "d = rcdl.VideoDecoder(codec='h264'); slow(); d.feed(es)" + COUNT)
    assert out[0] == "6" and out[2] == "True"


# Fed by one thread and drained by another. Prints how many frame buffers of the picture's size there are with the
# first picture and with the last.
POOL = """
import threading
d = rcdl.VideoDecoder(codec=CODEC); slow(); sizes = []; done = threading.Event()
def drain():
    while not done.is_set():
        if (f := d.receive(10)) is not None:
            sizes.append(len({os.fstat(int(x)).st_ino for x in os.listdir("/proc/self/fd") if "dmabuf" in link(x)
                              and os.lseek(int(x), 0, 2) == os.lseek(f.fd, 0, 2)})); f.release()
def link(x):
    try: return os.readlink("/proc/self/fd/" + x)
    except OSError: return ""
t = threading.Thread(target=drain); t.start()
for a in aus:
    while not d.feed(a, timeout_ms=20): pass
done.set(); t.join()
print(sizes[0], sizes[-1])
"""


@pytest.mark.parametrize("codec, kind", [("h264", "p"), ("h265", "p"), ("h264", "b"), ("h265", "b"), ("h264", "16-refs"),
                                         ("h264", "interlaced")])
def test_the_pool_grows_for_a_feeder_that_only_waits(tmp_path, codec, kind):
    """As in the detection pipeline, from a VPU that takes 8 ms a picture: every feed() waits, and hardly one
    in vain. With B-pictures the pool once stayed too small. It grows to what the stream says it keeps, one
    to decode into and the four a caller may hold."""
    kinds = {"p": 0, "b": "3:b-adapt=0", "16-refs": "3:b-adapt=0:ref=16:level=51", "interlaced": "0:tff=1"}
    out, err = shimmed(tmp_path, "vpu:8", POOL.replace("CODEC", repr(codec)), kinds[kind], 90, codec)
    first, last = map(int, out)
    assert first <= 6 and last <= 30  # (it starts small, and no intact stream goes further than this)
    more = {"p": (0, 0), "b": (2, 6), "16-refs": (21 - first, 23 - first), "interlaced": (2, 6)}[kind]
    assert more[0] <= last - first <= more[1], (out, err[-600:])
    if kind == "b":
        slow = POOL.replace("CODEC", repr(codec)).replace("slow();", "slow(); d.grow_for_speed(False);")
        assert len(set(shimmed(tmp_path, "vpu:8", slow, kinds[kind], 90, codec)[0])) == 1


@pytest.mark.parametrize("slow, grows", [("none", False), ("vpu:25", True)])
def test_a_pipeline_adds_buffers_only_if_the_decoder_is_the_slower_part(tmp_path, slow, grows):
    """Buffers that let the VPU run ahead of the NPU made the letterbox, and with it everything, about 1 % slower."""
    rk3576 = b"rk3576" in open("/proc/device-tree/compatible", "rb").read()
    code = f"model = {bm.require_model('yolov8n_rk3588.rknn' if rk3576 else 'yolo11n_rk3588.rknn')!r}" + """
d = rcdl.VideoDecoder(codec="h264"); d.feed(es, timeout_ms=1000); f = d.receive(1000); size = os.lseek(f.fd, 0, 2); f.release(); del d, f
def link(x):
    try: return os.readlink("/proc/self/fd/" + x)
    except OSError: return ""
def buffers():
    return len({os.fstat(int(x)).st_ino for x in os.listdir("/proc/self/fd") if "dmabuf" in link(x) and os.lseek(int(x), 0, 2) == size})
p = rcdl.Engine(model).video_detector(codec="h264"); slow(); n = 0; first = None
for a in aus:
    while not p.submit(a): n += p.try_next() is not None
    while p.try_next() is not None: n += 1
    if first is None and n: first = buffers()
p.finish()
while p.next() is not None: n += 1
print("BUFFERS", first, buffers(), n)
"""
    out, err = shimmed(tmp_path, slow, code, "3:b-adapt=0", 160)
    at = out.index("BUFFERS") + 1  # (librga writes there too)
    first, last, n = map(int, out[at:at + 3])
    assert n == 160 and (2 <= last - first <= 6 if grows else last == first), (out, err[-600:])


@pytest.mark.parametrize("kind", ["3:b-adapt=0:ref=16:level=51", "0:ref=16:level=51", "0:tff=1:ref=5", "3:b-adapt=0:tff=1:ref=5"])
def test_what_a_stream_cannot_go_on_without_is_added_all_the_same(tmp_path, kind):
    """grow_for_speed(False) is about speed only: every picture of these comes out, and the pool grows for them."""
    code = POOL.replace("CODEC", "'h264'").replace("slow();", "slow(); d.grow_for_speed(GROW);").replace(
        "print(", "while (f := d.flush()) is not None: sizes.append(sizes[-1]); f.release()\nprint(len(sizes), ")
    on, off = (list(map(int, shimmed(tmp_path, "none", code.replace("GROW", g), kind, 60)[0])) for g in ("True", "False"))
    assert on[0] == off[0] >= 60 and off[2] > off[1], (on, off)


def test_buffers_for_speed_stop_coming_when_they_are_no_longer_wanted(tmp_path):
    """The stream declares 16 reference pictures and keeps four at most. The pool begins to grow to 21, one buffer
    with every picture; grow_for_speed(False) then ends that, though the rest had been decided on."""
    kind = "3:b-adapt=0:ref=16:level=51:keyint=4:min-keyint=1:scenecut=0"
    code = POOL.replace("CODEC", "'h264'")
    on = list(map(int, shimmed(tmp_path, "vpu:8", code, kind, 90)[0]))
    code = code.replace("f.release()", "f.release()\n            if sizes[-1] > sizes[0]: d.grow_for_speed(False)", 1)
    off = list(map(int, shimmed(tmp_path, "vpu:8", code, kind, 90)[0]))
    assert on[1] - on[0] > 8 and 1 <= off[1] - off[0] <= 4, (on, off)


@pytest.mark.parametrize("codec, extra, memory_for, says", [
    ("h264", 4, 99, "takes all 44 frame buffers"), ("h264", 40, 99, "takes all 80 frame buffers"),
    ("h265", 4, 99, "takes all 34 frame buffers"), ("h264", 4, 30, "Cannot allocate memory")])
def test_a_stream_that_stands_still_gets_all_mpp_can_hold_and_then_an_error(tmp_path, codec, extra, memory_for, says):
    """What MPP can hold at most is 40 for H.264 and 30 for the others, and the caller's come on top. No stream is
    known to need that many, so here MPP says all the time that not one is free. Never a wait without an end."""
    out, err = shimmed(tmp_path, f"none:{memory_for}", f"""
slow(); d = rcdl.VideoDecoder(codec={codec!r}, extra_buffers={extra}); t = time.monotonic()
try:
    for i in range(0, len(aus) * 100):
        while not d.feed(aus[i % len(aus)], timeout_ms=20):
            assert time.monotonic() - t < 20, "stands still"
            f = d.receive(5); f and f.release()
except RuntimeError as e: print(e)
""", 0, 6, codec)
    assert says in " ".join(out), (out, err[-600:])


def test_a_vpu_that_others_hold_does_not_fill_the_memory(tmp_path):
    """The stream declares 16 reference pictures and has a key picture every other one. While another program
    holds the VPU for half a second the input is full, but not every buffer is taken: two more are enough."""
    out, err = shimmed(tmp_path, "job12:500", POOL.replace("CODEC", "'h264'"), "0:ref=16:level=51:keyint=2:min-keyint=1:scenecut=0", 60)
    first, last = map(int, out)
    assert last - first <= 2, (out, err[-600:])


def test_what_a_stream_declares_holds_for_its_first_size_only(tmp_path):
    """16 reference pictures at first, then a bigger size with B-pictures that keeps four."""
    big = tmp_path / "big.h264"
    big.write_bytes(run("-f", "lavfi", "-i", "testsrc2=s=640x384:r=25", "-frames:v", "90", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-x264-params", "bframes=3:b-adapt=0:ref=3:sliced-threads=0:aud=1", "-f", "h264", "-") if FFMPEG else b"")
    more = f"es = open({str(big)!r}, 'rb').read(); aus += [A + a for a in es.split(A)[1:]]\n"
    out, err = shimmed(tmp_path, "vpu:8", more + POOL.replace("CODEC", "'h264'"), "3:b-adapt=0:ref=16:level=51", 60)
    assert int(out[1]) <= 13, (out, err[-600:])


def test_an_interlaced_stream_that_changes_its_size_does_not_fill_the_memory(tmp_path):
    """What it keeps is not known after the change, and with the deinterlacer one or two free buffers looked like
    kept ones: a caller that takes pictures slowly had the pool grow to 21."""
    big = tmp_path / "big.h264"
    big.write_bytes(run("-f", "lavfi", "-i", "testsrc2=s=640x384:r=25", "-frames:v", "90", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-x264-params", "bframes=0:tff=1:ref=1:sliced-threads=0:aud=1", "-f", "h264", "-") if FFMPEG else b"")
    more = f"es = open({str(big)!r}, 'rb').read(); aus += [A + a for a in es.split(A)[1:]]\n"
    slow = POOL.replace("CODEC", "'h264'").replace("f.release()", "time.sleep(.03); f.release()", 1)
    out, err = shimmed(tmp_path, "none", more + slow, "0:tff=1:ref=1", 20)
    assert int(out[1]) <= 12, (out, err[-600:])


@pytest.mark.parametrize("slow, receives", [("vpu:400", False), ("job5:4000", True)])
def test_flush_feeds_the_end_when_the_input_is_full(tmp_path, slow, receives):
    """The bytes kept back from the last chunk go in first, and then there is no room for the end. One
    job that hangs for 4 s, met by a full input, once made flush() give up with pictures left."""
    out, _ = shimmed(tmp_path, slow, f"receives = {receives}" + """
d = rcdl.VideoDecoder(codec="h265"); slow(); k = got = 0
aus[1:] = [a[4:] for a in aus[1:]]
for a in aus:  # (every chunk has the next one's start code)
    if not d.feed(a + b"\\0\\0\\0\\1", timeout_ms=200): break
    k += 1
    while receives and (p := d.receive(20)) is not None: got += 1; p.release()
print(k, got)
""" + COUNT, frames=40, codec="h265")
    fed, got, rest = map(int, out[:3])
    assert 0 < fed < 40 and got + rest == fed and out[4] == "True", out


@pytest.mark.parametrize("bframes", [0, 3])
def test_an_end_that_mpp_does_not_report_is_found(tmp_path, bframes):
    """Five seconds of silence after the last input: for flush(), and for a reader, which has no limit of its own."""
    out, err = shimmed(tmp_path, "noend", "slow(); d = rcdl.VideoDecoder(codec='h264'); d.feed(es)" + COUNT, bframes, 20)
    assert out[0] == "20" and out[2] == "True" and 4.9 < float(out[1]) < 7, out
    assert err.count("did not report the end") == 1
    if FFMPEG_IN_RCDL:
        out, err = shimmed(tmp_path, "noend", "slow(); t = time.monotonic()\n"
                           "print(sum(1 for _ in rcdl.MediaReader(sys.argv[1])), time.monotonic() - t)", bframes, 20)
        assert out[0] == "20" and float(out[1]) < 9 and err.count("did not report the end") == 1


# Each picture that comes when the end is fed long after the last frame, and when it is fed right behind it. Before
# the second time the decoder is reset: it also has to be ready for another stream then.
ENDS = """
import hashlib
def pictures(late, d):
    got, more = [], (lambda: d.receive(500)) if late else (lambda: d.receive(0))
    def take(p):
        if p is not None: got.append(hashlib.md5(p.to_numpy().tobytes()).hexdigest()); p.release()
        return p is not None
    # (one more access unit delimiter: the decoder then knows that the last frame is whole)
    for a in aus + ([A + b"\\xf0" if CODEC == 'h264' else A + b"\\x01\\x50"] if late else []):
        while not d.feed(a): take(d.receive(5))
    while take(more()): pass
    t = time.monotonic()
    while take(d.flush()): pass
    took = time.monotonic() - t
    assert d.end_of_stream and d.flush() is None and d.receive(0) is None
    return got, took, d.frames_dropped
CHANGE
slow(); new = lambda: rcdl.VideoDecoder(codec=CODEC); d = new()
late, _, lost = pictures(True, new())
once, first, lost1 = pictures(False, d); d.reset()
again, second, lost2 = pictures(False, d)  # (only counted: MPP's deinterlacer still uses what it saw before the reset)
print(len(late), len(once), len(again), late == once, lost, lost1, lost2 - lost1, max(first, second))
"""
PROGRESSIVE = "f = subprocess.run([FFMPEG, '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x192:r=25', '-frames:v', '5', '-pix_fmt', " \
              "'yuv420p', '-c:v', 'libx264', '-x264-params', 'bframes=0:sliced-threads=0:aud=1', '-f', 'h264', '-'], capture_output=True).stdout\n" \
              "prog = [A + a for a in f.split(A)[1:]]\n"


@pytest.mark.parametrize("name, codec, slow, change", [
    ("interlaced", "h264", "none", ""),
    ("interlaced", "h265", "none", ""),
    ("one frame", "h264", "none", "aus = aus[:1]"),
    ("two frames", "h264", "none", "aus = aus[:2]"),
    ("damaged end", "h264", "none", "aus[-1] = aus[-1][:len(aus[-1]) // 2] + bytes(40)"),
    ("cut off", "h264", "none", "aus[-1] = aus[-1][:60]"),
    ("progressive end", "h264", "none", PROGRESSIVE + "aus = aus + prog"),
    ("interlaced end", "h264", "none", PROGRESSIVE + "aus = prog + aus"),
    ("deinterlacer fails", "h264", "iep", ""),
    ("no deinterlacer", "h264", "none", "os.environ['enable_deinterlace'] = '0'"),
    ("no mark", "h264", "nomark", ""),
])
def test_an_interlaced_stream_comes_whole_and_ends(tmp_path, name, codec, slow, change):
    """Two pictures are made of the last frame, and the first already bears the mark of the end: the second was
    lost when the end was fed right behind the data. The end itself has to be told, and in time, whatever is wrong
    with the last frame, and even without the mark that MPP puts behind the pictures."""
    code = (f"import subprocess\nCODEC, FFMPEG = {codec!r}, {FFMPEG!r}\n" + ENDS.replace("CHANGE", change))
    kind = "2:tff=1" if codec == "h264" else "2:interlace=tff"
    out, err = shimmed(tmp_path, slow, code, kind, 12, codec)
    n, once, again, equal, lost, lost_once, lost_again, took = out
    # (after the reset one more may come: the deinterlacer is there from the start)
    assert int(n) == int(once) <= int(again) <= int(n) + 1 and lost == lost_once == lost_again, (" ".join(out), err[-600:])
    # (what the VPU makes of a damaged frame, and what is in a picture that the deinterlacer did not write, is not certain)
    assert equal == "True" or name in ("damaged end", "cut off", "deinterlacer fails"), (" ".join(out), err[-600:])
    whole = {"interlaced": 20 if codec == "h264" else 12, "deinterlacer fails": 1, "no deinterlacer": 12, "no mark": 20}
    assert int(n) >= whole.get(name, 1) and float(took) < (1.5 if name == "no mark" else 0.4), out


def test_the_end_goes_in_though_the_caller_holds_every_buffer(tmp_path):
    """The bytes kept back from an H.265 stream need a buffer too before the end can be fed."""
    out, _ = shimmed(tmp_path, "none", """
d, held, i = rcdl.VideoDecoder(codec="h265", extra_buffers=1), [], 0
aus[1:] = [a[4:] for a in aus[1:]]
for a in aus:  # (until it takes no more)
    for _ in range(8):
        ok = d.feed(a + b"\\0\\0\\0\\1")
        while (p := d.receive(0)) is not None: held.append(p)
        if ok: break
    if not ok: break
    i += 1
before = len(held)
while (p := d.flush()) is not None: held.append(p)
print(i, before, len(held), d.end_of_stream)
""", frames=40, codec="h265")
    assert int(out[1]) < int(out[0]) == int(out[2]) and out[3] == "True", out


def test_the_hint_about_held_frames_comes_with_a_long_feed(tmp_path):
    _, err = shimmed(tmp_path, "none", """
d, held, t = rcdl.VideoDecoder(codec="h264", extra_buffers=1), [], time.monotonic()
i = 0
while time.monotonic() - t < 8 and i < len(aus):
    i += d.feed(aus[i], timeout_ms=1000)
    p = d.receive(0)
    if p is not None: held.append(p)
""", frames=60)
    assert err.count("frames are held and extra_buffers is 1") == 1, err[-600:]


def test_receive_keeps_its_time_when_the_vpu_is_busy(tmp_path):
    """Only flush() waits longer: receive() is back in its own time, before the end was fed and after it."""
    out, _ = shimmed(tmp_path, "vpu:400", """
d = rcdl.VideoDecoder(codec="h264"); slow(); d.feed(es)
def longest(n):
    t = []
    for _ in range(n):
        t0 = time.monotonic(); p = d.receive(50); t.append(time.monotonic() - t0)
        if p is not None: p.release()
    return max(t)
before = longest(10)
d.feed_end_of_stream()
print(before, longest(10))
""")
    assert max(map(float, out)) < 0.2, out

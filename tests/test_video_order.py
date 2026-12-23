"""VideoDecoder: every picture, in display order, however the stream is cut up.

Needs the VPU and the `ffmpeg` program with libx264 / libx265 (and, for hidden pictures, libsvtav1 /
libaom-av1 / libvpx): it makes the streams, and its own decoder says what the pictures must be.
Decoding is exact in all these formats, so the comparison is too.
"""
import os
import shutil
import subprocess
import sys
import time

import pytest

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")
if not hasattr(rcdl, "VideoDecoder"):
    pytest.skip("built without MPP", allow_module_level=True)

FFMPEG = shutil.which("ffmpeg")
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


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_a_file_keeps_order_and_times(tmp_path, codec):
    if not getattr(rcdl, "media_io_available", lambda: False)():
        pytest.skip("built without FFmpeg (libavformat)")
    es, want = make(codec, "open-gop")
    box = str(tmp_path / "v.mkv")
    run("-y", *encode(codec, "open-gop"), box)
    got, pts = [], []
    for f in rcdl.MediaReader(box):
        got.append(f.to_numpy().tobytes())
        pts.append(f.pts_us)
    same(got, want)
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
    starts with one more than those: too few when pictures wait for others, so there it may grow a little."""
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
    assert n == 5 * len(want) and len(last) - len(first) <= (4 if kind == "b" else 0)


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

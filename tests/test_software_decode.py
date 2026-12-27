"""What the VPU cannot decode, decoded on the CPU: the same frames, order and times as from the VPU.

Needs the `ffmpeg` program with libaom, libvpx and libvpx-vp9: it makes the streams, and those
libraries say what the pictures must be. RCDL itself uses other decoders (dav1d, FFmpeg's own).
"""
import os
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")
if not hasattr(rcdl, "VideoDecoder") or not getattr(rcdl, "media_io_available", lambda: False)():
    pytest.skip("built without MPP or FFmpeg", allow_module_level=True)

from test_video_order import FFMPEG, ivf_packets, run  # noqa: E402

CHIP = open("/proc/device-tree/compatible", "rb").read() if os.path.exists("/proc/device-tree/compatible") else b""
ENCODER = {"av1": ("libaom-av1", "-cpu-used", "8"), "vp9": ("libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"),
           "vp8": ("libvpx", "-deadline", "realtime", "-cpu-used", "8")}
small = pytest.mark.skipif(b"rk3576" in CHIP, reason="this chip's VPU decodes small pictures itself")
_made = {}


def in_software(codec, w, h, pix_fmt="yuv420p"):
    """Is this one the chip's VPU cannot decode?"""
    if codec == "vp8":
        return b"rk3576" in CHIP or w > 1920 or ((w + 15) // 16) * ((h + 15) // 16) > 8160
    return pix_fmt.startswith("gray") or (b"rk3576" not in CHIP and (min(w, h) < (65 if codec == "av1" else 64) or h < 65))


@pytest.fixture(autouse=True)
def libraries():
    if FFMPEG is None:
        pytest.skip("the ffmpeg program is not on PATH")
    for what in ("-encoders", "-decoders"):
        listed = run("-hide_banner", what).decode()
        for lib, *_ in ENCODER.values():
            if lib not in listed:
                pytest.skip(f"this ffmpeg has no {lib}")


def make(codec, w, h, pix_fmt="yuv420p", n=20):
    """(packets, pictures): a picture is (luma, interleaved chroma), 16 bit samples for 10 bit streams."""
    key = codec, w, h, pix_fmt, n
    if key not in _made:
        lib, *opts = ENCODER[codec]
        ivf = run("-f", "lavfi", "-i", f"testsrc2=s={max(w, 64)}x{max(h, 64)}:r=25", "-vf", f"scale={w}:{h}", "-frames:v", str(n),
                  "-pix_fmt", pix_fmt, "-strict", "-2", "-c:v", lib, *opts, "-g", "10", "-f", "ivf", "-")
        deep = "10" in pix_fmt
        gray = pix_fmt.startswith("gray")
        out = ("gray10le" if deep else "gray") if gray else ("yuv420p10le" if deep else "yuv420p")
        raw = np.frombuffer(run("-c:v", lib, "-f", "ivf", "-i", "-", "-pix_fmt", out, "-fps_mode", "passthrough", "-f", "rawvideo",
                                "-", data=ivf), np.uint16 if deep else np.uint8)
        cw, ch = (w + 1) // 2, (h + 1) // 2
        pictures = []
        for p in raw.reshape(n, -1):
            y, c = p[:w * h].reshape(h, w), p[w * h:]
            uv = np.full((ch, 2 * cw), 512 if deep else 128, p.dtype)
            if not gray:
                uv[:, 0::2], uv[:, 1::2] = c[:cw * ch].reshape(ch, cw), c[cw * ch:].reshape(ch, cw)
            pictures.append((y, uv))
        _made[key] = ivf_packets(ivf), pictures
    return _made[key]


def picture(f, deep=False):
    """The frame's samples, read through its dma-buf as the hardware would find them."""
    import fcntl
    import mmap
    sync = 0x40086200  # DMA_BUF_IOCTL_SYNC: the CPU's caches know nothing of what the hardware wrote
    stride, rows = f.width_stride, f.height_stride
    with mmap.mmap(f.fd, stride * rows * 3 // 2, prot=mmap.PROT_READ) as m:
        fcntl.ioctl(f.fd, sync, (1).to_bytes(8, "little"))
        a = np.frombuffer(bytes(m), np.uint8).reshape(rows * 3 // 2, stride)
        fcntl.ioctl(f.fd, sync, (1 | 4).to_bytes(8, "little"))
    if deep:  # four samples in five bytes
        b = a[:, :stride // 5 * 5].reshape(a.shape[0], -1, 5).astype(np.uint64)
        v = sum(b[:, :, k] << np.uint64(8 * k) for k in range(5))
        a = np.stack([v >> np.uint64(10 * k) & np.uint64(1023) for k in range(4)], -1).reshape(a.shape[0], -1).astype(np.uint16)
    w, h = f.width, f.height
    return a[:h, :w], a[rows:rows + (h + 1) // 2, :(w + 1) // 2 * 2]


def until_none(dec):
    """What most callers do at the end: how many pictures flush() still has."""
    dec.feed_end_of_stream()
    n = 0
    while dec.flush() is not None:
        n += 1
    return n


def equal(got, want):
    return len(got) == len(want) and all(np.array_equal(g[0], w[0]) and np.array_equal(g[1], w[1]) for g, w in zip(got, want))


def decode(dec, packets, deep=False, first=0):
    got, times = [], []

    def take(f):
        if f is not None:
            got.append(picture(f, deep))
            times.append(f.pts_us)
            f.release()
        return f is not None

    for i, p in enumerate(packets):
        until = time.monotonic() + 10
        while not dec.feed(p, pts_us=(first + i) * 40000):
            take(dec.receive(5))
            assert time.monotonic() < until, "stands still"
        while take(dec.receive(0)):
            pass
    while take(dec.flush()):
        pass
    return got, times


@pytest.mark.parametrize("codec, w, h, pix_fmt", [
    ("av1", 16, 16, "yuv420p"), ("av1", 62, 64, "yuv420p"), ("av1", 64, 62, "yuv420p"), ("av1", 33, 17, "yuv420p"),
    ("av1", 1280, 48, "yuv420p"), ("av1", 48, 48, "yuv420p10le"), ("av1", 640, 368, "gray"), ("av1", 1280, 720, "gray10le"),
    ("vp9", 16, 16, "yuv420p"), ("vp9", 62, 64, "yuv420p"), ("vp9", 33, 17, "yuv420p"), ("vp9", 48, 48, "yuv420p10le")])
def test_pictures_order_and_times(codec, w, h, pix_fmt, capfd):
    packets, want = make(codec, w, h, pix_fmt)
    dec = rcdl.VideoDecoder(codec=codec)
    assert not dec.uses_software
    got, times = decode(dec, packets, "10" in pix_fmt)
    software = in_software(codec, w, h, pix_fmt)
    assert dec.uses_software == software and (dec.width, dec.height) == (w, h)
    assert equal(got, want)
    assert times == [i * 40000 for i in range(len(want))]
    assert dec.frames_decoded == len(want) and dec.frames_dropped == 0 and dec.end_of_stream
    said = [line for line in capfd.readouterr().err.splitlines() if "is decoded in software" in line]
    assert len(said) == software and (not said or f"{w}x{h}" in said[0])
    dec.reset()
    got, times = decode(dec, packets, "10" in pix_fmt, first=100)
    assert equal(got, want) and times[0] == 4000000


@pytest.mark.parametrize("codec, w, h", [("av1", 66, 66), ("av1", 64, 64), ("av1", 256, 64), ("vp9", 64, 64), ("vp9", 64, 66)])
def test_the_smallest_the_vpu_can_do(codec, w, h):
    packets, want = make(codec, w, h)
    dec = rcdl.VideoDecoder(codec=codec)
    got, _ = decode(dec, packets)
    assert equal(got, want)
    assert dec.uses_software == in_software(codec, w, h)


@pytest.mark.parametrize("w, h", [(640, 368), (1920, 1080), (1936, 1088), (1088, 1920), (1920, 1104)])
def test_vp8_by_size_and_chip(w, h):
    packets, want = make("vp8", w, h, n=12)
    dec = rcdl.VideoDecoder(codec="vp8")
    got, times = decode(dec, packets)
    assert dec.uses_software == in_software("vp8", w, h)
    assert equal(got, want) and times == [i * 40000 for i in range(len(want))]


@small
def test_it_can_be_forbidden():
    packets, _ = make("vp9", 48, 48, "yuv420p10le")
    with pytest.raises(RuntimeError, match="VP9 48x48.*at least 64x64.*software_fallback"):
        rcdl.VideoDecoder(codec="vp9", software_fallback=False).feed(packets[0])
    with pytest.raises(RuntimeError, match="NV12 only.*software_fallback"):
        rcdl.VideoDecoder(codec="vp9", format="bgr888").feed(packets[0])


@small
def test_bytes_that_start_in_the_middle_choose_nothing():
    packets, want = make("av1", 48, 48)
    dec = rcdl.VideoDecoder(codec="av1")
    for p in packets[1:10] + [packets[0][5:], bytes(range(256)) * 4, b"\x12\x00\x0a\x0b" + bytes(11)]:
        try:
            dec.feed(p)
        except RuntimeError:
            pass
        assert not dec.uses_software


@small
def test_a_file(tmp_path):
    packets, want = make("vp9", 48, 48)
    lib, *_ = ENCODER["vp9"]
    name = str(tmp_path / "small.mkv")
    run("-y", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=25", "-vf", "scale=48:48", "-frames:v", "20", "-c:v", lib, name)
    reader = rcdl.MediaReader(name)
    assert sum(1 for _ in reader) == 20 and reader.uses_software and reader.dropped == 0
    with pytest.raises(RuntimeError, match="software_fallback"):
        list(rcdl.MediaReader(name, software_fallback=False))


@small
@pytest.mark.parametrize("codec", ["av1", "vp9"])
def test_the_size_changes_in_the_middle(codec):
    small, small_want = make(codec, 48, 48)
    large, large_want = make(codec, 320, 256)
    dec = rcdl.VideoDecoder(codec=codec)  # to a size the VPU could do: it goes on in software
    got, _ = decode(dec, small + large)
    assert dec.uses_software and equal(got, small_want + large_want)

    dec, n = rcdl.VideoDecoder(codec=codec), 0  # to one it cannot: every picture so far, then the error
    with pytest.raises(RuntimeError, match="48x48.*changed in the middle"):
        for p in large + small:
            until = time.monotonic() + 10
            while not dec.feed(p):
                n += dec.receive(5) is not None
                assert time.monotonic() < until
        while dec.flush() is not None:
            n += 1
    assert n == len(large_want) and not dec.uses_software
    dec.reset()
    got, _ = decode(dec, small)
    assert dec.uses_software and equal(got, small_want)


@pytest.mark.parametrize("codec, pix_fmt", [("av1", "yuv422p"), ("av1", "yuv444p"), ("vp9", "yuv444p")])
def test_the_format_changes_in_the_middle_to_one_nobody_decodes(codec, pix_fmt):
    first, want = make(codec, 320, 256)
    lib, *opts = ENCODER[codec]
    then = ivf_packets(run("-f", "lavfi", "-i", "testsrc2=s=320x256:r=25", "-frames:v", "10", "-pix_fmt", pix_fmt,
                           "-strict", "-2", "-c:v", lib, *opts, "-f", "ivf", "-"))
    dec, got = rcdl.VideoDecoder(codec=codec), []
    with pytest.raises(RuntimeError, match="4:[24]:[24].*changed in the middle"):
        for p in first + then:
            until = time.monotonic() + 10
            while not dec.feed(p):
                f = dec.receive(5)
                got += [picture(f)] if f is not None else []
                assert time.monotonic() < until, "no error"
        while (f := dec.flush()) is not None:
            got.append(picture(f))
    assert equal(got, want) and not dec.uses_software


@small
@pytest.mark.parametrize("codec", ["av1", "vp9"])
def test_an_end_before_the_next_key_picture_is_no_damage(codec):
    packets, want = make(codec, 48, 48)
    dec = rcdl.VideoDecoder(codec=codec)
    decode(dec, packets)
    dec.reset()
    for p in packets[3:9]:
        assert dec.feed(p)
    assert until_none(dec) == 0 and dec.end_of_stream and dec.frames_dropped == 0
    dec.reset()
    assert equal(decode(dec, packets[7:])[0], want[10:]) and dec.frames_dropped == 0


@small
def test_the_numbers_go_on_after_the_vpu():
    large, small_ = make("vp9", 320, 256)[0], make("vp9", 48, 48)[0]
    dec, numbers = rcdl.VideoDecoder(codec="vp9"), []
    for packets in (large, small_, small_):
        for p in packets:
            while not dec.feed(p):
                numbers.append(dec.receive(5))
            numbers.append(dec.receive(5))
            numbers = [f if f is None or isinstance(f, int) else f.index for f in numbers]
        while (f := dec.flush()) is not None:
            numbers.append(f.index)
        dec.reset()
    assert [i for i in numbers if i is not None] == list(range(60)) and dec.uses_software and dec.frames_decoded == 60


@pytest.mark.parametrize("heap", ["cma", "system-dma32", "system"])
def test_a_heap_that_is_missing_or_full_is_replaced(heap):
    packets, want = make("vp8", 4096, 2176, n=12)
    dec = rcdl.VideoDecoder(codec="vp8", pool_heap=heap)
    free = int(open("/proc/meminfo").read().split("CmaFree:")[1].split()[0]) if heap == "cma" else 1 << 30
    assert equal(decode(dec, packets)[0], want) and dec.uses_software
    if free < 12 << 10 or not os.path.exists("/dev/dma_heap/" + heap):
        assert dec.pool_heap == "system"
    else:
        assert dec.pool_heap in (heap, "system")


HOLDS_NOT_LONG = """
import sys, time, rcdl
packets = eval(open(sys.argv[1]).read())
d, held = rcdl.VideoDecoder(codec="vp9"), []
def fill(seconds):  # feeds without room for so long
    i, t = 0, None
    while t is None or time.monotonic() - t < seconds:
        if d.feed(packets[i % len(packets)], timeout_ms=20): i += 1
        elif (p := d.receive(0)) is not None: held.append(p)
        elif t is None: t = time.monotonic()
fill(0.1); time.sleep(2.2); fill(0.1)      # away for a while
fill(1.2); d.reset(); fill(1.2)            # another stream
"""
HOLDS = """
import sys, time, rcdl
packets, held, i = eval(open(sys.argv[1]).read()), [], 0
dec, until = rcdl.VideoDecoder(codec="vp9"), time.monotonic() + 4
while time.monotonic() < until and i < len(packets):
    i += dec.feed(packets[i])
    f = dec.receive(5)
    held += [f] if f is not None else []
print("HELD", len(held))
"""


@small
def test_a_caller_that_holds_too_many_is_told(tmp_path):
    (tmp_path / "v").write_text(repr(make("vp9", 48, 48)[0]))
    r = subprocess.run([sys.executable, "-c", HOLDS, str(tmp_path / "v")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stderr.count("frames are held and extra_buffers is 4") == 1, r.stdout + r.stderr


@small
def test_a_caller_that_only_came_back_late_is_not_told(tmp_path):
    code = HOLDS_NOT_LONG
    (tmp_path / "v").write_text(repr(make("vp9", 48, 48)[0]))
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "v")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "frames are held" not in r.stderr, r.stdout + r.stderr


@pytest.mark.parametrize("codec, ext", [("av1", "obu"), ("av1", "ivf"), ("vp9", "ivf"), ("vp8", "ivf")])
def test_decode_video_reads_whole_pictures(tmp_path, codec, ext):
    lib, *opts = ENCODER[codec]
    name = str(tmp_path / f"v.{ext}")
    # (more data than one of decode_video's blocks, so pictures would be cut)
    run("-y", "-f", "lavfi", "-i", "testsrc2=s=640x368:r=25,noise=alls=40:allf=t", "-frames:v", "20", "-pix_fmt", "yuv420p",
        "-c:v", lib, *opts, "-b:v", "20M", name)
    assert os.path.getsize(name) > 200000
    raw = np.frombuffer(run("-c:v", lib, "-i", name, "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-f", "rawvideo", "-"), np.uint8)
    want = raw.reshape(-1, 368 * 3 // 2, 640)[:, :368]
    got = [picture(f)[0] for f in rcdl.decode_video(name)]
    assert len(got) == 20 == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))
    data = open(name, "rb").read()
    cut = str(tmp_path / f"cut.{ext}")
    open(cut, "wb").write(data[:len(data) * 2 // 3])
    with pytest.warns(RuntimeWarning, match="cut off"):
        got = [picture(f)[0] for f in rcdl.decode_video(cut)]
    assert 8 <= len(got) < 20 and all(np.array_equal(g, w) for g, w in zip(got, want))
    if ext == "ivf":
        n = 32 + 12 + int.from_bytes(data[32:36], "little")  # (an empty picture after the first)
        open(cut, "wb").write(data[:n] + bytes(12) + data[n:])
        assert len([picture(f) for f in rcdl.decode_video(cut)]) == 20
        raw_name = tmp_path / "v.vp9"
        raw_name.write_bytes(b"\x82\x49" * 100)
        with pytest.raises(ValueError, match="where a picture ends"):
            list(rcdl.decode_video(str(raw_name)))


@small
def test_the_caller_may_hold_extra_buffers_and_keep_frames_longer_than_the_decoder():
    packets, want = make("av1", 48, 48)
    dec, held = rcdl.VideoDecoder(codec="av1", extra_buffers=3), []
    refused = 0
    for p in packets:
        while not dec.feed(p, timeout_ms=0):
            refused += 1
            f = dec.receive(0)
            assert f is not None, "nothing to take, but no room"
            held.append((f, picture(f)))
            if len(held) > 3:
                held.pop(0)
    assert refused > 0
    for f, was in held:  # nobody has written to a frame that is held
        assert equal([picture(f)], [was])


def test_the_hardware_takes_the_frames():
    packets, want = make("av1", 640, 368, "gray")
    dec = rcdl.VideoDecoder(codec="av1")
    enc = rcdl.VideoEncoder(640, 368, codec="h264", bitrate_kbps=20000)
    n, coded = 0, b""
    for p in packets:
        assert dec.feed(p)
        f = dec.receive(100)
        y = f.to_numpy()[:368]
        assert f.letterbox(320, 320) is not None
        while not enc.feed_frame(f):
            coded += enc.receive() or b""
        n += 1
        assert np.array_equal(y, want[n - 1][0])
    while (c := enc.flush()) is not None:
        coded += c
    back = np.frombuffer(run("-f", "h264", "-i", "-", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-", data=coded), np.uint8)
    back = back.reshape(-1, 368 * 3 // 2, 640)[:, :368].astype(int)
    assert len(back) == n and max(np.abs(b - w[0]).mean() for b, w in zip(back, want)) < 6


@pytest.mark.parametrize("model", ["yolo11n_rk3588.rnpu", "yolo11n_rk3588.rknn", "yolo11n_rk3576.rknn"])
def test_the_npu_takes_the_frames(model):
    """VP8 larger than either chip's VPU takes, of a photo with a bus and four people."""
    import board_models as bm
    chip = "rk3576" if b"rk3576" in CHIP else "rk3588"
    if model.endswith(".rknn") and chip not in model:
        pytest.skip("a model for the other chip")
    path = bm.require_model(model)
    w, h, lib = 1984, 1088, ENCODER["vp8"][0]
    ivf = run("-loop", "1", "-i", bm.require_image("bus.jpg"), "-frames:v", "6", "-vf",
              f"scale=-2:{h},pad={w}:{h}:(ow-iw)/2:0,format=yuv420p", "-c:v", lib, "-deadline", "realtime",
              "-b:v", "20M", "-f", "ivf", "-")
    dec, n = rcdl.VideoDecoder(codec="vp8"), 0
    pipe = rcdl.Engine(path).detector()
    for p in ivf_packets(ivf):
        assert dec.feed(p)
        f = dec.receive(100)
        assert dec.uses_software and f.format == "nv12"
        got = pipe.process_frame(f)
        y, uv = picture(f)  # the same samples from ordinary memory
        ref = pipe.process(np.concatenate([y, uv]).copy(), w, h, "nv12")
        names = sorted(rcdl.coco_class_name(d.class_id) for d in got)
        assert names == ["bus"] + ["person"] * 4 == sorted(rcdl.coco_class_name(d.class_id) for d in ref)
        for a, b in zip(sorted(got, key=lambda d: d.x1), sorted(ref, key=lambda d: d.x1)):
            assert abs(a.score - b.score) < 0.02 and max(abs(a.x1 - b.x1), abs(a.y1 - b.y1), abs(a.x2 - b.x2), abs(a.y2 - b.y2)) < 2
        n += 1
        f.release()
    assert n == 6


@small
def test_damaged_pictures_are_counted_not_handed_out():
    packets, want = make("av1", 48, 48)
    bad = list(packets)
    bad[5] = bad[5][:len(bad[5]) // 2]
    dec = rcdl.VideoDecoder(codec="av1")
    got, _ = decode(dec, bad)
    assert dec.frames_dropped > 0 and len(got) + dec.frames_dropped <= len(want)
    assert equal(got[:5], want[:5]) and equal(got[-10:], want[-10:])  # (a key picture every ten)


FUZZ = """
import os, random, sys, time, rcdl
rnd, files = random.Random(7), [eval(open(f).read()) for f in sys.argv[1:]]
given = dropped = 0
hung, silent = [0] * len(files), [0] * len(files)
allowed = int(os.environ["ALLOWED"])  # so many streams of input 0 may hang, and none of the others
for i in range(300):
    if hung[0] == allowed > 0 and i % len(files) == 0:
        continue
    codec, packets = files[i % len(files)]
    dec = rcdl.VideoDecoder(codec=codec)
    for p in packets:
        p = bytearray(p)
        for _ in range(rnd.choice((0, 0, 1, 4))):
            p[rnd.randrange(len(p))] = rnd.randrange(256)
        if rnd.random() < 0.05:
            p = p[:rnd.randrange(1, len(p) + 1)]
        try:
            for _ in range(200):
                if dec.feed(bytes(p), timeout_ms=1):
                    break
                given += dec.receive(1) is not None
        except RuntimeError:
            break
    began = time.monotonic()
    try:
        while dec.flush() is not None:
            given += 1
            began = time.monotonic()
    except RuntimeError:
        pass
    took = time.monotonic() - began
    hung[i % len(files)] += took > 4
    silent[i % len(files)] += 1.8 < took <= 4
    dropped += dec.frames_dropped
    if any(hung[1:]) or hung[0] > allowed:
        break
lib = [l.split()[-1] for l in open("/proc/self/maps") if "rockchip_mpp" in l][:1]
for word, counts in ("HUNG", hung), ("SILENT", silent):
    print(word, *(f"{n} of the {c} streams of input {k}, with {lib};" for k, (n, (c, _)) in enumerate(zip(counts, files)) if n))
# (not ru_maxrss: a child takes that over from the process that started it)
peak = int(next(l for l in open("/proc/self/status") if l.startswith("VmHWM")).split()[1])
print("FUZZ", given, dropped, peak // 1024)
"""


def test_damaged_input_neither_crashes_nor_takes_the_memory(tmp_path):
    """On the RK3576 the VPU decodes the small AV1. MPP 1.1.0 comes to a stand there on nearly every damaged one,
    without an error and without an end, so each costs a wait of 5 s twice over: after five the rest of them is left
    out, with a warning. Any other stream that hangs, on any chip, is a failure, and so is the first of these with
    RCDL_TEST_MPP_NEVER_HANGS=1, for an MPP that is mended. A stream of which the VPU did no job at all ends after
    2 s of silence; those are counted and told, and more than three of a kind are a failure (none, when measured)."""
    allowed = 5 if b"rk3576" in CHIP and not os.environ.get("RCDL_TEST_MPP_NEVER_HANGS") else 0
    names = []
    for codec, w, h, fmt in (("av1", 48, 48, "yuv420p"), ("vp9", 48, 48, "yuv420p"), ("av1", 320, 256, "gray")):
        names.append(str(tmp_path / f"{codec}{w}"))
        open(names[-1], "w").write(repr((codec, make(codec, w, h, fmt)[0])))
    r = subprocess.run([sys.executable, "-c", FUZZ, *names], capture_output=True, text=True, timeout=150,
                       env=dict(os.environ, ALLOWED=str(allowed)))
    assert r.returncode == 0 and "FUZZ" in r.stdout, r.stdout + r.stderr[-2000:]
    given, dropped, peak = map(int, r.stdout.split("FUZZ")[1].split()[:3])
    stuck, silent = (r.stdout.split(word)[1].split("\n")[0].strip() for word in ("HUNG", "SILENT"))
    if silent:
        warnings.warn(f"damaged streams ended in silence, with no job of the VPU: {silent}")
        assert max(int(k.split()[0]) for k in silent.split(";") if k.strip()) <= 3, silent
    if stuck:
        assert allowed and " of input 0," in stuck and stuck.count(";") == 1 and int(stuck.split()[0]) <= allowed, \
            f"the decoder came to a stand: {stuck}"
        warnings.warn(f"the decoder came to a stand on {allowed} damaged streams of a kind, the others were left out: {stuck}")
    print(f"{given} pictures, {dropped} dropped, at most {peak} MB")
    assert given > 500 and dropped > 100 and peak < 1000, \
        f"{given} pictures, {dropped} dropped, at most {peak} MB; came to a stand: {stuck or 'none'}; silent: {silent or 'none'}"


@small
@pytest.mark.parametrize("codec", ["av1", "vp9"])
def test_two_threads_with_reset(codec):
    packets, want = make(codec, 48, 48)
    dec, stop, errors = rcdl.VideoDecoder(codec=codec), threading.Event(), []

    def feed():
        try:
            while not stop.is_set():
                for p in packets:
                    while not stop.is_set() and not dec.feed(p, timeout_ms=5):
                        pass
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=feed)
    t.start()
    n = 0
    for _ in range(200):
        for _ in range(5):
            n += dec.receive(20) is not None
        dec.reset()
    stop.set()
    t.join(5)
    assert not t.is_alive() and not errors and n > 500
    dec.reset()
    assert equal(decode(dec, packets)[0], want)

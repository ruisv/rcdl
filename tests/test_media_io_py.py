"""MediaReader / MediaWriter on the board: containers and network streams through FFmpeg's
libavformat, the video decoded and encoded by the VPU.

Needs RCDL_STREAMS (the sample elementary streams) and the `ffmpeg` program (it makes the
container files and serves a live stream; conda's FFmpeg does). Optional: an RTSP server program,
mediamtx (on PATH, or RCDL_TEST_MEDIAMTX), to test RTSP reconnection against; RCDL_TEST_RTSP, an
RTSP camera to read as well (its URL may carry credentials: it is never printed).
"""
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import time

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")

STREAMS = os.environ.get("RCDL_STREAMS", "")
FFMPEG = shutil.which("ffmpeg")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

pytestmark = pytest.mark.skipif(not getattr(rcdl, "media_io_available", lambda: False)(),
                                reason="built without FFmpeg (libavformat)")


def stream(name):
    path = os.path.join(STREAMS, name)
    if not STREAMS or not os.path.isfile(path):
        pytest.skip(f"set RCDL_STREAMS to the directory holding {name}")
    return path


def need_ffmpeg():
    if FFMPEG is None:
        pytest.skip("the ffmpeg program is not on PATH")


def hashes(frames, n=None):
    out = []
    for f in frames:
        out.append(hashlib.sha1(f.to_numpy().tobytes()).hexdigest())
        if n is not None and len(out) >= n:
            break
    return out


def remux(src, dst, *args):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", src, "-c", "copy", *args, dst], check=True, timeout=120)


@pytest.mark.parametrize("name,ext", [("h264_1080p.h264", "mp4"), ("h264_1080p.h264", "mkv"),
                                      ("h264_1080p.h264", "ts"), ("h265_1080p.h265", "mp4")])
def test_a_container_file_decodes_to_the_same_frames_as_its_raw_stream(tmp_path, name, ext):
    """MP4 / MKV carry H.264 and H.265 length-prefixed with the parameter sets in the header; the
    reader makes Annex-B of them for the VPU. Every frame must come out as the raw stream gives it."""
    need_ffmpeg()
    raw = stream(name)
    box = str(tmp_path / f"v.{ext}")
    remux(raw, box)
    ref = hashes(rcdl.decode_video(raw))
    r = rcdl.MediaReader(box)
    got = hashes(r)
    assert len(ref) > 20 and got == ref, (len(got), len(ref))
    info = r.info
    assert not info["live"] and info["width"] == 1920 and info["height"] == 1080 and info["fps"] > 0
    assert info["codec"] == ("H264" if name.startswith("h264") else "H265")
    assert r.frames == len(got) and r.packets >= len(got)


def test_the_frames_carry_their_timestamps(tmp_path):
    need_ffmpeg()
    box = str(tmp_path / "v.mp4")
    remux(stream("h264_1080p.h264"), box)
    r = rcdl.MediaReader(box)
    pts = [f.pts_us for f in r]
    steps = np.diff(pts)
    assert pts[0] == 0 and len(pts) > 20 and (steps > 0).all(), steps[:10]
    assert abs(np.median(steps) - 1e6 / r.info["fps"]) < 200, (np.median(steps), r.info["fps"])


def test_decode_video_takes_a_container_and_stops_early(tmp_path):
    need_ffmpeg()
    box = str(tmp_path / "v.mkv")
    remux(stream("h264_1080p.h264"), box)
    assert len(hashes(rcdl.decode_video(box, max_frames=5))) == 5
    assert list(rcdl.decode_video(box, max_frames=0)) == []


def test_what_is_shown_of_a_url_keeps_its_secrets():
    """An error (and info["url"]) repeats a URL without its user and password, the values of its
    query (an SRT passphrase, a token) or an RTMP stream key."""
    for url, secrets in [("tcp://user:pa@ss@127.0.0.1:1?passphrase=hunter2&mode=caller", ("user", "pa@ss", "hunter2")),
                         ("rtmp://127.0.0.1:1/live/streamkey123", ("streamkey123",))]:
        with pytest.raises(Exception) as e:
            rcdl.MediaReader(url, timeout_ms=1000, reconnect=0)
        msg = str(e.value)
        assert "127.0.0.1:1" in msg and not any(x in msg for x in secrets), msg


def test_mjpeg_frames_are_full_range_bt601(tmp_path):
    """JPEG is full-range BT.601 (JFIF): MJPEG's frames say so, read from a container or from a
    raw MJPEG stream."""
    need_ffmpeg()
    jpg = os.path.join(DATA, "images", "bus.jpg")
    avi, raw = str(tmp_path / "v.avi"), str(tmp_path / "v.mjpeg")
    for out in (avi, raw):
        subprocess.run([FFMPEG, "-v", "error", "-y", "-loop", "1", "-i", jpg, "-frames:v", "3", "-c:v", "copy", out],
                       check=True, timeout=60)
    for frames in (rcdl.MediaReader(avi), rcdl.decode_video(raw)):
        got = [(f.width, f.height, f.yuv_range, f.yuv_matrix) for f in frames]
        assert got == [(810, 1080, "full", "bt601")] * 3, got


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(src, port):
    """A live stream: the file over and over, in real time, as MPEG-TS on a TCP port (one client;
    the server ends when it goes). `src` in a container: a raw stream cannot be looped."""
    return subprocess.Popen([FFMPEG, "-v", "error", "-re", "-stream_loop", "-1", "-i", src, "-c", "copy", "-f",
                             "mpegts", f"tcp://127.0.0.1:{port}?listen=1"], start_new_session=True)


def test_a_live_stream_is_read_and_got_back_when_it_drops(tmp_path):
    """A network source: read as it comes, and opened again (reconnect) when its server goes away
    and comes back. A frame is only handed out from a key frame on."""
    need_ffmpeg()
    raw = str(tmp_path / "v.ts")
    remux(stream("h264_1080p.h264"), raw)
    port = free_port()
    srv = serve(raw, port)
    try:
        time.sleep(1.0)
        r = rcdl.MediaReader(f"tcp://127.0.0.1:{port}", timeout_ms=2000, reconnect=40, reconnect_delay_ms=300)
        assert r.info["live"] and r.info["container"] == "mpegts"
        t = time.monotonic()
        assert len(hashes(r, 30)) == 30, r.last_error
        assert time.monotonic() - t < 3  # (the first key frame was not lost to the probe)
        os.killpg(srv.pid, signal.SIGKILL)
        srv.wait()
        srv = serve(raw, port)  # (back after a moment)
        t = time.monotonic()
        assert len(hashes(r, 30)) == 30 and time.monotonic() - t < 20, r.last_error
        assert r.reconnects >= 1 and r.last_error
    finally:
        os.killpg(srv.pid, signal.SIGKILL)
        srv.wait()


def nal_key(data):
    """Does this H.264 access unit hold an IDR slice?"""
    i = data.find(b"\x00\x00\x01")
    while i >= 0:
        if i + 3 < len(data) and data[i + 3] & 0x1F == 5:
            return True
        i = data.find(b"\x00\x00\x01", i + 3)
    return False


@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts"])
def test_encoded_video_is_written_to_a_container_and_reads_back(tmp_path, ext):
    """VPU-encoded packets muxed by MediaWriter: the file has every frame, at the right size and
    rate, and decodes (by the reader here, and by FFmpeg's own decoder where it is installed)."""
    frames = []
    for i, f in enumerate(rcdl.decode_video(stream("h264_1080p.h264"))):
        frames.append(f.to_numpy())
        if i == 59:
            break
    enc = rcdl.VideoEncoder(1920, 1080, codec="h264", format="nv12", fps=30, bitrate_kbps=6000, gop=30)
    out = str(tmp_path / f"out.{ext}")
    w = rcdl.MediaWriter(out, "h264", 1920, 1080, 30.0)
    n = 0
    for i, img in enumerate(frames + [None]):
        if img is not None:
            while not enc.feed(img, 1920, 1080, "nv12", pts_us=i * 33333):
                p = enc.receive(10)
                if p:
                    assert enc.last_packet_was_keyframe == nal_key(p)
                    w.write(p, n * 33333, enc.last_packet_was_keyframe)
                    n += 1
        while True:
            p = enc.receive(5) if img is not None else enc.flush()
            if not p:
                break
            assert enc.last_packet_was_keyframe == nal_key(p)
            w.write(p, n * 33333, enc.last_packet_was_keyframe)
            n += 1
    w.close()
    assert n == 60 and w.packets == 60
    r = rcdl.MediaReader(out)
    got = [(f.width, f.height) for f in r]
    assert len(got) == 60 and set(got) == {(1920, 1080)}
    assert abs(r.info["fps"] - 30) < 0.5 or ext == "ts"
    probe = shutil.which("ffprobe")
    if probe:
        c = subprocess.run([probe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", out], capture_output=True, text=True, timeout=60)
        # (an MPEG-TS stream is listed in its program too: some ffprobe versions print it twice)
        assert set(c.stdout.split()) == {"60"}, c.stdout + c.stderr


def test_a_source_that_starts_over_keeps_the_written_time_going(tmp_path):
    """Packets whose time starts again from zero at a key frame (a file that loops, a camera
    reconnected) are put a frame after the last one: the file's time goes on, a frame a step."""
    frames = []
    for i, f in enumerate(rcdl.decode_video(stream("h264_1080p.h264"), max_frames=30)):
        frames.append(f.to_numpy())
    enc = rcdl.VideoEncoder(1920, 1080, codec="h264", format="nv12", fps=30, bitrate_kbps=6000, gop=30)
    pkts = []
    for i, img in enumerate(frames):
        while not enc.feed(img, 1920, 1080, "nv12", pts_us=i * 33333):
            if (p := enc.receive(10)):
                pkts.append((p, enc.last_packet_was_keyframe))
        while (p := enc.receive(5)):
            pkts.append((p, enc.last_packet_was_keyframe))
    while (p := enc.flush()):
        pkts.append((p, enc.last_packet_was_keyframe))
    assert len(pkts) == 30 and pkts[0][1]
    out = str(tmp_path / "twice.mp4")
    w = rcdl.MediaWriter(out, "h264", 1920, 1080, 30.0)
    for k, (p, key) in enumerate(pkts + pkts):  # (the second time from zero again)
        w.write(p, (k % 30) * 33333 + 5_000_000, key)
    w.close()
    r = rcdl.MediaReader(out)
    pts = []
    while (p := r.read_packet()) is not None:
        pts.append(p[1])
    steps = np.diff(pts)
    assert len(pts) == 60 and pts[0] == 0 and np.abs(steps - 33333).max() < 1000, steps


def test_packets_remux_without_decoding(tmp_path):
    """read_packet() hands the compressed access units on: written to another container they
    decode to the same frames."""
    need_ffmpeg()
    box = str(tmp_path / "v.mp4")
    remux(stream("h264_1080p.h264"), box)
    r = rcdl.MediaReader(box)
    out = str(tmp_path / "copy.mkv")
    w = rcdl.MediaWriter(out, "h264", r.info["width"], r.info["height"], r.info["fps"], r.info["extradata"])
    while (p := r.read_packet()) is not None:
        w.write(*p)
    w.close()
    assert hashes(rcdl.MediaReader(out)) == hashes(rcdl.MediaReader(box))


MEDIAMTX = os.environ.get("RCDL_TEST_MEDIAMTX") or shutil.which("mediamtx")

MTX_CONFIG = """
logLevel: error
rtspAddress: 127.0.0.1:{port}
rtspTransports: [tcp]
rtmp: false
hls: false
webrtc: false
srt: false
paths:
  all_others:
"""


def _mediamtx(tmp_path, port):
    cfg = tmp_path / "mediamtx.yml"
    cfg.write_text(MTX_CONFIG.format(port=port))
    return subprocess.Popen([MEDIAMTX, str(cfg)], start_new_session=True)


def _publish(src, url):
    return subprocess.Popen([FFMPEG, "-v", "error", "-re", "-stream_loop", "-1", "-i", src, "-c", "copy", "-f", "rtsp",
                             "-rtsp_transport", "tcp", url], start_new_session=True)


def _kill(p):
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()


@pytest.mark.skipif(not MEDIAMTX, reason="no RTSP server (mediamtx) to test against")
def test_an_rtsp_stream_is_got_back_when_its_publisher_or_its_server_restarts(tmp_path):
    """An RTSP server on this machine (mediamtx), fed in real time: the reader keeps going when the
    stream's publisher goes away and comes back, and when the server itself restarts."""
    need_ffmpeg()
    src = str(tmp_path / "v.ts")
    remux(stream("h264_1080p.h264"), src)
    port = free_port()
    url = f"rtsp://127.0.0.1:{port}/cam"
    server = _mediamtx(tmp_path, port)
    pub = None
    try:
        time.sleep(1.0)
        pub = _publish(src, url)
        time.sleep(2.0)
        r = rcdl.MediaReader(url, timeout_ms=3000, reconnect_delay_ms=300)
        assert r.info["live"] and r.info["container"] == "rtsp"
        assert len(hashes(r, 30)) == 30, r.last_error
        for what in ("publisher", "server"):
            _kill(pub)
            if what == "server":
                _kill(server)
                time.sleep(1.0)
                server = _mediamtx(tmp_path, port)
                time.sleep(1.0)
            pub = _publish(src, url)
            t = time.monotonic()
            before = r.reconnects
            assert len(hashes(r, 30)) == 30, (what, r.last_error)
            took = time.monotonic() - t
            assert r.reconnects > before and took < 15, (what, took, r.reconnects)
            print(f"{what} restarted: back in {took:.1f} s ({r.reconnects} reconnects so far)")
    finally:
        for p in (pub, server):
            if p is not None and p.poll() is None:
                _kill(p)


RTSP = os.environ.get("RCDL_TEST_RTSP", "")


@pytest.mark.skipif(not RTSP, reason="set RCDL_TEST_RTSP to an RTSP camera's URL")
def test_an_rtsp_camera_is_read_live():
    r = rcdl.MediaReader(RTSP)
    info = r.info
    assert info["live"] and info["container"] == "rtsp" and "@" not in info["url"].replace("***@", "")
    t, n = None, 0
    for f in r:
        if t is None:
            t = time.monotonic()
            first = f
            assert (f.width, f.height) == (info["width"], info["height"])
        n += 1
        if n == 60:
            break
    fps = (n - 1) / (time.monotonic() - t)
    assert n == 60 and (info["fps"] == 0 or fps > 0.8 * info["fps"])
    # (what the camera says of its levels travels with the frames)
    assert first.yuv_range == info["yuv_range"] or info["yuv_range"] == "auto"

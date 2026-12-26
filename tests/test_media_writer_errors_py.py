"""MediaWriter on a full disk and with files that cannot be written. No VPU, only the module and FFmpeg's libraries.

    PYTHONPATH=build:python pytest tests/test_media_writer_errors_py.py
"""

import os
import resource
import socket

import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")

needs_ffmpeg = pytest.mark.skipif(not rcdl.media_io_available(), reason="a build without FFmpeg")

UNIT = bytes([0, 0, 0, 1, 0x65]) + bytes(range(1, 256)) * 256

# With parameter sets, without which the header of a Matroska file cannot be made.
KEY = bytes.fromhex("0000000167" "6742c00ad901074fc044000003000400000300f03c489e"[2:] + "0000000168ce3c80") + UNIT


def lost(w, n=60, pts=33333):
    """n key frames and the end -> did write() raise, did close()?"""
    failed = 0
    for i in range(n):
        try:
            w.write(KEY, i * pts, True)
        except RuntimeError:
            failed += 1
    try:
        w.close()
    except RuntimeError:
        w.close()  # (it is said once)
        return failed > 0, True
    return failed > 0, False


FILES = [("mp4", {}), ("mp4", {"movflags": "+faststart"}), ("matroska", {"fflags": "+bitexact"}), ("mpegts", {}), ("flv", {})]


@needs_ffmpeg
@pytest.mark.parametrize("fmt, options", FILES)
def test_a_full_disk_is_never_silent(tmp_path, fmt, options):
    """However much room there is: close() raises, or the file is the whole one."""
    path = tmp_path / "v"
    assert lost(rcdl.MediaWriter(str(path), "h264", 64, 64, 30.0, format=fmt, options=options), 8) == (False, False)
    whole = path.read_bytes()
    n = len(whole)
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    for room in [0, 1, 40, 500, n // 3, n // 2, n - 3000, n - 700, n - 300, n - 100, n - 20, n - 1, n]:
        path.unlink()
        resource.setrlimit(resource.RLIMIT_FSIZE, (room, old[1]))  # (Python ignores SIGXFSZ: EFBIG)
        try:
            said = lost(rcdl.MediaWriter(str(path), "h264", 64, 64, 30.0, format=fmt, options=options), 8)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, old)
        assert said[1] == (room < n), (room, n, said)
        assert room < n or path.read_bytes() == whole


@needs_ffmpeg
@pytest.mark.parametrize("n", [1, 60])
@pytest.mark.parametrize("fmt, options", FILES)
def test_a_device_without_room(fmt, options, n):
    assert lost(rcdl.MediaWriter("/dev/full", "h264", 64, 64, 30.0, format=fmt, options=options), n)[1]


@needs_ffmpeg
def test_an_error_that_only_closing_the_file_shows(tmp_path):
    """As with a quota or a network file system. Here the descriptor is gone, with everything written before."""
    path = tmp_path / "v.ts"
    w = rcdl.MediaWriter(str(path), "h264", 64, 64, 30.0, options={"flush_packets": "1"})
    w.write(KEY, 0, True)
    mine = [fd for fd in os.listdir("/proc/self/fd")
            if os.path.exists(f"/proc/self/fd/{fd}") and os.path.samefile(f"/proc/self/fd/{fd}", path)]
    assert len(mine) == 1
    os.close(int(mine[0]))
    with pytest.raises(RuntimeError, match="cannot finish"):
        w.close()


@needs_ffmpeg
def test_a_file_that_could_not_be_opened(tmp_path):
    folder = tmp_path / "d"
    folder.mkdir()
    w = rcdl.MediaWriter(str(folder / "v.ts"), "h264", 64, 64, 30.0)
    folder.rmdir()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cannot open"):
            w.write(KEY, 0, True)
    with pytest.raises(RuntimeError, match="cannot open"):
        w.close()
    w = rcdl.MediaWriter(str(tmp_path / "d.ts"), "h264", 64, 64, 30.0)
    (tmp_path / "d.ts").mkdir()
    with pytest.raises(RuntimeError, match="cannot open"):
        w.write(KEY, 0, True)
    (tmp_path / "d.ts").rmdir()
    assert lost(w) == (False, False)  # it goes on when the file can be made


@needs_ffmpeg
def test_nothing_is_said_when_the_writer_goes_away(capfd):
    w = rcdl.MediaWriter("/dev/full", "h264", 64, 64, 30.0, format="mpegts")
    w.write(KEY, 0, True)
    del w
    assert "rror" not in capfd.readouterr().err


@needs_ffmpeg
def test_a_server_that_hangs_up_at_the_end_is_no_error():
    """It has read everything and closes, before the writer does."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        w = rcdl.MediaWriter(f"tcp://127.0.0.1:{server.getsockname()[1]}", "h264", 64, 64, 30.0,
                             options={"flush_packets": "1"})
        w.write(KEY, 0, True)
        peer, _ = server.accept()
        peer.settimeout(0.5)
        try:
            while peer.recv(1 << 16):
                pass
        except socket.timeout:
            pass
        peer.close()
        w.close()

"""ffmpeg-rcdl's rkmpp decoders against FFmpeg's own in software, on the board: every picture of an undamaged
stream, however many the stream refers to and however many the filters keep.

Needs RCDL_FFMPEG (the ffmpeg-rcdl program that ffmpeg/build.sh makes), and an ffmpeg with libx264 and libx265
on the PATH, which makes the streams.

    RCDL_FFMPEG=.../ffmpeg-rcdl pytest tests/test_ffmpeg_decoder.py
"""
import functools
import os
import shutil
import subprocess

import pytest

FFMPEG = os.environ.get("RCDL_FFMPEG", "")
MAKER = shutil.which("ffmpeg")
FRAMES = 40


def has_encoders():
    said = subprocess.run([MAKER, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx264" in said and "libx265" in said


pytestmark = [
    pytest.mark.skipif(not os.path.isfile(FFMPEG), reason="set RCDL_FFMPEG to the ffmpeg-rcdl program"),
    pytest.mark.skipif(not MAKER or not has_encoders(), reason="needs an ffmpeg with libx264 and libx265"),
]

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-x264-params"]
X265 = ["-c:v", "libx265", "-preset", "veryfast", "-x265-params"]
STREAMS = {
    "h264 4 references": ("h264", 640, X264 + ["ref=4:bframes=3"]),
    "h264 16 references": ("h264", 640, X264 + ["ref=16:level=51:bframes=3:b-pyramid=normal"]),
    "h264 veryslow 1080p": ("h264", 1920, ["-c:v", "libx264", "-preset", "veryslow"]),
    "h265 16 references": ("hevc", 640, X265 + ["ref=16:bframes=4:level-idc=62:allow-non-conformance=1:log-level=error"]),
}
INTERLACED = ["-flags", "+ildct+ilme"] + X264 + ["ref=16:level=51:tff=1:bframes=2"]


@pytest.fixture(scope="module")
def make(tmp_path_factory):
    folder = tmp_path_factory.mktemp("streams")

    @functools.lru_cache(maxsize=None)
    def one(name, width, options, suffix):
        path = str(folder / f"{len(os.listdir(folder))}.{suffix}")
        size = f"{width}x{width * 9 // 16 // 8 * 8}"
        subprocess.run([MAKER, "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=25", "-frames:v", str(FRAMES),
                        "-pix_fmt", "yuv420p", *options, path], check=True, timeout=300)
        return path

    return lambda name, width, options, suffix: one(name, width, tuple(options), suffix)


def pictures(program, path, *before, filters="", **options):
    """The checksum of each picture a program decodes; it has to end well, and in time."""
    r = subprocess.run([program, "-v", "error", "-nostdin", *before, "-i", path, "-fps_mode", "passthrough",
                        "-vf", filters + "format=nv12", "-f", "framemd5", "-"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-600:]
    return [line.split(",")[-1].strip() for line in r.stdout.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("name", list(STREAMS))
def test_every_picture_comes_and_is_right(make, name):
    codec, width, options = STREAMS[name]
    path = make(name, width, options, codec)
    want = pictures(MAKER, path)
    assert len(want) == FRAMES
    assert pictures(FFMPEG, path, "-c:v", f"{codec}_rkmpp", filters="hwdownload,") == want


def test_an_interlaced_stream_with_16_references(make):
    path = make("interlaced", 640, INTERLACED, "h264")
    # MPP deinterlaces: a picture for each field, but for the first and the last ones
    assert len(pictures(FFMPEG, path, "-c:v", "h264_rkmpp", filters="hwdownload,")) >= 2 * FRAMES - 4


def test_a_filter_may_keep_every_frame(make):
    """reverse gives none back before the end: the decoder has to have a buffer for each."""
    path = make("h264 16 references", 640, STREAMS["h264 16 references"][2], "h264")
    want = pictures(MAKER, path)
    assert pictures(FFMPEG, path, "-c:v", "h264_rkmpp", filters="reverse,hwdownload,") == want[::-1]


def test_a_file_can_be_played_again(make):
    path = make("h264 4 references", 640, STREAMS["h264 4 references"][2], "mp4")
    assert pictures(FFMPEG, path, "-stream_loop", "2", "-c:v", "h264_rkmpp", filters="hwdownload,") == 3 * pictures(MAKER, path)


def test_decoding_scaling_and_encoding_in_one(make, tmp_path):
    """Frames wait in the filter and in the encoder at the same time, and stay in their dma-bufs."""
    for name in ("h264 16 references", "h264 veryslow 1080p"):
        codec, width, options = STREAMS[name]
        out = str(tmp_path / "out.mp4")
        r = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-y", "-c:v", "h264_rkmpp",
                            "-i", make(name, width, options, codec), "-fps_mode", "passthrough",
                            "-vf", "scale_rcdl=w=320:h=-2", "-c:v", "h264_rkmpp", out], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-600:]
        assert len(pictures(MAKER, out)) == FRAMES

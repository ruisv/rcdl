"""The bitrate an encoder is asked for is the one MPP is given: with a bound outside its limits MPP uses 2 Mbit/s and
reports success. Seen through the stand-in for MPP that test_jpeg_formats.py builds."""
import pytest

pytest.importorskip("rcdl")
from test_jpeg_formats import stand_in  # noqa: E402,F401

RATE = "import sys, rcdl; rcdl.VideoEncoder(320, 192, codec=sys.argv[1], bitrate_kbps=int(sys.argv[2]), rc=sys.argv[3])"


@pytest.mark.parametrize("codec", ["h264", "h265", "mjpeg"])
@pytest.mark.parametrize("rc", ["cbr", "vbr", "avbr"])
@pytest.mark.parametrize("kbps", [2, 16, 17, 4000, 98000, 98700, 100000, 104857])
def test_the_rate_asked_for_is_the_one_used(stand_in, codec, rc, kbps):
    """MPP puts 2 Mbit/s in place of a target, or of a corridor around it, that is outside its limits."""
    r = stand_in(RATE, codec, kbps, rc, STAND_IN_RATE="1")
    assert r.returncode == 0, r.stderr[-2000:]
    target, high, low = map(int, [x for x in r.stderr.splitlines() if x.startswith("rate ")][-1].split()[1:])
    assert target == kbps * 1000 and low <= target <= high
    if 17 <= kbps <= 98000:
        assert (high, low) == (target * 17 // 16, target * (15 if rc == "cbr" else 1) // 16)  # (as it was)


@pytest.mark.parametrize("kbps", [0, 1, 104858, 126400, 200000, 2147483647])
def test_a_rate_that_cannot_be_controlled_is_refused(stand_in, kbps):
    r = stand_in(RATE, "h264", kbps, "cbr")
    assert r.returncode != 0 and "bitrate_kbps" in r.stderr
    assert stand_in(RATE, "h264", kbps, "fixqp").returncode == 0

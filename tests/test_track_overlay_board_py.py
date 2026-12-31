"""Board tests for paths, counting and their overlay on real decoded frames.

    RCDL_STREAMS=/path/to/streams PYTHONPATH=build:python pytest -s tests/test_track_overlay_board_py.py

What needs the hardware here: the drawing reaches a dma-buf the VPU wrote and the encoder reads (cache,
strides), the decoder's own pictures stay as they were, and TrackingPipeline takes frame times.
"""
import os
import time

import numpy as np
import pytest

import board_models as bm
from test_track_counting import FRAME, at


def _rcdl():
    m = pytest.importorskip("rcdl", reason="build the module on the board first")
    if not m.mpp_available():
        pytest.skip("this build has no MPP (VPU codecs)")
    return m


def _stream():
    p = os.path.join(os.environ.get("RCDL_STREAMS", ""), "h264_1080p.h264")
    if not os.path.isfile(p):
        pytest.skip("set RCDL_STREAMS to a directory holding h264_1080p.h264")
    return p


def _overlay(m, w, h, n=20):
    hist, line = m.TrackHistory(), m.LineCounter((0, h * 0.6), (w, h * 0.6))
    zone = m.ZoneCounter([(w * 0.2, h * 0.2), (w * 0.6, h * 0.25), (w * 0.5, h * 0.9), (w * 0.1, h * 0.8)])
    for i in range(50):
        tracks = [at(60 + 90 * k + 8 * i, 100 + 12 * i + 5 * k, k) for k in range(n)]
        for c in (hist, line, zone):
            c.update(tracks, i * FRAME)
    o = m.Overlay()
    o.add_paths(hist), o.add_line(line), o.add_zone(zone)
    return o


def test_drawing_on_a_frame_is_drawing_on_its_pixels():
    m = _rcdl()
    for i, f in enumerate(m.decode_video(_stream(), max_frames=5)):
        o = _overlay(m, f.width, f.height)
        want = f.to_numpy()
        m.draw_overlay(want, o, f.format)
        fd = f.fd
        f.draw_overlay(o)
        assert f.fd != fd
        assert np.array_equal(f.to_numpy(), want), i


def test_the_decoder_does_not_see_it():
    """Later frames are predicted from earlier ones: they must come out as if nothing had been drawn."""
    m = _rcdl()
    clean = [f.to_numpy() for f in m.decode_video(_stream(), max_frames=30)]
    for i, f in enumerate(m.decode_video(_stream(), max_frames=30)):
        assert np.array_equal(f.to_numpy(), clean[i]), i
        f.draw_overlay(_overlay(m, f.width, f.height))


def test_the_encoder_sees_it():
    m = _rcdl()
    f = next(iter(m.decode_video(_stream(), max_frames=1)))
    f.draw_overlay(_overlay(m, f.width, f.height))
    want = f.to_numpy()[: f.height].astype(int)
    enc = m.VideoEncoder(f.width, f.height, codec="h264", bitrate_kbps=40000)
    assert enc.feed_frame(f)
    data = b"".join(iter(enc.flush, None))
    dec = m.VideoDecoder(codec="h264")
    dec.feed(data), dec.feed_end_of_stream()
    back = next(iter(dec.flush, None)).to_numpy()[: f.height].astype(int)
    assert np.abs(back - want).mean() < 3


def test_cost():
    m = _rcdl()
    ms = []
    for f in m.decode_video(_stream(), max_frames=60):
        o = _overlay(m, f.width, f.height)
        f.make_writable()  # (the copy is timed in test_media_py.py)
        t = time.perf_counter()
        f.draw_overlay(o)
        ms.append((time.perf_counter() - t) * 1e3)
    print(f"\n20 paths of 50 points, a line and a zone on 1080p: median {np.median(ms):.2f} ms, worst {max(ms):.2f} ms")


def test_the_pipeline_takes_frame_times():
    """The same pictures with even times and without give the same tracks; predictions come from the same tracker."""
    m = pytest.importorskip("rcdl")
    path = bm.require_model("yolov8n_rk3588.rnpu", "yolov8n_rk3588.rknn", "yolo11n_rk3588.rnpu")
    img = bm.load_bgr("bus.jpg")
    cfg = m.ByteTrackConfig()
    cfg.frame_rate = 25
    engine = m.Engine(path)
    a, b, late = (engine.tracker(track_config=cfg) for _ in range(3))
    key = lambda ts: [(t.track_id, t.x1, t.y1, t.x2, t.y2) for t in ts]
    # Keep every object inside the frame. Rolling the image clips the right edge of
    # the bus and wraps it to the left, so its detected centre need not move by 6 px.
    frames, dx, margin = 12, 6, 64
    h, w = img.shape[:2]
    moved = np.empty((h, w + dx * (frames - 1) + 2 * margin, 3), dtype=img.dtype)
    replay = m.ByteTracker(cfg)
    for i in range(frames):
        moved.fill(114)  # the detector's letterbox colour
        left = margin + dx * i
        moved[:, left:left + w] = img
        x = m.track(a, moved)
        assert len(x) >= 3
        assert key(m.track(b, moved, time_us=i * FRAME)) == key(x)
        assert [p.track_id for p in b.tracker.predict(0.1)] == [t.track_id for t in x]
        t = 2 * i * FRAME
        slow = m.track(late, moved, time_us=t)
        # Isolate delivery of frame times from the detector's localisation error.
        assert key(slow) == key(replay.update(late.last_detections, time_us=t))
        assert [(p.track_id, p.vx, p.vy) for p in late.tracker.predict(0)] == [
            (p.track_id, p.vx, p.vy) for p in replay.predict(0)]
    for pipeline, expected in ((b, 150), (late, 75)):
        speeds = {p.track_id: p.vx for p in pipeline.tracker.predict(0)}
        assert len(speeds) >= 3
        assert np.median(list(speeds.values())) == pytest.approx(expected, rel=0.2), speeds

"""ByteTracker with frame times, and its predictions: no board and no model.

    PYTHONPATH=build:python pytest -s tests/test_track_prediction.py
"""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def det(cx, cy, w=40.0, h=100.0, score=0.9):
    d = rcdl.Detection()
    d.x1, d.y1, d.x2, d.y2, d.score, d.class_id = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, 0
    return d


def tracker(rate=25, buffer=30):
    cfg = rcdl.ByteTrackConfig()
    cfg.frame_rate, cfg.track_buffer = rate, buffer
    return rcdl.ByteTracker(cfg)


def key(tracks):
    return [(t.track_id, t.x1, t.y1, t.x2, t.y2) for t in tracks]


def center(p):
    return (p.x1 + p.x2) / 2, (p.y1 + p.y2) / 2


def test_even_times_change_nothing():
    rng = np.random.default_rng(0)
    a, b, c = tracker(), tracker(), tracker()
    for i in range(200):
        dets = [det(100 * k + 3 * i + rng.normal(0, 2), 200 + rng.normal(0, 2)) for k in range(4) if rng.random() > 0.15]
        want = key(a.update(dets))
        assert key(b.update(dets, time_us=1000000 + i * 40000)) == want
        # with and without a time mixed, and a clock that stands still or starts over: one frame each
        t = None if i % 3 == 0 else 10 ** 9 - (i // 2) * 40000
        assert key(c.update(dets, time_us=t)) == want


@pytest.mark.parametrize("none", [None, -1, 0])  # (0: what a decoded frame has that came without a time)
def test_updates_without_a_time_are_not_counted_twice(none):
    """Some frames' times are missing: the same as with all of them. And none at all: update()."""
    a, b, c, d = tracker(), tracker(), tracker(), tracker()
    for i in range(60):
        dets = [det(300 + 5 * i, 200 + i)]
        a.update(dets, time_us=10 ** 9 + i * 40000)
        b.update(dets, time_us=10 ** 9 + i * 40000 if i % 4 == 0 else none)
        assert key(c.update(dets, time_us=none)) == key(d.update(dets))
    np.testing.assert_allclose(key(a.predict(0.4)), key(b.predict(0.4)), rtol=1e-6)
    # three frames without a time in what the times call one: they wait, then go on together
    for i in range(3):
        b.update([det(595, 259)], time_us=none)
    b.update([det(595, 259)], time_us=10 ** 9 + 60 * 40000)
    assert [t.track_id for t in b.update([det(600, 260)], time_us=10 ** 9 + 64 * 40000)] == [1]


def test_a_first_time_after_none_is_one_frame():
    a = tracker()
    for i in range(5):
        a.update([det(300 + 5 * i, 200)], time_us=-1)
    assert [t.track_id for t in a.update([det(325, 200)], time_us=10 ** 12)] == [1]


def test_frames_left_out_are_empty_frames():
    """A step of n frames is n - 1 updates without a detection and one with."""
    for n in (2, 3, 7, 20):
        a, b = tracker(), tracker()
        for i in range(30):
            dets = [det(300 + 5 * i, 200 + i, h=100 + i)]
            a.update(dets, time_us=i * 40000)
            b.update(dets)
        for _ in range(n - 1):
            b.update([])
        dets = [det(300 + 5 * (29 + n), 200 + 29 + n, h=129)]
        x, y = a.update(dets, time_us=(29 + n) * 40000), b.update(dets)
        assert [t.track_id for t in x] == [t.track_id for t in y] == [1]
        np.testing.assert_allclose(key(x), key(y), rtol=1e-6)
        p, q = a.predict(0.4)[0], b.predict(0.4)[0]
        np.testing.assert_allclose([p.x1, p.y2, p.vx, p.spread_x], [q.x1, q.y2, q.vx, q.spread_x], rtol=1e-6)


def test_a_jump_forward_ends_the_tracks():
    for ahead, same in ((1.2, True), (1.3, False), (86400.0, False)):  # the buffer is 30 frames of 1/25 s
        t = tracker(rate=25, buffer=36)  # (36 at 30 frames a second are 30 at 25)
        for i in range(10):
            t.update([det(300, 200)], time_us=i * 40000)
        got = t.update([det(300, 200)], time_us=9 * 40000 + int(ahead * 1e6))
        got += t.update([det(300, 200)], time_us=9 * 40000 + int(ahead * 1e6) + 40000)
        assert (got[-1].track_id == 1) is same, ahead
        assert t.predict(0.1)[0].unseen_s == 0


def test_a_jump_forward_ends_a_lost_track_too():
    for ahead, same in ((0.9, True), (1.2, False)):  # 0.2 s of the buffer's 1.2 are used up
        t = tracker(rate=25, buffer=36)
        for i in range(10):
            t.update([det(300, 200)], time_us=i * 40000)
        for i in range(10, 15):
            t.update([], time_us=i * 40000)
        got = t.update([det(300, 200)], time_us=14 * 40000 + int(ahead * 1e6))
        assert ([x.track_id for x in got] == [1]) is same, ahead
        got = t.update([det(300, 200)], time_us=15 * 40000 + int(ahead * 1e6))
        assert (got[0].track_id == 1) is same, ahead


def test_velocity_is_per_second_and_prediction_changes_nothing():
    for rate in (10, 25, 50):
        t, u = tracker(rate), tracker(rate)
        for i in range(60):
            d = [det(100 + 120.0 * i / rate, 300 - 60.0 * i / rate)]
            t.update(d, time_us=int(i * 1e6 / rate))
            p, = t.predict(0.5)
            u.update(d, time_us=int(i * 1e6 / rate))
        assert p.vx == pytest.approx(120, rel=0.03) and p.vy == pytest.approx(-60, rel=0.03)
        x, y = center(p)
        assert x == pytest.approx(100 + 120 * (59 / rate + 0.5), abs=4)
        assert y == pytest.approx(300 - 60 * (59 / rate + 0.5), abs=4)
    a, b = tracker(), tracker()
    for i in range(20):
        d = [det(100 + 4 * i, 300)]
        assert key(a.update(d)) == key(b.update(d))
        a.predict(1.0), a.predict(0.013, include_lost=True)


@pytest.mark.parametrize("interval_us, speed", [(40000, 150.0), (80000, 75.0)])
def test_six_pixel_steps_with_a_known_clock(interval_us, speed):
    """The board test's displacement and clocks, without detection or image clipping."""
    t = tracker(rate=25)
    for i in range(60):
        track, = t.update([det(120 + 6 * i, 200)], time_us=i * interval_us)
        assert track.track_id == 1
        p, = t.predict(0)
        assert p.vy == 0
        if i == 11:
            # The filter starts at zero velocity and has had 11 corrections.
            assert p.vx == pytest.approx(speed, rel=0.06)
    assert p.vx == pytest.approx(speed, rel=0.001)


def test_predict_steps_add_up_and_spread_grows():
    t = tracker()
    for i in range(20):
        t.update([det(100 + 4 * i, 300)])
    spreads = [t.predict(s)[0].spread_x for s in (0, 0.01, 0.02, 0.04, 0.1, 0.2, 0.5, 1.0)]
    assert all(b > a for a, b in zip(spreads, spreads[1:]))
    # between two frames: between their predictions
    a, m, b = (center(t.predict(s)[0])[0] for s in (0.04, 0.06, 0.08))
    assert a < m < b and m == pytest.approx((a + b) / 2, abs=0.01)
    for bad in (-0.1, 61, float("nan"), float("inf")):
        with pytest.raises(Exception):
            t.predict(bad)


def test_lost_tracks_are_predicted_on_request():
    t = tracker()
    for i in range(20):
        t.update([det(100 + 5 * i, 300)])
    for _ in range(5):
        assert t.update([]) == []
    assert t.predict(0.0) == []
    p, = t.predict(0.0, include_lost=True)
    assert p.unseen_s == pytest.approx(0.2) and center(p)[0] == pytest.approx(100 + 5 * 24, abs=3)


def test_a_shrinking_box_stays_a_box():
    for dw, dh in ((14, 14), (14, 0), (0, 14)):
        t = tracker()
        for i in range(12):
            t.update([det(300, 300, w=200 - dw * i, h=200 - dh * i)])
        for ahead in (0.1, 5.0, 60.0):
            p, = t.predict(ahead)
            assert p.x2 > p.x1 and p.y2 > p.y1, (dw, dh, ahead)


def test_accuracy_on_made_up_motion():
    """Straight walks, turns, and stops, with a noisy detector and 40% of the frames dropped. The
    prediction has to beat "stays where it is" while the object moves, and passing the times has to
    beat not passing them. Prints the numbers."""
    rng = np.random.default_rng(2)
    rate, err = 30, {}
    for kind in ("straight", "turning", "stop and go"):
        for _ in range(30):
            v, a, y0 = rng.uniform(1.0, 4.0), rng.uniform(0, 2 * np.pi), 500
            pos, true = np.array([1000.0, 500.0]), []
            for i in range(400):
                if kind == "turning":
                    a += 0.03
                go = 0 if kind == "stop and go" and (i // 45) % 2 else 1
                pos = pos + go * v * np.array([np.cos(a), np.sin(a)])
                true.append(pos)
            timed, blind = tracker(rate), tracker(rate)
            for i in range(350):
                if rng.random() < 0.4:
                    continue
                d = [det(*(true[i] + rng.normal(0, 2, 2)))]
                now = timed.update(d, time_us=i * 1000000 // rate)
                blind.update(d)
                if i < 30 or not now or not blind.predict(0):
                    continue
                for ms in (100, 330, 1000):
                    want = true[i + round(ms * rate / 1000)]
                    for name, c in (("stay", center(now[0])), ("timed", center(timed.predict(ms / 1000)[0])),
                                    ("blind", center(blind.predict(ms / 1000)[0]))):
                        err.setdefault((kind, ms, name), []).append(np.hypot(*(np.array(c) - want)))
    m = {k: float(np.mean(v)) for k, v in err.items()}
    for kind in ("straight", "turning", "stop and go"):
        for ms in (100, 330, 1000):
            print(f"{kind:12s} {ms:5d} ms   stays {m[kind, ms, 'stay']:6.1f}   predicted {m[kind, ms, 'timed']:6.1f}   "
                  f"without times {m[kind, ms, 'blind']:6.1f}  (pixels, box 100 high)")
            assert m[kind, ms, "timed"] < m[kind, ms, "blind"]
    for ms in (100, 330, 1000):
        assert m["straight", ms, "timed"] < 0.5 * m["straight", ms, "stay"]
    assert m["turning", 330, "timed"] < 0.7 * m["turning", 330, "stay"]

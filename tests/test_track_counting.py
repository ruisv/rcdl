"""Path history, line and zone counting: pure geometry, no board and no model.

    PYTHONPATH=build:python pytest tests/test_track_counting.py
"""
import math

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

FRAME = 40000  # 25 frames a second, in microseconds


def at(x, y, track_id=1, size=40.0, class_id=0):
    """A track whose bottom centre is (x, y); its box is `size` square, so margin 0.05 is 2 pixels."""
    return rcdl.Track(track_id, x - size / 2, y - size, x + size / 2, y, 1.0, class_id)


def walk(counter, points, track_id=1, t0=0, step=FRAME, **kw):
    """One track along `points` (None: missing in that frame). All events."""
    out = []
    for i, p in enumerate(points):
        out += counter.update([] if p is None else [at(*p, track_id, **kw)], t0 + i * step)
    return out


def in_out(c):
    return c.counts.in_, c.counts.out


# --- the clock (seen through the history's) --------------------------------

def clock(times):
    h, out = rcdl.TrackHistory(), []
    for t in times:
        h.update([], t)
        out.append(h.now_us)
    return out


@pytest.mark.parametrize("times, want", [
    # no times at all: 30 frames a second
    ([-1] * 4, [0, 33333, 66666, 99999]),
    # none at first: the first time is one frame, not a jump of an hour
    ([-1, -1, 3600 * 10**6, 3600 * 10**6 + FRAME], [0, 33333, 66666, 66666 + FRAME]),
    ([-1, 0, FRAME], [0, 33333, 33333 + FRAME]),
    # a gap in the middle: what the times say, the frames between not counted on top
    ([0, FRAME, -1, -1, 4 * FRAME, 5 * FRAME], [i * FRAME for i in range(6)]),
    # after the gap a longer step was right
    ([0, FRAME, -1, 10 * FRAME], [0, FRAME, 2 * FRAME, 10 * FRAME]),
    # more frames in the gap than the times have room for: it waits for them, and never goes back
    ([0, FRAME, -1, -1, -1, 2 * FRAME, 3 * FRAME, 4 * FRAME, 6 * FRAME],
     [0, FRAME, 2 * FRAME, 3 * FRAME, 4 * FRAME, 4 * FRAME + 1, 4 * FRAME + 2, 4 * FRAME + 3, 6 * FRAME]),
    # a gap, and the source starts over: each is a frame, and the time goes on from there
    ([10**9, 10**9 + FRAME, -1, 0, FRAME, -1, 3 * FRAME], [10**9 + i * FRAME for i in (0, 1, 2, 3, 4, 5, 6)]),
    # every other frame has a time: the step is learned from them
    ([0, -1, 2 * FRAME, -1, 4 * FRAME, -1, 6 * FRAME], [0, 33333] + [i * FRAME for i in range(2, 7)]),
    # a zero after later times is a decoded frame that came without one: no jump of an hour behind it
    ([3600 * 10**6 + i * FRAME if i % 3 else 0 for i in range(1, 9)], [3600 * 10**6 + i * FRAME for i in range(1, 9)]),
    # ... or a file that starts over: each is a frame
    ([0, FRAME, 2 * FRAME, 0, FRAME, 2 * FRAME, 3 * FRAME], [i * FRAME for i in range(7)]),
    # zeros only, a raw stream
    ([0] * 4, [0, 33333, 66666, 99999]),
])
def test_a_time_below_zero_is_none(times, want):
    assert clock(times) == want


def test_the_clock_never_goes_back_and_comes_to_the_times():
    rng = np.random.default_rng(3)
    for _ in range(300):
        t = np.cumsum(rng.integers(1, 90000, 60)) + int(rng.integers(0, 10**12))
        known = rng.random(60) > rng.random()
        known[0] = True
        got = clock([int(v) if k else -1 for v, k in zip(t, known)] + [int(t[-1]) + 10**8])
        assert all(b > a for a, b in zip(got, got[1:]))
        assert got[-1] == t[-1] + 10**8


def test_a_stay_is_as_long_with_times_missing():
    zone = [(0, 0), (100, 0), (100, 100), (0, 100)]
    stays = []
    for gap in (False, True):
        z = rcdl.ZoneCounter(zone, margin=0.0)
        for i in range(101):
            t = 7 * 10**9 + i * FRAME
            z.update([at(50, 50)], -1 if gap and 0 < i < 100 and i % 5 else t)
        stays.append([s.dwell_s for s in z.inside()])
    assert stays[0] == stays[1] == [4.0]


# --- history ---------------------------------------------------------------

def test_history_points_and_anchor():
    for anchor, dy in (("bottom_center", 0), ("center", -20)):
        h = rcdl.TrackHistory(anchor=anchor)
        for i in range(3):
            h.update([at(10 + i, 50)], i * FRAME)
        assert [(p.x, p.y, p.time_us, p.gap) for p in h.path(1)] == [(10 + i, 50 + dy, i * FRAME, False) for i in range(3)]
    assert h.path(99) == [] and h.ids() == [1] and h.now_us == 2 * FRAME
    with pytest.raises(ValueError):
        rcdl.TrackHistory(anchor="top")
    for bad in ({"max_points": 0}, {"max_age_s": 0.0}, {"max_age_s": float("nan")}):
        with pytest.raises(Exception):
            rcdl.TrackHistory(**bad)


def test_history_is_bounded_by_count_and_age():
    h = rcdl.TrackHistory(max_points=5, max_age_s=100)
    for i in range(20):
        h.update([at(i, 0)], i * FRAME)
    assert [p.x for p in h.path(1)] == [15, 16, 17, 18, 19]
    h = rcdl.TrackHistory(max_points=1000, max_age_s=0.2)
    for i in range(20):
        h.update([at(i, 0)], i * FRAME)
    assert [p.x for p in h.path(1)] == [14, 15, 16, 17, 18, 19]  # (0.2 s are five steps)


def test_history_gap_and_forgetting():
    h = rcdl.TrackHistory(max_age_s=1.0)
    for i in range(10):
        h.update([] if 3 <= i < 7 else [at(i, 0)], i * FRAME)
    assert [(p.x, p.gap) for p in h.path(1)] == [(0, False), (1, False), (2, False), (7, True), (8, False), (9, False)]
    # frames that never came are no gap: the track was not missing in any update
    h.update([at(10, 0)], 15 * FRAME)
    assert h.path(1)[-1].gap is False
    h.update([], 15 * FRAME + 1000000)
    assert h.ids() == [1]
    h.update([], 15 * FRAME + 1000001)
    assert h.ids() == [] and h.path(1) == []
    h.update([at(50, 0)], 16 * FRAME + 1000001)  # back after that: a new path
    assert [(p.x, p.gap) for p in h.path(1)] == [(50, False)]


def test_history_does_not_reach_over_a_long_hole():
    h = rcdl.TrackHistory(max_age_s=2.0)
    h.update([at(0, 0)], 0)
    h.update([at(5, 0)], 3600 * 1000000)
    assert [p.x for p in h.path(1)] == [5]


def test_time_that_does_not_advance_is_one_frame():
    h = rcdl.TrackHistory()
    for t in (1000000, 1040000, 0, 40000, 40000):  # starts over, then stands still
        h.update([at(0, 0)], t)
    assert [p.time_us for p in h.path(1)] == [1000000, 1040000, 1080000, 1120000, 1160000]
    h = rcdl.TrackHistory(max_age_s=5)
    for t in (0, 0, 0):  # a raw stream, no times at all: 30 frames a second
        h.update([at(0, 0)], t)
    assert [p.time_us for p in h.path(1)] == [0, 33333, 66666]
    h = rcdl.TrackHistory(max_age_s=1e5)
    for t in (0, 40000, 60000000, 0):  # a hole is not taken for a frame's length afterwards
        h.update([at(0, 0)], t)
    assert h.path(1)[-1].time_us == 60040000


# --- a line ----------------------------------------------------------------

def test_line_direction():
    for a, b, up in (((0, 100), (200, 100), (1, 0)), ((200, 100), (0, 100), (0, 1))):
        c = rcdl.LineCounter(a, b)
        e = walk(c, [(50, 120), (50, 110), (50, 90), (50, 80)])
        assert in_out(c) == up and len(e) == 1
        assert e[0].direction == ("in" if up == (1, 0) else "out")
        assert (e[0].x, e[0].y, e[0].time_us) == (50, 100, FRAME * 3 // 2)
        walk(c, [(50, 80), (50, 120)], t0=10 * FRAME)
        assert in_out(c) == (1, 1)
    # a line going up: "in" is to its left
    c = rcdl.LineCounter((100, 200), (100, 0))
    walk(c, [(120, 50), (80, 50)])
    assert in_out(c) == (1, 0)


def test_line_jump_over_it():
    c = rcdl.LineCounter((0, 100), (200, 100))
    e = walk(c, [(0, 1000), (200, -800)])
    assert in_out(c) == (1, 0) and (e[0].x, e[0].y) == (100, 100)


def test_line_end():
    c = rcdl.LineCounter((0, 100), (200, 100))
    walk(c, [(300, 120), (300, 80)])  # past its end
    walk(c, [(150, 120), (195, 101), (230, 99), (230, 80)], track_id=2)  # round the end, close to it
    assert in_out(c) == (0, 0)
    # through it, back round the end, through it again: twice in, never out
    walk(c, [(150, 120), (150, 80), (300, 80), (300, 120), (150, 120), (150, 80)], track_id=3)
    assert in_out(c) == (2, 0)
    # over it within the margin, along it, and off past the end on the first side
    walk(c, [(190, 120), (190, 99), (210, 99), (210, 120)], track_id=4)
    assert in_out(c) == (2, 0)
    # round the end close to it, then back and forth over it, close too: round the end all the same
    walk(c, [(230, 120), (230, 99), (190, 99), (190, 101), (190, 99), (190, 80)], track_id=6)
    assert in_out(c) == (2, 0)
    # the last step outside the segment, the crossing before it inside
    walk(c, [(190, 120), (190, 99), (230, 80)], track_id=5)
    assert in_out(c) == (3, 0)


def test_line_jitter_is_not_counted():
    rng = np.random.default_rng(0)
    pts = [(50 + rng.uniform(-5, 5), 100 + rng.uniform(-1.9, 1.9)) for _ in range(2000)]
    c = rcdl.LineCounter((0, 100), (200, 100))
    walk(c, [(50, 120)] + pts + [(50, 120)])
    assert in_out(c) == (0, 0)
    walk(c, [(50, 120)] + pts + [(50, 80)], track_id=2)
    assert in_out(c) == (1, 0)
    bare = rcdl.LineCounter((0, 100), (200, 100), margin=0)
    walk(bare, [(50, 120)] + pts + [(50, 80)])
    assert sum(in_out(bare)) > 100  # (what the margin is for)
    # the margin grows with the box
    c = rcdl.LineCounter((0, 100), (200, 100))
    walk(c, [(50, 120), (50, 95), (50, 120)], size=200)
    assert in_out(c) == (0, 0)
    walk(c, [(50, 120), (50, 95), (50, 120)], track_id=2, size=40)
    assert in_out(c) == (1, 1)


@pytest.mark.parametrize("margin", [0.0, 0.05])
def test_line_exactly_on_it(margin):
    line = lambda: rcdl.LineCounter((0, 100), (200, 100), margin=margin)
    c = line()
    walk(c, [(x, 100) for x in range(-50, 250, 10)])  # along it, over both ends
    assert in_out(c) == (0, 0)
    for first, last, want in ((120, 80, (1, 0)), (80, 120, (0, 1)), (120, 120, (0, 0)), (80, 80, (0, 0))):
        c = line()
        walk(c, [(50, first), (50, 100), (60, 100), (50, last)])
        assert in_out(c) == want, (first, last)


def test_line_first_seen_close_to_it():
    """The side of the first sighting is where a track starts, also within the margin (2 pixels)."""
    c = rcdl.LineCounter((0, 100), (200, 100))
    e = walk(c, [(50, 101), (50, 99), (50, 80)])  # walks over it
    assert in_out(c) == (1, 0) and (e[0].x, e[0].y, e[0].time_us) == (50, 100, FRAME // 2)
    walk(c, [(50, 99), (50, 120)], track_id=2)
    assert in_out(c) == (1, 1)
    walk(c, [(50, 101), (50, 120), (50, 140)], track_id=3)  # walks away
    walk(c, [(50, 101), (50, 99), (50, 101), (50, 120)], track_id=4)  # ... after a step over it
    walk(c, [(300, 101), (300, 80), (50, 80)], track_id=5)  # over it past its end
    assert in_out(c) == (1, 1)
    # exactly on it is no side: that is the one it leaves it for
    walk(c, [(50, 100), (50, 100), (50, 99), (50, 80)], track_id=6)
    walk(c, [(50, 100), (50, 101), (50, 120)], track_id=7)
    assert in_out(c) == (1, 1)
    walk(c, [(50, 100), (50, 101), (50, 80)], track_id=8)
    assert in_out(c) == (2, 1)


def test_line_standing_on_it_from_the_first():
    rng = np.random.default_rng(7)
    pts = [(50 + rng.uniform(-5, 5), 100 + rng.uniform(-1.9, 1.9)) for _ in range(2000)]
    for k in range(20):
        c = rcdl.LineCounter((0, 100), (200, 100))
        walk(c, pts[k:])
        assert in_out(c) == (0, 0)
        # its box shifts: at most once, and only to the other side than the first
        first_below = pts[k][1] > 100
        walk(c, [(50, 95)] + pts, t0=len(pts) * FRAME)
        assert in_out(c) == ((1, 0) if first_below else (0, 0))


def test_a_used_id_starts_anew():
    """Forgotten, an id that comes again is another object with a first side of its own."""
    c, z = rcdl.LineCounter((0, 100), (200, 100), forget_after_s=1.0), rcdl.ZoneCounter(SQUARE, forget_after_s=1.0)
    path = [(150, 120), (150, 105)] + [None] * 26 + [(150, 99), (150, 80)]
    assert kinds(walk(z, path)) == ["appeared", "vanished"] and walk(c, path) == []  # (above the line and outside from the start)
    path = [None] * 26 + [(150, 99), (150, 120)]
    assert [e.direction for e in walk(c, path, t0=40 * FRAME)] == ["out"]
    assert kinds(walk(z, path, t0=40 * FRAME)) == ["entered"]
    balance(z)


def test_line_lost_and_found():
    c = rcdl.LineCounter((0, 100), (200, 100), forget_after_s=1.0)
    walk(c, [(50, 120)] + [None] * 24 + [(50, 80)])  # a second later
    assert in_out(c) == (1, 0)
    walk(c, [(50, 120)] + [None] * 25 + [(50, 80)], track_id=2)
    assert in_out(c) == (1, 0)
    # another id behind the line is another object
    walk(c, [(50, 120)], track_id=3)
    walk(c, [(50, 80)], track_id=4, t0=FRAME)
    assert in_out(c) == (1, 0)


def test_line_classes():
    c = rcdl.LineCounter((0, 100), (200, 100))
    for i, (y, cls) in enumerate([(130, 2), (125, 2), (120, 7), (115, 2), (80, 7)]):  # a car, now and then a truck
        c.update([at(50, y, 1, class_id=cls), at(90, y, 2, class_id=5)], i * FRAME)
    assert {k: (v.in_, v.out) for k, v in c.counts_by_class.items()} == {2: (1, 0), 5: (1, 0)}


def test_same_id_twice_and_bad_boxes():
    nan = float("nan")
    c = rcdl.LineCounter((0, 100), (200, 100))
    z = rcdl.ZoneCounter([(0, 0), (100, 0), (100, 100), (0, 100)])
    h = rcdl.TrackHistory()
    for i in range(6):
        tracks = [at(50, 120, 1), at(50, 80, 1), rcdl.Track(2, nan, 0, 1, 1), rcdl.Track(3, 0, 0, math.inf, 1)]
        c.update(tracks, i * FRAME), z.update(tracks, i * FRAME), h.update(tracks, i * FRAME)
    assert in_out(c) == (0, 0) and c.track_count == 1
    assert z.counts.appeared == 0 and z.track_count == 1
    assert h.ids() == [1] and len(h.path(1)) == 6


def test_bad_configuration():
    for a, b in (((1, 1), (1, 1)), ((0, 0), (float("nan"), 1))):
        with pytest.raises(Exception):
            rcdl.LineCounter(a, b)
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    for bad in ([(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], [square[i] for i in (0, 2, 1, 3)], square[:3] + [(0, math.inf)]):
        with pytest.raises(Exception):
            rcdl.ZoneCounter(bad)
    for bad in ({"margin": -1}, {"margin": float("nan")}, {"forget_after_s": 0}):
        with pytest.raises(Exception):
            rcdl.ZoneCounter(square, **bad)
        with pytest.raises(Exception):
            rcdl.LineCounter((0, 0), (1, 1), **bad)


def ref_line(a, b, path, margin):
    """The line's rule written down again: (in, out) of one path."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    dist = lambda p: (d[1] * (p[0] - a[0]) - d[0] * (p[1] - a[1])) / np.hypot(*d)
    side, net, n = 0, 0, [0, 0]  # (side 0: exactly on it since it was first seen)
    for i, p in enumerate(path):
        p = np.array(p, float)
        if i:
            q = np.array(path[i - 1], float)
            if (dist(q) > 0) != (dist(p) > 0):
                x = q + (p - q) * dist(q) / (dist(q) - dist(p))
                if 0 <= np.dot(x - a, d) / np.dot(d, d) <= 1:
                    net += 1 if dist(p) > 0 else -1
        if side == 0 and dist(p) != 0:
            side, net = 1 if dist(p) > 0 else -1, 0
        if abs(dist(p)) > margin:
            now = 1 if dist(p) > 0 else -1
            if side == -now and net * now > 0:
                n[0 if now > 0 else 1] += 1
            side, net = now, 0
    return tuple(n)


def test_line_against_reference():
    rng = np.random.default_rng(3)
    total = 0
    for _ in range(300):
        a, b = rng.uniform(0, 100, (2, 2)).astype(np.float32).tolist()
        step = rng.choice([1.0, 5.0, 40.0])
        path = (rng.uniform(0, 100, 2) + np.cumsum(rng.normal(0, step, (60, 2)), 0)).astype(np.float32).tolist()
        c = rcdl.LineCounter(a, b, margin=0.05)
        walk(c, path)
        assert in_out(c) == ref_line(a, b, path, 2.0)
        total += sum(in_out(c))
    assert total > 50


# --- a zone ----------------------------------------------------------------

SQUARE = [(100, 100), (200, 100), (200, 200), (100, 200)]


def kinds(events):
    return [e.type for e in events]


def balance(z):
    for c in [z.counts, *z.counts_by_class.values()]:
        assert c.entered + c.appeared - c.left - c.vanished == c.inside
    assert z.counts.inside == len(z.inside()) == sum(c.inside for c in z.counts_by_class.values())


def test_zone_enter_dwell_leave():
    for polygon in (SQUARE, SQUARE[::-1]):
        z = rcdl.ZoneCounter(polygon)
        e = walk(z, [(80, 150), (120, 150), (150, 150)])
        assert kinds(e) == ["entered"] and e[0].time_us == FRAME // 2 and e[0].dwell_s == 0
        assert (e[0].x, e[0].y) == (100, 150)
        s, = z.inside()
        assert (s.track_id, s.since_us) == (1, FRAME // 2) and s.dwell_s == pytest.approx(0.06)
        e = walk(z, [(190, 150), (210, 150)], t0=3 * FRAME)
        assert kinds(e) == ["left"] and e[0].time_us == FRAME * 7 // 2 and e[0].dwell_s == pytest.approx(0.12)
        assert (e[0].x, e[0].y) == (200, 150)
        assert z.inside() == [] and str(z.counts) == "ZoneCounts(entered=1, left=1, appeared=0, vanished=0, inside=0)"
        balance(z)


def test_zone_first_seen_close_to_its_border():
    """Outside when first seen, then in: entered. Inside: appeared, at once."""
    z = rcdl.ZoneCounter(SQUARE)
    e = walk(z, [(99, 150), (101, 150), (150, 150)])
    assert kinds(e) == ["entered"] and (e[0].x, e[0].y, e[0].time_us) == (100, 150, FRAME // 2)
    assert walk(z, [(99, 150), (80, 150)], track_id=2) == []
    e = walk(z, [(101, 150), (99, 150), (80, 150)], track_id=3)
    assert kinds(e) == ["appeared", "left"] and (e[0].x, e[0].y) == (101, 150)
    # exactly on it: the side it leaves it for
    assert kinds(walk(z, [(100, 150), (100, 160), (101, 160)], track_id=4)) == ["appeared"]
    assert walk(z, [(100, 150), (99, 150), (80, 150)], track_id=5) == []
    assert kinds(walk(z, [(100, 150), (99, 150), (120, 150)], track_id=6)) == ["entered"]
    balance(z)
    # standing on it and shaking
    rng = np.random.default_rng(8)
    pts = [(100 + dx, 150 + dy) for dx, dy in rng.uniform(-1.9, 1.9, (2000, 2))]
    for k in range(20):
        z = rcdl.ZoneCounter(SQUARE)
        assert kinds(walk(z, pts[k:])) == (["appeared"] if pts[k][0] > 100 else [])
        balance(z)


def test_zone_appear_and_vanish():
    z = rcdl.ZoneCounter(SQUARE, forget_after_s=1.0)
    e = walk(z, [(150, 150)] * 10)
    assert kinds(e) == ["appeared"] and e[0].time_us == 0 and (e[0].x, e[0].y) == (150, 150)
    e = walk(z, [(160, 140)], t0=10 * FRAME) + walk(z, [None] * 25, t0=11 * FRAME)  # missing for exactly a second: still there
    assert e == [] and z.counts.inside == 1 and z.inside()[0].dwell_s == pytest.approx(0.4)
    e = z.update([], 36 * FRAME)
    assert kinds(e) == ["vanished"] and e[0].time_us == 10 * FRAME and e[0].dwell_s == pytest.approx(0.4)
    assert (e[0].x, e[0].y) == (160, 140)
    assert z.counts.inside == 0 and z.track_count == 0
    balance(z)


def test_zone_dwell_contains_no_hole():
    """The same id before and after a hole, or a jump of the clock: two stays."""
    z = rcdl.ZoneCounter(SQUARE)
    walk(z, [(150, 150)] * 26)
    e = z.update([at(150, 150)], 3600 * 1000000)
    assert kinds(e) == ["vanished", "appeared"]
    assert e[0].dwell_s == pytest.approx(1.0) and e[1].time_us == 3600 * 1000000
    # a short one is part of the stay
    e = z.update([at(150, 150)], 3601 * 1000000)
    assert e == [] and z.inside()[0].dwell_s == pytest.approx(1.0)
    # the clock starts over: one frame
    z.update([at(150, 150)], 0)
    assert z.inside()[0].dwell_s == pytest.approx(2.0)  # (as long as the last step, a second)
    balance(z)


def test_zone_jump_through():
    z = rcdl.ZoneCounter(SQUARE)
    e = walk(z, [(0, 150), (400, 150)])
    assert kinds(e) == ["entered", "left"]
    assert [x.time_us for x in e] == [FRAME // 4, FRAME // 2] and e[1].dwell_s == pytest.approx(0.01)
    # cutting a corner: 1.4 pixels deep does not count, 14 do (the margin is 2)
    assert walk(z, [(90, 112), (112, 90)], track_id=2) == []
    assert kinds(walk(z, [(80, 140), (140, 80)], track_id=3)) == ["entered", "left"]
    # past it, and touching it
    assert walk(z, [(0, 99), (400, 99), (0, 100), (400, 100), (400, 200), (100, 200), (100, 0)], track_id=4) == []
    balance(z)
    # deep through it, then seen just outside its far side
    e = walk(z, [(0, 150), (201, 150), (300, 150)], track_id=5)
    assert kinds(e) == ["entered", "left"] and e[1].time_us - e[0].time_us == pytest.approx(FRAME * 100 / 201, abs=1)


def test_zone_concave():
    u = [(0, 0), (30, 0), (30, 80), (70, 80), (70, 0), (100, 0), (100, 100), (0, 100)]
    z = rcdl.ZoneCounter(u)
    assert kinds(walk(z, [(50, -20), (50, 40), (50, 60)])) == []  # in the notch: outside
    assert kinds(walk(z, [(50, 60), (50, 90)], t0=3 * FRAME)) == ["entered"]
    # from arm to arm, over the notch between two frames
    assert kinds(walk(z, [(15, 40), (85, 40)], track_id=3)) == ["appeared", "left", "entered"]
    e = walk(z, [(-20, 40), (50, 40), (120, 40)], track_id=2)
    assert kinds(e) == ["entered", "left", "entered", "left"]  # through both arms


def test_zone_jitter_vertices_and_edges():
    rng = np.random.default_rng(1)
    for cx, cy in ((100, 150), (150, 100), (100, 100), (200, 200), (200, 150)):
        pts = [(cx + dx, cy + dy) for dx, dy in rng.uniform(-1.3, 1.3, (1000, 2))]
        z = rcdl.ZoneCounter(SQUARE)
        walk(z, [(cx * 2 - 150, cy * 2 - 150)] + pts)
        assert z.counts.entered == 0, (cx, cy)
        z.reset()
        walk(z, [(150, 150)] + pts)
        assert z.counts.left == 0 and z.counts.inside == 1, (cx, cy)
    for margin in (0.0, 0.05):
        z = rcdl.ZoneCounter(SQUARE, margin=margin)
        # along an edge, through corners, from corner to corner on the outside
        assert walk(z, [(50, 100), (100, 100), (150, 100), (200, 100), (250, 100)]) == []
        assert walk(z, [(50, 50), (100, 100), (50, 50)], track_id=2) == []
        assert walk(z, [(100, 50), (100, 100), (100, 150), (100, 200), (100, 250)], track_id=3) == []
        # straight through two corners
        assert kinds(walk(z, [(50, 50), (250, 250)], track_id=4)) == ["entered", "left"]
        assert kinds(walk(z, [(50, 50), (100, 100), (150, 150), (200, 200), (250, 250)], track_id=5)) == ["entered", "left"]


def test_narrow_zone_still_counts():
    z = rcdl.ZoneCounter([(0, 0), (500, 0), (500, 8), (0, 8)])
    e = walk(z, [(250, -40), (250, 4), (250, 60)], size=400)  # (its margin would be 20)
    assert kinds(e) == ["entered", "left"]


def test_zone_keeps_a_stay_in_its_class():
    z = rcdl.ZoneCounter(SQUARE)
    for i, (x, cls) in enumerate([(50, 2), (60, 2), (150, 2)] + [(150, 7)] * 10 + [(250, 7)]):
        z.update([at(x, 150, class_id=cls)], i * FRAME)
        balance(z)
    assert {k: (v.entered, v.left) for k, v in z.counts_by_class.items()} == {2: (1, 1)}


def test_zone_several_at_once():
    z = rcdl.ZoneCounter(SQUARE)
    z.update([at(80, 110 + 20 * k, k, class_id=10 + k) for k in range(4)], 0)
    e = z.update([at(150, 110 + 20 * k, k, class_id=10 + k) for k in range(4)], FRAME)
    assert [(x.track_id, x.class_id, x.type) for x in e] == [(k, 10 + k, "entered") for k in range(4)]
    assert [(s.track_id, s.class_id) for s in z.inside()] == [(k, 10 + k) for k in range(4)]
    balance(z)


def border_distance(poly, x, y):
    """The distance of a point from a polygon's border."""
    best = float("inf")
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        dx, dy = bx - ax, by - ay
        f = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, np.hypot(x - ax - f * dx, y - ay - f * dy))
    return best


def test_zone_random_walks():
    """Against slow motion: the same paths in 200 small steps give the same final side, and the balance
    and the order of a track's events hold all along."""
    rng = np.random.default_rng(5)
    poly = [(20, 20), (80, 10), (60, 50), (90, 90), (40, 70), (10, 90)]
    events = 0
    for k in range(150):
        path = np.clip(rng.uniform(0, 100, 2) + np.cumsum(rng.normal(0, rng.choice([2, 10, 50]), (40, 2)), 0), -50, 150)
        z, slow = rcdl.ZoneCounter(poly, margin=0.02), rcdl.ZoneCounter(poly, margin=0.02)
        last, state = -1, None
        for i, p in enumerate(path.tolist()):
            ev = z.update([at(*p)], i * 1000000)
            for e in ev:
                assert last <= e.time_us <= i * 1000000
                last = e.time_us
                assert e.type == "appeared" or border_distance(poly, e.x, e.y) < 1e-3
                assert e.type in (("entered", "appeared") if state != "in" else ("left",))
                state = "in" if e.type != "left" else "out"
                events += 1
            balance(z)
            q = path[i - 1] if i else path[0]
            for s in range(1, 201):
                slow.update([at(*(q + (path[i] - q) * s / 200).tolist())], i * 1000000 + s * 5000)
            assert z.counts.inside == slow.counts.inside, (k, i)
    assert events > 300


# --- a long run ------------------------------------------------------------

def test_memory_is_bounded_and_the_balance_holds():
    """300 000 frames, a new track every fourth: nothing may pile up."""
    def rss():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096
    h, c, z = rcdl.TrackHistory(max_points=32), rcdl.LineCounter((0, 100), (200, 100)), rcdl.ZoneCounter(SQUARE)
    n, start = 300000, 0
    for i in range(n):
        tracks = [at(150, 50 + 10 * (i - 4 * j), j, class_id=j % 3) for j in range(max(0, i // 4 - 5), i // 4 + 1)
                  if (i + j) % 7]  # (each missing now and then)
        t = i * FRAME
        h.update(tracks, t), c.update(tracks, t), z.update(tracks, t)
        if i == n // 10:
            start = rss()
        if i % 1000 == 0:
            assert len(h.ids()) < 30 and c.track_count < 30 and z.track_count < 30
            balance(z)
    assert rss() - start < 8 << 20
    assert c.counts.out > n // 5 and c.counts.in_ == 0
    assert z.counts.entered > n // 5 and z.counts.inside < 30

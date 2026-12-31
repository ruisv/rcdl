"""The track_counter node against the library's own counters. No board needed: tracks in, counts out.

    python -m pytest ros/rcdl_ros/test/test_track_counter.py -q      # ROS workspace sourced, rcdl importable
"""
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time

import pytest

os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
rclpy = pytest.importorskip("rclpy")
rcdl = pytest.importorskip("rcdl")
pytest.importorskip("rcdl_msgs.msg", reason="build the ROS workspace first")

from builtin_interfaces.msg import Time  # noqa: E402
from rcdl_msgs.msg import TrackCounts, TrackEvent  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

from test_ros_board import _lifecycle, _start, _stop  # noqa: E402

LINE = [0.0, 300.0, 640.0, 300.0]
ZONE = [100.0, 100.0, 400.0, 120.0, 380.0, 420.0, 250.0, 260.0, 120.0, 400.0]  # (concave)
PARAMS = {"lines": ["gate"], "gate.points": LINE, "zones": ["till"], "till.points": ZONE, "publish_period": 0.0}
KIND = {TrackEvent.LINE_IN: "in", TrackEvent.LINE_OUT: "out", TrackEvent.ZONE_ENTERED: "entered",
        TrackEvent.ZONE_LEFT: "left", TrackEvent.ZONE_APPEARED: "appeared", TrackEvent.ZONE_VANISHED: "vanished"}
T0 = 1_700_000_000_000_000  # a clock's time, in microseconds
FRAME = 40_000


@pytest.fixture(scope="module", autouse=True)
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def stamp(us):
    return Time(sec=us // 1_000_000, nanosec=us % 1_000_000 * 1000)


def us(t):
    return t.sec * 1_000_000 + t.nanosec // 1000


def message(tracks, t, frame_id="door"):
    """[(id, x, y of the lower edge's middle, class or None, score)] -> a tracks message; boxes 40 x 80."""
    m = Detection2DArray()
    m.header.stamp, m.header.frame_id = stamp(t), frame_id
    for i, x, y, cls, score in tracks:
        d = Detection2D(id=i, header=m.header)
        d.bbox.center.position.x, d.bbox.center.position.y = float(x), float(y) - 40
        d.bbox.size_x, d.bbox.size_y = 40.0, 80.0
        if cls is not None:
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = cls, score
            d.results.append(h)
        m.detections.append(d)
    return m


class Counter:
    """The node in a process of its own, and this test's publisher and subscriptions."""

    def __init__(self, params, expect_up=True):
        self.log = tempfile.TemporaryFile("w+")
        args = ["ros2", "run", "rcdl_ros", "track_counter", "--ros-args"]
        for k, v in params.items():
            args += ["-p", f"{k}:={json.dumps(v)}"]
        self.proc = _start(args, self.log)
        self.node = Node(f"test_{random.randrange(10**9)}")
        q = QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE)
        self.latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.events, self.counts = [], []
        self.node.create_subscription(TrackEvent, "track_events", self.events.append, q)
        self.node.create_subscription(TrackCounts, "track_counts", self.counts.append, self.latched)
        self.pub = self.node.create_publisher(Detection2DArray, "tracks", q)
        if expect_up:
            self.until(lambda: self.counts and self.pub.get_subscription_count() == 1)

    def until(self, ok, seconds=30.0):
        t = time.monotonic()
        while not ok():
            assert time.monotonic() - t < seconds and self.proc.poll() is None, self.text()[-3000:]
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def settle(self, seconds=0.5):
        t = time.monotonic()
        while time.monotonic() - t < seconds:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def feed(self, frames, pub=None, wait=0.5):
        """Messages, each a little after the last (nothing is dropped)."""
        for k, m in enumerate(frames):
            (pub or self.pub).publish(m)
            rclpy.spin_once(self.node, timeout_sec=0.001)
            if k % 50 == 49:
                self.settle(0.05)
        self.settle(wait)

    def reset(self):
        c = self.node.create_client(Trigger, "track_counter/reset")
        assert c.wait_for_service(timeout_sec=20)
        f = c.call_async(Trigger.Request())
        self.until(f.done)
        return f.result()

    def text(self):
        self.log.seek(0)
        return self.log.read()

    def close(self):
        _stop(self.proc)
        self.node.destroy_node()


@pytest.fixture
def counter():
    made = []

    def make(**more):
        made.append(Counter({**PARAMS, **more}))
        return made[-1]
    yield make
    for c in made:
        c.close()


def walks(frames, seed=3, people=12):
    """Random walks with misses, changing classes and scores; ids as a tracker gives them."""
    rng = random.Random(seed)
    at = {}
    ids = 0
    for k in range(frames):
        while len(at) < people:
            ids += 1
            at[str(ids)] = [rng.uniform(0, 640), rng.uniform(0, 480), rng.uniform(-14, 14), rng.uniform(-14, 14)]
        for i in [i for i in at if rng.random() < 0.01]:
            del at[i]
        out = []
        for i, p in at.items():
            p[2] += rng.gauss(0, 3)
            p[3] += rng.gauss(0, 3)
            p[0], p[1] = p[0] + p[2], p[1] + p[3]
            for a, top in ((0, 640), (1, 480)):
                if not 0 < p[a] < top:
                    p[a], p[2 + a] = min(max(p[a], 0), top), -p[2 + a]
            if rng.random() > 0.1:
                out.append((i, p[0], p[1], rng.choice(["person", "person", "person", "dog"]), round(rng.random(), 3)))
        yield out


def library(frames, times, forget=2.0):
    """The same by the library: every event in the order they come (name, kind, id, class, time, x, y, dwell, the
    number of the message it comes with), and the counters."""
    classes = ["person", "dog"]
    line, zone = rcdl.LineCounter(LINE[:2], LINE[2:], forget_after_s=forget), \
        rcdl.ZoneCounter(list(zip(ZONE[::2], ZONE[1::2])), forget_after_s=forget)
    events = []
    for k, (f, t) in enumerate(zip(frames, times)):
        tracks = [rcdl.Track(int(i), x - 20, y - 80, x + 20, y, s, classes.index(c)) for i, x, y, c, s in f]
        now = [("gate", e.direction, str(e.track_id), classes[e.class_id], e.time_us, e.x, e.y, None)
               for e in line.update(tracks, t)]
        now += [("till", e.type, str(e.track_id), classes[e.class_id], e.time_us, e.x, e.y,
                 e.dwell_s if e.type in ("left", "vanished") else None) for e in zone.update(tracks, t)]
        events += [e + (k,) for e in sorted(now, key=lambda e: e[4])]
    return events, line, zone, classes


def test_events_and_counts_are_the_librarys(counter):
    frames = list(walks(1500))
    times = [T0 + k * FRAME + (k % 3) * 1000 for k in range(len(frames))]
    want, line, zone, classes = library(frames, times)
    assert len(want) > 300 and {e[1] for e in want} == set(KIND.values())
    c = counter(image_width=640, image_height=480)
    # (its queue holds 100 messages: on a busy machine it must not be sent more than it has taken)
    for k in range(0, len(frames), 50):
        c.feed((message(f, t) for f, t in zip(frames[k:k + 50], times[k:k + 50])), wait=0)
        c.until(lambda: len(c.events) >= sum(e[8] < k + 50 for e in want))
    c.settle()
    assert len(c.events) == len(want)
    seen = {us_: {i: (x, y, s) for i, x, y, _, s in f} for f, us_ in zip(frames, times)}
    tally, inside = {}, 0
    for k, (e, w) in enumerate(zip(c.events, want)):
        assert (e.name, KIND[e.type], e.track_id, e.class_id, us(e.time)) == w[:5], k
        assert (e.position.x, e.position.y) == pytest.approx(w[5:7], abs=1e-3)
        assert math.isnan(e.dwell) if w[7] is None else e.dwell == pytest.approx(w[7], abs=1e-9)
        tally[w[:2]] = tally.get(w[:2], 0) + 1
        assert e.count == tally[w[:2]] and e.seq == k + 1
        if w[0] == "till":
            inside += 1 if w[1] in ("entered", "appeared") else -1
        assert e.inside == (inside if w[0] == "till" else -1) and inside >= 0
        # the box and the score are the ones of the message the header names
        x, y, s = seen[us(e.header.stamp)][e.track_id]
        assert e.header.frame_id == "door" and e.score == pytest.approx(s) and us(e.time) <= us(e.header.stamp)
        assert (e.bbox.center.position.x, e.bbox.center.position.y, e.bbox.size_y) == pytest.approx((x, y - 40, 80))
        assert (e.image_width, e.image_height) == (640, 480)
    last = c.counts[-1]
    g, z = last.lines[0], last.zones[0]
    assert (g.name, g.a.x, g.a.y, g.b.x, g.b.y) == ("gate", *LINE) and [v for p in z.corners for v in (p.x, p.y)] == ZONE
    assert (g.in_count, g.out_count) == (line.counts.in_, line.counts.out) and last.seq == len(want)
    five = lambda n: (n.entered, n.left, n.appeared, n.vanished, n.inside)  # noqa: E731
    assert five(z) == five(zone.counts)
    assert {k.class_id: (k.in_count, k.out_count) for k in g.classes} == \
        {classes[k]: (n.in_, n.out) for k, n in line.counts_by_class.items()}
    assert {k.class_id: five(k) for k in z.classes} == {classes[k]: five(n) for k, n in zone.counts_by_class.items()}
    assert [k.class_id for k in z.classes] == sorted(k.class_id for k in z.classes)
    for m in c.counts:  # every one, not only the last
        z = m.zones[0]
        assert z.entered + z.appeared - z.left - z.vanished == z.inside == sum(k.inside for k in z.classes)
        assert m.lines[0].in_count == sum(k.in_count for k in m.lines[0].classes)
    assert [m.seq for m in c.counts] == sorted(m.seq for m in c.counts)


def test_a_reset_and_a_restart_are_told_from_lost_messages(counter):
    c = counter()
    first = c.counts[0]
    assert first.seq == 0 and first.header.frame_id == "" and first.header.stamp == first.counting_since
    assert first.zones[0].inside == 0 and len(first.zones[0].corners) == 5
    inside = lambda k: message([("7", 250, 200, "person", 0.9)], T0 + k * FRAME)  # noqa: E731
    c.feed(inside(k) for k in range(5))
    assert [KIND[e.type] for e in c.events] == ["appeared"] and c.counts[-1].zones[0].inside == 1
    late = []
    c.node.create_subscription(TrackCounts, "track_counts", late.append, c.latched)
    c.until(lambda: late)
    assert late[0].zones[0].inside == 1 and late[0].seq == 1  # a late subscriber has the state
    assert c.reset().success
    c.until(lambda: c.counts[-1].seq == 0)
    zero = c.counts[-1]
    assert zero.counting_since != first.counting_since and zero.zones[0].inside == 0 and zero.zones[0].classes == []
    c.feed(inside(k) for k in range(5, 8))
    assert [(e.seq, KIND[e.type], e.count, e.inside, e.counting_since) for e in c.events[1:]] == \
        [(1, "appeared", 1, 1, zero.counting_since)]
    for step in ("deactivate", "activate"):
        assert "successful" in _lifecycle("/track_counter", step).lower()
        if step == "deactivate":
            r = c.reset()
            assert not r.success and r.message
    c.until(lambda: c.counts[-1].seq == 0)
    assert c.counts[-1].counting_since not in (zero.counting_since, first.counting_since)


def test_a_restarted_tracker_makes_no_crossing(counter):
    """Id 1 above the line, then another tracker's id 1 below it: two objects."""
    c = counter()
    c.feed(message([("1", 500, 200, "person", 0.9)], T0 + k * FRAME) for k in range(5))
    c.node.destroy_publisher(c.pub)
    other = c.node.create_publisher(Detection2DArray, "tracks", QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
    c.until(lambda: other.get_subscription_count() == 1)
    c.feed((message([("1", 500, 400, "person", 0.9)], T0 + k * FRAME) for k in range(5, 10)), other)
    assert c.events == []
    # and going over it is one, by the second
    c.feed((message([("1", 500, 400 - 40 * k, "person", 0.9)], T0 + (10 + k) * FRAME) for k in range(6)), other)
    assert [(KIND[e.type], e.track_id) for e in c.events] == [("in", "1")]


def test_lost_messages_are_counted_and_said(counter):
    """Each message has an object of its own in the zone: as many appear as messages arrived."""
    c, sent = counter(), 0

    def send(n, ids="a"):
        nonlocal sent
        for _ in range(n):
            c.pub.publish(message([(f"{ids}{sent}", 200, 200, "person", 0.5)], T0 + sent * FRAME))
            sent += 1
            time.sleep(0.002)

    def arrived():
        return sum(e.type == TrackEvent.ZONE_APPEARED for e in c.events)

    def held_up(n):
        os.killpg(c.proc.pid, signal.SIGSTOP)
        try:
            send(n)
            time.sleep(0.3)
        finally:
            os.killpg(c.proc.pid, signal.SIGCONT)
        send(1)
        c.settle(1.0)

    send(30)
    c.settle()
    if c.counts[-1].messages_lost == -1:  # (not known: Cyclone DDS)
        assert c.text().count("does not number its messages") == 1
        return
    held_up(60)  # (its queue holds them)
    assert arrived() == sent == 91 and c.counts[-1].messages_lost == 0 and "were lost" not in c.text()
    held_up(250)
    lost = sent - arrived()
    assert lost > 100 and c.counts[-1].messages_lost == lost, (sent, arrived())
    said = re.findall(r"(\d+) tracks messages were lost \((\d+) since", c.text())
    assert sum(int(n) for n, _ in said) == int(said[-1][1]) == lost
    # From zero again; and what is sent while the node is not active was not meant for it.
    assert c.reset().success
    c.settle()
    assert c.counts[-1].messages_lost == 0
    _lifecycle("/track_counter", "deactivate")
    send(20)
    _lifecycle("/track_counter", "activate")
    c.until(lambda: c.pub.get_subscription_count() == 1)
    before = arrived()
    send(5, "b")
    c.settle()
    assert arrived() == before + 5 and c.counts[-1].messages_lost == 0
    # Another publisher has numbers of its own.
    c.pub = c.node.create_publisher(Detection2DArray, "tracks", 100)
    c.until(lambda: c.pub.get_subscription_count() == 1)
    send(5, "c")
    c.settle()
    assert arrived() == before + 10 and c.counts[-1].messages_lost == 0


def test_stamps_that_go_back_and_things_that_are_not_known(counter):
    c = counter()
    # up to the line; the stream starts over; on over the line. No class and no score; a text as an id
    ys = [360, 340, 320, 310, 290, 270, 250]
    times = [T0, T0 + FRAME, T0 + 2 * FRAME, 0, FRAME, 2 * FRAME, 3 * FRAME]
    c.feed(message([("a/b", 500, y, None, 0)], t) for y, t in zip(ys, times))
    e, = c.events
    assert (KIND[e.type], e.track_id, e.class_id) == ("in", "a/b", "") and math.isnan(e.score) and math.isnan(e.dwell)
    assert us(e.time) == FRAME // 2 and us(e.header.stamp) in (FRAME, 2 * FRAME)  # (on the new clock)
    assert (e.position.x, e.position.y) == (500, 300) and e.image_width == 0
    k, = c.counts[-1].lines[0].classes
    assert (k.class_id, k.in_count) == ("", 1)
    # boxes without ids, NaN, an empty message, the same id twice
    nan = float("nan")
    n = len(c.events)
    c.feed([message([("", 250, 200, "person", 0.5)], 4 * FRAME), message([("9", nan, 200, "person", 0.5)], 5 * FRAME),
            message([], 6 * FRAME), message([("5", 250, 200, "dog", 0.5), ("5", 600, 20, "dog", 0.5)], 7 * FRAME)])
    e, = c.events[n:]
    assert (KIND[e.type], e.track_id, e.position.x, e.bbox.center.position.x) == ("appeared", "5", 250, 250)  # (the first)
    assert "without ids" in c.text()


def test_a_stamp_that_was_never_set_is_no_time(counter):
    """Zero between real stamps: one frame, and no hole of fifty years after it, which would end the stay."""
    c = counter()
    c.feed(message([("3", 250, 200 if k < 20 else 20, "person", 0.9)], 0 if k % 4 in (1, 2) else T0 + k * FRAME)
           for k in range(24))
    e = c.events
    assert [KIND[x.type] for x in e] == ["appeared", "left"]
    assert abs(e[1].dwell - 19.5 * FRAME / 1e6) < FRAME / 1e6 and T0 < us(e[1].time) <= T0 + 20 * FRAME


def test_an_id_that_comes_back_after_a_gap_is_another_object(counter):
    """The messages stop for five seconds, and the id is there again elsewhere in the zone: the first one was lost
    where it was last seen, and its event has that box."""
    c = counter()
    c.feed([message([("3", 250, 200, "person", 0.9)], T0), message([("3", 200, 180, "dog", 0.5)], T0 + 5_000_000)])
    lost, new = c.events[1:]
    assert (KIND[lost.type], lost.class_id, lost.bbox.center.position.x, us(lost.header.stamp), us(lost.time)) == \
        ("vanished", "person", 250, T0, T0) and lost.position.x == 250
    assert (KIND[new.type], new.class_id, new.bbox.center.position.x, us(new.time)) == ("appeared", "dog", 200, T0 + 5_000_000)
    z = c.counts[-1].zones[0]
    assert (z.appeared, z.vanished, z.inside) == (2, 1, 1)


def test_lost_before_the_stream_started_over(counter):
    """The event's time is on the clock its object was last seen by."""
    c = counter()
    c.feed([message([("3", 250, 200, "person", 0.9)], T0)] + [message([], k * 1_000_000) for k in range(5)])
    lost = c.events[-1]
    assert (KIND[lost.type], us(lost.time), us(lost.header.stamp)) == ("vanished", T0, T0) and lost.dwell == 0


def test_deactivated_with_counts_that_wait_for_their_period(counter):
    c = counter(publish_period=60.0)
    c.feed([message([("3", 250, 200, "person", 0.9)], T0)])
    assert c.events[-1].seq == 1 and c.counts[-1].seq == 0
    assert "successful" in _lifecycle("/track_counter", "deactivate").lower()
    c.until(lambda: c.counts[-1].seq == 1)
    assert c.counts[-1].zones[0].inside == 1


def test_counts_come_at_most_once_a_period(counter):
    c = counter(publish_period=0.5)
    n = len(c.counts)
    t0 = time.monotonic()
    frames = list(walks(400))
    c.feed(message(f, T0 + k * FRAME) for k, f in enumerate(frames))
    took = time.monotonic() - t0
    c.settle(1.0)
    assert len(c.events) > 50
    assert 1 <= len(c.counts) - n <= (took + 1.0) / 0.5 + 2 and c.counts[-1].seq == c.events[-1].seq


@pytest.mark.parametrize("change, says", [
    ({"lines": [], "zones": []}, "nothing to count at"),
    ({"gate.points": [0, 1, 2]}, "gate.points must be four numbers"),
    ({"gate.points": [5, 5, 5, 5]}, "two different points"),
    ({"till.points": [0, 0, 10, 10]}, "till.points must be x, y of each corner"),
    ({"zones": ["gate"]}, "two lines or zones named gate"),
    ({"anchor": "top"}, "anchor: bottom_center or center"),
    ({"margin": -1.0}, "margin"),
])
def test_bad_geometry_ends_the_node_with_a_reason(change, says):
    params = {k: v for k, v in {**PARAMS, **change}.items() if v != []}
    c = Counter(params, expect_up=False)
    try:
        assert c.proc.wait(timeout=30) != 0
        assert says in c.text(), c.text()[-2000:]
    finally:
        c.close()


def test_whole_numbers_are_points(counter):
    c = counter(**{"gate.points": [0, 300, 640, 300]})
    assert c.counts[0].lines[0].b.x == 640.0


def test_new_ids_for_hours_take_no_more_memory(counter):
    """40 000 ids, each seen for five frames: about what two hours of a busy door give."""
    c = counter(publish_period=1.0, forget_after=0.5)
    pid = int(subprocess.run(["pgrep", "-f", "lib/rcdl_ros/track_counter"], capture_output=True, text=True).stdout.split()[-1])
    rss = lambda: int(open(f"/proc/{pid}/statm").read().split()[1]) * 4096  # noqa: E731
    marks = []
    for k in range(10000):
        ids = [(f"person-{j}", 150 + 40 * (j % 5), 150 + 30 * (k - j // 4), "person", 0.5) for j in range(max(0, 4 * k - 16), 4 * k + 4)]
        c.pub.publish(message(ids, T0 + k * FRAME))
        rclpy.spin_once(c.node, timeout_sec=0.0005)
        if k % 100 == 99:
            c.settle(0.02)
        if k in (2000, 9999):
            c.settle(1.5)
            marks.append(rss())
            del c.events[:-1]
    assert marks[1] - marks[0] < 4 << 20, marks
    assert c.counts[-1].seq > 50000


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

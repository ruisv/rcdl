"""Drawing paths, lines, zones and text with the CPU, on plain memory: no board and no model.

    PYTHONPATH=build:python pytest tests/test_track_overlay.py
"""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

from test_track_counting import FRAME, at  # noqa: E402


def history(points, **kw):
    h = rcdl.TrackHistory(**kw)
    for i, p in enumerate(points):
        h.update([] if p is None else [at(*p)], i * FRAME)
    return h


def path_overlay(points, color=(255, 255, 255), thickness=3.0, **kw):
    o = rcdl.Overlay()
    o.add_path(history(points).path(1), color, thickness, **kw)
    return o


def blank(h=120, w=160, c=3, value=0):
    return np.full((h, w, c), value, np.uint8)


def capsule(h, w, points, r):
    """Pixels whose centre is within r of the path."""
    y, x = np.mgrid[:h, :w] + 0.5
    out = np.zeros((h, w), bool)
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        d2 = (bx - ax) ** 2 + (by - ay) ** 2
        s = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / d2, 0, 1) if d2 else 0
        out |= (x - ax - s * (bx - ax)) ** 2 + (y - ay - s * (by - ay)) ** 2 <= r * r
    return out


def test_path_pixels():
    rng = np.random.default_rng(0)
    for _ in range(40):
        pts = rng.integers(-40, 200, (5, 2)).tolist()  # (some of it outside the picture)
        t = float(rng.choice([1, 2.5, 3, 8]))
        img = blank()
        rcdl.draw_overlay(img, path_overlay(pts, thickness=t))
        want = capsule(120, 160, pts, t / 2)
        assert np.mean((img[..., 0] > 0) != want) < 1e-4  # (a pixel exactly on the edge may differ)
        assert set(np.unique(img)) <= {0, 255}


def test_fade_and_crossing_of_itself():
    pts = [(10, 60), (150, 60), (80, 20), (80, 100)]
    img = blank()
    rcdl.draw_overlay(img, path_overlay(pts, fade_s=0.24, now_us=3 * FRAME))
    assert img[100 - 1, 80, 0] > 245 and img[60, 11, 0] == pytest.approx(255 / 2, abs=4)
    # where the path meets itself the more opaque part counts, not the sum
    assert img[60, 80, 0] == pytest.approx(255 * (1 - 0.5 * FRAME * 1e-6 / 0.24), abs=3)
    old = path_overlay(pts, fade_s=0.24, now_us=10 ** 9)
    img = blank()
    rcdl.draw_overlay(img, old)
    assert not img.any()


def test_a_gap_is_not_drawn():
    img = blank()
    rcdl.draw_overlay(img, path_overlay([(10, 50), (40, 50), None, (100, 50), (150, 50)]))
    assert img[50, 20, 0] and img[50, 120, 0] and not img[:, 45:95].any()


@pytest.mark.parametrize("fmt,order", [("rgb888", (0, 1, 2)), ("bgr888", (2, 1, 0)), ("rgba8888", (0, 1, 2)), ("bgra8888", (2, 1, 0))])
def test_packed_colours(fmt, order):
    img = blank(c=4 if "a" in fmt else 3)
    rcdl.draw_overlay(img, path_overlay([(10, 60), (150, 60)], (200, 100, 50)), fmt)
    assert tuple(img[60, 80][list(order)]) == (200, 100, 50)


@pytest.mark.parametrize("fmt", ["nv12", "nv21", "yuv420p"])
def test_yuv(fmt):
    h, w = 120, 160
    img = np.zeros((h * 3 // 2, w), np.uint8)
    img[:h], img[h:] = 16, 128
    before = img.copy()
    pts = [(10, 61), (150, 61), (90, 13)]
    rcdl.draw_overlay(img, path_overlay(pts, (255, 0, 0)), fmt)
    y, uv = img[:h], img[h:]
    mask = capsule(h, w, pts, 1.5)
    assert np.array_equal(y == 82, mask)  # red, as the hardware fill writes it: Y 82, Cb 90, Cr 240
    if fmt == "yuv420p":
        cb, cr = uv.reshape(2, h // 2, w // 2)
    else:
        cb, cr = uv.reshape(h // 2, w // 2, 2).transpose(2, 0, 1)[:: 1 if fmt == "nv12" else -1]
    cell = mask.reshape(h // 2, 2, w // 2, 2).any((1, 3))
    assert np.array_equal(cb == 90, cell) and np.array_equal(cr == 240, cell)
    assert np.array_equal(cb == 128, ~cell) and (y[~mask] == before[:h][~mask]).all()


def test_far_outside_and_odd_sizes():
    for h, w in ((1, 1), (7, 5), (121, 161)):
        img = blank(h, w)
        o = path_overlay([(-1e6, -1e6), (1e6, 1e6)], thickness=5)
        o.add_text("IN 3", -10, -4)
        o.add_text("OUT", w - 2, h - 2)
        o.add_text("X", 1e9, -1e9)
        rcdl.draw_overlay(img, o)
        assert img.any()


def test_text():
    img = blank(40, 100, value=200)
    o = rcdl.Overlay()
    o.add_text("1-a?", 10, 10, (255, 0, 0), 2)
    rcdl.draw_overlay(img, o, "rgb888")
    red = (img == (255, 0, 0)).all(-1)[10:24:2, 10:56:2]
    rows = ["".join(".#"[int(v)] for v in r[0:5]) for r in red]
    assert rows == ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."]
    assert red[3, 6:11].all() and red[:, 6:11].sum() == 5  # the minus
    assert red[:, 12:17].any() and red[0, 18:23].all()  # a capital A, and a box for what the font has not
    assert tuple(img[9, 20]) == (100, 100, 100) and tuple(img[2, 2]) == (200, 200, 200)


def test_line_zone_and_colours():
    line = rcdl.LineCounter((10, 60), (150, 60))
    zone = rcdl.ZoneCounter([(20, 70), (140, 70), (140, 110), (20, 110)])
    o = rcdl.Overlay()
    assert o.empty
    o.add_line(line, (255, 0, 0)), o.add_zone(zone, (0, 255, 0))
    img = blank()
    rcdl.draw_overlay(img, o, "rgb888")
    assert tuple(img[59, 12]) == (255, 0, 0) and tuple(img[109, 120]) == (0, 255, 0) and tuple(img[90, 20]) == (0, 255, 0)
    assert img[32:60, 80, 0].all() and not img[27, :, 0].any()  # the arrow points up: the way in
    o.clear()
    assert o.empty
    colours = [rcdl.track_color(i) for i in range(1, 200)]
    assert colours == [rcdl.track_color(i) for i in range(1, 200)]
    near = min(np.abs(np.subtract(a, b)).sum() for a, b in zip(colours, colours[1:]))
    assert near > 100 and all(max(c) > 170 for c in colours)
    rcdl.track_color(-1), rcdl.track_color(2 ** 31 - 1)


def test_add_paths_fades_with_the_history():
    h = history([(10 + 10 * i, 60) for i in range(14)], max_age_s=0.52)
    o = rcdl.Overlay()
    o.add_paths(h)
    img = blank()
    rcdl.draw_overlay(img, o, "rgb888")
    assert tuple(img[60, 139]) == pytest.approx(rcdl.track_color(1), abs=3)
    assert int(img[60, 30].max()) < int(img[60, 90].max()) < int(img[60, 139].max())


def test_wrong_images_are_refused():
    o = path_overlay([(1, 1), (5, 5)])
    ro = blank()
    ro.flags.writeable = False
    for bad in (ro, blank()[:, ::2], blank().astype(np.float32), blank().tolist()):
        with pytest.raises(ValueError):
            rcdl.draw_overlay(bad, o)

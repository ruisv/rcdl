#!/usr/bin/env python3
"""Follow objects through a video: draw their paths, count them at a line and in a zone.

    python examples/track_count.py models/yolov8n_rk3588.rnpu street.mp4 --record out.mp4
    python examples/track_count.py MODEL rtsp://camera/stream --line 0,700,1920,700 \\
        --zone 600,300,1300,300,1500,900,400,900 --classes 2,5,7

The source is a file in a container or a network stream (rcdl.MediaReader). Coordinates are the
picture's pixels. "in" is from the right of the line to its left, looking from its first point to its
second: upwards over a line drawn from left to right. Without --line and --zone, a line across the
middle and a zone in the lower half are used. Each crossing and each stay that ends is printed.
"""
import argparse
import collections

import rcdl


def points(text):
    v = [float(x) for x in text.split(",")]
    if len(v) % 2:
        raise argparse.ArgumentTypeError("x,y,x,y,...")
    return list(zip(v[::2], v[1::2]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("source")
    p.add_argument("--line", type=points)
    p.add_argument("--zone", type=points)
    p.add_argument("--classes", type=lambda s: {int(x) for x in s.split(",")}, help="count only these class ids")
    p.add_argument("--record", help="write the annotated video here (.mp4, .mkv, .ts)")
    p.add_argument("--frames", type=int, default=0, help="stop after so many")
    a = p.parse_args()

    source = rcdl.MediaReader(a.source)
    fps = source.info["fps"] or 30.0
    cfg = rcdl.ByteTrackConfig()
    cfg.frame_rate = round(fps)
    tracker = rcdl.Engine(a.model).tracker(track_config=cfg)

    history = rcdl.TrackHistory(max_age_s=2.0)
    line = zone = enc = out = None
    fed = collections.deque()  # one packet comes out per frame, in order

    def write(packet):
        out.write(packet, fed.popleft(), enc.last_packet_was_keyframe)

    for n, frame in enumerate(source, 1):
        w, h = frame.width, frame.height
        if line is None:
            line = rcdl.LineCounter(*(a.line or [(0, h * 0.5), (w, h * 0.5)]))
            zone = rcdl.ZoneCounter(a.zone or [(w * 0.3, h * 0.55), (w * 0.7, h * 0.55), (w * 0.7, h * 0.95), (w * 0.3, h * 0.95)])

        # The frame's own time: a camera's frames do not come evenly, and some are lost.
        tracks = tracker.process_frame(frame, time_us=frame.pts_us)
        if a.classes:
            tracks = [t for t in tracks if t.class_id in a.classes]
        history.update(tracks, frame.pts_us)
        for e in line.update(tracks, frame.pts_us):
            print(f"{e.time_us / 1e6:9.2f} s  track {e.track_id} (class {e.class_id}) crossed the line: {e.direction}")
        for e in zone.update(tracks, frame.pts_us):
            if e.type in ("left", "vanished"):
                print(f"{e.time_us / 1e6:9.2f} s  track {e.track_id} (class {e.class_id}) {e.type} after {e.dwell_s:.1f} s in the zone")

        if a.record:
            overlay = rcdl.Overlay()
            overlay.add_paths(history)
            overlay.add_line(line)
            overlay.add_zone(zone)
            frame.draw_rects([(t.x1, t.y1, t.x2, t.y2) for t in tracks], [rcdl.track_color(t.track_id) for t in tracks] or (0, 0, 0))
            frame.draw_overlay(overlay)
            if enc is None:
                enc = rcdl.VideoEncoder(w, h, codec="h264", fps=cfg.frame_rate, studio_range=frame.yuv_range != "full",
                                        matrix=frame.yuv_matrix)
                out = rcdl.MediaWriter(a.record, "h264", w, h, fps)
            pts = round((n - 1) * 1e6 / fps)
            while not enc.feed_frame(frame, pts):
                if (packet := enc.receive()) is not None:
                    write(packet)
            fed.append(pts)
            while (packet := enc.receive()) is not None:
                write(packet)
        if n == a.frames:
            break

    if enc is not None:
        while (packet := enc.flush()) is not None:
            write(packet)
        out.close()
    if line is not None:
        print("line:", line.counts, line.counts_by_class)
        print("zone:", zone.counts)


if __name__ == "__main__":
    main()

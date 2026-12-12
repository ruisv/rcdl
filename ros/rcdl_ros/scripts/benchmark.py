#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark RCDL's vision graphs the way ros2_benchmark measures a graph: frames are played into
the graph at a fixed rate, the results are taken at its end, and for each run the frame rate that
came out, the frames that were lost, the latency (from a frame's stamp at its source to its result
arriving here: mean, median, 95th percentile, worst) and the CPU (all cores, the whole board) are
reported. Each graph runs at the source's rate (`--fps`, a camera's 30 by default), and then at
its peak throughput: the highest rate it keeps up with, losing at most 5% of the frames, found by
raising the source's rate a quarter at a time and then halving the step twice (or lowering it, for
a graph slower than the camera).

    ros2 run rcdl_ros benchmark.py --video street_1080p.h264 --models models \\
        [--tasks detect,segment,pose,depth,track,classify,semantic,obb,face,detr] [--seconds 20] \\
        [--separate] [--streams 4] [--contexts 2] [--markdown out.md]

The graphs are vision.launch.py's (a video_source decoding the stream on the VPU, the task's node
on the NPU, frames between them without a copy), in one process; --separate runs each node as its
own process. --streams N (detection only) runs streams.launch.py instead: N streams at once, each
a source and a detector in its own process, the detectors spread over the NPU's cores; the rate
is each stream's, the frames out all of them together. --contexts N gives the detectors (detect)
N NPU contexts each, frames in flight at once. The models are the defaults below
(scripts/fetch_models.sh), found in --models.

The measuring takes as little as it can from the graph, as ros2_benchmark's monitor does: this
process subscribes to the results only, counts the frames that went in from the rate they were
played at, and keeps to the small cores (the NPU nodes run on the big ones).
"""
import argparse
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

DETS = ("vision_msgs.msg", "Detection2DArray")
POSES = ("rcdl_msgs.msg", "PoseDetectionArray")
IMAGE = ("sensor_msgs.msg", "Image")
GRAPHS = {  # graph: (vision.launch.py's task, model, its result topic, the message type, extra parameters)
    "detect": ("detect", "yolo11n_rk3588.rnpu", "detections", DETS, ""),
    "segment": ("segment", "yolov8n-seg_rk3588.rnpu", "detections", DETS, ""),
    "pose": ("pose", "yolov8n-pose_rk3588.rnpu", "poses", POSES, ""),
    "depth": ("depth", "depth_anything_v2_vits_308_rk3588.rnpu", "depth", IMAGE, ""),
    "track": ("track", "yolo11n_rk3588.rnpu", "tracks", DETS, ""),
    "classify": ("classify", "yolo26n-cls_rk3588.rnpu", "classification", ("vision_msgs.msg", "Classification"),
                 "apply_softmax=false"),
    "semantic": ("semantic", "ppseg_rk3588.rnpu", "labels", IMAGE, ""),
    "obb": ("obb", "yolov8n-obb_rk3588.rnpu", "detections", DETS, ""),
    "face": ("face", "retinaface_rk3588.rnpu", "faces", POSES, ""),
    "detr": ("detect", "rfdetr_nano_384_fp16.rnpu", "detections", DETS, "decoder=detr"),
}


def small_cores():
    """The slower cores (RK3588: 0-3): the monitor's, off the ones the graph's NPU nodes use. Measured,
    a monitor that shared the fast cores cost the graph a few frames a second."""
    try:
        caps = {}
        for c in os.sched_getaffinity(0):
            with open(f"/sys/devices/system/cpu/cpu{c}/cpu_capacity") as f:
                caps[c] = int(f.read())
        return {c for c, v in caps.items() if 4 * v < 3 * max(caps.values())}
    except (OSError, ValueError):
        return set()


def cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v) - idle, sum(v)


class Monitor(Node):
    def __init__(self, topics, msg_type):
        super().__init__("rcdl_benchmark_monitor")
        self.lat = []
        self.recording = False
        for topic in topics:
            self.create_subscription(msg_type, topic, self.on_result,
                                     QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))

    def on_result(self, msg):
        if not self.recording:
            return
        now = self.get_clock().now().nanoseconds
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        self.lat.append((now - stamp) / 1e6)


def run(task, args, fps, seconds):
    launch_task, model, topic, (module, name), extra = GRAPHS[task]
    model = os.path.join(args.models, model)
    msg_type = getattr(__import__(module, fromlist=[name]), name)
    if args.streams > 1:
        cmd = ["ros2", "launch", "rcdl_ros", "streams.launch.py", f"videos:={args.video}", f"count:={args.streams}",
               f"model:={model}", f"fps:={fps}", f"separate:={str(args.separate).lower()}"]
        topics = [f"/stream{i}/{topic}" for i in range(args.streams)]
    else:
        cmd = ["ros2", "launch", "rcdl_ros", "vision.launch.py", f"task:={launch_task}", f"model:={model}",
               f"video:={args.video}", f"fps:={fps}", f"separate:={str(args.separate).lower()}"]
        topics = [topic]
    if args.contexts > 1 and task == "detect":
        extra = ",".join(filter(None, [extra, f"contexts={args.contexts}"]))
    if extra:
        cmd.append(f"extra:={extra}")
    log = tempfile.TemporaryFile("w+")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    node = Monitor(topics, msg_type)
    stop = threading.Event()
    def spin():
        if args.small:
            os.sched_setaffinity(0, args.small)  # (this thread only: the graph keeps every core)
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    spinner = threading.Thread(target=spin)
    spinner.start()
    try:
        time.sleep(args.warmup)
        busy0, total0 = cpu_times()
        node.lat.clear()
        node.recording = True
        t0 = time.monotonic()
        time.sleep(seconds)
        node.recording = False
        elapsed = time.monotonic() - t0
        busy1, total1 = cpu_times()
    finally:
        stop.set()
        spinner.join()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        node.destroy_node()
    lat = sorted(node.lat)
    if not lat:
        log.seek(0)
        sys.exit(f"{task}: no results came out of the graph; its log:\n{log.read()[-3000:]}")
    out = len(lat) / elapsed
    into = fps * max(1, args.streams)
    return {
        "rate": fps,
        "fps": out,
        "lost": max(0.0, 1 - out / into) if fps else 0.0,
        "mean": statistics.fmean(lat), "median": lat[len(lat) // 2], "p95": lat[int(0.95 * (len(lat) - 1))],
        "max": lat[-1], "cpu": 100.0 * (busy1 - busy0) / max(1, total1 - total0),
    }


def peak(task, args, first):
    """The highest source rate the graph keeps up with (at most `--lost` of the frames lost)."""
    tol = args.lost
    rate, good = first["rate"], (first if first["lost"] <= tol else None)
    if good:  # up, by a quarter at a time, until frames are lost; then twice halfway between
        bad = None
        while rate < args.max_fps:
            rate = min(args.max_fps, round(rate * 1.25))
            r = run(task, args, rate, args.search_seconds)
            print(f"  {task}: {rate} fps in, {r['fps']:.1f} out, {r['lost'] * 100:.1f}% lost", flush=True)
            if r["lost"] > tol:
                bad = rate
                break
            good = r
        for _ in range(2 if bad else 0):
            mid = round((good["rate"] + bad) / 2)
            if mid in (good["rate"], bad):
                break
            r = run(task, args, mid, args.search_seconds)
            print(f"  {task}: {mid} fps in, {r['fps']:.1f} out, {r['lost'] * 100:.1f}% lost", flush=True)
            if r["lost"] > tol:
                bad = mid
            else:
                good = r
    else:  # down from what came out, until none are lost
        rate = first["fps"] * 0.95
        while rate > 0.5:
            r = run(task, args, round(rate, 1), args.search_seconds)
            print(f"  {task}: {round(rate, 1)} fps in, {r['fps']:.1f} out, {r['lost'] * 100:.1f}% lost", flush=True)
            if r["lost"] <= tol:
                good = r
                break
            rate *= 0.85
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True, help="an H.264 / H.265 stream (1080p for the published numbers)")
    ap.add_argument("--models", default="models", help="where the models are")
    ap.add_argument("--tasks", default="detect,segment,pose,depth,track,classify",
                    help=f"which graphs, comma-separated: {', '.join(GRAPHS)}")
    ap.add_argument("--fps", type=float, default=30.0, help="the source's rate for the first run")
    ap.add_argument("--seconds", type=float, default=20.0, help="each reported run's measurement")
    ap.add_argument("--search-seconds", type=float, default=10.0, help="each run of the search for the peak")
    ap.add_argument("--warmup", type=float, default=8.0, help="seconds before measuring (models load, clocks settle)")
    ap.add_argument("--lost", type=float, default=0.05, help="the share of frames a sustained rate may lose")
    ap.add_argument("--max-fps", type=float, default=240.0, help="where the search for the peak stops")
    ap.add_argument("--separate", action="store_true", help="each node its own process")
    ap.add_argument("--streams", type=int, default=1, help="(detect) this many streams at once (streams.launch.py)")
    ap.add_argument("--contexts", type=int, default=1, help="(detect) the detector's NPU contexts, frames in flight")
    ap.add_argument("--markdown", help="also write the table to this file")
    args = ap.parse_args()
    args.small = small_cores()
    if args.streams > 1 and any(GRAPHS[t][0] != "detect" for t in args.tasks.split(",")):
        sys.exit("--streams: the detection graphs only (detect, detr)")
    rclpy.init()
    rows = []

    def report(task, label, r):
        rows.append((task, label, r))
        print(f"{task:9s} {label:>16s}: {r['fps']:6.1f} fps out ({r['lost'] * 100:4.1f}% lost), latency "
              f"{r['mean']:5.1f} / {r['median']:5.1f} / {r['p95']:5.1f} / {r['max']:5.1f} ms "
              f"(mean / median / p95 / max), CPU {r['cpu']:4.1f}%", flush=True)

    for task in args.tasks.split(","):
        first = run(task, args, args.fps, args.seconds)
        report(task, f"{args.fps:g} fps in", first)
        best = peak(task, args, first)
        if best is None:
            print(f"{task}: no rate found that it keeps up with", flush=True)
            continue
        if best is not first:
            best = run(task, args, best["rate"], args.seconds)  # (the peak, measured as long as the first)
        report(task, f"peak, {best['rate']:g} fps in", best)
    rclpy.shutdown()
    table = ["| graph | source | frames/s out | lost | latency mean | median | p95 | max | CPU (all cores) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for task, src, r in rows:
        table.append(f"| {task} | {src} | {r['fps']:.1f} | {r['lost'] * 100:.1f}% | {r['mean']:.1f} ms | "
                     f"{r['median']:.1f} ms | {r['p95']:.1f} ms | {r['max']:.1f} ms | {r['cpu']:.0f}% |")
    print("\n" + "\n".join(table))
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write("\n".join(table) + "\n")


if __name__ == "__main__":
    main()

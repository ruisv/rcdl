"""rcdl_ros on the board: see README.md in this directory."""
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import pytest

# The graphs these tests start talk to this machine only: another machine on the network that runs the
# same tests (or any node on these topics) would otherwise be counted as a publisher or a subscriber here.
os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")

VIDEO = os.environ.get("RCDL_ROS_VIDEO", "")
MODEL = os.environ.get("RCDL_ROS_MODEL", "")
needs_assets = pytest.mark.skipif(not (os.path.isfile(VIDEO) and os.path.isfile(MODEL)),
                                  reason="set RCDL_ROS_VIDEO and RCDL_ROS_MODEL")


def _ros2():
    try:
        subprocess.run(["ros2", "pkg", "prefix", "rcdl_ros"], check=True, capture_output=True, timeout=30)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


pytestmark = pytest.mark.skipif(not _ros2(), reason="no ROS 2 environment with rcdl_ros in it")


def _start(args, log):
    return subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def _stop(*procs):
    # One SIGINT, to the process itself: `ros2 launch` and `ros2 run` pass it on to their nodes. (Sent to
    # the whole group as well, a node gets it twice, and the second, after its handler is gone, kills it.)
    for p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for p in procs:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def _bench(sub_args, pub_args):
    with tempfile.TemporaryFile("w+") as log:
        sub = _start(["ros2", "run", "rcdl_ros", "frame_bench", "sub"] + sub_args, log)
        time.sleep(3)
        pub = subprocess.run(["ros2", "run", "rcdl_ros", "frame_bench", "pub"] + pub_args, capture_output=True,
                             text=True, timeout=60)
        try:
            sub.wait(timeout=15)
        finally:
            _stop(sub)
        log.seek(0)
        return pub.stdout, log.read()


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
def test_a_hop_between_two_processes_copies_nothing(size):
    pub, sub = _bench(["120"], [str(size[0]), str(size[1]), "30", "120"])
    m = re.search(r"\((\d+) without a copy, (\d+) as plain images, (\d+) missed\), latency median ([\d.]+) ms", sub)
    assert m, sub + pub
    zero_copy, plain, missed, median = int(m[1]), int(m[2]), int(m[3]), float(m[4])
    assert zero_copy >= 120 and plain == 0 and missed <= 2
    assert median < 8.0  # (0.8 ms with the nodes on the big cores, about 3 ms wherever the scheduler puts them;
    #                      a plain 1080p image takes 24 ms and more)
    held = re.search(r"publish\(\) ([\d.]+) ms a frame; (\d+) frame", pub)
    assert held and float(held[1]) < 5.0 and int(held[2]) <= 4  # (0.2 ms on a big core); frames come back


def test_a_plain_subscriber_gets_the_same_frames_as_images():
    pub, sub = _bench(["60", "plain"], ["640", "480", "30", "60"])
    m = re.search(r"\((\d+) without a copy, (\d+) as plain images", sub)
    assert m and int(m[1]) == 0 and int(m[2]) >= 60, sub + pub


def _reference():
    """The library's own detections on every frame, by rcdl's Python API."""
    code = ("import sys, rcdl\n"
            "p = rcdl.DetectionPipeline(rcdl.Engine(sys.argv[1]))\n"
            "for f in rcdl.decode_video(sys.argv[2]):\n"
            "    print('DET ' + ';'.join(f'{d.class_id},{d.score:.5f},{d.x1:.2f},{d.y1:.2f},{d.x2:.2f},{d.y2:.2f}'"
            " for d in p.process_frame(f)))\n")
    out = subprocess.run([sys.executable, "-c", code, MODEL, VIDEO], capture_output=True, text=True, timeout=300)
    if out.returncode:
        pytest.skip("rcdl is not importable here: " + out.stderr.strip().splitlines()[-1])
    # (the hardware libraries print their versions on the same stream: only the marked lines count)
    return [[tuple(float(x) for x in d.split(",")) for d in line[4:].split(";") if d]
            for line in out.stdout.splitlines() if line.startswith("DET ")]


# A recorder's frame numbers. The source's frame references (rcdl_msgs/FrameRef on image/rcdl;
# reading them takes no buffer) number its frames from 1, and a node's results carry their frame's
# header: the stamp says which reference is theirs. The source counts the recorder's subscription
# as one that takes its frames, and would start without waiting for the node: ready() says when the
# node is there too (`takers`: its subscriptions to the frames; `outputs`: the topics it publishes).
FRAME_NUMBERS = r"""
import sys, time, rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rcdl_msgs.msg import FrameRef
qos = QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE)
numbers = {}
def stamp(m):
    return (m.header.stamp.sec, m.header.stamp.nanosec)
def number(s):
    return numbers.get(s, 0)
def follow_frames(n):
    n.create_subscription(FrameRef, "image/rcdl", lambda m: numbers.__setitem__(stamp(m), m.token), qos)
def ready(n, takers, outputs):
    t = time.monotonic()
    while n.count_subscribers("image/rcdl") < 1 + takers or min(n.count_publishers(o) for o in outputs) < 1:
        if time.monotonic() - t > 60:
            print("not ready", flush=True)
            sys.exit()
        rclpy.spin_once(n, timeout_sec=0.1)
    print("ready", flush=True)
"""

# The detections, each with its frame's number.
RECORDER = FRAME_NUMBERS + r"""
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray
rclpy.init()
n = Node("recorder")
lines = []
def cb(m):
    out = []
    for d in m.detections:
        h = d.results[0].hypothesis
        x1 = d.bbox.center.position.x - d.bbox.size_x / 2
        y1 = d.bbox.center.position.y - d.bbox.size_y / 2
        out.append(f"{h.class_id},{h.score:.5f},{x1:.2f},{y1:.2f},{x1 + d.bbox.size_x:.2f},{y1 + d.bbox.size_y:.2f}")
    lines.append((stamp(m), ";".join(out)))
follow_frames(n)
n.create_subscription(Detection2DArray, "detections", cb, qos)
ready(n, 1, ["detections"])
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.2)
print("\n".join(f"{number(s)} {l}" for s, l in lines))
"""


def _remux(src, dst):
    """The same video in another container (the `ffmpeg` program, copying the stream)."""
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-c", "copy", dst], check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f"no ffmpeg program to make a {os.path.splitext(dst)[1]} file: {e}")
    return dst


@needs_assets
@pytest.mark.parametrize("container", ["", ".mp4", ".mkv"])
def test_the_detector_node_gives_the_librarys_results(container, tmp_path):
    """From the elementary stream, and from the same video in a container (read by libavformat)."""
    video = _remux(VIDEO, str(tmp_path / ("v" + container))) if container else VIDEO
    _detector_matches_the_library(video)


@needs_assets
def test_a_detector_with_frames_in_flight_gives_the_same_results_in_order():
    """contexts:=3: three NPU contexts, frames overlapping; each frame's detections are still the
    library's, and they come out in the frames' order."""
    _detector_matches_the_library(VIDEO, ["-p", "contexts:=3"])


def _detector_matches_the_library(video, params=()):
    ref = _reference()
    assert len(ref) > 20 and sum(len(f) for f in ref) > 20, "the test stream needs objects in it"
    with tempfile.TemporaryFile("w+") as log:
        det = _start(["ros2", "run", "rcdl_ros", "detector", "--ros-args", "-p", f"model:={MODEL}", "-p", "labels:=ids",
                      "-p", "report_period:=0.0", *params], log)
        rec = subprocess.Popen([sys.executable, "-c", RECORDER, str(len(ref) / 15.0 + 10)], stdout=subprocess.PIPE,
                               text=True)
        said = rec.stdout.readline().strip()
        ready = said == "ready"
        if ready:
            src = subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={video}",
                                  "-p", "fps:=15.0", "-p", "loop:=false", "-p", "exit_at_end:=true"],
                                 capture_output=True, text=True, timeout=len(ref) / 15.0 + 30)
        out = rec.communicate(timeout=60)[0]
        _stop(det)
        log.seek(0)
        assert ready, f"the recorder: {said or 'nothing'}; the detector:\n" + log.read()[-3000:]
    got = [(int(n), [tuple(float(x) for x in d.split(",")) for d in dets.split(";") if d])
           for n, _, dets in (line.partition(" ") for line in out.splitlines() if line)]
    result, _ = _by_frame(got, len(ref), 15.0, 3, src.stdout + src.stderr)
    def same(a, b):
        return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) < 1e-4 and
                                        max(abs(p - q) for p, q in zip(x[2:], y[2:])) < 0.02 for x, y in zip(a, b))
    wrong = [f for f in result if f >= len(ref) or not same(result[f], ref[f])]
    assert not wrong, f"{len(result)} frames against {len(ref)}: frames {wrong[:8]} differ, the first: " \
                      f"{result[wrong[0]]} against {ref[wrong[0]] if wrong[0] < len(ref) else 'no frame'}"


def _by_frame(got, total, fps, later, text):
    """The results by their frame in the video (from 0), from `got`: (number, result) in the order they
    came, numbered by their frame at the source from 1 (0: none); and how many came before those without
    a number. They must have come in the frames' order, and few of the video's `total` frames may be
    missing.

    Frames are lost on the way (the transport waits for no subscriber): at the start the first one or two,
    sent before the node's channel was up, or a few more when the source finds the recorder's subscription
    before the node's; later, now and then one when the board is busy (up to `later`). When the source
    finds the node's first, the recorder misses the first references: the results for those frames come
    without a number, and are left out. Up to a second of frames may go so at the start (three at least)."""
    assert got, "no results came\n" + text
    unnumbered = next((i for i, (k, _) in enumerate(got) if k), len(got))
    got = got[unnumbered:]
    assert got, "no result came with its frame's number\n" + text
    numbers = [k - 1 for k, _ in got]
    assert -1 not in numbers, f"results without their frame's number after the first with one: {numbers[:10]}"
    assert numbers == sorted(set(numbers)), f"results out of the frames' order: {numbers}"
    lost = total - numbers[0] - len(got)
    assert numbers[0] <= max(3, fps) and lost <= later, \
        f"the first numbered result is frame {numbers[0]}'s, and {lost} frames after it did not come\n" + text
    return dict(zip(numbers, (r for _, r in got))), unnumbered


READER = r"""
import sys, time, rclpy
from rclpy.node import Node
from rcdl_ros.frames import FrameSubscriber
rclpy.init()
n = Node("reader")
seen = []
def on_frame(frame):
    with frame:
        a = frame.numpy()
        seen.append((frame.width, frame.height, frame.format, int(a[: frame.height, : frame.width].mean())))
sub = FrameSubscriber(n, "image", on_frame)
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.2)
print(len(seen), sub.missed, *seen[len(seen) // 2])
"""

LIVE_READER = r"""
import sys, time, rclpy
from rclpy.node import Node
from rcdl_ros.frames import FrameSubscriber
rclpy.init()
n = Node("reader")
seen = []
def on_frame(frame):
    with frame:
        seen.append((time.monotonic(), frame.width, frame.height, frame.yuv_range, frame.yuv_matrix))
sub = FrameSubscriber(n, "image", on_frame)
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]) and len(seen) < int(sys.argv[2]):
    rclpy.spin_once(n, timeout_sec=0.2)
rate = (len(seen) - 1) / (seen[-1][0] - seen[0][0]) if len(seen) > 1 else 0
print(len(seen), sub.missed, "%.1f" % rate, *(seen[-1][1:] if seen else ()))
"""


def _read_live(url, frames, seconds):
    """video_source on a live URL; a reader in another process counts its frames."""
    rd = subprocess.Popen([sys.executable, "-c", LIVE_READER, str(seconds), str(frames)], stdout=subprocess.PIPE,
                          text=True)
    with tempfile.TemporaryFile("w+") as log:
        src = _start(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={url}"], log)
        try:
            out = rd.communicate(timeout=seconds + 30)[0].split()
        finally:
            _stop(src)
        log.seek(0)
        return out, log.read()


@needs_assets
def test_a_live_stream_is_published_as_it_arrives(tmp_path):
    """A network stream (here MPEG-TS over TCP from the ffmpeg program, in real time): its frames
    reach a subscriber in another process at the stream's own rate, and with them what the stream
    says of its colours."""
    ts = _remux(VIDEO, str(tmp_path / "v.ts"))
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen(["ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", ts, "-c", "copy", "-f", "mpegts",
                            f"tcp://127.0.0.1:{port}?listen=1"], start_new_session=True)
    try:
        time.sleep(1)
        out, log = _read_live(f"tcp://127.0.0.1:{port}", 60, 20)
    finally:
        os.killpg(srv.pid, signal.SIGKILL)
        srv.wait()
    assert len(out) >= 3 and int(out[0]) >= 60 and int(out[1]) <= 2, log
    assert 18 < float(out[2]) < 40, out  # (the file's 25-30 fps, as the server sends it)
    assert out[5] in ("full", "studio", "auto") and out[6] in ("bt601", "bt709", "auto")


RTSP = os.environ.get("RCDL_TEST_RTSP", "")


@pytest.mark.skipif(not RTSP, reason="set RCDL_TEST_RTSP to an RTSP camera's URL")
def test_an_rtsp_camera_is_a_video_source():
    out, log = _read_live(RTSP, 45, 25)
    assert len(out) >= 3 and int(out[0]) >= 45 and int(out[1]) <= 2, "frames, missed: " + " ".join(out[:2])
    assert float(out[2]) > 5 and int(out[3]) > 0 and int(out[4]) > 0


@needs_assets
def test_a_python_node_reads_frames_without_a_copy():
    rd = subprocess.Popen([sys.executable, "-c", READER, "12"], stdout=subprocess.PIPE, text=True)
    time.sleep(4)
    subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p", "loop:=false", "-p", "exit_at_end:=true"],
                   capture_output=True, timeout=60)
    count, missed, w, h, fmt, mean = rd.communicate(timeout=30)[0].split()
    assert int(count) > 20 and int(missed) <= 2
    assert int(w) > 0 and int(h) > 0 and fmt == "NV12" and 0 < int(mean) < 255


@needs_assets
@pytest.mark.parametrize("separate", ["false", "true"])
def test_the_launch_files_graph_runs_in_one_process_and_in_four(separate, tmp_path):
    out = tmp_path / "out.h264"
    with tempfile.TemporaryFile("w+") as log:
        p = _start(["ros2", "launch", "rcdl_ros", "detect.launch.py", f"video:={VIDEO}", f"model:={MODEL}",
                    f"output:={out}", f"separate:={separate}"], log)
        time.sleep(14)
        _stop(p)
        log.seek(0)
        text = log.read()
    # No node may crash, at work or on its way out (an exit by the interrupt itself is not a crash).
    crashed = [l for l in text.splitlines() if "what()" in l or "Assertion" in l or
               ("process has died" in l and "exit code -2," not in l)]
    assert not crashed, "\n".join(crashed) + "\n" + text[-1500:]
    assert out.stat().st_size > 100_000  # several seconds of encoded video
    check = subprocess.run([sys.executable, "-c", "import sys, rcdl\nprint(sum(1 for _ in rcdl.decode_video(sys.argv[1])))",
                            str(out)], capture_output=True, text=True, timeout=120)
    if check.returncode == 0:
        assert int(check.stdout.split()[-1]) > 100


# --- the other vision nodes: each node's results are the library's own, frame by frame ---------------------------

MODELS = os.environ.get("RCDL_ROS_MODELS") or (os.path.dirname(MODEL) if MODEL else "")

TASKS = {  # task: (node, model, extra parameters, result topic, the library's own task in Python)
    "segment": ("segmenter", "yolov8n-seg_rk3588.rnpu", [], "detections", "rcdl.InstanceSegmenter(e)"),
    "pose": ("pose_estimator", "yolov8n-pose_rk3588.rnpu", [], "poses", "rcdl.PoseEstimator(e)"),
    "depth": ("depth_estimator", "depth_anything_v2_vits_308_rk3588.rnpu", ["resolution:=source"], "depth",
              "rcdl.DepthEstimator(e)"),
    "track": ("tracker", "yolo11n_rk3588.rnpu", [], "tracks", "rcdl.TrackingPipeline(e)"),
    "classify": ("classifier", "yolo26n-cls_rk3588.rnpu", ["apply_softmax:=false"], "classification",
                 "rcdl.Classifier(e, apply_softmax=False)"),
}

# One line a frame, the same from the library's results and from a node's messages.
FORMAT = r"""
import hashlib
import numpy as np
def box(x1, y1, x2, y2):
    return f"{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f}"
def line(task, r, frame=None):
    if task in ("segment", "detr_seg"):
        union = 0
        if r:
            u = np.zeros((frame.height, frame.width), bool)
            for m in r:
                u[m.mask_y0:m.mask_y0 + m.mask_h, m.mask_x0:m.mask_x0 + m.mask_w] |= m.mask.astype(bool)
            union = int(u.sum())
        return f"{union}|" + ";".join(f"{m.class_id},{m.score:.5f}," + box(m.x1, m.y1, m.x2, m.y2) for m in r)
    if task == "pose":
        return ";".join(f"{p.box.score:.5f}," + box(p.box.x1, p.box.y1, p.box.x2, p.box.y2) + "," +
                        ",".join(f"{k.x:.2f},{k.y:.2f},{k.score:.3f}" for k in p.keypoints) for p in r)
    if task in ("depth", "stereo"):
        a = np.ascontiguousarray(r.data, dtype=np.float32)
        return f"{a.shape[1]}x{a.shape[0]} {hashlib.sha1(a.tobytes()).hexdigest()} {a.mean():.6f}"
    if task == "track":
        return ";".join(f"{t.track_id},{t.class_id},{t.score:.5f}," + box(t.x1, t.y1, t.x2, t.y2) for t in r)
    if task == "classify":
        return ";".join(f"{c.class_id},{c.score:.5f}" for c in r)
    if task == "semantic":
        lab = np.asarray(r.labels)
        a = np.where((lab < 0) | (lab > 254), 255, lab).astype(np.uint8)
        return f"{a.shape[1]}x{a.shape[0]} {hashlib.sha1(a.tobytes()).hexdigest()}"
    if task == "obb":
        return ";".join(f"{d.class_id},{d.score:.5f},{d.rrect.cx:.2f},{d.rrect.cy:.2f},{d.rrect.w:.2f},{d.rrect.h:.2f},"
                        f"{d.rrect.angle:.3f}" for d in r)
    if task == "face":
        return ";".join(f"{d.score:.5f}," + box(d.x1, d.y1, d.x2, d.y2) + "," +
                        ",".join(f"{x:.2f},{y:.2f}" for x, y in d.landmarks) for d in r)
    if task == "detr":
        return ";".join(f"{d.class_id},{d.score:.5f}," + box(d.x1, d.y1, d.x2, d.y2) for d in r)
    if task == "ocr":
        return ";".join(f"{l.text}|{l.score:.3f}|{b.score:.3f}|" + ",".join(f"{v:.1f}" for v in np.asarray(b.pts))
                        for b, l in r)
"""

REFERENCE = FORMAT + r"""
import sys, rcdl
task, model, video, which = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
keep = None if which == "all" else {int(i) for i in which.split(",")}
e = rcdl.Engine(model)
t = eval(sys.argv[5])
def read_text(t, f):
    # (the library's own way, as its model card shows it: each line cut out of the frame, turned upright, read)
    import cv2
    det, rec = t
    boxes = sorted(det.process_frame(f), key=lambda b: (b.y1, b.x1))
    if not boxes:
        return []
    bgr, _ = rcdl.cvt_color(f.to_numpy(), "nv12", "bgr888")
    out = []
    for b in boxes:
        pts = np.asarray(b.pts, np.float32).reshape(4, 2)
        w = int(round(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[3] - pts[2]))))
        h = int(round(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        crop = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(pts, dst), (max(w, 1), max(h, 1)))
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            continue
        l = rcdl.recognize_text(rec, crop, "bgr888")
        if l.text:
            out.append((b, l))
    return out
for i, f in enumerate(rcdl.decode_video(video)):
    if keep is not None and i not in keep:
        continue
    if task == "classify":
        r = t.classify_frame(f)
    elif task == "stereo":
        nv = f.to_numpy()
        r = rcdl.match_stereo(t, nv, nv, "nv12")
    elif task == "ocr":
        r = read_text(t, f)
    else:
        r = t.process_frame(f)
    print("RES " + line(task, r, f))
"""

# The node's messages, as the library's results would print, each with its frame's number.
NODE_RECORDER = FORMAT + FRAME_NUMBERS + r"""
import types
from rclpy.node import Node
task, topic, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
ns = types.SimpleNamespace
lines, masks = [], {}
def det_box(d):
    x1 = d.bbox.center.position.x - d.bbox.size_x / 2
    y1 = d.bbox.center.position.y - d.bbox.size_y / 2
    return x1, y1, x1 + d.bbox.size_x, y1 + d.bbox.size_y
def on(m):
    if task in ("segment", "detr_seg"):
        r = [ns(class_id=int(d.results[0].hypothesis.class_id), score=d.results[0].hypothesis.score,
                x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for d in m.detections for b in [det_box(d)]]
        lines.append((stamp(m), r))
    elif task == "pose":
        r = [ns(box=ns(score=p.detection.results[0].hypothesis.score, x1=b[0], y1=b[1], x2=b[2], y2=b[3]),
                keypoints=p.keypoints) for p in m.poses for b in [det_box(p.detection)]]
        lines.append((stamp(m), line(task, r)))
    elif task == "depth":
        a = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
        lines.append((stamp(m), line(task, ns(data=a))))
    elif task == "track":
        r = [ns(track_id=int(d.id), class_id=int(d.results[0].hypothesis.class_id), score=d.results[0].hypothesis.score,
                x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for d in m.detections for b in [det_box(d)]]
        lines.append((stamp(m), line(task, r)))
    elif task == "classify":
        lines.append((stamp(m), line(task, [ns(class_id=int(h.class_id), score=h.score) for h in m.results])))
    elif task == "semantic":
        lines.append((stamp(m), line(task, ns(labels=np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width)))))
    elif task == "obb":
        r = [ns(class_id=int(d.results[0].hypothesis.class_id), score=d.results[0].hypothesis.score,
                rrect=ns(cx=d.bbox.center.position.x, cy=d.bbox.center.position.y, w=d.bbox.size_x, h=d.bbox.size_y,
                         angle=d.bbox.center.theta)) for d in m.detections]
        lines.append((stamp(m), line(task, r)))
    elif task == "face":
        r = [ns(score=p.detection.results[0].hypothesis.score, x1=b[0], y1=b[1], x2=b[2], y2=b[3],
                landmarks=[(k.x, k.y) for k in p.keypoints]) for p in m.poses for b in [det_box(p.detection)]]
        lines.append((stamp(m), line(task, r)))
    elif task == "detr":
        r = [ns(class_id=int(d.results[0].hypothesis.class_id), score=d.results[0].hypothesis.score,
                x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for d in m.detections for b in [det_box(d)]]
        lines.append((stamp(m), line(task, r)))
    elif task == "ocr":
        r = [(ns(score=l.box_score, pts=list(l.corners)), ns(text=l.text, score=l.score)) for l in m.lines]
        lines.append((stamp(m), line(task, r)))
    elif task == "stereo":
        a = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
        lines.append((stamp(m), line(task, ns(data=a))))
def on_mask(m):
    masks[stamp(m)] = int(np.count_nonzero(np.frombuffer(bytes(m.data), np.uint8)))
from vision_msgs.msg import Detection2DArray, Classification
from sensor_msgs.msg import Image
from rcdl_msgs.msg import PoseDetectionArray, TextLineArray
kind = {"segment": Detection2DArray, "pose": PoseDetectionArray, "depth": Image, "track": Detection2DArray,
        "classify": Classification, "semantic": Image, "obb": Detection2DArray, "face": PoseDetectionArray,
        "detr": Detection2DArray, "detr_seg": Detection2DArray, "ocr": TextLineArray, "stereo": Image}[task]
rclpy.init()
n = Node("recorder")
follow_frames(n)
n.create_subscription(kind, topic, on, qos)
outputs = [topic]
if task in ("segment", "detr_seg"):
    n.create_subscription(Image, "mask", on_mask, qos)
    outputs.append("mask")
ready(n, 2 if task == "stereo" else 1, outputs)  # (stereo: a subscription for each eye)
t = time.monotonic()
while time.monotonic() - t < seconds:
    rclpy.spin_once(n, timeout_sec=0.2)
for s, r in lines:
    if task in ("segment", "detr_seg"):
        r = f"{masks.get(s, -1)}|" + ";".join(f"{m.class_id},{m.score:.5f}," + box(m.x1, m.y1, m.x2, m.y2) for m in r)
    print(f"RES {number(s)} " + r)
"""


def _task_reference(task, model, make, video, frames=None):
    """The library's result line on each frame of `video`; with `frames`, by frame, on those frames
    alone, one after another (what a tracker that missed the others saw)."""
    out = subprocess.run([sys.executable, "-c", REFERENCE, task, os.path.join(MODELS, model), video,
                          "all" if frames is None else ",".join(map(str, frames)), make],
                         capture_output=True, text=True, timeout=600)
    if out.returncode:
        pytest.skip("rcdl is not importable here: " + (out.stderr.strip().splitlines() or ["?"])[-1])
    lines = [l[4:] for l in out.stdout.splitlines() if l.startswith("RES ")]
    return lines if frames is None else dict(zip(frames, lines))


def _close(a, b):
    """Two result lines alike: the same words, numbers within the messages' rounding (float64 centre and size)."""
    if a == b:
        return True
    pa, pb = a.replace("|", ";").replace(" ", ";").split(";"), b.replace("|", ";").replace(" ", ";").split(";")
    if len(pa) != len(pb):
        return False
    for x, y in zip(pa, pb):
        fx, fy = x.split(","), y.split(",")
        if len(fx) != len(fy):
            return False
        for u, v in zip(fx, fy):
            if u == v:
                continue
            try:
                if abs(float(u) - float(v)) > 0.021:
                    return False
            except ValueError:
                return False
    return True


needs_models = pytest.mark.skipif(not (os.path.isfile(VIDEO) and os.path.isdir(MODELS)),
                                  reason="set RCDL_ROS_VIDEO and RCDL_ROS_MODEL (or RCDL_ROS_MODELS)")


def _compare_with_library(task, node, model, params, topic, make, video, fps, remaps=(), stateful=False):
    """Plays `video` to `node` and checks that every frame's result is the library's own on that frame."""
    ref = _task_reference(task, model, make, video)
    assert len(ref) > 20
    args = ["ros2", "run", "rcdl_ros", node, "--ros-args", "-p", f"model:={os.path.join(MODELS, model)}",
            "-p", "report_period:=0.0"]
    for p in params:
        args += ["-p", p]
    for r in remaps:
        args += ["-r", r]
    with tempfile.TemporaryFile("w+") as log:
        proc = _start(args, log)
        rec = subprocess.Popen([sys.executable, "-c", NODE_RECORDER, task, topic, str(len(ref) / fps + 12)],
                               stdout=subprocess.PIPE, text=True)
        said = rec.stdout.readline().strip()
        if said == "ready":
            subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={video}", "-p",
                            f"fps:={fps}", "-p", "loop:=false", "-p", "exit_at_end:=true"], capture_output=True,
                           text=True, timeout=len(ref) / fps + 30)
        out = rec.communicate(timeout=120)[0]
        _stop(proc)
        log.seek(0)
        text = log.read()
    assert said == "ready", f"the recorder: {said or 'nothing'}; the node:\n" + text[-3000:]
    got = [(int(k), r) for k, _, r in (l[4:].partition(" ") for l in out.splitlines() if l.startswith("RES "))]
    result, unnumbered = _by_frame(got, len(ref), fps, 4, text[-2000:])
    if stateful:  # (a tracker's state depends on every frame it saw: its reference sees the same frames;
        #            those of the results without a number are the ones right before the first numbered)
        first = min(result)
        r = _task_reference(task, model, make, video,
                            frames=list(range(max(0, first - unnumbered), first)) + list(result))
    else:
        r = dict(enumerate(ref))
    wrong = [f for f in result if f not in r or not _close(result[f], r[f])]
    assert not wrong, f"{len(result)} frames against {len(ref)}: frames {wrong[:8]} differ, the first:\n" \
                      f"{result[wrong[0]][:300]}\nagainst\n{r.get(wrong[0], 'no frame')[:300]}"
    return ref


@needs_models
@pytest.mark.parametrize("task", list(TASKS))
def test_each_vision_node_gives_the_librarys_results(task):
    node, model, extra, topic, make = TASKS[task]
    if not os.path.isfile(os.path.join(MODELS, model)):
        pytest.skip(f"{model} is not in {MODELS}")
    params = list(extra)
    if task != "classify":  # (a classifier without a label file gives numbers anyway)
        params.append("labels:=ids")
    # (a rate every node keeps up with: depth at the frame's own size is a 3.7 MB message a 720p frame)
    _compare_with_library(task, node, model, params, topic, make, VIDEO, 4.0 if task == "depth" else 10.0,
                          stateful=task == "track")


# The tracker's predictions, and the overlay's paths and counts: what the messages and pictures must be like.
TRACK_LUMA = r"""
def luma(m):
    # NV12 and NV21 carry chroma after the height rows of luma. Only compare visible luma.
    assert m.encoding in ("nv12", "nv21") and 0 < m.width <= m.step and m.height > 0
    assert len(m.data) == (m.height + m.height // 2) * m.step
    y = np.frombuffer(m.data, np.uint8, count=m.height * m.step).reshape(m.height, m.step)
    return y[:, :m.width].copy()
"""

TRACK_EXTRAS = TRACK_LUMA + r"""
import sys, time
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcdl_msgs.msg import TrackCounts
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
rclpy.init()
n = Node("recorder")
qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
us = lambda m: m.header.stamp.sec * 1000000 + m.header.stamp.nanosec // 1000
tracks, ahead, pictures, plain, counts = {}, {}, {}, {}, []
def keep(d):
    def on(m):
        if len(d) < 25:
            d[us(m)] = luma(m), m.encoding
    return on
n.create_subscription(Detection2DArray, "tracks", lambda m: tracks.__setitem__(us(m), m), qos)
if sys.argv[1] == "predict":
    n.create_subscription(Detection2DArray, "predicted_tracks", lambda m: ahead.__setitem__(us(m), m), qos)
else:
    n.create_subscription(Image, "overlay/image", keep(pictures), qos)
    n.create_subscription(Image, "image", keep(plain), qos)
    n.create_subscription(TrackCounts, "track_counts", counts.append, latched)
t = time.monotonic()
while time.monotonic() - t < 60 and not (len(tracks) > 80 and (len(ahead) > 80 or len(pictures) >= 25)):
    rclpy.spin_once(n, timeout_sec=0.2)
box = lambda d: np.array([d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y])
if sys.argv[1] == "predict":
    AHEAD = 200000
    assert len(ahead) > 40, (len(tracks), len(ahead))
    moved, off = [], []
    for at, m in ahead.items():
        now = {d.id: d for d in tracks[min(tracks, key=lambda k: abs(k - (at - AHEAD)))].detections}
        assert min(abs(k - (at - AHEAD)) for k in tracks) <= 1
        assert len(m.detections) == len({d.id for d in m.detections}) and {d.id for d in m.detections} <= set(now)
        later = min(tracks, key=lambda k: abs(k - at))
        then = {d.id: d for d in tracks[later].detections} if abs(later - at) < 20000 else {}
        for d in m.detections:
            assert d.results[0].hypothesis == now[d.id].results[0].hypothesis
            if d.id in then:
                a, b, c = box(now[d.id])[:2], box(then[d.id])[:2], box(d)[:2]
                moved.append(np.linalg.norm(b - a))
                off.append(np.linalg.norm(b - c))
    assert len(off) > 50, len(off)
    print("MOVED", np.mean(moved), "OFF", np.mean(off))
    assert np.mean(off) < np.mean(moved)       # (nearer to where they go than where they were)
else:
    both = sorted(set(pictures) & set(plain))
    assert both and counts, (len(pictures), len(plain), len(counts))
    c, = counts[-1].lines
    assert c.name == "line" and counts[-1].zones[0].name == "zone"
    for k in both[-3:]:
        (a, e), (b, f) = pictures[k], plain[k]
        assert e == f and a.shape == b.shape
        y, w = int(c.a.y), a.shape[1]
        changed = (np.abs(a[y].astype(int) - b[y]) > 20)
        assert changed.mean() > 0.5, changed.mean()   # the line, over the whole width
        assert (np.abs(a[2:8].astype(int) - b[2:8]) > 20).mean() < 0.2  # and not everything
print("FINE")
"""


@needs_models
@pytest.mark.parametrize("what", ["predict", "draw"])
def test_the_tracker_s_predictions_and_what_the_overlay_draws(what):
    model = os.path.join(MODELS, TASKS["track"][1])
    if not os.path.isfile(model):
        pytest.skip(f"{model} is not there")
    args = ["ros2", "launch", "rcdl_ros", "vision.launch.py", "task:=track", f"model:={model}", f"video:={VIDEO}", "fps:=10.0"]
    args += ["extra:=use_stamps=true,predict_ahead=0.2"] if what == "predict" else \
        ["overlay:=true", "paths:=true", "line:=0,200,10000,200", "zone:=100,100,300,100,300,300"]
    with tempfile.TemporaryFile("w+") as log:
        p = _start(args, log)
        out = subprocess.run([sys.executable, "-c", TRACK_EXTRAS, what], capture_output=True, text=True, timeout=120)
        _stop(p)
        log.seek(0)
        assert "FINE" in out.stdout, out.stdout + out.stderr[-3000:] + log.read()[-3000:]


def test_overlay_recorder_reads_only_the_visible_luma():
    """No board needed. Include row padding and the chroma plane in the recorder's input."""
    import numpy as np
    from sensor_msgs.msg import Image

    scope = {"np": np}
    exec(TRACK_LUMA, scope)
    for encoding in ("nv12", "nv21"):
        m = Image(encoding=encoding, width=4, height=2, step=6, data=bytes(range(18)))
        y = scope["luma"](m)
        assert y.tolist() == [[0, 1, 2, 3], [6, 7, 8, 9]]
        m.data.pop()
        with pytest.raises(AssertionError):
            scope["luma"](m)


# --- the rest of the tasks, on streams made from the repository's pictures ---------------------------------------
#
# (set RCDL_ROS_DATA to the repository's data/ directory; by default it is next to the models')

DATA = os.environ.get("RCDL_ROS_DATA") or (os.path.join(MODELS, os.pardir, "data") if MODELS else "")

MKVIDEO = r"""
import sys, cv2, numpy as np, rcdl
out, W, H, N = sys.argv[1], 1280, 720, int(sys.argv[2])
paths = sys.argv[3:]
enc = rcdl.VideoEncoder(W, H, codec="h264", format="bgr888", fps=30, bitrate_kbps=8000)
with open(out, "wb") as f:
    def drain(final=False):
        while True:
            p = enc.flush() if final else enc.receive(5)
            if not p:
                break
            f.write(p)
    k = 0
    for path in paths:
        img = cv2.imread(path)
        s = max((W + 80) / img.shape[1], (H + 80) / img.shape[0])
        big = cv2.resize(img, None, fx=s, fy=s)
        n = N // len(paths)
        for i in range(n):  # (a slow pan over the picture)
            x = int((big.shape[1] - W) * i / n); y = int((big.shape[0] - H) * i / n)
            frame = np.ascontiguousarray(big[y:y + H, x:x + W])
            while not enc.feed(frame, W, H, "bgr888", pts_us=k * 33333):
                drain()
            drain()
            k += 1
    enc.feed_end_of_stream()
    for _ in range(50):
        drain(True)
"""
_STREAMS = {}


def _stream(*pictures, frames=48):
    """A 1280x720 H.264 stream panning over pictures of the repository (made once per session)."""
    if pictures not in _STREAMS:
        paths = [os.path.join(DATA, p) for p in pictures]
        if not DATA or not all(os.path.isfile(p) for p in paths):
            pytest.skip(f"{', '.join(pictures)}: not in {DATA or '(no RCDL_ROS_DATA)'}")
        out = os.path.join(tempfile.mkdtemp(prefix="rcdl_ros_"), "stream.h264")
        r = subprocess.run([sys.executable, "-c", MKVIDEO, out, str(frames)] + paths, capture_output=True, text=True,
                           timeout=180)
        if r.returncode or not os.path.isfile(out):
            pytest.skip("cannot make a test stream: " + (r.stderr.strip().splitlines() or ["?"])[-1])
        _STREAMS[pictures] = out
    return _STREAMS[pictures]


MORE = {  # task: (node, model, parameters ({m}: the models, {d}: the data), result topic, the library's own task,
    #              the pictures of the stream (none: RCDL_ROS_VIDEO), frames a second)
    "semantic": ("semantic_segmenter", "ppseg_rk3588.rnpu", [], "labels", "rcdl.Segmenter(e)",
                 ("images/cityscapes.png",), 10.0),
    "obb": ("obb_detector", "yolov8n-obb_rk3588.rnpu", ["labels:=ids"], "detections", "rcdl.ObbDetector(e)",
            ("images/obb.jpg",), 10.0),
    "face": ("face_detector", "retinaface_rk3588.rnpu", [], "faces", "rcdl.FaceDetector(e)", None, 10.0),
    # (RF-DETR in fp16 takes over 100 ms a frame, a page of text a few hundred: slow streams for those)
    "detr": ("detector", "rfdetr_nano_384_fp16.rnpu", ["decoder:=detr", "score_threshold:=0.5", "labels:=ids"],
             "detections", "rcdl.DetrDetector(e)", ("images/bus.jpg", "images/zidane.jpg"), 4.0),
    "detr_seg": ("segmenter", "rfdetr_seg_nano_312_fp16.rnpu", ["decoder:=detr", "score_threshold:=0.5",
                                                                "labels:=ids"],
                 "detections", "rcdl.DetrSegmenter(e)", ("images/bus.jpg", "images/zidane.jpg"), 4.0),
    "ocr": ("text_reader", "ppocrv4_det_rk3588.rnpu",
            ["recognition_model:={m}/ppocrv4_rec_rk3588.rnpu", "dictionary:={d}/ppocr_keys_v1_6625.txt"], "text",
            "(rcdl.TextDetector(e), rcdl.TextRecognizer(rcdl.Engine('{m}/ppocrv4_rec_rk3588.rnpu'), "
            "'{d}/ppocr_keys_v1_6625.txt'))", ("images/ocr.jpg",), 1.5),
    "stereo": ("stereo_matcher", "las2_s_640x384_fp16.rnpu", [], "disparity", "rcdl.StereoMatcher(e)",
               ("stereo/stereo_left.jpg",), 3.0),
}


@needs_models
@pytest.mark.parametrize("task", list(MORE))
def test_each_further_vision_node_gives_the_librarys_results(task):
    node, model, params, topic, make, pictures, fps = MORE[task]
    where = {"m": MODELS, "d": DATA}
    params = [p.format(**where) for p in params]
    make = make.format(**where)
    for f in [model] + [p.split(":=", 1)[1] for p in params if p.endswith((".rnpu", ".rknn", ".txt"))]:
        if not os.path.isfile(f if os.path.isabs(f) else os.path.join(MODELS, f)):
            pytest.skip(f"{f}: not there")
    video = _stream(*pictures) if pictures else VIDEO
    # (stereo: the same frame as both eyes, the node pairs them by their stamps)
    remaps = ["left/image:=image", "left/image/rcdl:=image/rcdl", "right/image:=image",
              "right/image/rcdl:=image/rcdl"] if task == "stereo" else []
    ref = _compare_with_library(task, node, model, params, topic, make, video, fps, remaps)
    if task in ("face", "ocr", "obb", "detr", "detr_seg"):
        assert sum(1 for l in ref if l.strip("0|")) > len(ref) // 2, "the stream should show what the model finds"


# --- lifecycle, remapping, compressed images, a face gallery ----------------------------------------------------

COUNT = r"""
import sys, time, rclpy, importlib
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
pkg, name = sys.argv[1].split("/")
kind = getattr(importlib.import_module(pkg + ".msg"), name)
rclpy.init()
n = Node("count")
got = []
n.create_subscription(kind, sys.argv[2], got.append, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[3]):
    rclpy.spin_once(n, timeout_sec=0.1)
print("COUNT", len(got), sum(len(getattr(m, "detections", [])) for m in got))
"""


def _count(kind, topic, seconds):
    out = subprocess.run([sys.executable, "-c", COUNT, kind, topic, str(seconds)], capture_output=True, text=True,
                         timeout=seconds + 30)
    m = re.search(r"COUNT (\d+) (\d+)", out.stdout)
    assert m, out.stdout + out.stderr
    return int(m[1]), int(m[2])


def _lifecycle(node, *transition):
    # (without the ros2 daemon: one left running from another environment may not see this test's nodes)
    # (and with time to find the node: discovery on a busy board can take more than the default half second)
    cmd = ["ros2", "lifecycle", "get", "--no-daemon", "--spin-time", "5", node] if transition[0] == "get" else \
        ["ros2", "lifecycle", "set", "--no-daemon", "--spin-time", "5", node, transition[0]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return out.stdout.strip() + out.stderr.strip()


@needs_assets
def test_a_node_with_autostart_off_waits_for_its_lifecycle_transitions():
    with tempfile.TemporaryFile("w+") as log:
        det = _start(["ros2", "run", "rcdl_ros", "detector", "--ros-args", "-p", f"model:={MODEL}", "-p",
                      "autostart:=false", "-p", "report_period:=0.0"], log)
        src = _start(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p",
                      "fps:=15.0", "-p", "wait_for_subscribers:=false"], log)
        try:
            state = lambda: (_lifecycle("/detector", "get").split() or ["?"])[0]  # noqa: E731
            t = time.monotonic()
            while state() not in ("unconfigured", "inactive", "active") and time.monotonic() - t < 30:
                time.sleep(1)  # (the node is starting)
            assert state() == "unconfigured"
            assert _count("vision_msgs/Detection2DArray", "detections", 3)[0] == 0
            assert "successful" in _lifecycle("/detector", "configure").lower()
            assert state() == "inactive"
            assert _count("vision_msgs/Detection2DArray", "detections", 3)[0] == 0
            assert "successful" in _lifecycle("/detector", "activate").lower()
            assert state() == "active"
            n, boxes = _count("vision_msgs/Detection2DArray", "detections", 4)
            assert n > 30 and boxes > 0  # (15 frames a second)
            assert "successful" in _lifecycle("/detector", "deactivate").lower()
            time.sleep(1)
            assert _count("vision_msgs/Detection2DArray", "detections", 3)[0] == 0
            assert "successful" in _lifecycle("/detector", "activate").lower()
            assert _count("vision_msgs/Detection2DArray", "detections", 3)[0] > 20
            for step in ("deactivate", "cleanup"):  # (cleanup lets go of the model)
                assert "successful" in _lifecycle("/detector", step).lower()
            assert state() == "unconfigured"
            assert "successful" in _lifecycle("/detector", "shutdown").lower()
            assert state() == "finalized"
        finally:
            _stop(det, src)
            log.seek(0)
            text = log.read()
    assert "what()" not in text and "Assertion" not in text, text[-2000:]


def test_a_video_source_still_opening_its_stream_stops_at_once():
    """A stream that never answers (a TCP port that takes the connection and sends nothing):
    video_source waits in the open, up to its timeout (10 s). Neither a deactivation nor Ctrl-C
    waits it out."""
    import socket
    with tempfile.TemporaryFile("w+") as log, socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(64)
        args = ["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p",
                f"path:=tcp://127.0.0.1:{silent.getsockname()[1]}", "-p", "wait_for_subscribers:=false"]
        src = _start(args, log)
        try:
            t = time.monotonic()
            while (_lifecycle("/video_source", "get").split() or ["?"])[0] != "active" and time.monotonic() - t < 60:
                time.sleep(1)  # (the node is starting)
            # (the ros2 program itself takes seconds on a busy board: a deactivation against a query)
            t = time.monotonic()
            _lifecycle("/video_source", "get")
            query = time.monotonic() - t
            t = time.monotonic()
            assert "successful" in _lifecycle("/video_source", "deactivate").lower()
            took = time.monotonic() - t
            assert took < query + 3, (took, query)
        finally:
            os.killpg(src.pid, signal.SIGINT)  # (Ctrl-C: `ros2 run` leaves its node to the terminal's signal)
            try:
                src.wait(timeout=15)
            finally:
                _stop(src)
        # Ctrl-C (to the process group, as a terminal sends it) while it opens
        src = _start(args, log)
        time.sleep(5)
        t = time.monotonic()
        os.killpg(src.pid, signal.SIGINT)
        try:
            src.wait(timeout=30)
        finally:
            _stop(src)
        took = time.monotonic() - t
        log.seek(0)
        text = log.read()
    assert took < 3, (took, text[-2000:])
    assert "what()" not in text, text[-2000:]


PLAIN_CAMERA = r"""
import sys, time, rclpy, rcdl
from rclpy.node import Node
from sensor_msgs.msg import Image
frames = []
for i, f in enumerate(rcdl.decode_video(sys.argv[1])):
    if i % 10 == 0:
        frames.append(rcdl.cvt_color(f.to_numpy(), "nv12", "bgr888")[0])
    if len(frames) == 6:
        break
rclpy.init()
n = Node("plain_camera")
pub = n.create_publisher(Image, "/cam/image_raw", 5)
t, k = time.monotonic(), 0
while time.monotonic() - t < float(sys.argv[2]):
    a = frames[k % len(frames)]
    m = Image(height=a.shape[0], width=a.shape[1], encoding="bgr8", step=a.shape[1] * 3, data=a.tobytes())
    m.header.stamp = n.get_clock().now().to_msg()
    pub.publish(m)
    k += 1
    time.sleep(0.1)
"""


@needs_assets
def test_a_node_takes_a_remapped_plain_camera_topic():
    # A camera driver that is not an RCDL node publishes plain images under its own name: the detector is
    # remapped onto it and takes the plain images (it must look for publishers under the remapped name).
    with tempfile.TemporaryFile("w+") as log:
        cam = _start([sys.executable, "-c", PLAIN_CAMERA, VIDEO, "25"], log)
        det = _start(["ros2", "run", "rcdl_ros", "detector", "--ros-args", "-p", f"model:={MODEL}", "-r",
                      "image:=/cam/image_raw", "-p", "report_period:=1.0"], log)
        try:
            time.sleep(8)
            n, boxes = _count("vision_msgs/Detection2DArray", "detections", 5)
        finally:
            _stop(det, cam)
            log.seek(0)
            text = log.read()
    assert n >= 20 and boxes > 0, text[-2000:]
    assert re.search(r"[1-9]\d* as plain images", text), text[-2000:]


JPEG_CHECK = r"""
import sys, time, rclpy, numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from rcdl_ros.frames import FrameSubscriber
rclpy.init()
n = Node("jpeg_check")
jpegs, frames = [], []
n.create_subscription(CompressedImage, "image/compressed", jpegs.append, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
def on_frame(f):
    with f:
        frames.append((f.width, f.height, f.format, int(f.numpy()[: f.height, : f.width].mean())))
sub = FrameSubscriber(n, "decoded", on_frame)
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.1)
data = bytes(jpegs[len(jpegs) // 2].data)
kb = sum(len(m.data) for m in jpegs) / max(1, len(jpegs)) / 1024
try:  # (a viewer's decoder: libjpeg, through OpenCV, where it is installed)
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    w, h, mean = img.shape[1], img.shape[0], int(img.mean())
except ImportError:
    import rcdl
    f = rcdl.JpegDecoder().decode(data)
    w, h, mean = f.width, f.height, int(f.to_numpy()[: f.height].mean())
print("JPEG", len(jpegs), jpegs[0].format, w, h, mean, f"{kb:.0f}", data[:2].hex(), data[-2:].hex())
print("FRAMES", len(frames), *frames[len(frames) // 2])
"""


@needs_assets
def test_frames_cross_as_jpeg_images_and_come_back_as_frames():
    with tempfile.TemporaryFile("w+") as log:
        procs = [_start(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p",
                         "fps:=15.0"], log),
                 _start(["ros2", "run", "rcdl_ros", "video_encoder", "--ros-args", "-p", "codec:=jpeg"], log),
                 _start(["ros2", "run", "rcdl_ros", "video_decoder", "--ros-args", "-r", "image:=decoded", "-r",
                         "image/rcdl:=decoded/rcdl"], log)]
        try:
            time.sleep(3)
            out = subprocess.run([sys.executable, "-c", JPEG_CHECK, "8"], capture_output=True, text=True, timeout=60)
        finally:
            _stop(*procs)
            log.seek(0)
            text = log.read()
    j = re.search(r"JPEG (\d+) (\S+) (\d+) (\d+) (\d+) (\d+)", out.stdout)
    f = re.search(r"FRAMES (\d+) (\d+) (\d+) (\S+) (\d+)", out.stdout)
    assert j and f, out.stdout + out.stderr + text[-2000:]
    assert int(j[1]) > 60 and j[2] == "jpeg" and 10 < int(j[5]) < 245  # (any viewer decodes them)
    assert out.stdout.split("JPEG", 1)[1].split()[6:8] == ["ffd8", "ffd9"]
    assert int(f[1]) > 60 and f[4] == "NV12" and (j[3], j[4]) == (f[2], f[3])


CLOSING = r"""
import sys, time, rclpy
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from rcdl_ros.frames import FrameSubscriber
data, aud = open(sys.argv[1], "rb").read(), bytes([0, 0, 0, 1, 9])
at = [i for i in range(len(data)) if data.startswith(aud, i)] + [len(data)]
rclpy.init()
n = Node("closing_check")
got = []
def on_frame(f):
    with f:
        got.append(round((f.header.stamp.sec * 1000 + f.header.stamp.nanosec / 1e6) / 40))
sub = FrameSubscriber(n, "decoded", on_frame, depth=50)
pub = n.create_publisher(CompressedImage, "image/compressed_video", QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE))
def spin(secs):
    t = time.monotonic()
    while time.monotonic() - t < secs:
        rclpy.spin_once(n, timeout_sec=0.01)
t = time.monotonic()
while (pub.get_subscription_count() < 1 or n.count_publishers("decoded/rcdl") < 1) and time.monotonic() - t < 20:
    spin(0.1)
spin(1)
for i in range(len(at) - 1):
    m = CompressedImage(format="h264", data=data[at[i]:at[i + 1]])
    m.header.stamp.sec, m.header.stamp.nanosec = (i + 1) * 40 // 1000, (i + 1) * 40 % 1000 * 1000000
    pub.publish(m)
    spin(0.04)
spin(1)
before = len(got)
client = n.create_client(ChangeState, "video_decoder/change_state")
assert client.wait_for_service(timeout_sec=10)
done = client.call_async(ChangeState.Request(transition=Transition(id=Transition.TRANSITION_DEACTIVATE)))
rclpy.spin_until_future_complete(n, done, timeout_sec=20)
spin(2)
# (the first reference only opens the channel: that frame is counted as missed)
print("CLOSED", done.result() is not None and done.result().success, len(at) - 1, before, sub.missed, *got)
"""


@needs_assets
def test_a_decoder_that_is_deactivated_gives_its_last_pictures(tmp_path):
    """With B-pictures the decoder holds some back, for their order: they must not be lost."""
    es = str(tmp_path / "b.h264")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x368:r=25", "-frames:v", "40",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-x264-params",
                        "aud=1:bframes=3:b-adapt=0:keyint=20:scenecut=0", es], check=True, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f"no ffmpeg program with libx264: {e}")
    with tempfile.TemporaryFile("w+") as log:
        dec = _start(["ros2", "run", "rcdl_ros", "video_decoder", "--ros-args", "-r", "image:=decoded", "-r",
                      "image/rcdl:=decoded/rcdl"], log)
        try:
            out = subprocess.run([sys.executable, "-c", CLOSING, es], capture_output=True, text=True, timeout=90)
        finally:
            _stop(dec)
            log.seek(0)
            text = log.read()
    m = re.search(r"CLOSED (\w+) (\d+) (\d+) (\d+) (.*)", out.stdout)
    assert m, out.stdout + out.stderr[-2000:] + text[-2000:]
    sent, before, missed = map(int, m.groups()[1:4])
    got = list(map(int, m[5].split()))
    assert m[1] == "True" and missed == 1 and before + missed < sent  # (some were held back, or the test shows nothing)
    assert sorted(got) == list(range(2, sent + 1)) and sent == 40, m[0] + text[-1500:]
    # The stamps number the packets, that is in decoding order: a group of four is shown as its 4th, 3rd, 5th, 2nd.
    assert got[:8] == [4, 3, 5, 2, 8, 7, 9, 6], m[0]


SIZES = r"""
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from rcdl_ros.frames import FrameSubscriber
packets = []
for name in sys.argv[1:]:
    ivf, at = open(name, "rb").read(), 32
    while at < len(ivf):
        size = int.from_bytes(ivf[at:at + 4], "little")
        packets.append(ivf[at + 12:at + 12 + size])
        at += 12 + size
rclpy.init()
n = Node("sizes_check")
got = []
def on_frame(f):
    with f:
        got.append(f"{f.width}x{f.height}:{round((f.header.stamp.sec * 1000 + f.header.stamp.nanosec / 1e6) / 40)}")
sub = FrameSubscriber(n, "decoded", on_frame, depth=50)
pub = n.create_publisher(CompressedImage, "image/compressed_video", QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE))
def spin(secs):
    t = time.monotonic()
    while time.monotonic() - t < secs:
        rclpy.spin_once(n, timeout_sec=0.01)
t = time.monotonic()
while (pub.get_subscription_count() < 1 or n.count_publishers("decoded/rcdl") < 1) and time.monotonic() - t < 20:
    spin(0.1)
spin(1)
for i, p in enumerate(packets):
    m = CompressedImage(format="vp9", data=p)
    m.header.stamp.sec, m.header.stamp.nanosec = (i + 1) * 40 // 1000, (i + 1) * 40 % 1000 * 1000000
    pub.publish(m)
    spin(0.04)
spin(2)
print("SIZES", *got)
"""


def test_a_stream_that_becomes_too_small_for_the_vpu_goes_on(tmp_path):
    """The RK3588's VPU decodes no VP9 below 64 pixels: the node goes on in software, without a gap."""
    names = []
    for size in ("320x256", "48x48"):
        names.append(str(tmp_path / f"{size}.ivf"))
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x256:r=25", "-frames:v", "10",
                            "-vf", "scale=" + size.replace("x", ":"), "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9",
                            "-deadline", "realtime", names[-1]], check=True, capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            pytest.skip(f"no ffmpeg program with libvpx-vp9: {e}")
    with tempfile.TemporaryFile("w+") as log:
        dec = _start(["ros2", "run", "rcdl_ros", "video_decoder", "--ros-args", "-r", "image:=decoded", "-r",
                      "image/rcdl:=decoded/rcdl"], log)
        try:
            out = subprocess.run([sys.executable, "-c", SIZES, *names], capture_output=True, text=True, timeout=90)
        finally:
            _stop(dec)
            log.seek(0)
            text = log.read()
    got = out.stdout.partition("SIZES")[2].split()
    want = [f"320x256:{i}" for i in range(1, 11)] + [f"48x48:{i}" for i in range(11, 21)]
    # (the first references only open the channel: those frames are missed)
    assert len(got) >= 14 and got == want[-len(got):], out.stdout + out.stderr[-2000:] + text[-2000:]


# The decoder's pool gets no further buffer while the file exists.
NO_BUFFER = r"""
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>
int mpp_buffer_import_with_tag(void *g, void *i, void **b, const char *t, const char *c) {
  static int (*next)(void *, void *, void **, const char *, const char *);
  if (!next) *(void **)&next = dlsym(dlopen("librockchip_mpp.so.1", RTLD_LAZY), "mpp_buffer_import_with_tag");
  const char *stop = getenv("NO_BUFFER_FILE");
  return stop && !access(stop, F_OK) ? -1 : next(g, i, b, t, c);
}
"""

BROKEN_END = r"""
import os, sys, time, rclpy
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from rcdl_ros.frames import FrameSubscriber
data, aud, stop = open(sys.argv[1], "rb").read(), bytes([0, 0, 0, 1, 9]), sys.argv[2]
at = [i for i in range(len(data)) if data.startswith(aud, i)] + [len(data)]
rclpy.init()
n = Node("broken_end_check")
got = []
def on_frame(f):
    with f:
        got.append(f.header.stamp.sec)
sub = FrameSubscriber(n, "decoded", on_frame, depth=50)
pub = n.create_publisher(CompressedImage, "image/compressed_video", QoSProfile(depth=60, reliability=ReliabilityPolicy.RELIABLE))
def spin(secs):
    t = time.monotonic()
    while time.monotonic() - t < secs:
        rclpy.spin_once(n, timeout_sec=0.01)
def ready():
    t = time.monotonic()
    while (pub.get_subscription_count() < 1 or n.count_publishers("decoded/rcdl") < 1) and time.monotonic() - t < 20:
        spin(0.1)
    spin(1)
def send(count, gap):
    for i in range(count):
        m = CompressedImage(format="h264", data=data[at[i]:at[i + 1]])
        m.header.stamp.sec = i + 1
        pub.publish(m)
        spin(gap)
client = n.create_client(ChangeState, "video_decoder/change_state")
assert client.wait_for_service(timeout_sec=10)
def change(what):
    done = client.call_async(ChangeState.Request(transition=Transition(id=what)))
    rclpy.spin_until_future_complete(n, done, timeout_sec=20)
    return done.result() is not None and done.result().success
ready()
send(28, 0.001)  # (faster than the pool grows)
open(stop, "w").close()  # no new buffer from now on
off = change(Transition.TRANSITION_DEACTIVATE)
os.unlink(stop)
on = change(Transition.TRANSITION_ACTIVATE)
got.clear()
ready()
send(len(at) - 1, 0.04)
spin(1)
print("AGAIN", off, on, len(got))
"""


@needs_assets
def test_a_decoder_that_fails_at_the_end_works_again(tmp_path):
    """The last pictures need a buffer and there is no memory for one: the node must not stay at its end."""
    es = str(tmp_path / "refs.h264")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x368:r=25", "-frames:v", "40",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-x264-params",
                        "aud=1:ref=16:level=51:bframes=3:keyint=250:scenecut=0", es], check=True, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f"no ffmpeg program with libx264: {e}")
    (tmp_path / "no_buffer.c").write_text(NO_BUFFER)
    lib, stop = str(tmp_path / "no_buffer.so"), str(tmp_path / "stop")
    try:
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", lib, str(tmp_path / "no_buffer.c"), "-ldl"], check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f"no C compiler: {e}")
    with tempfile.TemporaryFile("w+") as log:
        dec = _start(["env", f"LD_PRELOAD={lib}", f"NO_BUFFER_FILE={stop}", "ros2", "run", "rcdl_ros", "video_decoder",
                      "--ros-args", "-r", "image:=decoded", "-r", "image/rcdl:=decoded/rcdl"], log)
        try:
            out = subprocess.run([sys.executable, "-c", BROKEN_END, es, stop], capture_output=True, text=True, timeout=90)
        finally:
            _stop(dec)
            log.seek(0)
            text = log.read()
    m = re.search(r"AGAIN (\w+) (\w+) (\d+)", out.stdout)
    assert m, out.stdout + out.stderr[-2000:] + text[-2000:]
    assert "frame buffers" in text, "the end went well, so this shows nothing: " + text[-1500:]
    assert m[1] == m[2] == "True" and int(m[3]) >= 25, m[0] + text[-1500:]


GALLERY = r"""
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rcdl_msgs.msg import PoseDetectionArray
rclpy.init()
n = Node("gallery_check")
seen = []
n.create_subscription(PoseDetectionArray, "faces", lambda m: seen.append([(p.detection.results[0].hypothesis.class_id,
    p.detection.results[0].hypothesis.score, p.detection.results[1].hypothesis.score) for p in m.poses]),
    QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE))
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.1)
for faces in seen:
    print("FACES " + ";".join(f"{c},{s:.3f},{d:.3f}" for c, s, d in faces))
"""


@needs_models
def test_the_face_node_names_the_people_of_its_gallery(tmp_path):
    det, rec = os.path.join(MODELS, "retinaface_rk3588.rnpu"), os.path.join(MODELS, "arcface_r50_112_fp16_rk3588.rnpu")
    photo = os.path.join(DATA, "images", "zidane.jpg")
    if not all(os.path.isfile(f) for f in (det, rec, photo, VIDEO)):
        pytest.skip("needs retinaface, arcface, data/images/zidane.jpg and RCDL_ROS_VIDEO")
    (tmp_path / "gallery").mkdir()
    import shutil
    shutil.copy(photo, tmp_path / "gallery" / "zidane.jpg")
    with tempfile.TemporaryFile("w+") as log:
        node = _start(["ros2", "run", "rcdl_ros", "face_detector", "--ros-args", "-p", f"model:={det}", "-p",
                       f"recognition_model:={rec}", "-p", f"gallery:={tmp_path / 'gallery'}"], log)
        chk = subprocess.Popen([sys.executable, "-c", GALLERY, "30"], stdout=subprocess.PIPE, text=True)
        time.sleep(8)
        subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p",
                        "fps:=10.0", "-p", "loop:=false", "-p", "exit_at_end:=true"], capture_output=True, timeout=60)
        lines = [l[6:] for l in chk.communicate(timeout=60)[0].splitlines() if l.startswith("FACES ")]
        _stop(node)
        log.seek(0)
        text = log.read()
    assert "1 known faces" in text, text[-2000:]
    faces = [f.split(",") for l in lines for f in l.split(";") if f]
    named = [float(s) for c, s, _ in faces if c == "zidane"]
    strangers = [float(s) for c, s, _ in faces if c == "unknown"]
    # The photo's face in the frames made of that photo: found again, and only there.
    assert len(named) >= 20 and min(named) >= 0.4, (named[:10], len(strangers), text[-1500:])
    assert strangers and max(strangers) < 0.4


COUNTER = r"""
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection2DArray, Classification
from sensor_msgs.msg import Image
from rcdl_msgs.msg import PoseDetectionArray
task, topic, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
kind = {"segment": Detection2DArray, "pose": PoseDetectionArray, "depth": Image, "track": Detection2DArray,
        "classify": Classification, "semantic": Image, "obb": Detection2DArray, "face": PoseDetectionArray}[task]
rclpy.init()
n = Node("counter")
got = []
n.create_subscription(kind, topic, lambda m: got.append(time.monotonic()), QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
t = time.monotonic()
while time.monotonic() - t < seconds:
    rclpy.spin_once(n, timeout_sec=0.1)
print("RATE", (len(got) - 1) / (got[-1] - got[0]) if len(got) > 2 else 0.0)
"""


@needs_models
@pytest.mark.parametrize("task", ["segment", "pose", "depth", "track", "classify", "semantic", "obb", "face"])
def test_the_vision_launch_file_runs_each_task(task):
    node, model, extra, topic = (TASKS[task] if task in TASKS else MORE[task])[:4]
    extra = [e for e in extra if not e.startswith("labels:=")]
    if not os.path.isfile(os.path.join(MODELS, model)):
        pytest.skip(f"{model} is not in {MODELS}")
    extra = ",".join(e.replace(":=", "=") for e in extra)
    with tempfile.TemporaryFile("w+") as log:
        p = _start(["ros2", "launch", "rcdl_ros", "vision.launch.py", f"task:={task}", f"video:={VIDEO}",
                    f"model:={os.path.join(MODELS, model)}", f"overlay:={'false' if task in ('depth', 'classify', 'semantic') else 'true'}"]
                   + ([f"extra:={extra}"] if extra else []), log)
        time.sleep(10)
        hz = subprocess.run([sys.executable, "-c", COUNTER, task, topic, "8"], capture_output=True, text=True,
                            timeout=60)
        _stop(p)
        log.seek(0)
        text = log.read()
    crashed = [l for l in text.splitlines() if "what()" in l or "Assertion" in l or
               ("process has died" in l and "exit code -2," not in l)]
    assert not crashed, "\n".join(crashed) + "\n" + text[-1500:]
    rates = [float(x) for x in re.findall(r"RATE ([\d.]+)", hz.stdout)]
    # (the source plays at 30; Depth Anything itself takes about 116 ms a frame on the NPU, PP-LiteSeg about 60)
    floor = {"depth": 6, "semantic": 10}.get(task, 20)
    assert rates and rates[-1] > floor, hz.stdout + hz.stderr + text[-1500:]


# --- a camera (set RCDL_ROS_CAMERA to a V4L2 capture device) -----------------------------------------------------

CAMERA = os.environ.get("RCDL_ROS_CAMERA", "")


@pytest.mark.skipif(not CAMERA, reason="set RCDL_ROS_CAMERA to a V4L2 capture device")
@pytest.mark.parametrize("fmt", ["auto"] + [f for f in os.environ.get("RCDL_ROS_CAMERA_FORMATS", "").split(",") if f])
def test_the_camera_node_hands_out_its_capture_buffers(fmt):
    rd = subprocess.Popen([sys.executable, "-c", READER, "10"], stdout=subprocess.PIPE, text=True)
    with tempfile.TemporaryFile("w+") as log:
        cam = _start(["ros2", "run", "rcdl_ros", "camera", "--ros-args", "-p", f"device:={CAMERA}", "-p",
                      f"format:={fmt}", "-p", "width:=640", "-p", "height:=480"], log)
        out = rd.communicate(timeout=60)[0].split()
        _stop(cam)
        log.seek(0)
        text = log.read()
    assert len(out) == 6, text[-1500:]
    count, missed, w, h, f, mean = out
    # (a reader that falls behind for a moment, at the start, misses a frame or two: not more than a few)
    assert int(count) > 20 and int(missed) <= max(2, int(count) // 20), text[-1500:]
    assert (int(w), int(h)) == (640, 480) and f in ("NV12", "NV21", "BGR888", "RGB888", "GRAY8"), text[-1500:]
    if fmt in ("auto", "nv12", "nv21", "bgr24", "rgb24", "grey"):
        assert "the capture buffers are the frames (no copy)" in text, text[-1500:]


GRAB = r"""
import sys, time, numpy as np, rclpy
from rclpy.node import Node
from rcdl_ros.frames import FrameSubscriber
rclpy.init()
n = Node("grab")
got = []
def on_frame(frame):
    with frame:
        if len(got) < 8:
            a = frame.numpy()
            rows = frame.height * 3 // 2 if frame.format in ("NV12", "NV21") else frame.height
            got.append(np.array(a[:rows, :frame.width]))
sub = FrameSubscriber(n, "image", on_frame)
t = time.monotonic()
while time.monotonic() - t < 20 and len(got) < 8:
    rclpy.spin_once(n, timeout_sec=0.2)
np.save(sys.argv[1], got[-1])
"""


@pytest.mark.skipif(not CAMERA or "yuyv" not in os.environ.get("RCDL_ROS_CAMERA_FORMATS", ""),
                    reason="set RCDL_ROS_CAMERA to a camera with a steady picture that gives nv12, nv21, yuyv, "
                           "bgr24 and rgb24 (the kernel's vivid test driver does), and RCDL_ROS_CAMERA_FORMATS")
def test_the_camera_formats_give_the_same_picture(tmp_path):
    import numpy as np
    pics = {}
    for fmt in ("nv12", "nv21", "yuyv", "bgr24", "rgb24"):
        rd = subprocess.Popen([sys.executable, "-c", GRAB, str(tmp_path / f"{fmt}.npy")])
        with tempfile.TemporaryFile("w+") as log:
            cam = _start(["ros2", "run", "rcdl_ros", "camera", "--ros-args", "-p", f"device:={CAMERA}", "-p",
                          f"format:={fmt}", "-p", "width:=640", "-p", "height:=480"], log)
            rd.wait(timeout=60)
            _stop(cam)
        pics[fmt] = np.load(tmp_path / f"{fmt}.npy").astype(np.int16)
    h = 480
    diff = lambda a, b: float(np.abs(a - b).mean())  # noqa: E731 (a moving caption in a test pattern differs)
    nv12, nv21, yuyv = pics["nv12"], pics["nv21"], pics["yuyv"]
    assert diff(nv12[:h], yuyv[:h]) < 2.0  # luma: copied from YUYV as it is
    assert diff(nv12[h:], yuyv[h:]) < 3.0  # chroma: 4:2:2 rows averaged in pairs
    swapped = nv21[h:].reshape(h // 2, -1, 2)[:, :, ::-1].reshape(h // 2, -1)
    assert diff(nv12[:h], nv21[:h]) < 2.0 and diff(nv12[h:], swapped) < 2.0
    assert diff(pics["bgr24"], pics["rgb24"][:, :, ::-1]) < 2.0


# --- speech and the language model --------------------------------------------------------------------------------

LLM = os.environ.get("RCDL_ROS_LLM", "")


def _speech_models():
    names = ["kws_zipformer_zh_en_3m_c16_fp16_rk3588.rknn", "silero_vad_16k_fp16_rk3588.rknn",
             "paraformer_encoder_fp16_rk3588.rknn", "matcha_zh_en_enc_l128_fp16_rk3588.rknn"]
    return MODELS and all(os.path.isfile(os.path.join(MODELS, n)) for n in names)


SESSION = r"""
import sys, numpy as np, rcdl
from rcdl_ros import audio
m = sys.argv[1]
tts = rcdl.TextToSpeech.from_files(*audio.model_files(m, "tts"))
parts = []
for gap, text in [(1.0, "今天天气不错。"), (1.0, "你好小车。"), (0.8, "向左转。"), (2.5, "小车，小车。"), (0.8, "打开灯。"),
                  (2.5, "")]:
    parts.append(np.zeros(int(gap * 16000), np.float32))
    if text:
        parts.append(tts.synthesize(text).pcm)
audio.write_wav(sys.argv[2], np.concatenate(parts))
"""

TEXTS = r"""
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
rclpy.init()
n = Node("texts")
got = []
qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
n.create_subscription(String, sys.argv[1], lambda m: got.append(m.data), qos)
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[2]):
    rclpy.spin_once(n, timeout_sec=0.2)
print("\n".join("TEXT " + g for g in got))
"""


@pytest.mark.skipif(not _speech_models(), reason="the speech models are not in RCDL_ROS_MODELS")
@pytest.mark.parametrize("with_llm", [False, True], ids=["speech", "speech+llm"])
def test_the_voice_graph_hears_the_wake_word_and_the_request(tmp_path, with_llm):
    if with_llm and not os.path.isdir(LLM):
        pytest.skip("set RCDL_ROS_LLM to a converted language model's directory")
    wav = tmp_path / "session.wav"
    made = subprocess.run([sys.executable, "-c", SESSION, MODELS, str(wav)], capture_output=True, text=True, timeout=300)
    assert made.returncode == 0, made.stderr[-1500:]
    out = tmp_path / "replies"
    rec = subprocess.Popen([sys.executable, "-c", TEXTS, "text", "50"], stdout=subprocess.PIPE, text=True)
    ans = subprocess.Popen([sys.executable, "-c", TEXTS, "reply/full", "50"], stdout=subprocess.PIPE, text=True)
    with tempfile.TemporaryFile("w+") as log:
        p = _start(["ros2", "launch", "rcdl_ros", "voice.launch.py", f"models:={MODELS}", f"wav:={wav}",
                    f"output_dir:={out}"] + ([f"llm:={LLM}"] if with_llm else []), log)
        texts = [l[5:] for l in rec.communicate(timeout=120)[0].splitlines() if l.startswith("TEXT ")]
        answers = [l[5:] for l in ans.communicate(timeout=120)[0].splitlines() if l.startswith("TEXT ")]
        _stop(p)
        log.seek(0)
        text = log.read()
    assert any("左转" in t for t in texts) and any("开灯" in t for t in texts), "\n".join(texts) + text[-2500:]
    assert not any("天气" in t for t in texts), texts  # (said before any wake word)
    replies = sorted(out.glob("speech_*.wav"))
    if not with_llm:
        assert len(replies) >= 2 and not answers, text[-2500:]  # "我在。" for each wake word
    else:
        # Each request answered by the language model, and the answers spoken too.
        assert len(answers) >= 2 and all(a.strip() for a in answers), answers + [text[-2500:]]
        assert len(replies) >= 4, text[-2500:]


CHAT = r"""
import sys, time, rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rcdl_msgs.action import Chat
rclpy.init()
n = Node("asker")
c = ActionClient(n, Chat, "chat")
assert c.wait_for_server(timeout_sec=120), "no chat server"
pieces = []
goal = Chat.Goal(prompt=sys.argv[1], max_new_tokens=64)
f = c.send_goal_async(goal, feedback_callback=lambda fb: pieces.append(fb.feedback.text))
rclpy.spin_until_future_complete(n, f, timeout_sec=60)
r = f.result().get_result_async()
rclpy.spin_until_future_complete(n, r, timeout_sec=120)
res = r.result().result
print("PIECES", len(pieces))
print("JOINED", "".join(pieces).strip())
print("REPLY", res.reply)
print("SECONDS", res.seconds)
"""


@pytest.mark.skipif(not os.path.isdir(LLM), reason="set RCDL_ROS_LLM to a converted language model's directory")
def test_the_chat_node_streams_its_answer_as_an_action():
    with tempfile.TemporaryFile("w+") as log:
        p = _start(["ros2", "run", "rcdl_ros", "chat.py", "--ros-args", "-p", f"model:={LLM}"], log)
        out = subprocess.run([sys.executable, "-c", CHAT, "一加一等于几？只回答数字。"], capture_output=True, text=True,
                             timeout=300)
        _stop(p)
        log.seek(0)
        text = log.read()
    lines = dict(l.split(" ", 1) for l in out.stdout.splitlines() if " " in l)
    assert out.returncode == 0 and "REPLY" in lines, out.stdout + out.stderr + text[-1500:]
    assert int(lines["PIECES"]) >= 1 and lines["JOINED"] == lines["REPLY"].strip()
    assert "2" in lines["REPLY"] or "二" in lines["REPLY"], lines["REPLY"]

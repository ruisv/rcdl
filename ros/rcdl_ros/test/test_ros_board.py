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


RECORDER = r"""
import sys, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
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
    lines.append(";".join(out))
n.create_subscription(Detection2DArray, "detections", cb, QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE))
import time
t = time.monotonic()
while time.monotonic() - t < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.2)
print("\n".join(lines))
"""


@needs_assets
def test_the_detector_node_gives_the_librarys_results():
    ref = _reference()
    assert len(ref) > 20 and sum(len(f) for f in ref) > 20, "the test stream needs objects in it"
    with tempfile.TemporaryFile("w+") as log:
        det = _start(["ros2", "run", "rcdl_ros", "detector", "--ros-args", "-p", f"model:={MODEL}", "-p", "labels:=ids",
                      "-p", "report_period:=0.0"], log)
        rec = subprocess.Popen([sys.executable, "-c", RECORDER, str(len(ref) / 15.0 + 10)], stdout=subprocess.PIPE,
                               text=True)
        time.sleep(5)
        src = subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p",
                              "fps:=15.0", "-p", "loop:=false", "-p", "exit_at_end:=true"], capture_output=True, text=True,
                             timeout=len(ref) / 15.0 + 30)
        got = [[tuple(float(x) for x in d.split(",")) for d in line.split(";") if d]
               for line in rec.communicate(timeout=60)[0].splitlines()]
        _stop(det)
    assert len(got) >= len(ref) - 3, src.stdout + src.stderr
    # The first frame or two went out before the detector's channel was up: find where the rest starts.
    def same(a, b):
        return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) < 1e-4 and
                                        max(abs(p - q) for p, q in zip(x[2:], y[2:])) < 0.02 for x, y in zip(a, b))
    offset = min(range(4), key=lambda o: sum(not same(g, ref[i + o]) for i, g in enumerate(got) if i + o < len(ref)))
    wrong = [i for i, g in enumerate(got) if i + offset < len(ref) and not same(g, ref[i + offset])]
    assert not wrong, f"{len(got)} frames against {len(ref)}, offset {offset}: frames {wrong[:8]} differ, the first: " \
                      f"{got[wrong[0]]} against {ref[wrong[0] + offset]}"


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
    if task == "segment":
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
    if task == "depth":
        a = np.ascontiguousarray(r.data, dtype=np.float32)
        return f"{a.shape[1]}x{a.shape[0]} {hashlib.sha1(a.tobytes()).hexdigest()} {a.mean():.6f}"
    if task == "track":
        return ";".join(f"{t.track_id},{t.class_id},{t.score:.5f}," + box(t.x1, t.y1, t.x2, t.y2) for t in r)
    if task == "classify":
        return ";".join(f"{c.class_id},{c.score:.5f}" for c in r)
"""

REFERENCE = FORMAT + r"""
import sys, rcdl
task, model, video, skip = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
e = rcdl.Engine(model)
t = eval(sys.argv[5])
for i, f in enumerate(rcdl.decode_video(video)):
    if i < skip:
        continue
    r = t.classify_frame(f) if task == "classify" else t.process_frame(f)
    print("RES " + line(task, r, f))
"""

# The node's messages, as the library's results would print.
NODE_RECORDER = FORMAT + r"""
import sys, time, types, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
task, topic, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
ns = types.SimpleNamespace
lines, masks = [], {}
def det_box(d):
    x1 = d.bbox.center.position.x - d.bbox.size_x / 2
    y1 = d.bbox.center.position.y - d.bbox.size_y / 2
    return x1, y1, x1 + d.bbox.size_x, y1 + d.bbox.size_y
def stamp(m):
    return (m.header.stamp.sec, m.header.stamp.nanosec)
def on(m):
    if task == "segment":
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
def on_mask(m):
    masks[stamp(m)] = int(np.count_nonzero(np.frombuffer(bytes(m.data), np.uint8)))
from vision_msgs.msg import Detection2DArray, Classification
from sensor_msgs.msg import Image
from rcdl_msgs.msg import PoseDetectionArray
kind = {"segment": Detection2DArray, "pose": PoseDetectionArray, "depth": Image, "track": Detection2DArray,
        "classify": Classification}[task]
rclpy.init()
n = Node("recorder")
qos = QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE)
n.create_subscription(kind, topic, on, qos)
if task == "segment":
    n.create_subscription(Image, "mask", on_mask, qos)
t = time.monotonic()
while time.monotonic() - t < seconds:
    rclpy.spin_once(n, timeout_sec=0.2)
for s, r in lines:
    if task == "segment":
        r = f"{masks.get(s, -1)}|" + ";".join(f"{m.class_id},{m.score:.5f}," + box(m.x1, m.y1, m.x2, m.y2) for m in r)
    print("RES " + r)
"""


def _task_reference(task, skip=0):
    _, model, _, _, make = TASKS[task]
    out = subprocess.run([sys.executable, "-c", REFERENCE, task, os.path.join(MODELS, model), VIDEO, str(skip), make],
                         capture_output=True, text=True, timeout=600)
    if out.returncode:
        pytest.skip("rcdl is not importable here: " + (out.stderr.strip().splitlines() or ["?"])[-1])
    return [l[4:] for l in out.stdout.splitlines() if l.startswith("RES ")]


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


@needs_models
@pytest.mark.parametrize("task", list(TASKS))
def test_each_vision_node_gives_the_librarys_results(task):
    node, model, extra, topic, _ = TASKS[task]
    if not os.path.isfile(os.path.join(MODELS, model)):
        pytest.skip(f"{model} is not in {MODELS}")
    ref = _task_reference(task)
    assert len(ref) > 20
    args = ["ros2", "run", "rcdl_ros", node, "--ros-args", "-p", f"model:={os.path.join(MODELS, model)}",
            "-p", "report_period:=0.0"]
    if task != "classify":  # (a classifier without a label file gives numbers anyway)
        args += ["-p", "labels:=ids"]
    for e in extra:
        args += ["-p", e]
    # (a rate every node keeps up with: depth at the frame's own size is a 3.7 MB message a 720p frame)
    fps = 4.0 if task == "depth" else 10.0
    with tempfile.TemporaryFile("w+") as log:
        proc = _start(args, log)
        rec = subprocess.Popen([sys.executable, "-c", NODE_RECORDER, task, topic, str(len(ref) / fps + 12)],
                               stdout=subprocess.PIPE, text=True)
        time.sleep(6)
        subprocess.run(["ros2", "run", "rcdl_ros", "video_source", "--ros-args", "-p", f"path:={VIDEO}", "-p",
                        f"fps:={fps}", "-p", "loop:=false", "-p", "exit_at_end:=true"], capture_output=True, text=True,
                       timeout=len(ref) / fps + 30)
        got = [l[4:] for l in rec.communicate(timeout=120)[0].splitlines() if l.startswith("RES ")]
        _stop(proc)
        log.seek(0)
        text = log.read()
    assert len(got) >= len(ref) - 4, text[-2000:]
    # The first frame or two may go out before the node's channel is up: find where the node's frames start.
    # A tracker's state depends on every frame before: its reference starts there too.
    best = None
    for offset in range(4):
        r = _task_reference(task, offset) if task == "track" else ref[offset:]
        wrong = [i for i, g in enumerate(got) if i < len(r) and not _close(g, r[i])]
        if best is None or len(wrong) < len(best[1]):
            best = (offset, wrong, r)
        if not wrong:
            break
    offset, wrong, r = best
    assert not wrong, f"{len(got)} frames against {len(ref)}, offset {offset}: frames {wrong[:8]} differ, the first:\n" \
                      f"{got[wrong[0]][:300]}\nagainst\n{r[wrong[0]][:300]}"


COUNTER = r"""
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection2DArray, Classification
from sensor_msgs.msg import Image
from rcdl_msgs.msg import PoseDetectionArray
task, topic, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
kind = {"segment": Detection2DArray, "pose": PoseDetectionArray, "depth": Image, "track": Detection2DArray,
        "classify": Classification}[task]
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
@pytest.mark.parametrize("task", ["segment", "pose", "depth", "track", "classify"])
def test_the_vision_launch_file_runs_each_task(task):
    node, model, extra, topic, _ = TASKS[task]
    if not os.path.isfile(os.path.join(MODELS, model)):
        pytest.skip(f"{model} is not in {MODELS}")
    extra = ",".join(e.replace(":=", "=") for e in extra)
    with tempfile.TemporaryFile("w+") as log:
        p = _start(["ros2", "launch", "rcdl_ros", "vision.launch.py", f"task:={task}", f"video:={VIDEO}",
                    f"model:={os.path.join(MODELS, model)}", f"overlay:={'false' if task in ('depth', 'classify') else 'true'}"]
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
    # (the source plays at 30; Depth Anything itself takes about 116 ms a frame on the NPU)
    assert rates and rates[-1] > (6 if task == "depth" else 20), hz.stdout + hz.stderr + text[-1500:]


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
    assert int(count) > 20 and int(missed) <= 2, text[-1500:]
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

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

"""ffmpeg-rcdl on the board (ffmpeg/README.md): FFmpeg with the board's MPP codecs, RGA scaling,
box drawing and NPU detection through RCDL, against RCDL's own results.

Needs RCDL_FFMPEG (the ffmpeg-rcdl program that ffmpeg/build.sh makes) and RCDL_MODELS (a
detection model, yolo11n_rk3588.rnpu). RCDL_TEST_RTSP: an RTSP camera to run the whole chain on
as well (its URL may carry credentials: it is never printed).
"""
import os
import re
import signal
import subprocess
import time

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")

FFMPEG = os.environ.get("RCDL_FFMPEG", "")
MODELS = os.environ.get("RCDL_MODELS", "")
MODEL = os.path.join(MODELS, "yolo11n_rk3588.rnpu")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
LABELS = os.path.join(DATA, "coco_labels.txt")

pytestmark = [
    pytest.mark.skipif(not os.path.isfile(FFMPEG), reason="set RCDL_FFMPEG to the ffmpeg-rcdl program"),
    pytest.mark.skipif(not os.path.isfile(MODEL), reason="set RCDL_MODELS to the directory holding yolo11n_rk3588.rnpu"),
]


def ff(*args, timeout=300):
    return subprocess.run([FFMPEG, "-hide_banner", "-nostats", *args], capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def bus_video(tmp_path_factory):
    """bus.jpg (a bus, four people) as a 30-frame H.264 stream, by the board's JPEG decoder and
    video encoder: frames with something in them to detect."""
    jpeg = open(os.path.join(DATA, "images", "bus.jpg"), "rb").read()
    frame = rcdl.JpegDecoder().decode(jpeg)
    enc = rcdl.VideoEncoder(frame.width, frame.height, codec="h264", fps=30, bitrate_kbps=8000, gop=10)
    path = str(tmp_path_factory.mktemp("ff") / "bus.h264")
    with open(path, "wb") as out:
        for i in range(30):
            while not enc.feed_frame(frame, i * 33333):
                out.write(enc.receive(5) or b"")
            while (p := enc.receive(0)) is not None:
                out.write(p)
        while (p := enc.flush()) is not None:
            out.write(p)
    return path


def test_the_program_has_the_hardware_and_rcdl_in_it():
    filters = ff("-filters").stdout
    assert "scale_rcdl" in filters and "drawbox_rcdl" in filters and "dnn_detect" in filters
    assert "h264_rkmpp" in ff("-decoders").stdout and "h264_rkmpp" in ff("-encoders").stdout
    helps = ff("-h", "filter=dnn_detect").stdout
    assert re.search(r"\brcdl\b", helps) and "npu_core" in helps


def test_the_codecs_threads_take_no_signals(bus_video, tmp_path):
    """The vendor's driver ends a wait for the hardware at a signal and calls the picture done: no signal may
    reach the threads of the codec library, which wait there. One decoder and one encoder are looked at."""
    loop = str(tmp_path / "loop.mp4")  # (FFmpeg cannot play a bare .h264 again)
    assert ff("-i", bus_video, "-c", "copy", loop).returncode == 0
    p = subprocess.Popen([FFMPEG, "-hide_banner", "-nostats", "-nostdin", "-v", "error", "-re", "-stream_loop", "20", "-c:v", "h264_rkmpp",
                          "-i", loop, "-c:v", "h264_rkmpp", "-f", "null", "-"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    want = {signal.SIGINT, signal.SIGTERM, signal.SIGALRM, signal.SIGCHLD, signal.SIGPROF, signal.SIGUSR1}
    crash = {signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT}

    def masks():
        found = {}
        for t in os.listdir(f"/proc/{p.pid}/task"):
            try:
                with open(f"/proc/{p.pid}/task/{t}/status") as f:
                    s = dict(line.rstrip().split(":\t", 1) for line in f if line.startswith(("Name", "SigBlk")))
            except OSError:
                continue  # ended meanwhile
            if s["Name"].startswith("mpp"):
                mask = int(s["SigBlk"], 16)
                found[s["Name"], t] = {n for n in range(1, 65) if mask >> (n - 1) & 1}
        return found

    try:
        time.sleep(3)  # both are at work by then
        assert p.poll() is None, p.stderr.read()[-2000:]
        found = masks()
    finally:
        p.kill()
        p.communicate()
    names = {name for name, _ in found}
    # (the encoder's thread is mpp_enc_... or mpp_h264e_..., by the library's version)
    assert any("dec" in n for n in names) and any("enc" in n or "h264e" in n for n in names), names
    for who, mask in found.items():
        assert want <= mask, who
        assert not mask & crash, who


def boxes_by_ffmpeg(video, decoder, conf):
    err = ff("-c:v", decoder, "-i", video, "-vf",
             f"dnn_detect=dnn_backend=rcdl:model={MODEL}:labels={LABELS}:confidence={conf},showinfo",
             "-f", "null", "-").stderr
    frames, cur = [], None
    for line in err.splitlines():
        if re.search(r"\] n: *\d+ ", line):
            cur = []
            frames.append(cur)
        m = re.search(r"region: \((-?\d+), (-?\d+)\) -> \((-?\d+), (-?\d+)\), label: (.*?), confidence: (\d+)/(\d+)", line)
        if m and cur is not None:
            cur.append((m.group(5), int(m.group(6)) / int(m.group(7)), *map(int, m.group(1, 2, 3, 4))))
    return frames, err


@pytest.mark.parametrize("decoder", ["h264_rkmpp", "h264"])
def test_dnn_detect_gives_rcdls_own_detections(bus_video, decoder):
    """dnn_detect=dnn_backend=rcdl on every frame, from the board's decoder (DRM_PRIME frames, by
    their dma-buf) and from FFmpeg's software decoder (YUV420P, copied once into NV12): the same
    boxes as RCDL's DetectionPipeline on the same frames, up to the filter's own rounding (scores
    to 1e-4, boxes to whole pixels: corner and size each truncated)."""
    names = open(LABELS).read().splitlines()
    det = rcdl.Engine(MODEL).detector(conf_thresh=0.25)
    ref = [sorted((names[d.class_id], d.score, d.x1, d.y1, d.x2, d.y2) for d in det.process_frame(f))
           for f in rcdl.decode_video(bus_video)]
    got, err = boxes_by_ffmpeg(bus_video, decoder, 0.25)
    assert len(got) == len(ref) == 30, err[-2000:]
    assert sum(map(len, ref)) >= 30 * 4
    for i, (g, r) in enumerate(zip(got, ref)):
        g = sorted(g)
        assert [b[0] for b in g] == [b[0] for b in r], (i, g, r)
        for a, b in zip(g, r):
            assert abs(a[1] - b[1]) < 2e-4 and max(abs(a[k] - b[k]) for k in range(2, 6)) <= 2.01, (i, a, b)


CLASSIFIER = os.path.join(MODELS, "resnet18_rk3588.rnpu")


def classified_by_ffmpeg(video, target, frames):
    err = ff("-c:v", "h264_rkmpp", "-i", video, "-frames:v", str(frames), "-vf",
             f"dnn_detect=dnn_backend=rcdl:model={MODEL}:labels={LABELS}:confidence=0.4,"
             f"dnn_classify=dnn_backend=rcdl:model={CLASSIFIER}:confidence=0:target={target},showinfo",
             "-f", "null", "-").stderr
    out, cur, box = [], None, None
    for line in err.splitlines():
        if re.search(r"\] n: *\d+ ", line):
            cur = []
            out.append(cur)
        m = re.search(r"region: \((-?\d+), (-?\d+)\) -> \((-?\d+), (-?\d+)\), label: (.*?), confidence", line)
        if m and cur is not None:
            box = [m.group(5), tuple(map(int, m.group(1, 2, 3, 4)))]
            cur.append(box)
        m = re.search(r"classify: +label: (\d+), confidence: (\d+)/(\d+)", line)
        if m and box is not None:
            box.append((int(m.group(1)), int(m.group(2)) / int(m.group(3))))
    return out, err


@pytest.mark.skipif(not os.path.isfile(CLASSIFIER), reason="needs resnet18_rk3588.rnpu in RCDL_MODELS")
@pytest.mark.parametrize("target", ["bus", "person"])
def test_dnn_classify_labels_the_detected_boxes(bus_video, target):
    """dnn_detect, then dnn_classify=dnn_backend=rcdl on the boxes labelled `target`, on the
    board decoder's DRM_PRIME frames: each such box, and only those, gets a class, and it is the
    class the same model gives the same pixels on RCDL's side (the box cut from the frame
    converted by RGA and stretched to the input by OpenCV) wherever that answer does not depend on
    how the box is resampled. A small box can: the 62-pixel-wide person at the frame's edge is
    class 634 at 0.68 stretched with an area filter and class 98 at 0.13 bilinearly, so a box
    counts only when both agree with a clear margin. Its probabilities then agree roughly."""
    cv2 = pytest.importorskip("cv2")
    got, err = classified_by_ffmpeg(bus_video, target, 5)
    assert len(got) >= 5, err[-2000:]  # (the filters may see a frame past the output's last)
    got = got[:5]
    eng = rcdl.Engine(CLASSIFIER)
    h, w = eng.input_shape(0)[1:3]
    checked = 0
    for boxes, f in zip(got, rcdl.decode_video(bus_video)):
        rgb = f.letterbox(f.width, f.height, dst_fmt="rgb888", backend="rga")[0]
        assert any(b[0] == target for b in boxes)
        for b in boxes:
            if b[0] != target:
                assert len(b) == 2, b  # (not classified)
                continue
            assert len(b) == 3, b
            label, conf = b[2]
            x0, y0, x1, y1 = (v & ~1 for v in (max(b[1][0], 0), max(b[1][1], 0), min(b[1][2], f.width), min(b[1][3], f.height)))
            refs = []
            for how in (cv2.INTER_AREA, cv2.INTER_LINEAR):
                crop = cv2.resize(np.ascontiguousarray(rgb[y0:y1, x0:x1]), (w, h), interpolation=how)
                logits = eng.infer([crop[None]])[0].ravel()
                p = np.exp(logits - logits.max())
                p /= p.sum()
                top = np.argsort(p)[::-1]
                refs.append((top[0], p[top[0]], p[top[0]] - p[top[1]]))
            if refs[0][0] == refs[1][0] and min(r[2] for r in refs) > 0.2:
                assert label == refs[0][0], (b, refs)
                assert min(abs(conf - r[1]) for r in refs) < 0.2, (b, refs)
                checked += 1
    assert checked >= 3, got


def test_detect_draw_and_encode_in_one_command(bus_video, tmp_path):
    """Decoder -> dnn_detect -> drawbox_rcdl -> encoder, every frame on the hardware's dma-bufs:
    the file has every frame, with the boxes on it."""
    out = str(tmp_path / "out.mp4")
    r = ff("-y", "-c:v", "h264_rkmpp", "-i", bus_video, "-vf",
           f"dnn_detect=dnn_backend=rcdl:model={MODEL}:labels={LABELS}:confidence=0.4,drawbox_rcdl=color=lime:thickness=6",
           "-c:v", "h264_rkmpp", "-b:v", "6M", out)
    assert r.returncode == 0, r.stderr[-2000:]
    n = marked = 0
    for f in rcdl.MediaReader(out):
        rgb = f.letterbox(f.width, f.height, dst_fmt="rgb888", backend="cpu")[0].astype(int)
        lime = (rgb[..., 1] > 180) & (rgb[..., 0] < 110) & (rgb[..., 2] < 110)
        marked += lime.sum() > 2000
        n += 1
    assert n == 30 and marked == 30


def test_scale_rcdl_converts_as_rcdl_does(bus_video, tmp_path):
    """scale_rcdl (DRM_PRIME frames, RGA) to RGB, read back with hwdownload: RCDL's own conversion
    of the same frames, to the bit."""
    raw = str(tmp_path / "rgb.raw")
    r = ff("-y", "-c:v", "h264_rkmpp", "-i", bus_video, "-frames:v", "5", "-vf",
           "scale_rcdl=w=270:h=360:format=rgb24,hwdownload,format=rgb24", "-f", "rawvideo", raw)
    assert r.returncode == 0, r.stderr[-2000:]
    got = np.fromfile(raw, np.uint8).reshape(-1, 360, 270, 3)
    for i, f in enumerate(rcdl.decode_video(bus_video)):
        if i == len(got):
            break
        want = f.letterbox(270, 360, dst_fmt="rgb888", backend="rga")[0]
        assert np.array_equal(want, got[i]), (i, np.abs(want.astype(int) - got[i].astype(int)).max())


RTSP = os.environ.get("RCDL_TEST_RTSP", "")


@pytest.mark.skipif(not RTSP, reason="set RCDL_TEST_RTSP to an RTSP camera's URL")
def test_a_camera_through_the_whole_chain_keeps_its_pace(tmp_path):
    out = str(tmp_path / "cam.mp4")
    r = ff("-y", "-rtsp_transport", "tcp", "-c:v", "h264_rkmpp", "-i", RTSP, "-t", "10", "-vf",
           f"dnn_detect=dnn_backend=rcdl:model={MODEL}:labels={LABELS},drawbox_rcdl",
           "-c:v", "h264_rkmpp", "-b:v", "6M", out, timeout=120)
    assert r.returncode == 0, "ffmpeg-rcdl failed on the camera"
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                           capture_output=True, text=True)
    assert abs(float(probe.stdout.strip() or 0) - 10) < 0.5

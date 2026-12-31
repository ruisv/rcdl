"""A device node that is missing or not permitted is an error or the CPU's work, never a crash.

    PYTHONPATH=build:python pytest tests/test_missing_devices.py --model models/yolov8n_rk3588.rnpu

A preloaded library makes open() fail for one path, as for a user outside the group `video` or in a
container without the device. Each case is a process of its own: the answers are kept for the process.
"""

import os
import shutil
import subprocess
import sys

import pytest

_DENY = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
static int denied(const char* p) {
  const char* d = getenv("DENY_PATH");
  if (!d || !p || strncmp(p, d, strlen(d)) != 0) return 0;
  errno = atoi(getenv("DENY_ERRNO"));
  return 1;
}
#define MODE mode_t m = 0; if (f & (O_CREAT | O_TMPFILE)) { va_list a; va_start(a, f); m = va_arg(a, int); va_end(a); }
#define REAL(name, ...) ((int (*)(__VA_ARGS__))dlsym(RTLD_NEXT, name))
int open(const char* p, int f, ...) { MODE if (denied(p)) return -1; return REAL("open", const char*, int, ...)(p, f, m); }
int open64(const char* p, int f, ...) { MODE if (denied(p)) return -1; return REAL("open64", const char*, int, ...)(p, f, m); }
int openat(int d, const char* p, int f, ...) { MODE if (denied(p)) return -1; return REAL("openat", int, const char*, int, ...)(d, p, f, m); }
int __open_2(const char* p, int f) { return open(p, f); }
int __open64_2(const char* p, int f) { return open64(p, f); }
int access(const char* p, int m) { if (denied(p)) return -1; return REAL("access", const char*, int)(p, m); }
"""

_RGA = """
import sys
import numpy as np, rcdl
img = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
def refused(f):
    try: f()
    except Exception as e:
        assert "/dev/rga" in str(e), e
        return
    raise SystemExit("not refused")
first = sys.argv[1]
if first == "version": assert rcdl.rga_version() == ""
elif first == "letterbox": rcdl.letterbox(img, 128, 128)
elif first == "asked": refused(lambda: rcdl.letterbox(img, 128, 128, backend="rga"))
assert rcdl.rga_available() is False and rcdl.rga_version() == ""
def same(a, b): return all(np.array_equal(x, y) for x, y in zip(a, b))
assert np.array_equal(rcdl.letterbox(img, 128, 128)[0], rcdl.letterbox(img, 128, 128, backend="cpu")[0])
assert np.array_equal(np.asarray(rcdl.cvt_color(img, "bgr888", "rgb888")[0]).ravel(), img[..., ::-1].ravel())
refused(lambda: rcdl.letterbox(img, 128, 128, backend="rga"))
refused(lambda: rcdl.cvt_color(img, "bgr888", "rgb888", backend="rga"))
if len(sys.argv) > 2:
    pipe = rcdl.Engine(sys.argv[2]).detector()
    rcdl.detect(pipe, np.zeros((480, 640, 3), dtype=np.uint8))
    print("pipeline ran")
print("RIGHT")
"""

# Anything but a signal: a result, or an exception with a text.
_ANY = """
import sys
import numpy as np, rcdl
what, model = sys.argv[1:3]
def engine(): e = rcdl.Engine(model); e.infer([np.zeros(e.input_shape(i), e.input_dtype(i)) for i in range(e.num_inputs)])
def decoder():
    n = sum(1 for _ in rcdl.decode_video(sys.argv[3], max_frames=20)) if sys.argv[3] else 0
    d = rcdl.VideoDecoder("h264")
    d.feed(bytes([0, 0, 0, 1, 0x67]) + bytes(64))
    print("pictures", n)
def encoder():
    e = rcdl.VideoEncoder(256, 256)
    for k in range(5): e.feed(np.zeros(256 * 384, dtype=np.uint8), 256, 256, pts_us=k)
    e.feed_end_of_stream()
    e.receive(200)
def jpeg():
    data = rcdl.JpegEncoder(256, 256).encode(np.zeros(256 * 384, dtype=np.uint8), 256, 256)
    rcdl.JpegDecoder().decode(data)
try: {"engine": engine, "decoder": decoder, "encoder": encoder, "jpeg": jpeg, "heap": lambda: rcdl.DmaBuf.alloc(4096)}[what]()
except Exception as e:
    assert str(e).strip(), "an exception without a text"
    assert not isinstance(e, (TypeError, AttributeError, NameError)), e  # (the test's own mistake)
    print("RAISED", type(e).__name__, str(e).splitlines()[0][:200])
print("RIGHT")
"""


_STREAM = "h264_1080p.h264"


@pytest.fixture(scope="module")
def deny(rcdl_mod, tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler")
    d = tmp_path_factory.mktemp("deny")
    (d / "deny.c").write_text(_DENY)
    subprocess.run([cc, "-shared", "-fPIC", "-U_FORTIFY_SOURCE", "-o", str(d / "deny.so"), str(d / "deny.c"), "-ldl"], check=True)

    def run(path, errno, child, *args):
        r = subprocess.run([sys.executable, "-c", child, *args], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, LD_PRELOAD=str(d / "deny.so"), DENY_PATH=path, DENY_ERRNO=str(errno)))
        assert r.returncode == 0 and "RIGHT" in r.stdout, f"exit {r.returncode}\n{r.stdout[-600:]}{r.stderr[-900:]}"
        print(r.stdout.strip())

    return run


@pytest.mark.parametrize("first", ["version", "available", "letterbox", "asked"])
@pytest.mark.parametrize("errno", [2, 13], ids=["missing", "not-permitted"])
def test_without_rga(deny, errno, first):
    model = os.path.join(os.environ.get("RCDL_MODELS", "models"), "yolov8n_rk3588.rnpu")
    deny("/dev/rga", errno, _RGA, first, *([model] if os.path.exists(model) else []))


@pytest.mark.parametrize("errno", [2, 13], ids=["missing", "not-permitted"])
@pytest.mark.parametrize("path,what", [("/dev/mpp", "decoder"), ("/dev/mpp", "encoder"), ("/dev/mpp", "jpeg"),
                                       ("/dev/dma_heap", "heap"), ("/dev/dma_heap", "decoder"), ("/dev/dma_heap", "encoder"),
                                       ("/dev/dma_heap", "jpeg"), ("/dev/dma_heap", "engine"), ("/dev/dri", "engine")])
def test_without_another_device(deny, model_path, path, what, errno):
    stream = os.path.join(os.environ.get("RCDL_STREAMS", "streams"), _STREAM)
    deny(path, errno, _ANY, what, model_path, stream if os.path.exists(stream) else "")


_SAYS = """
import sys, rcdl
make, *words = sys.argv[1:]
try: {"decoder": lambda: rcdl.VideoDecoder("h264"), "encoder": lambda: rcdl.VideoEncoder(256, 256),
      "jpeg": lambda: rcdl.JpegDecoder()}.get(make, lambda: rcdl.Engine(make))()
except rcdl.Error as e: text = str(e)
else: raise SystemExit("no error")
if "built without MPP" not in text and "RK3576 only" not in text:  # (a build or a chip that has none of it)
    for w in words: assert w in text, (w, text)
print("RIGHT", text)
"""


@pytest.mark.parametrize("make", ["decoder", "encoder", "jpeg"])
def test_the_error_names_the_vpu_and_the_permission(deny, make):
    deny("/dev/mpp", 13, _SAYS, make, "no permission", "/dev/mpp_service", "video")
    deny("/dev/mpp", 2, _SAYS, make, "there is no /dev/mpp_service")


def test_the_error_names_the_npu_and_the_permission(deny, tmp_path):
    model = tmp_path / "m.rnpu"
    model.write_bytes(b"x")
    deny("/dev/dri", 13, _SAYS, str(model), "no permission", "/dev/dri/", "render")
    deny("/dev/dri", 2, _SAYS, str(model), "kernel module")


@pytest.mark.parametrize("name", ["none.rnpu", "none.rknn"])
def test_a_missing_model_is_reported_before_a_missing_device(deny, name):
    deny("/dev/dri", 2, _SAYS, "/nonexistent/" + name, "cannot open model", "/nonexistent/" + name)

"""RCDL without Rockchip's librknnrt: the library loads, the open NPU backend
runs its .rnpu models, and only an .rknn model asks for librknnrt (or, in a
build without rknn_api.h, rcdl.WITH_RKNN false, for an .rnpu build of it).

librknnrt is loaded when an .rknn model first needs it (src/backend/rknn_dl.cc)
and is in no target's dependencies; RCDL_RKNNRT pointed at a path that does not
exist stands in for a system without it. Each case runs in a fresh process, as
the library is loaded (or not) once per process.

    PYTHONPATH=build:python pytest tests/test_without_rknnrt_py.py
"""
import os
import subprocess
import sys

import pytest

import board_models as bm

rcdl = pytest.importorskip("rcdl")

_RNPU = bm.model_path("resnet18_rk3588.rnpu")
_RKNN = bm.find_model("resnet18_rk3588.rknn", rknn_only=True)


def _run(code):
    env = dict(os.environ, RCDL_RKNNRT="/nonexistent/librknnrt.so", RCDL_OPEN_NPU="0")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_the_library_does_not_link_librknnrt():
    lib = os.path.join(os.path.dirname(rcdl.rcdl_py.__file__), "librcdl.so")
    if not os.path.exists(lib):
        pytest.skip("librcdl.so is not beside the module")
    out = subprocess.run(["readelf", "-d", lib], capture_output=True, text=True).stdout
    assert "librknnrt" not in out


@pytest.mark.skipif(not os.path.exists(_RNPU), reason="resnet18 .rnpu build missing")
def test_an_rnpu_model_runs_without_librknnrt():
    p = _run(f"""
import numpy as np, rcdl
e = rcdl.Engine({_RNPU!r})
out = e.infer(np.zeros((1, 224, 224, 3), np.uint8))
assert out[0].shape[-1] == 1000, out[0].shape
print("ok")
""")
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr[-500:]


@pytest.mark.skipif(not _RKNN, reason="no resnet18 .rknn for this chip staged")
def test_an_rknn_model_says_what_it_needs():
    p = _run(f"""
import rcdl
try:
    rcdl.Engine({_RKNN!r})
except Exception as e:
    print("refused:", e)
""")
    assert p.returncode == 0, p.stderr[-500:]
    assert "refused:" in p.stdout, p.stdout[-500:]
    if rcdl.WITH_RKNN:
        assert "librknnrt" in p.stdout and "RCDL_RKNNRT" in p.stdout, p.stdout[-500:]
    else:
        assert "without the .rknn path" in p.stdout and "scripts/rnpu" in p.stdout, p.stdout[-500:]


@pytest.mark.skipif(not (_RKNN and os.path.exists(_RNPU)), reason="needs a resnet18 .rknn for this chip and the .rnpu")
def test_the_machines_configuration_file_chooses_the_runtime(tmp_path):
    """open_npu in the configuration file stands in for RCDL_OPEN_NPU when the variable is not set at all;
    the variable, set, decides. (Without librknnrt an .rknn path loads only as the .rnpu beside it.)"""
    model = str(tmp_path / "m.rknn")  # (side by side under one name, whatever chips the files are named after)
    os.symlink(os.path.abspath(_RKNN), model)
    os.symlink(os.path.abspath(_RNPU), str(tmp_path / "m.rnpu"))
    code = f"import numpy as np, rcdl; rcdl.Engine({model!r}).infer(np.zeros((1, 224, 224, 3), np.uint8)); print('ok')"

    def run(text, variable=None):
        conf = tmp_path / "rcdl.conf"
        conf.write_text(text)
        env = {k: v for k, v in os.environ.items() if k != "RCDL_OPEN_NPU"}
        env.update(RCDL_RKNNRT="/nonexistent/librknnrt.so", RCDL_CONFIG=str(conf))
        if variable is not None:
            env["RCDL_OPEN_NPU"] = variable
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        return p.returncode == 0 and "ok" in p.stdout

    assert run("# the open runtime for every program\nopen_npu = 1\n")
    assert run("other = 3\n  open_npu=yes  # on\n")
    assert not run("open_npu = 0\n")
    assert not run("# open_npu = 1\n")
    assert not run("")
    assert not run("open_npu = 1\n", variable="0")   # the variable decides
    assert run("open_npu = 0\n", variable="1")

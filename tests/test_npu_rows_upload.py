# SPDX-License-Identifier: Apache-2.0
"""Host tests for a model input transpose followed by an fp16 upload. No NPU needed."""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rnpu_mpack", ROOT / "scripts/rnpu/mpack.py")
mpack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpack)


def graph(w=100, c=512):
    x, y = [1, w, c], [1, c, w]
    return {
        "inputs": [{"tensor": 0, "dtype": "f32", "layout": "plain"}],
        "tensors": [
            dict(name="enc", shape=x, where="cpu"),
            dict(name="transposed", shape=y, where="cpu"),
            dict(name="upload", shape=y, where="npu", c=c, h=1, w=w, root=-1, off=0, q=[1., 0], fmt="f16"),
            dict(name="roundtrip", shape=x, where="cpu"),
        ],
        "nodes": [
            {"op": "Transpose", "in": [0], "out": [1], "perm": [0, 2, 1]},
            {"op": "CpuToNpu", "in": [1], "out": [2]},
            {"op": "NpuToCpu", "in": [2], "out": [3], "rows": 1},
        ],
        "outputs": [3],
    }


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = shutil.which("c++")
    if sys.platform != "linux" or not cxx:
        pytest.skip("requires Linux and a C++17 compiler")
    exe = tmp_path_factory.mktemp("upload") / "probe"
    units = ["model", "conv", "const_pool", "pool", "program", "eltwise", "cpu_ops", "cpu_check", "cpu_index"]
    subprocess.run([cxx, "-std=c++17", "-O1", "-pthread", "-Iinclude", "-Isrc/npu", "tests/native/npu_rows_upload.cc",
                    *[f"src/npu/{u}.cc" for u in units], "-o", str(exe)], cwd=ROOT, check=True)
    return exe


def run(probe, tmp_path, model, x, threads=1, dump="-", **extra):
    path = tmp_path / "test.rnpu"
    path.write_bytes(mpack.dumps(model))
    env = {k: v for k, v in os.environ.items() if not k.startswith("RCDL_NPU_")}
    env.update(RCDL_NPU_BIG_CORES="0", **extra)
    return subprocess.run([probe, path, str(threads), "2", dump], env=env, input=x.tobytes(), capture_output=True,
                          timeout=20)


@pytest.mark.parametrize("w,c", [(100, 512), (33, 17), (7, 8), (1, 1), (16, 32), (31, 15)])
def test_packed_bytes_and_output(probe, tmp_path, w, c):
    m = graph(w, c)
    # Sample raw float bits, including infinities, NaNs and halfway cases.
    x = np.random.default_rng(42).integers(0, 2**32, size=w*c, dtype=np.uint32)
    x[:min(8, x.size)] = [0, 0x80000000, 0x7f800000, 0x7fc00123, 0x7f800001, 0x3f801000, 1, 0xff800000][:x.size]
    plain = run(probe, tmp_path, m, x, RCDL_NPU_NO_FUSE="1")
    assert plain.returncode == 0 and b"rows from input" not in plain.stderr, plain.stderr
    assert len(plain.stdout) == w * ((c+7)//8*16 + c*4)
    for threads in (1, 3):
        folded = run(probe, tmp_path, m, x, threads)
        assert folded.returncode == 0 and b"rows from input" in folded.stderr, folded.stderr
        assert folded.stdout == plain.stdout


def test_other_input_consumer_and_explicit_dump(probe, tmp_path):
    m = graph()
    m["tensors"].extend([dict(name="pad", shape=[1, 1, 512], where="cpu", data=bytes(512 * 4)),
                         dict(name="hidden", shape=[1, 101, 512], where="cpu")])
    m["nodes"].append({"op": "Concat", "in": [0, 4], "out": [5], "axis": 1})
    m["outputs"].append(5)
    x = np.random.default_rng(5).standard_normal((1, 100, 512), dtype=np.float32)
    folded = run(probe, tmp_path, m, x, dump=tmp_path)
    assert folded.returncode == 0 and b"rows from input" in folded.stderr, folded.stderr
    assert folded.stdout.endswith(x.tobytes() + bytes(512 * 4))
    assert np.load(tmp_path / "transposed.npy").tobytes() == x.transpose(0, 2, 1).tobytes()
    dumped = run(probe, tmp_path, m, x, RCDL_NPU_DUMP=str(tmp_path))
    assert dumped.returncode == 0 and b"rows from input" not in dumped.stderr, dumped.stderr
    assert dumped.stdout == folded.stdout


@pytest.mark.parametrize("kind", ["input_output", "observable", "multiple", "rows", "scale", "zero_point",
                                  "pc_scale", "pc_zp", "int8", "npu_shape", "hw", "perm", "slice", "view",
                                  "dyn_w", "dyn_b", "no_reuse", "poison", "intermediate", "gap", "layout", "dtype"])
def test_not_folded(probe, tmp_path, kind):
    m = graph(16, 16)
    t, nodes = m["tensors"], m["nodes"]
    y, upload = t[2], nodes[1]
    extra = {}
    if kind == "input_output":
        m["outputs"].append(0)
    elif kind == "observable":
        m["outputs"].append(1)
    elif kind == "multiple":
        t.append(dict(t[1], name="copy"))
        nodes.append({"op": "Identity", "in": [1], "out": [4]})
        m["outputs"].append(4)
    elif kind in ("layout", "dtype"):
        m["inputs"][0][kind] = "unknown"
    elif kind in ("intermediate", "gap"):
        t.append(dict(t[0], name="copy"))
        if kind == "intermediate":
            nodes[0]["in"] = [4]
        nodes.insert(int(kind == "gap"), {"op": "Identity", "in": [0], "out": [4]})
    elif kind == "rows":
        upload["rows"] = 1
    elif kind == "scale":
        y["q"][0] = 1.25
    elif kind == "zero_point":
        y["q"][1] = 3
    elif kind in ("pc_scale", "pc_zp"):
        upload[kind] = [1.] * 16
    elif kind == "int8":
        y["fmt"] = "i8"
    elif kind == "npu_shape":
        y["shape"] = [1, 256]
    elif kind == "hw":
        y.update(h=2, w=8)
    elif kind == "perm":
        nodes[0]["perm"] = [0, 1, 2]
    elif kind == "slice":
        upload.update(at=0, rows=1)
    elif kind == "view":
        t.append(dict(y, name="view", root=2))
    elif kind in ("dyn_w", "dyn_b"):
        nodes[-1][kind] = 1
    else:
        extra["RCDL_NPU_" + kind.upper()] = "1"
    x = np.arange(256, dtype=np.float32)
    a = run(probe, tmp_path, m, x, **extra)
    b = run(probe, tmp_path, m, x, RCDL_NPU_NO_FUSE="1")
    assert a.returncode == b.returncode == 0 and b"rows from input" not in a.stderr, a.stderr
    assert a.stdout == b.stdout


@pytest.mark.parametrize("bad", ["dims", "alias", "perm", "slice"])
def test_rejected_before_optimization(probe, tmp_path, bad):
    m = graph()
    if bad == "dims":
        m["tensors"][1]["shape"][-1] += 1
    elif bad == "alias":
        m["nodes"][0]["out"] = [0]
    elif bad == "perm":
        m["nodes"][0]["perm"] = [0, 1, 1]
    else:
        m["nodes"][1]["at"] = 0
    x = np.zeros((100, 512), np.float32)
    a = run(probe, tmp_path, m, x)
    b = run(probe, tmp_path, m, x, RCDL_NPU_NO_FUSE="1")
    assert a.returncode == b.returncode == 1 and a.stderr == b.stderr

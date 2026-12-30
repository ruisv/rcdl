"""The language-model engine (src/llm/qwen35.cc) run without an NPU: tests/native/npu_on_cpu.cc computes
its 1x1 convolutions in the NPU's tensor layouts. Small synthetic checkpoints of every architecture give
the same bits with any number of threads and with blocks overlapped or not, and Model::encode gives the
same rows whether it leaves out what the wanted positions do not need or not. Needs an aarch64 compiler."""
import importlib.util
import platform
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["src/llm/qwen35.cc", "src/llm/weights.cc", "src/core/status.cc", "tests/native/npu_on_cpu.cc",
           "tests/native/llm_engine_dump.cc"]


def _checkpoints():
    spec = importlib.util.spec_from_file_location("llm_convert_checkpoints", ROOT / "tests" / "test_llm_convert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ck = _checkpoints()


def _dense_with(**keys):
    """A dense checkpoint with other config keys: looped layers, another activation."""
    def make(d):
        ck._tiny_dense(d)
        cfg = ck.json.loads((d / "config.json").read_text())
        (d / "config.json").write_text(ck.json.dumps({**cfg, **keys}))
    return make


D1 = ("conv", "full_attention", "sliding_attention", "conv", "full_attention", "conv")  # encode()'s layer order
MODELS = {
    "qwen35": lambda d: ck._tiny_checkpoint(d, kh=4, vh=4),
    "dense": ck._tiny_dense,
    "lfm3": ck._tiny_lfm3,
    "d1": lambda d: ck._tiny_lfm3(d, D1),
    "ernie": ck._tiny_ernie,
    "looped": _dense_with(num_loops=2),
    "gelu": _dense_with(hidden_act="gelu"),
}


@pytest.fixture(scope="module")
def dump(tmp_path_factory):
    if platform.machine() not in ("aarch64", "arm64") or platform.system() != "Linux":
        pytest.skip("the engine builds on aarch64 Linux")
    d = tmp_path_factory.mktemp("engine")
    exe = d / "llm_engine_dump"
    jobs = []
    try:
        for s in SOURCES:  # (the library's flags)
            o = d / (Path(s).name + ".o")
            jobs.append((o, subprocess.Popen(
                ["c++", "-std=gnu++17", "-O3", "-pthread", "-I", str(ROOT / "include"), "-I", str(ROOT / "src"),
                 "-I", str(ROOT / "src" / "llm"), "-c", str(ROOT / s), "-o", str(o)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    for _, p in jobs:
        out, _ = p.communicate()
        assert p.returncode == 0, out
    subprocess.run(["c++", *[str(o) for o, _ in jobs], "-pthread", "-o", str(exe)], check=True)
    return exe


def test_npu_layouts(dump, tmp_path):
    """The NPU's layouts, the sandwich norm and the MLP's gate against plain loops, any number of rows and any range of them."""
    exe = tmp_path / "llm_io_test"
    objs = [str(dump.parent / (Path(s).name + ".o")) for s in SOURCES[1:4]]
    subprocess.run(["c++", "-std=gnu++17", "-O3", "-pthread", "-w", "-I", str(ROOT / "include"), "-I", str(ROOT / "src"),
                    str(ROOT / "tests/native/llm_io_test.cc"), *objs, "-o", str(exe)], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def _small(path, tensors, write=ck.cv.write_safetensors):
    """The checkpoint at a trained model's magnitudes (rows of about unit length), within fp16."""
    if str(path).endswith("model.safetensors"):
        tensors = [(k, v / np.float32(np.sqrt(v.shape[1])) if v.ndim == 2 and "embed" not in k else v)
                   for k, v in tensors]
    write(path, tensors)


@pytest.mark.parametrize("precision", ["fp16", "w8"])
@pytest.mark.parametrize("name", list(MODELS))
def test_threads_overlap_and_pruning_change_no_bit(dump, tmp_path, monkeypatch, name, precision):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with monkeypatch.context() as m:
        m.setattr(ck.cv, "write_safetensors", _small)
        MODELS[name](src)
    ck.cv.convert(str(src), str(dst), precision)
    got = []
    for threads, overlap in ((1, 0), (1, 1), (3, 1), (8, 0)):
        out = tmp_path / "out"
        r = subprocess.run([str(dump), str(dst), str(out), str(threads), str(overlap), "16", "checks"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert r.stdout == f"streaming {'refused' if name in ('lfm3', 'd1', 'looped') else 'works'}\n"
        got.append(out.read_bytes())
    assert len(got[0]) > 100_000
    for i, g in enumerate(got[1:], 1):
        assert g == got[0], f"run {i} differs from one thread, one block at a time"


def test_cancel_prompt(dump, tmp_path, monkeypatch):
    """Each prefill schedule with and without a draft layer, images, saved state and another sequence."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(ck.cv, "write_safetensors", _small)
        MODELS["qwen35"](src)
    ck.cv.convert(str(src), str(dst), "w8")
    exe = tmp_path / "cancel"
    objs = [str(dump.parent / (Path(s).name + ".o")) for s in SOURCES[:-1]]
    subprocess.run(["c++", "-std=gnu++17", "-O3", "-pthread", "-I", str(ROOT / "include"),
                    str(ROOT / "tests/native/llm_cancel.cc"), *objs, "-o", str(exe)], check=True)
    subprocess.run([str(exe), str(dst)], check=True, timeout=60)

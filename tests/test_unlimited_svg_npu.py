"""Synthetic Unlimited-SVG assets. No Torch, ONNX compiler or checkpoints needed."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1]/"python/rcdl/llm/unlimited_svg_npu.py"
spec = importlib.util.spec_from_file_location("unlimited_svg_npu_tested", MODULE)
svg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(svg)


def config(root):
    root.mkdir(exist_ok=True)
    original = {"arch": "unlimited_svg", "precision": "w8", "unlimited_svg": {},
                "files": {"text.safetensors": "original"}}
    path = root/"model.json"
    path.write_text(json.dumps(original))
    return path


def test_invalid_target_before_reading_weights(tmp_path):
    manifest = config(tmp_path)
    old = manifest.read_bytes()
    other = tmp_path/"saved"
    other.mkdir()
    (other/"unrelated.rnpu").write_bytes(b"unrelated")
    (tmp_path/"link").symlink_to(other, target_is_directory=True)
    for target in ("", ".", "..", "sub/folder", str(other), "link"):
        with pytest.raises(ValueError):
            svg.export_text(str(tmp_path), out_name=target)
    with pytest.raises(ValueError, match="jobs"):
        svg.export_vision(str(tmp_path), "unused", jobs=0)
    assert old == manifest.read_bytes()
    assert (other/"unrelated.rnpu").read_bytes() == b"unrelated"


def test_refuse_foreign_model_and_shared_graph_folder(tmp_path):
    path = config(tmp_path)
    model = json.loads(path.read_bytes())
    path.write_text(json.dumps(dict(model, arch="other")))
    with pytest.raises(ValueError, match="Unlimited-SVG"):
        svg.export_text(str(tmp_path))
    model["unlimited_svg"]["vision_npu"] = {"dir": "text_npu"}
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="distinct"):
        svg.export_text(str(tmp_path))


def test_activation_samples(tmp_path):
    one = svg._load_prefill_samples(str(tmp_path), SimpleNamespace(from_numpy=np.asarray))
    data = np.arange(276*1280, dtype="<f4")
    name = tmp_path/"mix_03.bin"
    data.tofile(name)
    assert np.array_equal(one("mix", 3), data.reshape(276, 1280))
    name.write_bytes(data.tobytes()+b"x")
    with pytest.raises(RuntimeError, match="expected"):
        one("mix", 3)
    data[-1] = np.nan
    data.tofile(name)
    with pytest.raises(RuntimeError, match="invalid"):
        one("mix", 3)


@pytest.mark.parametrize("shape", [(77, 50), (57, 83), (64, 64), (4096, 1)])
def test_prep_matches_rgb_padding_and_drops_alpha(tmp_path, shape):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path/"image.png"
    Image.new("RGBA", shape, (5, 45, 215, 0)).save(path)
    got = svg._prep_image(path, SimpleNamespace(from_numpy=np.asarray))
    assert got.shape == (1, 3, 1024, 1024)
    w, h = [max(1, round(n / max(shape)*1024)) for n in shape]
    x, y = round((1024-w)/2), round((1024-h)/2)
    want = np.full((3,1024,1024), 127, dtype=np.float32)
    want[:,y:y+h,x:x+w] = np.array([5,45,215])[:,None,None]
    np.testing.assert_allclose(got[0], want/127.5-1, atol=1e-7, rtol=0)


def put(file, scales=(0.5, 2.0), offsets=(0, 8)):
    q = np.arange(-4,4, dtype=np.int8)
    sc = np.array(scales, dtype="<f4")
    header = {"q": {"dtype": "I8", "shape": [2, 4], "data_offsets": offsets},
              "q.scale": {"dtype": "F32", "shape": [len(sc)], "data_offsets": [64, 64+sc.nbytes]}}
    raw = json.dumps(header).encode()
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + q.tobytes().ljust(64, b"\0") + sc.tobytes())


def test_per_row_scales_and_tensor_extents(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=np.asarray))
    p = tmp_path/"text.safetensors"
    reader = svg._TextLayerReader(p)
    put(p)
    reader.load()
    np.testing.assert_array_equal(reader.qmat_t("q"), [[-2,-1.5,-1,-.5],[0,2,4,6]])
    reader.close()
    for bad in [{"scales": [1.]}, {"scales": [np.nan, 2.]}, {"scales": [1., 0.]},
                {"offsets": (-1, 7)}, {"offsets": (2, 1)}, {"offsets": (0, 7)},
                {"offsets": (70, 78)}, {"offsets": [0.5, 8]}]:
        put(p, **bad)
        reader.load()
        with pytest.raises(ValueError):
            reader.qmat_t("q")
        reader.close()
    for bad in [b"short", struct.pack("<Q", 2**64-1), struct.pack("<Q", 3)+b"{}"]:
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            reader.load()
        reader.close()


def test_failed_compile_and_unrelated_graph(tmp_path, monkeypatch):
    mp = config(tmp_path)
    original, _, out = svg._export_inputs(tmp_path, "text_npu", "text", 1)
    out.mkdir()
    (out/"first.rnpu").write_bytes(b"old")
    (out/"unrelated.rnpu").write_bytes(b"user data")
    work = tmp_path/"work"
    work.mkdir()
    tasks = [("first.rnpu", None, None), ("second.rnpu", None, None)]
    def compile_one(_onnx, target, _sample, _scripts):
        if target.name == "second.rnpu":
            raise RuntimeError("synthetic failure")
        target.write_bytes(b"new")
    monkeypatch.setattr(svg, "_compile_rnpu", compile_one)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        svg._compile_all(tasks, work, None, 1)
    assert mp.read_bytes() == original and (out/"first.rnpu").read_bytes() == b"old"
    assert (out/"unrelated.rnpu").read_bytes() == b"user data"


@pytest.mark.parametrize("stop", ["none", "manifest", "model", "concurrent"])
def test_publish_rolls_back_changes(tmp_path, monkeypatch, stop):
    mp = config(tmp_path)
    original, _, out = svg._export_inputs(tmp_path, "text_npu", "text", 1)
    out.mkdir()
    (out/"q.rnpu").write_bytes(b"old")
    (out/"foreign.rnpu").write_bytes(b"preserved")
    (out/"manifest.json").write_bytes(b"previous")
    staged = out/"tmp"/"graphs"
    staged.mkdir(parents=True)
    (staged/"q.rnpu").write_bytes(b"new")
    (staged/"another.rnpu").write_bytes(b"newer")
    manifest = {"format": "rcdl-unlimited-svg-text-npu", "version": 1, "precision": "fp16"}
    original_replace = Path.replace
    def replace(self, target):
        if (stop == "model" and target == mp) or (stop == "manifest" and self == staged/"manifest.json"):
            raise OSError("injected write failure")
        return original_replace(self, target)
    monkeypatch.setattr(Path, "replace", replace)
    if stop == "concurrent":
        mp.write_bytes(b"changed")
    if stop != "none":
        with pytest.raises((OSError, RuntimeError)):
            svg._publish(out, staged, original, "text", manifest, {})
        assert (out/"q.rnpu").read_bytes() == b"old"
        assert (out/"manifest.json").read_bytes() == b"previous"
        assert not (out/"another.rnpu").exists()
        assert mp.read_bytes() == (b"changed" if stop == "concurrent" else original)
    else:
        svg._publish(out, staged, original, "text", manifest, {})
        model = json.loads(mp.read_bytes())
        assert model["unlimited_svg"]["text_npu"]["dir"] == "text_npu"
        assert model["files"]["text.safetensors"] == "original"
        assert model["files"]["text_npu/q.rnpu"] == hashlib.sha256(b"new").hexdigest()
        assert "text_npu/foreign.rnpu" not in model["files"]
        assert json.loads((out/"manifest.json").read_bytes()) == manifest
    assert (out/"foreign.rnpu").read_bytes() == b"preserved"


def test_preserve_backups_after_failed_rollback(tmp_path, monkeypatch):
    original = config(tmp_path).read_bytes()
    out = tmp_path/"text_npu"
    work = out/"tmp"
    staged = work/"graphs"
    staged.mkdir(parents=True)
    (out/"manifest.json").write_bytes(b"old")
    target = out/"manifest.json"
    original_replace = Path.replace

    def deny(self, dest):
        if dest == target:
            raise OSError("replace denied")
        return original_replace(self, dest)

    monkeypatch.setattr(Path, "replace", deny)
    with pytest.raises(OSError, match="denied"):
        svg._publish(out, staged, original, "text", {"format": "test"}, {})
    svg._cleanup(work, False)
    assert (work/"previous"/"manifest.json").read_bytes() == b"old"


def test_graph_sets_and_both_manifests(tmp_path, monkeypatch):
    """Run the full scheduling/registration code with tiny tensor and compiler stand-ins."""
    from contextlib import nullcontext

    class Tensor:
        def __init__(self, data):
            self.numpy = lambda: data
        def to(self, *_):
            return self
        detach = cpu = to

    class Identity:
        def __init__(self, *_):
            pass
        def eval(self):
            return self
        def __call__(self, x, *_):
            return x

    def export(_module, inputs, path, **kwargs):
        assert len(inputs) == len(kwargs["input_names"])
        Path(path).write_text(json.dumps(kwargs["input_names"]))

    def compile_one(onnx, graph, sample, scripts):
        with np.load(sample) as inputs:
            names = json.loads(onnx.read_text())
            assert names == inputs.files
            assert len(names) == (2 if onnx.name.startswith("sam_post_") else 1)
        graph.write_bytes(onnx.name.encode())

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), device=str,
                            no_grad=nullcontext, from_numpy=Tensor, onnx=SimpleNamespace(export=export))
    monkeypatch.setitem(sys.modules, "torch", torch)
    x = Tensor(np.ones((2, 3), dtype=np.float32))
    monkeypatch.setattr(svg, "_make_modules", lambda *_: (Identity,) * 4)
    monkeypatch.setattr(svg, "_make_text_modules", lambda *_: (Identity,) * 4)
    monkeypatch.setattr(svg, "_load_prefill_samples", lambda *_: lambda *_: x)
    monkeypatch.setattr(svg, "_reference_vision", lambda *_: ([(x,x,x)]*12, [(x,x,x)]*24, x))
    monkeypatch.setattr(svg, "_load_state", lambda _: {})
    monkeypatch.setattr(svg, "_prep_image", lambda *_: x)
    monkeypatch.setattr(svg, "_compile_rnpu", compile_one)
    mp = config(tmp_path)
    put(tmp_path/"text.safetensors")
    vision = svg.export_vision(str(tmp_path), "unused", out_name="vision", jobs=2)
    text = svg.export_text(str(tmp_path), jobs=2)
    model = json.loads(mp.read_bytes())
    assert model["unlimited_svg"]["vision_npu"]["dir"] == "vision"
    assert model["unlimited_svg"]["text_npu"]["prefill_tokens"] == 276
    for sub, manifest, count, names in [
            ("vision", vision, 49, vision["sam"]["pre"] + vision["sam"]["post"]
             + vision["clip"]["files"] + [vision["projector"]]),
            ("text_npu", text, 36, text["attn_qkv"] + text["attn_o"] + text["shared"] + [text["dense"]])]:
        path = tmp_path/sub
        assert len(set(names)) == count
        assert set(names + ["manifest.json"]) == {p.name for p in path.iterdir()}
        assert json.loads((path/"manifest.json").read_bytes()) == manifest
        for asset in path.iterdir():
            assert model["files"][f"{sub}/{asset.name}"] == hashlib.sha256(asset.read_bytes()).hexdigest()


def test_compile_projection_with_real_rnpu(tmp_path):
    """Exercise the subprocess and sample format with a small synthetic ONNX graph."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h = onnx.helper
    shape = [276, 32]
    rng = np.random.default_rng(555)
    source = tmp_path/"proj.onnx"
    sample = tmp_path/"sample.npz"
    graph = h.make_graph(
        [h.make_node("MatMul", ["in0", "weight"], ["out"])], "projection",
        [h.make_tensor_value_info("in0", onnx.TensorProto.FLOAT, shape)],
        [h.make_tensor_value_info("out", onnx.TensorProto.FLOAT, shape)],
        [onnx.numpy_helper.from_array(rng.standard_normal((32, 32)).astype(np.float32), "weight")])
    onnx.save(h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]), str(source))
    np.savez(sample, in0=rng.standard_normal(shape).astype(np.float32))
    staged = svg._compile_all([("proj.rnpu", source, sample)], tmp_path, None, 1)
    assert (staged/"proj.rnpu").read_bytes().startswith(b"RNPU")


def test_compiler_cpu_warnings(tmp_path, monkeypatch, capsys):
    # Summaries from the compiled vision and text graphs, with temporary paths omitted.
    summaries = {
        "clip_block_00.rnpu": "275 nodes, 265 tensors; CpuToNpu:1 NpuAdd:12 NpuConv:118 NpuDpu:142 NpuToCpu:2",
        "clip_block_22.rnpu": "286 nodes, 275 tensors; CpuToNpu:9 Mul:1 NpuAdd:11 NpuConv:118 NpuDpu:142 NpuToCpu:4 Split:1",
        "qkv_00.rnpu": "3 nodes, 4 tensors; CpuToNpu:1 NpuConv:1 NpuToCpu:1",
        "shared_11.rnpu": "15 nodes, 17 tensors; CpuToNpu:3 Mul:1 NpuAdd:2 NpuConv:5 NpuToCpu:3 Split:1",
        "dense_mlp.rnpu": "12 nodes, 13 tensors; CpuToNpu:2 Mul:2 NpuConv:4 NpuToCpu:4",
    }

    def compile_one(_onnx, target, _sample, _scripts):
        target.write_bytes(b"graph")
        return f"rnpu: {target}: {summaries[target.name]}"

    monkeypatch.setattr(svg, "_compile_rnpu", compile_one)
    svg._compile_all([(name, None, None) for name in summaries], tmp_path, None, 2)
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning:")]
    assert sorted(warnings) == [
        "warning: clip_block_22.rnpu: CPU operators: Mul:1 Split:1",
        "warning: dense_mlp.rnpu: CPU operators: Mul:2",
        "warning: shared_11.rnpu: CPU operators: Mul:1 Split:1",
    ]
    assert not svg._cpu_ops("rnpu: cpu: CpuToNpu:1 NpuToCpu:1; npu: NpuConv:1")
    assert svg._cpu_ops("rnpu: cpu: Mul:1; npu: NpuConv:1") == "Mul:1"

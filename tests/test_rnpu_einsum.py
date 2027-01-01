# SPDX-License-Identifier: Apache-2.0
"""The RNPU compiler's batched-Einsum lowering.

SuperGlue's attention exports Einsum nodes whose general CPU kernel is far too
slow at N=1024. The compiler rewrites the two batched-matrix-product forms to
Transpose + MatMul; these tests pin both the saved values and the forms it must
leave alone.
"""
import sys
import pathlib

import numpy as np
import pytest

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from onnx import TensorProto as T, helper as h, save  # noqa: E402

from rnpu import ir  # noqa: E402


def _model(path, equation, sa, sb, so):
    model = h.make_model(
        h.make_graph(
            [h.make_node("Einsum", ["a", "b"], ["y"], equation=equation)],
            "einsum",
            [h.make_tensor_value_info("a", T.FLOAT, sa), h.make_tensor_value_info("b", T.FLOAT, sb)],
            [h.make_tensor_value_info("y", T.FLOAT, so)],
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )
    model.ir_version = 8
    save(model, str(path))
    return str(path)


@pytest.mark.parametrize(
    "equation,sa,sb,so",
    [
        # SuperGlue attention scores: [B,D,H,N] x [B,D,H,M] -> [B,H,N,M].
        ("bdhn,bdhm->bhnm", (1, 3, 8, 4), (1, 3, 8, 5), (1, 8, 4, 5)),
        # SuperGlue weighted sum: [B,H,N,M] x [B,D,H,M] -> [B,D,H,N].
        ("bhnm,bdhm->bdhn", (1, 8, 5, 4), (1, 3, 8, 4), (1, 3, 8, 5)),
    ],
)
def test_batched_einsum_becomes_matmul_with_the_same_values(tmp_path, equation, sa, sb, so):
    path = _model(tmp_path / "einsum.onnx", equation, sa, sb, so)
    g = ir.load(path)
    rng = np.random.default_rng(7)
    feeds = {
        "a": rng.standard_normal(sa).astype(np.float32),
        "b": rng.standard_normal(sb).astype(np.float32),
    }
    ir.probe(g, feeds)
    want = ir.run(g, feeds)["y"]

    assert ir.lower_einsum(g) == 1
    assert not any(n.op == "Einsum" for n in g.nodes)
    assert sum(n.op == "MatMul" for n in g.nodes) == 1

    got = ir.run(g, feeds)["y"]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    assert list(g.shape["y"]) == list(so)


def test_einsum_with_an_ellipsis_is_left_alone(tmp_path):
    sa, sb, so = (2, 4, 3), (2, 3, 5), (2, 4, 5)
    path = _model(tmp_path / "ellipsis.onnx", "...ij,...jk->...ik", sa, sb, so)
    g = ir.load(path)
    ir.probe(g, {"a": np.ones(sa, np.float32), "b": np.ones(sb, np.float32)})

    assert ir.lower_einsum(g) == 0
    assert [n.op for n in g.nodes] == ["Einsum"]

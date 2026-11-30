# SPDX-License-Identifier: Apache-2.0
"""Run-time weights (an attention's K and V) read straight from the NPU's fp16 tensor give the
same bits as through the CPU's float copy (RCDL_NPU_NO_DIRECT=1). The open backend reads the
variable when a model loads, so each side is a process of its own."""
import os
import subprocess
import sys

import numpy as np
import pytest

import board_models as bm

pytest.importorskip("rcdl")

MODELS = ["matcha_zh_en_enc_l128_fp16_rk3588", "siglip_b16_224_fp16_rk3588", "kws_zipformer_zh_en_3m_c16_fp16_rk3588",
          "yolo26n_rk3588", "edge_sam_3x_decoder_fp16_rk3588"]
CODE = """
import sys, numpy as np, rcdl
e = rcdl.Engine(sys.argv[1]); rng = np.random.default_rng(3)
for i in range(e.num_inputs):
    s, d = e.input_shape(i), e.input_dtype(i)
    e.set_input(i, rng.integers(0, 256, s).astype(d) if np.issubdtype(d, np.integer) else rng.random(s).astype(d))
for _ in range(2): e.run()
np.savez(sys.argv[2], *[np.asarray(e.output(k)) for k in range(e.num_outputs)])
"""


@pytest.mark.parametrize("name", MODELS)
def test_the_same_bits_as_through_floats(tmp_path, name):
    f = os.path.join(bm.MODELS, name + ".rnpu")
    if not os.path.isfile(f):
        pytest.skip(f"no {name}.rnpu staged")
    out = {}
    for tag, env in (("direct", {}), ("floats", {"RCDL_NPU_NO_DIRECT": "1"})):
        e = dict(os.environ, RCDL_OPEN_NPU="1", **env)
        subprocess.run([sys.executable, "-c", CODE, f, str(tmp_path / f"{tag}.npz")], check=True, env=e, timeout=300)
        z = np.load(tmp_path / f"{tag}.npz")
        out[tag] = [z[k] for k in z.files]
    assert out["direct"] and len(out["direct"]) == len(out["floats"])
    for a, b in zip(out["direct"], out["floats"]):
        np.testing.assert_array_equal(a, b)

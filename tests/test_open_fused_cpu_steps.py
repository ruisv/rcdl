# SPDX-License-Identifier: Apache-2.0
"""The open backend's fused CPU steps (RMSNorm in one step; an fp16 conversion with the addition or
multiplication after it) give the same bits as the steps one by one (RCDL_NPU_NO_FUSE=1). The open
backend reads the variable when a model loads, so each side is a process of its own. The RMSNorm
chains are in the language models' vision encoders, whose pieces come from the model directory in
RCDL_LLM_D1 or RCDL_LLM_LFM3_VL when one is set."""
import glob
import os
import subprocess
import sys

import numpy as np
import pytest

import board_models as bm

pytest.importorskip("rcdl")

MODELS = ["edgetam_memattn_1024_fp16", "pp_doclayout_plus_l_800_fp16", "siglip_b16_224_fp16_rk3588",
          "edgetam_dec_p2_fp16"]
CODE = """
import sys, numpy as np, rcdl
e = rcdl.Engine(sys.argv[1]); rng = np.random.default_rng(3)
for i in range(e.num_inputs):
    s, d = e.input_shape(i), e.input_dtype(i)
    e.set_input(i, rng.integers(0, 256, s).astype(d) if np.issubdtype(d, np.integer) else rng.random(s).astype(d))
for _ in range(2): e.run()
np.savez(sys.argv[2], *[np.asarray(e.output(k)) for k in range(e.num_outputs)])
"""


def _same_bits(tmp_path, f):
    out = {}
    for tag, env in (("fused", {}), ("steps", {"RCDL_NPU_NO_FUSE": "1"})):
        e = dict(os.environ, RCDL_OPEN_NPU="1", **env)
        subprocess.run([sys.executable, "-c", CODE, f, str(tmp_path / f"{tag}.npz")], check=True, env=e, timeout=300)
        z = np.load(tmp_path / f"{tag}.npz")
        out[tag] = [z[k] for k in z.files]
    assert out["fused"] and len(out["fused"]) == len(out["steps"])
    for a, b in zip(out["fused"], out["steps"]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", MODELS)
def test_conversions_with_their_sums_give_the_same_bits(tmp_path, name):
    f = os.path.join(bm.MODELS, name + ".rnpu")
    if not os.path.isfile(f):
        pytest.skip(f"no {name}.rnpu staged")
    _same_bits(tmp_path, f)


def test_rmsnorm_in_one_step_gives_the_same_bits(tmp_path):
    for env in ("RCDL_LLM_D1", "RCDL_LLM_LFM3_VL"):
        pieces = sorted(glob.glob(os.path.join(os.environ.get(env, "") or "/nonexistent", "vision_*_p*.rnpu")))
        if pieces:
            break
    else:
        pytest.skip("no vision encoder in pieces: set RCDL_LLM_D1 or RCDL_LLM_LFM3_VL to a model directory")
    for f in pieces:
        _same_bits(tmp_path, f)

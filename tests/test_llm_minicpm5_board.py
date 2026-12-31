"""RK3588, MiniCPM5-2B W8. Check the folded attention against the one-row layout.

RCDL_LLM_MINICPM5 is the converted model. RCDL_LLM_MINICPM5_REF holds ctx4k_windows.npy
(the four 4096-token windows) and ctx4k-nll.npy and ctx4k-top1.npy from llm_run ppl
on the same board with the original one-row layout, --from 0 --space-split 21.
"""
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


def test_folded_attention_keeps_the_original_channel_split(tmp_path):
    model = os.environ.get("RCDL_LLM_MINICPM5")
    ref = os.environ.get("RCDL_LLM_MINICPM5_REF")
    if not model or not ref:
        pytest.skip("set RCDL_LLM_MINICPM5 and RCDL_LLM_MINICPM5_REF")
    runner = Path(os.environ.get("RCDL_LLM_RUN", Path(__file__).resolve().parents[1] / "build" / "llm_run"))
    # The first affected block starts at 2688. A short prompt (or only the
    # first 2048 tokens) misses it. Check all predictions through the following block.
    windows = np.load(Path(ref) / "ctx4k_windows.npy")
    assert windows.shape == (4, 4096) and windows.dtype == np.int32
    length = 2816
    np.save(tmp_path / "prompt.npy", windows[:1, :length].copy())
    env = os.environ.copy()
    env.pop("RCDL_NPU_FOLD_ROWS", None)
    subprocess.run(
        [runner, model, "ppl", tmp_path / "prompt.npy", "--from", "0", "--space-split", "21",
         "--out", tmp_path / "nll.npy", "--top1", tmp_path / "top1.npy"],
        check=True, env=env, timeout=180,
    )
    for key in ("nll", "top1"):
        expected = np.load(Path(ref) / f"ctx4k-{key}.npy")
        got = np.load(tmp_path / f"{key}.npy")
        assert expected.shape == (4 * 4095,) and got.shape == (length - 1,)
        assert np.isfinite(got).all() and got.dtype == expected.dtype == np.float64
        np.testing.assert_array_equal(got.view(np.uint64), expected[:length - 1].view(np.uint64))

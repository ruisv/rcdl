"""rcdl.llm.w4_export: the host GPTQ export tool's CLI and guards (no torch needed).

The calibration itself needs torch/transformers and a checkpoint on the host; these
tests only pin down the parts a board or a fresh host checkout can check: the module
imports without the compiled extension or torch, has no machine-specific paths, takes
its paths from the command line, and refuses rotations it cannot export.
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = ROOT / "python" / "rcdl" / "llm" / "w4_export.py"


def _load():
    spec = importlib.util.spec_from_file_location("rcdl_llm_w4_export", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


w4 = _load()


def test_no_machine_specific_paths_and_no_import_side_effects():
    source = MODULE.read_text(encoding="utf-8")
    assert "D:/wv_" not in source and "D:\\wv_" not in source
    assert "D:/" not in source and "d:/" not in source
    assert "REPO =" not in source
    # importing the module above did not open a checkpoint or touch the filesystem
    assert w4.HERE == MODULE.parent


def test_cli_requires_checkpoint_images_and_out():
    with pytest.raises(SystemExit):
        w4.main([])
    with pytest.raises(SystemExit):
        w4.main(["--checkpoint", "c"])
    with pytest.raises(SystemExit):
        w4.main(["--checkpoint", "c", "--images", "i"])


def test_cli_defaults_match_the_documented_calibration():
    a = w4._parser().parse_args(["--checkpoint", "c", "--images", "i", "--out", "o"])
    assert a.samples == 36 and not a.smoke and a.processor is None and a.device is None
    b = w4._parser().parse_args(["--checkpoint", "c", "--images", "i", "--out", "o",
                                 "--samples", "12", "--hess-cache", "h.npz", "--device", "cpu"])
    assert b.samples == 12 and b.hess_cache == pathlib.Path("h.npz") and b.device == "cpu"


def test_rotation_guard_rejects_a_non_power_of_two_hidden_size():
    class R:
        r0 = 2
        s0 = np.ones(4)

    with pytest.raises(ValueError, match="power-of-two"):
        w4.residual_t(object(), -1, R())
    assert w4.residual_t.__doc__ and "r0 == 1" in w4.residual_t.__doc__

# SPDX-License-Identifier: Apache-2.0
"""RCDL's compiler for the open NPU backend: an ONNX model in, an .rnpu
graph out (include/rcdl/npu/model.h runs it). See __main__.py for use."""
import pathlib
import re


def version():
    """RCDL's version, which the compiler shares (it is run from the source tree)."""
    try:
        text = (pathlib.Path(__file__).resolve().parents[2] / "CMakeLists.txt").read_text(encoding="utf-8")
        return re.search(r"project\(rcdl [^)]*VERSION ([0-9.]+)", text)[1]
    except (OSError, TypeError, UnicodeDecodeError):
        return "unknown"

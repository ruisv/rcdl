"""Mapped safetensors entries used by the vision and decision models."""
import json
import struct
import subprocess

import pytest

from _cxx import build


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    folder = tmp_path_factory.mktemp("weights")
    program = folder / "read.cc"
    program.write_text(r"""
#include "weights.h"
#include "rcdl/core/status.h"
#include <iostream>
int main(int argc, char **argv) {
    try {
        rcdl::llm::WeightFile weights(argv[1]);
        std::cout << weights.get("x", "BF16").numel();
        return 0;
    } catch (const rcdl::Error& e) {
        std::cerr << e.what();
        return 1;
    }
}
""")
    return build(folder / "read", [program, "src/llm/weights.cc", "src/core/status.cc"])


def read(reader, tmp_path, shape, offsets):
    header = json.dumps({"x": {"shape": shape, "dtype": "BF16", "data_offsets": offsets}}).encode()
    p = tmp_path / "weights.safetensors"
    p.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    return subprocess.run([reader, p], capture_output=True, text=True, timeout=10)


def test_bf16_uses_two_bytes_per_element(reader, tmp_path):
    assert read(reader, tmp_path, [2], [0, 4]).stdout == "2"
    assert read(reader, tmp_path, [2], [0, 2]).returncode == 1


@pytest.mark.parametrize("shape,offsets", [
    ([2.5], [0, 4]), ([-1, -2], [0, 4]), ("2", [0, 2]), ([2], [0, 4, 4]), ([2], [0.5, 4]),
])
def test_invalid_tensor_metadata_is_rejected(reader, tmp_path, shape, offsets):
    result = read(reader, tmp_path, shape, offsets)
    assert result.returncode == 1 and "RCDL llm:" in result.stderr

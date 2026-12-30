"""rcdl.Error: what a failure of RCDL raises. Needs the module, no board.

    PYTHONPATH=build:python pytest tests/test_error_py.py
"""

import pickle

import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")


def test_a_failure_is_an_rcdl_error_with_a_code():
    with pytest.raises(rcdl.Error) as e:
        rcdl.Engine("/nonexistent/model.rnpu")
    assert isinstance(e.value, RuntimeError) and e.value.code == -1
    assert str(e.value).strip() and e.value.args == (str(e.value),)


def test_old_handlers_still_work():
    with pytest.raises(RuntimeError):
        rcdl.DmaBuf.alloc(0)


def test_wrong_arguments_are_no_rcdl_error():
    with pytest.raises(ValueError) as e:
        rcdl.VideoDecoder(codec="none")
    assert not isinstance(e.value, rcdl.Error)


def test_the_class():
    assert rcdl.Error.__name__ == "Error" and rcdl.Error.__module__ == "rcdl"
    assert rcdl.Error("x").code == -1
    e = rcdl.Error("text")
    e.code = -6
    f = pickle.loads(pickle.dumps(e))
    assert type(f) is rcdl.Error and str(f) == "text" and f.code == -6


def test_the_code_of_a_broken_rknn(tmp_path):
    """The vendor runtime's own code comes through (needs a board with librknnrt)."""
    bad = tmp_path / "bad.rknn"
    bad.write_bytes(b"RKNN" + bytes(4096))
    with pytest.raises(rcdl.Error) as e:
        rcdl.Engine(str(bad))
    if "rknn_init" not in str(e.value):
        pytest.skip("no librknnrt or no NPU here: " + str(e.value).splitlines()[0])
    assert e.value.code < 0 and f"code {e.value.code}" in str(e.value)

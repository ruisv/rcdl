"""Which file a model's name stands for on a chip (board_models.py). Runs anywhere."""
import os

import pytest

import board_models as bm


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "MODELS", str(tmp_path))
    monkeypatch.delenv("RCDL_OPEN_NPU", raising=False)

    def stage(chip, *files, open_npu=None):
        monkeypatch.setattr(bm, "CHIP", chip)
        if open_npu is not None:
            monkeypatch.setenv("RCDL_OPEN_NPU", open_npu)
        for f in files:
            (tmp_path / f).write_bytes(b"")
    return stage


def found(*names, **kw):
    p = bm.find_model(*names, **kw)
    return p and os.path.basename(p)


def test_an_rknn_is_the_one_for_the_chip(staged):
    staged("rk3576", "m_rk3588.rknn", "m_rk3576.rknn")
    assert found("m_rk3588.rknn") == "m_rk3576.rknn"
    staged("rk3588")
    assert found("m_rk3588.rknn") == "m_rk3588.rknn"


def test_the_other_chips_rknn_is_never_taken_and_the_skip_names_the_missing_file(staged):
    staged("rk3576", "m_rk3588.rknn", "m_rk3588.rnpu")
    assert found("m_rk3588.rknn") is None
    assert os.path.basename(bm.model_path("m_rk3588.rknn")) == "m_rk3576.rknn"
    with pytest.raises(pytest.skip.Exception, match=r"m_rk3576\.rknn"):
        bm.require_model("m_rk3588.rknn")
    assert "m_rk3576.rknn" in bm.missing(bm.model_path("m_rk3588.rknn"))


def test_an_rnpu_runs_on_both_chips(staged):
    staged("rk3576", "m_rk3588.rnpu")
    assert found("m_rk3588.rnpu") == "m_rk3588.rnpu"
    staged("rk3576", "m_rk3576.rnpu")
    assert found("m_rk3588.rnpu") == "m_rk3576.rnpu"


def test_with_the_open_runtime_an_rknn_name_means_the_rnpu(staged):
    staged("rk3576", "m_rk3588.rnpu", "m_rk3576.rknn", open_npu="1")
    assert found("m_rk3588.rknn") == "m_rk3588.rnpu"
    assert found("m_rk3588.rknn", rknn_only=True) == "m_rk3576.rknn"
    staged("rk3576", open_npu="0")
    assert found("m_rk3588.rknn") == "m_rk3576.rknn"


def test_names_without_a_chip_and_machines_without_one_stay_as_they_are(staged):
    staged("rk3576", "table.npy", "m_fp16.rnpu", "m.rknn")
    assert [found(n) for n in ("table.npy", "m_fp16.rnpu", "m.rknn")] == ["table.npy", "m_fp16.rnpu", "m.rknn"]
    staged("", "m_rk3588.rknn")
    assert found("m_rk3588.rknn") == "m_rk3588.rknn"

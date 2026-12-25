"""Engine smoke tests on a real .rknn (board only).

    PYTHONPATH=build:python pytest -s tests/test_engine.py --model models/resnet18_rk3588.rknn
"""

import gc

import numpy as np
import pytest

import board_models as bm


def test_load_and_infer(rcdl_mod, model_path):
    rcdl = rcdl_mod
    e = rcdl.Engine(model_path)
    print(f"\nrcdl {rcdl.__version__} | librknnrt {e.sdk_version()} | driver {e.driver_version()}")
    assert e.num_inputs >= 1 and e.num_outputs >= 1

    inputs = []
    for i in range(e.num_inputs):
        shape = e.input_shape(i)
        dt = e.input_dtype(i)
        print(f"  in[{i}] {e.input_name(i)} shape={shape} dtype={dt} fmt={e.input_format(i)} "
              f"bytes={e.input_bytes(i)} packed={e.input_packed_bytes(i)}")
        inputs.append(np.zeros(shape, dtype=dt))

    outs = e.infer(inputs)
    assert len(outs) == e.num_outputs
    for i, o in enumerate(outs):
        print(f"  out[{i}] {e.output_name(i)} shape={o.shape} dtype={o.dtype} "
              f"quant={e.output_quant(i)} npu_us={e.last_run_micros()}")
        assert o.dtype == np.float32
        assert list(o.shape) == list(e.output_shape(i))
        assert np.isfinite(o).all()


def test_outputs_are_deterministic(rcdl_mod, model_path):
    e = rcdl_mod.Engine(model_path)
    rng = np.random.default_rng(0)
    x = [rng.integers(0, 255, size=e.input_shape(i), dtype=np.uint8)
         if e.input_dtype(i) == np.uint8 else rng.standard_normal(e.input_shape(i)).astype(np.float32)
         for i in range(e.num_inputs)]
    a = e.infer(x)
    b = e.infer(x)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_wrong_input_size_raises(rcdl_mod, model_path):
    e = rcdl_mod.Engine(model_path)
    bad = np.zeros(e.input_packed_bytes(0) + 7, dtype=np.uint8)
    with pytest.raises(Exception):
        e._e.set_input(0, bad)


def test_index_out_of_range_raises(rcdl_mod, model_path):
    e = rcdl_mod.Engine(model_path)
    for bad in (-1, e.num_outputs, 99):
        with pytest.raises(Exception):
            e.output_shape(bad)
        with pytest.raises(Exception):
            e.output(bad)


def test_a_duplicate_outlives_the_engine_it_came_from(rcdl_mod, model_path):
    rcdl = rcdl_mod
    e = rcdl.Engine(model_path, rcdl.NpuCore.CORE_0)
    x = [np.full(e.input_shape(i), 7, dtype=e.input_dtype(i)) for i in range(e.num_inputs)]
    want = e.infer(x)
    d = e.dup(rcdl.NpuCore.CORE_1)
    del e
    gc.collect()
    other = rcdl.Engine(model_path, rcdl.NpuCore.CORE_0)  # (takes the memory that has become free)
    other.infer([255 - a if a.dtype == np.uint8 else a + 1 for a in x])
    second = d.dup(rcdl.NpuCore.CORE_0)
    for engine in (d, second):
        for u, v in zip(want, engine.infer(x)):
            np.testing.assert_allclose(u, v, rtol=0, atol=0)
    del d, engine  # and the duplicate of a duplicate, when both before it are gone
    gc.collect()
    third = rcdl.Engine(model_path, rcdl.NpuCore.CORE_1)
    third.infer([255 - a if a.dtype == np.uint8 else a + 1 for a in x])
    for u, v in zip(want, second.infer(x)):
        np.testing.assert_allclose(u, v, rtol=0, atol=0)


def test_dup_context_matches(rcdl_mod, model_path):
    rcdl = rcdl_mod
    e = rcdl.Engine(model_path, rcdl.NpuCore.CORE_0)
    d = e.dup(rcdl.NpuCore.CORE_1)
    x = [np.full(e.input_shape(i), 7, dtype=e.input_dtype(i)) for i in range(e.num_inputs)]
    a = e.infer(x)
    b = d.infer(x)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=0, atol=0)


@pytest.mark.parametrize("ext", ["rknn", "rnpu"])
def test_infer_async_is_a_whole_run(rcdl_mod, model_path, ext):
    """infer_async() and wait(): the result of infer() for every input, several in a row, and an engine
    that goes away in between leaves the NPU working. (rknn_wait() is not supported by librknnrt: wait()
    raised for every .rknn, with the job still on the NPU.)"""
    if not model_path.endswith("." + ext):
        model_path = bm.require_model(f"yolov8n_{'rk3576' if rcdl_mod.npu_core_count() == 2 else 'rk3588'}.{ext}")
    first = rcdl_mod.Engine(model_path)
    rng = np.random.default_rng(3)

    def some():
        return [rng.integers(0, 256, size=first.input_shape(i), dtype=np.uint8) if first.input_dtype(i) == np.uint8
                else rng.standard_normal(first.input_shape(i)).astype(np.float32) for i in range(first.num_inputs)]

    xs = [some() for _ in range(4)]
    want = [[o.copy() for o in first.infer(x)] for x in xs]
    assert any(not np.array_equal(a, b) for a, b in zip(want[0], want[1]))  # (the input matters)
    e = first.dup()
    e._e.wait(0)  # nothing to wait for
    for _ in range(3):
        for x, w in zip(xs, want):
            for i, v in enumerate(x):
                e._e.set_input(i, v)
            e._e.infer_async()
            e._e.wait(1000)
            e._e.wait(1000)
            for i, o in enumerate(w):
                np.testing.assert_array_equal(e._e.output_float(i), o)
    e._e.infer_async()
    copy = e.dup()  # (allowed at any time)
    del e  # not waited for
    gc.collect()
    for eng in (copy, first):
        for a, b in zip(eng.infer(xs[1]), want[1]):
            np.testing.assert_array_equal(a, b)

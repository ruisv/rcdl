# SPDX-License-Identifier: Apache-2.0
"""Which NPU core an engine of the open backend gets (Engine.assigned_core)."""
import gc
import os

import numpy as np
import pytest


@pytest.fixture()
def model(request):
    """A small .rnpu to load: --model's, when the open backend has it."""
    path = request.config.getoption("--model")
    rnpu = os.path.splitext(path)[0] + ".rnpu" if path else ""
    if not rnpu or not os.path.exists(rnpu):
        pytest.skip("no .rnpu beside --model")
    return rnpu


@pytest.fixture()
def rcdl():
    return pytest.importorskip("rcdl")


def fresh(rcdl):
    """Engines other tests left for the collector still hold their cores."""
    gc.collect()


def pinned(rcdl):
    """The chip's own choices of core, and what assigned_core says for each (3: all of them)."""
    C = rcdl.NpuCore
    if rcdl.npu_core_count() == 2:
        return [(C.CORE_0, 0), (C.CORE_1, 1), (C.CORE_0_1, 3), (C.ALL, 3)]
    return [(C.CORE_0, 0), (C.CORE_1, 1), (C.CORE_2, 2), (C.CORE_0_1_2, 3), (C.ALL, 3)]


def test_auto_engines_take_a_core_each(rcdl, model):
    fresh(rcdl)
    n = rcdl.npu_core_count()
    es = [rcdl.Engine(model) for _ in range(n)]
    assert sorted(e.assigned_core for e in es) == list(range(n))


def test_a_released_core_is_taken_again(rcdl, model):
    fresh(rcdl)
    es = [rcdl.Engine(model) for _ in range(rcdl.npu_core_count())]
    freed = es[1].assigned_core
    del es[1]
    gc.collect()
    assert rcdl.Engine(model).assigned_core == freed


def test_pinned_engines_stay_where_they_are_put(rcdl, model):
    for core, want in pinned(rcdl):
        assert rcdl.Engine(model, core=core).assigned_core == want


def test_every_core_gives_the_same_bytes(rcdl, model):
    C = rcdl.NpuCore
    out = []
    for core in (C.AUTO, *(core for core, _ in pinned(rcdl))):
        e = rcdl.Engine(model, core=core)
        rng = np.random.default_rng(5)
        for i in range(e.num_inputs):
            d = e.input_dtype(i)
            x = rng.integers(0, 256, e.input_shape(i)).astype(d) if np.issubdtype(d, np.integer) \
                else rng.standard_normal(e.input_shape(i)).astype(d)
            e.set_input(i, x)
        e.run()
        out.append([np.asarray(e.output(i)).tobytes() for i in range(e.num_outputs)])
    assert all(o == out[0] for o in out[1:])

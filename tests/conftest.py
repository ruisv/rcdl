"""pytest configuration for RCDL.

Two layers of tests:
  * host-runnable — pure-numpy / static checks that need neither a board nor a
    model (they still import ``rcdl`` where it exists, and skip cleanly otherwise);
  * board — end-to-end on a real ``.rknn``. Point them at a model with
    ``--model`` or ``RCDL_TEST_MODEL``; they skip when neither is given.

    PYTHONPATH=build:python pytest tests/ --model models/resnet18_rk3588.rknn
"""

import os
import signal

import pytest


os.environ.setdefault("RNPU_STRICT", "1")  # the compiler stops at names its format rule does not cover (mpack.py)


def pytest_addoption(parser):
    parser.addoption("--model", default=os.environ.get("RCDL_TEST_MODEL", ""),
                     help="path to an .rknn used by the board tests")


@pytest.fixture(scope="session")
def model_path(request):
    p = request.config.getoption("--model")
    if not p:
        pytest.skip("no model: pass --model <file.rknn> or set RCDL_TEST_MODEL")
    if not os.path.isfile(p):
        pytest.skip(f"model not found: {p}")
    return p


@pytest.fixture(scope="session")
def rcdl_mod():
    return pytest.importorskip("rcdl", reason="rcdl module not importable (build on the board first)")


def _process_state():
    """What a test may change for everything after it, and for every program that starts from here."""
    out = {"working directory": os.getcwd(), "signal mask": signal.pthread_sigmask(signal.SIG_BLOCK, [])}
    if hasattr(os, "sched_getaffinity"):
        out["CPUs of the main thread"] = os.sched_getaffinity(0)
        out["nice value"] = os.getpriority(os.PRIO_PROCESS, 0)
    return out


@pytest.fixture(autouse=True)
def process_state_is_left_as_it_was():
    """A test fails that leaves the main thread on other CPUs, with another priority or signal mask, or in another
    directory. It is put back first, so that only the test that did it fails."""
    before = _process_state()
    yield
    after = _process_state()
    changed = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    if "working directory" in changed:
        os.chdir(before["working directory"])
    if "signal mask" in changed:
        signal.pthread_sigmask(signal.SIG_SETMASK, before["signal mask"])
    if "CPUs of the main thread" in changed:
        os.sched_setaffinity(0, before["CPUs of the main thread"])
    if "nice value" in changed:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, before["nice value"])
        except OSError:
            pass  # (a lower value than now needs a privilege)
    assert not changed, "left changed (before, after): " + "; ".join(f"{k} {v}" for k, v in changed.items())

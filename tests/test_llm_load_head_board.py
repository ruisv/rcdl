"""load(load_head=False) on a board: d1 decides the same without the vocabulary's output layer, and
generating is refused before any layer has run. Its own file: the two models are loaded one after the
other, since both at once do not fit the NPU's address space beside another test's.

    RCDL_LLM_D1=.../d1-2b-w8 python -m pytest tests/test_llm_load_head_board.py
"""
import gc
import json
import os

import pytest

MODEL = os.environ.get("RCDL_LLM_D1", "")
STATE = "I was charged twice for my subscription this month. Please return one of the payments."
QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle it?",
             "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults"}},
}


def test_without_the_vocabulary_head_it_decides_the_same():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted d1 model: set RCDL_LLM_D1 to its directory")
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    if "d1" not in manifest or manifest.get("precision") == "fp16":
        pytest.skip("RCDL_LLM_D1 is not a w8 d1 model")
    llm = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    from rcdl.llm.d1 import Decider

    m = llm.load(MODEL, max_context=2048)
    want = Decider(m).decide(STATE, QUESTIONS)["answers"]
    del m
    gc.collect()

    m = llm.load(MODEL, max_context=2048, load_head=False)
    d = Decider(m)
    assert d.decide(STATE, QUESTIONS)["answers"] == want
    for _ in range(2):  # (refused each time, and nothing has moved)
        with pytest.raises(RuntimeError, match="vocabulary head"):
            m._m.feed([1, 2, 3])
        assert m._m.position == 0
    assert d.decide(STATE, QUESTIONS)["answers"] == want

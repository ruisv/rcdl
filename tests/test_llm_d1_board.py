"""rcdl.llm.d1 on the board with a d1 model (python -m rcdl.llm.convert of LiquidAI's d1-2B; its vision
encoder attached for pictures).

Needs the model directory in RCDL_LLM_D1; skips without it. The model's files and anything generated from
it stay out of this repository (they are under the model's license): the test that compares the prompt
with d1's own runner reads its sequences from RCDL_LLM_LFM3_REF (d1_ref.json and the requests it ran,
d1_requests.json), and skips without them.
"""
import json
import os
import pathlib

import pytest

MODEL = os.environ.get("RCDL_LLM_D1", "")
REF = os.environ.get("RCDL_LLM_LFM3_REF", "")
IMAGES = pathlib.Path(__file__).resolve().parent.parent / "data" / "images"

TICKET = "I was charged twice and my parcel never arrived. Please refund one charge."
QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                          "technical": "App or site faults"}},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]},
}


@pytest.fixture(scope="module")
def decider():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted d1 model: set RCDL_LLM_D1 to its directory")
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    if "d1" not in manifest:
        pytest.skip("RCDL_LLM_D1 is not a d1 model")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    from rcdl.llm.d1 import Decider
    split = 12 if manifest.get("precision") == "fp16" else 0  # (fp16 weights take two NPU address spaces)
    model = mod.load(MODEL, max_context=8192, address_space_split=split)
    yield Decider(model)
    del model
    import gc
    gc.collect()


def test_the_prompt_is_d1_s_own(decider):
    """Every request of the fixed set without pictures packs to the ids, state lengths, questions and
    answer slots d1's own runner made."""
    paths = [os.path.join(REF, f) for f in ("d1_ref.json", "d1_requests.json")] if REF else []
    if not paths or not all(os.path.isfile(p) for p in paths):
        pytest.skip("no reference: set RCDL_LLM_LFM3_REF to a directory with d1_ref.json and d1_requests.json")
    ref = {r["id"]: r for r in json.load(open(paths[0], encoding="utf-8"))["requests"]}
    for r in json.load(open(paths[1], encoding="utf-8")):
        if r.get("media"):
            continue
        ours = decider.sequences(r["state"], r["questions"])
        want = ref[r["id"]]["sequences"]
        assert [s["ids"] for s in ours] == [w["ids"] for w in want], r["id"]
        assert [s["state"] for s in ours] == [w["state_len"] for w in want], r["id"]
        assert [s["ends"] for s in ours] == [w["ends"] for w in want], r["id"]


def test_a_ticket_is_decided(decider):
    out = decider.decide(TICKET, QUESTIONS)
    a = out["answers"]
    assert a["refund"]["noul"] > 0.9 and a["team"]["choice"] == "billing"
    assert sum(a["team"]["probabilities"].values()) == pytest.approx(1.0)
    assert a["urgency"]["legend"]["2"] == "high" and a["urgency"]["score"] in (0.0, 1.0, 2.0)
    assert out["usage"]["output_tokens"] == 0 and out["usage"]["input_tokens"] > 50


def test_values_are_read_from_the_state(decider):
    invoice = "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)"
    a = decider.decide(invoice, {
        "payee": {"type": "text", "instructions": "Who issued the invoice?"},
        "total": {"type": "number", "instructions": "How much is due?"},
        "due": {"type": "date", "instructions": "By when must it be paid?"},
        "vat": {"type": "number", "instructions": "How much VAT is charged?"},
    })["answers"]
    assert a["payee"]["text"] == "ACME SA" and invoice[slice(*a["payee"]["span"])] == "ACME SA"
    assert a["total"]["number"] == 1234.5 and a["total"]["unit"] == "EUR"
    assert a["due"]["date"] == "2026-04-03"
    assert a["vat"]["number"] is None and a["vat"]["found"] < 0.5


def test_more_questions_than_a_set_take_another_pass(decider):
    """20 questions: 16 read with the state, then 4 more in a second pass over it."""
    qs = {f"q{i}": dict(QUESTIONS["refund"], instructions=f"Is the customer asking for a refund? ({i})")
          for i in range(20)}
    seqs = decider.sequences(TICKET, qs)
    assert [len(s["questions"]) for s in seqs] == [16, 4]
    out = decider.decide(TICKET, qs)
    assert len(out["answers"]) == 20 and out["usage"]["input_tokens"] == sum(len(s["ids"]) for s in seqs)


def test_a_picture_is_the_state(decider):
    if decider.model.vision is None:
        pytest.skip("the d1 model has no vision encoder (python -m rcdl.llm.vision attach)")
    pytest.importorskip("PIL")
    a = decider.decide(None, {"bus": {"type": "noul", "instructions": "Is there a bus in the picture?"},
                              "where": {"type": "box", "instructions": "Where is the bus?"}},
                       media=[str(IMAGES / "bus.jpg")])["answers"]
    assert a["bus"]["noul"] > 0.9
    box = a["where"]["box"]
    assert a["where"]["found"] > 0.5 and 0 <= box["top"] < box["bottom"] <= 1 and 0 <= box["left"] < box["right"] <= 1


def test_questions_it_cannot_take_are_refused(decider):
    from rcdl.llm.d1 import DecisionError
    with pytest.raises(DecisionError, match="question 'x'"):
        decider.decide(TICKET, {"x": {"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]}})
    with pytest.raises(DecisionError, match="one picture"):
        decider.decide(TICKET, {"x": {"type": "box", "instructions": "Where?"}})
    with pytest.raises(DecisionError):
        decider.decide(None, QUESTIONS)

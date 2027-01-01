"""GroundingDINO phrase decoding without an NPU: decodeGroundingDino and the
prompt parser against a numpy oracle, through the C++ driver
(tests/native/grounding_dino_driver.cc).

Runs anywhere with a C++17 compiler; skips the C++ half when there is none.
The compiled-module half is tests/test_grounding_dino_py.py.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from _cxx import build

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "grounding_dino_driver"
    return build(
        out,
        ["src/tasks/grounding_dino.cc", "tests/native/grounding_dino_driver.cc", "src/core/status.cc"],
        "-ffunction-sections",
        "-fdata-sections",
        "-Wl,--gc-sections",
    )


def _sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def ref_decode(boxes, logits, spans, labels, img_w, img_h, box_thresh=0.35, text_thresh=0.25,
               max_dets=300, apply_sigmoid=True):
    """The decode rule of src/tasks/grounding_dino.cc, in numpy."""
    queries, tokens = logits.shape
    out = []
    for q in range(queries):
        for p, (b, e) in enumerate(spans):
            b = min(max(b, 0), tokens)
            e = min(max(e, 0), tokens)
            if e <= b:
                continue
            raw = np.asarray(logits[q, b:e], np.float64)
            probs = _sigmoid(raw) if apply_sigmoid else raw
            score = float(np.max(probs))
            if not (score >= text_thresh and score >= box_thresh):
                continue
            cx, cy, bw, bh = boxes[q].astype(np.float64) * [img_w, img_h, img_w, img_h]
            out.append({
                "class_id": p,
                "label": labels[p],
                "score": score,
                "box": (
                    min(max(cx - bw / 2, 0.0), img_w),
                    min(max(cy - bh / 2, 0.0), img_h),
                    min(max(cx + bw / 2, 0.0), img_w),
                    min(max(cy + bh / 2, 0.0), img_h),
                ),
            })
    # Python's sort is stable, as std::stable_sort is here.
    out.sort(key=lambda d: -d["score"])
    return out[:max_dets]


def run_driver(driver, boxes, logits, spans, labels, img_w, img_h, box_thresh=0.35, text_thresh=0.25,
               max_dets=300, apply_sigmoid=True, prompt_file=None, require=False, tokens=None):
    """Feed one case to the driver and parse what it prints."""
    queries = int(logits.shape[0])
    tokens = int(logits.shape[1]) if tokens is None else tokens
    lines = [f"{queries} {tokens} {img_w} {img_h} {box_thresh} {text_thresh} {max_dets} "
             f"{int(apply_sigmoid)} {0 if prompt_file else len(labels)}"]
    if prompt_file is None:
        lines += [f"{b} {e} {label}" for (b, e), label in zip(spans, labels)]
    if boxes is not None and tokens > 0:
        for q in range(queries):
            lines.append(" ".join(repr(float(v)) for v in boxes[q]) + " " +
                         " ".join(repr(float(v)) for v in logits[q]))
    args = [str(driver), str(prompt_file) if prompt_file is not None else "-"]
    if require:
        args.append("require")
    proc = subprocess.run(args, input="\n".join(lines) + "\n", capture_output=True, text=True)
    text = proc.stdout.splitlines()
    spans_out, dets = [], []
    errors = [ln[len("error "):] for ln in text if ln.startswith("error ")]
    for ln in text:
        if ln.startswith("span "):
            body = ln.split(" ", 3)
            spans_out.append((int(body[1]), int(body[2]), body[3]))
        elif ln.startswith("det "):
            body = ln.split(" ", 7)  # class score x1 y1 x2 y2 + label (may contain spaces)
            dets.append({
                "class_id": int(body[1]),
                "score": float(body[2]),
                "box": tuple(float(v) for v in body[3:7]),
                "label": body[7],
            })
    return proc.returncode, spans_out, dets, errors


def assert_same(got, want, tol=2e-4):
    assert len(got) == len(want), f"{got} vs {want}"
    for g, w in zip(got, want):
        assert g["class_id"] == w["class_id"]
        assert g["label"] == w["label"]
        assert g["score"] == pytest.approx(w["score"], abs=tol)
        np.testing.assert_allclose(g["box"], w["box"], atol=1e-3)


def random_case(seed=7, q=12, tokens=24, spans=((2, 5), (6, 9), (12, 15)), labels=("person", "bus", "traffic light")):
    rng = np.random.default_rng(seed)
    boxes = rng.uniform(0.1, 0.9, (q, 4)).astype(np.float32)
    logits = rng.normal(-5, 2, (q, tokens)).astype(np.float32)
    for p, (b, e) in enumerate(spans):
        logits[p * 2, b:e] = 3.0 + p  # one query per phrase, above threshold
        logits[p * 2 + 1, b + (e - b) // 2] = 1.5  # a second query, marginal
    logits[0, 0] = 8.0  # [CLS]-like token outside every span: must be ignored
    logits[1, tokens - 1] = 8.0  # trailing pad token outside every span
    return boxes, logits, list(spans), list(labels)


def test_decode_matches_numpy(driver):
    boxes, logits, spans, labels = random_case()
    want = ref_decode(boxes, logits, spans, labels, 640, 480)
    rc, _, got, errors = run_driver(driver, boxes, logits, spans, labels, 640, 480)
    assert rc == 0 and not errors, errors
    assert len(want) >= 5
    assert_same(got, want)
    assert all(a["score"] >= b["score"] for a, b in zip(got, got[1:]))


@pytest.mark.parametrize("box_thresh,text_thresh", [(0.35, 0.25), (0.5, 0.4), (0.6, 0.6), (0.2, 0.9)])
def test_thresholds_match_numpy(driver, box_thresh, text_thresh):
    boxes, logits, spans, labels = random_case(seed=11)
    want = ref_decode(boxes, logits, spans, labels, 640, 480, box_thresh, text_thresh)
    rc, _, got, _ = run_driver(driver, boxes, logits, spans, labels, 640, 480, box_thresh, text_thresh)
    assert rc == 0
    assert_same(got, want)


def test_text_threshold_and_padded_tokens(driver):
    """A phrase whose best token sits between the two thresholds is kept only
    while text_thresh permits it; tokens outside every span never count."""
    logits = np.full((1, 10), -9.0, np.float32)
    logits[0, 2] = 0.0  # sigmoid 0.5, inside span [2, 4)
    logits[0, 7] = 20.0  # outside the span: ignored even though it is huge
    boxes = np.array([[0.5, 0.5, 0.5, 0.5]], np.float32)
    spans, labels = [(2, 4)], ["cat"]
    # text_thresh 0.6 drops it; box_thresh 0.35 would keep it
    rc, _, kept, _ = run_driver(driver, boxes, logits, spans, labels, 100, 100, 0.35, 0.25)
    assert rc == 0 and len(kept) == 1 and kept[0]["score"] == pytest.approx(0.5, abs=1e-6)
    rc, _, dropped, _ = run_driver(driver, boxes, logits, spans, labels, 100, 100, 0.35, 0.6)
    assert rc == 0 and dropped == []
    # box_thresh 0.6 drops it too
    rc, _, dropped, _ = run_driver(driver, boxes, logits, spans, labels, 100, 100, 0.6, 0.25)
    assert rc == 0 and dropped == []


def test_box_mapping_clamps_to_the_image(driver):
    boxes = np.array([[0.5, 0.5, 2.0, 2.0], [0.2, 0.25, 0.1, 0.1]], np.float32)
    logits = np.array([[4.0, -9.0], [-9.0, 4.0]], np.float32)
    rc, _, got, _ = run_driver(driver, boxes, logits, [(0, 1), (1, 2)], ["a", "b"], 100, 50, 0.5, 0.25)
    assert rc == 0 and len(got) == 2
    # query 0 matches "a" on its oversize box, clamped to the whole image;
    # query 1 matches "b" with its box mapped to 100x50 pixels
    assert got[0]["label"] == "a" and got[0]["box"] == (0.0, 0.0, 100.0, 50.0)
    assert got[1]["label"] == "b" and got[1]["box"] == (15.0, 10.0, 25.0, 15.0)


def test_apply_sigmoid_false_reads_probabilities(driver):
    boxes = np.array([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], np.float32)
    logits = np.array([[0.9, 0.1], [2.0, 0.0]], np.float32)  # raw probabilities
    rc, _, got, _ = run_driver(driver, boxes, logits, [(0, 1)], ["x"], 50, 50, 0.35, 0.25, apply_sigmoid=False)
    assert rc == 0 and len(got) == 2
    assert [d["score"] for d in got] == pytest.approx([2.0, 0.9], abs=1e-6)
    # with sigmoid applied, 2.0 -> 0.88 and 0.9 -> 0.71: still both, scores differ
    rc, _, sig, _ = run_driver(driver, boxes, logits, [(0, 1)], ["x"], 50, 50, 0.35, 0.25)
    assert [round(d["score"], 3) for d in sig] == [round(float(_sigmoid(2.0)), 3), round(float(_sigmoid(0.9)), 3)]


def test_spans_are_clamped_and_empty_spans_skipped(driver):
    boxes = np.array([[0.5, 0.5, 0.2, 0.2]], np.float32)
    logits = np.array([[0.0, 5.0, 4.0, 0.0]], np.float32)
    rc, _, got, _ = run_driver(driver, boxes, logits, [(1, 9), (3, 2), (2, 2)], ["long", "backwards", "empty"],
                               50, 50, 0.35, 0.25)
    assert rc == 0 and len(got) == 1
    assert got[0]["label"] == "long" and got[0]["score"] == pytest.approx(float(_sigmoid(5.0)), abs=1e-5)


def test_max_dets_keeps_the_highest_scores_stably(driver):
    q, tokens = 5, 3
    boxes = np.tile(np.array([[0.5, 0.5, 0.2, 0.2]], np.float32), (q, 1))
    logits = np.zeros((q, tokens), np.float32)
    logits[:, 0] = 2.0  # every (query, phrase) has the same score -> input order wins
    logits[2, 1] = 5.0
    rc, _, got, _ = run_driver(driver, boxes, logits, [(0, 1), (1, 2)], ["a", "b"], 10, 10, 0.35, 0.25,
                               max_dets=3)
    assert rc == 0 and len(got) == 3
    assert got[0]["label"] == "b" and got[0]["class_id"] == 1
    assert [d["label"] for d in got[1:]] == ["a", "a"]


def test_prompt_file_parse_and_errors(driver, tmp_path):
    p = tmp_path / "model.prompt.txt"
    p.write_text("# prompt\n\n  2 3   person  \r\n5 7 traffic light\n", encoding="utf-8")
    rc, spans, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                      prompt_file=p, tokens=0)
    assert rc == 0 and not errors
    assert spans == [(2, 3, "person"), (5, 7, "traffic light")]

    for bad in ["2 3\n", "2 3   \n", "5 2 bus\n", "2 -1 bus\n", "x y bus\n", "\n# only a comment\n"]:
        q = tmp_path / "bad.prompt.txt"
        q.write_text(bad, encoding="utf-8")
        rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                      prompt_file=q, tokens=0)
        assert rc == 3 and errors, bad

    rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                  prompt_file=tmp_path / "missing.txt", tokens=0)
    assert rc == 3 and errors


def test_require_within_rejects_a_span_past_the_model(driver):
    boxes = np.zeros((0, 0), np.float32)
    for span, tokens, ok in [((2, 5), 8, True), ((2, 9), 8, False), ((0, 0), 8, False)]:
        rc, spans_out, _, errors = run_driver(driver, boxes, np.zeros((0, tokens), np.float32), [span], ["x"],
                                              100, 100, prompt_file=None, require=True, tokens=tokens)
        assert (rc == 0) == ok, (span, tokens, errors)
        if ok:
            assert spans_out == [(2, 5, "x")]
        else:
            assert rc == 3 and errors


def _prompt_digest(spans, labels):
    h = 1469598103934665603
    for (b, e), label in zip(spans, labels):
        for byte in f"{b} {e} {label.strip()}\n".encode("utf-8"):
            h ^= byte
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def test_prompt_sidecar_tokens_and_digest_headers(driver, tmp_path):
    spans, labels = [(1, 2), (3, 4)], ["person", "bus"]
    good = tmp_path / "good.prompt.txt"
    good.write_text(
        "# GroundingDINO prompt: <begin> <end> <label>\n"
        "# tokens: 6\n"
        f"# digest: 0x{_prompt_digest(spans, labels):016x}\n"
        "1 2 person\n3 4 bus\n", encoding="utf-8")
    rc, spans_out, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                          prompt_file=good, require=True, tokens=8)
    assert rc == 0 and not errors and spans_out == [(1, 2, "person"), (3, 4, "bus")]

    # A sidecar claiming more caption tokens than the model was built with.
    rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                  prompt_file=good, require=True, tokens=4)
    assert rc == 3 and errors

    # Edit a label without updating the digest: refused.
    bad = tmp_path / "edited.prompt.txt"
    bad.write_text(good.read_text(encoding="utf-8").replace("3 4 bus", "3 4 car"), encoding="utf-8")
    rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                  prompt_file=bad, require=False, tokens=8)
    assert rc == 3 and errors

    # A malformed header is an error, not a silently ignored comment.
    for header in ("# tokens: zero", "# tokens: 0", "# digest: xyz", "# digest: 0x"):
        badh = tmp_path / "badh.prompt.txt"
        badh.write_text(header + "\n1 2 person\n", encoding="utf-8")
        rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                      prompt_file=badh, require=False, tokens=8)
        assert rc == 3 and errors, header

    # A span must stay inside the recorded caption tokens, not just the model's.
    badspan = tmp_path / "badspan.prompt.txt"
    badspan.write_text("# tokens: 3\n2 4 person\n", encoding="utf-8")
    rc, _, _, errors = run_driver(driver, None, np.zeros((0, 0), np.float32), [], [], 100, 100,
                                  prompt_file=badspan, require=True, tokens=8)
    assert rc == 3 and errors

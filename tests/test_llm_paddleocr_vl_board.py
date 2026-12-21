"""rcdl.llm on the board with PaddleOCR-VL: python -m rcdl.llm.convert of PaddlePaddle/PaddleOCR-VL-1.8, its
vision tower attached (python -m rcdl.llm.vision export-pocr, the NPU compiler, attach), and a whole page
through rcdl.llm.ocr.DocParser (PP-DocLayout_plus-L in RCDL_MODELS, data/images/doc_page.jpg).

Needs the model directory in RCDL_LLM_POCR; skips without it. The images are drawn here (a line of text, a
small table), so the expected replies are known without a reference run. RCDL_LLM_POCR_REF (optional) holds
Hugging Face float32's greedy replies for crops of your own (a JSON list of {"image", "task", "text"}): the
board's replies are compared with them, and the test skips without it.
"""
import json
import os

import numpy as np
import pytest

MODEL = os.environ.get("RCDL_LLM_POCR", "")
REF = os.environ.get("RCDL_LLM_POCR_REF", "")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT = os.path.join(os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models")), "pp_doclayout_plus_l_800_fp16.rnpu")
PAGE = os.path.join(_REPO, "data", "images", "doc_page.jpg")


@pytest.fixture(scope="module")
def pocr():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted PaddleOCR-VL model: set RCDL_LLM_POCR to its directory")
    with open(os.path.join(MODEL, "model.json"), encoding="utf-8") as f:
        m = json.load(f)
    if m.get("tokenizer", {}).get("chat_dialect") != "paddleocr_vl" or m.get("vision", {}).get("kind") != "paddleocr_vl":
        pytest.skip("RCDL_LLM_POCR is not a PaddleOCR-VL model with its encoder attached")
    pytest.importorskip("PIL")
    mod = pytest.importorskip("rcdl.llm", reason="rcdl not importable (build on the board first)")
    model = mod.load(MODEL, max_context=4096)
    yield model
    del model  # (its NPU memory back before the next module's model)
    import gc
    gc.collect()


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # (Pillow before 10.1: a fixed bitmap font)
        pytest.skip("this Pillow draws no scalable text")


def _line(text, size=40):
    from PIL import Image, ImageDraw
    f = _font(size)
    box = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=f)
    img = Image.new("RGB", (box[2] + 40, box[3] + 30), "white")
    ImageDraw.Draw(img).text((20, 12), text, fill="black", font=f)
    return np.asarray(img)


def _table(cells, size=32):
    from PIL import Image, ImageDraw
    f = _font(size)
    cw, ch = 220, 60
    img = Image.new("RGB", (cw * len(cells[0]) + 2, ch * len(cells) + 2), "white")
    d = ImageDraw.Draw(img)
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            d.rectangle([j * cw, i * ch, (j + 1) * cw, (i + 1) * ch], outline="black", width=2)
            d.text((j * cw + 14, i * ch + 12), c, fill="black", font=f)
    return np.asarray(img)


def _ask(model, image, task, **kw):
    from rcdl.llm import ocr
    return model.chat([{"role": "user", "content": [{"type": "image", "image": image},
                                                    {"type": "text", "text": ocr.PROMPTS[task]}]}],
                      max_new_tokens=ocr.MAX_NEW_TOKENS[task], **kw)


def test_an_image_stands_between_its_markers_one_row_per_four_patches(pocr):
    img = _line("Quarterly report 2026")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "OCR:"}]}]
    ids = pocr.chat_ids(msgs)
    v = pocr.vision
    rgb = v.prepare(img)
    n = v.tokens(rgb.shape)
    assert sum(1 for t in ids if t < 0) == n == (rgb.shape[0] // 28) * (rgb.shape[1] // 28)
    first = next(i for i, t in enumerate(ids) if t < 0)
    tok = pocr.tokenizer
    assert ids[first - 1] == tok.token_to_id("<|IMAGE_START|>") and ids[first + n] == tok.token_to_id("<|IMAGE_END|>")
    # (special tokens split the text: each run between them is encoded on its own)
    assert list(ids[:first - 1]) == pocr.encode("<|begin_of_sentence|>User: ")
    assert list(ids[first + n + 1:]) == pocr.encode("OCR:\nAssistant:\n")


def test_a_line_of_text_is_read(pocr):
    assert _ask(pocr, _line("Quarterly report 2026"), "ocr").strip() == "Quarterly report 2026"


def test_a_table_comes_back_as_otsl_that_becomes_html(pocr):
    from rcdl.llm import ocr
    cells = [["Item", "Count", "Price"], ["Apples", "12", "3.50"], ["Pears", "7", "4.20"]]
    reply = _ask(pocr, _table(cells), "table")
    grid = ocr.otsl_cells(reply)
    assert [[t for _, t in row] for row in grid] == cells, reply
    assert ocr.otsl_to_html(reply).count("<tr>") == 3


def test_the_reply_is_the_same_streamed_or_whole(pocr):
    from rcdl.llm import ocr
    img = _line("rcdl 0.11")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ocr.PROMPTS["ocr"]}]}]
    assert "".join(pocr.stream_chat(msgs, max_new_tokens=64)) == pocr.chat(msgs, max_new_tokens=64)


def test_replies_match_hugging_face_float32(pocr):
    """RCDL_LLM_POCR_REF's crops: the reply equal to HF float32's, or at most one in eight different (a near
    tie in the float model can go either way on the board)."""
    if not REF or not os.path.isfile(REF):
        pytest.skip("no reference replies: set RCDL_LLM_POCR_REF")
    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    base = os.path.dirname(os.path.abspath(REF))
    same = sum(_ask(pocr, os.path.join(base, r["image"]), r["task"]) == r["text"] for r in ref)
    assert same >= len(ref) - len(ref) // 8, f"{same} of {len(ref)} replies match"


def test_a_page_becomes_markdown_in_reading_order(pocr):
    """data/images/doc_page.jpg: a header, a title, three numbered sections, an image and its caption, a
    numbered formula, a page number."""
    if not os.path.exists(LAYOUT):
        pytest.skip("PP-DocLayout_plus-L build missing (RCDL_MODELS)")
    from rcdl.llm import ocr
    page = ocr.DocParser(pocr, LAYOUT).parse(PAGE)
    md = page.markdown
    print(md)
    titles = [line.lstrip("# ") for line in md.splitlines() if line.startswith("#")]
    assert titles == ["Was System Accuracy The Section", "2. The Lower Where", "3. Figure Table Over",
                      "4. Datasets Result Value"]
    assert md.split("\n", 1)[0] in ("# Was System Accuracy The Section", "## Was System Accuracy The Section")
    assert "Journal of Embedded Vision" not in md  # (the header: page furniture, not read)
    assert md.index("Figure 1:") < md.index("3. Figure Table Over") < md.index("$$") < md.index("4. Datasets")
    assert md.count("$$") == 2
    labels = [b.label for b in page.blocks]
    assert labels[0] == "header" and "image" in labels and labels[-1] in ocr.FURNITURE
    assert page.timing["elements"] == sum(1 for b in page.blocks if b.text)

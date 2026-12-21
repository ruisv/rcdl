"""PaddleOCR-VL in rcdl.llm, numpy only: the size an image is resized to (PaddleOCR-VL's own
smart_resize, against grids its Hugging Face processor gave), the patches the tower reads (merge-block
order, the processor's arithmetic), the position table resampled without aligned corners, the padded
and masked inputs and the choice between encoders of several patch counts, the rows' rotary
positions, the encoders' manifest (attach), and the chat template (the paddleocr_vl dialect, against
what the checkpoint's template renders). Runs anywhere numpy is installed.
"""
import json

import numpy as np
import pytest

from test_llm_vision import ROOT, _import_llm_with_stub, _load

vision = _load("rcdl_llm_vision_pocr", ROOT / "python" / "rcdl" / "llm" / "vision.py")
chatfmt = _load("rcdl_llm_chatfmt_pocr", ROOT / "python" / "rcdl" / "llm" / "_chatfmt.py")

# (height, width) -> the grid PaddleOCR-VL's processor gave (rows, columns of 14 x 14 patches), at its
# default budget (1,003,520 pixels) and at 1024 patches' worth (200,704); a side under 28 is brought up
# to 28 first, the other side scaled with it.
GRIDS = [((198, 607), (14, 44), (14, 44)), ((161, 1833), (12, 130), (8, 106)), ((19, 263), (8, 90), (8, 90)),
         ((898, 1515), (54, 92), (24, 40)), ((1077, 1652), (56, 88), (24, 38)), ((18, 384), (6, 112), (6, 112)),
         ((16, 260), (6, 98), (6, 98)), ((59, 1338), (6, 116), (6, 116)), ((36, 778), (6, 112), (6, 112)),
         ((82, 701), (10, 72), (10, 72)), ((78, 340), (12, 52), (12, 52)), ((19, 300), (8, 96), None),
         ((220, 15), (92, 8), None), ((30, 2400), (4, 216), None), ((1200, 1600), (60, 82), None),
         ((50, 60), (22, 28), None), ((448, 448), (32, 32), None)]


@pytest.mark.parametrize("hw,full,p1024", GRIDS)
def test_smart_resize_is_paddleocr_vl_s(hw, full, p1024):
    for cap, want in ((1003520, full), (1024 * 196, p1024)):
        if want is None:
            continue
        h, w = vision.pocr_smart_resize(hw[0], hw[1], 112896, cap)
        assert (h // 14, w // 14) == want and h % 28 == 0 and w % 28 == 0 and h * w <= cap


def test_smart_resize_refuses_what_the_processor_refuses():
    with pytest.raises(ValueError, match="aspect"):
        vision.pocr_smart_resize(28, 28 * 201, 112896, 1003520)
    with pytest.raises(ValueError, match="positive"):
        vision.pocr_smart_resize(0, 100, 112896, 1003520)


def test_patches_go_by_merge_block_with_the_processor_s_arithmetic():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (56, 84, 3), dtype=np.uint8)  # 4 x 6 patches, 2 x 3 merge blocks
    x = vision.pocr_patches(img)
    assert x.shape == (24, 588) and x.dtype == np.float32
    norm = ((img.astype(np.float64) * (1 / 255)).astype(np.float32) - np.float32(0.5)) / np.float32(0.5)
    rows, cols = vision.patch_rows_cols(4, 6)
    for i, (r, c) in enumerate(zip(rows, cols)):  # each patch channel, row, column (a 14 x 14 convolution's view)
        np.testing.assert_array_equal(x[i], norm[r * 14:(r + 1) * 14, c * 14:(c + 1) * 14].transpose(2, 0, 1).ravel())
    raster = vision.pocr_raster(x, 4, 6)  # back to the processor's row-by-row order
    np.testing.assert_array_equal(raster[7], norm[14:28, 14:28].transpose(2, 0, 1).ravel())
    with pytest.raises(ValueError, match="28"):
        vision.pocr_patches(np.zeros((56, 70, 3), np.uint8))


def test_the_position_table_is_resampled_without_aligned_corners():
    side = 27
    r, c = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    table = np.stack([r.ravel(), c.ravel()], 1).astype(np.float32)  # each entry its own row and column
    def src(i, n):  # torch's interpolate: (i + 0.5) * in / out - 0.5, at least 0, the last entry held
        return min(max((i + 0.5) * side / n - 0.5, 0.0), side - 1.0)

    for gh, gw in ((8, 40), (54, 28)):  # (fewer and more rows than the table's 27)
        p = vision.pocr_pos_embed(table, gh, gw)
        rows, cols = vision.patch_rows_cols(gh, gw)
        want = np.array([(src(a, gh), src(b, gw)) for a, b in zip(rows, cols)], np.float32)
        np.testing.assert_allclose(p, want, rtol=1e-5, atol=1e-5)


def test_an_image_s_rows_turn_by_row_and_column():
    p = vision.pocr_positions((112, 1260, 3), 4)  # 8 x 90 patches -> 4 x 45 rows
    assert p.shape == (180, 3) and p.dtype == np.int32
    assert p[0].tolist() == [4, 4, 4] and p[1].tolist() == [4, 4, 5] and p[45].tolist() == [4, 5, 4]
    assert p[-1].tolist() == [4, 7, 48]  # text after it continues at 4 + 45


def _encoders(tmp_path, counts=(64, 256)):
    np.savez(tmp_path / "pocr_vision_tables.npz", kind="paddleocr_vl",
             pos_embed=np.ones((27 * 27, 8), np.float32), inv_freq=np.asarray([1.0, 0.5], np.float32))
    return {"kind": "paddleocr_vl", "encoders": [{"patches": n, "file": f"pocr_vision_{n}.rnpu"} for n in counts],
            "tables": "pocr_vision_tables.npz", "min_pixels": 784, "max_pixels": counts[-1] * 196,
            "image_token": 7, "placeholder": vision.POCR_PLACEHOLDER}


def test_an_image_runs_on_the_smallest_encoder_that_takes_it_padded_and_masked(tmp_path):
    v = vision.PaddleOcrVision(str(tmp_path), _encoders(tmp_path))
    rgb = v.prepare(np.zeros((60, 200, 3), np.uint8))  # -> 56 x 196: 4 x 14 = 56 patches
    assert rgb.shape == (56, 196, 3) and v.tokens(rgb.shape) == 14 and v.capacity_for(rgb.shape) == 64
    x, pos, cos, sin, mask = v.inputs(rgb)
    assert x.shape == (64, 588) and pos.shape == (64, 8) and cos.shape == sin.shape == (64, 1, 8)  # (2 + 2) x 2
    assert not x[56:].any() and not pos[56:].any() and (cos[56:] == 1).all() and not sin[56:].any()
    assert (mask[..., :56] == 0).all() and (mask[..., 56:] == vision.MASKED).all()
    big = v.prepare(np.zeros((300, 400, 3), np.uint8))  # past 64 patches: the 256 one
    assert v.capacity_for(big.shape) == 256 and v.inputs(big)[0].shape == (256, 588)
    huge = v.prepare(np.zeros((3000, 4000, 3), np.uint8))  # scaled down into the biggest
    assert (huge.shape[0] // 14) * (huge.shape[1] // 14) <= 256


def test_encoders_attach_one_per_patch_count(tmp_path, monkeypatch):
    _import_llm_with_stub(monkeypatch)
    from rcdl.llm import vision as pkg_vision
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.json").write_text(json.dumps({
        "format": "rcdl-llm", "arch": "qwen3_dense", "config": {"attention": {}},
        "tokenizer": {"chat_dialect": "paddleocr_vl", "special": {"<|IMAGE_PLACEHOLDER|>": 100295}}, "files": {}}))
    for n in (1024, 4096):
        np.savez(tmp_path / f"pocr_vision_{n}.npz", kind="paddleocr_vl", patches=np.int64(n),
                 pos_embed=np.ones((729, 8), np.float32), inv_freq=np.ones(2, np.float32))
        (tmp_path / f"pocr_vision_{n}.rnpu").write_bytes(b"x")
    spec = pkg_vision.attach(str(model), str(tmp_path / "pocr_vision_1024.rnpu"))
    assert spec["kind"] == "paddleocr_vl" and spec["max_pixels"] == 1024 * 196 and spec["image_token"] == 100295
    spec = pkg_vision.attach(str(model), str(tmp_path / "pocr_vision_4096.rnpu"))
    assert [e["patches"] for e in spec["encoders"]] == [1024, 4096] and spec["max_pixels"] == 4096 * 196
    spec = pkg_vision.attach(str(model), str(tmp_path / "pocr_vision_1024.rnpu"), max_pixels=1003520 // 2)
    assert [e["patches"] for e in spec["encoders"]] == [1024, 4096] and spec["max_pixels"] == 501760
    m = json.loads((model / "model.json").read_text())
    assert set(m["files"]) == {"pocr_vision_1024.rnpu", "pocr_vision_4096.rnpu", "pocr_vision_tables.npz"}
    assert isinstance(pkg_vision.open_vision(str(model), spec), pkg_vision.PaddleOcrVision)
    with pytest.raises(ValueError, match="past the biggest"):
        pkg_vision.attach(str(model), str(tmp_path / "pocr_vision_1024.rnpu"), max_pixels=4096 * 196 + 1)
    np.savez(tmp_path / "pocr_vision_4096.npz", kind="paddleocr_vl", patches=np.int64(4096),
             pos_embed=np.zeros((729, 8), np.float32), inv_freq=np.ones(2, np.float32))
    with pytest.raises(ValueError, match="tables differ"):
        pkg_vision.attach(str(model), str(tmp_path / "pocr_vision_4096.rnpu"))


IMG = {"type": "text", "text": vision.POCR_PLACEHOLDER, "image": True}  # what Model.chat_ids puts for an image
CLS, START = "<|begin_of_sentence|>", "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
# What PaddleOCR-VL-1.8's chat template renders (its Jinja, through the HF processor's apply_chat_template)
TEMPLATE = [
    ([{"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]}], True,
     f"{CLS}User: {START}OCR:\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]}], False, f"{CLS}User: {START}OCR:\n"),
    ([{"role": "system", "content": "You are a document reader."},
      {"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]}], True,
     f"{CLS}You are a document reader.\nUser: {START}OCR:\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]},
      {"role": "assistant", "content": "We use a variant"},
      {"role": "user", "content": [IMG, {"type": "text", "text": "Formula Recognition:"}]}], True,
     f"{CLS}User: {START}OCR:\nAssistant:\nWe use a variant</s>User: {START}Formula Recognition:\nAssistant:\n"),
    ([{"role": "user", "content": "What is OCR?"}], True, f"{CLS}User: What is OCR?\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, IMG, {"type": "text", "text": "OCR:"}]}], True,
     f"{CLS}User: {START}{START}OCR:\nAssistant:\n"),
    ([{"role": "user", "content": [{"type": "text", "text": "OCR:"}, IMG]}], True,  # a turn's images go first
     f"{CLS}User: {START}OCR:\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, {"type": "text", "text": "识别下面的文字：\n第二行"}]}], True,
     f"{CLS}User: {START}识别下面的文字：\n第二行\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, {"type": "text", "text": ""}]}], True, f"{CLS}User: {START}\nAssistant:\n"),
    ([{"role": "system", "content": "s1"}, {"role": "system", "content": "s2"},
      {"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]}], True,
     f"{CLS}s1\ns2\nUser: {START}OCR:\nAssistant:\n"),
    ([{"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]},
      {"role": "user", "content": [IMG, {"type": "text", "text": "Formula Recognition:"}]}], True,
     f"{CLS}User: {START}OCR:\nUser: {START}Formula Recognition:\nAssistant:\n"),
]


@pytest.mark.parametrize("messages,generation_prompt,want", TEMPLATE)
def test_the_dialect_renders_as_the_template_does(messages, generation_prompt, want):
    history, opener = chatfmt.ChatFormat(dialect="paddleocr_vl").render(messages)
    assert history + (opener if generation_prompt else "") == want


def test_the_dialect_has_no_tools_or_thinking():
    fmt = chatfmt.ChatFormat(dialect="paddleocr_vl")
    assert fmt.tool_format == "" and not fmt.thinks and fmt.opener(True) == "Assistant:\n"
    user = {"role": "user", "content": [IMG, {"type": "text", "text": "OCR:"}]}
    with pytest.raises(chatfmt.ChatError, match="tool"):
        fmt.render([user], tools=[{"type": "function", "function": {"name": "f"}}])
    with pytest.raises(chatfmt.ChatError, match="user messages only"):
        fmt.render([{"role": "system", "content": [IMG]}, user])
    with pytest.raises(chatfmt.ChatError, match="tool"):
        fmt.render([user, {"role": "tool", "content": "x"}])
    msg = fmt.parse_reply("<fcel>a<fcel>b<nl>")
    assert msg == {"role": "assistant", "content": "<fcel>a<fcel>b<nl>"}


ocr = _load("rcdl_llm_ocr", ROOT / "python" / "rcdl" / "llm" / "ocr.py")


def test_an_otsl_table_becomes_html_with_its_spans():
    # a | a | b      (a spans two columns and two rows; c below b; d e f the last row)
    # a | a | c
    # d | e | f
    otsl = "<fcel>a<lcel><fcel>b<nl><ucel><xcel><fcel>c<nl><fcel>d<ecel><fcel>e & f<nl>"
    assert ocr.otsl_to_html(otsl) == ('<table><tr><td colspan="2" rowspan="2">a</td><td>b</td></tr><tr><td>c</td></tr>'
                                      '<tr><td>d</td><td></td><td>e &amp; f</td></tr></table>')
    assert ocr.otsl_cells("<fcel>x<nl><fcel>y<fcel>z<nl>") == [[("<fcel>", "x"), ("<ecel>", "")],
                                                             [("<fcel>", "y"), ("<fcel>", "z")]]  # ragged: padded
    assert ocr.otsl_to_html("") == "<table></table>"
    assert set(ocr.PROMPTS) == set(ocr.MAX_NEW_TOKENS) and ocr.PROMPTS["table"] == "Table Recognition:"


# ── a whole page: layout elements, reading order, Markdown ──────────────────────────
def _lab(name):
    return ocr.LAYOUT_LABELS.index(name)


def test_layout_keeps_each_class_past_its_score_and_the_better_of_two_overlapping():
    dets = [(_lab("text"), 0.45, 0, 0, 100, 50),             # text: past its 0.4
            (_lab("table"), 0.45, 0, 100, 100, 200),         # table: under its 0.5
            (_lab("paragraph_title"), 0.35, 0, 300, 100, 320),  # a title: past its 0.3
            (_lab("text"), 0.9, 0, 400, 100, 500), (_lab("text"), 0.8, 2, 402, 100, 500),  # one element twice
            (_lab("image"), 0.7, 0, 600, 100, 700), (_lab("chart"), 0.6, 10, 610, 110, 710)]  # two classes: both
    got = ocr.filter_layout(dets)
    assert [(b.label, b.score) for b in got] == [("text", 0.9), ("image", 0.7), ("chart", 0.6), ("text", 0.45),
                                                 ("paragraph_title", 0.35)]
    assert got[0].box == (0.0, 400.0, 100.0, 500.0)


def test_layout_reads_an_element_inside_a_larger_one_with_it():
    dets = [(_lab("table"), 0.9, 0, 0, 400, 300), (_lab("text"), 0.95, 10, 10, 100, 40),  # a cell's text
            (_lab("text"), 0.8, 0, 320, 400, 360), (_lab("formula_number"), 0.7, 380, 330, 398, 350)]
    assert [b.label for b in ocr.filter_layout(dets)] == ["table", "text"]


def test_columns_are_read_before_bands():
    # A title across the page, two columns whose gaps line up (a band cut first would read across them),
    # then a full-width paragraph.
    boxes = {"title": (100, 50, 900, 100),
             "l1": (100, 150, 480, 300), "l2": (100, 320, 480, 500),
             "r1": (520, 150, 900, 300), "r2": (520, 320, 900, 500),
             "end": (100, 550, 900, 650)}
    names = list(boxes)
    order = ocr.xy_cut([boxes[n] for n in names])
    assert [names[i] for i in order] == ["title", "l1", "l2", "r1", "r2", "end"]


def test_a_figure_across_two_columns_splits_them_into_bands():
    boxes = {"l1": (100, 100, 480, 300), "r1": (520, 100, 900, 300), "fig": (100, 320, 900, 600),
             "l2": (100, 620, 480, 800), "r2": (520, 620, 900, 800)}
    names = list(boxes)
    assert [names[i] for i in ocr.xy_cut([boxes[n] for n in names])] == ["l1", "r1", "fig", "l2", "r2"]


def test_a_slight_overlap_still_counts_as_a_gap():
    # the left column's last line reaches 4 px past the right column's start (1% of 800 is 8)
    boxes = [(100, 100, 524, 200), (520, 100, 900, 200), (100, 220, 480, 400), (520, 220, 900, 400)]
    assert ocr.xy_cut(boxes) == [0, 2, 1, 3]
    assert ocr.xy_cut([]) == [] and ocr.xy_cut([(0, 0, 1, 1)]) == [0]


def test_a_grid_of_pictures_and_captions_is_read_row_by_row():
    names = ["pic1", "cap1", "pic2", "cap2", "pic3", "cap3", "pic4", "cap4"]
    boxes = [(100, 100, 300, 300), (320, 100, 600, 300), (650, 100, 850, 300), (870, 100, 1150, 300),
             (100, 350, 300, 550), (320, 350, 600, 550), (650, 350, 850, 550), (870, 350, 1150, 550)]
    text = [n.startswith("cap") for n in names]
    assert [names[i] for i in ocr.xy_cut(boxes, text=text)] == names
    # every column holding text: column by column
    assert [names[i] for i in ocr.xy_cut(boxes)] == ["pic1", "pic3", "cap1", "cap3", "pic2", "pic4", "cap2", "cap4"]


def test_vertical_writing_reads_right_to_left_page_by_page():
    # A spread of two pages, each in two bands of three columns (old Chinese), the right page first.
    B = ocr.Block
    cols = lambda x0, y0, y1: [(x0 - 120 * k, y0, x0 - 120 * k + 80, y1) for k in range(3)]
    right = cols(1800, 100, 900) + cols(1800, 1000, 1800)
    left = cols(800, 100, 900) + cols(800, 1000, 1800)
    blocks = [B("text", 0.9, box, f"r{k}") for k, box in enumerate(right)] + \
             [B("text", 0.9, box, f"l{k}") for k, box in enumerate(left)]
    assert ocr.is_vertical(blocks) and not ocr.is_vertical([B("text", 0.9, (0, 0, 500, 100))] * 4)
    got = [b.text for b in ocr.reading_order(blocks[::-1])]
    assert got == [f"r{k}" for k in range(6)] + [f"l{k}" for k in range(6)]


def test_page_furniture_goes_around_the_body():
    B = ocr.Block
    blocks = [B("footer", 0.9, (100, 950, 500, 980)), B("text", 0.9, (100, 300, 900, 400)),
              B("number", 0.9, (850, 950, 900, 980)), B("header", 0.9, (600, 10, 900, 40)),
              B("doc_title", 0.9, (100, 100, 900, 200)), B("header", 0.9, (100, 10, 400, 40))]
    got = [(b.label, b.box[0]) for b in ocr.reading_order(blocks)]
    assert got == [("header", 100), ("header", 600), ("doc_title", 100), ("text", 100), ("footer", 100),
                   ("number", 850)]


def test_a_read_page_becomes_markdown():
    B = ocr.Block
    blocks = [B("header", 0.9, (0, 0, 100, 10), "Journal of Things"),
              B("doc_title", 0.9, (0, 20, 500, 60), "On  Things"),
              B("paragraph_title", 0.9, (0, 70, 500, 90), "1 Introduction"),
              B("text", 0.9, (0, 100, 500, 200), "Some text."),
              B("formula", 0.9, (50, 210, 400, 250), "$$E = mc^2$$"),
              B("formula_number", 0.9, (450, 215, 490, 245), "(1)"),
              B("image", 0.9, (0, 260, 500, 400)),
              B("table", 0.9, (0, 410, 500, 500), "<fcel>a<fcel>b<nl>"),
              B("number", 0.9, (240, 990, 260, 1000), "7")]
    assert ocr.to_markdown(blocks) == ("# On Things\n\n## 1 Introduction\n\nSome text.\n\n$$\nE = mc^2 \\tag{1}\n$$\n\n"
                                       "<table><tr><td>a</td><td>b</td></tr></table>")
    # a formula number with no formula level with it stays text; a formula already in \[ \] loses them
    alone = [B("formula", 0.9, (0, 0, 100, 20), "\\[x\\]"), B("formula_number", 0.9, (0, 100, 50, 120), "(2)")]
    assert ocr.to_markdown(alone) == "$$\nx\n$$\n\n(2)"
    assert ocr.task_of("table") == "table" and ocr.task_of("image") is None and ocr.task_of("doc_title") == "ocr"
    assert len(ocr.LAYOUT_LABELS) == 20 and set(ocr.FURNITURE) <= set(ocr.LAYOUT_LABELS)

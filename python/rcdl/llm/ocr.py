# SPDX-License-Identifier: Apache-2.0
"""Document recognition with PaddleOCR-VL: its task prompts, and its table output turned into HTML.

PaddleOCR-VL reads one layout element per call (a block of text, a table, a formula, a chart, a
seal), the task as the prompt:

    import rcdl.llm
    from rcdl.llm import ocr

    m = rcdl.llm.load("paddleocr-vl-1.8-w8")
    text = m.chat([{"role": "user", "content": [{"type": "image", "image": "table.png"},
                                                {"type": "text", "text": ocr.PROMPTS["table"]}]}],
                  max_new_tokens=ocr.MAX_NEW_TOKENS["table"])
    html = ocr.otsl_to_html(text)

A table comes back in OTSL: each cell opened by a tag, each row closed by <nl>. <fcel> opens a cell
with text, <ecel> an empty one; <lcel> continues the cell to its left (a column span), <ucel> the one
above (a row span), <xcel> both. otsl_to_html turns that into an HTML table with colspan / rowspan.

A whole page: DocParser finds its elements with PP-DocLayout_plus-L (rcdl's DETR detector), puts
them in reading order (an XY cut), reads each with the prompt its class needs, and joins the
results as Markdown:

    parser = ocr.DocParser(m, "models/pp_doclayout_plus_l_800_fp16.rnpu")
    page = parser.parse("page.png")
    print(page.markdown)              # titles, paragraphs, formulas ($$), tables (HTML)
    for b in page.blocks:             # every element: class, score, box, text, reading order
        print(b.label, b.box, b.text[:40])
"""
from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:",
           "chart": "Chart Recognition:", "spotting": "Spotting:", "seal": "Seal Recognition:"}
# Enough for the long ones (a page-wide table runs to ~2000 tokens).
MAX_NEW_TOKENS = {"ocr": 1024, "table": 2048, "formula": 512, "chart": 1024, "spotting": 1024, "seal": 512}

_CELL = ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<ched>", "<rhed>", "<srow>")
_SPLIT = re.compile("(" + "|".join(re.escape(t) for t in _CELL + ("<nl>",)) + ")")


def otsl_cells(text: str) -> list:
    """An OTSL table as its grid: rows of (tag, text), ragged rows padded with empty cells."""
    rows, row, cur = [], [], None
    for t in _SPLIT.split(text):
        if t in _CELL:
            if cur is not None:
                row.append(tuple(cur))
            cur = [t, ""]
        elif t == "<nl>":
            if cur is not None:
                row.append(tuple(cur))
                cur = None
            rows.append(row)
            row = []
        elif t.strip():
            if cur is None:  # (text before any tag: a cell of its own)
                cur = ["<fcel>", ""]
            cur[1] += t
    if cur is not None:
        row.append(tuple(cur))
    if row:
        rows.append(row)
    rows = [r for r in rows if r]
    width = max((len(r) for r in rows), default=0)
    return [r + [("<ecel>", "")] * (width - len(r)) for r in rows]


def otsl_to_html(text: str) -> str:
    """An OTSL table (PaddleOCR-VL's "Table Recognition:" reply) -> an HTML <table>, spans as colspan
    and rowspan, the cells' text escaped."""
    grid = otsl_cells(text)
    out = ["<table>"]
    for i, row in enumerate(grid):
        out.append("<tr>")
        for j, (tag, cell) in enumerate(row):
            if tag in ("<lcel>", "<ucel>", "<xcel>"):  # (inside a span)
                continue
            cs = 1
            while j + cs < len(row) and row[j + cs][0] == "<lcel>":
                cs += 1
            rs = 1
            while i + rs < len(grid) and grid[i + rs][j][0] == "<ucel>":
                rs += 1
            attrs = (f' colspan="{cs}"' if cs > 1 else "") + (f' rowspan="{rs}"' if rs > 1 else "")
            out.append(f"<td{attrs}>{html.escape(cell.strip())}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


# ── a whole page ─────────────────────────────────────────────────────────────────────
#: PP-DocLayout_plus-L's 20 classes, in index order (data/pp_doclayout_plus_l_labels.txt).
LAYOUT_LABELS = ("paragraph_title", "image", "text", "number", "abstract", "content", "figure_title", "formula",
                 "table", "reference", "doc_title", "footnote", "header", "algorithm", "footer", "seal", "chart",
                 "formula_number", "aside_text", "reference_content")
#: The score a detection needs, by class (PP-StructureV3's for this model); the others 0.5.
LAYOUT_THRESHOLDS = {"paragraph_title": 0.3, "text": 0.4, "formula": 0.3, "seal": 0.45}
#: The task each class is read with, the others "ocr"; None: not read (an image keeps its box only).
LABEL_TASKS = {"table": "table", "formula": "formula", "chart": "chart", "seal": "seal", "image": None}
#: Page furniture: in reading order before (headers) or after (the rest) the page's body, left out
#: of the Markdown, and only read when asked (DocParser.parse(read_furniture=True)).
FURNITURE = ("header", "footer", "number", "aside_text")
#: Classes DocParser.parse leaves unread unless told otherwise (`unread`), kept as their boxes like
#: images: PaddleOCR-VL's own pipeline has chart and seal recognition off by default.
UNREAD = ("chart", "seal")


@dataclass
class Block:
    """One layout element: its class, the detector's score, its box in page pixels (x1, y1, x2,
    y2), and what the model read in it ("" if not read)."""
    label: str
    score: float
    box: tuple
    text: str = ""
    seconds: float = 0.0  # (the time reading it took)


@dataclass
class Page:
    blocks: list            # Block, in reading order
    markdown: str
    timing: dict = field(default_factory=dict)  # layout, read (seconds), elements read


def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _inside(a, b) -> float:
    """How much of box a lies in box b (0..1)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return iw * ih / area if area > 0 else 1.0


def filter_layout(dets: Sequence, labels: Sequence[str] = LAYOUT_LABELS, thresholds: Optional[dict] = None,
                  iou_same: float = 0.6, iou_other: float = 0.98, inside: float = 0.9) -> list:
    """A layout detector's detections, (class_id, score, x1, y1, x2, y2) each, -> the page's
    elements: those past their class's score (`thresholds`, else LAYOUT_THRESHOLDS, else 0.5);
    of two that overlap (IoU past iou_same for one class, iou_other for two) the better; and none
    lying (`inside` of its area) within a larger one, which is read whole. Best score first."""
    th = LAYOUT_THRESHOLDS if thresholds is None else thresholds
    cand = []
    for c, sc, x1, y1, x2, y2 in dets:
        name = labels[int(c)]
        if float(sc) >= th.get(name, 0.5) and x2 > x1 and y2 > y1:
            cand.append(Block(name, float(sc), (float(x1), float(y1), float(x2), float(y2))))
    cand.sort(key=lambda b: -b.score)
    kept = []
    for b in cand:
        if all(_iou(b.box, k.box) < (iou_same if k.label == b.label else iou_other) for k in kept):
            kept.append(b)
    area = lambda b: (b.box[2] - b.box[0]) * (b.box[3] - b.box[1])
    return [b for b in kept if not any(k is not b and area(k) > area(b) and _inside(b.box, k.box) >= inside
                                       for k in kept)]


def _groups(idx: list, boxes: list, axis: int, tol: float) -> list:
    """Boxes `idx` in runs along an axis (0: x, columns; 1: y, bands) that nothing crosses: a box
    joins the run before it when it overlaps the run by more than `tol`."""
    a, b = (0, 2) if axis == 0 else (1, 3)
    groups, ends = [], []
    for i in sorted(idx, key=lambda i: (boxes[i][a], boxes[i][b])):
        if groups and boxes[i][a] < ends[-1] - tol:
            groups[-1].append(i)
            ends[-1] = max(ends[-1], boxes[i][b])
        else:
            groups.append([i])
            ends.append(boxes[i][b])
    return groups


def _widest(groups: list, boxes: list, axis: int) -> tuple:
    """The widest gap between neighbouring runs along an axis: its width, and the runs before it and
    after it (in increasing coordinates), each joined into one."""
    a, b = (0, 2) if axis == 0 else (1, 3)
    g = sorted(groups, key=lambda run: min(boxes[i][a] for i in run))
    gaps = [min(boxes[i][a] for i in g[k + 1]) - max(boxes[i][b] for i in g[k]) for k in range(len(g) - 1)]
    k = max(range(len(gaps)), key=lambda j: gaps[j])
    return gaps[k], [i for run in g[:k + 1] for i in run], [i for run in g[k + 1:] for i in run]


def xy_cut(boxes: Sequence, tol: float = 0.01, text: Optional[Sequence[bool]] = None, vertical: bool = False) -> list:
    """Reading order of boxes (x1, y1, x2, y2): a recursive XY cut. Returns indices.

    Horizontal writing: columns before bands. A gap from top to bottom of a region splits it into
    columns, read left to right, when each holds text (`text` says which boxes do); else gaps across
    it into bands, read top to bottom, where neighbouring bands are one region when together they
    still split into columns of text (each a quarter of the region's width or more): two columns
    whose gaps happen to line up are still read column by column, a grid of pictures and their
    captions row by row. Boxes no gap separates: top to bottom.

    `vertical` writing (old Chinese, Japanese): columns right to left, and each step one cut, at the
    widest gap across or down the region (the two pages of a spread, then the bands of a page, then
    its columns).

    `tol`: the overlap, as a fraction of the region's extent, that still counts as a gap."""
    boxes = [tuple(float(v) for v in b) for b in boxes]
    text = [True] * len(boxes) if text is None else list(text)

    def extent(idx, a, b):
        return max(boxes[i][b] for i in idx) - min(boxes[i][a] for i in idx)

    def columns(idx):
        g = _groups(idx, boxes, 0, tol * extent(idx, 0, 2))
        return g[::-1] if vertical else g

    def bands(idx):
        return _groups(idx, boxes, 1, tol * extent(idx, 1, 3))

    def text_columns(idx):
        cs, w = columns(idx), extent(idx, 0, 2)
        return len(cs) > 1 and all(extent(c, 0, 2) >= 0.25 * w and any(text[i] for i in c) for c in cs)

    def cut(idx):
        if len(idx) <= 1:
            return list(idx)
        cols, rows = columns(idx), bands(idx)
        if vertical:
            gx = _widest(cols, boxes, 0) if len(cols) > 1 else None
            gy = _widest(rows, boxes, 1) if len(rows) > 1 else None
            if gx and (not gy or gx[0] >= gy[0]):
                return cut(gx[2]) + cut(gx[1])  # (the right-hand side first)
            if gy:
                return cut(gy[1]) + cut(gy[2])
            return sorted(idx, key=lambda i: (-boxes[i][2], boxes[i][1]))
        if len(cols) > 1 and (len(rows) <= 1 or all(any(text[i] for i in c) for c in cols)):
            return [i for part in cols for i in cut(part)]
        if len(rows) > 1:
            regions = [rows[0]]
            for b in rows[1:]:
                if text_columns(regions[-1] + b):
                    regions[-1] = regions[-1] + b
                else:
                    regions.append(b)
            return [i for part in regions for i in cut(part)]
        return sorted(idx, key=lambda i: (boxes[i][1], boxes[i][0]))

    return cut(list(range(len(boxes))))


#: Classes that hold running text (the others: pictures, tables, formulas, page furniture).
TEXT_LABELS = ("text", "paragraph_title", "doc_title", "abstract", "content", "reference", "reference_content",
               "figure_title", "footnote", "algorithm")


def is_vertical(blocks: Sequence[Block]) -> bool:
    """A page in vertical writing: at least three text blocks, most twice as tall as wide or more."""
    t = [b for b in blocks if b.label in TEXT_LABELS]
    tall = [b for b in t if b.box[3] - b.box[1] >= 2 * (b.box[2] - b.box[0])]
    return len(tall) >= 3 and len(tall) >= 0.6 * len(t)


def reading_order(blocks: Sequence[Block]) -> list:
    """Blocks in reading order: headers (top to bottom, left to right), the body (xy_cut, in vertical
    writing when is_vertical), then the other furniture (asides, footers, page numbers)."""
    key = lambda b: (b.box[1], b.box[0])
    head = sorted((b for b in blocks if b.label == "header"), key=key)
    tail = sorted((b for b in blocks if b.label in FURNITURE and b.label != "header"), key=key)
    body = [b for b in blocks if b.label not in FURNITURE]
    order = xy_cut([b.box for b in body], text=[b.label in TEXT_LABELS for b in body], vertical=is_vertical(body))
    return head + [body[i] for i in order] + tail


def task_of(label: str) -> Optional[str]:
    """The PROMPTS task a layout class is read with (None: not read)."""
    return LABEL_TASKS.get(label, "ocr")


_FENCE = re.compile(r"^\s*(?:\$\$|\\\[)\s*(.*?)\s*(?:\$\$|\\\])\s*$", re.S)


def _formula(text: str, tag: str = "") -> str:
    m = _FENCE.match(text)
    body = (m.group(1) if m else text).strip()
    if tag:
        body += f" \\tag{{{tag}}}"
    return f"$$\n{body}\n$$"


def to_markdown(blocks: Sequence[Block]) -> str:
    """Read blocks (in reading order) as Markdown: a document title as #, a section title as ##, a
    formula between $$ (a formula number beside it as its \\tag), a table as HTML, the rest as
    paragraphs; images and page furniture left out."""
    tags = {}  # a formula's number: the number block level with it, nearest
    formulas = [b for b in blocks if b.label == "formula"]
    for n in blocks:
        if n.label != "formula_number" or not n.text.strip():
            continue
        level = [f for f in formulas if min(f.box[3], n.box[3]) - max(f.box[1], n.box[1]) > 0]
        if level:
            f = min(level, key=lambda f: abs((f.box[1] + f.box[3]) - (n.box[1] + n.box[3])))
            tags.setdefault(id(f), n.text.strip().strip("()（）").strip())
            tags[id(n)] = None
    out = []
    for b in blocks:
        t = b.text.strip()
        if b.label in FURNITURE or not t or tags.get(id(b), "") is None:
            continue
        if b.label == "doc_title":
            out.append("# " + " ".join(t.split()))
        elif b.label == "paragraph_title":
            out.append("## " + " ".join(t.split()))
        elif b.label == "formula":
            out.append(_formula(t, tags.get(id(b)) or ""))
        elif b.label == "table":
            out.append(otsl_to_html(t) if _SPLIT.search(t) else t)
        else:
            out.append(t)
    return "\n\n".join(out)


class DocParser:
    """Whole pages with PaddleOCR-VL: layout elements found by PP-DocLayout_plus-L, read one by one
    in reading order, joined as Markdown. `model`: a loaded PaddleOCR-VL model (rcdl.llm.load) or
    its directory; `layout`: the layout model's .rnpu (or an rcdl.Engine of it)."""

    def __init__(self, model, layout, *, thresholds: Optional[dict] = None, backend: str = "cpu"):
        import rcdl
        if isinstance(model, str):
            import rcdl.llm
            model = rcdl.llm.load(model)
        self.model = model
        self.thresholds = dict(LAYOUT_THRESHOLDS if thresholds is None else thresholds)
        eng = rcdl.Engine(layout) if isinstance(layout, str) else layout
        lo = min([0.5] + list(self.thresholds.values()))
        self._det = eng.detr_detector(conf_thresh=lo, coco_category_ids=False, backend=backend)
        if self._det.num_classes != len(LAYOUT_LABELS):
            raise ValueError(f"the layout model has {self._det.num_classes} classes, PP-DocLayout_plus-L "
                             f"{len(LAYOUT_LABELS)}")
        self._detect = rcdl.detect_detr

    def layout(self, image) -> list:
        """A page (path, PIL image or RGB array) -> its elements (Block) in reading order, unread."""
        import numpy as np
        rgb = np.asarray(_page(image))
        dets = self._detect(self._det, np.ascontiguousarray(rgb[:, :, ::-1]))
        blocks = filter_layout([(d.class_id, d.score, d.x1, d.y1, d.x2, d.y2) for d in dets],
                               thresholds=self.thresholds)
        H, W = rgb.shape[:2]
        for b in blocks:
            x1, y1, x2, y2 = b.box
            b.box = (max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2))
        return reading_order([b for b in blocks if b.box[2] - b.box[0] >= 2 and b.box[3] - b.box[1] >= 2])

    def read(self, image, block: Block) -> str:
        """One element of a page (PIL image): the model's reply to its class's task prompt."""
        task = task_of(block.label)
        if task is None:
            return ""
        x1, y1, x2, y2 = block.box
        crop = image.crop((int(x1), int(y1), int(-(-x2 // 1)), int(-(-y2 // 1))))
        msg = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": PROMPTS[task]}]}]
        return self.model.chat(msg, max_new_tokens=MAX_NEW_TOKENS[task])

    def parse(self, image, *, read_furniture: bool = False, unread: Sequence[str] = UNREAD) -> Page:
        """A page -> Page: every element, read (page furniture only with read_furniture; the classes
        in `unread` not at all), and the Markdown of the body."""
        img = _page(image)
        t0 = time.time()
        blocks = self.layout(img)
        t1 = time.time()
        n = 0
        for b in blocks:
            if (b.label in FURNITURE and not read_furniture) or b.label in unread or task_of(b.label) is None:
                continue
            t = time.time()
            b.text = self.read(img, b)
            b.seconds = time.time() - t
            n += 1
        t2 = time.time()
        return Page(blocks, to_markdown(blocks), {"layout": t1 - t0, "read": t2 - t1, "elements": n})


def _page(image):
    """A page as an RGB PIL image."""
    from PIL import Image
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        with Image.open(image) as im:
            return im.convert("RGB")
    return Image.fromarray(image).convert("RGB")

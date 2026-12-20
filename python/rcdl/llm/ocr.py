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
"""
from __future__ import annotations

import html
import re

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

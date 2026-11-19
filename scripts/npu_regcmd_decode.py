#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode RK3588 NPU register-command words into register and field names.

Input is any text with one 64-bit command word per line as 16 hex digits
(e.g. ``npu_conv_probe --dump-regcmd`` output, or a trace of submissions);
a line starting with ``task`` starts a new task. Uses src/npu/registers.xml.

    python3 scripts/npu_regcmd_decode.py dump.txt              # every word
    python3 scripts/npu_regcmd_decode.py dump.txt --task 0     # one task
    python3 scripts/npu_regcmd_decode.py a.txt --diff b.txt    # per-task register diff
"""
import argparse
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

NS = {"r": "http://nouveau.freedesktop.org/"}
XML = pathlib.Path(__file__).resolve().parent.parent / "src" / "npu" / "registers.xml"
WORD = re.compile(r"^\s*(?:0x)?([0-9a-fA-F]{16})\s*$")


def load_registers(xml_path=XML):
    root = ET.parse(xml_path).getroot()
    targets = {int(v.get("value"), 16): v.get("name")
               for v in root.findall("r:enum[@name='target']/r:value", NS)}
    regs = {}
    for d in root.findall("r:domain", NS):
        for reg in d.findall("r:reg32", NS):
            fields = []
            for bf in reg.findall("r:bitfield", NS):
                if bf.get("pos") is not None:
                    low = high = int(bf.get("pos"))
                else:
                    low, high = int(bf.get("low")), int(bf.get("high"))
                fields.append((bf.get("name"), low, high))
            regs[int(reg.get("offset"), 16)] = (f"{d.get('name')}.{reg.get('name')}", fields)
    return targets, regs


def parse(path):
    """Returns [(task header, [word, ...]), ...]."""
    tasks, cur = [], None
    for line in open(path):
        if line.lstrip().startswith("task"):
            cur = (line.strip(), [])
            tasks.append(cur)
            continue
        m = WORD.match(line)
        if m:
            if cur is None:
                cur = ("task ?", [])
                tasks.append(cur)
            cur[1].append(int(m.group(1), 16))
    return tasks


def split(word):
    return word >> 48, (word >> 16) & 0xFFFFFFFF, word & 0xFFFF


def describe(word, targets, regs, with_fields=True):
    tgt, val, off = split(word)
    tname = targets.get(tgt & ~1 if tgt & 1 else tgt, f"0x{tgt:x}")
    if word == 0:
        return "(zero)"
    name, fields = regs.get(off, (f"?0x{off:04x}", []))
    s = f"{tname:>8} {name:<36} = 0x{val:08x}"
    if with_fields and fields:
        parts = []
        for fname, low, high in fields:
            if fname.startswith("RESERVED"):
                continue
            v = (val >> low) & ((1 << (high - low + 1)) - 1)
            if v:
                parts.append(f"{fname}={v}" if v < 16 else f"{fname}=0x{v:x}")
        if parts:
            s += "  " + " ".join(parts)
    return s


def regmap(words):
    """{register offset: value}, last write wins; the PC tail is kept apart."""
    out = {}
    for w in words:
        tgt, val, off = split(w)
        if w == 0 or tgt == 0x41:  # 0x0041... is the PC tail marker
            continue
        out[(tgt, off)] = val
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--task", type=int, help="only this task index")
    ap.add_argument("--diff", metavar="OTHER", help="compare register values task by task")
    ap.add_argument("--no-fields", action="store_true")
    a = ap.parse_args()
    targets, regs = load_registers()
    tasks = parse(a.dump)
    if a.diff:
        other = parse(a.diff)
        for i in range(max(len(tasks), len(other))):
            if a.task is not None and i != a.task:
                continue
            ra = regmap(tasks[i][1]) if i < len(tasks) else {}
            rb = regmap(other[i][1]) if i < len(other) else {}
            print(f"== task {i}")
            for key in sorted(set(ra) | set(rb), key=lambda k: k[1]):
                va, vb = ra.get(key), rb.get(key)
                if va == vb:
                    continue
                name = regs.get(key[1], (f"?0x{key[1]:04x}",))[0]
                fa = "-" if va is None else f"0x{va:08x}"
                fb = "-" if vb is None else f"0x{vb:08x}"
                print(f"  {name:<36} {fa:>10}  {fb:>10}")
        return 0
    for i, (head, words) in enumerate(tasks):
        if a.task is not None and i != a.task:
            continue
        print(f"== {head}")
        for w in words:
            print(f"  {w:016x}  {describe(w, targets, regs, not a.no_fields)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

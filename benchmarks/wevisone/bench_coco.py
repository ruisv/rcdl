"""Run the WeVisOne-VL COCO-subset benchmark on a board and write one JSON line per call.

On the board, source the RCDL environment (PYTHONPATH=.../python:.../build) or set
RCDL_PYTHON / RCDL_BUILD.  MODEL is a converted model directory, DATA a directory with
gt.json and subset/ (the 40 COCO val2017 images).  TOKENS=384 is the setting the
published w8/w4 numbers were measured with.
"""
import json
import os
import pathlib
import sys
import time

# On the board the compiled extension lives in build/, next to python/; the environment
# normally provides both on PYTHONPATH.  These two variables are a convenience for scripts.
for var in ("RCDL_PYTHON", "RCDL_BUILD"):
    if os.environ.get(var):
        sys.path.insert(0, os.environ[var])
import rcdl.llm as llm  # noqa: E402
from rcdl.llm import wevisone  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
MODEL = os.environ.get("MODEL", "/home/linaro/models/wevisone-vl-2b-w8")
DATA = pathlib.Path(os.environ.get("DATA", str(HERE)))
OUT = os.environ.get("OUT", "bench_coco.jsonl")
TOKENS = int(os.environ.get("TOKENS", "384"))
SPLITS = os.environ.get("SPLITS", "person30,vehicle10").split(",")

gt = json.load(open(os.path.join(DATA, "gt.json")))
t0 = time.monotonic()
model = llm.load(MODEL, max_context=2048)
print("LOAD", json.dumps({"model": MODEL, "seconds": round(time.monotonic() - t0, 2)}), flush=True)

out = open(OUT, "w")
calls = 0


def call(image_id, task, query, split):
    global calls
    im = gt["images"][str(image_id)]
    path = os.path.join(DATA, "subset", os.path.basename(im["file_name"]))
    t = time.monotonic()
    r = wevisone.run(model, path, task=task, query=query, max_new_tokens=TOKENS)
    rec = {
        "split": split, "image_id": image_id, "file": im["file_name"], "task": task, "query": query,
        "seconds": round(time.monotonic() - t, 2), "rejected": r.rejected, "warnings": r.warnings,
        "count": r.count(), "obj_boxes": r.obj_boxes, "response": r.response,
        "objects": [{"label": o.label, "kind": o.kind, "normalized": o.normalized, "coords": o.coords,
                     "has_obj": o.has_obj} for o in r.objects],
    }
    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.flush()
    calls += 1
    print("CALL", calls, split, image_id, task, rec["seconds"], rec["count"], "rej" if r.rejected else "",
          flush=True)


if "person30" in SPLITS:
    for iid in gt["person30"]:
        call(iid, "detection", ["person"], "person30")
        call(iid, "count_box", "person", "person30")
        call(iid, "point", ["person"], "person30")
        call(iid, "count_point", "person", "person30")

if "vehicle10" in SPLITS:
    for iid in gt["vehicle10"]:
        im = gt["images"][str(iid)]
        label = "bus" if im["bus"] else "car"
        call(iid, "detection", [label], "vehicle10")

out.close()
print("DONE", json.dumps({"calls": calls, "total_seconds": round(time.monotonic() - t0, 1)}), flush=True)

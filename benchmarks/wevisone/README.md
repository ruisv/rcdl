# WeVisOne-VL COCO subset benchmark

A fixed 130-call subset that the WeVisOne-VL integration and the W4 tier are measured on.

- `gt.json` — the 30 `person30` images (four calls each: detection, count_box, count_point,
  point) and the 10 `vehicle10` images (detection), with the COCO val2017 person / bus / car
  boxes as annotation. These are COCO val2017 annotations (CC BY 4.0); the images are **not**
  included and remain under their own COCO/Flickr licences. Put them in `subset/` next to
  this README by file name (`gt.json`'s `file_name` field). The board copy at
  `/home/linaro/bench/subset` is the 40 images the numbers below were measured with.
- `bench_coco.py` — runs the 130 calls on the board and writes one JSON object per call.
- `analyze_coco.py` — scores one run against `gt.json`: detection P/R/F1@IoU 0.5 (greedy
  matching) under the original-image mapping and the expand2square mapping, count exact
  accuracy / MAE, point precision and instance recall, latencies and parser warnings.
- `compare_runs.py` — compares two runs per task (baseline vs candidate) and reports how many
  replies and coordinate tokens changed. Use it for any W4 or quantisation acceptance: the
  pooled "person30 recall" mixes detection and count boxes with point-task denominators and
  hides per-task regressions.

## Running

On the board, with the RCDL environment sourced (`PYTHONPATH=.../python:.../build`) and a
converted model folder:

```bash
cd benchmarks/wevisone
MODEL=/home/linaro/models/wevisone-vl-2b-w8 OUT=/tmp/bench_coco_w8.jsonl \
    python3 bench_coco.py
python3 analyze_coco.py /tmp/bench_coco_w8.jsonl
```

`TOKENS` defaults to 384 (the setting the published numbers were measured with);
`DATA` defaults to this directory; `SPLITS` can select `person30`, `vehicle10` or both.
`MODEL`, `OUT` and `DATA` are environment variables.

Compare a candidate (for example w4) with the w8 baseline:

```bash
python3 compare_runs.py /tmp/bench_coco_w8.jsonl /tmp/bench_coco_w4.jsonl
```

## Reference numbers

Same `.3` board (8 GB RK3588), same `vision_1024.rnpu` (md5 `00f4b04f87959d7d870dabe3f8419281`),
130 calls, `w8` = the new baseline (2026-12-31, `bench_coco_w8.jsonl`), `w4` = the
`wevisone-vl-2b-w4` folder. `w4` is experimental: it is faster but not accuracy-equivalent.

| metric | w8 | w4 |
|---|---:|---:|
| person30 detection F1@0.5 | 0.830 | 0.798 |
| person30 detection meanIoU | 0.855 | 0.866 |
| vehicle10 detection F1@0.5 | 0.727 | 0.609 |
| count_box exact | 18/30 | 19/30 |
| count_point exact | 18/30 | 15/30 |
| count_point MAE | 0.700 | 0.867 |
| point instance recall | 0.781 | 0.762 |
| total seconds | 383.3 | 283.9 |
| replies byte-identical to w8 | — | 6/130 |
| coordinate tokens within 1% of w8 | — | 87.4% (worst 43.6%) |

W4 was checked only on these 5 tasks; OCR, referring, ocr_grounding, visual_prompt,
segmentation, matting, freeform and masks were not checked under w4. A W4 acceptance gate
should add those before w4 can be more than experimental.

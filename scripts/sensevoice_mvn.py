#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the am.mvn of a SenseVoice ONNX export from its metadata.

    python3 scripts/sensevoice_mvn.py model.onnx am.mvn

sherpa-onnx's SenseVoice export keeps its feature normalisation in the
model's metadata (``neg_mean`` and ``inv_stddev``, one value per LFR feature)
rather than in a FunASR ``am.mvn``. This writes them in that file's layout
(``<AddShift>`` then ``<Rescale>``), which :func:`rcdl.load_kaldi_cmvn`
reads: the features become ``(x + neg_mean) * inv_stddev``. Needs ``onnx``.
"""
import sys


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    import onnx
    meta = {p.key: p.value for p in onnx.load(argv[0], load_external_data=False).metadata_props}
    if "neg_mean" not in meta or "inv_stddev" not in meta:
        sys.exit(f"{argv[0]}: no neg_mean / inv_stddev in its metadata (not a SenseVoice export?)")
    shift = [float(v) for v in meta["neg_mean"].split(",")]
    scale = [float(v) for v in meta["inv_stddev"].split(",")]
    if len(shift) != len(scale):
        sys.exit(f"{argv[0]}: neg_mean has {len(shift)} values, inv_stddev {len(scale)}")
    n = len(shift)
    with open(argv[1], "w") as f:
        f.write("<Nnet>\n")
        f.write(f"<AddShift> {n} {n}\n<LearnRateCoef> 0 [ {' '.join(f'{v:.8g}' for v in shift)} ]\n")
        f.write(f"<Rescale> {n} {n}\n<LearnRateCoef> 0 [ {' '.join(f'{v:.8g}' for v in scale)} ]\n")
        f.write("</Nnet>\n")
    print(f"{argv[1]}: {n} features (lfr {meta.get('lfr_window_size', '?')}/{meta.get('lfr_window_shift', '?')})")


if __name__ == "__main__":
    main(sys.argv[1:])

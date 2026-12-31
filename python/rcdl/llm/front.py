# SPDX-License-Identifier: Apache-2.0
"""The front board of a model that runs over two boards.

    python -m rcdl.llm.front MODEL_DIR [--layers 12] [--host 0.0.0.0] [--port 8001]
                                       [--max-context 8192]

This board loads the model's first --layers layers and runs them for the other board, which
loads the rest with `front="THIS_BOARD:8001"` (rcdl.llm.load, or `python -m rcdl.llm.serve
MODEL_DIR --front THIS_BOARD:8001`) and does everything else: the prompt goes there, the text
comes from there. Both boards need the same model directory. One board connects at a time.

--max-context must be at least the other board's. The connection is plain TCP, neither
authenticated nor encrypted: use it on a network you trust.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir")
    ap.add_argument("--layers", type=int, default=0, help="the layers this board runs (default: half of them)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-context", type=int, default=8192)
    a = ap.parse_args(argv)
    with open(os.path.join(a.model_dir, "model.json"), encoding="utf-8") as f:
        total = json.load(f)["config"]["layers"]
    layers = a.layers or total // 2
    import rcdl_py
    m = rcdl_py.LlmModel.load(a.model_dir, max_context=a.max_context, front_layers=layers)
    print(f"layers 0..{layers - 1} of {total} for the board that connects to {a.host}:{a.port}", flush=True)
    if not (a.host in ("localhost", "::1") or a.host.startswith("127.")):
        print(f"front: every machine that can reach {a.host}:{a.port} can use this model; the connection has no "
              "password and is not encrypted. --host picks the address of one network.", file=sys.stderr, flush=True)
    try:  # serve_front does not come back to Python, which would never see a Ctrl-C: let it end the process
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    except ValueError:  # (not the main thread)
        pass
    m.serve_front(a.host, a.port)


if __name__ == "__main__":
    main()

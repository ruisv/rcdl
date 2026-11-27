# SPDX-License-Identifier: Apache-2.0
"""The .rnpu container: "RNPU", a u32 version, then one tagged value
(little-endian) that src/npu/mpack.h reads:

    0 nil | 1 int (i64) | 2 float (f64) | 3 str (u32 n, utf-8)
    4 bytes (u64 n) | 5 list (u32 n, values) | 6 map (u32 n, str key + value)
"""
import struct

import numpy as np

MAGIC, VERSION = b"RNPU", 3


def _w(v, out):
    if v is None:
        out += b"\x00"
    elif isinstance(v, (bool, np.bool_)):
        out += b"\x01" + struct.pack("<q", int(v))
    elif isinstance(v, (int, np.integer)):
        out += b"\x01" + struct.pack("<q", int(v))
    elif isinstance(v, (float, np.floating)):
        out += b"\x02" + struct.pack("<d", float(v))
    elif isinstance(v, str):
        b = v.encode()
        out += b"\x03" + struct.pack("<I", len(b)) + b
    elif isinstance(v, (bytes, bytearray, memoryview)):
        out += b"\x04" + struct.pack("<Q", len(v)) + bytes(v)
    elif isinstance(v, np.ndarray):
        b = np.ascontiguousarray(v).tobytes()
        out += b"\x04" + struct.pack("<Q", len(b)) + b
    elif isinstance(v, (list, tuple)):
        out += b"\x05" + struct.pack("<I", len(v))
        for x in v:
            _w(x, out)
    elif isinstance(v, dict):
        out += b"\x06" + struct.pack("<I", len(v))
        for k, x in v.items():
            b = str(k).encode()
            out += struct.pack("<I", len(b)) + b
            _w(x, out)
    else:
        raise TypeError(f"cannot pack {type(v)}")


def dumps(v):
    out = bytearray(MAGIC + struct.pack("<I", VERSION))
    _w(v, out)
    return bytes(out)
